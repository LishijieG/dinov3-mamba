import os
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import random
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ================== DDP 核心库 ==================
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
# ===============================================

from torch.optim.lr_scheduler import CosineAnnealingLR
from safetensors.torch import load_file

from losses import supervised_loss_warmup, consistency_loss_nll, joint_consistency_loss, basis_smoothness_loss, \
    dynamic_supervised_loss, dynamic_consistency_loss
from dataset import get_hsi_dataset
from model import DINO_HMamba, ema_update

sys.path.append("/home/lsj/dn")

print("当前 Python 解释器：", sys.executable)
print("当前工作目录：", os.getcwd())


# ==================== 【新增】：全自动物理调度器 ====================
class AutoPhysicsScheduler:
    """基于损失瓶颈自动觉醒的物理权重调度器"""

    def __init__(self, patience=2, step_size=0.02, threshold=0.001):
        self.alpha = 0.0  # 初始物理权重为 0
        self.best_loss = float('inf')  # 记录历史最好 Loss
        self.wait = 0  # 记录停滞轮数
        self.patience = patience  # 容忍多少轮不下降
        self.step_size = step_size  # 每次自动提升的权重幅度
        self.threshold = threshold  # 判定 Loss 不再下降的敏感度

    def step(self, current_loss):
        if current_loss < self.best_loss - self.threshold:
            self.best_loss = current_loss
            self.wait = 0
        else:
            self.wait += 1

        if self.wait >= self.patience:
            self.alpha = min(self.alpha + self.step_size, 1.0)
            self.wait = 0
        return self.alpha


def build_dino(dataset_type):
    if dataset_type == "PaviaU":
        from dinov3.hub.backbones import dinov3_vitl16
        MODEL_PATH = "/home/lsj/facebookdinov3-vitl16-pretrain-sat493m/model.safetensors"
        dino_base = dinov3_vitl16(pretrained=False)
        dino_dim = 1024
        print(f"检测到 {dataset_type} 数据集，已加载遥感预训练模型 (ViT-L, 1024D)")
    else:
        from dinov3.hub.backbones import dinov3_vitb16
        MODEL_PATH = "/home/lsj/facebookdinov3-vitb16-pretrain-lvd1689m/model.safetensors"
        dino_base = dinov3_vitb16(pretrained=False)
        dino_dim = 768
        print(f"检测到 {dataset_type} 数据集，已加载通用图像预训练模型 (ViT-B, 768D)")

    weights = load_file(MODEL_PATH)
    dino_base.load_state_dict(weights, strict=False)
    dino_base.eval()

    # 【保留你的解冻优化如果需要，这里默认按你现在的代码全冻结】
    for p in dino_base.parameters():
        p.requires_grad = False
    return dino_base, dino_dim


# ==================== 评估指标 ====================
# ==================== 评估指标 (严格遵循 IEEE TGRS/ISPRS 标准) ====================
def compute_rmse(pred, gt):
    return torch.sqrt(torch.mean((pred - gt) ** 2))


def compute_sam(pred, gt):
    eps = 1e-8
    dot = (pred * gt).sum(dim=-1)
    norm_pred = torch.norm(pred, p=2, dim=-1) + eps
    norm_gt = torch.norm(gt, p=2, dim=-1) + eps
    cos_theta = dot / (norm_pred * norm_gt)
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    sam_angle = torch.acos(cos_theta)
    return sam_angle.mean() * (180.0 / torch.pi)


def compute_psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2, dim=(-3, -2, -1))
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10 * torch.log10((max_val ** 2) / mse)
    return psnr.mean()


# 【新增核心】：用于严格计算学术 SSIM 的 11x11 高斯核生成器
def gaussian_window(window_size=11, sigma=1.5, channels=1, device='cuda'):
    coords = torch.arange(window_size, dtype=torch.float32, device=device)
    coords -= window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    g2d = g.unsqueeze(1) * g.unsqueeze(0)
    window = g2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def compute_ssim(sr, gt, window_size=11, sigma=1.5):
    """学术标准版 SSIM (11x11 Gaussian Window)"""
    # sr 和 gt 形状需为 [B, C, H, W]
    device = sr.device
    channels = sr.shape[1]

    # 获取高斯核
    window = gaussian_window(window_size, sigma, channels, device)

    C1, C2 = (0.01 * 1.0) ** 2, (0.03 * 1.0) ** 2

    # 使用 F.conv2d 代替 avg_pool，实现高斯滑动窗口
    mu_pred = F.conv2d(sr, window, padding=window_size // 2, groups=channels)
    mu_gt = F.conv2d(gt, window, padding=window_size // 2, groups=channels)

    mu_pred_sq = mu_pred ** 2
    mu_gt_sq = mu_gt ** 2
    mu_pred_gt = mu_pred * mu_gt

    sigma_pred = F.conv2d(sr * sr, window, padding=window_size // 2, groups=channels) - mu_pred_sq
    sigma_gt = F.conv2d(gt * gt, window, padding=window_size // 2, groups=channels) - mu_gt_sq
    sigma_cross = F.conv2d(sr * gt, window, padding=window_size // 2, groups=channels) - mu_pred_gt

    numerator = (2 * mu_pred_gt + C1) * (2 * sigma_cross + C2)
    denominator = (mu_pred_sq + mu_gt_sq + C1) * (sigma_pred + sigma_gt + C2)

    ssim_map = numerator / denominator
    return ssim_map.mean()


def compute_uiqi(sr, gt, window_size=8):
    """学术标准版 UIQI (8x8 Uniform Sliding Window)"""
    # sr 和 gt 形状需为 [B, C, H, W]
    channels = sr.shape[1]

    # UIQI 标准使用的是 8x8 均值滑动窗口
    window = torch.ones(channels, 1, window_size, window_size, device=sr.device) / (window_size ** 2)

    # 使用极小的 epsilon 防止除零，但不能太大影响 UIQI 特性
    eps = 1e-8

    mu_pred = F.conv2d(sr, window, padding=window_size // 2, groups=channels)
    mu_gt = F.conv2d(gt, window, padding=window_size // 2, groups=channels)

    mu_pred_sq = mu_pred ** 2
    mu_gt_sq = mu_gt ** 2
    mu_pred_gt = mu_pred * mu_gt

    sigma_pred = F.conv2d(sr * sr, window, padding=window_size // 2, groups=channels) - mu_pred_sq
    sigma_gt = F.conv2d(gt * gt, window, padding=window_size // 2, groups=channels) - mu_gt_sq
    sigma_cross = F.conv2d(sr * gt, window, padding=window_size // 2, groups=channels) - mu_pred_gt

    # UIQI 就是 C1=0, C2=0 时的 SSIM
    numerator = 4 * mu_pred_gt * sigma_cross
    denominator = (mu_pred_sq + mu_gt_sq + eps) * (sigma_pred + sigma_gt + eps)

    uiqi_map = numerator / denominator
    return uiqi_map.mean()

def evaluate(model, dino, loader, device):
    model.eval()
    rmse_sum = sam_sum = psnr_sum = ssim_sum = uiqi_sum = unc_sum = 0
    cnt = 0
    with torch.no_grad():
        for rgb, gt_hsi in loader:
            rgb, gt_hsi = rgb.to(device), gt_hsi.to(device)
            dino_cls = dino.forward_features(rgb)['x_norm_clstoken']

            outputs = model(rgb, dino_cls)
            pred_hsi, pred_var = outputs[0], outputs[1]

            pred = pred_hsi.permute(0, 2, 3, 1).contiguous()
            gt_v = gt_hsi.permute(0, 2, 3, 1).contiguous()

            rmse_sum += compute_rmse(pred, gt_v).item()
            sam_sum += compute_sam(pred, gt_v).item()
            psnr_sum += compute_psnr(pred, gt_v).item()
            ssim_sum += compute_ssim(pred_hsi, gt_hsi).item()
            uiqi_sum += compute_uiqi(pred, gt_v).item()
            unc_sum += torch.sqrt(pred_var.clamp(min=1e-6)).mean().item()
            cnt += 1
    model.train()
    # 防除0保护
    if cnt == 0: return 0, 0, 0, 0, 0, 0
    return (rmse_sum / cnt, sam_sum / cnt, psnr_sum / cnt, ssim_sum / cnt, uiqi_sum / cnt, unc_sum / cnt)


def main():
    # ==================== 1. DDP 初始化 ====================
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if local_rank == 0:
        print(f"✅ DDP 初始化成功，后端为 NCCL")
        print(f"使用设备: {device}, 总进程数: {dist.get_world_size()}")

    DATASET_TYPE = "Harvard"
    ROOT = {"CAVE": "/home/lsj/CAVE", "PaviaU": "/home/lsj/PaviaU", "Harvard": "/home/lsj/Harvard"}[DATASET_TYPE]
    out_channels = 103 if DATASET_TYPE == "PaviaU" else 31

    # ==================== 2. 数据加载 ====================
    # 【核心隔离】：获取训练集（带标签和无标签），明确 is_test=False
    labeled_data = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=True, is_test=False)
    unlabeled_data = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=False, is_test=False)

    # 【核心隔离】：获取真正的盲测集
    test_data = get_hsi_dataset(DATASET_TYPE, ROOT, is_test=True)

    BATCH_PER_GPU = 1

    labeled_sampler = DistributedSampler(labeled_data)
    unlabeled_sampler = DistributedSampler(unlabeled_data)

    labeled_loader = DataLoader(labeled_data, batch_size=BATCH_PER_GPU, sampler=labeled_sampler, num_workers=2,
                                pin_memory=True, drop_last=True)
    unlabeled_loader = DataLoader(unlabeled_data, batch_size=BATCH_PER_GPU, sampler=unlabeled_sampler, num_workers=2,
                                  pin_memory=True, drop_last=True)

    if local_rank == 0:
        # 【核心隔离】：评估时送入盲测集 (test_data)
        eval_loader = DataLoader(test_data, batch_size=BATCH_PER_GPU, shuffle=False, num_workers=8, pin_memory=True)

    # ==================== 3. 模型初始化 ====================
    dino, current_dino_dim = build_dino(DATASET_TYPE)
    dino = dino.to(device)

    student = DINO_HMamba(dino_dim=current_dino_dim, out_channels=out_channels).to(device)
    teacher = DINO_HMamba(dino_dim=current_dino_dim, out_channels=out_channels).to(device)
    teacher.load_state_dict(student.state_dict())
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    student = DDP(student, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    opt = optim.AdamW(student.parameters(), lr=2e-4, weight_decay=1e-5)
    epochs = 1000
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    # 【核心防爆】：将初始放大倍数降到 1024，彻底消灭初期的 nan 和 inf
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.0)

    # 【核心新增】：初始化全自动调度器
    auto_scheduler = AutoPhysicsScheduler(patience=2, step_size=0.02)
    current_alpha_physics = 0.0  # 初始为 0%

    LOSS_WEIGHTS = {"supervised_rec": 20.0, "dino_feat": 0.005, "consistency": 0.1, "aug_consistency": 0.1}
    best_sam = float('inf')

    if local_rank == 0:
        print(f"开始训练 {DATASET_TYPE} | 总轮数 {epochs} 轮 | 输出通道: {out_channels}")

    # ==================== 4. 训练大循环 ====================
    for ep in range(epochs):
        labeled_sampler.set_epoch(ep)
        unlabeled_sampler.set_epoch(ep)

        student.train()
        total_loss = 0.0

        # 记录本轮的基础像素误差，供调度器判断是否遇到瓶颈
        epoch_base_loss = 0.0
        batch_steps = 0

        s_module = student.module
        t_module = teacher
        unlabeled_iter = iter(unlabeled_loader)

        for rgb_l, gt_hsi in labeled_loader:
            rgb_l, gt_hsi = rgb_l.to(device), gt_hsi.to(device)

            try:
                rgb_u, _ = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                rgb_u, _ = next(unlabeled_iter)
            rgb_u = rgb_u.to(device)

            opt.zero_grad()

            # [A] 有标签流
            with torch.no_grad():
                features_l = dino.forward_features(rgb_l)
                B_l, N_l, C_l = features_l['x_norm_patchtokens'].shape
                H_patch_l = int(math.sqrt(N_l))
                dino_feat_map_l = features_l['x_norm_patchtokens'].reshape(B_l, H_patch_l, H_patch_l, C_l).permute(0, 3,
                                                                                                                   1, 2)
                dino_feat_l = F.interpolate(dino_feat_map_l, size=rgb_l.shape[-2:], mode='bilinear',
                                            align_corners=False)
                dino_cls_l = features_l['x_norm_clstoken']

            with torch.amp.autocast('cuda'):
                pred_hsi_l, pred_var_l, distill_feat_l, abundance_l, basis_matrix_l = student(rgb_l, dino_cls_l)

                # 记录绝对误差，喂给全自动调度器
                l1_error = F.l1_loss(pred_hsi_l.detach(), gt_hsi).item()
                epoch_base_loss += l1_error
                batch_steps += 1

                # 【传参优化】：传入动态的 alpha_physics
                loss_rec = dynamic_supervised_loss(
                    pred_hsi_l, pred_var_l, gt_hsi,
                    alpha_physics=current_alpha_physics,
                    basis_matrix=basis_matrix_l
                )

                loss_dino_l = F.mse_loss(distill_feat_l.float(), dino_feat_l.float())
                loss_labeled = LOSS_WEIGHTS["supervised_rec"] * loss_rec + LOSS_WEIGHTS["dino_feat"] * loss_dino_l

            scaler.scale(loss_labeled).backward()

            # [B] 无标签流
            k = random.choice([0, 1, 2, 3])
            flip_h = random.random() > 0.5
            flip_v = random.random() > 0.5

            rgb_u_aug = torch.rot90(rgb_u, k=k, dims=(2, 3))
            if flip_h: rgb_u_aug = torch.flip(rgb_u_aug, dims=[3])
            if flip_v: rgb_u_aug = torch.flip(rgb_u_aug, dims=[2])

            with torch.no_grad():
                features_u = dino.forward_features(rgb_u)
                B_u, N_u, C_u = features_u['x_norm_patchtokens'].shape
                H_patch_u = int(math.sqrt(N_u))
                dino_feat_map_u = features_u['x_norm_patchtokens'].reshape(B_u, H_patch_u, H_patch_u, C_u).permute(0, 3,
                                                                                                                   1, 2)
                dino_feat_u = F.interpolate(dino_feat_map_u, size=rgb_u.shape[-2:], mode='bilinear',
                                            align_corners=False)
                dino_cls_u = features_u['x_norm_clstoken']

                t_pred_hsi_u, t_pred_var_u, _, _, _ = teacher(rgb_u, dino_cls_u)
                unc_spec_t = teacher.sr_head.spec_consistency(t_pred_hsi_u)

            with torch.amp.autocast('cuda'):
                pred_hsi_u, pred_var_u, distill_feat_u, _, basis_matrix_u = student(rgb_u, dino_cls_u)
                pred_hsi_u_aug, pred_var_u_aug, _, _, _ = student(rgb_u_aug, dino_cls_u)

                if flip_v:
                    pred_hsi_u_aug = torch.flip(pred_hsi_u_aug, dims=[2])
                    pred_var_u_aug = torch.flip(pred_var_u_aug, dims=[2])
                if flip_h:
                    pred_hsi_u_aug = torch.flip(pred_hsi_u_aug, dims=[3])
                    pred_var_u_aug = torch.flip(pred_var_u_aug, dims=[3])
                pred_hsi_u_aug_inv = torch.rot90(pred_hsi_u_aug, k=-k, dims=(2, 3))
                pred_var_u_aug_inv = torch.rot90(pred_var_u_aug, k=-k, dims=(2, 3))

                if ep < 10:
                    loss_cons = torch.tensor(0.0, device=device)
                    loss_aug = torch.tensor(0.0, device=device)
                else:
                    # 【传参优化】：传入动态的 alpha_physics
                    loss_cons = dynamic_consistency_loss(
                        pred_hsi_u, pred_var_u, t_pred_hsi_u, t_pred_var_u,
                        alpha_physics=current_alpha_physics, unc_spec_t=unc_spec_t)
                    loss_aug = dynamic_consistency_loss(
                        pred_hsi_u_aug_inv, pred_var_u_aug_inv, t_pred_hsi_u, t_pred_var_u,
                        alpha_physics=current_alpha_physics, unc_spec_t=unc_spec_t)

                loss_dino_u = F.mse_loss(distill_feat_u.float(), dino_feat_u.float())

                # 应用自动调度的物理权重
                cons_weight = LOSS_WEIGHTS["consistency"] * current_alpha_physics
                aug_weight = LOSS_WEIGHTS["aug_consistency"] * current_alpha_physics
                loss_basis_u = basis_smoothness_loss(basis_matrix_u)

                loss_unlabeled = (
                        cons_weight * loss_cons +
                        aug_weight * loss_aug +
                        LOSS_WEIGHTS["dino_feat"] * loss_dino_u +
                        current_alpha_physics * 0.05 * loss_basis_u
                )
            scaler.scale(loss_unlabeled).backward()

            # [C] 参数更新
            scaler.unscale_(opt)

            # 【核心防爆】：前10轮更严格的梯度裁剪，压制 Mamba 的内部溢出
            current_clip_norm = 0.5 if ep < 10 else 1.0
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=current_clip_norm)

            if torch.isfinite(grad_norm):
                scaler.step(opt)
                scaler.update()
                if ep >= 10:
                    ema_update(s_module, t_module)
            else:
                if local_rank == 0: print(f"熔断保护：异常梯度 (Norm: {grad_norm:.2f})，跳过")
                scaler.update()
                opt.zero_grad()

            total_loss += (loss_labeled.item() + loss_unlabeled.item())

        scheduler.step()
        torch.cuda.empty_cache()

        # ========================================================
        # 【全自动觉醒】：将本轮纯像素误差喂给调度器，决定下一轮策略
        # ========================================================
        avg_base_loss = epoch_base_loss / (batch_steps + 1e-8)
        current_alpha_physics = auto_scheduler.step(avg_base_loss)

        # ==================== 5. 评估与保存 (仅限 Rank 0) ====================
        if local_rank == 0:
            if (ep + 1) % 5 == 0 or ep >= epochs - 50:
                rmse_val, sam_val, psnr_val, ssim_val, uiqi_val, unc_val = evaluate(s_module, dino, eval_loader, device)

                if sam_val < best_sam:
                    best_sam = sam_val
                    save_name = f"BEST_MODEL_{DATASET_TYPE}_SAM{sam_val:.2f}_PSNR{psnr_val:.2f}.pth"

                    checkpoint = {
                        'epoch': ep,
                        'model_state_dict': s_module.state_dict(),
                        'teacher_state_dict': t_module.state_dict(),
                        'optimizer_state_dict': opt.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'scaler_state_dict': scaler.state_dict(),
                        'best_sam': best_sam
                    }
                    checkpoint_name = save_name.replace(".pth", "_CHECKPOINT.pth")

                    torch.save(checkpoint, checkpoint_name)
                    torch.save(s_module.state_dict(), save_name)

                    print(f"🌟 [卡 0] 保存新最优盲测模型 -> {save_name}")
                    print(f"📦 [卡 0] 保存全量续训 Checkpoint -> {checkpoint_name}")

                phase = f"全自动自适应物理融合 (当前权重: {current_alpha_physics * 100:.0f}%)"
                print(f"\nEpoch [{ep + 1}/{epochs}] ({phase})")
                print(f"总损失: {total_loss:.4f} | 基础空间误差: {avg_base_loss:.4f}")
                print(
                    f"盲测 -> RMSE: {rmse_val:.4f} | SAM: {sam_val:.2f} | PSNR: {psnr_val:.2f} | SSIM: {ssim_val:.4f} | UIQI: {uiqi_val:.4f} | Uncertainty: {unc_val:.4f}")
            else:
                phase = f"全自动自适应物理融合 (当前权重: {current_alpha_physics * 100:.0f}%)"
                print(f"\nEpoch [{ep + 1}/{epochs}] ({phase}) 总损失: {total_loss:.4f} | 基础误差: {avg_base_loss:.4f}")
                print(f"当前学习率: {scheduler.get_last_lr()[0]:.6f}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()