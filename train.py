import os


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import random
import math
from safetensors.torch import load_file
from losses import supervised_loss_warmup, consistency_loss_nll, joint_consistency_loss
from dataset import get_hsi_dataset
from model import DINO_HMamba, ema_update
import torch.nn.functional as F
from torch.nn import DataParallel
from torch.optim.lr_scheduler import CosineAnnealingLR

print("当前 Python 解释器：", sys.executable)
print("当前工作目录：", os.getcwd())

sys.path.append("/home/lsj/dn")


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
    for p in dino_base.parameters():
        p.requires_grad = False
    return dino_base, dino_dim


def compute_rmse(pred, gt):
    return torch.sqrt(torch.mean((pred - gt) ** 2))


def compute_sam(pred, gt):
    eps = 1e-8
    dot = (pred * gt).sum(dim=-1)
    norm_pred = torch.norm(pred, dim=-1)
    norm_gt = torch.norm(gt, dim=-1)
    cos = dot / (norm_pred * norm_gt + eps)
    cos = torch.clamp(cos, -1.0, 1.0)
    sam = torch.acos(cos).mean()
    return sam * (180.0 / torch.pi)


def compute_psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-8))


def compute_ssim(sr, gt):
    sr = F.interpolate(sr, size=gt.shape[-2:], mode="bilinear", align_corners=False)
    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2
    mu_pred = F.avg_pool2d(sr, 3, 1, 1)
    mu_gt = F.avg_pool2d(gt, 3, 1, 1)
    sigma_pred = F.avg_pool2d(sr ** 2, 3, 1, 1) - mu_pred ** 2
    sigma_gt = F.avg_pool2d(gt ** 2, 3, 1, 1) - mu_gt ** 2
    sigma_cross = F.avg_pool2d(sr * gt, 3, 1, 1) - mu_pred * mu_gt
    ssim_map = ((2 * mu_pred * mu_gt + C1) * (2 * sigma_cross + C2)) / \
               ((mu_pred ** 2 + mu_gt ** 2 + C1) * (sigma_pred + sigma_gt + C2))
    return ssim_map.mean()


def compute_uiqi(pred, gt):
    mean_p = pred.mean()
    mean_g = gt.mean()
    cov_pg = ((pred - mean_p) * (gt - mean_g)).mean()
    var_p = ((pred - mean_p) ** 2).mean()
    var_g = ((gt - mean_g) ** 2).mean()
    uiqi = (4 * cov_pg * mean_p * mean_g) / ((var_p + var_g) * (mean_p ** 2 + mean_g ** 2) + 1e-8)
    return uiqi


def evaluate(model, dino, loader, device):
    model.eval()
    rmse_sum = sam_sum = psnr_sum = ssim_sum = uiqi_sum = 0
    unc_sum = 0
    cnt = 0
    with torch.no_grad():
        for rgb, gt_hsi in loader:
            rgb, gt_hsi = rgb.to(device), gt_hsi.to(device)
            dino_m = dino.module if hasattr(dino, 'module') else dino
            features = dino_m.forward_features(rgb)
            dino_cls = features['x_norm_clstoken']
            pred_hsi, pred_var, _, _, _ = model(rgb, dino_cls)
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
    return (rmse_sum / cnt, sam_sum / cnt, psnr_sum / cnt,
            ssim_sum / cnt, uiqi_sum / cnt, unc_sum / cnt)


def visualize_uncertainty(model, dino, loader, device, epoch, save_dir="uncertainty_maps"):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    with torch.no_grad():
        rgb, gt_hsi = next(iter(loader))
        rgb = rgb.to(device)[:1]
        dino_m = dino.module if hasattr(dino, 'module') else dino
        features = dino_m.forward_features(rgb)
        dino_cls = features['x_norm_clstoken']
        pred_hsi, pred_var, _, _, _ = model(rgb, dino_cls)
        band_unc = torch.sqrt(pred_var.clamp(min=1e-6)).mean(dim=[0, 2, 3]).cpu()
        spatial_unc = torch.sqrt(pred_var.clamp(min=1e-6)).mean(dim=[0, 1]).cpu()
        print(f"\n[Epoch {epoch}] 波段不确定性 (前10): {band_unc[:10].numpy().round(4)}")
        print(f"[Epoch {epoch}] 波段不确定性 (后10): {band_unc[-10:].numpy().round(4)}")
        print(f"[Epoch {epoch}] 空间平均不确定性: {spatial_unc.mean().item():.6f}")
    model.train()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    DATASET_TYPE = "Harvard"
    ROOT = {
        "CAVE": "/home/lsj/CAVE",
        "PaviaU": "/home/lsj/PaviaU",
        "Harvard": "/home/lsj/Harvard"
    }[DATASET_TYPE]

    labeled_data = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=True)
    unlabeled_data = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=False)

    # 获取可用显卡数量，单卡默认 batch_size 为 2
    num_gpus = torch.cuda.device_count()
    print(num_gpus)
    global_batch_size = 1 * num_gpus if num_gpus > 0 else 2
    labeled_loader = DataLoader(labeled_data, batch_size=global_batch_size, shuffle=True, num_workers=12,
                                pin_memory=True)
    unlabeled_loader = DataLoader(unlabeled_data, batch_size=global_batch_size, shuffle=True, num_workers=12,
                                  pin_memory=True)
    if DATASET_TYPE == "CAVE":
        out_channels = 31
    elif DATASET_TYPE == "PaviaU":
        out_channels = 103
    elif DATASET_TYPE == "Harvard":
        out_channels = 42
    else:
        out_channels = 31

    dino, current_dino_dim = build_dino(DATASET_TYPE)
    dino = dino.to(device)
    dino = DataParallel(dino) if torch.cuda.device_count() > 1 else dino

    student = DINO_HMamba(dino_dim=current_dino_dim, out_channels=out_channels).to(device)
    teacher = DINO_HMamba(dino_dim=current_dino_dim, out_channels=out_channels).to(device)

    teacher.load_state_dict(student.state_dict())

    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    if torch.cuda.device_count() > 1:
        student = DataParallel(student)
        teacher = DataParallel(teacher)

    opt = optim.AdamW(student.parameters(), lr=2e-4, weight_decay=1e-5)
    epochs = 500
    scheduler = CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    # 🚀 修改后的正确权重：
    LOSS_WEIGHTS = {
        "supervised_rec": 20.0,  # 【提权】：强迫模型把 90% 的精力放在 HSI 重建上！
        "dino_feat": 0.005,  # 【降权】：DINO只是用来微调丰度图的，绝不能让它的梯度盖过物理基底
        "consistency": 0.1,  # 【降权】：防止师生模型“合谋摆烂”
        "aug_consistency": 0.1
    }

    # 【修复】warmup 轮数
    WARMUP_EPOCHS = 50

    best_sam = float('inf')

    print(f"开始训练 {DATASET_TYPE} | Warmup {WARMUP_EPOCHS} 轮 | 输出通道: {out_channels}")

    for ep in range(epochs):
        student.train()
        total_loss = 0.0

        s_module = student.module if hasattr(student, 'module') else student
        t_module = teacher.module if hasattr(teacher, 'module') else teacher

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

            # ==================== A. 有标签训练流 ====================
            with torch.no_grad():
                dino_m = dino.module if hasattr(dino, 'module') else dino
                features_l = dino_m.forward_features(rgb_l)
                B_l, N_l, C_l = features_l['x_norm_patchtokens'].shape
                H_patch_l = int(math.sqrt(N_l))
                dino_feat_map_l = features_l['x_norm_patchtokens'].reshape(
                    B_l, H_patch_l, H_patch_l, C_l).permute(0, 3, 1, 2)
                dino_feat_l = F.interpolate(dino_feat_map_l, size=rgb_l.shape[-2:],
                                            mode='bilinear', align_corners=False)
                dino_cls_l = features_l['x_norm_clstoken']

            with torch.cuda.amp.autocast():
                pred_hsi_l, pred_var_l, distill_feat_l, abundance_l, basis_l = student(rgb_l, dino_cls_l)

                loss_rec = supervised_loss_warmup(
                    pred_hsi_l, pred_var_l, gt_hsi,
                    epoch=ep, warmup_epochs=WARMUP_EPOCHS
                )

                loss_dino_l = F.mse_loss(distill_feat_l.float(), dino_feat_l.float())

                loss_labeled = (LOSS_WEIGHTS["supervised_rec"] * loss_rec +
                                LOSS_WEIGHTS["dino_feat"] * loss_dino_l)


            scaler.scale(loss_labeled).backward()

            # ==================== B. 无标签训练流 ====================
            k = random.choice([0, 1, 2, 3])
            flip_h = random.random() > 0.5
            flip_v = random.random() > 0.5

            rgb_u_aug = torch.rot90(rgb_u, k=k, dims=(2, 3))
            if flip_h:
                rgb_u_aug = torch.flip(rgb_u_aug, dims=[3])
            if flip_v:
                rgb_u_aug = torch.flip(rgb_u_aug, dims=[2])

            with torch.no_grad():
                features_u = dino_m.forward_features(rgb_u)
                B_u, N_u, C_u = features_u['x_norm_patchtokens'].shape
                H_patch_u = int(math.sqrt(N_u))
                dino_feat_map_u = features_u['x_norm_patchtokens'].reshape(
                    B_u, H_patch_u, H_patch_u, C_u).permute(0, 3, 1, 2)
                dino_feat_u = F.interpolate(dino_feat_map_u, size=rgb_u.shape[-2:],
                                            mode='bilinear', align_corners=False)
                dino_cls_u = features_u['x_norm_clstoken']

                t_pred_hsi_u, t_pred_var_u, _, _, _ = teacher(rgb_u, dino_cls_u)

            with torch.cuda.amp.autocast():
                pred_hsi_u, pred_var_u, distill_feat_u, _, _ = student(rgb_u, dino_cls_u)
                pred_hsi_u_aug, pred_var_u_aug, _, _, _ = student(rgb_u_aug, dino_cls_u)

                if flip_v:
                    pred_hsi_u_aug = torch.flip(pred_hsi_u_aug, dims=[2])
                    pred_var_u_aug = torch.flip(pred_var_u_aug, dims=[2])
                if flip_h:
                    pred_hsi_u_aug = torch.flip(pred_hsi_u_aug, dims=[3])
                    pred_var_u_aug = torch.flip(pred_var_u_aug, dims=[3])
                pred_hsi_u_aug_inv = torch.rot90(pred_hsi_u_aug, k=-k, dims=(2, 3))
                pred_var_u_aug_inv = torch.rot90(pred_var_u_aug, k=-k, dims=(2, 3))

                # 【全局重构：合理化 Warmup 阶段的无标签学习】
                # 【全局重构：合理化 Warmup 阶段的无标签学习】
                if ep < WARMUP_EPOCHS:
                    if ep < 10:
                        loss_cons = torch.tensor(0.0, device=device)
                        loss_aug = torch.tensor(0.0, device=device)
                    else:
                        # 【修复】：加上 .float()
                        loss_cons = F.mse_loss(pred_hsi_u.float(), t_pred_hsi_u.detach().float())
                        loss_aug = F.mse_loss(pred_hsi_u_aug_inv.float(), t_pred_hsi_u.detach().float())
                else:
                    # NLL 阶段
                    progress = (ep - WARMUP_EPOCHS) / (epochs - WARMUP_EPOCHS)
                    # 阈值从 1.0 (极严) 平滑过渡到 2.5 (宽松)
                    dyn_ratio = 1.0 + 1.5 * (1.0 - math.cos(math.pi * progress)) / 2.0

                    loss_cons = consistency_loss_nll(
                        pred_hsi_u, pred_var_u, t_pred_hsi_u, t_pred_var_u, threshold_ratio=dyn_ratio)
                    loss_aug = consistency_loss_nll(
                        pred_hsi_u_aug_inv, pred_var_u_aug_inv, t_pred_hsi_u, t_pred_var_u, threshold_ratio=dyn_ratio)

                loss_dino_u = F.mse_loss(distill_feat_u.float(), dino_feat_u.float())

                # ✅ 【修复】：权重预热必须放在使用它的前面！
                cons_weight = LOSS_WEIGHTS["consistency"] * min(1.0, ep / WARMUP_EPOCHS)
                aug_weight = LOSS_WEIGHTS["aug_consistency"] * min(1.0, ep / WARMUP_EPOCHS)

                # ✅ 然后再计算无标签总损失
                loss_unlabeled = (cons_weight * loss_cons +
                                  aug_weight * loss_aug +
                                  LOSS_WEIGHTS["dino_feat"] * loss_dino_u)

                # 下面接着反向传播
            scaler.scale(loss_unlabeled).backward()

            # ==================== C. 参数更新 ====================
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)

            if torch.isfinite(grad_norm):
                scaler.step(opt)
                scaler.update()
                if ep >= 10:
                    ema_update(s_module, t_module)
            else:
                print(f"熔断保护：异常梯度 (Norm: {grad_norm:.2f})，跳过")
                scaler.update()
                opt.zero_grad()

            total_loss += (loss_labeled.item() + loss_unlabeled.item())

        scheduler.step()

        # ==================== 评估 ====================
        if (ep + 1) % 5 == 0 or ep >= epochs - 50:
            rmse_val, sam_val, psnr_val, ssim_val, uiqi_val, unc_val = evaluate(
                student, dino, labeled_loader, device)

            if sam_val < best_sam:
                best_sam = sam_val
                # 把 SAM 和 PSNR 写进文件名！再也不会被覆盖了！
                save_name = f"BEST_MODEL_{DATASET_TYPE}_SAM{sam_val:.2f}_PSNR{psnr_val:.2f}.pth"
                torch.save(s_module.state_dict(), save_name)
                print(f"🌟 保存新最优模型 -> {save_name}")
            phase = "MSE阶段" if ep < WARMUP_EPOCHS else "NLL阶段"
            print(f"\nEpoch [{ep + 1}/{epochs}] ({phase})")
            print(f"总损失: {total_loss:.4f}")
            print(f"RMSE: {rmse_val:.4f} | SAM: {sam_val:.2f} | PSNR: {psnr_val:.2f} | "
                  f"SSIM: {ssim_val:.4f} | UIQI: {uiqi_val:.4f} | Uncertainty: {unc_val:.4f}")

            if (ep + 1) % 50 == 0:
                visualize_uncertainty(student, dino, labeled_loader, device, ep + 1)
        else:
            phase = "MSE阶段" if ep < WARMUP_EPOCHS else "NLL阶段"
            print(f"\nEpoch [{ep + 1}/{epochs}] ({phase}) 总损失: {total_loss:.4f}")

        print(f"当前学习率: {scheduler.get_last_lr()[0]:.6f}")