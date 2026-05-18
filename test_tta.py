import os
import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
from safetensors.torch import load_file

# 从你的项目库中导入组件
from model import DINO_HMamba
from dataset import get_hsi_dataset
from losses import consistency_loss_nll

# ==================== 配置 ====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "BEST_MODEL_PaviaU_PROB.pth"  # 替换为你跑出来的最优权重
DATASET_TYPE = "PaviaU"
ROOT = "/home/lsj/CAVE" if DATASET_TYPE == "CAVE" else "/home/lsj/PaviaU"
TTA_STEPS = 5  # 现场自学的次数
TTA_LR = 1e-4  # TTA学习率（比训练稍大一点，为了快速适应）


# ==================== 指标计算 ====================
def compute_psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-8))


def compute_sam(pred, gt):
    eps = 1e-8
    dot = (pred * gt).sum(dim=-1)
    norm_pred = torch.sqrt(torch.sum(pred ** 2, dim=-1) + eps)
    norm_gt = torch.sqrt(torch.sum(gt ** 2, dim=-1) + eps)
    cos = dot / (norm_pred * norm_gt + eps)
    cos = torch.clamp(cos, -1.0, 1.0)
    sam = torch.acos(cos).mean()
    return sam * (180.0 / math.pi)


# ==================== DINOv3 加载 ====================
def build_dino(dataset_type):
    if dataset_type == "PaviaU":
        from dinov3.hub.backbones import dinov3_vitl16
        MODEL_PATH_DINO = "/home/lsj/facebookdinov3-vitl16-pretrain-sat493m/model.safetensors"
        dino_base = dinov3_vitl16(pretrained=False)
        dino_dim = 1024
    else:
        from dinov3.hub.backbones import dinov3_vitb16
        MODEL_PATH_DINO = "/home/lsj/facebookdinov3-vitb16-pretrain-lvd1689m/model.safetensors"
        dino_base = dinov3_vitb16(pretrained=False)
        dino_dim = 768

    weights = load_file(MODEL_PATH_DINO)
    dino_base.load_state_dict(weights, strict=False)
    dino_base.eval()
    for p in dino_base.parameters():
        p.requires_grad = False
    return dino_base, dino_dim


# ==================== TTA 评估主程序 ====================
@torch.no_grad()  # DINO特征提取不需要梯度
def extract_dino_features(dino, rgb):
    dino_m = dino.module if hasattr(dino, 'module') else dino
    features = dino_m.forward_features(rgb)
    return features['x_norm_clstoken']


def evaluate_with_tta():
    print(f"🚀 初始化 TTA 测试流程 ({DATASET_TYPE})...")

    # 1. 加载数据
    dataset = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    out_channels = 103 if DATASET_TYPE == "PaviaU" else (31 if DATASET_TYPE == "CAVE" else 42)

    # 2. 加载 DINO 和 Teacher 模型
    dino, dino_dim = build_dino(DATASET_TYPE)
    dino = dino.to(DEVICE)

    teacher_model = DINO_HMamba(dino_dim=dino_dim, out_channels=out_channels).to(DEVICE)
    teacher_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    teacher_model.eval()  # 老师永远不更新

    total_psnr_base, total_psnr_tta = 0.0, 0.0
    total_sam_base, total_sam_tta = 0.0, 0.0
    valid_count = 0

    print("=" * 60)

    for idx, (rgb, gt_hsi) in enumerate(loader):
        rgb, gt_hsi = rgb.to(DEVICE), gt_hsi.to(DEVICE)

        # 提取 DINO 特征
        dino_cls = extract_dino_features(dino, rgb)

        # ================= A. TTA 前的基线预测 =================
        with torch.no_grad():
            t_mean, t_var, _, _, _ = teacher_model(rgb, dino_cls)
            pred_base = t_mean.permute(0, 2, 3, 1).contiguous()
            gt = gt_hsi.permute(0, 2, 3, 1).contiguous()

            psnr_base = compute_psnr(pred_base, gt).item()
            sam_base = compute_sam(pred_base, gt).item()

        print(f"🖼️ 图像 [{idx + 1}/{len(loader)}] | 初始 PSNR: {psnr_base:.2f} dB, SAM: {sam_base:.2f}°")

        # ================= B. TTA 适应过程 =================
        # 【核心】：针对每一张图，克隆一个新的学生，防止知识污染
        student_model = copy.deepcopy(teacher_model)
        student_model.train()  # 学生开启训练模式

        # 筛选需要微调的参数 (Norm层和融合Alpha)
        for name, param in student_model.named_parameters():
            if "norm" in name or "alpha" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        # 注意：只优化 requires_grad=True 的参数
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, student_model.parameters()), lr=TTA_LR)

        # 现场自学
        for step in range(TTA_STEPS):
            # 学生进行预测
            s_mean, s_var, _, _, _ = student_model(rgb, dino_cls)

            # 使用带有不确定性掩码的一致性损失（过滤老师的瞎猜部分）
            loss = consistency_loss_nll(s_mean, s_var, t_mean.detach(), t_var.detach())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            print(f"   ↳ 适应步数 {step + 1}/{TTA_STEPS} | 一致性损失: {loss.item():.4f}")

        # ================= C. TTA 后的最终预测 =================
        student_model.eval()
        with torch.no_grad():
            final_mean, _, _, _, _ = student_model(rgb, dino_cls)
            pred_tta = final_mean.permute(0, 2, 3, 1).contiguous()

            psnr_tta = compute_psnr(pred_tta, gt).item()
            sam_tta = compute_sam(pred_tta, gt).item()

        # 计算提升幅度
        psnr_gain = psnr_tta - psnr_base
        sam_gain = sam_base - sam_tta  # SAM越小越好

        print(
            f"✅ TTA 完成! 最终 PSNR: {psnr_tta:.2f} dB (提升 {psnr_gain:+.2f} dB), 最终 SAM: {sam_tta:.2f}° (改善 {sam_gain:+.2f}°)")
        print("-" * 60)

        total_psnr_base += psnr_base
        total_psnr_tta += psnr_tta
        total_sam_base += sam_base
        total_sam_tta += sam_tta
        valid_count += 1

    # ================= 汇总报告 =================
    print("\n" + "=" * 60)
    print("🏆 测试期自适应 (TTA) 全局总结")
    print("=" * 60)
    print(f"TTA 前平均 PSNR: {total_psnr_base / valid_count:.2f} dB  |  平均 SAM: {total_sam_base / valid_count:.2f}°")
    print(f"TTA 后平均 PSNR: {total_psnr_tta / valid_count:.2f} dB  |  平均 SAM: {total_sam_tta / valid_count:.2f}°")
    print(f"🚀 整体 PSNR 提升: {+(total_psnr_tta - total_psnr_base) / valid_count:.2f} dB")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_with_tta()