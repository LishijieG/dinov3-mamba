import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import math
import argparse
from safetensors.torch import load_file
from tqdm import tqdm

# 导入项目组件
from model import DINO_HMamba
from dataset import get_hsi_dataset


# ==================== 1. 核心评估指标 ====================
def compute_rmse(pred, gt):
    return torch.sqrt(torch.mean((pred - gt) ** 2))


def compute_sam(pred, gt):
    """光谱角映射 (越小越好)"""
    eps = 1e-8
    dot = (pred * gt).sum(dim=-1)
    norm_pred = torch.sqrt(torch.sum(pred ** 2, dim=-1) + eps)
    norm_gt = torch.sqrt(torch.sum(gt ** 2, dim=-1) + eps)
    cos = dot / (norm_pred * norm_gt + eps)
    cos = torch.clamp(cos, -1.0, 1.0)
    sam = torch.acos(cos).mean()
    return sam * (180.0 / math.pi)


def compute_psnr(pred, gt, max_val=1.0):
    """峰值信噪比 (越大越好)"""
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0:
        return torch.tensor(100.0)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-8))


def compute_ssim(sr, gt):
    """结构相似性 (越接近1越好)"""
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
    """通用图像质量指数 (越接近1越好)"""
    mean_p = pred.mean()
    mean_g = gt.mean()
    cov_pg = ((pred - mean_p) * (gt - mean_g)).mean()
    var_p = ((pred - mean_p) ** 2).mean()
    var_g = ((gt - mean_g) ** 2).mean()
    uiqi = (4 * cov_pg * mean_p * mean_g) / ((var_p + var_g) * (mean_p ** 2 + mean_g ** 2) + 1e-8)
    return uiqi


# ==================== 2. DINO 辅助函数 ====================
def build_dino(dataset_type, device):
    if dataset_type == "PaviaU":
        from dinov3.hub.backbones import dinov3_vitl16
        MODEL_PATH = "/home/lsj/facebookdinov3-vitl16-pretrain-sat493m/model.safetensors"
        dino_base = dinov3_vitl16(pretrained=False)
        dino_dim = 1024
    else:
        from dinov3.hub.backbones import dinov3_vitb16
        MODEL_PATH = "/home/lsj/facebookdinov3-vitb16-pretrain-lvd1689m/model.safetensors"
        dino_base = dinov3_vitb16(pretrained=False)
        dino_dim = 768

    weights = load_file(MODEL_PATH)
    dino_base.load_state_dict(weights, strict=False)
    dino_base.to(device)
    dino_base.eval()
    return dino_base, dino_dim


# ==================== 3. 评估主程序 ====================
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📡 正在设备 {device} 上启动评估流程...")

    # 获取通道数
    out_channels = 103 if args.dataset == "PaviaU" else (31 if args.dataset == "CAVE" else 42)

    # 1. 加载 DINO
    dino, dino_dim = build_dino(args.dataset, device)

    # 2. 加载模型
    model = DINO_HMamba(dino_dim=dino_dim, out_channels=out_channels).to(device)

    # 处理 DataParallel 保存的权重键名
    state_dict = torch.load(args.model_path, map_location=device, weights_only=True)
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.eval()

    # 3. 加载测试数据
    test_dataset = get_hsi_dataset(args.dataset, args.data_root, is_labeled=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    # 指标统计
    metrics = {
        "RMSE": [], "SAM": [], "PSNR": [], "SSIM": [], "UIQI": []
    }

    print(f"📊 开始对 {len(test_dataset)} 个样本进行推理评估...")

    with torch.no_grad():
        for rgb, gt_hsi in tqdm(test_loader, desc="Evaluating"):
            rgb, gt_hsi = rgb.to(device), gt_hsi.to(device)

            # 提取 DINO 特征 (与训练逻辑对齐)
            features = dino.forward_features(rgb)
            dino_cls = features['x_norm_clstoken']

            # 模型推理 (修正返回值匹配)
            sr_mean, _, _, _, _ = model(rgb, dino_cls)

            # 维度转换 [B, C, H, W] -> [B, H, W, C]
            pred = sr_mean.permute(0, 2, 3, 1).contiguous()
            gt = gt_hsi.permute(0, 2, 3, 1).contiguous()

            # 计算各项指标
            metrics["RMSE"].append(compute_rmse(pred, gt).item())
            metrics["SAM"].append(compute_sam(pred, gt).item())
            metrics["PSNR"].append(compute_psnr(pred, gt).item())
            metrics["SSIM"].append(compute_ssim(sr_mean, gt_hsi).item())
            metrics["UIQI"].append(compute_uiqi(pred, gt).item())

    # ==================== 4. 输出最终报告 ====================
    print("\n" + "=" * 50)
    print(f"🏆 {args.dataset} 数据集评估报告")
    print("-" * 50)
    for k, v in metrics.items():
        avg_val = np.mean(v)
        std_val = np.std(v)
        unit = "dB" if k == "PSNR" else ("°" if k == "SAM" else "")
        print(f"{k:<6}: {avg_val:.4f} ± {std_val:.4f} {unit}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI Reconstruction Evaluation")
    parser.add_argument("--dataset", type=str, default="PaviaU", help="CAVE, PaviaU, or Harvard")
    parser.add_argument("--data_root", type=str, default="/home/lsj/PaviaU", help="Path to dataset")
    parser.add_argument("--model_path", type=str, default="BEST_MODEL_PaviaU_PROB.pth", help="Path to .pth file")

    args = parser.parse_args()
    main(args)