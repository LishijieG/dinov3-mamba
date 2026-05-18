import os
import sys

# 设置 GPU 和项目路径
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # 确保 cuBLAS 确定性
sys.path.append("/home/lsj/dn")

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import math
from safetensors.torch import load_file

# ==================== 强制确定性 ====================
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.manual_seed(42)
torch.cuda.manual_seed(42)
# ===================================================

# 从你的项目中导入组件
from dataset import get_hsi_dataset
from model import DINO_HMamba

# ==================== 配置区 ====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASET_TYPE = "PaviaU"
ROOT = "/home/lsj/PaviaU"

# 这里填入你用 train_ddp.py 生成的【纯净权重文件】
PRETRAINED_MODEL = "BEST_MODEL_PaviaU_SAM9.64_PSNR24.37.pth"
SAVE_MODEL = "BEST_MODEL_PaviaU_FINETUNED.pth"

BATCH_SIZE = 2
EPOCHS = 30
LR = 5e-6

print("=" * 60)
print(f"启动第二阶段：绝对亮度校准微调 (Dataset: {DATASET_TYPE})")
print("=" * 60)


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


def build_dino(dataset_type):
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
    dino_base.eval()
    for p in dino_base.parameters():
        p.requires_grad = False
    return dino_base, dino_dim


def evaluate(model, dino, loader):
    """
    评估函数：与 train_ddp.py 保持完全一致的评估逻辑
    - batch_size=1
    - shuffle=False
    - num_workers=0（消除多进程随机性）
    """
    model.eval()
    psnr_sum = sam_sum = 0
    cnt = 0
    with torch.no_grad():
        for rgb, gt_hsi in loader:
            rgb, gt_hsi = rgb.to(DEVICE), gt_hsi.to(DEVICE)

            dino_m = dino.module if hasattr(dino, 'module') else dino
            features = dino_m.forward_features(rgb)
            dino_cls = features['x_norm_clstoken']

            pred_hsi, _, _, _, _ = model(rgb, dino_cls)

            pred = pred_hsi.permute(0, 2, 3, 1).contiguous()
            gt_v = gt_hsi.permute(0, 2, 3, 1).contiguous()

            psnr_sum += compute_psnr(pred, gt_v).item()
            sam_sum += compute_sam(pred, gt_v).item()
            cnt += 1

    model.train()
    return psnr_sum / cnt, sam_sum / cnt


def main():
    # ==================== 数据集 ====================
    # 训练用：shuffle=True, batch_size=BATCH_SIZE
    train_dataset = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=True)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=8, pin_memory=True
    )

    # 评估用：shuffle=False, batch_size=1, num_workers=0
    # 与 train_ddp.py 的 eval_loader 配置完全一致
    eval_dataset = get_hsi_dataset(DATASET_TYPE, ROOT, is_labeled=True)
    eval_loader = DataLoader(
        eval_dataset, batch_size=1, shuffle=False,
        num_workers=0, pin_memory=True
    )

    out_channels = 103 if DATASET_TYPE == "PaviaU" else 31

    # ==================== DINO ====================
    dino, dino_dim = build_dino(DATASET_TYPE)
    dino = dino.to(DEVICE)

    # ==================== 模型加载 ====================
    print(f"正在使用 CPU 缓冲安全加载纯净权重: {PRETRAINED_MODEL}")

    model = DINO_HMamba(dino_dim=dino_dim, out_channels=out_channels).to('cpu')

    state_dict = torch.load(PRETRAINED_MODEL, map_location='cpu', weights_only=True)
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(DEVICE)
    print("模型权重已成功注入并转移至 GPU！")

    # ==================== 优化器 ====================
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    best_psnr = 0.0

    # ==================== 初始评估 ====================
    print("=" * 60)
    print("初始评估 (微调前)...")
    # 做 3 次评估，观察 Mamba 非确定性的波动幅度
    psnr_runs, sam_runs = [], []
    for run_i in range(3):
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        init_psnr, init_sam = evaluate(model, dino, eval_loader)
        psnr_runs.append(init_psnr)
        sam_runs.append(init_sam)
        print(f"  第 {run_i+1} 次: PSNR={init_psnr:.2f} dB | SAM={init_sam:.2f}°")

    avg_psnr = sum(psnr_runs) / len(psnr_runs)
    avg_sam = sum(sam_runs) / len(sam_runs)
    psnr_std = (sum((x - avg_psnr)**2 for x in psnr_runs) / len(psnr_runs)) ** 0.5
    print(f"  平均:   PSNR={avg_psnr:.2f}±{psnr_std:.2f} dB | SAM={avg_sam:.2f}°")
    print("=" * 60)

    # ==================== 训练循环 ====================
    for ep in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for rgb, gt_hsi in train_loader:
            rgb, gt_hsi = rgb.to(DEVICE), gt_hsi.to(DEVICE)
            opt.zero_grad()

            with torch.no_grad():
                dino_m = dino.module if hasattr(dino, 'module') else dino
                features = dino_m.forward_features(rgb)
                dino_cls = features['x_norm_clstoken']

            pred_hsi, _, _, _, _ = model(rgb, dino_cls)
            loss = F.l1_loss(pred_hsi, gt_hsi)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            opt.step()
            total_loss += loss.item()

        # 评估（使用独立的 eval_loader）
        val_psnr, val_sam = evaluate(model, dino, eval_loader)

        print(f"Epoch [{ep + 1}/{EPOCHS}] | L1 Loss: {total_loss / len(train_loader):.4f} | "
              f"PSNR: {val_psnr:.2f} dB | SAM: {val_sam:.2f}°")

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), SAVE_MODEL)
            print(f"  保存新最优模型! PSNR: {best_psnr:.2f} dB")


if __name__ == "__main__":
    main()
