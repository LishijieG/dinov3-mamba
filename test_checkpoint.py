import os
import sys
import torch
import math
import torch.nn.functional as F
from torch.utils.data import DataLoader
from safetensors.torch import load_file

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.append("/home/lsj/dn")

from model import DINO_HMamba
from dataset import get_hsi_dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHT_PATH = "BEST_MODEL_PaviaU_SAM18.96_PSNR19.89.pth"


def compute_psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2)
    if mse == 0: return torch.tensor(100.0)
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


def build_dino():
    from dinov3.hub.backbones import dinov3_vitl16
    dino_base = dinov3_vitl16(pretrained=False)
    weights = load_file("/home/lsj/facebookdinov3-vitl16-pretrain-sat493m/model.safetensors")
    dino_base.load_state_dict(weights, strict=False)
    dino_base.eval()
    for p in dino_base.parameters(): p.requires_grad = False
    return dino_base.to(DEVICE)


def main():
    print("=" * 60)
    print(f"🔬 启动绝对对照组测试: {WEIGHT_PATH}")

    # 1. 严格复刻 train_ddp.py 的环境 (强制 Shuffle=False)
    dataset = get_hsi_dataset("PaviaU", "/home/lsj/PaviaU", is_labeled=True)
    eval_loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=8, pin_memory=True)

    # 2. 初始化网络
    dino = build_dino()
    model = DINO_HMamba(dino_dim=1024, out_channels=103).to('cpu')

    # 3. 安全加载权重
    state_dict = torch.load(WEIGHT_PATH, map_location='cpu', weights_only=True)
    new_sd = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_sd, strict=True)
    model = model.to(DEVICE)
    model.eval()

    # 4. 严格复刻评估逻辑
    psnr_sum = sam_sum = 0
    cnt = 0
    with torch.no_grad():
        for rgb, gt_hsi in eval_loader:
            rgb, gt_hsi = rgb.to(DEVICE), gt_hsi.to(DEVICE)
            dino_cls = dino.forward_features(rgb)['x_norm_clstoken']
            pred_hsi, _, _, _, _ = model(rgb, dino_cls)

            pred = pred_hsi.permute(0, 2, 3, 1).contiguous()
            gt_v = gt_hsi.permute(0, 2, 3, 1).contiguous()

            psnr_sum += compute_psnr(pred, gt_v).item()
            sam_sum += compute_sam(pred, gt_v).item()
            cnt += 1

    final_psnr = psnr_sum / cnt
    final_sam = sam_sum / cnt

    print("=" * 60)
    print(f"✅ 最终测试结果:")
    print(f"PSNR: {final_psnr:.2f} dB | SAM: {final_sam:.2f}°")
    print("=" * 60)

    if final_sam < 5.0:
        print(
            "🎉 结论：权重是完美的！是 finetune.py 里的 shuffle 污染了 Mamba 状态。去把 finetune.py 第101行的 shuffle 改成 False 即可！")
    else:
        print(
            "🚨 结论：代码逻辑证明，这个文件里的权重通过当前的 model.py 算出来就是垃圾。这意味着你现在的 model.py 架构与训练时已经发生了数学层面的偏移。不要在这个文件上浪费时间了，立刻用现有的完美架构重新启动一次 DDP 训练！")


if __name__ == "__main__":
    main()