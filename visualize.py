import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.nn.functional as F
from PIL import Image

from model import DINO_HMamba
from dataset import CAVEDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "BEST_MODEL.pth"
DATA_ROOT = "/home/lsj/CAVE"
SAVE_DIR = "compare_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================
# 论文标准伪彩色合成（CAVE 官方）
# ==========================
def hsi_to_pseudo_color(hsi):
    r = hsi[..., 29]
    g = hsi[..., 12]
    b = hsi[..., 4]

    def norm(x):
        x = np.clip(x, np.percentile(x, 2), np.percentile(x, 98))
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        return x

    r = norm(r)
    g = norm(g)
    b = norm(b)
    return np.stack([r, g, b], axis=-1)

# ==========================
# MSE 误差热力图
# ==========================
def get_mse_heatmap(pred, gt):
    mse = np.mean((pred - gt) ** 2, axis=-1)
    return mse

# ==========================
# 数据集（完全正确版）
# ==========================
class TestCAVEDataset(CAVEDataset):
    def __getitem__(self, idx):
        scene_name = self.scenes[idx]
        scene_dir = os.path.join(self.root, scene_name, scene_name)

        rgb_path = os.path.join(scene_dir, f"{scene_name.split('_ms')[0]}_RGB.bmp")
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        lr_rgb = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        lr_rgb = F.interpolate(lr_rgb.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False).squeeze(0)

        hsi = []
        for b in range(1, 32):
            p = os.path.join(scene_dir, f"{scene_name}_{b:02d}.png")
            hsi.append(np.array(Image.open(p).convert("L")) / 255.0)
        hr_hsi = torch.from_numpy(np.stack(hsi, axis=-1)).permute(2, 0, 1).float()

        return lr_rgb, hr_hsi

# ==========================
# 可视化主函数（无任何错误）
# ==========================
@torch.no_grad()
def visualize():
    dataset = TestCAVEDataset(DATA_ROOT, is_labeled=True, scale=4)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = DINO_HMamba(dino_dim=1024).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    for idx, (lr_rgb, gt_hsi) in enumerate(loader):
        lr_rgb = lr_rgb.to(DEVICE)
        gt_hsi = gt_hsi.to(DEVICE)

        sr_hsi, _, _ = model(lr_rgb)
        sr_hsi = F.interpolate(sr_hsi, size=gt_hsi.shape[2:], mode="bilinear", align_corners=False)

        # 转 numpy 正确版本
        lr = lr_rgb[0].permute(1, 2, 0).cpu().numpy()
        gt = gt_hsi[0].permute(1, 2, 0).cpu().numpy()
        pred = sr_hsi[0].permute(1, 2, 0).cpu().numpy()

        gt_rgb = hsi_to_pseudo_color(gt)
        pred_rgb = hsi_to_pseudo_color(pred)
        mse_map = get_mse_heatmap(pred, gt)

        plt.figure(figsize=(24, 10), dpi=120)

        plt.subplot(2, 3, 1)
        plt.imshow(lr)
        plt.title("Input LR RGB", fontsize=16, weight='bold')
        plt.axis("off")

        plt.subplot(2, 3, 2)
        plt.imshow(gt_rgb)
        plt.title("GT HSI", fontsize=16, weight='bold')
        plt.axis("off")

        plt.subplot(2, 3, 3)
        plt.imshow(pred_rgb)
        plt.title("Ours", fontsize=16, weight='bold')
        plt.axis("off")

        plt.subplot(2, 3, 6)
        im = plt.imshow(mse_map, cmap='jet')
        plt.title("MSE Error", fontsize=16, weight='bold')
        plt.axis("off")
        plt.colorbar(im, fraction=0.046, pad=0.04)

        plt.tight_layout()
        save_path = os.path.join(SAVE_DIR, f"result_{idx+1:02d}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=200)
        plt.close()
        print(f"✅ 保存成功：{save_path}")

if __name__ == "__main__":
    visualize()