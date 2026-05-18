import torch
import random

# ===========================
# 高光谱安全增强
# 绝对不会破坏通道顺序！
# 只在 H,W 维度操作！
# ===========================

def random_horizontal_flip(img):
    # 形状: [B, C, H, W]
    if random.random() > 0.5:
        return torch.flip(img, dims=[3])  # 只翻转 W 维度
    return img

def random_vertical_flip(img):
    if random.random() > 0.5:
        return torch.flip(img, dims=[2])  # 只翻转 H 维度
    return img

def random_rot90(img):
    # 只在 H,W 维度旋转！绝对安全！
    k = random.choice([0, 1, 2, 3])
    return torch.rot90(img, k=k, dims=(2, 3))  # 注意 dims=(2,3) 是 H,W！

# ===========================
# 最终增强组合
# ===========================
def augment_image(img):
    img = random_horizontal_flip(img)
    img = random_vertical_flip(img)
    img = random_rot90(img)
    return img