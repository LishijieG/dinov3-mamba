import torch
import numpy as np
import math

def rmse(img1, img2):
    return torch.sqrt(torch.mean((img1 - img2) ** 2))

def sam(img1, img2):
    H, W, C = img1.shape
    sam_sum = 0.0
    for i in range(H):
        for j in range(W):
            v1 = img1[i, j, :]
            v2 = img2[i, j, :]
            dot = torch.dot(v1, v2)
            norm1 = torch.norm(v1)
            norm2 = torch.norm(v2)
            cos = dot / (norm1 * norm2 + 1e-8)
            cos = torch.clamp(cos, -1, 1)
            sam_sum += torch.acos(cos)
    return sam_sum / (H * W)

def psnr(img1, img2, max_val=1.0):
    mse = torch.mean((img1 - img2) ** 2)
    return 10 * torch.log10((max_val ** 2) / (mse + 1e-8))

def ssim(img1, img2, L=1.0):
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    mu1 = torch.mean(img1)
    mu2 = torch.mean(img2)

    sigma1 = torch.mean((img1 - mu1) ** 2)
    sigma2 = torch.mean((img2 - mu2) ** 2)
    sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))

    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1 + sigma2 + C2)
    return numerator / denominator

def uiqi(img1, img2):
    mu1 = torch.mean(img1)
    mu2 = torch.mean(img2)
    sigma1 = torch.std(img1)
    sigma2 = torch.std(img2)
    sigma12 = torch.mean((img1 - mu1) * (img2 - mu2))

    numerator = 4 * sigma12 * mu1 * mu2
    denominator = (sigma1 ** 2 + sigma2 ** 2) * (mu1 ** 2 + mu2 ** 2) + 1e-8
    return numerator / denominator