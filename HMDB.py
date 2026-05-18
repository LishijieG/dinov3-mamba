import torch
import torch.nn as nn
from timm.models.layers import DropPath
from mamba import SS2D, VSSBlock

import torch.nn.functional as F
# ====================== 局部特征提取 (ConvNeXt 风格) ======================
class SafeSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x.clamp(min=-50.0, max=50.0))
class LocalFeatureExtractor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.act = nn.GELU()
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        # 输入: [B, H, W, C] → 输出: [B, H, W, C]
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.conv(x)
        x = self.act(x)
        x = self.proj(x)
        return x.permute(0, 2, 3, 1).contiguous()


# ====================== HMDB 模块 (改进版) ======================
class HMDB(nn.Module):
    def __init__(self, dim, drop_path=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        half_dim = dim // 2

        # ========== 双分支特征提取（不变） ==========
        self.local_branch = LocalFeatureExtractor(half_dim)
        self.global_branch = SS2D(d_model=half_dim, d_state=16)

        # ========== 均值融合（不变） ==========
        self.fusion = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # ========== 方差估计（核心改进） ==========

        # 【改进1】：CNN 分支方差从已提取特征派生，而非重新从原始输入计算
        # local_branch 已经通过 7x7 depthwise conv + 1x1 proj 提取了丰富特征
        # 直接复用这些特征来估计方差，避免重复计算且信息更丰富
        self.local_var_proj = nn.Sequential(
            nn.Linear(half_dim, half_dim, bias=False),
            SafeSoftplus(),
        )
        self.var_fusion = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            SafeSoftplus(),
        )

        # 【改进3】：合理的初始化
        # 不能全部初始化为 0，否则 Softplus(0) ≈ 0.693，所有像素方差相同
        # 用小随机值初始化，让模型从"适中的初始方差"开始学习
        nn.init.xavier_uniform_(self.local_var_proj[0].weight, gain=0.01)
        nn.init.xavier_uniform_(self.var_fusion[0].weight, gain=0.01)

    def forward(self, x):
        """
        x: [B, H, W, C]
        返回: (mean_out, var_out)
            mean_out: [B, H, W, C]  均值特征
            var_out:  [B, H, W, C]  方差估计
        """
        identity = x
        x = self.norm(x)

        x_local, x_global = torch.chunk(x, 2, dim=-1)

        # ==================== CNN 分支 ====================
        out_local = self.local_branch(x_local)  # [B, H, W, half_dim]

        # 【改进1】：方差从 local_branch 的输出特征派生
        # 原来: var_local = self.local_var(x_local.permute(0,3,1,2))  ← 从原始输入重新计算
        # 现在: var_local = self.local_var_proj(out_local)            ← 复用已提取的特征
        var_local = self.local_var_proj(out_local)  # [B, H, W, half_dim]

        # ==================== Mamba 分支 ====================
        # SS2D 现在返回 (mean, var)
        out_global, var_global = self.global_branch(x_global)  # 各 [B, H, W, half_dim]

        # ==================== 均值融合 ====================
        out = torch.cat([out_local, out_global], dim=-1)  # [B, H, W, dim]
        out = self.fusion(out)
        mean_out = identity + self.drop_path(out)

        # ==================== 方差融合 ====================
        # 【改进2】：拼接后用带 Softplus 的融合层，保证输出非负
        var_cat = torch.cat([var_local, var_global], dim=-1)  # [B, H, W, dim]
        var_out = self.var_fusion(var_cat)  # [B, H, W, dim]，Softplus 保证 > 0

        return mean_out, var_out
