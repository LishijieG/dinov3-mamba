import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from timm.models.layers import DropPath
from einops import rearrange
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

class SafeSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x.clamp(min=-50.0, max=50.0))
class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.0,
            conv_bias=True,
            bias=False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.conv2d = nn.Conv2d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            padding=(d_conv - 1) // 2, groups=self.d_inner, bias=conv_bias
        )
        self.act = nn.SiLU()

        self.x_proj_weight = nn.Parameter(torch.randn(4, self.dt_rank + d_state * 2, self.d_inner))
        self.dt_projs_weight = nn.Parameter(torch.randn(4, self.d_inner, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.zeros(4, self.d_inner))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A).repeat(4, 1, 1).view(4 * self.d_inner, d_state))

        self.Ds = nn.Parameter(torch.ones(self.d_inner * 4))
        self.selective_scan = selective_scan_fn

        # ==================== 均值路径 ====================
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

        # ==================== 方差路径（核心改进） ====================
        # 【改进1】：方差从 Mamba 扫描后的特征派生，而非独立的 conv 分支
        # 这样方差估计能看到 Mamba 选择性扫描后的全局上下文信息
        # 【改进2】：var_proj 在 __init__ 中定义，修复 DataParallel 兼容性
        self.var_norm = nn.LayerNorm(self.d_inner)
        self.var_proj = nn.Sequential(
            nn.Linear(self.d_inner, self.d_model, bias=False),
            SafeSoftplus(),  # 保证输出 > 0
        )
        # 初始化：让初始方差较小（softplus 输出接近 0）
        nn.init.zeros_(self.var_proj[0].weight)

        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

        self._init_mamba_parameters(dt_min, dt_max, dt_init, dt_init_floor)

    def _init_mamba_parameters(self, dt_min, dt_max, dt_init, dt_init_floor):
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_projs_bias.copy_(inv_dt.repeat(4, 1))

    def forward_core(self, x):
        B, C, H, W = x.shape
        L = H * W

        x_hw = x.view(B, -1, L)
        x_wh = rearrange(x, "b c h w -> b c w h").contiguous().view(B, -1, L)

        xs = torch.stack([
            x_hw,
            x_wh,
            torch.flip(x_hw, dims=[-1]),
            torch.flip(x_wh, dims=[-1])
        ], dim=1).contiguous()

        current_dtype = xs.dtype
        xs_f32 = xs.float().view(B, 4, -1, L)
        proj_weight_f32 = self.x_proj_weight.float()

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs_f32, proj_weight_f32)
        dts, Bs, Cs = x_dbl.split([self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight.float())

        xs = xs.to(current_dtype)
        dts = dts.to(current_dtype)
        Bs = Bs.to(current_dtype)
        Cs = Cs.to(current_dtype)

        out_y = self.selective_scan(
            xs.view(B, -1, L),
            dts.contiguous().view(B, -1, L),
            -torch.exp(self.A_logs.float()),
            Bs.view(B, 4, -1, L),
            Cs.view(B, 4, -1, L),
            self.Ds.float(),
            delta_bias=self.dt_projs_bias.float().view(-1),
            delta_softplus=True
        ).view(B, 4, -1, L)

        y1 = out_y[:, 0]
        y2 = rearrange(out_y[:, 1].view(B, -1, W, H), "b c w h -> b c h w").contiguous().view(B, -1, L)
        y3 = torch.flip(out_y[:, 2], dims=[-1])
        y4 = rearrange(torch.flip(out_y[:, 3], dims=[-1]).view(B, -1, W, H), "b c w h -> b c h w").contiguous().view(B, -1, L)

        return y1 + y2 + y3 + y4

    def forward(self, x):
        # 记录原始数据类型 (FP16)
        orig_dtype = x.dtype

        # 🚀【终极装甲 1】：强制 SS2D 核心运算进入 FP32 隔离区
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()  # 强转单精度
            B, H, W, C = x.shape
            x_proj, z = self.in_proj(x).chunk(2, dim=-1)
            x_proj = rearrange(x_proj, "b h w c -> b c h w").contiguous()
            x_proj = self.act(self.conv2d(x_proj))

            # 这里的扫描将在极其安全的 FP32 下进行，绝对不会溢出
            y_scanned = self.forward_core(x_proj)
            y_scanned = rearrange(y_scanned, "b d (h w) -> b h w d", h=H, w=W).contiguous()

            y_mean = self.out_norm(y_scanned) * F.silu(z)
            y_mean = self.out_proj(y_mean)

            y_var = self.var_norm(y_scanned) * F.silu(z)
            y_var = self.var_proj(y_var)

            if self.dropout is not None:
                y_mean = self.dropout(y_mean)

        # 出隔离区前，把结果转换回原来的类型，无缝衔接外部网络
        return y_mean.to(orig_dtype), y_var.to(orig_dtype)

class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0., d_state=16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.self_attn = SS2D(d_model=hidden_dim, d_state=d_state)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        attn_mean, attn_var = self.self_attn(self.norm(x))
        mean_out = x + self.drop_path(attn_mean)
        # 方差直接传递（不做残差，因为方差不是"特征"而是"置信度"）
        var_out = attn_var
        return mean_out, var_out
