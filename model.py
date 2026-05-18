import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from mamba_ssm import Mamba
from mamba import VSSBlock
from HMDB import HMDB
from mamba import SS2D, VSSBlock
from timm.models.layers import DropPath


# ====================== 光谱一致性不确定性 ======================
class SafeSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x.clamp(min=-50.0, max=50.0))


class SpectralConsistencyUncertainty(nn.Module):
    """
    通过光谱二阶差分检测重建结果中的不自然光谱跳变。

    物理依据：真实HSI的光谱曲线是物理连续的，相邻波段反射率变化平滑。
    重建结果中的不自然跳变 = 模型不确定的信号。

    与现有工作的区别：
    - 无人在光谱超分辨率中将光谱连续性违反程度作为不确定性信号
    - 不是学习出来的不确定性，而是基于物理先验的诊断信号
    """

    def __init__(self, out_bands):
        super().__init__()
        # 可学习的波段敏感度：不同波段范围的"正常跳变幅度"不同
        # 蓝光区域光谱响应变化快，正常二阶差分较大
        # 红外区域光谱响应变化慢，正常二阶差分较小
        self.band_sensitivity = nn.Parameter(torch.ones(out_bands) * 0.1)

    def forward(self, recon):
        """
        recon: [B, C, H, W] 重建的HSI（或其中间结果）
        返回: [B, C, H, W] 光谱一致性不确定性
        """
        B, C, H, W = recon.shape
        # 二阶差分沿光谱维度：d²f[i] = f[i+1] - 2*f[i] + f[i-1]
        # 值大 → 光谱不连续 → 不确定性高
        d2 = recon[:, 2:, :, :] - 2 * recon[:, 1:-1, :, :] + recon[:, :-2, :, :]
        d2 = F.pad(d2, (0, 0, 0, 0, 1, 1))  # [B, C, H, W]
        # 可学习的波段敏感度
        # 修改后（绝对安全）：
        # 给参数套上 [-50.0, 50.0] 的安全锁，防止 F.softplus 在 FP16 下溢出
        sensitivity = F.softplus(self.band_sensitivity.clamp(min=-50.0, max=50.0))
        unc = d2.abs() * sensitivity.view(1, C, 1, 1)

        return unc


# ====================== 局部特征提取 (ConvNeXt 风格) ======================
class LocalFeatureExtractor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.act = nn.GELU()
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.conv(x)
        x = self.act(x)
        x = self.proj(x)
        return x.permute(0, 2, 3, 1).contiguous()


# ====================== HMDB 模块 ======================
class HMDB(nn.Module):
    def __init__(self, dim, drop_path=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        half_dim = dim // 2

        self.local_branch = LocalFeatureExtractor(half_dim)
        self.global_branch = SS2D(d_model=half_dim, d_state=16)

        self.fusion = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.local_var_proj = nn.Sequential(
            nn.Linear(half_dim, half_dim, bias=False),
            nn.Softplus(),
        )

        self.var_fusion = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.Softplus(),
        )

        nn.init.xavier_uniform_(self.local_var_proj[0].weight, gain=0.01)
        nn.init.xavier_uniform_(self.var_fusion[0].weight, gain=0.01)

    def forward(self, x):
        identity = x
        x = self.norm(x)
        x_local, x_global = torch.chunk(x, 2, dim=-1)

        out_local = self.local_branch(x_local)
        var_local = self.local_var_proj(out_local)

        out_global, var_global = self.global_branch(x_global)

        out = torch.cat([out_local, out_global], dim=-1)
        out = self.fusion(out)
        mean_out = identity + self.drop_path(out)

        var_cat = torch.cat([var_local, var_global], dim=-1)
        var_out = self.var_fusion(var_cat)

        return mean_out, var_out


# ====================== 骨干网络 ======================
class DINO_HMamba_Backbone(nn.Module):
    def __init__(self, dim=64, depths=[4, 4, 4]):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, 3, 1, 1)
        self.stages = nn.ModuleList()
        for depth in depths:
            stage = nn.ModuleList([HMDB(dim) for _ in range(depth)])
            self.stages.append(stage)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        feats = []
        for stage in self.stages:
            for hmdb_block in stage:
                x, _ = hmdb_block(x)
            feats.append(x.permute(0, 3, 1, 2).contiguous())
        return feats


# ====================== 空谱联合扫描块 ======================
class SpectralSpatialMambaBlock(nn.Module):
    def __init__(self, channels=103, d_model=16):
        super().__init__()
        # --- 1D 光谱分支 ---
        self.spec_norm = nn.LayerNorm(channels)
        self.proj_in_spec = nn.Linear(1, d_model)
        self.mamba_spec = Mamba(d_model=d_model, d_state=16, d_conv=3, expand=2)
        self.proj_out_spec = nn.Linear(d_model, 1)

        # --- 2D 空间分支 ---
        self.spat_norm = nn.LayerNorm(channels)
        self.mamba_spat = SS2D(d_model=channels, d_state=16)

        self.alpha_spec = nn.Parameter(torch.zeros(1))
        self.alpha_spat = nn.Parameter(torch.zeros(1))

        self.spec_var_conv = nn.Sequential(
            nn.Conv1d(channels, channels, 3, 1, 1, groups=channels),
            SafeSoftplus()
        )

    def forward(self, x):
        orig_dtype = x.dtype

        with torch.amp.autocast('cuda', enabled=False):
            x_f32 = x.float()
            B, C, H, W = x_f32.shape
            x_hwc = x_f32.permute(0, 2, 3, 1).contiguous()

            # ================= 光谱分支 (1D) =================
            x_norm_spec = self.spec_norm(x_hwc)
            x_spec = x_norm_spec.reshape(B * H * W, C, 1)
            feat_spec = self.proj_in_spec(x_spec)

            out_spec = self.mamba_spec(feat_spec)
            out_spec = self.proj_out_spec(out_spec)
            out_spec = out_spec.squeeze(-1).view(B, H, W, C).permute(0, 3, 1, 2)

            spec_feat_flat = out_spec.view(B, C, H * W)
            var_spec = self.spec_var_conv(spec_feat_flat).view(B, C, H, W)

            # ================= 空间分支 (2D) =================
            x_norm_spat = self.spat_norm(x_hwc)
            out_spat, var_spat = self.mamba_spat(x_norm_spat)
            out_spat = out_spat.permute(0, 3, 1, 2).contiguous()
            var_spat = var_spat.permute(0, 3, 1, 2).contiguous()

            # ================= 物理残差聚合 =================
            mean_out = x_f32 + self.alpha_spec * torch.tanh(out_spec) + self.alpha_spat * torch.tanh(out_spat)
            var_out = var_spec + var_spat + 1e-6

        return mean_out.to(orig_dtype), var_out.to(orig_dtype)


# ====================== 物理联合输出头（核心改进） ======================
class DynamicHyperSRHead(nn.Module):
    def __init__(self, in_dim=64, dino_dim=1024, out_bands=103, K=32):
        super().__init__()
        self.K = K
        self.out_bands = out_bands
        self.temperature = nn.Parameter(torch.tensor(0.5))
        # 在 __init__ 中新增一个 1x1 卷积，用于处理原始 RGB
        self.rgb_skip = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.GELU(),
            # 引入通道注意力(SE Block)，让 RGB 去动态激活 103 个波段中缺失的非线性部分
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(64, 64, 1),
            nn.Sigmoid(),
            nn.Conv2d(64, out_bands, 3, 1, 1)
        )

        # 【核心修复1：零初始化】将非线性补偿块的最后一层卷积初始化为0，防止初始梯度爆炸
        nn.init.zeros_(self.rgb_skip[-1].weight)
        nn.init.zeros_(self.rgb_skip[-1].bias)
        # 【新增：物理梯度先验注入模块】将提取到的1通道RGB边缘与输入特征融合
        self.gradient_fusion = nn.Sequential(
            nn.Conv2d(in_dim + 1, in_dim, 1),
            nn.GELU()
        )
        # 【修改区：新增一个门控网络】
        self.gradient_gate = nn.Sequential(
            nn.Conv2d(in_dim, 1, kernel_size=1),
            nn.Sigmoid()  # 输出 0~1 的置信度权重
        )
        self.gradient_fusion = nn.Sequential(
            nn.Conv2d(in_dim + 1, in_dim, 1),
            nn.GELU()
        )
        # ---- LMM 丰度分支（不变） ----
        self.abundance_net = nn.Sequential(
            nn.Conv2d(in_dim, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, K, 3, 1, 1)
        )

        # ---- LMM 基底分支（结构微调，加入光谱连续性） ----
        self.basis_generator = nn.Sequential(
            nn.Linear(dino_dim + in_dim, 256),
            nn.GELU(),
            nn.Linear(256, out_bands * K)
            # 注意：这里去掉了原本的 Sigmoid，移到了 1D 卷积之后
        )

        # 【新增：光谱连续性 1D 卷积】
        # 强制使得每个基底（端元）在连续的波段上保持平滑
        self.spectral_continuity_conv = nn.Conv1d(
            in_channels=K, out_channels=K, kernel_size=3, padding=1, groups=K
        )
        self.basis_activation = nn.Sigmoid()  # 保证物理反射率非负且在0~1之间

        # ---- 残差补偿（不变） ----
        self.residual_net = nn.Sequential(
            nn.Conv2d(in_dim, 128, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(128, out_bands, 3, 1, 1)
        )

        self.spectral_mamba = SpectralSpatialMambaBlock(channels=out_bands)
        # self.res_scale = nn.Parameter(torch.full((1,), 1e-4))
        self.res_scale = nn.Parameter(torch.full((1,), 0.1))
        # ---- 不确定性估计（改进） ----
        self.spec_consistency = SpectralConsistencyUncertainty(out_bands)

        self.residual_to_unc = nn.Sequential(
            nn.Conv2d(out_bands, out_bands, 1, groups=out_bands),
            SafeSoftplus()
        )
        nn.init.zeros_(self.residual_to_unc[0].weight)
        nn.init.constant_(self.residual_to_unc[0].bias, -2.0)

        # 波段位置先验（保留，不变）
        wavelengths = torch.linspace(400, 850, out_bands)
        rgb_centers = torch.tensor([640.0, 550.0, 470.0])
        dists = torch.stack([torch.abs(wavelengths - c) for c in rgb_centers])
        min_dist, _ = dists.min(dim=0)
        prior = min_dist / (min_dist.max() + 1e-8)
        self.band_prior = nn.Parameter(prior.view(1, -1, 1, 1) * 0.1, requires_grad=True)

    def forward(self, x, dino_cls, rgb_gradient=None,rgb_image=None):
        """
        x:            [B, in_dim, H, W]   backbone 最后一层特征
        dino_cls:     [B, dino_dim]       DINO CLS token
        rgb_gradient: [B, 1, H, W]        (可选) RGB的高频空间梯度
        """
        B, _, H, W = x.shape

        # ========== LMM 丰度分支（注入空间物理梯度） ==========
        # 如果有梯度图输入，拼接到特征图上，引导丰度图聚焦裂缝边缘
        if rgb_gradient is not None:
            if rgb_gradient.shape[2:] != x.shape[2:]:
                rgb_gradient = F.interpolate(rgb_gradient, size=x.shape[2:], mode='bilinear', align_corners=False)

            # 【核心优化】：计算门控权重，过滤掉阴影等伪梯度
            gate = self.gradient_gate(x)  # [B, 1, H, W] 范围在0~1
            refined_gradient = rgb_gradient * gate  # 只有特征认为是真边界的地方，梯度才被放行

            feat_with_prior = torch.cat([x, refined_gradient], dim=1)
            x_for_abund = self.gradient_fusion(feat_with_prior)
        else:
            x_for_abund = x

        raw_abundance = self.abundance_net(x_for_abund)
        raw_abundance_f32 = raw_abundance.float()
        safe_temp_f32 = torch.clamp(self.temperature.float(), min=0.1)
        logit = raw_abundance_f32 / safe_temp_f32
        logit = logit - torch.max(logit, dim=1, keepdim=True)[0]
        abundance = F.softmax(logit, dim=1).to(x.dtype)

        # ========== LMM 基底分支（注入光谱连续性） ==========
        local_context = x.mean(dim=[2, 3])
        global_context = torch.cat([dino_cls, local_context], dim=1)

        basis_vector = self.basis_generator(global_context)  # [B, out_bands * K]

        # 为了进行 1D 卷积，维度变换为 [Batch, Channels(基底数), Length(波段数)]
        basis_matrix_raw = basis_vector.view(B, self.K, self.out_bands)

        # 执行光谱维度平滑操作
        basis_matrix_smooth = self.spectral_continuity_conv(basis_matrix_raw)
        basis_matrix_act = self.basis_activation(basis_matrix_smooth)

        # 变回原来的矩阵乘法维度 [B, out_bands, K]
        basis_matrix = basis_matrix_act.transpose(1, 2).contiguous()

        abundance_flat = abundance.view(B, self.K, H * W)
        lmm_out = torch.bmm(basis_matrix, abundance_flat).view(B, self.out_bands, H, W)

        # ========== 残差补偿（不变） ==========
        res_out = self.residual_net(x)
        # bounded_res = torch.tanh(res_out) * self.res_scale.clamp(max=1.0)
        bounded_res = torch.tanh(res_out) * self.res_scale.clamp(max=2.0)
        fused_out = lmm_out + bounded_res

        final_out = fused_out + self.rgb_skip(rgb_image)

        # 然后再把 final_out 送进 Mamba 扫描
        mamba_mean, mamba_var = self.spectral_mamba(final_out)
        # ========== 不确定性估计（改进） ==========
        unc_spec_consistency = self.spec_consistency(mamba_mean)
        unc_residual = self.residual_to_unc(bounded_res.abs())

        total_var = (
                mamba_var +
                unc_spec_consistency +
                unc_residual +
                self.band_prior +
                1e-3
        )

        if self.training:
            return (
                torch.clamp(mamba_mean, min=-2.0, max=3.0),
                total_var,
                abundance,
                basis_matrix
            )
        else:
            return (
                torch.clamp(mamba_mean, 0.0, 1.0),
                total_var,
                abundance,
                basis_matrix
            )


# ====================== 蒸馏头 ======================
class DistillHead(nn.Module):
    def __init__(self, in_dim=64, out_dim=1024):
        super().__init__()
        mid_dim = max(in_dim * 4, 256)
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, mid_dim, 1),
            nn.GELU(),
            nn.Conv2d(mid_dim, out_dim, 1)
        )

    def forward(self, x):
        return self.proj(x)


class DecoupledSemanticDistillHead(nn.Module):
    def __init__(self, K=32, dino_dim=1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(K, 256, 1),
            nn.GELU(),
            nn.Conv2d(256, dino_dim, 1)
        )

    def forward(self, abundance):
        return self.proj(abundance)


# ====================== 主模型（新增提取物理梯度） ======================
class DINO_HMamba(nn.Module):
    def __init__(self, dino_dim=1024, out_channels=31, K=64):
        super().__init__()
        self.backbone = DINO_HMamba_Backbone(dim=64)
        self.sr_head = DynamicHyperSRHead(
            in_dim=64, dino_dim=dino_dim, out_bands=out_channels, K=K
        )
        self.semantic_distill_head = DecoupledSemanticDistillHead(K=K, dino_dim=dino_dim)

    def extract_spatial_gradient(self, rgb_image):
        """【新增】提取RGB的高频物理边缘，用于引导丰度图的裂缝生成"""
        kernel = torch.tensor([[-1., -1., -1.],
                               [-1., 8., -1.],
                               [-1., -1., -1.]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(rgb_image.device)
        gray = rgb_image.mean(dim=1, keepdim=True)
        grad = F.conv2d(gray, kernel, padding=1)
        return torch.abs(grad)

    def forward(self, x, dino_cls):
        # 1. 提取物理先验（空间梯度）
        rgb_grad = self.extract_spatial_gradient(x)

        # 2. 提取特征
        feats = self.backbone(x)

        # 3. 生成输出，将物理先验和原始RGB图像一起送入 Head
        # 注意这里的 x 就是原始的 3 通道 RGB 图像
        sr_mean, sr_var, abundance, basis_matrix = self.sr_head(
            feats[-1],
            dino_cls,
            rgb_gradient=rgb_grad,
            rgb_image=x  # 【这里加上传参】
        )
        # 4. 语义蒸馏对齐
        distill_feat = self.semantic_distill_head(abundance)

        # 接口返回值完全没变，依然是5个，外部的 train.py 无需任何修改
        return sr_mean, sr_var, distill_feat, abundance, basis_matrix


# ====================== EMA 更新 ======================
def ema_update(student, teacher, decay=0.999):
    for param_s, param_t in zip(student.parameters(), teacher.parameters()):
        param_t.data.copy_(decay * param_t.data + (1 - decay) * param_s.data)