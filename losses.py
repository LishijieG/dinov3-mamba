import torch
import torch.nn.functional as F
import math

# =====================================================================
# 【混合精度 (AMP/FP16) 绝对安全常数】
# =====================================================================
EPS_FP16 = 1e-4  # 替代 1e-8（1e-8 在 float16 中等于 0，会导致除以 0）
MIN_VAR_FP16 = 0.02  # 极度安全的方差下界（防止 1/var^2 梯度超过 65504 引发 Inf 爆炸）


# =====================================================================
# 【新增】：物理先验损失组件 (配合 model.py 的创新点)
# =====================================================================
def joint_consistency_loss(pred, teacher_pred):
    """
    保留用于兼容旧版代码的联合一致性损失
    """
    loss_char = charbonnier_loss(pred, teacher_pred)
    loss_sam = sam_loss(pred, teacher_pred)
    loss_tv = spectral_tv_loss(pred)
    loss_boundary = boundary_penalty_loss(pred)
    return 1.0 * loss_char + 0.1 * loss_sam + 0.05 * loss_tv + 0.1 * loss_boundary
def spatial_gradient_loss(pred, gt):
    """
    【创新点1落地】：空间梯度保边损失 (Spatial Gradient Prior Loss)
    强迫重建出的 HSI 在空间高频边缘（如裂缝）上与真实 HSI 保持绝对一致。
    """
    pred, gt = pred.float(), gt.float()

    # 计算水平方向梯度差
    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    gt_dx = gt[:, :, :, 1:] - gt[:, :, :, :-1]

    # 计算垂直方向梯度差
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    gt_dy = gt[:, :, 1:, :] - gt[:, :, :-1, :]

    # 梯度 L1 损失
    loss_dx = F.l1_loss(pred_dx, gt_dx)
    loss_dy = F.l1_loss(pred_dy, gt_dy)

    return loss_dx + loss_dy


def basis_smoothness_loss(basis_matrix):
    """
    【创新点2落地】：端元基底光谱平滑损失 (Basis Spectral Smoothness Loss)
    配合 model.py 中的 1D Conv，在损失层进一步强迫基底矩阵的相邻波段平滑渐变，
    消除物理上不可能出现的锯齿状光谱突变。
    basis_matrix shape: [B, C, K] 或 [B, K, C]
    """
    basis = basis_matrix.float()
    # 无论是哪种形状，沿着波段维度（尺寸等于 out_bands 的维度）求二阶差分
    # 假设 basis 形状为 [B, out_bands, K] (根据你 model.py 的 einsum 设定)
    diff2 = basis[:, 2:, :] - 2 * basis[:, 1:-1, :] + basis[:, :-2, :]
    epsilon = 1e-3
    loss_smooth = torch.mean(torch.sqrt(diff2 ** 2 + epsilon ** 2))

    return loss_smooth

# =====================================================================
# 基础损失组件
# =====================================================================

def supervised_loss_warmup(pred_hsi, pred_var, gt_hsi, epoch, warmup_epochs=50, basis_matrix=None, unc_map=None):
    """
    【升级版】支持物理先验和不确定性约束的 Warmup 损失
    """
    # 【终极防御 1】：进入损失计算前，强制全部转换为 float32，彻底杜绝 FP16 溢出
    pred_hsi = pred_hsi.float()
    pred_var = pred_var.float()
    gt_hsi = gt_hsi.float()

    if epoch < warmup_epochs:
        # ================= MSE 阶段 =================
        loss_mse = F.mse_loss(pred_hsi, gt_hsi)

        with torch.no_grad():
            pixel_error = (pred_hsi - gt_hsi).pow(2).mean(dim=1, keepdim=True)
            pixel_error = pixel_error.expand_as(pred_var)

        # 【终极防御 2】：给 pred_var 加上界，保证方差平方运算绝对安全
        pred_var_safe = torch.clamp(pred_var, max=50.0)
        loss_var_reg = F.mse_loss(pred_var_safe, pixel_error)

        alpha = min(epoch / warmup_epochs, 1.0) * 0.1
        total_loss = loss_mse + alpha * loss_var_reg

    else:
        # ================= NLL + 物理先验阶段 =================
        loss_nll = nll_gaussian_loss(pred_hsi, pred_var, gt_hsi)
        loss_sam = sam_loss(pred_hsi, gt_hsi)
        loss_tv = spectral_tv_loss(pred_hsi)
        loss_boundary = boundary_penalty_loss(pred_hsi)
        loss_ssim = ssim_loss(pred_hsi, gt_hsi)

        # 【新增】：空间梯度保边损失（保护裂缝等高频结构）
        loss_spatial_grad = spatial_gradient_loss(pred_hsi, gt_hsi)

        total_loss = (1.0 * loss_nll +
                      0.2 * loss_sam +
                      0.05 * loss_tv +
                      0.1 * loss_boundary +
                      0.1 * loss_ssim +
                      0.2 * loss_spatial_grad)  # 赋予合理的权重

    # ================= 附加的物理/不确定性约束 =================
    if basis_matrix is not None:
        loss_basis = basis_smoothness_loss(basis_matrix)
        total_loss += 0.05 * loss_basis

    if unc_map is not None:
        # 惩罚过高的光谱不确定度（即惩罚模型产生的光谱跳变）
        total_loss += 0.1 * unc_map.mean()

    return total_loss


def charbonnier_loss(pred, gt):
    pred, gt = pred.float(), gt.float()
    diff = pred - gt
    loss = torch.sqrt(diff ** 2 + EPS_FP16)
    return loss.mean()


def sam_loss(pred, gt):
    pred, gt = pred.float(), gt.float()
    pred = pred.permute(0, 2, 3, 1)
    gt = gt.permute(0, 2, 3, 1)

    dot = (pred * gt).sum(dim=-1)

    # 【修复】：使用 FP16 安全极小值
    norm_pred = torch.sqrt(torch.sum(pred ** 2, dim=-1) + EPS_FP16)
    norm_gt = torch.sqrt(torch.sum(gt ** 2, dim=-1) + EPS_FP16)

    cos = dot / (norm_pred * norm_gt + EPS_FP16)
    cos = torch.clamp(cos, -1.0 + EPS_FP16, 1.0 - EPS_FP16)
    sam = torch.acos(cos).mean()

    return sam if not torch.isnan(sam) else torch.tensor(0.0, device=pred.device, requires_grad=True)


def spectral_tv_loss(pred):
    pred = pred.float()
    diff = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    return torch.mean(torch.abs(diff))


def boundary_penalty_loss(pred):
    pred = pred.float()
    loss_neg = torch.mean(torch.relu(-pred))
    loss_pos = torch.mean(torch.relu(pred - 1.0))
    return loss_neg + loss_pos


def ssim_loss(pred, gt):
    pred, gt = pred.float(), gt.float()

    if pred.shape[-2:] != gt.shape[-2:]:
        pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear", align_corners=False)

    C1 = (0.01 * 1.0) ** 2
    C2 = (0.03 * 1.0) ** 2

    mu_pred = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    mu_gt = F.avg_pool2d(gt, kernel_size=3, stride=1, padding=1)

    mu_pred_sq = mu_pred ** 2
    mu_gt_sq = mu_gt ** 2
    mu_p_g = mu_pred * mu_gt

    sigma_pred_sq = F.relu(F.avg_pool2d(pred ** 2, 3, 1, 1) - mu_pred_sq)
    sigma_gt_sq = F.relu(F.avg_pool2d(gt ** 2, 3, 1, 1) - mu_gt_sq)
    sigma_cross = F.avg_pool2d(pred * gt, 3, 1, 1) - mu_p_g

    numerator = (2 * mu_p_g + C1) * (2 * sigma_cross + C2)
    denominator = (mu_pred_sq + mu_gt_sq + C1) * (sigma_pred_sq + sigma_gt_sq + C2)

    # 【修复】：使用 FP16 安全极小值
    ssim_map = numerator / (denominator + EPS_FP16)
    return 1.0 - torch.clamp(ssim_map.mean(), 0.0, 1.0)


# =====================================================================
# NLL 损失（修复负数与梯度爆炸）
# =====================================================================

def nll_gaussian_loss(mu, sigma_sq, target):
    mu, sigma_sq, target = mu.float(), sigma_sq.float(), target.float()

    # 【核心修复】：严防方差过小导致的 1/var^2 反向传播梯度超 65504 熔断
    sigma_sq = sigma_sq.clamp(min=MIN_VAR_FP16, max=10.0)

    mse = (target - mu) ** 2
    nll = 0.5 * math.log(2.0 * math.pi) + 0.5 * torch.log(sigma_sq) + 0.5 * mse / sigma_sq
    return nll.clamp(min=0.0, max=50.0).mean()


# =====================================================================
# 方差感知一致性损失（无标签）- 自适应掩码版
# =====================================================================

def consistency_loss_nll(mu_student, var_student, mu_teacher, var_teacher, threshold_ratio=2.0):
    mu_s, var_s = mu_student.float(), var_student.float()
    mu_t, var_t = mu_teacher.float().detach(), var_teacher.float().detach()

    # 【核心修复】：严防方差过小导致 FP16 Inf 溢出
    var_s = var_s.clamp(min=MIN_VAR_FP16, max=10.0)
    var_t = var_t.clamp(min=MIN_VAR_FP16, max=10.0)

    # 计算动态掩码
    mean_var_t = var_t.mean()
    mask = (var_t <= mean_var_t * threshold_ratio).float()
    mask_sum = mask.sum() + EPS_FP16

    # 1. 均值对齐
    mse_map = (mu_s - mu_t) ** 2
    nll_map = 0.5 * math.log(2.0 * math.pi) + 0.5 * torch.log(var_s) + 0.5 * mse_map / var_s
    nll_map = nll_map.clamp(min=0.0, max=50.0)
    loss_nll = (nll_map * mask).sum() / mask_sum

    l1_map = torch.abs(mu_s - mu_t)
    loss_l1 = (l1_map * mask).sum() / mask_sum

    loss_mean_align = 0.5 * loss_nll + 0.5 * loss_l1

    # 2. 对称 KL 散度
    log_var_s = torch.log(var_s)
    log_var_t = torch.log(var_t)
    sq_diff = torch.clamp((mu_s - mu_t) ** 2, max=10.0)

    kl_s_t = 0.5 * (log_var_t - log_var_s + var_s / var_t + sq_diff / var_t - 1.0)
    kl_t_s = 0.5 * (log_var_s - log_var_t + var_t / var_s + sq_diff / var_s - 1.0)
    loss_kl = 0.5 * ((kl_s_t * mask).sum() / mask_sum + (kl_t_s * mask).sum() / mask_sum)

    # 3. 物理约束
    loss_tv = spectral_tv_loss(mu_s)
    loss_boundary = boundary_penalty_loss(mu_s)

    return 1.0 * loss_mean_align + 0.1 * loss_kl + 0.05 * loss_tv + 0.1 * loss_boundary


# =====================================================================
# 原有向后兼容函数 (已加入物理先验)
# =====================================================================

def supervised_loss_nll(mu, sigma_sq, gt, basis_matrix=None):
    loss = (1.0 * nll_gaussian_loss(mu, sigma_sq, gt) +
            0.2 * sam_loss(mu, gt) +
            0.05 * spectral_tv_loss(mu) +
            0.1 * boundary_penalty_loss(mu) +
            0.1 * ssim_loss(mu, gt) +
            0.2 * spatial_gradient_loss(mu, gt))  # 加入空间梯度损失

    if basis_matrix is not None:
        loss += 0.05 * basis_smoothness_loss(basis_matrix)  # 加入基底平滑损失

    return loss

def frequency_loss(pred, gt):
    # 将图像转换到复数频域 (2D 傅里叶变换)
    fft_pred = torch.fft.fft2(pred.float(), norm='ortho')
    fft_gt = torch.fft.fft2(gt.float(), norm='ortho')

    # 计算幅度谱的差异
    amp_pred = torch.abs(fft_pred)
    amp_gt = torch.abs(fft_gt)

    # 使用 L1 计算频域高频成分的误差
    return F.l1_loss(amp_pred, amp_gt)
def dynamic_consistency_loss(mu_student, var_student, mu_teacher, var_teacher, alpha_physics, unc_spec_t=None):
    """
    【全新单阶段无标签 Loss】：全自动平滑过渡 + 物理双重掩码提纯 + AMP防溢出保护
    """
    mu_s, var_s = mu_student.float(), var_student.float()
    mu_t, var_t = mu_teacher.float().detach(), var_teacher.float().detach()

    # 【核心修复1：AMP 防溢出】
    # 彻底废弃 MIN_VAR_FP16，强制使用 1e-3。
    # 因为 1 / 1e-3 = 1000，绝对不会超过 FP16 的极限值 65504，彻底杜绝 Norm: inf
    var_s = var_s.clamp(min=1e-3, max=10.0)
    var_t = var_t.clamp(min=1e-3, max=10.0)

    # ================= 1. 永远保底的绝对像素一致性 =================
    # 始终让学生和老师在绝对数值上靠近，力保 PSNR 不崩
    loss_l1 = F.l1_loss(mu_s, mu_t)
    loss_mse = F.mse_loss(mu_s, mu_t)
    base_loss = 0.8 * loss_l1 + 0.2 * loss_mse

    # ================= 2. 平滑注入高级方差对齐与掩码 =================
    # (删除了原先这里写死的 epoch 计算逻辑，直接使用传入的 alpha_physics)
    advanced_loss = torch.tensor(0.0, device=mu_s.device)

    if alpha_physics > 0:
        mean_var_t = var_t.mean()
        # 老师方差越小越可信。随着训练推进，稍微放宽阈值
        threshold_ratio = 1.0 + 1.5 * alpha_physics

        # 【核心新增2：双重物理过滤掩码】
        # 1. 第一重过滤：老师自己不自信的地方，不要
        mask_data = (var_t <= mean_var_t * threshold_ratio)

        # 2. 第二重过滤：计算老师预测的光谱物理一致性
        if unc_spec_t is not None:
            mean_unc_spec = unc_spec_t.mean()
            # 物理跳变过大（反物理）的地方，即便老师再自信也不要！
            mask_physics = (unc_spec_t <= mean_unc_spec * threshold_ratio)
            # 双重掩码取交集，提纯伪标签
            mask = (mask_data & mask_physics).float()
        else:
            mask = mask_data.float()

        # 【核心修复3：AMP 防溢出】把 EPS_FP16 替换为硬编码 1e-3，防止全图被 mask 掉时除以 0 导致溢出
        mask_sum = mask.sum() + 1e-3

        # NLL 均值对齐 (只学习老师确定的地方)
        mse_map = (mu_s - mu_t) ** 2
        nll_map = 0.5 * math.log(2.0 * math.pi) + 0.5 * torch.log(var_s) + 0.5 * mse_map / var_s
        nll_map = nll_map.clamp(min=0.0, max=50.0)
        loss_nll = (nll_map * mask).sum() / mask_sum

        # KL 散度：强迫学生学会老师的不确定性
        log_var_s = torch.log(var_s)
        log_var_t = torch.log(var_t)
        sq_diff = torch.clamp(mse_map, max=10.0)
        kl_s_t = 0.5 * (log_var_t - log_var_s + var_s / var_t + sq_diff / var_t - 1.0)
        kl_t_s = 0.5 * (log_var_s - log_var_t + var_t / var_s + sq_diff / var_s - 1.0)
        loss_kl = 0.5 * ((kl_s_t * mask).sum() / mask_sum + (kl_t_s * mask).sum() / mask_sum)

        advanced_loss = 0.5 * loss_nll + 0.1 * loss_kl

    return base_loss + alpha_physics * advanced_loss


def dynamic_supervised_loss(pred_hsi, pred_var, gt_hsi, alpha_physics, basis_matrix=None, unc_map=None):
    """
    【全新单阶段融合 Loss】：全自动动态课程学习，保底极高 PSNR，平滑引入物理先验
    """
    # 强制精度安全
    pred_hsi, pred_var, gt_hsi = pred_hsi.float(), pred_var.float(), gt_hsi.float()

    # ================= 1. 全局绝对保底约束 (永远激活，力保 PSNR 冲上 40+) =================
    # 使用 L1 替代纯 MSE：L1 对极值（如裂缝等高频细节）更宽容，不会导致过度平滑
    loss_l1 = F.l1_loss(pred_hsi, gt_hsi)
    loss_mse = F.mse_loss(pred_hsi, gt_hsi)
    # L1 为主，MSE 为辅，打好 PSNR 的绝对基础
    base_fidelity_loss = 5.0 * (0.9 * loss_l1 + 0.1 * loss_mse)

    # ================= 2. 不确定性方差监督 =================
    # 让网络自己学习自己哪里预测得不准
    with torch.no_grad():
        pixel_error = (pred_hsi - gt_hsi).pow(2).mean(dim=1, keepdim=True).expand_as(pred_var)
    pred_var_safe = torch.clamp(pred_var, max=50.0)
    loss_var = F.mse_loss(pred_var_safe, pixel_error)

    # (删除了原先的 warmup_ratio 和 alpha_physics 计算，直接使用传入的参数)

    total_loss = base_fidelity_loss + 0.1 * loss_var + 0.1 * frequency_loss(pred_hsi, gt_hsi)

    # ================= 3. 平滑注入物理先验 (解决 PSNR 骤降和 Bug 的关键) =================
    if alpha_physics > 0:
        # 当 alpha_physics > 0 时，说明模型已经通过 base_fidelity_loss 学到了基本轮廓
        loss_sam = sam_loss(pred_hsi, gt_hsi)
        loss_spatial_grad = spatial_gradient_loss(pred_hsi, gt_hsi)
        loss_ssim = ssim_loss(pred_hsi, gt_hsi)

        # 物理损失的权重被 alpha_physics 压制，缓慢释放
        physics_loss = (
                0.1 * loss_sam +  # 保证光谱角度正确
                0.1 * loss_spatial_grad +  # 保证裂缝边缘锐利
                0.1 * loss_ssim  # 保证结构相似度
        )
        total_loss += alpha_physics * 0.2 * physics_loss

    # ================= 4. 注入你独创的光谱解混先验 =================
    if basis_matrix is not None:
        # 基底平滑度也是慢慢加入的
        loss_basis = basis_smoothness_loss(basis_matrix)
        total_loss += alpha_physics * 0.01 * loss_basis

    if unc_map is not None:
        total_loss += alpha_physics * 0.01 * unc_map.mean()

    return total_loss