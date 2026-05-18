import torch
import torch.nn as nn
import torch.optim as optim
import sys
from safetensors.torch import load_file
from PIL import Image
import torchvision.transforms as transforms

# ====================== 1. 加载 DINOv3 教师模型（你已成功）======================
sys.path.append("/home/lsj/dn/dinov3")
MODEL_PATH = "/home/lsj/facebookdinov3-vitl16-pretrain-sat493m/model.safetensors"

from dinov3.hub.backbones import dinov3_vitl16
teacher_model = dinov3_vitl16(pretrained=False)
weights = load_file(MODEL_PATH)
teacher_model.load_state_dict(weights, strict=False)

# 教师模型固定，不训练
teacher_model.eval()
for param in teacher_model.parameters():
    param.requires_grad = False

if torch.cuda.is_available():
    teacher_model = teacher_model.cuda()

# ====================== 2. Mamba 学生模型（图像超分 + 特征学习）======================
# 简易 Mamba 超分模型（可替换成你自己的 Mamba 结构）
class MambaHyperSpectralSR(nn.Module):
    def __init__(self, in_channels=3, out_channels=31, upscale=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1),
            nn.GELU(),
            # 这里替换成你的 Mamba 模块
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.GELU(),
        )
        # 超分头：输出高光谱图像
        self.sr_head = nn.Conv2d(128, out_channels, 3, 1, 1)
        # 特征头：对齐 DINOv3 特征
        self.feat_head = nn.Conv2d(128, 768, 1)

    def forward(self, x):
        feat = self.encoder(x)
        sr_out = self.sr_head(feat)    # 超分输出
        feat_out = self.feat_head(feat)  # 特征输出
        return sr_out, feat_out

# 初始化学生模型
student_model = MambaHyperSpectralSR(in_channels=3, out_channels=31)
if torch.cuda.is_available():
    student_model = student_model.cuda()

# ====================== 3. 损失函数 =======================
criterion_recon = nn.L1Loss()  # 超分重建损失
criterion_distill = nn.MSELoss()  # 知识蒸馏损失（对齐 DINOv3 特征）

# 优化器
optimizer = optim.AdamW(student_model.parameters(), lr=1e-4)

# ====================== 4. 前向 + 蒸馏训练（核心！）=======================
def train_step(img_lr, img_hr_hyper):
    if torch.cuda.is_available():
        img_lr = img_lr.cuda()
        img_hr_hyper = img_hr_hyper.cuda()

    # ========== 学生：超分 + 提取特征 ==========
    sr_out, student_feat = student_model(img_lr)

    # ========== 教师：DINOv3 特征 ==========
    with torch.no_grad():
        teacher_feat = teacher_model(img_lr)[:, 0]  # DINOv3 特征

    # ========== 损失计算 ==========
    loss_recon = criterion_recon(sr_out, img_hr_hyper)
    loss_distill = criterion_distill(student_feat.mean(dim=[2,3]), teacher_feat)
    total_loss = loss_recon + 0.1 * loss_distill  # 蒸馏权重可调

    # ========== 反向传播 ==========
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    return total_loss.item(), loss_recon.item(), loss_distill.item()

# ====================== 5. 测试运行 =======================
if __name__ == "__main__":
    # 模拟输入
    lr_img = torch.randn(1, 3, 256, 256)   # 低分辨率 RGB
    hr_hyper = torch.randn(1, 31, 256, 256) # 高分辨率高光谱

    # 训练一步
    loss, recon_loss, distill_loss = train_step(lr_img, hr_hyper)

    print("✅ 训练成功！")
    print(f"总损失: {loss:.4f}")
    print(f"重建损失: {recon_loss:.4f}")
    print(f"蒸馏损失(DINOv3特征): {distill_loss:.4f}")