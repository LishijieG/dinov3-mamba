import torch
import numpy as np

# 加载模型（关闭警告，安全加载）
model_path = "BEST_MODEL_PaviaU_SAM4.74_PSNR31.36.pth"
checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

print("="*50)
print(" 模型加载成功 ✅")
print("="*50)

# 显示模型里保存的所有内容
print("模型内部存储的内容：")
for key in checkpoint.keys():
    print(f"- {key}")

print("\n" + "="*50)
print(" 模型性能指标（自动读取）")
print("="*50)

# 自动读取 PSNR / SAM
if "psnr" in checkpoint:
    print(f"✅ PSNR: {checkpoint['psnr']:.2f}")
if "SAM" in checkpoint:
    print(f"✅ SAM: {checkpoint['SAM']:.2f}")
if "sam" in checkpoint:
    print(f"✅ SAM: {checkpoint['sam']:.2f}")
if "best_psnr" in checkpoint:
    print(f"✅ Best PSNR: {checkpoint['best_psnr']:.2f}")
if "best_sam" in checkpoint:
    print(f"✅ Best SAM: {checkpoint['best_sam']:.2f}")

print("\n🎉 模型有效，可直接用于训练/测试！")