import os
import sys
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.append("/home/lsj/dn")

from model import DINO_HMamba

# 👇 【重要】请把这里换成你最新跑出来的那个 SAM 3.18 的真实文件名！
WEIGHT_PATH = "BEST_MODEL_PaviaU_SAM3.16_PSNR20.89.pth"


def main():
    print("=" * 60)
    print(f"🔍 启动深度诊断：检查 {WEIGHT_PATH}")
    print("=" * 60)

    if not os.path.exists(WEIGHT_PATH):
        print(f"❌ 致命错误：当前目录下找不到文件 {WEIGHT_PATH} ！")
        print("💡 提示：用 ls 命令确认一下你当前目录到底有哪些 .pth 文件。")
        return

    # 1. 探查文件内部
    print("\n[第一步] 探查 .pth 文件内部...")
    state_dict = torch.load(WEIGHT_PATH, map_location="cpu")
    # 模拟 train_ddp.py 里的 DDP 权重清洗
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    print(f"✅ 文件读取成功，共包含 {len(new_state_dict)} 层权重。")

    # 随机找一层看看它里面的数字大不大
    sample_key = list(new_state_dict.keys())[10]
    sample_tensor = new_state_dict[sample_key]
    print(f"📊 抽查第10层 [{sample_key}] 的绝对范数: {sample_tensor.norm().item():.4f}")

    # 2. 初始化网络
    print("\n[第二步] 初始化 DINO_HMamba 网络...")
    model = DINO_HMamba(dino_dim=1024, out_channels=103)  # 假设是 PaviaU (103通道, ViT-L 1024维)

    # 记录加载前的随机初始化状态
    random_weight = model.state_dict()[sample_key].clone()

    # 3. 强制加载权重并捕获日志
    print("\n[第三步] 执行加载 (load_state_dict)...")
    load_status = model.load_state_dict(new_state_dict, strict=False)

    missing = len(load_status.missing_keys)
    unexpected = len(load_status.unexpected_keys)

    print(f"❌ 丢失的层 (网络里有，但文件里没有): {missing} 个")
    if missing > 0:
        print(f"   👀 示例: {load_status.missing_keys[:3]}")

    print(f"❓ 多余的层 (文件里有，但网络里不需要): {unexpected} 个")
    if unexpected > 0:
        print(f"   👀 示例: {load_status.unexpected_keys[:3]}")

    # 4. 验证权重是否真的注入了
    print("\n[第四步] 验证权重注入结果...")
    loaded_weight = model.state_dict()[sample_key]
    diff = (random_weight - loaded_weight).abs().sum().item()

    print("=" * 60)
    if missing == len(model.state_dict()):
        print("🚨 终极诊断：【全部加载失败】！")
        print("原因：文件的 Key 前缀和网络的完全对不上，PyTorch 直接全部跳过了！")
        print("所以你测出来的 SAM 20.05 完全是随机模型的水平。")
    elif diff == 0:
        print("🚨 终极诊断：【加载静默失效】！")
        print("原因：虽然没有全丢，但核心权重根本没被修改，依然是初始化的随机数！")
    else:
        print("✅ 终极诊断：【权重已完美注入】！")
        print("如果加载完美但 SAM 还是 20.05，唯一的解释就是：你上传的这个 .pth 文件，本身就是一个没训练过的废弃文件。")
    print("=" * 60)


if __name__ == "__main__":
    main()