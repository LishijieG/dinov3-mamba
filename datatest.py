import os
import numpy as np
import scipy.io as sio
from pathlib import Path

def read_cave_ms(ms_path):
    """读取CAVE原生.ms二进制文件（标准格式：512×512×31，uint16）"""
    try:
        # 读取二进制数据并reshape为标准尺寸
        data = np.fromfile(ms_path, dtype=np.uint16)
        # 尝试CAVE标准尺寸（512,512,31），如果尺寸不对会报错
        hsi = data.reshape(512, 512, 31)
        return hsi.astype(np.float32) / 65535.0  # 归一化到0~1
    except Exception as e:
        print(f"❌ 读取.ms文件失败 {ms_path}：{e}")
        return None

def analyze_mat_file(mat_path):
    """解析.mat文件，返回数据维度、key、数据类型"""
    try:
        mat = sio.loadmat(mat_path)
        info = {
            "path": mat_path,
            "keys": [],
            "hsi_info": None
        }
        # 遍历所有key，筛选有效高光谱数据
        for key in mat.keys():
            if key.startswith('__'):
                continue
            info["keys"].append(key)
            # 检查是否是3维高光谱数据
            if isinstance(mat[key], np.ndarray) and mat[key].ndim == 3:
                hsi = mat[key]
                info["hsi_info"] = {
                    "shape": hsi.shape,  # (H,W,C)
                    "dtype": str(hsi.dtype),
                    "min": float(hsi.min()),
                    "max": float(hsi.max())
                }
        return info
    except Exception as e:
        print(f"❌ 解析.mat文件失败 {mat_path}：{e}")
        return None

def traverse_cave_dataset(root_dir):
    """遍历CAVE数据集根目录（X/Y/Z），输出所有文件信息"""
    # 检查根目录是否存在
    root = Path(root_dir)
    if not root.exists():
        print(f"❌ CAVE根目录不存在：{root_dir}")
        return

    # 定义要遍历的子文件夹（X/Y/Z）
    sub_dirs = ["X", "Y", "Z"]
    all_files = {
        "mat_files": [],  # .mat文件列表
        "ms_files": [],   # .ms/.ms.mat文件列表
        "other_files": [] # 其他文件
    }

    print("="*60)
    print(f"📂 开始遍历CAVE数据集：{root_dir}")
    print("="*60)

    # 遍历X/Y/Z文件夹
    for sub_dir in sub_dirs:
        dir_path = root / sub_dir
        if not dir_path.exists():
            print(f"\n⚠️ 文件夹不存在：{dir_path}")
            continue

        print(f"\n📁 文件夹：{dir_path}")
        print("-"*40)

        # 遍历当前文件夹下的所有文件
        for file_path in dir_path.iterdir():
            if file_path.is_dir():
                continue  # 跳过子文件夹（如果有）

            # 基本文件信息
            file_name = file_path.name
            file_size = file_path.stat().st_size / 1024 / 1024  # 转换为MB
            print(f"文件名：{file_name} | 大小：{file_size:.2f} MB")

            # 分类文件类型
            if file_name.endswith(".mat"):
                all_files["mat_files"].append(str(file_path))
                # 解析.mat文件详情
                mat_info = analyze_mat_file(str(file_path))
                if mat_info and mat_info["hsi_info"]:
                    print(f"  → 高光谱数据：维度{mat_info['hsi_info']['shape']} | 类型{mat_info['hsi_info']['dtype']} | 值域[{mat_info['hsi_info']['min']:.4f}, {mat_info['hsi_info']['max']:.4f}]")
                elif mat_info:
                    print(f"  → 无3维高光谱数据 | 包含key：{mat_info['keys']}")

            elif "_ms" in file_name or file_name.endswith(".ms"):
                all_files["ms_files"].append(str(file_path))
                # 解析.ms文件详情
                hsi = read_cave_ms(str(file_path))
                if hsi is not None:
                    print(f"  → 高光谱数据：维度{hsi.shape} | 值域[{hsi.min():.4f}, {hsi.max():.4f}]")

            else:
                all_files["other_files"].append(str(file_path))
                print(f"  → 非高光谱文件（格式未知）")

    # 输出统计总结
    print("\n" + "="*60)
    print("📊 数据集统计总结")
    print("="*60)
    print(f".mat文件总数：{len(all_files['mat_files'])}")
    print(f".ms文件总数：{len(all_files['ms_files'])}")
    print(f"其他文件总数：{len(all_files['other_files'])}")

    # 给出使用建议
    print("\n💡 使用建议：")
    if len(all_files["mat_files"]) > 0:
        print("✅ 存在.mat文件：可直接使用原有CAVEDataset代码，根目录指定为 →", root_dir)
    if len(all_files["ms_files"]) > 0:
        print("✅ 存在.ms文件：需修改CAVEDataset代码，添加read_cave_ms函数读取.ms文件")
    if len(all_files["mat_files"]) == 0 and len(all_files["ms_files"]) == 0:
        print("❌ 未找到高光谱数据文件（.mat/.ms），请检查数据集路径！")

if __name__ == "__main__":
    # ========== 关键：修改为你的CAVE数据集根目录 ==========
    CAVE_ROOT = "/root/autodl-tmp/CAVE"
    # 执行遍历分析
    traverse_cave_dataset(CAVE_ROOT)