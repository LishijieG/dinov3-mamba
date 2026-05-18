import os
import torch
from torch.utils.data import Dataset
import scipy.io as sio
import numpy as np
import random


# ==================== 通用高光谱数据集基类 ====================
class HSIDataset(Dataset):
    """
    统一接口：__getitem__ 返回 (rgb, hsi)
    - rgb: [3, H, W]  RGB 输入
    - hsi: [C, H, W]  高光谱目标（无标签时返回占位张量）

    参数:
        root:          数据集根目录
        is_labeled:    True=有标签（返回 RGB+HSI），False=无标签（只返回 RGB）
        out_channels:  HSI 通道数（用于无标签时的兼容性检查）
        augment:       是否启用数据增强（随机翻转/旋转）
    """

    def __init__(self, root, is_labeled=True, out_channels=31, augment=False):
        self.root = root
        self.is_labeled = is_labeled
        self.out_channels = out_channels
        self.augment = augment and is_labeled  # 只对有标签数据增强
        self.rgb_list = []
        self.hsi_list = []
        self._load_data()

    def _load_data(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.rgb_list)

    def __getitem__(self, idx):
        rgb = self.rgb_list[idx]

        if self.is_labeled:
            hsi = self.hsi_list[idx]
        else:
            # 最小占位张量，不再硬编码，节省显存
            # 无标签数据的 HSI 在训练中被丢弃，只需保证返回合法张量
            hsi = np.zeros((1, 1, 1), dtype=np.float32)

        rgb_tensor = torch.from_numpy(rgb).float()
        hsi_tensor = torch.from_numpy(hsi).float()

        # 数据增强：随机翻转和 90° 旋转（有标签数据专用）
        if self.augment:
            rgb_tensor, hsi_tensor = self._random_augment(rgb_tensor, hsi_tensor)

        return rgb_tensor, hsi_tensor

    @staticmethod
    def _random_augment(rgb, hsi):
        """
        同步增强 RGB 和 HSI（保持空间对齐）
        rgb: [3, H, W]  hsi: [C, H, W]
        """
        # 随机水平翻转
        if random.random() > 0.5:
            rgb = torch.flip(rgb, dims=[2])
            hsi = torch.flip(hsi, dims=[2])

        # 随机垂直翻转
        if random.random() > 0.5:
            rgb = torch.flip(rgb, dims=[1])
            hsi = torch.flip(hsi, dims=[1])

        # 随机 90° 旋转（0°, 90°, 180°, 270°）
        k = random.randint(0, 3)
        if k > 0:
            rgb = torch.rot90(rgb, k=k, dims=[1, 2])
            hsi = torch.rot90(hsi, k=k, dims=[1, 2])

        return rgb, hsi


# ==================== CAVE 数据集 ====================
class CAVEDataset(HSIDataset):
    """
    CAVE 高光谱数据集 (31 个波段，400-700nm)
    """

    def __init__(self, root, is_labeled=True, is_test=False, out_channels=31, augment=False, labeled_ratio=0.8):
        self.labeled_ratio = labeled_ratio
        self.is_test = is_test
        # 测试集强制有标签且关闭增强
        super().__init__(root, is_labeled=(True if is_test else is_labeled),
                         out_channels=out_channels,
                         augment=(False if is_test else augment))

    def _load_data(self):
        mat_files = []
        for root_dir, dirs, files in os.walk(self.root):
            for f in files:
                if f.endswith('.mat') and f != 'CAVE.mat':
                    mat_files.append(os.path.join(root_dir, f))

        if len(mat_files) == 0:
            print(f"警告：在 {self.root} 中没有找到 .mat 文件")
            return

        mat_files.sort()  # 保证可复现

        split_idx = max(1, int(len(mat_files) * self.labeled_ratio))

        # 【核心隔离】：精细化场景分离
        if self.is_test:
            selected_files = mat_files[split_idx:]  # 盲测：剩下的 20% 场景
            tag = "盲测"
        elif self.is_labeled:
            selected_files = mat_files[:split_idx]  # 有标签训练：前 80% 场景
            tag = "有标签训练"
        else:
            selected_files = mat_files  # 无标签：全部场景
            tag = "无标签训练"

        for mat_path in selected_files:
            try:
                mat = sio.loadmat(mat_path)
                hsi = None
                for key in mat.keys():
                    if not key.startswith('__') and isinstance(mat[key], np.ndarray) and mat[key].ndim == 3:
                        hsi = mat[key].astype(np.float32)
                        break

                if hsi is None or hsi.shape[-1] < 29:
                    continue

                # 归一化
                if hsi.max() > 255.0:
                    hsi = hsi / 65535.0
                elif hsi.max() > 1.0:
                    hsi = hsi / 255.0

                rgb = np.stack([hsi[..., 28], hsi[..., 16], hsi[..., 6]], axis=-1)
                rgb = np.clip(rgb, 0, 1)

                # 【极速优化】：换用 PyTorch 极速插值
                rgb = np.transpose(rgb, (2, 0, 1))
                hsi = np.transpose(hsi, (2, 0, 1))

                h, w = rgb.shape[1], rgb.shape[2]
                if h != 128 or w != 128:
                    rgb_t = torch.from_numpy(rgb).unsqueeze(0)
                    hsi_t = torch.from_numpy(hsi).unsqueeze(0)
                    rgb = torch.nn.functional.interpolate(rgb_t, size=(128, 128), mode='bilinear',
                                                          align_corners=False).squeeze(0).numpy()
                    hsi = torch.nn.functional.interpolate(hsi_t, size=(128, 128), mode='bilinear',
                                                          align_corners=False).squeeze(0).numpy()

                self.rgb_list.append(rgb)
                self.hsi_list.append(hsi)

            except Exception as e:
                print(f"读取 {os.path.basename(mat_path)} 时出错: {e}")
                continue

        print(f"CAVE {tag}数据集：{len(self.rgb_list)} 个样本")


# ==================== PaviaU 数据集 ====================
class PaviaUDataset(HSIDataset):
    """
    PaviaU 遥感高光谱数据集（103 个波段，400-850nm）
    从大图中切分 128×128 的 patch
    """

    def __init__(self, root, is_labeled=True, is_test=False, out_channels=103, augment=False, labeled_ratio=0.8):
        self.labeled_ratio = labeled_ratio
        self.is_test = is_test
        super().__init__(root, is_labeled=(True if is_test else is_labeled),
                         out_channels=out_channels,
                         augment=(False if is_test else augment))

    def _load_data(self):
        mat_path = os.path.join(self.root, 'PaviaU.mat')
        if not os.path.exists(mat_path):
            raise FileNotFoundError(f"PaviaU.mat 不存在于 {self.root}")

        mat = sio.loadmat(mat_path)
        hsi = mat['paviaU'].astype(np.float32)
        hsi = (hsi - hsi.min()) / (hsi.max() - hsi.min() + 1e-8)

        # 提取 RGB（R=640nm 附近, G=550nm 附近, B=470nm 附近）
        rgb = np.stack([hsi[..., 60], hsi[..., 30], hsi[..., 10]], axis=-1)
        rgb = np.clip(rgb, 0, 1)

        # 切分 patch
        all_rgb_patches = []
        all_hsi_patches = []
        h, w, _ = rgb.shape
        patch_size = 128
        stride = 64

        for i in range(0, h - patch_size + 1, stride):
            for j in range(0, w - patch_size + 1, stride):
                rgb_patch = rgb[i:i + patch_size, j:j + patch_size, :]
                hsi_patch = hsi[i:i + patch_size, j:j + patch_size, :]

                rgb_patch = np.transpose(rgb_patch, (2, 0, 1))
                hsi_patch = np.transpose(hsi_patch, (2, 0, 1))

                all_rgb_patches.append(rgb_patch)
                all_hsi_patches.append(hsi_patch)

        total = len(all_rgb_patches)
        split_idx = max(1, int(total * self.labeled_ratio))

        # 【核心隔离】：精准切分训练与盲测集
        if self.is_test:
            self.rgb_list = all_rgb_patches[split_idx:]
            self.hsi_list = all_hsi_patches[split_idx:]
            tag = "盲测"
        elif self.is_labeled:
            self.rgb_list = all_rgb_patches[:split_idx]
            self.hsi_list = all_hsi_patches[:split_idx]
            tag = "有标签训练"
        else:
            self.rgb_list = all_rgb_patches
            self.hsi_list = []
            tag = "无标签训练"

        print(f"PaviaU {tag}数据集：{len(self.rgb_list)} 个 patch")


# ==================== Harvard 数据集 ====================
class HarvardDataset(HSIDataset):
    """
    Harvard 高光谱数据集（自动对齐 31 个波段）
    """

    def __init__(self, root, is_labeled=True, is_test=False, out_channels=31, augment=False, labeled_ratio=0.8):
        self.labeled_ratio = labeled_ratio
        self.is_test = is_test
        super().__init__(root, is_labeled=(True if is_test else is_labeled),
                         out_channels=out_channels,
                         augment=(False if is_test else augment))

    def _load_data(self):
        all_rgb = []
        all_hsi = []

        # 直接读取 root 目录下的所有 .mat 文件
        file_names = sorted([f for f in os.listdir(self.root) if f.endswith('.mat')])

        for mat_name in file_names:
            mat_path = os.path.join(self.root, mat_name)
            try:
                mat = sio.loadmat(mat_path)
                hsi = None

                # 遍历寻找包含高光谱数据的 3D 矩阵
                for key in ['hsi', 'cube', 'data', 'image', 'ref']:
                    if key in mat:
                        hsi = mat[key].astype(np.float32)
                        break

                if hsi is None:
                    for key in mat.keys():
                        if not key.startswith('__') and isinstance(mat[key], np.ndarray) and mat[key].ndim == 3:
                            hsi = mat[key].astype(np.float32)
                            break

                if hsi is None or hsi.ndim != 3:
                    continue

                # 归一化
                hsi = hsi / 65535.0 if hsi.max() > 1.0 else hsi

                c = hsi.shape[-1]
                # 提取 RGB（近似）
                rgb = np.stack([
                    hsi[..., min(30, c - 1)],
                    hsi[..., min(20, c - 1)],
                    hsi[..., min(10, c - 1)]
                ], axis=-1)
                rgb = np.clip(rgb, 0, 1)

                # PyTorch 插值加速
                rgb = np.transpose(rgb, (2, 0, 1))
                hsi = np.transpose(hsi, (2, 0, 1))

                h, w = rgb.shape[1], rgb.shape[2]
                if h != 128 or w != 128:
                    rgb_t = torch.from_numpy(rgb).unsqueeze(0)
                    hsi_t = torch.from_numpy(hsi).unsqueeze(0)

                    rgb = torch.nn.functional.interpolate(rgb_t, size=(128, 128), mode='bilinear',
                                                          align_corners=False).squeeze(0).numpy()
                    hsi = torch.nn.functional.interpolate(hsi_t, size=(128, 128), mode='bilinear',
                                                          align_corners=False).squeeze(0).numpy()

                all_rgb.append(rgb)
                all_hsi.append(hsi)
            except Exception as e:
                print(f"读取 {mat_name} 时出错: {e}")
                continue

        total = len(all_rgb)
        split_idx = max(1, int(total * self.labeled_ratio))

        # 【核心隔离】：精准切分
        if self.is_test:
            self.rgb_list = all_rgb[split_idx:]
            self.hsi_list = all_hsi[split_idx:]
            tag = "盲测"
        elif self.is_labeled:
            self.rgb_list = all_rgb[:split_idx]
            self.hsi_list = all_hsi[:split_idx]
            tag = "有标签训练"
        else:
            self.rgb_list = all_rgb
            self.hsi_list = []
            tag = "无标签训练"

        print(f"Harvard {tag}数据集：{len(self.rgb_list)} 个样本")


# ==================== 数据集工厂 ====================
DATASET_CONFIG = {
    'CAVE': {'class': CAVEDataset, 'out_channels': 31},
    'PaviaU': {'class': PaviaUDataset, 'out_channels': 103},
    'Harvard': {'class': HarvardDataset, 'out_channels': 31},  # 已同步为安全的 31 波段
}


def get_hsi_dataset(dataset_name, root, is_labeled=True, is_test=False, augment=False, labeled_ratio=0.8):
    """
    数据集工厂函数

    参数:
        dataset_name:  'CAVE' / 'PaviaU' / 'Harvard'
        root:          数据集根目录
        is_labeled:    True=有标签, False=无标签
        is_test:       True=盲测集（强制开启标签并关闭数据增强）
        augment:       是否启用数据增强（仅对有标签训练集有效）
        labeled_ratio: 有标签数据的比例（0.0~1.0）
    """
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"不支持的数据集：{dataset_name}，可选: {list(DATASET_CONFIG.keys())}")

    config = DATASET_CONFIG[dataset_name]
    return config['class'](
        root=root,
        is_labeled=is_labeled,
        is_test=is_test,  # 完美传递盲测参数
        out_channels=config['out_channels'],
        augment=augment,
        labeled_ratio=labeled_ratio
    )


def get_dataset_channels(dataset_name):
    """获取数据集的 HSI 通道数"""
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"不支持的数据集：{dataset_name}")
    return DATASET_CONFIG[dataset_name]['out_channels']