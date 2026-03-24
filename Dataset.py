import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold

# ==========================
# EMG Dataset（可直接保存/加载）
# ==========================
class EMGDataset(Dataset):
    def __init__(self, clean_dir=None, noise_dir=None, channels=None, split='train', save_path=None, load_path=None):
        """
        clean_dir: 干净信号文件夹
        noise_dir: 噪声信号文件夹
        channels: 通道列表
        split: 'train' 或 'test'
        save_path: 保存 .pt 文件路径
        load_path: 已存在的 .pt 文件路径，优先加载
        """
        self.samples = None
        self.labels = None

        if load_path and os.path.exists(load_path):
            # 直接加载
            data = torch.load(load_path)
            self.samples = data['samples']
            self.labels = data['labels']
            print(f"Loaded {split} dataset from {load_path}, size: {len(self.samples)}")
            return

        if clean_dir is None or noise_dir is None or channels is None:
            raise ValueError("没有提供 CSV 路径或通道列表，无法创建数据集")

        window_size = 512
        self.samples_list = []
        self.labels_list = []

        for sr_folder in os.listdir(clean_dir):
            clean_sr_path = os.path.join(clean_dir, sr_folder)
            noise_sr_path = os.path.join(noise_dir, sr_folder)
            if not os.path.isdir(clean_sr_path):
                continue

            for channel in channels:
                clean_files = [f for f in os.listdir(clean_sr_path) if channel in f]
                noise_files = [f for f in os.listdir(noise_sr_path) if channel in f]
                if not clean_files or not noise_files:
                    print(f"Missing {channel} in {sr_folder}")
                    continue

                clean_signal = np.loadtxt(os.path.join(clean_sr_path, clean_files[0]), delimiter=',')
                noise_signal = np.loadtxt(os.path.join(noise_sr_path, noise_files[0]), delimiter=',')

                min_len = min(len(clean_signal), len(noise_signal))
                clean_signal = clean_signal[:min_len]
                noise_signal = noise_signal[:min_len]

                num_samples = min_len // window_size
                if num_samples == 0:
                    continue

                clean_signal = clean_signal[:num_samples * window_size].reshape(num_samples, window_size)
                noise_signal = noise_signal[:num_samples * window_size].reshape(num_samples, window_size)

                split_idx = int(num_samples * 0.8)
                if split == 'train':
                    self.samples_list.append(noise_signal[:split_idx])
                    self.labels_list.append(clean_signal[:split_idx])
                else:
                    self.samples_list.append(noise_signal[split_idx:])
                    self.labels_list.append(clean_signal[split_idx:])

        if len(self.samples_list) == 0:
            raise ValueError("No data found!")

        self.samples = torch.tensor(np.concatenate(self.samples_list, axis=0), dtype=torch.float32).unsqueeze(1)
        self.labels = torch.tensor(np.concatenate(self.labels_list, axis=0), dtype=torch.float32).unsqueeze(1)
        print(f"{split} dataset size: {len(self.samples)}")

        if save_path:
            torch.save({'samples': self.samples, 'labels': self.labels}, save_path)
            print(f"{split} dataset saved to {save_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]


# ==========================
# 五折交叉验证
# ==========================
def get_kfold_loaders(dataset, batch_size=32):
    kf = KFold(n_splits=5, shuffle=False)
    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        yield fold, train_loader, val_loader


# ==========================
# 主程序示例
# ==========================
if __name__ == "__main__":
    clean_dir = "../data/clean"
    noise_dir = "../data/noise"
    channels = ['NE1', 'NE2', 'NHX', 'NHY']

    # 第一次运行：从 CSV 生成 .pt 文件
    train_dataset = EMGDataset(
        clean_dir=clean_dir,
        noise_dir=noise_dir,
        channels=channels,
        split='train',
        save_path="train_dataset.pt"
    )

    test_dataset = EMGDataset(
        clean_dir=clean_dir,
        noise_dir=noise_dir,
        channels=channels,
        split='test',
        save_path="test_dataset.pt"
    )

    # 之后训练网络时可以直接加载：
    # train_dataset = EMGDataset(load_path="train_dataset.pt")
    # test_dataset = EMGDataset(load_path="test_dataset.pt")

    print(f"Final Train Size: {len(train_dataset)}")
    print(f"Final Test Size: {len(test_dataset)}")

    # 五折交叉验证示例
    for fold, train_loader, val_loader in get_kfold_loaders(train_dataset):
        print(f"Fold {fold+1} Train batches: {len(train_loader)}")
        print(f"Fold {fold+1} Val batches: {len(val_loader)}")