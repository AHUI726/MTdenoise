# -*- coding: utf-8 -*-
# 训练数据生成（峰峰值版）

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


# =========================
# 固定分段
# =========================
def create_fixed_segments(data, sample_length):
    data = np.array(data)
    total_length = len(data)
    num_samples = total_length // sample_length
    trimmed = data[:num_samples * sample_length]
    return trimmed.reshape(num_samples, sample_length)


# =========================
# 1️⃣ Square Wave Noise
# =========================
def add_square_wave_noise(clean, fs,
                          amp_ratio=(0.5, 3),
                          duration_range=(0.5, 3.0),
                          duty_range=(0.1, 0.6)):

    noisy = np.copy(clean)
    num_samples, num_points = noisy.shape

    for i in range(num_samples):
        ptp = np.ptp(clean[i])
        duration = np.random.uniform(*duration_range)
        width = int(duration * fs)

        if width >= num_points:
            continue

        start = np.random.randint(0, num_points - width)
        duty = np.random.uniform(*duty_range)
        high_width = int(width * duty)

        amplitude = np.random.uniform(*amp_ratio) * ptp
        sign = np.random.choice([-1, 1])

        noisy[i, start:start + high_width] += sign * amplitude

    return noisy


# =========================
# 2️⃣ Triangle Wave Noise
# =========================
def add_triangle_wave_noise(clean, fs,
                            amp_ratio=(0.5, 1.5),
                            duration_range=(0.1, 0.2)):

    noisy = np.copy(clean)
    num_samples, num_points = noisy.shape

    for i in range(num_samples):
        ptp = np.ptp(clean[i])
        duration = np.random.uniform(*duration_range)
        width = int(duration * fs)

        if width >= num_points or width < 2:
            continue

        start = np.random.randint(0, num_points - width)
        end = start + width

        amplitude = np.random.uniform(*amp_ratio) * ptp
        sign = np.random.choice([-1, 1])

        t = np.linspace(0, 1, width)
        triangle = 2 * np.abs(2 * (t - np.floor(t + 0.5))) - 1
        triangle = sign * amplitude * triangle

        noisy[i, start:end] += triangle

    return noisy


# =========================
# 3️⃣ Impulse Noise
# =========================
def add_impulse_noise(clean, fs,
                      amp_ratio=(1.5, 3.5),
                      duration_range=(0.01, 0.1)):

    noisy = np.copy(clean)
    num_samples, num_points = noisy.shape

    for i in range(num_samples):
        ptp = np.ptp(clean[i])
        duration = np.random.uniform(*duration_range)
        width = int(duration * fs)

        if width < 2 or width >= num_points:
            continue

        start = np.random.randint(0, num_points - width)

        amplitude = np.random.uniform(*amp_ratio) * ptp
        t = np.linspace(-1, 1, width)
        gaussian = amplitude * np.exp(-(t ** 2) / 0.1)

        noisy[i, start:start + width] += gaussian

    return noisy

# =========================
# ⭐ 加噪（每通道每样本独立随机噪声）
# =========================
def add_noise(clean_channels, fs):
    noisy_channels = [np.copy(ch) for ch in clean_channels]

    num_segments = clean_channels[0].shape[0] # 几个段
    num_channels = len(clean_channels) # 4

    for seg_idx in range(num_segments):
        for ch_idx in range(num_channels):

            # 每个通道每个 segment 随机选择噪声类型
            # 根据采样率选择噪声类型
            if fs == 2400:
                noise_type = np.random.choice(['impulse', 'triangle'])  # 不加 square
            else:
                noise_type = np.random.choice(['impulse', 'square', 'triangle'])

            segment = noisy_channels[ch_idx][seg_idx:seg_idx+1]

            if noise_type == 'impulse':
                segment = add_impulse_noise(segment, fs)
            elif noise_type == 'square':
                segment = add_square_wave_noise(segment, fs)
            elif noise_type == 'triangle':
                segment = add_triangle_wave_noise(segment, fs)

            noisy_channels[ch_idx][seg_idx:seg_idx+1] = segment

    return noisy_channels

# =========================
# 画图函数
# =========================
def plot_clean_vs_noisy(clean_data, noisy_data, sample_index=0):

    channel_names = ["EX", "EY", "HX", "HY"]
    y_units = ['mV/km', 'mV/km', 'nT', 'nT']

    plt.rcParams.update({
        'font.size': 32,
        'axes.titlesize': 34,
        'axes.labelsize': 30,
        'xtick.labelsize': 26,
        'ytick.labelsize': 26,
        'legend.fontsize': 28
    })

    fig, axes = plt.subplots(
        4, 2,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={'hspace': 0.12, 'wspace': 0.25}
    )

    segment_length = clean_data[0].shape[1]
    time = np.arange(segment_length)

    for i in range(4):
        clean = clean_data[i][sample_index]
        noisy = noisy_data[i][sample_index]

        ymin_c, ymax_c = clean.min(), clean.max()
        pad_c = 0.1 * (ymax_c - ymin_c)
        axes[i, 0].set_ylim(ymin_c - pad_c, ymax_c + pad_c)

        ymin_n, ymax_n = noisy.min(), noisy.max()
        pad_n = 0.1 * (ymax_n - ymin_n)
        axes[i, 1].set_ylim(ymin_n - pad_n, ymax_n + pad_n)

        axes[i, 0].plot(time, clean, color='black', linewidth=2.5, label=channel_names[i])
        axes[i, 0].set_ylabel(y_units[i])

        axes[i, 1].plot(time, noisy, color='black', linewidth=2.5, label=channel_names[i])

        axes[i, 0].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.8)
        axes[i, 1].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.8)

        if i < 3:
            axes[i, 0].tick_params(labelbottom=False)
            axes[i, 1].tick_params(labelbottom=False)
        else:
            axes[i, 0].set_xlabel("Samples")
            axes[i, 1].set_xlabel("Samples")

    fig.align_ylabels()
    plt.subplots_adjust(left=0.15, right=0.95, top=0.91, bottom=0.12)
    plt.show()

# =========================
# 主函数（支持批量处理）
# =========================
def process_dataset(fs, suffix):
    sample_length = 512
    input_path = f"../data/clean/{fs}HZ"
    output_path = f"../data/noise/{fs}HZ"
    channels = ["NE1", "NE2", "NHX", "NHY"]

    all_clean_raw = []

    # ===== 读取所有通道 =====
    for ch in channels:
        input_file = f"A.{ch}-{suffix}.csv"
        print(f"Processing {input_file}")
        full_path = os.path.join(input_path, input_file)
        data = pd.read_csv(full_path, header=None)
        signal = data.iloc[:, 0].values
        clean = create_fixed_segments(signal, sample_length)
        all_clean_raw.append(clean)

    for idx, ch in enumerate(all_clean_raw):
        print(f"Channel {idx} shape: {ch.shape}")

    # ===== 加噪 =====
    all_noisy_raw = add_noise(all_clean_raw, fs)

    # ===== 保存 CSV =====
    os.makedirs(output_path, exist_ok=True)

    for idx, ch in enumerate(channels):
        noisy_save_path = os.path.join(output_path, f"A.{ch}-{suffix}-noisy.csv")
        pd.DataFrame(all_noisy_raw[idx].reshape(-1, 1)).to_csv(
            noisy_save_path, index=False, header=False)
        print(f"{ch} noisy CSV saved to {noisy_save_path}")

    # ===== 画图 =====
    plot_clean_vs_noisy(all_clean_raw, all_noisy_raw, sample_index=30)

if __name__ == "__main__":
    # 批量处理三种采样率
    configs = [(2400, "STS1"), (150, "STS2"), (15, "STS3")]
    for fs, suffix in configs:
        print(f"\n===== Processing {suffix} with fs={fs} =====")
        process_dataset(fs, suffix)