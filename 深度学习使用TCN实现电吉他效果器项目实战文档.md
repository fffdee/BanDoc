# 深度学习使用TCN实现电吉他效果器项目实战文档

# 一、项目概述

## 1.1 项目背景

传统电吉他效果器（过载、失真、法兹、箱体模拟）依赖模拟电路参数调试，复刻成本高、可迁移性差。相比基础1D-CNN，TCN（Temporal Convolutional Network，时序卷积网络）通过**扩张卷积（Dilated Conv）+ 残差连接（Residual）+ 因果卷积（Causal）**，可以在较低参数量下建模更长的时域依赖，更适合拟合电吉他音色中的动态响应与谐波演化过程。

## 1.2 项目目标

- 掌握 TCN 在音频时序回归任务中的核心机制，并理解其与电吉他音色模拟的适配逻辑。
- 构建标准化 Dry/Wet 成对数据集，完成对齐、归一化、切帧、划分的完整流程。
- 实现可直接运行的 TCN 训练与推理代码，输出可试听的湿信号音频。
- 给出从环境搭建到模型落地的完整操作流程，保证可以复现。

## 1.3 核心技术栈

- 数据采集：电吉他、声卡、录音软件（Audacity/Adobe Audition）。
- 数据处理：Python、NumPy、Librosa、SciPy、SoundFile。
- 模型训练：PyTorch（TCN 架构、训练、验证、早停、模型保存）。
- 结果验证：Matplotlib（波形可视化）、SoundDevice（可选实时监听）。

## 1.4 适用范围

本项目面向希望用深度学习复刻电吉他效果器音色的学习者与开发者，重点覆盖离线训练与离线/准实时推理，不依赖嵌入式硬件即可完成完整实验闭环。

# 二、数据集准备方案（核心环节）

## 2.1 数据集核心要求

模型学习目标是“Dry -> Wet”的非线性映射，因此数据必须满足以下条件：

- 同步性：Dry/Wet 时间轴严格对齐。
- 一致性：统一采样率（推荐48kHz）、单声道、位深格式。
- 真实性：录音链路中尽量避免额外 EQ/压缩/混响。
- 多样性：覆盖轻拨、重拨、闷音、推弦、扫弦等动态场景。

## 2.2 硬件录制链路

### 2.2.1 硬件清单

- 电吉他（单线圈或双线圈均可）
- 双输入及以上声卡（可同时录 Dry/Wet）
- 目标效果器或音箱
- 电脑（可运行 PyTorch）

### 2.2.2 录制接线方式

```Plain
电吉他 -> 声卡 Input 1（直通） -> 录 Dry
电吉他 -> 效果器/音箱 -> 声卡 Input 2 -> 录 Wet
```

说明：同一段演奏同时采集 Dry/Wet，避免后期重弹导致不可对齐。

## 2.3 录制内容规范

| 录制类型 | 具体内容           | 时长建议   | 目标         |
| ---- | -------------- | ------ | ---------- |
| 单音   | 各弦长音、不同把位      | 1-2 分钟 | 学习基础谐波结构   |
| 和弦   | 开放和弦、封闭和弦、分解和弦 | 1-2 分钟 | 学习和声叠加失真特性 |
| 动态   | 同一乐句由弱到强       | 1-2 分钟 | 学习动态响应与压缩感 |
| 技巧   | 推弦、滑弦、揉弦、闷音    | 1 分钟   | 提升真实演奏泛化能力 |

## 2.4 数据集后期处理流程

### 步骤1：基础对齐

1. 在 Audacity 中导入 Dry 与 Wet。
2. 对齐起音点，裁掉首尾静音。
3. 导出 `dry_aligned.wav` 与 `wet_aligned.wav`。

### 步骤2：格式标准化

1. 转为单声道。
2. 采样率统一为 48000Hz。
3. 幅值归一化到 [-1, 1]。

### 步骤3：滑动窗口切帧

- 帧长 `frame_size=512`
- 步长 `hop_size=256`（50% overlap）
- 输入样本：Dry 帧
- 标签样本：同位置 Wet 帧

### 步骤4：时序划分训练/验证集

- 推荐 `8:2`
- 按时间顺序划分，避免破坏时序统计特征

### 步骤5：保存为 NumPy

- `X_train.npy`
- `Y_train.npy`
- `X_val.npy`
- `Y_val.npy`
- `meta.json`

## 2.5 数据集质量检查

- 抽样检查 Dry/Wet 帧是否同相位、同时间位置
- 检查是否存在削波（clipping）
- 检查数据维度是否为 `[N, 1, frame_size]`

# 三、TCN网络架构设计（适配电吉他效果器）

## 3.1 架构设计核心原则

- 采用**因果卷积**，保证实时场景下“当前输出只依赖当前及过去输入”。
- 使用**扩张卷积**指数级扩大感受野，捕捉更长时域依赖。
- 使用**残差连接**稳定训练，减少深层网络退化。
- 不使用池化层，避免音频细节和相位信息丢失。

## 3.2 TCN基础架构流程图

```Plain
Input (1, 512)
-> 1x1 Conv (1 -> 64)
-> ResidualBlock(dilation=1)
-> ResidualBlock(dilation=2)
-> ResidualBlock(dilation=4)
-> ResidualBlock(dilation=8)
-> ResidualBlock(dilation=16)
-> ResidualBlock(dilation=32)
-> ResidualBlock(dilation=64)
-> 1x1 Conv (64 -> 1)
-> Tanh
-> Output (1, 512)
```

## 3.3 残差块（ResidualBlock）结构

| 层级             | 配置                                  | 作用        |
| -------------- | ----------------------------------- | --------- |
| CausalConv1d-1 | channels->channels, k=3, dilation=d | 提取该尺度时序特征 |
| PReLU          | 可学习激活                               | 建模非线性失真行为 |
| Dropout        | 0.1（可调）                             | 抑制过拟合     |
| CausalConv1d-2 | channels->channels, k=3, dilation=d | 强化该尺度特征   |
| Residual Add   | `x + f(x)`                          | 稳定梯度传播    |

## 3.4 感受野与参数建议

- 膨胀率序列：`1, 2, 4, 8, 16, 32, 64`
- 卷积核：`k=3`
- 每个块2层卷积时，感受野约为：

`RF = 1 + 2 * (k - 1) * sum(dilation_i) = 1 + 2 * 2 * 127 = 509`

即约覆盖 509 个采样点，接近 512 帧长，适合本任务。

## 3.5 模型训练配置

- 损失函数：`Loss = 0.7 * MSE + 0.3 * L1`
- 优化器：AdamW，`lr=1e-3`，`weight_decay=1e-5`
- batch_size：16（显存不足可设8）
- epochs：60（配合早停）
- 早停：验证集连续8轮无提升则停止

# 四、模型训练与验证流程

## 4.1 训练前准备

1. 安装依赖并创建虚拟环境。
2. 放置 `dry_aligned.wav` 和 `wet_aligned.wav`。
3. 运行 `preprocess` 生成 `.npy` 数据集。
4. 运行 `train` 训练并保存最优权重。

## 4.2 训练核心流程

```Plain
1. 加载 X_train/Y_train 与 X_val/Y_val
2. 构建 TCN 模型并迁移到 CPU/GPU
3. 迭代训练：前向 -> 计算损失 -> 反向传播 -> 更新参数
4. 每轮在验证集评估，并记录 train/val loss
5. 保存 best_tcn_fx.pth（最优模型）
```

## 4.3 模型验证

- 指标验证：关注 `val_loss` 是否稳定下降
- 波形验证：对比 Dry、真实 Wet、预测 Wet 的时域波形
- 听感验证：重点检查动态响应、谐波层次、延音衰减是否自然

## 4.4 模型保存与加载

- 最优权重：`runs/best_tcn_fx.pth`
- 最后轮权重：`runs/last_tcn_fx.pth`
- 训练日志：`runs/history.json` 与 `runs/loss_curve.png`

# 五、模型推理与效果验证

## 5.1 推理核心逻辑

1. 加载 `best_tcn_fx.pth`
2. 读取新的干琴音频
3. 按训练配置进行切帧
4. 批量前向得到预测湿信号帧
5. Overlap-Add 重建完整音频并导出 wav

## 5.2 准实时推理（可选）

脚本提供 `realtime` 子命令，使用声卡输入实时采集，按块送入模型后输出，可用于低延迟监听验证。

## 5.3 效果验证标准

- 数值维度：`val_loss` 足够低（建议低于 0.003 作为起点）
- 听觉维度：失真颗粒感、动态响应、延音和高频不毛刺
- 稳定性维度：不同演奏力度下音色变化符合目标效果器特征

# 六、技术难点与解决方案

| 技术难点               | 解决方案                                       |
| ------------------ | ------------------------------------------ |
| Dry/Wet 对齐偏移导致训练失败 | 启用脚本内互相关自动对齐（`--align`），并人工复核起音点           |
| 高增益音色下高频毛刺         | 增加训练样本多样性，适当提高 `levels` 与 `channels`，减小学习率 |
| 过拟合（train降但val不降）  | 提高 dropout、增加数据、启用早停、增强动态样本                |
| 推理有拼接痕迹            | 保持 50% overlap，使用 overlap-add 重建并检查窗函数     |
| 实时延迟偏高             | 减小 block size，降低模型通道数，优先使用 GPU             |

# 七、学习进阶方向

- 用多条件输入（效果器旋钮参数）实现“单模型多音色”
- 加入频域损失（Multi-Resolution STFT Loss）进一步提升听感
- 尝试 WaveNet / HiFi-GAN 风格时域模型做音色迁移
- 做权重量化（INT8）并部署到嵌入式平台

# 八、附录（完整代码与操作命令）

## 8.1 依赖库安装命令

```Plain
pip install torch numpy librosa soundfile scipy matplotlib tqdm sounddevice
```

> 说明：`sounddevice` 仅在实时模式需要；离线训练/推理可不安装。

## 8.2 推荐项目目录

```Plain
guitar_tcn_project/
├─ audio/
│  ├─ dry_aligned.wav
│  └─ wet_aligned.wav
├─ data/
├─ runs/
└─ tcn_guitar_fx.py
```

## 8.3 完整可运行代码（`tcn_guitar_fx.py`）

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TCN 电吉他效果器建模脚本（完整可运行）

支持子命令：
1) preprocess : Dry/Wet 预处理为训练数据
2) train      : 训练 TCN 模型
3) infer      : 离线推理生成湿信号
4) realtime   : 准实时监听（可选）
"""

import argparse
import json
import random
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_audio(path: str, sr: int) -> np.ndarray:
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def peak_normalize(x: np.ndarray) -> tuple[np.ndarray, float]:
    peak = float(np.max(np.abs(x)))
    if peak < 1e-8:
        return x.astype(np.float32), 1.0
    return (x / peak).astype(np.float32), peak


def align_signals(
    dry: np.ndarray, wet: np.ndarray, sr: int, max_shift: int = 4096
) -> tuple[np.ndarray, np.ndarray, int]:
    probe_len = min(len(dry), len(wet), sr * 30)
    dry_probe = dry[:probe_len]
    wet_probe = wet[:probe_len]

    corr = signal.correlate(wet_probe, dry_probe, mode="full", method="fft")
    lags = signal.correlation_lags(len(wet_probe), len(dry_probe), mode="full")

    valid = np.abs(lags) <= max_shift
    best_lag = int(lags[valid][np.argmax(corr[valid])])

    if best_lag > 0:
        wet = wet[best_lag:]
        dry = dry[: len(wet)]
    elif best_lag < 0:
        dry = dry[-best_lag:]
        wet = wet[: len(dry)]

    n = min(len(dry), len(wet))
    return dry[:n], wet[:n], best_lag


def frame_audio(x: np.ndarray, frame_size: int, hop_size: int) -> np.ndarray:
    if len(x) < frame_size:
        pad = frame_size - len(x)
    else:
        remainder = (len(x) - frame_size) % hop_size
        pad = (hop_size - remainder) % hop_size

    x_pad = np.pad(x, (0, pad), mode="constant")
    num_frames = 1 + (len(x_pad) - frame_size) // hop_size

    frames = np.stack(
        [x_pad[i * hop_size : i * hop_size + frame_size] for i in range(num_frames)],
        axis=0,
    )
    return frames.astype(np.float32)


def overlap_add(frames: np.ndarray, hop_size: int) -> np.ndarray:
    n_frames, frame_size = frames.shape
    out_len = (n_frames - 1) * hop_size + frame_size
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)

    window = np.hanning(frame_size).astype(np.float32)
    if np.allclose(window, 0):
        window = np.ones(frame_size, dtype=np.float32)

    for i in range(n_frames):
        start = i * hop_size
        y[start : start + frame_size] += frames[i] * window
        wsum[start : start + frame_size] += window

    y /= np.clip(wsum, 1e-6, None)
    return y


class PairDataset(Dataset):
    def __init__(self, x_path: Path, y_path: Path):
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        if len(self.x) != len(self.y):
            raise ValueError("X/Y 样本数量不一致。")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.x[idx].copy())
        y = torch.from_numpy(self.y[idx].copy())
        return x, y


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.act1 = nn.PReLU(channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.act2 = nn.PReLU(channels)
        self.drop2 = nn.Dropout(dropout)

        self.scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.drop1(self.act1(self.conv1(x)))
        y = self.drop2(self.act2(self.conv2(y)))
        return x + self.scale * y


class GuitarTCN(nn.Module):
    def __init__(self, channels: int = 64, levels: int = 7, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Conv1d(1, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=2**i,
                    dropout=dropout,
                )
                for i in range(levels)
            ]
        )
        self.out_proj = nn.Sequential(
            nn.PReLU(channels),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.PReLU(channels),
            nn.Conv1d(channels, 1, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mse_weight: float,
    l1_weight: float,
) -> float:
    mse_fn = nn.MSELoss()
    l1_fn = nn.L1Loss()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss = mse_weight * mse_fn(pred, y) + l1_weight * l1_fn(pred, y)
            total += float(loss.item())
    return total / max(1, len(loader))


def save_curve(train_hist: list[float], val_hist: list[float], out_png: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(train_hist, label="train_loss")
    plt.plot(val_hist, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("TCN Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def save_wave_preview(dry: np.ndarray, wet: np.ndarray, sr: int, out_png: Path) -> None:
    n = min(len(dry), len(wet), sr * 2)
    t = np.arange(n) / sr
    plt.figure(figsize=(10, 4))
    plt.plot(t, dry[:n], label="Dry", alpha=0.75)
    plt.plot(t, wet[:n], label="Pred Wet", alpha=0.75)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Waveform Preview (First 2 Seconds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def cmd_preprocess(args) -> None:
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    dry = load_audio(args.dry, args.sr)
    wet = load_audio(args.wet, args.sr)

    if args.align:
        dry, wet, lag = align_signals(dry, wet, sr=args.sr, max_shift=args.max_shift)
    else:
        lag = 0
        n = min(len(dry), len(wet))
        dry, wet = dry[:n], wet[:n]

    dry_norm, dry_peak = peak_normalize(dry)
    wet_norm, wet_peak = peak_normalize(wet)

    x_frames = frame_audio(dry_norm, args.frame_size, args.hop_size)
    y_frames = frame_audio(wet_norm, args.frame_size, args.hop_size)

    n = min(len(x_frames), len(y_frames))
    if n < 2:
        raise RuntimeError("样本过少，至少需要 2 帧以上。")

    x = x_frames[:n][:, None, :].astype(np.float32)
    y = y_frames[:n][:, None, :].astype(np.float32)

    split = int(n * args.train_ratio)
    split = max(1, min(split, n - 1))

    np.save(out_dir / "X_train.npy", x[:split])
    np.save(out_dir / "Y_train.npy", y[:split])
    np.save(out_dir / "X_val.npy", x[split:])
    np.save(out_dir / "Y_val.npy", y[split:])

    meta = {
        "sample_rate": args.sr,
        "frame_size": args.frame_size,
        "hop_size": args.hop_size,
        "num_total_frames": int(n),
        "num_train_frames": int(split),
        "num_val_frames": int(n - split),
        "dry_peak": dry_peak,
        "wet_peak": wet_peak,
        "best_lag_samples": lag,
        "align_enabled": bool(args.align),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] 数据预处理完成，输出目录：{out_dir}")
    print(f"[INFO] 总帧数={n}, 训练帧={split}, 验证帧={n - split}, 估计对齐偏移={lag} samples")


def cmd_train(args) -> None:
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    ensure_dir(save_dir)

    with open(data_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_ds = PairDataset(data_dir / "X_train.npy", data_dir / "Y_train.npy")
    val_ds = PairDataset(data_dir / "X_val.npy", data_dir / "Y_val.npy")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[INFO] 训练设备：{device}")

    model = GuitarTCN(
        channels=args.channels,
        levels=args.levels,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )

    mse_fn = nn.MSELoss()
    l1_fn = nn.L1Loss()

    train_hist: list[float] = []
    val_hist: list[float] = []
    best_val = float("inf")
    bad_epochs = 0

    model_cfg = {
        "channels": args.channels,
        "levels": args.levels,
        "kernel_size": args.kernel_size,
        "dropout": args.dropout,
        "frame_size": int(meta["frame_size"]),
        "hop_size": int(meta["hop_size"]),
        "sr": int(meta["sample_rate"]),
    }

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = args.mse_weight * mse_fn(pred, y) + args.l1_weight * l1_fn(pred, y)
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            running += float(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.6f}")

        train_loss = running / max(1, len(train_loader))
        val_loss = evaluate(model, val_loader, device, args.mse_weight, args.l1_weight)
        scheduler.step(val_loss)

        train_hist.append(train_loss)
        val_hist.append(val_loss)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {epoch:03d}] train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | lr={lr_now:.7f}"
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val": best_val,
            "config": model_cfg,
        }

        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            ckpt["best_val"] = best_val
            torch.save(ckpt, save_dir / "best_tcn_fx.pth")
            print(f"[SAVE] best_tcn_fx.pth (val={best_val:.6f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.early_stop:
                print(f"[STOP] 触发早停：连续 {args.early_stop} 轮验证集无提升。")
                break

    torch.save(
        {
            "epoch": len(train_hist),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val": best_val,
            "config": model_cfg,
        },
        save_dir / "last_tcn_fx.pth",
    )

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"train_loss": train_hist, "val_loss": val_hist}, f, ensure_ascii=False, indent=2)

    save_curve(train_hist, val_hist, save_dir / "loss_curve.png")
    print(f"[OK] 训练完成。最优验证损失：{best_val:.6f}")
    print(f"[OK] 输出：{save_dir / 'best_tcn_fx.pth'}")


def load_model(ckpt_path: str, device: torch.device) -> tuple[nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = GuitarTCN(
        channels=cfg["channels"],
        levels=cfg["levels"],
        kernel_size=cfg["kernel_size"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


def cmd_infer(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(args.ckpt, device)

    dry = load_audio(args.input_wav, cfg["sr"])
    dry_norm, dry_peak = peak_normalize(dry)

    x_frames = frame_audio(dry_norm, cfg["frame_size"], cfg["hop_size"])
    x = x_frames[:, None, :].astype(np.float32)

    preds = []
    with torch.no_grad():
        for i in tqdm(range(0, len(x), args.batch_size), desc="Infer"):
            xb = torch.from_numpy(x[i : i + args.batch_size]).to(device)
            yb = model(xb).cpu().numpy()[:, 0, :]
            preds.append(yb)

    y_frames = np.concatenate(preds, axis=0)
    wet_norm = overlap_add(y_frames, cfg["hop_size"])[: len(dry_norm)]
    wet_norm = np.clip(wet_norm, -1.0, 1.0)
    wet_norm = (1.0 - args.dry_mix) * wet_norm + args.dry_mix * dry_norm
    wet_norm = np.clip(wet_norm, -1.0, 1.0)

    wet = np.clip(wet_norm * dry_peak, -1.0, 1.0).astype(np.float32)
    sf.write(args.output_wav, wet, cfg["sr"], subtype="PCM_24")
    print(f"[OK] 推理完成：{args.output_wav}")

    if args.preview_png:
        save_wave_preview(dry_norm, wet_norm, cfg["sr"], Path(args.preview_png))
        print(f"[OK] 预览图已保存：{args.preview_png}")


def cmd_realtime(args) -> None:
    try:
        import sounddevice as sd
    except Exception as exc:
        raise RuntimeError("实时模式需要安装 sounddevice：pip install sounddevice") from exc

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, cfg = load_model(args.ckpt, device)

    sr = cfg["sr"]
    frame_size = cfg["frame_size"]
    hop_size = cfg["hop_size"]
    block_size = args.block_size if args.block_size > 0 else hop_size

    if block_size > frame_size:
        raise ValueError("block_size 不能大于 frame_size。")
    if frame_size % block_size != 0:
        raise ValueError("frame_size 必须能被 block_size 整除，推荐 block_size=hop_size。")

    in_buffer = np.zeros(frame_size, dtype=np.float32)

    print(f"[INFO] 实时模式启动，采样率={sr}，block={block_size}，按 Ctrl+C 结束。")

    def audio_callback(indata, outdata, frames, time_info, status):
        nonlocal in_buffer
        if status:
            print(status)

        x = indata[:, 0].copy()
        in_buffer = np.roll(in_buffer, -block_size)
        in_buffer[-block_size:] = x

        xb = torch.from_numpy(in_buffer[None, None, :]).to(device)
        with torch.no_grad():
            y_block = model(xb).cpu().numpy()[0, 0, -block_size:]

        wet = np.clip(y_block, -1.0, 1.0)
        out = (1.0 - args.dry_mix) * wet + args.dry_mix * x
        outdata[:, 0] = out.astype(np.float32)

    with sd.Stream(
        samplerate=sr,
        channels=1,
        dtype="float32",
        blocksize=block_size,
        callback=audio_callback,
    ):
        while True:
            sd.sleep(1000)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TCN Guitar FX Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("preprocess", help="Dry/Wet 预处理")
    p1.add_argument("--dry", type=str, required=True, help="Dry wav 路径")
    p1.add_argument("--wet", type=str, required=True, help="Wet wav 路径")
    p1.add_argument("--out-dir", type=str, default="data", help="输出目录")
    p1.add_argument("--sr", type=int, default=48000, help="采样率")
    p1.add_argument("--frame-size", type=int, default=512, help="帧长度")
    p1.add_argument("--hop-size", type=int, default=256, help="帧移")
    p1.add_argument("--train-ratio", type=float, default=0.8, help="训练集比例")
    p1.add_argument("--max-shift", type=int, default=4096, help="最大对齐搜索范围")
    p1.add_argument("--align", action="store_true", default=True, help="开启自动对齐（默认开）")
    p1.add_argument("--no-align", dest="align", action="store_false", help="关闭自动对齐")
    p1.set_defaults(func=cmd_preprocess)

    p2 = sub.add_parser("train", help="训练 TCN")
    p2.add_argument("--data-dir", type=str, default="data", help="数据目录")
    p2.add_argument("--save-dir", type=str, default="runs", help="模型输出目录")
    p2.add_argument("--epochs", type=int, default=60)
    p2.add_argument("--batch-size", type=int, default=16)
    p2.add_argument("--lr", type=float, default=1e-3)
    p2.add_argument("--weight-decay", type=float, default=1e-5)
    p2.add_argument("--mse-weight", type=float, default=0.7)
    p2.add_argument("--l1-weight", type=float, default=0.3)
    p2.add_argument("--channels", type=int, default=64)
    p2.add_argument("--levels", type=int, default=7)
    p2.add_argument("--kernel-size", type=int, default=3)
    p2.add_argument("--dropout", type=float, default=0.1)
    p2.add_argument("--grad-clip", type=float, default=1.0)
    p2.add_argument("--early-stop", type=int, default=8)
    p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    p2.set_defaults(func=cmd_train)

    p3 = sub.add_parser("infer", help="离线推理")
    p3.add_argument("--ckpt", type=str, required=True, help="模型权重路径")
    p3.add_argument("--input-wav", type=str, required=True, help="输入 Dry wav")
    p3.add_argument("--output-wav", type=str, required=True, help="输出 Wet wav")
    p3.add_argument("--batch-size", type=int, default=64)
    p3.add_argument("--dry-mix", type=float, default=0.0, help="Dry 混合比例 0~1")
    p3.add_argument("--preview-png", type=str, default="", help="可选：输出波形预览图路径")
    p3.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    p3.set_defaults(func=cmd_infer)

    p4 = sub.add_parser("realtime", help="准实时监听（可选）")
    p4.add_argument("--ckpt", type=str, required=True, help="模型权重路径")
    p4.add_argument("--block-size", type=int, default=0, help="音频块大小，0=自动用 hop_size")
    p4.add_argument("--dry-mix", type=float, default=0.0, help="Dry 混合比例 0~1")
    p4.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    p4.set_defaults(func=cmd_realtime)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
```

## 8.4 完整操作流程（按顺序执行）

### 步骤1：创建项目目录并进入

```Plain
mkdir guitar_tcn_project
cd guitar_tcn_project
mkdir audio data runs
```

### 步骤2：保存代码文件

将上方完整代码保存为：`tcn_guitar_fx.py`

### 步骤3：安装依赖

```Plain
pip install torch numpy librosa soundfile scipy matplotlib tqdm
```

> 如需实时模式，再执行：`pip install sounddevice`

### 步骤4：放入音频

将录制并对齐后的文件放到 `audio/`：

- `audio/dry_aligned.wav`
- `audio/wet_aligned.wav`

### 步骤5：数据预处理

```Plain
python tcn_guitar_fx.py preprocess --dry audio/dry_aligned.wav --wet audio/wet_aligned.wav --out-dir data --sr 48000 --frame-size 512 --hop-size 256 --train-ratio 0.8 --align
```

### 步骤6：训练模型

```Plain
python tcn_guitar_fx.py train --data-dir data --save-dir runs --epochs 60 --batch-size 16 --lr 1e-3 --channels 64 --levels 7 --kernel-size 3 --dropout 0.1
```

### 步骤7：离线推理

```Plain
python tcn_guitar_fx.py infer --ckpt runs/best_tcn_fx.pth --input-wav audio/dry_aligned.wav --output-wav runs/pred_wet.wav --batch-size 64 --dry-mix 0.05 --preview-png runs/preview.png
```

### 步骤8（可选）：实时监听

```Plain
python tcn_guitar_fx.py realtime --ckpt runs/best_tcn_fx.pth --block-size 256 --dry-mix 0.03
```

## 8.5 结果判定建议

- 如果 `loss_curve.png` 中 val loss 持续下降且不过拟合，说明训练路径正确。
- 若听感“发闷”，可提高 `levels` 或增加高频动态样本。
- 若听感“毛刺”，可降低学习率到 `5e-4` 并延长训练轮次。

> （注：文档部分内容可能由 AI 生成）
