# train_with_test_split.py
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import Counter
import shutil

import torch
import torch.nn as nn
import torchaudio
import torchaudio.functional as F_audio
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.cuda.amp import autocast, GradScaler

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# ==================== 配置 ====================
class Config:
    SR = 32000
    DURATION = 5
    N_MELS = 128
    N_FFT = 2048
    HOP_LENGTH = 512
    FMAX = 16000
    TARGET_LENGTH = SR * DURATION  # 160000 采样点

    BATCH_SIZE = 64  # GPU 上可以开大一点
    EPOCHS = 30
    LR = 1e-3
    WEIGHT_DECAY = 1e-4

    DATA_ROOT = "./briefclef-2026/train_audio"
    CACHE_DIR = "./mel_cache_gpu"
    SAVE_PATH = "birdclef_stage1_best.pth"

    # 新增测试集配置
    TEST_SPLIT_RATIO = 0.15  # 从训练数据中分出15%作为独立测试集
    TEST_DATA_DIR = "./briefclef-2026/test_audio"  # 测试集文件存放目录

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


config = Config()
os.makedirs(config.CACHE_DIR, exist_ok=True)
os.makedirs(config.TEST_DATA_DIR, exist_ok=True)

print(f"🚀 使用设备: {config.DEVICE}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    torch.backends.cudnn.benchmark = True  # 自动优化卷积算法


# ==================== GPU 梅尔声谱图提取器 ====================
class MelExtractorGPU:
    """在 GPU 上批量提取梅尔声谱图（极快）"""

    def __init__(self, device='cuda'):
        self.device = device

        # 在 GPU 上创建梅尔滤波器组（只创建一次）
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.SR,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS,
            f_max=config.FMAX,
            power=2.0,  # 功率谱
        ).to(device)

        # 分贝转换
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype='power',
            top_db=80.0
        ).to(device)

    def extract_batch(self, audio_paths):
        """批量提取梅尔声谱图"""
        batch_audio = []

        for path in audio_paths:
            try:
                y, sr = torchaudio.load(path)

                if y.shape[0] > 1:
                    y = y.mean(dim=0, keepdim=True)

                if y.shape[1] > config.TARGET_LENGTH:
                    energy = y.squeeze().pow(2)
                    window_size = config.TARGET_LENGTH
                    step = config.HOP_LENGTH
                    windows = energy.unfold(0, window_size, step)
                    start_idx = windows.sum(dim=1).argmax().item() * step
                    y = y[:, start_idx:start_idx + config.TARGET_LENGTH]
                elif y.shape[1] < config.TARGET_LENGTH:
                    pad_len = config.TARGET_LENGTH - y.shape[1]
                    y = torch.nn.functional.pad(y, (0, pad_len))

                batch_audio.append(y.to(self.device))

            except Exception as e:
                print(f"   ⚠️ 加载失败 {path}: {e}")
                batch_audio.append(torch.zeros(1, config.TARGET_LENGTH, device=self.device))

        audio_batch = torch.cat(batch_audio, dim=0)
        mel_spec = self.mel_transform(audio_batch)
        mel_spec_db = self.amplitude_to_db(mel_spec)

        batch_size = mel_spec_db.shape[0]
        mel_flat = mel_spec_db.reshape(batch_size, -1)
        mel_min = mel_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        mel_max = mel_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        mel_norm = (mel_spec_db - mel_min) / (mel_max - mel_min + 1e-8)

        return mel_norm.unsqueeze(1)


# ==================== 数据集（使用缓存） ====================
class BirdAudioDatasetGPU(Dataset):
    """预缓存声谱图的数据集"""

    def __init__(self, file_paths, labels, augment=False, cache_dir=None):
        self.file_paths = file_paths
        self.labels = labels
        self.augment = augment
        self.cache_dir = cache_dir

        print(f"📊 数据集大小: {len(file_paths)}")

        if cache_dir:
            uncached = []
            for fp in file_paths:
                cache_name = f"{Path(fp).parent.name}_{Path(fp).stem}.pt"
                cache_path = Path(cache_dir) / cache_name
                if not cache_path.exists():
                    uncached.append(fp)

            if len(uncached) > 0:
                print(f"🔄 新建缓存: {len(uncached)}")
                self._batch_process_and_cache(uncached)
            else:
                print("✅ 缓存已存在")

    def _batch_process_and_cache(self, file_paths):
        """批量处理并缓存声谱图"""
        extractor = MelExtractorGPU(device=config.DEVICE)
        batch_size = 32

        for i in tqdm(range(0, len(file_paths), batch_size), desc="GPU提取"):
            batch_paths = file_paths[i:i + batch_size]
            with torch.no_grad():
                mels = extractor.extract_batch(batch_paths)

            for j, fp in enumerate(batch_paths):
                cache_name = f"{Path(fp).parent.name}_{Path(fp).stem}.pt"
                cache_path = Path(self.cache_dir) / cache_name
                mel_single = mels[j, 0].cpu()
                torch.save(mel_single, cache_path)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        fp = self.file_paths[idx]
        cache_name = f"{Path(fp).parent.name}_{Path(fp).stem}.pt"
        cache_path = Path(self.cache_dir) / cache_name

        mel = torch.load(cache_path, weights_only=True)

        if self.augment:
            mel = self._spec_augment(mel)

        mel = mel.unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return mel, label

    def _spec_augment(self, mel):
        """SpecAugment 增强"""
        n_mels, time_steps = mel.shape

        if torch.rand(1).item() < 0.5:
            mask_len = torch.randint(5, min(30, time_steps // 4), (1,)).item()
            mask_start = torch.randint(0, time_steps - mask_len, (1,)).item()
            mel[:, mask_start:mask_start + mask_len] = 0

        if torch.rand(1).item() < 0.5:
            mask_len = torch.randint(3, min(20, n_mels // 4), (1,)).item()
            mask_start = torch.randint(0, n_mels - mask_len, (1,)).item()
            mel[mask_start:mask_start + mask_len, :] = 0

        return mel


# ==================== 模型 ====================
class BirdClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        old_conv = model.features[0][0]

        model.features[0][0] = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )

        with torch.no_grad():
            model.features[0][0].weight.copy_(
                old_conv.weight.mean(dim=1, keepdim=True)
            )

        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ==================== 训练 ====================
def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0
    preds, targets = [], []

    pbar = tqdm(loader, desc="Training")
    for batch_idx, (x, y) in enumerate(pbar):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        with autocast():
            logits = model(x)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pred = logits.argmax(1)
        preds.extend(pred.cpu().numpy())
        targets.extend(y.cpu().numpy())

        if batch_idx % 20 == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    acc = accuracy_score(targets, preds)
    return total_loss / len(loader), acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds, targets = [], []

    for x, y in tqdm(loader, desc="Validating"):
        x, y = x.to(device), y.to(device)

        with autocast():
            logits = model(x)
            loss = criterion(logits, y)

        total_loss += loss.item()
        pred = logits.argmax(1)
        preds.extend(pred.cpu().numpy())
        targets.extend(y.cpu().numpy())

    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average='macro')
    return total_loss / len(loader), acc, f1


def split_and_copy_test_data(file_paths, labels, species2id):
    """从训练数据中分割出测试集并复制到独立文件夹"""

    # 首先分出训练+验证集和测试集
    train_val_files, test_files, train_val_labels, test_labels = train_test_split(
        file_paths, labels,
        test_size=config.TEST_SPLIT_RATIO,
        stratify=labels,
        random_state=42
    )

    print(f"\n📊 测试集分割结果:")
    print(f"   训练+验证集: {len(train_val_files)} 样本")
    print(f"   测试集: {len(test_files)} 样本")

    # 显示测试集类别分布
    test_counter = Counter(test_labels)
    print(f"   测试集类别数: {len(test_counter)}")

    # 清空测试集目录
    if os.path.exists(config.TEST_DATA_DIR):
        print(f"\n🧹 清空测试集目录: {config.TEST_DATA_DIR}")
        shutil.rmtree(config.TEST_DATA_DIR)
    os.makedirs(config.TEST_DATA_DIR, exist_ok=True)

    # 复制测试文件到测试集目录
    id2species = {v: k for k, v in species2id.items()}

    print(f"\n📁 复制测试文件到: {config.TEST_DATA_DIR}")
    test_metadata = []

    for test_file, test_label in tqdm(zip(test_files, test_labels),
                                      total=len(test_files),
                                      desc="复制测试文件"):
        # 获取物种名称
        species_name = id2species[test_label]

        # 在测试目录中创建物种子文件夹（可选，方便查看）
        species_dir = os.path.join(config.TEST_DATA_DIR, species_name)
        os.makedirs(species_dir, exist_ok=True)

        # 复制文件
        dest_path = os.path.join(species_dir, os.path.basename(test_file))
        shutil.copy2(test_file, dest_path)

        # 记录元数据
        test_metadata.append({
            'original_path': test_file,
            'test_path': dest_path,
            'species': species_name,
            'label': test_label
        })

    # 保存测试集元数据
    import json
    metadata_path = os.path.join(config.TEST_DATA_DIR, 'test_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(test_metadata, f, indent=2)

    # 保存测试集文件列表（仅文件名，不带标签）
    test_files_only = [os.path.basename(f) for f in test_files]
    test_files_path = os.path.join(config.TEST_DATA_DIR, 'test_files.txt')
    with open(test_files_path, 'w') as f:
        for file_name in test_files_only:
            f.write(f"{file_name}\n")

    print(f"\n✅ 测试集准备完成:")
    print(f"   测试文件数: {len(test_files)}")
    print(f"   元数据保存到: {metadata_path}")
    print(f"   文件列表保存到: {test_files_path}")

    return train_val_files, train_val_labels, test_files, test_labels


def main():
    print("=" * 60)
    print("🐦 BirdCLEF 2026 - GPU 加速训练（含测试集分割）")
    print("=" * 60)

    # 1. 加载数据路径
    audio_root = Path(config.DATA_ROOT)

    file_paths, labels = [], []
    species_dirs = sorted([d for d in audio_root.iterdir() if d.is_dir()])
    species2id = {d.name: i for i, d in enumerate(species_dirs)}

    for species_dir in species_dirs:
        label_id = species2id[species_dir.name]
        for audio_file in species_dir.glob("*.ogg"):
            file_paths.append(str(audio_file))
            labels.append(label_id)

    print(f"\n📁 总样本数: {len(file_paths)}")
    print(f"📁 类别数: {len(species_dirs)}")

    # 2. 过滤只有1个样本的类别
    counter = Counter(labels)
    filtered_files, filtered_labels = [], []
    removed_count = 0
    for f, l in zip(file_paths, labels):
        if counter[l] >= 2:
            filtered_files.append(f)
            filtered_labels.append(l)
        else:
            removed_count += 1

    file_paths, labels = filtered_files, filtered_labels
    print(f"🗑️  移除 {removed_count} 个孤立样本")
    print(f"📁 过滤后样本数: {len(file_paths)}")
    print(f"📁 过滤后类别数: {len(set(labels))}")

    # 3. 分割出测试集（独立文件夹）
    print(f"\n{'=' * 60}")
    print(f"📂 准备测试集")
    print(f"{'=' * 60}")

    train_val_files, train_val_labels, test_files, test_labels = split_and_copy_test_data(
        file_paths, labels, species2id
    )

    # 4. 从训练+验证集中划分训练集和验证集
    train_files, val_files, train_labels, val_labels = train_test_split(
        train_val_files, train_val_labels,
        test_size=0.2,
        stratify=train_val_labels,
        random_state=42
    )
    print(f"\n✂️  最终数据划分:")
    print(f"   训练集: {len(train_files)} 样本")
    print(f"   验证集: {len(val_files)} 样本")
    print(f"   测试集: {len(test_files)} 样本 (已保存到独立文件夹)")

    # 5. 创建数据集（GPU加速提取+缓存）
    print(f"\n🔧 创建训练集...")
    train_dataset = BirdAudioDatasetGPU(
        train_files, train_labels, augment=True, cache_dir=config.CACHE_DIR
    )
    print(f"\n🔧 创建验证集...")
    val_dataset = BirdAudioDatasetGPU(
        val_files, val_labels, augment=False, cache_dir=config.CACHE_DIR
    )

    # 6. 数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )

    # 7. 模型
    model = BirdClassifier(num_classes=len(species_dirs)).to(config.DEVICE)
    print(f"\n🤖 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 类别权重（处理不平衡）
    class_counts = Counter(train_labels)
    class_weights = torch.zeros(len(species_dirs))
    for cls, count in class_counts.items():
        class_weights[cls] = 1.0 / count
    class_weights = class_weights / class_weights.sum() * len(species_dirs)
    class_weights = class_weights.to(config.DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    scaler = GradScaler()

    # 8. 训练循环
    best_acc = 0.0
    print(f"\n{'=' * 60}")
    print(f"🏋️ 开始训练")
    print(f"{'=' * 60}")

    for epoch in range(config.EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{config.EPOCHS} ---")

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, config.DEVICE)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, config.DEVICE)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model': model.state_dict(),
                'species2id': species2id,
                'val_acc': val_acc,
                'val_f1': val_f1
            }, config.SAVE_PATH)
            print(f"   ✅ 保存最佳模型 (Acc: {val_acc:.4f})")

    print(f"\n{'=' * 60}")
    print(f"🎉 训练完成！最佳验证准确率: {best_acc:.4f}")
    print(f"{'=' * 60}")
    print(f"\n📁 测试集文件已保存到: {config.TEST_DATA_DIR}")
    print(f"   可以使用 test_independent.py 进行测试集评估")


if __name__ == "__main__":
    main()