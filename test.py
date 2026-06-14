# test_independent.py - 独立的测试集评估脚本
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
# 【修复1】注释掉旧的导入
# from torch.cuda.amp import autocast
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score


# ==================== 配置 ====================
class TestConfig:
    SR = 32000
    DURATION = 5
    N_MELS = 128
    N_FFT = 2048
    HOP_LENGTH = 512
    FMAX = 16000
    TARGET_LENGTH = 32000 * 5

    BATCH_SIZE = 64
    MODEL_PATH = "birdclef_stage1_best.pth"
    TEST_DATA_DIR = "./briefclef-2026/test_audio"
    CACHE_DIR = "./mel_cache_test"
    RESULTS_DIR = "./test_results"

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 0


config = TestConfig()
os.makedirs(config.CACHE_DIR, exist_ok=True)
os.makedirs(config.RESULTS_DIR, exist_ok=True)


class MelExtractorGPU:
    """GPU梅尔声谱图提取器"""

    def __init__(self, device='cuda'):
        self.device = device
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.SR, n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH, n_mels=config.N_MELS,
            f_max=config.FMAX, power=2.0
        ).to(device)
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype='power', top_db=80.0
        ).to(device)

    def extract_batch(self, audio_paths):
        batch_audio = []
        for path in audio_paths:
            try:
                y, sr = torchaudio.load(path)
                if y.shape[0] > 1:
                    y = y.mean(dim=0, keepdim=True)

                if y.shape[1] > config.TARGET_LENGTH:
                    energy = y.squeeze().pow(2)
                    windows = energy.unfold(0, config.TARGET_LENGTH, config.HOP_LENGTH)
                    start_idx = windows.sum(dim=1).argmax().item() * config.HOP_LENGTH
                    y = y[:, start_idx:start_idx + config.TARGET_LENGTH]
                elif y.shape[1] < config.TARGET_LENGTH:
                    pad_len = config.TARGET_LENGTH - y.shape[1]
                    y = torch.nn.functional.pad(y, (0, pad_len))

                batch_audio.append(y.to(self.device))
            except Exception as e:
                print(f"⚠️ 加载失败 {path}: {e}")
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


class TestDataset(Dataset):
    """测试数据集"""

    def __init__(self, file_paths, labels=None, cache_dir=None):
        self.file_paths = file_paths
        self.labels = labels  # 可选，如果有真实标签
        self.cache_dir = cache_dir

        print(f"📊 测试集大小: {len(file_paths)}")

        if cache_dir:
            uncached = []
            for fp in file_paths:
                cache_name = f"{Path(fp).stem}.pt"
                cache_path = Path(cache_dir) / cache_name
                if not cache_path.exists():
                    uncached.append(fp)

            if len(uncached) > 0:
                print(f"🔄 新建缓存: {len(uncached)} 个文件")
                self._batch_process_and_cache(uncached)
            else:
                print("✅ 所有缓存已存在")

    def _batch_process_and_cache(self, file_paths):
        extractor = MelExtractorGPU(device=config.DEVICE)
        batch_size = 32

        for i in tqdm(range(0, len(file_paths), batch_size), desc="GPU提取"):
            batch_paths = file_paths[i:i + batch_size]
            with torch.no_grad():
                mels = extractor.extract_batch(batch_paths)

            for j, fp in enumerate(batch_paths):
                cache_name = f"{Path(fp).stem}.pt"
                cache_path = Path(self.cache_dir) / cache_name
                torch.save(mels[j, 0].cpu(), cache_path)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        fp = self.file_paths[idx]
        cache_name = f"{Path(fp).stem}.pt"
        cache_path = Path(self.cache_dir) / cache_name

        mel = torch.load(cache_path, weights_only=True).unsqueeze(0)

        if self.labels is not None:
            return mel, self.labels[idx], Path(fp).name
        else:
            return mel, Path(fp).name


class BirdClassifier(nn.Module):
    """鸟类分类器"""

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


@torch.no_grad()
def evaluate_test_set(model, test_loader, device, id2species):
    """评估测试集"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_filenames = []

    print(f"\n🔍 开始测试集评估...")
    for batch in tqdm(test_loader, desc="Testing"):
        if len(batch) == 3:  # 有标签
            x, y, fnames = batch
            x, y = x.to(device), y.to(device)
            all_labels.extend(y.cpu().numpy())
        else:  # 无标签
            x, fnames = batch
            x = x.to(device)

        # 【修复2】使用新的 autocast 语法
        with torch.amp.autocast('cuda'):
            logits = model(x)
            probs = torch.nn.functional.softmax(logits, dim=1)

        pred = logits.argmax(1)
        all_preds.extend(pred.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_filenames.extend(fnames)

    # 创建结果DataFrame
    results = pd.DataFrame({
        'filename': all_filenames,
        'predicted_class': all_preds,
        'predicted_species': [id2species[p] for p in all_preds],
        'confidence': np.array(all_probs).max(axis=1)
    })

    # 添加真实标签（如果有）
    if all_labels:
        results['true_class'] = all_labels
        results['true_species'] = [id2species[l] for l in all_labels]
        results['correct'] = results['predicted_class'] == results['true_class']

    return results


def main():
    print("=" * 60)
    print("🐦 BirdCLEF 2026 - 独立测试集评估")
    print("=" * 60)

    # 1. 加载模型
    print(f"\n📦 加载模型: {config.MODEL_PATH}")
    # 【修复3】使用 weights_only=True
    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE, weights_only=True)
    species2id = checkpoint['species2id']
    id2species = {v: k for k, v in species2id.items()}
    num_classes = len(species2id)

    model = BirdClassifier(num_classes=num_classes).to(config.DEVICE)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f"✅ 模型加载成功 ({num_classes} 个类别)")
    print(f"   验证准确率: {checkpoint['val_acc']:.4f}")

    # 2. 加载测试数据
    test_dir = Path(config.TEST_DATA_DIR)
    if not test_dir.exists():
        print(f"❌ 测试集目录不存在: {config.TEST_DATA_DIR}")
        return

    # 查找所有音频文件
    test_files = []
    test_labels = []

    # 尝试加载元数据（如果存在）
    metadata_path = test_dir / 'test_metadata.json'
    if metadata_path.exists():
        print(f"\n📋 加载测试集元数据...")
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        for item in metadata:
            if os.path.exists(item['test_path']):
                test_files.append(item['test_path'])
                test_labels.append(item['label'])
    else:
        # 如果没有元数据，直接查找音频文件
        print(f"\n🔍 扫描测试集目录...")
        for ext in ['*.ogg', '*.mp3', '*.wav', '*.flac']:
            test_files.extend(test_dir.rglob(ext))
        test_files = [str(f) for f in test_files]

    if not test_files:
        print(f"❌ 未找到测试音频文件")
        return

    print(f"📁 测试集样本数: {len(test_files)}")

    # 3. 创建测试数据集
    has_labels = len(test_labels) > 0
    test_dataset = TestDataset(
        test_files,
        labels=test_labels if has_labels else None,
        cache_dir=config.CACHE_DIR
    )

    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True
    )

    # 4. 运行评估
    results = evaluate_test_set(model, test_loader, config.DEVICE, id2species)

    # 5. 输出结果
    if has_labels:
        accuracy = accuracy_score(results['true_class'], results['predicted_class'])
        f1 = f1_score(results['true_class'], results['predicted_class'], average='macro')

        print(f"\n📊 测试集性能:")
        print(f"   准确率: {accuracy:.4f}")
        print(f"   F1分数: {f1:.4f}")

        # 【修复4】分类报告 - 使用labels参数匹配所有类别
        print(f"\n📋 详细分类报告:")
        report = classification_report(
            results['true_class'],
            results['predicted_class'],
            labels=range(num_classes),  # 明确指定所有可能的标签
            target_names=[id2species[i] for i in range(num_classes)],
            zero_division=0
        )
        print(report)

        # 也可以保存报告到文件（便于查看长报告）
        report_path = os.path.join(config.RESULTS_DIR, 'classification_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"📄 分类报告已保存到: {report_path}")

    # 显示置信度统计
    print(f"\n🎯 置信度统计:")
    print(f"   平均: {results['confidence'].mean():.4f}")
    print(f"   中位数: {results['confidence'].median():.4f}")
    print(f"   最低: {results['confidence'].min():.4f}")

    # 6. 保存结果
    results_path = os.path.join(config.RESULTS_DIR, 'test_predictions.csv')
    results.to_csv(results_path, index=False)
    print(f"\n💾 结果已保存到: {results_path}")

    # 保存Top-10预测结果
    print(f"\n📊 Top-10 预测类别:")
    class_dist = results['predicted_class'].value_counts().head(10)
    for i, (class_id, count) in enumerate(class_dist.items()):
        species = id2species[class_id]
        pct = count / len(results) * 100
        print(f"   {i + 1}. {species}: {count} ({pct:.2f}%)")


if __name__ == "__main__":
    main()