# bird_gui_tkinter.py - 修复语法错误版本
import os
from pathlib import Path
import numpy as np
import threading

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import torch
import torch.nn as nn
import torchaudio
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import warnings

warnings.filterwarnings('ignore')


# ==================== 配置 ====================
class Config:
    SR = 32000
    DURATION = 5
    N_MELS = 128
    N_FFT = 2048
    HOP_LENGTH = 512
    FMAX = 16000
    TARGET_LENGTH = SR * DURATION
    MODEL_PATH = "birdclef_stage1_best.pth"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


config = Config()


# ==================== 模型定义 ====================
class BirdClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        old_conv = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding, bias=False
        )
        with torch.no_grad():
            model.features[0][0].weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        self.features = model.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        # 确保输入是 [batch, 1, n_mels, time]
        if x.dim() == 3:
            x = x.unsqueeze(1)
        elif x.dim() == 5:
            x = x.squeeze(2)

        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ==================== 音频处理 ====================
class AudioProcessor:
    def __init__(self):
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.SR, n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH, n_mels=config.N_MELS,
            f_max=config.FMAX, power=2.0
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80.0)

    def process_audio(self, audio_path):
        """处理音频文件，返回正确的4D张量 [1, 1, n_mels, time]"""
        # 加载音频
        y, sr = torchaudio.load(audio_path)

        # 转为单声道
        if y.shape[0] > 1:
            y = y.mean(dim=0, keepdim=True)

        # 长度标准化
        if y.shape[1] > config.TARGET_LENGTH:
            # 取能量最大的片段
            energy = y.squeeze().pow(2)
            windows = energy.unfold(0, config.TARGET_LENGTH, config.HOP_LENGTH)
            start_idx = windows.sum(dim=1).argmax().item() * config.HOP_LENGTH
            y = y[:, start_idx:start_idx + config.TARGET_LENGTH]
        elif y.shape[1] < config.TARGET_LENGTH:
            # 零填充
            pad_len = config.TARGET_LENGTH - y.shape[1]
            y = torch.nn.functional.pad(y, (0, pad_len))
        else:
            # 长度刚好，取前TARGET_LENGTH个采样点
            y = y[:, :config.TARGET_LENGTH]

        # 提取梅尔声谱图
        mel_spec = self.mel_transform(y)  # [1, n_mels, time_frames]
        mel_spec_db = self.amplitude_to_db(mel_spec)  # [1, n_mels, time_frames]

        # 归一化到[0, 1]
        mel_flat = mel_spec_db.reshape(1, -1)
        mel_min = mel_flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        mel_max = mel_flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        mel_norm = (mel_spec_db - mel_min) / (mel_max - mel_min + 1e-8)

        # 返回用于显示和模型输入的张量
        mel_for_display = mel_norm.squeeze(0)  # [n_mels, time_frames]
        mel_for_model = mel_norm.unsqueeze(1)  # [1, 1, n_mels, time_frames]

        return mel_for_model, mel_for_display


# ==================== 主界面 ====================
class BirdRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Bird Sound Recognition System")
        self.root.geometry("950x750")
        self.root.configure(bg='#f0f4f0')

        # 设置样式
        self.style = ttk.Style()
        self.style.theme_use('clam')

        # 加载模型
        self.load_model()

        # 创建界面
        self.create_widgets()

        # 居中显示
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (950 // 2)
        y = (self.root.winfo_screenheight() // 2) - (750 // 2)
        self.root.geometry(f"950x750+{x}+{y}")

    def load_model(self):
        """加载训练好的模型"""
        try:
            print("Loading model...")
            checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE)
            self.species2id = checkpoint['species2id']
            self.id2species = {v: k for k, v in self.species2id.items()}
            num_classes = len(self.species2id)

            self.model = BirdClassifier(num_classes).to(config.DEVICE)
            self.model.load_state_dict(checkpoint['model'])
            self.model.eval()
            self.processor = AudioProcessor()

            self.model_status = f"Model loaded: {num_classes} bird species"
            print(self.model_status)
        except Exception as e:
            self.model_status = f"Model load failed: {e}"
            print(self.model_status)
            messagebox.showerror("Error", f"Failed to load model:\n{e}")

    def create_widgets(self):
        # 标题栏
        title_frame = tk.Frame(self.root, bg='#2d5016', height=60)
        title_frame.pack(fill=tk.X)
        title_frame.pack_propagate(False)

        title_label = tk.Label(title_frame, text="Bird Sound Recognition System",
                               font=("Arial", 18, "bold"),
                               bg='#2d5016', fg='white')
        title_label.pack(expand=True)

        # 主内容区域
        main_frame = tk.Frame(self.root, bg='#f0f4f0', padx=20, pady=15)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 文件选择区域
        file_frame = tk.LabelFrame(main_frame, text="Audio File Selection",
                                   font=("Arial", 11, "bold"),
                                   bg='white', fg='#2d5016',
                                   relief=tk.GROOVE, bd=2)
        file_frame.pack(fill=tk.X, pady=(0, 10))

        file_inner = tk.Frame(file_frame, bg='white', padx=15, pady=15)
        file_inner.pack(fill=tk.X)

        self.file_path_var = tk.StringVar(value="Please select an audio file (.ogg, .mp3, .wav, .flac)")
        file_entry = tk.Entry(file_inner, textvariable=self.file_path_var,
                              font=("Arial", 10), state='readonly',
                              relief=tk.SUNKEN, bd=1, bg='#f9f9f9')
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

        select_btn = tk.Button(file_inner, text="Select File",
                               command=self.select_file,
                               font=("Arial", 10, "bold"),
                               bg='#4a7c59', fg='white',
                               activebackground='#5a9e6e',
                               activeforeground='white',
                               relief=tk.RAISED, bd=2,
                               padx=20, pady=5,
                               cursor='hand2')
        select_btn.pack(side=tk.RIGHT)

        # 识别按钮
        btn_frame = tk.Frame(main_frame, bg='#f0f4f0')
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        self.recognize_btn = tk.Button(btn_frame, text="Start Recognition",
                                       command=self.start_recognition,
                                       font=("Arial", 13, "bold"),
                                       bg='#4a7c59', fg='white',
                                       activebackground='#5a9e6e',
                                       activeforeground='white',
                                       relief=tk.RAISED, bd=3,
                                       padx=30, pady=10,
                                       state=tk.DISABLED,
                                       cursor='hand2')
        self.recognize_btn.pack()

        # 进度条
        self.progress = ttk.Progressbar(btn_frame, mode='indeterminate', length=400)

        # 结果显示区域
        result_frame = tk.LabelFrame(main_frame, text="Recognition Results",
                                     font=("Arial", 11, "bold"),
                                     bg='white', fg='#2d5016',
                                     relief=tk.GROOVE, bd=2)
        result_frame.pack(fill=tk.BOTH, expand=True)

        # 左右分栏
        paned = tk.PanedWindow(result_frame, orient=tk.HORIZONTAL, bg='white')
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧：文字结果
        left_frame = tk.Frame(paned, bg='white')
        paned.add(left_frame, width=420)

        # 主要结果标签
        self.result_label = tk.Label(left_frame, text="Select an audio file to start",
                                     font=("Arial", 16, "bold"),
                                     bg='#f9f9f9', fg='#888',
                                     relief=tk.GROOVE, bd=1,
                                     padx=10, pady=25)
        self.result_label.pack(fill=tk.X, pady=(0, 10))

        # 置信度标签
        self.confidence_label = tk.Label(left_frame, text="",
                                         font=("Arial", 12),
                                         bg='white', fg='#555')
        self.confidence_label.pack(fill=tk.X, pady=(0, 5))

        # 详细结果
        detail_label = tk.Label(left_frame, text="Top-5 Predictions:",
                                font=("Arial", 10, "bold"),
                                bg='white', fg='#333', anchor='w')
        detail_label.pack(fill=tk.X)

        self.detail_text = ScrolledText(left_frame, font=("Consolas", 10),
                                        bg='#f9f9f9', relief=tk.SUNKEN, bd=1,
                                        wrap=tk.WORD, height=12)
        self.detail_text.pack(fill=tk.BOTH, expand=True)
        self.detail_text.insert(tk.END, "Waiting for recognition...")
        self.detail_text.config(state=tk.DISABLED)

        # 右侧：声谱图
        right_frame = tk.Frame(paned, bg='white')
        paned.add(right_frame, width=420)

        # Matplotlib 图表
        self.figure = Figure(figsize=(4.5, 4), dpi=100, facecolor='white')
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("Mel Spectrogram", fontsize=12, fontweight='bold')
        self.ax.set_xlabel("Time Frames")
        self.ax.set_ylabel("Mel Frequency")
        self.ax.text(0.5, 0.5, "Waiting for audio input...",
                     ha='center', va='center', transform=self.ax.transAxes,
                     fontsize=14, color='gray')

        self.canvas = FigureCanvasTkAgg(self.figure, right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 状态栏
        status_frame = tk.Frame(self.root, bg='#e0e0e0', height=30)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)

        self.status_label = tk.Label(status_frame, text=self.model_status,
                                     font=("Arial", 9), bg='#e0e0e0', fg='#333',
                                     anchor='w', padx=10)
        self.status_label.pack(fill=tk.X)

    def select_file(self):
        """选择音频文件"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[
                ("Audio Files", "*.ogg *.mp3 *.wav *.flac *.m4a"),
                ("OGG Files", "*.ogg"),
                ("MP3 Files", "*.mp3"),
                ("WAV Files", "*.wav"),
                ("All Files", "*.*")
            ]
        )
        if file_path:
            self.audio_path = file_path
            self.file_path_var.set(f"File: {Path(file_path).name}")
            self.recognize_btn.config(state=tk.NORMAL)
            self.result_label.config(text="Ready to recognize...", bg='#f9f9f9', fg='#888')
            self.confidence_label.config(text="")
            self.detail_text.config(state=tk.NORMAL)
            self.detail_text.delete(1.0, tk.END)
            self.detail_text.insert(tk.END, 'Click "Start Recognition" button...')
            self.detail_text.config(state=tk.DISABLED)

            # 清除声谱图
            self.ax.clear()
            self.ax.set_title("Mel Spectrogram", fontsize=12, fontweight='bold')
            self.ax.text(0.5, 0.5, "Waiting for recognition...",
                         ha='center', va='center', transform=self.ax.transAxes,
                         fontsize=14, color='gray')
            self.canvas.draw()

    def start_recognition(self):
        """开始识别"""
        self.recognize_btn.config(state=tk.DISABLED, text="Recognizing...")
        self.progress.pack(pady=(10, 0))
        self.progress.start(10)
        self.result_label.config(text="Processing audio...", bg='#fff3e0', fg='#e65100')

        # 在新线程中运行识别
        thread = threading.Thread(target=self.run_recognition)
        thread.daemon = True
        thread.start()

    def run_recognition(self):
        """执行识别"""
        try:
            # 处理音频
            mel_input, mel_display = self.processor.process_audio(self.audio_path)

            # 模型推理
            self.model.eval()
            with torch.no_grad():
                mel_input = mel_input.to(config.DEVICE)
                logits = self.model(mel_input)
                probs = torch.nn.functional.softmax(logits, dim=1)

            # 获取Top-5结果
            top5_probs, top5_indices = torch.topk(probs, 5, dim=1)
            top5_probs = top5_probs.cpu().numpy()[0]
            top5_indices = top5_indices.cpu().numpy()[0]

            results = {
                'top5_species': [self.id2species[idx] for idx in top5_indices],
                'top5_probs': top5_probs,
                'primary_species': self.id2species[top5_indices[0]],
                'primary_confidence': top5_probs[0],
                'mel_display': mel_display.cpu().numpy()
            }

            # 更新界面（在主线程中）
            self.root.after(0, self.show_results, results)

        except Exception as e:
            error_msg = f"Recognition failed: {str(e)}"
            self.root.after(0, self.show_error, error_msg)

    def show_results(self, results):
        """显示识别结果"""
        self.progress.stop()
        self.progress.pack_forget()
        self.recognize_btn.config(state=tk.NORMAL, text="Start Recognition")

        # 显示主要结果
        species = results['primary_species']
        confidence = results['primary_confidence'] * 100
        self.result_label.config(
            text=f"Result: {species}",
            bg='#e8f5e9', fg='#2d5016'
        )
        self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")

        # 显示详细结果
        self.detail_text.config(state=tk.NORMAL)
        self.detail_text.delete(1.0, tk.END)

        detail = "Top-5 Predictions:\n" + "=" * 45 + "\n\n"
        for i, (sp, prob) in enumerate(zip(results['top5_species'], results['top5_probs'])):
            bar_len = int(prob * 40)
            bar = "=" * bar_len
            if i == 0:
                prefix = ">>"
            else:
                prefix = f"  {i + 1}"
            detail += f"{prefix} {sp}\n"
            detail += f"   {prob * 100:5.1f}% |{bar}\n\n"

        self.detail_text.insert(tk.END, detail)
        self.detail_text.config(state=tk.DISABLED)

        # 绘制声谱图
        self.plot_spectrogram(results['mel_display'])

        # 更新状态栏
        self.status_label.config(
            text=f"Recognition complete | Result: {species} ({confidence:.1f}%) | {self.model_status}"
        )

    def show_error(self, error_msg):
        """显示错误信息"""
        self.progress.stop()
        self.progress.pack_forget()
        self.recognize_btn.config(state=tk.NORMAL, text="Start Recognition")
        self.result_label.config(text="Recognition Failed", bg='#ffebee', fg='#c62828')
        messagebox.showerror("Error", error_msg)

    def plot_spectrogram(self, mel_spec):
        """绘制梅尔声谱图"""
        self.ax.clear()
        im = self.ax.imshow(mel_spec, aspect='auto', origin='lower',
                            cmap='viridis', interpolation='nearest')
        self.ax.set_xlabel('Time Frames', fontsize=10)
        self.ax.set_ylabel('Mel Frequency', fontsize=10)
        self.ax.set_title('Mel Spectrogram', fontsize=12, fontweight='bold')
        self.figure.colorbar(im, ax=self.ax, label='Normalized Amplitude')
        self.figure.tight_layout()
        self.canvas.draw()


# ==================== 主函数 ====================
def main():
    root = tk.Tk()
    app = BirdRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()