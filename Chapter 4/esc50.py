from torch.utils.data import Dataset
from tqdm import tqdm
import os
import torchaudio
import json
import torch.nn.functional as F
from glob import glob

class ESC50(Dataset):
    def __init__(self, dir, n_fft=1024, hop_length=256, n_mels=128, normalise=True, sample_rate=16000, target_length=320, norm_stats_path="mel_minmax_stats.json"):
        self.dir = os.path.join(dir, "wavs")
        self.normalise = normalise
        self.sample_rate = sample_rate
        self.mel_transform = torchaudio.transforms.MelSpectrogram(n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
        self.db_transform = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80.0)
        self.files = []

        # for file in tqdm(os.listdir(dir)):
        for file in glob(os.path.join(dir, "*/*.wav")):
            if file.endswith(".wav"):
                self.files.append(file)

        if os.path.exists(os.path.join(dir, norm_stats_path)):
            print(f"Loading mel-spectrogram min-max stats from {os.path.join(dir, norm_stats_path)}")
            with open(os.path.join(dir, norm_stats_path), "r") as f:
                stats = json.load(f)
                self.mel_min = stats["mel_min"]
                self.mel_max = stats["mel_max"]
        else:
            print(f"Computing mel-spectrogram min-max stats for {dir}")
            stats = self.compute_global_min_max(dir, self.files, stats_path=norm_stats_path)
            self.mel_min = stats["mel_min"]
            self.mel_max = stats["mel_max"]

        self.data = []
        for file in tqdm(self.files):
            wav, sr = torchaudio.load(file)
            if sr != self.sample_rate:
                wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
            class_label = int(file.split("/")[-1].split(".")[0].split("-")[-1])
            mel_spec = self.mel_transform(wav)
            log_mel_spec = self.db_transform(mel_spec)
            if self.normalise:
                log_mel_spec = self.normalize_mel(log_mel_spec)
            log_mel_spec = self.pad_mel_spectrogram(log_mel_spec, target_length=target_length)

            self.data.append([log_mel_spec, class_label, file.split("/")[-1]])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def compute_global_min_max(self, dir, files, stats_path="mel_minmax_stats.json"):
        mel_min = float('inf')
        mel_max = float('-inf')

        save_path = os.path.join(dir, stats_path)
        print(f"Saving stats to {save_path}")
        print(f"{len(files)} wav files in {dir}")
        print(f"Computing global min and max")

        for file in tqdm(files):
            wav, sr = torchaudio.load(file)
            mel_spec = self.mel_transform(wav)
            log_mel_spec = self.db_transform(mel_spec)
            mel_min = min(mel_min, log_mel_spec.min())
            mel_max = max(mel_max, log_mel_spec.max())

        stats = {
            "mel_min": float(mel_min),
            "mel_max": float(mel_max)
        }

        with open(save_path, "w") as f:
            json.dump(stats, f, indent=4)

        print(f"Saved mel-spectrogram stats to {save_path}")
        print(f"Global min: {mel_min:.4f}, max: {mel_max:.4f}")

        return stats

    def pad_mel_spectrogram(self, mel, target_length):
        original_shape = mel.shape
        if mel.dim() == 2:
            n_mels, time = original_shape
            n_pad= target_length - time
            if n_pad > 0:
                mel = F.pad(mel, (0, n_pad))
        elif mel.dim() == 3:
            channels, n_mels, time = original_shape
            n_pad = target_length - time
            if n_pad > 0:
                mel = F.pad(mel, (0, n_pad))
        else:
            raise ValueError("Expected mel-spectrogram with shape (n_mels, time) or (B, n_mels, time)")

        return mel

    def trim_mel_spectrogram(self, mel, target_length):
        if mel.dim() == 2:
            return mel[:, :target_length]
        elif mel.dim() == 3:
            return mel[:, :, :target_length]
        else:
            raise ValueError("Expected mel-spectrogram with shape (n_mels, time) or (B, n_mels, time)")

    def normalize_mel(self, mel):
        return (mel - self.mel_min) / (self.mel_max - self.mel_min)

    def denormalize_mel(self, mel_norm):
        return mel_norm * (self.mel_max - self.mel_min) + self.mel_min