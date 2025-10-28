import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from pathlib import Path

class FUSSDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.examples = sorted([p for p in self.root_dir.iterdir() if p.is_dir()])
        self.transform = transform

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        sample_dir = self.examples[idx]

        mixture_path = sample_dir / "mixture.wav"
        fg0_path = sample_dir / "foreground0_sound.wav"
        fg1_path = sample_dir / "foreground1_sound.wav"

        mixture, _ = torchaudio.load(mixture_path)
        fg0, _ = torchaudio.load(fg0_path)
        fg1, _ = torchaudio.load(fg1_path)

        sources = torch.stack([fg0, fg1], dim=0)  # Shape: (2, channels, time)
        sources = sources.squeeze(1)

        if self.transform:
            mixture = self.transform(mixture)
            sources = self.transform(sources)

        return mixture, sources