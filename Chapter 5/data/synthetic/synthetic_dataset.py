import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

class SyntheticDataset(Dataset):
    def __init__(self, root, labels_csv = "labels.csv",
                 train = True, split = 0.8, shuffle_index = True,
                 transform=None, classes=None):
        self.root = root
        self.transform = transform

        labels_path = os.path.join(root, labels_csv)
        df = pd.read_csv(labels_path)

        if classes is not None:
            df = df[df["class"].isin(classes)].reset_index(drop=True)

        if shuffle_index:
            g = torch.Generator()
            idx = torch.randperm(len(df), generator=g).numpy()
            df = df.iloc[idx].reset_index(drop=True)

        n_train = int(len(df) * split)
        if train:
            self.df = df.iloc[:n_train].reset_index(drop=True)
        else:
            self.df = df.iloc[n_train:].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = os.path.join(self.root, row["path"])
        mel = np.load(path)

        if self.transform is not None:
            mel = self.transform(mel)

        # Convert to tensors and add channel dim to mel-spectrogram
        mel_t = torch.from_numpy(mel).unsqueeze(0)
        label_t = torch.tensor(int(row["class"]), dtype=torch.long)

        return mel_t, label_t