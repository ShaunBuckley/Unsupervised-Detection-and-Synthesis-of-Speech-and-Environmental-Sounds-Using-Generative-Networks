from matplotlib import pyplot as plt
from torch.utils.data import Dataset
import glob

import numpy as np
import torch
import logging
logger = logging.getLogger('train.dataset')

class ESC50(Dataset):
    """Melspectrogram dataset"""

    def __init__(self, mel_dir, num_mels, digits=None, transform=None, normalize=False, simple=False):
        self.mel_dir = mel_dir
        self.num_mels = num_mels
        self.transform = transform
        self.normalize = normalize
        self.digits = digits
        self.files = glob.glob(mel_dir + '/**/*.npy', recursive=True)
        self.labels_map = {
            "21sneeze": 0, "42siren": 1, "49handsaw": 2
        }
        self.simple = simple

        if digits is not None:
            self.files = self.subset(digits=digits)

    def __getitem__(self, idx):
        mel_spec = np.load(self.files[idx])
        label_str = self.files[idx].split('/')[-2].lower()
        if self.simple is True:
            label = self.labels_map.get(label_str)
        else:
            label = int(label_str)
        if self.transform:
            mel_spec = self.transform(mel_spec)
        mel_spec = mel_spec.type(torch.FloatTensor)

        return mel_spec, label

    def __len__(self):
        return len(self.files)


    def subset(self, digits, list=True):
        digits_map = {
            0: "21sneeze", 1: "42siren", 2: "49handsaw"
        }

        sublabels = []
        for i in range(digits):
            if list is True:
                sublabels.append(digits_map[i])
            else:
                sublabels.append(i)

        subset = []
        for file in self.files:
            label = file.split("_")[0].lower()
            if label in sublabels:
                subset.append(file)

        return subset