from torch.utils.data import Dataset
from data.esc50.esc50 import ESC50
from data.synthetic.synthetic_dataset import SyntheticDataset


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def __getitem__(self, index):
        img, label = self.dataset[index]

        return img, label, index

    def __len__(self):
        return len(self.dataset)

def get_dataset(name,
                data_dir,
                size=64,
                labels=10,
                transform=None):

    if labels == "None":
        labels = None

    if name == 'esc50':
        num_mels = size
        mel_path = f"{data_dir}/train_mels_augmented"
        print(mel_path)
        dataset = ESC50(mel_dir=mel_path, num_mels=num_mels, digits=labels, simple=True)
        nlabels = labels

    elif name == 'synthetic':
        mel_path = f"{data_dir}_{size}"
        if labels == 10:
            dataset = SyntheticDataset(root=mel_path, train=True, split=0.8, shuffle_index=True)
        else:
            class_list = list(range(labels))
            dataset = SyntheticDataset(root=mel_path, train=True, split=0.8, shuffle_index=False, classes=class_list)
        nlabels = labels

    else:
        raise NotImplemented

    # Add indices to dataset
    dataset = IndexedDataset(dataset)

    return dataset, nlabels