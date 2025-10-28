# from asteroid.data import LibriMix
from asteroid.engine import System
from asteroid.losses import PITLossWrapper, pairwise_neg_sisdr
from pytorch_lightning import Trainer
from torch.utils.data import DataLoader
from torch import optim
import torch
from fuss import FUSSDataset
from pytorch_lightning import loggers
from uAxialNet import UAxialNet
from yaml import safe_load
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("-c", "--config", default="config.yaml", help="Relative path to config file")
args = parser.parse_args()
parser.parse_args()

with open(args.config, 'r') as f:
    config = safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dir = os.path.join(config.get('data_root'), "train")
train_dataset = FUSSDataset(root_dir=train_dir)

val_dir = os.path.join(config.get('data_root'), "validation")
val_dataset = FUSSDataset(root_dir=val_dir)

batch = train_dataset[0]
mixture, sources = batch
print(f"Mixture shape: {mixture.shape}")
print(f"Sources shape: {sources.shape}")

model = UAxialNet(n_fft=config.get('n_fft'), hop_length=config.get('hop_length'), n_mels=config.get('n_mels'), num_sources=2, depth=config.get('depth'), conv_depth=config.get('conv_depth'),
                      axial=config.get('axial'), num_axial_blocks=config.get('num_axial_blocks'), heads=config.get('heads'), base_channels=config.get('base_channels')).to(device)
# summary(model, input_data=mixture.to(device))
torch.set_float32_matmul_precision('medium' | 'high')

train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size'), shuffle=True, num_workers=config.get('num_workers'))
val_loader = DataLoader(val_dataset, batch_size=config.get('batch_size'), shuffle=False, num_workers=config.get('num_workers'))

loss = PITLossWrapper(pairwise_neg_sisdr, pit_from="pw_mtx")
optimizer = optim.Adam(model.parameters(), lr=config.get('lr'))

system = System(model, optimizer, loss, train_loader, val_loader)

save_path = f"uAxialNet_logs/{config.get('dataset_name')}/depth{config.get('depth')}_convdepth{config.get('conv_depth')}_axial{config.get('axial')}_numaxial{config.get('num_axial_blocks')}_heads{config.get('heads')}_basechannels{config.get('base_channels')}"
tb_logger = loggers.TensorBoardLogger(save_path)
trainer = Trainer(max_epochs=config.get('max_epochs'), devices=config.get('devices'), accelerator="gpu", logger=tb_logger, default_root_dir=save_path)
print("Training...")
trainer.fit(system)

model_save_path = f"{save_path}/trained_model.pth"
torch.save(model.state_dict(), model_save_path)