import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.upsample(x)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class MelSpecVAE(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, latent_dim=128, input_shape=(128, None), num_classes=10):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        self.input_shape = input_shape
        self.hidden_dim = base_channels * 8 * input_shape[0] * input_shape[1]

        # Encoder
        self.inc = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels*2)
        self.down2 = Down(base_channels*2, base_channels*4)
        self.down3 = Down(base_channels*4, base_channels*8)
        self.down4 = Down(base_channels*8, base_channels*8)

        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_var = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_up = nn.Linear(self.latent_dim, self.hidden_dim)
        self.classifier = nn.Linear(latent_dim, num_classes)

        self.up1 = Up(self.base_channels * 8, self.base_channels * 8)
        self.up2 = Up(self.base_channels * 8, self.base_channels * 4)
        self.up3 = Up(self.base_channels * 4, self.base_channels * 2)
        self.up4 = Up(self.base_channels * 2, self.base_channels)
        self.outc = OutConv(self.base_channels, self.in_channels)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def pad_input(self, x):
        _, _, _, t = x.shape
        pad_len = (16 - (t % 16)) % 16
        return F.pad(x, (0, pad_len)), pad_len

    def forward(self, x):
        B, C, F, T = x.shape
        x, pad_len = self.pad_input(x)

        # Encoder
        x = self.inc(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)

        # Latent
        x_flat = self.flatten(x)
        mu = self.fc_mu(x_flat)
        log_var = self.fc_var(x_flat)
        z = self.reparameterize(mu, log_var)
        logits = self.classifier(mu)

        # Decoder
        x = self.fc_up(z).view(B, -1, self.input_shape[0], self.input_shape[1])
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.outc(x)

        if pad_len > 0:
            x = x[..., :-pad_len]

        return x, mu, log_var, logits