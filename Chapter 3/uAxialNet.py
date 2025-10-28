import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class DilatedConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.dilated_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.dilated_block(x)


class ConvStack(nn.Module):
    def __init__(self, in_ch, out_ch, depth, kernel_size=3, padding=1):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, kernel_size, padding=padding))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        self.stack = nn.Sequential(*layers)

    def forward(self, x):
        return self.stack(x)

class DownsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, depth):
        super().__init__()
        self.conv_stack = ConvStack(in_ch, out_ch, depth)
        self.max_pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        x = self.conv_stack(x)

        return self.max_pool(x), x

class UpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, depth):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv_stack = ConvStack(in_ch, out_ch, depth)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)

        return self.conv_stack(x)

class AxialAttentionBlock(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        self.attn = AxialAttention(channels, heads)
        self.b_norm = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.attn(x)
        x = self.b_norm(x)
        x = self.relu(x)
        x = self.conv(x)

        return x + residual


class AxialAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.attn_height = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.attn_width = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        x_h = rearrange(x, 'b c h w -> (b w) h c')
        x_h, _ = self.attn_height(x_h, x_h, x_h)
        x_h = rearrange(x_h, '(b w) h c -> b c h w', b=B)

        x_w = rearrange(x_h, 'b c h w -> (b h) w c')
        x_w, _ = self.attn_width(x_w, x_w, x_w)
        x_out = rearrange(x_w, '(b h) w c -> b c h w', b=B)
        return x_out



class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_block(x)

class UNet(nn.Module):
    def __init__(self, input_channels=1, base_channels=64, num_sources=2, depth=3, conv_depth=2, axial=False, num_axial_blocks=2, heads=4):
        super().__init__()
        self.encoder_blocks = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()

        in_ch = input_channels
        for i in range(depth):
            out_ch = base_channels * (2 ** i)
            self.encoder_blocks.append(DownsampleBlock(in_ch, out_ch, conv_depth))
            in_ch = out_ch

        if axial:
            self.bottleneck = nn.Sequential(
                *[AxialAttentionBlock(in_ch, heads=heads) for _ in range(num_axial_blocks)]
            )
        else:
            self.bottleneck = ConvStack(in_ch, in_ch, conv_depth)

        for i in reversed(range(depth)):
            out_ch = base_channels * (2 ** i)
            self.decoder_blocks.append(UpsampleBlock(in_ch + out_ch, out_ch, conv_depth))
            in_ch = out_ch

        self.mask_output = nn.Conv2d(in_ch, num_sources, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoder_blocks:
            x, skip = enc(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for dec, skip in zip(self.decoder_blocks, reversed(skips)):
            x = dec(x, skip)

        # masks = F.softmax(self.mask_output(x), dim=1)
        masks = torch.sigmoid(self.mask_output(x))

        return masks


class MelLikeEncoder(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, n_mels=128):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        self.stft_conv = nn.Conv1d(1, n_mels, kernel_size=n_fft, stride=hop_length, padding=n_fft // 2)

    def forward(self, x):
        x = self.stft_conv(x)
        x = torch.log(torch.clamp(x.abs(), min=1e-5))
        x = x.unsqueeze(1)
        return x

class MelLikeDecoder(nn.Module):
    def __init__(self, n_mels=128, n_fft=1024, hop_length=256):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(
            in_channels=n_mels,
            out_channels=1,
            kernel_size=n_fft,
            stride=hop_length,
            padding=n_fft // 2,
            output_padding=hop_length // 2
        )

    def forward(self, x):
        return self.deconv(x)


class UAxialNet(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, n_mels=128, num_sources=2, depth=3, conv_depth=2, axial=False, num_axial_blocks=2, heads=4, base_channels=64):
        super().__init__()
        self.encoder = MelLikeEncoder(n_fft, hop_length, n_mels)
        self.unet = UNet(input_channels=1, base_channels=base_channels, num_sources=num_sources,
                                  depth=depth, conv_depth=conv_depth, axial=axial, heads=heads, num_axial_blocks=num_axial_blocks)
        self.decoder = MelLikeDecoder(n_mels, n_fft, hop_length)

    def forward(self, waveform):
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)
        B, _, T_GT = waveform.shape
        encoded = self.encoder(waveform)
        B, _, _, T_ENC = encoded.shape
        original_time_windows = encoded.shape[-1]
        # Pad to multiples of 16 for downsampling/upsampling
        padded_length = ((original_time_windows + 15) // 16) * 16
        pad_amt = padded_length - original_time_windows
        encoded = F.pad(encoded, (0, pad_amt))

        masks = self.unet(encoded)
        masked = masks * encoded
        masked = masked[:, :, :, :original_time_windows]

        B, S, M, T = masked.shape
        masked = masked[:, :, :, :T_ENC]
        out = masked.view(B * S, M, T)
        out = self.decoder(out)
        out = out[..., :T_GT]

        if out.shape[-1] < T_GT:
            out = F.pad(out, (0, T_GT - out.shape[-1]))
        return out.view(B, S, -1)
