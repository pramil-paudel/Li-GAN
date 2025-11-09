# gan_refiner_models.py
# Author: Pramil Paudel
# Combined Generator (U-Net Refiner) and Discriminator (PatchGAN-128)
# - Generator input:  (B,3,128,128)  e.g., rev_partial upscaled or your recovered secret @ 128
# - Generator output: (B,3,128,128)  in [-1,1] (tanh)
# - Discriminator input: (B,3,128,128); output: (B,1,~7,~7) patch logits

import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------
#                   Building Blocks
# ------------------------------------------------------------
class ConvBnRelu2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class StackEncoder(nn.Module):
    """Two convs + maxpool; returns (skip, downsampled)"""
    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.encode = nn.Sequential(
            ConvBnRelu2d(in_ch,  out_ch, kernel_size=kernel_size, padding=1),
            ConvBnRelu2d(out_ch, out_ch, kernel_size=kernel_size, padding=1)
        )
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        y = self.encode(x)
        y_down = self.pool(y)
        return y, y_down


class StackDecoder(nn.Module):
    """Up-conv + concat skip + two convs"""
    def __init__(self, in_ch, skip_ch, out_ch, kernel_size=3):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.decode = nn.Sequential(
            ConvBnRelu2d(out_ch + skip_ch, out_ch, kernel_size=kernel_size, padding=1),
            ConvBnRelu2d(out_ch, out_ch, kernel_size=kernel_size, padding=1)
        )

    def forward(self, x, skip):
        x = self.up(x)
        # safe align if pooled shapes rounded
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.decode(x)


# ------------------------------------------------------------
#                   Generator: U-Net Refiner
# ------------------------------------------------------------
class UNetRefiner(nn.Module):
    """
    A moderately deep U-Net for 128×128 refinement.
    Input : (B,3,128,128)
    Output: (B,3,128,128) in [-1,1] (tanh)
    """
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        # 128 -> 64 -> 32 -> 16 -> 8
        self.down1 = StackEncoder(in_ch,     base)      # 128 -> 64
        self.down2 = StackEncoder(base,      base * 2)  # 64  -> 32
        self.down3 = StackEncoder(base * 2,  base * 4)  # 32  -> 16
        self.down4 = StackEncoder(base * 4,  base * 8)  # 16  -> 8

        self.center = ConvBnRelu2d(base * 8, base * 8)

        # 8 -> 16 -> 32 -> 64 -> 128
        self.up4 = StackDecoder(base * 8, base * 8, base * 4)
        self.up3 = StackDecoder(base * 4, base * 4, base * 2)
        self.up2 = StackDecoder(base * 2, base * 2, base)
        self.up1 = StackDecoder(base,     base,     base)

        self.out_conv = nn.Conv2d(base, in_ch, kernel_size=1)

        self._init_weights()

    def forward(self, x):
        d1, x = self.down1(x)   # d1: (B, base, 128,128), x: (B, base, 64,64)
        d2, x = self.down2(x)   # d2: (B, 2b, 64,64),    x: (B, 2b, 32,32)
        d3, x = self.down3(x)   # d3: (B, 4b, 32,32),    x: (B, 4b, 16,16)
        d4, x = self.down4(x)   # d4: (B, 8b, 16,16),    x: (B, 8b,  8, 8)

        x = self.center(x)
        x = self.up4(x, d4)
        x = self.up3(x, d3)
        x = self.up2(x, d2)
        x = self.up1(x, d1)

        x = self.out_conv(x)
        x = torch.tanh(x)  # keep output in [-1,1] to match your pipeline
        return x

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


# ------------------------------------------------------------
#              Discriminator: PatchGAN for 128×128
# ------------------------------------------------------------
class PatchDiscriminator128(nn.Module):
    """
    PatchGAN discriminator for 128×128 RGB.
    Outputs a (B,1,H',W') logits map (~7×7 by default).
    """
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        # No BN on first layer (common PatchGAN recipe)
        import torch.nn.utils as utils

        layers = [
            utils.spectral_norm(nn.Conv2d(in_ch, base, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            utils.spectral_norm(nn.Conv2d(base, base * 2, 4, 2, 1)), nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            utils.spectral_norm(nn.Conv2d(base * 2, base * 4, 4, 2, 1)), nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            utils.spectral_norm(nn.Conv2d(base * 4, base * 8, 4, 2, 1)), nn.BatchNorm2d(base * 8),
            nn.LeakyReLU(0.2, inplace=True),
            utils.spectral_norm(nn.Conv2d(base * 8, 1, 4, 1, 1))
        ]
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def forward(self, x):
        return self.model(x)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

# ------------------------------------------------------------
#                    Utility: TV Loss (optional)
# ------------------------------------------------------------
def total_variation_loss(x):
    """
    Simple isotropic TV loss to discourage checkerboard noise.
    x: (B,C,H,W) in any range (usually [-1,1])
    """
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return (dx.abs().mean() + dy.abs().mean())
