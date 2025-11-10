# gan_refiner_models.py
# Author: Pramil Paudel
# Combined Generator (U-Net Refiner) and Discriminator (PatchGAN-128)
# - Generator input:  (B,3,128,128)  e.g., rev_partial upscaled or your recovered secret @ 128
# - Generator output: (B,3,128,128)  in [-1,1] (tanh)
# - Discriminator input: (B,3,128,128); output: (B,1,~7,~7) patch logits
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter
# ------------- small helpers -------------
def gn(ch, num_groups=32):
    return nn.GroupNorm(num_groups=min(num_groups, ch), num_channels=ch)

class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.norm = gn(out_ch)
        self.act  = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x): return self.act(self.norm(self.conv(x)))

class SE(nn.Module):
    def __init__(self, r=8):
        super().__init__()
        self.r=r; self.fc1=None; self.fc2=None
    def forward(self, x):
        ch = x.size(1)
        if self.fc1 is None:
            m = max(4, ch // self.r)
            self.fc1 = nn.Conv2d(ch, m, 1).to(x.device)
            self.fc2 = nn.Conv2d(m, ch, 1).to(x.device)
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s

class ResBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        p = dil
        self.c1 = ConvGNAct(ch, ch, k=3, s=1, p=p)
        self.c1.conv.dilation = (dil, dil)
        self.c2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, p, dilation=dil, bias=False),
            gn(ch)
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, x):
        y = self.c2(self.c1(x))
        return self.act(x + y)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.ds = ConvGNAct(in_ch, out_ch, k=3, s=2, p=1)   # learnable downsample
        self.rb = ResBlock(out_ch)
    def forward(self, x):
        y = self.ds(x)
        y = self.rb(y)
        return y

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            ConvGNAct(in_ch, out_ch, 3, 1, 1)
        )
        # defer creating the 1×1 skip projection until we know skip channels
        self.skip_proj = None      # will become nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.skip_norm = gn(out_ch)
        self.fuse = ConvGNAct(out_ch * 2, out_ch, 3, 1, 1)
        self.rb   = ResBlock(out_ch)

    def _ensure_skip_proj(self, skip):
        if self.skip_proj is None:
            in_ch = skip.size(1)
            proj = nn.Conv2d(in_ch, self.skip_norm.num_channels, kernel_size=1, bias=False)
            # register & move to correct device
            self.skip_proj = proj.to(skip.device)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size()[2:] != skip.size()[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

        self._ensure_skip_proj(skip)
        skip = self.skip_proj(skip)
        skip = self.skip_norm(skip)

        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        return self.rb(x)

# ------------- Generator: Residual Refiner -------------
class UNetRefiner(nn.Module):
    """
    Refiner for 128×128 images.
    Predicts a residual Δ and returns tanh(x_in + res_scale * Δ) in [-1,1].
    """
    def __init__(self, in_ch=3, base=48, res_scale=0.25):
        super().__init__()
        self.res_scale = res_scale

        # encoder
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, base, 3, 1, 1),
            ConvGNAct(base,   base, 3, 1, 1),
        )
        self.d1 = Down(base,      base*2)   # 128 -> 64
        self.d2 = Down(base*2,    base*4)   # 64  -> 32
        self.d3 = Down(base*4,    base*8)   # 32  -> 16
        self.d4 = Down(base*8,    base*8)   # 16  -> 8

        # bottleneck (with dilations for larger RF)
        self.mid = nn.Sequential(
            ResBlock(base*8, dil=1),
            ResBlock(base*8, dil=2),
            ResBlock(base*8, dil=4),
        )

        # decoder
        self.u4 = Up(in_ch=base * 8, out_ch=base * 4)
        self.u3 = Up(in_ch=base * 4, out_ch=base * 2)
        self.u2 = Up(in_ch=base * 2, out_ch=base)
        self.u1 = Up(in_ch=base, out_ch=base)

        self.head = nn.Conv2d(base, in_ch, 1)

        self._init()

    def forward(self, x_in):
        s = self.stem(x_in)     # 128
        e1 = self.d1(s)         # 64
        e2 = self.d2(e1)        # 32
        e3 = self.d3(e2)        # 16
        e4 = self.d4(e3)        # 8

        z = self.mid(e4)

        z = self.u4(z, e4)
        z = self.u3(z, e3)
        z = self.u2(z, e2)
        z = self.u1(z, s)

        delta = self.head(z)
        y = x_in + self.res_scale * delta
        return torch.tanh(y)
    def _init(self):
        for m in self.modules():
            # initialize Conv / ConvTranspose only if weight is materialized
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                w = getattr(m, "weight", None)
                if isinstance(w, UninitializedParameter):
                    continue  # LazyConv2d not yet built; skip
                nn.init.kaiming_normal_(w, nonlinearity="leaky_relu")
                b = getattr(m, "bias", None)
                if b is not None and not isinstance(b, UninitializedParameter):
                    nn.init.zeros_(b)

            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                # normal layers are safe to init directly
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
