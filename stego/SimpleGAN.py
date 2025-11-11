# gan_refiner_models.py
# Author: Pramil Paudel
# Combined Generator (U-Net Refiner) and Discriminator (PatchGAN-128)
# - Generator input:  (B,3,128,128)  e.g., rev_partial upscaled or your recovered secret @ 128
# - Generator output: (B,3,128,128)  in [-1,1] (tanh)
# - Discriminator input: (B,3,128,128); output: (B,1,~7,~7) patch logits
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter


# ------------- small helpers -------------
def gn(ch, num_groups=32):
    return nn.GroupNorm(num_groups=min(num_groups, ch), num_channels=ch)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.norm = gn(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x): return self.act(self.norm(self.conv(x)))


class SE(nn.Module):
    def __init__(self, r=8):
        super().__init__()
        self.r = r;
        self.fc1 = None;
        self.fc2 = None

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
        self.ds = ConvGNAct(in_ch, out_ch, k=3, s=2, p=1)  # learnable downsample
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
        self.skip_proj = None  # will become nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.skip_norm = gn(out_ch)
        self.fuse = ConvGNAct(out_ch * 2, out_ch, 3, 1, 1)
        self.rb = ResBlock(out_ch)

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


# ------------- Generator: Residual Refiner (partial + secret -> refined secret) -------------
class UNetRefinerTwo(nn.Module):
    """
    Inputs:
      - x_partial : (B,3,64,64)   # e.g., partial from Rnet
      - x_secret  : (B,3,64,64)   # current recovered secret (base to refine)

    Both expected in [-1, 1]. The network concatenates them (6ch),
    predicts Δ, and outputs y = x_secret + res_scale * Δ (3ch).

    Train: returns unclamped y (better gradients).
    Eval : returns tanh(y) in [-1, 1] for display/metrics.
    """

    def __init__(self, base=48, res_scale=0.25):
        super().__init__()
        self.res_scale = res_scale
        in_ch, out_ch = 6, 3

        # --- encoder ---
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, base, 3, 1, 1),
            ConvGNAct(base, base, 3, 1, 1),
        )
        self.d1 = Down(base, base * 2)      # 64 -> 32
        self.d2 = Down(base * 2, base * 4)  # 32 -> 16
        self.d3 = Down(base * 4, base * 8)  # 16 -> 8
        self.d4 = Down(base * 8, base * 8)  # 8  -> 4

        # --- bottleneck ---
        self.mid = nn.Sequential(
            ResBlock(base * 8, dil=1),
            ResBlock(base * 8, dil=2),
            ResBlock(base * 8, dil=4),
        )

        # --- decoder ---
        self.u4 = Up(in_ch=base * 8, out_ch=base * 4)
        self.u3 = Up(in_ch=base * 4, out_ch=base * 2)
        self.u2 = Up(in_ch=base * 2, out_ch=base)
        self.u1 = Up(in_ch=base, out_ch=base)

        self.head = nn.Conv2d(base, out_ch, 1)
        self._init()

    def forward(self, x_partial: torch.Tensor, x_secret: torch.Tensor):
        # Safety checks (one-time asserts are fine to remove later)
        assert x_partial.shape == x_secret.shape, "partial and secret must be same shape"
        assert x_partial.size(1) == 3, "expect 3-channel inputs"

        x = torch.cat([x_partial, x_secret], dim=1)  # -> (B,6,H,W)
        s  = self.stem(x)
        e1 = self.d1(s)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        e4 = self.d4(e3)
        z  = self.mid(e4)
        z  = self.u4(z, e4)
        z  = self.u3(z, e3)
        z  = self.u2(z, e2)
        z  = self.u1(z, s)

        delta = self.head(z)                      # (B,3,H,W)
        y = x_secret + self.res_scale * delta     # residual on the secret branch

        return y if self.training else torch.tanh(y)

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

# ------------- Generator: Residual Refiner -------------
class UNetRefiner(nn.Module):
    """
    Refiner for 128×128 images.
    Predicts a residual Δ; train on raw y, clamp only at eval.
    """

    def __init__(self, in_ch=3, base=48, res_scale=0.25):
        super().__init__()
        self.res_scale = res_scale
        # --- encoder ---
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, base, 3, 1, 1),
            ConvGNAct(base, base, 3, 1, 1),
        )
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 8)
        # --- bottleneck ---
        self.mid = nn.Sequential(
            ResBlock(base * 8, dil=1),
            ResBlock(base * 8, dil=2),
            ResBlock(base * 8, dil=4),
        )
        # --- decoder ---
        self.u4 = Up(in_ch=base * 8, out_ch=base * 4)
        self.u3 = Up(in_ch=base * 4, out_ch=base * 2)
        self.u2 = Up(in_ch=base * 2, out_ch=base)
        self.u1 = Up(in_ch=base, out_ch=base)

        self.head = nn.Conv2d(base, in_ch, 1)
        self._init()

    def forward(self, x_in):
        s = self.stem(x_in)
        e1 = self.d1(s);
        e2 = self.d2(e1);
        e3 = self.d3(e2);
        e4 = self.d4(e3)
        z = self.mid(e4)
        z = self.u4(z, e4);
        z = self.u3(z, e3);
        z = self.u2(z, e2);
        z = self.u1(z, s)
        delta = self.head(z)
        y = x_in + self.res_scale * delta
        # Train: raw y (no tanh).  Eval: clamp to [-1,1] via tanh for display/metrics.
        return y if self.training else torch.tanh(y)

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                w = getattr(m, "weight", None)
                if isinstance(w, UninitializedParameter):
                    continue  # skip lazy until warmed
                nn.init.kaiming_normal_(w, nonlinearity="leaky_relu")
                b = getattr(m, "bias", None)
                if b is not None and not isinstance(b, UninitializedParameter):
                    nn.init.zeros_(b)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight);
                nn.init.zeros_(m.bias)


# ------------------------------------------------------------
#              Discriminator: PatchGAN for 128×128
# ------------------------------------------------------------
class PatchDiscriminator64(nn.Module):
    def __init__(self, in_ch=3, base=64, leaky=0.2):
        super().__init__()
        def C(in_c, out_c, k=4, s=2, p=1, norm=True):
            layers = [nn.Conv2d(in_c, out_c, k, s, p, bias=not norm)]
            if norm:
                layers += [nn.InstanceNorm2d(out_c, affine=True)]
            layers += [nn.LeakyReLU(leaky, inplace=True)]
            return nn.Sequential(*layers)

        # 64x64 -> 32x32
        self.c1 = C(in_ch, base, norm=False)
        # 32x32 -> 16x16
        self.c2 = C(base, base*2)
        # 16x16 -> 8x8
        self.c3 = C(base*2, base*4)
        # keep 8x8 receptive growth (no downsample)
        self.c4 = nn.Sequential(
            nn.Conv2d(base*4, base*8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(base*8, affine=True),
            nn.LeakyReLU(leaky, inplace=True)
        )
        # 8x8 -> 7x7 logits (patch map)
        self.out = nn.Conv2d(base*8, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = self.c4(x)
        return self.out(x)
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
