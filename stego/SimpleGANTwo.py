# SimpleGAN.py
# Architecture designed specifically for steganographic artifact removal.
# Task: rev_partial (128x128, grid artifact + colour shift) -> clean secret image
#
# Key design decisions vs original UNetRefiner:
#   1. Artifact suppression stem before encoder (targets periodic grid pattern)
#   2. Attention-gated skip connections (decoder controls how much artifact leaks back)
#   3. CBAM attention at bottleneck (spatial attention localises the grid)
#   4. Multi-scale discriminator (two heads: 128x128 and 64x64 downsampled)
#      for more localised gradient signal on the artifact pattern

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


# ─────────────────────────── basic blocks ─────────────────────────────────────

def gn(ch):
    return nn.GroupNorm(num_groups=min(32, ch), num_channels=ch)


class ConvGN(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.norm = gn(out_ch)
        self.act  = nn.LeakyReLU(0.1, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DepthwiseSep(nn.Module):
    """Depthwise separable conv — efficient for high-frequency pattern suppression."""
    def __init__(self, ch, dil=1):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, 1, dil, dilation=dil, groups=ch, bias=False)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.norm = gn(ch)
        self.act  = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.pw(self.dw(x))))


class ResBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.c1 = ConvGN(ch, ch, k=3, s=1, p=dil)
        self.c1.conv.dilation = (dil, dil)
        self.c2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, dil, dilation=dil, bias=False),
            gn(ch)
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


# ─────────────────────────── attention modules ────────────────────────────────

class ChannelAttn(nn.Module):
    """Squeeze-and-excitation channel attention."""
    def __init__(self, ch, r=8):
        super().__init__()
        mid = max(4, ch // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class SpatialAttn(nn.Module):
    """Spatial attention — learns where the artifact is located."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1, keepdim=True).values
        m   = self.sig(self.conv(torch.cat([avg, mx], dim=1)))
        return x * m


class CBAM(nn.Module):
    """Channel + Spatial attention (Woo et al. 2018)."""
    def __init__(self, ch, r=8):
        super().__init__()
        self.ca = ChannelAttn(ch, r)
        self.sa = SpatialAttn()

    def forward(self, x):
        return self.sa(self.ca(x))


# ─────────────────────────── attention-gated skip ─────────────────────────────

class AttnGate(nn.Module):
    """
    Attention gate on skip connection (Oktay et al. 2018).
    Decoder signal (g) gates the encoder skip (x).
    f_g: channels of decoder feature after upsampling (out_ch of Up block)
    f_x: channels of encoder skip
    """
    def __init__(self, f_g, f_x):
        super().__init__()
        f_int = max(f_x // 2, 16)
        self.Wg  = nn.Sequential(nn.Conv2d(f_g, f_int, 1, bias=False), gn(f_int))
        self.Wx  = nn.Sequential(nn.Conv2d(f_x, f_int, 1, bias=False), gn(f_int))
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, 1, bias=False),
            gn(1),
            nn.Sigmoid()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # g: decoder feature (already upsampled to skip spatial size)
        # x: encoder skip
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        attn = self.psi(self.act(self.Wg(g) + self.Wx(x)))
        return x * attn


# ─────────────────────────── encoder / decoder blocks ─────────────────────────

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.ds = ConvGN(in_ch, out_ch, k=3, s=2, p=1)
        self.rb = ResBlock(out_ch)

    def forward(self, x):
        return self.rb(self.ds(x))


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            ConvGN(in_ch, out_ch, 3, 1, 1)
        )
        # f_g=out_ch because gate receives x AFTER upsampling conv
        self.gate = AttnGate(f_g=out_ch, f_x=skip_ch)
        self.proj = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.norm = gn(out_ch)
        self.fuse = ConvGN(out_ch * 2, out_ch, 3, 1, 1)
        self.rb   = ResBlock(out_ch)

    def forward(self, x, skip):
        x    = self.up(x)                      # in_ch -> out_ch, spatial x2
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        skip = self.gate(x, skip)              # g=x (out_ch), x=skip (skip_ch)
        skip = self.norm(self.proj(skip))      # skip_ch -> out_ch
        x    = self.fuse(torch.cat([x, skip], dim=1))
        return self.rb(x)


# ─────────────────────────── Generator: ArtifactRefiner ───────────────────────

class ArtifactRefiner(nn.Module):
    """
    Steganographic artifact removal network for 128x128 images.

    Architecture:
      1. Artifact suppression stem — depthwise separable convs with varying
         dilation (1, 2, 4) to suppress periodic grid patterns before they
         enter skip connections
      2. UNet encoder/decoder with attention-gated skips — decoder controls
         how much of each encoder feature passes through, preventing artifact
         re-injection via skips
      3. CBAM bottleneck — spatial attention explicitly localises the grid
      4. Residual output: y = x_in + res_scale * delta (stable training)

    Args:
        base      : base channel width (default 64; use 96 for more capacity)
        res_scale : residual blend (0.35 recommended for restoration tasks)
    """

    def __init__(self, base=64, res_scale=0.35):
        super().__init__()
        self.res_scale = res_scale
        b = base

        # ── 1. Artifact suppression stem ──────────────────────────────────────
        # Depthwise separable convs at dilation 1, 2, 4 cover the spatial
        # frequencies of the steganographic grid pattern without striding
        self.suppress = nn.Sequential(
            ConvGN(3, b, 3, 1, 1),
            DepthwiseSep(b, dil=1),
            DepthwiseSep(b, dil=2),
            DepthwiseSep(b, dil=4),
        )                                        # (B, b, 128, 128)

        # ── 2. Encoder ────────────────────────────────────────────────────────
        self.d1 = Down(b,     b * 2)             # -> (B, b*2, 64, 64)
        self.d2 = Down(b * 2, b * 4)             # -> (B, b*4, 32, 32)
        self.d3 = Down(b * 4, b * 8)             # -> (B, b*8, 16, 16)
        self.d4 = Down(b * 8, b * 8)             # -> (B, b*8,  8,  8)

        # ── 3. Bottleneck with CBAM ───────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ResBlock(b * 8, dil=1),
            ResBlock(b * 8, dil=2),
            CBAM(b * 8),                         # spatial attention on artifact locus
            ResBlock(b * 8, dil=4),
            ResBlock(b * 8, dil=2),
        )

        # ── 4. Decoder with attention-gated skips ─────────────────────────────
        self.u4 = Up(in_ch=b * 8, skip_ch=b * 8, out_ch=b * 4)   # 8  -> 16,  skip=e4 (b*8)
        self.u3 = Up(in_ch=b * 4, skip_ch=b * 8, out_ch=b * 2)   # 16 -> 32,  skip=e3 (b*8)
        self.u2 = Up(in_ch=b * 2, skip_ch=b * 4, out_ch=b)        # 32 -> 64,  skip=e2 (b*4)
        self.u1 = Up(in_ch=b,     skip_ch=b * 2, out_ch=b)        # 64 -> 128, skip=e1 (b*2)
        # u1 upsamples 64->128 but skip=e1 is 64x64, so Up.forward clamps back to 64.
        # Use stem s (128x128, b channels) as the final skip to stay at 128x128.
        self.u0 = Up(in_ch=b,     skip_ch=b,     out_ch=b)        # 64 -> 128, skip=s  (b)

        # ── 5. Output head ────────────────────────────────────────────────────
        self.head = nn.Sequential(
            ConvGN(b, b, 3, 1, 1),
            nn.Conv2d(b, 3, 1)
        )

        self._init_weights()

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        # x_in: (B, 3, 128, 128) in [-1, 1]
        s  = self.suppress(x_in)                # (B, b,   128, 128)
        e1 = self.d1(s)                         # (B, b*2,  64,  64)
        e2 = self.d2(e1)                        # (B, b*4,  32,  32)
        e3 = self.d3(e2)                        # (B, b*8,  16,  16)
        e4 = self.d4(e3)                        # (B, b*8,   8,   8)

        z = self.bottleneck(e4)                 # (B, b*8,   8,   8)

        z = self.u4(z, e4)                      # (B, b*4,  16,  16)
        z = self.u3(z, e3)                      # (B, b*2,  32,  32)
        z = self.u2(z, e2)                      # (B, b,    64,  64)
        z = self.u1(z, e1)                      # (B, b,    64,  64)  Up clamps to skip size
        z = self.u0(z, s)                       # (B, b,   128, 128)  skip=s restores full res

        delta = self.head(z)                    # (B, 3,   128, 128)
        return x_in + self.res_scale * delta

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)


# ─────────────────────────── Discriminator ────────────────────────────────────

class MultiScaleDiscriminator(nn.Module):
    """
    Two-scale PatchGAN discriminator for 128x128 input.

    Scale 1 operates on the full 128x128 — captures global colour/structure.
    Scale 2 operates on 64x64 (avg-pooled) — captures local artifact patterns.

    Both heads output patch logits; losses are averaged.
    Spectral norm on all conv layers for training stability.

    This replaces PatchDiscriminator64 which was designed for 64x64 input
    and gave too-coarse patch feedback on the artifact pattern at 128x128.
    """

    def __init__(self, in_ch=3, base=64, leaky=0.2):
        super().__init__()
        self.scale2_pool = nn.AvgPool2d(2, 2)   # 128 -> 64 for second head

        def make_head(first_norm=False):
            def C(ic, oc, k=4, s=2, p=1, norm=True):
                layers = [spectral_norm(nn.Conv2d(ic, oc, k, s, p, bias=not norm))]
                if norm:
                    layers += [nn.InstanceNorm2d(oc, affine=True)]
                layers += [nn.LeakyReLU(leaky, inplace=True)]
                return nn.Sequential(*layers)

            return nn.Sequential(
                C(in_ch,     base,    norm=False),   # 128->64 or 64->32
                C(base,      base*2),                # 64->32  or 32->16
                C(base*2,    base*4),                # 32->16  or 16->8
                nn.Sequential(                       # stride-1, grow receptive field
                    spectral_norm(nn.Conv2d(base*4, base*8, 4, 1, 1, bias=False)),
                    nn.InstanceNorm2d(base*8, affine=True),
                    nn.LeakyReLU(leaky, inplace=True)
                ),
                spectral_norm(nn.Conv2d(base*8, 1, 4, 1, 1))  # patch logits
            )

        self.head1 = make_head()   # full scale
        self.head2 = make_head()   # half scale

    def forward(self, x):
        x2 = self.scale2_pool(x)
        return self.head1(x), self.head2(x2)


# ─────────────────────────── multi-scale losses ───────────────────────────────

def d_ls_losses_ms(real_preds, fake_preds):
    """
    LSGAN discriminator loss across both scales.
    real_preds, fake_preds: tuples of (scale1_logits, scale2_logits)
    """
    loss = 0.0
    for r, f in zip(real_preds, fake_preds):
        loss = loss + F.mse_loss(r, torch.ones_like(r))
        loss = loss + F.mse_loss(f, torch.zeros_like(f))
    return loss / len(real_preds)


def g_ls_loss_ms(fake_preds):
    """LSGAN generator loss across both scales."""
    loss = 0.0
    for f in fake_preds:
        loss = loss + F.mse_loss(f, torch.ones_like(f))
    return loss / len(fake_preds)


# ─────────────────────────── kept for compatibility ───────────────────────────
# These are retained so existing imports don't break.
# New code should use ArtifactRefiner and MultiScaleDiscriminator directly.

class UNetRefiner(ArtifactRefiner):
    """Alias for backwards compatibility."""
    def __init__(self, base=64, res_scale=0.35, **kwargs):
        super().__init__(base=base, res_scale=res_scale)


class PatchDiscriminator64(MultiScaleDiscriminator):
    """Alias for backwards compatibility."""
    pass