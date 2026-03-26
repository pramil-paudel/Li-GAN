# SimpleGAN.py
# Conditional image generation from rev_partial.
# Goal: photorealistic output, not pixel-accurate reconstruction.
#
# Design principles:
#   Generator — weak encoder extracts semantic content, strong free decoder
#               generates photorealistic images. No skip connections so the
#               decoder cannot copy artifact-contaminated encoder features.
#               Style injection from bottleneck at every decoder level.
#   Discriminator — strong multi-scale PatchGAN with feature matching.
#               D is the teacher in this setup, not a side signal.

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
        self.act  = nn.LeakyReLU(0.2, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, ch, dil=1):
        super().__init__()
        self.c1  = ConvGN(ch, ch, k=3, s=1, p=dil)
        self.c1.conv.dilation = (dil, dil)
        self.c2  = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, dil, dilation=dil, bias=False),
            gn(ch)
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))


# ─────────────────────────── style injection ──────────────────────────────────

class StyleInject(nn.Module):
    """
    Injects style (scale + shift) from bottleneck into decoder feature maps.
    Replaces GroupNorm with learned affine transform conditioned on style vector.
    Allows bottleneck to globally control character of each decoder level —
    key for coherent generation without skip connections.
    """
    def __init__(self, style_dim, ch):
        super().__init__()
        self.norm  = nn.InstanceNorm2d(ch, affine=False)
        self.scale = nn.Linear(style_dim, ch)
        self.shift = nn.Linear(style_dim, ch)
        nn.init.ones_(self.scale.weight);  nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight); nn.init.zeros_(self.shift.bias)

    def forward(self, x, style):
        s = self.scale(style).view(-1, x.size(1), 1, 1)
        b = self.shift(style).view(-1, x.size(1), 1, 1)
        return self.norm(x) * (1 + s) + b


class StyledResBlock(nn.Module):
    """ResBlock with style injection — decoder building block."""
    def __init__(self, ch, style_dim):
        super().__init__()
        self.c1   = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.s1   = StyleInject(style_dim, ch)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.c2   = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.s2   = StyleInject(style_dim, ch)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, style):
        y = self.act1(self.s1(self.c1(x), style))
        y = self.s2(self.c2(y), style)
        return self.act2(x + y)


# ─────────────────────────── encoder ──────────────────────────────────────────

class SemanticEncoder(nn.Module):
    """
    Weak encoder — extracts semantic content from rev_partial.
    Deliberately bottlenecked to discard artifact details.
    Output is a style vector (semantic embedding) + spatial seed.
    """
    def __init__(self, base=64, style_dim=512):
        super().__init__()
        b = base
        self.enc = nn.Sequential(
            ConvGN(3,   b,   k=7, s=1, p=3),    # 128x128
            ConvGN(b,   b*2, k=4, s=2, p=1),    # 64x64
            ResBlock(b*2),
            ConvGN(b*2, b*4, k=4, s=2, p=1),    # 32x32
            ResBlock(b*4),
            ConvGN(b*4, b*8, k=4, s=2, p=1),    # 16x16
            ResBlock(b*8),
            ConvGN(b*8, b*8, k=4, s=2, p=1),    # 8x8
            ResBlock(b*8),
            ConvGN(b*8, b*8, k=4, s=2, p=1),    # 4x4
        )
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.to_style = nn.Sequential(
            nn.Flatten(),
            nn.Linear(b*8, style_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, x):
        feat  = self.enc(x)                      # (B, b*8, 4, 4)
        style = self.to_style(self.pool(feat))   # (B, style_dim)
        return style, feat


# ─────────────────────────── decoder ──────────────────────────────────────────

class GenerativeDecoder(nn.Module):
    """
    Strong free decoder with style injection at every level.
    No skip connections — generates from bottleneck freely.
    4x4 -> 8 -> 16 -> 32 -> 64 -> 128
    """
    def __init__(self, base=64, style_dim=512):
        super().__init__()
        b = base

        self.seed_proj = ConvGN(b*8, b*8, k=1, s=1, p=0)

        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.r5a = StyledResBlock(b*8, style_dim)
        self.r5b = StyledResBlock(b*8, style_dim)

        self.c4  = nn.Conv2d(b*8, b*4, 3, 1, 1, bias=False)
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.r4a = StyledResBlock(b*4, style_dim)
        self.r4b = StyledResBlock(b*4, style_dim)

        self.c3  = nn.Conv2d(b*4, b*2, 3, 1, 1, bias=False)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.r3a = StyledResBlock(b*2, style_dim)
        self.r3b = StyledResBlock(b*2, style_dim)

        self.c2  = nn.Conv2d(b*2, b, 3, 1, 1, bias=False)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.r2a = StyledResBlock(b, style_dim)
        self.r2b = StyledResBlock(b, style_dim)

        self.c1  = nn.Conv2d(b, b, 3, 1, 1, bias=False)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.r1a = StyledResBlock(b, style_dim)

        self.head = nn.Sequential(
            nn.Conv2d(b, b//2, 3, 1, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(b//2, 3, 1),
            nn.Tanh()
        )

        self._init_weights()

    def forward(self, feat, style):
        x = self.seed_proj(feat)                # (B, b*8, 4, 4)

        x = self.r5b(self.r5a(self.up5(x), style), style)          # 8x8

        x = self.r4b(self.r4a(self.up4(self.c4(x)), style), style)  # 16x16

        x = self.r3b(self.r3a(self.up3(self.c3(x)), style), style)  # 32x32

        x = self.r2b(self.r2a(self.up2(self.c2(x)), style), style)  # 64x64

        x = self.r1a(self.up1(self.c1(x)), style)                   # 128x128

        return self.head(x)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# ─────────────────────────── Generator ────────────────────────────────────────

class ConditionalGenerator(nn.Module):
    """
    Conditional photorealistic image generator.
    Input:  rev_partial (B, 3, 128, 128) in [-1, 1]
    Output: generated image (B, 3, 128, 128) in [-1, 1]
    """
    def __init__(self, base=64, style_dim=512):
        super().__init__()
        self.encoder = SemanticEncoder(base=base, style_dim=style_dim)
        self.decoder = GenerativeDecoder(base=base, style_dim=style_dim)
        self._init_weights()

    def forward(self, x_in):
        style, feat = self.encoder(x_in)
        return self.decoder(feat, style)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# ─────────────────────────── Discriminator ────────────────────────────────────

class MultiScaleDiscriminator(nn.Module):
    """
    Three-scale PatchGAN. D is the teacher — needs to be strong.
    Returns intermediate features per scale for feature matching loss.
    """
    def __init__(self, in_ch=3, base=64, leaky=0.2):
        super().__init__()

        def make_head():
            def C(ic, oc, k=4, s=2, p=1, norm=True):
                layers = [spectral_norm(nn.Conv2d(ic, oc, k, s, p, bias=not norm))]
                if norm:
                    layers += [nn.InstanceNorm2d(oc, affine=True)]
                layers += [nn.LeakyReLU(leaky, inplace=True)]
                return nn.Sequential(*layers)

            return nn.ModuleList([
                C(in_ch,  base,   norm=False),
                C(base,   base*2),
                C(base*2, base*4),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(base*4, base*8, 4, 1, 1, bias=False)),
                    nn.InstanceNorm2d(base*8, affine=True),
                    nn.LeakyReLU(leaky, inplace=True)
                ),
                spectral_norm(nn.Conv2d(base*8, 1, 4, 1, 1))
            ])

        self.head1 = make_head()
        self.head2 = make_head()
        self.head3 = make_head()
        self.pool2 = nn.AvgPool2d(2, 2)
        self.pool4 = nn.AvgPool2d(4, 4)

    def _run_head(self, layers, x):
        feats, cur = [], x
        for layer in layers:
            cur = layer(cur)
            feats.append(cur)
        return feats  # last = logits, rest = intermediate features

    def forward(self, x):
        return (
            self._run_head(self.head1, x),
            self._run_head(self.head2, self.pool2(x)),
            self._run_head(self.head3, self.pool4(x)),
        )


# ─────────────────────────── losses ───────────────────────────────────────────

def d_loss_ms(real_feats_ms, fake_feats_ms):
    """LSGAN D loss across all scales."""
    loss = 0.0
    for real_feats, fake_feats in zip(real_feats_ms, fake_feats_ms):
        r = real_feats[-1]
        f = fake_feats[-1]
        loss = loss + F.mse_loss(r, torch.ones_like(r))
        loss = loss + F.mse_loss(f, torch.zeros_like(f))
    return loss / len(real_feats_ms)


def g_adv_loss_ms(fake_feats_ms):
    """LSGAN G adversarial loss across all scales."""
    loss = 0.0
    for fake_feats in fake_feats_ms:
        f = fake_feats[-1]
        loss = loss + F.mse_loss(f, torch.ones_like(f))
    return loss / len(fake_feats_ms)


def feature_matching_loss(real_feats_ms, fake_feats_ms, n_layers=3):
    """
    G matches D's intermediate activations of real images.
    Primary stabiliser for generation training.
    """
    loss = 0.0
    count = 0
    for real_feats, fake_feats in zip(real_feats_ms, fake_feats_ms):
        for rf, ff in zip(real_feats[:-1][:n_layers], fake_feats[:-1][:n_layers]):
            loss = loss + F.l1_loss(ff, rf.detach())
            count += 1
    return loss / max(count, 1)


# ─────────────────────────── backwards compatibility ──────────────────────────

class UNetRefiner(ConditionalGenerator):
    def __init__(self, base=64, res_scale=0.35, **kwargs):
        super().__init__(base=base, style_dim=512)


class PatchDiscriminator64(MultiScaleDiscriminator):
    pass