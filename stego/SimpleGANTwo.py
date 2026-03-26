# SimpleGAN.py
# Practical conditional generator for steganographic secret generation.
#
# Key insight: full no-skip decoder collapses immediately with random init.
# Solution: gated skip connections initialised near zero — early training
# is stable (decoder works freely), later training can use encoder features
# selectively as the gate learns.
#
# Loss hierarchy for generation:
#   Primary:   adversarial + feature matching (realism)
#   Secondary: perceptual (structure)
#   Anchor:    L1 (colour stability, prevent collapse)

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


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.ds = ConvGN(in_ch, out_ch, k=4, s=2, p=1)
        self.rb = ResBlock(out_ch)

    def forward(self, x):
        return self.rb(self.ds(x))


# ─────────────────────────── gated skip connection ────────────────────────────

class GatedSkip(nn.Module):
    """
    Learnable skip gate initialised to near-zero.

    Early training: gate ~ 0, decoder works freely without artifact features.
    Later training: gate learns how much of each encoder feature to use.

    This avoids the white-collapse problem of no-skip decoders while
    preventing artifact-contaminated features from dominating.
    """
    def __init__(self, skip_ch, out_ch):
        super().__init__()
        self.proj = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.norm = gn(out_ch)
        # gate initialised near zero — skip starts inactive
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, skip):
        return torch.tanh(self.gate) * self.norm(self.proj(skip))


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up      = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvGN(in_ch, out_ch, 3, 1, 1)
        )
        self.skip    = GatedSkip(skip_ch, out_ch)
        self.fuse    = ConvGN(out_ch, out_ch, 3, 1, 1)
        self.rb      = ResBlock(out_ch)

    def forward(self, x, enc_feat):
        x = self.up(x)
        if x.shape[2:] != enc_feat.shape[2:]:
            x = F.interpolate(x, size=enc_feat.shape[2:],
                              mode='bilinear', align_corners=False)
        x = self.fuse(x + self.skip(enc_feat))
        return self.rb(x)


# ─────────────────────────── Generator ────────────────────────────────────────

class ConditionalGenerator(nn.Module):
    """
    Conditional generator for photorealistic secret image generation.

    Input:  rev_partial (B, 3, 128, 128) in [-1, 1]
    Output: generated image (B, 3, 128, 128) in [-1, 1] via tanh

    Architecture:
      - Standard UNet encoder (extracts structure from rev_partial)
      - Strong bottleneck with dilated ResBlocks (semantic compression)
      - Decoder with gated skips (gate init=0, learns to open selectively)
      - tanh output — no residual, G generates the image freely

    The gated skips are the key design choice:
      - At init: gate=0, decoder sees no encoder features → stable training
      - During training: gates open as needed, selectively using content
        from encoder while ignoring artifact-contaminated features
    """

    def __init__(self, base=64, style_dim=None):  # style_dim ignored, compat only
        super().__init__()
        b = base

        # encoder
        self.stem = ConvGN(3, b, k=7, s=1, p=3)         # 128x128
        self.d1   = Down(b,     b*2)                      # 64x64
        self.d2   = Down(b*2,   b*4)                      # 32x32
        self.d3   = Down(b*4,   b*8)                      # 16x16
        self.d4   = Down(b*8,   b*8)                      # 8x8

        # bottleneck
        self.bot  = nn.Sequential(
            ResBlock(b*8, dil=1),
            ResBlock(b*8, dil=2),
            ResBlock(b*8, dil=4),
            ResBlock(b*8, dil=2),
            ResBlock(b*8, dil=1),
        )

        # decoder with gated skips
        # skip_ch matches encoder output at each level
        self.u4 = UpBlock(b*8, b*8, b*4)    # skip=e4 (b*8)
        self.u3 = UpBlock(b*4, b*8, b*2)    # skip=e3 (b*8)
        self.u2 = UpBlock(b*2, b*4, b)      # skip=e2 (b*4)
        self.u1 = UpBlock(b,   b*2, b)      # skip=e1 (b*2)
        self.u0 = UpBlock(b,   b,   b)      # skip=stem (b)

        # output — tanh for [-1,1], no residual
        self.head = nn.Sequential(
            ConvGN(b, b//2, 3, 1, 1),
            nn.Conv2d(b//2, 3, 1),
            nn.Tanh()
        )
        # blend gate: init at -2 → sigmoid(-2)≈0.12
        # mostly identity at start but sigmoid'(-2)≈0.10 gives usable gradient
        # blend_gate gets 10x LR in build_gan to ensure it opens
        self.blend_gate = nn.Parameter(torch.full((1,), -2.0))

        self._init_weights()

    def forward(self, x_in):
        s  = self.stem(x_in)    # (B, b,   128, 128)
        e1 = self.d1(s)         # (B, b*2,  64,  64)
        e2 = self.d2(e1)        # (B, b*4,  32,  32)
        e3 = self.d3(e2)        # (B, b*8,  16,  16)
        e4 = self.d4(e3)        # (B, b*8,   8,   8)

        z  = self.bot(e4)       # (B, b*8,   8,   8)

        z  = self.u4(z,  e4)   # (B, b*4,  16,  16)
        z  = self.u3(z,  e3)   # (B, b*2,  32,  32)
        z  = self.u2(z,  e2)   # (B, b,    64,  64)
        z  = self.u1(z,  e1)   # (B, b,    64,  64) -> upsample to 128
        z  = self.u0(z,  s)    # (B, b,   128, 128)

        generated = self.head(z)
        # blend: starts ~0.02 (near identity), learns to open toward generation
        blend = torch.sigmoid(self.blend_gate)
        return blend * generated + (1.0 - blend) * x_in

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
        # gate already initialised to zero in GatedSkip


# ─────────────────────────── Discriminator ────────────────────────────────────

class MultiScaleDiscriminator(nn.Module):
    """
    Two-scale PatchGAN with spectral norm.
    Returns intermediate feature lists for feature matching loss.
    Scale 1: 128x128 — global structure
    Scale 2: 64x64  — local texture and artifacts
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
                    nn.LeakyReLU(leaky, inplace=True),
                ),
                spectral_norm(nn.Conv2d(base*8, 1, 4, 1, 1)),
            ])

        self.head1 = make_head()
        self.head2 = make_head()
        self.pool  = nn.AvgPool2d(2, 2)

    def _run(self, layers, x):
        feats, cur = [], x
        for layer in layers:
            cur = layer(cur)
            feats.append(cur)
        return feats

    def forward(self, x):
        return (
            self._run(self.head1, x),
            self._run(self.head2, self.pool(x)),
        )


# ─────────────────────────── losses ───────────────────────────────────────────

def d_loss_ms(real_feats_ms, fake_feats_ms):
    loss = 0.0
    for rf, ff in zip(real_feats_ms, fake_feats_ms):
        r, f = rf[-1], ff[-1]
        loss = loss + F.mse_loss(r, torch.ones_like(r))
        loss = loss + F.mse_loss(f, torch.zeros_like(f))
    return loss / len(real_feats_ms)


def g_adv_loss_ms(fake_feats_ms):
    loss = 0.0
    for ff in fake_feats_ms:
        f = ff[-1]
        loss = loss + F.mse_loss(f, torch.ones_like(f))
    return loss / len(fake_feats_ms)


def feature_matching_loss(real_feats_ms, fake_feats_ms, n_layers=3):
    loss = 0.0
    count = 0
    for rf_list, ff_list in zip(real_feats_ms, fake_feats_ms):
        for rf, ff in zip(rf_list[:-1][:n_layers], ff_list[:-1][:n_layers]):
            loss = loss + F.l1_loss(ff, rf.detach())
            count += 1
    return loss / max(count, 1)


# ─────────────────────────── backwards compatibility ──────────────────────────

class UNetRefiner(ConditionalGenerator):
    def __init__(self, base=64, res_scale=0.35, **kwargs):
        super().__init__(base=base)


class PatchDiscriminator64(MultiScaleDiscriminator):
    pass