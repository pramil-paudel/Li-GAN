"""
hiding_reveal_v3.py
===================

LiGAN v3: hiding and reveal networks redesigned so that

  1. what training sees is exactly what is saved to disk
     (the container is 8-bit by construction -- no float gap),
  2. there is no PixelShuffle write lattice,
  3. the secret reaches the network through one path only: a compact
     code of the lensless measurement, fused at the transformer's
     token grid. No late / direct secret injection.

Same call interface as v2, so the driver and stego_run.py need no
changes:  Hnet(cover_m11, secret_m11) -> container_m11
          Rnet(container_m11)          -> secret_m11
          Rnet(container_m11, return_cover_estimate=True)
                                       -> (secret_m11, cover_hat)

REMOVED FROM v2 HIDING NETWORK
------------------------------
  late secret injection (secret64_to_mid / fuse64 / secret_inject_gain)
  secret pixel_unshuffle + bilinear upsample
  write64 + PixelShuffle(2)              (the lattice)
  global FiLM                            (secret reduced to scalars)
  bilinear 4x upsample of deep features
  float tanh * res_scale residual, no_clamp_train

HIDING NETWORK
--------------
  secret (128x128x3) -> SecretEncoder -> code z (32x32 x code_ch), tanh
  cover -> shallow conv -> patch embed (32x32 tokens)
  z -> its own patch embed (patch 1, same token grid)
  [cover tokens ; code tokens] -> linear -> Swin RSTB groups
  -> learned upsample (phases mixed by convs) -> full-res write head
  -> per-value logits over integer steps {-max_step .. +max_step}
  container_u8 = clip(round(cover_u8) + delta, 0, 255)

  delta is chosen by argmax; in training the gradient passes through
  the softmax expectation (straight-through). The write head starts
  biased to delta = 0, so training starts from container == cover.

  Cover PSNR is set by the change pattern. With +-1 changes at a
  fraction p of values: PSNR = 48.13 + 10*log10(1/p) dB.

REVEAL NETWORK
--------------
  container -> [container ; res_gain * (container - cover_hat)]
  -> full-res conv stem -> patch embed (32x32) -> Swin RSTB groups
  -> code head -> z_hat (32x32 x code_ch) -> SecretDecoder
  -> lensless measurement (128x128x3), tanh

  Compression of the measurement through the code: 48 / code_ch
  (code_ch=8 -> 6x, 16 -> 3x).

DIAGNOSTICS (set on every forward)
----------------------------------
  Hnet.last_change_rate_hard  fraction of values changed (argmax)
  Hnet.last_change_rate_soft  expected fraction (softmax), differentiable
  Hnet.last_rate_loss         rate_weight * max(0, rate_soft - rate_target);
                              stego_run.py adds it to loss_H
  Hnet.last_code, Rnet.last_code   z and z_hat, for a code-recovery check

REVISION 2 (after the first run)
--------------------------------
  - The first run changed every 8-bit value by +-1 (PSNR 48.13 on every
    image): a 1-LSB change costs ~1.5e-5 in the cover loss, so nothing
    limited the change rate. rate_target / rate_weight add a hinge
    penalty on the expected change rate above the target.
  - The residual showed horizontal stripes, a content-independent
    periodic pattern from the PixelShuffle(4) upsample. upsample=
    "bilinear" (default) replaces it with bilinear x4 + convs;
    upsample="shuffle" gives the revision-1 path.

REVISION 3 (after the second run)
---------------------------------
  - The second run never wrote: container == cover (PSNR ~151 dB), and
    the reveal net output a flat mean. zero_bias=4 put ~96.5% on delta=0,
    and the straight-through gradient could not flip any value, so the
    reveal net never saw a signal. Two changes:
      * zero_bias default 4.0 -> 1.0 (delta=0 starts at ~58%)
      * soft warm-up: while hard_forward is False, the training
        container uses the continuous expected step, so the reveal net
        gets a signal from the first batch. The driver sets
        hard_forward = (epoch >= V3_SOFT_WARMUP_EPOCHS). During the
        warm-up, evaluation also uses the soft container, so the grid
        shows what training sees; from then on it is exact 8-bit.

REVISION 4 (after the third run)
--------------------------------
  - Even with the soft container nothing was written (PSNR ~151 dB):
    one 8-bit step is 1/127.5 in [-1, 1], so the reveal net's gradient
    to the write head was ~100x too small to move it. LiGAN's residual
    starts large (up to 0.38) and shrinks; v3 started at the final size.
    step_scale multiplies the soft step during the warm-up; the driver
    lowers it geometrically from V3_STEP_SCALE_START to 1, then switches
    to exact 8-bit +-1 steps.

REVISION 5 (after the fourth run)
---------------------------------
  - Still nothing written (PSNR ~132 dB) and a flat reveal output. The
    write head's last layer was zero-initialised, so the container held
    no secret information at step 0; the reveal net settled on the mean
    measurement, whose output does not depend on its input, so no
    gradient reached the hiding net. Deadlock.
  - write_init="default" (new default) keeps PyTorch's init on the last
    layer, so the container depends on the code from step 0.
    write_init="zero" gives the revision-4 behaviour.
  - stego_run.py adds two code losses (CODE_AE_WEIGHT, CODE_MATCH_WEIGHT):
    Rnet.decoder(z) ~ secret and z_hat ~ z.

REVISION 6 (after the fifth run)
--------------------------------
  - Container changed by a flat ~0.01 LSB everywhere (PSNR ~88 dB): the
    rate penalty (weight 1.0, starting excess 0.22) was ~100x the other
    losses and drove every value to delta = 0 in the first batches. It
    also counted p(+1) = p(-1) uncertainty as change during the warm-up.
    Now the penalty is off while hard_forward is False and rate_weight
    defaults to 0.1.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Same building blocks as v2. Edit this one line if your layout changes.
from stego.SwinRevealNew128 import (   # <-- BASE_MODULE
    PatchEmbedding,
    PatchUnembedding,
    RSTB,
)


def _n_down(patch_size):
    n = int(round(math.log2(patch_size)))
    if 2 ** n != patch_size:
        raise ValueError(f"patch_size must be a power of 2, got {patch_size}")
    return n


def _init_linear_ln(m):
    """SwinIR-style init for transformer parts."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


# =====================================================
#   Secret code: encoder (in Hnet) / decoder (in Rnet)
# =====================================================
class SecretEncoder(nn.Module):
    """128x128x3 measurement -> (128/patch) grid x code_ch, in [-1, 1]."""

    def __init__(self, code_ch=8, width=64, patch_size=4):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.GELU()]
        for _ in range(_n_down(patch_size)):
            layers += [nn.Conv2d(width, width, 4, stride=2, padding=1), nn.GELU(),
                       nn.Conv2d(width, width, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(width, code_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, s):
        return torch.tanh(self.net(s))


class SecretDecoder(nn.Module):
    """Code grid -> 128x128x3 measurement in [-1, 1]. Nearest upsampling
    + conv (no transposed conv), so no checkerboard pattern."""

    def __init__(self, code_ch=8, width=64, patch_size=4):
        super().__init__()
        layers = [nn.Conv2d(code_ch, width, 3, padding=1), nn.GELU()]
        for _ in range(_n_down(patch_size)):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"),
                       nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
                       nn.Conv2d(width, width, 3, padding=1), nn.GELU()]
        layers += [nn.Conv2d(width, 3, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return torch.tanh(self.net(z))


class LearnedUpsample(nn.Module):
    """
    mode="bilinear": bilinear x factor, then two convs. Every output pixel
    is computed by the same weights, so no phase-dependent pattern.
    mode="shuffle":  PixelShuffle x factor, then two convs (revision 1).
    Each phase comes from different channels, which produced a periodic
    stripe pattern in the residual.
    """

    def __init__(self, channels, factor=4, mode="bilinear"):
        super().__init__()
        if mode not in ("bilinear", "shuffle"):
            raise ValueError(f"upsample must be 'bilinear' or 'shuffle', got {mode!r}")
        self.mode, self.factor = mode, int(factor)
        if mode == "shuffle":
            self.proj = nn.Conv2d(channels, channels * factor ** 2, 3, padding=1)
            self.shuffle = nn.PixelShuffle(factor)
        self.mix = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        if self.mode == "shuffle":
            x = self.shuffle(self.proj(x))
        else:
            x = F.interpolate(x, scale_factor=self.factor, mode="bilinear",
                              align_corners=False)
        return self.mix(x)


# =====================================================
#   Hiding network v3
# =====================================================
class HidingNetV3(nn.Module):
    def __init__(
        self,
        mid_channels=112,
        patch_size=4,
        num_groups=4,
        inner_layers=2,
        win=8,
        num_heads=8,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.02,
        code_ch=8,           # compression 48 / code_ch
        enc_width=64,
        max_step=1,          # delta in {-max_step .. +max_step} (8-bit units)
        tau=1.0,             # softmax temperature for the straight-through gradient
        zero_bias=1.0,       # initial logit advantage of delta = 0 (4.0 never wrote)
        rate_target=0.2,     # allowed fraction of 8-bit values changed
        rate_weight=0.1,     # weight of the hinge penalty above rate_target
        upsample="bilinear", # "bilinear" | "shuffle" (revision 1)
        write_init="default",# "default" | "zero" (zero deadlocked training)
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.max_step = int(max_step)
        self.tau = float(tau)
        self.rate_target = float(rate_target)
        self.rate_weight = float(rate_weight)
        K = 2 * self.max_step + 1
        self.register_buffer("levels", torch.arange(-self.max_step, self.max_step + 1,
                                                    dtype=torch.float32), persistent=False)

        self.encoder = SecretEncoder(code_ch, enc_width, patch_size)

        self.shallow_cover = nn.Sequential(nn.Conv2d(3, mid_channels, 3, padding=1), nn.GELU())
        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=self.patch_size)
        # Code tokens use the same embedding class (patch 1), so both
        # token sequences share one grid and one ordering.
        self.code_embed = PatchEmbedding(code_ch, mid_channels, patch_size=1)
        self.fuse_tokens = nn.Linear(2 * mid_channels, mid_channels)

        self.transformer = nn.ModuleList([
            RSTB(embed_dim=mid_channels, num_layers=inner_layers, win=win,
                 num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop,
                 attn_drop=attn_drop, drop_path=drop_path)
            for _ in range(num_groups)
        ])
        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()
        self.up = LearnedUpsample(mid_channels, factor=self.patch_size, mode=upsample)

        self.write = nn.Sequential(
            nn.Conv2d(2 * mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, 3 * K, 3, padding=1),
        )

        self.fuse_tokens.apply(_init_linear_ln)
        self.norm.apply(_init_linear_ln)
        # Bias favours delta = 0. With write_init="zero" the weights are
        # zero too and the container starts exactly at the cover -- which
        # deadlocked training (no secret information, no reveal gradient).
        last = self.write[-1]
        if write_init == "zero":
            nn.init.zeros_(last.weight)
        elif write_init != "default":
            raise ValueError(f"write_init must be 'default' or 'zero', got {write_init!r}")
        with torch.no_grad():
            b = torch.zeros(3, K)
            b[:, self.max_step] = float(zero_bias)
            last.bias.copy_(b.view(-1))

        # Set by the driver each epoch: False during the soft warm-up,
        # and the warm-up amplitude multiplier (1 = final +-1 steps).
        self.hard_forward = True
        self.step_scale = 1.0

        self.last_change_rate_hard = 0.0
        self.last_change_rate_soft = None
        self.last_rate_loss = None
        self.last_code = None

    def forward(self, cover_m11, secret_m11):
        B, _, H, W = cover_m11.shape

        # ---- secret: the only path in ----
        z = self.encoder(secret_m11)
        self.last_code = z

        fC = self.shallow_cover(cover_m11)
        tokens, Ht, Wt = self.patch_embed(fC)
        if z.shape[-2:] != (Ht, Wt):
            z = F.interpolate(z, size=(Ht, Wt), mode="bilinear", align_corners=False)
        z_tokens, _, _ = self.code_embed(z)
        tokens = self.fuse_tokens(torch.cat([tokens, z_tokens], dim=-1))

        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)
        deep = self.patch_unembed(self.norm(tokens), Ht, Wt)
        deep = self.up(deep)
        if deep.shape[-2:] != (H, W):
            deep = F.interpolate(deep, size=(H, W), mode="bilinear", align_corners=False)

        # ---- integer write ----
        K = 2 * self.max_step + 1
        logits = self.write(torch.cat([fC, deep], dim=1)).view(B, 3, K, H, W)
        probs = torch.softmax(logits / self.tau, dim=2)
        lv = self.levels.view(1, 1, K, 1, 1)
        hard = self.levels[probs.argmax(dim=2)]                      # (B,3,H,W)
        soft = (probs * lv).sum(dim=2)
        if not self.hard_forward:
            # Warm-up: continuous step in training AND evaluation, so the
            # validation grid shows what training sees. Not storable as
            # 8-bit; the exact 8-bit container starts with hard_forward.
            delta = soft * self.step_scale
        elif self.training:
            delta = soft + (hard - soft).detach()                    # forward: integer
        else:
            delta = hard

        cover_u8 = torch.round((cover_m11.detach().clamp(-1, 1) + 1) * 127.5)
        cont_u8 = (cover_u8 + delta).clamp(0, 255)
        out = cont_u8 / 127.5 - 1.0

        rate_soft = 1.0 - probs[:, :, self.max_step].mean()
        self.last_change_rate_soft = rate_soft
        if self.hard_forward:
            self.last_rate_loss = self.rate_weight * F.relu(rate_soft - self.rate_target)
        else:
            # Off during the soft warm-up: there it counts uncertainty
            # (p(+1) = p(-1)) as change and pushed every value to delta = 0.
            self.last_rate_loss = rate_soft.new_zeros(())
        self.last_change_rate_hard = float((hard != 0).float().mean())
        return out


# =====================================================
#   Reveal network v3
# =====================================================
class RevealNetV3(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        patch_size=4,
        num_groups=2,
        inner_layers=4,
        win=8,
        num_heads=8,
        mlp_ratio=4.0,
        code_ch=8,           # must match HidingNetV3
        dec_width=64,
        stem_ch=64,
        estimate_cover=True,
        res_gain=16.0,       # scales (container - cover_hat); 1 LSB = 1/127.5
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.estimate_cover = bool(estimate_cover)
        self.res_gain = float(res_gain)

        if self.estimate_cover:
            self.cover_est = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 3, 3, padding=1),
            )
        in_ch = 6 if self.estimate_cover else 3

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, stem_ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(stem_ch, stem_ch, 3, padding=1), nn.GELU(),
        )
        self.patch_embed = PatchEmbedding(stem_ch, embed_dim, patch_size=self.patch_size)
        self.transformer = nn.ModuleList([
            RSTB(embed_dim=embed_dim, num_layers=inner_layers, win=win,
                 num_heads=num_heads, mlp_ratio=mlp_ratio, drop=0.0,
                 attn_drop=0.0, drop_path=0.0)
            for _ in range(num_groups)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.patch_unembed = PatchUnembedding()
        self.code_head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(embed_dim, code_ch, 3, padding=1),
        )
        self.decoder = SecretDecoder(code_ch, dec_width, patch_size)

        self.norm.apply(_init_linear_ln)
        self.last_code = None

    def forward(self, x, return_cover_estimate: bool = False):
        cover_hat = None
        if self.estimate_cover:
            cover_hat = torch.tanh(self.cover_est(x))
            feat_in = torch.cat([x, self.res_gain * (x - cover_hat)], dim=1)
        else:
            feat_in = x

        f = self.stem(feat_in)
        tokens, Ht, Wt = self.patch_embed(f)
        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)
        deep = self.patch_unembed(self.norm(tokens), Ht, Wt)

        z_hat = torch.tanh(self.code_head(deep))
        self.last_code = z_hat
        secret = self.decoder(z_hat)
        if secret.shape[-2:] != x.shape[-2:]:
            secret = F.interpolate(secret, size=x.shape[-2:], mode="bilinear",
                                   align_corners=False)

        if return_cover_estimate:
            return secret, cover_hat
        return secret