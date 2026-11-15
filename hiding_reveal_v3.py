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

REVISION 10 -- attn="global"
----------------------------
  GlobalGroup replaces the windowed Swin RSTB: every token attends to
  all tokens (1,024 at the 32x32 grid) through F.scaled_dot_product_
  attention, with a fixed 2D sin-cos position code added once before
  the groups (global attention has no window position bias). Same
  group structure as RSTB (layers, 3x3 conv, residual). Motivation: a
  lensless measurement is globally multiplexed; an 8x8 window sees 64
  of 1,024 tokens per layer.

REVISION 9 -- output="direct" (now the default in the driver)
-------------------------------------------------------------
  container = net (linear write head, clamped to [-1, 1] at evaluation).
  The cover is not added back; the network produces every container
  pixel. The write head still receives the cover features fC next to
  the transformer features (a feature skip, as in TRPSteg's long skip),
  but the output is not cover + residual.

REVISION 8 -- storage_bits
--------------------------
  storage_bits=None: float container, no rounding (cover + r, as in
  LiGAN). 8 / 16: round to that storage depth. Set from the driver
  (STORAGE_BITS).

REVISION 7 (after the sixth run) -- output="round", now the default
--------------------------------------------------------------------
  - With +-1 steps the reveal net lost the secret as the step size
    approached 1 (flat output from epoch 8). The step limit, rate target
    and step-scale schedule were fixed choices, not learned.
  - output="round": r = res_scale * tanh(net) as in LiGAN, and the
    container is cover_u8 + round(r * 127.5) (straight-through in
    training). The cover, reveal and code losses decide how large each
    change is; sub-half-step changes round away, so the net learns to
    write only what survives 8-bit storage. No max_step, no rate
    penalty, no step scale. The soft warm-up (no rounding) stays.
  - output="discrete" keeps revisions 1-6 for the ablation.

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


# =====================================================
#   Global attention (attn="global")
# =====================================================
def sincos_2d(H, W, dim, device, dtype):
    """Fixed 2D sin-cos position code, (1, H*W, dim), row-major order."""
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d, device=device, dtype=torch.float32) / max(d, 1)))
    y, x = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                          torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    oy = y.reshape(-1, 1) * omega[None]
    ox = x.reshape(-1, 1) * omega[None]
    pe = torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1)
    if pe.shape[1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[1]))
    return pe.to(dtype)[None]


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.dim() - 1)), device=x.device) >= self.p
        return x * keep / (1.0 - self.p)


def _attention(q, k, v):
    """softmax(q k^T / sqrt(d)) v. Uses PyTorch's fused kernel when available
    (PyTorch >= 2.0); otherwise computes it explicitly. At 1,024 tokens the
    explicit matrix is 1,024 x 1,024 per head, which fits easily."""
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v)
    w = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    return w.softmax(dim=-1) @ v


class GlobalLayer(nn.Module):
    """Pre-norm transformer layer; every token attends to every token."""

    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.h = num_heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = (self.qkv(self.n1(x)).view(B, N, 3, self.h, C // self.h)
                   .permute(2, 0, 3, 1, 4))
        a = _attention(q, k, v)
        a = a.transpose(1, 2).reshape(B, N, C)
        x = x + self.dp(self.proj(a))
        return x + self.dp(self.mlp(self.n2(x)))


class GlobalGroup(nn.Module):
    """Drop-in for RSTB with global attention: `num_layers` GlobalLayers,
    then a 3x3 conv, with a residual over the group. Same call signature:
    (tokens, H, W) -> (tokens, H, W). Tokens are row-major (B, H*W, C)."""

    def __init__(self, embed_dim, num_layers, num_heads, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.layers = nn.ModuleList([GlobalLayer(embed_dim, num_heads, mlp_ratio, drop_path)
                                     for _ in range(num_layers)])
        self.conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)
        self.apply(_init_linear_ln)

    def forward(self, t, H, W):
        x = t
        for layer in self.layers:
            x = layer(x)
        B, N, C = x.shape
        y = self.conv(x.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
        return t + y, H, W


def build_groups(attn, embed_dim, num_groups, inner_layers, win, num_heads,
                 mlp_ratio, drop, attn_drop, drop_path):
    if attn == "global":
        return nn.ModuleList([GlobalGroup(embed_dim, inner_layers, num_heads, mlp_ratio, drop_path)
                              for _ in range(num_groups)])
    if attn == "window":
        return nn.ModuleList([RSTB(embed_dim=embed_dim, num_layers=inner_layers, win=win,
                                   num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop,
                                   attn_drop=attn_drop, drop_path=drop_path)
                              for _ in range(num_groups)])
    raise ValueError(f"attn must be 'window' or 'global', got {attn!r}")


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
        # ---- write mode ----
        # "round" (default): change size learned by the loss.
        #     r = res_scale * tanh(net); container_u8 = cover_u8 + round(r*127.5)
        #     res_scale is only an upper bound (0.38 = LiGAN, ~+-48 steps).
        # "direct": container = net. No cover pass-through; the network
        #     produces every container pixel (TRPSteg-style output).
        # "discrete": per-value choice in {-max_step..+max_step} with a rate
        #     penalty (revisions 1-6). The settings below apply only to it.
        output="round",
        res_scale=0.38,
        storage_bits=8,      # "round" only: 8 = round to 8-bit; None = float container (no rounding)
        max_step=1,          # delta in {-max_step .. +max_step} (8-bit units)
        tau=1.0,             # softmax temperature for the straight-through gradient
        zero_bias=1.0,       # initial logit advantage of delta = 0 (4.0 never wrote)
        rate_target=0.2,     # allowed fraction of 8-bit values changed
        rate_weight=0.1,     # weight of the hinge penalty above rate_target
        upsample="bilinear", # "bilinear" | "shuffle" (revision 1)
        write_init="default",# "default" | "zero" (zero deadlocked training)
        attn="window",       # "window" (Swin 8x8, from your RSTB) | "global" (all tokens)
    ):
        super().__init__()
        if output not in ("direct", "round", "discrete"):
            raise ValueError(f"output must be 'direct', 'round' or 'discrete', got {output!r}")
        self.output = output
        self.res_scale = float(res_scale)
        if storage_bits not in (None, 8, 16):
            raise ValueError(f"storage_bits must be None, 8 or 16, got {storage_bits!r}")
        self.storage_bits = storage_bits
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

        self.attn = attn
        self.transformer = build_groups(attn, mid_channels, num_groups, inner_layers, win,
                                        num_heads, mlp_ratio, drop, attn_drop, drop_path)
        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()
        self.up = LearnedUpsample(mid_channels, factor=self.patch_size, mode=upsample)

        self.write = nn.Sequential(
            nn.Conv2d(2 * mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, 3 * K if output == "discrete" else 3, 3, padding=1),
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
        if output == "discrete":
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
        if self.attn == "global":   # global attention has no window position bias
            tokens = tokens + sincos_2d(Ht, Wt, tokens.shape[-1], tokens.device, tokens.dtype)

        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)
        deep = self.patch_unembed(self.norm(tokens), Ht, Wt)
        deep = self.up(deep)
        if deep.shape[-2:] != (H, W):
            deep = F.interpolate(deep, size=(H, W), mode="bilinear", align_corners=False)

        cover_u8 = torch.round((cover_m11.detach().clamp(-1, 1) + 1) * 127.5)

        # ---- write, mode "direct": container = net, no cover pass-through ----
        if self.output == "direct":
            y = self.write(torch.cat([fC, deep], dim=1))           # [-1, 1] units, linear
            if self.storage_bits is not None:
                levels = 2 ** self.storage_bits - 1
                y_q = (y.clamp(-1, 1) + 1) * levels / 2
                q = torch.round(y_q)
                if not self.hard_forward:
                    pass                                             # warm-up: no rounding
                elif self.training:
                    y_q = y_q + (q - y_q).detach()
                else:
                    y_q = q
                y = y_q * 2 / levels - 1.0
            elif not self.training:
                y = y.clamp(-1, 1)                                   # storable range at eval
            changed = ((y - cover_m11).abs() * 127.5 >= 0.5).float().mean()
            self.last_change_rate_hard = float(changed)
            self.last_change_rate_soft = None
            self.last_rate_loss = None
            return y

        # ---- write, mode "round": the loss sets the size of each change ----
        if self.output == "round":
            y = self.write(torch.cat([fC, deep], dim=1))
            r = self.res_scale * torch.tanh(y)                       # [-1, 1] units

            if self.storage_bits is None:
                # Float container: no rounding at all (LiGAN-style output).
                self.last_change_rate_hard = float(((r * 127.5).abs() >= 0.5).float().mean())
                self.last_change_rate_soft = None
                self.last_rate_loss = None
                return cover_m11 + r

            levels = 2 ** self.storage_bits - 1                      # 255 or 65535
            cover_q = torch.round((cover_m11.detach().clamp(-1, 1) + 1) * levels / 2)
            r_u8 = r * levels / 2                                     # storage units
            q = torch.round(r_u8)
            if not self.hard_forward:
                delta = r_u8                                         # warm-up: no rounding
            elif self.training:
                delta = r_u8 + (q - r_u8).detach()                   # forward: integer
            else:
                delta = q
            cont_q = (cover_q + delta).clamp(0, levels)
            self.last_change_rate_hard = float((q != 0).float().mean())
            self.last_change_rate_soft = None
            self.last_rate_loss = None                               # no rate penalty
            return cont_q * 2 / levels - 1.0

        # ---- write, mode "discrete" (revisions 1-6) ----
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
        attn="window",       # "window" | "global"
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
        self.attn = attn
        self.transformer = build_groups(attn, embed_dim, num_groups, inner_layers, win,
                                        num_heads, mlp_ratio, 0.0, 0.0, 0.0)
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
        if self.attn == "global":
            tokens = tokens + sincos_2d(Ht, Wt, tokens.shape[-1], tokens.device, tokens.dtype)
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