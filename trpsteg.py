"""
trpsteg.py
==========

Reimplementation of TRPSteg:
    Wang et al., "Deep Image Steganography Using Transformer and Recursive
    Permutation", Entropy 24(7):878, 2022.
The authors' repository (github.com/Zmingcheng/Swim-image-steganography)
is no longer available, so this is written from the paper.

FROM THE PAPER
--------------
- Hiding: 3x3 conv -> residual Swin Transformer blocks (RSTB) -> 3x3 conv
  -> 3x3 conv producing the container. Extraction: same structure.
- Swin layers alternate regular and shifted windows (even count per RSTB),
  6 attention heads, LayerNorm before attention and MLP, GELU MLP,
  learnable relative position bias.
- Loss = MSE(cover, container) + beta * MSE(secret, recovered), beta = 1.
- Adam, lr 1e-4, 200 epochs, 144x144 images, ImageNet 45k/5k/5k.
- Recursive permutation: logistic map x0 = 0.51, r = 3.7.

FROM THE PAPER'S FIGURE 2
-------------------------
- Cover and secret are concatenated (144x144x6), then a 3x3 conv to 96
  channels: embedding dimension 96.
- Each RSTB has 6 Swin layers: [6,6,6,6] hiding (four RSTBs), [6,6,6]
  extraction (three RSTBs). Revision 1 used [2,2,2,2] / [2,2,2].
- The long shortcut is labeled "concat" but drawn as an addition and the
  result stays at 96 channels, so it is an addition.

NOT IN THE PAPER -- ASSUMED, ALL CONFIGURABLE
---------------------------------------------
- Window size: 8. MLP ratio: 2 (SwinIR values).
- Patch size 1 (one token per pixel), as in SwinIR, which the block design
  follows. LayerNorm after the patch embedding (SwinIR patch_norm=True).
- Long skip from the shallow conv to the end of the deep module (SwinIR).
- Output layer: linear (SwinIR). The paper names no output activation.
  out_act="sigmoid" reproduces the first run; a sigmoid saturates near 0
  and 1, which makes exact cover pixels hard to reach at 40+ dB.
- The container is predicted directly, as the paper describes, not as
  cover + residual.
If the first run lands well short of Table 1, these are the knobs.

REVISION 2 (checked against the paper's Algorithm 1)
----------------------------------------------------
- Permutation: each quadrant is recursively encrypted and THEN scrambled
  again, before the whole region is scrambled (Algorithm 1). Revision 1
  skipped the second per-quadrant scramble. double_scramble=False gives
  the revision-1 map.
- Added patch_norm and out_act (see above). patch_norm=False and
  out_act="sigmoid" give the revision-1 network exactly.

RECURSIVE PERMUTATION
---------------------
Built once per image size as a single index map, so encryption is one
gather and decryption is its exact inverse. Algorithm 2 sorts a chaotic
sequence S of the region's length; regenerating the logistic sequence
from x0 for each region equals taking the first n terms of one S. Note
that a pixel permutation
does not change PSNR: PSNR(decrypt(S'), S) == PSNR(S', encrypt(S)). The
Enc row in Table 1 is lower only because a scrambled secret is harder to
hide, not because decryption adds error.
"""

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
#  Swin building blocks
# ══════════════════════════════════════════════════════════════
def window_partition(x, ws):
    """(B,H,W,C) -> (B*nW, ws*ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)


def window_reverse(w, ws, H, W):
    """(B*nW, ws*ws, C) -> (B,H,W,C)"""
    C = w.shape[-1]
    B = w.shape[0] // ((H // ws) * (W // ws))
    x = w.view(B, H // ws, W // ws, ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)


class WindowAttention(nn.Module):
    def __init__(self, dim, ws, heads):
        super().__init__()
        self.ws, self.heads = ws, heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        c = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws),
                                       indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + (ws - 1)
        self.register_buffer("rel_idx", rel[..., 0] * (2 * ws - 1) + rel[..., 1],
                             persistent=False)

    def forward(self, x, mask=None):
        Bw, N, C = x.shape
        q, k, v = (self.qkv(x).view(Bw, N, 3, self.heads, C // self.heads)
                   .permute(2, 0, 3, 1, 4))
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.rel_bias[self.rel_idx.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(Bw // nW, nW, self.heads, N, N) + mask[None, :, None]
            attn = attn.view(Bw, self.heads, N, N)
        x = (attn.softmax(-1) @ v).transpose(1, 2).reshape(Bw, N, C)
        return self.proj(x)


class SwinLayer(nn.Module):
    def __init__(self, dim, heads, ws, shift, mlp_ratio):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.n1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, heads)
        self.n2 = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def _mask(self, H, W, device):
        if not self.shift:
            return None
        img = torch.zeros(1, H, W, 1, device=device)
        cnt = 0
        sl = (slice(0, -self.ws), slice(-self.ws, -self.shift), slice(-self.shift, None))
        for h in sl:
            for w in sl:
                img[:, h, w, :] = cnt
                cnt += 1
        mw = window_partition(img, self.ws).squeeze(-1)
        m = mw[:, None, :] - mw[:, :, None]
        return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)

    def forward(self, x, H, W):
        B, L, C = x.shape
        s = x
        x = self.n1(x).view(B, H, W, C)
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), (1, 2))
        w = self.attn(window_partition(x, self.ws), self._mask(H, W, x.device))
        x = window_reverse(w, self.ws, H, W)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), (1, 2))
        x = s + x.reshape(B, L, C)
        return x + self.mlp(self.n2(x))


class RSTB(nn.Module):
    """Residual Swin Transformer Block: `depth` Swin layers + 3x3 conv, residual."""

    def __init__(self, dim, depth, heads, ws, mlp_ratio):
        super().__init__()
        if depth % 2:
            raise ValueError("Swin layers per RSTB must be even (paper, Sec. 3)")
        self.layers = nn.ModuleList([
            SwinLayer(dim, heads, ws, (ws // 2) if i % 2 else 0, mlp_ratio)
            for i in range(depth)])
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):                      # x: (B,C,H,W)
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)
        for l in self.layers:
            t = l(t, H, W)
        return x + self.conv(t.transpose(1, 2).view(B, C, H, W))


class SwinNet(nn.Module):
    """Shallow conv -> RSTBs -> norm -> conv (+ shallow) -> output conv."""

    def __init__(self, in_ch, out_ch=3, dim=96, depths=(6, 6, 6, 6), heads=6,
                 window=8, mlp_ratio=2.0, patch_norm=True):
        super().__init__()
        self.window = window
        self.shallow = nn.Conv2d(in_ch, dim, 3, padding=1)
        self.embed_norm = nn.LayerNorm(dim) if patch_norm else nn.Identity()
        self.blocks = nn.ModuleList([RSTB(dim, d, heads, window, mlp_ratio)
                                     for d in depths])
        self.norm = nn.LayerNorm(dim)
        self.body_conv = nn.Conv2d(dim, dim, 3, padding=1)
        self.out = nn.Conv2d(dim, out_ch, 3, padding=1)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.window, (-W) % self.window
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        f0 = self.shallow(x)
        # Patch embedding: tokens + LayerNorm. The long skip uses f0 (pre-norm).
        f = self.embed_norm(f0.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for b in self.blocks:
            f = b(f)
        f = self.norm(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = self.out(self.body_conv(f) + f0)
        return y[..., :H, :W]


def _activate(y, out_act):
    if out_act == "sigmoid":
        return torch.sigmoid(y)
    if out_act == "linear":
        return y            # unclamped in training; metrics and PNG export clamp
    raise ValueError(f"out_act must be 'linear' or 'sigmoid', got {out_act!r}")


class TRPStegHide(nn.Module):
    """(cover, secret) in [0,1] -> container, nominally [0,1]."""

    def __init__(self, out_act="linear", **kw):
        super().__init__()
        self.out_act = out_act
        self.net = SwinNet(in_ch=6, out_ch=3, **kw)

    def forward(self, cover, secret):
        return _activate(self.net(torch.cat([cover, secret], 1)), self.out_act)


class TRPStegReveal(nn.Module):
    """container -> recovered secret, nominally [0,1]."""

    def __init__(self, out_act="linear", **kw):
        super().__init__()
        self.out_act = out_act
        self.net = SwinNet(in_ch=3, out_ch=3, **kw)

    def forward(self, container):
        return _activate(self.net(container), self.out_act)


# ══════════════════════════════════════════════════════════════
#  Recursive permutation (paper Algorithms 1-2)
# ══════════════════════════════════════════════════════════════
def logistic_sequence(n, x0=0.51, r=3.7):
    s = np.empty(n)
    x = x0
    for i in range(n):
        x = r * x * (1 - x)
        s[i] = x
    return s


@lru_cache(maxsize=8)
def recursive_permutation(H, W, x0=0.51, r=3.7, double_scramble=True):
    """
    Flat index map P of length H*W such that encrypted.flat = image.flat[P].

    Algorithm 1: for each quadrant (UL, LL, UR, LR), recurse into it, then
    scramble it; finally scramble the whole region. A scramble is the
    argsort of a logistic sequence of the region's size (Algorithm 2).
    Recursion stops when a half-size would be < 1.
    double_scramble=False drops the per-quadrant scramble (revision 1).
    """
    idx = np.arange(H * W).reshape(H, W)

    def scramble(region):
        flat = region.reshape(-1)
        return flat[np.argsort(logistic_sequence(flat.size, x0, r), kind="stable")
                    ].reshape(region.shape)

    def rec(region):
        h, w = region.shape
        nh, nw = h // 2, w // 2
        if nh < 1 or nw < 1:
            return region
        quad = (lambda q: scramble(rec(q))) if double_scramble else rec
        out = region.copy()
        out[:nh, :nw] = quad(region[:nh, :nw])      # upper left
        out[nh:, :nw] = quad(region[nh:, :nw])      # lower left
        out[:nh, nw:] = quad(region[:nh, nw:])      # upper right
        out[nh:, nw:] = quad(region[nh:, nw:])      # lower right
        return scramble(out)                        # whole region

    P = rec(idx).reshape(-1)
    Pinv = np.empty_like(P)
    Pinv[P] = np.arange(P.size)
    return P, Pinv


def encrypt(img, x0=0.51, r=3.7, double_scramble=True):
    """(B,C,H,W) -> pixel-scrambled; the same permutation for all channels
    (Algorithm 2 permutes rows of the flattened (w*h, 3) array)."""
    B, C, H, W = img.shape
    P, _ = recursive_permutation(H, W, x0, r, double_scramble)
    P = torch.as_tensor(P, device=img.device)
    return img.flatten(2)[:, :, P].view(B, C, H, W)


def decrypt(img, x0=0.51, r=3.7, double_scramble=True):
    B, C, H, W = img.shape
    _, Pinv = recursive_permutation(H, W, x0, r, double_scramble)
    Pinv = torch.as_tensor(Pinv, device=img.device)
    return img.flatten(2)[:, :, Pinv].view(B, C, H, W)


# ══════════════════════════════════════════════════════════════
#  Metrics
# ══════════════════════════════════════════════════════════════
def psnr(a, b):
    """Per-image PSNR in dB, inputs in [0,1]. Returns (B,)."""
    mse = (a.clamp(0, 1) - b.clamp(0, 1)).pow(2).flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(1e-10))


def _gauss(ws=11, sigma=1.5, device="cpu"):
    g = torch.exp(-((torch.arange(ws, device=device) - ws // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b):
    """Per-image SSIM (Wang et al. 2004, 11x11 Gaussian, sigma 1.5), mean over
    channels. Inputs in [0,1]. Returns (B,)."""
    a, b = a.clamp(0, 1), b.clamp(0, 1)
    C = a.shape[1]
    k = _gauss(device=a.device).expand(C, 1, 11, 11)
    f = lambda x: F.conv2d(x, k, groups=C)
    mu_a, mu_b = f(a), f(b)
    saa = f(a * a) - mu_a ** 2
    sbb = f(b * b) - mu_b ** 2
    sab = f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.flatten(1).mean(1)