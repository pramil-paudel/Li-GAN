import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# =========================
#    Core Token Helpers
# =========================
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        return tokens, H, W


class PatchUnembedding(nn.Module):
    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
            assert side * side == N
            H = W = side
        return rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)


def window_partition(x, win):
    B, H, W, C = x.shape
    assert H % win == 0 and W % win == 0
    x = x.view(B, H // win, win, W // win, win, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)
    return x


def window_reverse(windows, win, H, W):
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# =========================
#    MLP & StochasticDepth
# =========================
class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x


class StochasticDepth(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


# =========================
#    Window Attention
# =========================
class WindowAttention(nn.Module):
    def __init__(self, dim, win=8, num_heads=6, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.win = win
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * win - 1) * (2 * win - 1), num_heads)
        )
        coords = torch.stack(torch.meshgrid(
            torch.arange(win), torch.arange(win), indexing='ij'
        ))
        coords_flat = coords.flatten(1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += win - 1
        rel[:, :, 1] += win - 1
        rel[:, :, 0] *= 2 * win - 1
        self.register_buffer('relative_position_index', rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x):
        Bn, N, C = x.shape
        qkv = self.qkv(x).reshape(Bn, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(N, N, -1).permute(2, 0, 1).unsqueeze(0)
        attn = (attn + bias).softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
        return self.proj_drop(self.proj(out))


# =========================
#    Swin Block & RSTB
# =========================
class SwinBlock(nn.Module):
    def __init__(self, dim, win=8, shift=False, num_heads=6,
                 mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.win = win
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, win=win, num_heads=num_heads,
                                    attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path2 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, H, W):
        B, N, C = x.shape
        x_2d = rearrange(self.norm1(x), "b (h w) c -> b h w c", h=H, w=W)
        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(-self.win // 2, -self.win // 2), dims=(1, 2))
        x_win = window_partition(x_2d, self.win).view(-1, self.win * self.win, C)
        attn_out = self.attn(x_win).view(-1, self.win, self.win, C)
        x_2d = window_reverse(attn_out, self.win, H, W)
        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(self.win // 2, self.win // 2), dims=(1, 2))
        x = x + self.drop_path1(rearrange(x_2d, "b h w c -> b (h w) c"))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class RSTB(nn.Module):
    def __init__(self, embed_dim, num_layers=2, win=8, num_heads=6,
                 mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(embed_dim, win=win, shift=(i % 2 == 1), num_heads=num_heads,
                      mlp_ratio=mlp_ratio, drop=drop, attn_drop=attn_drop, drop_path=drop_path)
            for i in range(num_layers)
        ])
        self.patch_unembed = PatchUnembedding()
        self.conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)

    def forward(self, tokens, H, W):
        res = tokens
        x = tokens
        for blk in self.blocks:
            x = blk(x, H, W)
        x_img = self.conv(self.patch_unembed(x, H, W))
        x = rearrange(x_img, "b c h w -> b (h w) c")
        return x + res, H, W


# =========================
#    FiLM  (FIX 3: removed tanh on gamma)
# =========================
class FiLM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.to_beta  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x, cond):
        # FIX 3: gamma had tanh which capped modulation range to [0, 2].
        # Removed tanh — gamma can now scale freely, allowing much stronger
        # FiLM conditioning when the cover and secret are very different in texture.
        # beta unchanged.
        gamma = self.to_gamma(cond)   # was: torch.tanh(...)
        beta  = self.to_beta(cond)
        return x * (1 + gamma) + beta


# =========================
#    HidingNet  (all 5 fixes applied)
# =========================
class SwinHidingNet6Ch_Secret128(nn.Module):
    """
    Inputs:
      cover_128  : (B,3,128,128) in [-1,1]
      secret_128 : (B,3,128,128) in [-1,1]
    Output:
      container_128 : (B,3,128,128) in [-1,1]

    FIXES vs original
    -----------------
    FIX 1 — Residual written at full 128×128 resolution
        The original downsampled to 64×64 with avg_pool2d before writing the
        residual, discarding the high-frequency information the transformer
        just computed.  The residual is now written directly at 128×128 via a
        new write128 conv head.  The 64-branch (secret64_to_mid, fuse64) is
        retained for secret injection but the PixelShuffle upsampling is gone.

    FIX 2 — Secret round-trip (unshuffle→interpolate) removed
        The original did pixel_unshuffle to 64×64 then immediately
        bilinear-interpolated back to 128×128 for the shallow encoder,
        introducing interpolation blur for no benefit.  shallow_secret now
        receives secret_128 directly (3 channels, not 12).  The 64×64
        pixel-unshuffled form is still used only for the secondary injection
        branch, where the sub-pixel layout genuinely helps.

    FIX 3 — FiLM gamma no longer clamped by tanh
        tanh limited gamma to (-1, 1), so the modulated feature could only
        be scaled between 0× and 2×.  Removing tanh lets FiLM apply
        unrestricted affine modulation, which is the standard formulation.

    FIX 4 — softplus for res_scale_rgb instead of hard clamp
        clamp() kills gradients at the boundaries.  softplus is smooth and
        always positive everywhere, giving healthy gradient flow throughout
        training.  Init kept at 0.25 mean so pre-trained checkpoints that
        used the old scalar res_scale=0.25 can be resumed with minimal drift.

    FIX 5 — Soft clamp (tanh) replaces hard clamp on output
        The hard .clamp(-1, 1) zeros gradients at saturation.  Using tanh
        instead lets the network learn to stay in range naturally, which
        reduces edge/highlight clipping artifacts in the container image.
        At inference we apply the tanh as well (identical behavior, smooth).
    """
    def __init__(
        self,
        mid_channels=96,
        patch_size=4,
        num_groups=5,
        inner_layers=2,
        win=8,
        num_heads=6,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.05,
        use_film=True,
        pad=0,
        res_scale=0.25,          # kept for API compat; used as softplus init seed
        no_clamp_train=True,     # kept for API compat; no longer used (tanh is always on)
        secret_inject_gain=0.5,  # kept for API compat — see FIX below
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.use_film = bool(use_film)
        # no_clamp_train no longer needed — tanh handles it uniformly
        self.secret_inject_gain = float(secret_inject_gain)

        # FIX 4: softplus(raw) replaces clamp for res_scale_rgb.
        # Init raw so that softplus(raw) ≈ res_scale at start.
        # softplus(x) = log(1+exp(x))  →  x = log(exp(res_scale)-1)
        init_val = torch.log(torch.exp(torch.tensor(res_scale)) - 1.0)
        self.res_scale_raw = nn.Parameter(torch.full((3,), init_val.item()))

        # FIX 2: shallow_secret now takes 3-channel secret_128 directly.
        # No more pixel_unshuffle→interpolate round-trip.
        self.shallow_cover = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels, 3, padding=1),
            nn.GELU()
        )
        self.shallow_secret = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            # FIX 2 cont.: 3→mid directly (was: 12→mid//2→mid with blur)
            # Wider first layer improves capacity without the round-trip cost.
            nn.Conv2d(3, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
        )

        # FIX 3: FiLM gamma tanh removed (see FiLM class above)
        self.film = FiLM(mid_channels) if self.use_film else None
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_channels, mid_channels, 1), nn.Sigmoid()
        ) if not self.use_film else None

        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=self.patch_size)

        self.transformer = nn.ModuleList([
            RSTB(embed_dim=mid_channels, num_layers=inner_layers, win=win,
                 num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop,
                 attn_drop=attn_drop, drop_path=drop_path)
            for _ in range(num_groups)
        ])

        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        # Secondary secret injection branch at 64×64 (unchanged from original)
        # secret_inject_gain=0.5 is kept here for now — can be set to 1.0 in
        # follow-up experiments without architectural changes.
        self.secret64_to_mid = nn.Conv2d(12, mid_channels, 3, padding=1)
        self.fuse64 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        # FIX 1: write128 replaces write64 + PixelShuffle.
        # Residual is written directly at 128×128, preserving all the spatial
        # detail the transformer computed at full resolution.
        # tanh removed from the output of write128 (FIX 1 + FIX 5 synergy:
        # the network output is scaled and then tanh'd at the container level).
        self.write128 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, 3, 3, padding=1)
            # No tanh here — scale + container-level tanh (FIX 5) handles saturation
        )

        # PixelShuffle removed — no longer needed
        # self.ps = nn.PixelShuffle(2)

    def forward(self, cover_128, secret_128):
        # FIX 2: use secret_128 directly for shallow encoder (no round-trip)
        # Still compute pixel_unshuffle for the secondary injection branch
        secret_u = F.pixel_unshuffle(secret_128, 2)   # (B,12,64,64) — only for fuse64

        fC = self.shallow_cover(cover_128)             # (B,mid,128,128)
        fS = self.shallow_secret(secret_128)           # (B,mid,128,128) — FIX 2

        if self.use_film:
            fused_shallow = self.film(fC, fS)          # FIX 3: gamma unclamped
        else:
            fused_shallow = fC + self.gate(fS) * fS

        tokens, Ht, Wt = self.patch_embed(fused_shallow)
        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)
        tokens    = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, Ht, Wt)

        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:],
                                      mode="bilinear", align_corners=False)

        fused    = self.fusion(torch.cat([fused_shallow, deep_feat], dim=1))  # (B,mid,128,128)

        # Secondary secret injection at 64×64 — unchanged logic
        fused_64 = F.avg_pool2d(fused, 2)                                     # (B,mid,64,64)
        s64      = F.gelu(self.secret64_to_mid(secret_u))                     # (B,mid,64,64)
        fused_64 = self.fuse64(torch.cat([fused_64, self.secret_inject_gain * s64], dim=1))

        # Upsample back to 128 and add to main fused features for write128
        fused_64_up = F.interpolate(fused_64, size=fused.shape[2:],
                                    mode="bilinear", align_corners=False)
        fused_full = fused + fused_64_up                                       # (B,mid,128,128)

        # FIX 1: residual written at full 128×128 — no PixelShuffle, no avg_pool
        residual_128 = self.write128(fused_full)                               # (B,3,128,128)

        # FIX 4: softplus for smooth, always-positive, gradient-friendly scale
        scale = F.softplus(self.res_scale_raw).view(1, 3, 1, 1)               # (1,3,1,1)
        residual_128 = residual_128 * scale

        out = cover_128 + residual_128

        # FIX 5: soft clamp via tanh replaces hard clamp
        # - Gradients flow through tanh everywhere (no dead zones at ±1)
        # - Network learns to stay in-range naturally → fewer clipping artifacts
        # - Applied unconditionally (training AND inference), so behavior is
        #   consistent and no_clamp_train flag is no longer needed
        out = torch.tanh(out)

        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out