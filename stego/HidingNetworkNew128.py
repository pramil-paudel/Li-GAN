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
#    FiLM
# =========================
class FiLM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.to_beta  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x, cond):
        return x * (1 + torch.tanh(self.to_gamma(cond))) + self.to_beta(cond)


# =========================
#    HidingNet  (patched)
# =========================
class SwinHidingNet6Ch_Secret128(nn.Module):
    """
    Inputs:
      cover_128  : (B,3,128,128) in [-1,1]
      secret_128 : (B,3,128,128) in [-1,1]
    Output:
      container_128 : (B,3,128,128) in [-1,1]

    KEY CHANGE vs original
    ----------------------
    res_scale is now a learned per-channel Parameter (shape [3]) instead of a
    fixed scalar.  Initialised to [R=0.20, G=0.28, B=0.28] so that the green
    and blue channels (which carry more chroma information in RGB) get a larger
    embedding budget than red/luma, giving RevealNet a stronger colour signal
    without increasing the *overall* container distortion vs the original
    res_scale=0.25 setting.

    Everything else (architecture, forward logic) is identical to the original.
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
        res_scale=0.25,          # kept for API compatibility but no longer used as scalar
        no_clamp_train=True,
        secret_inject_gain=0.5,
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.use_film = bool(use_film)
        self.no_clamp_train = bool(no_clamp_train)
        self.secret_inject_gain = float(secret_inject_gain)

        # ── CHANGE: per-channel learned scale ────────────────────────────────
        # Initialise so mean ≈ original res_scale (0.25).
        # R gets less budget (mostly luma), G/B get more (more chroma).
        # The network will fine-tune these during training.
        self.res_scale_rgb = nn.Parameter(
            torch.tensor([0.20, 0.28, 0.28])   # (3,)
        )
        # ─────────────────────────────────────────────────────────────────────

        self.shallow_cover = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels, 3, padding=1),
            nn.GELU()
        )
        self.shallow_secret = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(12, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, mid_channels, 3, padding=1), nn.GELU(),
        )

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

        self.secret64_to_mid = nn.Conv2d(12, mid_channels, 3, padding=1)
        self.fuse64 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)
        self.write64 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, 12, 3, padding=1)
        )
        self.ps = nn.PixelShuffle(2)  # (B,12,64,64) -> (B,3,128,128)

    def forward(self, cover_128, secret_128):
        secret_u     = F.pixel_unshuffle(secret_128, 2)          # (B,12,64,64)
        secret_u_128 = F.interpolate(secret_u, size=cover_128.shape[2:],
                                     mode="bilinear", align_corners=False)

        fC = self.shallow_cover(cover_128)
        fS = self.shallow_secret(secret_u_128)

        if self.use_film:
            fused_shallow = self.film(fC, fS)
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
        fused_64 = F.avg_pool2d(fused, 2)                                     # (B,mid,64,64)

        s64      = F.gelu(self.secret64_to_mid(secret_u))
        fused_64 = self.fuse64(torch.cat([fused_64, self.secret_inject_gain * s64], dim=1))

        residual_u   = torch.tanh(self.write64(fused_64))    # (B,12,64,64)
        residual_128 = self.ps(residual_u)                   # (B,3,128,128)

        # ── CHANGE: per-channel scale instead of scalar ───────────────────────
        # clamp scale to (0, 0.5] so it stays in a sensible range
        scale = self.res_scale_rgb.clamp(1e-3, 0.5).view(1, 3, 1, 1)
        residual_128 = residual_128 * scale
        # ─────────────────────────────────────────────────────────────────────

        out = cover_128 + residual_128

        if (not self.training) or (not self.no_clamp_train):
            out = out.clamp(-1.0, 1.0)

        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out