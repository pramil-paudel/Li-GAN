import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Tuple


# =========================
#    Core Token Helpers
# =========================
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        """
        x: (B, C, H, W)  H,W divisible by patch_size
        returns: tokens (B, N, C_embed), H_tokens, W_tokens
        """
        x = self.proj(x)  # (B, C_embed, H/ps, W/ps)
        B, C, H, W = x.shape
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        return tokens, H, W


class PatchUnembedding(nn.Module):
    def forward(self, x, H=None, W=None):
        """
        x: (B, N, C), H*W=N
        returns: (B, C, H, W)
        """
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
            assert side * side == N, f"Cannot reshape {N} tokens into a square"
            H = W = side
        return rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)


def window_partition(x, win):
    """
    x: (B, H, W, C)
    return: (B*nw, win, win, C)
    """
    B, H, W, C = x.shape
    assert H % win == 0 and W % win == 0, f"H,W must be divisible by win. Got {H},{W} with win={win}"
    x = x.view(B, H // win, win, W // win, win, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)
    return x


def window_reverse(windows, win, H, W):
    """
    windows: (B*nw, win, win, C)
    returns: (B, H, W, C)
    """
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
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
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
    """
    Multi-head attention with relative position bias inside each window.
    """
    def __init__(self, dim, win=8, num_heads=6, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.dim = dim
        self.win = win
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * win - 1) * (2 * win - 1), num_heads)
        )

        # Relative position index for each token inside a window
        coords = torch.stack(torch.meshgrid(
            torch.arange(win), torch.arange(win), indexing='ij'
        ))  # (2, win, win)
        coords_flat = coords.flatten(1)  # (2, win*win)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()  # (N, N, 2)
        rel[:, :, 0] += win - 1
        rel[:, :, 1] += win - 1
        rel[:, :, 0] *= 2 * win - 1
        relative_position_index = rel.sum(-1)  # (N, N)
        self.register_buffer('relative_position_index', relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x):
        """
        x: (B*nw, win*win, C)
        """
        Bn, N, C = x.shape
        qkv = self.qkv(x).reshape(Bn, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, Bn, heads, N, dim_h)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (Bn, heads, N, N)

        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(N, N, -1).permute(2, 0, 1).unsqueeze(0)  # (1, heads, N, N)
        attn = attn + bias

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v  # (Bn, heads, N, dim_h)
        out = out.transpose(1, 2).reshape(Bn, N, C)  # (Bn, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


# =========================
#    Swin Block & RSTB
# =========================
class SwinBlock(nn.Module):
    """
    One Swin block: (prenorm -> W-MSA or SW-MSA) + residual, then (prenorm -> MLP) + residual.
    """
    def __init__(self, dim, win=8, shift=False, num_heads=6, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.dim = dim
        self.win = win
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, win=win, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path2 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, H, W):
        """
        x: (B, N, C) with N=H*W
        returns same shape
        """
        B, N, C = x.shape
        assert N == H * W

        # --- attention branch ---
        x_norm = self.norm1(x)
        x_2d = rearrange(x_norm, "b (h w) c -> b h w c", h=H, w=W)

        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(-self.win // 2, -self.win // 2), dims=(1, 2))

        x_win = window_partition(x_2d, self.win)  # (B*nw, win, win, C)
        x_win = x_win.view(x_win.size(0), self.win * self.win, C)

        attn_out = self.attn(x_win)

        attn_out = attn_out.view(-1, self.win, self.win, C)
        x_2d = window_reverse(attn_out, self.win, H, W)

        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(self.win // 2, self.win // 2), dims=(1, 2))

        x_attn = rearrange(x_2d, "b h w c -> b (h w) c")
        x = x + self.drop_path1(x_attn)

        # --- mlp branch ---
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class RSTB(nn.Module):
    """
    Residual Swin Transformer Block group:
      - Alternates W-MSA and SW-MSA across internal blocks
      - Ends with a 3x3 conv in image space
    """
    def __init__(self, embed_dim, num_layers=2, win=8, num_heads=6, mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        blocks = []
        for i in range(num_layers):
            blocks.append(
                SwinBlock(
                    dim=embed_dim,
                    win=win,
                    shift=(i % 2 == 1),
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.patch_unembed = PatchUnembedding()
        self.conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)

    def forward(self, tokens, H, W):
        res = tokens
        x = tokens
        for blk in self.blocks:
            x = blk(x, H, W)

        # Go to image, refine locally, return to tokens
        x_img = self.patch_unembed(x, H, W)          # (B, C, H, W)
        x_img = self.conv(x_img)
        x = rearrange(x_img, "b c h w -> b (h w) c")
        return x + res, H, W


# =========================
#        FiLM (opt)
# =========================
class FiLM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.to_beta  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
    def forward(self, x, cond):
        gamma = torch.tanh(self.to_gamma(cond))
        beta  = self.to_beta(cond)
        return x * (1 + gamma) + beta


# =========================
#   SwinHidingNet6Ch (with sub-pixel residual head)
# =========================
class SwinHidingNet6Ch(nn.Module):
    """
    Inputs:
      cover  : [B, 3, 128, 128]
      secret : [B, 3,  64,  64]
    Output:
      container : [B, 3, 128, 128]
    Notes:
      - Uses real Swin attention (W-MSA/SW-MSA + relative bias)
      - Tokenization: patch_size=4 => token grid 32x32; win=8 divides token grid cleanly
      - **Sub-pixel residual head**: information is written on the 64×64 lattice
        and placed into 128×128 via PixelShuffle(2), aligning with RevealNet's PixelUnshuffle(2).
    """
    def __init__(
        self,
        mid_channels=96,
        out_channels=3,
        patch_size=4,
        num_groups=5,          # outer depth (RSTB groups)
        inner_layers=2,        # Swin blocks per group
        win=8,
        num_heads=6,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.05,
        use_film=True,
        pad=0,
        res_scale=0.25,        # start 0.25–0.35; schedule toward 0.18–0.22
    ):
        super().__init__()
        self.pad = pad
        self.patch_size = patch_size
        self.use_film = use_film
        self.res_scale = float(res_scale)

        # shallow encoders
        self.shallow_cover  = nn.Sequential(
            nn.ReflectionPad2d(pad) if pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels, 3, padding=1),
            nn.GELU()
        )
        self.shallow_secret = nn.Sequential(
            nn.ReflectionPad2d(pad) if pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, mid_channels, 3, padding=1), nn.GELU(),
        )

        self.film = FiLM(mid_channels) if use_film else None
        # If not using FiLM, keep a simple gate so secret can't be ignored
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_channels, mid_channels, 1), nn.Sigmoid()
        ) if not use_film else None

        # tokenize fused features
        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=patch_size)

        # RSTB stack
        self.transformer = nn.ModuleList([
            RSTB(
                embed_dim=mid_channels,
                num_layers=inner_layers,
                win=win,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path
            )
            for _ in range(num_groups)
        ])

        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()

        # fusion (deep + shallow)
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        # --- Sub-pixel residual head (writes on 64×64, then PixelShuffle → 128×128) ---
        self.res_head64 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, 12, 3, padding=1)  # 3 colors × 4 subpixels
        )
        self.ps = nn.PixelShuffle(2)  # (B,12,64,64) -> (B,3,128,128)

    def forward(self, cover_128, secret_64):
        # upsample secret to 128 for shallow fusion ONLY (not for writing bandwidth)
        secret_128 = F.interpolate(secret_64, size=(cover_128.shape[2], cover_128.shape[3]),
                                   mode='bilinear', align_corners=False)

        # shallow features
        fC = self.shallow_cover(cover_128)     # (B, mid, H+2p, W+2p) if pad>0 else (B, mid, H, W)
        fS = self.shallow_secret(secret_128)   # same spatial size as fC

        # fuse shallow
        if self.use_film:
            fused_shallow = self.film(fC, fS)
        else:
            g = self.gate(fS)
            fused_shallow = fC + g * fS

        # tokens
        tokens, Ht, Wt = self.patch_embed(fused_shallow)  # (B, N, mid)

        # Swin groups
        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)

        tokens = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, Ht, Wt)  # (B, mid, H+2p, W+2p)

        # resize safety (should match already)
        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:], mode='bilinear', align_corners=False)

        # fuse deep + shallow
        fused = torch.cat([fused_shallow, deep_feat], dim=1)  # (B, 2*mid, H, W)
        fused = self.fusion(fused)                            # (B, mid, H, W)

        # # --- Sub-pixel residual placement ---
        # fused_64 = F.avg_pool2d(fused, 2)                       # (B, mid, 64, 64)
        # residual_64x4 = torch.tanh(self.res_head64(fused_64))   # (B, 12, 64, 64)
        # residual_128 = self.ps(residual_64x4) * self.res_scale  # (B, 3, 128, 128)

        # --- Sub-pixel residual placement ---
        fused_64 = F.avg_pool2d(fused, 2)  # (B, mid, 64, 64)
        residual_64x4 = self.res_head64(fused_64)  # (B, 12, 64, 64)
        residual_64x4 = torch.tanh(residual_64x4)  # bound residual only
        residual_128 = self.ps(residual_64x4) * self.res_scale  # (B, 3, 128, 128)

        # Keep container in [-1,1] without saturating the cover pathway
        out = (cover_128 + residual_128).clamp(-1.0, 1.0)
        # out = (cover_128 + residual_128).clamp(0.0, 1.0)

        # crop away pad (if any)
        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out