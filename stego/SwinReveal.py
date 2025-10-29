import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# --------------------- helpers ---------------------
def window_partition(x, window_size: int):
    B, H, W, C = x.shape
    assert H % window_size == 0 and W % window_size == 0, \
        f"H,W must be divisible by window_size. Got {(H, W)} with ws={window_size}"
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return x


def window_reverse(windows, window_size: int, H: int, W: int):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# --------------------- MLP ---------------------
class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x);
        x = self.act(x);
        x = self.drop(x)
        x = self.fc2(x);
        x = self.drop(x)
        return x


# --------------------- Window Attention ---------------------
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size: int, num_heads: int, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # relative position bias
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # 2, ws, ws
        coords_flatten = torch.flatten(coords, 1)  # 2, ws*ws
        rel_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, N, N
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()  # N, N, 2
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = rel_coords.sum(-1).long()  # ensure long
        self.register_buffer("relative_position_index", relative_position_index)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        """
        x: (num_windows*B, N=ws*ws, C)
        mask: (num_windows, N, N) or None
        """
        B_, N, C = x.shape

        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B_, heads, N, head_dim)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)  # (B_, heads, N, N)

        # relative position bias
        bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size * self.window_size,
               self.window_size * self.window_size, -1)  # (N, N, heads)
        bias = bias.permute(2, 0, 1).unsqueeze(0)  # (1, heads, N, N)
        attn = attn + bias.to(attn.dtype)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v)  # (B_, heads, N, head_dim)
        x = x.transpose(1, 2).reshape(B_, N, C)  # (B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# --------------------- Swin Block (with shift) ---------------------
class SwinBlock(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int, int], num_heads, window_size=8, shift_size=0, mlp_ratio=4.0,
                 drop=0.0):
        super().__init__()
        H, W = input_resolution
        assert 0 <= shift_size < window_size
        assert H % window_size == 0 and W % window_size == 0, "input_resolution must be divisible by window_size"
        self.dim = dim
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size
        self.num_heads = num_heads

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)

        # attention mask for SW-MSA
        if shift_size > 0:
            img_mask = torch.zeros((1, H, W, 1))
            h_slices = (slice(0, -window_size),
                        slice(-window_size, -shift_size),
                        slice(-shift_size, None))
            w_slices = (slice(0, -window_size),
                        slice(-window_size, -shift_size),
                        slice(-shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, window_size)  # nW, ws, ws, 1
            mask_windows = mask_windows.view(-1, window_size * window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, 0.0)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        """
        x: (B, H*W, C)
        """
        B, L, C = x.shape
        H, W = self.input_resolution
        assert L == H * W, "input feature has wrong size"
        shortcut = x

        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)) if self.shift_size > 0 else x

        # window partition
        x_windows = window_partition(shifted, self.window_size)  # (nW*B, ws, ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=self.attn_mask)  # (nW*B, N, C)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_back = window_reverse(attn_windows, self.window_size, H, W)

        # reverse cyclic shift
        x = torch.roll(shifted_back, shifts=(self.shift_size, self.shift_size),
                       dims=(1, 2)) if self.shift_size > 0 else shifted_back

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


# --------------------- RSTB (stack of SwinBlocks) ---------------------
class RSTB(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int, int], depth=6, num_heads=6, window_size=8, mlp_ratio=4.0,
                 drop=0.0):
        super().__init__()
        blocks = []
        for i in range(depth):
            shift = 0 if (i % 2 == 0) else window_size // 2
            blocks.append(SwinBlock(dim, input_resolution, num_heads, window_size, shift, mlp_ratio, drop))
        self.blocks = nn.ModuleList(blocks)
        self.conv_fuse = nn.Conv2d(dim, dim, 3, padding=1)  # local conv fusion

    def forward(self, x):
        """
        x: (B, H*W, C)
        """
        B, L, C = x.shape
        H = W = int(L ** 0.5)
        residual = x
        for blk in self.blocks:
            x = blk(x)
        # local conv fusion in image space
        feat = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        feat = self.conv_fuse(feat).permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        return residual + feat


# --------------------- Patch embed/unembed ---------------------
class PatchEmbed(nn.Module):
    def __init__(self, in_ch=24, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, 3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):  # x: (B, in_ch, H, W)
        x = self.proj(x)  # (B, C, H, W)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        x = self.norm(x)
        return x, (H, W)


class PatchUnembed(nn.Module):
    def forward(self, x, hw: Tuple[int, int]):  # x: (B, H*W, C)
        B, L, C = x.shape
        H, W = hw
        assert L == H * W, "token count mismatch"
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x  # (B, C, H, W)


class PatchEmbedding(nn.Module):
    """
    Conv-based patch embed:
      in:  (B, C_in, H, W)
      out: tokens (B, N=H/ps*W/ps, C_embed), H_tokens, W_tokens
    Args:
      in_channels: input channels
      embed_dim  : token/channel width
      patch_size : conv kernel & stride
      use_pos    : add learned 2D positional embeddings (default False)
    """

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4, use_pos: bool = False):
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=self.patch_size,
                              stride=self.patch_size,
                              padding=0)
        self.norm = nn.LayerNorm(embed_dim)
        self.use_pos = use_pos
        # Positional embedding is created lazily once we know H_tokens,W_tokens
        self.pos_embed = None  # (1, Ht*Wt, embed_dim)

    def _build_pos(self, Ht, Wt, C, device, dtype):
        pe = nn.Parameter(torch.zeros(1, Ht * Wt, C, device=device, dtype=dtype))
        nn.init.trunc_normal_(pe, std=0.02)
        self.pos_embed = pe

    def forward(self, x):
        # x: (B, C, H, W), H/W must be divisible by patch_size
        B, C, H, W = x.shape
        ps = self.patch_size
        assert H % ps == 0 and W % ps == 0, f"H,W must be divisible by patch_size={ps}, got {(H, W)}"
        x = self.proj(x)  # (B, C_embed, H/ps, W/ps)
        B, Ce, Ht, Wt = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c")  # (B, N, C_embed)
        tokens = self.norm(tokens)

        if self.use_pos:
            if (self.pos_embed is None) or (self.pos_embed.shape[1] != Ht * Wt) or (self.pos_embed.shape[2] != Ce):
                self._build_pos(Ht, Wt, Ce, tokens.device, tokens.dtype)
            tokens = tokens + self.pos_embed

        return tokens, Ht, Wt


class PatchUnembedding(nn.Module):
    """
    Inverse of PatchEmbedding tokenization:
      in:  (B, N=H*W, C)
      out: (B, C, H, W)
    """

    def forward(self, tokens, H=None, W=None):
        B, N, C = tokens.shape
        if H is None or W is None:
            side = int(math.isqrt(N))
            assert side * side == N, f"Cannot infer square grid from N={N}; provide H and W."
            H = W = side
        assert N == H * W, f"N={N} must equal H*W={H * W}"
        x = rearrange(tokens, "b (h w) c -> b c h w", h=H, w=W)
        return x


# --------------------- RevealNet (Swin) ---------------------
class RevealNet(nn.Module):
    """
    Residual-targeted RevealNet for Hnet with skip(cover)+small residual.
    Input : (B,3,128,128) container
    Output: (B,3, 64, 64) recovered secret in [-1,1]
    Cues @64x64: PixelUnshuffle(12) + RGB↓2(3) + Band-pass(LoG, 3) + Sobel(dx,dy per ch = 6)
                  => 12 + 3 + 3 + 6 = 24 channels (same tokenization shape as before)
    """

    def __init__(self,
                 out_ch=3,
                 embed_dim=128,  # ↑ capacity where it matters
                 depth=6,
                 num_heads=8,  # head_dim=16
                 window_size=8,
                 mlp_ratio=4.0,
                 res_dec_scale=0.22  # stronger residual; tune 0.18–0.28
                 ):
        super().__init__()
        self.res_dec_scale = float(res_dec_scale)
        self.unshuffle = nn.PixelUnshuffle(2)  # 128x128x3 -> 64x64x12

        # ----- fixed filters -----
        # Sobel kernels (H,V) applied per channel, then avg-pool ↓2
        sobel_h = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32)
        sobel_v = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1, -2, -1]], dtype=torch.float32)
        # LoG (Laplacian-of-Gaussian-ish) band-pass (simple 3x3 Laplacian here)
        lap = torch.tensor([[0, 1, 0],
                            [1, -4, 1],
                            [0, 1, 0]], dtype=torch.float32)

        # register as depthwise groups for RGB
        self.register_buffer("sobel_h", sobel_h.view(1, 1, 3, 3).repeat(3, 1, 1, 1))  # groups=3
        self.register_buffer("sobel_v", sobel_v.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("lap", lap.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

        # ----- lightweight pre-fuse (keep it simple/strong) -----
        # 12 (unshuffle) + 3 (rgb64) + 3 (LoG) + 6 (Sobel dx/dy) = 24
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(24, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 24, 3, padding=1),
        )

        # keep only ONE pair, e.g. PatchEmbedding / PatchUnembedding
        self.patch_embed = PatchEmbedding(in_channels=24, embed_dim=embed_dim, patch_size=1, use_pos=False)
        self.patch_unembed = PatchUnembedding()

        # Build *independent* RSTB groups at 64×64
        self.groups = nn.ModuleList([
            RSTB(
                dim=embed_dim,
                input_resolution=(64, 64),
                depth=2,  # internal Swin blocks per group
                num_heads=num_heads,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                drop=0.0
            )
            for _ in range(depth)  # outer depth
        ])
        # deeper head
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(embed_dim, out_ch, 3, padding=1)
        )

        # color-preserving baseline (identity 1x1)
        self.bypass = nn.Conv2d(3, out_ch, 1, bias=False)
        nn.init.dirac_(self.bypass.weight)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight);
            nn.init.zeros_(m.bias)

    # ----- feature builders -----
    def sobel_64(self, x):  # (B,3,128,128) -> (B,6,64,64) [dx,dy per ch]
        dx = F.conv2d(x, self.sobel_h, padding=1, groups=3)
        dy = F.conv2d(x, self.sobel_v, padding=1, groups=3)
        dx = F.avg_pool2d(dx, 2)
        dy = F.avg_pool2d(dy, 2)
        return torch.cat([dx, dy], dim=1)

    def log_64(self, x):  # (B,3,128,128) -> (B,3,64,64)
        bp = F.conv2d(x, self.lap, padding=1, groups=3)
        bp = F.avg_pool2d(bp, 2)
        return bp

    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (128, 128) and C == 3, "RevealNet expects (B,3,128,128)"

        x_unsh = self.unshuffle(x)  # (B,12,64,64)
        x_rgb64 = F.avg_pool2d(x, 2)  # (B,3,64,64)
        x_log = self.log_64(x)  # (B,3,64,64) band-pass (LoG)
        x_sob = self.sobel_64(x)  # (B,6,64,64) edges

        feat_in = torch.cat([x_unsh, x_rgb64, x_log, x_sob], dim=1)  # (B,24,64,64)
        feat_in = self.fuse_conv(feat_in)  # (B,24,64,64)

        tokens, Ht, Wt = self.patch_embed(feat_in)  # (B,4096,embed_dim)
        for grp in self.groups:
            tokens = grp(tokens)
        feat = self.patch_unembed(tokens, Ht, Wt)  # (B,embed_dim,64,64)

        delta = self.head(feat)  # (B,3,64,64)
        baseline = self.bypass(x_rgb64)  # preserve chroma

        # residual-only tanh to chase H's small residual subspace
        pred = (baseline + self.res_dec_scale * torch.tanh(delta)).clamp(-1, 1)
        return pred
