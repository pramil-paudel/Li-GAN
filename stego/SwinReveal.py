import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

# --------------------- helpers ---------------------
def window_partition(x, window_size: int):
    B, H, W, C = x.shape
    assert H % window_size == 0 and W % window_size == 0, \
        f"H,W must be divisible by window_size. Got {(H,W)} with ws={window_size}"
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
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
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
    def __init__(self, dim, input_resolution: Tuple[int, int], num_heads, window_size=8, shift_size=0, mlp_ratio=4.0, drop=0.0):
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
        x = torch.roll(shifted_back, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted_back

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x

# --------------------- RSTB (stack of SwinBlocks) ---------------------
class RSTB(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int, int], depth=6, num_heads=6, window_size=8, mlp_ratio=4.0, drop=0.0):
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

# --------------------- RevealNet (Swin) ---------------------
class RevealNet(nn.Module):
    """
    Stronger RevealNet (Swin @ 64x64)
    - Input : (B,3,128,128) container
    - Output: (B,3, 64, 64) recovered secret in [-1,1]
    Design: PixelUnshuffle -> [RGB↓2, HPF↓2] -> Fuse(24 -> 64 -> 24 + SE)
            -> PatchEmbed(24 -> 128) -> RSTB(dim=128, heads=8)
            -> Deeper conv head -> color-preserving baseline + residual-only tanh
    """
    def __init__(self,
                 out_ch=3,
                 embed_dim=128,     # ↑ from 96
                 depth=6,
                 num_heads=8,       # ↑ from 6 (keeps head_dim=16)
                 window_size=8,
                 mlp_ratio=4.0,
                 res_dec_scale=0.15 # residual range (0.10–0.20)
                 ):
        super().__init__()
        self.res_dec_scale = float(res_dec_scale)
        self.unshuffle = nn.PixelUnshuffle(2)  # 128x128x3 -> 64x64x12

        # ----- fixed high-pass kernels (3 per channel) -----
        self.register_buffer(
            "hpf_k",
            torch.tensor(
                [[[1, 0, -1],[2, 0, -2],[1, 0, -1]],
                 [[1, 2, 1],[0, 0, 0],[-1, -2, -1]],
                 [[0, 1, 0],[1,-4, 1],[0, 1, 0]]],
                dtype=torch.float32
            ).view(3,1,3,3)
        )

        # ----- richer pre-token fusion (24 -> 64 -> 24) + SE -----
        in_ch = 12 + 3 + 9  # unshuffle + rgb64 + hpf = 24
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 24, 3, padding=1),
        )
        # Squeeze-Excitation to reweight 24 channels adaptively
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(24, 24//4, 1), nn.GELU(),
            nn.Conv2d(24//4, 24, 1), nn.Sigmoid()
        )

        # Lightweight global context FiLM (helps demix weak cues)
        self.gc_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(24, 24, 1))
        self.gc_beta  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(24, 24, 1))

        # ----- tokenization -----
        self.patch_embed   = PatchEmbed(in_ch=24, embed_dim=embed_dim)
        self.patch_unembed = PatchUnembed()

        # ----- Swin RSTB at 64x64 -----
        self.rstb = RSTB(dim=embed_dim, input_resolution=(64,64), depth=depth,
                         num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio)

        # ----- deeper recon head (3 convs) -----
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(embed_dim, out_ch, 3, padding=1)
        )

        # ----- color-preserving bypass (identity 1x1) -----
        self.bypass = nn.Conv2d(3, out_ch, 1, bias=False)
        nn.init.dirac_(self.bypass.weight)  # identity init (preserves RGB)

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
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def fixed_hpf(self, x):  # x: (B,3,128,128) -> (B,9,64,64)
        outs = []
        for c in range(x.size(1)):
            outs.append(F.conv2d(x[:, c:c+1], self.hpf_k, padding=1))
        hpf = torch.cat(outs, dim=1)   # (B, 9, 128, 128)
        hpf = F.avg_pool2d(hpf, 2)     # (B, 9, 64, 64)
        return hpf

    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (128, 128), f"Expected 128x128, got {(H,W)}"
        assert C == 3, f"Expected 3 channels, got {C}"

        x_unsh  = self.unshuffle(x)            # (B,12,64,64)
        x_rgb64 = F.avg_pool2d(x, 2)           # (B,3,64,64)
        x_hpf   = self.fixed_hpf(x)            # (B,9,64,64)

        feat_in = torch.cat([x_unsh, x_rgb64, x_hpf], dim=1)  # (B,24,64,64)
        feat_in = self.fuse_conv(feat_in)                     # (B,24,64,64)

        # SE reweight
        w = self.se(feat_in)
        feat_in = feat_in * (1 + 0.5*w)  # mild boost

        # Global context FiLM
        gamma = torch.tanh(self.gc_gamma(feat_in)) * 0.5  # cap gain
        beta  = self.gc_beta(feat_in) * 0.1               # small bias
        feat_in = feat_in * (1 + gamma) + beta

        tokens, hw = self.patch_embed(feat_in)            # (B,4096,embed_dim)
        tokens = self.rstb(tokens)                        # (B,4096,embed_dim)
        feat = self.patch_unembed(tokens, hw)             # (B,embed_dim,64,64)

        delta = self.head(feat)                           # (B,3,64,64)

        # Color-preserving baseline + residual-only tanh
        baseline = self.bypass(x_rgb64)                   # identity-init RGB
        pred = (baseline + self.res_dec_scale * torch.tanh(delta)).clamp(-1, 1)
        return pred