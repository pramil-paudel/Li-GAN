from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# =====================================================
#                    Shared helpers
# =====================================================
def window_partition(x, win: int):
    """
    x: (B, H, W, C)
    return: (B*nw, win, win, C)
    """
    B, H, W, C = x.shape
    assert H % win == 0 and W % win == 0, f"H,W must be divisible by win. Got {H},{W} with win={win}"
    x = x.view(B, H // win, win, W // win, win, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)
    return x


def window_reverse(windows, win: int, H: int, W: int):
    """
    windows: (B*nw, win, win, C)
    returns: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# =====================================================
#                Patch Embedding / Unembedding
# =====================================================
class PatchEmbedding(nn.Module):
    """
    Conv patch embedding:
      in:  (B, Cin, H, W)
      out: tokens (B, N, Cemb), Ht, Wt
    """
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4):
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x):
        x = self.proj(x)  # (B, Cemb, H/ps, W/ps)
        B, C, H, W = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c")
        return tokens, H, W


class PatchUnembedding(nn.Module):
    """
    tokens (B, N, C) -> (B, C, H, W)
    """
    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
            assert side * side == N, f"Cannot reshape {N} tokens into a square"
            H = W = side
        return rearrange(x, "b (h w) c -> b c h w", h=H, w=W)


# =====================================================
#                  MLP / StochasticDepth
# =====================================================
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
        if (not self.training) or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


# =====================================================
#                 Window Attention (relative bias)
# =====================================================
class WindowAttention(nn.Module):
    """
    Multi-head attention with relative position bias within each win x win window.
    """
    def __init__(self, dim, win=8, num_heads=6, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.dim = dim
        self.win = int(win)
        self.num_heads = int(num_heads)
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.win - 1) * (2 * self.win - 1), self.num_heads)
        )

        # relative position index for each token in a window
        coords = torch.stack(torch.meshgrid(
            torch.arange(self.win), torch.arange(self.win), indexing="ij"
        ))  # (2, win, win)
        coords_flat = coords.flatten(1)  # (2, win*win)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()  # (N, N, 2)
        rel[:, :, 0] += self.win - 1
        rel[:, :, 1] += self.win - 1
        rel[:, :, 0] *= 2 * self.win - 1
        relative_position_index = rel.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", relative_position_index)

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
        out = out.transpose(1, 2).reshape(Bn, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


# =====================================================
#                   SwinBlock / RSTB
# =====================================================
class SwinBlock(nn.Module):
    """
    prenorm -> (W-MSA or SW-MSA) + res, then prenorm -> MLP + res
    """
    def __init__(self, dim, win=8, shift=False, num_heads=6,
                 mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.win = int(win)
        self.shift = bool(shift)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, win=self.win, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path2 = StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, H, W):
        B, N, C = x.shape
        assert N == H * W, f"N mismatch: {N} vs {H}*{W}"

        # attention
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

        # mlp
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class RSTB(nn.Module):
    """
    Group of SwinBlocks with local conv refinement in image space + outer residual.
    """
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

        x_img = self.patch_unembed(x, H, W)  # (B, C, H, W)
        x_img = self.conv(x_img)
        x = rearrange(x_img, "b c h w -> b (h w) c")
        return x + res, H, W


# =====================================================
#                      FiLM
# =====================================================
class FiLM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
        self.to_beta  = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x, cond):
        gamma = torch.tanh(self.to_gamma(cond))
        beta  = self.to_beta(cond)
        return x * (1 + gamma) + beta


# =====================================================
#          HidingNet: Secret128 with Subpixel Payload
# =====================================================
class SwinHidingNet6Ch_Secret128(nn.Module):
    """
    Inputs:
      cover_128  : (B,3,128,128) in [-1,1]
      secret_128 : (B,3,128,128) in [-1,1]

    Output:
      container_128 : (B,3,128,128) in [-1,1]

    Embedding path:
      secret_128 -> PixelUnshuffle(2) => secret_u (B,12,64,64)
      fused_64 + injected secret_u -> residual_u (B,12,64,64)
      PixelShuffle(2) -> residual_128 (B,3,128,128)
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
        res_scale=0.25,
        no_clamp_train=True,
        secret_inject_gain=0.5,   # how strongly secret_u influences write branch
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.use_film = bool(use_film)
        self.res_scale = float(res_scale)
        self.no_clamp_train = bool(no_clamp_train)
        self.secret_inject_gain = float(secret_inject_gain)

        # cover encoder (128)
        self.shallow_cover = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels, 3, padding=1),
            nn.GELU()
        )

        # secret conditioning encoder (12ch upsampled to 128)
        self.shallow_secret = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(12, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, mid_channels, 3, padding=1), nn.GELU(),
        )

        self.film = FiLM(mid_channels) if self.use_film else None
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_channels, mid_channels, 1), nn.Sigmoid()
        ) if not self.use_film else None

        # tokenize fused_shallow -> tokens
        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=self.patch_size)

        # transformer groups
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

        # --- write branch at 64x64 lattice ---
        self.secret64_to_mid = nn.Conv2d(12, mid_channels, 3, padding=1)
        self.fuse64 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        self.write64 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, 12, 3, padding=1)
        )

        self.ps = nn.PixelShuffle(2)  # (B,12,64,64)->(B,3,128,128)

    def forward(self, cover_128, secret_128):
        # payload lattice (lossless reparameterization)
        secret_u = F.pixel_unshuffle(secret_128, 2)  # (B,12,64,64)

        # conditioning path (upsample secret_u to 128)
        secret_u_128 = F.interpolate(secret_u, size=cover_128.shape[2:], mode="bilinear", align_corners=False)

        # shallow features
        fC = self.shallow_cover(cover_128)
        fS = self.shallow_secret(secret_u_128)

        # fuse shallow
        if self.use_film:
            fused_shallow = self.film(fC, fS)
        else:
            fused_shallow = fC + self.gate(fS) * fS

        # tokens
        tokens, Ht, Wt = self.patch_embed(fused_shallow)

        # Swin groups
        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)

        tokens = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, Ht, Wt)

        # safety resize
        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:], mode="bilinear", align_corners=False)

        # fuse deep + shallow
        fused = self.fusion(torch.cat([fused_shallow, deep_feat], dim=1))  # (B,mid,128,128)

        # down to 64 lattice for writing
        fused_64 = F.avg_pool2d(fused, 2)  # (B,mid,64,64)

        # explicit secret injection at the same lattice used for writing
        s64 = F.gelu(self.secret64_to_mid(secret_u))  # (B,mid,64,64)
        fused_64 = self.fuse64(torch.cat([fused_64, self.secret_inject_gain * s64], dim=1))

        # residual on lattice, then shuffle to 128
        residual_u = torch.tanh(self.write64(fused_64))      # (B,12,64,64)
        residual_128 = self.ps(residual_u) * self.res_scale  # (B,3,128,128)

        out = cover_128 + residual_128

        # clamp only in eval (or if user disables no_clamp_train)
        if (not self.training) or (not self.no_clamp_train):
            out = out.clamp(-1.0, 1.0)

        # crop away pad (if any)
        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out


# =====================================================
#               RevealNet128 (NO bypass)
# =====================================================
class PatchEmbedFullRes(nn.Module):
    """
    Full-res tokenization (no patch downsample):
      in : (B, Cin, 128, 128)
      out: tokens (B, 16384, Cemb), hw=(128,128)
    """
    def __init__(self, in_ch: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, 3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)  # (B, Cemb, H, W)
        B, C, H, W = x.shape
        tokens = x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        tokens = self.norm(tokens)
        return tokens, (H, W)


class PatchUnembedFullRes(nn.Module):
    def forward(self, tokens, hw: Tuple[int, int]):
        B, L, C = tokens.shape
        H, W = hw
        assert L == H * W, "token count mismatch"
        x = tokens.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x


# =====================================================
#        Physics-Aligned RevealNet128
#        RGB + LPF + Mid-band, no fixed HPF
# =====================================================

class FixedGaussianBlur(nn.Module):
    def __init__(self, channels=3, kernel_size=5, sigma=1.2):
        super().__init__()
        self.channels = channels
        ax = torch.arange(kernel_size) - kernel_size // 2
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.repeat(channels, 1, 1, 1)
        self.register_buffer("kernel", kernel)
        self.pad = kernel_size // 2

    def forward(self, x):
        return F.conv2d(x, self.kernel.to(x.dtype), padding=self.pad, groups=self.channels)


# =====================================================
#        HNet-Aligned RevealNet128
#        128 -> 64 subpixel lattice -> 32 Swin tokens
#        -> 64 recovery lattice -> 128 secret
# =====================================================

class RevealNet128(nn.Module):
    """
    Input : (B,3,128,128) container
    Output: (B,3,128,128) recovered secret in [-1,1]

    Design aligned with HNet:
      - PixelUnshuffle(2): container -> 12 x 64 x 64 lattice
      - learned residual / subpixel feature extraction
      - PatchEmbedding(patch_size=2): 64 -> 32 Swin token grid
      - RSTB modeling in same 32x32 token scale as HNet
      - recover 12 x 64 x 64 secret lattice
      - PixelShuffle(2): 12 x 64 x 64 -> 3 x 128 x 128
    """

    def __init__(
        self,
        out_ch=3,
        embed_dim=96,
        depth=6,
        num_heads=6,
        window_size=8,
        mlp_ratio=4.0,
        patch_size=2,
        mid_channels=96,
    ):
        super().__init__()

        self.pixel_unshuffle = nn.PixelUnshuffle(2)  # 3x128x128 -> 12x64x64
        self.pixel_shuffle = nn.PixelShuffle(2)      # 12x64x64 -> 3x128x128

        # 12-channel subpixel lattice feature extractor
        self.lattice_encoder = nn.Sequential(
            nn.Conv2d(12, mid_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GELU()
        )

        # 64x64 -> 32x32 tokens
        self.patch_embed = PatchEmbedding(
            in_channels=mid_channels,
            embed_dim=embed_dim,
            patch_size=patch_size
        )

        self.rstb = RSTB(
            embed_dim=embed_dim,
            num_layers=depth,
            win=window_size,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop=0.0,
            attn_drop=0.0,
            drop_path=0.0
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.patch_unembed = PatchUnembedding()

        # 32x32 feature -> 64x64 feature
        self.up_to_lattice = nn.Sequential(
            nn.Conv2d(embed_dim, mid_channels * 4, 3, padding=1),
            nn.PixelShuffle(2),   # 32x32 -> 64x64
            nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GELU()
        )

        # recover 12-channel secret lattice
        self.write_lattice = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_channels, 12, 3, padding=1)
        )

        self.apply(self._init_weights)

        # start gently
        last = self.write_lattice[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (128, 128) and C == 3, \
            f"Expected (B,3,128,128), got {(B,C,H,W)}"

        # 128 -> 64 subpixel lattice
        x_u = self.pixel_unshuffle(x)          # B,12,64,64

        # lattice feature extraction
        feat64 = self.lattice_encoder(x_u)     # B,mid,64,64

        # 64 -> 32 Swin tokens
        tokens, Ht, Wt = self.patch_embed(feat64)   # B,1024,C

        # Swin-RSTB
        tokens, Ht, Wt = self.rstb(tokens, Ht, Wt)
        tokens = self.norm(tokens)

        # tokens -> 32 feature map
        feat32 = self.patch_unembed(tokens, Ht, Wt)

        # 32 -> 64 recovery lattice
        feat64_rec = self.up_to_lattice(feat32)

        # recover 12-channel secret lattice
        secret_u = torch.tanh(self.write_lattice(feat64_rec))  # B,12,64,64

        # 64 lattice -> 128 image
        pred = self.pixel_shuffle(secret_u)                    # B,3,128,128
        pred = pred.clamp(-1.0, 1.0)

        return pred