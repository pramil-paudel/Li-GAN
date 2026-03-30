from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# =====================================================
#                    Shared helpers
# =====================================================
def window_partition(x, win: int):
    B, H, W, C = x.shape
    assert H % win == 0 and W % win == 0
    x = x.view(B, H // win, win, W // win, win, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)
    return x


def window_reverse(windows, win: int, H: int, W: int):
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# =====================================================
#                Patch Embedding / Unembedding
# =====================================================
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 4):
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        tokens = rearrange(x, "b c h w -> b (h w) c")
        return tokens, H, W


class PatchUnembedding(nn.Module):
    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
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
    def __init__(self, dim, win=8, num_heads=6, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.win = int(win)
        self.num_heads = int(num_heads)
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.win - 1) * (2 * self.win - 1), self.num_heads)
        )

        coords = torch.stack(torch.meshgrid(
            torch.arange(self.win), torch.arange(self.win), indexing="ij"
        ))
        coords_flat = coords.flatten(1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += self.win - 1
        rel[:, :, 1] += self.win - 1
        rel[:, :, 0] *= 2 * self.win - 1
        relative_position_index = rel.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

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
        attn = attn + bias

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v
        out = out.transpose(1, 2).reshape(Bn, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


# =====================================================
#                   SwinBlock / RSTB
# =====================================================
class SwinBlock(nn.Module):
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
        assert N == H * W

        x_norm = self.norm1(x)
        x_2d = rearrange(x_norm, "b (h w) c -> b h w c", h=H, w=W)

        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(-self.win // 2, -self.win // 2), dims=(1, 2))

        x_win = window_partition(x_2d, self.win)
        x_win = x_win.view(x_win.size(0), self.win * self.win, C)

        attn_out = self.attn(x_win)

        attn_out = attn_out.view(-1, self.win, self.win, C)
        x_2d = window_reverse(attn_out, self.win, H, W)

        if self.shift:
            x_2d = torch.roll(x_2d, shifts=(self.win // 2, self.win // 2), dims=(1, 2))

        x_attn = rearrange(x_2d, "b h w c -> b (h w) c")
        x = x + self.drop_path1(x_attn)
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
        x_img = self.patch_unembed(x, H, W)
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
#          HidingNet  (unchanged)
# =====================================================
class SwinHidingNet6Ch_Secret128(nn.Module):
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
        secret_inject_gain=0.5,
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.use_film = bool(use_film)
        self.res_scale = float(res_scale)
        self.no_clamp_train = bool(no_clamp_train)
        self.secret_inject_gain = float(secret_inject_gain)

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

        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        self.secret64_to_mid = nn.Conv2d(12, mid_channels, 3, padding=1)
        self.fuse64 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        self.write64 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels, 12, 3, padding=1)
        )

        self.ps = nn.PixelShuffle(2)

    def forward(self, cover_128, secret_128):
        secret_u = F.pixel_unshuffle(secret_128, 2)
        secret_u_128 = F.interpolate(secret_u, size=cover_128.shape[2:], mode="bilinear", align_corners=False)

        fC = self.shallow_cover(cover_128)
        fS = self.shallow_secret(secret_u_128)

        if self.use_film:
            fused_shallow = self.film(fC, fS)
        else:
            fused_shallow = fC + self.gate(fS) * fS

        tokens, Ht, Wt = self.patch_embed(fused_shallow)

        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)

        tokens = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, Ht, Wt)

        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:], mode="bilinear", align_corners=False)

        fused = self.fusion(torch.cat([fused_shallow, deep_feat], dim=1))

        fused_64 = F.avg_pool2d(fused, 2)

        s64 = F.gelu(self.secret64_to_mid(secret_u))
        fused_64 = self.fuse64(torch.cat([fused_64, self.secret_inject_gain * s64], dim=1))

        residual_u = torch.tanh(self.write64(fused_64))
        residual_128 = self.ps(residual_u) * self.res_scale

        out = cover_128 + residual_128

        if (not self.training) or (not self.no_clamp_train):
            out = out.clamp(-1.0, 1.0)

        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out


# =====================================================
#               RevealNet128  (color-fixed)
#
#  Changes vs original:
#   1. scale_hpf: 3.2 -> 1.0
#   2. Split lf_conv (RGB) / hf_conv (HPF) branches
#   3. PixelUnshuffle(2) before transformer,
#      PixelShuffle(2) after  (aligns with 64x64 write lattice)
# =====================================================

class PatchEmbedFullRes(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, 3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        tokens = x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        tokens = self.norm(tokens)
        return tokens, (H, W)


class PatchUnembedFullRes(nn.Module):
    def forward(self, tokens, hw: Tuple[int, int]):
        B, L, C = tokens.shape
        H, W = hw
        assert L == H * W, "token count mismatch"
        return tokens.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()


class RevealNet128(nn.Module):
    """
    Input : (B, 3, 128, 128) container
    Output: (B, 3, 128, 128) recovered secret in [-1, 1]
    """
    def __init__(self,
                 out_ch: int = 3,
                 embed_dim: int = 96,
                 depth: int = 6,
                 num_heads: int = 6,
                 window_size: int = 8,
                 mlp_ratio: float = 4.0,
                 scale_hpf: float = 1.0):   # FIX 1: was 3.2
        super().__init__()
        self.scale_hpf = float(scale_hpf)

        self.register_buffer(
            "hpf_k",
            torch.tensor(
                [[[1,  0, -1], [2,  0, -2], [1,  0, -1]],
                 [[1,  2,  1], [0,  0,  0], [-1, -2, -1]],
                 [[0,  1,  0], [1, -4,  1], [0,  1,  0]]],
                dtype=torch.float32
            ).view(3, 1, 3, 3)
        )

        # FIX 2: separate chroma and edge branches
        lf_ch = 16
        hf_ch = 16
        fused_ch = lf_ch + hf_ch  # 32

        self.lf_conv   = nn.Conv2d(3,        lf_ch,    3, padding=1)
        self.hf_conv   = nn.Conv2d(9,        hf_ch,    3, padding=1)
        self.fuse_conv = nn.Conv2d(fused_ch, fused_ch, 1)

        # FIX 3: PixelUnshuffle(2): 32ch @ 128px -> 128ch @ 64px
        unshuffle_out_ch = fused_ch * 4  # 128

        self.patch_embed   = PatchEmbedFullRes(in_ch=unshuffle_out_ch, embed_dim=embed_dim)
        self.patch_unembed = PatchUnembedFullRes()

        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for PixelShuffle(2)"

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

        self.upsample = nn.PixelShuffle(2)   # embed_dim @ 64px -> embed_dim//4 @ 128px

        shuffle_out_ch = embed_dim // 4      # e.g. 24 for embed_dim=96
        self.head = nn.Sequential(
            nn.Conv2d(shuffle_out_ch, shuffle_out_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(shuffle_out_ch, out_ch, 3, padding=1)
        )

        self.apply(self._init_weights)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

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

    def fixed_hpf_128(self, x):
        k = self.hpf_k.to(dtype=x.dtype, device=x.device)
        outs = [F.conv2d(x[:, c:c+1], k, padding=1) for c in range(x.size(1))]
        return torch.cat(outs, dim=1)

    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (128, 128) and C == 3, f"Expected (B,3,128,128), got {(C,H,W)}"

        x_hpf = self.fixed_hpf_128(x)

        lf   = F.gelu(self.lf_conv(x))                          # (B,16,128,128)
        hf   = F.gelu(self.hf_conv(self.scale_hpf * x_hpf))    # (B,16,128,128)
        feat = self.fuse_conv(torch.cat([lf, hf], dim=1))       # (B,32,128,128)

        feat = F.pixel_unshuffle(feat, 2)                       # (B,128,64,64)

        tokens, hw = self.patch_embed(feat)                     # (B,4096,embed_dim)
        tokens, _, _ = self.rstb(tokens, hw[0], hw[1])

        feat64  = self.patch_unembed(tokens, hw)                # (B,embed_dim,64,64)
        feat128 = self.upsample(feat64)                         # (B,embed_dim//4,128,128)

        delta = self.head(feat128)                              # (B,3,128,128)
        return torch.tanh(delta)