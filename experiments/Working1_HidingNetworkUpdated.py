import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# --- your existing helpers ---
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        x = self.proj(x)                          # (B, C, H/ps, W/ps)
        B, C, H, W = x.shape
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        return tokens, H, W

class PatchUnembedding(nn.Module):
    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
            assert side*side == N, f"Cannot reshape {N} tokens"
            H = W = side
        return rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)

class SwinTransformerLayer(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
    def forward(self, x):
        return x + self.attn(x)

class RSTB(nn.Module):
    def __init__(self, embed_dim, num_layers=6):
        super().__init__()
        self.blocks = nn.Sequential(*[SwinTransformerLayer(embed_dim) for _ in range(num_layers)])
        self.patch_unembed = PatchUnembedding()
        self.conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)
    def forward(self, x, H, W):
        res = x
        x = self.blocks(x)
        x_img = self.patch_unembed(x, H, W)
        x_img = self.conv(x_img)
        x = rearrange(x_img, 'b c h w -> b (h w) c')
        return x + res, H, W

# --- improved 6-channel HidingNet (two-branch shallow + gate, then your token stack) ---
class SwinHidingNet6Ch(nn.Module):
    """
    Inputs:
      cover  : [B,3,128,128]
      secret : [B,3, 64, 64]
    Output:
      container : [B,3,128,128]
    """
    def __init__(self, mid_channels=96, out_channels=3, patch_size=2, num_blocks=10):
        super().__init__()
        self.pad = 4
        self.patch_size = patch_size

        # shallow per-branch encoders (before stacking into tokens)
        self.shallow_cover  = nn.Conv2d(3, mid_channels, 3, padding=1)
        self.shallow_secret = nn.Sequential(
            nn.Conv2d(3, mid_channels//2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels//2, mid_channels, 3, padding=1), nn.GELU(),
        )
        # gate so secret can't be ignored
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),        # [B,mid,1,1]
            nn.Conv2d(mid_channels, mid_channels, 1), nn.Sigmoid()
        )

        # tokenize fused shallow features
        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=patch_size)

        # RSTB stack (your Swin-ish blocks)
        self.transformer = nn.ModuleList([RSTB(mid_channels) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()

        # fusion back in image space + head
        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)
        self.output = nn.Conv2d(mid_channels, out_channels, 3, padding=1)

    def forward(self, cover_128, secret_64):
        pad = self.pad
        # upsample secret to 128 and concat (classic 6-channel behavior)
        secret_128 = F.interpolate(secret_64, size=(cover_128.shape[2], cover_128.shape[3]),
                                   mode='bilinear', align_corners=False)

        # shallow features per branch
        fC = self.shallow_cover(F.pad(cover_128, (pad,pad,pad,pad), mode='reflect'))    # [B,mid,H+8,W+8]
        fS = self.shallow_secret(F.pad(secret_128, (pad,pad,pad,pad), mode='reflect'))  # [B,mid,H+8,W+8]

        # gate secret and fuse (fC + g ⊙ fS)
        g = self.gate(fS)              # [B,mid,1,1]
        fused_shallow = fC + g * fS    # [B,mid,H+8,W+8]

        # tokens
        tokens, H, W = self.patch_embed(fused_shallow)   # (B, N, mid)

        # RSTB stack
        for blk in self.transformer:
            tokens, H, W = blk(tokens, H, W)

        tokens = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, H, W)     # (B, mid, H+8', W+8')

        # match sizes (should already match, but keep safe)
        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:], mode='bilinear', align_corners=False)

        fused = torch.cat([fused_shallow, deep_feat], dim=1)  # (B, 2*mid, H+8, W+8)
        fused = self.fusion(fused)
        out = self.output(fused)
        out = out[:, :, pad:-pad, pad:-pad]  # crop to 128×128
        return out