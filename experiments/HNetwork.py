import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# --- your helpers (unchanged) ---
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        return rearrange(x, 'b c h w -> b (h w) c'), H, W

class PatchUnembedding(nn.Module):
    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        if H is None or W is None:
            side = int(N ** 0.5)
            assert side * side == N, f"Cannot reshape {N} tokens to square image"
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

# --- token-space fusion HidingNet (no pixel upsample of secret) ---
class SwinHNetwork(nn.Module):
    """
    Inputs:
      cover_128 : [B,3,128,128]
      secret_64 : [B,3, 64, 64]
    Output:
      container : [B,3,128,128]
    """
    def __init__(self, mid=96, num_blocks=10):
        super().__init__()
        self.pad = 4

        # light shallow encoders (stay at native res)
        self.enc_cover  = nn.Conv2d(3,  mid, 3, padding=1)
        self.enc_secret = nn.Sequential(
            nn.Conv2d(3, mid//2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid//2, mid, 3, padding=1), nn.GELU(),
        )

        # patch embedders to aligned token grids: 128/4=32, 64/2=32
        self.pe_cover  = PatchEmbedding(mid, mid, patch_size=4)  # -> 32×32 tokens
        self.pe_secret = PatchEmbedding(mid, mid, patch_size=2)  # -> 32×32 tokens

        # gated token fusion so secret cannot be ignored
        self.proj_c = nn.Linear(mid, mid)
        self.proj_s = nn.Linear(mid, mid)
        self.gate   = nn.Sequential(nn.LayerNorm(mid), nn.Linear(mid, mid), nn.Sigmoid())

        # RSTB stack
        self.blocks = nn.ModuleList([RSTB(embed_dim=mid, num_layers=4) for _ in range(num_blocks)])

        # optional FiLM conditioning from secret global token
        self.film = nn.Sequential(nn.Linear(mid, 2*mid), nn.GELU(), nn.Linear(2*mid, 2*mid))

        self.norm   = nn.LayerNorm(mid)
        self.unembed= PatchUnembedding()

        # decode tokens 32→64→128
        self.up = nn.Sequential(
            nn.Conv2d(mid, mid*4, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),  # 32→64
            nn.Conv2d(mid, mid*4, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),  # 64→128
            nn.Conv2d(mid, 3, 3, padding=1)
        )

    def forward(self, cover_128, secret_64):
        pad = self.pad

        # --- shallow features with padding for better borders ---
        fC_full = self.enc_cover(F.pad(cover_128, (pad, pad, pad, pad), mode='reflect'))  # [B,mid,128+8,128+8]
        fS_full = self.enc_secret(F.pad(secret_64, (pad, pad, pad, pad), mode='reflect'))  # [B,mid, 64+8, 64+8]

        # --- CROP BACK to native sizes BEFORE patch embedding ---
        fC = fC_full[:, :, pad:-pad, pad:-pad]  # [B,mid,128,128]
        fS = fS_full[:, :, pad:-pad, pad:-pad]  # [B,mid, 64, 64]

        # --- tokens on aligned 32×32 grids ---
        tC, Ht, Wt = self.pe_cover(fC)  # 128/4=32 -> [B, 1024, mid]
        tS, _, _ = self.pe_secret(fS)  # 64/2=32 -> [B, 1024, mid]

        # --- gated token fusion ---
        tC_ = self.proj_c(tC)
        tS_ = self.proj_s(tS)
        g = self.gate(tS_.mean(dim=1))  # [B, mid]
        tok = tC_ + g.unsqueeze(1) * tS_  # [B, 1024, mid]  ✅ shapes match now

        # --- (optional) FiLM conditioning per block ---
        s_global = tS.mean(dim=1)  # [B, mid]
        for blk in self.blocks:
            gamma, beta = self.film(s_global).chunk(2, dim=-1)  # [B, mid] each
            tok = tok * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            tok, Ht, Wt = blk(tok, Ht, Wt)  # keeps 32×32

        tok = self.norm(tok)
        feat = self.unembed(tok, Ht, Wt)  # [B, mid, 32, 32]

        # --- decode 32→64→128 ---
        out = self.up(feat).clamp(0, 1)  # [B, 3, 128, 128]
        return out