from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# =====================================================
#  [Unchanged] Paste your shared helpers + SwinHidingNet here
#  (window_partition, window_reverse, PatchEmbedding,
#   PatchUnembedding, MLP, StochasticDepth,
#   WindowAttention, SwinBlock, RSTB, FiLM,
#   SwinHidingNet6Ch_Secret128)
# =====================================================


# =====================================================
#               RevealNet128  (color-fixed)
#
#  Changes vs original:
#   1. scale_hpf default: 3.2 -> 1.0
#   2. Split lf_conv / hf_conv branches instead of
#      one fuse_conv eating RGB+HPF together.
#      lf_conv  : raw RGB  (3ch)  -> 16ch  (chroma)
#      hf_conv  : HPF      (9ch)  -> 16ch  (edges)
#      fuse_conv: cat(32ch)       -> 32ch  (1x1)
#   3. PixelUnshuffle(2) after fuse, so the transformer
#      works on the 64x64 lattice that matches the
#      hiding net's write lattice.
#      Token count: 16384 -> 4096  (4x faster attn)
# =====================================================

class PatchEmbedFullRes(nn.Module):
    """
    Full-res tokenization (no patch downsample).
    Works for any (H, W), not just 128x128.
      in : (B, Cin, H, W)
      out: tokens (B, H*W, embed_dim), hw=(H,W)
    """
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

    Pipeline
    --------
    RGB (3ch) ──► lf_conv ──► 16ch ──┐
                                      ├─ cat(32ch) ─► fuse_conv(1x1) ─► 32ch
    HPF (9ch) ──► hf_conv ──► 16ch ──┘
                                          │
                                   PixelUnshuffle(2)   [32->128ch, 128->64 px]
                                          │
                                   PatchEmbedFullRes ─► tokens (B, 4096, embed_dim)
                                          │
                                        RSTB
                                          │
                                   PatchUnembedFullRes ─► (B, embed_dim, 64, 64)
                                          │
                                   PixelShuffle(2)     [embed->embed//4 ch, 64->128 px]
                                          │
                                        head ─► (B, 3, 128, 128)
                                          │
                                        tanh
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

        # fixed Sobel / Laplacian HPF kernels (unchanged)
        self.register_buffer(
            "hpf_k",
            torch.tensor(
                [[[1,  0, -1], [2,  0, -2], [1,  0, -1]],
                 [[1,  2,  1], [0,  0,  0], [-1, -2, -1]],
                 [[0,  1,  0], [1, -4,  1], [0,  1,  0]]],
                dtype=torch.float32
            ).view(3, 1, 3, 3)
        )

        # FIX 2: split lf / hf branches
        lf_ch = 16   # chroma branch output channels
        hf_ch = 16   # edge  branch output channels
        fused_ch = lf_ch + hf_ch   # 32

        self.lf_conv   = nn.Conv2d(3,  lf_ch,    3, padding=1)   # raw RGB  -> chroma features
        self.hf_conv   = nn.Conv2d(9,  hf_ch,    3, padding=1)   # HPF(9ch) -> edge   features
        self.fuse_conv = nn.Conv2d(fused_ch, fused_ch, 1)         # 1x1 merge (no spatial mixing yet)

        # FIX 3: PixelUnshuffle(2) to go 128->64, 32ch->128ch
        # unshuffle_out_ch = fused_ch * 2^2 = 32 * 4 = 128
        unshuffle_out_ch = fused_ch * 4

        self.patch_embed   = PatchEmbedFullRes(in_ch=unshuffle_out_ch, embed_dim=embed_dim)
        self.patch_unembed = PatchUnembedFullRes()

        # RSTB now processes 64x64 tokens (4096 tokens vs 16384 before -> 4x faster)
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

        # After unembed we have (B, embed_dim, 64, 64).
        # PixelShuffle(2) needs embed_dim to be divisible by 4.
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for PixelShuffle(2)"
        shuffle_in_ch = embed_dim           # e.g. 96
        shuffle_out_ch = embed_dim // 4     # e.g. 24  ->  spatial: 64->128

        self.upsample = nn.PixelShuffle(2)  # (B, embed_dim, 64,64) -> (B, embed_dim//4, 128,128)

        self.head = nn.Sequential(
            nn.Conv2d(shuffle_out_ch, shuffle_out_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(shuffle_out_ch, out_ch, 3, padding=1)
        )

        self.apply(self._init_weights)
        # last conv near-zero init so output starts near 0
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    def fixed_hpf_128(self, x):
        """x: (B,3,H,W) -> (B,9,H,W)"""
        k = self.hpf_k.to(dtype=x.dtype, device=x.device)
        outs = [F.conv2d(x[:, c:c+1], k, padding=1) for c in range(x.size(1))]
        return torch.cat(outs, dim=1)

    # ------------------------------------------------------------------
    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (128, 128) and C == 3, f"Expected (B,3,128,128), got {(C,H,W)}"

        # --- FIX 1+2: balanced, split feature extraction ---
        x_hpf = self.fixed_hpf_128(x)                        # (B,9,128,128)

        lf = F.gelu(self.lf_conv(x))                         # (B,16,128,128)  chroma
        hf = F.gelu(self.hf_conv(self.scale_hpf * x_hpf))   # (B,16,128,128)  edges
        feat = self.fuse_conv(torch.cat([lf, hf], dim=1))    # (B,32,128,128)

        # --- FIX 3: PixelUnshuffle to align with hiding-net write lattice ---
        feat = F.pixel_unshuffle(feat, 2)                    # (B,128,64,64)

        tokens, hw = self.patch_embed(feat)                  # (B,4096,embed_dim)
        tokens, _, _ = self.rstb(tokens, hw[0], hw[1])

        feat64 = self.patch_unembed(tokens, hw)              # (B,embed_dim,64,64)

        feat128 = self.upsample(feat64)                      # (B,embed_dim//4,128,128)

        delta = self.head(feat128)                           # (B,3,128,128)
        return torch.tanh(delta)