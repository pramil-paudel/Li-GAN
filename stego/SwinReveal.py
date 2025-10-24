import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------- Patch Embedding / Unembedding ---------------- #
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, patch_size=1):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # (B, C, H, W)
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')  # (B, N=H*W, C)
        return x, H, W


class PatchUnembedding(nn.Module):
    def forward(self, x, H, W):
        return rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)


# ---------------- Swin-ish Token Block ---------------- #
class SwinTransformerLayer(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.layer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x):  # (B, N, C)
        return x + self.layer(x)


class RSTB(nn.Module):
    """Resolution-preserving block: tokens -> image conv -> tokens -> MLP-attn -> residual"""

    def __init__(self, embed_dim, num_layers=6):
        super().__init__()
        self.blocks = nn.Sequential(*[SwinTransformerLayer(embed_dim) for _ in range(num_layers)])
        self.conv = nn.Conv2d(embed_dim, embed_dim, 3, padding=1)
        self.unembed = PatchUnembedding()
        self.reembed = PatchEmbedding(embed_dim, embed_dim, patch_size=1)

    def forward(self, x, H, W):  # x: (B, N, C), N=H*W
        B, N, C = x.shape
        assert N == H * W, "Token count must equal H*W"
        residual = x
        img = self.unembed(x, H, W)  # (B, C, H, W)
        img = self.conv(img)  # keep H,W
        x, H2, W2 = self.reembed(img)  # (B, N, C)
        assert (H2, W2) == (H, W)
        x = self.blocks(x)
        return x + residual


# ---------------- RevealNet (3-ch container image -> 64×64 secret) ---------------- #
class SwinEncoderDecoderRevealNet(nn.Module):
    """
    Input:  (B, 3, 128, 128)  →  Output:  (B, 3, 64, 64)
    Final activation = Sigmoid (so output is [0,1] normalized image)
    """

    def __init__(self, in_channels=3, embed_dim=96, out_channels=3,
                 num_blocks=4):
        super().__init__()

        # Direct 64×64 output, no padding mode anymore
        self.embed_conv = nn.Conv2d(in_channels, embed_dim, 3, padding=1)

        self.patch_embed1 = PatchEmbedding(embed_dim, embed_dim)
        self.encoder1 = RSTB(embed_dim, num_layers=num_blocks)

        self.downsample = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        self.patch_embed2 = PatchEmbedding(embed_dim, embed_dim)
        self.encoder2 = RSTB(embed_dim, num_layers=num_blocks)

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=2, stride=2),
            nn.ReLU(inplace=True)
        )

        self.patch_embed3 = PatchEmbedding(embed_dim, embed_dim)
        self.decoder = RSTB(embed_dim, num_layers=num_blocks)

        self.final_norm = nn.LayerNorm(embed_dim)
        self.unembed = PatchUnembedding()

        self.final_recon = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim // 2, out_channels, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.embed_conv(x)  # (B, E, 128, 128)

        tok1, H1, W1 = self.patch_embed1(feat)
        tok1 = self.encoder1(tok1, H1, W1)
        feat1 = self.unembed(tok1, H1, W1)

        down = self.downsample(feat1)  # → (B, E, 64, 64)
        tok2, H2, W2 = self.patch_embed2(down)
        tok2 = self.encoder2(tok2, H2, W2)

        dec_feat = self.unembed(tok2, H2, W2)
        up_feat = self.upsample(dec_feat)  # → back to (B, E, 128, 128)

        tok3, H3, W3 = self.patch_embed3(up_feat)
        tok3 = self.decoder(tok3, H3, W3)
        tok3 = self.final_norm(tok3)

        x_feat = self.unembed(tok3, H3, W3)
        secret_128 = self.final_recon(x_feat)

        # ✅ Return ONLY 64×64 cropped output
        return F.interpolate(secret_128, size=(64, 64), mode='bilinear', align_corners=False)
