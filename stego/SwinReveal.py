# revealnet_residual_aware_v2.py
import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ---------- helpers ----------
def window_partition(x, window_size: int):
    B, H, W, C = x.shape
    assert H % window_size == 0 and W % window_size == 0
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return x

def window_reverse(windows, window_size: int, H: int, W: int):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x

class WindowAttention(nn.Module):
    def __init__(self, dim, window_size: int, num_heads: int, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim; self.window_size = window_size; self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing='ij'))
        coords_flat = torch.flatten(coords, 1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = rel.permute(1,2,0).contiguous()
        rel[:,:,0] += window_size - 1
        rel[:,:,1] += window_size - 1
        rel[:,:,0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", rel.sum(-1).long())
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2*window_size-1)*(2*window_size-1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        self.qkv = nn.Linear(dim, dim*3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C//self.num_heads).permute(2,0,3,1,4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]\
                 .view(self.window_size*self.window_size, self.window_size*self.window_size, -1)\
                 .permute(2,0,1).unsqueeze(0).to(attn.dtype)
        attn = attn + bias
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_//nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(0).unsqueeze(2)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.attn_drop(torch.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1,2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))

class SwinBlock(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int,int], num_heads, window_size=8, shift_size=0, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        H,W = input_resolution
        assert H % window_size == 0 and W % window_size == 0
        self.dim=dim; self.input_resolution=input_resolution
        self.window_size=window_size; self.shift_size=shift_size
        self.norm1=nn.LayerNorm(dim)
        self.attn=WindowAttention(dim, window_size, num_heads)
        self.norm2=nn.LayerNorm(dim)
        self.mlp=MLP(dim, mlp_ratio, drop)

        if shift_size>0:
            img_mask = torch.zeros((1,H,W,1))
            h_slices=(slice(0,-window_size), slice(-window_size,-shift_size), slice(-shift_size,None))
            w_slices=(slice(0,-window_size), slice(-window_size,-shift_size), slice(-shift_size,None))
            cnt=0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:,h,w,:]=cnt; cnt+=1
            mask_w = window_partition(img_mask, window_size).view(-1, window_size*window_size)
            attn_mask = mask_w.unsqueeze(1) - mask_w.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask==0, 0.0)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x):
        B,L,C = x.shape
        H,W = self.input_resolution
        assert L==H*W
        shortcut = x
        x = self.norm1(x).view(B,H,W,C)
        shifted = torch.roll(x, shifts=(-self.shift_size,-self.shift_size), dims=(1,2)) if self.shift_size>0 else x
        xw = window_partition(shifted, self.window_size).view(-1, self.window_size*self.window_size, C)
        aw = self.attn(xw, mask=self.attn_mask).view(-1, self.window_size, self.window_size, C)
        shifted_back = window_reverse(aw, self.window_size, H, W)
        x = torch.roll(shifted_back, shifts=(self.shift_size,self.shift_size), dims=(1,2)) if self.shift_size>0 else shifted_back
        x = x.view(B,H*W,C)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))

class RSTB(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int,int], depth=6, num_heads=6, window_size=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SwinBlock(dim, input_resolution, num_heads, window_size, 0 if i%2==0 else window_size//2, mlp_ratio, drop)
             for i in range(depth)]
        )
        self.conv_fuse = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        B,L,C = x.shape
        H=W=int(L**0.5)
        residual=x
        for b in self.blocks:
            x=b(x)
        feat = x.view(B,H,W,C).permute(0,3,1,2).contiguous()
        feat = self.conv_fuse(feat).permute(0,2,3,1).contiguous().view(B,H*W,C)
        return residual + feat

# ---------- SE block ----------
class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, c//r, 1), nn.GELU(), nn.Conv2d(c//r, c, 1), nn.Sigmoid())
    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w

# ---------- Patch embed/unembed ----------
class PatchEmbed(nn.Module):
    def __init__(self, in_ch=32, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, 3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)
    def forward(self, x):
        x = self.proj(x)
        B,C,H,W = x.shape
        x = x.permute(0,2,3,1).contiguous().view(B, H*W, C)
        return self.norm(x), (H,W)

class PatchUnembed(nn.Module):
    def forward(self, x, hw: Tuple[int,int]):
        B,L,C = x.shape
        H,W = hw
        x = x.view(B,H,W,C).permute(0,3,1,2).contiguous()
        return x

# ---------- RGB<->YCbCr ----------
def rgb_to_ycbcr(x):  # x: (B,3,H,W) in [-1,1]
    # assume -1..1 -> bring to 0..1 then matrix
    x01 = (x + 1)/2.0
    R,G,B = x01[:,0:1], x01[:,1:2], x01[:,2:2+1]
    Y  = 0.299*R + 0.587*G + 0.114*B
    Cb = -0.168736*R - 0.331264*G + 0.5*B + 0.5
    Cr = 0.5*R - 0.418688*G - 0.081312*B + 0.5
    ycbcr = torch.cat([Y,Cb,Cr], dim=1)
    return ycbcr*2 - 1  # back to [-1,1]

def ycbcr_to_rgb(x):  # x: (B,3,H,W) in [-1,1]
    x01 = (x + 1)/2.0
    Y,Cb,Cr = x01[:,0:1], x01[:,1:2]-0.5, x01[:,2:3]-0.5
    R = Y + 1.402*Cr
    G = Y - 0.344136*Cb - 0.714136*Cr
    B = Y + 1.772*Cb
    rgb01 = torch.clamp(torch.cat([R,G,B], dim=1), 0, 1)
    return rgb01*2 - 1

# ---------- RevealNetV2 ----------
class RevealNet(nn.Module):
    """
    Input : (B,3,128,128) container in [-1,1]
    Output: (B,3, 64, 64) recovered secret in [-1,1]
    Key upgrades:
      • Colour-anchored bypass (identity-initialised + tiny gated gain/bias).
      • YCbCr decoupling: strong path predicts Y, light path predicts Cb/Cr deltas.
      • Cross-scale fusion: 64×64 (unshuffle/HPF) + 32×32 (avgpool) with SE.
    """
    def __init__(self, out_ch=3, embed_dim=96, depth=6, num_heads=6, window_size=8,
                 mlp_ratio=4.0, scale_unshuffle=1.8, scale_hpf=3.2, scale_low=0.5):
        super().__init__()
        self.scale_unsh = float(scale_unshuffle)
        self.scale_hpf  = float(scale_hpf)
        self.scale_low  = float(scale_low)

        self.unshuffle = nn.PixelUnshuffle(2)  # 128->64, 3->12

        # fixed HPF bank (SobelX/SobelY/Laplacian per channel)
        self.register_buffer("hpf_k", torch.tensor(
            [[[1,0,-1],[2,0,-2],[1,0,-1]],
             [[1,2,1],[0,0,0],[-1,-2,-1]],
             [[0,1,0],[1,-4,1],[0,1,0]]], dtype=torch.float32
        ).view(3,1,3,3))

        # shallow downsampled RGB (64×64) and very-low 32×32 stream
        self.ds2 = nn.AvgPool2d(2)  # 128->64
        self.ds4 = nn.AvgPool2d(4)  # 128->32

        # fuse 64×64 features (12 unshuffle + 3 rgb64 + 9 hpf = 24) plus upsampled 32×32 (3) => 27
        self.low32_up = nn.ConvTranspose2d(3, 3, kernel_size=4, stride=2, padding=1)  # 32->64 (×2)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(24+3, 32, 3, padding=1), nn.GELU(),
            SE(32),
            nn.Conv2d(32, 32, 3, padding=1)
        )

        # tokenization @64×64
        self.patch_embed   = PatchEmbed(in_ch=32, embed_dim=embed_dim)
        self.patch_unembed = PatchUnembed()
        self.rstb = RSTB(dim=embed_dim, input_resolution=(64,64), depth=depth,
                         num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio)

        # heads: luminance and chroma (delta)
        self.head_Y = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.GELU(),
            nn.Conv2d(embed_dim, 1, 3, padding=1)
        )
        self.head_C = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim//2, 3, padding=1), nn.GELU(),
            nn.Conv2d(embed_dim//2, 2, 3, padding=1)
        )

        # colour-anchored bypass on RGB↓2 (identity-ish, constrained)
        self.bypass = nn.Conv2d(3, 3, 1)
        with torch.no_grad():
            self.bypass.weight.copy_(torch.eye(3).view(3,3,1,1));
            if self.bypass.bias is not None: self.bypass.bias.zero_()
        self.gain = nn.Parameter(torch.zeros(1,3,1,1))  # tiny learnable gain
        self.bias = nn.Parameter(torch.zeros(1,3,1,1))  # tiny learnable bias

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

    def fixed_hpf(self, x):  # (B,3,128,128) -> (B,9,64,64)
        outs = []
        for c in range(x.size(1)):
            outs.append(F.conv2d(x[:, c:c+1], self.hpf_k, padding=1))
        hpf = torch.cat(outs, dim=1)   # (B,9,128,128)
        return F.avg_pool2d(hpf, 2)    # (B,9,64,64)

    def forward(self, x):  # x in [-1,1], (B,3,128,128)
        B,C,H,W = x.shape
        assert (H,W)==(128,128) and C==3

        # streams
        x_unsh  = self.unshuffle(x)         # (B,12,64,64)
        x_rgb64 = self.ds2(x)               # (B,3,64,64)
        x_low32 = self.ds4(x)               # (B,3,32,32)
        x_hpf   = self.fixed_hpf(x)         # (B,9,64,64)

        # cross-scale fusion @64×64
        low_up  = self.low32_up(x_low32) * self.scale_low   # (B,3,64,64)
        fused   = torch.cat([self.scale_unsh * x_unsh, x_rgb64, self.scale_hpf * x_hpf], dim=1)  # (B,24,64,64)
        feat_in = self.fuse_conv(torch.cat([fused, low_up], dim=1))  # (B,32,64,64)

        # transformer trunk
        tokens, hw = self.patch_embed(feat_in)     # (B,4096,D)
        tokens = self.rstb(tokens)
        feat   = self.patch_unembed(tokens, hw)    # (B,D,64,64)

        # predict Y and C deltas in YCbCr
        Y_pred = self.head_Y(feat)                 # (B,1,64,64)
        dCbCr  = self.head_C(feat)                 # (B,2,64,64)

        # colour-anchored bypass in RGB, then to YCbCr anchor
        # tiny, constrained correction: gain,bias in [-0.1,0.1]
        g = 0.1 * torch.tanh(self.gain)
        b = 0.1 * torch.tanh(self.bias)
        anchor_rgb = torch.tanh(self.bypass(x_rgb64) * (1 + g) + b)  # [-1,1]
        anchor_ycbcr = rgb_to_ycbcr(anchor_rgb)                      # [-1,1]

        # assemble YCbCr and convert back to RGB
        Y   = torch.clamp(Y_pred + anchor_ycbcr[:,0:1], -1, 1)
        Cb  = torch.clamp(dCbCr[:,0:1] + anchor_ycbcr[:,1:2], -1, 1)
        Cr  = torch.clamp(dCbCr[:,1:2] + anchor_ycbcr[:,2:3], -1, 1)
        ycbcr_out = torch.cat([Y,Cb,Cr], dim=1)
        rgb_out = ycbcr_to_rgb(ycbcr_out)          # [-1,1]

        # final clamp with tanh to be consistent with your training
        return torch.tanh(rgb_out)