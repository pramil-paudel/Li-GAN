import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------- Fixed High-Pass Filters -----------------------
class HighPass(nn.Module):
    def __init__(self):
        super().__init__()
        kx  = torch.tensor([[1, 0, -1],
                            [2, 0, -2],
                            [1, 0, -1]], dtype=torch.float32)
        ky  = kx.t()
        lap = torch.tensor([[0, 1, 0],
                            [1,-4, 1],
                            [0, 1, 0]], dtype=torch.float32)
        k = torch.stack([kx, ky, lap], 0).view(3, 1, 3, 3)  # (3,1,3,3)
        self.register_buffer('kern', k)

    def forward(self, x):  # x: (B,3,H,W)
        outs = []
        for c in range(x.size(1)):
            outs.append(F.conv2d(x[:, c:c+1], self.kern, padding=1))
        return torch.cat(outs, dim=1)  # (B,9,H,W)


# ----------------------- RCAN-style Building Blocks -----------------------
class CALayer(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch // reduction, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // reduction, ch, 1, bias=True),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.body(x)


class RCAB(nn.Module):
    def __init__(self, ch, res_scale=0.2):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act   = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)  # residual starts near-identity
        nn.init.zeros_(self.conv2.bias)
        self.ca = CALayer(ch)

    def forward(self, x):
        res = self.conv2(self.act(self.conv1(x)))
        res = self.ca(res)
        return x + self.res_scale * res


class ResidualGroup(nn.Module):
    def __init__(self, ch, n_blocks=5, res_scale=0.2):
        super().__init__()
        self.blocks = nn.Sequential(*[RCAB(ch, res_scale=res_scale) for _ in range(n_blocks)])
        self.tail   = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)
    def forward(self, x):
        return x + self.tail(self.blocks(x))


class DilatedBlock(nn.Module):
    def __init__(self, ch, ds=(1,2,3)):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=ds[0], dilation=ds[0]), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=ds[1], dilation=ds[1]), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=ds[2], dilation=ds[2])
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
    def forward(self, x):
        return x + self.body(x)


# ----------------------- Anti-alias Down/Up -----------------------
class BlurPoolDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pre  = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.pool = nn.AvgPool2d(2)
    def forward(self, x):
        return self.pool(self.pre(x))


def up2x(in_ch, out_ch):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.ReLU(inplace=True)
    )


# ----------------------- Robust 64×64 RevealNet -----------------------
class RevealNet(nn.Module):
    """
    Input : (B,3,128,128) container (agnostic to embedding style)
    Output: (B,3, 64, 64) recovered secret (or lensless target), in [0,1]
    Also returns a 32×32 auxiliary prediction for deep supervision.
    """
    def __init__(self, out_ch=3, base_ch=96, n_groups=4, n_blocks=6, res_scale=0.2):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)  # 128x128x3 -> 64x64x12
        self.hpf       = HighPass()

        # 64×64 input fusion: [unshuffle(12) + HPF↓2(9) + RGB↓2(3)] = 24 ch
        in_ch = 12 + 9 + 3
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1), nn.ReLU(inplace=True)
        )

        # Encoder: 64→32→16
        self.down1 = BlurPoolDown(base_ch,   base_ch*2)     # 32×32, C=2B
        self.enc1  = ResidualGroup(base_ch*2, n_blocks, res_scale)

        self.down2 = BlurPoolDown(base_ch*2, base_ch*4)     # 16×16, C=4B
        self.enc2  = ResidualGroup(base_ch*4, n_blocks, res_scale)

        # Bottleneck
        self.bot   = nn.Sequential(
            ResidualGroup(base_ch*4, n_blocks, res_scale),
            DilatedBlock(base_ch*4, ds=(1,2,3))
        )

        # Decoder: 16→32→64 with skips
        self.up2   = up2x(base_ch*4, base_ch*2)             # 32×32, C=2B
        self.dec2  = ResidualGroup(base_ch*4, n_blocks, res_scale)

        self.up1   = up2x(base_ch*4, base_ch)               # 64×64, C=B
        self.dec1  = ResidualGroup(base_ch*2, n_blocks, res_scale)

        # Deep supervision head (32×32)
        self.aux32 = nn.Sequential(
            nn.Conv2d(base_ch*2, out_ch, 3, padding=1),
            nn.Sigmoid()
        )

        # Output head (64×64)
        self.out = nn.Sequential(
            nn.Conv2d(base_ch*2, base_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, out_ch, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Multi-cue inputs at 64×64
        x_unsh  = self.unshuffle(x)                  # (B,12,64,64)
        x_hpf   = F.avg_pool2d(self.hpf(x), 2)       # (B,9,64,64)
        x_rgb64 = F.avg_pool2d(x, 2)                 # (B,3,64,64)
        z = torch.cat([x_unsh, x_hpf, x_rgb64], dim=1)
        z = self.stem(z)                              # (B,B,64,64)

        e1 = self.enc1(self.down1(z))                 # (B,2B,32,32)
        aux32 = self.aux32(e1)                        # (B,out_ch,32,32)

        e2 = self.enc2(self.down2(e1))                # (B,4B,16,16)
        b  = self.bot(e2)                             # (B,4B,16,16)

        d2 = self.up2(b)                              # (B,2B,32,32)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))    # (B,4B,32,32)

        d1 = self.up1(d2)                             # (B,B,64,64)
        d1 = self.dec1(torch.cat([d1, z], dim=1))     # (B,2B,64,64)

        pred = self.out(d1)                           # (B,out_ch,64,64)
        return pred
