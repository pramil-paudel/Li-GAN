import torch
import torch.nn as nn
import torch.nn.functional as F


class HighPass(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = kx.t()
        lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        k = torch.stack([kx, ky, lap], 0).view(3, 1, 3, 3)  # (3,1,3,3)
        self.register_buffer('kern', k)

    def forward(self, x):  # x: (B,3,H,W)
        outs = []
        for c in range(x.size(1)):
            outs.append(F.conv2d(x[:, c:c + 1], self.kern, padding=1))
        return torch.cat(outs, dim=1)  # (B,9,H,W)


# ---------- Channel Attention (SE/RCAB style) ----------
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
        w = self.body(x)
        return x * w


class RCAB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.ca = CALayer(ch)

    def forward(self, x):
        res = self.conv2(self.act(self.conv1(x)))
        res = self.ca(res)
        return x + res


class ResidualGroup(nn.Module):
    def __init__(self, ch, n_blocks=5):
        super().__init__()
        self.blocks = nn.Sequential(*[RCAB(ch) for _ in range(n_blocks)])
        self.tail = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        res = self.blocks(x)
        res = self.tail(res)
        return x + res


# ---------- Option D: Robust 64×64 Decoder ----------
class RevealNet(nn.Module):
    """
    Input : (B,3,128,128) container (any embed style)
    Output: (B,3, 64, 64) recovered secret (or lensless target), in [0,1]
    """

    def __init__(self, out_ch=3, base_ch=64, n_groups=3, n_blocks=5):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)  # 128x128x3 -> 64x64x12
        self.hpf = HighPass()

        # Input fusion at 64×64
        in_ch = 12 + 9 + 3  # unshuffled + highpass(↓2) + rgb(↓2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Encoder (64->32->16)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)  # 32×32
        self.enc1 = ResidualGroup(base_ch * 2, n_blocks)

        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1)  # 16×16
        self.enc2 = ResidualGroup(base_ch * 4, n_blocks)

        # Bottleneck
        self.bot = ResidualGroup(base_ch * 4, n_blocks)

        # Decoder (16->32->64) with skip connections
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)  # 32×32
        self.dec2 = ResidualGroup(base_ch * 4, n_blocks)

        self.up1 = nn.ConvTranspose2d(base_ch * 4, base_ch, 2, stride=2)
        self.dec1 = ResidualGroup(base_ch * 2, n_blocks)

        # Output head
        self.out = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, out_ch, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x_unsh = self.unshuffle(x)
        x_hpf = F.avg_pool2d(self.hpf(x), 2)
        x_rgb64 = F.avg_pool2d(x, 2)
        z = torch.cat([x_unsh, x_hpf, x_rgb64], dim=1)
        z = self.stem(z)
        e1 = self.enc1(self.down1(z))
        e2 = self.enc2(self.down2(e1))
        b = self.bot(e2)
        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e1], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, z], dim=1))
        return self.out(d1)
