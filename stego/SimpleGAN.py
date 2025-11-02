import matplotlib
import torch.nn as nn
matplotlib.use("Agg")


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.b = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.InstanceNorm2d(ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.InstanceNorm2d(ch, affine=True),
        )
    def forward(self, x): return x + self.b(x)

class SmallEnhancerG(nn.Module):
    """rev_secret (C=3, 64x64) -> strengthened (3, 64x64)"""
    def __init__(self, base=64, nrb=4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(3, base, 3, 1, 1),
            nn.ReLU(inplace=True)
        )
        self.body = nn.Sequential(*[ResBlock(base) for _ in range(nrb)])
        self.tail = nn.Conv2d(base, 3, 3, 1, 1)
    def forward(self, x):
        h = self.head(x)
        h = self.body(h)
        out = self.tail(h) + x
        return out

class NLayerDiscriminator(nn.Module):
    """PatchGAN D on 64x64"""
    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True)]
        nf = ndf
        for i in range(1, n_layers):
            nf_prev = nf
            nf = min(ndf * (2 ** i), 512)
            layers += [
                nn.Conv2d(nf_prev, nf, 4, 2, 1),
                nn.InstanceNorm2d(nf, affine=True),
                nn.LeakyReLU(0.2, inplace=True)
            ]
        layers += [nn.Conv2d(nf, 1, 3, 1, 1)]
        self.main = nn.Sequential(*layers)
    def forward(self, x): return self.main(x)

def gan_init(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
        if getattr(m, 'bias', None) is not None:
            nn.init.zeros_(m.bias)