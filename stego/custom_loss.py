from math import exp

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_window(window_size, sigma):
    gauss = torch.tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
                          for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=11, channel=3, size_average=True):
    window = create_window(window_size, channel).to(img1.device)
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map


# 2. Define Combined Loss Function (MSE + L1 + SSIM)
class CombinedLoss(nn.Module):
    def __init__(self, factors=(0.5, 0.3, 0.2)):
        super(CombinedLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        self.factors = factors  # Weights for MSE, L1, SSIM

    def forward(self, input_img, target_img):
        # Calculate individual losses
        mse = self.mse_loss(input_img, target_img)
        l1 = self.l1_loss(input_img, target_img)
        ssim_loss = 1 - ssim(input_img, target_img)  # SSIM loss (1 - SSIM)
        # Weighted sum of losses
        total_loss = (self.factors[0] * mse +
                      self.factors[1] * l1 +
                      self.factors[2] * ssim_loss)
        return total_loss


class RevealLoss(nn.Module):
    """
    Lensless-friendly loss
    factors = (L1, spectrum, gradient)
    Example: factors=(0.7, 0.2, 0.1)
    """

    def __init__(self, factors=(0.7, 0.2, 0.1)):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.factors = factors

    def grad_l1(self, a, b):
        dx = lambda x: x[..., 1:, :] - x[..., :-1, :]
        dy = lambda x: x[..., :, 1:] - x[..., :, :-1]
        return ((dx(a) - dx(b)).abs().mean() + (dy(a) - dy(b)).abs().mean())

    def spectrum_radial_l1(self, pred, target):
        B, C, H, W = pred.shape
        # make radial bins once per call
        yy, xx = torch.meshgrid(
            torch.arange(H, device=pred.device),
            torch.arange(W, device=pred.device),
            indexing='ij'
        )
        rb = torch.round(((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2).sqrt()).long()

        def mag(x):
            X = torch.fft.fftshift(torch.fft.fft2(x, norm='ortho'))
            return X.abs().mean(dim=1)  # (B,H,W)

        Mp, Mt = mag(pred), mag(target)
        loss = 0.0
        max_bin = rb.max().item() + 1
        for b in range(max_bin):
            m = (rb == b)
            dp = Mp[:, m].mean()
            dt = Mt[:, m].mean()
            loss += (dp - dt).abs()
        return loss / max_bin

    def forward(self, pred, target):
        L1 = self.l1_loss(pred, target)
        Spec = self.spectrum_radial_l1(pred, target)
        Grad = self.grad_l1(pred, target)
        return (self.factors[0] * L1 +
                self.factors[1] * Spec +
                self.factors[2] * Grad)
