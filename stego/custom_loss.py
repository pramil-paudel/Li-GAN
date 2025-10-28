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
        self.factors = factors
        self.l1_loss = nn.L1Loss()
        self._rb_cache = {}  # {(H,W): rb_tensor}

    @torch.no_grad()
    def _radial_bins(self, H, W, device):
        key = (H, W)
        if key in self._rb_cache and self._rb_cache[key].device == device:
            return self._rb_cache[key]
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )
        rb = torch.round(((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2).sqrt()).long()
        self._rb_cache[key] = rb
        return rb

    def _grad_l1(self, a, b):
        dx = lambda x: x[..., 1:, :] - x[..., :-1, :]
        dy = lambda x: x[..., :, 1:] - x[..., :, :-1]
        gx = (dx(a) - dx(b)).abs().mean()
        gy = (dy(a) - dy(b)).abs().mean()
        return torch.nan_to_num(gx + gy, 0.0)

    def _mag(self, x):
        # FFT in fp32 with autocast disabled to avoid fp16 NaNs
        with torch.cuda.amp.autocast(enabled=False):
            X = torch.fft.fft2(x.float(), norm='ortho')
            X = torch.fft.fftshift(X, dim=(-2, -1))
            mag = X.abs()
        # mean over channels -> (B,H,W)
        return mag.mean(dim=1)

    def _spectrum_radial_l1(self, pred, target):
        B, C, H, W = pred.shape
        rb = self._radial_bins(H, W, pred.device)  # (H,W) long
        n_bins = int(rb.max().item()) + 1
        rb_flat = rb.view(-1)  # (HW,)

        Mp = self._mag(pred)  # (B,H,W), fp32, fft-safe
        Mt = self._mag(target)  # (B,H,W)
        MpF = Mp.view(B, -1)  # (B,HW)
        MtF = Mt.view(B, -1)  # (B,HW)

        # Differentiable bin sums using scatter_add
        idx = rb_flat.unsqueeze(0).expand(B, -1)  # (B,HW)
        sums_p = torch.zeros(B, n_bins, device=pred.device, dtype=MpF.dtype)
        sums_t = torch.zeros(B, n_bins, device=pred.device, dtype=MtF.dtype)
        sums_p.scatter_add_(1, idx, MpF)  # (B,n_bins)
        sums_t.scatter_add_(1, idx, MtF)

        # Bin counts (no grad path; rb has no grad)
        counts = torch.bincount(rb_flat, minlength=n_bins).clamp_min(1).to(MpF.dtype)

        means_p = sums_p / counts  # (B,n_bins)
        means_t = sums_t / counts

        prof_p = torch.nan_to_num(means_p.mean(dim=0), 0.0)
        prof_t = torch.nan_to_num(means_t.mean(dim=0), 0.0)
        return (prof_p - prof_t).abs().mean()

    def forward(self, pred, target):
        # Sanitize inputs early to stop propagation of NaNs/Infs
        pred = torch.nan_to_num(pred, nan=0.0, posinf=1e4, neginf=-1e4)
        target = torch.nan_to_num(target, nan=0.0, posinf=1e4, neginf=-1e4)

        L1   = self.l1_loss(pred, target)
        Spec = self._spectrum_radial_l1(pred, target)
        Grad = self._grad_l1(pred, target)

        a, b, c = self.factors
        loss = a * L1 + b * Spec + c * Grad
        return torch.nan_to_num(loss, 0.0)
