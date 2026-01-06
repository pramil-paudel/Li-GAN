from math import exp
import torch
import torch.nn as nn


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


class CombinedLossNew(nn.Module):
    def __init__(self, factors=(0.9, 0.05, 0.05)):
        """
        factors: weights for (MSE, L1, SSIM)
        Designed for images in [-1, 1]. If you use [0, 1], set data_range=1.0 below.
        """
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.factors = factors

    def forward(self, input_img, target_img):
        # --- pixel losses on the raw tensors (no clamp) ---
        mse = self.mse(input_img, target_img)
        l1 = self.l1(input_img, target_img)

        # --- SSIM on a clamped copy with correct data_range ---
        # assume tensors are in [-1,1] -> data_range = 2.0
        inp = input_img.clamp(-1.0, 1.0)
        tgt = target_img.clamp(-1.0, 1.0)

        # If your ssim() accepts data_range, pass it; otherwise call as before.
        try:
            ssim_val = ssim(inp, tgt, data_range=2.0)  # returns ↑ better = closer to 1
        except TypeError:
            ssim_val = ssim(inp, tgt)  # fallback for older signature

        ssim_loss = 1.0 - ssim_val

        # --- weighted sum ---
        w_mse, w_l1, w_ssim = self.factors
        total = w_mse * mse + w_l1 * l1 + w_ssim * ssim_loss
        return total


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

        L1 = self.l1_loss(pred, target)
        Spec = self._spectrum_radial_l1(pred, target)
        Grad = self._grad_l1(pred, target)

        a, b, c = self.factors
        loss = a * L1 + b * Spec + c * Grad
        return torch.nan_to_num(loss, 0.0)


import torch
import torch.nn.functional as F

EPS = 1e-8


def _normalize_per_sample(x):
    # zero-mean, unit-std per image (channel-wise)
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True) + EPS
    return (x - mean) / std


def _sobel_grad(x):
    # x: [B,C,H,W] in [0,1]
    kx = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=x.dtype, device=x.device)
    ky = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=x.dtype, device=x.device)
    kx = kx.repeat(x.size(1), 1, 1, 1)  # depthwise
    ky = ky.repeat(x.size(1), 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=x.size(1))
    gy = F.conv2d(x, ky, padding=1, groups=x.size(1))
    return torch.sqrt(gx * gx + gy * gy + EPS)


def _fft_mag(x):
    # x: [B,C,H,W] -> magnitude spectrum (log)
    X = torch.fft.rfft2(x, norm="ortho")
    mag = torch.abs(X) + EPS
    return torch.log(mag)


def _radial_weights(h, w, device):
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w // 2 + 1, device=device), indexing='ij')
    rr = torch.sqrt((yy - h / 2) ** 2 + (xx - w / 4 - 0.5) ** 2)  # crude radius on rfft grid
    rr = rr / rr.max()
    # emphasize mid–high freq; keep low-freq lightweight but nonzero
    return 0.2 + 0.8 * rr


def loss_R_collapse_resistant(pred, target):
    # 0) clamp (safety)
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    # 1) plain pixel loss to keep alignment
    l_pix = F.l1_loss(pred, target)

    # 2) scale-invariant (normalized) loss to prevent mean collapse
    l_nmse = F.mse_loss(_normalize_per_sample(pred), _normalize_per_sample(target))

    # 3) edge/gradient consistency (crucial for structure)
    l_grad = F.l1_loss(_sobel_grad(pred), _sobel_grad(target))

    # 4) frequency-domain loss with radial emphasis on mid/high freq
    B, C, H, W = pred.shape
    Wmask = _radial_weights(H, W, pred.device)  # [H, W//2+1]
    # broadcast to [B,C,H,W//2+1]
    Wmask = Wmask.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
    l_freq = ((torch.abs(_fft_mag(pred) - _fft_mag(target))) * Wmask).mean()

    # 5) variance floor: penalize near-constant outputs
    # encourage each sample’s std >= tau (choose tiny, e.g., 0.08)
    tau = 0.08
    std_pred = pred.flatten(1).std(dim=1)  # [B]
    l_var = F.relu(tau - std_pred).mean()

    # weights (start conservative; you can tune later)
    return 0.40 * l_pix + 0.20 * l_nmse + 0.30 * l_grad + 0.08 * l_freq + 0.02 * l_var


def _to_m11(x01):  # [0,1] -> [-1,1]
    return x01.mul(2).sub(1)


def working_loss_R_simple(rev_secret_m11, lensless01, covers01, w_neg=0.2, margin=0.15):
    """
    rev_secret_m11 : (B,3,64,64) in [-1,1]  (tanh output)
    lensless01     : (B,3,64,64) in [0,1]
    covers01       : (B,3,128,128) in [0,1]
    """
    lensless_m11 = lensless01.mul(2).sub(1)
    cover64_m11 = F.interpolate(covers01, (64, 64), mode='area').mul(2).sub(1)

    # match lensless
    l_pos = F.mse_loss(rev_secret_m11, lensless_m11)

    # be different from cover (bounded & stable)
    mse_to_cover = F.mse_loss(rev_secret_m11, cover64_m11)
    l_sep = F.relu(margin - mse_to_cover)
    return l_pos + w_neg * l_sep


def loss_R_simple(rev_secret_m11, lensless01, covers01, w_neg=0.2, margin=0.15):
    lensless_m11 = lensless01.mul(2).sub(1)
    cover64_m11 = F.interpolate(covers01, (64, 64), mode='area').mul(2).sub(1)

    # Attraction to lensless (main objective)
    l_pos = F.mse_loss(rev_secret_m11, lensless_m11)

    # Repulsion ONLY if mistakenly heading toward cover
    mse_to_cover = F.mse_loss(rev_secret_m11, cover64_m11)
    l_sep = torch.where(
        l_pos > mse_to_cover,
        F.relu(margin - mse_to_cover),
        torch.zeros_like(l_pos)
    )

    return l_pos + w_neg * l_sep

def loss_R_better(rev_secret_m11, lensless01, cover01, w_neg=0.05, margin=0.06):
    lensless_m11 = lensless01.mul(2).sub(1)

    cover64_m11 = F.interpolate(cover01, size=rev_secret_m11.shape[-2:], mode="bicubic", align_corners=False)
    cover64_m11 = cover64_m11.mul(2).sub(1)

    l_pos = F.mse_loss(rev_secret_m11, lensless_m11)

    mse_to_cover = F.mse_loss(rev_secret_m11, cover64_m11)
    l_sep = F.relu(margin - mse_to_cover)   # only active if rev_secret too similar to cover

    return l_pos + w_neg * l_sep


def loss_R_simple_three(rev_secret_m11, lensless01, covers01, w_neg=0.2, margin=0.15):
    # convert to same range
    lensless_m11 = lensless01.mul(2).sub(1)
    cover64_m11 = F.interpolate(covers01, (64, 64), mode='bicubic', align_corners=False).mul(2).sub(1)

    # main loss: pull rev_secret toward lensless
    l_pos = F.mse_loss(rev_secret_m11, lensless_m11)

    # separation: only when prediction drifts too close to cover
    mse_to_cover = F.mse_loss(rev_secret_m11, cover64_m11)
    l_sep = F.relu((l_pos - mse_to_cover) + margin)  # simpler, smoother hinge

    # combine
    return l_pos + w_neg * l_sep


def loss_R_simple_two(rev_secret_m11, lensless01, covers01, w_neg=0.2, margin=0.15):
    """
    rev_secret_m11: (B,3,128,128) in [-1,1]
    lensless01    : (B,3,128,128) in [0,1]
    covers01      : (B,3,128,128) in [0,1]   (container/cover reference)
    """
    # Convert to [-1,1]
    lensless_m11 = lensless01.mul(2).sub(1)
    cover_m11 = covers01.mul(2).sub(1)

    # Safety: if anything arrives mismatched, align to rev_secret size
    H, W = rev_secret_m11.shape[-2:]
    if lensless_m11.shape[-2:] != (H, W):
        lensless_m11 = F.interpolate(lensless_m11, size=(H, W), mode="bicubic", align_corners=False)
    if cover_m11.shape[-2:] != (H, W):
        cover_m11 = F.interpolate(cover_m11, size=(H, W), mode="bicubic", align_corners=False)

    # main loss: pull rev_secret toward lensless
    l_pos = F.mse_loss(rev_secret_m11, lensless_m11)

    # separation: only when prediction drifts too close to cover
    mse_to_cover = F.mse_loss(rev_secret_m11, cover_m11)
    l_sep = F.relu((l_pos - mse_to_cover) + margin)

    return l_pos + w_neg * l_sep
