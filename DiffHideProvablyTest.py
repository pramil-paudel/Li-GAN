#!/usr/bin/env python3
"""
test_stego.py
=============

Standalone test script for the Swin-Stego lensless pipeline.
All paths hardcoded — just run: python test_stego.py

Outputs:
  {OUT_DIR}/
    sample_000/ … sample_004/          — 8 images each
    summary_grid.png                   — visual grid with per-sample metrics
    test_metrics_per_sample.csv        — per-sample PSNR/SSIM/RMSE/LPIPS
    test_aggregate_metrics.csv         — averaged over full test set
    distributional_analysis/
      fig_rgb_hist_overlap.{png,pdf}   — IEEE single-col standalone
      fig_residual_hist.{png,pdf}
      fig_fft_phase_hist.{png,pdf}
      fig_combined_distributional.{png,pdf}  — IEEE double-col 3-panel
      distributional_metrics.csv       — D_KL, D_JS, D_HPF, D_FFT-phase
      distributional_metrics.tex       — copy-paste LaTeX table rows
"""

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

import lensless.lenslessThree as lenslessConverter
from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128
from stego.SwinRevealNew128 import RevealNet128
from stego.custom_loss import CombinedLossNew, loss_R_simple_two

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    from pytorch_msssim import ssim as msssim_ssim
    SSIM_AVAILABLE = True
except ImportError:
    msssim_ssim = None
    SSIM_AVAILABLE = False


# ══════════════════════════════════════════════════════════
#  CONFIG — edit these paths as needed
# ══════════════════════════════════════════════════════════
DATA_ROOT       = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"
CKPT_DIR        = "/home/p522p287/scratch/CODE/Li-GAN/training/imageNet_stego_v1/checkPoints"
OUT_DIR         = "/home/p522p287/scratch/CODE/Li-GAN/training/imageNet_stego_v1/output/div2konImageNetTrained"
BATCH_SIZE      = 4
NUM_SAVE        = 5        # number of individual samples to save
NUM_WORKERS     = 0
IMAGE_SIZE      = 128
BETA            = 0.50
DEVICE          = "auto"   # "auto", "cuda", or "cpu"
# ══════════════════════════════════════════════════════════

# ---- Distributional analysis ----
DIST_OUT_DIR = os.path.join(OUT_DIR, "distributional_analysis")

RGB_BINS = np.linspace(0.0, 1.0, 257)
RESIDUAL_BINS = np.linspace(-0.10, 0.10, 201)
PHASE_BINS = np.linspace(-np.pi, np.pi, 181)
EPS = 1e-12

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SECRET_SIZE = (128, 128)

HNET_CFG = dict(
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0,
    drop=0.0, attn_drop=0.0, drop_path=0.02,
    use_film=True, pad=0, res_scale=0.38,
    secret_inject_gain=0.95, no_clamp_train=True,
)

RNET_CFG = dict(
    embed_dim=128, depth=8, num_heads=8,
    window_size=8, mlp_ratio=4.0, scale_hpf=0.55,
)


# ══════════════════════════════════════════════════════════
#  Publication-quality matplotlib (IEEE / Tier-1)
# ══════════════════════════════════════════════════════════
def set_pub_style():
    """One-shot rcParams for IEEE-format figures."""
    mpl.rcParams.update({
        # --- Font ---
        "font.family":         "serif",
        "font.serif":          ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":           9,
        "axes.titlesize":      10,
        "axes.labelsize":      9,
        "xtick.labelsize":     8,
        "ytick.labelsize":     8,
        "legend.fontsize":     8,
        # --- Lines ---
        "lines.linewidth":     1.2,
        "lines.markersize":    4,
        # --- Axes ---
        "axes.linewidth":      0.6,
        "axes.grid":           False,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        # --- Ticks ---
        "xtick.direction":     "in",
        "ytick.direction":     "in",
        "xtick.major.width":   0.6,
        "ytick.major.width":   0.6,
        "xtick.major.size":    3,
        "ytick.major.size":    3,
        # --- Figure / save ---
        "figure.dpi":          150,
        "savefig.dpi":         600,
        "savefig.bbox":        "tight",
        "savefig.pad_inches":  0.02,
        # --- Legend ---
        "legend.frameon":      False,
        "legend.borderpad":    0.3,
        "legend.handlelength": 1.5,
        # --- Math ---
        "mathtext.fontset":    "stix",
    })


# IEEE column widths (inches)
_COL1 = 3.5    # single column
_COL2 = 7.16   # double column

# Colourblind-safe palette
_C_R   = "#D6604D"   # muted red
_C_G   = "#4DAF4A"   # green
_C_B   = "#377EB8"   # blue
_C_BAR = "#4393C3"   # steel blue for bar charts


# ──────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────
def get_device():
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


def to_01(x):
    return x.clamp(-1, 1).add(1).mul(0.5)


def _resize(x, size=(128, 128)):
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def _make_transform(img_size):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def list_images_recursive(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def tensor_to_numpy_img(t, auto_norm=False):
    t = t.detach().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3):
        t = t.permute(1, 2, 0)
    a = t.numpy().astype(np.float32)
    if auto_norm:
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    elif a.min() < -0.05:
        a = a * 0.5 + 0.5
    return np.clip(a, 0, 1)


def save_tensor_as_image(t, path, auto_norm=False):
    arr = tensor_to_numpy_img(t, auto_norm=auto_norm)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    img.save(path)


# ──────────────────────────────────────────────────────────
#  Metrics  (PSNR, SSIM, RMSE, LPIPS)
# ──────────────────────────────────────────────────────────
_lpips_net = None

def get_lpips_fn(device):
    global _lpips_net
    if not LPIPS_AVAILABLE:
        return None
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _lpips_net


def batch_psnr(pred, target):
    """Returns per-sample PSNR tensor of shape (B,)."""
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + 1e-10)


def batch_rmse(pred, target):
    """Returns per-sample RMSE tensor of shape (B,)."""
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    return torch.sqrt(mse + 1e-10)


def batch_ssim(pred, target):
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    if SSIM_AVAILABLE and msssim_ssim is not None:
        try:
            return float(msssim_ssim(pred, target, data_range=1.0, size_average=True))
        except Exception:
            pass
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_x = pred.mean(dim=(2, 3), keepdim=True)
    mu_y = target.mean(dim=(2, 3), keepdim=True)
    sigma_x = ((pred - mu_x) ** 2).mean(dim=(2, 3), keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=(2, 3), keepdim=True)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=(2, 3), keepdim=True)
    ssim_val = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2) + 1e-10
    )
    return float(ssim_val.mean())


def batch_lpips(pred, target, device):
    fn = get_lpips_fn(device)
    if fn is None:
        return 0.0
    pred_m11 = pred.clamp(0, 1).mul(2).sub(1)
    target_m11 = target.clamp(0, 1).mul(2).sub(1)
    with torch.no_grad():
        score = fn(pred_m11, target_m11)
    return score.mean().item()


# ──────────────────────────────────────────────────────────
#  Distributional analysis
# ──────────────────────────────────────────────────────────
def normalize_hist(h):
    h = h.astype(np.float64) + EPS
    return h / h.sum()


def kl_divergence(p, q):
    p = normalize_hist(p)
    q = normalize_hist(q)
    return float(np.sum(p * np.log(p / q)))


def js_divergence(p, q):
    p = normalize_hist(p)
    q = normalize_hist(q)
    m = 0.5 * (p + q)
    return float(
        0.5 * np.sum(p * np.log(p / m)) +
        0.5 * np.sum(q * np.log(q / m))
    )


def high_pass_batch(x):
    """x: NCHW tensor in [0,1].  Returns grayscale Laplacian."""
    weights = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)
    kernel = torch.tensor(
        [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        device=x.device, dtype=x.dtype,
    ).view(1, 1, 3, 3)
    return F.conv2d(gray, kernel, padding=1)


def init_dist_stats():
    return {
        "cover_rgb": [np.zeros(len(RGB_BINS) - 1, dtype=np.float64) for _ in range(3)],
        "cont_rgb":  [np.zeros(len(RGB_BINS) - 1, dtype=np.float64) for _ in range(3)],
        "residual":  np.zeros(len(RESIDUAL_BINS) - 1, dtype=np.float64),
        "phase":     np.zeros(len(PHASE_BINS) - 1, dtype=np.float64),
        "hpf_sum":   0.0,
        "hpf_count": 0,
        "phase_abs_sum": 0.0,
        "phase_count": 0,
    }


def update_dist_stats(stats, cover_01, container_01):
    cover_np = cover_01.detach().cpu().numpy()
    cont_np = container_01.detach().cpu().numpy()

    # NCHW -> NHWC
    cover_np = np.transpose(cover_np, (0, 2, 3, 1))
    cont_np = np.transpose(cont_np, (0, 2, 3, 1))

    # RGB histogram overlap
    for ch in range(3):
        stats["cover_rgb"][ch] += np.histogram(cover_np[..., ch].ravel(), bins=RGB_BINS)[0]
        stats["cont_rgb"][ch]  += np.histogram(cont_np[..., ch].ravel(), bins=RGB_BINS)[0]

    # Residual histogram: delta = S - C
    delta = cont_np - cover_np
    stats["residual"] += np.histogram(delta.ravel(), bins=RESIDUAL_BINS)[0]

    # High-pass residual difference
    hpf_c = high_pass_batch(cover_01)
    hpf_s = high_pass_batch(container_01)
    hpf_diff = torch.abs(hpf_s - hpf_c)
    stats["hpf_sum"] += float(hpf_diff.sum().item())
    stats["hpf_count"] += int(hpf_diff.numel())

    # FFT phase difference
    Fc = torch.fft.fft2(cover_01, dim=(-2, -1))
    Fs = torch.fft.fft2(container_01, dim=(-2, -1))
    phi_c = torch.angle(Fc)
    phi_s = torch.angle(Fs)
    dphi = torch.atan2(torch.sin(phi_s - phi_c), torch.cos(phi_s - phi_c))
    dphi_abs = torch.abs(dphi)
    stats["phase_abs_sum"] += float(dphi_abs.sum().item())
    stats["phase_count"] += int(dphi_abs.numel())
    stats["phase"] += np.histogram(dphi.detach().cpu().numpy().ravel(), bins=PHASE_BINS)[0]


def compute_dist_metrics(stats):
    cover_rgb_total = stats["cover_rgb"][0] + stats["cover_rgb"][1] + stats["cover_rgb"][2]
    cont_rgb_total = stats["cont_rgb"][0] + stats["cont_rgb"][1] + stats["cont_rgb"][2]
    d_kl = kl_divergence(cover_rgb_total, cont_rgb_total)
    d_js = js_divergence(cover_rgb_total, cont_rgb_total)
    d_hpf = stats["hpf_sum"] / max(stats["hpf_count"], 1)
    d_phase = stats["phase_abs_sum"] / max(stats["phase_count"], 1)
    return d_kl, d_js, d_hpf, d_phase


# ──────────────────────────────────────────────────────────
#  Save distributional metrics  (CSV + LaTeX)
# ──────────────────────────────────────────────────────────
def save_dist_metrics_csv(d_kl, d_js, d_hpf, d_phase, agg, out_dir):
    """
    Writes:
      distributional_metrics.csv   — raw numbers
      distributional_metrics.tex   — copy-paste LaTeX table rows
    """
    os.makedirs(out_dir, exist_ok=True)

    # ---- CSV ----
    csv_path = os.path.join(out_dir, "distributional_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Value"])
        w.writerow(["D_KL (RGB)",   f"{d_kl:.8e}"])
        w.writerow(["D_JS (RGB)",   f"{d_js:.8e}"])
        w.writerow(["D_HPF",        f"{d_hpf:.8e}"])
        w.writerow(["D_FFT_phase",  f"{d_phase:.8e}"])

    # ---- LaTeX ----
    tex_path = os.path.join(out_dir, "distributional_metrics.tex")
    with open(tex_path, "w") as f:
        f.write("%% Auto-generated — paste directly into your paper\n\n")
        f.write("%% ---- Quality metrics row ----\n")
        f.write("%% Columns: Dataset & PSNR$\\uparrow$ & SSIM$\\uparrow$ & RMSE$\\downarrow$ & LPIPS$\\downarrow$ \\\\\n")
        f.write(
            f"MS-COCO "
            f"& {agg['psnr_cover']:.2f} "
            f"& {agg['ssim_cover']:.4f} "
            f"& {agg['rmse_cover']:.5f} "
            f"& {agg['lpips_cover']:.4f} \\\\\n\n"
        )
        f.write("%% ---- Distributional metrics row ----\n")
        f.write("%% Columns: Dataset & $D_{\\mathrm{KL}}$ & $D_{\\mathrm{JS}}$ & $D_{\\mathrm{HPF}}$ & $D_{\\phi}$ \\\\\n")
        f.write(
            f"MS-COCO "
            f"& {d_kl:.4e} "
            f"& {d_js:.4e} "
            f"& {d_hpf:.4e} "
            f"& {d_phase:.4e} \\\\\n"
        )

    return csv_path, tex_path


# ──────────────────────────────────────────────────────────
#  Publication-quality distributional plots
# ──────────────────────────────────────────────────────────
def save_distributional_plots(stats, out_dir):
    set_pub_style()
    os.makedirs(out_dir, exist_ok=True)

    rgb_centers      = 0.5 * (RGB_BINS[:-1] + RGB_BINS[1:])
    residual_centers = 0.5 * (RESIDUAL_BINS[:-1] + RESIDUAL_BINS[1:])
    phase_centers    = 0.5 * (PHASE_BINS[:-1] + PHASE_BINS[1:])

    cover_rgb = [normalize_hist(h) for h in stats["cover_rgb"]]
    cont_rgb  = [normalize_hist(h) for h in stats["cont_rgb"]]
    residual_hist = normalize_hist(stats["residual"])
    phase_hist    = normalize_hist(stats["phase"])

    ch_colors = [_C_R, _C_G, _C_B]
    ch_labels = ["R", "G", "B"]

    # ── (a) RGB histogram overlap — standalone ──
    fig, ax = plt.subplots(figsize=(_COL1, 2.4))
    for ch in range(3):
        ax.plot(rgb_centers, cover_rgb[ch], color=ch_colors[ch],
                linestyle="-", label=f"Cover {ch_labels[ch]}")
        ax.plot(rgb_centers, cont_rgb[ch], color=ch_colors[ch],
                linestyle="--", label=f"Container {ch_labels[ch]}")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.legend(ncol=2, loc="upper right")
    fig.savefig(os.path.join(out_dir, "fig_rgb_hist_overlap.png"))
    fig.savefig(os.path.join(out_dir, "fig_rgb_hist_overlap.pdf"))
    plt.close(fig)

    # ── (b) Residual histogram — standalone ──
    fig, ax = plt.subplots(figsize=(_COL1, 2.4))
    bw = residual_centers[1] - residual_centers[0]
    ax.bar(residual_centers, residual_hist, width=bw, color=_C_BAR, edgecolor="none")
    ax.axvline(0, color="#888888", linewidth=0.7, linestyle="--", label=r"$\delta=0$")
    ax.set_xlabel(r"Residual $\delta = S - C$")
    ax.set_ylabel("Density")
    ax.set_xlim(RESIDUAL_BINS[0], RESIDUAL_BINS[-1])
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(out_dir, "fig_residual_hist.png"))
    fig.savefig(os.path.join(out_dir, "fig_residual_hist.pdf"))
    plt.close(fig)

    # ── (c) FFT phase difference — standalone ──
    fig, ax = plt.subplots(figsize=(_COL1, 2.4))
    bw = phase_centers[1] - phase_centers[0]
    ax.bar(phase_centers, phase_hist, width=bw, color=_C_BAR, edgecolor="none")
    ax.axvline(0, color="#888888", linewidth=0.7, linestyle="--", label=r"$\Delta\phi=0$")
    ax.set_xlabel("Phase difference (rad)")
    ax.set_ylabel("Density")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(out_dir, "fig_fft_phase_hist.png"))
    fig.savefig(os.path.join(out_dir, "fig_fft_phase_hist.pdf"))
    plt.close(fig)

    # ── Combined 3-panel (double-column width) ──
    fig, axes = plt.subplots(1, 3, figsize=(_COL2, 2.3))

    # Panel (a)
    ax = axes[0]
    for ch in range(3):
        ax.plot(rgb_centers, cover_rgb[ch], color=ch_colors[ch],
                linestyle="-", label=f"Cover {ch_labels[ch]}")
        ax.plot(rgb_centers, cont_rgb[ch], color=ch_colors[ch],
                linestyle="--", label=f"Cont. {ch_labels[ch]}")
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.set_title("(a) RGB histogram overlap", fontsize=9)
    ax.legend(ncol=2, fontsize=6, loc="upper right")

    # Panel (b)
    ax = axes[1]
    bw = residual_centers[1] - residual_centers[0]
    ax.bar(residual_centers, residual_hist, width=bw, color=_C_BAR, edgecolor="none")
    ax.axvline(0, color="#888888", linewidth=0.7, linestyle="--")
    ax.set_xlabel(r"Residual $\delta = S - C$")
    ax.set_ylabel("Density")
    ax.set_xlim(RESIDUAL_BINS[0], RESIDUAL_BINS[-1])
    ax.set_title(r"(b) Residual histogram", fontsize=9)

    # Panel (c)
    ax = axes[2]
    bw = phase_centers[1] - phase_centers[0]
    ax.bar(phase_centers, phase_hist, width=bw, color=_C_BAR, edgecolor="none")
    ax.axvline(0, color="#888888", linewidth=0.7, linestyle="--")
    ax.set_xlabel("Phase difference (rad)")
    ax.set_ylabel("Density")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\frac{\pi}{2}$", r"$0$", r"$\frac{\pi}{2}$", r"$\pi$"])
    ax.set_title("(c) FFT phase difference", fontsize=9)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(out_dir, "fig_combined_distributional.png"))
    fig.savefig(os.path.join(out_dir, "fig_combined_distributional.pdf"))
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────────────────
class LenslessNPYSecretDataset(Dataset):
    def __init__(self, lensless_root, gt_secret_root, secret_size=128):
        self.lensless_root = Path(lensless_root)
        self.gt_secret_root = Path(gt_secret_root)

        self.npy_files = sorted(self.lensless_root.rglob("*.npy"))
        if len(self.npy_files) == 0:
            raise RuntimeError(f"No .npy files found in: {self.lensless_root}")

        self.gt_transform = _make_transform(secret_size)
        self.gt_map = {}
        for p in list_images_recursive(self.gt_secret_root):
            rel_key = str(p.relative_to(self.gt_secret_root).with_suffix(""))
            self.gt_map[rel_key] = p

    def __len__(self):
        return len(self.npy_files)

    def __getitem__(self, idx):
        npy_path = self.npy_files[idx]
        arr = np.load(npy_path, allow_pickle=False)
        lensless = torch.from_numpy(arr).float()
        if lensless.ndim == 3 and lensless.shape[-1] == 3 and lensless.shape[0] != 3:
            lensless = lensless.permute(2, 0, 1).contiguous()

        rel_key = str(npy_path.relative_to(self.lensless_root).with_suffix(""))
        gt_path = self.gt_map.get(rel_key, None)
        if gt_path is None:
            raise FileNotFoundError(
                f"No matching GT for: {npy_path}\n  key: {rel_key}\n  GT root: {self.gt_secret_root}"
            )
        gt_img = Image.open(gt_path).convert("RGB")
        gt_secret = self.gt_transform(gt_img)
        return lensless, gt_secret


# ──────────────────────────────────────────────────────────
#  Forward
# ──────────────────────────────────────────────────────────
def forward_h_r(Hnet, Rnet, covers, lensless, device):
    if lensless.shape[-2:] != SECRET_SIZE:
        lensless = _resize(lensless, size=SECRET_SIZE)

    covers_m11 = covers.clamp(0, 1).mul(2).sub(1)
    secrets_m11 = lensless.clamp(0, 1).mul(2).sub(1)

    container = Hnet(covers_m11, secrets_m11)
    rev_secret = Rnet(container)
    if isinstance(rev_secret, tuple):
        rev_secret = rev_secret[0]

    return container, rev_secret


# ──────────────────────────────────────────────────────────
#  Save individual samples
# ──────────────────────────────────────────────────────────
def save_individual_sample(idx, cover, container, secret_lensless, rev_secret,
                           partial_rec, gt_secret, gt_partial, diff, out_dir):
    sample_dir = os.path.join(out_dir, f"sample_{idx:03d}")
    os.makedirs(sample_dir, exist_ok=True)

    save_tensor_as_image(cover, os.path.join(sample_dir, "1_cover.png"))
    save_tensor_as_image(container, os.path.join(sample_dir, "2_container.png"))
    save_tensor_as_image(gt_secret, os.path.join(sample_dir, "3_gt_secret.png"))
    save_tensor_as_image(secret_lensless, os.path.join(sample_dir, "4_secret_lensless.png"))
    save_tensor_as_image(rev_secret, os.path.join(sample_dir, "5_recovered_lensless.png"))

    if partial_rec is not None:
        save_tensor_as_image(partial_rec, os.path.join(sample_dir, "6_recon_from_recovered.png"))
    if gt_partial is not None:
        save_tensor_as_image(gt_partial, os.path.join(sample_dir, "7_recon_from_gt_lensless.png"))

    save_tensor_as_image(diff, os.path.join(sample_dir, "8_diff_container_cover.png"), auto_norm=True)


# ──────────────────────────────────────────────────────────
#  Summary grid
# ──────────────────────────────────────────────────────────
def save_summary_grid(covers, containers, secret_lensless, rev_secrets,
                      partial_recs, gt_secrets, gt_partials, diffs,
                      metrics_list, save_path, n=5):
    n = min(n, covers.size(0))

    row_data = [
        ("Cover",                covers),
        ("Container",            containers),
        ("GT Secret",            gt_secrets),
        ("Secret Lensless",      secret_lensless),
        ("Recovered Lensless",   rev_secrets),
        ("Recon (Recovered)",    partial_recs),
        ("Recon (GT Lensless)",  gt_partials),
        ("Diff (Cont - Cover)",  diffs),
    ]

    rows = [(name, data) for name, data in row_data if data is not None]
    auto_norms = [name.startswith("Diff") for name, _ in rows]

    num_rows = len(rows)
    fig, axes = plt.subplots(num_rows, n, figsize=(4 * n, 3 * num_rows), dpi=100)
    if num_rows == 1:
        axes = axes[np.newaxis, :]
    if n == 1:
        axes = axes[:, np.newaxis]

    for i, ((name, data), anorm) in enumerate(zip(rows, auto_norms)):
        for j in range(n):
            axes[i, j].axis("off")
            axes[i, j].imshow(tensor_to_numpy_img(data[j], auto_norm=anorm))
            if i == 0:
                axes[i, j].set_title(f"#{j + 1}", fontsize=11)

        axes[i, 0].annotate(
            name, xy=(0, 0.5), xytext=(-35, 0),
            xycoords="axes fraction", textcoords="offset points",
            ha="right", va="center", fontsize=10, fontweight="bold",
        )

    if metrics_list:
        for j in range(min(n, len(metrics_list))):
            m = metrics_list[j]
            txt = (
                f"PSNR: {m['psnr_cover']:.2f} dB\n"
                f"SSIM: {m['ssim_cover']:.4f}\n"
                f"RMSE: {m['rmse_cover']:.5f}"
            )
            axes[-1, j].text(
                0.5, -0.25, txt, ha="center", va="top",
                fontsize=9, transform=axes[-1, j].transAxes,
            )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────
def main():
    device = get_device()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Stego Lensless — Test Evaluation")
    print("=" * 70)
    print(f"Data:       {DATA_ROOT}")
    print(f"Checkpoint: {CKPT_DIR}")
    print(f"Output:     {OUT_DIR}")
    print(f"Device:     {device}")
    print(f"Num save:   {NUM_SAVE}")
    print("=" * 70)

    # ── Load models ──
    print("\nLoading networks...")
    Hnet = SwinHidingNet6Ch_Secret128(**HNET_CFG).to(device)
    Rnet = RevealNet128(**RNET_CFG).to(device)

    h_path = os.path.join(CKPT_DIR, "netH.pth")
    r_path = os.path.join(CKPT_DIR, "netR.pth")

    Hnet.load_state_dict(torch.load(h_path, map_location="cpu"), strict=False)
    Rnet.load_state_dict(torch.load(r_path, map_location="cpu"))
    print(f"  Loaded Hnet from {h_path}")
    print(f"  Loaded Rnet from {r_path}")

    Hnet.eval()
    Rnet.eval()

    # ── Load test data ──
    print("\nLoading test data...")
    cover_ds = datasets.ImageFolder(
        os.path.join(DATA_ROOT, "test_cover"),
        transform=_make_transform(IMAGE_SIZE),
    )
    secret_ds = LenslessNPYSecretDataset(
        lensless_root=os.path.join(DATA_ROOT, "test_secret_lensless"),
        gt_secret_root=os.path.join(DATA_ROOT, "test_secret"),
        secret_size=IMAGE_SIZE,
    )

    n = min(len(cover_ds), len(secret_ds))
    cover_ds = Subset(cover_ds, list(range(n)))
    secret_ds = Subset(secret_ds, list(range(n)))

    cover_loader = DataLoader(cover_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    secret_loader = DataLoader(secret_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print(f"  Test samples: {n}")

    # ── Run inference ──
    print("\nRunning inference...")
    all_metrics = []
    saved_count = 0

    grid_covers = []
    grid_containers = []
    grid_lensless = []
    grid_rev = []
    grid_partial = []
    grid_gt = []
    grid_gt_partial = []
    grid_diffs = []
    grid_metrics = []

    # Weighted accumulators (sample-level, not batch-mean)
    total_samples = 0
    sum_psnr_cover  = 0.0
    sum_psnr_secret = 0.0
    sum_rmse_cover  = 0.0
    sum_rmse_secret = 0.0
    sum_ssim_cover  = 0.0
    sum_ssim_secret = 0.0
    sum_lpips_cover = 0.0

    # Distributional statistics
    dist_stats = init_dist_stats()

    with torch.no_grad():
        for batch_idx, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
            lensless_secret = sb[0].to(device, non_blocking=True)
            gt_secret = sb[1].to(device, non_blocking=True) if len(sb) > 1 else None

            container, rev_secret = forward_h_r(Hnet, Rnet, covers, lensless_secret, device)

            cover_01 = covers.clamp(0, 1)
            container_01 = to_01(container)
            lensless_01 = lensless_secret.clamp(0, 1)
            rev_01 = to_01(rev_secret)
            diff = container_01 - cover_01

            # Update distributional statistics
            update_dist_stats(dist_stats, cover_01, container_01)

            # Partial reconstructions
            try:
                partial_rec = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(rev_secret).to(device)
            except Exception as e:
                print(f"  [WARN] Recon from recovered failed: {e}")
                partial_rec = None

            try:
                gt_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lensless_secret).to(device)
            except Exception as e:
                print(f"  [WARN] Recon from GT lensless failed: {e}")
                gt_partial = None

            # Per-sample metrics (tensors of shape (B,))
            psnr_cov = batch_psnr(container_01, cover_01)
            psnr_sec = batch_psnr(rev_01, lensless_01)
            rmse_cov = batch_rmse(container_01, cover_01)
            rmse_sec = batch_rmse(rev_01, lensless_01)
            ssim_cov_val = batch_ssim(container_01, cover_01)
            ssim_sec_val = batch_ssim(rev_01, lensless_01)
            lpips_cov_val = batch_lpips(container_01, cover_01, device)

            bs = covers.size(0)

            # Accumulate for proper weighted average
            total_samples   += bs
            sum_psnr_cover  += psnr_cov.sum().item()
            sum_psnr_secret += psnr_sec.sum().item()
            sum_rmse_cover  += rmse_cov.sum().item()
            sum_rmse_secret += rmse_sec.sum().item()
            sum_ssim_cover  += ssim_cov_val * bs
            sum_ssim_secret += ssim_sec_val * bs
            sum_lpips_cover += lpips_cov_val * bs

            for k in range(bs):
                if saved_count >= NUM_SAVE:
                    break

                sample_metrics = {
                    "sample_id":   saved_count,
                    "psnr_cover":  psnr_cov[k].item(),
                    "psnr_secret": psnr_sec[k].item(),
                    "rmse_cover":  rmse_cov[k].item(),
                    "rmse_secret": rmse_sec[k].item(),
                    "ssim_cover":  ssim_cov_val,
                    "ssim_secret": ssim_sec_val,
                    "lpips_cover": lpips_cov_val,
                }
                all_metrics.append(sample_metrics)

                save_individual_sample(
                    idx=saved_count,
                    cover=cover_01[k],
                    container=container_01[k],
                    secret_lensless=lensless_01[k],
                    rev_secret=rev_01[k],
                    partial_rec=partial_rec[k] if partial_rec is not None else None,
                    gt_secret=gt_secret[k] if gt_secret is not None else None,
                    gt_partial=gt_partial[k] if gt_partial is not None else None,
                    diff=diff[k],
                    out_dir=OUT_DIR,
                )
                saved_count += 1

                grid_covers.append(cover_01[k])
                grid_containers.append(container_01[k])
                grid_lensless.append(lensless_01[k])
                grid_rev.append(rev_01[k])
                if partial_rec is not None:
                    grid_partial.append(partial_rec[k])
                if gt_secret is not None:
                    grid_gt.append(gt_secret[k])
                if gt_partial is not None:
                    grid_gt_partial.append(gt_partial[k])
                grid_diffs.append(diff[k])
                grid_metrics.append(sample_metrics)

            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1} done")

    # ── Compute weighted averages ──
    N = max(total_samples, 1)
    avg_psnr_cov  = sum_psnr_cover  / N
    avg_psnr_sec  = sum_psnr_secret / N
    avg_rmse_cov  = sum_rmse_cover  / N
    avg_rmse_sec  = sum_rmse_secret / N
    avg_ssim_cov  = sum_ssim_cover  / N
    avg_ssim_sec  = sum_ssim_secret / N
    avg_lpips_cov = sum_lpips_cover / N

    agg = {
        "psnr_cover":  avg_psnr_cov,
        "psnr_secret": avg_psnr_sec,
        "rmse_cover":  avg_rmse_cov,
        "rmse_secret": avg_rmse_sec,
        "ssim_cover":  avg_ssim_cov,
        "ssim_secret": avg_ssim_sec,
        "lpips_cover": avg_lpips_cov,
    }

    # ── Save summary grid ──
    n_grid = min(NUM_SAVE, len(grid_covers))
    if n_grid > 0:
        print(f"\nSaving summary grid ({n_grid} samples)...")
        save_summary_grid(
            covers=torch.stack(grid_covers[:n_grid]),
            containers=torch.stack(grid_containers[:n_grid]),
            secret_lensless=torch.stack(grid_lensless[:n_grid]),
            rev_secrets=torch.stack(grid_rev[:n_grid]),
            partial_recs=torch.stack(grid_partial[:n_grid]) if grid_partial else None,
            gt_secrets=torch.stack(grid_gt[:n_grid]) if grid_gt else None,
            gt_partials=torch.stack(grid_gt_partial[:n_grid]) if grid_gt_partial else None,
            diffs=torch.stack(grid_diffs[:n_grid]),
            metrics_list=grid_metrics[:n_grid],
            save_path=os.path.join(OUT_DIR, "summary_grid.png"),
            n=n_grid,
        )

    # ── Save per-sample metrics CSV ──
    csv_path = os.path.join(OUT_DIR, "test_metrics_per_sample.csv")
    if all_metrics:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_metrics[0].keys())
            writer.writeheader()
            writer.writerows(all_metrics)

    # ── Save aggregate metrics CSV ──
    agg_csv_path = os.path.join(OUT_DIR, "test_aggregate_metrics.csv")
    with open(agg_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Cover-Container", "Secret-Lensless"])
        w.writerow(["PSNR (dB)",   f"{avg_psnr_cov:.4f}",  f"{avg_psnr_sec:.4f}"])
        w.writerow(["SSIM",        f"{avg_ssim_cov:.6f}",   f"{avg_ssim_sec:.6f}"])
        w.writerow(["RMSE",        f"{avg_rmse_cov:.6f}",   f"{avg_rmse_sec:.6f}"])
        w.writerow(["LPIPS",       f"{avg_lpips_cov:.6f}",  "N/A"])
        w.writerow(["Num samples", f"{total_samples}",       f"{total_samples}"])

    # ── Save distributional plots + metrics ──
    save_distributional_plots(dist_stats, DIST_OUT_DIR)
    d_kl, d_js, d_hpf, d_phase = compute_dist_metrics(dist_stats)
    dist_csv, dist_tex = save_dist_metrics_csv(d_kl, d_js, d_hpf, d_phase, agg, DIST_OUT_DIR)

    # ── Print results ──
    print("\n" + "=" * 70)
    print(f"TEST RESULTS  ({total_samples} samples)")
    print("=" * 70)
    print(f"  {'Metric':<32} {'Cover-Container':>16} {'Secret-Lensless':>16}")
    print(f"  {'-'*32} {'-'*16} {'-'*16}")
    print(f"  {'PSNR (dB)':<32} {avg_psnr_cov:>16.2f} {avg_psnr_sec:>16.2f}")
    print(f"  {'SSIM':<32} {avg_ssim_cov:>16.4f} {avg_ssim_sec:>16.4f}")
    print(f"  {'RMSE':<32} {avg_rmse_cov:>16.5f} {avg_rmse_sec:>16.5f}")
    print(f"  {'LPIPS':<32} {avg_lpips_cov:>16.4f} {'N/A':>16}")
    print("=" * 70)

    print("\n  DISTRIBUTIONAL INDISTINGUISHABILITY")
    print("  " + "-" * 50)
    print(f"  {'D_KL (RGB)':<32} {d_kl:.6e}")
    print(f"  {'D_JS (RGB)':<32} {d_js:.6e}")
    print(f"  {'D_HPF':<32} {d_hpf:.6e}")
    print(f"  {'D_FFT-phase':<32} {d_phase:.6e}")
    print("  " + "-" * 50)

    print(f"\n  Output files:")
    print(f"    Samples:              {OUT_DIR}/sample_*/")
    print(f"    Summary grid:         {OUT_DIR}/summary_grid.png")
    print(f"    Per-sample metrics:   {csv_path}")
    print(f"    Aggregate metrics:    {agg_csv_path}")
    print(f"    Dist. metrics CSV:    {dist_csv}")
    print(f"    Dist. metrics LaTeX:  {dist_tex}")
    print(f"    Dist. plots:          {DIST_OUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()