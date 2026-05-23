#!/usr/bin/env python3
"""
test_stego.py
=============

Standalone test script for the Swin-Stego lensless pipeline.
All paths hardcoded — just run: python test_stego.py
"""

import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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
DATA_ROOT       = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/STEN_DATA_COCO_SUBSET/"
CKPT_DIR        = "/home/p522p287/scratch/CODE/Li-GAN/training/coco_swin_stego_v1/checkPoints"
OUT_DIR         = "/home/p522p287/scratch/CODE/Li-GAN/training/coco_swin_stego_v1/output/provably"
BATCH_SIZE      = 4
NUM_SAVE        = 5        # number of individual samples to save
NUM_WORKERS     = 0
IMAGE_SIZE      = 128
BETA            = 0.50
DEVICE          = "auto"   # "auto", "cuda", or "cpu"
# ══════════════════════════════════════════════════════════

# ---- Provable-inspired distributional analysis ----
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
#  Metrics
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
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + 1e-10)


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
#  Provable-inspired distributional analysis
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
    """
    x: NCHW tensor in [0,1]
    returns grayscale Laplacian high-pass response.
    """
    weights = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)

    kernel = torch.tensor(
        [[0, -1, 0],
         [-1, 4, -1],
         [0, -1, 0]],
        device=x.device,
        dtype=x.dtype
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
    """
    Accumulates:
      left   : cover vs container RGB histogram overlap
      middle : residual histogram delta = S - C
      right  : FFT phase-difference histogram
      metrics: D_KL, D_JS, D_HPF, D_FFT-phase
    """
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

    # wrapped difference in [-pi, pi]
    dphi = torch.atan2(torch.sin(phi_s - phi_c), torch.cos(phi_s - phi_c))
    dphi_abs = torch.abs(dphi)

    stats["phase_abs_sum"] += float(dphi_abs.sum().item())
    stats["phase_count"] += int(dphi_abs.numel())

    dphi_np = dphi.detach().cpu().numpy().ravel()
    stats["phase"] += np.histogram(dphi_np, bins=PHASE_BINS)[0]


def save_distributional_plots(stats, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    rgb_centers = 0.5 * (RGB_BINS[:-1] + RGB_BINS[1:])
    residual_centers = 0.5 * (RESIDUAL_BINS[:-1] + RESIDUAL_BINS[1:])
    phase_centers = 0.5 * (PHASE_BINS[:-1] + PHASE_BINS[1:])

    cover_rgb = [normalize_hist(h) for h in stats["cover_rgb"]]
    cont_rgb = [normalize_hist(h) for h in stats["cont_rgb"]]
    residual_hist = normalize_hist(stats["residual"])
    phase_hist = normalize_hist(stats["phase"])

    colors = ["red", "green", "blue"]
    labels = ["R", "G", "B"]

    # Left: cover vs container RGB histogram overlap
    plt.figure(figsize=(5, 4))
    for ch in range(3):
        plt.plot(
            rgb_centers, cover_rgb[ch],
            color=colors[ch], linestyle="-", linewidth=1.4,
            label=f"Cover {labels[ch]}"
        )
        plt.plot(
            rgb_centers, cont_rgb[ch],
            color=colors[ch], linestyle="--", linewidth=1.4,
            label=f"Container {labels[ch]}"
        )
    plt.xlabel("Normalized intensity")
    plt.ylabel("Density")
    plt.title("RGB Histogram Overlap")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "left_rgb_hist_overlap.png"), dpi=600, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "left_rgb_hist_overlap.pdf"), bbox_inches="tight")
    plt.close()

    # Middle: residual histogram delta = S - C
    plt.figure(figsize=(5, 4))
    width = residual_centers[1] - residual_centers[0]
    plt.bar(residual_centers, residual_hist, width=width)
    plt.xlabel(r"Residual value $(S-C)$")
    plt.ylabel("Density")
    plt.title(r"Residual Histogram: $\delta=S-C$")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "middle_residual_hist.png"), dpi=600, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "middle_residual_hist.pdf"), bbox_inches="tight")
    plt.close()

    # Right: FFT phase difference histogram
    plt.figure(figsize=(5, 4))
    width = phase_centers[1] - phase_centers[0]
    plt.bar(phase_centers, phase_hist, width=width)
    plt.xlabel("Wrapped phase difference (radians)")
    plt.ylabel("Density")
    plt.title("FFT Phase Difference")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "right_fft_phase_hist.png"), dpi=600, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "right_fft_phase_hist.pdf"), bbox_inches="tight")
    plt.close()

    # Combined 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ch in range(3):
        axes[0].plot(
            rgb_centers, cover_rgb[ch],
            color=colors[ch], linestyle="-", linewidth=1.3,
            label=f"Cover {labels[ch]}"
        )
        axes[0].plot(
            rgb_centers, cont_rgb[ch],
            color=colors[ch], linestyle="--", linewidth=1.3,
            label=f"Container {labels[ch]}"
        )
    axes[0].set_title("(A) RGB Histogram Overlap")
    axes[0].set_xlabel("Normalized intensity")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=7)

    axes[1].bar(residual_centers, residual_hist, width=residual_centers[1] - residual_centers[0])
    axes[1].set_title(r"(B) Residual Histogram: $\delta=S-C$")
    axes[1].set_xlabel("Residual value")
    axes[1].set_ylabel("Density")

    axes[2].bar(phase_centers, phase_hist, width=phase_centers[1] - phase_centers[0])
    axes[2].set_title("(C) FFT Phase Difference")
    axes[2].set_xlabel("Wrapped phase difference (radians)")
    axes[2].set_ylabel("Density")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "combined_distribution_analysis.png"), dpi=600, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "combined_distribution_analysis.pdf"), bbox_inches="tight")
    plt.close(fig)


def compute_dist_metrics(stats):
    cover_rgb_total = stats["cover_rgb"][0] + stats["cover_rgb"][1] + stats["cover_rgb"][2]
    cont_rgb_total = stats["cont_rgb"][0] + stats["cont_rgb"][1] + stats["cont_rgb"][2]

    d_kl = kl_divergence(cover_rgb_total, cont_rgb_total)
    d_js = js_divergence(cover_rgb_total, cont_rgb_total)
    d_hpf = stats["hpf_sum"] / max(stats["hpf_count"], 1)
    d_phase = stats["phase_abs_sum"] / max(stats["phase_count"], 1)

    return d_kl, d_js, d_hpf, d_phase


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
                f"PSNR(cov): {m['psnr_cover']:.2f}\n"
                f"SSIM(cov): {m['ssim_cover']:.3f}\n"
                f"PSNR(sec): {m['psnr_secret']:.2f}"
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

    psnr_cover_all = []
    psnr_secret_all = []
    ssim_cover_all = []
    ssim_secret_all = []
    lpips_cover_all = []

    # Provable-inspired distributional statistics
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

            # Update provable-inspired distributional statistics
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

            # Per-sample metrics
            psnr_cov = batch_psnr(container_01, cover_01)
            psnr_sec = batch_psnr(rev_01, lensless_01)
            ssim_cov_val = batch_ssim(container_01, cover_01)
            ssim_sec_val = batch_ssim(rev_01, lensless_01)
            lpips_cov_val = batch_lpips(container_01, cover_01, device)

            psnr_cover_all.append(psnr_cov.mean().item())
            psnr_secret_all.append(psnr_sec.mean().item())
            ssim_cover_all.append(ssim_cov_val)
            ssim_secret_all.append(ssim_sec_val)
            lpips_cover_all.append(lpips_cov_val)

            bs = covers.size(0)

            for k in range(bs):
                if saved_count >= NUM_SAVE:
                    break

                sample_metrics = {
                    "sample_id": saved_count,
                    "psnr_cover": psnr_cov[k].item(),
                    "psnr_secret": psnr_sec[k].item(),
                    "ssim_cover": ssim_cov_val,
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

    # ── Save metrics CSV ──
    csv_path = os.path.join(OUT_DIR, "test_metrics.csv")
    if all_metrics:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_metrics[0].keys())
            writer.writeheader()
            writer.writerows(all_metrics)

    # ── Print aggregate metrics ──
    avg_psnr_cov = np.mean(psnr_cover_all)
    avg_psnr_sec = np.mean(psnr_secret_all)
    avg_ssim_cov = np.mean(ssim_cover_all)
    avg_ssim_sec = np.mean(ssim_secret_all)
    avg_lpips_cov = np.mean(lpips_cover_all)

    # ── Save distributional plots and compute metrics ──
    save_distributional_plots(dist_stats, DIST_OUT_DIR)
    d_kl, d_js, d_hpf, d_phase = compute_dist_metrics(dist_stats)

    print("\n" + "=" * 70)
    print("TEST RESULTS (averaged over all batches)")
    print("=" * 70)
    print(f"  PSNR (cover vs container):       {avg_psnr_cov:.2f} dB")
    print(f"  PSNR (secret lensless):          {avg_psnr_sec:.2f} dB")
    print(f"  SSIM (cover vs container):       {avg_ssim_cov:.4f}")
    print(f"  SSIM (secret lensless):          {avg_ssim_sec:.4f}")
    print(f"  LPIPS (cover vs container):      {avg_lpips_cov:.4f}")
    print("=" * 70)

    print("\nPROVABLE-INSPIRED CONTAINER INDISTINGUISHABILITY")
    print("=" * 70)
    print(f"  D_KL (RGB histogram):            {d_kl:.6e}")
    print(f"  D_JS (RGB histogram):            {d_js:.6e}")
    print(f"  D_HPF:                           {d_hpf:.6e}")
    print(f"  D_FFT-phase:                     {d_phase:.6e}")
    print("=" * 70)

    print("\nLaTeX row:")
    print(
        f"MS-COCO & {d_kl:.4e} & {d_js:.4e} & {d_hpf:.4e} & {d_phase:.4e} \\\\"
    )

    print(f"\n  {saved_count} individual samples saved to: {OUT_DIR}/")
    print(f"  Summary grid: {OUT_DIR}/summary_grid.png")
    print(f"  Metrics CSV:  {csv_path}")
    print(f"  Distributional plots: {DIST_OUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()