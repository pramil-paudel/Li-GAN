# stego_run.py
# Clean Stego (H/R) pipeline using precomputed lensless secrets saved as .npy,
# or regular RGB secret images (SECRET_MODE, below the imports).
#
# Key idea:
#   - Covers are loaded as normal RGB images.
#   - Secrets used for training are precomputed lensless .npy tensors.
#   - Original secret RGB images are preserved only for validation/test grid visualization.
#   - No on-the-fly convert_into_lensless() during training/evaluation.
#   - Reconstruction is used only for first-batch validation/test grid generation.
#
# Added:
#   - Cover/container SSIM tracking.
#   - Secret-lensless SSIM tracking.
#   - Same PSNR/SSIM 2-panel plot style as the original HidingUNet/RevealNet baseline.

import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

import lensless.lenslessThree as lenslessConverter
from stego.Stego_Utlis import compute_metrics
from stego.custom_loss import CombinedLossNew, loss_R_simple_two

# v2 losses. Imported defensively so this file still runs against the
# original networks if hiding_reveal_v2 is not on the path.
try:
    from stego.hiding_reveal_v2 import (cover_estimation_loss,
                                        lowband_match_loss,
                                        spectrum_match_loss)
except ImportError:
    from hiding_reveal_v2 import (cover_estimation_loss,
                                  lowband_match_loss,
                                  spectrum_match_loss)

COVER_EST_WEIGHT = 0.1   # 0.05-0.2; higher turns RevealNet into a denoiser

# v3 code losses (no-ops for other networks). They break the start-up
# deadlock: the code autoencoder trains encoder + decoder from step 0, and
# code matching gives the reveal net a target that depends on the container.
CODE_AE_WEIGHT    = 1.0   # Rnet.decoder(z) ~ secret
CODE_MATCH_WEIGHT = 1.0   # z_hat ~ z (z detached)

# Try importing LPIPS (install: pip install lpips)
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

# Try importing SSIM backend (install: pip install pytorch-msssim)
try:
    from pytorch_msssim import ssim as msssim_ssim
    SSIM_AVAILABLE = True
except ImportError:
    msssim_ssim = None
    SSIM_AVAILABLE = False


SECRET_SIZE = (128, 128)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# ---- Secret type ----
# "lensless": precomputed .npy from <split>_secret_lensless/
# "rgb":      regular images (png/jpg) from <split>_secret/
# "auto":     lensless if <split>_secret_lensless/ holds .npy files, else rgb
# The mode actually used is printed by load_folders and stored in
# ACTIVE_SECRET_MODE. In rgb mode the metrics labelled "sec-lensless" are
# RGB-secret metrics (label kept so log parsers keep working), and the
# lensless reconstruction in the validation grid is skipped.
SECRET_MODE = "auto"
ACTIVE_SECRET_MODE = None


# ──────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────
class Avg:
    """Running average tracker."""

    def __init__(self):
        self.sum = 0.0
        self.cnt = 0

    def reset(self):
        self.sum = 0.0
        self.cnt = 0

    @property
    def avg(self):
        return self.sum / max(self.cnt, 1)

    def update(self, v, n=1):
        self.sum += float(v) * n
        self.cnt += n


class StegoHistory:
    """Accumulates per-epoch metrics for train and val, and plots curves."""

    def __init__(self):
        self.train = {
            "loss_H": [],
            "loss_R": [],
            "loss_total": [],
        }
        self.val = {
            "loss_H": [],
            "loss_R": [],
            "loss_total": [],
            "psnr_cover": [],
            "psnr_secret": [],
            "ssim_cover": [],
            "ssim_secret": [],
            "lpips_cover": [],
        }

    def append_train(self, loss_H, loss_R, loss_total):
        self.train["loss_H"].append(loss_H)
        self.train["loss_R"].append(loss_R)
        self.train["loss_total"].append(loss_total)

    def append_val(
        self,
        loss_H,
        loss_R,
        loss_total,
        psnr_cover,
        psnr_secret,
        ssim_cover,
        ssim_secret,
        lpips_cover,
    ):
        self.val["loss_H"].append(loss_H)
        self.val["loss_R"].append(loss_R)
        self.val["loss_total"].append(loss_total)
        self.val["psnr_cover"].append(psnr_cover)
        self.val["psnr_secret"].append(psnr_secret)
        self.val["ssim_cover"].append(ssim_cover)
        self.val["ssim_secret"].append(ssim_secret)
        self.val["lpips_cover"].append(lpips_cover)


def make_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def print_log(msg, path=None, console=True, debug=False):
    if console:
        print(msg)
    if debug or not path:
        return
    make_dirs(os.path.dirname(path))
    with open(path, "a+", encoding="utf-8") as f:
        f.write(msg + "\n")


def to_01(x):
    """Convert [-1,1] tensor to [0,1]."""
    return x.clamp(-1, 1).add(1).mul(0.5)


def _resize(x, size=(64, 64)):
    """Anti-aliased bicubic resize."""
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def _make_transform(img_size, train=True):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def list_images_recursive(root):
    root = Path(root)
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return sorted(files)


# ──────────────────────────────────────────────────────────
#  Training Curves
# ──────────────────────────────────────────────────────────
def plot_stego_training(history, save_dir):
    """
    Plot 4-panel training curves and save to save_dir/stego_curves.png.

    Panels:
      1) Loss H  (train + val)
      2) Loss R  (train + val)
      3) PSNR    (val cover + val secret-lensless)
      4) LPIPS   (val cover)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=120)
    fig.suptitle("Stego Training Curves", fontsize=15, fontweight="bold", y=0.98)

    epochs_t = range(1, len(history.train["loss_H"]) + 1)
    epochs_v = range(1, len(history.val["loss_H"]) + 1)

    ax = axes[0, 0]
    ax.plot(epochs_t, history.train["loss_H"], label="Train", color="#2196F3", linewidth=1.5)
    ax.plot(epochs_v, history.val["loss_H"], label="Val", color="#F44336", linewidth=1.5)
    ax.set_title("Cover Loss (H)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs_t, history.train["loss_R"], label="Train", color="#2196F3", linewidth=1.5)
    ax.plot(epochs_v, history.val["loss_R"], label="Val", color="#F44336", linewidth=1.5)
    ax.set_title("Secret Lensless Loss (R)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(epochs_v, history.val["psnr_cover"], label="Cover PSNR", color="#4CAF50", linewidth=1.5)
    ax.plot(epochs_v, history.val["psnr_secret"], label="Lensless Secret PSNR", color="#FF9800", linewidth=1.5)
    ax.set_title("PSNR (dB)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PSNR")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    lpips_vals = history.val["lpips_cover"]
    if any(v > 0 for v in lpips_vals):
        ax.plot(epochs_v, lpips_vals, label="Cover LPIPS", color="#9C27B0", linewidth=1.5)
        ax.set_title("LPIPS (lower = better)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LPIPS")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(
            0.5, 0.5, "LPIPS not available\npip install lpips",
            ha="center", va="center", fontsize=12, color="#999",
            transform=ax.transAxes,
        )
        ax.set_title("LPIPS")
        ax.grid(True, alpha=0.3)

    if len(history.val["loss_H"]) > 0:
        latest = (
            f"Latest Val  →  "
            f"PSNR(cov): {history.val['psnr_cover'][-1]:.2f} dB  |  "
            f"PSNR(sec-lensless): {history.val['psnr_secret'][-1]:.2f} dB  |  "
            f"SSIM(cov): {history.val['ssim_cover'][-1]:.3f}  |  "
            f"SSIM(sec): {history.val['ssim_secret'][-1]:.3f}  |  "
            f"LPIPS: {history.val['lpips_cover'][-1]:.4f}"
        )
        fig.text(0.5, 0.01, latest, ha="center", fontsize=10, color="#555", style="italic")

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    save_path = os.path.join(save_dir, "stego_curves.png")
    make_dirs(save_dir)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

    # Also save the exact comparison-style PSNR/SSIM plot.
    plot_stego_psnr_ssim_curves(history, save_dir)

    return save_path


def plot_stego_psnr_ssim_curves(history, save_dir):
    """
    Exact same visual style as the original HidingUNet/RevealNet comparison plot.

    Output:
        save_dir/psnr_ssim_curves_proposed_lensless.png

    Left:
      Container PSNR: container vs cover
      Secret PSNR: recovered secret vs target secret

    Right:
      Container SSIM
      Secret SSIM
    """
    if len(history.val["psnr_cover"]) == 0:
        return None

    epochs_v = range(1, len(history.val["psnr_cover"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=130)
    fig.suptitle(
        f"Proposed Lensless-Aware H/R — {(ACTIVE_SECRET_MODE or 'lensless').upper()} secret",
        fontsize=14,
        fontweight="bold",
    )

    axes[0].plot(
        epochs_v,
        history.val["psnr_cover"],
        marker="o",
        label="Container PSNR: container vs cover",
    )
    axes[0].plot(
        epochs_v,
        history.val["psnr_secret"],
        marker="o",
        label="Secret PSNR: recovered secret vs target secret",
    )
    axes[0].set_title("PSNR Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        epochs_v,
        history.val["ssim_cover"],
        marker="o",
        label="Container SSIM",
    )
    axes[1].plot(
        epochs_v,
        history.val["ssim_secret"],
        marker="o",
        label="Secret SSIM",
    )
    axes[1].set_title("SSIM Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("SSIM")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, "psnr_ssim_curves_proposed_lensless.png")
    make_dirs(save_dir)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ──────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────
_lpips_net = None


def get_lpips_fn(device):
    """Lazy-load LPIPS network (singleton)."""
    global _lpips_net
    if not LPIPS_AVAILABLE:
        return None
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _lpips_net


def batch_psnr(pred, target):
    """Compute per-image PSNR. Both inputs should be in [0,1]."""
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse + 1e-10)
    return psnr.mean().item()


def batch_ssim(pred, target):
    """
    Compute mean SSIM over batch. Inputs should be in [0,1].

    Uses pytorch_msssim when available. If not installed, uses a lightweight
    global SSIM-like fallback so curves can still be generated.
    """
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    if SSIM_AVAILABLE and msssim_ssim is not None:
        try:
            return float(msssim_ssim(pred, target, data_range=1.0, size_average=True))
        except Exception:
            pass

    # Fallback global SSIM-like estimate.
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = pred.mean(dim=(2, 3), keepdim=True)
    mu_y = target.mean(dim=(2, 3), keepdim=True)

    sigma_x = ((pred - mu_x) ** 2).mean(dim=(2, 3), keepdim=True)
    sigma_y = ((target - mu_y) ** 2).mean(dim=(2, 3), keepdim=True)
    sigma_xy = ((pred - mu_x) * (target - mu_y)).mean(dim=(2, 3), keepdim=True)

    ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2) + 1e-10
    )
    return float(ssim.mean())


def batch_lpips(pred, target, device):
    """Compute mean LPIPS over batch. Inputs are [0,1]."""
    fn = get_lpips_fn(device)
    if fn is None:
        return 0.0
    pred_m11 = pred.clamp(0, 1).mul(2).sub(1)
    target_m11 = target.clamp(0, 1).mul(2).sub(1)
    with torch.no_grad():
        score = fn(pred_m11, target_m11)
    return score.mean().item()


# ──────────────────────────────────────────────────────────
#  Data Loading
# ──────────────────────────────────────────────────────────
class SharedIndexSampler(Sampler):
    """Sampler that can be seeded per-epoch for aligned cover/secret pairing."""

    def __init__(self, length, shuffle):
        self.length = length
        self.shuffle = shuffle
        self.generator = torch.Generator()

    def set_epoch(self, epoch):
        self.generator.manual_seed(epoch)

    def __iter__(self):
        if self.shuffle:
            return iter(torch.randperm(self.length, generator=self.generator).tolist())
        return iter(range(self.length))

    def __len__(self):
        return self.length


class LenslessNPYSecretDataset(Dataset):
    """
    Dataset for precomputed lensless secrets.

    Reads:
        *_secret_lensless/class_0/*.npy

    Optionally also reads original GT secret images:
        *_secret/class_0/*.png, *.jpg, ...

    Training returns:
        lensless_secret

    Validation/test returns:
        lensless_secret, gt_secret
    """

    def __init__(self, lensless_root, gt_secret_root=None, secret_size=128, return_gt=False):
        self.lensless_root = Path(lensless_root)
        self.gt_secret_root = Path(gt_secret_root) if gt_secret_root is not None else None
        self.return_gt = return_gt

        self.npy_files = sorted(self.lensless_root.rglob("*.npy"))
        if len(self.npy_files) == 0:
            raise RuntimeError(f"No .npy files found in: {self.lensless_root}")

        self.gt_transform = _make_transform(secret_size, train=False)
        self.gt_map = {}

        if self.return_gt:
            if self.gt_secret_root is None:
                raise ValueError("gt_secret_root is required when return_gt=True")

            for p in list_images_recursive(self.gt_secret_root):
                rel_key = str(p.relative_to(self.gt_secret_root).with_suffix(""))
                self.gt_map[rel_key] = p

    def __len__(self):
        return len(self.npy_files)

    def __getitem__(self, idx):
        npy_path = self.npy_files[idx]
        arr = np.load(npy_path, allow_pickle=False)
        lensless = torch.from_numpy(arr).float()

        # Expected shape is CHW. If mistakenly saved as HWC, fix safely.
        if lensless.ndim == 3 and lensless.shape[-1] == 3 and lensless.shape[0] != 3:
            lensless = lensless.permute(2, 0, 1).contiguous()

        if not self.return_gt:
            return lensless

        rel_key = str(npy_path.relative_to(self.lensless_root).with_suffix(""))
        gt_path = self.gt_map.get(rel_key, None)
        if gt_path is None:
            raise FileNotFoundError(
                f"Could not find matching GT secret image for:\n"
                f"  lensless: {npy_path}\n"
                f"  expected relative key: {rel_key}\n"
                f"  GT root: {self.gt_secret_root}"
            )

        gt_img = Image.open(gt_path).convert("RGB")
        gt_secret = self.gt_transform(gt_img)
        return lensless, gt_secret


class RGBSecretDataset(Dataset):
    """
    Regular secret images (png/jpg/...) from <split>_secret/, any depth.

    Training returns:        secret
    Validation/test returns: secret, secret   (same tensor as GT, so the
                             return format matches LenslessNPYSecretDataset)
    """

    def __init__(self, root, secret_size=128, return_gt=False):
        self.files = list_images_recursive(root)
        if len(self.files) == 0:
            raise RuntimeError(f"No images found in: {root}")
        self.transform = _make_transform(secret_size, train=False)
        self.return_gt = return_gt

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = self.transform(Image.open(self.files[idx]).convert("RGB"))
        return (img, img) if self.return_gt else img


def _has_npy(folder):
    p = Path(folder)
    return p.is_dir() and any(p.rglob("*.npy"))


def resolve_secret_mode(root, mode=None):
    mode = (mode or SECRET_MODE).lower()
    if mode == "auto":
        mode = "lensless" if _has_npy(os.path.join(root, "train_secret_lensless")) else "rgb"
    if mode not in ("lensless", "rgb"):
        raise ValueError(f"SECRET_MODE must be 'auto', 'lensless' or 'rgb', got {mode!r}")
    return mode


def _paired_subsets(ds1, ds2):
    n = min(len(ds1), len(ds2))
    return Subset(ds1, list(range(n))), Subset(ds2, list(range(n))), n


def load_folders(root, bs, workers, cover_size=128, secret_size=128, secret_mode=None):
    """
    Load train/val/test cover + secret pairs.

    secret_mode: None uses SECRET_MODE ("auto" by default). "lensless"
    reads the .npy folders; "rgb" reads regular images from <split>_secret/
    and needs no _secret_lensless folders.

    Expected structure:
        root/train_cover/class_0/
        root/validation_cover/class_0/
        root/test_cover/class_0/

        root/train_secret/class_0/
        root/validation_secret/class_0/
        root/test_secret/class_0/

        root/train_secret_lensless/class_0/*.npy
        root/validation_secret_lensless/class_0/*.npy
        root/test_secret_lensless/class_0/*.npy
    """

    def cover_folder(path, size, train):
        return datasets.ImageFolder(path, transform=_make_transform(size, train))

    def make_loader(ds, sampler, drop_last):
        return DataLoader(
            ds,
            batch_size=bs,
            num_workers=workers,
            pin_memory=True,
            shuffle=False,
            sampler=sampler,
            drop_last=drop_last,
            persistent_workers=(workers > 0),
        )

    split_specs = [
        # cover folder, lensless secret folder, original secret GT folder, train?, drop_last?, return_gt?
        ("train_cover", "train_secret_lensless", "train_secret", True, True, False),
        ("validation_cover", "validation_secret_lensless", "validation_secret", False, False, True),
        ("test_cover", "test_secret_lensless", "test_secret", False, False, True),
    ]

    global ACTIVE_SECRET_MODE
    mode = resolve_secret_mode(root, secret_mode)
    ACTIVE_SECRET_MODE = mode
    print(f"[data] secret mode: {mode}  "
          f"({'.npy from *_secret_lensless' if mode == 'lensless' else 'images from *_secret'})")

    loaders = []
    for cov_name, sec_lens_name, sec_gt_name, is_train, drop_last, return_gt in split_specs:
        cov_ds = cover_folder(os.path.join(root, cov_name), cover_size, is_train)
        if mode == "lensless":
            sec_ds = LenslessNPYSecretDataset(
                lensless_root=os.path.join(root, sec_lens_name),
                gt_secret_root=os.path.join(root, sec_gt_name),
                secret_size=secret_size,
                return_gt=return_gt,
            )
        else:
            sec_ds = RGBSecretDataset(
                os.path.join(root, sec_gt_name),
                secret_size=secret_size,
                return_gt=return_gt,
            )

        cov_ds, sec_ds, n = _paired_subsets(cov_ds, sec_ds)
        print(f"[data] {cov_name.split('_')[0]:>10}: {n} pairs")
        sampler = SharedIndexSampler(n, shuffle=is_train)

        loaders.append(make_loader(cov_ds, sampler, drop_last))
        loaders.append(make_loader(sec_ds, sampler, drop_last))

    return tuple(loaders)  # train_cov, train_sec, val_cov, val_sec, test_cov, test_sec


# ──────────────────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────────────────
def to_grid_img(t, auto_norm=False):
    """Convert tensor to displayable HWC numpy [0,1]."""
    t = t.detach().cpu()
    if t.ndim == 4 and t.size(1) in (1, 3):
        t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3):
        t = t.permute(1, 2, 0)

    a = t.numpy().astype(np.float32)

    if auto_norm:
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    elif a.min() < -0.05:
        a = a * 0.5 + 0.5

    return np.clip(a, 0, 1)


def plot_grid_triplet(
    cover,
    cont,
    secret_lensless,
    rec_secret,
    partial_rec,
    save_path,
    metrics=None,
    n=6,
    secret_gt=None,
    gt_partial=None,
):
    """
    Validation/test grid.

    Rows:
      Cover
      Container
      GT Secret, if available
      Secret Lensless (.npy)
      Recovered Lensless
      Recon from Recovered Lensless
      Recon from GT Lensless
      Diff(Container - Cover)
    """
    n = min(n, cover.size(0))
    cont_01 = to_01(cont.detach())
    diff = cont_01 - cover.clamp(0, 1)

    stacks = []
    titles = []
    auto_norms = []

    def add_row(title, tensor, auto_norm=False):
        if tensor is not None:
            stacks.append(tensor)
            titles.append(title)
            auto_norms.append(auto_norm)

    add_row("Cover", cover, False)
    add_row("Container", cont.detach(), False)
    add_row("GT Secret", secret_gt, False)
    lensless_mode = ACTIVE_SECRET_MODE != "rgb"
    add_row("Secret Lensless (.npy)" if lensless_mode else "Secret (RGB)", secret_lensless, False)
    add_row("Recovered Lensless" if lensless_mode else "Recovered Secret", rec_secret.detach(), False)
    add_row("Recon from Recovered", partial_rec.detach() if partial_rec is not None else None, False)
    add_row("Recon from GT Lensless", gt_partial.detach() if gt_partial is not None else None, False)
    add_row("Diff(Cont-Cov)", diff, True)

    rows = len(stacks)
    fig, axes = plt.subplots(rows, n, figsize=(4 * n, 3 * rows), dpi=100)
    axes = np.asarray(axes).reshape(rows, n)

    for i in range(rows):
        for j in range(n):
            axes[i, j].axis("off")
            axes[i, j].imshow(to_grid_img(stacks[i][j], auto_norm=auto_norms[i]))
            if i == 0:
                axes[i, j].set_title(f"#{j + 1}", fontsize=11)

        axes[i, 0].annotate(
            titles[i],
            xy=(0, 0.5),
            xytext=(-35, 0),
            xycoords="axes fraction",
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    if metrics:
        for j in range(min(n, len(metrics))):
            axes[-1, j].text(
                0.5,
                -0.25,
                f"PSNR {float(metrics[j]['PSNR']):.2f}\n"
                f"SSIM {float(metrics[j]['SSIM']):.3f}\n"
                f"RMSE {float(metrics[j]['RMSE']):.5f}",
                ha="center",
                va="top",
                fontsize=9,
                transform=axes[-1, j].transAxes,
            )

    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Forward Pass
# ──────────────────────────────────────────────────────────
def _wants_cover_estimate(Rnet):
    """True only for RevealNet128_V2 built with estimate_cover=True.
    Unwraps DataParallel. The original RevealNet does not accept the
    keyword, so it must not be passed to it."""
    return bool(getattr(getattr(Rnet, "module", Rnet), "estimate_cover", False))


def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True,
                opt=None, extras=None):
    """
    Full hiding + reveal forward pass.

    IMPORTANT:
        secrets are already precomputed lensless .npy tensors.

    No on-the-fly lensless conversion is performed here.

    Returns:
        container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless

    v2 additions (both no-ops unless switched on):
      - cover estimation loss, added to loss_R, when Rnet was built with
        estimate_cover=True
      - frequency loss, added to loss_H, when opt.freq_active is True
    `extras`, if a dict, receives the two terms separately for logging.
    The return signature is unchanged.
    """
    lensless = secrets

    # Safety only. This is resizing, not lensless conversion.
    if lensless.shape[-2:] != SECRET_SIZE:
        lensless = _resize(lensless, size=SECRET_SIZE)

    int_cont = covers

    # Normalize to [-1,1]
    covers_m11 = covers.clamp(0, 1).mul(2).sub(1)
    secrets_m11 = lensless.clamp(0, 1).mul(2).sub(1)

    # Hide
    container = Hnet(covers_m11, secrets_m11)

    # Cover fidelity loss
    loss_H = CombinedLossNew(factors=(0.90, 0.07, 0.03)).to(device)(container, covers)

    # v3 change-rate penalty (HidingNetV3 sets last_rate_loss on every
    # forward; None for every other network, so this is a no-op there).
    loss_rate = getattr(getattr(Hnet, "module", Hnet), "last_rate_loss", None)
    if loss_rate is not None:
        loss_H = loss_H + loss_rate

    # Frequency loss (HiNet L_freq or full-spectrum), both in [-1,1].
    loss_freq = None
    if opt is not None and getattr(opt, "freq_active", False):
        fn = (lowband_match_loss if opt.freq_loss == "lowband"
              else spectrum_match_loss)
        loss_freq = fn(container, covers_m11, opt.freq_weight)
        loss_H = loss_H + loss_freq

    # Reveal
    cover_hat = None
    if _wants_cover_estimate(Rnet):
        rev_secret, cover_hat = Rnet(container, return_cover_estimate=True)
    else:
        rev_secret = Rnet(container)
        if isinstance(rev_secret, tuple):
            rev_secret = rev_secret[0]

    # Reconstruction is intentionally skipped here.
    # It is used only in eval_loop when saving the first grid.
    rev_partial = None

    # Secret fidelity loss in lensless domain
    loss_R = loss_R_simple_two(rev_secret, lensless, container, w_neg=0.2)

    # v3 code losses: active only when Hnet exposes last_code and Rnet has
    # a decoder (HidingNetV3 / RevealNetV3).
    loss_code = None
    hn = getattr(Hnet, "module", Hnet)
    rn = getattr(Rnet, "module", Rnet)
    z = getattr(hn, "last_code", None)
    if z is not None and hasattr(rn, "decoder") and getattr(rn, "last_code", None) is not None:
        loss_ae = F.mse_loss(rn.decoder(z), secrets_m11)
        loss_match = F.mse_loss(rn.last_code, z.detach())
        loss_code = CODE_AE_WEIGHT * loss_ae + CODE_MATCH_WEIGHT * loss_match
        loss_R = loss_R + loss_code

    # Supervise the cover estimator, or it collapses to the identity and
    # the branch is inert. Zero when cover_hat is None.
    loss_cest = cover_estimation_loss(cover_hat, covers_m11, COVER_EST_WEIGHT)
    loss_R = loss_R + loss_cest

    if isinstance(extras, dict):
        extras["freq"] = float(loss_freq.item()) if loss_freq is not None else 0.0
        extras["cover_est"] = float(loss_cest.item())
        extras["rate"] = float(loss_rate.item()) if loss_rate is not None else 0.0
        extras["code"] = float(loss_code.item()) if loss_code is not None else 0.0

    return container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless


# ──────────────────────────────────────────────────────────
#  Training Loop
# ──────────────────────────────────────────────────────────
def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                optimizerH, optimizerR, cut_off_epoch=100):
    train_cover, train_secret = loaders

    # Epoch-wise re-pairing
    for loader in [train_cover, train_secret]:
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

    if epoch < cut_off_epoch:
        Hnet.train()
        Rnet.train()
    else:
        Hnet.eval()
        Rnet.eval()

    if hasattr(Rnet, "use_center_weight"):
        Rnet.use_center_weight = epoch < cut_off_epoch

    loss_H_avg = Avg()
    loss_R_avg = Avg()
    loss_total_avg = Avg()
    freq_avg = Avg()
    cest_avg = Avg()
    rate_avg = Avg()
    code_avg = Avg()

    for cb, sb in zip(train_cover, train_secret):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        if epoch < cut_off_epoch:
            Hnet.zero_grad(set_to_none=True)
            Rnet.zero_grad(set_to_none=True)

            extras = {}
            container, _, loss_H, rev_secret, _, loss_R, _ = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=True,
                opt=opt, extras=extras,
            )

            bs = covers.size(0)
            freq_avg.update(extras.get("freq", 0.0), bs)
            cest_avg.update(extras.get("cover_est", 0.0), bs)
            rate_avg.update(extras.get("rate", 0.0), bs)
            code_avg.update(extras.get("code", 0.0), bs)
            loss_H_avg.update(loss_H.item(), bs)
            loss_R_avg.update(loss_R.item(), bs)
            loss_total_avg.update(loss_H.item() + loss_R.item(), bs)

            total = loss_H + opt.beta * loss_R
            total.backward()
            optimizerH.step()
            optimizerR.step()

    msg = (
        f"[Train] Epoch {epoch:03d}  "
        f"H: {loss_H_avg.avg:.4f}  "
        f"R: {loss_R_avg.avg:.4f}  "
        f"Sum: {loss_total_avg.avg:.4f}"
    )
    # The v2 terms are already inside H and R; shown separately so you can
    # see their scale. If freq is 100x the rest of H, lower freq_weight.
    if getattr(opt, "freq_active", False) or cest_avg.avg > 0:
        msg += f"  [freq: {freq_avg.avg:.5f}  cover_est: {cest_avg.avg:.5f}]"
    hn = getattr(Hnet, "module", Hnet)
    if getattr(hn, "last_rate_loss", None) is not None:
        msg += (f"  [code_loss: {code_avg.avg:.5f}  rate_loss: {rate_avg.avg:.5f}  "
                f"changed(last batch): {hn.last_change_rate_hard:.4f}]")
    print_log(msg, logPath, debug=opt.debug)

    writer.add_scalar("train/loss_freq", freq_avg.avg, epoch)
    writer.add_scalar("train/loss_cover_est", cest_avg.avg, epoch)
    writer.add_scalar("train/loss_H", loss_H_avg.avg, epoch)
    writer.add_scalar("train/loss_R", loss_R_avg.avg, epoch)
    writer.add_scalar("train/loss_total", loss_total_avg.avg, epoch)

    return loss_H_avg.avg, loss_R_avg.avg, loss_total_avg.avg


# ──────────────────────────────────────────────────────────
#  Eval Loop
# ──────────────────────────────────────────────────────────
def eval_loop(kind, loaders, Hnet, Rnet, opt, device, logPath, writer, out_dir, epoch):
    cover_loader, secret_loader = loaders
    Hnet.eval()
    Rnet.eval()

    if hasattr(Rnet, "use_center_weight"):
        Rnet.use_center_weight = True

    loss_H_avg = Avg()
    loss_R_avg = Avg()
    psnr_cover_avg = Avg()
    psnr_secret_avg = Avg()
    ssim_cover_avg = Avg()
    ssim_secret_avg = Avg()
    lpips_cover_avg = Avg()

    with torch.no_grad():
        for i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)

            # Val/test secret loader returns: lensless_secret, original_gt_secret.
            # Train-style loader returns only lensless_secret.
            if isinstance(sb, (list, tuple)):
                secrets = sb[0].to(device, non_blocking=True)
                secret_gt = sb[1].to(device, non_blocking=True) if len(sb) > 1 and torch.is_tensor(sb[1]) else None
            else:
                secrets = sb.to(device, non_blocking=True)
                secret_gt = None

            container, _, loss_H, rev_secret, _, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=False, opt=opt
            )

            bs = covers.size(0)
            loss_H_avg.update(loss_H.item(), bs)
            loss_R_avg.update(loss_R.item(), bs)

            # Metrics: Cover vs Container
            cover_01 = covers.clamp(0, 1)
            container_01 = to_01(container).clamp(0, 1)
            psnr_cover_avg.update(batch_psnr(container_01, cover_01), bs)
            ssim_cover_avg.update(batch_ssim(container_01, cover_01), bs)
            lpips_cover_avg.update(batch_lpips(container_01, cover_01, device), bs)

            # Metrics: GT lensless vs recovered lensless
            lensless_01 = lensless.clamp(0, 1)
            rev_secret_01 = to_01(rev_secret).clamp(0, 1)
            psnr_secret_avg.update(batch_psnr(rev_secret_01, lensless_01), bs)
            ssim_secret_avg.update(batch_ssim(rev_secret_01, lensless_01), bs)

            # Save grid for first batch only.
            # Reconstruction is used here only for visual validation.
            if i == 0:
                try:
                    met = compute_metrics(cover_01, container_01)
                except Exception:
                    met = None

                rev_partial = gt_partial = None
                if ACTIVE_SECRET_MODE != "rgb":      # no reconstruction for RGB secrets
                    try:
                        rev_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(rev_secret).to(device)
                    except Exception as e:
                        print_log(f"[WARN] Failed reconstruction from recovered lensless: {e}", logPath, debug=opt.debug)

                    try:
                        gt_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lensless).to(device)
                    except Exception as e:
                        print_log(f"[WARN] Failed reconstruction from GT lensless: {e}", logPath, debug=opt.debug)

                # In rgb mode GT secret == input secret; don't draw it twice.
                if ACTIVE_SECRET_MODE == "rgb":
                    secret_gt = None

                plot_grid_triplet(
                    cover=covers,
                    cont=container.detach(),
                    secret_lensless=lensless,
                    rec_secret=rev_secret,
                    partial_rec=rev_partial,
                    secret_gt=secret_gt,
                    gt_partial=gt_partial,
                    save_path=f"{opt.outPics}/{kind}_epoch_{epoch}_b0.png",
                    metrics=met,
                    n=min(5, bs),
                )

    # Summary
    norm_R = loss_R_avg.avg / (loss_R_avg.avg + 1e-6) * loss_H_avg.avg
    total = loss_H_avg.avg + opt.beta * norm_R

    lpips_str = f"  LPIPS(cov): {lpips_cover_avg.avg:.4f}" if LPIPS_AVAILABLE else ""

    msg = (
        f"[{kind.upper()}] Epoch {epoch:03d}  "
        f"H: {loss_H_avg.avg:.6f}  "
        f"R: {loss_R_avg.avg:.6f}  "
        f"Total: {total:.6f}  |  "
        f"PSNR(cov): {psnr_cover_avg.avg:.2f} dB  "
        f"PSNR(sec-lensless): {psnr_secret_avg.avg:.2f} dB  "
        f"SSIM(cov): {ssim_cover_avg.avg:.3f}  "
        f"SSIM(sec-lensless): {ssim_secret_avg.avg:.3f}"
        f"{lpips_str}"
    )
    print_log(msg, logPath, debug=opt.debug)

    writer.add_scalar(f"{kind}/loss_H", loss_H_avg.avg, epoch)
    writer.add_scalar(f"{kind}/loss_R", loss_R_avg.avg, epoch)
    writer.add_scalar(f"{kind}/loss_total", total, epoch)
    writer.add_scalar(f"{kind}/psnr_cover", psnr_cover_avg.avg, epoch)
    writer.add_scalar(f"{kind}/psnr_secret", psnr_secret_avg.avg, epoch)
    writer.add_scalar(f"{kind}/psnr_secret_lensless", psnr_secret_avg.avg, epoch)
    writer.add_scalar(f"{kind}/ssim_cover", ssim_cover_avg.avg, epoch)
    writer.add_scalar(f"{kind}/ssim_secret", ssim_secret_avg.avg, epoch)
    writer.add_scalar(f"{kind}/ssim_secret_lensless", ssim_secret_avg.avg, epoch)

    if LPIPS_AVAILABLE:
        writer.add_scalar(f"{kind}/lpips_cover", lpips_cover_avg.avg, epoch)

    return {
        "loss_H": loss_H_avg.avg,
        "loss_R": loss_R_avg.avg,
        "loss_total": total,
        "psnr_cover": psnr_cover_avg.avg,
        "psnr_secret": psnr_secret_avg.avg,
        "ssim_cover": ssim_cover_avg.avg,
        "ssim_secret": ssim_secret_avg.avg,
        "lpips_cover": lpips_cover_avg.avg,
    }