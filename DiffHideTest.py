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
OUT_DIR         = "/home/p522p287/scratch/CODE/Li-GAN/training/coco_swin_stego_v1/output/privacy_case_3"
BATCH_SIZE      = 4
NUM_SAVE        = 5        # number of individual samples to save
NUM_WORKERS     = 0
IMAGE_SIZE      = 128
BETA            = 0.50
DEVICE          = "auto"   # "auto", "cuda", or "cpu"
# ══════════════════════════════════════════════════════════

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


def metric_to_01(x):
    """
    Robust metric normalization:
      - network outputs/reconstructions may be in [-1, 1]
      - image tensors are usually already in [0, 1]
    """
    if x is None:
        return None
    x = x.float()
    if x.detach().min().item() < -0.05:
        return x.clamp(-1, 1).add(1).mul(0.5)
    return x.clamp(0, 1)


def align_for_metrics(pred, target):
    """Resize target to pred size if needed, then keep both in [0, 1]."""
    pred = metric_to_01(pred)
    target = metric_to_01(target)
    if pred is None or target is None:
        return pred, target
    if pred.shape[-2:] != target.shape[-2:]:
        target = _resize(target, size=pred.shape[-2:])
    return pred, target


def batch_mse(pred, target):
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    return (pred - target).pow(2).flatten(1).mean(1)


def batch_rmse(pred, target):
    return torch.sqrt(batch_mse(pred, target) + 1e-10)


def batch_psnr(pred, target):
    mse = batch_mse(pred, target)
    return -10.0 * torch.log10(mse + 1e-10)


def batch_ssim_values(pred, target):
    """
    Returns one SSIM value per sample.
    If pytorch_msssim is unavailable/fails, uses the same simple fallback as before,
    but keeps per-sample values instead of one batch average.
    """
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    if SSIM_AVAILABLE and msssim_ssim is not None:
        try:
            vals = msssim_ssim(pred, target, data_range=1.0, size_average=False)
            if not torch.is_tensor(vals):
                vals = torch.tensor([vals], device=pred.device, dtype=pred.dtype)
            vals = vals.reshape(-1)
            if vals.numel() == pred.size(0):
                return vals.detach()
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
    return ssim_val.mean(dim=(1, 2, 3)).detach()


def batch_ssim(pred, target):
    return float(batch_ssim_values(pred, target).mean().item())


def batch_lpips_values(pred, target, device):
    fn = get_lpips_fn(device)
    if fn is None:
        return torch.zeros(pred.size(0), device=pred.device)
    pred_m11 = pred.clamp(0, 1).mul(2).sub(1)
    target_m11 = target.clamp(0, 1).mul(2).sub(1)
    with torch.no_grad():
        score = fn(pred_m11, target_m11)
    return score.view(score.size(0), -1).mean(dim=1).detach()


def batch_lpips(pred, target, device):
    return float(batch_lpips_values(pred, target, device).mean().item())


def _item(x):
    return float(x.detach().cpu().item())


def _nan_vec(bs, device):
    return torch.full((bs,), float("nan"), device=device)


def write_metrics_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_metric(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None and not np.isnan(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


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
        lensless_root=os.path.join(DATA_ROOT, "test_celeb_a_lensless_set_3"),
        gt_secret_root=os.path.join(DATA_ROOT, "test_celeb_a"),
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
    all_metrics = []              # kept for the old small preview CSV / grid
    container_rows = []           # ALL samples: cover vs container
    secret_rows = []              # ALL samples: lensless recovery + reconstruction metrics
    saved_count = 0
    sample_id = 0

    grid_covers = []
    grid_containers = []
    grid_lensless = []
    grid_rev = []
    grid_partial = []
    grid_gt = []
    grid_gt_partial = []
    grid_diffs = []
    grid_metrics = []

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
            bs = covers.size(0)

            # Partial reconstructions from recovered and clean lensless payloads.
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

            partial_rec_01 = metric_to_01(partial_rec) if partial_rec is not None else None
            gt_partial_01 = metric_to_01(gt_partial) if gt_partial is not None else None
            gt_secret_01 = metric_to_01(gt_secret) if gt_secret is not None else None

            # Align reconstruction tensors before metric computation.
            # Comparison 1: recon(Rnet output) vs recon(GT lensless).
            partial_vs_gtpartial_pred, partial_vs_gtpartial_tgt = align_for_metrics(partial_rec, gt_partial)

            # Comparison 2: recon(Rnet output) vs true RGB ground truth.
            partial_vs_gtsecret_pred, partial_vs_gtsecret_tgt = align_for_metrics(partial_rec, gt_secret)

            # Container metrics: cover vs container
            psnr_cov = batch_psnr(container_01, cover_01)
            ssim_cov = batch_ssim_values(container_01, cover_01)
            rmse_cov = batch_rmse(container_01, cover_01)
            lpips_cov = batch_lpips_values(container_01, cover_01, device)

            # Secret/payload metrics: recovered lensless vs original lensless
            psnr_lensless = batch_psnr(rev_01, lensless_01)
            ssim_lensless = batch_ssim_values(rev_01, lensless_01)
            rmse_lensless = batch_rmse(rev_01, lensless_01)
            lpips_lensless = batch_lpips_values(rev_01, lensless_01, device)

            # Secret-domain comparison 1:
            # recon(Rnet output) vs recon(GT lensless).
            # You said this is less meaningful, but you still want it reported.
            if partial_vs_gtpartial_pred is not None and partial_vs_gtpartial_tgt is not None:
                psnr_recon_vs_recon_gt = batch_psnr(partial_vs_gtpartial_pred, partial_vs_gtpartial_tgt)
                ssim_recon_vs_recon_gt = batch_ssim_values(partial_vs_gtpartial_pred, partial_vs_gtpartial_tgt)
                rmse_recon_vs_recon_gt = batch_rmse(partial_vs_gtpartial_pred, partial_vs_gtpartial_tgt)
                lpips_recon_vs_recon_gt = batch_lpips_values(partial_vs_gtpartial_pred, partial_vs_gtpartial_tgt, device)
            else:
                psnr_recon_vs_recon_gt = _nan_vec(bs, device)
                ssim_recon_vs_recon_gt = _nan_vec(bs, device)
                rmse_recon_vs_recon_gt = _nan_vec(bs, device)
                lpips_recon_vs_recon_gt = _nan_vec(bs, device)

            # Secret-domain comparison 2:
            # recon(Rnet output) vs true RGB ground truth.
            if partial_vs_gtsecret_pred is not None and partial_vs_gtsecret_tgt is not None:
                psnr_recon_vs_true_gt = batch_psnr(partial_vs_gtsecret_pred, partial_vs_gtsecret_tgt)
                ssim_recon_vs_true_gt = batch_ssim_values(partial_vs_gtsecret_pred, partial_vs_gtsecret_tgt)
                rmse_recon_vs_true_gt = batch_rmse(partial_vs_gtsecret_pred, partial_vs_gtsecret_tgt)
                lpips_recon_vs_true_gt = batch_lpips_values(partial_vs_gtsecret_pred, partial_vs_gtsecret_tgt, device)
            else:
                psnr_recon_vs_true_gt = _nan_vec(bs, device)
                ssim_recon_vs_true_gt = _nan_vec(bs, device)
                rmse_recon_vs_true_gt = _nan_vec(bs, device)
                lpips_recon_vs_true_gt = _nan_vec(bs, device)

            # Store metrics for EVERY sample, not only NUM_SAVE images.
            for k in range(bs):
                sid = sample_id + k

                container_rows.append({
                    "sample_id": sid,
                    "psnr": _item(psnr_cov[k]),
                    "ssim": _item(ssim_cov[k]),
                    "rmse": _item(rmse_cov[k]),
                    "lpips": _item(lpips_cov[k]),
                })

                secret_rows.append({
                    "sample_id": sid,

                    # Secret-domain comparison 1:
                    # Reconstructed Rnet output vs reconstructed GT lensless.
                    "psnr_recon_rnet_vs_recon_gt": _item(psnr_recon_vs_recon_gt[k]),
                    "ssim_recon_rnet_vs_recon_gt": _item(ssim_recon_vs_recon_gt[k]),
                    "rmse_recon_rnet_vs_recon_gt": _item(rmse_recon_vs_recon_gt[k]),
                    "lpips_recon_rnet_vs_recon_gt": _item(lpips_recon_vs_recon_gt[k]),

                    # Secret-domain comparison 2:
                    # Reconstructed Rnet output vs true RGB ground truth.
                    "psnr_recon_rnet_vs_true_gt": _item(psnr_recon_vs_true_gt[k]),
                    "ssim_recon_rnet_vs_true_gt": _item(ssim_recon_vs_true_gt[k]),
                    "rmse_recon_rnet_vs_true_gt": _item(rmse_recon_vs_true_gt[k]),
                    "lpips_recon_rnet_vs_true_gt": _item(lpips_recon_vs_true_gt[k]),
                })

            # Save only NUM_SAVE visual examples, as before.
            for k in range(bs):
                if saved_count >= NUM_SAVE:
                    break

                sample_metrics = {
                    "sample_id": sample_id + k,
                    "psnr_cover": _item(psnr_cov[k]),
                    "ssim_cover": _item(ssim_cov[k]),
                    "rmse_cover": _item(rmse_cov[k]),
                    "lpips_cover": _item(lpips_cov[k]),
                    "psnr_secret": _item(psnr_lensless[k]),
                    "ssim_secret": _item(ssim_lensless[k]),
                    "rmse_secret": _item(rmse_lensless[k]),
                    "lpips_secret": _item(lpips_lensless[k]),
                    "psnr_recon_vs_recon_gt": _item(psnr_recon_vs_recon_gt[k]),
                    "ssim_recon_vs_recon_gt": _item(ssim_recon_vs_recon_gt[k]),
                    "rmse_recon_vs_recon_gt": _item(rmse_recon_vs_recon_gt[k]),
                    "lpips_recon_vs_recon_gt": _item(lpips_recon_vs_recon_gt[k]),
                    "psnr_recon_vs_true_gt": _item(psnr_recon_vs_true_gt[k]),
                    "ssim_recon_vs_true_gt": _item(ssim_recon_vs_true_gt[k]),
                    "rmse_recon_vs_true_gt": _item(rmse_recon_vs_true_gt[k]),
                    "lpips_recon_vs_true_gt": _item(lpips_recon_vs_true_gt[k]),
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

            sample_id += bs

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

    # ── Compute aggregate metrics over ALL samples ──
    avg_container = {
        "psnr": mean_metric(container_rows, "psnr"),
        "ssim": mean_metric(container_rows, "ssim"),
        "rmse": mean_metric(container_rows, "rmse"),
        "lpips": mean_metric(container_rows, "lpips"),
    }

    avg_recon_vs_recon_gt = {
        "psnr": mean_metric(secret_rows, "psnr_recon_rnet_vs_recon_gt"),
        "ssim": mean_metric(secret_rows, "ssim_recon_rnet_vs_recon_gt"),
        "rmse": mean_metric(secret_rows, "rmse_recon_rnet_vs_recon_gt"),
        "lpips": mean_metric(secret_rows, "lpips_recon_rnet_vs_recon_gt"),
    }

    avg_recon_vs_true_gt = {
        "psnr": mean_metric(secret_rows, "psnr_recon_rnet_vs_true_gt"),
        "ssim": mean_metric(secret_rows, "ssim_recon_rnet_vs_true_gt"),
        "rmse": mean_metric(secret_rows, "rmse_recon_rnet_vs_true_gt"),
        "lpips": mean_metric(secret_rows, "lpips_recon_rnet_vs_true_gt"),
    }

    # Add an AVG row to the two requested detailed CSVs.
    container_rows_with_avg = container_rows + [{
        "sample_id": "AVG",
        "psnr": avg_container["psnr"],
        "ssim": avg_container["ssim"],
        "rmse": avg_container["rmse"],
        "lpips": avg_container["lpips"],
    }]

    secret_rows_with_avg = secret_rows + [{
        "sample_id": "AVG",
        "psnr_recon_rnet_vs_recon_gt": avg_recon_vs_recon_gt["psnr"],
        "ssim_recon_rnet_vs_recon_gt": avg_recon_vs_recon_gt["ssim"],
        "rmse_recon_rnet_vs_recon_gt": avg_recon_vs_recon_gt["rmse"],
        "lpips_recon_rnet_vs_recon_gt": avg_recon_vs_recon_gt["lpips"],
        "psnr_recon_rnet_vs_true_gt": avg_recon_vs_true_gt["psnr"],
        "ssim_recon_rnet_vs_true_gt": avg_recon_vs_true_gt["ssim"],
        "rmse_recon_rnet_vs_true_gt": avg_recon_vs_true_gt["rmse"],
        "lpips_recon_rnet_vs_true_gt": avg_recon_vs_true_gt["lpips"],
    }]

    # Also save a compact average-only CSV for quick paper-table reading.
    average_rows = [
        {
            "comparison": "cover_vs_container",
            "psnr": avg_container["psnr"],
            "ssim": avg_container["ssim"],
            "rmse": avg_container["rmse"],
            "lpips": avg_container["lpips"],
        },
        {
            "comparison": "recon_rnet_output_vs_recon_gt_lensless",
            "psnr": avg_recon_vs_recon_gt["psnr"],
            "ssim": avg_recon_vs_recon_gt["ssim"],
            "rmse": avg_recon_vs_recon_gt["rmse"],
            "lpips": avg_recon_vs_recon_gt["lpips"],
        },
        {
            "comparison": "recon_rnet_output_vs_true_rgb_gt",
            "psnr": avg_recon_vs_true_gt["psnr"],
            "ssim": avg_recon_vs_true_gt["ssim"],
            "rmse": avg_recon_vs_true_gt["rmse"],
            "lpips": avg_recon_vs_true_gt["lpips"],
        },
    ]

    # ── Save metrics CSV ──
    # Old preview CSV is kept, but it contains only NUM_SAVE visual examples.
    csv_path = os.path.join(OUT_DIR, "test_metrics.csv")
    write_metrics_csv(csv_path, all_metrics)

    # Full-dataset metric CSV files requested.
    container_csv_path = os.path.join(OUT_DIR, "container_metrics.csv")
    secret_csv_path = os.path.join(OUT_DIR, "secret_metrics.csv")
    average_csv_path = os.path.join(OUT_DIR, "average_metrics.csv")
    write_metrics_csv(container_csv_path, container_rows_with_avg)
    write_metrics_csv(secret_csv_path, secret_rows_with_avg)
    write_metrics_csv(average_csv_path, average_rows)

    print("\n" + "=" * 70)
    print("TEST RESULTS (averaged over ALL samples)")
    print("=" * 70)
    print(f"  Samples evaluated:                     {len(container_rows)}")
    print("-" * 70)
    print("  CONTAINER: cover vs container")
    print(f"    PSNR:  {avg_container['psnr']:.4f} dB")
    print(f"    SSIM:  {avg_container['ssim']:.6f}")
    print(f"    RMSE:  {avg_container['rmse']:.8f}")
    print(f"    LPIPS: {avg_container['lpips']:.6f}")
    print("-" * 70)
    print("  SECRET DOMAIN 1:")
    print("  recon(Rnet output) vs recon(GT lensless)")
    print(f"    PSNR:  {avg_recon_vs_recon_gt['psnr']:.4f} dB")
    print(f"    SSIM:  {avg_recon_vs_recon_gt['ssim']:.6f}")
    print(f"    RMSE:  {avg_recon_vs_recon_gt['rmse']:.8f}")
    print(f"    LPIPS: {avg_recon_vs_recon_gt['lpips']:.6f}")
    print("-" * 70)
    print("  SECRET DOMAIN 2:")
    print("  recon(Rnet output) vs true RGB ground truth")
    print(f"    PSNR:  {avg_recon_vs_true_gt['psnr']:.4f} dB")
    print(f"    SSIM:  {avg_recon_vs_true_gt['ssim']:.6f}")
    print(f"    RMSE:  {avg_recon_vs_true_gt['rmse']:.8f}")
    print(f"    LPIPS: {avg_recon_vs_true_gt['lpips']:.6f}")
    print("=" * 70)
    print(f"\n  {saved_count} individual samples saved to: {OUT_DIR}/")
    print(f"  Summary grid:           {OUT_DIR}/summary_grid.png")
    print(f"  Preview metrics CSV:    {csv_path}")
    print(f"  Container metrics CSV:  {container_csv_path}")
    print(f"  Secret metrics CSV:     {secret_csv_path}")
    print(f"  Average metrics CSV:    {average_csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()