"""
Lensless Pipeline Quality Check
================================
Quick experiment on 100 images to measure:
  Scene → Lensless → Partial Reconstruction → Compare with original

Metrics: PSNR, SSIM, LPIPS
Outputs: metrics CSV, summary stats, visual grid

Usage:
    python lensless_quality_check.py --src STEN_DATA_COCO_10K/train_secret
    python lensless_quality_check.py --src STEN_DATA_COCO_10K/train_secret --n 100 --out ./lensless_check
"""

import argparse
import csv
import os
from pathlib import Path
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms as tvT
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader, Subset, Dataset

import lensless.lenslessConverterTwo as lenslessConverter

# Optional: LPIPS
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("Warning: lpips not installed. Run: pip install lpips")

# Optional: SSIM
try:
    from pytorch_msssim import ssim as compute_ssim
    SSIM_AVAILABLE = True
except ImportError:
    try:
        from torchmetrics.functional.image import structural_similarity_index_measure as compute_ssim_tm
        SSIM_AVAILABLE = True

        def compute_ssim(x, y, data_range=1.0, **kwargs):
            return compute_ssim_tm(x, y, data_range=data_range)
    except ImportError:
        SSIM_AVAILABLE = False
        print("Warning: No SSIM library. Run: pip install pytorch-msssim  or  pip install torchmetrics")


def parse_args():
    p = argparse.ArgumentParser(description="Lensless pipeline quality check")
    p.add_argument("--src", type=str, default="/scratch/p522p287/DATA/STEN_DATA/STEN_DATA_COCO_SUBSET/train_secret", help="Secret images folder")
    p.add_argument("--n", type=int, default=100, help="Number of images to test")
    p.add_argument("--secret_size", type=int, default=128, help="Resize secret images to this size")
    p.add_argument("--batch_size", type=int, default=8, help="Batch size")
    p.add_argument("--out", type=str, default="./lensless_check", help="Output directory")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


# ──────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────
def per_image_psnr(pred, target):
    """Returns list of PSNR values, one per image in batch."""
    mse = (pred - target).pow(2).flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse + 1e-10)
    return psnr.tolist()


def per_image_ssim(pred, target):
    """Returns list of SSIM values, one per image in batch."""
    if not SSIM_AVAILABLE:
        return [0.0] * pred.size(0)
    vals = []
    for i in range(pred.size(0)):
        s = compute_ssim(
            pred[i:i+1].clamp(0, 1),
            target[i:i+1].clamp(0, 1),
            data_range=1.0,
        )
        vals.append(float(s))
    return vals


def per_image_lpips(pred, target, lpips_fn):
    """Returns list of LPIPS values, one per image in batch."""
    if lpips_fn is None:
        return [0.0] * pred.size(0)
    # LPIPS expects [-1, 1]
    p = pred.clamp(0, 1).mul(2).sub(1)
    t = target.clamp(0, 1).mul(2).sub(1)
    with torch.no_grad():
        scores = lpips_fn(p, t)
    return scores.squeeze().tolist() if pred.size(0) > 1 else [float(scores)]


# ──────────────────────────────────────────────────────────
#  Visualization
# ──────────────────────────────────────────────────────────
def plot_samples(scenes, lensless_imgs, recons, metrics_list, save_path, n=8):
    """Plot grid: Scene | Lensless | Reconstruction | Diff"""
    n = min(n, len(scenes))
    fig, axes = plt.subplots(4, n, figsize=(3.5 * n, 12), dpi=120)

    row_titles = ["Scene (GT)", "Lensless", "Reconstruction", "Diff (Recon - Scene)"]

    for j in range(n):
        scene = scenes[j].permute(1, 2, 0).cpu().numpy().clip(0, 1)
        lens = lensless_imgs[j].permute(1, 2, 0).cpu().numpy().clip(0, 1)
        recon = recons[j].permute(1, 2, 0).cpu().numpy().clip(0, 1)
        diff = np.abs(recon - scene)
        diff_norm = diff / (diff.max() + 1e-8)  # normalize for visibility

        for i, img in enumerate([scene, lens, recon, diff_norm]):
            axes[i, j].imshow(img)
            axes[i, j].axis("off")
            if i == 0:
                m = metrics_list[j]
                axes[i, j].set_title(
                    f"PSNR: {m['psnr']:.1f}\nSSIM: {m['ssim']:.3f}",
                    fontsize=8,
                )

    for i, title in enumerate(row_titles):
        axes[i, 0].annotate(
            title, xy=(0, 0.5), xytext=(-10, 0),
            xycoords="axes fraction", textcoords="offset points",
            ha="right", va="center", fontsize=10, fontweight="bold",
            rotation=90,
        )

    plt.suptitle("Lensless Pipeline Quality Check", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0.03, 0, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_histograms(all_psnr, all_ssim, all_lpips, save_path):
    """Plot distribution histograms of metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=120)

    # PSNR
    axes[0].hist(all_psnr, bins=20, color="#2196F3", edgecolor="white", alpha=0.8)
    axes[0].axvline(np.mean(all_psnr), color="#F44336", linestyle="--", linewidth=2,
                    label=f"Mean: {np.mean(all_psnr):.2f} dB")
    axes[0].set_title("PSNR Distribution")
    axes[0].set_xlabel("PSNR (dB)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # SSIM
    if SSIM_AVAILABLE:
        axes[1].hist(all_ssim, bins=20, color="#4CAF50", edgecolor="white", alpha=0.8)
        axes[1].axvline(np.mean(all_ssim), color="#F44336", linestyle="--", linewidth=2,
                        label=f"Mean: {np.mean(all_ssim):.4f}")
        axes[1].set_title("SSIM Distribution")
        axes[1].set_xlabel("SSIM")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "SSIM not available", ha="center", va="center",
                     transform=axes[1].transAxes, fontsize=12, color="#999")

    # LPIPS
    if LPIPS_AVAILABLE and any(v > 0 for v in all_lpips):
        axes[2].hist(all_lpips, bins=20, color="#9C27B0", edgecolor="white", alpha=0.8)
        axes[2].axvline(np.mean(all_lpips), color="#F44336", linestyle="--", linewidth=2,
                        label=f"Mean: {np.mean(all_lpips):.4f}")
        axes[2].set_title("LPIPS Distribution (lower = better)")
        axes[2].set_xlabel("LPIPS")
        axes[2].legend()
    else:
        axes[2].text(0.5, 0.5, "LPIPS not available", ha="center", va="center",
                     transform=axes[2].transAxes, fontsize=12, color="#999")

    plt.suptitle("Lensless Pipeline — Metric Distributions", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Disk IO
# ──────────────────────────────────────────────────────────
def tensor_to_pil(t):
    """(3,H,W) float [0,1] tensor → PIL Image."""
    arr = (t.clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def save_lensless_npy(t, path):
    """Save lensless tensor as raw float32 .npy without clipping or quantization."""
    arr = t.detach().cpu().numpy().astype(np.float32)
    np.save(path, arr)


class LenslessNPYDataset(Dataset):
    """Read saved lensless .npy files and matching scene PNG files."""

    def __init__(self, lensless_dir, scenes_dir):
        self.lensless_dir = Path(lensless_dir)
        self.scenes_dir = Path(scenes_dir)
        self.lensless_files = sorted(self.lensless_dir.glob("*.npy"))
        self.scene_transform = tvT.ToTensor()

    def __len__(self):
        return len(self.lensless_files)

    def __getitem__(self, idx):
        lensless_path = self.lensless_files[idx]

        lensless_np = np.load(lensless_path, allow_pickle=False)
        lensless = torch.from_numpy(lensless_np).float()

        scene_path = self.scenes_dir / f"{lensless_path.stem}.png"
        scene = Image.open(scene_path).convert("RGB")
        scene = self.scene_transform(scene)

        return lensless, scene


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.out, exist_ok=True)

    # ── Disk output directories ──
    # Saves precomputed data for fast loading during training later
    #   out/scenes/01/       — original scenes (resized to secret_size)
    #   out/lensless/01/     — raw lensless measurements saved as .npy float32
    #   out/recon_gt/01/     — ground truth reconstructions
    scenes_dir = os.path.join(args.out, "scenes", "01")
    lensless_dir = os.path.join(args.out, "lensless", "01")
    recon_dir = os.path.join(args.out, "recon_gt", "01")
    os.makedirs(scenes_dir, exist_ok=True)
    os.makedirs(lensless_dir, exist_ok=True)
    os.makedirs(recon_dir, exist_ok=True)

    # Load images
    transform = tvT.Compose([
        tvT.Resize((args.secret_size, args.secret_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])
    full_dataset = datasets.ImageFolder(args.src, transform=transform)
    n = min(args.n, len(full_dataset))
    dataset = Subset(full_dataset, list(range(n)))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Testing {n} images from {args.src}")
    print(f"Secret size: {args.secret_size}x{args.secret_size}")
    print(f"Saving to disk: {args.out}/{{scenes,lensless,recon_gt}}/")

    # LPIPS model
    lpips_fn = None
    if LPIPS_AVAILABLE:
        lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    # Collect metrics
    all_psnr, all_ssim, all_lpips = [], [], []
    all_scenes, all_lensless, all_recons = [], [], []
    metrics_list = []
    global_idx = 0

    # ══════════════════════════════════════════════════════
    #  PASS 1: Scene → Lensless → Save to disk
    # ══════════════════════════════════════════════════════
    print(f"\n── Pass 1: Converting scenes to lensless and saving to disk ──")

    for batch_idx, (images, _) in enumerate(loader):
        images = images.to(device)

        with torch.no_grad():
            lensless = lenslessConverter.convert_into_lensless(images).to(device)

        images_01 = images.clamp(0, 1)

        for k in range(images.size(0)):
            fname = f"{global_idx:05d}"
            tensor_to_pil(images_01[k]).save(os.path.join(scenes_dir, f"{fname}.png"))

            # CHANGED: save raw lensless tensor as .npy, no clamp, no PNG, no uint8
            save_lensless_npy(lensless[k], os.path.join(lensless_dir, f"{fname}.npy"))

            global_idx += 1

        if (batch_idx + 1) % 5 == 0:
            print(f"  Saved {global_idx}/{n} lensless arrays to disk")

    print(f"  Done: {global_idx} images saved to {lensless_dir}")

    # ══════════════════════════════════════════════════════
    #  PASS 2: Read lensless from disk → Reconstruct → Metrics
    # ══════════════════════════════════════════════════════
    print(f"\n── Pass 2: Reading lensless from disk, reconstructing, measuring quality ──")

    # CHANGED: Load saved lensless .npy arrays from disk
    lensless_dataset = LenslessNPYDataset(
        lensless_dir=lensless_dir,
        scenes_dir=scenes_dir,
    )

    lensless_loader = DataLoader(
        lensless_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    recon_idx = 0
    for batch_idx, (lensless_from_disk, scenes_from_disk) in enumerate(lensless_loader):
        lensless_from_disk = lensless_from_disk.to(device)
        scenes_from_disk = scenes_from_disk.to(device)

        # Reconstruct from the disk-loaded lensless images
        with torch.no_grad():
            recon = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(
                lensless_from_disk
            ).to(device)

        scenes_01 = scenes_from_disk.clamp(0, 1)
        recon_01 = recon.clamp(0, 1)

        # Metrics: reconstruction (from disk lensless) vs original scene
        psnr_vals = per_image_psnr(recon_01, scenes_01)
        ssim_vals = per_image_ssim(recon_01, scenes_01)
        lpips_vals = per_image_lpips(recon_01, scenes_01, lpips_fn)

        all_psnr.extend(psnr_vals)
        all_ssim.extend(ssim_vals)
        all_lpips.extend(lpips_vals)

        # Save reconstructions to disk
        for k in range(recon_01.size(0)):
            fname = f"{recon_idx:05d}.png"
            tensor_to_pil(recon_01[k]).save(os.path.join(recon_dir, fname))
            metrics_list.append({
                "psnr": psnr_vals[k],
                "ssim": ssim_vals[k],
                "lpips": lpips_vals[k],
            })
            recon_idx += 1

        # Store first batch for visualization
        if batch_idx == 0:
            all_scenes = scenes_01.cpu()
            all_lensless = lensless_from_disk.cpu()
            all_recons = recon_01.cpu()

        if (batch_idx + 1) % 5 == 0:
            print(f"  Reconstructed {recon_idx}/{n} images from disk")

    # ── Summary ──
    print(f"\n{'='*60}")
    print(f"Lensless Pipeline Quality — {n} images")
    print(f"{'='*60}")
    print(f"  PSNR:  {np.mean(all_psnr):.2f} ± {np.std(all_psnr):.2f} dB")
    print(f"         min: {np.min(all_psnr):.2f}  max: {np.max(all_psnr):.2f}")
    if SSIM_AVAILABLE:
        print(f"  SSIM:  {np.mean(all_ssim):.4f} ± {np.std(all_ssim):.4f}")
        print(f"         min: {np.min(all_ssim):.4f}  max: {np.max(all_ssim):.4f}")
    if LPIPS_AVAILABLE:
        print(f"  LPIPS: {np.mean(all_lpips):.4f} ± {np.std(all_lpips):.4f}")
        print(f"         min: {np.min(all_lpips):.4f}  max: {np.max(all_lpips):.4f}")
    print(f"{'='*60}")

    # ── Save CSV ──
    csv_path = os.path.join(args.out, "per_image_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_idx", "psnr", "ssim", "lpips"])
        writer.writeheader()
        for i, m in enumerate(metrics_list):
            writer.writerow({"image_idx": i, **m})
    print(f"\nPer-image metrics saved: {csv_path}")

    # ── Save summary ──
    summary_path = os.path.join(args.out, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Lensless Pipeline Quality Check\n")
        f.write(f"Source: {args.src}\n")
        f.write(f"N images: {n}\n")
        f.write(f"Secret size: {args.secret_size}x{args.secret_size}\n")
        f.write(f"Device: {device}\n\n")
        f.write(f"PSNR:  {np.mean(all_psnr):.2f} ± {np.std(all_psnr):.2f} dB\n")
        f.write(f"       min: {np.min(all_psnr):.2f}  max: {np.max(all_psnr):.2f}\n")
        if SSIM_AVAILABLE:
            f.write(f"SSIM:  {np.mean(all_ssim):.4f} ± {np.std(all_ssim):.4f}\n")
        if LPIPS_AVAILABLE:
            f.write(f"LPIPS: {np.mean(all_lpips):.4f} ± {np.std(all_lpips):.4f}\n")
    print(f"Summary saved: {summary_path}")

    # ── Plots ──
    plot_samples(
        all_scenes, all_lensless, all_recons, metrics_list,
        save_path=os.path.join(args.out, "sample_grid.png"),
        n=min(8, len(all_scenes)),
    )
    print(f"Sample grid saved: {os.path.join(args.out, 'sample_grid.png')}")

    plot_histograms(
        all_psnr, all_ssim, all_lpips,
        save_path=os.path.join(args.out, "metric_histograms.png"),
    )
    print(f"Histograms saved: {os.path.join(args.out, 'metric_histograms.png')}")

    print(f"\nAll outputs in: {args.out}/")


if __name__ == "__main__":
    main()