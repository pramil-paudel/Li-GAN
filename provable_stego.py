"""
provable_stego_3x4.py
======================
Single 3x4 grid for Provable Steganographic Evaluation.

Includes automatic image-range correction so tanh HNet outputs in [-1,1]
are converted to [0,1] before cover/container comparison.

This script builds the 12 figures requested for cover-to-container discovery:

A. Cover-to-Container Residual
B. Pixel Distribution Similarity
C. High-Pass Residual Analysis
D. Block-DCT Coefficient Shift
E. FFT Magnitude Difference
F. FFT Phase Difference
G. Frequency-Band Energy Ratio
H. Statistical Divergence
I. Kolmogorov-Smirnov Test
J. Maximum Mean Discrepancy
K. Cover-Container Correlation
L. Embedding Footprint Map

It can run in two modes:
  1) Network mode: uses your Hnet/Rnet + forward_h_r to produce containers.
  2) Folder mode: pass --cover_dir and --container_dir to evaluate saved pairs.

Example network mode:
  python provable_stego_3x4.py \
    --ckpt_dir /home/p522p287/scratch/CODE/Li-GAN/training/g017_Mar_31_2026_01-52-53_AM_test/checkPoints \
    --data_dir /scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/ \
    --out_dir ./provable_eval_out \
    --n_sample 100

Example folder mode:
  python provable_stego_3x4.py \
    --cover_dir ./covers \
    --container_dir ./containers \
    --out_dir ./provable_eval_out \
    --n_sample 100
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scipy.fftpack import dct
from scipy.ndimage import convolve
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy, ks_2samp, pearsonr, wasserstein_distance

# Optional project imports. These are used only in network mode.
try:
    from stego.HidingNetworkNew128 import SwinHidingNet6Ch_Secret128
    from stego.SwinRevealNew128 import RevealNet128
    from stego_run import load_folders, forward_h_r
    _NETS_AVAILABLE = True
except Exception as e:
    _NETS_AVAILABLE = False
    _NET_IMPORT_ERR = str(e)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", default="/home/p522p287/scratch/CODE/Li-GAN/training/"
                                      "g017_Mar_31_2026_01-52-53_AM_test/checkPoints")
    p.add_argument("--data_dir", default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--cover_dir", default=None, help="Optional folder of benign cover images.")
    p.add_argument("--container_dir", default=None, help="Optional folder of generated container/stego images.")
    p.add_argument("--out_dir", default="./provable_eval_out")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--n_sample", type=int, default=80)
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--block", type=int, default=8, help="Block size for local DCT analysis.")
    p.add_argument("--n_bands", type=int, default=24, help="Number of radial frequency bands.")
    p.add_argument("--max_points", type=int, default=200000, help="Max sampled points for histograms/tests.")
    p.add_argument("--mmd_points", type=int, default=1500, help="Max points for MMD calculation.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_panels", action="store_true", help="Also save each panel separately.")
    p.add_argument("--demo", action="store_true", help="Run a synthetic demo if networks/folders are unavailable.")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Data loading
# -----------------------------------------------------------------------------
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def list_images(path: str) -> List[str]:
    files = [str(Path(path) / f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMG_EXT)]
    return files


def pil_to_tensor(img: Image.Image, size: int) -> torch.Tensor:
    """Resize PIL RGB image and return C,H,W float tensor in [0,1]."""
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()

def tensor_to_01_auto(x: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Convert a tensor image to [0,1] without destroying negative tanh outputs.

    Why this matters:
      - PIL/folder images are already [0,1].
      - Many HNet checkpoints output containers through tanh, i.e. [-1,1].
      - Direct clamp(0,1) on tanh output crushes all negative pixels to 0,
        creating a fake histogram spike and invalid steganalysis metrics.

    The conversion is conservative:
      [0,1]       -> unchanged except final clamp
      [-1,1]      -> (x + 1) / 2
      [0,255]     -> x / 255
      otherwise   -> min-max normalization fallback, with a warning
    """
    t = x.detach().float().cpu()
    safe = torch.nan_to_num(t)
    mn = float(safe.min())
    mx = float(safe.max())

    # Already normal image range.
    if mn >= -1e-4 and mx <= 1.0 + 1e-4:
        return t.clamp(0.0, 1.0)

    # Common network/tanh range.
    if mn >= -1.25 and mx <= 1.25 and mn < -0.05:
        return ((t + 1.0) / 2.0).clamp(0.0, 1.0)

    # Common uint-like tensor range.
    if mn >= -1e-4 and mx <= 255.0 + 1e-4 and mx > 1.5:
        return (t / 255.0).clamp(0.0, 1.0)

    # Fallback for unexpected ranges. This is better than clamping, but should
    # be inspected because it changes contrast scale.
    denom = mx - mn
    if denom < 1e-8:
        print(f"[WARN] {name} has nearly constant value range [{mn:.4f}, {mx:.4f}].")
        return torch.zeros_like(t)
    print(f"[WARN] {name} has unexpected range [{mn:.4f}, {mx:.4f}]; using min-max normalization.")
    return ((t - mn) / denom).clamp(0.0, 1.0)


def tensor_range_str(x: torch.Tensor) -> str:
    t = x.detach().float()
    return f"min={float(t.min()):+.4f}, max={float(t.max()):+.4f}, mean={float(t.mean()):+.4f}"


def make_tfm(size: int):
    return lambda img: pil_to_tensor(img, size)


class PairedImageFolder(Dataset):
    def __init__(self, cover_dir: str, second_dir: str, image_size: int):
        self.covers = list_images(cover_dir)
        self.seconds = list_images(second_dir)
        if len(self.covers) == 0:
            raise RuntimeError(f"No cover images found in {cover_dir}")
        if len(self.seconds) == 0:
            raise RuntimeError(f"No second images found in {second_dir}")
        self.tfm = make_tfm(image_size)

    def __len__(self):
        return len(self.covers)

    def __getitem__(self, i):
        c = Image.open(self.covers[i]).convert("RGB")
        s = Image.open(self.seconds[i % len(self.seconds)]).convert("RGB")
        return self.tfm(c), self.tfm(s)


def get_project_loader(data_dir: str, batch_size: int, image_size: int):
    """Matches your existing loader logic, but also supports data_dir/test/cover + data_dir/test/secret."""
    cd = os.path.join(data_dir, "test", "cover")
    sd = os.path.join(data_dir, "test", "secret")
    if os.path.isdir(cd) and os.path.isdir(sd):
        ds = PairedImageFolder(cd, sd, image_size)
        print(f"[OK] Found paired test folders: {cd} and {sd} ({len(ds)} covers)")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=min(4, os.cpu_count() or 1), pin_memory=True)

    if _NETS_AVAILABLE:
        print("[OK] Using project load_folders(data_dir, ...)")
        _, _, _, _, tc, ts = load_folders(data_dir, batch_size, min(4, os.cpu_count() or 1))

        class _Zipped:
            def __init__(self, a, b):
                self.a, self.b = a, b
            def __iter__(self):
                return zip(iter(self.a), iter(self.b))
            def __len__(self):
                return min(len(self.a), len(self.b))

        return _Zipped(tc, ts)

    raise RuntimeError("No valid data loader found. Use --cover_dir/--container_dir, or run inside your project.")


def build_networks(ckpt_dir: str, device: torch.device):
    if not _NETS_AVAILABLE:
        raise RuntimeError(f"Network modules not available: {_NET_IMPORT_ERR}")

    Hnet = SwinHidingNet6Ch_Secret128(
        mid_channels=112, patch_size=4, num_groups=3, inner_layers=2,
        win=8, num_heads=8, mlp_ratio=4.0, drop=0.0, attn_drop=0.0,
        drop_path=0.02, use_film=True, pad=0, res_scale=0.45,
        secret_inject_gain=0.6, no_clamp_train=True,
    ).to(device)

    Rnet = RevealNet128(
        embed_dim=128, depth=8, num_heads=8,
        window_size=8, mlp_ratio=4.0, scale_hpf=2.8,
    ).to(device)

    for name, net, fname in [("Hnet", Hnet, "netH.pth"), ("Rnet", Rnet, "netR.pth")]:
        p = os.path.join(ckpt_dir, fname)
        if os.path.exists(p):
            net.load_state_dict(torch.load(p, map_location="cpu"), strict=(name == "Rnet"))
            print(f"[OK] Loaded {name}: {p}")
        else:
            print(f"[WARN] {fname} not found at {p}")

    Hnet.eval(); Rnet.eval()
    return Hnet, Rnet


@torch.no_grad()
def collect_from_network(args) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    device = torch.device(args.device)
    Hnet, Rnet = build_networks(args.ckpt_dir, device)
    loader = get_project_loader(args.data_dir, args.batch_size, args.image_size)

    covers, containers = [], []
    collected = 0
    for batch in loader:
        if collected >= args.n_sample:
            break

        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            a, b = batch
            cov_b = (a[0] if isinstance(a, (tuple, list)) else a).to(device)
            sec_b = (b[0] if isinstance(b, (tuple, list)) else b).to(device)
        else:
            continue

        result = forward_h_r(Hnet, Rnet, cov_b, sec_b, device, stage_train=False)
        cont_b = result[0]

        if collected == 0:
            print(f"[range/raw] cover batch     : {tensor_range_str(cov_b)}")
            print(f"[range/raw] container batch : {tensor_range_str(cont_b)}")
            if float(cont_b.min()) < -0.05:
                print("[range/fix] Container appears to be tanh output [-1,1]; converting with (x+1)/2 before evaluation.")

        for i in range(cov_b.size(0)):
            if collected >= args.n_sample:
                break
            covers.append(tensor_to_01_auto(cov_b[i], name="cover"))
            containers.append(tensor_to_01_auto(cont_b[i], name="container"))
            collected += 1

        print(f"  collected {collected}/{args.n_sample}", end="\r")

    print(f"\n[OK] Collected {collected} cover/container pairs from network.")
    if collected == 0:
        raise RuntimeError("No pairs collected. Check data_dir, checkpoint, and forward_h_r.")
    return covers, containers


def collect_from_folders(args) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    ds = PairedImageFolder(args.cover_dir, args.container_dir, args.image_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=min(4, os.cpu_count() or 1), pin_memory=True)
    covers, containers = [], []
    collected = 0
    for c, y in loader:
        for i in range(c.size(0)):
            if collected >= args.n_sample:
                break
            covers.append(tensor_to_01_auto(c[i], name="folder_cover"))
            containers.append(tensor_to_01_auto(y[i], name="folder_container"))
            collected += 1
        if collected >= args.n_sample:
            break
    print(f"[OK] Collected {collected} cover/container pairs from folders.")
    return covers, containers


def collect_demo(args) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Synthetic demo only for testing script layout. Do not report these values."""
    rng = np.random.default_rng(7)
    covers, containers = [], []
    for _ in range(args.n_sample):
        base = rng.random((3, args.image_size, args.image_size)).astype(np.float32)
        # Add slight high-frequency embedding-like perturbation.
        noise = rng.normal(0, 0.015, size=base.shape).astype(np.float32)
        noise = noise - convolve(noise, np.ones((1, 5, 5))/25.0, mode="reflect")
        y = np.clip(base + noise, 0, 1)
        covers.append(torch.from_numpy(base))
        containers.append(torch.from_numpy(y))
    print("[WARN] Running synthetic demo data. Do not use demo values in paper.")
    return covers, containers


# -----------------------------------------------------------------------------
# Numeric helpers
# -----------------------------------------------------------------------------
def stack_np(imgs: List[torch.Tensor]) -> np.ndarray:
    return np.stack([x.detach().cpu().float().numpy() for x in imgs], axis=0)  # N,C,H,W


def gray_np(x: np.ndarray) -> np.ndarray:
    # x: N,C,H,W or C,H,W
    if x.ndim == 4:
        return x.mean(axis=1)
    if x.ndim == 3:
        return x.mean(axis=0)
    return x


def sample_flat(x: np.ndarray, max_points: int, seed: int = 0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size <= max_points:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(arr.size, size=max_points, replace=False)
    return arr[idx]


def psnr_np(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10((data_range ** 2) / (mse + 1e-12))


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def hist_prob(x: np.ndarray, bins: int = 128, value_range=None) -> Tuple[np.ndarray, np.ndarray]:
    if value_range is None:
        lo, hi = np.nanpercentile(x, [0.5, 99.5])
        if abs(hi - lo) < 1e-12:
            lo, hi = float(np.nanmin(x)), float(np.nanmax(x) + 1e-9)
    else:
        lo, hi = value_range
    h, edges = np.histogram(x, bins=bins, range=(lo, hi), density=False)
    h = h.astype(np.float64) + 1e-12
    h = h / h.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    return h, centers


def distribution_metrics(a: np.ndarray, b: np.ndarray, bins: int = 128, value_range=None) -> Dict[str, float]:
    p, _ = hist_prob(a, bins=bins, value_range=value_range)
    q, _ = hist_prob(b, bins=bins, value_range=value_range)
    kl_pq = float(entropy(p, q))
    js = float(jensenshannon(p, q, base=np.e) ** 2)  # JS divergence, not distance
    wd = float(wasserstein_distance(sample_flat(a, 50000, 1), sample_flat(b, 50000, 2)))
    return {"kl": kl_pq, "js": js, "wasserstein": wd}


def highpass_gray(g: np.ndarray) -> np.ndarray:
    # g: N,H,W or H,W. Laplacian high-pass.
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
    if g.ndim == 3:
        return np.stack([convolve(g[i], kernel, mode="reflect") for i in range(g.shape[0])], axis=0)
    return convolve(g, kernel, mode="reflect")


def dct2(blocks: np.ndarray) -> np.ndarray:
    return dct(dct(blocks, axis=-1, norm="ortho"), axis=-2, norm="ortho")


def block_dct_coeffs(g: np.ndarray, block: int) -> np.ndarray:
    """Return DCT coefficients as [num_blocks_total, block, block] for grayscale N,H,W."""
    if g.ndim == 2:
        g = g[None]
    N, H, W = g.shape
    Hc = (H // block) * block
    Wc = (W // block) * block
    g = g[:, :Hc, :Wc]
    # N, H//B, B, W//B, B -> total_blocks, B, B
    patches = g.reshape(N, Hc // block, block, Wc // block, block).transpose(0, 1, 3, 2, 4)
    patches = patches.reshape(-1, block, block)
    return dct2(patches)


def block_dct_shift_map(gc: np.ndarray, gy: np.ndarray, block: int) -> np.ndarray:
    dc = block_dct_coeffs(gc, block)
    dy = block_dct_coeffs(gy, block)
    return np.mean(np.abs(dc - dy), axis=0)


def block_dct_energy_footprint(gc: np.ndarray, gy: np.ndarray, block: int) -> np.ndarray:
    """Per-pixel footprint from local DCT difference energy, assigned per block."""
    if gc.ndim == 2:
        gc = gc[None]
        gy = gy[None]
    N, H, W = gc.shape
    Hc = (H // block) * block
    Wc = (W // block) * block
    out = np.zeros((Hc, Wc), dtype=np.float64)
    for i in range(N):
        c = gc[i, :Hc, :Wc]
        y = gy[i, :Hc, :Wc]
        blocks_c = c.reshape(Hc // block, block, Wc // block, block).transpose(0, 2, 1, 3)
        blocks_y = y.reshape(Hc // block, block, Wc // block, block).transpose(0, 2, 1, 3)
        d = np.abs(dct2(blocks_c) - dct2(blocks_y))
        # suppress DC so map reflects local embedding footprint rather than brightness shift
        d[:, :, 0, 0] = 0
        e = d.mean(axis=(-1, -2))
        for r in range(Hc // block):
            for col in range(Wc // block):
                out[r*block:(r+1)*block, col*block:(col+1)*block] += e[r, col]
    return out / max(N, 1)


def radial_grid(H: int, W: int):
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r = r / (min(cy, cx) + 1e-12)
    return r


def radial_profile(values: np.ndarray, n_bands: int) -> Tuple[np.ndarray, np.ndarray]:
    """values: H,W. Returns band mids and mean value per radial band."""
    H, W = values.shape
    r = radial_grid(H, W)
    edges = np.linspace(0, 1, n_bands + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_bands, dtype=np.float64)
    for i in range(n_bands):
        m = (r >= edges[i]) & (r < edges[i+1])
        prof[i] = float(np.mean(values[m])) if np.any(m) else 0.0
    return mids, prof


def mean_fft_stats(gc: np.ndarray, gy: np.ndarray, n_bands: int):
    """Return mean radial profiles for magnitude diff, phase diff, and diff-energy ratios."""
    N, H, W = gc.shape
    mag_acc = np.zeros(n_bands)
    phase_acc = np.zeros(n_bands)
    diff_energy_acc = np.zeros(n_bands)
    band_mids = None

    for i in range(N):
        Fc = np.fft.fftshift(np.fft.fft2(gc[i]))
        Fy = np.fft.fftshift(np.fft.fft2(gy[i]))
        mag_diff = np.abs(np.log1p(np.abs(Fy)) - np.log1p(np.abs(Fc)))
        phase_diff = np.abs(np.angle(np.exp(1j * (np.angle(Fy) - np.angle(Fc)))))
        Fd = np.fft.fftshift(np.fft.fft2(gy[i] - gc[i]))
        diff_energy = np.abs(Fd) ** 2

        band_mids, mprof = radial_profile(mag_diff, n_bands)
        _, pprof = radial_profile(phase_diff, n_bands)
        _, eprof = radial_profile(diff_energy, n_bands)
        mag_acc += mprof
        phase_acc += pprof
        diff_energy_acc += eprof

    return band_mids, mag_acc / N, phase_acc / N, diff_energy_acc / N


def band_energy_ratios(diff_energy_profile: np.ndarray, band_mids: np.ndarray) -> Dict[str, float]:
    total = float(np.sum(diff_energy_profile) + 1e-12)
    return {
        "LF": float(np.sum(diff_energy_profile[band_mids < 0.15]) / total * 100.0),
        "MF": float(np.sum(diff_energy_profile[(band_mids >= 0.15) & (band_mids < 0.45)]) / total * 100.0),
        "HF": float(np.sum(diff_energy_profile[band_mids >= 0.45]) / total * 100.0),
    }


def mmd_rbf_1d(x: np.ndarray, y: np.ndarray, max_points: int = 1500, seed: int = 0) -> float:
    x = sample_flat(x, max_points, seed=seed).astype(np.float64)
    y = sample_flat(y, max_points, seed=seed+1).astype(np.float64)
    if x.size < 5 or y.size < 5:
        return float("nan")
    # Standardize for stable median heuristic.
    both = np.concatenate([x, y])
    mu, sig = both.mean(), both.std() + 1e-12
    x = ((x - mu) / sig)[:, None]
    y = ((y - mu) / sig)[:, None]
    z = np.concatenate([x, y], axis=0)
    # Median heuristic from a subset.
    sub = z[np.random.default_rng(seed).choice(z.shape[0], size=min(600, z.shape[0]), replace=False)]
    dsub = (sub - sub.T) ** 2
    sigma2 = float(np.median(dsub[dsub > 0]))
    if not np.isfinite(sigma2) or sigma2 <= 1e-12:
        sigma2 = 1.0
    gamma = 1.0 / (2.0 * sigma2)

    Kxx = np.exp(-gamma * (x - x.T) ** 2)
    Kyy = np.exp(-gamma * (y - y.T) ** 2)
    Kxy = np.exp(-gamma * (x - y.T) ** 2)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


# -----------------------------------------------------------------------------
# Main 3x4 evaluation
# -----------------------------------------------------------------------------
def compute_all_metrics(covers: List[torch.Tensor], containers: List[torch.Tensor], args):
    C = stack_np(covers)
    Y = stack_np(containers)
    Gc = gray_np(C)
    Gy = gray_np(Y)

    N, Ch, H, W = C.shape
    diff_rgb = np.abs(C - Y)
    diff_gray = np.abs(Gc - Gy)
    mean_residual_map = diff_gray.mean(axis=0)
    mae = float(np.mean(diff_rgb))
    mse = float(np.mean((C - Y) ** 2))
    psnr = psnr_np(C, Y)

    # Pixel distributions.
    pix_c = sample_flat(C, args.max_points, 10)
    pix_y = sample_flat(Y, args.max_points, 11)
    pix_metrics = distribution_metrics(pix_c, pix_y, bins=128, value_range=(0, 1))
    ks_pix = ks_2samp(pix_c, pix_y, alternative="two-sided", mode="auto")

    # High-pass features.
    hp_c = highpass_gray(Gc)
    hp_y = highpass_gray(Gy)
    hp_diff_map = np.mean(np.abs(hp_c - hp_y), axis=0)
    hp_c_s = sample_flat(hp_c, args.max_points, 20)
    hp_y_s = sample_flat(hp_y, args.max_points, 21)
    hp_range = tuple(np.nanpercentile(np.concatenate([hp_c_s, hp_y_s]), [0.5, 99.5]))
    hp_metrics = distribution_metrics(hp_c_s, hp_y_s, bins=128, value_range=hp_range)
    ks_hp = ks_2samp(hp_c_s, hp_y_s, alternative="two-sided", mode="auto")

    # DCT features.
    dct_shift = block_dct_shift_map(Gc, Gy, args.block)
    dct_c = block_dct_coeffs(Gc, args.block)
    dct_y = block_dct_coeffs(Gy, args.block)
    dct_c_abs = sample_flat(np.abs(dct_c), args.max_points, 30)
    dct_y_abs = sample_flat(np.abs(dct_y), args.max_points, 31)
    dct_range = tuple(np.nanpercentile(np.concatenate([dct_c_abs, dct_y_abs]), [0.5, 99.5]))
    dct_metrics = distribution_metrics(dct_c_abs, dct_y_abs, bins=128, value_range=dct_range)
    ks_dct = ks_2samp(dct_c_abs, dct_y_abs, alternative="two-sided", mode="auto")

    # FFT features.
    band_mids, mag_prof, phase_prof, diff_energy_prof = mean_fft_stats(Gc, Gy, args.n_bands)
    band_ratios = band_energy_ratios(diff_energy_prof, band_mids)

    # FFT magnitude distribution for statistical tests.
    fft_mag_c, fft_mag_y = [], []
    for i in range(N):
        fft_mag_c.append(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(Gc[i])))))
        fft_mag_y.append(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(Gy[i])))))
    fft_mag_c = np.stack(fft_mag_c)
    fft_mag_y = np.stack(fft_mag_y)
    fm_c_s = sample_flat(fft_mag_c, args.max_points, 40)
    fm_y_s = sample_flat(fft_mag_y, args.max_points, 41)
    fm_range = tuple(np.nanpercentile(np.concatenate([fm_c_s, fm_y_s]), [0.5, 99.5]))
    fft_metrics = distribution_metrics(fm_c_s, fm_y_s, bins=128, value_range=fm_range)
    ks_fft = ks_2samp(fm_c_s, fm_y_s, alternative="two-sided", mode="auto")

    # MMD values.
    mmd = {
        "Pixel": mmd_rbf_1d(pix_c, pix_y, args.mmd_points, 100),
        "Residual": mmd_rbf_1d(hp_c_s, hp_y_s, args.mmd_points, 110),
        "DCT": mmd_rbf_1d(dct_c_abs, dct_y_abs, args.mmd_points, 120),
        "FFT-mag": mmd_rbf_1d(fm_c_s, fm_y_s, args.mmd_points, 130),
    }

    # Correlation.
    corr_c = sample_flat(C, args.max_points, 50)
    corr_y = sample_flat(Y, args.max_points, 51)
    # Use same random locations for correct paired correlation.
    flat_c = C.ravel()
    flat_y = Y.ravel()
    rng = np.random.default_rng(52)
    idx = rng.choice(flat_c.size, size=min(args.max_points, flat_c.size), replace=False)
    paired_c = flat_c[idx]
    paired_y = flat_y[idx]
    r_val, r_p = pearsonr(paired_c, paired_y)

    # Embedding footprint map.
    dct_fp = block_dct_energy_footprint(Gc, Gy, args.block)
    Hc, Wc = dct_fp.shape
    footprint = (
        0.45 * normalize01(mean_residual_map[:Hc, :Wc]) +
        0.35 * normalize01(hp_diff_map[:Hc, :Wc]) +
        0.20 * normalize01(dct_fp)
    )
    footprint = normalize01(footprint)

    metrics = {
        "n_pairs": int(N),
        "image_shape": [int(Ch), int(H), int(W)],
        "cover_container_mae": mae,
        "cover_container_mse": mse,
        "cover_container_psnr_db": psnr,
        "pixel": {**pix_metrics, "ks_D": float(ks_pix.statistic), "ks_p": float(ks_pix.pvalue)},
        "highpass": {**hp_metrics, "ks_D": float(ks_hp.statistic), "ks_p": float(ks_hp.pvalue)},
        "dct_abs": {**dct_metrics, "ks_D": float(ks_dct.statistic), "ks_p": float(ks_dct.pvalue)},
        "fft_magnitude": {**fft_metrics, "ks_D": float(ks_fft.statistic), "ks_p": float(ks_fft.pvalue)},
        "frequency_band_delta_energy_percent": band_ratios,
        "mmd2": mmd,
        "pearson_r": float(r_val),
        "pearson_p": float(r_p),
        "mean_highpass_abs_delta": float(np.mean(np.abs(hp_c - hp_y))),
        "mean_dct_coeff_abs_shift": float(np.mean(dct_shift)),
        "mean_fft_mag_delta": float(np.mean(mag_prof)),
        "mean_fft_phase_delta_rad": float(np.mean(phase_prof)),
        "footprint_mean": float(np.mean(footprint)),
        "footprint_p95": float(np.percentile(footprint, 95)),
    }

    data = {
        "C": C, "Y": Y, "Gc": Gc, "Gy": Gy,
        "mean_residual_map": mean_residual_map,
        "pix_c": pix_c, "pix_y": pix_y,
        "hp_diff_map": hp_diff_map,
        "hp_c_s": hp_c_s, "hp_y_s": hp_y_s,
        "dct_shift": dct_shift,
        "band_mids": band_mids,
        "mag_prof": mag_prof,
        "phase_prof": phase_prof,
        "diff_energy_prof": diff_energy_prof,
        "band_ratios": band_ratios,
        "divergences": {
            "Pixel": pix_metrics,
            "Residual": hp_metrics,
            "DCT": dct_metrics,
            "FFT-mag": fft_metrics,
        },
        "ks": {
            "Pixel": (float(ks_pix.statistic), float(ks_pix.pvalue)),
            "Residual": (float(ks_hp.statistic), float(ks_hp.pvalue)),
            "DCT": (float(ks_dct.statistic), float(ks_dct.pvalue)),
            "FFT-mag": (float(ks_fft.statistic), float(ks_fft.pvalue)),
        },
        "mmd": mmd,
        "paired_c": paired_c,
        "paired_y": paired_y,
        "footprint": footprint,
    }
    return metrics, data


def add_panel_letter(ax, letter: str):
    ax.text(-0.08, 1.08, letter, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="top", ha="left")


def make_3x4_figure(metrics: Dict, data: Dict, out_dir: str, save_panels: bool = False):
    os.makedirs(out_dir, exist_ok=True)

    # Clean, publication-style defaults.
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDDDDD",
        "grid.linestyle": "--",
        "grid.linewidth": 0.35,
        "savefig.dpi": 350,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.6), constrained_layout=True)
    ax = axes.ravel()

    # A. Cover-to-container residual.
    im0 = ax[0].imshow(data["mean_residual_map"], cmap="magma")
    ax[0].set_title("Cover-to-Container Residual")
    ax[0].set_xticks([]); ax[0].set_yticks([]); ax[0].grid(False)
    ax[0].text(0.02, 0.98,
               f"MAE={metrics['cover_container_mae']:.4f}\nPSNR={metrics['cover_container_psnr_db']:.2f} dB",
               transform=ax[0].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.02)
    add_panel_letter(ax[0], "A")

    # B. Pixel distribution similarity.
    bins = np.linspace(0, 1, 100)
    ax[1].hist(data["pix_c"], bins=bins, density=True, histtype="step", linewidth=1.4, label="Cover")
    ax[1].hist(data["pix_y"], bins=bins, density=True, histtype="step", linewidth=1.4, label="Container")
    ax[1].set_title("Pixel Distribution Similarity")
    ax[1].set_xlabel("RGB intensity")
    ax[1].set_ylabel("Density")
    ax[1].legend(loc="upper right")
    ax[1].text(0.03, 0.97,
               f"JS={metrics['pixel']['js']:.2e}\nKL={metrics['pixel']['kl']:.2e}",
               transform=ax[1].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    add_panel_letter(ax[1], "B")

    # C. High-pass residual map.
    im2 = ax[2].imshow(data["hp_diff_map"], cmap="viridis")
    ax[2].set_title("High-Pass Residual Analysis")
    ax[2].set_xticks([]); ax[2].set_yticks([]); ax[2].grid(False)
    ax[2].text(0.02, 0.98,
               f"mean |ΔHP|={metrics['mean_highpass_abs_delta']:.4f}\nJS={metrics['highpass']['js']:.2e}",
               transform=ax[2].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.02)
    add_panel_letter(ax[2], "C")

    # D. Block-DCT coefficient shift.
    im3 = ax[3].imshow(data["dct_shift"], cmap="inferno")
    ax[3].set_title(f"Block-DCT Coefficient Shift ({data['dct_shift'].shape[0]}×{data['dct_shift'].shape[1]})")
    ax[3].set_xlabel("DCT frequency index v")
    ax[3].set_ylabel("DCT frequency index u")
    ax[3].grid(False)
    ax[3].text(0.02, 0.98,
               f"mean={metrics['mean_dct_coeff_abs_shift']:.3e}",
               transform=ax[3].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    fig.colorbar(im3, ax=ax[3], fraction=0.046, pad=0.02)
    add_panel_letter(ax[3], "D")

    # E. FFT magnitude difference.
    ax[4].plot(data["band_mids"], data["mag_prof"], marker="o", markevery=4, linewidth=1.3)
    ax[4].set_title("FFT Magnitude Difference")
    ax[4].set_xlabel("Normalised radial frequency")
    ax[4].set_ylabel("mean |Δ log-mag|")
    ax[4].text(0.03, 0.97,
               f"mean={metrics['mean_fft_mag_delta']:.3e}",
               transform=ax[4].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    add_panel_letter(ax[4], "E")

    # F. FFT phase difference.
    ax[5].plot(data["band_mids"], data["phase_prof"], marker="s", markevery=4, linewidth=1.3)
    ax[5].set_title("FFT Phase Difference")
    ax[5].set_xlabel("Normalised radial frequency")
    ax[5].set_ylabel("mean wrapped |Δphase| (rad)")
    ax[5].text(0.03, 0.97,
               f"mean={metrics['mean_fft_phase_delta_rad']:.3f} rad",
               transform=ax[5].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    add_panel_letter(ax[5], "F")

    # G. Frequency-band energy ratio.
    labels = list(data["band_ratios"].keys())
    vals = [data["band_ratios"][k] for k in labels]
    ax[6].bar(labels, vals)
    ax[6].set_title("Frequency-Band Energy Ratio")
    ax[6].set_ylabel("Δ energy share (%)")
    for i, v in enumerate(vals):
        ax[6].text(i, v + max(vals) * 0.03, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax[6].set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
    ax[6].text(0.03, 0.97, "LF<0.15\nMF 0.15–0.45\nHF≥0.45",
               transform=ax[6].transAxes, va="top", ha="left",
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    add_panel_letter(ax[6], "G")

    # H. Statistical divergence.
    spaces = list(data["divergences"].keys())
    js_vals = [data["divergences"][s]["js"] for s in spaces]
    kl_vals = [data["divergences"][s]["kl"] for s in spaces]
    x = np.arange(len(spaces))
    w = 0.36
    ax[7].bar(x - w/2, js_vals, width=w, label="JS")
    ax[7].bar(x + w/2, kl_vals, width=w, label="KL")
    ax[7].set_yscale("log")
    ax[7].set_xticks(x); ax[7].set_xticklabels(spaces, rotation=20, ha="right")
    ax[7].set_title("Statistical Divergence")
    ax[7].set_ylabel("Divergence, log scale")
    ax[7].legend()
    add_panel_letter(ax[7], "H")

    # I. K-S test.
    ks_D = [data["ks"][s][0] for s in spaces]
    ks_p = [max(data["ks"][s][1], 1e-300) for s in spaces]
    neg_log_p = [-math.log10(v) for v in ks_p]
    ax[8].bar(x, neg_log_p)
    ax[8].set_xticks(x); ax[8].set_xticklabels(spaces, rotation=20, ha="right")
    ax[8].set_title("Kolmogorov--Smirnov Test")
    ax[8].set_ylabel(r"$-\log_{10}(p)$")
    # p=0.05 threshold.
    ax[8].axhline(-math.log10(0.05), linestyle="--", linewidth=1.0)
    for i, d in enumerate(ks_D):
        ax[8].text(i, neg_log_p[i] + max(neg_log_p) * 0.03 if max(neg_log_p) > 0 else 0.05,
                   f"D={d:.3f}", ha="center", va="bottom", fontsize=7)
    add_panel_letter(ax[8], "I")

    # J. MMD.
    mmd_vals = [data["mmd"][s] for s in spaces]
    ax[9].bar(spaces, mmd_vals)
    ax[9].set_title("Maximum Mean Discrepancy")
    ax[9].set_ylabel(r"MMD$^2$ (RBF)")
    ax[9].tick_params(axis="x", rotation=20)
    for tick in ax[9].get_xticklabels():
        tick.set_ha("right")
    for i, v in enumerate(mmd_vals):
        ax[9].text(i, v + max(mmd_vals) * 0.03 if max(mmd_vals) > 0 else 0.001,
                   f"{v:.2e}", ha="center", va="bottom", fontsize=7)
    add_panel_letter(ax[9], "J")

    # K. Cover-container correlation.
    rng = np.random.default_rng(77)
    n = min(6000, data["paired_c"].size)
    idx = rng.choice(data["paired_c"].size, size=n, replace=False)
    ax[10].scatter(data["paired_c"][idx], data["paired_y"][idx], s=2, alpha=0.25)
    ax[10].plot([0, 1], [0, 1], linestyle="--", linewidth=1.0)
    ax[10].set_title("Cover-Container Correlation")
    ax[10].set_xlabel("Cover pixel")
    ax[10].set_ylabel("Container pixel")
    ax[10].set_xlim(0, 1); ax[10].set_ylim(0, 1)
    ax[10].text(0.03, 0.97,
                f"Pearson r={metrics['pearson_r']:.6f}",
                transform=ax[10].transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    add_panel_letter(ax[10], "K")

    # L. Embedding footprint map.
    im11 = ax[11].imshow(data["footprint"], cmap="plasma")
    ax[11].set_title("Embedding Footprint Map")
    ax[11].set_xticks([]); ax[11].set_yticks([]); ax[11].grid(False)
    ax[11].text(0.02, 0.98,
                f"mean={metrics['footprint_mean']:.3f}\np95={metrics['footprint_p95']:.3f}",
                transform=ax[11].transAxes, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9))
    fig.colorbar(im11, ax=ax[11], fraction=0.046, pad=0.02)
    add_panel_letter(ax[11], "L")

    fig.suptitle("Provable Steganographic Evaluation: Cover-to-Container Distribution Discovery",
                 fontsize=15, fontweight="bold")

    png = os.path.join(out_dir, "provable_stego_3x4_grid.png")
    pdf = os.path.join(out_dir, "provable_stego_3x4_grid.pdf")
    fig.savefig(png, dpi=350, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved final grid: {png}")
    print(f"[OK] Saved final grid: {pdf}")

    return png, pdf


def main():
    args = get_args()
    out_dir = os.path.join(args.out_dir, "provable_stego_3x4")
    os.makedirs(out_dir, exist_ok=True)

    if args.demo:
        covers, containers = collect_demo(args)
    elif args.cover_dir and args.container_dir:
        covers, containers = collect_from_folders(args)
    else:
        covers, containers = collect_from_network(args)

    # Quick sanity check.
    C_np = stack_np(covers)
    Y_np = stack_np(containers)
    quick_psnr = psnr_np(C_np, Y_np)
    zero_frac_c = float(np.mean(C_np <= 1e-6))
    zero_frac_y = float(np.mean(Y_np <= 1e-6))
    one_frac_y = float(np.mean(Y_np >= 1.0 - 1e-6))
    print(f"[verify] Cover/Container PSNR = {quick_psnr:.2f} dB")
    print(f"[verify] zero fraction cover/container = {zero_frac_c:.4f} / {zero_frac_y:.4f}; container one fraction = {one_frac_y:.4f}")
    if quick_psnr > 55:
        print("[WARN] Cover and container are extremely close. Check if Hnet embedding was applied.")
    if quick_psnr < 18:
        print("[WARN] Container differs strongly from cover. If raw container was [-1,1], this script now converts it with (x+1)/2; otherwise check checkpoint/output range.")
    if zero_frac_y > max(0.10, zero_frac_c * 5.0):
        print("[WARN] Container still has a large zero spike after range conversion. Inspect Hnet output or saved container images.")

    metrics, data = compute_all_metrics(covers, containers, args)
    png, pdf = make_3x4_figure(metrics, data, out_dir, save_panels=args.save_panels)

    metrics_path = os.path.join(out_dir, "provable_stego_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] Saved metrics: {metrics_path}")

    print("\n=== Key values ===")
    print(f"N pairs                  : {metrics['n_pairs']}")
    print(f"Cover/Container PSNR     : {metrics['cover_container_psnr_db']:.2f} dB")
    print(f"MAE                      : {metrics['cover_container_mae']:.6f}")
    print(f"Pixel JS / KL            : {metrics['pixel']['js']:.3e} / {metrics['pixel']['kl']:.3e}")
    print(f"High-pass JS / KL        : {metrics['highpass']['js']:.3e} / {metrics['highpass']['kl']:.3e}")
    print(f"DCT JS / KL              : {metrics['dct_abs']['js']:.3e} / {metrics['dct_abs']['kl']:.3e}")
    print(f"FFT-mag JS / KL          : {metrics['fft_magnitude']['js']:.3e} / {metrics['fft_magnitude']['kl']:.3e}")
    print(f"Band Δ-energy LF/MF/HF   : "
          f"{metrics['frequency_band_delta_energy_percent']['LF']:.2f}% / "
          f"{metrics['frequency_band_delta_energy_percent']['MF']:.2f}% / "
          f"{metrics['frequency_band_delta_energy_percent']['HF']:.2f}%")
    print(f"Pearson r                : {metrics['pearson_r']:.6f}")
    print(f"Final PNG                : {png}")
    print(f"Final PDF                : {pdf}")


if __name__ == "__main__":
    main()
