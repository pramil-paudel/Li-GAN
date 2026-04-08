"""
steg_eval.py
============
Three-section evaluation pipeline for lensless steganography.

Output structure:
  out_dir/
    01_lensless_analysis/   — PSF physics: energy loss, MTF, max achievable PSNR
    02_cover_container/     — Embedding invisibility analysis
    03_secret_restoration/  — Secret recovery through steganographic pipeline

Each section is self-contained and tells one part of the story.
"""

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import fft2, fftshift
from sklearn.metrics import roc_curve, auc
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image

# ── network imports ───────────────────────────────────────────────────────────
try:
    from stego.HidingNetworkNew128 import SwinHidingNet6Ch_Secret128
    from stego.SwinRevealNew128 import RevealNet128
    from stego_run import load_folders, forward_h_r
    import lensless.lenslessConverterTwo as lenslessConverter
    _NETS_AVAILABLE = True
except ImportError:
    _NETS_AVAILABLE = False
    print("[warn] Network modules not found - running in DEMO mode.")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir",   default="/home/p522p287/scratch/CODE/Li-GAN/training/"
                                           "g017_Mar_31_2026_01-52-53_AM_test/checkPoints")
    p.add_argument("--data_dir",   default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--out_dir",    default="./eval_output_April_08")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--n_sample",   type=int, default=50)
    p.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Networks
# ══════════════════════════════════════════════════════════════════════════════
def build_networks(ckpt_dir, device):
    if _NETS_AVAILABLE:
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
    else:
        class _H(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(6, 3, 3, 1, 1), nn.Tanh())
            def forward(self, c, s): return self.c(torch.cat([c, s], 1))
        class _R(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(3, 3, 3, 1, 1), nn.Sigmoid())
            def forward(self, x): return self.c(x)
        Hnet, Rnet = _H().to(device), _R().to(device)

    for name, net, fname in [("Hnet", Hnet, "netH.pth"), ("Rnet", Rnet, "netR.pth")]:
        p = os.path.join(ckpt_dir, fname)
        if os.path.exists(p):
            net.load_state_dict(torch.load(p, map_location="cpu"),
                                strict=(name == "Rnet"))
            print(f"[OK] Loaded {name}")
        else:
            print(f"[!]  {fname} not found")
    Hnet.eval(); Rnet.eval()
    return Hnet, Rnet


# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════
_tfm = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])

class PairedFolderDataset(Dataset):
    def __init__(self, cover_dir, secret_dir):
        self.cp = sorted([os.path.join(cover_dir, f) for f in os.listdir(cover_dir)
                          if f.lower().endswith((".png",".jpg",".jpeg"))])
        self.sp = sorted([os.path.join(secret_dir, f) for f in os.listdir(secret_dir)
                          if f.lower().endswith((".png",".jpg",".jpeg"))])
    def __len__(self): return len(self.cp)
    def __getitem__(self, i):
        return (_tfm(Image.open(self.cp[i]).convert("RGB")),
                _tfm(Image.open(self.sp[i % len(self.sp)]).convert("RGB")))

def _dummy_loader(batch_size=4, n=64):
    class _S(Dataset):
        def __len__(self): return n
        def __getitem__(self, _): return torch.rand(3,128,128), torch.rand(3,128,128)
    return DataLoader(_S(), batch_size=batch_size, shuffle=False)

def get_loader(data_dir, batch_size):
    cd = os.path.join(data_dir, "test", "cover")
    sd = os.path.join(data_dir, "test", "secret")
    if os.path.isdir(cd) and os.path.isdir(sd):
        ds = PairedFolderDataset(cd, sd)
        print(f"[OK] {len(ds)} images from {cd}")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=min(4, os.cpu_count()), pin_memory=True)
    if _NETS_AVAILABLE:
        try:
            _, _, _, _, tc, ts = load_folders(data_dir, batch_size,
                                               min(4, os.cpu_count()))
            class _Z:
                def __init__(self, a, b): self._a, self._b = a, b
                def __iter__(self): return zip(iter(self._a), iter(self._b))
                def __len__(self): return min(len(self._a), len(self._b))
            return _Z(tc, ts)
        except Exception as e:
            print(f"[warn] load_folders failed: {e}")
    return _dummy_loader(batch_size)


# ══════════════════════════════════════════════════════════════════════════════
# Data collection
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_data(data_dir, batch_size, Hnet, Rnet, device, n_sample=50):
    """
    Fresh loader every call. Returns:
      secrets, lensless_secrets, covers, containers, rev_secrets
    All CPU tensors clamped [0,1].
    """
    loader = get_loader(data_dir, batch_size)
    secrets, lensless_list, covers, containers, rev_list, rev_lens_list, rec_lens_list = [], [], [], [], [], [], []
    collected = 0

    for batch in loader:
        if collected >= n_sample: break
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            a, b = batch
            cov_b = (a[0] if isinstance(a, (list, tuple)) else a).to(device)
            sec_b = (b[0] if isinstance(b, (list, tuple)) else b).to(device)
        else:
            continue

        if _NETS_AVAILABLE:
            result = forward_h_r(Hnet, Rnet, cov_b, sec_b,
                                 device, stage_train=False)
            # forward_h_r returns:
            # container, int_cont, loss_H, rev_secret, rev_partial, loss_R, rec_lensless
            # [0] container    — Hnet output (stego cover)
            # [1] int_cont     — not needed
            # [2] loss_H       — not needed
            # [3] rev_secret   — Rnet output in lensless domain (not used)
            # [4] rev_partial  — V7(Rnet) recovered scene domain ← use this
            # [5] loss_R       — not needed
            # [6] rec_lensless — V7(lensless) direct reconstruction (scene domain GT)
            # forward_h_r returns:
            # container, int_cont, loss_H, rev_secret, rev_partial, loss_R, rec_lensless
            cont     = result[0]   # container   — Hnet output (stego cover)
            # result[1] int_cont  — discard
            # result[2] loss_H    — discard
            rev_lens = result[3]   # rev_secret  — Rnet output, lensless domain
            rev      = result[4]   # rev_partial — partial reconstruction, pixel domain
            # result[5] loss_R    — discard
            rec_lens = result[6]   # rec_lensless — best direct recon from lensless, pixel domain

            # raw lensless for Section 1 MTF analysis
            lens = lenslessConverter.convert_into_lensless(sec_b)
        else:
            cont     = Hnet(cov_b, sec_b)
            rev_lens = Rnet(cont)
            rev      = rev_lens
            lens     = sec_b
            rec_lens = sec_b

        for i in range(cov_b.size(0)):
            if collected >= n_sample: break
            secrets.append(sec_b[i].cpu().clamp(0,1))
            lensless_list.append(lens[i].cpu().clamp(0,1))
            covers.append(cov_b[i].cpu().clamp(0,1))
            containers.append(cont[i].cpu().clamp(0,1))
            rev_list.append(rev[i].cpu().clamp(0,1))
            rev_lens_list.append(rev_lens[i].cpu().clamp(0,1))
            rec_lens_list.append(rec_lens[i].cpu().clamp(0,1))
            collected += 1
        print(f"  {collected}/{n_sample}", end="\r")

    print(f"\n  Collected {collected} pairs.")
    if collected == 0:
        raise RuntimeError("No data — check data_dir.")

    # ── verify shapes of all signals ──────────────────────────────────────
    print(f"\n  [verify] Signal shapes (first sample):")
    print(f"    secret       : {secrets[0].shape}")
    print(f"    lensless     : {lensless_list[0].shape}")
    print(f"    cover        : {covers[0].shape}")
    print(f"    container    : {containers[0].shape}")
    print(f"    Partial Reconstruction         : {rev_list[0].shape}")
    print(f"    Secret Lensless (Rnet domain)  : {rev_lens_list[0].shape}")
    print(f"    Direct Lensless Reconstruction : {rec_lens_list[0].shape}")

    # PSNR is only valid between same-shape tensors
    for name, sig in [("Partial Reconstruction", rev_list[0]),
                      ("Direct Lensless Reconstruction", rec_lens_list[0])]:
        if sig.shape != secrets[0].shape:
            print(f"  [WARN] {name} shape {sig.shape} != secret shape {secrets[0].shape}")
            print(f"         PSNR vs secret will be WRONG — resize needed")

    # verify embedding happened
    mse_vals = [float(((covers[i].float()-containers[i].float())**2).mean())
                for i in range(min(10, collected))]
    mean_psnr = float(-10*np.log10(np.mean(mse_vals)+1e-10))
    print(f"  [verify] Cover/Container PSNR = {mean_psnr:.1f} dB  "
          f"({'OK - embedding confirmed' if 25 < mean_psnr < 50 else 'WARN - check checkpoint'})")

    # ── verify each signal is correct ────────────────────────────────────
    def _psnr(a, b):
        mse = float(((a.float()-b.float())**2).mean())
        return float(-10*np.log10(mse+1e-10))

    n_check = min(5, collected)
    cov_cont_psnr  = np.mean([_psnr(covers[i], containers[i])     for i in range(n_check)])
    sec_lens_psnr  = np.mean([_psnr(secrets[i], lensless_list[i]) for i in range(n_check)])
    lens_rev_psnr  = np.mean([_psnr(lensless_list[i], rev_lens_list[i]) for i in range(n_check)])

    print(f"\n  [verify] Signal checks (PSNR between pairs):")
    print(f"    Cover vs Container  : {cov_cont_psnr:.1f} dB  "
          f"({'OK — embedding present' if 25 < cov_cont_psnr < 50 else 'WARN'})")
    print(f"    Secret vs Lensless  : {sec_lens_psnr:.1f} dB  "
          f"({'OK — PSF conversion happened' if sec_lens_psnr < 35 else 'WARN — lensless may be raw secret'})")
    print(f"    Secret Lensless vs Partially Reconstructed Lensless : {lens_rev_psnr:.1f} dB  "
          f"({'OK — Rnet recovery active' if lens_rev_psnr > 8 else 'WARN'})")

    if sec_lens_psnr > 40:
        print("  [WARN] Secret ≈ Lensless — lensless conversion may have failed!")
        print("         Section 1 MTF analysis will be incorrect.")

    return secrets, lensless_list, covers, containers, rev_list, rev_lens_list, rec_lens_list


# ══════════════════════════════════════════════════════════════════════════════
# Frequency helpers
# ══════════════════════════════════════════════════════════════════════════════
def radial_band_energy(img: torch.Tensor, f_lo: float, f_hi: float) -> float:
    C, H, W = img.shape
    cy, cx  = H//2, W//2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    R       = np.sqrt((X-cx)**2 + (Y-cy)**2) / r_max
    band    = (R >= f_lo) & (R < f_hi)
    arr     = img.cpu().float().numpy()
    total   = 0.0
    for ch in range(C):
        F = np.abs(np.fft.fftshift(np.fft.fft2(arr[ch])))**2
        total += float(F[band].mean()) if band.any() else 0.0
    return total / C

def energy_profile(img: torch.Tensor, band_mids: np.ndarray,
                   band_edges: np.ndarray) -> np.ndarray:
    e = np.zeros(len(band_mids))
    for bi in range(len(band_mids)):
        e[bi] = radial_band_energy(img, band_edges[bi], band_edges[bi+1])
    return e

def radial_lp_filter(img: torch.Tensor, cutoff: float) -> torch.Tensor:
    C, H, W = img.shape
    cy, cx  = H//2, W//2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    mask    = (np.sqrt((X-cx)**2+(Y-cy)**2) <= cutoff*r_max).astype(np.float32)
    arr     = img.cpu().float().numpy()
    out     = np.zeros_like(arr)
    for ch in range(C):
        F       = np.fft.fftshift(np.fft.fft2(arr[ch]))
        out[ch] = np.fft.ifft2(np.fft.ifftshift(F*mask)).real
    return torch.from_numpy(np.clip(out, 0, 1).astype(np.float32))

def mean_profiles(img_list, band_mids, band_edges):
    """Mean energy profile over a list of tensors."""
    acc = np.zeros(len(band_mids))
    for img in img_list:
        acc += energy_profile(img, band_mids, band_edges)
    return acc / max(len(img_list), 1)


def safe_psnr(ref: torch.Tensor, pred: torch.Tensor) -> float:
    """
    PSNR between ref and pred tensors.
    Both must be [C,H,W] float in [0,1].
    If shapes differ, pred is resized to match ref — logged once.
    data_range is always 1.0 (tensors are clamped to [0,1] at collection).
    """
    from skimage.metrics import peak_signal_noise_ratio as _psnr
    r = ref.numpy().transpose(1,2,0)
    p = pred.numpy().transpose(1,2,0)
    if r.shape != p.shape:
        pil = Image.fromarray((p*255).clip(0,255).astype(np.uint8))
        pil = pil.resize((r.shape[1], r.shape[0]), Image.BILINEAR)
        p   = np.array(pil).astype(np.float32) / 255.0
    return float(_psnr(r, p, data_range=1.0))


def safe_ssim(ref: torch.Tensor, pred: torch.Tensor) -> float:
    from skimage.metrics import structural_similarity as _ssim
    r = ref.numpy().transpose(1,2,0)
    p = pred.numpy().transpose(1,2,0)
    if r.shape != p.shape:
        pil = Image.fromarray((p*255).clip(0,255).astype(np.uint8))
        pil = pil.resize((r.shape[1], r.shape[0]), Image.BILINEAR)
        p   = np.array(pil).astype(np.float32) / 255.0
    return float(_ssim(r, p, channel_axis=2, data_range=1.0))


# ══════════════════════════════════════════════════════════════════════════════
# Plot style
# ══════════════════════════════════════════════════════════════════════════════
CB_BLUE   = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN  = "#009E73"
CB_RED    = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_SKY    = "#56B4E9"
CB_BLACK  = "#000000"

# ── frequency analysis resolution ────────────────────────────────────────────
# All sections use the same band grid so f_split from Section 1
# is directly comparable to band boundaries in Sections 2 and 3.
N_BANDS = 16

plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "lines.linewidth": 1.5, "lines.markersize": 4,
    "axes.linewidth": 0.8, "axes.edgecolor": "black",
    "axes.facecolor": "white", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#DDDDDD", "grid.linewidth": 0.4, "grid.linestyle": "--",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "legend.framealpha": 0.92, "legend.edgecolor": "0.8",
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "pdf.fonttype": 42,
})

_W = 7.0   # double column
_H = 3.2   # row height

def _save(fig, stem, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
        print(f"  [OK] {stem}.{ext}")
    plt.close(fig)


def section0_frequency_basis(secrets, covers, f_split, out_dir, n_bands=N_BANDS):
    """
    Section 0: Frequency Analysis Foundation
    Shows what LF and HF mean before any analysis begins.

    Plot A — Radial frequency bands visualised spatially on a spectrum mask
             Shows exactly which pixels in 2D FFT space belong to each band
    Plot B — Natural image power spectrum + 16 band boundaries
             Shows why images are LF-dominant (1/f² power law)
    Plot C — Cumulative energy: how many bands contain 90% of energy
             Justifies using only LF bands for meaningful analysis
    """
    print("\n=== Section 0: Frequency Analysis Foundation ===")
    subdir = os.path.join(out_dir, "00_frequency_basis")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    lf_mask    = band_mids <= f_split
    split_band = int(np.argmin(np.abs(band_mids - f_split)))

    # ── Plot 0A: Radial frequency band mask visualisation ─────────────────
    # Show the actual 2D FFT ring structure for a sample image
    H, W = 128, 128
    cy, cx = H//2, W//2
    r_max  = min(cy, cx)
    Y, X   = np.ogrid[:H, :W]
    R_norm = np.sqrt((X-cx)**2 + (Y-cy)**2) / r_max

    # Create coloured band map — each band gets a distinct colour
    cmap_bands = plt.cm.get_cmap("tab20", n_bands)
    band_map   = np.zeros((H, W, 3))
    for bi in range(n_bands):
        mask = (R_norm >= band_edges[bi]) & (R_norm < band_edges[bi+1])
        col  = cmap_bands(bi)[:3]
        band_map[mask] = col

    # Take a real image FFT for overlay
    sample_img = secrets[0].cpu().float().numpy()
    gray = 0.299*sample_img[0] + 0.587*sample_img[1] + 0.114*sample_img[2]
    F_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    F_mag = (F_mag - F_mag.min()) / (F_mag.max() - F_mag.min() + 1e-10)

    fig, axes = plt.subplots(1, 3, figsize=(_W * 1.1, _H + 0.4),
                              gridspec_kw={"wspace": 0.35})

    # Left: band ring diagram
    ax = axes[0]
    ax.imshow(band_map, origin="upper")
    # draw LF/HF boundary circle
    theta = np.linspace(0, 2*np.pi, 200)
    r_px  = f_split * r_max
    ax.plot(cx + r_px*np.cos(theta), cy + r_px*np.sin(theta),
            color="white", lw=2.0, ls="--", label=f"LF/HF boundary (f={f_split:.2f})")
    ax.text(cx, cy - r_px*0.5, "LF", ha="center", va="center",
            fontsize=11, color="white", fontweight="bold")
    ax.text(cx + r_px*1.3, cy, "HF", ha="center", va="center",
            fontsize=11, color="white", fontweight="bold")
    ax.set_title(f"16 Radial Frequency Bands\n(LF = inner {split_band} bands, HF = outer {n_bands-split_band})",
                 fontsize=9, pad=6)
    ax.set_xlabel("Frequency x (cycles/image)")
    ax.set_ylabel("Frequency y (cycles/image)")
    ax.legend(fontsize=7.5, loc="lower right")

    # labels: DC at centre
    ax.text(cx, cy, "DC\n(f=0)", ha="center", va="center",
            fontsize=7, color="white", alpha=0.8)

    # Middle: actual FFT magnitude of sample image with band rings
    ax = axes[1]
    ax.imshow(F_mag, cmap="inferno", origin="upper")
    # draw band boundary rings every 4 bands
    for bi in range(0, n_bands+1, 4):
        r = band_edges[bi] * r_max
        ax.plot(cx + r*np.cos(theta), cy + r*np.sin(theta),
                color="white", lw=0.7, alpha=0.5)
    # draw LF/HF boundary
    ax.plot(cx + r_px*np.cos(theta), cy + r_px*np.sin(theta),
            color=CB_GREEN, lw=2.0, ls="--")
    ax.set_title("FFT Magnitude of a Natural Image\n(brighter = more energy)",
                 fontsize=9, pad=6)
    ax.set_xlabel("Frequency x")
    ax.set_ylabel("Frequency y")
    ax.text(cx, cy + r_px*0.5, "LF", ha="center", va="center",
            fontsize=10, color=CB_GREEN, fontweight="bold")

    # Right: original image for reference
    ax = axes[2]
    img_np = secrets[0].cpu().numpy().transpose(1,2,0)
    ax.imshow(np.clip(img_np, 0, 1))
    ax.set_title("Original Secret Image\n(pixel domain)", fontsize=9, pad=6)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.axis("on")

    fig.tight_layout()
    _save(fig, "0A_band_structure", subdir)

    # ── Plot 0B: Power spectrum + 16 band boundaries ──────────────────────
    # Average over all secret images to show the 1/f² power law
    print("  Computing mean power spectrum across all images...")
    mean_power = np.zeros(n_bands)
    for img in secrets:
        arr  = img.cpu().float().numpy()
        gray = 0.299*arr[0] + 0.587*arr[1] + 0.114*arr[2]
        F    = np.abs(np.fft.fftshift(np.fft.fft2(gray)))**2
        for bi in range(n_bands):
            mask = (R_norm >= band_edges[bi]) & (R_norm < band_edges[bi+1])
            mean_power[bi] += float(F[mask].mean()) if mask.any() else 0.0
    mean_power /= len(secrets)

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})

    # Left: power per band with LF/HF split
    ax = axes[0]
    x   = np.arange(n_bands)
    bw  = 0.7
    bar_cols = [CB_GREEN if i < split_band else CB_ORANGE for i in range(n_bands)]
    ax.bar(x, mean_power, color=bar_cols, linewidth=0, width=bw)
    ax.axvline(split_band - 0.5, color=CB_RED, lw=1.5, ls="--",
               label=f"LF/HF boundary  f={f_split:.2f}")
    ax.set_xticks(x[::2])
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(0, n_bands, 2)],
                       fontsize=7, rotation=30, ha="right")
    ax.set_xlabel("Normalised radial frequency (band centre)")
    ax.set_ylabel("Mean FFT power")
    ax.set_title("Natural Image Power per Band\n(shows LF dominance)",
                 fontsize=9, pad=6)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc=CB_GREEN,  label=f"LF bands (0 to {split_band-1})"),
        Patch(fc=CB_ORANGE, label=f"HF bands ({split_band} to {n_bands-1})"),
    ] + ax.get_legend_handles_labels()[0], fontsize=8)

    # Right: cumulative energy showing 90% is in first few bands
    cum_pct = np.cumsum(mean_power) / (mean_power.sum() + 1e-20) * 100
    ax = axes[1]
    ax.plot(x, cum_pct, color=CB_BLUE, lw=2.0, marker="o", markersize=4)
    ax.axhline(90, color=CB_BLACK, lw=0.8, ls=":", alpha=0.6)
    ax.axhline(99, color=CB_BLACK, lw=0.8, ls=":", alpha=0.4)
    ax.axvline(split_band - 0.5, color=CB_RED, lw=1.5, ls="--",
               label=f"LF/HF boundary")
    ax.axvspan(0, split_band - 0.5, alpha=0.07, color=CB_GREEN)
    ax.axvspan(split_band - 0.5, n_bands, alpha=0.05, color=CB_ORANGE)

    # annotate 90% crossing
    idx_90 = int(np.argmax(cum_pct >= 90))
    ax.scatter([idx_90], [cum_pct[idx_90]], s=60, color=CB_GREEN, zorder=5)
    ax.annotate(f"90% energy\nby band {idx_90}\n(f={band_mids[idx_90]:.2f})",
                xy=(idx_90, cum_pct[idx_90]),
                xytext=(idx_90 + 2, cum_pct[idx_90] - 15),
                fontsize=8, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.8))

    # annotate split band
    ax.annotate(f"LF/HF split\nband {split_band}\n({cum_pct[split_band]:.1f}% cumulative)",
                xy=(split_band, cum_pct[split_band]),
                xytext=(split_band + 2, cum_pct[split_band] - 20),
                fontsize=8, color=CB_RED,
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=0.8))

    ax.set_xticks(x[::2])
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(0, n_bands, 2)],
                       fontsize=7, rotation=30, ha="right")
    ax.set_xlabel("Normalised radial frequency (band centre)")
    ax.set_ylabel("Cumulative energy (%)")
    ax.set_title("Cumulative Energy Distribution\n(why LF bands matter most)",
                 fontsize=9, pad=6)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "0B_power_spectrum", subdir)

    # ── Print summary ──────────────────────────────────────────────────────
    lf_pct = float(cum_pct[split_band - 1]) if split_band > 0 else 0.0
    print(f"\n  Section 0 summary:")
    print(f"    N bands             : {n_bands}")
    print(f"    Band width          : {band_edges[1]-band_edges[0]:.4f}  (normalised freq)")
    print(f"    LF/HF boundary      : f = {f_split:.3f}  (band {split_band} of {n_bands})")
    print(f"    Cumulative energy at LF/HF boundary : {lf_pct:.1f}%")
    print(f"    90% energy reached at band          : {idx_90}  (f={band_mids[idx_90]:.2f})")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Lensless Conversion Analysis
# Goal: show what the PSF does to the secret image before any steganography
#
#  Plot A — MTF: PSF frequency response, defines f_split
#  Plot B — Energy loss: how much energy is lost per band
#  Plot C — Max PSNR: best achievable reconstruction vs LF cutoff
# ══════════════════════════════════════════════════════════════════════════════
def section1_lensless_analysis(secrets, lensless_list, rec_lens_list, out_dir, n_bands=N_BANDS):
    print("\n=== Section 1: Lensless Conversion Analysis ===")
    subdir = os.path.join(out_dir, "01_lensless_analysis")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])

    sec_e  = mean_profiles(secrets,      band_mids, band_edges)
    lens_e = mean_profiles(lensless_list, band_mids, band_edges)

    # MTF = lensless / secret energy per band, normalised to 1 at DC
    mtf = lens_e / (sec_e + 1e-20)
    mtf = mtf / (mtf[0] + 1e-20)
    mtf = np.clip(mtf, 0, 1)

    # f_split: first band where MTF < 0.05
    below5 = np.where(mtf < 0.05)[0]
    f_split_mtf = float(band_mids[below5[0]]) if len(below5) else 0.15

    # f50: first band where MTF < 0.5
    below50 = np.where(mtf < 0.5)[0]
    f50 = float(band_mids[below50[0]]) if len(below50) else f_split_mtf * 0.4

    print(f"  PSF f50              = {f50:.3f}")
    print(f"  PSF f_split (MTF<5%) = {f_split_mtf:.3f}")

    # ── Plot 1A: MTF curve ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.55, _H))
    # title set via ax.set_title below

    ax.plot(band_mids, mtf * 100, color=CB_BLUE, lw=2.0,
            label="MTF — lensless/secret energy ratio")
    ax.axhline(50, color=CB_BLACK, lw=0.8, ls=":", alpha=0.6, label=f"50% → f₅₀={f50:.2f}")
    ax.axhline(5,  color=CB_RED,   lw=0.8, ls="--",           label=f"5%  → f_split_mtf={f_split_mtf:.2f}")
    ax.axvline(f50,         color=CB_BLACK, lw=0.8, ls=":", alpha=0.5)
    ax.axvline(f_split_mtf, color=CB_RED,   lw=1.0, ls="--", alpha=0.8)
    ax.axvspan(0, f_split_mtf, alpha=0.07, color=CB_GREEN)
    ax.text(0.15, 0.88, "LF", transform=ax.transAxes, ha="center",
            fontsize=9, color=CB_GREEN, fontweight="bold")
    ax.text(0.75, 0.88, "HF", transform=ax.transAxes, ha="center",
            fontsize=9, color=CB_ORANGE, fontweight="bold")
    ax.set_title("PSF Modulation Transfer Function", fontsize=10, pad=8)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("MTF (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "1A_psf_mtf", subdir)

    # ── Plot 1B: Energy per band — secret vs lensless ─────────────────────
    def _n(e): return e / (e.sum() + 1e-20) * 100
    sec_n  = _n(sec_e)
    lens_n = _n(lens_e)

    # energy retention ratio per band
    retention = lens_e / (sec_e + 1e-20)

    lf_mask_mtf     = band_mids <= f_split_mtf
    lf_energy_pct   = float(lens_n[lf_mask_mtf].sum())
    total_loss_pct  = 100.0 - float(lens_e.sum() / (sec_e.sum() + 1e-20) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.38})
    # title set via ax.set_title below

    x   = np.arange(n_bands)
    bw2 = 0.38
    split_band = int(np.argmin(np.abs(band_mids - f_split_mtf)))

    ax = axes[0]
    ax.bar(x - bw2/2, sec_n,  width=bw2, color=CB_BLUE,  alpha=0.9,
           label="Secret (original)", linewidth=0)
    ax.bar(x + bw2/2, lens_n, width=bw2, color=CB_GREEN, alpha=0.9,
           label="Lensless (after PSF)", linewidth=0)
    ax.axvline(split_band + 0.5, color=CB_RED, lw=1.2, ls="--",
               label=f"f_split_mtf = {f_split_mtf:.2f}  (band {split_band})")
    ax.axvspan(0, split_band + 0.5, alpha=0.06, color=CB_GREEN)
    ax.axvspan(split_band + 0.5, n_bands, alpha=0.06, color=CB_ORANGE)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(0, n_bands, 2)],
                       fontsize=7, rotation=30, ha="right")
    ax.set_title(f"Secret vs Secret Lensless  (LF retained: {lf_energy_pct:.1f}%)", fontsize=9, pad=6)
    ax.set_xlabel("Normalised radial frequency (band centre)")
    ax.set_ylabel("Normalised band energy (%)")
    ax.legend(fontsize=8)

    ax = axes[1]
    bw = (band_mids[1] - band_mids[0]) * 0.7
    bar_colors = [CB_GREEN if bm <= f_split_mtf else CB_RED for bm in band_mids]
    ax.bar(x, retention * 100, width=bw * 1.4, color=bar_colors,
           linewidth=0, zorder=3)
    ax.axhline(100, color=CB_BLACK, lw=0.7, ls=":", alpha=0.5, label="No loss")
    ax.axhline(5,   color=CB_RED,   lw=0.7, ls="--", alpha=0.7, label="5% threshold")
    ax.axvline(split_band + 0.5, color=CB_RED, lw=1.2, ls="--")
    ax.axvspan(0, split_band + 0.5, alpha=0.06, color=CB_GREEN)
    ax.axvspan(split_band + 0.5, n_bands, alpha=0.06, color=CB_ORANGE)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(0, n_bands, 2)],
                       fontsize=7, rotation=30, ha="right")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc=CB_GREEN, label=f"LF retained (f < {f_split_mtf:.2f})"),
        Patch(fc=CB_RED,   label="HF destroyed"),
    ], loc="upper right", fontsize=8)
    ax.set_xlabel("Normalised radial frequency (band centre)")
    ax.set_ylabel("Energy retained (%)")
    ax.set_title("")
    ax.set_ylim(0, 115)
    fig.tight_layout()
    _save(fig, "1B_energy_loss", subdir)

    # ── Plot 1C: Direct reconstruction PSNR from forward_h_r result[6] ──
    # rec_lensless = result[6] from the SAME forward_h_r call used everywhere.
    # This is the true V7 reconstruction of lensless(secret) — no separate
    # sweep or module call needed.
    print("  Computing Direct Lensless Reconstruction PSNR vs original secret...")

    psnrs_direct = [safe_psnr(secrets[i], rec_lens_list[i]) for i in range(len(secrets))]
    ssims_direct = [safe_ssim(secrets[i], rec_lens_list[i]) for i in range(len(secrets))]

    peak_psnr = float(np.mean(psnrs_direct))
    peak_ssim = float(np.mean(ssims_direct))

    # ── Compute authoritative f_split from per-band LP-filter PSNR ────────
    # LP-filter rec_lensless at each band cutoff and measure PSNR vs secret.
    # The peak tells us the optimal LF/HF boundary.
    print("  Computing per-band PSNR to determine authoritative f_split...")
    band_psnrs = np.zeros(n_bands)
    for bi, fc in enumerate(band_mids):
        ps = [safe_psnr(secrets[i], radial_lp_filter(rec_lens_list[i], fc))
              for i in range(min(20, len(secrets)))]
        band_psnrs[bi] = float(np.mean(ps))

    peak_band = int(np.argmax(band_psnrs))
    peak_f    = float(band_mids[peak_band])   # authoritative f_split

    print(f"  Per-band PSNR peak : band {peak_band}  f = {peak_f:.3f}  "
          f"PSNR = {band_psnrs[peak_band]:.2f} dB")

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})
    # title set via ax.set_title below

    # Left: PSNR histogram
    ax = axes[0]
    ax.hist(psnrs_direct, bins=12, color=CB_GREEN, alpha=0.85,
            edgecolor="white", lw=0.5)
    ax.axvline(peak_psnr, color=CB_RED, lw=1.2, ls="--",
               label=f"Mean = {peak_psnr:.1f} dB")
    ax.set_xlabel("PSNR vs original secret (dB)")
    ax.set_ylabel("Count")
    ax.set_title("Direct Lensless Reconstruction vs Secret", fontsize=9, pad=6)
    ax.legend()

    # Right: summary table
    ax = axes[1]
    ax.axis("off")
    rows = [
        ("Signal",          "Direct Lensless Reconstruction"),
        ("Reference",       "original secret"),
        ("PSNR (mean)",     f"{peak_psnr:.2f} dB"),
        ("SSIM (mean)",     f"{peak_ssim:.4f}"),
        ("N images",        f"{len(secrets)}"),
        ("Note", "Baseline: direct lensless path"),
    ]
    for i, (label, val) in enumerate(rows):
        y = 0.90 - i * 0.16
        ax.text(0.04, y, label, transform=ax.transAxes,
                fontsize=8.5, va="center", color="#444444")
        ax.text(0.96, y, val, transform=ax.transAxes,
                fontsize=8.5, va="center", ha="right",
                fontweight="bold", color=CB_BLUE)
        if i < len(rows)-1:
            ax.plot([0.02, 0.98], [y-0.07, y-0.07],
                    transform=ax.transAxes, color="#EEEEEE", lw=0.8)
    ax.set_title("Measurement Details", fontsize=9, pad=6)
    fig.tight_layout()
    _save(fig, "1C_max_psnr", subdir)

    print(f"\n  Section 1 summary:")
    print(f"    PSF f50                    : {f50:.3f}")
    print(f"    PSF f_split (MTF 5%)       : {f_split_mtf:.3f}")
    print(f"    LF energy retained         : {lf_energy_pct:.1f}%")
    print(f"    Total energy loss          : {total_loss_pct:.1f}%")
    print(f"    Direct Lensless Reconstruction PSNR : {peak_psnr:.2f} dB  vs original secret")
    print(f"    Direct recon SSIM baseline : {peak_ssim:.4f}")
    return peak_f, f_split_mtf

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Cover / Container Pair Analysis
# Goal: show Hnet embedding is invisible in frequency domain
#
#  Plot A — Cover vs Container energy profiles
#  Plot B — Per-band delta with LF/HF split
#  Plot C — Statistical summary (Pearson r, KL divergence)
# ══════════════════════════════════════════════════════════════════════════════
def section2_cover_container(covers, containers, f_split, out_dir, n_bands=N_BANDS):
    print("\n=== Section 2: Cover / Container Analysis ===")
    from scipy.stats import pearsonr
    subdir = os.path.join(out_dir, "02_cover_container")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])

    cov_e  = mean_profiles(covers,     band_mids, band_edges)
    cont_e = mean_profiles(containers, band_mids, band_edges)

    # normalised shapes for profile comparison
    def _n(e): return e / (e.sum() + 1e-20) * 100
    cov_n  = _n(cov_e)
    cont_n = _n(cont_e)

    # absolute delta — raw energy difference, normalised by cover total
    # this avoids the sum-to-1 artefact where LF and HF deltas cancel
    cover_total = cov_e.sum() + 1e-20
    delta_abs   = (cont_e - cov_e) / cover_total * 100   # % of cover total energy

    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask
    bw      = (band_mids[1] - band_mids[0]) * 0.7

    # statistics on normalised profiles
    r_val, r_p   = pearsonr(cov_n, cont_n)
    p = cov_n  / (cov_n.sum()  + 1e-20)
    q = cont_n / (cont_n.sum() + 1e-20)
    kl = float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12))))

    # LF/HF split on absolute delta
    lf_delta = float(delta_abs[lf_mask].sum())
    hf_delta = float(delta_abs[hf_mask].sum())

    print(f"  Pearson r           : {r_val:.6f}  (p={r_p:.1e})")
    print(f"  KL divergence       : {kl:.6f} nats")
    print(f"  LF delta (absolute) : {lf_delta:+.6f}%  (near 0 = preserved)")
    print(f"  HF delta (absolute) : {hf_delta:+.6f}%  (positive = embedding added)")

    # ── Plot 2A: 3 bars per band — Cover, Container, Delta ──────────────────
    # Each of 16 bands shows 3 bars:
    #   Blue   = Cover      (reference — original)
    #   Orange = Container  (after Hnet embedding)
    #   Sky/Red = Delta = Container - Cover (signed change per band)
    x    = np.arange(n_bands)
    bw3  = 0.26
    split_band  = int(np.argmin(np.abs(band_mids - f_split)))
    cover_total = cov_e.sum() + 1e-20
    delta       = (cont_e - cov_e) / cover_total * 100   # % of cover total energy
    lf_delta_total = float(delta[lf_mask].sum())
    hf_delta_total = float(delta[hf_mask].sum())

    fig, ax = plt.subplots(figsize=(_W * 1.1, _H + 0.4))

    ax.bar(x - bw3,  cov_n,  width=bw3, color=CB_BLUE,   alpha=0.9,
           label="Cover (reference)",  linewidth=0)
    ax.bar(x,        cont_n, width=bw3, color=CB_ORANGE,  alpha=0.9,
           label="Container",          linewidth=0)
    ax.bar(x + bw3,  delta,  width=bw3,
           color=[CB_RED if d < 0 else CB_SKY for d in delta],
           alpha=0.9, label="Delta (Container - Cover)", linewidth=0)

    ax.axhline(0, color=CB_BLACK, lw=0.7, alpha=0.4)
    ax.axvline(split_band - 0.5, color=CB_RED, lw=1.5, ls="--",
               label=f"LF/HF boundary (band {split_band})")
    ax.axvspan(0,                split_band - 0.5, alpha=0.06, color=CB_BLUE)
    ax.axvspan(split_band - 0.5, n_bands,          alpha=0.06, color=CB_ORANGE)
    ax.text(0.10, 0.92, "LF", transform=ax.transAxes,
            fontsize=9, color=CB_BLUE,   fontweight="bold", va="top")
    ax.text(0.70, 0.92, "HF", transform=ax.transAxes,
            fontsize=9, color=CB_ORANGE, fontweight="bold", va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(n_bands)],
                       fontsize=6.5, rotation=45, ha="right")
    ax.set_xlabel("Band centre (normalised radial frequency)")
    ax.set_ylabel("Normalised band energy  /  Delta (% of cover total)")
    ax.set_title(
        f"Cover vs Container — per band  "
        f"(Pearson r={r_val:.4f},  LF Δ={lf_delta_total:+.4f}%,  HF Δ={hf_delta_total:+.4f}%)",
        fontsize=9, pad=6)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    _save(fig, "2A_energy_profiles", subdir)

    print(f"\n  Section 2 summary:")
    print(f"    Pearson r (cover vs container)     : {r_val:.4f}  — near 1.0 = invisible")
    print(f"    KL divergence                      : {kl:.6f} nats")
    print(f"    LF total delta (% of cover energy) : {lf_delta_total:+.5f}%  (near 0 = LF preserved)")
    print(f"    HF total delta (% of cover energy) : {hf_delta_total:+.5f}%  (positive = HF embedding)")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Secret Restoration Analysis
# Goal: show how much of the secret survives the full steganographic pipeline
#
#  Plot A — Lensless vs Rnet output energy (what Rnet recovers)
#  Plot B — Cumulative energy: how much LF is preserved by Rnet
#  Plot C — Pipeline energy flow: fraction of secret at each stage
# ══════════════════════════════════════════════════════════════════════════════
def section3_secret_restoration(secrets, lensless_list, rev_list,
                                  rev_lens_list, rec_lens_list,
                                  f_split, out_dir, n_bands=N_BANDS):
    """
    Section 3: Secret Restoration Analysis

    Two same-domain comparisons only:

    A) Lensless domain:
       lensless(secret) vs rev_secret (Rnet raw lensless output)
       Shows per-band how well Rnet reproduces the lensless signal

    B) Scene domain PSNR/SSIM:
       V7(lensless) vs V7(Rnet) — final reconstruction quality
       Energy NOT compared (V7 synthesises content, energy comparison invalid)
    """
    print("\n=== Section 3: Secret Restoration Analysis ===")
    from scipy.stats import pearsonr
    subdir = os.path.join(out_dir, "03_secret_restoration")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    lf_mask    = band_mids <= f_split
    bw         = (band_mids[1] - band_mids[0]) * 0.7

    # ── Lensless domain: lensless(secret) vs rev_secret ───────────────────
    lens_e     = mean_profiles(lensless_list, band_mids, band_edges)
    rev_lens_e = mean_profiles(rev_lens_list, band_mids, band_edges)

    def _n(e): return e / (e.sum() + 1e-20) * 100
    lens_n       = _n(lens_e)
    rev_lens_n   = _n(rev_lens_e)
    lens_cum     = np.cumsum(lens_n)
    rev_lens_cum = np.cumsum(rev_lens_n)

    r_lens, _    = pearsonr(lens_n, rev_lens_n)
    lens_lf      = float(lens_n[lf_mask].sum())
    revl_lf      = float(rev_lens_n[lf_mask].sum())
    lf_pres_lens = revl_lf / max(lens_lf, 1e-6)

    # per-band difference in lensless domain (absolute, same scale)
    lens_total = lens_e.sum() + 1e-20
    diff_lens  = (rev_lens_e - lens_e) / lens_total * 100

    # ── Pixel domain: three PSNRs, all vs original SECRET ─────────────────
    # This makes all comparisons consistent and directly comparable to 1C
    #
    #  Baseline : secret vs rec_lensless — best direct lensless reconstruction
    #  Stego    : secret vs rev_partial  — full steganographic pipeline output
    #  Gap      : how much stego improves over direct reconstruction
    n = len(rev_list)

    psnrs_baseline = [safe_psnr(secrets[i], rec_lens_list[i]) for i in range(n)]
    ssims_baseline = [safe_ssim(secrets[i], rec_lens_list[i]) for i in range(n)]

    psnrs_stego    = [safe_psnr(secrets[i], rev_list[i]) for i in range(n)]
    ssims_stego    = [safe_ssim(secrets[i], rev_list[i]) for i in range(n)]

    mean_psnr_base = float(np.mean(psnrs_baseline))
    mean_ssim_base = float(np.mean(ssims_baseline))
    mean_psnr_steg = float(np.mean(psnrs_stego))
    mean_ssim_steg = float(np.mean(ssims_stego))
    psnr_gain      = mean_psnr_steg - mean_psnr_base

    print(f"  [Lensless domain  —  {n_bands} bands]")
    print(f"    LF energy lensless   : {lens_lf:.1f}%")
    print(f"    LF energy Rnet out   : {revl_lf:.1f}%")
    print(f"    LF preservation      : {lf_pres_lens*100:.1f}%")
    print(f"    Pearson r            : {r_lens:.4f}")
    print(f"  [Pixel domain — both vs original secret]")
    print(f"    Baseline — Direct Lensless Reconstruction (vs secret) : {mean_psnr_base:.2f} dB  SSIM={mean_ssim_base:.4f}")
    print(f"    Partial Reconstruction (vs secret) : {mean_psnr_steg:.2f} dB  SSIM={mean_ssim_steg:.4f}")
    print(f"    Gain                              : {psnr_gain:+.2f} dB")

    # ── Plot 3A: 3 bars per band — Secret Lensless, Partial Recon, Delta ───
    # Each of 16 bands shows 3 bars:
    #   Green  = Secret Lensless (reference — what went in)
    #   Purple = Partial Reconstruction (what Rnet recovered)
    #   Sky/Red = Delta = Partial - Secret Lensless (signed change)
    x   = np.arange(n_bands)
    bw3 = 0.26
    split_band      = int(np.argmin(np.abs(band_mids - f_split)))
    delta_per_band  = rev_lens_n - lens_n

    fig, ax = plt.subplots(figsize=(_W * 1.1, _H + 0.4))

    ax.bar(x - bw3,  lens_n,        width=bw3, color=CB_GREEN,  alpha=0.9,
           label="Secret Lensless (reference)", linewidth=0)
    ax.bar(x,        rev_lens_n,    width=bw3, color=CB_PURPLE, alpha=0.9,
           label="Partial Reconstruction",      linewidth=0)
    ax.bar(x + bw3,  delta_per_band, width=bw3,
           color=[CB_RED if d < 0 else CB_SKY for d in delta_per_band],
           alpha=0.9, label="Delta (Partial - Secret Lensless)", linewidth=0)

    ax.axhline(0, color=CB_BLACK, lw=0.7, alpha=0.4)
    ax.axvline(split_band - 0.5, color=CB_RED, lw=1.5, ls="--",
               label=f"LF/HF boundary (band {split_band})")
    ax.axvspan(0,                split_band - 0.5, alpha=0.06, color=CB_GREEN)
    ax.axvspan(split_band - 0.5, n_bands,          alpha=0.06, color=CB_ORANGE)
    ax.text(0.10, 0.92, "LF", transform=ax.transAxes,
            fontsize=9, color=CB_GREEN,  fontweight="bold", va="top")
    ax.text(0.70, 0.92, "HF", transform=ax.transAxes,
            fontsize=9, color=CB_ORANGE, fontweight="bold", va="top")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{band_mids[i]:.2f}" for i in range(n_bands)],
                       fontsize=6.5, rotation=45, ha="right")
    ax.set_xlabel("Band centre (normalised radial frequency)")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title(
        f"Secret Lensless vs Partial Reconstruction — per band  "
        f"(LF pres: {lf_pres_lens*100:.1f}%,  r={r_lens:.4f})",
        fontsize=9, pad=6)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    _save(fig, "3A_lensless_per_band", subdir)


    # ── Plot 3C: pixel domain quality — both vs original secret ───────────
    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})
    # title set via ax.set_title below

    # Left: PSNR distributions for both
    ax = axes[0]
    ax.hist(psnrs_baseline, bins=12, color=CB_GREEN,  alpha=0.7,
            edgecolor="white", lw=0.5,
            label=f"Direct Recon  μ={mean_psnr_base:.1f} dB")
    ax.hist(psnrs_stego,    bins=12, color=CB_PURPLE, alpha=0.7,
            edgecolor="white", lw=0.5,
            label=f"Partial Recon  μ={mean_psnr_steg:.1f} dB")
    ax.axvline(mean_psnr_base, color=CB_GREEN,  lw=1.2, ls="--")
    ax.axvline(mean_psnr_steg, color=CB_PURPLE, lw=1.2, ls="--")
    ax.set_xlabel("PSNR vs original secret (dB)")
    ax.set_ylabel("Count")
    ax.set_title("PSNR vs Original Secret\n(both measured against same reference)",
                 fontsize=9, pad=6)
    ax.legend(fontsize=8)

    # Right: summary table — short labels to avoid overlap
    ax = axes[1]
    ax.axis("off")
    rows = [
        ("Direct Recon vs Secret",    f"{mean_psnr_base:.2f} dB"),
        ("Partial Recon vs Secret",   f"{mean_psnr_steg:.2f} dB"),
        ("PSNR Gain",                 f"{psnr_gain:+.2f} dB"),
        ("SSIM (Direct Recon)",       f"{mean_ssim_base:.4f}"),
        ("SSIM (Partial Recon)",      f"{mean_ssim_steg:.4f}"),
        ("LF Preservation",           f"{lf_pres_lens*100:.1f}%"),
        ("LF/HF boundary",            f"f={f_split:.2f}  band {split_band}/{n_bands}"),
    ]
    gain_col = CB_GREEN if psnr_gain > 0 else CB_RED
    for i, (label, val) in enumerate(rows):
        y = 0.92 - i * 0.135
        ax.text(0.02, y, label, transform=ax.transAxes,
                fontsize=9, va="center", color="#333333")
        ax.text(0.98, y, val,   transform=ax.transAxes,
                fontsize=9.5, va="center", ha="right", fontweight="bold",
                color=gain_col if i == 2 else CB_BLUE)
        if i < len(rows) - 1:
            ax.plot([0.0, 1.0], [y - 0.062, y - 0.062],
                    transform=ax.transAxes, color="#EEEEEE", lw=0.8)
    ax.set_title("Summary Metrics", fontsize=9, pad=6)
    fig.tight_layout()
    _save(fig, "3C_scene_quality", subdir)

    # ── Verify result[4] is the expected signal ────────────────────────────
    print(f"\n  [verify] result[4] rev_partial shapes: {rev_list[0].shape}")
    print(f"  [verify] secret shape               : {secrets[0].shape}")
    print(f"  If Partial Recon PSNR < Direct Recon, result[4] may not be")
    print(f"  the final output — check forward_h_r return order carefully.")
def section4_detectability(covers, containers, out_dir):
    """
    Section 4: Steganalysis Detectability
    Goal: show the embedding is undetectable by blind steganalysers.

    Plot A — SRM score distributions: cover vs container
    Plot B — ROC curve: AUC near 0.5 = undetectable
    Plot C — RS steganalysis: estimated embedding rate
    """
    print("\n=== Section 4: Detectability Analysis ===")
    from scipy.stats import gaussian_kde
    from sklearn.metrics import roc_curve, auc
    subdir = os.path.join(out_dir, "04_detectability")
    os.makedirs(subdir, exist_ok=True)

    # ── SRM feature extraction ─────────────────────────────────────────────
    def _srm_score(img: torch.Tensor) -> float:
        arr = img.cpu().float().numpy()
        gray = 0.299*arr[0] + 0.587*arr[1] + 0.114*arr[2]
        gray_t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
        f1 = np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],
                        [2,-6,8,-6,2],[-1,2,-2,2,-1]], dtype=np.float32) / 12.0
        f2 = np.zeros((5,5), dtype=np.float32)
        f2[1:4,1:4] = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float32)
        f3 = np.array([[0,0,-1,0,0],[0,-1,2,-1,0],[-1,2,0,2,-1],
                        [0,-1,2,-1,0],[0,0,-1,0,0]], dtype=np.float32) / 4.0
        kernels = torch.from_numpy(
            np.stack([f1,f2,f3])[:,np.newaxis]).to(gray_t.device)
        res = F.conv2d(gray_t, kernels, padding=2).clamp(-3/255, 3/255)
        return float(res.abs().mean() / (gray_t.abs().mean() + 1e-8))

    print("  Computing SRM scores...")
    cov_scores  = np.array([_srm_score(c) for c in covers])
    cont_scores = np.array([_srm_score(c) for c in containers])

    # ── RS analysis ────────────────────────────────────────────────────────
    def _discriminant(g):
        return float(np.sum(np.abs(np.diff(g.astype(np.int32)))))

    def _flip(g, mask):
        out = g.copy().astype(np.int32)
        for i, m in enumerate(mask):
            if m == 1:    out[i] ^= 1
            elif m == -1: out[i] = out[i]-1 if out[i]%2==0 else out[i]+1
        return np.clip(out, 0, 255).astype(np.uint8)

    def _rs_channel(ch_u8):
        H, W = ch_u8.shape
        mask = np.array([0,1,0,1])
        Rm=Sm=R_m=S_m=ng=0
        for row in range(H):
            for col in range(0, W-3, 4):
                g = ch_u8[row, col:col+4]
                f0=_discriminant(g)
                fp=_discriminant(_flip(g, mask))
                fn=_discriminant(_flip(g,-mask))
                if fp>f0: Rm+=1
                elif fp<f0: Sm+=1
                if fn>f0: R_m+=1
                elif fn<f0: S_m+=1
                ng+=1
        if ng==0: return 0.0
        Rm/=ng; Sm/=ng; R_m/=ng; S_m/=ng
        a=2*(Rm+R_m-2*(Sm+S_m))
        b=(R_m-Rm)+(Sm-S_m)-(R_m+Rm-2*(S_m+Sm))
        c=(R_m-Rm)/2 if abs(R_m-Rm)>1e-10 else 0.0
        if abs(a)<1e-10: return 0.0
        disc=b**2-4*a*c
        if disc<0: return 0.0
        cands=[r for r in [(-b+np.sqrt(disc))/(2*a),(-b-np.sqrt(disc))/(2*a)]
               if 0<=r<=0.5]
        return min(cands) if cands else 0.0

    def _rs_image(img):
        arr=(img.clamp(0,1).cpu().numpy()*255).astype(np.uint8)
        return float(np.mean([_rs_channel(arr[ch]) for ch in range(3)]))

    print("  Running RS analysis...")
    n_rs = min(30, len(covers))
    cov_phat  = np.array([_rs_image(covers[i])     for i in range(n_rs)])
    cont_phat = np.array([_rs_image(containers[i]) for i in range(n_rs)])

    # ── statistics ─────────────────────────────────────────────────────────
    y_true  = np.array([0]*len(cov_scores) + [1]*len(cont_scores))
    y_score = np.concatenate([cov_scores, cont_scores])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc     = auc(fpr, tpr)

    print(f"  SRM mean cover     : {cov_scores.mean():.4f}")
    print(f"  SRM mean container : {cont_scores.mean():.4f}")
    print(f"  ROC AUC            : {roc_auc:.4f}  (0.5 = undetectable)")
    print(f"  RS p_hat cover     : {cov_phat.mean():.5f}")
    print(f"  RS p_hat container : {cont_phat.mean():.5f}")

    # ── Plot 4A: SRM score distributions ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    # title set via ax.set_title below
    lo = min(cov_scores.min(), cont_scores.min())
    hi = max(cov_scores.max(), cont_scores.max())
    xs = np.linspace(lo, hi, 300)
    for scores, col, ls, label in [
        (cov_scores,  CB_BLUE,   "-",  f"Cover  μ={cov_scores.mean():.4f}"),
        (cont_scores, CB_ORANGE, "--", f"Container  μ={cont_scores.mean():.4f}"),
    ]:
        if scores.std() > 1e-10:
            kde = gaussian_kde(scores, bw_method="scott")
            ax.plot(xs, kde(xs), color=col, ls=ls, lw=1.8, label=label)
            ax.fill_between(xs, kde(xs), alpha=0.08, color=col)
            ax.axvline(scores.mean(), color=col, lw=0.8, ls=":")
    ax.set_xlabel("SRM Residual Score")
    ax.set_ylabel("Density")
    ax.text(0.97, 0.04,
            f"AUC = {roc_auc:.4f}\n(0.5 = ideal)",
            transform=ax.transAxes, fontsize=9, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE, lw=0.7))
    ax.set_title("SRM Score Distribution — Cover vs Container", fontsize=9, pad=6)
    ax.legend()
    fig.tight_layout()
    _save(fig, "4A_srm_scores", subdir)

    # ── Plot 4B: FFT radial energy — cover vs container ──────────────────
    print("  Computing FFT radial energy comparison...")
    def _fft_radial(img_t, n_bins=32):
        arr  = img_t.cpu().float().numpy()
        gray = 0.299*arr[0] + 0.587*arr[1] + 0.114*arr[2]
        H, W = gray.shape
        F    = np.abs(np.fft.fftshift(np.fft.fft2(gray)))**2
        cy, cx = H//2, W//2
        Y, X  = np.ogrid[:H, :W]
        R = np.sqrt((X-cx)**2 + (Y-cy)**2).astype(int)
        r_max = min(cy, cx)
        bins  = np.linspace(0, r_max, n_bins+1, dtype=int)
        e = np.zeros(n_bins)
        for i in range(n_bins):
            m = (R >= bins[i]) & (R < bins[i+1])
            e[i] = F[m].mean() if m.any() else 0.0
        return e

    n_fft = 32
    fft_cov  = np.mean([_fft_radial(c, n_fft) for c in covers],     axis=0)
    fft_cont = np.mean([_fft_radial(c, n_fft) for c in containers], axis=0)
    fft_x    = np.arange(n_fft)
    fft_diff = fft_cont - fft_cov

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    ax.plot(fft_x, np.log1p(fft_cov),  color=CB_BLUE,   lw=1.6,
            marker="o", markevery=4, label="Cover")
    ax.plot(fft_x, np.log1p(fft_cont), color=CB_ORANGE, lw=1.6,
            ls="--", marker="s", markevery=4, label="Container")
    ax.set_title("FFT Radial Energy — Cover vs Container", fontsize=9, pad=6)
    ax.set_xlabel("Radial frequency bin")
    ax.set_ylabel("log(1 + mean power)")
    ax.legend(fontsize=8)

    ax = axes[1]
    bar_cols = [CB_ORANGE if v >= 0 else CB_BLUE for v in fft_diff]
    ax.bar(fft_x, fft_diff, color=bar_cols, linewidth=0)
    ax.axhline(0, color=CB_BLACK, lw=0.7, alpha=0.5)
    ax.set_title("FFT Energy Difference (Container - Cover)", fontsize=9, pad=6)
    ax.set_xlabel("Radial frequency bin")
    ax.set_ylabel("Power difference")
    fig.tight_layout()
    _save(fig, "4B_fft_comparison", subdir)

    # ── Plot 4C: ROC curve ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.5, _H))
    # title set via ax.set_title below
    ax.plot(fpr, tpr, color=CB_BLUE, lw=1.8, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0,1],[0,1], color=CB_BLACK, lw=0.8, ls="--", alpha=0.5,
            label="Chance (AUC=0.5)")
    ax.fill_between(fpr, tpr, alpha=0.07, color=CB_BLUE)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    ax.set_title("ROC Curve — Blind SRM Steganalyser", fontsize=9, pad=6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, "4C_roc_curve", subdir)

    # ── Plot 4D: RS embedding rate ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    # title set via ax.set_title below
    lo2 = min(cov_phat.min(), cont_phat.min())
    hi2 = max(cov_phat.max(), cont_phat.max())
    xs2 = np.linspace(max(0, lo2-0.002), hi2+0.002, 300)
    for vals, col, ls, label in [
        (cov_phat,  CB_BLUE,   "-",  f"Cover  μ={cov_phat.mean():.5f}"),
        (cont_phat, CB_ORANGE, "--", f"Container  μ={cont_phat.mean():.5f}"),
    ]:
        if vals.std() > 1e-10:
            kde = gaussian_kde(vals, bw_method="scott")
            ax.plot(xs2, kde(xs2), color=col, ls=ls, lw=1.8, label=label)
            ax.fill_between(xs2, kde(xs2), alpha=0.08, color=col)
            ax.axvline(vals.mean(), color=col, lw=0.8, ls=":")
    ax.axvline(0, color=CB_BLACK, lw=0.6, ls="--", alpha=0.4, label="Ideal (p=0)")
    ax.set_xlabel(r"Estimated embedding rate $\hat{p}$")
    ax.set_ylabel("Density")
    ax.set_title("RS Steganalysis — Estimated Embedding Rate", fontsize=9, pad=6)
    ax.legend()
    fig.tight_layout()
    _save(fig, "4D_rs_analysis", subdir)

    print(f"\n  Section 4 summary:")
    print(f"    AUC = {roc_auc:.4f}  {'(near 0.5 — undetectable)' if abs(roc_auc-0.5)<0.1 else '(detectable!)'}")
    print(f"    RS cover p_hat     : {cov_phat.mean():.5f}")
    print(f"    RS container p_hat : {cont_phat.mean():.5f}")


def section5_system_performance(covers, containers, secrets,
                                  rev_list, rec_lens_list, out_dir):
    """
    Section 5: System Performance Summary

    Q1: How good is the cover/container pair?
        PSNR and SSIM between cover and container.
        High = embedding invisible.

    Q2: How good is the secret/restored secret pair?
        PSNR(secret, rev_partial)   — steganographic recovery
        PSNR(secret, rec_lensless)  — theoretical upper bound (direct reconstruction)
        Gap = cost of steganographic channel.
    """
    print("\n=== Section 5: System Performance Summary ===")
    from scipy.stats import pearsonr
    subdir = os.path.join(out_dir, "05_system_performance")
    os.makedirs(subdir, exist_ok=True)

    n = len(secrets)

    # ── Q1: cover vs container ─────────────────────────────────────────────
    psnrs_cc   = [safe_psnr(covers[i], containers[i]) for i in range(n)]
    ssims_cc   = [safe_ssim(covers[i], containers[i]) for i in range(n)]
    mean_psnr_cc = float(np.mean(psnrs_cc))
    mean_ssim_cc = float(np.mean(ssims_cc))

    # ── Q2: secret vs restored + upper bound ──────────────────────────────
    psnrs_stego  = [safe_psnr(secrets[i], rev_list[i])      for i in range(n)]
    ssims_stego  = [safe_ssim(secrets[i], rev_list[i])      for i in range(n)]
    psnrs_direct = [safe_psnr(secrets[i], rec_lens_list[i]) for i in range(n)]
    ssims_direct = [safe_ssim(secrets[i], rec_lens_list[i]) for i in range(n)]

    mean_psnr_stego  = float(np.mean(psnrs_stego))
    mean_ssim_stego  = float(np.mean(ssims_stego))
    mean_psnr_direct = float(np.mean(psnrs_direct))
    mean_ssim_direct = float(np.mean(ssims_direct))
    psnr_gap         = mean_psnr_direct - mean_psnr_stego

    print(f"\n  Q1 — Cover vs Container (invisibility):")
    print(f"    PSNR : {mean_psnr_cc:.2f} dB   (higher = more invisible)")
    print(f"    SSIM : {mean_ssim_cc:.4f}       (higher = more invisible)")
    print(f"\n  Q2 — Secret recovery quality:")
    print(f"    Direct Reconstruction (upper bound) : {mean_psnr_direct:.2f} dB  SSIM={mean_ssim_direct:.4f}")
    print(f"    Steganographic Recovery             : {mean_psnr_stego:.2f} dB  SSIM={mean_ssim_stego:.4f}")
    print(f"    Gap (cost of stego channel)         : {psnr_gap:.2f} dB")

    # ── Figure: two panels ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(_W, _H + 0.4),
                              gridspec_kw={"wspace": 0.42})

    # Left: PSNR distributions — all three comparisons
    ax = axes[0]
    ax.hist(psnrs_cc,     bins=12, color=CB_BLUE,   alpha=0.75,
            edgecolor="white", lw=0.4,
            label=f"Cover vs Container  μ={mean_psnr_cc:.1f} dB")
    ax.hist(psnrs_direct, bins=12, color=CB_GREEN,  alpha=0.75,
            edgecolor="white", lw=0.4,
            label=f"Direct Recon vs Secret  μ={mean_psnr_direct:.1f} dB")
    ax.hist(psnrs_stego,  bins=12, color=CB_PURPLE, alpha=0.75,
            edgecolor="white", lw=0.4,
            label=f"Stego Recovery vs Secret  μ={mean_psnr_stego:.1f} dB")
    ax.axvline(mean_psnr_cc,     color=CB_BLUE,   lw=1.5, ls="--")
    ax.axvline(mean_psnr_direct, color=CB_GREEN,  lw=1.5, ls="--")
    ax.axvline(mean_psnr_stego,  color=CB_PURPLE, lw=1.5, ls="--")
    ax.set_xlabel("PSNR (dB)")
    ax.set_ylabel("Count")
    ax.set_title("PSNR Distributions — All Pairs", fontsize=9, pad=6)
    ax.legend(fontsize=7.5)

    # Right: summary bar chart with PSNR and SSIM
    ax = axes[1]
    metrics = [
        ("Cover vs\nContainer",      mean_psnr_cc,     mean_ssim_cc,     CB_BLUE),
        ("Direct Recon\nvs Secret",   mean_psnr_direct, mean_ssim_direct, CB_GREEN),
        ("Stego Recovery\nvs Secret", mean_psnr_stego,  mean_ssim_stego,  CB_PURPLE),
    ]
    x      = np.arange(len(metrics))
    width  = 0.35
    psnr_vals = [m[1] for m in metrics]
    ssim_vals = [m[2] * 50 for m in metrics]   # scale SSIM to PSNR range for dual axis
    cols      = [m[3] for m in metrics]

    bars1 = ax.bar(x - width/2, psnr_vals, width=width,
                   color=cols, alpha=0.85, linewidth=0, label="PSNR (dB)")
    for bar, v in zip(bars1, psnr_vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.3,
                f"{v:.1f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold")

    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, [m[2] for m in metrics], width=width,
                    color=cols, alpha=0.45, linewidth=0, label="SSIM")
    for bar, v in zip(bars2, [m[2] for m in metrics]):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.01,
                 f"{v:.3f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("SSIM", color="#666666")
    ax2.tick_params(axis="y", colors="#666666", direction="in")
    ax2.set_ylim(0, 1.2)

    # annotate the gap
    y_gap = max(psnr_vals) * 1.05
    ax.annotate("",
                xy=(x[2] - width/2, mean_psnr_stego),
                xytext=(x[1] - width/2, mean_psnr_direct),
                arrowprops=dict(arrowstyle="<->", color=CB_RED, lw=1.5))
    ax.text(x[1] + 0.05, (mean_psnr_stego + mean_psnr_direct)/2,
            f"Gap\n{psnr_gap:.1f} dB",
            fontsize=8, color=CB_RED, va="center", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("System Performance Summary", fontsize=9, pad=6)
    ax.set_ylim(0, max(psnr_vals) * 1.25)

    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, fontsize=8, loc="upper left")

    fig.tight_layout()
    _save(fig, "5A_system_performance", subdir)


def compile_report_pdf(out_dir):
    """
    Collects all generated PNG plots in section order and compiles
    them into a single PDF report: eval_report.pdf
    """
    print("\n=== Compiling PDF Report ===")
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.platypus import (SimpleDocTemplate, Image as RLImage,
                                        Paragraph, Spacer, PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
    except ImportError:
        print("  [warn] reportlab not installed — skipping PDF")
        print("         pip install reportlab --break-system-packages")
        return

    # ── collect PNGs in section order ─────────────────────────────────────
    section_order = [
        ("00_frequency_basis",   "Section 0 — Frequency Analysis Foundation"),
        ("01_lensless_analysis", "Section 1 — Lensless Conversion Analysis"),
        ("02_cover_container",   "Section 2 — Cover / Container Pair"),
        ("03_secret_restoration","Section 3 — Secret Restoration"),
        ("04_detectability",     "Section 4 — Detectability Analysis"),
        ("05_system_performance","Section 5 — System Performance Summary"),
    ]

    # ── build story ────────────────────────────────────────────────────────
    pdf_path = os.path.join(out_dir, "eval_report.pdf")
    doc  = SimpleDocTemplate(pdf_path, pagesize=landscape(A4),
                              leftMargin=1.5*cm, rightMargin=1.5*cm,
                              topMargin=1.5*cm,  bottomMargin=1.5*cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("SectionTitle",
                                  parent=styles["Heading1"],
                                  fontSize=13, spaceAfter=8,
                                  textColor=colors.HexColor("#0072B2"))
    caption_style = ParagraphStyle("Caption",
                                    parent=styles["Normal"],
                                    fontSize=7.5, textColor=colors.grey,
                                    spaceAfter=6)

    story = []

    # Cover page
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph("Lensless Steganography — Evaluation Report",
                            ParagraphStyle("Cover", parent=styles["Title"],
                                           fontSize=22, spaceAfter=16,
                                           textColor=colors.HexColor("#0072B2"))))
    story.append(Paragraph("Frequency-domain analysis of the full pipeline:",
                            styles["Normal"]))
    story.append(Spacer(1, 0.4*cm))
    for _, label in section_order:
        story.append(Paragraph(f"• {label}", styles["Normal"]))
    story.append(PageBreak())

    # Page width available for images
    page_w = landscape(A4)[0] - 3*cm   # total - margins

    for subdir_name, section_label in section_order:
        subdir_path = os.path.join(out_dir, subdir_name)
        if not os.path.isdir(subdir_path):
            print(f"  [skip] {subdir_name} — folder not found")
            continue

        # collect PNGs sorted by filename
        pngs = sorted([f for f in os.listdir(subdir_path)
                        if f.endswith(".png")])
        if not pngs:
            continue

        # section heading
        story.append(Paragraph(section_label, title_style))

        for png in pngs:
            png_path = os.path.join(subdir_path, png)
            try:
                from PIL import Image as PILImage
                with PILImage.open(png_path) as im:
                    iw, ih = im.size
                # scale to fit page width, maintain aspect ratio
                scale  = page_w / iw
                img_h  = ih * scale
                # if too tall, scale down further
                max_h  = landscape(A4)[1] - 5*cm
                if img_h > max_h:
                    scale  = max_h / ih
                    img_h  = max_h
                img_w  = iw * scale

                story.append(RLImage(png_path, width=img_w, height=img_h))
                story.append(Paragraph(png.replace(".png","").replace("_"," "),
                                        caption_style))
                story.append(Spacer(1, 0.3*cm))
            except Exception as e:
                print(f"  [warn] could not add {png}: {e}")

        story.append(PageBreak())

    doc.build(story)
    print(f"  [OK] PDF saved: {pdf_path}")
    return pdf_path


def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device(opt.device)
    print(f"[OK] Device: {device}  |  Output: {opt.out_dir}")

    Hnet, Rnet = build_networks(opt.ckpt_dir, device)

    print("\n-- Collecting data --")
    secrets, lensless_list, covers, containers, rev_list, rev_lens_list, rec_lens_list = collect_data(
        opt.data_dir, opt.batch_size, Hnet, Rnet, device, n_sample=opt.n_sample)

    # Section 1 — Lensless analysis
    # Returns (peak_f, f_split_mtf):
    #   peak_f      — PSNR-peak f_split (authoritative — used by all downstream plots)
    #   f_split_mtf — MTF-derived split (shown in 1A for reference only)
    f_split, f_split_mtf = section1_lensless_analysis(
        secrets, lensless_list, rec_lens_list, opt.out_dir)
    print(f"  Authoritative f_split (PSNR peak) : {f_split:.3f}")
    print(f"  MTF-derived f_split               : {f_split_mtf:.3f}")

    # Section 0 — Frequency basis foundation
    # Run after section1 so f_split is known from PSNR peak
    section0_frequency_basis(secrets, covers, f_split, opt.out_dir)

    # Section 2 — Cover/Container analysis
    section2_cover_container(
        covers, containers, f_split, opt.out_dir)

    # Section 3 — Secret restoration
    section3_secret_restoration(
        secrets, lensless_list, rev_list, rev_lens_list, rec_lens_list, f_split, opt.out_dir)

    # Section 4 — Detectability
    section4_detectability(covers, containers, opt.out_dir)

    # Section 5 — System performance summary
    section5_system_performance(
        covers, containers, secrets,
        rev_list, rec_lens_list, opt.out_dir)

    print(f"\n[OK] All plots saved to {opt.out_dir}")
    print(f"     00_frequency_basis/   — LF/HF foundation")
    print(f"     01_lensless_analysis/ — PSF MTF, energy loss, baseline PSNR")
    print(f"     02_cover_container/   — embedding invisibility")
    print(f"     03_secret_restoration/— recovery quality")
    print(f"     04_detectability/     — steganalysis")
    print(f"     05_system_performance/— Q1/Q2 summary")

    # Compile all plots into a single PDF report
    compile_report_pdf(opt.out_dir)


if __name__ == "__main__":
    main()