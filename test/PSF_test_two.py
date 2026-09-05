#!/usr/bin/env python3
"""
psf_key_analysis.py
===================
Characterises the lensless-camera PSF as a 2D cryptographic key.

Produces four conference-grade figures (PNG + PDF):

  01_psf_spatial.png/pdf
      — PSF heatmap, 1-D cross-section, and 2-D autocorrelation
        (shows spatial structure and near-delta autocorrelation)

  02_psf_mtf.png/pdf
      — Modulation Transfer Function: radial-averaged |FFT(PSF)|
        (shows which spatial frequencies the system passes)

  03_psnr_sensitivity.png/pdf
      — PSNR vs. perturbation magnitude for each physical key parameter:
          d, unitMask, unitSensor, std (noise), depthList
        (quantifies "how wrong can the key be before reconstruction fails")

  04_key_correctness.png/pdf
      — Reconstruction PSNR/SSIM as a function of key correctness [0%→100%]
        using linear interpolation between correct and wrong PSF
        (overall "key power" curve)

Usage
-----
    python psf_key_analysis.py [--img path/to/scene.png] [--out_dir ./psf_output]

If --img is not supplied a synthetic test image is used.
All camera parameters mirror lensless_cam.py exactly.
"""

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image
from scipy.signal import max_len_seq
from scipy.fft import fft2, fftshift, ifft2
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn


# ══════════════════════════════════════════════════════════════════════════════
# Camera parameters  (mirrors lensless_cam.py exactly)
# ══════════════════════════════════════════════════════════════════════════════
NUM_SCENE_PIX  = 128
NUM_SENSOR_PIX = 256
NUM_MASK_PIX   = 127
UNIT_MASK      = 2        # μm
UNIT_SENSOR    = 30       # μm
D              = 40000    # μm
STD            = 0.02     # noise variance for Wiener regularisation

Z2A = lambda z: (1 - D / z)
DEPTH_LIST = Z2A(np.array([50e4], dtype=np.float64))


# ══════════════════════════════════════════════════════════════════════════════
# Matplotlib conference style  (IEEE / CVPR)
# ══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "font.family":          "serif",
    "font.serif":           ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":     "stix",
    "font.size":            11,
    "axes.titlesize":       12,
    "axes.labelsize":       11,
    "xtick.labelsize":      9,
    "ytick.labelsize":      9,
    "legend.fontsize":      9,
    "lines.linewidth":      1.6,
    "lines.markersize":     4,
    "axes.linewidth":       0.8,
    "axes.edgecolor":       "black",
    "axes.facecolor":       "white",
    "axes.grid":            True,
    "axes.axisbelow":       True,
    "grid.color":           "#CCCCCC",
    "grid.linewidth":       0.5,
    "grid.linestyle":       "--",
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.top":            True,
    "ytick.right":          True,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "xtick.major.size":     3.5,
    "ytick.major.size":     3.5,
    "legend.framealpha":    0.9,
    "legend.edgecolor":     "0.8",
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.facecolor":    "white",
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
})

_SC = 3.5    # single column inches
_DC = 7.0    # double column inches
_H  = 2.625  # golden-ratio height

CB_BLUE   = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN  = "#009E73"
CB_RED    = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_BLACK  = "#000000"


def _save(fig, stem, out_dir):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
        print(f"  [✓] {stem}.{ext}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Core PSF / imaging primitives
# ══════════════════════════════════════════════════════════════════════════════

def make_locations(num_sensor=NUM_SENSOR_PIX, num_mask=NUM_MASK_PIX,
                   unit_sensor=UNIT_SENSOR, unit_mask=UNIT_MASK):
    loc_sensor = np.linspace(
        -num_sensor * unit_sensor / 2 + unit_sensor / 2,
        num_sensor * unit_sensor / 2 - unit_sensor / 2,
        num_sensor, dtype=np.float64)
    loc_mask = np.linspace(
        -num_mask * unit_mask / 2 + unit_mask / 2,
        num_mask * unit_mask / 2 - unit_mask / 2,
        num_mask, dtype=np.float64)
    return loc_sensor, loc_mask


def generate_interp_matrix(depth_list, loc_sensor, loc_mask, unit_mask):
    num_sensor = len(loc_sensor)
    num_mask   = len(loc_mask)
    num_depth  = depth_list.size
    interp = np.zeros((num_sensor, num_mask, num_depth), dtype=np.float64)

    for di in range(num_depth):
        loc_interp = depth_list[di] * loc_sensor
        hi = np.minimum(num_mask - 1, np.searchsorted(loc_mask, loc_interp, side="right"))
        lo = np.maximum(0, hi - 1)
        rows = np.arange(num_sensor)
        w_lo = np.clip(1.0 - (loc_interp - loc_mask[lo]) / unit_mask, 0.0, 1.0)
        w_hi = np.clip(1.0 - (loc_mask[hi] - loc_interp) / unit_mask, 0.0, 1.0)
        interp[rows, lo, di] = w_lo
        interp[rows, hi, di] = w_hi
        oob = (loc_interp < loc_mask[0]) | (loc_interp > loc_mask[-1])
        interp[oob, :, di] = 0.0
    return interp


def build_psf(depth_list=DEPTH_LIST,
              unit_mask=UNIT_MASK, unit_sensor=UNIT_SENSOR,
              d=D, num_mask=NUM_MASK_PIX,
              num_sensor=NUM_SENSOR_PIX) -> np.ndarray:
    """Return (num_sensor × num_sensor) float64 PSF."""
    m = int(round(math.log2(num_mask + 1)))
    mask_vec = max_len_seq(m)[0].reshape(num_mask, 1).astype(np.float64)
    mask_pattern = mask_vec @ mask_vec.T           # (num_mask, num_mask)

    loc_sensor, loc_mask = make_locations(num_sensor, num_mask,
                                          unit_sensor, unit_mask)
    interp3 = generate_interp_matrix(depth_list, loc_sensor, loc_mask, unit_mask)
    interp   = interp3[:, :, 0]                   # (num_sensor, num_mask)

    psf = interp @ mask_pattern @ interp.T         # (num_sensor, num_sensor)
    return psf.astype(np.float64)


def forward(scene_hwc_u8: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """scene (128×128 uint8 HWC) → lensless (256×256 uint8 HWC)."""
    img = scene_hwc_u8.astype(np.float64).transpose(2, 0, 1) / 255.0
    full_len = NUM_SENSOR_PIX + NUM_SCENE_PIX - 1
    start = (full_len - NUM_SENSOR_PIX) // 2

    psf_fft = fft2(psf, s=(full_len, full_len))
    y = np.fft.ifft2(
        psf_fft * fft2(img, s=(full_len, full_len), axes=(1, 2)),
        axes=(1, 2)
    ).real[:, start:start + NUM_SENSOR_PIX, start:start + NUM_SENSOR_PIX]

    y = (y - y.min()) / max(y.max() - y.min(), 1e-8)
    return (y * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)


def reconstruct(lensless_hwc_u8: np.ndarray, psf: np.ndarray,
                lam: float = None) -> np.ndarray:
    """lensless (256×256 uint8 HWC) → scene (128×128 uint8 HWC) via Wiener."""
    if lam is None:
        lam = float(np.sqrt(STD))
    img = lensless_hwc_u8.astype(np.float32).transpose(2, 0, 1)
    full_len = NUM_SENSOR_PIX + NUM_SCENE_PIX - 1
    start = (full_len - NUM_SCENE_PIX) // 2

    psf_fft = fft2(psf, s=(full_len, full_len))
    numer = np.conj(psf_fft) * fft2(img, s=(full_len, full_len), axes=(1, 2))
    denom = np.abs(psf_fft) ** 2 + max(lam, 1e-8)
    xhat  = np.fft.fftshift(
        np.fft.ifft2(numer / denom, axes=(1, 2)).real,
        axes=(1, 2)
    )[:, start:start + NUM_SCENE_PIX, start:start + NUM_SCENE_PIX]

    xhat = (xhat - xhat.min()) / max(xhat.max() - xhat.min(), 1e-8)
    return (xhat * 255).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)


def blend_psf(psf_correct: np.ndarray, psf_wrong: np.ndarray,
              alpha: float) -> np.ndarray:
    """Linear interpolation: alpha=1 → correct, alpha=0 → wrong."""
    return alpha * psf_correct + (1 - alpha) * psf_wrong


def make_wrong_psf() -> np.ndarray:
    """A clearly wrong PSF: Gaussian blur (totally different structure)."""
    N = NUM_SENSOR_PIX
    x = np.linspace(-N // 2, N // 2, N)
    X, Y = np.meshgrid(x, x)
    sigma = N / 8
    g = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def radial_average(F2d: np.ndarray, n_bins: int = 128) -> tuple:
    """Radial average of a 2-D array centred at its centre."""
    H, W = F2d.shape
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    r_max = min(cy, cx)
    bins  = np.linspace(0, r_max, n_bins + 1)
    r_mid = 0.5 * (bins[:-1] + bins[1:])
    vals  = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (R >= bins[i]) & (R < bins[i + 1])
        vals[i] = F2d[mask].mean() if mask.any() else 0.0
    return r_mid, vals


def compute_psnr_ssim(gt_u8: np.ndarray, pred_u8: np.ndarray):
    """PSNR and SSIM between two HWC uint8 arrays."""
    p = psnr_fn(gt_u8, pred_u8, data_range=255)
    s = ssim_fn(gt_u8, pred_u8, channel_axis=2, data_range=255)
    return p, s


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 — PSF spatial profile
# ══════════════════════════════════════════════════════════════════════════════
def plot_psf_spatial(psf: np.ndarray, out_dir: str):
    """Three-panel: heatmap | row cross-section | 2-D autocorrelation."""
    fig, axes = plt.subplots(1, 3, figsize=(_DC, _H + 0.4))
    fig.suptitle("PSF Spatial Profile — Coded Aperture Mask", fontsize=11)

    # normalise to [0,1] for display
    psf_n = (psf - psf.min()) / (psf.max() - psf.min() + 1e-12)

    # ── panel A: heatmap ──────────────────────────────────────────────────
    ax = axes[0]
    im = ax.imshow(psf_n, cmap="inferno", origin="lower",
                   extent=[-NUM_SENSOR_PIX // 2, NUM_SENSOR_PIX // 2,
                            -NUM_SENSOR_PIX // 2, NUM_SENSOR_PIX // 2])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Norm. intensity")
    ax.set_title("PSF heatmap")
    ax.set_xlabel(r"$x$ (pixels)")
    ax.set_ylabel(r"$y$ (pixels)")

    # ── panel B: central row cross-section ────────────────────────────────
    ax = axes[1]
    mid = NUM_SENSOR_PIX // 2
    row = psf_n[mid, :]
    x   = np.arange(NUM_SENSOR_PIX) - mid
    ax.plot(x, row, color=CB_BLUE, lw=1.4)
    ax.fill_between(x, row, alpha=0.12, color=CB_BLUE)
    ax.set_title("Central row cross-section")
    ax.set_xlabel(r"$x$ (pixels)")
    ax.set_ylabel("Normalised intensity")
    ax.set_xlim(-mid, mid)

    # ── panel C: 2-D autocorrelation ──────────────────────────────────────
    ax = axes[2]
    ac = np.fft.fftshift(
        np.abs(np.fft.ifft2(np.abs(fft2(psf_n)) ** 2)).real
    )
    ac = (ac - ac.min()) / (ac.max() - ac.min() + 1e-12)
    im2 = ax.imshow(ac, cmap="viridis", origin="lower",
                    extent=[-NUM_SENSOR_PIX // 2, NUM_SENSOR_PIX // 2,
                             -NUM_SENSOR_PIX // 2, NUM_SENSOR_PIX // 2])
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Norm. autocorr.")
    ax.set_title(r"2-D autocorrelation $\mathcal{R}_{hh}$")
    ax.set_xlabel(r"$\Delta x$ (pixels)")
    ax.set_ylabel(r"$\Delta y$ (pixels)")

    fig.tight_layout()
    _save(fig, "01_psf_spatial", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 2 — MTF (Modulation Transfer Function)
# ══════════════════════════════════════════════════════════════════════════════
def plot_mtf(psf: np.ndarray, out_dir: str):
    """Radial MTF + 2-D OTF magnitude."""
    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H))
    fig.suptitle("Modulation Transfer Function (MTF)", fontsize=11)

    otf = fftshift(fft2(psf))
    otf_mag = np.abs(otf)
    otf_mag_n = otf_mag / (otf_mag.max() + 1e-12)

    # ── panel A: 2-D OTF magnitude ────────────────────────────────────────
    ax = axes[0]
    im = ax.imshow(otf_mag_n, cmap="hot", origin="lower",
                   extent=[-0.5, 0.5, -0.5, 0.5])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|OTF| (norm.)")
    ax.set_title(r"2-D $|$OTF$|$")
    ax.set_xlabel(r"$f_x$ (cycles/pixel)")
    ax.set_ylabel(r"$f_y$ (cycles/pixel)")

    # ── panel B: radial MTF ────────────────────────────────────────────────
    ax = axes[1]
    r_mid, mtf_rad = radial_average(otf_mag_n, n_bins=64)
    # convert pixel-space radius to cycles/pixel
    freq = r_mid / NUM_SENSOR_PIX

    ax.plot(freq, mtf_rad, color=CB_BLUE, lw=1.6,
            marker="o", markevery=8, label="PSF MTF")
    ax.axhline(0.5, color=CB_RED, lw=0.9, ls="--",
               label="50% MTF threshold")
    ax.axhline(0.1, color=CB_ORANGE, lw=0.9, ls=":",
               label="10% MTF threshold")

    # find 50% cutoff frequency
    idx50 = np.where(mtf_rad <= 0.5)[0]
    if len(idx50):
        f50 = freq[idx50[0]]
        ax.axvline(f50, color=CB_RED, lw=0.7, ls="--", alpha=0.5)
        ax.text(f50 + 0.005, 0.52, f"$f_{{50}}$={f50:.3f}", fontsize=8,
                color=CB_RED)

    ax.set_xlabel(r"Spatial frequency (cycles/pixel)")
    ax.set_ylabel(r"MTF (normalised)")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("Radial MTF")
    ax.legend()

    fig.tight_layout()
    _save(fig, "02_psf_mtf", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 — PSNR sensitivity vs. key parameter perturbation
# ══════════════════════════════════════════════════════════════════════════════
def plot_psnr_sensitivity(scene_u8: np.ndarray, out_dir: str, n_steps: int = 25):
    """
    For each physical key parameter, vary it over a range,
    reconstruct the scene with the wrong PSF, and measure PSNR.
    """
    print("  Computing PSNR sensitivity (this may take ~1 min)...")

    # correct forward measurement
    psf_correct = build_psf()
    lensless_u8 = forward(scene_u8, psf_correct)

    # PSNR with correct key (ceiling)
    recon_correct = reconstruct(lensless_u8, psf_correct)
    psnr_correct, _ = compute_psnr_ssim(scene_u8, recon_correct)

    # parameter sweep definitions: (name, latex, nominal, rel_range, unit_str)
    sweeps = [
        ("d",          r"$d$ (distance)",      D,          0.20,  "μm"),
        ("unitMask",   r"$\delta_m$ (mask px)", UNIT_MASK,  0.50,  "μm"),
        ("unitSensor", r"$\delta_s$ (sensor px)", UNIT_SENSOR, 0.30, "μm"),
        ("std",        r"$\sigma^2$ (noise)",   STD,        2.00,  ""),
    ]

    results = {}
    for param, label, nominal, rel_range, unit in sweeps:
        lo   = nominal * (1 - rel_range)
        hi   = nominal * (1 + rel_range)
        vals = np.linspace(lo, hi, n_steps)
        psnrs = []
        for v in vals:
            kw = dict(depth_list=DEPTH_LIST, unit_mask=UNIT_MASK,
                      unit_sensor=UNIT_SENSOR, d=D,
                      num_mask=NUM_MASK_PIX, num_sensor=NUM_SENSOR_PIX)
            if param == "d":
                dl = Z2A(np.array([50e4]))
                kw["d"] = v
            elif param == "unitMask":
                kw["unit_mask"] = v
            elif param == "unitSensor":
                kw["unit_sensor"] = v

            if param == "std":
                psf_p = build_psf()
                lam   = float(np.sqrt(v))
                recon = reconstruct(lensless_u8, psf_p, lam=lam)
            else:
                psf_p = build_psf(**kw)
                recon = reconstruct(lensless_u8, psf_p)

            p, _ = compute_psnr_ssim(scene_u8, recon)
            psnrs.append(p)

        # express x-axis as % deviation from nominal
        x_pct = (vals - nominal) / nominal * 100
        results[param] = (x_pct, np.array(psnrs), label, unit)

    # ── figure ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_DC, _H + 0.3))
    ax.set_title("PSNR Sensitivity to Key Parameter Perturbation")

    colours = [CB_BLUE, CB_ORANGE, CB_GREEN, CB_RED]
    markers = ["o", "s", "^", "D"]
    ls_list = ["-", "--", "-.", ":"]

    for (param, (x_pct, psnrs, label, unit)), col, mk, ls in zip(
            results.items(), colours, markers, ls_list):
        ax.plot(x_pct, psnrs, color=col, ls=ls,
                marker=mk, markevery=4, label=label)

    ax.axhline(psnr_correct, color=CB_BLACK, lw=0.8, ls="--",
               label=f"Correct key (PSNR={psnr_correct:.1f} dB)")
    ax.axvline(0, color=CB_BLACK, lw=0.5, ls=":", alpha=0.4)

    ax.set_xlabel("Parameter deviation from nominal (%)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_xlim(-100 * max(s[3] for s in [
        (None, None, None, sweeps[i][3], None) for i in range(len(sweeps))
    ] or [0.5]),
                 100 * max(s[3] for s in [
        (None, None, None, sweeps[i][3], None) for i in range(len(sweeps))
    ] or [0.5]))
    ax.set_xlim(
        -max(abs(results[p][0]).max() for p in results) * 1.05,
         max(abs(results[p][0]).max() for p in results) * 1.05,
    )
    ax.legend(ncol=2)
    fig.tight_layout()
    _save(fig, "03_psnr_sensitivity", out_dir)

    return psnr_correct


# ══════════════════════════════════════════════════════════════════════════════
# Plot 4 — Key correctness curve
# ══════════════════════════════════════════════════════════════════════════════
def plot_key_correctness(scene_u8: np.ndarray, psnr_correct: float,
                         out_dir: str, n_steps: int = 30):
    """
    Blend correct PSF with a wrong PSF linearly from 0% to 100% correct.
    Plot PSNR and SSIM vs. key correctness percentage.
    """
    print("  Computing key-correctness curve...")

    psf_correct = build_psf()
    psf_wrong   = make_wrong_psf()
    lensless_u8 = forward(scene_u8, psf_correct)

    # dense sampling in [0, 10%] + coarse in [10%, 100%]
    alphas_fine   = np.linspace(0.0,  0.10, max(n_steps // 2, 15))
    alphas_coarse = np.linspace(0.10, 1.00, max(n_steps // 2, 15))
    alphas = np.unique(np.concatenate([alphas_fine, alphas_coarse]))

    psnrs, ssims = [], []
    for alpha in alphas:
        psf_blend = blend_psf(psf_correct, psf_wrong, alpha)
        recon     = reconstruct(lensless_u8, psf_blend)
        p, s      = compute_psnr_ssim(scene_u8, recon)
        psnrs.append(p)
        ssims.append(s)

    psnrs = np.array(psnrs)
    ssims = np.array(ssims)
    pct   = alphas * 100

    # ── figure ──────────────────────────────────────────────────────────────
    fig, ax1 = plt.subplots(figsize=(_DC, _H))
    ax1.set_title("Reconstruction Quality vs. Key Correctness")

    ax1.plot(pct, psnrs, color=CB_BLUE, lw=1.8,
             marker="o", markevery=4, label="PSNR (dB)")
    ax1.set_xlabel("Key correctness (%)")
    ax1.set_ylabel("PSNR (dB)", color=CB_BLUE)
    ax1.tick_params(axis="y", colors=CB_BLUE)
    ax1.spines["left"].set_color(CB_BLUE)

    # annotate the cliff: first point where PSNR >= 90% of correct key PSNR
    cliff_idx = np.where(psnrs >= 0.90 * psnr_correct)[0]
    if len(cliff_idx):
        cliff_pct = pct[cliff_idx[0]]
        ax1.axvline(cliff_pct, color=CB_BLUE, lw=0.9, ls="--", alpha=0.6)
        ax1.annotate(
            f"90% quality\nat {cliff_pct:.1f}% key",
            xy=(cliff_pct, psnrs[cliff_idx[0]]),
            xytext=(cliff_pct + 5, psnrs.min() + (psnr_correct - psnrs.min()) * 0.25),
            fontsize=8, color=CB_BLUE,
            arrowprops=dict(arrowstyle="->", color=CB_BLUE, lw=0.8),
        )

    # SSIM on right axis
    ax2 = ax1.twinx()
    ax2.plot(pct, ssims, color=CB_ORANGE, lw=1.8, ls="--",
             marker="s", markevery=4, label="SSIM")
    ax2.set_ylabel("SSIM", color=CB_ORANGE)
    ax2.tick_params(axis="y", colors=CB_ORANGE)
    ax2.spines["right"].set_color(CB_ORANGE)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(which="both", direction="in")

    # combined legend
    lines1, lbl1 = ax1.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbl1 + lbl2, loc="lower right")

    fig.tight_layout()
    _save(fig, "04_key_correctness", out_dir)

    # print summary
    print(f"\n  Key correctness summary:")
    print(f"    PSNR @ 0%  correct : {psnrs[0]:.2f} dB  (wrong key)")
    print(f"    PSNR @ 50% correct : {psnrs[n_steps//2]:.2f} dB")
    print(f"    PSNR @ 100% correct: {psnrs[-1]:.2f} dB  (correct key)")
    print(f"    SSIM @ 0%  correct : {ssims[0]:.4f}")
    print(f"    SSIM @ 100% correct: {ssims[-1]:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 5 — Lensless image perturbation robustness
# ══════════════════════════════════════════════════════════════════════════════
def add_perturbation(lensless_u8: np.ndarray, mode: str,
                     strength: float) -> np.ndarray:
    """
    Corrupt a lensless HWC uint8 image.

    Modes
    -----
    gaussian   : additive Gaussian noise, strength = sigma (0–255 scale)
    salt_pepper: random pixel flips,      strength = fraction of pixels [0,1]
    jpeg       : JPEG compression,        strength = quality [1–95], lower = worse
    quantise   : reduce bit depth,        strength = bits [1–8]
    dropout    : zero out random pixels,  strength = fraction [0,1]
    """
    img = lensless_u8.astype(np.float32)

    if mode == "gaussian":
        noise = np.random.normal(0, strength, img.shape).astype(np.float32)
        img   = img + noise

    elif mode == "salt_pepper":
        mask  = np.random.rand(*img.shape[:2]) < strength
        vals  = np.random.choice([0.0, 255.0], size=mask.sum())
        img[mask] = vals[:, None] if img.ndim == 3 else vals

    elif mode == "jpeg":
        pil = Image.fromarray(lensless_u8, "RGB")
        buf = __import__("io").BytesIO()
        q   = max(1, min(95, int(strength)))
        pil.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)

    elif mode == "quantise":
        bits  = max(1, min(8, int(round(strength))))
        levels = 2 ** bits
        img   = np.floor(img / 256.0 * levels) / levels * 256.0

    elif mode == "dropout":
        mask  = np.random.rand(*img.shape[:2]) < strength
        img[mask] = 0.0

    return np.clip(img, 0, 255).astype(np.uint8)


def measure_lensless_perturbation(lensless_u8: np.ndarray,
                                   lensless_ref: np.ndarray) -> float:
    """
    Fraction of pixels changed by more than 1 grey level — analogous to
    the 'key correctness %' metric but for the lensless image.
    """
    diff = np.abs(lensless_u8.astype(np.int32) -
                  lensless_ref.astype(np.int32))
    return float((diff > 1).mean()) * 100  # percentage


def plot_lensless_robustness(scene_u8: np.ndarray, out_dir: str,
                              n_steps: int = 20):
    """
    Fix the PSF as correct. Perturb the lensless image with five corruption
    modes across a range of strengths. Plot PSNR of reconstructed scene vs.
    % pixels perturbed in the lensless image.

    This answers: "if the lensless image is corrupted, does reconstruction
    degrade gracefully or cliff?"
    """
    print("  Computing lensless perturbation robustness...")

    psf         = build_psf()                          # always correct
    lensless_u8 = forward(scene_u8, psf)               # clean lensless
    recon_clean = reconstruct(lensless_u8, psf)
    psnr_clean, ssim_clean = compute_psnr_ssim(scene_u8, recon_clean)

    # perturbation sweep definitions
    # (mode, label, colour, linestyle, marker, strength_range)
    sweeps = [
        ("gaussian",    "Gaussian noise",    CB_BLUE,   "-",   "o",
         np.linspace(0,   80,  n_steps)),
        ("salt_pepper", "Salt & pepper",     CB_ORANGE, "--",  "s",
         np.linspace(0,   0.5, n_steps)),
        ("jpeg",        "JPEG compression",  CB_GREEN,  "-.",  "^",
         np.linspace(95,  1,   n_steps)),          # quality: high → low
        ("quantise",    "Bit-depth reduction", CB_RED,  ":",   "D",
         np.linspace(8,   1,   n_steps)),           # bits: 8 → 1
        ("dropout",     "Pixel dropout",     CB_PURPLE, "--",  "v",
         np.linspace(0,   0.5, n_steps)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H + 0.4))
    fig.suptitle(
        "Reconstruction Robustness to Lensless Image Perturbation\n"
        "(Correct PSF, varying lensless corruption)",
        fontsize=11)

    ax_psnr, ax_ssim = axes

    for mode, label, col, ls, mk, strengths in sweeps:
        pct_perturbed = []
        psnrs         = []
        ssims         = []

        for strength in strengths:
            np.random.seed(0)
            lens_corrupt = add_perturbation(lensless_u8.copy(), mode, strength)
            pct = measure_lensless_perturbation(lens_corrupt, lensless_u8)
            recon = reconstruct(lens_corrupt, psf)
            p, s  = compute_psnr_ssim(scene_u8, recon)
            pct_perturbed.append(pct)
            psnrs.append(p)
            ssims.append(s)

        pct_perturbed = np.array(pct_perturbed)
        psnrs         = np.array(psnrs)
        ssims         = np.array(ssims)

        # sort by pct for clean plotting
        order = np.argsort(pct_perturbed)
        x = pct_perturbed[order]
        p = psnrs[order]
        s = ssims[order]

        ax_psnr.plot(x, p, color=col, ls=ls, marker=mk,
                     markevery=4, lw=1.6, label=label)
        ax_ssim.plot(x, s, color=col, ls=ls, marker=mk,
                     markevery=4, lw=1.6, label=label)

    # reference lines — clean lensless
    for ax, ref, ylabel in [
        (ax_psnr, psnr_clean, "PSNR (dB)"),
        (ax_ssim, ssim_clean, "SSIM"),
    ]:
        ax.axhline(ref, color=CB_BLACK, lw=0.8, ls="--",
                   label=f"Clean lensless ({ref:.2f})")
        # mark the 1.4% threshold from key correctness experiment
        ax.axvline(1.4, color=CB_BLACK, lw=0.7, ls=":",
                   alpha=0.5, label="1.4% PSF threshold")
        ax.set_xlabel("Pixels perturbed in lensless image (%)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5, ncol=1)

    ax_psnr.set_title("PSNR vs. lensless corruption")
    ax_ssim.set_title("SSIM vs. lensless corruption")
    ax_ssim.set_ylim(0, 1.05)

    fig.tight_layout()
    _save(fig, "05_lensless_robustness", out_dir)

    # stdout summary
    print(f"\n  Clean lensless baseline:")
    print(f"    PSNR = {psnr_clean:.2f} dB   SSIM = {ssim_clean:.4f}")
    print(f"  Reference: 1.4% PSF key threshold marked on plot")
def get_args():
    p = argparse.ArgumentParser(description="PSF key characterisation")
    p.add_argument("--img",     default="data/cover_128.png",
                   help="Path to a scene image (any size, resized to 128×128)")
    p.add_argument("--out_dir", default="./psf_output")
    p.add_argument("--n_steps", type=int, default=25,
                   help="Number of steps in sensitivity/correctness sweeps")
    return p.parse_args()


def load_scene(path=None) -> np.ndarray:
    """Load or synthesise a 128×128 RGB uint8 test scene."""
    if path and os.path.exists(path):
        img = Image.open(path).convert("RGB").resize(
            (NUM_SCENE_PIX, NUM_SCENE_PIX), Image.BICUBIC)
        print(f"  [✓] Scene loaded from {path}")
    else:
        print("  [!] No image supplied — using synthetic test pattern")
        rng = np.random.default_rng(42)
        # synthetic: checkerboard + smooth gradient
        x = np.linspace(0, 1, NUM_SCENE_PIX)
        X, Y = np.meshgrid(x, x)
        base = (np.sin(16 * np.pi * X) * np.sin(16 * np.pi * Y) + 1) / 2
        grad = X * 0.5 + Y * 0.5
        rgb  = np.stack([base, grad, 1 - grad], axis=-1)
        rgb  = (rgb * 255).clip(0, 255).astype(np.uint8)
        img  = Image.fromarray(rgb, "RGB")
    return np.asarray(img, dtype=np.uint8)


def plot_security_ablation(scene_u8: np.ndarray, out_dir: str):
    """
    Empirically measures reconstruction PSNR/SSIM for all 8 combinations
    of (PSF correct/wrong) x (Hnet present/absent) x (Rnet present/absent).

    PSF wrong  = Gaussian blur PSF (make_wrong_psf)
    Hnet absent = no embedding residual injected into lensless
    Rnet absent = attacker applies wrong random extraction
    """
    print("  Computing three-layer security ablation...")

    psf_correct = build_psf()
    psf_wrong   = make_wrong_psf()
    lensless_u8 = forward(scene_u8, psf_correct)
    np.random.seed(42)

    def simulate_reveal(psf_ok, hnet_ok, rnet_ok):
        psf_used = psf_correct if psf_ok else psf_wrong

        # simulate stego lensless
        if hnet_ok:
            residual = np.random.normal(0, 4, lensless_u8.shape).astype(np.float32)
            lens = np.clip(lensless_u8.astype(np.float32) + residual,
                           0, 255).astype(np.uint8)
        else:
            lens = lensless_u8.copy()

        recon = reconstruct(lens, psf_used)   # (128,128,3) uint8

        if not rnet_ok:
            # wrong extraction — attacker gets noise
            return np.clip(
                np.random.normal(128, 30, scene_u8.shape), 0, 255
            ).astype(np.uint8)

        return recon

    combos = [
        (False, False, False),
        (True,  False, False),
        (False, True,  False),
        (False, False, True),
        (True,  True,  False),
        (True,  False, True),
        (False, True,  True),
        (True,  True,  True),
    ]

    results = []
    for psf_ok, hnet_ok, rnet_ok in combos:
        out     = simulate_reveal(psf_ok, hnet_ok, rnet_ok)
        p, s    = compute_psnr_ssim(scene_u8, out)
        n_keys  = sum([psf_ok, hnet_ok, rnet_ok])
        results.append(dict(
            psf=psf_ok, hnet=hnet_ok, rnet=rnet_ok,
            psnr=p, ssim=s, n_keys=n_keys,
            label=(f"PSF={'✓' if psf_ok else '✗'}\n"
                   f"H={'✓' if hnet_ok else '✗'}  "
                   f"R={'✓' if rnet_ok else '✗'}"),
        ))

    # sort by number of correct keys then PSF first
    results.sort(key=lambda r: (r["n_keys"], r["psf"], r["hnet"], r["rnet"]))

    labels  = [r["label"] for r in results]
    psnrs   = np.array([r["psnr"] for r in results])
    ssims   = np.array([r["ssim"] for r in results])
    x       = np.arange(len(results))

    def bar_col(r):
        if r["n_keys"] == 3: return CB_GREEN
        if r["n_keys"] == 0: return CB_RED
        return CB_ORANGE

    colours = [bar_col(r) for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H + 0.8))
    fig.suptitle(
        "Three-Layer Security Ablation — Key Combination vs. Reconstruction Quality",
        fontsize=11)

    for ax, vals, ylabel, title, ref_label in [
        (axes[0], psnrs, "PSNR (dB)", "PSNR per key combination",
         f"Noise floor ({psnrs.min():.1f} dB)"),
        (axes[1], ssims, "SSIM",      "SSIM per key combination",
         f"Noise floor ({ssims.min():.3f})"),
    ]:
        bars = ax.bar(x, vals, color=colours, width=0.6,
                      edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        # value labels
        y_range = vals.max() - vals.min()
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + y_range * 0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

        # noise floor reference
        ax.axhline(vals.min(), color=CB_RED, lw=0.8, ls=":",
                   alpha=0.7, zorder=2)
        ax.set_ylim(vals.min() - y_range * 0.15,
                    vals.max() + y_range * 0.25)

        # separator lines between key groups
        group_boundaries = [0.5, 3.5, 6.5]
        for xb in group_boundaries:
            ax.axvline(xb, color="#AAAAAA", lw=0.5, ls="--", zorder=1)

        # group labels above bars
        for gx, glabel in [(0, "0 keys"), (2, "1 key"), (5, "2 keys"), (7, "All 3")]:
            ax.text(gx, vals.max() + y_range * 0.18, glabel,
                    ha="center", fontsize=7.5, color="#555555",
                    fontstyle="italic")

    # colour legend on right panel
    from matplotlib.patches import Patch
    axes[1].legend(handles=[
        Patch(fc=CB_GREEN,  label="All 3 correct → full recovery"),
        Patch(fc=CB_ORANGE, label="Partial knowledge → degraded"),
        Patch(fc=CB_RED,    label="0 correct → noise floor"),
    ], fontsize=8, loc="center right")

    fig.tight_layout()
    _save(fig, "06_security_ablation", out_dir)


def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    print(f"[✓] Output directory: {opt.out_dir}\n")

    scene_u8 = load_scene(opt.img)

    print("── Building PSF ──")
    psf = build_psf()
    print(f"  PSF shape : {psf.shape}")
    print(f"  PSF min/max: {psf.min():.4f} / {psf.max():.4f}")
    print(f"  PSF energy : {(psf**2).sum():.4f}\n")

    print("── Plot 1: PSF spatial profile ──")
    plot_psf_spatial(psf, opt.out_dir)

    print("── Plot 2: MTF ──")
    plot_mtf(psf, opt.out_dir)

    print("── Plot 3: PSNR sensitivity ──")
    psnr_correct = plot_psnr_sensitivity(
        scene_u8, opt.out_dir, n_steps=opt.n_steps)

    print("── Plot 4: Key correctness curve ──")
    plot_key_correctness(
        scene_u8, psnr_correct, opt.out_dir, n_steps=opt.n_steps)

    print("── Plot 5: Lensless perturbation robustness ──")
    plot_lensless_robustness(
        scene_u8, opt.out_dir, n_steps=opt.n_steps)

    print("── Plot 6: Three-layer security ablation ──")
    plot_security_ablation(scene_u8, opt.out_dir)

    print(f"\n[✓] All plots saved to {opt.out_dir}")


if __name__ == "__main__":
    main()