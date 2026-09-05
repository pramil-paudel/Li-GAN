"""
psf_key_eval.py
===============
PSF-as-Security-Key Analysis
Evaluates how strongly the lensless PSF (parameterised by unitMask, unitSensor,
d, std, numMaskPix) acts as a cryptographic key for image reconstruction.

The core question:
  "If an attacker uses the WRONG PSF parameters to reconstruct the lensless
   measurement, how badly does the recovered image degrade?"
  A strong key means: wrong PSF → random-looking reconstruction (PSNR ≈ 8 dB,
  LPIPS ≈ 0.8–1.0, SSIM ≈ 0).

Output structure:
  out_dir/
    01_psf_sensitivity/   — per-parameter MTF overlap, PSF L2 distance
    02_lpips_quality/     — LPIPS / PSNR / SSIM vs key error magnitude
    03_key_space/         — entropy estimation and key-space plots
    04_wrong_key_recon/   — reconstruction quality grid (correct vs wrong keys)
    05_visual_tiles/      — side-by-side visual comparison images
    psf_key_report.pdf    — compiled PDF report

Usage:
    python psf_key_eval.py \\
        --image_dir /path/to/test/images \\
        --out_dir   ./psf_key_output \\
        --n_sample  50 \\
        --n_wrong_keys 8
"""

import argparse
import math
import os
import itertools
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# ── optional LPIPS ────────────────────────────────────────────────────────────
try:
    import lpips as lpips_lib
    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False
    print("[warn] lpips not installed.  pip install lpips --break-system-packages")
    print("       Running without LPIPS — metrics will show NaN.")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir",    default="/home/p522p287/scratch/DATA/STEN_DATA/DIV2K_STEN/test_secret/class_0/",
                   help="Folder of RGB images used as ground-truth scenes")
    p.add_argument("--out_dir",      default="./psf_key_output")
    p.add_argument("--n_sample",     type=int, default=50,
                   help="Number of test images")
    p.add_argument("--n_wrong_keys", type=int, default=8,
                   help="Number of wrong-key PSF variants per parameter axis")
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--feather",      type=int, default=0,
                   help="Feather pixels for paste_center (0 = hard paste)")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# PSF Parameter Dataclass
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class PSFParams:
    numScenePix:  int   = 128
    numSensorPix: int   = 256
    numMaskPix:   int   = 127
    unitMask:     float = 2.0
    unitSensor:   float = 15.0
    d:            float = 40000.0
    std:          float = 0.02

    def label(self) -> str:
        return (f"uM={self.unitMask:.2f} uS={self.unitSensor:.1f} "
                f"d={self.d:.0f} std={self.std:.4f} mPix={self.numMaskPix}")


CORRECT_PARAMS = PSFParams()   # canonical / correct key


# ══════════════════════════════════════════════════════════════════════════════
# Exact pipeline from lenslessConverterTwo.py — copied verbatim.
# Globals are swapped per-call via the with_params() context manager below.
# DO NOT modify these functions — they must stay identical to the source.
# ══════════════════════════════════════════════════════════════════════════════

# module-level globals (mirrors lenslessConverterTwo.py)
numScenePix  = 128
numSensorPix = 256
numMaskPix   = 127
unitMask     = 2
unitSensor   = 30
d            = 40000
std          = 0.02

z2a      = lambda z: (1 - d / z)
depthList = z2a(np.array([50e4], dtype=np.float64))


def make_locations():
    locSensor = np.linspace(
        -numSensorPix * unitSensor / 2 + unitSensor / 2,
         numSensorPix * unitSensor / 2 - unitSensor / 2,
         numSensorPix, dtype=np.float64)
    locMask = np.linspace(
        -numMaskPix * unitMask / 2 + unitMask / 2,
         numMaskPix * unitMask / 2 - unitMask / 2,
         numMaskPix, dtype=np.float64)
    return locSensor, locMask


def generate_interp_matrix(depth_list, loc_sensor, loc_mask, unit_mask,
                            num_sensor_pix, num_mask_pix):
    num_depth = depth_list.size
    interp = np.zeros((num_sensor_pix, num_mask_pix, num_depth), dtype=np.float64)
    for di in range(num_depth):
        loc_interp = depth_list[di] * loc_sensor
        hi = np.minimum(len(loc_mask) - 1,
                        np.searchsorted(loc_mask, loc_interp, side="right"))
        lo = np.maximum(0, hi - 1)
        rows = np.arange(num_sensor_pix)
        w_lo = 1.0 - (loc_interp - loc_mask[lo]) / unit_mask
        w_hi = 1.0 - (loc_mask[hi] - loc_interp) / unit_mask
        w_lo = np.clip(w_lo, 0.0, 1.0)
        w_hi = np.clip(w_hi, 0.0, 1.0)
        interp[rows, lo, di] = w_lo
        interp[rows, hi, di] = w_hi
        oob = np.logical_or(loc_interp < loc_mask[0], loc_interp > loc_mask[-1])
        interp[oob, :, di] = 0.0
    return interp


# ── Global mask cache ────────────────────────────────────────────────────────
# The physical mask is fixed hardware — it never changes between images.
# We cache it keyed by (numMaskPix,) so:
#   - correct key: mask is built once, reused for all 50 images
#   - wrong-key variant: its own mask is built once on first use, then reused
# Seed = numMaskPix ensures a different mask for every distinct key value.
_mask_cache: dict = {}

def _get_mask_pattern() -> np.ndarray:
    """Return the (numMaskPix, numMaskPix) binary mask for the current globals.
    Cached per numMaskPix value — computed only once per unique key."""
    key = int(numMaskPix)
    if key not in _mask_cache:
        rng = np.random.default_rng(seed=key)
        _mask_cache[key] = rng.integers(0, 2, size=(key, key)).astype(np.float64)
    return _mask_cache[key]


def create_mask_for_lensless() -> np.ndarray:
    """
    Returns psf: (numSensorPix, numSensorPix) float64

    Mask is a true 2D random binary pattern (numMaskPix x numMaskPix),
    seeded deterministically from numMaskPix — same mask for every image
    under the same key, different mask for every distinct wrong-key variant.
    Cached globally so it is computed only once per unique numMaskPix value.
    """
    locSensor, locMask = make_locations()
    _z2a      = lambda z: (1 - d / z)
    _depthList = _z2a(np.array([50e4], dtype=np.float64))

    mask_pattern = _get_mask_pattern()   # cached — same result every call

    interp3 = generate_interp_matrix(
        depth_list=_depthList,
        loc_sensor=locSensor,
        loc_mask=locMask,
        unit_mask=unitMask,
        num_sensor_pix=numSensorPix,
        num_mask_pix=numMaskPix,
    )
    interp = interp3[:, :, 0]
    psf    = interp @ mask_pattern @ interp.T
    return psf.astype(np.float64)


def make_center_cropper(target_hw: int, full_hw: int):
    start = (full_hw - target_hw) // 2
    end   = start + target_hw
    def _crop(x: np.ndarray) -> np.ndarray:
        return x[:, start:end, start:end]
    return _crop


def convert_image_to_lensless_full(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB").resize((numScenePix, numScenePix),
                                          resample=Image.BICUBIC)
    img = np.asarray(img, dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1).astype(np.float64)

    psf      = create_mask_for_lensless()
    full_len = numSensorPix + numScenePix - 1
    crop_sensor = make_center_cropper(numSensorPix, full_len)

    psf_fft = np.fft.fft2(psf, s=(full_len, full_len))
    y = crop_sensor(
        np.fft.ifft2(
            psf_fft * np.fft.fft2(img, s=(full_len, full_len), axes=(1, 2)),
            axes=(1, 2)
        ).real
    )

    eps = 1e-8
    y = (y - y.min()) / max(y.max() - y.min(), eps)
    return (y * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)  # HWC uint8


def reconstruct_an_image(image) -> np.ndarray:
    image = np.array(image).transpose(2, 0, 1).astype(np.float32)

    psf        = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1
    crop_img   = make_center_cropper(numScenePix, fullLength)

    psf_fft    = np.fft.fft2(psf, s=[fullLength, fullLength])
    lambda_snr = float(np.sqrt(std))
    eps        = 1e-8
    denom      = (np.abs(psf_fft) ** 2) + max(lambda_snr, eps)

    xhat_fft = (np.conjugate(psf_fft) *
                np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / denom
    xhat = crop_img(
        np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2])
    )

    if np.any(xhat):
        xhat = (xhat - xhat.min()) / max(xhat.max() - xhat.min(), eps)
    xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)
    return (xhat * 255.0).clip(0, 255).transpose(1, 2, 0).astype(np.uint8)


def convert_into_lensless(input_tensor, center_size=(128, 128)):
    """Exact copy from lenslessConverterTwo.py — returns center crop (B,3,128,128)."""
    image_array = []
    with torch.no_grad():
        for img in input_tensor.detach().cpu():
            if img.min().item() < -0.05:
                img01 = img.clamp(-1.0, 1.0) * 0.5 + 0.5
            else:
                img01 = img.clamp(0.0, 1.0)
            img_np  = (img01.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            pil_img = Image.fromarray(img_np, "RGB")

            lensless_u8  = convert_image_to_lensless_full(pil_img)
            lensless_f32 = lensless_u8.astype(np.float32) / 255.0

            H, W, _ = lensless_f32.shape
            ch, cw  = center_size
            sh, sw  = (H - ch) // 2, (W - cw) // 2
            center  = lensless_f32[sh:sh + ch, sw:sw + cw, :]
            image_array.append(center.transpose(2, 0, 1))

    return torch.from_numpy(np.stack(image_array)).float().to(input_tensor.device)


# ══════════════════════════════════════════════════════════════════════════════
# Context manager: temporarily swap module-level globals to a PSFParams key,
# then restore them. All pipeline functions above read these globals directly,
# so this is the correct and minimal way to evaluate wrong-key variants.
# ══════════════════════════════════════════════════════════════════════════════
import contextlib
import sys

@contextlib.contextmanager
def with_params(p: PSFParams):
    """
    Temporarily overwrite the module-level camera globals to match PSFParams p.
    Restores the originals on exit — safe for sequential calls.
    """
    this = sys.modules[__name__]
    orig = {k: getattr(this, k) for k in
            ("numScenePix", "numSensorPix", "numMaskPix",
             "unitMask", "unitSensor", "d", "std")}
    try:
        this.numScenePix  = p.numScenePix
        this.numSensorPix = p.numSensorPix
        this.numMaskPix   = p.numMaskPix
        this.unitMask     = p.unitMask
        this.unitSensor   = p.unitSensor
        this.d            = p.d
        this.std          = p.std
        yield
    finally:
        for k, v in orig.items():
            setattr(this, k, v)


# ── convenience wrappers used throughout the eval sections ───────────────────

def scene_to_lensless_center(scene_u8: np.ndarray, p: PSFParams) -> np.ndarray:
    """
    scene_u8 : (128,128,3) uint8
    returns  : (128,128,3) uint8  — center 128×128 crop of full 256×256 lensless
    Uses the exact convert_image_to_lensless_full pipeline with globals set to p.
    """
    with with_params(p):
        lensless_full = convert_image_to_lensless_full(
            Image.fromarray(scene_u8, "RGB"))   # (256,256,3) uint8
    # center crop 128×128
    H, W = lensless_full.shape[:2]
    sh, sw = (H - 128) // 2, (W - 128) // 2
    return lensless_full[sh:sh + 128, sw:sw + 128, :]


def lensless_center_to_scene(lensless_center_u8: np.ndarray, p: PSFParams) -> np.ndarray:
    """
    lensless_center_u8 : (128,128,3) uint8  — the 128×128 center crop
    returns            : (128,128,3) uint8  — reconstructed scene
    Uses the exact reconstruct_an_image pipeline with globals set to p.
    Note: reconstruct_an_image expects the FULL sensor image (256×256).
    We embed the 128×128 crop back into a zero-padded 256×256 canvas first.
    """
    # embed center crop into a 256×256 canvas (zero background)
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    sh, sw = (256 - 128) // 2, (256 - 128) // 2
    canvas[sh:sh + 128, sw:sw + 128, :] = lensless_center_u8

    with with_params(p):
        return reconstruct_an_image(canvas)   # (128,128,3) uint8


def compute_psf(p: PSFParams) -> np.ndarray:
    """Returns (numSensorPix, numSensorPix) float64 PSF for params p."""
    with with_params(p):
        return create_mask_for_lensless()


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════
def psnr(ref: np.ndarray, pred: np.ndarray) -> float:
    from skimage.metrics import peak_signal_noise_ratio as _p
    return float(_p(ref, pred, data_range=255))


def ssim(ref: np.ndarray, pred: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as _s
    return float(_s(ref, pred, channel_axis=2, data_range=255))


_lpips_fn = None

def get_lpips(device):
    global _lpips_fn
    if _LPIPS_AVAILABLE and _lpips_fn is None:
        _lpips_fn = lpips_lib.LPIPS(net="vgg").to(device)
        _lpips_fn.eval()
    return _lpips_fn


def lpips_score(ref_u8: np.ndarray, pred_u8: np.ndarray, device: str) -> float:
    fn = get_lpips(device)
    if fn is None:
        return float("nan")
    to_t = lambda x: (torch.from_numpy(x.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0)
                      .unsqueeze(0).to(device))
    with torch.no_grad():
        return float(fn(to_t(ref_u8), to_t(pred_u8)).squeeze().cpu())


def all_metrics(ref_u8, pred_u8, device) -> Dict[str, float]:
    return {
        "psnr":  psnr(ref_u8, pred_u8),
        "ssim":  ssim(ref_u8, pred_u8),
        "lpips": lpips_score(ref_u8, pred_u8, device),
    }


# ══════════════════════════════════════════════════════════════════════════════
# PSF Analysis helpers
# ══════════════════════════════════════════════════════════════════════════════
def psf_l2_distance(psf_a: np.ndarray, psf_b: np.ndarray) -> float:
    a = psf_a / (psf_a.max() + 1e-12)
    b = psf_b / (psf_b.max() + 1e-12)
    return float(np.sqrt(((a - b) ** 2).mean()))


def psf_mtf_overlap(psf_a: np.ndarray, psf_b: np.ndarray, n_bins: int = 32) -> float:
    """
    Cosine similarity between the radial MTF profiles of two PSFs.
    Returns 1.0 for identical PSFs, lower for different ones.
    Measures: if two PSFs have the same frequency response shape, the key
    difference is small.
    """
    def radial_profile(psf):
        H, W   = psf.shape
        cy, cx = H // 2, W // 2
        Y, X   = np.ogrid[:H, :W]
        R      = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
        r_max  = min(cy, cx)
        F      = np.abs(np.fft.fftshift(np.fft.fft2(psf))) ** 2
        bins   = np.linspace(0, r_max, n_bins + 1, dtype=int)
        prof   = np.zeros(n_bins)
        for i in range(n_bins):
            mask = (R >= bins[i]) & (R < bins[i + 1])
            prof[i] = F[mask].mean() if mask.any() else 0.0
        return prof

    pa = radial_profile(psf_a)
    pb = radial_profile(psf_b)
    denom = np.linalg.norm(pa) * np.linalg.norm(pb)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(pa, pb) / denom)


def generate_wrong_key_variants(
        correct: PSFParams,
        param_name: str,
        perturbations: List[float]       # relative perturbations, e.g. [0.01, 0.05, 0.10, 0.20]
) -> List[Tuple[float, PSFParams]]:
    """
    Returns list of (perturbation_fraction, PSFParams) for the given parameter axis.
    Integer params (numMaskPix) are rounded to the nearest valid value (2^m - 1).
    """
    base_val = getattr(correct, param_name)
    variants = []
    for frac in perturbations:
        for sign in (+1, -1):
            delta = sign * frac * abs(base_val)
            new_val = base_val + delta

            # special handling for integer params
            if param_name == "numMaskPix":
                # must be 2^m - 1
                new_val_int = max(3, int(round(new_val)))
                m = max(2, round(math.log2(new_val_int + 1)))
                new_val = int(2 ** m - 1)
                if new_val == base_val:
                    continue    # no change — skip duplicate
            elif param_name in ("numScenePix", "numSensorPix"):
                new_val = max(16, int(round(new_val / 2) * 2))   # keep even

            p = deepcopy(correct)
            setattr(p, param_name, type(base_val)(new_val))
            variants.append((sign * frac, p))
    return variants


# ══════════════════════════════════════════════════════════════════════════════
# Data loading
# ══════════════════════════════════════════════════════════════════════════════
_tfm = transforms.Compose([
    transforms.Resize((CORRECT_PARAMS.numScenePix, CORRECT_PARAMS.numScenePix)),
    transforms.ToTensor(),
])

def load_images(image_dir: str, n: int) -> List[np.ndarray]:
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    paths = sorted([os.path.join(image_dir, f)
                    for f in os.listdir(image_dir)
                    if f.lower().endswith(exts)])[:n]
    if not paths:
        print(f"[warn] No images found in {image_dir} — using synthetic noise images.")
        return [
            (np.random.rand(CORRECT_PARAMS.numScenePix,
                            CORRECT_PARAMS.numScenePix, 3) * 255).astype(np.uint8)
            for _ in range(n)
        ]
    imgs = []
    for p in paths:
        arr = np.array(Image.open(p).convert("RGB").resize(
            (CORRECT_PARAMS.numScenePix, CORRECT_PARAMS.numScenePix),
            Image.BICUBIC))
        imgs.append(arr.astype(np.uint8))
    print(f"[OK] Loaded {len(imgs)} images from {image_dir}")
    return imgs


# ══════════════════════════════════════════════════════════════════════════════
# Plot helpers
# ══════════════════════════════════════════════════════════════════════════════
CB = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "sky":    "#56B4E9",
    "black":  "#000000",
    "gray":   "#888888",
}

plt.rcParams.update({
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif", "serif"],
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

_W = 7.0
_H = 3.2


def _save(fig, stem, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
        print(f"  [OK] {stem}.{ext}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PSF Parameter Sensitivity
# ══════════════════════════════════════════════════════════════════════════════
def section1_psf_sensitivity(out_dir: str):
    """
    For each PSF parameter, vary it by ±{1,2,5,10,20,40}% and measure:
      - L2 distance in PSF space (normalised)
      - MTF cosine overlap (1 = same frequency response, 0 = orthogonal)
      - Radial PSF profile plot
    """
    print("\n=== Section 1: PSF Parameter Sensitivity ===")
    subdir = os.path.join(out_dir, "01_psf_sensitivity")
    os.makedirs(subdir, exist_ok=True)

    params_to_sweep = {
        "unitMask":   ("Mask pixel pitch (unitMask)",   [0.01, 0.02, 0.05, 0.10, 0.20, 0.40]),
        "unitSensor": ("Sensor pixel pitch (unitSensor)",[0.01, 0.02, 0.05, 0.10, 0.20, 0.40]),
        "d":          ("Propagation distance (d)",       [0.01, 0.02, 0.05, 0.10, 0.20, 0.40]),
        "std":        ("Regularisation std",             [0.01, 0.05, 0.10, 0.20, 0.50, 1.00]),
        "numMaskPix": ("Mask size (numMaskPix)",         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),  # integer — handled below
    }

    correct_psf = compute_psf(CORRECT_PARAMS)
    correct_psf_norm = correct_psf / (correct_psf.max() + 1e-12)

    # ── Plot 1A: PSF heatmap of correct key ───────────────────────────────
    fig, ax = plt.subplots(figsize=(_H * 1.1, _H))

    ax.imshow(np.log1p(correct_psf_norm), cmap="inferno", origin="upper")
    ax.set_title(
        f"Correct PSF (log scale)\n"
        f"unitMask={CORRECT_PARAMS.unitMask}  unitSensor={CORRECT_PARAMS.unitSensor}  "
        f"d={CORRECT_PARAMS.d:.0f}  std={CORRECT_PARAMS.std}  numMaskPix={CORRECT_PARAMS.numMaskPix}",
        fontsize=8, pad=6)
    ax.set_xlabel("Sensor x (pixels)")
    ax.set_ylabel("Sensor y (pixels)")
    fig.tight_layout()
    _save(fig, "1A_correct_psf", subdir)

    # ── Plot 1B: L2 distance vs perturbation magnitude per parameter ────────
    summary = {}   # param_name -> (fracs, l2s, mtfs)

    # special numMaskPix sweep (integer steps)
    mask_pix_variants = [
        (v, PSFParams(numMaskPix=v))
        for v in [63, 127, 255, 511]
        if v != CORRECT_PARAMS.numMaskPix
    ]
    # for display in the joint plot
    mask_pix_fracs = [(v - CORRECT_PARAMS.numMaskPix) / CORRECT_PARAMS.numMaskPix
                      for v, _ in mask_pix_variants]

    fig, axes = plt.subplots(2, 3, figsize=(_W * 1.2, _H * 2),
                              gridspec_kw={"wspace": 0.38, "hspace": 0.52})

    continuous_params = ["unitMask", "unitSensor", "d", "std"]
    all_params = continuous_params + ["numMaskPix"]
    ax_flat = axes.flatten()

    for pi, param_name in enumerate(all_params):
        label, fracs = params_to_sweep[param_name][:2]

        if param_name == "numMaskPix":
            variants = mask_pix_variants
            fracs_plot = mask_pix_fracs
        else:
            fracs_plot_raw = params_to_sweep[param_name][1]
            variants = generate_wrong_key_variants(CORRECT_PARAMS, param_name,
                                                   fracs_plot_raw)
            fracs_plot = [abs(f) for f, _ in variants]

        l2s  = []
        mtfs = []
        for _, p_wrong in variants:
            psf_w = compute_psf(p_wrong)
            l2s.append(psf_l2_distance(correct_psf, psf_w))
            mtfs.append(psf_mtf_overlap(correct_psf, psf_w))

        fracs_pct = [f * 100 for f in fracs_plot]
        summary[param_name] = (fracs_pct, l2s, mtfs)

        ax = ax_flat[pi]
        ax2 = ax.twinx()
        ax.plot(fracs_pct, l2s,  color=CB["blue"],   marker="o", label="PSF L2 distance")
        ax2.plot(fracs_pct, mtfs, color=CB["orange"], marker="s", ls="--", label="MTF overlap")
        ax.set_xlabel("Perturbation magnitude (%)")
        ax.set_ylabel("PSF L2 distance", color=CB["blue"])
        ax2.set_ylabel("MTF cosine overlap", color=CB["orange"])
        ax2.set_ylim(0, 1.05)
        ax.set_title(params_to_sweep[param_name][0], fontsize=9, pad=4)
        ax.tick_params(axis="y", colors=CB["blue"])
        ax2.tick_params(axis="y", colors=CB["orange"])

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2_leg = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2_leg, fontsize=7, loc="upper left")

    ax_flat[-1].axis("off")   # 6th panel unused

    fig.suptitle("PSF sensitivity to parameter perturbation\n"
                 "Blue = L2 distance in PSF space  |  Orange = MTF cosine overlap (1=identical)",
                 fontsize=8, y=1.02)
    fig.tight_layout()
    _save(fig, "1B_psf_sensitivity_sweep", subdir)

    # ── Print sensitivity summary ──────────────────────────────────────────
    print(f"\n  Summary at 10% perturbation:")
    for pname in continuous_params:
        fracs_pct, l2s, mtfs = summary[pname]
        # find nearest to 10%
        idx = int(np.argmin(np.abs(np.array(fracs_pct) - 10.0)))
        print(f"    {pname:14s}: L2={l2s[idx]:.4f}  MTF_overlap={mtfs[idx]:.4f}  "
              f"  (at {fracs_pct[idx]:.1f}%)")

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — LPIPS / PSNR / SSIM vs Key Error
# ══════════════════════════════════════════════════════════════════════════════
def section2_lpips_quality(images: List[np.ndarray], device: str, out_dir: str,
                            perturbations: List[float] = None):
    """
    For each image:
      1. Compute lensless measurement with CORRECT key
      2. Reconstruct with CORRECT key  → metrics vs original (baseline)
      3. Reconstruct with WRONG key(s) → metrics vs original

    WRONG keys: sweep unitMask and d (the two most sensitive params from Section 1)
    """
    print("\n=== Section 2: LPIPS / Perceptual Quality vs Key Error ===")
    subdir = os.path.join(out_dir, "02_lpips_quality")
    os.makedirs(subdir, exist_ok=True)

    if perturbations is None:
        perturbations = [0.01, 0.02, 0.05, 0.10, 0.20, 0.40]

    params_to_eval = ["unitMask", "unitSensor", "d", "std"]
    results = {pn: {"fracs": [], "psnr": [], "ssim": [], "lpips": []}
               for pn in params_to_eval}
    baseline = {"psnr": [], "ssim": [], "lpips": []}

    n = len(images)
    print(f"  Processing {n} images...")

    # compute baseline once per image
    for i, scene in enumerate(images):
        lens = scene_to_lensless_center(scene, CORRECT_PARAMS)
        recon_correct = lensless_center_to_scene(lens, CORRECT_PARAMS)
        m = all_metrics(scene, recon_correct, device)
        for k in baseline:
            baseline[k].append(m[k])
        if (i + 1) % 10 == 0:
            print(f"    baseline {i+1}/{n}", end="\r")

    mean_base = {k: float(np.nanmean(v)) for k, v in baseline.items()}
    print(f"\n  Baseline (correct key): PSNR={mean_base['psnr']:.2f}  "
          f"SSIM={mean_base['ssim']:.4f}  LPIPS={mean_base['lpips']:.4f}")

    for param_name in params_to_eval:
        variants = generate_wrong_key_variants(CORRECT_PARAMS, param_name, perturbations)
        seen_fracs = set()

        for frac, p_wrong in variants:
            abs_frac = abs(frac)
            if abs_frac in seen_fracs:
                continue
            seen_fracs.add(abs_frac)

            psnrs, ssims, lpipss = [], [], []
            for scene in images:
                lens  = scene_to_lensless_center(scene, CORRECT_PARAMS)   # correct encoding
                recon = lensless_center_to_scene(lens, p_wrong)            # WRONG decoding key
                m     = all_metrics(scene, recon, device)
                psnrs.append(m["psnr"])
                ssims.append(m["ssim"])
                lpipss.append(m["lpips"])

            results[param_name]["fracs"].append(abs_frac * 100)
            results[param_name]["psnr"].append(float(np.nanmean(psnrs)))
            results[param_name]["ssim"].append(float(np.nanmean(ssims)))
            results[param_name]["lpips"].append(float(np.nanmean(lpipss)))
            print(f"  {param_name} +{abs_frac*100:.0f}%: "
                  f"PSNR={results[param_name]['psnr'][-1]:.2f}  "
                  f"SSIM={results[param_name]['ssim'][-1]:.4f}  "
                  f"LPIPS={results[param_name]['lpips'][-1]:.4f}")

    # ── Plot 2A: PSNR vs perturbation per parameter ─────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(_W * 1.3, _H),
                              gridspec_kw={"wspace": 0.40})
    colours = [CB["blue"], CB["orange"], CB["green"], CB["purple"]]

    for ax, metric_key, ylabel, title in zip(
            axes,
            ["psnr",  "ssim",  "lpips"],
            ["PSNR (dB)", "SSIM", "LPIPS (VGG)"],
            ["PSNR vs key error", "SSIM vs key error", "LPIPS vs key error"]):

        base_val = mean_base[metric_key]
        ax.axhline(base_val, color=CB["black"], lw=0.8, ls=":",
                   label=f"Correct key ({base_val:.3f})")

        for ci, pname in enumerate(params_to_eval):
            r = results[pname]
            if r["fracs"]:
                ax.plot(r["fracs"], r[metric_key],
                        color=colours[ci], marker="o", label=pname)

        ax.set_xlabel("Perturbation magnitude (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9, pad=6)
        if metric_key == "lpips":
            ax.set_ylim(0, 1.0)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Reconstruction quality vs key error\n"
                 "(correct key = dotted line; each curve = single parameter perturbed)",
                 fontsize=8, y=1.02)
    fig.tight_layout()
    _save(fig, "2A_metrics_vs_key_error", subdir)

    # ── Plot 2B: Summary table ───────────────────────────────────────────────
    # What 10% error on the most sensitive param does to each metric
    fig, ax = plt.subplots(figsize=(_W * 0.7, _H + 0.6))
    ax.axis("off")

    col_headers = ["Param", "Error", "ΔPSNR (dB)", "ΔSSIM", "ΔLPIPS"]
    table_rows  = []
    target_frac = 10.0   # 10% perturbation

    for pname in params_to_eval:
        r = results[pname]
        if not r["fracs"]:
            continue
        fracs_arr = np.array(r["fracs"])
        idx = int(np.argmin(np.abs(fracs_arr - target_frac)))
        dpsnr  = r["psnr"][idx]  - mean_base["psnr"]
        dssim  = r["ssim"][idx]  - mean_base["ssim"]
        dlpips = r["lpips"][idx] - mean_base["lpips"]
        table_rows.append([pname,
                           f"{fracs_arr[idx]:.1f}%",
                           f"{dpsnr:+.2f}",
                           f"{dssim:+.4f}",
                           f"{dlpips:+.4f}"])

    tbl = ax.table(cellText=table_rows, colLabels=col_headers,
                   cellLoc="center", loc="center",
                   bbox=[0.0, 0.0, 1.0, 1.0])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_linewidth(0.5)
        if r_idx == 0:
            cell.set_facecolor("#E6F1FB")
            cell.set_text_props(weight="bold", color="#0C447C")
        elif r_idx % 2 == 0:
            cell.set_facecolor("#F8F8F8")

    ax.set_title(f"Metric degradation at ~{target_frac:.0f}% key error\n"
                 f"(baseline PSNR={mean_base['psnr']:.2f} dB  "
                 f"SSIM={mean_base['ssim']:.4f}  LPIPS={mean_base['lpips']:.4f})",
                 fontsize=9, pad=8)
    fig.tight_layout()
    _save(fig, "2B_degradation_table", subdir)

    print(f"\n  Section 2 summary:")
    print(f"    Baseline PSNR  : {mean_base['psnr']:.2f} dB")
    print(f"    Baseline SSIM  : {mean_base['ssim']:.4f}")
    print(f"    Baseline LPIPS : {mean_base['lpips']:.4f}")

    return results, mean_base


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Key Space & Entropy Estimation
# ══════════════════════════════════════════════════════════════════════════════
def section3_key_space(results_sec2: dict, mean_base: dict, out_dir: str):
    """
    Estimates:
      - Minimum PSF L2 perturbation that causes PSNR to drop below 'secure_threshold_db'
      - Effective key bits: log2(param_range / tolerance)
      - Total key bits: sum over all parameters

    secure_threshold_db: reconstruction quality below which an attacker gains
    no useful visual information (default: 20 dB)
    """
    print("\n=== Section 3: Key Space & Entropy Estimation ===")
    subdir = os.path.join(out_dir, "03_key_space")
    os.makedirs(subdir, exist_ok=True)

    SECURE_PSNR_DB   = 20.0   # below this = no useful reconstruction
    SECURE_SSIM      = 0.30
    SECURE_LPIPS     = 0.60

    # Physical ranges and precisions for each parameter
    # (range_min, range_max, precision) — physical units
    param_specs = {
        "unitMask":   (0.5,   10.0,  0.001),    # microns
        "unitSensor": (5.0,  100.0,  0.01),     # microns
        "d":          (5000, 200000, 1.0),       # microns
        "std":        (0.001, 1.0,   0.0001),   # dimensionless
    }

    table_rows = []

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})

    ax_bits = axes[0]
    param_labels = []
    key_bits_list = []
    sensitivity_list = []

    for pname, (p_min, p_max, p_prec) in param_specs.items():
        base_val = getattr(CORRECT_PARAMS, pname)
        r = results_sec2.get(pname)
        if r is None or not r["fracs"]:
            continue

        fracs  = np.array(r["fracs"]) / 100.0   # back to fraction
        psnrs  = np.array(r["psnr"])

        # find minimum perturbation fraction that breaks below secure threshold
        below = np.where(psnrs < SECURE_PSNR_DB)[0]
        if len(below):
            tol_frac = fracs[below[0]]
        else:
            tol_frac = fracs[-1]    # never goes below threshold

        tol_abs = tol_frac * abs(base_val)

        # effective key range for this param
        param_range = p_max - p_min
        key_bits    = math.log2(max(param_range / max(tol_abs, p_prec), 1.0))

        # sensitivity: ΔPSNR per 1% perturbation (linear fit on first 3 points)
        if len(fracs) >= 2:
            slope = float(np.polyfit(fracs[:4] * 100, psnrs[:4] - mean_base["psnr"], 1)[0])
        else:
            slope = 0.0

        table_rows.append([pname,
                           f"{base_val}",
                           f"{tol_frac*100:.2f}%",
                           f"{tol_abs:.4f}",
                           f"{key_bits:.1f}",
                           f"{slope:.2f} dB/%"])
        param_labels.append(pname)
        key_bits_list.append(key_bits)
        sensitivity_list.append(abs(slope))

    total_bits = sum(key_bits_list)
    print(f"  Estimated total key bits : {total_bits:.1f}")
    print(f"  Estimated key space      : 2^{total_bits:.1f} ≈ {2**total_bits:.2e}")

    # bars: key bits per parameter
    x = np.arange(len(param_labels))
    ax_bits.bar(x, key_bits_list, color=CB["blue"], alpha=0.85, linewidth=0)
    ax_bits.set_xticks(x)
    ax_bits.set_xticklabels(param_labels, rotation=20, ha="right", fontsize=8)
    ax_bits.set_ylabel("Effective key bits")
    ax_bits.set_title(f"Key bits per parameter\n(total ≈ {total_bits:.1f} bits)", fontsize=9, pad=6)
    for xi, b in zip(x, key_bits_list):
        ax_bits.text(xi, b + 0.3, f"{b:.1f}", ha="center", fontsize=8, color=CB["blue"])

    # bars: sensitivity (ΔPSNR per 1% perturbation)
    ax = axes[1]
    ax.bar(x, sensitivity_list, color=CB["orange"], alpha=0.85, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels(param_labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("|ΔPSNR| per 1% perturbation (dB/%)")
    ax.set_title("Parameter sensitivity\n(higher = stronger security contribution)", fontsize=9, pad=6)
    for xi, s in zip(x, sensitivity_list):
        ax.text(xi, s + 0.02, f"{s:.2f}", ha="center", fontsize=8, color=CB["orange"])

    fig.suptitle(f"PSF key space analysis  (secure threshold = PSNR < {SECURE_PSNR_DB} dB)",
                 fontsize=8, y=1.02)
    fig.tight_layout()
    _save(fig, "3A_key_space", subdir)

    # ── Table figure ──────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(_W, _H + 0.8))
    ax2.axis("off")
    col_headers = ["Param", "Correct value", "Min tol (%)", "Abs tol", "Key bits", "Sensitivity"]
    tbl = ax2.table(cellText=table_rows, colLabels=col_headers,
                    cellLoc="center", loc="center",
                    bbox=[0.0, 0.05, 1.0, 0.90])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_linewidth(0.5)
        if r_idx == 0:
            cell.set_facecolor("#E6F1FB")
            cell.set_text_props(weight="bold", color="#0C447C")
        elif r_idx % 2 == 0:
            cell.set_facecolor("#F8F8F8")

    ax2.text(0.5, 0.0,
             f"Total estimated key space: {total_bits:.1f} bits  ≈  2^{total_bits:.1f} ≈ {2**total_bits:.2e}",
             transform=ax2.transAxes, ha="center", fontsize=9,
             fontweight="bold", color=CB["blue"])
    ax2.set_title("PSF Key Space Summary", fontsize=10, pad=8)
    fig2.tight_layout()
    _save(fig2, "3B_key_space_table", subdir)

    print(f"\n  Section 3 key bits per parameter:")
    for row in table_rows:
        print(f"    {row[0]:14s}: {row[4]} bits  (tol={row[2]}, sensitivity={row[5]})")

    return total_bits, table_rows


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Wrong-Key Reconstruction Grid
# ══════════════════════════════════════════════════════════════════════════════
def section4_wrong_key_recon(images: List[np.ndarray], device: str, out_dir: str,
                              n_wrong: int = 8):
    """
    For each of the 4 main parameters, at ±{5%, 10%, 20%} perturbation:
    - Reconstruct 5 test images using the WRONG key
    - Show PSNR / SSIM / LPIPS grid comparing correct vs wrong key
    """
    print("\n=== Section 4: Wrong-Key Reconstruction Grid ===")
    subdir = os.path.join(out_dir, "04_wrong_key_recon")
    os.makedirs(subdir, exist_ok=True)

    key_variants = []   # (label, param_name, frac, PSFParams)
    for pname in ["unitMask", "unitSensor", "d", "std"]:
        for frac in [0.05, 0.10, 0.20]:
            for sign in (+1, -1):
                variants = generate_wrong_key_variants(CORRECT_PARAMS, pname, [frac])
                for signed_frac, p_w in variants:
                    if abs(abs(signed_frac) - frac) < 1e-6:
                        label = f"{pname}\n{'+' if signed_frac>0 else '-'}{frac*100:.0f}%"
                        key_variants.append((label, pname, signed_frac, p_w))
                        break

    # limit for manageability
    key_variants = key_variants[:n_wrong * 2]

    # compute per-variant metrics over all images
    print(f"  Evaluating {len(key_variants)} wrong-key variants × {len(images)} images...")
    grid_data = []   # (label, psnr_mean, ssim_mean, lpips_mean)

    # baseline first
    base_psnrs, base_ssims, base_lpipss = [], [], []
    for scene in images:
        lens  = scene_to_lensless_center(scene, CORRECT_PARAMS)
        recon = lensless_center_to_scene(lens, CORRECT_PARAMS)
        m     = all_metrics(scene, recon, device)
        base_psnrs.append(m["psnr"])
        base_ssims.append(m["ssim"])
        base_lpipss.append(m["lpips"])
    grid_data.append(("Correct\nkey",
                       float(np.nanmean(base_psnrs)),
                       float(np.nanmean(base_ssims)),
                       float(np.nanmean(base_lpipss))))

    for label, pname, frac, p_wrong in key_variants:
        psnrs_, ssims_, lpipss_ = [], [], []
        for scene in images:
            lens  = scene_to_lensless_center(scene, CORRECT_PARAMS)
            recon = lensless_center_to_scene(lens, p_wrong)
            m     = all_metrics(scene, recon, device)
            psnrs_.append(m["psnr"])
            ssims_.append(m["ssim"])
            lpipss_.append(m["lpips"])
        grid_data.append((label,
                           float(np.nanmean(psnrs_)),
                           float(np.nanmean(ssims_)),
                           float(np.nanmean(lpipss_))))
        print(f"    {label.replace(chr(10),' ')}: "
              f"PSNR={grid_data[-1][1]:.2f}  SSIM={grid_data[-1][2]:.4f}  LPIPS={grid_data[-1][3]:.4f}")

    labels     = [d[0] for d in grid_data]
    psnr_vals  = np.array([d[1] for d in grid_data])
    ssim_vals  = np.array([d[2] for d in grid_data])
    lpips_vals = np.array([d[3] for d in grid_data])

    x = np.arange(len(labels))
    bw = 0.28

    fig, axes = plt.subplots(3, 1, figsize=(_W * 1.4, _H * 2.8),
                              gridspec_kw={"hspace": 0.55})

    for ax, vals, ylabel, title, col, is_lpips in zip(
            axes,
            [psnr_vals, ssim_vals, lpips_vals],
            ["PSNR (dB)", "SSIM", "LPIPS (VGG)"],
            ["PSNR — correct key vs wrong-key variants",
             "SSIM — correct key vs wrong-key variants",
             "LPIPS — correct key vs wrong-key variants (lower = more perceptually similar)"],
            [CB["blue"], CB["green"], CB["red"]],
            [False, False, True]):

        bar_colors = [CB["black"]] + [col] * (len(labels) - 1)
        bars = ax.bar(x, vals, color=bar_colors, alpha=0.85, linewidth=0)
        # annotate bars
        for xi, v in zip(x, vals):
            ax.text(xi, v + (0.01 if is_lpips else 0.3),
                    f"{v:.2f}", ha="center", fontsize=7)

        # reference line (correct key)
        ax.axhline(vals[0], color=CB["black"], lw=0.8, ls="--", alpha=0.5,
                   label=f"Correct key = {vals[0]:.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9, pad=6)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    _save(fig, "4A_wrong_key_grid", subdir)

    print(f"\n  Section 4 summary:")
    print(f"    Correct key:    PSNR={psnr_vals[0]:.2f}  SSIM={ssim_vals[0]:.4f}  LPIPS={lpips_vals[0]:.4f}")
    print(f"    Worst wrong key: PSNR={psnr_vals[1:].min():.2f}  SSIM={ssim_vals[1:].min():.4f}  LPIPS={lpips_vals[1:].max():.4f}")
    print(f"    PSNR drop range: [{psnr_vals[1:].min()-psnr_vals[0]:.2f}, {psnr_vals[1:].max()-psnr_vals[0]:.2f}] dB")

    return grid_data


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Visual Comparison Tiles
# ══════════════════════════════════════════════════════════════════════════════
def section5_visual_tiles(images: List[np.ndarray], out_dir: str,
                           n_show: int = 5):
    """
    For n_show representative images, display a row:
      [original | correct-key recon | +5% d | +10% d | +20% d | +10% unitMask | +10% std]
    """
    print("\n=== Section 5: Visual Comparison Tiles ===")
    subdir = os.path.join(out_dir, "05_visual_tiles")
    os.makedirs(subdir, exist_ok=True)

    wrong_keys = [
        ("d +5%",        PSFParams(d=CORRECT_PARAMS.d * 1.05)),
        ("d +10%",       PSFParams(d=CORRECT_PARAMS.d * 1.10)),
        ("d +20%",       PSFParams(d=CORRECT_PARAMS.d * 1.20)),
        ("uMask +10%",   PSFParams(unitMask=CORRECT_PARAMS.unitMask * 1.10)),
        ("std ×10",      PSFParams(std=CORRECT_PARAMS.std * 10.0)),
    ]

    col_titles = ["Original", "Correct key"] + [lbl for lbl, _ in wrong_keys]
    n_cols = len(col_titles)
    n_rows = min(n_show, len(images))

    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(2.0 * n_cols, 2.2 * n_rows),
                              gridspec_kw={"wspace": 0.04, "hspace": 0.35})
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for ri in range(n_rows):
        scene = images[ri]
        lens  = scene_to_lensless_center(scene, CORRECT_PARAMS)
        recon_correct = lensless_center_to_scene(lens, CORRECT_PARAMS)

        row_imgs = [scene, recon_correct]
        row_psnrs = [None]

        # PSNR for correct key
        row_psnrs.append(psnr(scene, recon_correct))

        for _, p_wrong in wrong_keys:
            r = lensless_center_to_scene(lens, p_wrong)
            row_imgs.append(r)
            row_psnrs.append(psnr(scene, r))

        for ci, (img, title) in enumerate(zip(row_imgs, col_titles)):
            ax = axes[ri, ci]
            ax.imshow(img)
            ax.axis("off")
            if ri == 0:
                ax.set_title(title, fontsize=7.5, pad=3)
            if row_psnrs[ci] is not None:
                color = CB["blue"] if ci == 1 else CB["red"]
                ax.set_xlabel(f"PSNR={row_psnrs[ci]:.1f}", fontsize=7,
                              color=color)
                ax.xaxis.set_label_position("bottom")

    fig.suptitle("Visual comparison: correct key vs wrong-key reconstructions",
                 fontsize=9, y=1.01)
    fig.tight_layout()
    _save(fig, "5A_visual_tiles", subdir)

    # also save individual comparison for first image at full res
    scene  = images[0]
    lens   = scene_to_lensless_center(scene, CORRECT_PARAMS)
    recon_c = lensless_center_to_scene(lens, CORRECT_PARAMS)

    fig2, axes2 = plt.subplots(2, 4, figsize=(11, 5.5),
                                gridspec_kw={"wspace": 0.04, "hspace": 0.25})
    pairs = [
        ("Original scene",   scene,         None),
        ("Correct key",      recon_c,        psnr(scene, recon_c)),
        ("d +5%",            lensless_center_to_scene(lens, wrong_keys[0][1]), None),
        ("d +10%",           lensless_center_to_scene(lens, wrong_keys[1][1]), None),
        ("d +20%",           lensless_center_to_scene(lens, wrong_keys[2][1]), None),
        ("unitMask +10%",    lensless_center_to_scene(lens, wrong_keys[3][1]), None),
        ("std ×10",          lensless_center_to_scene(lens, wrong_keys[4][1]), None),
        ("Lensless (raw)",   lens,           None),
    ]
    for i, (ax, (title, img, p_val)) in enumerate(zip(axes2.flatten(), pairs)):
        ax.imshow(img)
        ax.axis("off")
        if p_val is not None:
            ttl = f"{title}\nPSNR={p_val:.1f} dB"
        elif i > 1:
            p_v = psnr(scene, img) if img.shape == scene.shape else None
            ttl = f"{title}\nPSNR={p_v:.1f} dB" if p_v else title
        else:
            ttl = title
        ax.set_title(ttl, fontsize=8, pad=3)

    fig2.suptitle("First test image — full resolution visual comparison", fontsize=9)
    fig2.tight_layout()
    _save(fig2, "5B_detailed_comparison_img0", subdir)

    print("  Section 5 complete.")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PDF Report
# ══════════════════════════════════════════════════════════════════════════════
def compile_report_pdf(out_dir: str, total_bits: float):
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

    section_order = [
        ("01_psf_sensitivity",  "Section 1 — PSF Parameter Sensitivity"),
        ("02_lpips_quality",    "Section 2 — LPIPS / Perceptual Quality vs Key Error"),
        ("03_key_space",        "Section 3 — Key Space & Entropy"),
        ("04_wrong_key_recon",  "Section 4 — Wrong-Key Reconstruction Grid"),
        ("05_visual_tiles",     "Section 5 — Visual Comparison Tiles"),
    ]

    pdf_path = os.path.join(out_dir, "psf_key_report.pdf")
    doc  = SimpleDocTemplate(pdf_path, pagesize=landscape(A4),
                              leftMargin=1.5*cm, rightMargin=1.5*cm,
                              topMargin=1.5*cm, bottomMargin=1.5*cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("SectionTitle",
                                  parent=styles["Heading1"],
                                  fontSize=13, spaceAfter=8,
                                  textColor=colors.HexColor("#0072B2"))
    story = []

    story.append(Spacer(1, 2*cm))
    story.append(Paragraph("PSF as Security Key — Evaluation Report",
                            ParagraphStyle("Cover", parent=styles["Title"],
                                           fontSize=22, spaceAfter=12,
                                           textColor=colors.HexColor("#0072B2"))))
    story.append(Paragraph(
        f"Lensless camera PSF parameters as a cryptographic key for image reconstruction. "
        f"Estimated key space: <b>{total_bits:.1f} bits</b> ≈ 2<sup>{total_bits:.1f}</sup>.",
        styles["Normal"]))
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph(
        f"Correct parameters: unitMask={CORRECT_PARAMS.unitMask}  "
        f"unitSensor={CORRECT_PARAMS.unitSensor}  d={CORRECT_PARAMS.d:.0f}  "
        f"std={CORRECT_PARAMS.std}  numMaskPix={CORRECT_PARAMS.numMaskPix}",
        ParagraphStyle("Params", parent=styles["Normal"],
                       fontName="Courier", fontSize=9, spaceAfter=4)))
    for _, label in section_order:
        story.append(Paragraph(f"• {label}", styles["Normal"]))
    story.append(PageBreak())

    page_w = landscape(A4)[0] - 3*cm

    for subdir_name, section_label in section_order:
        subdir_path = os.path.join(out_dir, subdir_name)
        if not os.path.isdir(subdir_path):
            continue
        pngs = sorted([f for f in os.listdir(subdir_path) if f.endswith(".png")])
        if not pngs:
            continue
        story.append(Paragraph(section_label, title_style))
        for png in pngs:
            png_path = os.path.join(subdir_path, png)
            try:
                with Image.open(png_path) as im:
                    iw, ih = im.size
                scale = page_w / iw
                img_h = ih * scale
                max_h = landscape(A4)[1] - 5*cm
                if img_h > max_h:
                    scale = max_h / ih
                    img_h = max_h
                story.append(RLImage(png_path, width=iw * scale, height=img_h))
                story.append(Spacer(1, 0.2*cm))
            except Exception as e:
                print(f"  [warn] {png}: {e}")
        story.append(PageBreak())

    doc.build(story)
    print(f"  [OK] PDF saved: {pdf_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = opt.device
    print(f"[OK] Device: {device}  |  Output: {opt.out_dir}")
    print(f"[OK] Correct PSF key: {CORRECT_PARAMS.label()}")

    # ── Load test images ──────────────────────────────────────────────────
    images = load_images(opt.image_dir, opt.n_sample)
    print(f"[OK] {len(images)} test images loaded ({CORRECT_PARAMS.numScenePix}×{CORRECT_PARAMS.numScenePix})")

    # ── Run sections ──────────────────────────────────────────────────────
    section1_psf_sensitivity(opt.out_dir)

    results_s2, mean_base = section2_lpips_quality(
        images, device, opt.out_dir,
        perturbations=[0.01, 0.02, 0.05, 0.10, 0.20, 0.40])

    total_bits, _ = section3_key_space(results_s2, mean_base, opt.out_dir)

    section4_wrong_key_recon(images, device, opt.out_dir, n_wrong=opt.n_wrong_keys)

    section5_visual_tiles(images, opt.out_dir, n_show=min(5, len(images)))

    compile_report_pdf(opt.out_dir, total_bits)

    print(f"\n[OK] All outputs saved to {opt.out_dir}/")
    print(f"     01_psf_sensitivity/  — PSF shape, radial profile, sensitivity sweep")
    print(f"     02_lpips_quality/    — PSNR / SSIM / LPIPS vs key error per parameter")
    print(f"     03_key_space/        — key bits, tolerance, sensitivity table")
    print(f"     04_wrong_key_recon/  — reconstruction quality grid")
    print(f"     05_visual_tiles/     — side-by-side visual comparison")
    print(f"     psf_key_report.pdf   — compiled report")
    print(f"\n  Estimated PSF key space: {total_bits:.1f} bits")


if __name__ == "__main__":
    main()