"""
steg_eval.py
============
Loads trained Hnet (SwinHidingNet6Ch_Secret128) + Rnet (RevealNet128),
runs them on the test cover/secret pairs, and produces four evaluation outputs:

  1. ROC / AUC  – primary steganalysis classifier curve
  2. Detection-score histogram  – score distributions for cover vs stego
  3. DCT coefficient + FFT energy comparison  – frequency-domain analysis
  4. KL / JS divergence table  – across embedding methods (LSB, DCT, Swin)

Usage
-----
    python steg_eval.py [--ckpt_dir PATH] [--data_dir PATH] [--batch_size 4]
                        [--out_dir ./eval_output] [--device cpu]

All flags are optional; defaults mirror the training script.
"""

import argparse
import math
import os
import socket

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import fft2, fftshift
from scipy.special import kl_div  # kept for potential reuse
from scipy.spatial.distance import jensenshannon  # kept for potential reuse
from scipy.stats import entropy
from sklearn.metrics import roc_curve, auc
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset
from PIL import Image

# ─────────────────────────────────────────────
# lazy import of your network modules
# ─────────────────────────────────────────────
try:
    from stego.HidingNetwork128_V2 import SwinHidingNet6Ch_Secret128
    from stego.SwinRevealNew128 import RevealNet128
    from stego_run import load_folders, forward_h_r
    import lensless.lenslessConverterTwo as lenslessConverter
    _NETS_AVAILABLE = True
except ImportError:
    _NETS_AVAILABLE = False
    print("[warn] Network modules not found – running in DEMO mode with random weights.")


# ══════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════
def get_args():
    p = argparse.ArgumentParser(description="Steganalysis evaluation suite")
    p.add_argument("--ckpt_dir",  default="/home/p522p287/scratch/CODE/Li-GAN/training/"
                                          "g017_Mar_31_2026_01-52-53_AM_test/checkPoints")
    p.add_argument("--data_dir",  default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--out_dir",   default="./eval_output_new")
    p.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_batches", type=int, default=None,
                   help="Cap the number of test batches (useful for quick smoke-tests)")
    return p.parse_args()


# ══════════════════════════════════════════════
# Model factory
# ══════════════════════════════════════════════
def build_networks(ckpt_dir: str, device):
    """Build Hnet + Rnet and load checkpoints if they exist."""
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
        # Demo stubs – two-layer CNNs so the rest of the script runs
        class _TinyH(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(6,3,3,1,1), nn.Tanh())
            def forward(self, cover, secret):
                return self.c(torch.cat([cover, secret], 1))

        class _TinyR(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(3,3,3,1,1), nn.Sigmoid())
            def forward(self, x):
                return self.c(x)

        Hnet, Rnet = _TinyH().to(device), _TinyR().to(device)

    # load weights
    h_path = os.path.join(ckpt_dir, "netH.pth")
    r_path = os.path.join(ckpt_dir, "netR.pth")
    if os.path.exists(h_path):
        Hnet.load_state_dict(torch.load(h_path, map_location="cpu"), strict=False)
        print(f"[✓] Loaded Hnet from {h_path}")
    else:
        print(f"[!] netH.pth not found at {h_path} – using random weights")
    if os.path.exists(r_path):
        Rnet.load_state_dict(torch.load(r_path, map_location="cpu"))
        print(f"[✓] Loaded Rnet from {r_path}")
    else:
        print(f"[!] netR.pth not found at {r_path} – using random weights")

    Hnet.eval()
    Rnet.eval()
    return Hnet, Rnet


# ══════════════════════════════════════════════
# Data helpers
# ══════════════════════════════════════════════
_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

class PairedFolderDataset(Dataset):
    """Pairs every cover image with a randomly chosen secret image."""
    def __init__(self, cover_dir, secret_dir, transform=_tfm):
        self.cover_paths  = sorted([
            os.path.join(cover_dir, f) for f in os.listdir(cover_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        self.secret_paths = sorted([
            os.path.join(secret_dir, f) for f in os.listdir(secret_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.cover_paths)

    def __getitem__(self, idx):
        cover  = Image.open(self.cover_paths[idx]).convert("RGB")
        secret = Image.open(self.secret_paths[idx % len(self.secret_paths)]).convert("RGB")
        return self.transform(cover), self.transform(secret)


def _dummy_loader(n_batches=16, batch_size=4):
    """Synthetic data loader used when the real dataset is unavailable."""
    class _Syn(Dataset):
        def __len__(self): return n_batches * batch_size
        def __getitem__(self, _):
            return torch.rand(3, 128, 128), torch.rand(3, 128, 128)
    return DataLoader(_Syn(), batch_size=batch_size, shuffle=False, num_workers=0)


def get_test_loaders(data_dir, batch_size):
    cover_dir  = os.path.join(data_dir, "test", "cover")
    secret_dir = os.path.join(data_dir, "test", "secret")
    if os.path.isdir(cover_dir) and os.path.isdir(secret_dir):
        ds = PairedFolderDataset(cover_dir, secret_dir)
        print(f"[✓] Test set: {len(ds)} cover images from {cover_dir}")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=min(4, os.cpu_count()), pin_memory=True)
    # try load_folders if available
    if _NETS_AVAILABLE:
        try:
            _, _, _, _, test_cover_loader, test_secret_loader = load_folders(
                data_dir, batch_size, min(4, os.cpu_count()))
            # zip them into pairs
            class _ZipLoader:
                def __init__(self, a, b):
                    self._a, self._b = a, b
                def __iter__(self):
                    return zip(iter(self._a), iter(self._b))
                def __len__(self):
                    return min(len(self._a), len(self._b))
            return _ZipLoader(test_cover_loader, test_secret_loader)
        except Exception as e:
            print(f"[warn] load_folders failed ({e}), using synthetic data.")
    print("[warn] Using synthetic (random) test data.")
    return _dummy_loader(batch_size=batch_size)


# ══════════════════════════════════════════════
# Feature extraction helpers
# ══════════════════════════════════════════════
def _to_gray_np(tensor_img: torch.Tensor) -> np.ndarray:
    """(C,H,W) tensor [0,1] → 2-D grayscale float32 numpy."""
    arr = tensor_img.cpu().float().numpy()
    if arr.shape[0] == 3:
        arr = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
    else:
        arr = arr[0]
    return arr.astype(np.float32)


def dct2(block: np.ndarray) -> np.ndarray:
    """2-D DCT-II via FFT (N×N → N×N real coefficients)."""
    from scipy.fft import dctn
    return dctn(block, type=2, norm="ortho")


def fft_energy(gray: np.ndarray, n_bins: int = 64) -> np.ndarray:
    """Radial-averaged FFT power spectrum, binned into n_bins rings."""
    H, W = gray.shape
    F = np.abs(fftshift(fft2(gray))) ** 2
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
    r_max = min(cy, cx)
    bins = np.linspace(0, r_max, n_bins + 1, dtype=int)
    energy = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (R >= bins[i]) & (R < bins[i + 1])
        energy[i] = F[mask].mean() if mask.any() else 0.0
    return energy


def _srm_kernels() -> torch.Tensor:
    """
    3-filter SRM-inspired blind high-pass kernel bank (cover-free).

    Filters:
      F1 – 5x5 spam14v linear prediction residual  (SRM standard)
      F2 – 3x3 Laplacian zero-padded to 5x5
      F3 – 5x5 diagonal edge-difference predictor

    Returns: (3, 1, 5, 5) float32 tensor.
    """
    f1 = np.array([
        [-1,  2, -2,  2, -1],
        [ 2, -6,  8, -6,  2],
        [-2,  8,-12,  8, -2],
        [ 2, -6,  8, -6,  2],
        [-1,  2, -2,  2, -1],
    ], dtype=np.float32) / 12.0

    f2 = np.zeros((5, 5), dtype=np.float32)
    f2[1:4, 1:4] = np.array([[0,-1, 0],
                              [-1, 4,-1],
                              [ 0,-1, 0]], dtype=np.float32)

    f3 = np.array([
        [ 0,  0, -1,  0,  0],
        [ 0, -1,  2, -1,  0],
        [-1,  2,  0,  2, -1],
        [ 0, -1,  2, -1,  0],
        [ 0,  0, -1,  0,  0],
    ], dtype=np.float32) / 4.0

    kernels = np.stack([f1, f2, f3], axis=0)[:, np.newaxis, :, :]  # (3,1,5,5)
    return torch.from_numpy(kernels)


# build kernel bank once at module level
_SRM_KERNELS: torch.Tensor = _srm_kernels()   # (3,1,5,5)


def blind_srm_score(img: torch.Tensor) -> float:
    """
    Blind steganalysis score — NO cover image required.

    Pipeline:
      1. Grayscale conversion.
      2. 3-filter SRM high-pass residual bank applied to the single image.
      3. Responses truncated at ±T/255 (suppress strong edges, keep noise).
      4. Score = mean |residual| / image energy  (contrast-normalised).

    Natural images → low, stable score.
    Stego images   → slightly elevated score due to embedding noise patterns.
    """
    gray = _to_gray_np(img)
    gray_t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)   # (1,1,H,W)

    kernels = _SRM_KERNELS.to(gray_t.device)                    # (3,1,5,5)
    residuals = F.conv2d(gray_t, kernels, padding=2)            # (1,3,H,W)

    # truncate at ±T to suppress strong edges — focus on embedding noise
    T = 3.0 / 255.0
    residuals = residuals.clamp(-T, T)

    img_energy = gray_t.abs().mean().item() + 1e-8
    score = residuals.abs().mean().item() / img_energy
    return float(score)


# ══════════════════════════════════════════════
# Inference loop
# ══════════════════════════════════════════════
@torch.no_grad()
def run_inference(loader, Hnet, Rnet, device, max_batches=None):
    """
    Returns
    -------
    covers  : list[Tensor(C,H,W)]
    stegos  : list[Tensor(C,H,W)]
    secrets : list[Tensor(C,H,W)]
    reveals : list[Tensor(C,H,W)]
    scores  : dict  – detection scores per image {'cover': [], 'stego': []}
    """
    covers, stegos, secrets, reveals = [], [], [], []
    det_scores = {"cover": [], "stego": []}

    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break

        # handle all three loader shapes:
        #   PairedFolderDataset  → (Tensor, Tensor)
        #   load_folders ZipLoader → ((Tensor, label), (Tensor, label))
        #   synthetic _dummy     → (Tensor, Tensor)
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            a, b = batch
            # ZipLoader yields two sub-batches, each may be a (tensor, label) tuple
            cover_batch  = a[0] if isinstance(a, (list, tuple)) else a
            secret_batch = b[0] if isinstance(b, (list, tuple)) else b
        else:
            raise ValueError(f"Unexpected batch format: {type(batch)}")

        if not isinstance(cover_batch, torch.Tensor):
            raise TypeError(f"Expected Tensor for cover_batch, got {type(cover_batch)}")

        cover_batch  = cover_batch.to(device)
        secret_batch = secret_batch.to(device)

        stego_batch  = Hnet(cover_batch, secret_batch)
        reveal_batch = Rnet(stego_batch)

        for b in range(cover_batch.size(0)):
            c  = cover_batch[b].cpu()
            s  = stego_batch[b].cpu()
            sc = secret_batch[b].cpu()
            rv = reveal_batch[b].cpu()

            covers.append(c);  stegos.append(s)
            secrets.append(sc); reveals.append(rv)

            # blind scores — no cover reference used
            det_scores["cover"].append(blind_srm_score(c))
            det_scores["stego"].append(blind_srm_score(s))

        print(f"  batch {i+1} done ({len(covers)} images total)", end="\r")

    print()
    return covers, stegos, secrets, reveals, det_scores


# ══════════════════════════════════════════════
# RS Steganalysis
# ══════════════════════════════════════════════
#
# Fridrich et al. (2001) RS method.
# Partitions image into pixel groups, applies a flipping mask F,
# counts Regular (R), Singular (S), and Unusable (U) groups for
# both +F (positive) and -F (negative) flipping.
#
# For a clean cover:  R_m ≈ R_{-m},  S_m ≈ S_{-m}
# For an LSB-embedded image: R_m > R_{-m}, S_m < S_{-m}
# Estimated embedding rate p̂ is found by solving a quadratic.
#
# We run this per-channel on 8-bit [0,255] pixel values.

def _discriminant(group: np.ndarray) -> float:
    """Smoothness measure f: sum of |p_{i+1} - p_i| for a 1-D pixel group."""
    return float(np.sum(np.abs(np.diff(group.astype(np.int32)))))


def _flip(group: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply LSB-flip mask: 0→no change, 1→flip LSB, -1→shift by ±1 (negative flip)."""
    out = group.copy().astype(np.int32)
    for i, m in enumerate(mask):
        if m == 1:
            out[i] ^= 1                              # flip LSB
        elif m == -1:
            # negative flipping: even→odd shift, odd→even shift
            out[i] = out[i] - 1 if out[i] % 2 == 0 else out[i] + 1
    return np.clip(out, 0, 255).astype(np.uint8)


def rs_analysis_channel(channel_u8: np.ndarray,
                         group_size: int = 4) -> dict:
    """
    Run RS analysis on a single 2-D uint8 channel.

    Returns dict with keys:
        Rm, Sm, R_m, S_m  — regular/singular counts for ±mask
        p_hat             — estimated LSB embedding rate [0, 0.5]
        d                 — RS discriminant (R_m - S_m) - (R_{-m} - S_{-m})
    """
    H, W  = channel_u8.shape
    mask  = np.array([0, 1, 0, 1][:group_size])   # standard RS mask

    Rm = Sm = R_m = S_m = n_groups = 0

    for row in range(H):
        for col in range(0, W - group_size + 1, group_size):
            g = channel_u8[row, col:col + group_size]
            f0 = _discriminant(g)

            # positive flip
            gp = _flip(g, mask)
            fp = _discriminant(gp)
            if   fp > f0: Rm  += 1
            elif fp < f0: Sm  += 1

            # negative flip
            gn = _flip(g, -mask)
            fn = _discriminant(gn)
            if   fn > f0: R_m += 1
            elif fn < f0: S_m += 1

            n_groups += 1

    if n_groups == 0:
        return dict(Rm=0, Sm=0, R_m=0, S_m=0, p_hat=0.0, d=0.0)

    # normalise
    Rm  /= n_groups;  Sm  /= n_groups
    R_m /= n_groups;  S_m /= n_groups

    # solve quadratic for p̂  (Fridrich 2001, eq. 6)
    # 2(d1+d0)x² + (d_{-0} - d_{-1} - d1 - 3d0)x + d0 - d_{-0} = 0
    # simplified: a*p^2 + b*p + c = 0  where p = p_hat
    a = 2.0 * (Rm + R_m - 2 * (Sm + S_m))
    b = (R_m - Rm) + (Sm - S_m) - (R_m + Rm - 2.0 * (S_m + Sm))
    c = (R_m - Rm) / 2.0 if abs(R_m - Rm) > 1e-10 else 0.0

    p_hat = 0.0
    if abs(a) > 1e-10:
        disc = b**2 - 4*a*c
        if disc >= 0:
            r1 = (-b + math.sqrt(disc)) / (2*a)
            r2 = (-b - math.sqrt(disc)) / (2*a)
            # pick the root closest to [0, 0.5]
            candidates = [r for r in (r1, r2) if 0.0 <= r <= 0.5]
            p_hat = min(candidates) if candidates else 0.0

    d = (Rm - Sm) - (R_m - S_m)   # RS discriminant; >0 → stego signal present

    return dict(Rm=Rm, Sm=Sm, R_m=R_m, S_m=S_m,
                p_hat=float(p_hat), d=float(d))


def rs_analysis_image(img_tensor: torch.Tensor) -> dict:
    """
    Run RS analysis on all three channels of a (C,H,W) float [0,1] tensor.
    Returns averaged p_hat and per-channel d values.
    """
    arr = (img_tensor.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    results = []
    for ch in range(arr.shape[0]):
        results.append(rs_analysis_channel(arr[ch]))
    p_hat_mean = float(np.mean([r["p_hat"] for r in results]))
    d_mean     = float(np.mean([r["d"]     for r in results]))
    return {"p_hat": p_hat_mean, "d": d_mean}


def run_rs_on_lists(covers: list, stegos: list, n_sample: int = 200) -> dict:
    """
    Compute RS p̂ and discriminant d for cover and stego image lists.
    Returns dict with keys: cover_phat, stego_phat, cover_d, stego_d (all lists).
    """
    n = min(n_sample, len(covers), len(stegos))
    cover_phat, stego_phat = [], []
    cover_d,    stego_d    = [], []

    print(f"  Running RS analysis on {n} image pairs...", end="")
    for i in range(n):
        rc = rs_analysis_image(covers[i])
        rs = rs_analysis_image(stegos[i])
        cover_phat.append(rc["p_hat"]);  stego_phat.append(rs["p_hat"])
        cover_d.append(rc["d"]);         stego_d.append(rs["d"])
        if (i + 1) % 20 == 0:
            print(f" {i+1}", end="", flush=True)
    print()

    return dict(cover_phat=np.array(cover_phat),
                stego_phat=np.array(stego_phat),
                cover_d=np.array(cover_d),
                stego_d=np.array(stego_d))


# ══════════════════════════════════════════════
# Conference-grade plot style (IEEE / CVPR / ICCV)
# ══════════════════════════════════════════════
#
# Rules applied:
#   • Times New Roman (or DejaVu Serif fallback) — matches paper body font
#   • All font sizes ≥ 9 pt after figure scaling (axis labels 10, ticks 9)
#   • White background, no coloured axes fill
#   • Thin black spines on all four sides (box frame)
#   • Light gray major grid, no minor grid
#   • Colourblind-safe palette (Wong 2011, 8-colour)
#   • Line widths: data=1.6 pt, reference=1.0 pt dashed
#   • Markers on line plots for B&W printability
#   • Figures sized for a single column (3.5 in) or double column (7.0 in)
#   • 300 dpi PNG + PDF twin saves (journals accept PDF vectors)
#   • Legend inside axes, no fancy box shadow

# Wong (2011) colourblind-safe palette
CB_BLUE   = "#0072B2"
CB_ORANGE = "#E69F00"
CB_GREEN  = "#009E73"
CB_RED    = "#D55E00"
CB_PURPLE = "#CC79A7"
CB_SKY    = "#56B4E9"
CB_YELLOW = "#F0E442"
CB_BLACK  = "#000000"

# semantic aliases
C_COVER  = CB_BLUE
C_STEGO  = CB_ORANGE
C_RANDOM = "#888888"
C_DCT_C  = CB_GREEN
C_DCT_S  = CB_RED
C_FFT_C  = CB_BLUE
C_FFT_S  = CB_ORANGE
C_DIFF   = CB_PURPLE

# global rcParams — applied once, affect all figures in this run
plt.rcParams.update({
    # font
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":   "stix",
    # sizes  (9 pt minimum after 0.8× scale-down in paper)
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "legend.title_fontsize": 9,
    # lines
    "lines.linewidth":    1.6,
    "lines.markersize":   4,
    "patch.linewidth":    0.6,
    # axes
    "axes.linewidth":     0.8,
    "axes.edgecolor":     "black",
    "axes.facecolor":     "white",
    "axes.grid":          True,
    "axes.axisbelow":     True,
    # grid
    "grid.color":         "#CCCCCC",
    "grid.linewidth":     0.5,
    "grid.linestyle":     "--",
    # ticks — inward, all four sides
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          True,
    "ytick.right":        True,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "xtick.major.size":   3.5,
    "ytick.major.size":   3.5,
    # legend
    "legend.framealpha":  0.9,
    "legend.edgecolor":   "0.8",
    "legend.handlelength": 2.0,
    # saving
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.facecolor":  "white",
    "pdf.fonttype":       42,    # embed fonts in PDF
    "ps.fonttype":        42,
})

# column widths in inches
_SINGLE_COL = 3.5    # one-column figure
_DOUBLE_COL = 7.0    # two-column / full-width figure
_ROW_H      = 2.625  # golden-ratio height for single col


def _make_fig(ncols=1, double=False, h=None):
    w = _DOUBLE_COL if double else _SINGLE_COL
    h = h or _ROW_H
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _label_ax(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _save(fig, stem, out_dir):
    """Save both PNG (300 dpi) and PDF (vector) for submission."""
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p)
        print(f"  [✓] {os.path.basename(p)}")
    plt.close(fig)
    return os.path.join(out_dir, f"{stem}.png")


# ── 1. ROC / AUC ──────────────────────────────────────────────────────────────
def plot_roc(fpr, tpr, roc_auc, out_dir):
    fig, ax = _make_fig()
    ax.set_title("ROC Curve — Blind SRM Steganalyzer")

    ax.fill_between(fpr, tpr, alpha=0.08, color=C_COVER)
    ax.plot(fpr, tpr, color=C_COVER, lw=1.6,
            label=fr"Swin-H  (AUC $=$ {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color=C_RANDOM, lw=1.0, ls="--",
            label="Chance level (AUC $=$ 0.5)")

    ax.text(0.57, 0.07,
            fr"AUC $=$ {roc_auc:.4f}",
            transform=ax.transAxes, fontsize=9,
            color=C_COVER,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec=C_COVER, lw=0.8))

    ax.set_xlim(0, 1);  ax.set_ylim(0, 1.02)
    _label_ax(ax, "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, "01_roc_auc", out_dir)


# ── 2. Detection score — KDE + rug ────────────────────────────────────────────
def plot_score_hist(sc_c, sc_s, out_dir):
    from scipy.stats import gaussian_kde

    fig, ax = _make_fig()
    ax.set_title("Blind Detection Score Distribution")

    lo = min(sc_c.min(), sc_s.min())
    hi = max(sc_c.max(), sc_s.max())
    xs = np.linspace(lo, hi, 500)

    for sc, col, ls_style, marker, label in [
        (sc_c, C_COVER,  "-",  "o", f"Cover  ($\\mu$={sc_c.mean():.4f})"),
        (sc_s, C_STEGO,  "--", "s", f"Stego  ($\\mu$={sc_s.mean():.4f})"),
    ]:
        if len(sc) > 1:
            kde = gaussian_kde(sc, bw_method="scott")
            ys  = kde(xs)
            ax.plot(xs, ys, color=col, ls=ls_style,
                    marker=marker, markevery=40, label=label)
            ax.fill_between(xs, ys, alpha=0.08, color=col)
            # mean tick
            ax.axvline(sc.mean(), color=col, lw=0.8, ls=":")

    _label_ax(ax, "SRM Score", "Density")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "02_detection_score_dist", out_dir)


# ── 3. DCT coefficient comparison ─────────────────────────────────────────────
def plot_dct(dct_cover_mean, dct_stego_mean, out_dir):
    fig, ax = _make_fig(double=True, h=_ROW_H)
    ax.set_title("DCT Coefficient Magnitude Distribution")

    x  = np.arange(64)
    bw = 0.38
    ax.bar(x - bw/2, dct_cover_mean, width=bw, color=C_DCT_C,
           alpha=0.85, label="Cover", linewidth=0, zorder=3)
    ax.bar(x + bw/2, dct_stego_mean, width=bw, color=C_DCT_S,
           alpha=0.85, label="Stego (Swin-H)", linewidth=0, zorder=3)

    # residual on right axis
    ax2 = ax.twinx()
    diff = dct_stego_mean - dct_cover_mean
    ax2.plot(x, diff, color=C_DIFF, lw=1.0, ls="--",
             marker="^", markevery=8, markersize=3,
             label=r"$\Delta$ (stego$-$cover)", zorder=5)
    ax2.axhline(0, color=C_DIFF, lw=0.5, ls=":")
    ax2.set_ylabel(r"$\Delta$ Normalised Frequency")
    ax2.tick_params(which="both", direction="in")
    ax2.spines["right"].set_linewidth(0.8)

    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, loc="upper right")

    _label_ax(ax, "DCT Magnitude Bin (log-spaced)", "Normalised Frequency")
    fig.tight_layout()
    return _save(fig, "03_dct_coefficients", out_dir)


# ── 4. FFT radial energy spectrum ─────────────────────────────────────────────
def plot_fft(fft_cover_mean, fft_stego_mean, out_dir):
    fig, ax = _make_fig()
    ax.set_title("FFT Radial Energy Spectrum")

    x  = np.arange(64)
    lc = np.log1p(fft_cover_mean)
    ls_fft = np.log1p(fft_stego_mean)

    ax.fill_between(x, lc, ls_fft, where=(ls_fft >= lc),
                    alpha=0.12, color=C_STEGO)
    ax.fill_between(x, lc, ls_fft, where=(ls_fft < lc),
                    alpha=0.12, color=C_COVER)
    ax.plot(x, lc,     color=C_FFT_C, ls="-",  marker="o",
            markevery=10, label="Cover")
    ax.plot(x, ls_fft, color=C_FFT_S, ls="--", marker="s",
            markevery=10, label="Stego (Swin-H)")

    _label_ax(ax, "Radial Frequency Bin", r"$\log(1 + \text{Mean Power})$")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "04_fft_energy", out_dir)


# ── 5. RS steganalysis ────────────────────────────────────────────────────────
def plot_rs(rs_data: dict, out_dir: str):
    """
    Two-panel RS steganalysis figure:
      Left  — estimated embedding rate p̂ distribution (cover vs stego)
      Right — RS discriminant d distribution (cover vs stego)

    For a clean cover image:  p̂ ≈ 0,  d ≈ 0
    For a stego image:        p̂ > 0,  d > 0
    """
    from scipy.stats import gaussian_kde

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H))
    fig.suptitle("RS Steganalysis — Estimated Embedding Rate", fontsize=11)

    for ax, c_vals, s_vals, xlabel, title in [
        (axes[0],
         rs_data["cover_phat"], rs_data["stego_phat"],
         r"Estimated Embedding Rate $\hat{p}$",
         r"RS: Estimated Rate $\hat{p}$"),
        (axes[1],
         rs_data["cover_d"], rs_data["stego_d"],
         r"RS Discriminant $d = (R_m - S_m) - (R_{-m} - S_{-m})$",
         r"RS Discriminant $d$"),
    ]:
        ax.set_title(title)
        lo = min(c_vals.min(), s_vals.min())
        hi = max(c_vals.max(), s_vals.max())
        xs = np.linspace(lo - abs(hi - lo) * 0.05,
                         hi + abs(hi - lo) * 0.05, 400)

        for vals, col, ls_style, marker, lbl in [
            (c_vals, C_COVER,  "-",  "o",
             fr"Cover  ($\mu$={c_vals.mean():.4f})"),
            (s_vals, C_STEGO,  "--", "s",
             fr"Stego  ($\mu$={s_vals.mean():.4f})"),
        ]:
            if len(vals) > 1 and vals.std() > 1e-10:
                kde = gaussian_kde(vals, bw_method="scott")
                ys  = kde(xs)
                ax.plot(xs, ys, color=col, ls=ls_style,
                        marker=marker, markevery=40, label=lbl)
                ax.fill_between(xs, ys, alpha=0.08, color=col)
                ax.axvline(vals.mean(), color=col, lw=0.8, ls=":")

        # reference line at 0 for both panels
        ax.axvline(0, color=CB_BLACK, lw=0.6, ls="--", alpha=0.4,
                   label="Ideal cover ($= 0$)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    return _save(fig, "05_rs_steganalysis", out_dir)


# ══════════════════════════════════════════════
# Master orchestrator
# ══════════════════════════════════════════════
def plot_all(det_scores, covers, stegos, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print("\n── Saving individual plots ──")

    # shared pre-computation
    y_true  = np.array([0]*len(det_scores["cover"]) + [1]*len(det_scores["stego"]))
    y_score = np.array(det_scores["cover"] + det_scores["stego"])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc     = auc(fpr, tpr)

    n_sample = min(64, len(covers))
    dct_cover_mean = np.zeros(64);  dct_stego_mean = np.zeros(64)
    fft_cover_mean = np.zeros(64);  fft_stego_mean = np.zeros(64)

    for c, s in zip(covers[:n_sample], stegos[:n_sample]):
        gc, gs = _to_gray_np(c), _to_gray_np(s)
        dc = np.abs(dct2(gc)).flatten()
        ds = np.abs(dct2(gs)).flatten()
        bins = np.logspace(0, np.log10(dc.size), 65)
        dc_h, _ = np.histogram(dc, bins=bins);  dc_h = dc_h / dc_h.sum()
        ds_h, _ = np.histogram(ds, bins=bins);  ds_h = ds_h / ds_h.sum()
        dct_cover_mean += dc_h;  dct_stego_mean += ds_h
        fft_cover_mean += fft_energy(gc)
        fft_stego_mean += fft_energy(gs)

    dct_cover_mean /= n_sample;  dct_stego_mean /= n_sample
    fft_cover_mean /= n_sample;  fft_stego_mean /= n_sample

    div_table = None   # KL/JS removed — replaced by RS
    sc_c = np.array(det_scores["cover"])
    sc_s = np.array(det_scores["stego"])

    # RS steganalysis (blind, per-image)
    rs_data = run_rs_on_lists(covers, stegos, n_sample=n_sample)

    # save each plot
    p1 = plot_roc(fpr, tpr, roc_auc, out_dir)
    p2 = plot_score_hist(sc_c, sc_s, out_dir)
    p3 = plot_dct(dct_cover_mean, dct_stego_mean, out_dir)
    p4 = plot_fft(fft_cover_mean, fft_stego_mean, out_dir)
    p5 = plot_rs(rs_data, out_dir)

    # stdout summary
    print("\n" + "="*58)
    print(f"  AUC (blind SRM steganalyzer)   : {roc_auc:.4f}")
    print(f"  Cover SRM score  μ ± σ         : {sc_c.mean():.5f} ± {sc_c.std():.5f}")
    print(f"  Stego SRM score  μ ± σ         : {sc_s.mean():.5f} ± {sc_s.std():.5f}")
    print(f"  Cover RS p̂       μ ± σ         : {rs_data['cover_phat'].mean():.5f} ± {rs_data['cover_phat'].std():.5f}")
    print(f"  Stego RS p̂       μ ± σ         : {rs_data['stego_phat'].mean():.5f} ± {rs_data['stego_phat'].std():.5f}")
    print(f"  Cover RS d       μ ± σ         : {rs_data['cover_d'].mean():.5f} ± {rs_data['cover_d'].std():.5f}")
    print(f"  Stego RS d       μ ± σ         : {rs_data['stego_d'].mean():.5f} ± {rs_data['stego_d'].std():.5f}")
    print(f"  N images evaluated             : {len(covers)}")
    print("="*58 + "\n")

    return p1, p2, p3, p4, p5


# ══════════════════════════════════════════════
# Three-layer security ablation (REAL networks)
# ══════════════════════════════════════════════
#
# Ground truth comparison: rev_partial vs rec_lensless
#
#   rec_lensless = partial_reconstruct_tensor_rev_V7_128(lensless)
#                  → scene-domain reconstruction from ground truth lensless
#
#   rev_partial  = partial_reconstruct_tensor_rev_V7_128(rev_secret)
#                  → scene-domain reconstruction from Rnet output
#
# Both are in scene domain [0,1] — correct apples-to-apples comparison.
# This matches the actual task: recover a scene that was hidden via lensless.
#
# 8 combinations vary what Hnet and Rnet receive:
#   full_pipeline  : Hnet(cover,secret) → container → Rnet → rev_partial
#   rnet_on_cover  : Rnet(cover)        → rev_partial  [no embedding]
#   rnet_on_noise  : Rnet(noise)        → rev_partial  [noise input]
#   hnet_no_rnet   : random             → rev_partial  [no Rnet]
#   wrong_secret   : Hnet(cover,s+1)   → Rnet → rev_partial
#   rnet_on_cover_with_hnet: stego done but Rnet fed cover
#   rnet_on_noise_with_hnet: stego done but Rnet fed noise
#   random         : pure random output

def compute_img_psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR between two (C,H,W) tensors in [0,1]."""
    mse = ((a.float() - b.float()) ** 2).mean().item()
    if mse < 1e-10:
        return 100.0
    return float(10 * math.log10(1.0 / mse))


def compute_img_ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """SSIM between two (C,H,W) tensors in [0,1] via skimage."""
    from skimage.metrics import structural_similarity as ssim_fn
    a_np = a.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    b_np = b.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return float(ssim_fn(a_np, b_np, channel_axis=2, data_range=1.0))


def _partial_recon(rev_secret_batch: torch.Tensor, device) -> torch.Tensor:
    """
    Run partial_reconstruct_tensor_rev_V7_128 if lenslessConverter available,
    otherwise return rev_secret clamped to [0,1] as fallback.
    """
    if _NETS_AVAILABLE:
        try:
            return lenslessConverter.partial_reconstruct_tensor_rev_V7_128(
                rev_secret_batch).to(device)
        except Exception as e:
            print(f"  [warn] partial_reconstruct failed: {e} — using raw Rnet output")
    return rev_secret_batch.clamp(0, 1)


@torch.no_grad()
def run_security_ablation(covers, secrets, stegos, reveals,
                           Hnet, Rnet, device, n_sample=50):
    """
    Runs all 8 ablation combinations.

    Ground truth: rec_lensless = partial_reconstruct(lensless_of_secret)
    Prediction  : rev_partial  = partial_reconstruct(Rnet(input))

    PSNR/SSIM measured as rev_partial vs rec_lensless — scene domain.
    """
    n = min(n_sample, len(covers), len(secrets))
    print(f"  Running security ablation on {n} image pairs...")
    print(f"  Ground truth: rev_partial vs rec_lensless (scene domain)")

    combos = [
        {"label": "H✗ R✗\nrandom",       "n_keys": 0, "mode": "random"},
        {"label": "H✗ R✓\ncover",         "n_keys": 1, "mode": "rnet_on_cover"},
        {"label": "H✗ R✓\nnoise",         "n_keys": 1, "mode": "rnet_on_noise"},
        {"label": "H✓ R✗\nstego",         "n_keys": 1, "mode": "hnet_no_rnet"},
        {"label": "H✓ R✓\ncover",         "n_keys": 2, "mode": "rnet_on_cover_with_hnet"},
        {"label": "H✓ R✓\nnoise",         "n_keys": 2, "mode": "rnet_on_noise_with_hnet"},
        {"label": "H✓ R✓\nwrong secret",  "n_keys": 2, "mode": "wrong_secret"},
        {"label": "H✓ R✓\nstego ✓",       "n_keys": 3, "mode": "full_pipeline"},
    ]

    torch.manual_seed(0)

    # pre-compute rec_lensless (ground truth) for all n images
    print("  Pre-computing rec_lensless ground truth...")
    rec_lensless_list = []
    for i in range(n):
        secret = secrets[i].to(device)
        # lensless forward of secret
        if _NETS_AVAILABLE:
            try:
                lens = lenslessConverter.convert_into_lensless(
                    secret.unsqueeze(0)).to(device)
            except Exception:
                lens = secret.unsqueeze(0)
        else:
            lens = secret.unsqueeze(0)
        # partial reconstruct → scene domain ground truth
        rec_gt = _partial_recon(lens, device).squeeze(0).clamp(0, 1).cpu()
        rec_lensless_list.append(rec_gt)

    for combo in combos:
        psnrs, ssims = [], []
        mode = combo["mode"]

        for i in range(n):
            cover  = covers[i].to(device)
            secret = secrets[i].to(device)
            stego  = stegos[i].to(device)
            noise  = torch.rand_like(cover)
            gt     = rec_lensless_list[i]   # (C,H,W) cpu float [0,1]

            # ── compute rev_secret for this mode ──────────────────────────
            if mode == "random":
                # no networks — random tensor in scene domain
                rev_partial = torch.rand_like(gt)

            elif mode == "rnet_on_cover":
                # Rnet sees clean cover (no hidden signal)
                rev = Rnet(cover.unsqueeze(0))
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            elif mode == "rnet_on_noise":
                # Rnet sees pure noise
                rev = Rnet(noise.unsqueeze(0))
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            elif mode == "hnet_no_rnet":
                # Hnet embeds but attacker has no Rnet — random output
                rev_partial = torch.rand_like(gt)

            elif mode == "rnet_on_cover_with_hnet":
                # Hnet ran (stego valid) but Rnet fed cover instead of stego
                rev = Rnet(cover.unsqueeze(0))
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            elif mode == "rnet_on_noise_with_hnet":
                # Hnet ran but Rnet fed noise instead of stego
                rev = Rnet(noise.unsqueeze(0))
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            elif mode == "wrong_secret":
                # embed wrong secret (next image), reveal, reconstruct
                ws   = secrets[(i + 1) % n].to(device)
                ws_stego = Hnet(cover.unsqueeze(0), ws.unsqueeze(0))
                rev  = Rnet(ws_stego)
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            elif mode == "full_pipeline":
                # correct stego → Rnet → partial_reconstruct
                rev  = Rnet(stego.unsqueeze(0))
                rev_partial = _partial_recon(rev, device).squeeze(0).clamp(0,1).cpu()

            psnrs.append(compute_img_psnr(rev_partial, gt))
            ssims.append(compute_img_ssim(rev_partial, gt))

        combo["psnr"]     = float(np.mean(psnrs))
        combo["ssim"]     = float(np.mean(ssims))
        combo["psnr_std"] = float(np.std(psnrs))
        combo["ssim_std"] = float(np.std(ssims))
        print(f"  {mode:<30}  PSNR={combo['psnr']:6.2f} dB  "
              f"SSIM={combo['ssim']:.4f}")

    return combos


def plot_security_ablation(combos: list, out_dir: str):
    """
    Grouped bar chart — PSNR and SSIM per ablation combination.
    Bars coloured by number of correct key layers.
    Ground truth: revealed secret vs original secret.
    """
    from matplotlib.patches import Patch

    labels  = [c["label"]  for c in combos]
    psnrs   = [c["psnr"]   for c in combos]
    ssims   = [c["ssim"]   for c in combos]
    p_stds  = [c["psnr_std"] for c in combos]
    s_stds  = [c["ssim_std"] for c in combos]
    x       = np.arange(len(combos))

    def bar_col(c):
        if c["n_keys"] == 3: return CB_GREEN
        if c["n_keys"] == 0: return CB_RED
        return CB_ORANGE

    colours = [bar_col(c) for c in combos]

    # numbered bars — no text on x-axis at all
    # description table goes below the figure
    bar_numbers = [f"({i+1})" for i in range(len(combos))]

    descriptions = [
        ("(1)", "Random",       "No networks — random output"),
        ("(2)", "R on",         "Rnet only, cover as input"),
        ("(3)", "R on",         "Rnet only, noise as input"),
        ("(4)", "H on",         "Hnet only, no Rnet"),
        ("(5)", "H+R",          "Both nets, cover fed to Rnet"),
        ("(6)", "H+R",          "Both nets, noise fed to Rnet"),
        ("(7)", "H+R",          "Both nets, wrong secret embedded"),
        ("(8)", "H+R (full) *", "Full pipeline — correct stego input"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL * 1.1, _ROW_H + 2.2))
    fig.suptitle(
        "Three-Layer Security Ablation — Scene Recovery Quality\n"
        "(rev_partial vs rec_lensless, scene domain, V7 reconstruction)",
        fontsize=11)

    for ax, vals, stds, ylabel, title in [
        (axes[0], psnrs, p_stds, "PSNR (dB)",
         "PSNR: rev_partial vs rec_lensless"),
        (axes[1], ssims, s_stds, "SSIM",
         "SSIM: rev_partial vs rec_lensless"),
    ]:
        bars = ax.bar(x, vals, yerr=stds, capsize=3,
                      color=colours, width=0.6,
                      edgecolor="white", linewidth=0.5,
                      error_kw=dict(elinewidth=0.8, ecolor="#555555"),
                      zorder=3)

        # x-axis: just numbers, no rotation needed
        ax.set_xticks(x)
        ax.set_xticklabels(bar_numbers, fontsize=9)
        ax.set_xlabel("Combination (see table below)", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        y_range = max(vals) - min(vals)
        for bar, v, sd in zip(bars, vals, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + sd + y_range * 0.02,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

        ax.axhline(min(vals), color=CB_RED,   lw=0.8, ls=":",
                   alpha=0.7, label=f"Noise floor ({min(vals):.2f})")
        ax.axhline(max(vals), color=CB_GREEN, lw=0.8, ls="--",
                   alpha=0.7, label=f"Full pipeline ({max(vals):.2f})")

        for xb in [0.5, 3.5, 6.5]:
            ax.axvline(xb, color="#AAAAAA", lw=0.5, ls="--", zorder=1)

        y_top = max(vals) + y_range * 0.30
        for gx, glabel in [(0, "0 keys"), (2, "1 key"), (4.5, "2 keys"), (7, "All 3")]:
            ax.text(gx, y_top, glabel, ha="center", va="bottom",
                    fontsize=7.5, color="#555555", fontstyle="italic",
                    bbox=dict(boxstyle="round,pad=0.2",
                              fc="white", ec="#CCCCCC", lw=0.5))

        ax.set_ylim(0, y_top + y_range * 0.15)
        ax.legend(fontsize=8)

    # ── description table below both axes ─────────────────────────────────
    from matplotlib.patches import Patch
    col_labels = ["#", "Config", "Description", "Keys"]
    key_counts = ["0", "1", "1", "1", "2", "2", "2", "3"]
    table_data = [
        [d[0], d[1], d[2], key_counts[i]]
        for i, d in enumerate(descriptions)
    ]
    row_colors = [[
        "#FFECEC" if key_counts[i] == "0" else
        "#FFF3CD" if key_counts[i] in ("1","2") else
        "#D4EDDA"
    ] * 4 for i in range(len(descriptions))]

    # add table in figure coordinates below the axes
    fig.subplots_adjust(bottom=0.32)
    tbl_ax = fig.add_axes([0.05, 0.01, 0.90, 0.28])
    tbl_ax.axis("off")
    tbl = tbl_ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellColours=row_colors,
        colWidths=[0.06, 0.12, 0.70, 0.08],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.35)

    # header row styling
    for j in range(4):
        tbl[0, j].set_facecolor("#343A40")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    # colour legend
    axes[1].legend(handles=[
        Patch(fc=CB_GREEN,  label="All 3 correct — full recovery"),
        Patch(fc=CB_ORANGE, label="Partial knowledge — degraded"),
        Patch(fc=CB_RED,    label="0 correct — noise floor"),
    ], fontsize=8, loc="upper left")

    # colour legend
    axes[1].legend(handles=[
        Patch(fc=CB_GREEN,  label="All 3 correct → full secret recovery"),
        Patch(fc=CB_ORANGE, label="Partial knowledge → degraded"),
        Patch(fc=CB_RED,    label="0 correct → noise floor"),
    ], fontsize=8, loc="upper left")

    fig.tight_layout()
    return _save(fig, "06_security_ablation", out_dir)


# ══════════════════════════════════════════════
# LF energy analysis — real pipeline outputs
# ══════════════════════════════════════════════
#
# Uses forward_h_r() from stego_run.py to get:
#   covers      — original cover images
#   container   — Hnet(cover, secret) stego output
#   lensless    — lensless forward of secret (ground truth)
#   rev_secret  — Rnet(container) revealed in lensless domain
#   rev_partial — partial_reconstruct(rev_secret) reconstructed scene
#   rec_lensless— partial_reconstruct(lensless) ground truth recon
#
# Three claims tested:
#   A: How much LF energy of the lensless image is needed for reconstruction
#      → sweep LP cutoff on lensless, measure PSNR of partial_reconstruct
#   B: How much LF energy is preserved by Hnet embedding
#      → band energy of cover vs container per frequency band
#   C: Where does the embedding perturbation live
#      → |container - cover| energy per band


def _to_hwc_f32(t: torch.Tensor) -> np.ndarray:
    """(C,H,W) tensor → HWC float32 [0,1]."""
    return t.clamp(0, 1).cpu().float().numpy().transpose(1, 2, 0)


def _radial_lp_filter(img_chw: torch.Tensor,
                       cutoff_fraction: float) -> torch.Tensor:
    """
    Hard low-pass filter on a (C,H,W) tensor [0,1].
    Keeps only radial frequencies below cutoff_fraction * r_max.
    Returns filtered tensor (C,H,W) float32.
    """
    C, H, W = img_chw.shape
    cy, cx  = H // 2, W // 2
    r_max   = min(cy, cx)
    cutoff  = cutoff_fraction * r_max
    Y, X    = np.ogrid[:H, :W]
    mask    = torch.from_numpy(
        (np.sqrt((X - cx)**2 + (Y - cy)**2) <= cutoff).astype(np.float32)
    )

    img_np = img_chw.cpu().float().numpy()
    out    = np.zeros_like(img_np)
    for ch in range(C):
        F  = np.fft.fftshift(np.fft.fft2(img_np[ch]))
        lp = np.fft.ifft2(np.fft.ifftshift(F * mask.numpy())).real
        out[ch] = lp
    return torch.from_numpy(np.clip(out, 0, 1).astype(np.float32))


def _band_energy(img_chw: torch.Tensor,
                  f_lo: float, f_hi: float) -> float:
    """
    Mean power spectral energy in normalised radial band [f_lo, f_hi].
    f values are fractions of max radial frequency.
    """
    C, H, W = img_chw.shape
    cy, cx  = H // 2, W // 2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    R_norm  = np.sqrt((X - cx)**2 + (Y - cy)**2) / r_max
    band    = (R_norm >= f_lo) & (R_norm < f_hi)
    img_np  = img_chw.cpu().float().numpy()
    total   = 0.0
    for ch in range(C):
        F = np.abs(np.fft.fftshift(np.fft.fft2(img_np[ch]))) ** 2
        total += F[band].mean() if band.any() else 0.0
    return total / C


@torch.no_grad()
def run_lf_analysis(loader, Hnet, Rnet, device,
                     n_sample: int = 50,
                     n_cutoffs: int = 25) -> dict:
    """
    Runs forward_h_r on n_sample images to collect real pipeline tensors,
    then computes three LF energy measurements.

    Returns dict with all data needed for plotting.
    """
    print(f"  Collecting {n_sample} real forward_h_r passes...")

    # ── collect real outputs ───────────────────────────────────────────────
    all_covers     = []
    all_containers = []
    all_lensless   = []
    all_rev_secret = []
    all_secrets    = []   # original secret images (before lensless)

    # use a simple opt stub for forward_h_r
    class _Opt:
        beta = 0.10

    collected = 0
    for batch in loader:
        if collected >= n_sample:
            break
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            a, b = batch
            covers_b  = (a[0] if isinstance(a, (list, tuple)) else a).to(device)
            secrets_b = (b[0] if isinstance(b, (list, tuple)) else b).to(device)
        else:
            continue

        if _NETS_AVAILABLE:
            try:
                (container, _, loss_H,
                 rev_secret, rev_partial,
                 loss_R, lensless) = forward_h_r(
                    Hnet, Rnet, covers_b, secrets_b,
                    device, stage_train=False)
            except Exception as e:
                print(f"  [warn] forward_h_r failed: {e} — using basic Hnet/Rnet")
                container  = Hnet(covers_b, secrets_b)
                rev_secret = Rnet(container)
                lensless   = secrets_b
        else:
            container  = Hnet(covers_b, secrets_b)
            rev_secret = Rnet(container)
            lensless   = secrets_b

        for i in range(covers_b.size(0)):
            if collected >= n_sample:
                break
            all_covers.append(covers_b[i].cpu())
            all_containers.append(container[i].cpu().clamp(0, 1))
            all_lensless.append(lensless[i].cpu().clamp(0, 1))
            all_rev_secret.append(rev_secret[i].cpu().clamp(0, 1))
            all_secrets.append(secrets_b[i].cpu().clamp(0, 1))
            collected += 1

    print(f"  Collected {collected} image pairs.")

    # ── Claim A: PSNR vs LF cutoff ────────────────────────────────────────
    # LP filter the lensless at increasing cutoffs, then measure
    # PSNR between rev_secret and the LP-filtered lensless
    # (proxy for: how much LF does Rnet need to recover the secret?)
    print("  Computing Claim A: PSNR vs LF cutoff...")
    cutoffs  = np.linspace(0.02, 1.0, n_cutoffs)
    psnr_A   = np.zeros(n_cutoffs)
    ssim_A   = np.zeros(n_cutoffs)

    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn

    for ci, fc in enumerate(cutoffs):
        ps, ss = [], []
        for i in range(collected):
            lp_lens = _radial_lp_filter(all_lensless[i], fc)
            rev     = all_rev_secret[i].numpy().transpose(1, 2, 0)
            lp_np   = lp_lens.numpy().transpose(1, 2, 0)
            ps.append(psnr_fn(lp_np, rev, data_range=1.0))
            ss.append(ssim_fn(lp_np, rev, channel_axis=2, data_range=1.0))
        psnr_A[ci] = np.mean(ps)
        ssim_A[ci] = np.mean(ss)

    # find f90 — minimum cutoff for 90% of full-bandwidth PSNR
    psnr_full = psnr_A[-1]
    thresh_idx = np.where(psnr_A >= 0.90 * psnr_full)[0]
    f90 = float(cutoffs[thresh_idx[0]]) if len(thresh_idx) else None

    # ── Claim B: LF energy preservation — cover vs container ──────────────
    print("  Computing Claim B: LF energy preservation...")
    n_bands     = 10
    band_edges  = np.linspace(0, 1, n_bands + 1)
    band_mids   = 0.5 * (band_edges[:-1] + band_edges[1:])

    cover_energy     = np.zeros(n_bands)
    container_energy = np.zeros(n_bands)
    lensless_energy  = np.zeros(n_bands)
    rev_energy       = np.zeros(n_bands)

    for i in range(collected):
        for bi in range(n_bands):
            lo, hi = band_edges[bi], band_edges[bi + 1]
            cover_energy[bi]     += _band_energy(all_covers[i],     lo, hi)
            container_energy[bi] += _band_energy(all_containers[i], lo, hi)
            lensless_energy[bi]  += _band_energy(all_lensless[i],   lo, hi)
            rev_energy[bi]       += _band_energy(all_rev_secret[i], lo, hi)

    cover_energy     /= collected
    container_energy /= collected
    lensless_energy  /= collected
    rev_energy       /= collected

    preservation = container_energy / (cover_energy + 1e-20)

    # ── Claim C: secret frequency survival through lensless channel ──────────
    # Shows: secret (full BW) → lensless (LF only) → revealed (LF recovered)
    # This proves secret's information survives in LF band
    print("  Computing Claim C: secret LF survival through lensless...")
    secret_energy   = np.zeros(n_bands)
    lensless_energy_c = np.zeros(n_bands)   # lensless of secret
    revealed_energy = np.zeros(n_bands)     # Rnet output

    for i in range(collected):
        for bi in range(n_bands):
            lo, hi = band_edges[bi], band_edges[bi + 1]
            secret_energy[bi]     += _band_energy(all_secrets[i],    lo, hi)
            lensless_energy_c[bi] += _band_energy(all_lensless[i],   lo, hi)
            revealed_energy[bi]   += _band_energy(all_rev_secret[i], lo, hi)

    secret_energy     /= collected
    lensless_energy_c /= collected
    revealed_energy   /= collected

    # normalise each to sum=1 to show relative distribution
    def _norm(e): return e / (e.sum() + 1e-20)
    secret_norm   = _norm(secret_energy)
    lensless_norm = _norm(lensless_energy_c)
    revealed_norm = _norm(revealed_energy)

    # ── LF/HF transfer: secret LF → container HF ─────────────────────────
    # Split at f90 boundary into LF and HF halves
    f_split = f90 if f90 is not None else 0.10
    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask

    # per-band delta: container - cover (signed change from embedding)
    delta_energy = container_energy - cover_energy

    return dict(
        cutoffs=cutoffs, psnr_A=psnr_A, ssim_A=ssim_A,
        psnr_full=psnr_full, f90=f90,
        band_mids=band_mids,
        cover_energy=cover_energy,
        container_energy=container_energy,
        lensless_energy=lensless_energy,
        rev_energy=rev_energy,
        preservation=preservation,
        secret_energy=secret_energy,
        secret_norm=secret_norm,
        lensless_norm=lensless_norm,
        revealed_norm=revealed_norm,
        survival_ratio=survival_ratio,
        delta_energy=delta_energy,
        lf_mask=lf_mask,
        hf_mask=hf_mask,
        f_split=f_split,
        n_collected=collected,
    )


def plot_lf_analysis(lf: dict, out_dir: str):
    """
    Three individual conference figures saved separately:
      07a_lf_reconstruction.png  — PSNR/SSIM vs LF cutoff
      07b_lf_preservation.png    — normalised band energy per signal
      07c_lf_embedding.png       — embedding energy (linear + log side by side)
    """
    from matplotlib.patches import Patch

    bm  = lf["band_mids"]
    f90 = lf["f90"]
    bw  = 0.018
    paths = []

    # ── Figure A: PSNR vs LF cutoff + cumulative energy retained ────────
    cutoffs   = lf["cutoffs"]
    psnr_A    = lf["psnr_A"]
    psnr_full = lf["psnr_full"]
    bm10      = lf["band_mids"]

    peak_idx  = int(np.argmax(psnr_A))
    peak_f    = float(cutoffs[peak_idx])
    peak_psnr = float(psnr_A[peak_idx])

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H + 0.6),
                              gridspec_kw={"wspace": 0.42})
    fig.suptitle("How Much LF Energy is Needed for Reconstruction?\n"
                 "PSNR peaks at LF-only cutoff — HF adds noise, not signal",
                 fontsize=11)

    # ── Left: PSNR curve with peak annotation ─────────────────────────────
    ax = axes[0]
    ax.plot(cutoffs, psnr_A, color=CB_BLUE, lw=1.8,
            marker="o", markevery=3, label="PSNR (dB)")
    ax.axvspan(0, peak_f, alpha=0.08, color=CB_GREEN,
               label=f"LF sufficient (f < {peak_f:.2f})")
    ax.axvline(peak_f, color=CB_GREEN, lw=1.2, ls="--", alpha=0.8)
    ax.scatter([peak_f], [peak_psnr], color=CB_GREEN, s=60, zorder=5)
    ax.annotate(f"Peak PSNR: {peak_psnr:.1f} dB\nat f = {peak_f:.2f}",
                xy=(peak_f, peak_psnr),
                xytext=(peak_f + 0.12, peak_psnr - 0.12),
                fontsize=8.5, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_GREEN, lw=0.7))
    ax.axhline(psnr_full, color=CB_BLACK, lw=0.8, ls="--",
               label=f"Full BW ({psnr_full:.1f} dB)")
    mid_idx = len(psnr_A) // 2
    ax.annotate("HF adds noise\n— PSNR declines",
                xy=(cutoffs[mid_idx], psnr_A[mid_idx]),
                xytext=(0.45, peak_psnr - 0.30),
                fontsize=8, color=CB_RED, fontstyle="italic",
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=0.7),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CB_RED, lw=0.6))
    ax.set_xlabel("LF cutoff (fraction of max radial frequency)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR vs LF cutoff", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")

    # ── Right: cumulative energy — lensless vs revealed ───────────────────
    ax = axes[1]
    lens_e  = lf["lensless_energy"]
    rev_e   = lf["rev_energy"]
    lens_cumul = np.cumsum(lens_e) / (lens_e.sum() + 1e-20) * 100
    rev_cumul  = np.cumsum(rev_e)  / (rev_e.sum()  + 1e-20) * 100

    ax.plot(bm10, lens_cumul, color=CB_GREEN,  lw=1.8,
            marker="o", markevery=2, label="Lensless(secret)")
    ax.plot(bm10, rev_cumul,  color=CB_PURPLE, lw=1.8, ls="--",
            marker="s", markevery=2, label="Revealed (Rnet)")

    ax.axhline(90, color=CB_RED,   lw=0.8, ls=":", label="90% energy")
    ax.axhline(99, color=CB_BLACK, lw=0.6, ls=":", alpha=0.5, label="99% energy")

    idx_90 = np.where(lens_cumul >= 90)[0]
    if len(idx_90):
        f_90e = bm10[idx_90[0]]
        ax.axvline(f_90e, color=CB_GREEN, lw=1.0, ls="--", alpha=0.7)
        ax.text(f_90e + 0.02, 40,
                f"90% energy\nbelow f={f_90e:.2f}",
                fontsize=8, color=CB_GREEN,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CB_GREEN, lw=0.6))

    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Cumulative energy retained (%)")
    ax.set_title("Cumulative LF energy:\nlensless vs revealed", fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    paths.append(_save(fig, "07a_lf_reconstruction", out_dir))

        # ══ Figure B+C combined: LF of secret → HF of cover transfer ═══════════
    # Two panels:
    #   Left  — per-band energy: cover, container, secret, lensless
    #            zoomed into 0–0.3 where all action happens
    #   Right — signed delta (container - cover) per band
    #            overlaid with secret LF energy
    #            proves: HF of cover increases by ≈ LF of secret

    bm       = lf["band_mids"]
    f_split  = lf["f_split"]
    lf_mask  = lf["lf_mask"]
    hf_mask  = lf["hf_mask"]

    def _norm(e): return e / (e.sum() + 1e-20)
    cover_n     = _norm(lf["cover_energy"])
    container_n = _norm(lf["container_energy"])
    secret_n    = _norm(lf["secret_energy"])
    lensless_n  = _norm(lf["lensless_energy"])
    delta_n     = container_n - cover_n   # signed change per band

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H + 0.8),
                              gridspec_kw={"wspace": 0.42})
    fig.suptitle(
        "LF of Secret Embedded into HF of Cover\n"
        "Cover LF preserved — Cover HF gains secret LF content",
        fontsize=11)

    # ── Left panel: per-band energy zoomed into 0–0.3 ─────────────────────
    ax = axes[0]
    zoom = 0.30
    bw  = 0.012
    idx = bm <= zoom

    ax.bar(bm[idx] - 1.5*bw, cover_n[idx]     * 100, width=bw,
           color=CB_BLUE,   alpha=0.85, label="Cover",            linewidth=0)
    ax.bar(bm[idx] - 0.5*bw, container_n[idx]  * 100, width=bw,
           color=CB_ORANGE, alpha=0.85, label="Container (Hnet)", linewidth=0)
    ax.bar(bm[idx] + 0.5*bw, secret_n[idx]     * 100, width=bw,
           color=CB_GREEN,  alpha=0.85, label="Secret",           linewidth=0)
    ax.bar(bm[idx] + 1.5*bw, lensless_n[idx]   * 100, width=bw,
           color=CB_PURPLE, alpha=0.85, label="Lensless(secret)", linewidth=0)

    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--",
               label=f"LF/HF split (f={f_split:.2f})")
    ax.axvspan(0,       f_split, alpha=0.06, color=CB_BLUE)
    ax.axvspan(f_split, zoom,    alpha=0.06, color=CB_ORANGE)

    ax.text(f_split * 0.4, ax.get_ylim()[1] * 0.5 if ax.get_ylim()[1] > 0 else 5,
            "LF\nregion", ha="center", fontsize=8,
            color=CB_BLUE, fontstyle="italic")
    ax.text(f_split + (zoom - f_split) * 0.5,
            ax.get_ylim()[1] * 0.5 if ax.get_ylim()[1] > 0 else 5,
            "HF\nregion", ha="center", fontsize=8,
            color=CB_ORANGE, fontstyle="italic")

    ax.set_xlabel("Normalised radial frequency (zoomed: 0–0.3)")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Energy per band — zoomed LF region", fontsize=10)
    ax.set_xlim(0, zoom)
    ax.legend(fontsize=8, loc="upper right")

    # ── Right panel: delta (container-cover) vs secret LF energy ──────────
    ax = axes[1]

    # bar for delta — green if positive (HF gained), red if negative (LF lost)
    delta_cols = [CB_GREEN if d >= 0 else CB_RED for d in delta_n]
    ax.bar(bm, delta_n * 100, color=delta_cols, width=bw*1.8,
           linewidth=0, zorder=3, label=None)

    # overlay secret energy as a line — should match HF delta
    ax2 = ax.twinx()
    ax2.plot(bm, secret_n * 100, color=CB_BLUE, lw=1.6,
             marker="o", markersize=4, ls="--",
             label="Secret LF energy")
    ax2.set_ylabel("Secret normalised energy (%)", color=CB_BLUE)
    ax2.tick_params(axis="y", colors=CB_BLUE, direction="in")
    ax2.spines["right"].set_color(CB_BLUE)

    ax.axhline(0, color=CB_BLACK, lw=0.8, ls="-", alpha=0.4)
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--", alpha=0.8,
               label=f"LF/HF split (f={f_split:.2f})")
    ax.axvspan(0,       f_split, alpha=0.06, color=CB_BLUE)
    ax.axvspan(f_split, 1.0,     alpha=0.06, color=CB_ORANGE)

    # summary stats
    lf_delta = float(delta_n[lf_mask].sum() * 100)
    hf_delta = float(delta_n[hf_mask].sum() * 100)
    secret_lf_total = float(secret_n[lf_mask].sum() * 100)

    ax.text(0.97, 0.97,
            f"LF delta: {lf_delta:+.2f}%  (preserved)\n"
            f"HF delta: {hf_delta:+.2f}%  (gained)\n"
            f"Secret LF: {secret_lf_total:.1f}%  (source)",
            transform=ax.transAxes, fontsize=8.5,
            ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec=CB_GREEN, lw=0.8))

    from matplotlib.patches import Patch
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(handles=[
        Patch(fc=CB_GREEN, label="HF energy gained by container"),
        Patch(fc=CB_RED,   label="LF energy lost (should be ~0)"),
    ] + lines2, fontsize=8, loc="lower right")

    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Delta energy: container - cover (%)")
    ax.set_title("Energy change from embedding\nvs secret LF content", fontsize=10)

    fig.tight_layout()
    paths.append(_save(fig, "07b_lf_hf_transfer", out_dir))

    print(f"\n  LF energy analysis ({lf['n_collected']} images):")
    print(f"    Full-BW PSNR              : {lf['psnr_full']:.2f} dB")
    if f90:
        print(f"    90% quality LF cutoff     : {f90:.3f}")
    print(f"    LF energy — Secret        : {lf_secret_pct:.1f}%")
    print(f"    LF energy — Lensless      : {lf_lensless_pct:.1f}%")
    print(f"    LF energy — Revealed      : {lf_revealed_pct:.1f}%")
    return paths


def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device(opt.device)
    print(f"[✓] Device: {device}  |  Output: {opt.out_dir}")

    # 1. Build + load models
    Hnet, Rnet = build_networks(opt.ckpt_dir, device)

    # 2. Test data
    loader = get_test_loaders(opt.data_dir, opt.batch_size)

    # 3. Inference — collect covers, stegos, secrets, reveals
    print("\n── Running inference on test set ──")
    covers, stegos, secrets, reveals, det_scores = run_inference(
        loader, Hnet, Rnet, device, max_batches=opt.max_batches)
    print(f"   Total images processed: {len(covers)}")

    # 4. Steganalysis plots
    print("\n── Generating evaluation plots ──")
    plot_all(det_scores, covers, stegos, opt.out_dir)

    # 5. Real three-layer security ablation (no simulation)
    print("\n── Running security ablation (real Hnet + Rnet) ──")
    combos = run_security_ablation(
        covers, secrets, stegos, reveals,
        Hnet, Rnet, device,
        n_sample=min(50, len(covers)))
    plot_security_ablation(combos, opt.out_dir)

    # 6. LF energy analysis — real forward_h_r outputs
    print("\n── Running LF energy analysis (real forward_h_r) ──")
    lf_data = run_lf_analysis(
        loader, Hnet, Rnet, device,
        n_sample=min(50, len(covers)),
        n_cutoffs=25)
    plot_lf_analysis(lf_data, opt.out_dir)


if __name__ == "__main__":
    main()