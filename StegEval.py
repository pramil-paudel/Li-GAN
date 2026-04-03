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
    from stego.HidingNetworkNew128 import SwinHidingNet6Ch_Secret128
    from stego.SwinRevealNew128 import RevealNet128
    from stego_run import load_folders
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
                                          "g017_Mar_31_2026_03-05-32_PM_test/checkPoints")
    p.add_argument("--data_dir",  default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--out_dir",   default="./eval_output")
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
# Entry point
# ══════════════════════════════════════════════
def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device(opt.device)
    print(f"[✓] Device: {device}  |  Output: {opt.out_dir}")

    # 1. Build + load models
    Hnet, Rnet = build_networks(opt.ckpt_dir, device)

    # 2. Test data
    loader = get_test_loaders(opt.data_dir, opt.batch_size)

    # 3. Inference
    print("\n── Running inference on test set ──")
    covers, stegos, secrets, reveals, det_scores = run_inference(
        loader, Hnet, Rnet, device, max_batches=opt.max_batches)
    print(f"   Total images processed: {len(covers)}")

    # 4. Plots + table
    print("\n── Generating evaluation plots ──")
    plot_all(det_scores, covers, stegos, opt.out_dir)


if __name__ == "__main__":
    main()