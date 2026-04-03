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
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.fft import fft2, fftshift
from scipy.special import kl_div
from scipy.spatial.distance import jensenshannon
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
                                          "g018_Apr_02_2026_12-15-54_AM_test/checkPoints")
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
# KL / JS divergence
# ══════════════════════════════════════════════
def pixel_histogram(images: list, bins: int = 256) -> np.ndarray:
    """Normalised pixel-value histogram from a list of (C,H,W) tensors."""
    pixels = np.concatenate([img.numpy().flatten() for img in images])
    hist, _ = np.histogram(pixels, bins=bins, range=(0.0, 1.0), density=True)
    hist = hist / hist.sum()
    return hist.astype(np.float64)


def simulate_lsb(covers: list) -> list:
    """Simulate LSB embedding by flipping the LSB of the 8-bit representation."""
    out = []
    for c in covers:
        arr = (c.clamp(0, 1).numpy() * 255).astype(np.uint8)
        arr = (arr & 0xFE) | np.random.randint(0, 2, arr.shape, dtype=np.uint8)
        out.append(torch.from_numpy(arr.astype(np.float32) / 255.0))
    return out


def simulate_dct(covers: list, strength: float = 0.03) -> list:
    """Simulate DCT-domain embedding via small mid-frequency perturbation."""
    out = []
    for c in covers:
        p = c.numpy().astype(np.float64)
        for ch in range(3):
            block = p[ch]
            D = dct2(block)
            # perturb mid-freq band
            D[8:24, 8:24] += np.random.randn(16, 16) * strength
            from scipy.fft import idctn
            p[ch] = idctn(D, type=2, norm="ortho")
        out.append(torch.from_numpy(p.astype(np.float32)).clamp(0, 1))
    return out


def build_divergence_table(covers, stegos_swin):
    """Compute KL and JS divergences between cover histogram and each method."""
    eps = 1e-12
    h_cover = pixel_histogram(covers)
    lsb_stegos  = simulate_lsb(covers)
    dct_stegos  = simulate_dct(covers)

    rows = {}
    for name, imgs in [("LSB", lsb_stegos), ("DCT-sim", dct_stegos), ("Swin (ours)", stegos_swin)]:
        h = pixel_histogram(imgs)
        h  = np.maximum(h, eps);  h_c = np.maximum(h_cover, eps)
        kl = float(np.sum(kl_div(h_c, h)))           # scipy kl_div = p*log(p/q)-p+q
        js = float(jensenshannon(h_c, h, base=2))
        rows[name] = {"KL (cover→stego)": round(kl, 6), "JS divergence": round(js, 6)}
    return rows


# ══════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════
PALETTE = {
    "cover":      "#4C72B0",
    "stego":      "#DD8452",
    "lsb":        "#55A868",
    "dct":        "#C44E52",
    "swin":       "#8172B2",
    "fft_cover":  "#2C7BB6",
    "fft_stego":  "#D7191C",
    "dct_cover":  "#1A9641",
    "dct_stego":  "#FDAE61",
}

def plot_all(det_scores, covers, stegos, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # ── synthetic ROC labels: cover=0, stego=1 ────────────────────────────
    y_true  = np.array([0] * len(det_scores["cover"]) + [1] * len(det_scores["stego"]))
    y_score = np.array(det_scores["cover"] + det_scores["stego"])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    # ── frequency domain ──────────────────────────────────────────────────
    n_sample = min(64, len(covers))
    dct_cover_mean = np.zeros(64)
    dct_stego_mean = np.zeros(64)
    fft_cover_mean = np.zeros(64)
    fft_stego_mean = np.zeros(64)

    for c, s in zip(covers[:n_sample], stegos[:n_sample]):
        gc, gs = _to_gray_np(c), _to_gray_np(s)
        dc = np.abs(dct2(gc)).flatten()
        ds = np.abs(dct2(gs)).flatten()
        # bin DCT magnitudes (log scale)
        bins = np.logspace(0, np.log10(dc.size), 65)
        dc_h, _ = np.histogram(dc, bins=bins);  dc_h = dc_h / dc_h.sum()
        ds_h, _ = np.histogram(ds, bins=bins);  ds_h = ds_h / ds_h.sum()
        dct_cover_mean += dc_h
        dct_stego_mean += ds_h
        fft_cover_mean += fft_energy(gc)
        fft_stego_mean += fft_energy(gs)

    dct_cover_mean /= n_sample;  dct_stego_mean /= n_sample
    fft_cover_mean /= n_sample;  fft_stego_mean /= n_sample

    # ── KL / JS table ─────────────────────────────────────────────────────
    div_table = build_divergence_table(covers[:n_sample], stegos[:n_sample])

    # ══════════════ Figure ════════════════════════════════════════════════
    fig = plt.figure(figsize=(18, 14), facecolor="white")
    gs_outer = gridspec.GridSpec(2, 2, figure=fig,
                                 hspace=0.42, wspace=0.35,
                                 left=0.07, right=0.97,
                                 top=0.93, bottom=0.08)

    # ── 1. ROC / AUC ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs_outer[0, 0])
    ax1.plot(fpr, tpr, color=PALETTE["swin"], lw=2.5,
             label=f"Swin stego  (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random guess")
    ax1.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["swin"])
    ax1.set_xlim([-0.01, 1.01]);  ax1.set_ylim([-0.01, 1.05])
    ax1.set_xlabel("False positive rate", fontsize=11)
    ax1.set_ylabel("True positive rate",  fontsize=11)
    ax1.set_title("ROC curve – steganalyzer", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10);  ax1.grid(True, alpha=0.3)
    ax1.text(0.62, 0.12, f"AUC = {roc_auc:.4f}",
             transform=ax1.transAxes, fontsize=14, color=PALETTE["swin"],
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0EFFF", edgecolor=PALETTE["swin"]))

    # ── 2. Detection-score histogram ───────────────────────────────────────
    ax2 = fig.add_subplot(gs_outer[0, 1])
    sc_c = np.array(det_scores["cover"])
    sc_s = np.array(det_scores["stego"])
    bins = np.linspace(min(sc_c.min(), sc_s.min()),
                       max(sc_c.max(), sc_s.max()), 40)
    ax2.hist(sc_c, bins=bins, alpha=0.65, color=PALETTE["cover"],
             label=f"Cover  (μ={sc_c.mean():.4f})", density=True)
    ax2.hist(sc_s, bins=bins, alpha=0.65, color=PALETTE["stego"],
             label=f"Stego  (μ={sc_s.mean():.4f})", density=True)
    ax2.set_xlabel("Detection score", fontsize=11)
    ax2.set_ylabel("Density",         fontsize=11)
    ax2.set_title("Detection score distribution", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10);  ax2.grid(True, alpha=0.3)

    # ── 3a. DCT coefficient comparison ─────────────────────────────────────
    ax3a = fig.add_subplot(gs_outer[1, 0])
    x_dct = np.arange(64)
    ax3a.bar(x_dct - 0.2, dct_cover_mean, width=0.4,
             color=PALETTE["dct_cover"], alpha=0.8, label="Cover")
    ax3a.bar(x_dct + 0.2, dct_stego_mean, width=0.4,
             color=PALETTE["dct_stego"], alpha=0.8, label="Stego")
    ax3a.set_xlabel("DCT magnitude bin (log-spaced)", fontsize=11)
    ax3a.set_ylabel("Normalised frequency", fontsize=11)
    ax3a.set_title("DCT coefficient distribution", fontsize=13, fontweight="bold")
    ax3a.legend(fontsize=10);  ax3a.grid(True, alpha=0.3, axis="y")

    # ── 3b. FFT radial energy ───────────────────────────────────────────────
    ax3b = fig.add_subplot(gs_outer[1, 1])
    freq_bins = np.arange(64)
    ax3b.plot(freq_bins, np.log1p(fft_cover_mean),
              color=PALETTE["fft_cover"], lw=2.0, label="Cover")
    ax3b.plot(freq_bins, np.log1p(fft_stego_mean),
              color=PALETTE["fft_stego"], lw=2.0, ls="--", label="Stego")
    ax3b.fill_between(freq_bins,
                      np.log1p(fft_cover_mean), np.log1p(fft_stego_mean),
                      alpha=0.15, color="gray")
    ax3b.set_xlabel("Radial frequency bin", fontsize=11)
    ax3b.set_ylabel("log(1 + mean power)", fontsize=11)
    ax3b.set_title("FFT radial energy spectrum", fontsize=13, fontweight="bold")
    ax3b.legend(fontsize=10);  ax3b.grid(True, alpha=0.3)

    fig.suptitle("Steganalysis evaluation – test set (cover / container pairs)",
                 fontsize=15, fontweight="bold", y=0.985)

    plot_path = os.path.join(out_dir, "steg_eval_plots.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Main figure saved → {plot_path}")

    # ── 4. KL / JS divergence table (separate figure) ─────────────────────
    fig2, ax_t = plt.subplots(figsize=(8, 2.8), facecolor="white")
    ax_t.axis("off")

    col_labels = ["Method", "KL (cover→stego)", "JS divergence"]
    rows_data  = [[m, f"{v['KL (cover→stego)']:.6f}", f"{v['JS divergence']:.6f}"]
                  for m, v in div_table.items()]
    colors_row = [["#EEF2FF", "#EEF2FF", "#EEF2FF"],
                  ["#FFF3E0", "#FFF3E0", "#FFF3E0"],
                  ["#E8F5E9", "#E8F5E9", "#E8F5E9"]]

    tbl = ax_t.table(cellText=rows_data, colLabels=col_labels,
                     cellColours=colors_row,
                     loc="center", cellLoc="center")
    tbl.auto_set_font_size(False);  tbl.set_fontsize(12)
    tbl.scale(1.6, 2.0)
    ax_t.set_title("KL / JS divergence – cover vs stego histograms",
                   fontsize=13, fontweight="bold", pad=12)

    tbl_path = os.path.join(out_dir, "kl_js_divergence_table.png")
    fig2.savefig(tbl_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"[✓] Divergence table saved → {tbl_path}")

    # ── print summary to stdout ────────────────────────────────────────────
    print("\n" + "="*54)
    print(f"  AUC (steganalyzer)        : {roc_auc:.4f}")
    print(f"  Cover score  μ ± σ        : {sc_c.mean():.5f} ± {sc_c.std():.5f}")
    print(f"  Stego score  μ ± σ        : {sc_s.mean():.5f} ± {sc_s.std():.5f}")
    print(f"  N images evaluated        : {len(covers)}")
    print("-"*54)
    print(f"  {'Method':<20} {'KL':>12}  {'JS':>12}")
    for m, v in div_table.items():
        print(f"  {m:<20} {v['KL (cover→stego)']:>12.6f}  {v['JS divergence']:>12.6f}")
    print("="*54 + "\n")

    return plot_path, tbl_path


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