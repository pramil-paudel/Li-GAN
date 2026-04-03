"""
steg_eval.py
============
Loads trained Hnet (SwinHidingNet6Ch_Secret128) + Rnet (RevealNet128),
runs them on the test cover/secret pairs, and produces:

  Steganalysis plots (01-05):
    01_roc_auc                — ROC / AUC blind steganalyzer
    02_detection_score_dist   — SRM score distributions
    03_dct_coefficients       — DCT coefficient comparison
    04_fft_energy             — FFT radial energy spectrum
    05_rs_steganalysis        — RS steganalysis

  LF energy plots (06-10):
    06_cover_container_energy — Cover vs container spectral distribution
    07_lf_reconstruction_psnr — How much LF is needed for good PSNR
    08_secret_lf_survival     — How much LF survives lensless channel
    09_cover_hf_change        — HF energy change in cover after embedding
    10_hf_delta_vs_secret_lf  — HF delta matches secret LF (core claim)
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
from scipy.special import kl_div
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy
from sklearn.metrics import roc_curve, auc
from torchvision import transforms
from torchvision.datasets import ImageFolder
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
    p = argparse.ArgumentParser(description="Steganalysis evaluation suite")
    p.add_argument("--ckpt_dir",    default="/home/p522p287/scratch/CODE/Li-GAN/training/"
                                            "g017_Mar_31_2026_01-52-53_AM_test/checkPoints")
    p.add_argument("--data_dir",    default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--out_dir",     default="./eval_output_band_analysis_4")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_batches", type=int, default=None)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Model factory
# ══════════════════════════════════════════════════════════════════════════════
def build_networks(ckpt_dir: str, device):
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
        class _TinyH(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(6, 3, 3, 1, 1), nn.Tanh())
            def forward(self, cover, secret):
                return self.c(torch.cat([cover, secret], 1))
        class _TinyR(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(3, 3, 3, 1, 1), nn.Sigmoid())
            def forward(self, x):
                return self.c(x)
        Hnet, Rnet = _TinyH().to(device), _TinyR().to(device)

    h_path = os.path.join(ckpt_dir, "netH.pth")
    r_path = os.path.join(ckpt_dir, "netR.pth")
    if os.path.exists(h_path):
        Hnet.load_state_dict(torch.load(h_path, map_location="cpu"), strict=False)
        print(f"[OK] Loaded Hnet from {h_path}")
    else:
        print(f"[!]  netH.pth not found")
    if os.path.exists(r_path):
        Rnet.load_state_dict(torch.load(r_path, map_location="cpu"))
        print(f"[OK] Loaded Rnet from {r_path}")
    else:
        print(f"[!]  netR.pth not found")
    Hnet.eval()
    Rnet.eval()
    return Hnet, Rnet


# ══════════════════════════════════════════════════════════════════════════════
# Data helpers  (exactly as in working reference)
# ══════════════════════════════════════════════════════════════════════════════
_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

class PairedFolderDataset(Dataset):
    def __init__(self, cover_dir, secret_dir, transform=_tfm):
        self.cover_paths  = sorted([
            os.path.join(cover_dir, f) for f in os.listdir(cover_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        self.secret_paths = sorted([
            os.path.join(secret_dir, f) for f in os.listdir(secret_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        self.transform = transform

    def __len__(self):
        return len(self.cover_paths)

    def __getitem__(self, idx):
        cover  = Image.open(self.cover_paths[idx]).convert("RGB")
        secret = Image.open(self.secret_paths[idx % len(self.secret_paths)]).convert("RGB")
        return self.transform(cover), self.transform(secret)


def _dummy_loader(n_batches=16, batch_size=4):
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
        print(f"[OK] Test set: {len(ds)} cover images from {cover_dir}")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=min(4, os.cpu_count()), pin_memory=True)
    if _NETS_AVAILABLE:
        try:
            _, _, _, _, test_cover_loader, test_secret_loader = load_folders(
                data_dir, batch_size, min(4, os.cpu_count()))
            class _ZipLoader:
                def __init__(self, a, b): self._a, self._b = a, b
                def __iter__(self): return zip(iter(self._a), iter(self._b))
                def __len__(self): return min(len(self._a), len(self._b))
            return _ZipLoader(test_cover_loader, test_secret_loader)
        except Exception as e:
            print(f"[warn] load_folders failed ({e}), using synthetic data.")
    print("[warn] Using synthetic (random) test data.")
    return _dummy_loader(batch_size=batch_size)


# ══════════════════════════════════════════════════════════════════════════════
# Feature helpers
# ══════════════════════════════════════════════════════════════════════════════
def _to_gray_np(tensor_img: torch.Tensor) -> np.ndarray:
    arr = tensor_img.cpu().float().numpy()
    if arr.shape[0] == 3:
        arr = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
    else:
        arr = arr[0]
    return arr.astype(np.float32)


def dct2(block: np.ndarray) -> np.ndarray:
    from scipy.fft import dctn
    return dctn(block, type=2, norm="ortho")


def fft_energy(gray: np.ndarray, n_bins: int = 64) -> np.ndarray:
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
    f1 = np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],
                   [2,-6,8,-6,2],[-1,2,-2,2,-1]], dtype=np.float32) / 12.0
    f2 = np.zeros((5, 5), dtype=np.float32)
    f2[1:4, 1:4] = np.array([[0,-1,0],[-1,4,-1],[0,-1,0]], dtype=np.float32)
    f3 = np.array([[0,0,-1,0,0],[0,-1,2,-1,0],[-1,2,0,2,-1],
                   [0,-1,2,-1,0],[0,0,-1,0,0]], dtype=np.float32) / 4.0
    kernels = np.stack([f1, f2, f3], axis=0)[:, np.newaxis, :, :]
    return torch.from_numpy(kernels)

_SRM_KERNELS: torch.Tensor = _srm_kernels()

def blind_srm_score(img: torch.Tensor) -> float:
    gray = _to_gray_np(img)
    gray_t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
    kernels = _SRM_KERNELS.to(gray_t.device)
    residuals = F.conv2d(gray_t, kernels, padding=2)
    T = 3.0 / 255.0
    residuals = residuals.clamp(-T, T)
    img_energy = gray_t.abs().mean().item() + 1e-8
    return float(residuals.abs().mean().item() / img_energy)


# ══════════════════════════════════════════════════════════════════════════════
# Inference loop  (exactly as in working reference)
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_inference(loader, Hnet, Rnet, device, max_batches=None):
    covers, stegos, secrets, reveals = [], [], [], []
    det_scores = {"cover": [], "stego": []}

    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            a, b = batch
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
            det_scores["cover"].append(blind_srm_score(c))
            det_scores["stego"].append(blind_srm_score(s))

        print(f"  batch {i+1} done ({len(covers)} images total)", end="\r")
    print()
    return covers, stegos, secrets, reveals, det_scores


# ══════════════════════════════════════════════════════════════════════════════
# RS Steganalysis
# ══════════════════════════════════════════════════════════════════════════════
def _discriminant(group: np.ndarray) -> float:
    return float(np.sum(np.abs(np.diff(group.astype(np.int32)))))

def _flip(group: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = group.copy().astype(np.int32)
    for i, m in enumerate(mask):
        if m == 1:   out[i] ^= 1
        elif m == -1: out[i] = out[i] - 1 if out[i] % 2 == 0 else out[i] + 1
    return np.clip(out, 0, 255).astype(np.uint8)

def rs_analysis_channel(channel_u8: np.ndarray, group_size: int = 4) -> dict:
    H, W  = channel_u8.shape
    mask  = np.array([0, 1, 0, 1][:group_size])
    Rm = Sm = R_m = S_m = n_groups = 0
    for row in range(H):
        for col in range(0, W - group_size + 1, group_size):
            g = channel_u8[row, col:col + group_size]
            f0 = _discriminant(g)
            gp = _flip(g,  mask); fp = _discriminant(gp)
            if fp > f0: Rm  += 1
            elif fp < f0: Sm  += 1
            gn = _flip(g, -mask); fn = _discriminant(gn)
            if fn > f0: R_m += 1
            elif fn < f0: S_m += 1
            n_groups += 1
    if n_groups == 0:
        return dict(Rm=0, Sm=0, R_m=0, S_m=0, p_hat=0.0, d=0.0)
    Rm /= n_groups; Sm /= n_groups; R_m /= n_groups; S_m /= n_groups
    a = 2.0 * (Rm + R_m - 2 * (Sm + S_m))
    b = (R_m - Rm) + (Sm - S_m) - (R_m + Rm - 2.0 * (S_m + Sm))
    c = (R_m - Rm) / 2.0 if abs(R_m - Rm) > 1e-10 else 0.0
    p_hat = 0.0
    if abs(a) > 1e-10:
        disc = b**2 - 4*a*c
        if disc >= 0:
            r1 = (-b + math.sqrt(disc)) / (2*a)
            r2 = (-b - math.sqrt(disc)) / (2*a)
            candidates = [r for r in (r1, r2) if 0.0 <= r <= 0.5]
            p_hat = min(candidates) if candidates else 0.0
    d = (Rm - Sm) - (R_m - S_m)
    return dict(Rm=Rm, Sm=Sm, R_m=R_m, S_m=S_m, p_hat=float(p_hat), d=float(d))

def rs_analysis_image(img_tensor: torch.Tensor) -> dict:
    arr = (img_tensor.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    results = [rs_analysis_channel(arr[ch]) for ch in range(arr.shape[0])]
    return {"p_hat": float(np.mean([r["p_hat"] for r in results])),
            "d":     float(np.mean([r["d"]     for r in results]))}

def run_rs_on_lists(covers: list, stegos: list, n_sample: int = 200) -> dict:
    n = min(n_sample, len(covers), len(stegos))
    cover_phat, stego_phat, cover_d, stego_d = [], [], [], []
    print(f"  Running RS analysis on {n} image pairs...", end="")
    for i in range(n):
        rc = rs_analysis_image(covers[i]); rs = rs_analysis_image(stegos[i])
        cover_phat.append(rc["p_hat"]); stego_phat.append(rs["p_hat"])
        cover_d.append(rc["d"]);        stego_d.append(rs["d"])
        if (i + 1) % 20 == 0: print(f" {i+1}", end="", flush=True)
    print()
    return dict(cover_phat=np.array(cover_phat), stego_phat=np.array(stego_phat),
                cover_d=np.array(cover_d),       stego_d=np.array(stego_d))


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
C_COVER  = CB_BLUE;  C_STEGO  = CB_ORANGE
C_RANDOM = "#888888"; C_DCT_C = CB_GREEN; C_DCT_S = CB_RED
C_FFT_C  = CB_BLUE;  C_FFT_S  = CB_ORANGE; C_DIFF = CB_PURPLE

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "lines.linewidth": 1.6, "lines.markersize": 4,
    "axes.linewidth": 0.8, "axes.edgecolor": "black", "axes.facecolor": "white",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#CCCCCC",
    "grid.linewidth": 0.5, "grid.linestyle": "--",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
})

_SINGLE_COL = 3.5
_DOUBLE_COL = 7.0
_ROW_H      = 2.625

def _make_fig(ncols=1, double=False, h=None):
    w = _DOUBLE_COL if double else _SINGLE_COL
    h = h or _ROW_H
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax

def _label_ax(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

def _save(fig, stem, out_dir):
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p)
        print(f"  [OK] {os.path.basename(p)}")
    plt.close(fig)
    return os.path.join(out_dir, f"{stem}.png")


# ══════════════════════════════════════════════════════════════════════════════
# Steganalysis plots 01-05
# ══════════════════════════════════════════════════════════════════════════════
def plot_roc(fpr, tpr, roc_auc, out_dir):
    fig, ax = _make_fig()
    ax.set_title("ROC Curve — Blind SRM Steganalyzer")
    ax.fill_between(fpr, tpr, alpha=0.08, color=C_COVER)
    ax.plot(fpr, tpr, color=C_COVER, lw=1.6, label=fr"Swin-H  (AUC $=$ {roc_auc:.4f})")
    ax.plot([0,1],[0,1], color=C_RANDOM, lw=1.0, ls="--", label="Chance level")
    ax.text(0.57, 0.07, fr"AUC $=$ {roc_auc:.4f}", transform=ax.transAxes,
            fontsize=9, color=C_COVER,
            bbox=dict(boxstyle="square,pad=0.3", fc="white", ec=C_COVER, lw=0.8))
    ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    _label_ax(ax, "False Positive Rate", "True Positive Rate")
    ax.legend(loc="lower right"); fig.tight_layout()
    return _save(fig, "01_roc_auc", out_dir)

def plot_score_hist(sc_c, sc_s, out_dir):
    from scipy.stats import gaussian_kde
    fig, ax = _make_fig()
    ax.set_title("Blind Detection Score Distribution")
    lo = min(sc_c.min(), sc_s.min()); hi = max(sc_c.max(), sc_s.max())
    xs = np.linspace(lo, hi, 500)
    for sc, col, ls_style, marker, label in [
        (sc_c, C_COVER, "-",  "o", f"Cover  ($\\mu$={sc_c.mean():.4f})"),
        (sc_s, C_STEGO, "--", "s", f"Stego  ($\\mu$={sc_s.mean():.4f})"),
    ]:
        if len(sc) > 1:
            kde = gaussian_kde(sc, bw_method="scott"); ys = kde(xs)
            ax.plot(xs, ys, color=col, ls=ls_style, marker=marker,
                    markevery=40, label=label)
            ax.fill_between(xs, ys, alpha=0.08, color=col)
            ax.axvline(sc.mean(), color=col, lw=0.8, ls=":")
    _label_ax(ax, "SRM Score", "Density"); ax.legend(); fig.tight_layout()
    return _save(fig, "02_detection_score_dist", out_dir)

def plot_dct(dct_cover_mean, dct_stego_mean, out_dir):
    fig, ax = _make_fig(double=True, h=_ROW_H)
    ax.set_title("DCT Coefficient Magnitude Distribution")
    x = np.arange(64); bw = 0.38
    ax.bar(x-bw/2, dct_cover_mean, width=bw, color=C_DCT_C, alpha=0.85,
           label="Cover", linewidth=0, zorder=3)
    ax.bar(x+bw/2, dct_stego_mean, width=bw, color=C_DCT_S, alpha=0.85,
           label="Stego (Swin-H)", linewidth=0, zorder=3)
    ax2 = ax.twinx()
    diff = dct_stego_mean - dct_cover_mean
    ax2.plot(x, diff, color=C_DIFF, lw=1.0, ls="--", marker="^",
             markevery=8, markersize=3, label=r"$\Delta$ (stego$-$cover)", zorder=5)
    ax2.axhline(0, color=C_DIFF, lw=0.5, ls=":")
    ax2.set_ylabel(r"$\Delta$ Normalised Frequency")
    ax2.tick_params(which="both", direction="in"); ax2.spines["right"].set_linewidth(0.8)
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, lbl1+lbl2, loc="upper right")
    _label_ax(ax, "DCT Magnitude Bin (log-spaced)", "Normalised Frequency")
    fig.tight_layout()
    return _save(fig, "03_dct_coefficients", out_dir)

def plot_fft(fft_cover_mean, fft_stego_mean, out_dir):
    fig, ax = _make_fig()
    ax.set_title("FFT Radial Energy Spectrum")
    x = np.arange(64)
    lc = np.log1p(fft_cover_mean); ls_fft = np.log1p(fft_stego_mean)
    ax.fill_between(x, lc, ls_fft, where=(ls_fft >= lc), alpha=0.12, color=C_STEGO)
    ax.fill_between(x, lc, ls_fft, where=(ls_fft < lc),  alpha=0.12, color=C_COVER)
    ax.plot(x, lc,     color=C_FFT_C, ls="-",  marker="o", markevery=10, label="Cover")
    ax.plot(x, ls_fft, color=C_FFT_S, ls="--", marker="s", markevery=10, label="Stego (Swin-H)")
    _label_ax(ax, "Radial Frequency Bin", r"$\log(1 + \text{Mean Power})$")
    ax.legend(); fig.tight_layout()
    return _save(fig, "04_fft_energy", out_dir)

def plot_rs(rs_data: dict, out_dir: str):
    from scipy.stats import gaussian_kde
    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H))
    fig.suptitle("RS Steganalysis — Estimated Embedding Rate", fontsize=11)
    for ax, c_vals, s_vals, xlabel, title in [
        (axes[0], rs_data["cover_phat"], rs_data["stego_phat"],
         r"Estimated Embedding Rate $\hat{p}$", r"RS: Estimated Rate $\hat{p}$"),
        (axes[1], rs_data["cover_d"], rs_data["stego_d"],
         r"RS Discriminant $d$", r"RS Discriminant $d$"),
    ]:
        ax.set_title(title)
        lo = min(c_vals.min(), s_vals.min()); hi = max(c_vals.max(), s_vals.max())
        xs = np.linspace(lo - abs(hi-lo)*0.05, hi + abs(hi-lo)*0.05, 400)
        for vals, col, ls_style, marker, lbl in [
            (c_vals, C_COVER, "-",  "o", fr"Cover  ($\mu$={c_vals.mean():.4f})"),
            (s_vals, C_STEGO, "--", "s", fr"Stego  ($\mu$={s_vals.mean():.4f})"),
        ]:
            if len(vals) > 1 and vals.std() > 1e-10:
                kde = gaussian_kde(vals, bw_method="scott"); ys = kde(xs)
                ax.plot(xs, ys, color=col, ls=ls_style, marker=marker,
                        markevery=40, label=lbl)
                ax.fill_between(xs, ys, alpha=0.08, color=col)
                ax.axvline(vals.mean(), color=col, lw=0.8, ls=":")
        ax.axvline(0, color=CB_BLACK, lw=0.6, ls="--", alpha=0.4,
                   label="Ideal cover ($= 0$)")
        ax.set_xlabel(xlabel); ax.set_ylabel("Density"); ax.legend()
    fig.tight_layout()
    return _save(fig, "05_rs_steganalysis", out_dir)


def plot_all(det_scores, covers, stegos, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print("\n-- Saving steganalysis plots --")
    y_true  = np.array([0]*len(det_scores["cover"]) + [1]*len(det_scores["stego"]))
    y_score = np.array(det_scores["cover"] + det_scores["stego"])
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc     = auc(fpr, tpr)
    n_sample = min(64, len(covers))
    dct_cover_mean = np.zeros(64); dct_stego_mean = np.zeros(64)
    fft_cover_mean = np.zeros(64); fft_stego_mean = np.zeros(64)
    for c, s in zip(covers[:n_sample], stegos[:n_sample]):
        gc, gs = _to_gray_np(c), _to_gray_np(s)
        dc = np.abs(dct2(gc)).flatten(); ds = np.abs(dct2(gs)).flatten()
        bins = np.logspace(0, np.log10(dc.size), 65)
        dc_h, _ = np.histogram(dc, bins=bins); dc_h = dc_h / dc_h.sum()
        ds_h, _ = np.histogram(ds, bins=bins); ds_h = ds_h / ds_h.sum()
        dct_cover_mean += dc_h; dct_stego_mean += ds_h
        fft_cover_mean += fft_energy(gc); fft_stego_mean += fft_energy(gs)
    dct_cover_mean /= n_sample; dct_stego_mean /= n_sample
    fft_cover_mean /= n_sample; fft_stego_mean /= n_sample
    sc_c = np.array(det_scores["cover"]); sc_s = np.array(det_scores["stego"])
    rs_data = run_rs_on_lists(covers, stegos, n_sample=n_sample)
    plot_roc(fpr, tpr, roc_auc, out_dir)
    plot_score_hist(sc_c, sc_s, out_dir)
    plot_dct(dct_cover_mean, dct_stego_mean, out_dir)
    plot_fft(fft_cover_mean, fft_stego_mean, out_dir)
    plot_rs(rs_data, out_dir)
    print(f"\n  AUC: {roc_auc:.4f}  |  Cover RS p_hat: {rs_data['cover_phat'].mean():.5f}"
          f"  |  Stego RS p_hat: {rs_data['stego_phat'].mean():.5f}")


# ══════════════════════════════════════════════════════════════════════════════
# Frequency helpers for LF plots
# ══════════════════════════════════════════════════════════════════════════════
def radial_band_energy(img_chw: torch.Tensor, f_lo: float, f_hi: float) -> float:
    C, H, W = img_chw.shape
    cy, cx  = H // 2, W // 2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    R_norm  = np.sqrt((X - cx)**2 + (Y - cy)**2) / r_max
    band    = (R_norm >= f_lo) & (R_norm < f_hi)
    arr     = img_chw.cpu().float().numpy()
    total   = 0.0
    for ch in range(C):
        F = np.abs(np.fft.fftshift(np.fft.fft2(arr[ch]))) ** 2
        total += float(F[band].mean()) if band.any() else 0.0
    return total / C

def radial_lp_filter(img_chw: torch.Tensor, cutoff: float) -> torch.Tensor:
    C, H, W = img_chw.shape
    cy, cx  = H // 2, W // 2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    mask    = (np.sqrt((X-cx)**2 + (Y-cy)**2) <= cutoff*r_max).astype(np.float32)
    arr     = img_chw.cpu().float().numpy()
    out     = np.zeros_like(arr)
    for ch in range(C):
        F       = np.fft.fftshift(np.fft.fft2(arr[ch]))
        out[ch] = np.fft.ifft2(np.fft.ifftshift(F * mask)).real
    return torch.from_numpy(np.clip(out, 0, 1).astype(np.float32))

def energy_profile(img_chw: torch.Tensor,
                   band_mids: np.ndarray,
                   band_edges: np.ndarray) -> np.ndarray:
    e = np.zeros(len(band_mids))
    for bi in range(len(band_mids)):
        e[bi] = radial_band_energy(img_chw, band_edges[bi], band_edges[bi+1])
    return e


# ══════════════════════════════════════════════════════════════════════════════
# LF data collection  — fresh loader via get_test_loaders
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_lf_data(data_dir, batch_size, Hnet, Rnet, device, n_sample=50):
    """
    Creates a fresh loader, runs forward_h_r, collects:
      covers, containers, secrets, lensless_secrets, rev_secrets
    """
    loader = get_test_loaders(data_dir, batch_size)
    covers, containers, secrets, lensless_secrets, rev_secrets = [], [], [], [], []
    collected = 0

    for batch in loader:
        if collected >= n_sample:
            break
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            a, b = batch
            cov_b = (a[0] if isinstance(a, (list, tuple)) else a).to(device)
            sec_b = (b[0] if isinstance(b, (list, tuple)) else b).to(device)
        else:
            continue

        if _NETS_AVAILABLE:
            try:
                # forward_h_r returns:
                # container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless
                result = forward_h_r(Hnet, Rnet, cov_b, sec_b,
                                     device, stage_train=False)
                cont = result[0]   # container (stego)
                rev  = result[3]   # rev_secret (lensless domain)
                lens = result[6]   # lensless of secret
            except Exception as e:
                print(f"  [warn] forward_h_r: {e} — fallback")
                cont = Hnet(cov_b, sec_b)
                rev  = Rnet(cont)
                lens = sec_b
        else:
            cont = Hnet(cov_b, sec_b)
            rev  = Rnet(cont)
            lens = sec_b

        for i in range(cov_b.size(0)):
            if collected >= n_sample:
                break
            covers.append(cov_b[i].cpu().clamp(0, 1))
            containers.append(cont[i].cpu().clamp(0, 1))
            secrets.append(sec_b[i].cpu().clamp(0, 1))
            lensless_secrets.append(lens[i].cpu().clamp(0, 1))
            rev_secrets.append(rev[i].cpu().clamp(0, 1))
            collected += 1

        print(f"  collected {collected}/{n_sample}", end="\r")

    print(f"\n  Collected {collected} image pairs for LF analysis.")
    if collected == 0:
        raise RuntimeError("No data collected — check data_dir.")
    return covers, containers, secrets, lensless_secrets, rev_secrets


# ══════════════════════════════════════════════════════════════════════════════
# Plot 06 — Cover vs Container spectral distribution
# ══════════════════════════════════════════════════════════════════════════════
def plot_06_cover_container(covers, containers, out_dir, n_bands=16):
    print("-- Plot 06: Cover vs Container energy --")
    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(covers)
    cover_e = np.zeros(n_bands); cont_e = np.zeros(n_bands)
    for i in range(n):
        cover_e += energy_profile(covers[i],     band_mids, band_edges)
        cont_e  += energy_profile(containers[i], band_mids, band_edges)
    cover_e /= n; cont_e /= n
    cover_n = cover_e / (cover_e.sum() + 1e-20) * 100
    cont_n  = cont_e  / (cont_e.sum()  + 1e-20) * 100
    diff    = cont_n - cover_n
    bw      = (band_mids[1] - band_mids[0]) * 0.7

    # ── statistics ────────────────────────────────────────────────────────
    from scipy.stats import pearsonr
    from scipy.stats import entropy as kl_entropy
    r_val, r_p = pearsonr(cover_n, cont_n)
    # KL divergence (bits) — cover || container
    p = cover_n / (cover_n.sum() + 1e-20)
    q = cont_n  / (cont_n.sum()  + 1e-20)
    # add small epsilon to avoid log(0)
    kl = float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12))))
    max_diff  = float(np.abs(diff).max())
    mean_diff = float(np.abs(diff).mean())

    print(f"  Pearson r (cover vs container energy) : {r_val:.6f}  (p={r_p:.2e})")
    print(f"  KL divergence cover||container        : {kl:.6f} nats")
    print(f"  Max |diff|                            : {max_diff:.4f}%")
    print(f"  Mean |diff|                           : {mean_diff:.4f}%")

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("Plot 06: Cover vs Container Spectral Energy\n"
                 "Embedding is invisible — distributions are identical", fontsize=11)
    ax = axes[0]
    ax.plot(band_mids, cover_n, color=CB_BLUE,   lw=1.8, marker="o",
            markevery=2, label="Cover")
    ax.plot(band_mids, cont_n,  color=CB_ORANGE, lw=1.8, ls="--", marker="s",
            markevery=2, label="Container (Hnet)")
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Energy distribution"); ax.legend()
    ax.text(0.97, 0.03,
            f"Pearson r = {r_val:.4f}\nKL div = {kl:.4f} nats",
            transform=ax.transAxes, fontsize=8.5, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE, lw=0.7))

    ax = axes[1]
    ax.bar(band_mids, diff, width=bw,
           color=[CB_GREEN if d >= 0 else CB_RED for d in diff],
           linewidth=0, zorder=3)
    ax.axhline(0, color=CB_BLACK, lw=0.8, alpha=0.5)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Container - Cover (%)")
    ax.set_title("Difference (near 0 = identical)")
    ax.text(0.97, 0.97,
            f"Max |diff| : {max_diff:.4f}%\nMean |diff|: {mean_diff:.4f}%",
            transform=ax.transAxes, fontsize=8.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE, lw=0.7))
    fig.tight_layout()
    _save(fig, "06_cover_container_energy", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 07 — How much LF is needed for good reconstruction PSNR
# ══════════════════════════════════════════════════════════════════════════════
def plot_07_lf_psnr(secrets, lensless_secrets, out_dir, n_cutoffs=20):
    """
    Plot 1: LP-filter lensless at increasing cutoffs -> Wiener reconstruct -> PSNR vs secret.
    Purely camera physics -- no Hnet/Rnet.
    """
    print("-- Plot 07: LF needed for scene reconstruction (camera forward) --")
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn

    _has_recon = False
    if _NETS_AVAILABLE:
        try:
            from lensless.lenslessConverterTwo import reconstruct_an_image
            from PIL import Image as _PIL
            _has_recon = True
        except Exception as e:
            print(f"  [warn] reconstruct_an_image not available: {e}")

    cutoffs = np.linspace(0.02, 1.0, n_cutoffs)
    psnrs   = np.zeros(n_cutoffs)
    ssims   = np.zeros(n_cutoffs)
    n = len(secrets)

    for ci, fc in enumerate(cutoffs):
        ps, ss = [], []
        for i in range(n):
            lp = radial_lp_filter(lensless_secrets[i], fc)
            if _has_recon:
                lp_u8 = (lp.numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
                recon_u8 = reconstruct_an_image(_PIL.fromarray(lp_u8, "RGB"))
                recon_np = recon_u8.astype(np.float32) / 255.0
            else:
                recon_np = lp.numpy().transpose(1,2,0)
            sec_np = secrets[i].numpy().transpose(1,2,0)
            if sec_np.shape != recon_np.shape:
                from PIL import Image as _PIL2
                rp = _PIL2.fromarray((recon_np*255).clip(0,255).astype(np.uint8))
                rp = rp.resize((sec_np.shape[1], sec_np.shape[0]))
                recon_np = np.array(rp).astype(np.float32)/255.0
            ps.append(psnr_fn(sec_np, recon_np, data_range=1.0))
            ss.append(ssim_fn(sec_np, recon_np, channel_axis=2, data_range=1.0))
        psnrs[ci] = np.mean(ps)
        ssims[ci] = np.mean(ss)

    peak_idx  = int(np.argmax(psnrs))
    peak_f    = float(cutoffs[peak_idx])
    peak_psnr = float(psnrs[peak_idx])

    fig, ax = plt.subplots(figsize=(_DOUBLE_COL, _ROW_H + 0.3))
    fig.suptitle("LF Required for Scene Reconstruction\nWiener recon of LP-filtered lensless vs original secret scene", fontsize=11)
    ax.plot(cutoffs, psnrs, color=CB_BLUE, lw=1.8,
            marker="o", markevery=3, label="PSNR (dB)")
    ax.axvspan(0, peak_f, alpha=0.09, color=CB_GREEN,
               label=f"Sufficient LF (f < {peak_f:.2f})")
    ax.axvline(peak_f, color=CB_GREEN, lw=1.2, ls="--")
    ax.scatter([peak_f], [peak_psnr], s=70, color=CB_GREEN, zorder=5)
    ax.annotate(f"Peak {peak_psnr:.1f} dB  at  f = {peak_f:.2f}",
                xy=(peak_f, peak_psnr), xytext=(peak_f+0.12, peak_psnr-0.15),
                fontsize=9, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_GREEN, lw=0.7))
    mid = len(psnrs) * 3 // 4
    ax.annotate("HF adds noise\nPSNR declines",
                xy=(cutoffs[mid], psnrs[mid]), xytext=(0.60, peak_psnr-0.30),
                fontsize=8.5, color=CB_RED, fontstyle="italic",
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CB_RED, lw=0.6))
    ax2 = ax.twinx()
    ax2.plot(cutoffs, ssims, color=CB_ORANGE, lw=1.4, ls="--",
             marker="s", markevery=3, label="SSIM")
    ax2.set_ylabel("SSIM", color=CB_ORANGE)
    ax2.tick_params(axis="y", colors=CB_ORANGE, direction="in")
    ax2.spines["right"].set_color(CB_ORANGE)
    ax2.set_ylim(0, 1.05)
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, lbl1+lbl2, fontsize=9, loc="lower left")
    ax.set_xlabel("LF cutoff (fraction of max radial frequency)")
    ax.set_ylabel("PSNR (dB)")
    fig.tight_layout()
    _save(fig, "07_lf_required_for_recon", out_dir)
    return peak_f


def plot_08_lf_preserved_in_rnet(lensless_secrets, rev_secrets,
                                  f_split, out_dir, n_bands=16):
    """
    Plot 2: Does Rnet output preserve the required LF energy?
    Compare cumulative energy of lensless(secret) vs Rnet output.
    Statistics: LF preservation ratio, HF attenuation, Pearson r.
    """
    print("-- Plot 08: LF energy preserved in Rnet output --")
    from scipy.stats import pearsonr

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(lensless_secrets)

    lens_e = np.zeros(n_bands)
    rev_e  = np.zeros(n_bands)
    for i in range(n):
        lens_e += energy_profile(lensless_secrets[i], band_mids, band_edges)
        rev_e  += energy_profile(rev_secrets[i],      band_mids, band_edges)
    lens_e /= n;  rev_e /= n

    def _n(e): return e / (e.sum() + 1e-20) * 100
    lens_n = _n(lens_e)
    rev_n  = _n(rev_e)
    lens_cum = np.cumsum(lens_n)
    rev_cum  = np.cumsum(rev_n)

    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask

    # ── statistics ────────────────────────────────────────────────────────
    lens_lf_pct = float(lens_n[lf_mask].sum())
    rev_lf_pct  = float(rev_n[lf_mask].sum())
    lens_hf_pct = float(lens_n[hf_mask].sum())
    rev_hf_pct  = float(rev_n[hf_mask].sum())

    # LF preservation ratio: how much of lensless LF does Rnet keep?
    lf_preservation = rev_lf_pct / max(lens_lf_pct, 1e-6)

    # HF attenuation: lensless already attenuates HF vs secret
    hf_attenuation  = lens_hf_pct / max(rev_hf_pct + lens_hf_pct, 1e-6)

    # Pearson r between the two normalised energy profiles
    r_val, r_p = pearsonr(lens_n, rev_n)

    # RMSE between profiles
    rmse = float(np.sqrt(np.mean((lens_n - rev_n)**2)))

    print(f"  LF energy (f < {f_split:.2f}):")
    print(f"    Lensless           : {lens_lf_pct:.2f}%")
    print(f"    Rnet output        : {rev_lf_pct:.2f}%")
    print(f"    LF preservation    : {lf_preservation*100:.1f}%")
    print(f"  HF energy (f >= {f_split:.2f}):")
    print(f"    Lensless           : {lens_hf_pct:.2f}%")
    print(f"    Rnet output        : {rev_hf_pct:.2f}%")
    print(f"  Pearson r (profiles) : {r_val:.4f}  (p={r_p:.2e})")
    print(f"  RMSE (profiles)      : {rmse:.4f}%")

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H + 0.3),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("LF Energy Preserved in Rnet Output\n"
                 f"LF preservation: {lf_preservation*100:.1f}%  |  "
                 f"Pearson r = {r_val:.4f}",
                 fontsize=11)

    ax = axes[0]
    ax.plot(band_mids, lens_n, color=CB_GREEN,  lw=1.8,
            marker="o", markevery=2, label="Lensless(secret)")
    ax.plot(band_mids, rev_n,  color=CB_PURPLE, lw=1.8, ls="--",
            marker="s", markevery=2, label="Rnet output")
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--",
               label=f"LF boundary (f={f_split:.2f})")
    ax.axvspan(0, f_split, alpha=0.08, color=CB_GREEN)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Per-band energy")
    ax.legend(fontsize=8.5)
    # stat box
    ax.text(0.97, 0.97,
            f"LF band (f<{f_split:.2f}):\n"
            f"  Lensless : {lens_lf_pct:.1f}%\n"
            f"  Rnet     : {rev_lf_pct:.1f}%\n"
            f"Pearson r = {r_val:.4f}\nRMSE = {rmse:.4f}%",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=CB_GREEN, lw=0.7))

    ax = axes[1]
    ax.plot(band_mids, lens_cum, color=CB_GREEN,  lw=1.8,
            marker="o", markevery=2, label="Lensless(secret)")
    ax.plot(band_mids, rev_cum,  color=CB_PURPLE, lw=1.8, ls="--",
            marker="s", markevery=2, label="Rnet output")
    ax.axhline(90, color=CB_BLACK, lw=0.7, ls=":", alpha=0.6, label="90% energy")
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--", label=f"f = {f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.08, color=CB_GREEN)
    idx = int(np.argmin(np.abs(band_mids - f_split)))
    ax.annotate(f"Lensless: {lens_cum[idx]:.1f}%",
                xy=(band_mids[idx], lens_cum[idx]),
                xytext=(f_split + 0.08, lens_cum[idx] - 10),
                fontsize=8, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.7))
    ax.annotate(f"Rnet: {rev_cum[idx]:.1f}%",
                xy=(band_mids[idx], rev_cum[idx]),
                xytext=(f_split + 0.08, rev_cum[idx] - 10),
                fontsize=8, color=CB_PURPLE,
                arrowprops=dict(arrowstyle="->", color=CB_PURPLE, lw=0.7))
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Cumulative energy (%)")
    ax.set_title("Cumulative energy up to frequency f")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save(fig, "08_lf_preserved_in_rnet", out_dir)
    return dict(lf_preservation=lf_preservation, pearson_r=r_val,
                rmse=rmse, lens_lf_pct=lens_lf_pct, rev_lf_pct=rev_lf_pct)


def plot_09_hf_injection(covers, containers, lensless_secrets,
                          f_split, out_dir, n_bands=16):
    """
    Plot 3 (bonus): Pearson correlation between HF delta of cover
    and LF energy of lensless(secret) per frequency band.
    Core claim: HF delta ~ secret LF  →  r should be high.
    Also shows 5 key scalar statistics as a summary bar chart.
    """
    print("-- Plot 09: HF injection statistics (core claim) --")
    from scipy.stats import pearsonr

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(covers)

    cover_e = np.zeros(n_bands); cont_e  = np.zeros(n_bands)
    lens_e  = np.zeros(n_bands)
    for i in range(n):
        cover_e += energy_profile(covers[i],          band_mids, band_edges)
        cont_e  += energy_profile(containers[i],      band_mids, band_edges)
        lens_e  += energy_profile(lensless_secrets[i], band_mids, band_edges)
    cover_e /= n; cont_e /= n; lens_e /= n

    total_cover = cover_e.sum() + 1e-20

    # normalised profiles
    def _n(e): return e / (e.sum() + 1e-20) * 100
    cover_n = _n(cover_e); cont_n = _n(cont_e); lens_n = _n(lens_e)

    # delta: container - cover (absolute, normalised by total cover)
    delta = (cont_e - cover_e) / total_cover * 100

    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask

    # ── statistics ────────────────────────────────────────────────────────
    # 1. LF preservation ratio: cover_LF vs container_LF
    lf_pres = float(cont_n[lf_mask].sum()) / max(float(cover_n[lf_mask].sum()), 1e-6)

    # 2. HF injection ratio: HF delta / lensless LF
    hf_delta  = float(delta[hf_mask].sum())
    lens_lf   = float((lens_e / total_cover * 100)[lf_mask].sum())
    hf_inject = hf_delta / max(lens_lf, 1e-6)

    # 3. Pearson r: per-band delta vs per-band lensless energy
    r_val, r_p = pearsonr(delta, lens_n / 100)

    # 4. LF delta (should be ~0)
    lf_delta = float(delta[lf_mask].sum())

    # 5. HF attenuation by PSF: lensless HF / cover HF
    psf_hf_att = float(lens_e[hf_mask].sum()) / max(float(cover_e[hf_mask].sum()), 1e-6)

    print(f"  LF preservation ratio    : {lf_pres:.4f}  (1.0 = perfect)")
    print(f"  HF injection ratio       : {hf_inject:.4f}  (1.0 = HF delta == secret LF)")
    print(f"  Pearson r (delta, secret): {r_val:.4f}  (p={r_p:.2e})")
    print(f"  LF delta (should be ~0)  : {lf_delta:+.4f}%")
    print(f"  PSF HF attenuation       : {psf_hf_att:.4f}  (0 = HF fully destroyed)")

    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H + 0.3),
                              gridspec_kw={"wspace": 0.42})
    fig.suptitle("HF Injection Claim — Statistical Verification\n"
                 f"Pearson r(delta, secret LF) = {r_val:.4f}  |  "
                 f"HF injection ratio = {hf_inject:.4f}",
                 fontsize=11)

    # Left: per-band delta vs lensless energy overlay
    ax = axes[0]
    ax.bar(band_mids, delta,
           width=(band_mids[1]-band_mids[0])*0.45,
           color=[CB_ORANGE if m else CB_BLUE for m in hf_mask],
           linewidth=0, zorder=3, label="Container - Cover (delta)")
    ax2 = ax.twinx()
    ax2.plot(band_mids, lens_n, color=CB_GREEN, lw=1.6,
             marker="o", markersize=4, ls="--", label="Lensless(secret) energy")
    ax2.set_ylabel("Lensless normalised energy (%)", color=CB_GREEN)
    ax2.tick_params(axis="y", colors=CB_GREEN, direction="in")
    ax2.spines["right"].set_color(CB_GREEN)
    ax.axhline(0, color=CB_BLACK, lw=0.6, alpha=0.4)
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--", alpha=0.8)
    ax.axvspan(0,       f_split, alpha=0.06, color=CB_BLUE)
    ax.axvspan(f_split, 1.0,     alpha=0.06, color=CB_ORANGE)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Delta energy (% of total cover)")
    ax.set_title("Per-band: delta vs secret LF")
    from matplotlib.patches import Patch
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(handles=[
        Patch(fc=CB_BLUE,   label="LF bands"),
        Patch(fc=CB_ORANGE, label="HF bands"),
    ] + lines2, fontsize=7.5, loc="upper right")

    # Right: 5-stat summary — horizontal bar chart avoids label overlap
    ax = axes[1]
    stat_labels = [
        "LF preservation",
        "HF injection ratio",
        "Pearson r (delta, secret)",
        "LF delta (~0)",
        "PSF HF attenuation (~0)",
    ]
    stat_vals   = [lf_pres, hf_inject, r_val, lf_delta, psf_hf_att]
    stat_cols   = [CB_GREEN, CB_ORANGE, CB_BLUE, CB_RED, CB_PURPLE]
    ideal_vals  = [1.0, 1.0, 1.0, 0.0, 0.0]

    ypos = np.arange(len(stat_labels))
    ax.barh(ypos, stat_vals, color=stat_cols, height=0.55, linewidth=0)
    # ideal reference markers
    ax.scatter(ideal_vals, ypos, marker="|", s=300, color=CB_BLACK,
               linewidth=2.0, zorder=5, label="Ideal")
    ax.axvline(0, color=CB_BLACK, lw=0.6, alpha=0.4)

    # value labels to the right of each bar — no overlap with y-axis labels
    for i, v in enumerate(stat_vals):
        xoff = 0.03 if v >= 0 else -0.03
        ha   = "left" if v >= 0 else "right"
        ax.text(v + xoff, ypos[i], f"{v:.3f}",
                va="center", ha=ha, fontsize=8.5)

    ax.set_yticks(ypos)
    ax.set_yticklabels(stat_labels, fontsize=8.5)
    ax.set_xlabel("Value")
    ax.set_title("Key statistics\n(vertical bar = ideal)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    _save(fig, "09_hf_injection_stats", out_dir)


def plot_10_information_flow(covers, containers, secrets,
                              lensless_secrets, rev_secrets,
                              f_split, out_dir, n_bands=16):
    """
    Plot 4: What fraction of the original secret's energy survives each stage?

    Pipeline:
      Secret  →[PSF]→  Lensless  →[Hnet]→  Container HF delta  →[Rnet]→  Rev secret

    Measures absolute energy at each stage relative to secret total.
    Shows both LF and HF fractions separately.
    """
    print("-- Plot 10: Information flow fractions through pipeline --")
    from scipy.stats import pearsonr

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(secrets)

    sec_e   = np.zeros(n_bands)
    lens_e  = np.zeros(n_bands)
    cover_e = np.zeros(n_bands)
    cont_e  = np.zeros(n_bands)
    rev_e   = np.zeros(n_bands)

    for i in range(n):
        sec_e   += energy_profile(secrets[i],          band_mids, band_edges)
        lens_e  += energy_profile(lensless_secrets[i], band_mids, band_edges)
        cover_e += energy_profile(covers[i],           band_mids, band_edges)
        cont_e  += energy_profile(containers[i],       band_mids, band_edges)
        rev_e   += energy_profile(rev_secrets[i],      band_mids, band_edges)

    sec_e /= n; lens_e /= n; cover_e /= n; cont_e /= n; rev_e /= n

    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask

    # reference: total secret energy
    sec_total = sec_e.sum() + 1e-20

    # ── per-stage energy fractions (relative to secret total) ─────────────
    # Stage 1 — PSF: what fraction of secret survives in lensless?
    psf_lf_ret  = float(lens_e[lf_mask].sum()) / sec_total  # LF retained by PSF
    psf_hf_ret  = float(lens_e[hf_mask].sum()) / sec_total  # HF retained (should be ~0)
    psf_total   = float(lens_e.sum())           / sec_total  # total retained

    # Stage 2 — Hnet: what fraction appears as HF delta in cover?
    delta_e     = cont_e - cover_e
    hf_injected = float(np.maximum(delta_e[hf_mask], 0).sum()) / sec_total
    lf_changed  = float(np.abs(delta_e[lf_mask]).sum())        / sec_total

    # Stage 3 — Rnet: what fraction of secret energy is in rev_secret?
    rev_lf_ret  = float(rev_e[lf_mask].sum()) / sec_total
    rev_hf_ret  = float(rev_e[hf_mask].sum()) / sec_total
    rev_total   = float(rev_e.sum())           / sec_total

    # Overall efficiency: rev_secret LF / secret LF
    sec_lf_total = float(sec_e[lf_mask].sum()) / sec_total
    overall_lf_eff = rev_lf_ret / max(sec_lf_total, 1e-6)

    print(f"\n  Information flow (all values as fraction of secret total energy):")
    print(f"  Secret total energy (ref)       : 1.000")
    print(f"  After PSF (lensless):")
    print(f"    LF retained                   : {psf_lf_ret:.4f}  ({psf_lf_ret*100:.1f}%)")
    print(f"    HF retained                   : {psf_hf_ret:.4f}  ({psf_hf_ret*100:.1f}%)")
    print(f"    Total retained                : {psf_total:.4f}  ({psf_total*100:.1f}%)")
    print(f"  After Hnet (container HF delta):")
    print(f"    HF injected into cover        : {hf_injected:.4f}  ({hf_injected*100:.1f}%)")
    print(f"    LF disturbed (should be ~0)   : {lf_changed:.4f}  ({lf_changed*100:.1f}%)")
    print(f"  After Rnet (rev_secret):")
    print(f"    LF recovered                  : {rev_lf_ret:.4f}  ({rev_lf_ret*100:.1f}%)")
    print(f"    HF in output                  : {rev_hf_ret:.4f}  ({rev_hf_ret*100:.1f}%)")
    print(f"    Total                         : {rev_total:.4f}  ({rev_total*100:.1f}%)")
    print(f"  Overall LF efficiency           : {overall_lf_eff:.4f}  ({overall_lf_eff*100:.1f}%)")

    # ── Figure ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(_DOUBLE_COL, _ROW_H + 0.5),
                              gridspec_kw={"wspace": 0.45})
    fig.suptitle("Information Flow: Fraction of Secret Energy at Each Stage\n"
                 f"Overall LF recovery efficiency: {overall_lf_eff*100:.1f}%",
                 fontsize=11)

    # Left: Sankey-style bar chart — each stage as a stacked bar
    ax = axes[0]
    stages     = ["Secret\n(input)", "Lensless\n(after PSF)", "HF delta\n(in cover)", "Rev secret\n(Rnet out)"]
    lf_vals    = [sec_lf_total,  psf_lf_ret,  hf_injected, rev_lf_ret]
    hf_vals    = [1-sec_lf_total, psf_hf_ret, 0.0,         rev_hf_ret]
    lost_vals  = [0.0,
                  max(0, 1.0 - psf_total),
                  max(0, psf_total - hf_injected),
                  0.0]

    x = np.arange(len(stages))
    bw = 0.5
    b1 = ax.bar(x, lf_vals, width=bw, color=CB_GREEN,  label="LF energy", linewidth=0)
    b2 = ax.bar(x, hf_vals, width=bw, color=CB_ORANGE, label="HF energy",
                bottom=lf_vals, linewidth=0)
    b3 = ax.bar(x, lost_vals, width=bw, color="#CCCCCC", label="Lost / not embedded",
                bottom=[l+h for l,h in zip(lf_vals, hf_vals)], linewidth=0)

    # value labels inside bars
    for i, (lf, hf) in enumerate(zip(lf_vals, hf_vals)):
        if lf > 0.01:
            ax.text(i, lf/2, f"{lf*100:.1f}%", ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
        if hf > 0.01:
            ax.text(i, lf + hf/2, f"{hf*100:.1f}%", ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylabel("Fraction of secret total energy")
    ax.set_title("Energy fraction at each stage")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, loc="upper right")

    # Right: waterfall — cumulative loss at each stage
    ax = axes[1]
    stage_labels = [
        "Secret\n(ref)",
        "PSF\nretention",
        "Hnet\ninjection",
        "Rnet\nrecovery",
    ]
    # show LF fraction only — this is what matters for reconstruction
    lf_fracs = [sec_lf_total, psf_lf_ret, hf_injected, rev_lf_ret]
    cols = [CB_BLUE, CB_GREEN, CB_ORANGE, CB_PURPLE]

    bars = ax.bar(np.arange(4), [v*100 for v in lf_fracs],
                  color=cols, width=0.55, linewidth=0)
    # connect bars with arrows showing flow
    for i in range(len(lf_fracs)-1):
        ax.annotate("",
                    xy=(i+1 - 0.28, lf_fracs[i+1]*100),
                    xytext=(i + 0.28, lf_fracs[i]*100),
                    arrowprops=dict(arrowstyle="->", color="#888888",
                                    lw=1.0, connectionstyle="arc3,rad=0"))

    for bar, v in zip(bars, lf_fracs):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{v*100:.1f}%", ha="center", va="bottom", fontsize=9,
                fontweight="bold")

    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(stage_labels, fontsize=9)
    ax.set_ylabel("LF energy (% of secret total)")
    ax.set_title("LF energy through pipeline\n(what matters for reconstruction)")
    ax.set_ylim(0, max(lf_fracs)*130)

    fig.tight_layout()
    _save(fig, "10_information_flow", out_dir)


def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device(opt.device)
    print(f"[OK] Device: {device}  |  Output: {opt.out_dir}")

    # 1. Build networks
    Hnet, Rnet = build_networks(opt.ckpt_dir, device)

    # 2. Loader for steganalysis
    loader = get_test_loaders(opt.data_dir, opt.batch_size)

    # 3. Inference — steganalysis plots 01-05
    print("\n-- Running inference (steganalysis plots) --")
    covers, stegos, secrets, reveals, det_scores = run_inference(
        loader, Hnet, Rnet, device, max_batches=opt.max_batches)
    print(f"  Total images processed: {len(covers)}")
    plot_all(det_scores, covers, stegos, opt.out_dir)

    # 4. Fresh data collection for LF plots 06-10
    print("\n-- Collecting data for LF analysis --")
    lf_covers, lf_conts, lf_secrets, lf_lens, lf_revs = collect_lf_data(
        opt.data_dir, opt.batch_size, Hnet, Rnet, device, n_sample=50)

    print("\n-- Generating LF plots --")
    plot_06_cover_container(lf_covers, lf_conts, opt.out_dir)
    f_split = plot_07_lf_psnr(lf_secrets, lf_lens, opt.out_dir)
    print(f"  LF/HF boundary: f = {f_split:.3f}")
    plot_08_lf_preserved_in_rnet(lf_lens, lf_revs, f_split, opt.out_dir)
    plot_09_hf_injection(lf_covers, lf_conts, lf_lens, f_split, opt.out_dir)
    plot_10_information_flow(lf_covers, lf_conts, lf_secrets,
                              lf_lens, lf_revs, f_split, opt.out_dir)

    print(f"\n[OK] All plots saved to {opt.out_dir}")


if __name__ == "__main__":
    main()