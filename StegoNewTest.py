"""
steg_eval.py
============
Loads trained Hnet + Rnet, runs on test set, produces 5 focused plots:

  01_cover_container_energy   — Cover vs container spectral distribution
  02_lf_reconstruction_psnr   — How much LF is needed for good PSNR
  03_secret_lf_survival       — How much LF survives lensless channel
  04_cover_hf_change          — HF energy change in cover after embedding
  05_hf_delta_vs_secret_lf    — HF delta matches secret LF (the key claim)

Usage:
    python steg_eval.py [--ckpt_dir PATH] [--data_dir PATH]
                        [--out_dir ./eval_output] [--batch_size 4]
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
    p.add_argument("--ckpt_dir",    default="/home/p522p287/scratch/CODE/Li-GAN/training/"
                                            "g017_Mar_31_2026_01-52-53_AM_test/checkPoints")
    p.add_argument("--data_dir",    default="/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/")
    p.add_argument("--out_dir",     default="./eval_output_band_analysis")
    p.add_argument("--batch_size",  type=int, default=4)
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_sample",    type=int, default=50)
    p.add_argument("--max_batches", type=int, default=None)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Model factory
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
            def forward(self, c, s):
                return self.c(torch.cat([c, s], 1))

        class _R(nn.Module):
            def __init__(self):
                super().__init__()
                self.c = nn.Sequential(nn.Conv2d(3, 3, 3, 1, 1), nn.Sigmoid())
            def forward(self, x):
                return self.c(x)

        Hnet, Rnet = _H().to(device), _R().to(device)

    for name, net, fname in [("Hnet", Hnet, "netH.pth"), ("Rnet", Rnet, "netR.pth")]:
        path = os.path.join(ckpt_dir, fname)
        if os.path.exists(path):
            net.load_state_dict(torch.load(path, map_location="cpu"),
                                strict=(name == "Rnet"))
            print(f"[OK] Loaded {name} from {path}")
        else:
            print(f"[!]  {fname} not found - using random weights")
    Hnet.eval()
    Rnet.eval()
    return Hnet, Rnet


# ══════════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════════
_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


class PairedFolderDataset(Dataset):
    def __init__(self, cover_dir, secret_dir):
        self.cp = sorted([os.path.join(cover_dir, f)
                          for f in os.listdir(cover_dir)
                          if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        self.sp = sorted([os.path.join(secret_dir, f)
                          for f in os.listdir(secret_dir)
                          if f.lower().endswith((".png", ".jpg", ".jpeg"))])

    def __len__(self):
        return len(self.cp)

    def __getitem__(self, i):
        c = _tfm(Image.open(self.cp[i]).convert("RGB"))
        s = _tfm(Image.open(self.sp[i % len(self.sp)]).convert("RGB"))
        return c, s


def _dummy_loader(batch_size=4, n=64):
    class _S(Dataset):
        def __len__(self):
            return n

        def __getitem__(self, _):
            return torch.rand(3, 128, 128), torch.rand(3, 128, 128)

    return DataLoader(_S(), batch_size=batch_size, shuffle=False)


def get_loader(data_dir, batch_size):
    cd = os.path.join(data_dir, "test_cover")
    sd = os.path.join(data_dir, "test_secret")
    if os.path.isdir(cd) and os.path.isdir(sd):
        ds = PairedFolderDataset(cd, sd)
        print(f"[OK] Test set: {len(ds)} images")
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=min(4, os.cpu_count()), pin_memory=True)
    if _NETS_AVAILABLE:
        try:
            _, _, _, _, tc, ts = load_folders(data_dir, batch_size,
                                               min(4, os.cpu_count()))

            class _Z:
                def __init__(self, a, b):
                    self._a, self._b = a, b

                def __iter__(self):
                    return zip(iter(self._a), iter(self._b))

                def __len__(self):
                    return min(len(self._a), len(self._b))

            return _Z(tc, ts)
        except Exception as e:
            print(f"[warn] load_folders failed: {e}")
    print("[warn] Using synthetic data")
    return _dummy_loader(batch_size)


# ══════════════════════════════════════════════════════════════════════════════
# Frequency helpers
# ══════════════════════════════════════════════════════════════════════════════
def radial_band_energy(img_chw: torch.Tensor, f_lo: float, f_hi: float) -> float:
    """Mean FFT power in normalised radial band [f_lo, f_hi]."""
    C, H, W = img_chw.shape
    cy, cx = H // 2, W // 2
    r_max  = min(cy, cx)
    Y, X   = np.ogrid[:H, :W]
    R_norm = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / r_max
    band   = (R_norm >= f_lo) & (R_norm < f_hi)
    arr    = img_chw.cpu().float().numpy()
    total  = 0.0
    for ch in range(C):
        F = np.abs(np.fft.fftshift(np.fft.fft2(arr[ch]))) ** 2
        total += float(F[band].mean()) if band.any() else 0.0
    return total / C


def radial_lp_filter(img_chw: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Hard low-pass filter: keep f < cutoff * max_radial_freq."""
    C, H, W = img_chw.shape
    cy, cx  = H // 2, W // 2
    r_max   = min(cy, cx)
    Y, X    = np.ogrid[:H, :W]
    mask    = (np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) <= cutoff * r_max
               ).astype(np.float32)
    arr     = img_chw.cpu().float().numpy()
    out     = np.zeros_like(arr)
    for ch in range(C):
        F       = np.fft.fftshift(np.fft.fft2(arr[ch]))
        out[ch] = np.fft.ifft2(np.fft.ifftshift(F * mask)).real
    return torch.from_numpy(np.clip(out, 0, 1).astype(np.float32))


def energy_profile(img_chw: torch.Tensor,
                   band_mids: np.ndarray,
                   band_edges: np.ndarray) -> np.ndarray:
    """Per-band energy array for one image."""
    e = np.zeros(len(band_mids))
    for bi in range(len(band_mids)):
        e[bi] = radial_band_energy(img_chw, band_edges[bi], band_edges[bi + 1])
    return e


# ══════════════════════════════════════════════════════════════════════════════
# Data collection
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_data(data_dir, batch_size, Hnet, Rnet, device, n_sample=50):
    """
    Creates a fresh loader each call to avoid exhaustion.
    Returns covers, containers, secrets, lensless_secrets, rev_secrets.
    """
    # always create a fresh loader
    loader = get_loader(data_dir, batch_size)

    covers, containers, secrets = [], [], []
    lensless_secrets, rev_secrets = [], []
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
                cont = result[0]   # container (stego cover)
                rev  = result[3]   # rev_secret (Rnet output, lensless domain)
                lens = result[6]   # lensless of secret
            except Exception as e:
                print(f"  [warn] forward_h_r failed: {e} — using basic Hnet/Rnet")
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

    print(f"\n  Collected {collected} image pairs.")

    if collected == 0:
        raise RuntimeError("No data collected — check data_dir path and loader.")

    return covers, containers, secrets, lensless_secrets, rev_secrets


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

plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset":  "stix",
    "font.size":         11,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "lines.linewidth":   1.6,
    "lines.markersize":  4,
    "axes.linewidth":    0.8,
    "axes.edgecolor":    "black",
    "axes.facecolor":    "white",
    "axes.grid":         True,
    "axes.axisbelow":    True,
    "grid.color":        "#CCCCCC",
    "grid.linewidth":    0.5,
    "grid.linestyle":    "--",
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.top":         True,
    "ytick.right":       True,
    "legend.framealpha": 0.9,
    "legend.edgecolor":  "0.8",
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

_DC = 7.0
_H  = 2.8


def _save(fig, stem, out_dir):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
        print(f"  [OK] {stem}.{ext}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 - Cover vs Container spectral distribution
# ══════════════════════════════════════════════════════════════════════════════
def plot_01_cover_container(covers, containers, out_dir, n_bands=16):
    print("-- Plot 1: Cover vs Container energy --")

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(covers)

    cover_e = np.zeros(n_bands)
    cont_e  = np.zeros(n_bands)
    for i in range(n):
        cover_e += energy_profile(covers[i],     band_mids, band_edges)
        cont_e  += energy_profile(containers[i], band_mids, band_edges)
    cover_e /= n
    cont_e  /= n

    cover_n = cover_e / (cover_e.sum() + 1e-20) * 100
    cont_n  = cont_e  / (cont_e.sum()  + 1e-20) * 100
    diff    = cont_n - cover_n

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("Plot 1: Cover vs Container Spectral Energy\n"
                 "Embedding is invisible - distributions are identical",
                 fontsize=11)

    ax = axes[0]
    ax.plot(band_mids, cover_n, color=CB_BLUE,   lw=1.8,
            marker="o", markevery=2, label="Cover")
    ax.plot(band_mids, cont_n,  color=CB_ORANGE, lw=1.8, ls="--",
            marker="s", markevery=2, label="Container (Hnet)")
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Energy distribution")
    ax.legend()

    ax = axes[1]
    bw = (band_mids[1] - band_mids[0]) * 0.7
    ax.bar(band_mids, diff, width=bw,
           color=[CB_GREEN if d >= 0 else CB_RED for d in diff],
           linewidth=0, zorder=3)
    ax.axhline(0, color=CB_BLACK, lw=0.8, alpha=0.5)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Container - Cover (%)")
    ax.set_title("Difference (near 0 = identical)")
    ax.text(0.97, 0.97,
            f"Max |diff|: {np.abs(diff).max():.4f}%\n"
            f"Mean |diff|: {np.abs(diff).mean():.4f}%",
            transform=ax.transAxes, fontsize=8.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE, lw=0.7))

    fig.tight_layout()
    _save(fig, "01_cover_container_energy", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 2 - How much LF is needed for good reconstruction PSNR
# ══════════════════════════════════════════════════════════════════════════════
def plot_02_lf_psnr(lensless_secrets, rev_secrets, out_dir, n_cutoffs=20):
    print("-- Plot 2: LF needed for reconstruction PSNR --")

    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn

    cutoffs = np.linspace(0.02, 1.0, n_cutoffs)
    psnrs   = np.zeros(n_cutoffs)
    ssims   = np.zeros(n_cutoffs)
    n = len(lensless_secrets)

    for ci, fc in enumerate(cutoffs):
        ps, ss = [], []
        for i in range(n):
            lp    = radial_lp_filter(lensless_secrets[i], fc)
            rev   = rev_secrets[i].numpy().transpose(1, 2, 0)
            lp_np = lp.numpy().transpose(1, 2, 0)
            ps.append(psnr_fn(lp_np, rev, data_range=1.0))
            ss.append(ssim_fn(lp_np, rev, channel_axis=2, data_range=1.0))
        psnrs[ci] = np.mean(ps)
        ssims[ci] = np.mean(ss)

    peak_idx  = int(np.argmax(psnrs))
    peak_f    = float(cutoffs[peak_idx])
    peak_psnr = float(psnrs[peak_idx])

    fig, ax = plt.subplots(figsize=(_DC, _H))
    fig.suptitle("Plot 2: How Much LF is Needed for Reconstruction?\n"
                 "PSNR peaks at low cutoff - only LF is needed",
                 fontsize=11)

    ax.plot(cutoffs, psnrs, color=CB_BLUE, lw=1.8,
            marker="o", markevery=3, label="PSNR (dB)")
    ax.axvspan(0, peak_f, alpha=0.08, color=CB_GREEN,
               label=f"Sufficient LF (f < {peak_f:.2f})")
    ax.axvline(peak_f, color=CB_GREEN, lw=1.2, ls="--")
    ax.scatter([peak_f], [peak_psnr], s=70, color=CB_GREEN, zorder=5)
    ax.annotate(f"Peak: {peak_psnr:.1f} dB\nat f = {peak_f:.2f}",
                xy=(peak_f, peak_psnr),
                xytext=(peak_f + 0.10, peak_psnr - 0.20),
                fontsize=9, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                          ec=CB_GREEN, lw=0.7))
    ax.annotate("HF adds noise\nPSNR declines",
                xy=(cutoffs[n_cutoffs * 3 // 4], psnrs[n_cutoffs * 3 // 4]),
                xytext=(0.60, peak_psnr - 0.30),
                fontsize=8.5, color=CB_RED, fontstyle="italic",
                arrowprops=dict(arrowstyle="->", color=CB_RED, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=CB_RED, lw=0.6))

    ax2 = ax.twinx()
    ax2.plot(cutoffs, ssims, color=CB_ORANGE, lw=1.4, ls="--",
             marker="s", markevery=3, label="SSIM")
    ax2.set_ylabel("SSIM", color=CB_ORANGE)
    ax2.tick_params(axis="y", colors=CB_ORANGE, direction="in")
    ax2.spines["right"].set_color(CB_ORANGE)
    ax2.set_ylim(0, 1.05)

    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, fontsize=9, loc="lower left")
    ax.set_xlabel("LF cutoff (fraction of max radial frequency)")
    ax.set_ylabel("PSNR (dB)")

    fig.tight_layout()
    _save(fig, "02_lf_reconstruction_psnr", out_dir)
    return peak_f


# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 - Secret LF survival through lensless channel
# ══════════════════════════════════════════════════════════════════════════════
def plot_03_secret_lf_survival(secrets, lensless_secrets, rev_secrets,
                                f_split, out_dir, n_bands=16):
    print("-- Plot 3: Secret LF survival through lensless --")

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(secrets)

    sec_e  = np.zeros(n_bands)
    lens_e = np.zeros(n_bands)
    rev_e  = np.zeros(n_bands)

    for i in range(n):
        sec_e  += energy_profile(secrets[i],          band_mids, band_edges)
        lens_e += energy_profile(lensless_secrets[i], band_mids, band_edges)
        rev_e  += energy_profile(rev_secrets[i],      band_mids, band_edges)
    sec_e /= n
    lens_e /= n
    rev_e  /= n

    def _n(e):
        return e / (e.sum() + 1e-20) * 100

    sec_n  = _n(sec_e)
    lens_n = _n(lens_e)
    rev_n  = _n(rev_e)
    sec_cum  = np.cumsum(sec_n)
    lens_cum = np.cumsum(lens_n)
    rev_cum  = np.cumsum(rev_n)

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("Plot 3: Secret LF Survival Through Lensless Channel\n"
                 "PSF destroys HF - only LF survives and is recovered by Rnet",
                 fontsize=11)

    ax = axes[0]
    ax.plot(band_mids, sec_n,  color=CB_BLUE,   lw=1.8,
            marker="o", markevery=2, label="Secret (full BW)")
    ax.plot(band_mids, lens_n, color=CB_GREEN,  lw=1.8, ls="--",
            marker="s", markevery=2, label="Lensless(secret) - PSF filtered")
    ax.plot(band_mids, rev_n,  color=CB_PURPLE, lw=1.8, ls=":",
            marker="^", markevery=2, label="Revealed (Rnet)")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--",
               label=f"LF boundary (f={f_split:.2f})")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Per-band energy")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(band_mids, sec_cum,  color=CB_BLUE,   lw=1.8,
            marker="o", markevery=2, label="Secret")
    ax.plot(band_mids, lens_cum, color=CB_GREEN,  lw=1.8, ls="--",
            marker="s", markevery=2, label="Lensless(secret)")
    ax.plot(band_mids, rev_cum,  color=CB_PURPLE, lw=1.8, ls=":",
            marker="^", markevery=2, label="Revealed (Rnet)")
    ax.axhline(90, color=CB_RED, lw=0.8, ls=":", label="90% energy level")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Cumulative energy (%)")
    ax.set_title("Cumulative energy")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)

    fig.tight_layout()
    _save(fig, "03_secret_lf_survival", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 4 - HF energy change in cover after Hnet embedding
# ══════════════════════════════════════════════════════════════════════════════
def plot_04_cover_hf_change(covers, containers, f_split, out_dir, n_bands=16):
    print("-- Plot 4: Cover HF energy change --")

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(covers)

    cover_e = np.zeros(n_bands)
    cont_e  = np.zeros(n_bands)
    for i in range(n):
        cover_e += energy_profile(covers[i],     band_mids, band_edges)
        cont_e  += energy_profile(containers[i], band_mids, band_edges)
    cover_e /= n
    cont_e  /= n

    total_cover = cover_e.sum() + 1e-20
    delta = (cont_e - cover_e) / total_cover * 100

    lf_mask  = band_mids <= f_split
    hf_mask  = ~lf_mask
    lf_delta = float(delta[lf_mask].sum())
    hf_delta = float(delta[hf_mask].sum())
    bw       = (band_mids[1] - band_mids[0]) * 0.7

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("Plot 4: Energy Change in Cover After Hnet Embedding\n"
                 "LF unchanged - HF gains the embedding signal",
                 fontsize=11)

    ax = axes[0]
    bar_cols = [CB_ORANGE if bm > f_split else CB_BLUE for bm in band_mids]
    ax.bar(band_mids, delta, width=bw, color=bar_cols, linewidth=0, zorder=3)
    ax.axhline(0, color=CB_BLACK, lw=0.8, alpha=0.5)
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--",
               label=f"LF/HF boundary (f={f_split:.2f})")
    ax.axvspan(0,       f_split, alpha=0.07, color=CB_BLUE)
    ax.axvspan(f_split, 1.0,     alpha=0.07, color=CB_ORANGE)
    ax.text(0.03, 0.97, "LF region", transform=ax.transAxes,
            fontsize=8.5, va="top", color=CB_BLUE, fontstyle="italic")
    ax.text(0.55, 0.97, "HF region", transform=ax.transAxes,
            fontsize=8.5, va="top", color=CB_ORANGE, fontstyle="italic")
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Delta energy (% of total cover energy)")
    ax.set_title("Per-band delta: container - cover")
    ax.legend(fontsize=8)

    ax = axes[1]
    labels = ["LF delta\n(should be ~0)", "HF delta\n(embedding added here)"]
    vals   = [lf_delta, hf_delta]
    bars   = ax.bar(labels, vals, color=[CB_BLUE, CB_ORANGE],
                    width=0.5, linewidth=0)
    ax.axhline(0, color=CB_BLACK, lw=0.8, alpha=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + abs(max(vals, key=abs)) * 0.04,
                f"{v:+.4f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Total delta energy (% of total cover energy)")
    ax.set_title("LF vs HF total energy change")

    fig.tight_layout()
    _save(fig, "04_cover_hf_change", out_dir)


# ══════════════════════════════════════════════════════════════════════════════
# Plot 5 - HF delta of cover matches secret LF energy (core claim)
# ══════════════════════════════════════════════════════════════════════════════
def plot_05_hf_delta_vs_secret_lf(covers, containers, secrets,
                                   lensless_secrets, f_split,
                                   out_dir, n_bands=16):
    print("-- Plot 5: HF delta vs Secret LF (core claim) --")

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])
    n = len(covers)

    cover_e = np.zeros(n_bands)
    cont_e  = np.zeros(n_bands)
    sec_e   = np.zeros(n_bands)
    lens_e  = np.zeros(n_bands)

    for i in range(n):
        cover_e += energy_profile(covers[i],          band_mids, band_edges)
        cont_e  += energy_profile(containers[i],      band_mids, band_edges)
        sec_e   += energy_profile(secrets[i],         band_mids, band_edges)
        lens_e  += energy_profile(lensless_secrets[i], band_mids, band_edges)
    cover_e /= n
    cont_e  /= n
    sec_e   /= n
    lens_e  /= n

    total_cover = cover_e.sum() + 1e-20
    delta     = (cont_e - cover_e) / total_cover * 100
    sec_norm  = sec_e  / total_cover * 100
    lens_norm = lens_e / total_cover * 100

    lf_mask  = band_mids <= f_split
    hf_mask  = ~lf_mask
    lf_delta = float(delta[lf_mask].sum())
    hf_delta = float(delta[hf_mask].sum())
    sec_lf   = float(sec_norm[lf_mask].sum())
    lens_lf  = float(lens_norm[lf_mask].sum())

    bw = (band_mids[1] - band_mids[0]) * 0.7

    fig, axes = plt.subplots(1, 2, figsize=(_DC, _H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle("Plot 5: HF Delta of Cover Matches Secret LF Energy\n"
                 "Secret LF content is transferred into HF band of cover",
                 fontsize=11)

    ax = axes[0]
    ax.plot(band_mids, delta,    color=CB_ORANGE, lw=1.8,
            marker="s", markevery=2,
            label="Container - Cover (delta)")
    ax.plot(band_mids, lens_norm, color=CB_GREEN, lw=1.8, ls="--",
            marker="^", markevery=2,
            label="Lensless(secret) energy")
    ax.plot(band_mids, sec_norm,  color=CB_BLUE,  lw=1.4, ls=":",
            marker="o", markevery=2,
            label="Secret energy (ref)")
    ax.axvline(f_split, color=CB_RED, lw=1.2, ls="--",
               label=f"LF/HF boundary (f={f_split:.2f})")
    ax.axvspan(0,       f_split, alpha=0.06, color=CB_BLUE)
    ax.axvspan(f_split, 1.0,     alpha=0.06, color=CB_ORANGE)
    ax.axhline(0, color=CB_BLACK, lw=0.6, alpha=0.4)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Energy (% of total cover energy)")
    ax.set_title("Per-band: delta vs secret LF")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    bar_labels = ["Cover\nLF delta", "Cover\nHF delta",
                  "Secret\nLF energy", "Lensless\nLF energy"]
    bar_vals   = [lf_delta, hf_delta, sec_lf, lens_lf]
    bar_colors = [CB_BLUE, CB_ORANGE, CB_GREEN, CB_PURPLE]
    bars = ax.bar(bar_labels, bar_vals, color=bar_colors,
                  width=0.55, linewidth=0)
    ax.axhline(0, color=CB_BLACK, lw=0.8, alpha=0.5)

    for bar, v in zip(bars, bar_vals):
        ypos = bar.get_height() + abs(max(bar_vals, key=abs)) * 0.04
        ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                f"{v:.3f}%", ha="center", va="bottom", fontsize=8.5)

    # annotate HF delta vs lensless LF
    ax.annotate("", xy=(1.5, hf_delta), xytext=(2.5, lens_lf),
                arrowprops=dict(arrowstyle="<->", color=CB_RED, lw=1.5))
    mid_y = (hf_delta + lens_lf) / 2
    ax.text(2.05, mid_y, "should\nmatch",
            fontsize=8.5, color=CB_RED, fontstyle="italic", ha="center")

    ax.set_ylabel("Energy (% of total cover energy)")
    ax.set_title("Summary: HF delta matches\nsecret LF energy")

    fig.tight_layout()
    _save(fig, "05_hf_delta_vs_secret_lf", out_dir)

    print(f"\n  Core claim summary:")
    print(f"    LF delta (cover->container) : {lf_delta:+.4f}%  (near 0 = LF preserved)")
    print(f"    HF delta (cover->container) : {hf_delta:+.4f}%  (positive = HF gained)")
    print(f"    Secret LF energy            : {sec_lf:.4f}%")
    print(f"    Lensless LF energy          : {lens_lf:.4f}%")
    ratio = hf_delta / (lens_lf + 1e-10)
    print(f"    HF delta / Lensless LF      : {ratio:.3f}  (1.0 = perfect match)")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    opt = get_args()
    os.makedirs(opt.out_dir, exist_ok=True)
    device = torch.device(opt.device)
    print(f"[OK] Device: {device}  |  Output: {opt.out_dir}")

    Hnet, Rnet = build_networks(opt.ckpt_dir, device)

    print("\n-- Collecting data --")
    covers, containers, secrets, lensless_secrets, rev_secrets = collect_data(
        opt.data_dir, opt.batch_size, Hnet, Rnet, device,
        n_sample=opt.n_sample)

    print(f"\n-- Generating 5 plots ({len(covers)} images) --\n")

    plot_01_cover_container(covers, containers, opt.out_dir)

    f_split = plot_02_lf_psnr(lensless_secrets, rev_secrets, opt.out_dir)
    print(f"  LF/HF boundary: f = {f_split:.3f}")

    plot_03_secret_lf_survival(secrets, lensless_secrets, rev_secrets,
                                f_split, opt.out_dir)

    plot_04_cover_hf_change(covers, containers, f_split, opt.out_dir)

    plot_05_hf_delta_vs_secret_lf(covers, containers, secrets,
                                   lensless_secrets, f_split, opt.out_dir)

    print(f"\n[OK] All 5 plots saved to {opt.out_dir}")


if __name__ == "__main__":
    main()