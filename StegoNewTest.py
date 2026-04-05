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
    p.add_argument("--out_dir",    default="./eval_output_paired")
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
    secrets, lensless_list, covers, containers, rev_list, rec_lens_list = [], [], [], [], [], []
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
            # forward_h_r calls lenslessConverter internally.
            # result[6] is the real lensless output from the module.
            # Do not catch exceptions here — if forward_h_r fails the
            # lensless signals would be invalid and all analysis wrong.
            result = forward_h_r(Hnet, Rnet, cov_b, sec_b,
                                 device, stage_train=False)
            # forward_h_r returns:
            # [0] container   — Hnet output (stego cover)
            # [1] int_cont    — intermediate
            # [2] loss_H
            # [3] rev_secret  — Rnet output, lensless domain
            # [4] rev_partial — V7 partial reconstruction, scene domain  ← use this
            # [5] loss_R
            # [6] lensless    — lenslessConverter output of secret
            cont = result[0]   # container  — Hnet checkpoint
            rev  = result[4]   # rev_partial — Rnet + V7 scene domain reconstruction
            lens = result[6]   # lensless   — lenslessConverter module
        else:
            cont     = Hnet(cov_b, sec_b)
            rev      = Rnet(cont)
            lens     = sec_b
            rec_lens = sec_b

        if _NETS_AVAILABLE:
            # V7 partial reconstruction of ground-truth lensless
            # This gives scene-domain reference matching rev_partial domain
            rec_lens = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lens)

        for i in range(cov_b.size(0)):
            if collected >= n_sample: break
            secrets.append(sec_b[i].cpu().clamp(0,1))
            lensless_list.append(lens[i].cpu().clamp(0,1))
            covers.append(cov_b[i].cpu().clamp(0,1))
            containers.append(cont[i].cpu().clamp(0,1))
            rev_list.append(rev[i].cpu().clamp(0,1))
            rec_lens_list.append(rec_lens[i].cpu().clamp(0,1))
            collected += 1
        print(f"  {collected}/{n_sample}", end="\r")

    print(f"\n  Collected {collected} pairs.")
    if collected == 0:
        raise RuntimeError("No data — check data_dir.")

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
    lens_rev_psnr  = np.mean([_psnr(rec_lens_list[i], rev_list[i])for i in range(n_check)])

    print(f"\n  [verify] Signal checks (PSNR between pairs):")
    print(f"    Cover vs Container  : {cov_cont_psnr:.1f} dB  "
          f"({'OK — embedding present' if 25 < cov_cont_psnr < 50 else 'WARN'})")
    print(f"    Secret vs Lensless  : {sec_lens_psnr:.1f} dB  "
          f"({'OK — PSF conversion happened' if sec_lens_psnr < 35 else 'WARN — lensless may be raw secret'})")
    print(f"    rec_lensless vs rev_partial: {lens_rev_psnr:.1f} dB  "
          f"({'OK — Rnet recovery active' if lens_rev_psnr > 8 else 'WARN'})")

    if sec_lens_psnr > 40:
        print("  [WARN] Secret ≈ Lensless — lensless conversion may have failed!")
        print("         Section 1 MTF analysis will be incorrect.")

    return secrets, lensless_list, covers, containers, rev_list, rec_lens_list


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
_H = 2.8   # row height

def _save(fig, stem, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"))
        print(f"  [OK] {stem}.{ext}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Lensless Conversion Analysis
# Goal: show what the PSF does to the secret image before any steganography
#
#  Plot A — MTF: PSF frequency response, defines f_split
#  Plot B — Energy loss: how much energy is lost per band
#  Plot C — Max PSNR: best achievable reconstruction vs LF cutoff
# ══════════════════════════════════════════════════════════════════════════════
def section1_lensless_analysis(secrets, lensless_list, out_dir, n_bands=32):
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
    f_split = float(band_mids[below5[0]]) if len(below5) else 0.15
    lf_mask = band_mids <= f_split

    # f50: first band where MTF < 0.5
    below50 = np.where(mtf < 0.5)[0]
    f50 = float(band_mids[below50[0]]) if len(below50) else f_split * 0.4

    print(f"  PSF f50    = {f50:.3f}")
    print(f"  PSF f_split (MTF<5%) = {f_split:.3f}")

    # ── Plot 1A: MTF curve ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.55, _H))
    fig.suptitle("PSF Modulation Transfer Function", fontsize=10)

    ax.plot(band_mids, mtf * 100, color=CB_BLUE, lw=2.0,
            label="MTF — lensless/secret energy ratio")
    ax.axhline(50, color=CB_BLACK, lw=0.8, ls=":", alpha=0.6, label=f"50% → f₅₀={f50:.2f}")
    ax.axhline(5,  color=CB_RED,   lw=0.8, ls="--",           label=f"5%  → f_split={f_split:.2f}")
    ax.axvline(f50,     color=CB_BLACK, lw=0.8, ls=":", alpha=0.5)
    ax.axvline(f_split, color=CB_RED,   lw=1.0, ls="--", alpha=0.8)
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.text(f_split * 0.45, 92, "LF", ha="center", fontsize=9,
            color=CB_GREEN, fontweight="bold")
    ax.text(f_split + (1-f_split)*0.3, 92, "HF", ha="center", fontsize=9,
            color=CB_ORANGE, fontweight="bold")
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

    lf_energy_pct   = float(lens_n[lf_mask].sum())
    total_loss_pct  = 100.0 - float(lens_e.sum() / (sec_e.sum() + 1e-20) * 100)

    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.38})
    fig.suptitle(
        f"Energy Distribution: Secret vs Lensless  "
        f"(LF retained: {lf_energy_pct:.1f}%,  total loss: {total_loss_pct:.1f}%)",
        fontsize=10)

    ax = axes[0]
    ax.plot(band_mids, sec_n,  color=CB_BLUE,  lw=1.6, marker="o", markevery=4,
            label="Secret (original)")
    ax.plot(band_mids, lens_n, color=CB_GREEN, lw=1.6, marker="s", markevery=4,
            ls="--", label="Lensless (after PSF)")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--", label=f"f_split={f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.set_title("Per-band energy shape")
    ax.legend()

    ax = axes[1]
    bw = (band_mids[1] - band_mids[0]) * 0.7
    bar_colors = [CB_GREEN if bm <= f_split else CB_RED for bm in band_mids]
    ax.bar(band_mids, retention * 100, width=bw, color=bar_colors,
           linewidth=0, zorder=3)
    ax.axhline(100, color=CB_BLACK, lw=0.7, ls=":", alpha=0.5, label="No loss")
    ax.axhline(5,   color=CB_RED,   lw=0.7, ls="--", alpha=0.7, label="5% threshold")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(fc=CB_GREEN, label=f"LF retained (f < {f_split:.2f})"),
        Patch(fc=CB_RED,   label="HF destroyed"),
    ], loc="upper right")
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Energy retained (%)")
    ax.set_title("PSF energy retention per band")
    ax.set_ylim(0, 115)
    fig.tight_layout()
    _save(fig, "1B_energy_loss", subdir)

    # ── Plot 1C: Max PSNR from lensless reconstruction vs LF cutoff ──────
    print("  Computing max reconstruction PSNR vs LF cutoff...")
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity  as ssim_fn

    _has_recon = False
    if _NETS_AVAILABLE:
        try:
            from lensless.lenslessConverterTwo import reconstruct_an_image
            from PIL import Image as _PIL
            _has_recon = True
        except Exception as e:
            print(f"  [warn] reconstruct_an_image not available: {e}")

    n_cutoffs = 20
    cutoffs   = np.linspace(0.02, 1.0, n_cutoffs)
    psnrs     = np.zeros(n_cutoffs)
    ssims     = np.zeros(n_cutoffs)

    for ci, fc in enumerate(cutoffs):
        ps, ss = [], []
        for sec, lens in zip(secrets, lensless_list):
            lp = radial_lp_filter(lens, fc)
            if _has_recon:
                lp_u8 = (lp.numpy().transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
                recon  = reconstruct_an_image(_PIL.fromarray(lp_u8, "RGB"))
                r_np   = recon.astype(np.float32) / 255.0
            else:
                r_np = lp.numpy().transpose(1,2,0)
            s_np = sec.numpy().transpose(1,2,0)
            if s_np.shape != r_np.shape:
                rp = Image.fromarray((r_np*255).clip(0,255).astype(np.uint8))
                rp = rp.resize((s_np.shape[1], s_np.shape[0]))
                r_np = np.array(rp).astype(np.float32)/255.0
            ps.append(psnr_fn(s_np, r_np, data_range=1.0))
            ss.append(ssim_fn(s_np, r_np, channel_axis=2, data_range=1.0))
        psnrs[ci] = np.mean(ps)
        ssims[ci] = np.mean(ss)

    peak_idx   = int(np.argmax(psnrs))
    peak_f     = float(cutoffs[peak_idx])
    peak_psnr  = float(psnrs[peak_idx])
    full_psnr  = float(psnrs[-1])

    print(f"  Peak PSNR = {peak_psnr:.2f} dB at f = {peak_f:.2f}")
    print(f"  Full-BW PSNR = {full_psnr:.2f} dB")

    fig, ax = plt.subplots(figsize=(_W * 0.65, _H))
    fig.suptitle("Max Achievable PSNR from Lensless Reconstruction", fontsize=10)

    ax.plot(cutoffs, psnrs, color=CB_BLUE, lw=1.8, marker="o", markevery=3,
            label="PSNR (dB)")
    ax.axvline(peak_f, color=CB_GREEN, lw=1.2, ls="--", alpha=0.9)
    ax.scatter([peak_f], [peak_psnr], s=60, color=CB_GREEN, zorder=5)
    ax.annotate(f"Peak {peak_psnr:.1f} dB\nf = {peak_f:.2f}",
                xy=(peak_f, peak_psnr),
                xytext=(peak_f + 0.12, peak_psnr - 0.15),
                fontsize=8, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CB_GREEN, lw=0.7))
    ax.axvspan(0, peak_f, alpha=0.07, color=CB_GREEN,
               label=f"Sufficient LF (f < {peak_f:.2f})")

    ax2 = ax.twinx()
    ax2.plot(cutoffs, ssims, color=CB_ORANGE, lw=1.4, ls="--",
             marker="s", markevery=3, label="SSIM")
    ax2.set_ylabel("SSIM", color=CB_ORANGE)
    ax2.tick_params(axis="y", colors=CB_ORANGE, direction="in")
    ax2.spines["right"].set_color(CB_ORANGE)
    ax2.set_ylim(0, 1.05)

    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, loc="lower left")
    ax.set_xlabel("LF cutoff (fraction of max radial frequency)")
    ax.set_ylabel("PSNR (dB)")
    fig.tight_layout()
    _save(fig, "1C_max_psnr", subdir)

    print(f"\n  Section 1 summary:")
    print(f"    PSF f50             : {f50:.3f}")
    print(f"    PSF f_split (5%)    : {f_split:.3f}")
    print(f"    LF energy retained  : {lf_energy_pct:.1f}%")
    print(f"    Total energy loss   : {total_loss_pct:.1f}%")
    print(f"    Max recon PSNR      : {peak_psnr:.2f} dB  at f={peak_f:.2f}")

    return f_split, peak_f


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Cover / Container Pair Analysis
# Goal: show Hnet embedding is invisible in frequency domain
#
#  Plot A — Cover vs Container energy profiles
#  Plot B — Per-band delta with LF/HF split
#  Plot C — Statistical summary (Pearson r, KL divergence)
# ══════════════════════════════════════════════════════════════════════════════
def section2_cover_container(covers, containers, f_split, out_dir, n_bands=16):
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

    # ── Plot 2A: normalised energy profiles ──────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    fig.suptitle("Cover vs Container — Frequency Energy Profile", fontsize=10)

    ax.plot(band_mids, cov_n,  color=CB_BLUE,   lw=1.6, marker="o", markevery=2,
            label="Cover")
    ax.plot(band_mids, cont_n, color=CB_ORANGE, lw=1.6, marker="s", markevery=2,
            ls="--", label="Container (Hnet)")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--", label=f"f_split = {f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.06, color=CB_GREEN)
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.text(0.98, 0.96,
            f"Pearson r = {r_val:.4f}\nKL = {kl:.4f} nats",
            transform=ax.transAxes, fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_BLUE, lw=0.7))
    ax.legend()
    fig.tight_layout()
    _save(fig, "2A_energy_profiles", subdir)

    # ── Plot 2B: absolute delta per band + LF/HF summary ─────────────────
    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})
    fig.suptitle("Container - Cover: Absolute Energy Change", fontsize=10)

    ax = axes[0]
    bar_cols = [CB_BLUE if bm <= f_split else CB_ORANGE for bm in band_mids]
    ax.bar(band_mids, delta_abs, width=bw, color=bar_cols, linewidth=0, zorder=3)
    ax.axhline(0, color=CB_BLACK, lw=0.7, alpha=0.5)
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--", label=f"f_split = {f_split:.2f}")
    ax.axvspan(0,       f_split, alpha=0.06, color=CB_BLUE)
    ax.axvspan(f_split, 1.0,     alpha=0.06, color=CB_ORANGE)
    ax.text(0.04, 0.94, "LF", transform=ax.transAxes,
            fontsize=9, color=CB_BLUE, fontweight="bold", va="top")
    ax.text(0.60, 0.94, "HF", transform=ax.transAxes,
            fontsize=9, color=CB_ORANGE, fontweight="bold", va="top")
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Absolute delta (% of cover total energy)")
    ax.set_title("Per-band absolute difference")
    ax.legend()
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.4f}%"))

    ax = axes[1]
    labels = ["LF delta\n(near 0 = preserved)", "HF delta\n(sign shows direction)"]
    vals   = [lf_delta, hf_delta]
    cols   = [CB_BLUE, CB_ORANGE]
    bars   = ax.bar(labels, vals, color=cols, width=0.45, linewidth=0)
    ax.axhline(0, color=CB_BLACK, lw=0.7, alpha=0.5)
    yrange = max(abs(lf_delta), abs(hf_delta))
    for bar, v in zip(bars, vals):
        yoff = yrange * 0.08
        ax.text(bar.get_x() + bar.get_width()/2,
                v + (yoff if v >= 0 else -yoff),
                f"{v:+.5f}%",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("Total absolute delta (% of cover total)")
    ax.set_title("LF vs HF total change")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.4f}%"))
    fig.tight_layout()
    _save(fig, "2B_lf_hf_delta", subdir)

    print(f"\n  Section 2 summary:")
    print(f"    Pearson r (cover vs container): {r_val:.4f}  — near 1.0 = invisible")
    print(f"    LF delta: {lf_delta:+.6f}%  — near 0 = LF preserved")
    print(f"    HF delta: {hf_delta:+.6f}%  — direction shows embedding location")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Secret Restoration Analysis
# Goal: show how much of the secret survives the full steganographic pipeline
#
#  Plot A — Lensless vs Rnet output energy (what Rnet recovers)
#  Plot B — Cumulative energy: how much LF is preserved by Rnet
#  Plot C — Pipeline energy flow: fraction of secret at each stage
# ══════════════════════════════════════════════════════════════════════════════
def section3_secret_restoration(secrets, lensless_list, rev_list, rec_lens_list,
                                  f_split, out_dir, n_bands=16):
    """
    Section 3: Secret Restoration Analysis

    Two separate same-domain comparisons:

    A) Lensless domain — what the PSF captures vs what Rnet outputs
       Compare: lensless(secret)  vs  rev_secret (result[3], Rnet lensless output)
       BUT we only have rev_partial (scene domain) so we compare in scene domain:

    B) Scene domain — V7 reconstruction quality
       Compare: V7(lensless)  vs  V7(Rnet)
       Both passed through same V7 reconstruction → fair comparison

    NOTE: We never compare energy across domains (pixel vs lensless vs scene).
    """
    print("\n=== Section 3: Secret Restoration Analysis ===")
    from scipy.stats import pearsonr
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity  as ssim_fn

    subdir = os.path.join(out_dir, "03_secret_restoration")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])

    # ── Domain A: lensless domain ─────────────────────────────────────────
    # lensless(secret) vs lensless(secret passed through stego pipeline)
    # Both in lensless domain → fair energy comparison
    lens_e = mean_profiles(lensless_list, band_mids, band_edges)

    # ── Domain B: scene domain ────────────────────────────────────────────
    # rec_lensless = V7(lensless) — ground truth
    # rev_partial  = V7(Rnet)     — steganographic recovery
    # Both produced by same V7 function → fair energy comparison
    rec_e = mean_profiles(rec_lens_list, band_mids, band_edges)
    rev_e = mean_profiles(rev_list,      band_mids, band_edges)

    def _n(e): return e / (e.sum() + 1e-20) * 100
    lens_n = _n(lens_e)
    rec_n  = _n(rec_e)   # GT scene
    rev_n  = _n(rev_e)   # recovered scene

    rec_cum = np.cumsum(rec_n)
    rev_cum = np.cumsum(rev_n)

    lf_mask = band_mids <= f_split

    # statistics — scene domain comparison only
    r_val, _ = pearsonr(rec_n, rev_n)
    rec_lf   = float(rec_n[lf_mask].sum())   # GT scene LF %
    rev_lf   = float(rev_n[lf_mask].sum())   # recovered scene LF %
    lf_pres  = rev_lf / max(rec_lf, 1e-6)    # how much GT LF was recovered

    # PSNR between GT and recovered (scene domain)
    psnrs = [psnr_fn(rec_lens_list[i].numpy().transpose(1,2,0),
                     rev_list[i].numpy().transpose(1,2,0),
                     data_range=1.0)
             for i in range(len(rev_list))]
    ssims = [ssim_fn(rec_lens_list[i].numpy().transpose(1,2,0),
                     rev_list[i].numpy().transpose(1,2,0),
                     channel_axis=2, data_range=1.0)
             for i in range(len(rev_list))]
    mean_psnr = float(np.mean(psnrs))
    mean_ssim = float(np.mean(ssims))

    # lensless domain: what % of lensless energy is in LF band
    lens_lf_pct = float(lens_n[lf_mask].sum())

    print(f"  [Scene domain comparison: V7(lensless) vs V7(Rnet)]")
    print(f"  PSNR (GT vs recovered)  : {mean_psnr:.2f} dB")
    print(f"  SSIM (GT vs recovered)  : {mean_ssim:.4f}")
    print(f"  GT LF energy            : {rec_lf:.1f}%")
    print(f"  Recovered LF energy     : {rev_lf:.1f}%")
    print(f"  LF preservation         : {lf_pres*100:.1f}%")
    print(f"  Pearson r               : {r_val:.4f}")
    print(f"  [Lensless domain]")
    print(f"  Lensless LF energy      : {lens_lf_pct:.1f}% of lensless total")

    # ── Plot 3A: scene domain energy profiles ─────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    fig.suptitle("Scene Domain Recovery — V7(lensless) vs V7(Rnet)", fontsize=10)

    ax.plot(band_mids, rec_n, color=CB_GREEN,  lw=1.6, marker="o", markevery=2,
            label="V7(lensless) — ground truth")
    ax.plot(band_mids, rev_n, color=CB_PURPLE, lw=1.6, marker="s", markevery=2,
            ls="--", label="V7(Rnet) — recovered")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--",
               label=f"f_split = {f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.text(0.98, 0.96,
            f"PSNR = {mean_psnr:.1f} dB\n"
            f"SSIM = {mean_ssim:.3f}\n"
            f"Pearson r = {r_val:.4f}",
            transform=ax.transAxes, fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_GREEN, lw=0.7))
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.legend()
    fig.tight_layout()
    _save(fig, "3A_scene_domain_energy", subdir)

    # ── Plot 3B: cumulative energy (scene domain) ─────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    fig.suptitle("Cumulative Energy — Scene Domain", fontsize=10)

    ax.plot(band_mids, rec_cum, color=CB_GREEN,  lw=1.6, marker="o", markevery=2,
            label="V7(lensless) — GT")
    ax.plot(band_mids, rev_cum, color=CB_PURPLE, lw=1.6, marker="s", markevery=2,
            ls="--", label="V7(Rnet) — recovered")
    ax.axhline(90, color=CB_BLACK, lw=0.7, ls=":", alpha=0.5, label="90% level")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--",
               label=f"f_split = {f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)

    idx = int(np.argmin(np.abs(band_mids - f_split)))
    ax.annotate(f"GT: {rec_cum[idx]:.1f}%",
                xy=(band_mids[idx], rec_cum[idx]),
                xytext=(f_split + 0.07, rec_cum[idx] - 12),
                fontsize=8, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.7))
    ax.annotate(f"Recovered: {rev_cum[idx]:.1f}%",
                xy=(band_mids[idx], rev_cum[idx]),
                xytext=(f_split + 0.07, rev_cum[idx] - 12),
                fontsize=8, color=CB_PURPLE,
                arrowprops=dict(arrowstyle="->", color=CB_PURPLE, lw=0.7))
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Cumulative energy (%)")
    ax.set_ylim(0, 108)
    ax.legend()
    fig.tight_layout()
    _save(fig, "3B_cumulative_energy", subdir)

    # ── Plot 3C: within-domain summary bars ───────────────────────────────
    # Two separate comparisons, never crossing domains
    fig, axes = plt.subplots(1, 2, figsize=(_W, _H),
                              gridspec_kw={"wspace": 0.42})
    fig.suptitle("Recovery Quality Summary", fontsize=10)

    # Left: scene domain LF energy comparison (same domain)
    ax = axes[0]
    ax.bar(["V7(lensless)\nGT", "V7(Rnet)\nRecovered"],
           [rec_lf, rev_lf],
           color=[CB_GREEN, CB_PURPLE], width=0.45, linewidth=0)
    for x, v in enumerate([rec_lf, rev_lf]):
        ax.text(x, v + 1, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_ylabel("LF band energy (% of signal total)")
    ax.set_title(f"LF energy: scene domain\npreservation = {lf_pres*100:.1f}%")
    ax.set_ylim(0, max(rec_lf, rev_lf) * 1.25)

    # Right: PSNR and SSIM
    ax = axes[1]
    ax.axis("off")
    metrics = [
        ("PSNR (GT vs Recovered)", f"{mean_psnr:.2f} dB"),
        ("SSIM", f"{mean_ssim:.4f}"),
        ("LF preservation", f"{lf_pres*100:.1f}%"),
        ("Pearson r", f"{r_val:.4f}"),
        ("Lensless LF energy", f"{lens_lf_pct:.1f}%"),
    ]
    for i, (label, val) in enumerate(metrics):
        y = 0.85 - i * 0.18
        ax.text(0.05, y, label, transform=ax.transAxes,
                fontsize=9, va="center", color="#444444")
        ax.text(0.95, y, val, transform=ax.transAxes,
                fontsize=10, va="center", ha="right",
                fontweight="bold", color=CB_BLUE)
        ax.axhline(y - 0.08, xmin=0.02, xmax=0.98,
                   color="#EEEEEE", lw=0.8,
                   transform=ax.transAxes)
    ax.set_title("Key metrics (scene domain)", fontsize=9)

    fig.tight_layout()
    _save(fig, "3C_recovery_summary", subdir)

    print(f"\n  Section 3 summary (same-domain comparisons only):")
    print(f"    Scene PSNR (GT vs recovered): {mean_psnr:.2f} dB")
    print(f"    Scene SSIM                  : {mean_ssim:.4f}")
    print(f"    LF preservation (scene)     : {lf_pres*100:.1f}%")
    print("\n=== Section 3: Secret Restoration Analysis ===")
    from scipy.stats import pearsonr
    subdir = os.path.join(out_dir, "03_secret_restoration")
    os.makedirs(subdir, exist_ok=True)

    band_edges = np.linspace(0, 1, n_bands + 1)
    band_mids  = 0.5 * (band_edges[:-1] + band_edges[1:])

    # All in scene domain — rec_lens and rev are both V7 reconstructed
    rec_e  = mean_profiles(rec_lens_list, band_mids, band_edges)  # ground truth
    rev_e  = mean_profiles(rev_list,      band_mids, band_edges)  # recovered
    lens_e = mean_profiles(lensless_list, band_mids, band_edges)  # lensless domain ref
    sec_e  = mean_profiles(secrets,       band_mids, band_edges)  # original secret

    def _n(e): return e / (e.sum() + 1e-20) * 100
    # scene domain: rec_e = V7(lensless), rev_e = V7(Rnet output)
    rec_n  = _n(rec_e)   # ground truth scene reconstruction
    rev_n  = _n(rev_e)   # steganographic recovery
    # lensless domain: for pipeline comparison only
    lens_n = _n(lens_e)
    sec_n  = _n(sec_e)

    rec_cum = np.cumsum(rec_n)
    rev_cum = np.cumsum(rev_n)

    lf_mask = band_mids <= f_split
    hf_mask = ~lf_mask

    # statistics — compare in scene domain
    r_val, _ = pearsonr(rec_n, rev_n)
    rec_lf   = float(rec_n[lf_mask].sum())
    rev_lf   = float(rev_n[lf_mask].sum())
    lf_pres  = rev_lf / max(rec_lf, 1e-6)

    # pipeline fractions relative to secret total energy
    sec_total = sec_e.sum() + 1e-20
    f_sec_lf  = float(sec_e[lf_mask].sum())  / sec_total  # secret LF fraction
    f_lens_lf = float(lens_e[lf_mask].sum()) / sec_total  # lensless LF (PSF output)
    f_rec_lf  = float(rec_e[lf_mask].sum())  / sec_total  # V7(lensless) LF — GT
    f_rev_lf  = float(rev_e[lf_mask].sum())  / sec_total  # V7(Rnet) LF — recovered
    overall   = f_rev_lf / max(f_rec_lf, 1e-6)            # recovery vs GT

    print(f"  rec_lensless LF (GT): {rec_lf:.1f}% of scene energy")
    print(f"  rev_partial LF      : {rev_lf:.1f}% of scene energy")
    print(f"  LF preservation     : {lf_pres*100:.1f}%")
    print(f"  Pearson r (scene)   : {r_val:.4f}")
    print(f"  Overall LF recovery : {overall*100:.1f}% of GT")

    # ── Plot 3A: rec_lensless vs rev_partial per-band (scene domain) ──────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    fig.suptitle("Scene Domain: V7(lensless) vs V7(Rnet) Energy", fontsize=10)

    ax.plot(band_mids, rec_n, color=CB_GREEN,  lw=1.6, marker="o", markevery=2,
            label="rec_lensless — V7(lensless) GT")
    ax.plot(band_mids, rev_n, color=CB_PURPLE, lw=1.6, marker="s", markevery=2,
            ls="--", label="rev_partial — V7(Rnet) recovered")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--", label=f"f_split={f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)
    ax.text(0.98, 0.96,
            f"LF preservation: {lf_pres*100:.1f}%\nPearson r = {r_val:.4f}",
            transform=ax.transAxes, fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=CB_GREEN, lw=0.7))
    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Normalised band energy (%)")
    ax.legend()
    fig.tight_layout()
    _save(fig, "3A_scene_domain_energy", subdir)

    # ── Plot 3B: cumulative energy (scene domain) ─────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.6, _H))
    fig.suptitle("Cumulative Energy — Scene Domain Recovery", fontsize=10)

    ax.plot(band_mids, rec_cum, color=CB_GREEN,  lw=1.6, marker="o", markevery=2,
            label="rec_lensless (GT)")
    ax.plot(band_mids, rev_cum, color=CB_PURPLE, lw=1.6, marker="s", markevery=2,
            ls="--", label="rev_partial (recovered)")
    ax.axhline(90, color=CB_BLACK, lw=0.7, ls=":", alpha=0.5, label="90% level")
    ax.axvline(f_split, color=CB_RED, lw=1.0, ls="--", label=f"f_split={f_split:.2f}")
    ax.axvspan(0, f_split, alpha=0.07, color=CB_GREEN)

    idx = int(np.argmin(np.abs(band_mids - f_split)))
    ax.annotate(f"GT: {rec_cum[idx]:.1f}%",
                xy=(band_mids[idx], rec_cum[idx]),
                xytext=(f_split+0.07, rec_cum[idx]-12),
                fontsize=8, color=CB_GREEN,
                arrowprops=dict(arrowstyle="->", color=CB_GREEN, lw=0.7))
    ax.annotate(f"Recovered: {rev_cum[idx]:.1f}%",
                xy=(band_mids[idx], rev_cum[idx]),
                xytext=(f_split+0.07, rev_cum[idx]-12),
                fontsize=8, color=CB_PURPLE,
                arrowprops=dict(arrowstyle="->", color=CB_PURPLE, lw=0.7))

    ax.set_xlabel("Normalised radial frequency")
    ax.set_ylabel("Cumulative energy (%)")
    ax.set_ylim(0, 108)
    ax.legend()
    fig.tight_layout()
    _save(fig, "3B_cumulative_energy", subdir)

    # ── Plot 3C: pipeline flow ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(_W * 0.7, _H + 0.2))
    fig.suptitle(f"LF Energy Through Pipeline  (overall recovery: {overall*100:.1f}%)",
                 fontsize=10)

    stages  = ["Secret\n(input)", "Lensless\n(after PSF)",
               "V7(lensless)\n(GT scene)", "V7(Rnet)\n(recovered)"]
    vals    = [f_sec_lf*100, f_lens_lf*100, f_rec_lf*100, f_rev_lf*100]
    colors  = [CB_BLUE, CB_GREEN, CB_SKY, CB_PURPLE]

    x = np.arange(len(stages))
    x = np.arange(len(stages))
    bars = ax.bar(x, vals, color=colors, width=0.5, linewidth=0)

    for i in range(len(vals)-1):
        ax.annotate("",
                    xy=(x[i+1] - 0.26, vals[i+1]),
                    xytext=(x[i] + 0.26, vals[i]),
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=1.2))

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.02,
                f"{v:.1f}%", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8)
    ax.set_ylabel("LF energy (% of secret total)")
    ax.set_ylim(0, max(vals) * 1.30)
    fig.tight_layout()
    _save(fig, "3C_pipeline_flow", subdir)

    print(f"\n  Section 3 summary:")
    print(f"    Secret LF              : {f_sec_lf*100:.1f}%")
    print(f"    Lensless LF (PSF out)  : {f_lens_lf*100:.1f}%")
    print(f"    V7(lensless) LF (GT)   : {f_rec_lf*100:.1f}%")
    print(f"    V7(Rnet) LF (recovered): {f_rev_lf*100:.1f}%")
    print(f"    Overall LF recovery    : {overall*100:.1f}%  vs GT scene")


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
    secrets, lensless_list, covers, containers, rev_list, rec_lens_list = collect_data(
        opt.data_dir, opt.batch_size, Hnet, Rnet, device, n_sample=opt.n_sample)

    # Section 1 — Lensless analysis → returns f_split from PSF MTF
    f_split, peak_f = section1_lensless_analysis(
        secrets, lensless_list, opt.out_dir)

    # Section 2 — Cover/Container analysis
    section2_cover_container(
        covers, containers, f_split, opt.out_dir)

    # Section 3 — Secret restoration
    section3_secret_restoration(
        secrets, lensless_list, rev_list, rec_lens_list, f_split, opt.out_dir)

    print(f"\n[OK] All plots saved to {opt.out_dir}")
    print(f"     01_lensless_analysis/  — PSF MTF, energy loss, max PSNR")
    print(f"     02_cover_container/    — embedding invisibility")
    print(f"     03_secret_restoration/ — recovery through pipeline")


if __name__ == "__main__":
    main()