#!/usr/bin/env python3
"""
diagnose_quantization.py

Measures how much of the hidden lensless payload survives when the
container image S is saved to disk as an ordinary PNG or JPEG.
Requires NO retraining -- loads an existing checkpoint and runs the
test split.

WHAT IT MEASURES
  1. Residual statistics in 8-bit LSB units (measured, not inferred).
  2. Cover-container quality (sanity check vs Table III).
  3. Payload recovery on a CLEAN float container (sanity vs Table V).
  4. PAYLOAD-FREE CONTROL: RNet applied to a bare cover with nothing
     embedded. This is the zero-information floor. Any serialized
     result at or near this value means the payload was destroyed
     COMPLETELY, not merely degraded -- without this control a low
     PSNR is ambiguous.
  5. Payload recovery after real 8-bit PNG.
  6. Payload recovery after real JPEG, swept over BOTH quality factor
     AND chroma subsampling.

WHY SUBSAMPLING IS SWEPT SEPARATELY
  JPEG applies several lossy stages. DCT quantization is
  quality-dependent; chroma subsampling and RGB->YCbCr conversion are
  NOT -- they degrade identically at q=95 and q=50. So the SHAPE of the
  curve identifies the culprit:

    - Recovery falls as quality drops  -> DCT quantization dominates.
      Fix is frequency placement (train with DiffJPEG in the loop).
    - Recovery is FLAT across quality  -> a quality-independent stage
      dominates. Comparing subsampling=0 (4:4:4, no chroma loss)
      against subsampling=2 (4:2:0, PIL's default) isolates whether
      chroma subsampling is responsible.

  PIL's default for JPEG is 4:2:0, which discards 75% of the spatial
  resolution of both chroma channels before quantization begins. A
  3-channel lensless payload spread across RGB can be erased by this
  stage alone.

  7. Radial power spectrum of the residual, reporting how its energy
     splits across low / mid / high spatial frequencies. This tests the
     "the payload is high-frequency and JPEG strips high frequencies"
     hypothesis directly rather than assuming it.

USAGE
  Edit the CONFIG block below, then:  python diagnose_quantization.py
  CLI flags override the config for one-off runs.
"""

import argparse
import io
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128
    from stego.SwinRevealNew128 import RevealNet128
    from stego_run import load_folders
except ImportError as e:
    sys.exit(
        f"Could not import project modules ({e}).\n"
        "Run this from the repo root, or set PYTHONPATH to include it."
    )


# ──────────────────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────────────────

EXPERIMENT_NAME = "div2k_abalation_beta0.7"
OUTPUT_ROOT     = "./training"
CKPT_DIR        = os.path.join(OUTPUT_ROOT, EXPERIMENT_NAME, "checkPoints")

# DATA_DIR      = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
DATA_DIR        = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"

# ---- Evaluation ----
# Set NUM_BATCHES high (e.g. 10000) to exhaust the whole test split.
NUM_BATCHES     = 10000
BATCH_SIZE      = 4
WORKERS         = 0

# ---- Serialization sweep ----
# q=100 is included as the mildest possible JPEG: at 4:4:4 it isolates
# the colorspace conversion and block transform from quantization loss.
JPEG_QUALITIES  = [100, 95, 90, 75, 50]

# PIL subsampling codes: 0 = 4:4:4 (no chroma loss), 1 = 4:2:2, 2 = 4:2:0 (PIL default)
JPEG_SUBSAMPLINGS = [0, 2]
_SUBSAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}

# ---- Hiding Network (Hnet) ----  MUST match the checkpoint
HNET_CFG = dict(
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0,
    drop=0.0, attn_drop=0.0, drop_path=0.02,
    use_film=True, pad=0, res_scale=0.38,
    secret_inject_gain=0.95, no_clamp_train=True,
)

# ---- Reveal Network (Rnet) ----  MUST match the checkpoint
RNET_CFG = dict(
    embed_dim=128, depth=8, num_heads=8,
    window_size=8, mlp_ratio=4.0, scale_hpf=0.55,
)


# ──────────────────────────────────────────────────────────
#  CLI (overrides for quick runs)
# ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Measure PNG / JPEG payload survival")
    p.add_argument("--ckpt",    default=CKPT_DIR)
    p.add_argument("--data",    default=DATA_DIR)
    p.add_argument("--batches", type=int, default=NUM_BATCHES)
    p.add_argument("--bs",      type=int, default=BATCH_SIZE)
    p.add_argument("--workers", type=int, default=WORKERS)
    return p.parse_args()


# ──────────────────────────────────────────────────────────
#  Serialization (real, not differentiable)
# ──────────────────────────────────────────────────────────
def save_reload_png(x: torch.Tensor) -> torch.Tensor:
    """
    Real 8-bit PNG round-trip. PNG is lossless at 8 bits, so this
    isolates quantization as the only loss -- the floor case.
    Bit-exact with an actual file write, and far faster.
    """
    x255 = torch.round((x.clamp(-1, 1) + 1.0) * 127.5).clamp(0, 255)
    return x255 / 127.5 - 1.0


def save_reload_jpeg(x: torch.Tensor, quality: int, subsampling: int = 2) -> torch.Tensor:
    """
    Real JPEG round-trip through PIL.
    subsampling: 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0 (PIL default).
    """
    out = torch.empty_like(x)
    for b in range(x.shape[0]):
        arr = ((x[b].clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
        arr = arr.permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(
            buf, format="JPEG", quality=int(quality), subsampling=int(subsampling)
        )
        buf.seek(0)
        dec = np.array(Image.open(buf).convert("RGB")).astype(np.float32)
        t = torch.from_numpy(dec).to(device=x.device, dtype=x.dtype)
        out[b] = t.permute(2, 0, 1) / 127.5 - 1.0
    return out


# ──────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────
def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """PSNR for tensors in [-1,1] (data_range = 2)."""
    mse = F.mse_loss(a, b).item()
    if mse <= 0:
        return float("inf")
    return 10.0 * float(np.log10(4.0 / mse))


def residual_stats(S: torch.Tensor, C: torch.Tensor) -> dict:
    """Empirical residual statistics in 8-bit LSB units."""
    r_lsb = (S - C) * 127.5
    r_hat = torch.round(r_lsb)

    rmse = r_lsb.pow(2).mean().sqrt().item()
    frac_survive = (r_hat != 0).float().mean().item()

    flat = r_lsb.flatten()
    centered = flat - flat.mean()
    std = centered.pow(2).mean().sqrt().clamp_min(1e-12)
    kurt = (centered / std).pow(4).mean().item() - 3.0

    a, b = r_lsb.flatten(), r_hat.flatten()
    ac, bc = a - a.mean(), b - b.mean()
    corr = (ac @ bc / (ac.norm() * bc.norm()).clamp_min(1e-12)).item()

    mask = (r_hat != 0).float()
    total_energy = r_lsb.pow(2).sum().clamp_min(1e-12).item()
    energy_kept = (r_lsb.pow(2) * mask).sum().item() / total_energy

    return {
        "rmse_lsb": rmse,
        "frac_survive": frac_survive,
        "energy_in_survivors": energy_kept,
        "corr_true_vs_rounded": corr,
        "excess_kurtosis": kurt,
    }


def residual_spectrum(S: torch.Tensor, C: torch.Tensor) -> dict:
    """
    Radial power spectrum of the embedding residual, split into three
    frequency bands by normalized radius from DC:

        low  : r < 1/3 of Nyquist
        mid  : 1/3 <= r < 2/3
        high : r >= 2/3

    JPEG quantizes high-frequency DCT coefficients most aggressively,
    so a residual concentrated in the high band is structurally
    vulnerable to JPEG regardless of amplitude. This measures that
    directly instead of assuming it.
    """
    r = (S - C).float()
    B, Ch, H, W = r.shape

    # power spectrum, DC-centered
    fft = torch.fft.fftshift(torch.fft.fft2(r), dim=(-2, -1))
    power = (fft.real ** 2 + fft.imag ** 2).mean(dim=(0, 1))  # (H, W)

    yy, xx = torch.meshgrid(
        torch.arange(H, device=r.device, dtype=torch.float32) - H / 2.0,
        torch.arange(W, device=r.device, dtype=torch.float32) - W / 2.0,
        indexing="ij",
    )
    radius = torch.sqrt(xx ** 2 + yy ** 2)
    max_radius = float(min(H, W)) / 2.0
    rn = radius / max_radius  # normalized: 1.0 = Nyquist

    total = power.sum().clamp_min(1e-12)
    low = power[rn < (1.0 / 3.0)].sum() / total
    mid = power[(rn >= (1.0 / 3.0)) & (rn < (2.0 / 3.0))].sum() / total
    high = power[rn >= (2.0 / 3.0)].sum() / total

    return {
        "low_frac": low.item(),
        "mid_frac": mid.item(),
        "high_frac": high.item(),
    }


# ──────────────────────────────────────────────────────────
#  Checkpoint loading
# ──────────────────────────────────────────────────────────
def _strip_dataparallel(state: dict) -> dict:
    if any(k.startswith("module.") for k in state):
        return {k.replace("module.", "", 1): v for k, v in state.items()}
    return state


def load_models(ckpt_dir: str, device):
    hpath = os.path.join(ckpt_dir, "netH.pth")
    rpath = os.path.join(ckpt_dir, "netR.pth")
    for p in (hpath, rpath):
        if not os.path.isfile(p):
            sys.exit(f"Checkpoint not found: {p}")

    Hnet = SwinHidingNet6Ch_Secret128(**HNET_CFG).to(device)
    Rnet = RevealNet128(**RNET_CFG).to(device)

    Hnet.load_state_dict(_strip_dataparallel(torch.load(hpath, map_location="cpu")), strict=True)
    Rnet.load_state_dict(_strip_dataparallel(torch.load(rpath, map_location="cpu")), strict=True)

    Hnet.eval()
    Rnet.eval()
    return Hnet, Rnet


def _iter_pairs(cover_loader, secret_loader, max_batches):
    for i, (cov, sec) in enumerate(zip(cover_loader, secret_loader)):
        if i >= max_batches:
            break
        cov = cov[0] if isinstance(cov, (list, tuple)) else cov
        sec = sec[0] if isinstance(sec, (list, tuple)) else sec
        yield cov, sec


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────
@torch.no_grad()
def main():
    args = parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device:     {device}")
    print(f"checkpoint: {args.ckpt}")
    print(f"data:       {args.data}")

    Hnet, Rnet = load_models(args.ckpt, device)
    (_, _, _, _, test_cover, test_secret) = load_folders(args.data, args.bs, args.workers)

    acc = {
        "cover_psnr": [], "payload_clean": [], "payload_png": [], "payload_free": [],
        "res_rmse": [], "res_survive": [], "res_energy": [], "res_corr": [], "res_kurt": [],
        "spec_low": [], "spec_mid": [], "spec_high": [],
    }
    acc_jpeg = {(q, s): [] for q in JPEG_QUALITIES for s in JPEG_SUBSAMPLINGS}
    n = 0

    for cover, secret in _iter_pairs(test_cover, test_secret, args.batches):
        cover = cover.to(device)
        secret = secret.to(device)          # lensless payload Xs

        S = Hnet(cover, secret)             # clean float container

        rs = residual_stats(S, cover)
        acc["res_rmse"].append(rs["rmse_lsb"])
        acc["res_survive"].append(rs["frac_survive"])
        acc["res_energy"].append(rs["energy_in_survivors"])
        acc["res_corr"].append(rs["corr_true_vs_rounded"])
        acc["res_kurt"].append(rs["excess_kurtosis"])

        sp = residual_spectrum(S, cover)
        acc["spec_low"].append(sp["low_frac"])
        acc["spec_mid"].append(sp["mid_frac"])
        acc["spec_high"].append(sp["high_frac"])

        acc["cover_psnr"].append(psnr(S, cover))

        acc["payload_clean"].append(psnr(Rnet(S), secret))
        acc["payload_png"].append(psnr(Rnet(save_reload_png(S)), secret))

        # PAYLOAD-FREE CONTROL: what does RNet emit from a bare cover?
        # This is the zero-information floor for interpreting the rest.
        acc["payload_free"].append(psnr(Rnet(cover), secret))

        for q in JPEG_QUALITIES:
            for s in JPEG_SUBSAMPLINGS:
                acc_jpeg[(q, s)].append(psnr(Rnet(save_reload_jpeg(S, q, s)), secret))

        n += 1

    if n == 0:
        sys.exit("No batches processed -- check --data and the test split.")

    m = {k: float(np.mean(v)) for k, v in acc.items()}
    mj = {k: float(np.mean(v)) for k, v in acc_jpeg.items()}

    print(f"\naveraged over {n} batches x {args.bs} = {n*args.bs} image pairs")

    print("\n=== RESIDUAL (measured, in 8-bit LSB units) ===")
    print(f"  residual RMSE                 : {m['res_rmse']:.3f} LSB")
    print(f"  pixels surviving round()      : {100*m['res_survive']:.1f}%")
    print(f"  residual energy in survivors  : {100*m['res_energy']:.1f}%")
    print(f"  corr(true, rounded)           : {m['res_corr']:.4f}")
    print(f"  excess kurtosis               : {m['res_kurt']:.2f}   (0 = Gaussian)")

    print("\n=== RESIDUAL FREQUENCY DISTRIBUTION ===")
    print(f"  low  (r < 1/3 Nyquist)        : {100*m['spec_low']:.1f}%")
    print(f"  mid  (1/3 <= r < 2/3)         : {100*m['spec_mid']:.1f}%")
    print(f"  high (r >= 2/3 Nyquist)       : {100*m['spec_high']:.1f}%")
    if m["spec_high"] > 0.5:
        print("  -> majority of payload energy is high-frequency: structurally")
        print("     vulnerable to JPEG regardless of amplitude.")

    print("\n=== COVER QUALITY (sanity check vs Table III) ===")
    print(f"  cover-container PSNR          : {m['cover_psnr']:.2f} dB")

    print("\n=== PAYLOAD RECOVERY (Xs_hat vs Xs) ===")
    print(f"  clean float container         : {m['payload_clean']:.2f} dB   <- sanity vs Table V")
    print(f"  after 8-bit PNG               : {m['payload_png']:.2f} dB")
    print(f"  PAYLOAD-FREE CONTROL (floor)  : {m['payload_free']:.2f} dB   <- zero-information baseline")

    print("\n=== JPEG SWEEP (quality x chroma subsampling) ===")
    header = "  quality  " + "".join(f"{_SUBSAMPLING_NAMES[s]:>12s}" for s in JPEG_SUBSAMPLINGS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for q in JPEG_QUALITIES:
        row = f"  q={q:<7d}"
        for s in JPEG_SUBSAMPLINGS:
            row += f"{mj[(q, s)]:12.2f}"
        print(row)

    # ---- interpretation ----
    print("\n=== VERDICT ===")
    floor = m["payload_free"]
    print(f"  PNG costs {m['payload_clean'] - m['payload_png']:.2f} dB.")

    best_jpeg = max(mj.values())
    margin = best_jpeg - floor
    if margin < 1.0:
        print(f"  Best JPEG result ({best_jpeg:.2f} dB) is within 1 dB of the")
        print(f"  payload-free floor ({floor:.2f} dB): JPEG destroys the payload")
        print("  COMPLETELY at every setting tested.")
    else:
        print(f"  Best JPEG result ({best_jpeg:.2f} dB) sits {margin:.2f} dB above the")
        print(f"  payload-free floor ({floor:.2f} dB): some payload survives.")

    # does chroma subsampling explain the loss?
    if 0 in JPEG_SUBSAMPLINGS and 2 in JPEG_SUBSAMPLINGS:
        gains = [mj[(q, 0)] - mj[(q, 2)] for q in JPEG_QUALITIES]
        avg_gain = float(np.mean(gains))
        print(f"\n  4:4:4 vs 4:2:0 average gain: {avg_gain:+.2f} dB")
        if avg_gain > 2.0:
            print("  -> chroma subsampling is a major contributor. Consider placing")
            print("     more payload energy in luma, or requiring 4:4:4 encoding.")
        else:
            print("  -> chroma subsampling is NOT the main culprit; the loss occurs")
            print("     in the DCT quantization / colorspace stage.")

    # is the curve flat (quality-independent) or sloped (quantization-driven)?
    for s in JPEG_SUBSAMPLINGS:
        vals = [mj[(q, s)] for q in JPEG_QUALITIES]
        spread = max(vals) - min(vals)
        name = _SUBSAMPLING_NAMES[s]
        if spread < 1.0:
            print(f"\n  {name}: recovery is FLAT across quality (spread {spread:.2f} dB).")
            print("  -> a quality-INDEPENDENT stage is destroying the payload,")
            print("     not DCT quantization.")
        else:
            print(f"\n  {name}: recovery varies {spread:.2f} dB across quality.")
            print("  -> DCT quantization is an active factor; training with JPEG")
            print("     in the loop (DiffJPEG) should help.")


if __name__ == "__main__":
    main()