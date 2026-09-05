#!/usr/bin/env python3
"""
diagnose_quantization.py

Measures what the DiffHide paper does not currently report: how much of
the hidden lensless payload survives when the container image S is
saved to disk as an ordinary 8-bit PNG or JPEG.

Requires NO retraining. Loads an existing checkpoint, runs the test
split, and reports clean-vs-serialized recovery side by side.

WHAT IT MEASURES
  1. Actual residual statistics (RMSE in 8-bit LSB units, measured --
     not inferred from reported PSNR, and not assuming a Gaussian
     residual: the empirical survival fraction, energy distribution,
     and kurtosis are reported so you can check that assumption).
  2. Cover-container quality (sanity check against Table III).
  3. Payload recovery Xs_hat vs Xs on a CLEAN float container
     (sanity check against Table V -- should reproduce ~40 dB).
  4. Payload recovery after a real 8-bit PNG round-trip.
  5. Payload recovery after real JPEG at several quality factors.

The clean numbers in (2) and (3) exist to validate that the checkpoint
loaded correctly. If they do not roughly match the paper, stop and fix
that before trusting anything else in the output.

USAGE
  Edit the CONFIG block below, then simply:
      python diagnose_quantization.py

  CLI flags override the config block for quick one-off runs:
      python diagnose_quantization.py --ckpt <dir> --batches 20
"""

import argparse
import io
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# --- project imports (run from repo root, or with it on PYTHONPATH) ---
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
OUTPUT_ROOT     =  "/home/p522p287/scratch/CODE/Li-GAN/training/"

# Checkpoint dir holding netH.pth and netR.pth.
# Defaults to the checkPoints dir of EXPERIMENT_NAME under OUTPUT_ROOT.
CKPT_DIR        = os.path.join(OUTPUT_ROOT, EXPERIMENT_NAME, "checkPoints")

# DATA_DIR      = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
DATA_DIR        = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"

# ---- Evaluation ----
NUM_BATCHES     = 10        # test batches to average over
BATCH_SIZE      = 4
WORKERS         = 0

# ---- Serialization formats to test ----
JPEG_QUALITIES  = [95, 90, 75, 50]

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
#  CLI (overrides for quick runs, not the primary config)
# ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Measure 8-bit / JPEG payload survival")
    p.add_argument("--ckpt",    default=CKPT_DIR,    help="dir with netH.pth and netR.pth")
    p.add_argument("--data",    default=DATA_DIR,    help="dataset root")
    p.add_argument("--batches", type=int, default=NUM_BATCHES)
    p.add_argument("--bs",      type=int, default=BATCH_SIZE)
    p.add_argument("--workers", type=int, default=WORKERS)
    return p.parse_args()


# ──────────────────────────────────────────────────────────
#  Serialization (real, not differentiable)
# ──────────────────────────────────────────────────────────
def save_reload_png(x: torch.Tensor) -> torch.Tensor:
    """
    Real 8-bit PNG round-trip. x: (B,3,H,W) in [-1,1].

    PNG is lossless at 8 bits, so this isolates quantization as the
    only source of loss -- the floor case. Implemented as an explicit
    round/clamp rather than an actual file write, which is bit-exact
    for PNG and far faster. JPEG below does need a real encode.
    """
    x255 = torch.round((x.clamp(-1, 1) + 1.0) * 127.5).clamp(0, 255)
    return x255 / 127.5 - 1.0


def save_reload_jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    """Real JPEG round-trip through PIL. x: (B,3,H,W) in [-1,1]."""
    out = torch.empty_like(x)
    for b in range(x.shape[0]):
        arr = ((x[b].clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
        arr = arr.permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=int(quality))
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
    """
    Empirical residual statistics in 8-bit LSB units.

    Reports the MEASURED survival fraction rather than a Gaussian
    estimate, plus excess kurtosis so you can see how far from Gaussian
    the residual actually is (0 = Gaussian; >0 = heavy-tailed, meaning
    more energy concentrated in surviving pixels than a Gaussian model
    would predict).
    """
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

    # what fraction of residual ENERGY sits in the surviving pixels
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


# ──────────────────────────────────────────────────────────
#  Checkpoint loading
# ──────────────────────────────────────────────────────────
def _strip_dataparallel(state: dict) -> dict:
    """Checkpoints saved under nn.DataParallel carry a 'module.' prefix."""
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

    h_state = _strip_dataparallel(torch.load(hpath, map_location="cpu"))
    r_state = _strip_dataparallel(torch.load(rpath, map_location="cpu"))

    # strict=True so a config mismatch fails loudly instead of silently
    # producing a half-initialized network and meaningless numbers
    Hnet.load_state_dict(h_state, strict=True)
    Rnet.load_state_dict(r_state, strict=True)

    Hnet.eval()
    Rnet.eval()
    return Hnet, Rnet


def _iter_pairs(cover_loader, secret_loader, max_batches):
    """Zip the separate cover/secret loaders, as the training code does."""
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
        "cover_psnr": [], "payload_clean": [], "payload_png": [],
        "res_rmse": [], "res_survive": [], "res_energy": [],
        "res_corr": [], "res_kurt": [],
    }
    acc_jpeg = {q: [] for q in JPEG_QUALITIES}
    n = 0

    for cover, secret in _iter_pairs(test_cover, test_secret, args.batches):
        cover = cover.to(device)
        secret = secret.to(device)   # this is the lensless payload Xs

        S = Hnet(cover, secret)      # clean float container

        rs = residual_stats(S, cover)
        acc["res_rmse"].append(rs["rmse_lsb"])
        acc["res_survive"].append(rs["frac_survive"])
        acc["res_energy"].append(rs["energy_in_survivors"])
        acc["res_corr"].append(rs["corr_true_vs_rounded"])
        acc["res_kurt"].append(rs["excess_kurtosis"])
        acc["cover_psnr"].append(psnr(S, cover))

        # payload recovery: clean vs serialized
        acc["payload_clean"].append(psnr(Rnet(S), secret))
        acc["payload_png"].append(psnr(Rnet(save_reload_png(S)), secret))
        for q in JPEG_QUALITIES:
            acc_jpeg[q].append(psnr(Rnet(save_reload_jpeg(S, q)), secret))

        n += 1

    if n == 0:
        sys.exit("No batches processed -- check --data and the test split.")

    m = {k: float(np.mean(v)) for k, v in acc.items()}
    mj = {q: float(np.mean(v)) for q, v in acc_jpeg.items()}

    print(f"\naveraged over {n} batches (batch size {args.bs})")

    print("\n=== RESIDUAL (measured, in 8-bit LSB units) ===")
    print(f"  residual RMSE                 : {m['res_rmse']:.3f} LSB")
    print(f"  pixels surviving round()      : {100*m['res_survive']:.1f}%")
    print(f"  residual energy in survivors  : {100*m['res_energy']:.1f}%")
    print(f"  corr(true, rounded)           : {m['res_corr']:.4f}")
    print(f"  excess kurtosis               : {m['res_kurt']:.2f}   (0 = Gaussian)")

    print("\n=== COVER QUALITY (sanity check vs Table III) ===")
    print(f"  cover-container PSNR          : {m['cover_psnr']:.2f} dB")

    print("\n=== PAYLOAD RECOVERY (Xs_hat vs Xs) ===")
    print(f"  clean float container         : {m['payload_clean']:.2f} dB   <- sanity check vs Table V")
    print(f"  after 8-bit PNG               : {m['payload_png']:.2f} dB")
    for q in JPEG_QUALITIES:
        print(f"  after JPEG q={q:<3d}              : {mj[q]:.2f} dB")

    drop = m["payload_clean"] - m["payload_png"]
    print("\n=== VERDICT ===")
    print(f"  PNG serialization costs {drop:.2f} dB of payload recovery.")
    if m["res_rmse"] < 0.5:
        print("  Residual RMSE is below 0.5 LSB: most of the payload falls inside")
        print("  the rounding dead zone. The quantization floor loss is warranted.")
    elif m["res_rmse"] < 1.0:
        print("  Residual RMSE is below 1 LSB: a substantial fraction is lost to")
        print("  rounding, though not all. A modest floor target should suffice.")
    else:
        print("  Residual RMSE is above 1 LSB: quantization is NOT the dominant")
        print("  failure mode. Re-examine before adding the floor loss.")


if __name__ == "__main__":
    main()