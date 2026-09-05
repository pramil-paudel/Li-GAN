#!/usr/bin/env python3
"""
lensless_tradeoff_sweep.py
==========================

Simple tradeoff sweep for LenslessConverterThree.

Goal:
  Find the best reconstruction setting while keeping the raw lensless image
  sufficiently unintelligible.

Selection rule:
  1. First require enough raw-lensless protection.
  2. Among those protected settings, choose the highest reconstruction PSNR.

Main outputs:
  - results.json
  - tradeoff_graph_1_reconstruction.png
  - tradeoff_graph_2_lensless_protection.png
  - tradeoff_best_visual.png
  - tradeoff_selection.txt

Usage:
    python lensless_tradeoff_sweep.py test.png

Optional:
    python lensless_tradeoff_sweep.py test.png --out recon_tradeoff
    python lensless_tradeoff_sweep.py test.png --lpips-threshold 0.55
    python lensless_tradeoff_sweep.py test.png --ssim-threshold 0.25
"""

import os
import sys
import json
import argparse
import itertools

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim


# -------------------------------------------------------------------------
# Optional LPIPS
# -------------------------------------------------------------------------
try:
    import lpips

    _LPIPS_NET = lpips.LPIPS(net="alex", verbose=False)
    _LPIPS_NET.eval()
    HAS_LPIPS = True
except ImportError:
    _LPIPS_NET = None
    HAS_LPIPS = False
    print("[INFO] lpips not installed. Install with: pip install lpips")


# -------------------------------------------------------------------------
# Your lensless module
# -------------------------------------------------------------------------
import lensless.lenslessThree as LC


# =========================================================================
# Metrics
# =========================================================================
def _to_lpips_tensor(img):
    """
    Convert uint8 RGB image [0,255] to LPIPS tensor [-1,1].
    Shape: HWC -> BCHW
    """
    t = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0) * 2.0 - 1.0


def calc_psnr(a, b):
    return float(compute_psnr(a, b, data_range=255))


def calc_ssim(a, b):
    return float(compute_ssim(a, b, channel_axis=2, data_range=255))


def calc_lpips(a, b):
    if not HAS_LPIPS:
        return float("nan")

    with torch.no_grad():
        ta = _to_lpips_tensor(a)
        tb = _to_lpips_tensor(b)
        return float(_LPIPS_NET(ta, tb).item())


# =========================================================================
# Run one config
# =========================================================================
def run_single(src_128, unit_mask, unit_sensor, wiener_fraction):
    """
    Runs one lensless simulation + partial reconstruction.
    """
    LC.unitMask = unit_mask
    LC.unitSensor = unit_sensor
    LC.WIENER_FRACTION = wiener_fraction

    LC.locSensor, LC.locMask = LC.make_locations()

    if hasattr(LC, "_psf_cache"):
        LC._psf_cache.clear()

    lensless_full = LC.convert_image_to_lensless_full(src_128)
    lensless_center = LC.center_crop_hwc(lensless_full, LC.numScenePix)

    center_tensor = (
        torch.from_numpy(lensless_center.transpose(2, 0, 1))
        .float()
        .div(255.0)
        .unsqueeze(0)
    )

    recon_tensor = LC.partial_reconstruct_tensor_rev_V7_128(center_tensor)

    recon_np = (
        recon_tensor[0]
        .detach()
        .cpu()
        .numpy()
        .transpose(1, 2, 0)
        * 255.0
    )

    recon_np = recon_np.clip(0, 255).astype(np.uint8)

    return lensless_center, recon_np


# =========================================================================
# Sweep
# =========================================================================
def run_sweep(input_path, out_dir="recon_tradeoff"):
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------------
    # Parameter grid
    # ---------------------------------------------------------------------
    UNIT_MASK_LIST = [2]

    UNIT_SENSOR_LIST = [
        80,
        100,
        120,
        150,
        200,
        250,
    ]

    WIENER_FRAC_LIST = [
        0.005,
        0.010,
        0.015,
        0.020,
        0.030,
        0.050,
        0.080,
    ]

    # ---------------------------------------------------------------------
    # Load image
    # ---------------------------------------------------------------------
    src = Image.open(input_path).convert("RGB")
    src_128 = src.resize((LC.numScenePix, LC.numScenePix), Image.BICUBIC)
    gt = np.asarray(src_128)

    src_128.save(os.path.join(out_dir, "00_original_128.png"))

    combos = list(
        itertools.product(
            UNIT_MASK_LIST,
            UNIT_SENSOR_LIST,
            WIENER_FRAC_LIST,
        )
    )

    print("=" * 80)
    print("LENSLESS TRADEOFF SWEEP")
    print("=" * 80)
    print(f"Input   : {input_path}")
    print(f"Output  : {out_dir}")
    print(f"Size    : {LC.numScenePix} x {LC.numScenePix}")
    print(f"Configs : {len(combos)}")
    print("=" * 80)

    results = []

    for idx, (um, us, wf) in enumerate(combos, 1):
        tag = f"uM{um}_uS{us}_wf{wf:.4f}"

        print(f"[{idx:03d}/{len(combos)}] {tag:30s}", end="  ", flush=True)

        try:
            lensless_center, recon_np = run_single(
                src_128=src_128,
                unit_mask=um,
                unit_sensor=us,
                wiener_fraction=wf,
            )

            # -------------------------------------------------------------
            # Reconstruction quality
            # Higher PSNR/SSIM and lower LPIPS are better.
            # -------------------------------------------------------------
            recon_psnr = calc_psnr(gt, recon_np)
            recon_ssim = calc_ssim(gt, recon_np)
            recon_lpips = calc_lpips(gt, recon_np)

            # -------------------------------------------------------------
            # Raw lensless unintelligibility / protection
            # Lower PSNR/SSIM and higher LPIPS mean raw lensless is less
            # similar to the original image.
            # -------------------------------------------------------------
            lens_psnr = calc_psnr(gt, lensless_center)
            lens_ssim = calc_ssim(gt, lensless_center)
            lens_lpips = calc_lpips(gt, lensless_center)

            result = {
                "unitMask": int(um),
                "unitSensor": int(us),
                "wiener": float(wf),
                "tag": tag,

                # reconstruction quality
                "recon_psnr": float(recon_psnr),
                "recon_ssim": float(recon_ssim),
                "recon_lpips": float(recon_lpips),

                # raw lensless vs original
                "lens_psnr": float(lens_psnr),
                "lens_ssim": float(lens_ssim),
                "lens_lpips": float(lens_lpips),
            }

            results.append(result)

            Image.fromarray(lensless_center).save(
                os.path.join(out_dir, f"{tag}_lensless.png")
            )

            Image.fromarray(recon_np).save(
                os.path.join(out_dir, f"{tag}_recon.png")
            )

            rlp = f"{recon_lpips:.4f}" if not np.isnan(recon_lpips) else "N/A"
            llp = f"{lens_lpips:.4f}" if not np.isnan(lens_lpips) else "N/A"

            print(
                f"Recon PSNR={recon_psnr:6.2f}, SSIM={recon_ssim:.4f}, LPIPS={rlp} | "
                f"Lens PSNR={lens_psnr:6.2f}, SSIM={lens_ssim:.4f}, LPIPS={llp}"
            )

        except Exception as e:
            print(f"FAILED: {e}")

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results, gt, out_dir


# =========================================================================
# Tradeoff plotting and selection
# =========================================================================
def plot_tradeoff_lines_and_choose(
    results,
    out_dir,
    lpips_threshold=0.55,
    ssim_threshold=0.25,
):
    """
    Tradeoff selection.

    Main rule:
      Choose the highest reconstruction PSNR among settings that pass
      the raw-lensless protection threshold.

    If LPIPS is available:
      protection rule = lensless LPIPS >= lpips_threshold

    If LPIPS is not available:
      protection rule = lensless SSIM <= ssim_threshold
    """

    if not results:
        print("No results found.")
        return

    us_vals = sorted(set(r["unitSensor"] for r in results))
    wf_vals = sorted(set(r["wiener"] for r in results))

    has_lens_lpips = any(
        "lens_lpips" in r and not np.isnan(r["lens_lpips"])
        for r in results
    )

    # ------------------------------------------------------------------
    # Choose protection metric
    # ------------------------------------------------------------------
    if has_lens_lpips:
        protection_name = "Lensless LPIPS vs Original"
        protection_ylabel = "Lensless LPIPS vs Original ↑"
        protection_threshold = lpips_threshold
        protection_rule_text = f"Lensless LPIPS >= {lpips_threshold}"

        def protection_value(r):
            return r["lens_lpips"]

        def passes_protection(r):
            return r["lens_lpips"] >= lpips_threshold

        protection_higher_is_better = True

    else:
        protection_name = "Lensless SSIM vs Original"
        protection_ylabel = "Lensless SSIM vs Original ↓"
        protection_threshold = ssim_threshold
        protection_rule_text = f"Lensless SSIM <= {ssim_threshold}"

        def protection_value(r):
            return r["lens_ssim"]

        def passes_protection(r):
            return r["lens_ssim"] <= ssim_threshold

        protection_higher_is_better = False

    # ------------------------------------------------------------------
    # Graph 1: Reconstruction PSNR vs unitSensor
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))

    for wf in wf_vals:
        xs = []
        ys = []

        for us in us_vals:
            match = [
                r for r in results
                if r["unitSensor"] == us and r["wiener"] == wf
            ]

            if match:
                xs.append(us)
                ys.append(match[0]["recon_psnr"])

        if xs:
            ax.plot(xs, ys, marker="o", label=f"wf={wf}")

    ax.set_title("Reconstruction Quality vs unitSensor")
    ax.set_xlabel("unitSensor")
    ax.set_ylabel("Recon PSNR (dB) ↑")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "tradeoff_graph_1_reconstruction.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # Graph 2: Raw lensless protection vs unitSensor
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))

    for wf in wf_vals:
        xs = []
        ys = []

        for us in us_vals:
            match = [
                r for r in results
                if r["unitSensor"] == us and r["wiener"] == wf
            ]

            if match:
                xs.append(us)
                ys.append(protection_value(match[0]))

        if xs:
            ax.plot(xs, ys, marker="o", label=f"wf={wf}")

    ax.set_title("Raw Lensless Unintelligibility vs unitSensor")
    ax.set_xlabel("unitSensor")
    ax.set_ylabel(protection_ylabel)

    ax.axhline(
        protection_threshold,
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold: {protection_rule_text}",
    )

    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "tradeoff_graph_2_lensless_protection.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # Find best reconstruction only
    # ------------------------------------------------------------------
    best_recon = max(
        results,
        key=lambda r: (
            r["recon_psnr"],
            r["recon_ssim"],
            -r["recon_lpips"] if not np.isnan(r["recon_lpips"]) else -999,
        ),
    )

    # ------------------------------------------------------------------
    # Find protected settings
    # ------------------------------------------------------------------
    protected_results = [r for r in results if passes_protection(r)]

    if protected_results:
        best_tradeoff = max(
            protected_results,
            key=lambda r: (
                r["recon_psnr"],
                r["recon_ssim"],
                -r["recon_lpips"] if not np.isnan(r["recon_lpips"]) else -999,
            ),
        )

        selection_note = (
            "Selected highest reconstruction PSNR among settings that passed "
            "the raw-lensless protection threshold."
        )

        used_fallback = False

    else:
        # --------------------------------------------------------------
        # Fallback if threshold is too strict.
        # This gives a soft score:
        #   65% reconstruction quality + 35% raw lensless unintelligibility
        # --------------------------------------------------------------
        used_fallback = True

        recon_vals = np.array(
            [r["recon_psnr"] for r in results],
            dtype=np.float32,
        )

        if protection_higher_is_better:
            prot_vals = np.array(
                [protection_value(r) for r in results],
                dtype=np.float32,
            )
        else:
            prot_vals = -np.array(
                [protection_value(r) for r in results],
                dtype=np.float32,
            )

        recon_norm = (
            (recon_vals - recon_vals.min())
            / (recon_vals.max() - recon_vals.min() + 1e-8)
        )

        prot_norm = (
            (prot_vals - prot_vals.min())
            / (prot_vals.max() - prot_vals.min() + 1e-8)
        )

        for i, r in enumerate(results):
            r["soft_tradeoff_score"] = float(
                0.65 * recon_norm[i] + 0.35 * prot_norm[i]
            )

        best_tradeoff = max(
            results,
            key=lambda r: r["soft_tradeoff_score"],
        )

        selection_note = (
            "No setting passed the strict threshold. "
            "Selected soft tradeoff using 65% reconstruction quality and "
            "35% raw-lensless unintelligibility."
        )

    # ------------------------------------------------------------------
    # Save selected visual comparison
    # ------------------------------------------------------------------
    original = np.asarray(
        Image.open(os.path.join(out_dir, "00_original_128.png")).convert("RGB")
    )

    best_recon_lensless = np.asarray(
        Image.open(
            os.path.join(out_dir, f"{best_recon['tag']}_lensless.png")
        ).convert("RGB")
    )

    best_recon_img = np.asarray(
        Image.open(
            os.path.join(out_dir, f"{best_recon['tag']}_recon.png")
        ).convert("RGB")
    )

    tradeoff_lensless = np.asarray(
        Image.open(
            os.path.join(out_dir, f"{best_tradeoff['tag']}_lensless.png")
        ).convert("RGB")
    )

    tradeoff_recon = np.asarray(
        Image.open(
            os.path.join(out_dir, f"{best_tradeoff['tag']}_recon.png")
        ).convert("RGB")
    )

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Original")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(best_recon_lensless)
    axes[0, 1].set_title("Raw Lensless\nBest Recon Setting")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(best_recon_img)
    axes[0, 2].set_title(
        f"Best Reconstruction Only\n"
        f"uS={best_recon['unitSensor']}, wf={best_recon['wiener']}\n"
        f"PSNR={best_recon['recon_psnr']:.2f}"
    )
    axes[0, 2].axis("off")

    axes[1, 0].imshow(original)
    axes[1, 0].set_title("Original")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(tradeoff_lensless)
    axes[1, 1].set_title("Raw Lensless\nTradeoff Setting")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(tradeoff_recon)
    axes[1, 2].set_title(
        f"Best Tradeoff Reconstruction\n"
        f"uS={best_tradeoff['unitSensor']}, wf={best_tradeoff['wiener']}\n"
        f"PSNR={best_tradeoff['recon_psnr']:.2f}"
    )
    axes[1, 2].axis("off")

    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, "tradeoff_best_visual.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ------------------------------------------------------------------
    # Save selected top candidates table
    # ------------------------------------------------------------------
    if protected_results:
        top_candidates = sorted(
            protected_results,
            key=lambda r: (
                r["recon_psnr"],
                r["recon_ssim"],
                -r["recon_lpips"] if not np.isnan(r["recon_lpips"]) else -999,
            ),
            reverse=True,
        )[:10]
    else:
        top_candidates = sorted(
            results,
            key=lambda r: r.get("soft_tradeoff_score", 0.0),
            reverse=True,
        )[:10]

    lines = []
    lines.append("TRADEOFF SELECTION")
    lines.append("=" * 80)
    lines.append(selection_note)
    lines.append("")
    lines.append(f"Protection metric used : {protection_name}")
    lines.append(f"Protection rule used   : {protection_rule_text}")
    lines.append(f"Fallback used          : {used_fallback}")
    lines.append("")

    lines.append("BEST RECONSTRUCTION ONLY")
    lines.append("-" * 80)
    lines.append(f"tag                    : {best_recon['tag']}")
    lines.append(f"unitMask               : {best_recon['unitMask']}")
    lines.append(f"unitSensor             : {best_recon['unitSensor']}")
    lines.append(f"WIENER_FRACTION        : {best_recon['wiener']}")
    lines.append(f"Recon PSNR             : {best_recon['recon_psnr']:.4f}")
    lines.append(f"Recon SSIM             : {best_recon['recon_ssim']:.4f}")
    lines.append(f"Recon LPIPS            : {best_recon['recon_lpips']:.4f}")
    lines.append(f"Lens PSNR              : {best_recon['lens_psnr']:.4f}")
    lines.append(f"Lens SSIM              : {best_recon['lens_ssim']:.4f}")
    lines.append(f"Lens LPIPS             : {best_recon['lens_lpips']:.4f}")
    lines.append("")

    lines.append("BEST TRADEOFF SETTING")
    lines.append("-" * 80)
    lines.append(f"tag                    : {best_tradeoff['tag']}")
    lines.append(f"unitMask               : {best_tradeoff['unitMask']}")
    lines.append(f"unitSensor             : {best_tradeoff['unitSensor']}")
    lines.append(f"WIENER_FRACTION        : {best_tradeoff['wiener']}")
    lines.append(f"Recon PSNR             : {best_tradeoff['recon_psnr']:.4f}")
    lines.append(f"Recon SSIM             : {best_tradeoff['recon_ssim']:.4f}")
    lines.append(f"Recon LPIPS            : {best_tradeoff['recon_lpips']:.4f}")
    lines.append(f"Lens PSNR              : {best_tradeoff['lens_psnr']:.4f}")
    lines.append(f"Lens SSIM              : {best_tradeoff['lens_ssim']:.4f}")
    lines.append(f"Lens LPIPS             : {best_tradeoff['lens_lpips']:.4f}")

    if used_fallback:
        lines.append(f"Soft tradeoff score    : {best_tradeoff['soft_tradeoff_score']:.4f}")

    lines.append("")
    lines.append("TOP TRADEOFF CANDIDATES")
    lines.append("-" * 80)

    header = (
        f"{'Rank':>4}  {'uS':>5}  {'wf':>8}  "
        f"{'rPSNR':>8}  {'rSSIM':>7}  {'rLPIPS':>8}  "
        f"{'lPSNR':>8}  {'lSSIM':>7}  {'lLPIPS':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for i, r in enumerate(top_candidates, 1):
        rlp = f"{r['recon_lpips']:.4f}" if not np.isnan(r["recon_lpips"]) else "N/A"
        llp = f"{r['lens_lpips']:.4f}" if not np.isnan(r["lens_lpips"]) else "N/A"

        lines.append(
            f"{i:4d}  "
            f"{r['unitSensor']:5d}  "
            f"{r['wiener']:8.4f}  "
            f"{r['recon_psnr']:8.3f}  "
            f"{r['recon_ssim']:7.4f}  "
            f"{rlp:>8}  "
            f"{r['lens_psnr']:8.3f}  "
            f"{r['lens_ssim']:7.4f}  "
            f"{llp:>8}"
        )

    lines.append("")
    lines.append("Interpretation")
    lines.append("-" * 80)
    lines.append(
        "Use the tradeoff setting when you want the best reconstruction quality "
        "while keeping the raw lensless measurement sufficiently unintelligible."
    )
    lines.append(
        "Use the best-reconstruction-only setting only if its raw lensless image "
        "also looks sufficiently protected in the visual comparison."
    )

    summary = "\n".join(lines)

    print("")
    print(summary)

    with open(os.path.join(out_dir, "tradeoff_selection.txt"), "w") as f:
        f.write(summary)

    with open(os.path.join(out_dir, "results_with_tradeoff.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("")
    print("Saved:")
    print(f"  {os.path.join(out_dir, 'tradeoff_graph_1_reconstruction.png')}")
    print(f"  {os.path.join(out_dir, 'tradeoff_graph_2_lensless_protection.png')}")
    print(f"  {os.path.join(out_dir, 'tradeoff_best_visual.png')}")
    print(f"  {os.path.join(out_dir, 'tradeoff_selection.txt')}")
    print(f"  {os.path.join(out_dir, 'results_with_tradeoff.json')}")


# =========================================================================
# Main
# =========================================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input_path",
        type=str,
        nargs="?",
        default="test.png",
        help="Input image path.",
    )

    parser.add_argument(
        "--out",
        type=str,
        default="recon_tradeoff",
        help="Output directory.",
    )

    parser.add_argument(
        "--lpips-threshold",
        type=float,
        default=0.55,
        help="Minimum lensless LPIPS required for protection. Higher is stricter.",
    )

    parser.add_argument(
        "--ssim-threshold",
        type=float,
        default=0.25,
        help="Maximum lensless SSIM allowed if LPIPS is unavailable. Lower is stricter.",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.input_path):
        print(f"Error: input file not found: {args.input_path}")
        sys.exit(1)

    results, gt, out_dir = run_sweep(
        input_path=args.input_path,
        out_dir=args.out,
    )

    plot_tradeoff_lines_and_choose(
        results=results,
        out_dir=out_dir,
        lpips_threshold=args.lpips_threshold,
        ssim_threshold=args.ssim_threshold,
    )


if __name__ == "__main__":
    main()