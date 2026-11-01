#!/usr/bin/env python3
"""
test_noise_sensitivity.py
=========================

Converts each test image to a lensless measurement IN THIS SCRIPT, then
applies the same noise to both payloads and compares how fast each one
degrades.

    test_secret/class_0/*.png    the RGB payload (the scene)
    -> convert_into_lensless()   the lensless payload, made here

WHY IT CONVERTS RATHER THAN READING STORED .npy
-----------------------------------------------
An earlier version read the measurements from disk. That made the
result depend on whether the stored dataset was generated with the same
camera settings the module currently has -- and it was not: the check
reported 25.9 LSB of disagreement, which meant the reconstruction was
deconvolving with a PSF that did not match the forward model that made
the data, and nothing in the lensless column could be trusted.

Converting here removes that failure mode by construction. The PSF that
creates the measurement and the PSF that inverts it are the same object
in the same process. There is no dataset to keep in sync, no pairing to
get wrong, and no verification step needed.

THE QUESTION
------------
Apply the SAME noise to both payloads. Does delivered quality fall at
the same rate?

    hypothesis   lensless is FLAT (insensitive), RGB DEGRADES.

Both payloads are 8-bit values in [0,1], so a perturbation in LSB units
is identical for both by construction. Nothing has to be baseline
matched and there is nothing to argue about.

HOW dVM IS DEFINED
------------------
Measuring from zero noise does not work: the RGB path's no-noise PSNR
is infinite, because the photo IS the payload. So both paths are
referenced to the SAME lowest tested noise level:

    d(level) = quality(level_ref) - quality(level)

Each path is compared against itself, so the lensless inversion ceiling
cancels and is never charged against it. The comparison is of SLOPE --
how fast each loses quality. Flat means robust.

THE TRAP THIS GUARDS AGAINST
----------------------------
A flat curve has two possible causes:

   (a) the representation really is robust           <- the claim
   (b) the reconstruction COLLAPSED toward a uniform
       image, and PSNR rewards predicting the mean   <- an artifact

They are indistinguishable in PSNR. Two things separate them:

  contrast retention   std(recovered)/std(original). Near 1 means
                       structure survived; near 0 is a grey rectangle
                       that happens to score well.

  variance-matched     rescale the output to the original's contrast
  PSNR (dVM)           BEFORE scoring, so a washed-out result has its
                       noise amplified back to full scale and is
                       penalised instead of rewarded. Quote this one.

An earlier run reported a lensless "win" where the reconstruction kept
3.8% of the original contrast. SSIM did not catch it either -- on
smooth scenes SSIM ROSE as corruption increased. Hence both guards, on
every row.

USAGE
-----
    python3 data_preprocessing/test_noise_sensitivity.py

Runs all three noise models on the test split and writes a JSON and a
PNG for each. No arguments needed.
"""

import argparse
import importlib
import json
import os
import sys
from math import log10, sqrt
from pathlib import Path

import numpy as np

# ──────────────────────────────────────────────────────────────────
#  Locate the converter.
#
#  Running `python3 data_preprocessing/test_noise_sensitivity.py` puts
#  data_preprocessing/ on sys.path, NOT the current directory -- so a
#  `lensless/` package at the repo root is invisible. Prepend the
#  plausible roots before importing, so the script works from anywhere
#  without the caller having to set PYTHONPATH.
# ──────────────────────────────────────────────────────────────────
import os, sys                      # noqa: E401 -- deliberately repeated here
from pathlib import Path            # so this block stands alone if moved

_HERE = Path(__file__).resolve().parent
for _cand in (Path.cwd(), _HERE, _HERE.parent, _HERE.parent.parent):
    _s = str(_cand)
    if _s not in sys.path:
        sys.path.insert(0, _s)

try:
    import torch
except ImportError:
    raise SystemExit("torch is required (the reconstruction is a torch module).")

lenslessConverter = None
_tried = ["lensless.lenslessThree", "lensless.LenslessConverterThree",
          "lenslessThree", "LenslessConverterThree"]
for _name in _tried:
    try:
        lenslessConverter = importlib.import_module(_name)
        break
    except ImportError:
        continue

if lenslessConverter is None:
    found = [str(p.parent) for c in (Path.cwd(), _HERE, _HERE.parent)
             for p in c.glob("**/lensless/__init__.py")][:3]
    raise SystemExit(
        "could not import the lensless converter.\n"
        f"  tried module names: {', '.join(_tried)}\n"
        f"  searched roots:     {', '.join(str(p) for p in (Path.cwd(), _HERE, _HERE.parent))}\n"
        + (f"  a lensless package exists under: {', '.join(found)}\n"
           "  -> run from there, or: PYTHONPATH=<that path> python3 "
           + os.path.relpath(__file__) + "\n" if found else
           "  no lensless package found nearby.\n"
           "  -> run from the directory you run make_sten_data_lensless.py from.\n")
    )

for _fn in ("partial_reconstruct_tensor_rev_V7_128", "convert_into_lensless"):
    if not hasattr(lenslessConverter, _fn):
        raise SystemExit(
            f"imported {lenslessConverter.__name__} but it has no {_fn}().\n"
            "That is not the converter this script expects."
        )
print(f"using converter: {lenslessConverter.__name__} "
      f"({getattr(lenslessConverter, '__file__', '?')})")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# ══════════════════════════════════════════════════════════════════
#  SETTINGS  (command line overrides these)
# ══════════════════════════════════════════════════════════════════
ROOT        = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS_TWO"
DATASET     = "DIV2K_STEN"
SPLIT       = "test"
SECRET_SIZE = 128
BATCH_SIZE  = 8
MAX_IMAGES  = 0          # 0 = all

# All three run in one invocation. "lsb" is the one closest to what a
# disk write or a mild channel actually does to a stored payload, so it
# is the headline result; "gaussian" is the clean analytic case and
# "bitflip" is the heavy-tailed one.
NOISE_MODELS = ["gaussian", "lsb", "bitflip"]
GAUSS_LSB   = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
FLIP_PROB   = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
LSB_PROB    = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
LSB_PLANES  = 2

MAKE_FIGURE = True

SEED           = 0
CONTRAST_FLOOR = 0.50    # below this, a flat curve is a collapse

OUT_PREFIX = "noise_sensitivity_test"

# validated palette (passes all six checks, light surface)
C_RGB, C_LENS = "#eb6834", "#2a78d6"
INK, INK_2, INK_MUTED, SURFACE = "#0b0b0b", "#52514e", "#8a8882", "#fcfcfb"


# ══════════════════════════════════════════════════════════════════
#  Pairing
# ══════════════════════════════════════════════════════════════════
def list_scenes(root, dataset, split, limit=0):
    """Every image in {split}_secret. No .npy, no pairing, nothing to mis-match."""
    sec = Path(root)/dataset/f"{split}_secret"
    if not sec.is_dir():
        raise SystemExit(f"missing folder: {sec}")
    files = sorted(p for p in sec.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"no images found under {sec}")
    return files[:limit] if limit else files


def load_scene(path, size):
    """
    Identical to make_sten_data_lensless.py's SecretImageDataset:
    BICUBIC resize then ToTensor. Kept the same so the measurement this
    script produces is the one that pipeline would have produced.
    """
    from PIL import Image
    from torchvision import transforms as tvT
    from torchvision.transforms import InterpolationMode
    tf = tvT.Compose([
        tvT.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])
    return tf(Image.open(path).convert("RGB")).numpy().astype(np.float64)


def make_measurements(scenes, device, batch_size):
    """
    Scene -> lensless measurement, using the same converter that will
    reconstruct it moments later.

    This is the whole point of converting in-script: the forward PSF and
    the inverse PSF are the same object in the same process, so they
    cannot disagree. Reading measurements from disk reintroduced that
    risk and it had already bitten once (25.9 LSB of disagreement with
    the stored dataset).
    """
    out = []
    for i0 in range(0, len(scenes), batch_size):
        batch = np.stack(scenes[i0:i0 + batch_size])
        t = torch.from_numpy(batch).float().to(device)
        with torch.no_grad():
            m = lenslessConverter.convert_into_lensless(t)
        out.extend(m.detach().cpu().numpy().astype(np.float64))
        print(f"    converted {min(i0+batch_size, len(scenes))}/{len(scenes)}",
              end="\r", flush=True)
    print(" " * 56)          # clear the progress line and move on
    return out


# ══════════════════════════════════════════════════════════════════
#  Noise -- identical treatment of both payloads
# ══════════════════════════════════════════════════════════════════
def add_noise(x01, level, rng, model):
    if model == "gaussian":
        v = np.round(x01*255.0) + level*rng.standard_normal(x01.shape)
        return np.clip(v, 0, 255)/255.0
    planes = 8 if model == "bitflip" else LSB_PLANES
    v = np.round(np.clip(x01, 0, 1)*255.0).astype(np.uint8)
    for b in range(planes):
        v = v ^ ((rng.random(v.shape) < level).astype(np.uint8) << b)
    return v.astype(np.float64)/255.0


# ══════════════════════════════════════════════════════════════════
#  Metrics
# ══════════════════════════════════════════════════════════════════
def affine_fit(xhat, x):
    """
    Best per-image affine fit. The forward model min-max normalizes, so
    absolute scale is not recoverable; without this the score would
    measure scale recovery instead of information loss. Applied to BOTH
    paths so neither gains from it.
    """
    a = xhat.ravel()
    A = np.stack([a, np.ones_like(a)], 1)
    coef, *_ = np.linalg.lstsq(A, x.ravel(), rcond=None)
    return (A @ coef).reshape(x.shape)


def variance_matched(xhat, x):
    """Force the output to the original's contrast, then score it."""
    sh = xhat.std()
    if sh < 1e-12:
        return np.full_like(x, float(x.mean()))
    return (xhat - xhat.mean())/sh*x.std() + x.mean()


def score(xhat, x):
    fit = np.clip(affine_fit(xhat, x), 0, 1)
    e = float(np.sqrt(np.mean((fit - x)**2)))
    vm = np.clip(variance_matched(xhat, x), 0, 1)
    ev = float(np.sqrt(np.mean((vm - x)**2)))
    return {
        "psnr": 99.0 if e == 0 else 20*log10(1.0/e),
        "vm": 99.0 if ev == 0 else 20*log10(1.0/ev),
        "contrast": float(fit.std()/max(x.std(), 1e-12)),
    }


def reconstruct_batch(meas_list, device):
    """Their V7 reconstruction, batched."""
    t = torch.from_numpy(np.stack(meas_list)).float().to(device)
    with torch.no_grad():
        out = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(t)
    return out.detach().cpu().numpy().astype(np.float64)


# ══════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--split", default=SPLIT)
    ap.add_argument("--model", default=None,
                    choices=["gaussian", "bitflip", "lsb"],
                    help="run just one model instead of all of NOISE_MODELS")
    ap.add_argument("--max_images", type=int, default=MAX_IMAGES)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out_prefix", default=OUT_PREFIX)
    ap.add_argument("--no_figure", action="store_true")
    args = ap.parse_args()

    models = [args.model] if args.model else list(NOISE_MODELS)
    do_figure = MAKE_FIGURE and not args.no_figure

    device = torch.device("cuda" if (args.device == "auto" and
                                     torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    print("="*78)
    print(f"  NOISE SENSITIVITY -- {args.split} split")
    print(f"  models: {', '.join(models)}")
    print("="*78)

    # The camera is printed, not verified: the measurement is generated
    # below by this same module, so there is no stored dataset that could
    # disagree with it. Recording the settings keeps the output
    # self-documenting.
    for _attr in ("unitMask", "unitSensor", "numMaskPix", "numSensorPix",
                  "d", "WIENER_FRACTION"):
        if hasattr(lenslessConverter, _attr):
            print(f"  {_attr:>16} = {getattr(lenslessConverter, _attr)}")

    files = list_scenes(args.root, args.dataset, args.split, args.max_images)
    print(f"\n  images: {len(files)}     device: {device}")

    scenes = [load_scene(p, SECRET_SIZE) for p in files]
    print("  converting to lensless ...")
    meas = make_measurements(scenes, device, args.batch_size)

    lv_count = len(np.unique(np.round(meas[0]*255)))
    detail = float(np.mean([np.abs(np.diff(x, axis=2)).mean() for x in scenes]))
    print(f"  measurement: range [{min(m.min() for m in meas):.4f}, "
          f"{max(m.max() for m in meas):.4f}], "
          f"{lv_count} distinct levels in the first")
    print(f"  scene detail (mean |horizontal gradient|): {detail:.4f}")
    if detail < 0.02:
        print("  [warn] scenes are very smooth; a collapsed reconstruction")
        print("         can score well. Read the contrast column carefully.")

    # A round-trip floor: reconstruct the clean measurement. If this is
    # already poor, every later row inherits it, and a flat curve may be
    # a floor effect rather than robustness.
    clean = reconstruct_batch(meas[:min(8, len(meas))], device)
    cs = [score(r, x) for r, x in zip(clean, scenes)]
    print(f"  clean round-trip: {np.mean([c['psnr'] for c in cs]):.2f} dB, "
          f"contrast {np.mean([c['contrast'] for c in cs]):.3f}")

    summary = []
    for model in models:
        summary.append(
            run_model(model, scenes, meas, files, device, args,
                      detail, do_figure))

    # ---- one line per model, so three runs are comparable at a glance ----
    print()
    print("="*78)
    print("  SUMMARY -- variance-matched loss over each model's full range")
    print("="*78)
    print(f"  {'model':>10} {'RGB lost':>10} {'lensless lost':>14} "
          f"{'ratio':>7} {'lens contrast':>14}  verdict")
    print("  " + "-"*74)
    for s in summary:
        print(f"  {s['model']:>10} {s['rgb_dvm']:>7.2f} dB {s['lens_dvm']:>11.2f} dB "
              f"{s['ratio']:>6.1f}x {s['lens_contrast']:>14.3f}  {s['verdict']}")
    print()
    print("  Quote the variance-matched numbers. 'lsb' is the model closest")
    print("  to what a disk write or mild channel does to a stored payload.")
    print("="*78)


def run_model(model, scenes, meas, files, device, args, detail, do_figure):
    levels = {"gaussian": GAUSS_LSB, "bitflip": FLIP_PROB,
              "lsb": LSB_PROB}[model]
    unit = {"gaussian": "sigma (LSB)", "bitflip": "flip prob / bit",
            "lsb": f"flip prob ({LSB_PLANES} LSB planes)"}[model]

    print()
    print("-"*78)
    print(f"  MODEL: {model}")
    print("-"*78)

    rows = []
    for lv in levels:
        rgb_s, lens_s = [], []
        for i0 in range(0, len(scenes), args.batch_size):
            sl = slice(i0, i0 + args.batch_size)
            bx, bm = scenes[sl], meas[sl]

            noisy_m = []
            for j, (x, m) in enumerate(zip(bx, bm)):
                idx = i0 + j
                # identical draw for both payloads
                r1 = np.random.default_rng(SEED + idx)
                r2 = np.random.default_rng(SEED + idx)
                rgb_s.append(score(add_noise(x, lv, r1, model), x))
                noisy_m.append(add_noise(m, lv, r2, model))

            rec = reconstruct_batch(noisy_m, device)
            for x, r in zip(bx, rec):
                lens_s.append(score(r, x))

        def mean(lst, k):
            return float(np.mean([s[k] for s in lst]))

        def sem(lst, k):
            """
            Standard error of the mean across images. This is what says
            whether the split is large enough: if the gap between the two
            payloads is not several times the SEM, the result is noise and
            no amount of interpretation will fix it.
            """
            v = np.asarray([s[k] for s in lst], dtype=np.float64)
            return float(v.std(ddof=1)/sqrt(len(v))) if len(v) > 1 else 0.0

        rows.append({
            "level": float(lv),
            "rgb_psnr": mean(rgb_s, "psnr"), "rgb_vm": mean(rgb_s, "vm"),
            "rgb_contrast": mean(rgb_s, "contrast"),
            "rgb_vm_sem": sem(rgb_s, "vm"),
            "lens_psnr": mean(lens_s, "psnr"), "lens_vm": mean(lens_s, "vm"),
            "lens_contrast": mean(lens_s, "contrast"),
            "lens_vm_sem": sem(lens_s, "vm"),
        })
        print(f"    {unit} = {lv:<8g} done")

    ref = rows[0]
    for r in rows:
        r["rgb_dpsnr"] = ref["rgb_psnr"] - r["rgb_psnr"]
        r["lens_dpsnr"] = ref["lens_psnr"] - r["lens_psnr"]
        r["rgb_dvm"] = ref["rgb_vm"] - r["rgb_vm"]
        r["lens_dvm"] = ref["lens_vm"] - r["lens_vm"]

    # ══════════════ report ══════════════
    print()
    print(f"  reference = {ref['level']:g} {unit}; each path measured against itself")
    print()
    hdr = (f"  {unit:>18} | {'RGB dVM':>8} {'+/-':>6} {'contr':>6} "
           f"| {'lens dVM':>9} {'+/-':>6} {'contr':>6} | {'gap/SEM':>8}")
    print(hdr)
    print("  " + "-"*(len(hdr)-2))
    for r in rows:
        gap = abs(r["rgb_dvm"] - r["lens_dvm"])
        pooled = sqrt(r["rgb_vm_sem"]**2 + r["lens_vm_sem"]**2)
        ratio = gap/pooled if pooled > 1e-9 else float("inf")
        flag = "" if ratio >= 3 or r["level"] == ref["level"] else "  <- noise"
        print(f"  {r['level']:>18g} | {r['rgb_dvm']:>8.2f} {r['rgb_vm_sem']:>6.2f} "
              f"{r['rgb_contrast']:>6.3f} | {r['lens_dvm']:>9.2f} "
              f"{r['lens_vm_sem']:>6.2f} {r['lens_contrast']:>6.3f} "
              f"| {ratio:>8.1f}{flag}")
    print()
    print("  dVM     = quality lost, output rescaled to the original's contrast")
    print("            first so a washed-out result is penalised, not rewarded.")
    print("            This is the number to quote.")
    print("  +/-     = standard error of the mean across images")
    print("  contr   = std(recovered)/std(original); near 0 = washed out")
    print("  gap/SEM = how many standard errors separate the two payloads.")
    print("            Below 3 the difference is not resolvable with this many")
    print("            images -- use a larger split or pool splits.")

    last = rows[-1]
    flat = last["lens_dpsnr"] < 0.5*last["rgb_dpsnr"]
    flat_vm = last["lens_dvm"] < 0.5*last["rgb_dvm"]
    intact = last["lens_contrast"] >= CONTRAST_FLOOR

    print()
    print("  " + "-"*74)
    print(f"  Over the full range   RGB lost {last['rgb_dvm']:.2f} dB, "
          f"lensless lost {last['lens_dvm']:.2f} dB  (variance-matched)")
    print(f"  Contrast at max noise  RGB {last['rgb_contrast']:.3f}, "
          f"lensless {last['lens_contrast']:.3f}")
    _gap = abs(last["rgb_dvm"] - last["lens_dvm"])
    _p = sqrt(last["rgb_vm_sem"]**2 + last["lens_vm_sem"]**2)
    _sep = _gap/_p if _p > 1e-9 else float("inf")
    print(f"  Separation             {_sep:.1f} standard errors "
          f"over {len(scenes)} images")
    if _sep < 3:
        print("  [WARN] under 3 SEM -- this difference is not resolvable with")
        print("         this many images. Nothing is trained here, so there is")
        print("         no leakage reason not to pool splits for a tighter")
        print("         estimate: run --split validation and --split train too.")
    print()
    if flat and flat_vm and intact:
        print("  CLAIM HOLDS. Lensless is flatter, it survives variance")
        print("  matching, and the recovered scene keeps its structure.")
        print(f"  Quote: the same perturbation costs the RGB payload "
              f"{last['rgb_dvm']:.1f} dB")
        print(f"  and the lensless payload {last['lens_dvm']:.1f} dB.")
    elif flat and flat_vm:
        print("  CLAIM HOLDS WITH A CAVEAT. Lensless is flatter and survives")
        print("  variance matching, but contrast falls to "
              f"{last['lens_contrast']:.3f} -- the")
        print("  scene washes out even as PSNR holds. The claim is about the")
        print("  RATE of degradation, not absolute quality. Quote the dVM")
        print("  numbers and show the contrast panel; state the caveat")
        print("  yourself or a reviewer will find it.")
    elif flat:
        print("  DO NOT CLAIM THIS. The dPSNR curve is flat only because the")
        print("  reconstruction collapsed -- the advantage disappears under")
        print("  variance matching. PSNR is rewarding a uniform output.")
    else:
        print("  NO ADVANTAGE. The lensless payload degrades at a comparable")
        print("  or faster rate. Report it and move on.")
    print("="*78)

    out = {"split": args.split, "model": model, "unit": unit,
           "n_images": len(scenes), "scene_detail": detail, "rows": rows}
    jp = f"{args.out_prefix}_{args.split}_{model}.json"
    with open(jp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  wrote {jp}")

    if do_figure:
        figure(rows, unit, last, flat, flat_vm, intact,
               f"{args.out_prefix}_{args.split}_{model}.png",
               args.split, model, len(scenes))

    if flat and flat_vm and intact:
        verdict = "holds"
    elif flat and flat_vm:
        verdict = "holds, washing out"
    elif flat:
        verdict = "COLLAPSE - do not claim"
    else:
        verdict = "no advantage"
    return {"model": model, "rgb_dvm": last["rgb_dvm"],
            "lens_dvm": last["lens_dvm"],
            "ratio": last["rgb_dvm"]/max(last["lens_dvm"], 1e-9),
            "lens_contrast": last["lens_contrast"], "verdict": verdict}


def figure(rows, unit, last, flat, flat_vm, intact, path, split, model, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    lv = [r["level"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.15, wspace=0.26)

    # solid = plain dPSNR (gameable), dashed = variance-matched (not).
    # The gap between them IS the washout, so showing both is the honest
    # presentation rather than a choice between metrics.
    a1.plot(lv, [r["rgb_dpsnr"] for r in rows], "-o", color=C_RGB, lw=2.0,
            ms=4.5, mec=SURFACE, mew=1.2, label="RGB photo")
    a1.plot(lv, [r["rgb_dvm"] for r in rows], "--", color=C_RGB, lw=1.4,
            alpha=.85, label="RGB, variance-matched")
    a1.plot(lv, [r["lens_dpsnr"] for r in rows], "-o", color=C_LENS, lw=2.0,
            ms=4.5, mec=SURFACE, mew=1.2, label="lensless measurement")
    a1.plot(lv, [r["lens_dvm"] for r in rows], "--", color=C_LENS, lw=1.4,
            alpha=.85, label="lensless, variance-matched")
    a2.plot(lv, [r["rgb_contrast"] for r in rows], "-o", color=C_RGB, lw=2.0,
            ms=4.5, mec=SURFACE, mew=1.2)
    a2.plot(lv, [r["lens_contrast"] for r in rows], "-o", color=C_LENS, lw=2.0,
            ms=4.5, mec=SURFACE, mew=1.2)

    for ax, ylab, title in (
        (a1, "quality lost since reference (dB)",
         "Sensitivity: how fast each payload degrades"),
        (a2, "contrast retained   std(out)/std(in)",
         "Guard: did the output keep its structure?")):
        ax.set_xscale("log")
        ax.set_xlabel(unit, color=INK_2)
        ax.set_ylabel(ylab, color=INK_2)
        ax.set_title(title, color=INK, fontsize=10, pad=7, loc="left")
        ax.tick_params(colors=INK_2, labelsize=8.5, width=0.6)
        ax.grid(True, color=INK_MUTED, alpha=.18, lw=.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    a2.axhline(CONTRAST_FLOOR, color=INK_MUTED, lw=.9, ls=(0, (4, 3)))
    a2.text(lv[0], CONTRAST_FLOOR, "  collapse floor", color=INK_MUTED,
            fontsize=8, va="bottom")
    a2.set_ylim(0, max(1.05, a2.get_ylim()[1]))
    a1.legend(loc="upper left", frameon=False, fontsize=8.5,
              labelcolor=INK_2, handlelength=1.6)

    if flat and flat_vm and intact:
        v = "lensless flatter, structure intact"
    elif flat and flat_vm:
        v = (f"lensless flatter ({last['lens_dvm']:.1f} vs "
             f"{last['rgb_dvm']:.1f} dB variance-matched), but washing out")
    elif flat:
        v = "flat only because it COLLAPSED - do not claim"
    else:
        v = "no advantage"
    fig.suptitle(f"Same noise, both payloads  -  {v}",
                 x=0.08, y=0.95, ha="left", fontsize=12, color=INK)
    fig.text(0.08, 0.875, f"{split} split, {n} images, {model} noise. "
             "Each path referenced to its own lowest noise level, so the "
             "lensless inversion ceiling is not charged against it.",
             ha="left", fontsize=8.5, color=INK_2)
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()