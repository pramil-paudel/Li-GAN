#!/usr/bin/env python3
"""
evaluate_v3.py
==============

Everything that can be measured on a trained run without training a
detector. Runs with no arguments; settings below. Put it next to
run_stego_v3.py (it imports the driver's network builder).

    python3 evaluate_v3.py

For each run in RUNS and each dataset in DATASETS (test split):

 1. FIDELITY        container vs cover: PSNR / SSIM / LPIPS
                    recovered measurement vs true measurement: PSNR / SSIM
                    reconstructed scene vs true scene (V7, correct PSF):
                    PSNR / SSIM, next to the ceiling (scene reconstructed
                    from the TRUE measurement)
 2. STORAGE AND     the container is distorted before the reveal network
    DISTORTION      reads it: float (none), 16-bit, 8-bit, JPEG 95/90/75,
                    Gaussian noise sigma 1 and 2 (8-bit units, then 8-bit)
 3. PSF KEY         recovered (and true) measurements reconstructed with
                    the correct PSF and with wrong ones: another MLS state,
                    random binary masks, and the correct PSF perturbed by
                    noise (key tolerance)
 4. DIAGNOSTICS     residual size (8-bit steps), fraction of values changed,
                    2x2 sublattice spread (PixelShuffle signature), residual
                    band split vs the cover's
 5. EXPORTS         8-bit cover / container PNGs for SRNet, an example
                    figure, and CSV + text tables

OUTPUT  (inside the run folder the driver created)
    training/<BASE_NAME>_<SECRET_TYPE>__<variant>/evaluation/
        report.txt            all tables
        fidelity.csv  storage.csv  key.csv  diagnostics.csv
        figures/<dataset>_examples.png
        srnet_png/<dataset>/{cover,stego}/00000.png ...
"""

import csv
import importlib
import io
import os
import sys
import time

import numpy as np
import torch

# ══════════════════════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════════════════════
# Arms to evaluate. The run folder comes from run_stego_v3.py's settings:
#     <OUTPUT_ROOT>/<BASE_NAME>_<SECRET_TYPE>__<variant>
# and results are written to <run folder>/evaluation/.
# For a run trained under another name, give its folder as run_dir.
RUNS = [
    dict(variant="v3_global"),
    # dict(variant="baseline", run_dir="./training/div2k_testing_new_architecture__baseline"),
]

# Test sets. Both have *_cover, *_secret (RGB scene) and *_secret_lensless (.npy).
DATASETS = [
    ("imagenet", "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"),
    ("div2k",    "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"),
]
SPLIT        = "test"       # "test" | "validation"
MAX_IMAGES   = 500          # per dataset (0 = all); scene reconstruction runs on CPU
BATCH_SIZE   = 8
EXPORT_PNG   = 500          # 8-bit cover/container pairs written for SRNet (0 = none)
N_FIGURE     = 6            # examples in the figure
EVAL_SUBDIR  = "evaluation"   # results folder inside each run folder

# Distortions applied to the container before the reveal network.
DISTORTIONS = ["float", "16bit", "8bit", "jpeg95", "jpeg90", "jpeg75", "noise1", "noise2"]

# Wrong PSF keys. "correct" is always evaluated first.
KEY_SEED = 0
WRONG_KEYS = [
    "mls_other_state",      # MLS sequence from a different shift-register state
    "random_mask_1",        # random binary mask, same size and fill
    "random_mask_2",
    "psf_noise_1pct",       # correct PSF + Gaussian noise, 1% of its std
    "psf_noise_10pct",      # 10%
]

# Lensless converter module (same as stego_run_two.py imports).
CONVERTER_MODULES = ("lensless.lenslessThree", "LenslessConverterThree", "lenslessThree")

# ══════════════════════════════════════════════════════════════

import run_stego_v3 as drv                               # build_networks
from stego_run_two import load_folders, batch_psnr, batch_ssim, batch_lpips, to_01
from hiding_reveal_v2 import phase_statistics, band_split

lc = None
for _m in CONVERTER_MODULES:
    try:
        lc = importlib.import_module(_m)
        break
    except ImportError:
        continue
if lc is None:
    sys.exit(f"could not import the lensless converter from any of {CONVERTER_MODULES}")


# ──────────────────────────────────────────────────────────
#  Networks
# ──────────────────────────────────────────────────────────
def load_state(net, path):
    sd = torch.load(path, map_location="cpu")
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)


def run_folder(run):
    if run.get("run_dir"):
        return run["run_dir"]
    return os.path.join(drv.OUTPUT_ROOT, f"{drv.BASE_NAME}_{drv.SECRET_TYPE}__{run['variant']}")


def load_run(run, device):
    H, R = drv.build_networks(device, run["variant"])
    ck = os.path.join(run_folder(run), "checkPoints")
    load_state(H, os.path.join(ck, "netH.pth"))
    load_state(R, os.path.join(ck, "netR.pth"))
    H.eval(); R.eval()
    if hasattr(H, "storage_bits"):          # v3: float container; distortions applied here
        H.storage_bits = None
        H.hard_forward = True
    return H, R


def reveal(R, c):
    out = R(c)
    return out[0] if isinstance(out, tuple) else out


# ──────────────────────────────────────────────────────────
#  Distortions (container in [-1, 1])
# ──────────────────────────────────────────────────────────
def quantize(c, bits):
    L = 2 ** bits - 1
    return torch.round((c.clamp(-1, 1) + 1) * L / 2) * 2 / L - 1


def jpeg(c, quality):
    from PIL import Image
    out = []
    u8 = ((c.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for im in u8:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(np.asarray(Image.open(buf).convert("RGB")))
    t = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().to(c.device)
    return t / 127.5 - 1


def distort(c, name, gen):
    if name == "float":
        return c
    if name == "16bit":
        return quantize(c, 16)
    if name == "8bit":
        return quantize(c, 8)
    if name.startswith("jpeg"):
        return jpeg(c, int(name[4:]))
    if name.startswith("noise"):
        sigma = float(name[5:]) / 127.5                 # 8-bit units -> [-1, 1]
        n = torch.randn(c.shape, generator=gen, device="cpu").to(c.device) * sigma
        return quantize(c + n, 8)
    raise ValueError(name)


# ──────────────────────────────────────────────────────────
#  PSF keys (swap the converter's cached PSF)
# ──────────────────────────────────────────────────────────
def psf_from_mask(mask_vec):
    interp = lc.generate_interp_matrix(lc.depthList, lc.locSensor, lc.locMask,
                                       lc.unitMask, lc.numSensorPix, lc.numMaskPix)[:, :, 0]
    v = np.asarray(mask_vec, dtype=np.float64).reshape(-1, 1)
    return interp @ (v @ v.T) @ interp.T


def install_psf(psf):
    full_len = lc.numSensorPix + lc.numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=(full_len, full_len))
    power = np.abs(psf_fft) ** 2
    lam = lc.WIENER_FRACTION * power.max()
    lc._psf_cache.clear()
    lc._psf_cache.update(psf=psf, psf_fft=psf_fft, full_len=full_len,
                         wiener_denom=power + lam, **{"lambda": lam})


def make_key(name, correct_psf, rng):
    from scipy.signal import max_len_seq
    m = int(np.log2(lc.numMaskPix + 1))
    if name == "correct":
        return correct_psf
    if name == "mls_other_state":
        state = np.zeros(m, dtype=np.int8); state[0] = 1      # default state is all ones
        return psf_from_mask(max_len_seq(m, state=state)[0])
    if name.startswith("random_mask"):
        ref = max_len_seq(m)[0]
        v = (rng.random(ref.size) < ref.mean()).astype(np.float64)
        return psf_from_mask(v)
    if name.startswith("psf_noise"):
        frac = float(name.split("_")[-1].replace("pct", "")) / 100.0
        return correct_psf + frac * correct_psf.std() * rng.standard_normal(correct_psf.shape)
    raise ValueError(name)


def reconstruct(meas01, chunk=16):
    """(N,3,128,128) measurement in [0,1] -> scene in [0,1], current PSF."""
    outs = []
    for i in range(0, meas01.shape[0], chunk):
        outs.append(lc.partial_reconstruct_tensor_rev_V7_128(meas01[i:i + chunk]).cpu())
    return torch.cat(outs)


def scores(pred01, ref01, chunk=64):
    p, s = [], []
    for i in range(0, pred01.shape[0], chunk):
        a, b = pred01[i:i + chunk], ref01[i:i + chunk]
        p.append(batch_psnr(a, b) * a.shape[0])
        s.append(batch_ssim(a, b) * a.shape[0])
    n = pred01.shape[0]
    return sum(p) / n, sum(s) / n


# ──────────────────────────────────────────────────────────
#  Evaluation of one run on one dataset
# ──────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(run, H, R, ds_name, ds_dir, device, out_dir):
    loaders = load_folders(ds_dir, BATCH_SIZE, 0, secret_mode="lensless")
    cov_l, sec_l = (loaders[4], loaders[5]) if SPLIT == "test" else (loaders[2], loaders[3])

    gen = torch.Generator().manual_seed(0)
    acc = {d: dict(cp=0.0, cs=0.0, cl=0.0, mp=0.0, ms=0.0) for d in DISTORTIONS}
    rev_store = {d: [] for d in DISTORTIONS}
    gt_meas, gt_scene, fig_cov, fig_cont = [], [], [], []
    diag = dict(resid=0.0, changed=0.0, phase_rel=0.0, rlow=0.0, rmid=0.0, rhigh=0.0,
                clow=0.0, cmid=0.0, chigh=0.0)
    png_dir = os.path.join(out_dir, "srnet_png", ds_name)
    if EXPORT_PNG:
        os.makedirs(os.path.join(png_dir, "cover"), exist_ok=True)
        os.makedirs(os.path.join(png_dir, "stego"), exist_ok=True)
    from PIL import Image

    n = 0
    for cb, sb in zip(cov_l, sec_l):
        cover01 = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device).clamp(0, 1)
        meas01 = sb[0].to(device).clamp(0, 1)
        scene01 = sb[1].clamp(0, 1)
        if MAX_IMAGES and n + cover01.shape[0] > MAX_IMAGES:
            k = MAX_IMAGES - n
            cover01, meas01, scene01 = cover01[:k], meas01[:k], scene01[:k]
        bs = cover01.shape[0]
        if bs == 0:
            break

        cover = cover01 * 2 - 1
        cont = H(cover, meas01 * 2 - 1)

        for d in DISTORTIONS:
            c = distort(cont, d, gen)
            rev = reveal(R, c)
            acc[d]["cp"] += batch_psnr(to_01(c), cover01) * bs
            acc[d]["cs"] += batch_ssim(to_01(c), cover01) * bs
            acc[d]["cl"] += batch_lpips(to_01(c), cover01, device) * bs
            acc[d]["mp"] += batch_psnr(to_01(rev), meas01) * bs
            acc[d]["ms"] += batch_ssim(to_01(rev), meas01) * bs
            rev_store[d].append(to_01(rev).cpu())

        # diagnostics on the float container
        r = (cont - cover)
        diag["resid"] += float((r * 127.5).pow(2).mean().sqrt()) * bs
        diag["changed"] += float(((r * 127.5).abs() >= 0.5).float().mean()) * bs
        diag["phase_rel"] += phase_statistics(cont, cover)["relative_spread"] * bs
        br, bc = band_split(r), band_split(cover)
        for k_ in ("low", "mid", "high"):
            diag["r" + k_] += br[k_] * bs
            diag["c" + k_] += bc[k_] * bs

        gt_meas.append(meas01.cpu()); gt_scene.append(scene01.cpu())
        if len(fig_cov) * BATCH_SIZE < N_FIGURE:
            fig_cov.append(cover01.cpu()); fig_cont.append(to_01(cont).cpu())

        if EXPORT_PNG:
            c8 = ((quantize(cont, 8) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            v8 = (cover01 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            for i in range(bs):
                j = n + i
                if j >= EXPORT_PNG:
                    break
                Image.fromarray(v8[i]).save(os.path.join(png_dir, "cover", f"{j:05d}.png"))
                Image.fromarray(c8[i]).save(os.path.join(png_dir, "stego", f"{j:05d}.png"))

        n += bs
        if MAX_IMAGES and n >= MAX_IMAGES:
            break

    gt_meas = torch.cat(gt_meas); gt_scene = torch.cat(gt_scene)
    for d in DISTORTIONS:
        rev_store[d] = torch.cat(rev_store[d])
        for k_ in acc[d]:
            acc[d][k_] /= n
    for k_ in diag:
        diag[k_] /= n

    # ---- scene reconstruction, correct PSF ----
    correct_psf = lc._get_psf_fft()["psf"].copy()
    t0 = time.time()
    ceiling = scores(reconstruct(gt_meas), gt_scene)
    scene = {}
    for d in DISTORTIONS:
        scene[d] = scores(reconstruct(rev_store[d]), gt_scene)
    print(f"    scene reconstruction (correct PSF): {time.time() - t0:.0f}s")

    # ---- PSF key test ----
    rng = np.random.default_rng(KEY_SEED)
    key_rows = [("correct", ceiling, scene["float"])]
    fig_wrong = None
    try:
        for key in WRONG_KEYS:
            install_psf(make_key(key, correct_psf, rng))
            rec_rev = reconstruct(rev_store["float"])
            key_rows.append((key, scores(reconstruct(gt_meas), gt_scene),
                             scores(rec_rev, gt_scene)))
            if fig_wrong is None and key.startswith("random_mask"):
                fig_wrong = rec_rev[:N_FIGURE]
    finally:
        install_psf(correct_psf)                     # always restore the real key

    # ---- figure ----
    try:
        fig_path = os.path.join(out_dir, "figures", f"{ds_name}_examples.png")
        os.makedirs(os.path.dirname(fig_path), exist_ok=True)
        make_figure(torch.cat(fig_cov)[:N_FIGURE], torch.cat(fig_cont)[:N_FIGURE],
                    gt_scene[:N_FIGURE], gt_meas[:N_FIGURE], rev_store["float"][:N_FIGURE],
                    reconstruct(rev_store["float"][:N_FIGURE]), fig_wrong, fig_path)
    except Exception as e:
        print(f"    [figure skipped: {e}]")

    return dict(n=n, acc=acc, scene=scene, ceiling=ceiling, keys=key_rows, diag=diag)


def make_figure(cov, cont, scene, meas, rev, rec, rec_wrong, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    diff = (cont - cov).abs()
    diff = diff / diff.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    rows = [("Cover", cov), ("Container", cont), ("|Container - Cover| (scaled)", diff),
            ("Secret scene", scene), ("Secret measurement", meas),
            ("Recovered measurement", rev), ("Reconstruction, correct PSF", rec)]
    if rec_wrong is not None:
        rows.append(("Reconstruction, wrong PSF", rec_wrong))
    k = cov.shape[0]
    fig, axes = plt.subplots(len(rows), k, figsize=(2.0 * k, 2.0 * len(rows)), dpi=130)
    axes = np.atleast_2d(axes)
    for i, (title, t) in enumerate(rows):
        for j in range(k):
            ax = axes[i, j]
            ax.imshow(t[j].permute(1, 2, 0).clamp(0, 1).numpy())
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(title, fontsize=7, rotation=0, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Reporting
# ──────────────────────────────────────────────────────────
def report(run, results, out_dir):
    lines = [f"Run: {run['variant']}   {run_folder(run)}   secret: {drv.SECRET_TYPE}", ""]
    fid, sto, key, dia = [], [], [], []
    for ds, r in results.items():
        a, s, c = r["acc"]["float"], r["scene"]["float"], r["ceiling"]
        lines += [f"== {ds} ({SPLIT}, {r['n']} images) ==", "",
                  "1. Fidelity (float container)",
                  f"   container vs cover      PSNR {a['cp']:6.2f} dB   SSIM {a['cs']:.4f}   LPIPS {a['cl']:.4f}",
                  f"   recovered measurement   PSNR {a['mp']:6.2f} dB   SSIM {a['ms']:.4f}",
                  f"   reconstructed scene     PSNR {s[0]:6.2f} dB   SSIM {s[1]:.4f}",
                  f"   ceiling (true meas.)    PSNR {c[0]:6.2f} dB   SSIM {c[1]:.4f}", ""]
        fid.append([ds, r["n"], a["cp"], a["cs"], a["cl"], a["mp"], a["ms"], s[0], s[1], c[0], c[1]])

        lines += ["2. Storage and distortion of the container",
                  f"   {'container':>9} {'cover PSNR':>11} {'meas PSNR':>10} {'scene PSNR':>11} {'scene SSIM':>11}"]
        for d in DISTORTIONS:
            a_, s_ = r["acc"][d], r["scene"][d]
            lines.append(f"   {d:>9} {a_['cp']:11.2f} {a_['mp']:10.2f} {s_[0]:11.2f} {s_[1]:11.4f}")
            sto.append([ds, d, a_["cp"], a_["cs"], a_["mp"], a_["ms"], s_[0], s_[1]])
        lines.append("")

        lines += ["3. PSF key (scene reconstruction)",
                  f"   {'key':>16} {'from true meas.':>16} {'from recovered':>15}"]
        for name, gt, rv in r["keys"]:
            lines.append(f"   {name:>16} {gt[0]:13.2f} dB {rv[0]:12.2f} dB")
            key.append([ds, name, gt[0], gt[1], rv[0], rv[1]])
        lines.append("")

        g = r["diag"]
        lines += ["4. Diagnostics (float container)",
                  f"   residual RMS                {g['resid']:.3f} 8-bit steps",
                  f"   values changed (>=0.5 step) {g['changed']:.4f}",
                  f"   2x2 sublattice spread       {g['phase_rel']:.4f}  (relative; 0 = no lattice)",
                  f"   residual band low/mid/high  {g['rlow']:.3f} / {g['rmid']:.3f} / {g['rhigh']:.3f}",
                  f"   cover band low/mid/high     {g['clow']:.3f} / {g['cmid']:.3f} / {g['chigh']:.3f}", ""]
        dia.append([ds, g["resid"], g["changed"], g["phase_rel"], g["rlow"], g["rmid"], g["rhigh"]])

    def wcsv(name, header, rows):
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    wcsv("fidelity.csv", ["dataset", "n", "cover_psnr", "cover_ssim", "cover_lpips",
                          "meas_psnr", "meas_ssim", "scene_psnr", "scene_ssim",
                          "ceiling_psnr", "ceiling_ssim"], fid)
    wcsv("storage.csv", ["dataset", "container", "cover_psnr", "cover_ssim",
                         "meas_psnr", "meas_ssim", "scene_psnr", "scene_ssim"], sto)
    wcsv("key.csv", ["dataset", "key", "scene_psnr_true_meas", "scene_ssim_true_meas",
                     "scene_psnr_recovered", "scene_ssim_recovered"], key)
    wcsv("diagnostics.csv", ["dataset", "residual_rms_steps", "changed_fraction",
                             "sublattice_spread", "resid_low", "resid_mid", "resid_high"], dia)
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if drv.SECRET_TYPE != "lensless":
        sys.exit("evaluate_v3.py needs SECRET_TYPE = 'lensless' in run_stego_v3.py "
                 "(scene reconstruction and the PSF key test use the lensless measurement).")
    for run in RUNS:
        rd = run_folder(run)
        if not os.path.isdir(os.path.join(rd, "checkPoints")):
            print(f"\n[skip] no checkpoints in {rd}")
            continue
        out_dir = os.path.join(rd, EVAL_SUBDIR)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n### {run['variant']}  ->  {out_dir}")
        H, R = load_run(run, device)
        results = {}
        for ds_name, ds_dir in DATASETS:
            print(f"  dataset {ds_name}: {ds_dir}")
            results[ds_name] = evaluate(run, H, R, ds_name, ds_dir, device, out_dir)
        report(run, results, out_dir)
        del H, R
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
