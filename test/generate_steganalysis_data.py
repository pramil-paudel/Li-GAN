#!/usr/bin/env python3
"""
generate_steganalysis_dataset.py
================================

Generates cover/stego image-pair datasets for steganalysis training
(SRNet, ZhuNet, or the lightweight probe), at one or more residual
amplification factors.

CRITICAL DESIGN POINT -- why covers are re-saved rather than copied
-------------------------------------------------------------------
The cover that goes INTO HNet is not the original file on disk: it is
bicubic-resized to 128x128 and converted to a float tensor. If we saved
the ORIGINAL file as the cover and the network output as the stego, the
two classes would differ by resampling and encoder history, not only by
embedding -- and a steganalyzer would learn THAT difference instead.
The resulting AUC would be meaningless.

So both classes travel an identical path:

    original file
        -> bicubic resize to 128x128, ToTensor        (shared)
        -> [cover branch]  quantize to 8-bit, save PNG
        -> [stego branch]  HNet(cover, lensless), amplify, quantize, save PNG

The ONLY difference between a saved cover and its paired stego is the
embedding residual.

PNG, not JPEG. PNG is lossless at 8 bits, so the payload survives
serialization (measured: ~0.5 dB cost). JPEG 4:2:0 destroys it entirely.

RESIDUAL AMPLIFICATION -- the in-domain positive control
--------------------------------------------------------
RES_AMPLIFY generates one dataset per factor, with

    S_amp = C + (S - C) * factor

Everything else is held fixed: same checkpoint, same covers, same
payloads, same pair count, same downstream grayscale conversion. Only
payload strength varies. That matters because a flat SRNet result at 1x
has three possible explanations -- the residual is genuinely
undetectable, the dataset is too small, or grayscale averaging removed
the signal -- and they cannot be separated from a single run. If SRNet
detects an amplified version but not 1x, the second and third are
excluded BY CONSTRUCTION, since they were identical across runs.

Amplifying post-hoc rather than retraining HNet with a larger res_scale
is deliberate. res_scale is a ceiling, not a target: the trained network
uses under 1% of the range it already has, so retraining at a larger
res_scale simply re-converges to a similar residual. Scaling the
finished residual is the only clean way to vary payload strength.

Amplified containers are NOT decodable by RNet, which was trained on the
1x residual. That is fine -- the control needs cover/stego pairs for the
detector, not working recovery.

VERIFICATION
------------
After writing, saved pairs are reloaded from disk and the residual
actually present in the files is reported (RMSE in 8-bit LSB units,
fraction of differing pixels). Near-zero means the dataset carries no
signal and no detector could succeed -- better learned here than after a
day of training. Residual RMSE should scale roughly linearly with the
amplification factor; if it does not, clipping is biting and the
effective factor is lower than requested.

OUTPUT LAYOUT (matches the SRNet trainer's cover_path/stego_path opts)

    OUT_ROOT/            train/cover/000000.png  train/stego/000000.png
    OUT_ROOT_amp2x/      val/cover/...           val/stego/...
    OUT_ROOT_amp4x/      test/cover/...          test/stego/...

Filenames correspond one-to-one across cover/ and stego/, so pairing is
positional and cannot silently desynchronize.

NOTE: images are written as 128x128 RGB. The SRNet model expects a
single channel, so the conversion happens in the loader (dataset.py,
CHANNEL_MODE).
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128


# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
DATA_ROOT   = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/STEN_DATA_COCO_SUBSET/"
CKPT_DIR    = "/home/p522p287/scratch/CODE/Li-GAN/training/imageNet_stego_v1/checkPoints/"
OUT_ROOT    = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/STEGANALYSIS/imagenet_diffhide"

SOURCE_COVER_DIR    = "train_cover"
SOURCE_LENSLESS_DIR = "train_secret_lensless"

# Steganalyzer split sizes (in PAIRS). Each pair yields 1 cover + 1 stego.
N_TRAIN     = 3000
N_VAL       = 1000
N_TEST      = 1000

# Residual amplification factors. 1.0 is the real operating point; the
# others are positive controls. Each gets its own output directory.
RES_AMPLIFY = [1.0, 2.0, 4.0, 8.0]

BATCH_SIZE  = 16
NUM_WORKERS = 0
IMAGE_SIZE  = 128
DEVICE      = "auto"
SEED        = 0

VERIFY_N    = 64        # pairs reloaded per split for verification (0 = off)

HNET_CFG = dict(
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0,
    drop=0.0, attn_drop=0.0, drop_path=0.02,
    use_film=True, pad=0, res_scale=0.38,
    secret_inject_gain=0.95, no_clamp_train=True,
)
# ══════════════════════════════════════════════════════════

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SECRET_SIZE = (IMAGE_SIZE, IMAGE_SIZE)


def get_device():
    if DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE)


def _make_transform(img_size):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def _resize(x, size=SECRET_SIZE):
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


class LenslessNPYDataset(Dataset):
    """Loads precomputed lensless payloads (.npy). GT RGB secrets are not
    needed here -- steganalysis only cares about cover vs container."""

    def __init__(self, lensless_root):
        self.root = Path(lensless_root)
        self.files = sorted(self.root.rglob("*.npy"))
        if not self.files:
            raise RuntimeError(f"No .npy files found in {self.root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        arr = np.load(self.files[idx], allow_pickle=False)
        t = torch.from_numpy(arr).float()
        if t.ndim == 3 and t.shape[-1] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1).contiguous()
        return t


def quantize_to_uint8(x01: torch.Tensor) -> np.ndarray:
    """
    x01: (3,H,W) float in [0,1] -> (H,W,3) uint8.

    The single quantization point. Cover and stego pass through it
    identically, so any difference in the saved files comes from the
    embedding and nothing else.
    """
    arr = (x01.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return arr.permute(1, 2, 0).cpu().numpy()


def save_png(x01: torch.Tensor, path: str):
    Image.fromarray(quantize_to_uint8(x01), mode="RGB").save(path, format="PNG", optimize=False)


def amplify_residual(containers_01, covers_01, factor):
    """
    S_amp = C + (S - C) * factor, clamped to [0,1].

    Also returns the fraction of pixels that hit the clamp. At large
    factors the amplified residual can push pixels out of range, which
    truncates the very signal being amplified and makes the effective
    factor smaller than requested -- worth knowing before interpreting a
    detection result at that factor.
    """
    if factor == 1.0:
        return containers_01, 0.0
    resid = containers_01 - covers_01
    amp = covers_01 + resid * factor
    clipped = ((amp < 0.0) | (amp > 1.0)).float().mean().item()
    return amp.clamp(0.0, 1.0), clipped


def make_dirs(out_root):
    paths = {}
    for split in ("train", "val", "test"):
        for cls in ("cover", "stego"):
            d = os.path.join(out_root, split, cls)
            os.makedirs(d, exist_ok=True)
            paths[(split, cls)] = d
    return paths


def verify_pairs(out_root, split, n):
    """
    Reload saved PNGs and report the residual actually present on disk.
    This is the check that the dataset carries a signal at all.
    """
    cov_dir = Path(out_root) / split / "cover"
    stg_dir = Path(out_root) / split / "stego"
    if not cov_dir.is_dir():
        print(f"    (no {split} split)")
        return None

    cov_files = sorted(cov_dir.glob("*.png"))[:n]
    if not cov_files:
        print(f"    (no images in {split})")
        return None

    rmse_lsb, frac_diff, maxdiff = [], [], []
    for cp in cov_files:
        sp = stg_dir / cp.name
        if not sp.exists():
            print(f"    [WARN] missing stego counterpart for {cp.name}")
            continue
        c = np.array(Image.open(cp).convert("RGB")).astype(np.int16)
        s = np.array(Image.open(sp).convert("RGB")).astype(np.int16)
        d = s - c
        rmse_lsb.append(np.sqrt((d.astype(np.float64) ** 2).mean()))
        frac_diff.append((d != 0).mean())
        maxdiff.append(np.abs(d).max())

    if not rmse_lsb:
        print("    [ERROR] no pairs verified")
        return None

    mean_rmse = float(np.mean(rmse_lsb))
    print(f"    residual RMSE {mean_rmse:7.4f} LSB | "
          f"pixels differing {100*np.mean(frac_diff):5.2f}% | "
          f"max |diff| {np.mean(maxdiff):5.2f} LSB")

    if mean_rmse < 0.05:
        print("    [ERROR] residual is essentially zero -- covers and stegos are")
        print("            near-identical. No detector can learn from this.")
    elif np.mean(frac_diff) < 0.05:
        print("    [WARN] fewer than 5% of pixels differ; the task may be very hard.")
    return mean_rmse


@torch.no_grad()
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()

    total_needed = N_TRAIN + N_VAL + N_TEST

    print("=" * 70)
    print("Steganalysis dataset generation")
    print("=" * 70)
    print(f"data:       {DATA_ROOT}")
    print(f"checkpoint: {CKPT_DIR}")
    print(f"output:     {OUT_ROOT}")
    print(f"device:     {device}")
    print(f"pairs:      {N_TRAIN} train / {N_VAL} val / {N_TEST} test = {total_needed}")
    print(f"amplify:    {', '.join(f'{f:g}x' for f in RES_AMPLIFY)}")
    print("=" * 70)

    # ---- model ----
    h_path = os.path.join(CKPT_DIR, "netH.pth")
    if not os.path.isfile(h_path):
        sys.exit(f"Checkpoint not found: {h_path}")

    Hnet = SwinHidingNet6Ch_Secret128(**HNET_CFG).to(device)
    state = torch.load(h_path, map_location="cpu")
    if any(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    # strict=True on purpose: a silent key mismatch would leave layers
    # randomly initialized and produce a dataset of meaningless containers.
    Hnet.load_state_dict(state, strict=True)
    Hnet.eval()
    print(f"\nloaded HNet (strict) from {h_path}")

    # ---- data ----
    cover_ds = datasets.ImageFolder(
        os.path.join(DATA_ROOT, SOURCE_COVER_DIR),
        transform=_make_transform(IMAGE_SIZE),
    )
    secret_ds = LenslessNPYDataset(os.path.join(DATA_ROOT, SOURCE_LENSLESS_DIR))

    n_avail = min(len(cover_ds), len(secret_ds))
    print(f"available: {len(cover_ds)} covers, {len(secret_ds)} lensless payloads "
          f"-> {n_avail} pairs")

    if n_avail < total_needed:
        print(f"\n[WARN] only {n_avail} pairs available but {total_needed} requested.")
        print("       Scaling splits down proportionally.")
        scale = n_avail / total_needed
        n_train = int(N_TRAIN * scale)
        n_val = int(N_VAL * scale)
        n_test = n_avail - n_train - n_val
    else:
        n_train, n_val, n_test = N_TRAIN, N_VAL, N_TEST

    use = n_train + n_val + n_test
    cover_ds = Subset(cover_ds, list(range(use)))
    secret_ds = Subset(secret_ds, list(range(use)))

    cover_loader = DataLoader(cover_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)
    secret_loader = DataLoader(secret_ds, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=NUM_WORKERS)

    # One self-contained dataset per amplification factor. Covers are
    # identical across factors, so each directory can be trained on
    # independently without cross-referencing the others.
    factor_roots = {
        f: (OUT_ROOT if f == 1.0 else f"{OUT_ROOT}_amp{f:g}x")
        for f in RES_AMPLIFY
    }
    factor_paths = {f: make_dirs(r) for f, r in factor_roots.items()}

    def split_of(i):
        if i < n_train:
            return "train"
        if i < n_train + n_val:
            return "val"
        return "test"

    print(f"\ngenerating {use} pairs x {len(RES_AMPLIFY)} factors")
    for f, r in factor_roots.items():
        print(f"  {f:g}x -> {r}")
    print()

    clip_totals = {f: [] for f in RES_AMPLIFY}
    idx = 0

    for cb, sb in zip(cover_loader, secret_loader):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        lensless = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        if lensless.shape[-2:] != SECRET_SIZE:
            lensless = _resize(lensless, size=SECRET_SIZE)

        # HNet operates in [-1,1]
        covers_m11 = covers.clamp(0, 1).mul(2).sub(1)
        secrets_m11 = lensless.clamp(0, 1).mul(2).sub(1)
        containers_m11 = Hnet(covers_m11, secrets_m11)

        # back to [0,1]; covers use the SAME in-pipeline tensor
        covers_01 = covers.clamp(0, 1)
        containers_01 = containers_m11.clamp(-1, 1).add(1).mul(0.5)

        batch_start = idx
        for f in RES_AMPLIFY:
            amp_01, clipped = amplify_residual(containers_01, covers_01, f)
            clip_totals[f].append(clipped)

            j = batch_start
            for k in range(covers.size(0)):
                if j >= use:
                    break
                split = split_of(j)
                name = f"{j:06d}.png"
                save_png(covers_01[k], os.path.join(factor_paths[f][(split, "cover")], name))
                save_png(amp_01[k],    os.path.join(factor_paths[f][(split, "stego")], name))
                j += 1

        idx = min(batch_start + covers.size(0), use)

        if idx % (BATCH_SIZE * 20) == 0:
            print(f"  {idx}/{use}")

    print(f"\nwrote {idx} pairs per factor")

    # ---- verification ----
    if VERIFY_N > 0:
        print("\n" + "=" * 70)
        print(f"VERIFICATION (reloading up to {VERIFY_N} saved pairs per split)")
        print("=" * 70)
        baseline = None
        for f in RES_AMPLIFY:
            clip = float(np.mean(clip_totals[f])) if clip_totals[f] else 0.0
            print(f"\n--- {f:g}x  ({factor_roots[f]}) ---")
            if clip > 0.01:
                print(f"  [WARN] {100*clip:.2f}% of pixels clipped; the effective")
                print("         amplification is below the requested factor.")
            rmse_train = None
            for split in ("train", "val", "test"):
                print(f"  [{split}]")
                r = verify_pairs(factor_roots[f], split, VERIFY_N)
                if split == "train":
                    rmse_train = r
            if rmse_train is not None:
                if baseline is None:
                    baseline = rmse_train
                else:
                    ratio = rmse_train / baseline if baseline > 0 else float("nan")
                    print(f"  train residual is {ratio:.2f}x the 1x baseline "
                          f"(requested {f:g}x)")

    print("\n" + "=" * 70)
    print("done. Train SRNet once per factor, changing only DATA_ROOT:")
    for f, r in factor_roots.items():
        print(f"  {f:g}x : DATA_ROOT = \"{r}\"")
    print()
    print("Suggested order: start with the LARGEST factor. If SRNet cannot")
    print("learn even that, the binding constraint is dataset size or the")
    print("grayscale conversion, not payload strength -- and the smaller")
    print("factors would be uninformative.")
    print("=" * 70)


if __name__ == "__main__":
    main()