#!/usr/bin/env python3
"""
generate_steganalysis_dataset.py
================================

Generates a cover/stego image-pair dataset for steganalysis training
(SRNet, ZhuNet, or the lightweight probe).

CRITICAL DESIGN POINT -- why covers are re-saved rather than copied
-------------------------------------------------------------------
The cover that goes INTO HNet is not the original file on disk: it is
bicubic-resized to 128x128 and converted to a float tensor. If we saved
the ORIGINAL file as the cover and the network output as the stego, the
two classes would differ by resampling and encoder history, not only by
embedding -- and a steganalyzer would learn THAT difference instead.
The resulting AUC would be meaningless (either falsely high, or high for
the wrong reason).

So both classes travel an identical path:

    original file
        -> bicubic resize to 128x128, ToTensor        (shared)
        -> [cover branch]  quantize to 8-bit, save PNG
        -> [stego branch]  HNet(cover, lensless), quantize, save PNG

The ONLY difference between a saved cover and its paired stego is the
embedding residual. That is the property a steganalysis dataset must
have.

PNG, not JPEG. PNG is lossless at 8 bits, so the payload survives
serialization (measured: ~0.5 dB cost). JPEG 4:2:0 destroys it entirely,
which would make the detection task trivially impossible.

VERIFICATION
------------
After writing, the script reloads saved pairs from disk and reports the
residual statistics actually present in the files (RMSE in 8-bit LSB
units, fraction of differing pixels). If those come back near zero, the
dataset carries no signal and no detector could ever succeed -- better
to learn that here than after a day of SRNet training.

OUTPUT LAYOUT (matches the SRNet trainer's cover_path/stego_path opts)

    OUT_ROOT/
      train/cover/000000.png   train/stego/000000.png
      val/cover/...            val/stego/...
      test/cover/...           test/stego/...

Filenames correspond one-to-one across cover/ and stego/, so pairing is
positional and cannot silently desynchronize.

NOTE: images are written as 128x128 RGB. The SRNet implementation you
have expects 1x256x256 grayscale, so a channel/resolution decision is
still needed at the loader stage -- deliberately left for later.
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128


# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
DATA_ROOT   = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
CKPT_DIR    = "/home/p522p287/scratch/CODE/Li-GAN/training/imageNet_stego_v1/checkPoints/"
OUT_ROOT    = "/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/STEGANALYSIS/imagenet_diffhide"

# Which split subdirectories to read from DATA_ROOT.
# Set SOURCE_SPLIT to the split that has enough images; the script then
# re-splits it into train/val/test for the steganalyzer.
SOURCE_COVER_DIR   = "test_cover"
SOURCE_LENSLESS_DIR = "test_secret_lensless"

# Steganalyzer split sizes (in PAIRS). Each pair yields 1 cover + 1 stego.
N_TRAIN     = 3000
N_VAL       = 1000
N_TEST      = 1000

BATCH_SIZE  = 16
NUM_WORKERS = 0
IMAGE_SIZE  = 128
DEVICE      = "auto"
SEED        = 0

# How many saved pairs to reload and verify (0 disables verification).
VERIFY_N    = 64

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

    This is the single quantization point. Both cover and stego pass
    through it identically, so any difference in the saved files comes
    from the embedding and nothing else.
    """
    arr = (x01.clamp(0, 1) * 255.0).round().to(torch.uint8)
    return arr.permute(1, 2, 0).cpu().numpy()


def save_png(x01: torch.Tensor, path: str):
    Image.fromarray(quantize_to_uint8(x01), mode="RGB").save(path, format="PNG", optimize=False)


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
    cov_files = sorted(cov_dir.glob("*.png"))[:n]

    rmse_lsb, frac_diff, maxdiff = [], [], []
    for cp in cov_files:
        sp = stg_dir / cp.name
        if not sp.exists():
            print(f"  [WARN] missing stego counterpart for {cp.name}")
            continue
        c = np.array(Image.open(cp).convert("RGB")).astype(np.int16)
        s = np.array(Image.open(sp).convert("RGB")).astype(np.int16)
        d = s - c
        rmse_lsb.append(np.sqrt((d.astype(np.float64) ** 2).mean()))
        frac_diff.append((d != 0).mean())
        maxdiff.append(np.abs(d).max())

    if not rmse_lsb:
        print("  [ERROR] no pairs verified")
        return

    print(f"  residual RMSE          : {np.mean(rmse_lsb):.4f} LSB")
    print(f"  pixels differing       : {100*np.mean(frac_diff):.2f}%")
    print(f"  max abs difference     : {np.mean(maxdiff):.2f} LSB")
    if np.mean(rmse_lsb) < 0.05:
        print("  [ERROR] residual is essentially zero -- the saved covers and")
        print("          stegos are near-identical. No detector can learn from")
        print("          this. Check that HNet loaded correctly.")
    elif np.mean(frac_diff) < 0.05:
        print("  [WARN] fewer than 5% of pixels differ; the task may be very hard.")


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
    print(f"available: {len(cover_ds)} covers, {len(secret_ds)} lensless payloads -> {n_avail} pairs")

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

    cover_loader = DataLoader(cover_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    secret_loader = DataLoader(secret_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    paths = make_dirs(OUT_ROOT)

    # index -> split assignment (contiguous, deterministic)
    def split_of(i):
        if i < n_train:
            return "train"
        if i < n_train + n_val:
            return "val"
        return "test"

    print(f"\ngenerating {use} pairs ({n_train}/{n_val}/{n_test})...")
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

        # back to [0,1] for saving; covers use the SAME in-pipeline tensor
        covers_01 = covers.clamp(0, 1)
        containers_01 = containers_m11.clamp(-1, 1).add(1).mul(0.5)

        for k in range(covers.size(0)):
            if idx >= use:
                break
            split = split_of(idx)
            name = f"{idx:06d}.png"
            save_png(covers_01[k], os.path.join(paths[(split, "cover")], name))
            save_png(containers_01[k], os.path.join(paths[(split, "stego")], name))
            idx += 1

        if idx % (BATCH_SIZE * 20) == 0:
            print(f"  {idx}/{use}")

    print(f"\nwrote {idx} pairs")

    # ---- verification ----
    if VERIFY_N > 0:
        print("\n" + "=" * 70)
        print(f"VERIFICATION (reloading {VERIFY_N} saved pairs from disk)")
        print("=" * 70)
        for split in ("train", "val", "test"):
            print(f"\n[{split}]")
            verify_pairs(OUT_ROOT, split, VERIFY_N)

    print("\n" + "=" * 70)
    print("done. SRNet trainer paths:")
    print(f"  cover_path       = {os.path.join(OUT_ROOT,'train','cover')}")
    print(f"  stego_path       = {os.path.join(OUT_ROOT,'train','stego')}")
    print(f"  valid_cover_path = {os.path.join(OUT_ROOT,'val','cover')}")
    print(f"  valid_stego_path = {os.path.join(OUT_ROOT,'val','stego')}")
    print("=" * 70)


if __name__ == "__main__":
    main()