#!/usr/bin/env python3
"""
trpsteg_replicate.py
====================

Replicates Table 1 of Wang et al., "Deep Image Steganography Using
Transformer and Recursive Permutation" (Entropy 2022) with the
reimplementation in trpsteg.py. Runs with no arguments.

    python3 trpsteg_replicate.py

TARGETS (paper Table 1, ImageNet test set, 144x144)
                    cover PSNR / SSIM     secret PSNR / SSIM
    TRPSteg_H1      45.19 / 0.9918        44.57 / 0.9936
    TRPSteg_Enc     40.28 / 0.9795        38.52 / 0.9718

DATA LAYOUT
    ROOT/train_cover/...     ROOT/train_secret/...
    ROOT/validation_cover/   ROOT/validation_secret/
    ROOT/test_cover/         ROOT/test_secret/
Images are found recursively, so class_0/ subfolders are fine. This is the
layout of your IMAGENET_STEGO_SUBSET and DIV2K_STEN folders, using the RGB
*_secret folders (not *_secret_lensless) to match the paper.

OUTPUT (one folder per arm under OUT_DIR)
    log.csv          per-epoch train loss, val PSNR/SSIM
    curves.png       PSNR and SSIM curves
    netH.pth, netR.pth
    report.txt       test metrics next to the Table 1 targets, both on the
                     float container and after saving it as 8-bit PNG
    test_png/        8-bit cover and container PNGs, for SRNet
    DONE             marker; resubmitting skips finished arms
"""

import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trpsteg import (TRPStegHide, TRPStegReveal, encrypt, decrypt, psnr, ssim)

# ══════════════════════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════════════════════
# DIV2K, at 128x128 to match your own arms, so TRPSteg sits in the same
# comparison. For the paper's own setting use IMAGENET_STEGO_SUBSET and 144.
ROOT     = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"
DATASET  = "DIV2K"
OUT_DIR  = "results/trpsteg_div2k_v2"   # revision 2 of trpsteg.py; v1 results stay in results/trpsteg_div2k

# Paper settings (paper used 144; 128 here to match your arms)
IMG_SIZE = 128
EPOCHS   = 200
LR       = 1e-4
BETA     = 1.0

# Not stated in the paper
BATCH    = 8
WORKERS  = 4
SEED     = 0
USE_AMP  = True          # mixed precision; set False for strict fp32

# Network (see the assumptions list in trpsteg.py)
NET = dict(dim=96, heads=6, window=8, mlp_ratio=2.0)
HIDE_DEPTHS   = (6, 6, 6, 6)   # paper Figure 2: 4 RSTBs x 6 STLs
REVEAL_DEPTHS = (6, 6, 6)      # extraction: 3 RSTBs

# Arms, run in order. "encrypt" hides the recursively permuted secret.
RUN_SEQUENCE = [
    ("H1",  dict(encrypt=False)),
    ("Enc", dict(encrypt=True)),
]
TARGETS = {
    "H1":  dict(cover_psnr=45.19, cover_ssim=0.9918, secret_psnr=44.57, secret_ssim=0.9936),
    "Enc": dict(cover_psnr=40.28, cover_ssim=0.9795, secret_psnr=38.52, secret_ssim=0.9718),
}
SKIP_DONE     = True
MAX_TRAIN     = 0        # 0 = all; cap the train set for a quick trial
MAX_EVAL      = 0        # 0 = all
EXPORT_PNG    = 500      # how many test pairs to save as PNG for SRNet

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ══════════════════════════════════════════════════════════════
#  Data
# ══════════════════════════════════════════════════════════════
def list_images(d):
    d = Path(d)
    if not d.is_dir():
        raise SystemExit(f"missing folder: {d}")
    files = sorted(p for p in d.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"no images under {d}")
    return files


class Pairs(Dataset):
    """
    Cover i is paired with secret perm[i]. For training, perm is redrawn
    every epoch (set_epoch), so each cover meets many secrets. For
    validation and test, the pairing is fixed so numbers are comparable.
    """

    def __init__(self, covers, secrets, size, limit=0):
        n = min(len(covers), len(secrets))
        if limit:
            n = min(n, limit)
        self.c, self.s, self.size = covers[:n], secrets[:n], size
        self.perm = list(range(n))

    def set_epoch(self, epoch):
        rng = random.Random(SEED + epoch)
        self.perm = list(range(len(self.c)))
        rng.shuffle(self.perm)

    def _load(self, p):
        im = Image.open(p).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        return self._load(self.c[i]), self._load(self.s[self.perm[i]])


def loaders():
    def split(name, limit, shuffle):
        ds = Pairs(list_images(Path(ROOT) / f"{name}_cover"),
                   list_images(Path(ROOT) / f"{name}_secret"), IMG_SIZE, limit)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=WORKERS,
                        pin_memory=True, drop_last=shuffle,
                        persistent_workers=WORKERS > 0)
        return ds, dl
    return (split("train", MAX_TRAIN, True), split("validation", MAX_EVAL, False),
            split("test", MAX_EVAL, False))


# ══════════════════════════════════════════════════════════════
#  Train / evaluate
# ══════════════════════════════════════════════════════════════
def to8(x):
    """What a PNG write does to a [0,1] image."""
    return torch.round(x.clamp(0, 1) * 255) / 255


@torch.no_grad()
def evaluate(H, R, dl, device, enc, export_dir=None, export_n=0):
    H.eval(); R.eval()
    acc = {k: [] for k in ("cp", "cs", "sp", "ss", "sp8", "ss8")}
    saved = 0
    for cover, secret in dl:
        cover, secret = cover.to(device), secret.to(device)
        payload = encrypt(secret) if enc else secret
        cont = H(cover, payload)
        rec = R(cont)
        rec8 = R(to8(cont))
        if enc:
            rec, rec8 = decrypt(rec), decrypt(rec8)
        acc["cp"].append(psnr(cont, cover)); acc["cs"].append(ssim(cont, cover))
        acc["sp"].append(psnr(rec, secret)); acc["ss"].append(ssim(rec, secret))
        acc["sp8"].append(psnr(rec8, secret)); acc["ss8"].append(ssim(rec8, secret))
        if export_dir and saved < export_n:
            for c, k in zip(cover, cont):
                if saved >= export_n:
                    break
                for tag, im in (("cover", c), ("container", k)):
                    a = (to8(im) * 255).byte().permute(1, 2, 0).cpu().numpy()
                    Image.fromarray(a).save(Path(export_dir) / tag / f"{saved:05d}.png")
                saved += 1
    return {k: torch.cat(v).mean().item() for k, v in acc.items()}


def plot(rows, path, arm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    t = TARGETS.get(arm, {})
    for a, (kc, ks, tc, ts, lab) in zip(ax, (
            ("cp", "sp", "cover_psnr", "secret_psnr", "PSNR (dB)"),
            ("cs", "ss", "cover_ssim", "secret_ssim", "SSIM"))):
        a.plot(ep, [r[kc] for r in rows], "-", color="#2a78d6", label="container vs cover")
        a.plot(ep, [r[ks] for r in rows], "-", color="#eb6834", label="recovered vs secret")
        if tc in t:
            a.axhline(t[tc], color="#2a78d6", ls=":", lw=1, label="paper, container")
            a.axhline(t[ts], color="#eb6834", ls=":", lw=1, label="paper, secret")
        a.set_xlabel("epoch"); a.set_ylabel(lab); a.grid(alpha=.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"TRPSteg reimplementation: {arm} (validation)", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def run_arm(arm, cfg, device, data):
    out = Path(OUT_DIR) / arm
    if SKIP_DONE and (out / "DONE").exists():
        print(f"[{arm}] DONE marker found, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    (train_ds, train_dl), (_, val_dl), (_, test_dl) = data
    enc = cfg["encrypt"]

    torch.manual_seed(SEED)
    H = TRPStegHide(depths=HIDE_DEPTHS, **NET).to(device)
    R = TRPStegReveal(depths=REVEAL_DEPTHS, **NET).to(device)
    opt = torch.optim.Adam(list(H.parameters()) + list(R.parameters()), lr=LR)
    amp = USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    nH = sum(p.numel() for p in H.parameters())
    nR = sum(p.numel() for p in R.parameters())
    print(f"\n[{arm}] encrypt={enc}  params H {nH:,}  R {nR:,}  "
          f"train {len(train_ds)}  epochs {EPOCHS}  device {device}  amp {amp}")

    rows = []
    log_path = out / "log.csv"
    for epoch in range(EPOCHS):
        H.train(); R.train()
        train_ds.set_epoch(epoch)
        t0, tot, n = time.time(), 0.0, 0
        for cover, secret in train_dl:
            cover, secret = cover.to(device, non_blocking=True), secret.to(device, non_blocking=True)
            payload = encrypt(secret) if enc else secret
            with torch.autocast(device.type, enabled=amp):
                cont = H(cover, payload)
                rec = R(cont)
                loss = F.mse_loss(cont.float(), cover) + BETA * F.mse_loss(rec.float(), payload)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item() * cover.size(0); n += cover.size(0)

        m = evaluate(H, R, val_dl, device, enc)
        row = dict(epoch=epoch, loss=tot / max(n, 1), secs=time.time() - t0, **m)
        rows.append(row)
        print(f"[{arm}] ep {epoch:03d}  loss {row['loss']:.6f}  "
              f"cover {m['cp']:.2f} dB/{m['cs']:.4f}  secret {m['sp']:.2f} dB/{m['ss']:.4f}  "
              f"secret after PNG {m['sp8']:.2f} dB  ({row['secs']:.0f}s)", flush=True)
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader(); w.writerows(rows)
        torch.save(H.state_dict(), out / "netH.pth")
        torch.save(R.state_dict(), out / "netR.pth")
        if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
            plot(rows, out / "curves.png", arm)

    # ── test ──
    for tag in ("cover", "container"):
        (out / "test_png" / tag).mkdir(parents=True, exist_ok=True)
    m = evaluate(H, R, test_dl, device, enc, out / "test_png", EXPORT_PNG)
    t = TARGETS.get(arm, {})
    lines = [
        f"TRPSteg reimplementation, arm {arm} (encrypt={enc}), test set",
        f"data {ROOT}  size {IMG_SIZE}  epochs {EPOCHS}  batch {BATCH}",
        ("" if DATASET.lower().startswith("imagenet") else
         f"NOTE: paper targets are ImageNet 144x144; this run is {DATASET} "
         f"{IMG_SIZE}x{IMG_SIZE}, so 'diff' is a reference, not a replication check."),
        f"net {NET}  hide {HIDE_DEPTHS}  reveal {REVEAL_DEPTHS}",
        "",
        f"{'':>26} {'ours':>9} {'paper':>9} {'diff':>8}",
    ]
    for lab, k, tk in (("cover PSNR (dB)", "cp", "cover_psnr"),
                       ("cover SSIM", "cs", "cover_ssim"),
                       ("secret PSNR (dB)", "sp", "secret_psnr"),
                       ("secret SSIM", "ss", "secret_ssim")):
        p = t.get(tk, float("nan"))
        lines.append(f"{lab:>26} {m[k]:>9.4f} {p:>9.4f} {m[k]-p:>+8.4f}")
    lines += ["",
              "After saving the container as 8-bit PNG (not reported in the paper):",
              f"{'secret PSNR (dB)':>26} {m['sp8']:>9.4f}",
              f"{'secret SSIM':>26} {m['ss8']:>9.4f}",
              "",
              f"Exported {EXPORT_PNG} cover/container PNG pairs to {out/'test_png'} for SRNet."]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    (out / "DONE").write_text(arm + "\n")


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = loaders()
    print(f"data: train {len(data[0][0])}  val {len(data[1][0])}  test {len(data[2][0])}")
    for arm, cfg in RUN_SEQUENCE:
        run_arm(arm, cfg, device, data)


if __name__ == "__main__":
    main()
