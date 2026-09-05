#!/usr/bin/env python3
"""
make_celeba_lensless.py
=======================

Convert CelebA subset images to lensless .npy tensors.

Input:
    /scratch/p522p287/DATA/CELEB_A_SUBSET/test_celeb_a/
        000001.jpg
        000002.jpg
        ...

Output:
    /scratch/p522p287/DATA/CELEB_A_SUBSET/test_celeb_a_lensless/
        000001.npy
        000002.npy
        ...

Usage:
    python make_celeba_lensless.py
    python make_celeba_lensless.py --batch_size 16 --overwrite
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

try:
    import lensless.lenslessThree as lenslessConverter
except ImportError:
    import lensless.lenslessThree as lenslessConverter

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src_dir",
        type=str,
        default="/scratch/p522p287/DATA/CELEB_A_SUBSET/test_celeb_a",
        help="Source directory with CelebA images",
    )
    p.add_argument(
        "--dst_dir",
        type=str,
        default="/scratch/p522p287/DATA/CELEB_A_SUBSET/test_celeb_a_lensless_set_3",
        help="Output directory for lensless .npy files",
    )
    p.add_argument(
        "--image_size",
        type=int,
        default=128,
        help="Resize images before lensless conversion",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for lensless conversion",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="cuda, cpu, or auto",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy files",
    )
    return p.parse_args()


def get_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class CelebADataset(Dataset):
    def __init__(self, src_dir, image_size=128):
        self.src_dir = Path(src_dir)
        self.files = sorted(
            p for p in self.src_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        self.transform = tvT.Compose([
            tvT.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            tvT.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img)
        return tensor, str(path)


def save_lensless_npy(tensor_chw, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor_chw.detach().cpu().numpy()
    np.save(save_path, arr)


def main():
    args = parse_args()
    device = get_device(args.device)

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)

    print("=" * 70)
    print("CelebA -> Lensless Conversion")
    print("=" * 70)
    print(f"Source:      {src_dir}")
    print(f"Destination: {dst_dir}")
    print(f"Image size:  {args.image_size}x{args.image_size}")
    print(f"Device:      {device}")
    print("=" * 70)

    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)

    dataset = CelebADataset(src_dir, image_size=args.image_size)
    print(f"Found {len(dataset)} images")

    if len(dataset) == 0:
        print("No images found. Exiting.")
        return

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    done = 0
    skipped = 0

    for batch_idx, (images, paths) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        with torch.no_grad():
            lensless = lenslessConverter.convert_into_lensless(images)

        for k, src_path_str in enumerate(paths):
            src_path = Path(src_path_str)
            rel_path = src_path.relative_to(src_dir)
            out_path = dst_dir / rel_path.with_suffix(".npy")

            if out_path.exists() and not args.overwrite:
                skipped += 1
                done += 1
                continue

            save_lensless_npy(lensless[k], out_path)
            done += 1

        if (batch_idx + 1) % 20 == 0:
            print(f"  processed {done}/{len(dataset)}")

    print(f"\nDone! {done}/{len(dataset)} images converted ({skipped} skipped)")
    print(f"Lensless .npy files saved to: {dst_dir}")


if __name__ == "__main__":
    main()