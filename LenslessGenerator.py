#!/usr/bin/env python3
"""
make_sten_data_lensless.py
==========================

Create STEN_DATA_LENSLESS from STEN_DATA.

Original:
    /scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/
        train_cover/class_0/
        validation_cover/class_0/
        test_cover/class_0/
        train_secret/class_0/
        validation_secret/class_0/
        test_secret/class_0/

Output:
    /scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/
        train_cover/class_0/              copied as-is
        validation_cover/class_0/         copied as-is
        test_cover/class_0/               copied as-is

        train_secret/class_0/             copied as GT
        validation_secret/class_0/        copied as GT
        test_secret/class_0/              copied as GT

        train_secret_lensless/class_0/    .npy lensless tensors
        validation_secret_lensless/class_0/
        test_secret_lensless/class_0/

Usage:
    python make_sten_data_lensless.py

Optional:
    python make_sten_data_lensless.py --batch_size 16 --overwrite
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

# IMPORTANT:
# Use the same converter that worked for you.
# Adjust the import name if your actual filename is lowercase.
try:
    import lensless.LenslessConverterThree as lenslessConverter
except ImportError:
    import lensless.lenslessConverterThree as lenslessConverter


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--src_root",
        type=str,
        default="/scratch/p522p287/DATA/STEN_DATA",
        help="Original STEN_DATA root",
    )
    p.add_argument(
        "--dst_root",
        type=str,
        default="/scratch/p522p287/DATA/STEN_DATA_LENSLESS",
        help="New STEN_DATA_LENSLESS root",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="DIV2K_STEN",
        help="Dataset folder name",
    )
    p.add_argument(
        "--secret_size",
        type=int,
        default=128,
        help="Resize secret images before lensless conversion",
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
    p.add_argument(
        "--skip_copy",
        action="store_true",
        help="Skip copying original folders and only generate lensless .npy",
    )

    return p.parse_args()


def get_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def copy_tree(src_dir, dst_dir):
    """
    Copy a directory tree while allowing destination to already exist.
    Existing files are overwritten by shutil.copy2 behavior through copytree dirs_exist_ok.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)

    if not src_dir.exists():
        print(f"[WARN] Missing source folder, skipping copy: {src_dir}")
        return

    print(f"[COPY] {src_dir}  ->  {dst_dir}")
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)


def list_images_recursive(root):
    root = Path(root)
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return sorted(files)


class SecretImageDataset(Dataset):
    def __init__(self, secret_root, secret_size=128):
        self.secret_root = Path(secret_root)
        self.files = list_images_recursive(self.secret_root)

        self.transform = tvT.Compose([
            tvT.Resize(
                (secret_size, secret_size),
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
    """
    Save raw lensless tensor as .npy.

    No clamp.
    No uint8 conversion.
    No PNG.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    arr = tensor_chw.detach().cpu().numpy()
    np.save(save_path, arr)


def make_lensless_for_split(
    src_secret_dir,
    dst_lensless_dir,
    secret_size,
    batch_size,
    num_workers,
    device,
    overwrite=False,
):
    src_secret_dir = Path(src_secret_dir)
    dst_lensless_dir = Path(dst_lensless_dir)

    if not src_secret_dir.exists():
        print(f"[WARN] Missing secret folder, skipping lensless generation: {src_secret_dir}")
        return

    dataset = SecretImageDataset(src_secret_dir, secret_size=secret_size)

    if len(dataset) == 0:
        print(f"[WARN] No images found in: {src_secret_dir}")
        return

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"\n[LENSLESS] {src_secret_dir}")
    print(f"           -> {dst_lensless_dir}")
    print(f"           images: {len(dataset)}")

    done = 0

    for batch_idx, (images, paths) in enumerate(loader):
        images = images.to(device, non_blocking=True)

        with torch.no_grad():
            lensless = lenslessConverter.convert_into_lensless(images)

        for k, src_path_str in enumerate(paths):
            src_path = Path(src_path_str)

            # Preserve class folder structure.
            # Example:
            #   src_secret_dir/class_0/img001.png
            # becomes:
            #   dst_lensless_dir/class_0/img001.npy
            rel_path = src_path.relative_to(src_secret_dir)
            rel_npy = rel_path.with_suffix(".npy")
            out_path = dst_lensless_dir / rel_npy

            if out_path.exists() and not overwrite:
                done += 1
                continue

            save_lensless_npy(lensless[k], out_path)
            done += 1

        if (batch_idx + 1) % 20 == 0:
            print(f"  processed {done}/{len(dataset)}")

    print(f"  done {done}/{len(dataset)}")


def main():
    args = parse_args()
    device = get_device(args.device)

    src_dataset_root = Path(args.src_root) / args.dataset
    dst_dataset_root = Path(args.dst_root) / args.dataset

    print("=" * 70)
    print("Creating STEN_DATA_LENSLESS")
    print("=" * 70)
    print(f"Source:      {src_dataset_root}")
    print(f"Destination: {dst_dataset_root}")
    print(f"Device:      {device}")
    print("=" * 70)

    if not src_dataset_root.exists():
        raise FileNotFoundError(f"Source dataset folder does not exist: {src_dataset_root}")

    dst_dataset_root.mkdir(parents=True, exist_ok=True)

    # Existing folders to copy as-is.
    original_folders = [
        "train_cover",
        "validation_cover",
        "test_cover",
        "train_secret",
        "validation_secret",
        "test_secret",
    ]

    if not args.skip_copy:
        print("\n── Step 1: Copying original cover and secret folders as-is ──")
        for folder in original_folders:
            copy_tree(
                src_dataset_root / folder,
                dst_dataset_root / folder,
            )
    else:
        print("\n── Step 1: Skipping original copy because --skip_copy was used ──")

    # Generate lensless versions only for secrets.
    secret_splits = [
        ("train_secret", "train_secret_lensless"),
        ("validation_secret", "validation_secret_lensless"),
        ("test_secret", "test_secret_lensless"),
    ]

    print("\n── Step 2: Generating lensless .npy files for secret folders ──")
    for src_name, dst_name in secret_splits:
        make_lensless_for_split(
            src_secret_dir=src_dataset_root / src_name,
            dst_lensless_dir=dst_dataset_root / dst_name,
            secret_size=args.secret_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            overwrite=args.overwrite,
        )

    print("\n" + "=" * 70)
    print("Done.")
    print(f"New dataset saved at: {dst_dataset_root}")
    print("=" * 70)


if __name__ == "__main__":
    main()