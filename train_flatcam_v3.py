#!/usr/bin/env python3
"""Train V3 Global from scratch on real FlatCam measurements.
Requires run_stego_v3.py and pilot_flatcam_hnet_rnet.py beside this script.
No pretrained weights; no simulated lensless conversion or GAN.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import socket
from pathlib import Path

# Avoid oversubscribing BLAS during calibrated preprocessing.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS')


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', type=Path, default=DATA/'RICE_FLATCAM/fc_captures')
    p.add_argument('--covers', type=Path, default=DATA/'IMAGENET_STEGO_SUBSET')
    p.add_argument('--calib', type=Path, default=HERE/'flatcam_calibdata.mat')
    p.add_argument('--cache', type=Path, default=DATA/'RICE_FLATCAM/rgb128_area_cache')
    p.add_argument('--output', type=Path, default=HERE/'training/rice_flatcam_lensless__v3_global_original_loss')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--bs', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--beta', type=float, default=.7)
    p.add_argument('--storage-bits', type=int, choices=[0,8], default=8, help='0 = original V3 Global float training; 8 = quantization-aware arm')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-train', type=int, default=0, help='0 = all training captures')
    p.add_argument('--visuals', type=int, default=9, help='Save representative images across subjects')
    p.add_argument('--lambda-reg', type=float, default=.0003)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--test-full-reference', action='store_true', help='Also compare against full calibrated reconstruction for all test captures')
    p.add_argument('--resume', action='store_true', help='Resume this FlatCam run only, not an external checkpoint')
    return p.parse_args()


def pngs(p):
    return sorted(x for x in p.rglob('*') if x.is_file() and x.suffix.lower()=='.png')


def split_subjects(a):
    groups = {p.name: pngs(p) for p in sorted(a.captures.iterdir()) if p.is_dir()}
    groups = {k:v for k,v in groups.items() if v}
    if len(groups)!=87:
        raise ValueError(f'Expected 87 subject folders, found {len(groups)}; inspect dataset before splitting.')
    ids = sorted(groups); random.Random(a.seed).shuffle(ids)
    subjects = {'train':ids[:69], 'val':ids[69:78], 'test':ids[78:]}
    files = {s:[p for k in ks for p in groups[k]] for s,ks in subjects.items()}
    if a.max_train and len(files['train'])>a.max_train:
        files['train']=random.Random(a.seed+1).sample(files['train'],a.max_train)
    return subjects, files


def prepare(a, files, c, A, B):
    from pilot_flatcam_hnet_rnet import load_bayer, rgb, norm
    # Separate cache by calibration content, so old calibration is not reused.
    tag = hashlib.sha256(a.calib.read_bytes()).hexdigest()[:16]
    root = a.cache/tag
    result = {}
    for split, paths in files.items():
        result[split]=[]
        for i, src in enumerate(paths):
            dst = (root/src.relative_to(a.captures)).with_suffix('.npy')
            if not dst.exists():
                dst.parent.mkdir(parents=True,exist_ok=True)
                b=load_bayer(src,c)
                # Same RGB and area operator as the successful optical pilot.
                m=norm(rgb(np.stack([A@b[:,:,j]@B.T for j in range(4)],-1)))
                if m.shape!=(128,128,3) or not np.isfinite(m).all():
                    raise ValueError(f'Invalid measurement: {src}')
                tmp=dst.with_suffix('.tmp.npy'); np.save(tmp,m); os.replace(tmp,dst)
            result[split].append(dst)
            if (i+1)%100==0 or i+1==len(paths):
                print(f'Prepared {split}: {i+1}/{len(paths)}',flush=True)
    return result