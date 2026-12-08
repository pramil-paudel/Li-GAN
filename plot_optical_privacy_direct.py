#!/usr/bin/env python3
"""Create publication-ready optical privacy figures with clean styling.

Usage:
    python3 plot_optical_privacy_clean.py

Optional overrides:
    python3 plot_optical_privacy_clean.py --simulated simulated.csv --physical physical.csv --output figures
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Default paths relative to the script (place it in Li-GAN/).
PROJECT_ROOT = Path(__file__).resolve().parent
SIMULATED_CSV = PROJECT_ROOT / 'results/psf_privacy_imagenet/metrics.csv'
PHYSICAL_CSV = PROJECT_ROOT / 'results/flatcam_psf_privacy/metrics.csv'
OUTPUT_DIR = PROJECT_ROOT / 'results/optical_privacy_figures'

METRICS = ['psnr', 'ssim', 'lpips']
YLABELS = {'psnr': 'PSNR (dB)', 'ssim': 'SSIM', 'lpips': 'LPIPS'}
DATASETS = ['Simulated ImageNet', 'Physical FlatCam']
COLORS = {
    'Simulated ImageNet': '#4C78A8',  # muted blue
    'Physical FlatCam': '#F58518',    # clean orange
}
MARKERS = {
    'Simulated ImageNet': 'o',
    'Physical FlatCam': 's',
}
NOISE_LEVELS = [1, 5, 10, 25, 50]
SHIFT_LEVELS = [1, 2, 4, 8, 16]


def setup_style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 8.5,
        'axes.labelsize': 8.5,
        'axes.titlesize': 9,
        'legend.fontsize': 8,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.7,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
    })


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'dataset', 'reference', 'condition', 'sample', 'psnr', 'ssim', 'lpips'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    if set(df['dataset'].unique()) != set(DATASETS):
        raise ValueError(f'Expected datasets {DATASETS}, found {sorted(df.dataset.unique())}')
    return df.copy()


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(['dataset', 'reference', 'condition'])[METRICS]
          .agg(['mean', 'std'])
          .reset_index()
    )
    out.columns = ['dataset', 'reference', 'condition'] + [f'{m}_{s}' for m in METRICS for s in ['mean', 'std']]
    return out


def lookup(summary: pd.DataFrame, dataset: str, reference: str, condition: str, metric: str) -> tuple[float, float]:
    row = summary[(summary.dataset == dataset) & (summary.reference == reference) & (summary.condition == condition)]
    if row.empty:
        return np.nan, np.nan
    return float(row.iloc[0][f'{metric}_mean']), float(row.iloc[0][f'{metric}_std'])


def style_axis(ax, metric: str) -> None:
    ax.set_ylabel(YLABELS[metric])
    ax.grid(axis='y', color='#D9D9D9', linewidth=0.6)
    ax.set_axisbelow(True)
    if metric == 'ssim':
        ax.set_ylim(0, 1.02)
    elif metric == 'lpips':
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(bottom=0)


def add_shared_legend(fig, labels=None, colors=None):
    labels = labels or DATASETS
    colors = colors or [COLORS[DATASETS[0]], COLORS[DATASETS[1]]]
    handles = [
        Patch(facecolor=color, edgecolor='none', label=label)
        for label, color in zip(labels, colors)
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.995),
               ncol=len(labels), frameon=False, handlelength=1.6, columnspacing=1.6)


def add_line_legend(fig):
    handles = [
        Line2D([0], [0], color=COLORS[label], marker=MARKERS[label], linewidth=1.5,
               markersize=4, label=label)
        for label in DATASETS
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, handlelength=1.9, columnspacing=1.6)


def plot_fig1(summary: pd.DataFrame, outdir: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.2))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.12, top=0.84, wspace=0.38, hspace=0.48)

    row_specs = [
        ('noise', NOISE_LEVELS, 'Nominal perturbation (%)', 'Numerical perturbation'),
        ('shift', SHIFT_LEVELS, 'Shift magnitude (indices)', 'Spatial perturbation'),
    ]

    for r, (kind, levels, xlabel, row_title) in enumerate(row_specs):
        for c, metric in enumerate(METRICS):
            ax = axes[r, c]
            positions = np.arange(len(levels) + 1)
            tick_labels = ['0'] + [str(x) for x in levels]
            conditions = ['correct'] + [f'{kind} {x}' for x in levels]

            for ds in DATASETS:
                vals = [lookup(summary, ds, 'clean', cond, metric) for cond in conditions]
                means = [v[0] if np.isfinite(v[0]) else np.nan for v in vals]
                stds = [v[1] for v in vals]
                ax.plot(positions, means, color=COLORS[ds], marker=MARKERS[ds],
                        linewidth=1.5, markersize=4)

            ax.set_xticks(positions)
            ax.set_xticklabels(tick_labels)
            ax.set_xlabel(xlabel)
            style_axis(ax, metric)
            title = f'({chr(97 + r*3 + c)}) {row_title}: {YLABELS[metric].replace(" (dB)", "")}'
            ax.set_title(title, loc='left', pad=3)
            if metric == 'psnr':
                ax.text(0.02, 0.98, '0: infinite PSNR', transform=ax.transAxes,
                        va='top', fontsize=6.5, color='#555555')

    add_line_legend(fig)
    for ext in ['png', 'pdf']:
        fig.savefig(outdir / f'fig1_calibration_sensitivity.{ext}', dpi=dpi if ext == 'png' else None)
    plt.close(fig)


def grouped_bar(ax, summary: pd.DataFrame, condition_pairs, tick_labels, references, metric: str) -> None:
    x = np.arange(len(condition_pairs))
    width = 0.34
    both_mask = [all(pair[i] is not None for i in range(2)) for pair in condition_pairs]

    for i, ds in enumerate(DATASETS):
        color = COLORS[ds]
        for k, pair in enumerate(condition_pairs):
            cond = pair[i]
            if cond is None:
                continue
            ref = references[i]
            mean, std = lookup(summary, ds, ref, cond, metric)
            xpos = x[k] + (-width/2 if both_mask[k] and i == 0 else width/2 if both_mask[k] and i == 1 else 0)
            ax.bar(xpos, mean, width=width if both_mask[k] else 0.42, color=color,
                   edgecolor='none', linewidth=0, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=28, ha='right')
    style_axis(ax, metric)


def plot_fig2(summary: pd.DataFrame, outdir: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.28, top=0.80, wspace=0.38)

    condition_pairs = [
        ('mls', None),
        ('binary', 'binary'),
        ('gaussian', None),
        (None, 'shuffle'),
    ]
    labels = ['MLS', 'Binary', 'Gaussian', 'Shuffle']

    for idx, metric in enumerate(METRICS):
        grouped_bar(axes[idx], summary, condition_pairs, labels, ['clean', 'clean'], metric)
        axes[idx].set_title(f'({chr(97 + idx)}) {YLABELS[metric].replace(" (dB)", "")}', loc='left', pad=3)

    add_shared_legend(fig)
    for ext in ['png', 'pdf']:
        fig.savefig(outdir / f'fig2_structural_mismatch.{ext}', dpi=dpi if ext == 'png' else None)
    plt.close(fig)


def plot_fig3(summary: pd.DataFrame, outdir: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.95))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.32, top=0.80, wspace=0.40)

    condition_pairs = [
        ('correct', 'correct'),
        ('noise 25', 'noise 25'),
        ('noise 50', 'noise 50'),
        ('shift 8', 'shift 8'),
        ('mls', None),
        ('binary', 'binary'),
        ('gaussian', None),
        (None, 'shuffle'),
    ]
    labels = ['Matched', '25% noise', '50% noise', 'Shift 8', 'MLS', 'Binary', 'Gaussian', 'Shuffle']

    for idx, metric in enumerate(METRICS):
        grouped_bar(axes[idx], summary, condition_pairs, labels, ['rgb', 'full'], metric)
        axes[idx].set_title(f'({chr(97 + idx)}) {YLABELS[metric].replace(" (dB)", "")}', loc='left', pad=3)

    add_shared_legend(fig, ['ImageNet / RGB reference', 'FlatCam / full reference'], [COLORS[DATASETS[0]], COLORS[DATASETS[1]]])
    for ext in ['png', 'pdf']:
        fig.savefig(outdir / f'fig3_reference_fidelity.{ext}', dpi=dpi if ext == 'png' else None)
    plt.close(fig)


NOISE = NOISE_LEVELS
SHIFTS = SHIFT_LEVELS

def load(path, dataset, method, other_ref, expected_n):
    d = pd.read_csv(path)
    d = d.loc[d.method.eq(method)].copy()
    if d.empty:
        raise ValueError(f'{path}: no rows for {method}')
    keys = ['sample', 'reference', 'family', 'candidate']
    if d.duplicated(keys).any() or d[keys + METRICS].isna().any().any():
        raise ValueError(f'{path}: duplicate records or missing values')
    if set(d.reference) != {'clean', other_ref}:
        raise ValueError(f'{path}: unexpected references')
    if not np.isfinite(d[['ssim', 'lpips']]).all().all():
        raise ValueError(f'{path}: nonfinite SSIM/LPIPS')
    self_match = d.reference.eq('clean') & d.family.eq('correct')
    if not np.isfinite(d.loc[~self_match, 'psnr']).all():
        raise ValueError(f'{path}: nonfinite PSNR outside matched self-comparisons')
    # Verify the full candidate/reference grid, not merely row counts.
    expected = {'correct': 1, 'noise': 15, 'shift': 20 if method == 'v7' else 10,
                'binary': 20, **({'mls': 20, 'gaussian': 5} if method == 'v7' else {'shuffle': 20})}
    counts = d.groupby('family').candidate.nunique().to_dict()
    if counts != expected:
        raise ValueError(f'{path}: unexpected candidate inventory: {counts}; expected {expected}')
    grid = set(map(tuple, d[['reference','family','candidate']].drop_duplicates().to_numpy()))
    if len(grid) != 2 * sum(expected.values()):
        raise ValueError(f'{path}: incomplete reference/candidate grid')
    complete = []
    for sample, g in d.groupby('sample'):
        if set(map(tuple, g[['reference','family','candidate']].to_numpy())) != grid:
            raise ValueError(f'{path}: incomplete sample {sample}')
        complete.append(sample)
    if len(complete) != expected_n:
        raise ValueError(f'{path}: expected {expected_n} samples, found {len(complete)}; use --expected-samples to override')
    d['condition'] = d.family
    mask = d.family.eq('noise')
    d.loc[mask, 'condition'] = d.loc[mask, 'candidate'].map(lambda c: f'noise {round(float(c.split("_")[1])*100)}')
    mask = d.family.eq('shift')
    d.loc[mask, 'condition'] = d.loc[mask, 'candidate'].map(lambda c: f'shift {max(abs(int(x)) for x in c.split("_")[1:])}')
    levels = d.groupby(['family','condition']).candidate.nunique().to_dict()
    for kind, xs, trials in [('noise', NOISE, 3), ('shift', SHIFTS, 4 if method == 'v7' else 2)]:
        if any(levels.get((kind, f'{kind} {x}')) != trials for x in xs):
            raise ValueError(f'{path}: unexpected {kind} levels or trial counts')
    d['dataset'] = dataset
    print(f'{dataset}: {len(complete)} samples, {sum(expected.values())} candidates, {len(d)} retained records')
    return d.groupby(['dataset','reference','condition','sample'], as_index=False)[METRICS].mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, help='Optional combined per-sample metrics CSV')
    parser.add_argument('--simulated', type=Path, help='Raw simulated metrics CSV')
    parser.add_argument('--physical', type=Path, help='Raw physical metrics CSV')
    parser.add_argument('--expected-samples', type=int, default=100)
    parser.add_argument('--output', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()

    if args.input and (args.simulated or args.physical):
        parser.error('Use --input alone, or raw CSV inputs')
    if args.input:
        paths = [args.input]
    else:
        args.simulated = args.simulated or SIMULATED_CSV
        args.physical = args.physical or PHYSICAL_CSV
        paths = [args.simulated, args.physical]
    for path in paths:
        if not path.is_file():
            parser.error(f'Missing input: {path}')
        print(f'Input: {path}')
    setup_style()
    if args.input:
        df = load_data(args.input)
    else:
        df = pd.concat([load(args.simulated, DATASETS[0], 'v7', 'rgb', args.expected_samples),
                        load(args.physical, DATASETS[1], 'calibrated_svd', 'full', args.expected_samples)], ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarise(df)
    df.to_csv(args.output / 'per_sample_metrics.csv', index=False)
    summary.to_csv(args.output / 'summary_statistics.csv', index=False)

    plot_fig1(summary, args.output, args.dpi)
    plot_fig2(summary, args.output, args.dpi)
    plot_fig3(summary, args.output, args.dpi)
    print(f'Saved clean figures to {args.output}')


if __name__ == '__main__':
    main()
