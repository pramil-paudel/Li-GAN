#!/usr/bin/env python3
"""Create paired clean/lensless FlatCam classification splits without copying data."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

BASE = Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/RICE_FLATCAM')
SPLITS = ('train', 'val', 'test')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=BASE)
    p.add_argument('--diffhide-run', type=Path, required=True,
                   help='QAT beta=1.0 training directory containing split.json')
    p.add_argument('--calib', type=Path, default=Path('flatcam_calibdata.mat'))
    p.add_argument('--calibration-hash', help='Explicit cache tag instead of hashing calibration file')
    p.add_argument('--lambda-reg', type=float, default=0.0003)
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    base = a.base.resolve()
    run = a.diffhide_run.resolve()
    output = (a.output or base / 'classification_rgb128').resolve()
    raw = base / 'fc_captures'
    cache = base / 'rgb128_area_cache'
    tag = a.calibration_hash or hashlib.sha256(a.calib.read_bytes()).hexdigest()[:16]
    if len(tag) != 16 or any(c not in '0123456789abcdef' for c in tag):
        raise SystemExit('Invalid calibration hash (expected 16 lowercase hex characters).')
    lensless = cache / tag
    clean = cache / 'clean_scene128_v1' / f'{a.lambda_reg:.12g}' / tag
    for root in (raw, lensless, clean):
        if not root.is_dir():
            raise SystemExit(f'Missing directory: {root}')
        if output == root or root in output.parents or output in root.parents:
            raise SystemExit(f'Output overlaps input: {root}')
    original = json.loads((run / 'split.json').read_text())
    dh_subjects = {}
    for split in SPLITS:
        for subject in original['subjects'][split]:
            if subject in dh_subjects:
                raise SystemExit(f'DiffHide subject split overlap: {subject}')
            dh_subjects[subject] = split
    groups = {d.name: sorted(x.relative_to(raw) for x in d.rglob('*')
                            if x.is_file() and x.suffix.lower() == '.png')
              for d in sorted(raw.iterdir()) if d.is_dir()}
    groups = {k: v for k, v in groups.items() if v}
    if len(groups) != 87 or set(groups) != set(dh_subjects):
        raise SystemExit('Raw subject folders do not match the 87 subjects in DiffHide split.json.')
    rng = random.Random(a.seed)
    labels = {s: i for i, s in enumerate(groups)}
    rows, missing = [], []
    for subject, captures in groups.items():
        rng.shuffle(captures)
        n = len(captures)
        nt, nv = round(.70*n), round(.15*n)
        if min(nt, nv, n-nt-nv) < 1:
            raise SystemExit(f'Too few captures for {subject}')
        for i, capture in enumerate(captures):
            split = 'train' if i < nt else 'val' if i < nt+nv else 'test'
            rel = capture.with_suffix('.npy')
            c, m = clean / rel, lensless / rel
            if not c.is_file(): missing.append(str(c))
            if split == 'test' and not m.is_file(): missing.append(str(m))
            rows.append(dict(capture_id=capture.as_posix(), subject_id=subject,
                             class_index=labels[subject], classification_split=split,
                             diffhide_split=dh_subjects[subject], raw_path=str(raw/capture),
                             clean_scene_path=str(c), lensless_path=str(m),
                             clean_link=str(Path('clean')/split/rel),
                             lensless_link=str(Path('lensless/test')/rel) if split=='test' else '',
                             recovered_path=str(Path('recovered/beta10_8bit/test')/rel) if split=='test' else ''))
    if missing:
        raise SystemExit(f'{len(missing)} required cache files missing. Examples: {missing[:8]}\nNo output created.')
    for key in ('capture_id', 'clean_scene_path', 'clean_link'):
        if len({r[key] for r in rows}) != len(rows):
            raise SystemExit(f'Duplicate {key}; no output created.')
    counts = Counter(r['classification_split'] for r in rows)
    tests = [r for r in rows if r['classification_split']=='test']
    test_counts = Counter(r['diffhide_split'] for r in tests)
    info = dict(seed=a.seed, class_to_idx=labels, counts=dict(counts), total=len(rows),
                test_by_diffhide_split=dict(test_counts), diffhide_run=str(run),
                diffhide_subjects=original['subjects'], calibration_hash=tag,
                lambda_reg=a.lambda_reg, clean_cache=str(clean), lensless_cache=str(lensless),
                split_policy='per-subject random capture split 70/15/15; same capture across conditions',
                recovered_status='directory reserved; generate recovered arrays separately')
    print(json.dumps(info, indent=2))
    print(f'Output: {output}')
    if a.dry_run:
        print('Dry run passed; no files created.')
        return
    if output.exists():
        raise SystemExit(f'Output already exists: {output}. Use --output for a new directory; nothing overwritten.')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.flatcam_split_', dir=output.parent))
    try:
        for r in rows:
            dst = stage / r['clean_link']; dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(r['clean_scene_path'])
            if r['lensless_link']:
                dst = stage / r['lensless_link']; dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(r['lensless_path'])
                (stage / r['recovered_path']).parent.mkdir(parents=True, exist_ok=True)
        for name, subset in [('manifest.csv', rows), ('test_manifest.csv', tests)]:
            with (stage / name).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(subset)
        (stage / 'split_info.json').write_text(json.dumps(info, indent=2)+'\n')
        if output.exists(): raise FileExistsError(output)
        stage.rename(output)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print('Done. Original data unchanged. Recovered test directories are empty by design.')


if __name__ == '__main__':
    main()
