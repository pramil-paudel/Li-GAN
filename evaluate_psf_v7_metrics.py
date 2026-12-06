#!/usr/bin/env python3
"""V7-only PSF evaluation using PSNR, SSIM and LPIPS.
Run alongside evaluate_v3.py; preserves existing evaluation outputs.
"""
import csv
from pathlib import Path
import numpy as np
import torch
import evaluate_v3 as ev

MAX_IMAGES = 500
LPIPS_BATCH_SIZE = 16
N_FIGURE = 6
INCLUDE_NON_MLS = True  # add independent 2D binary candidate


@torch.no_grad()
def collect(H, R, folder, device):
    loaders = ev.load_folders(folder, ev.BATCH_SIZE, 0, secret_mode='lensless')
    true, recovered, scenes = [], [], []
    n = 0
    for cb, sb in zip(loaders[4], loaders[5]):
        c = (cb[0] if isinstance(cb,(list,tuple)) else cb).to(device).clamp(0,1)
        m = sb[0].to(device).clamp(0,1)
        x = sb[1].clamp(0,1)
        k = min(len(c),len(m),len(x),MAX_IMAGES-n) if MAX_IMAGES else min(len(c),len(m),len(x))
        if k <= 0: break
        c,m,x = c[:k],m[:k],x[:k]
        s = H(c*2-1,m*2-1)
        r = ev.to_01(ev.reveal(R,s)).cpu()
        true.append(m.cpu()); recovered.append(r); scenes.append(x.cpu())
        n += k
        if MAX_IMAGES and n >= MAX_IMAGES: break
    if not n: raise RuntimeError('Empty test split')
    return tuple(torch.cat(v) for v in (true,recovered,scenes))


def figure(path, gt, meas, previews):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [('Original',gt),('Measurement',meas)] + previews
    n = min(N_FIGURE,len(gt))
    fig, ax = plt.subplots(len(rows),n,figsize=(2*n,1.8*len(rows)),squeeze=False)
    for i,(label,t) in enumerate(rows):
        for j in range(n):
            ax[i,j].imshow(t[j].permute(1,2,0).clamp(0,1).numpy())
            ax[i,j].set_xticks([]); ax[i,j].set_yticks([])
            if j==0: ax[i,j].set_ylabel(label,fontsize=8)
    fig.tight_layout(); fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig)


@torch.no_grad()
def scores(pred, ref, device):
    total = 0.0
    for i in range(0, len(pred), LPIPS_BATCH_SIZE):
        a = pred[i:i+LPIPS_BATCH_SIZE].to(device)
        b = ref[i:i+LPIPS_BATCH_SIZE].to(device)
        total += float(ev.batch_lpips(a, b, device)) * len(a)
    p, s = ev.scores(pred, ref)
    return float(p), float(s), total / len(pred)


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    lc = ev.lc
    if ev.drv.SECRET_TYPE != 'lensless': raise RuntimeError('Expected lensless checkpoints')
    correct = lc._get_psf_fft()['psf'].copy()
    rng = np.random.default_rng(ev.KEY_SEED)
    # Preserve the original candidate sequence, then append a non-separable mask.
    names = list(dict.fromkeys(['correct'] + list(ev.WRONG_KEYS)))
    keys = {name: ev.make_key(name, correct, rng)
            for name in names if name != 'non_mls_mask'}
    if INCLUDE_NON_MLS or 'non_mls_mask' in names:
        mask_rng = np.random.default_rng(ev.KEY_SEED + 1000)
        # Match the original outer-product mask's open fraction (~25%).
        from scipy.signal import max_len_seq
        m = int(np.log2(lc.numMaskPix + 1))
        fill = float(max_len_seq(m)[0].mean()) ** 2
        mask = (mask_rng.random((lc.numMaskPix, lc.numMaskPix)) < fill).astype(np.float64)
        interp = lc.generate_interp_matrix(lc.depthList, lc.locSensor, lc.locMask,
                                           lc.unitMask, lc.numSensorPix, lc.numMaskPix)[:, :, 0]
        keys['non_mls_mask'] = interp @ mask @ interp.T
    for run in ev.RUNS:
        H,R = ev.load_run(run,device)
        out = Path(ev.run_folder(run))/'evaluation_psf_v7_metrics'; out.mkdir(parents=True,exist_ok=True)
        rows=[]
        header = ['dataset','n','method','key',
                  'scene_psnr_true_meas','scene_ssim_true_meas','scene_lpips_true_meas',
                  'scene_psnr_recovered','scene_ssim_recovered','scene_lpips_recovered']
        csv_path = out / 'key_v7_metrics.csv'
        with csv_path.open('w', newline='') as f:
            csv.writer(f).writerow(header)
        try:
            for ds,folder in ev.DATASETS:
                ev.install_psf(correct)
                true,rec,gt=collect(H,R,folder,device)
                previews=[]
                for name,psf in keys.items():
                    ev.install_psf(psf)
                    print(f'{ds}: V7 {name}, reconstructing {len(gt)} true and recovered samples', flush=True)
                    a = ev.reconstruct(true)
                    b = ev.reconstruct(rec)
                    p1,s1,l1 = scores(a,gt,device)
                    p2,s2,l2 = scores(b,gt,device)
                    rows.append([ds,len(gt),'v7',name,p1,s1,l1,p2,s2,l2])
                    with csv_path.open('a', newline='') as f:
                        csv.writer(f).writerow(rows[-1])
                    print(f'{ds:10s} v7 {name:18s} '
                          f'true: PSNR={p1:.3f} SSIM={s1:.4f} LPIPS={l1:.6f} | '
                          f'recovered: PSNR={p2:.3f} SSIM={s2:.4f} LPIPS={l2:.6f}',flush=True)
                    previews.append((f'{name}\nP={p2:.2f} S={s2:.3f} L={l2:.3f}', b[:N_FIGURE].clone()))
                figure(out/f'{ds}_recovered_examples.png',gt,rec,previews)
        finally:
            ev.install_psf(correct)
        print('Saved',out)

if __name__=='__main__': main()
