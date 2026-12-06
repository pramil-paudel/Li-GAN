#!/usr/bin/env python3
"""Direct cropped-measurement reconstruction audit; uses evaluate_v3.py helpers.
No synthetic measurement expansion. Run alongside existing evaluation scripts.
"""
import csv
from pathlib import Path
import numpy as np
import torch
import evaluate_v3 as ev

MAX_IMAGES = 500
N_FIGURE = 6
WIENER_FRACTION = 0.001  # fixed across candidates; match converter default
INCLUDE_V7 = True


def direct_reconstruct(meas, psf):
    """Zero-extend observed sensor crop, then apply existing Wiener convention.
    Zero extension is a baseline, not an exact solution of the cropped inverse.
    """
    lc = ev.lc
    sensor, scene = lc.numSensorPix, lc.numScenePix
    length = sensor + scene - 1
    h = np.fft.fft2(psf, s=(length, length))
    power = abs(h)**2
    denom = power + max(WIENER_FRACTION * power.max(), 1e-15)
    out = []
    for patch in meas.detach().cpu().numpy():
        ph, pw = patch.shape[-2:]
        assert ph <= sensor and pw <= sensor
        canvas = np.zeros((3, sensor, sensor), dtype=np.float64)
        i, j = (sensor-ph)//2, (sensor-pw)//2
        canvas[:, i:i+ph, j:j+pw] = patch
        f = np.fft.fft2(canvas, s=(length,length), axes=(-2,-1))
        x = np.fft.fftshift(np.fft.ifft2(h.conj()*f/denom, axes=(-2,-1)).real, axes=(-2,-1))
        a = (length-scene)//2
        x = x[:, a:a+scene, a:a+scene]
        # Match V7 output normalization for comparable evaluation.
        lo = x.min(axis=(-2,-1), keepdims=True)
        hi = x.max(axis=(-2,-1), keepdims=True)
        x = (x-lo)/np.maximum(hi-lo, 1e-8)
        out.append(np.nan_to_num(x).clip(0,1).astype(np.float32))
    return torch.from_numpy(np.stack(out))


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


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    lc = ev.lc
    if ev.drv.SECRET_TYPE != 'lensless': raise RuntimeError('Expected lensless checkpoints')
    correct = lc._get_psf_fft()['psf'].copy()
    rng = np.random.default_rng(ev.KEY_SEED)
    keys = {name:ev.make_key(name,correct,rng) for name in ['correct']+ev.WRONG_KEYS}
    for run in ev.RUNS:
        H,R = ev.load_run(run,device)
        out = Path(ev.run_folder(run))/'evaluation_psf_direct'; out.mkdir(parents=True,exist_ok=True)
        rows=[]
        try:
            for ds,folder in ev.DATASETS:
                ev.install_psf(correct)
                true,rec,gt=collect(H,R,folder,device)
                previews=[]
                for name,psf in keys.items():
                    ev.install_psf(psf)
                    methods = {'direct':lambda m:direct_reconstruct(m,psf)}
                    if INCLUDE_V7: methods['v7']=ev.reconstruct
                    for method,fn in methods.items():
                        a,b=fn(true),fn(rec)
                        p1,s1=ev.scores(a,gt); p2,s2=ev.scores(b,gt)
                        rows.append([ds,len(gt),method,name,float(p1),float(s1),float(p2),float(s2)])
                        print(f'{ds:10s} {method:8s} {name:18s} true={p1:.3f} recovered={p2:.3f}',flush=True)
                        previews.append((f'{method}: {name}',b[:N_FIGURE]))
                figure(out/f'{ds}_recovered_examples.png',gt,rec,previews)
        finally:
            ev.install_psf(correct)
        with (out/'key_direct.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['dataset','n','method','key','scene_psnr_true_meas','scene_ssim_true_meas','scene_psnr_recovered','scene_ssim_recovered']); w.writerows(rows)
        print('Saved',out)

if __name__=='__main__': main()
