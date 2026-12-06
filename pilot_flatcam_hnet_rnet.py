#!/usr/bin/env python3
"""Real FlatCam -> area resize -> DiffHide -> calibrated reconstruction."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import rotate
from PIL import Image
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def norm(x):
    return ((x-x.min())/max(float(x.max()-x.min()),1e-12)).astype(np.float32)

def rgb(x):
    return np.stack([x[:,:,0],(x[:,:,1]+x[:,:,2])/2,x[:,:,3]],-1)

def area(n,m=128):
    edges=np.arange(m+1)*n/m; j=np.arange(n)
    return np.maximum(0,np.minimum(edges[1:,None],j+1)-np.maximum(edges[:-1,None],j))/(n/m)

def load_bayer(path,c):
    raw=np.asarray(Image.open(path))
    if raw.ndim==3:
        if not (np.array_equal(raw[:,:,0],raw[:,:,1]) and np.array_equal(raw[:,:,0],raw[:,:,2])): raise ValueError('Not a replicated Bayer plane')
        raw=raw[:,:,0]
    if raw.ndim!=2 or any(n%2 for n in raw.shape): raise ValueError(f'Invalid Bayer shape {raw.shape}')
    scale=np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype,np.integer) else 1
    if raw.dtype==np.int32 and raw.max()<=65535: scale=65535
    raw=raw.astype(float)/scale
    b=rotate(np.stack([raw[1::2,1::2],raw[0::2,1::2],raw[1::2,0::2],raw[0::2,0::2]],-1),float(c['angle'].item()),reshape=False)
    h,w=map(int,c['cSize'].ravel()); y=(b.shape[0]-h)//2; x=(b.shape[1]-w)//2
    if min(y,x)<0: raise ValueError('Capture smaller than calibration region')
    return b[y:y+h,x:x+w]

def solver(c,A,B,lmbd):
    factors=[]
    for k in ['r','gb','gr','b']:
        P=A@c['P1'+k]; Q=B@c['Q1'+k]; P-=P.mean(0); Q-=Q.mean(0)
        u,s,vt=np.linalg.svd(P,full_matrices=False); v,t,wt=np.linalg.svd(Q,full_matrices=False)
        st=s[:,None]*t[None,:]; factors.append((u,v,vt,wt,st/(st**2+lmbd)))
    def solve(r):
        out=[]
        for i,(u,v,vt,wt,gain) in enumerate(factors):
            y=r[:,:, [0,1,1,2][i]].astype(float)
            y=y-y.mean(0,keepdims=True)-y.mean(1,keepdims=True)+y.mean()
            out.append(vt.T@((u.T@y@v)*gain)@wt)
        return norm(rgb(np.maximum(np.stack(out,-1),0)))
    return solve

def full(c,b,lmbd):
    Y=b-b.mean(1,keepdims=True)-b.mean(0,keepdims=True)+b.mean(); out=[]
    for i in range(4):
        u=c['UL_all'][:,:,i]; v=c['UR_all'][:,:,i]; dl=c['DL_all'][:,:,i]; dr=c['DR_all'][:,:,i]; vl=c['VL_all'][:,:,i]; vr=c['VR_all'][:,:,i]; sl=c['singL_all'][:,i]; sr=c['singR_all'][:,i]
        out.append(vl@((dl.T@u.T@Y[:,:,i]@v@dr)/(np.outer(sl**2,sr**2)+lmbd))@vr.T)
    return norm(rgb(np.maximum(np.stack(out,-1),0)))

def discover_captures(path, limit):
    path = path.expanduser()
    candidates = [path]
    # KU scratch paths may include the account name.
    if str(path).startswith('/scratch/DATA/'):
        relative = path.relative_to('/scratch')
        candidates.extend([
            Path('/scratch/p522p287') / relative,
            Path('/lustre/i2sl/scratch/p522p287') / relative,
        ])
    for candidate in candidates:
        print(f'Checking captures: {candidate} (exists={candidate.exists()})', flush=True)
        if candidate.is_file():
            files = [candidate] if candidate.suffix.lower() == '.png' else []
        elif candidate.is_dir():
            files = sorted(p for p in candidate.rglob('*')
                           if p.is_file() and p.suffix.lower() == '.png')
        else:
            continue
        print(f'Found {len(files)} PNG captures in {candidate}', flush=True)
        if files:
            selected = files[:limit]
            for f in selected:
                print(f'  Selected: {f}', flush=True)
            return selected
    raise FileNotFoundError('No PNG captures found. Checked: ' + ', '.join(map(str, candidates)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures',type=Path,default=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/RICE_FLATCAM/fc_captures'))
    p.add_argument('--calib',type=Path,default=Path(__file__).resolve().parent / 'flatcam_calibdata.mat')
    p.add_argument('--max-images',type=int,default=10)
    p.add_argument('--lambda-reg',type=float,default=0.0003)
    p.add_argument('--output',type=Path,default=Path('flatcam_hnet_rnet_pilot'))
    p.add_argument('--cover-dir',default=None)
    p.add_argument('--optical-only',action='store_true')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    if a.max_images<1 or a.lambda_reg<=0: p.error('positive max-images and lambda-reg required')
    files = discover_captures(a.captures, a.max_images)
    print(f'Calibration: {a.calib.resolve()}', flush=True)
    if not a.calib.is_file():
        raise FileNotFoundError(f'Calibration file not found: {a.calib.resolve()}')
    c=loadmat(a.calib); h,w=map(int,c['cSize'].ravel()); A,B=area(h),area(w); solve=solver(c,A,B,a.lambda_reg)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if not a.optical_only:
        import evaluate_v3 as ev
        H,R=ev.load_run(ev.RUNS[0],device)
        loader=ev.load_folders(a.cover_dir or dict(ev.DATASETS)['imagenet'],ev.BATCH_SIZE,0,secret_mode='lensless')[4]
        def covers():
            for batch in loader:
                yield from (batch[0] if isinstance(batch,(list,tuple)) else batch)
        cov=iter(covers())
        def tensor(x): return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32)).permute(2,0,1)[None].to(device)
        def arr(t): return t[0].detach().cpu().permute(1,2,0).numpy()
        def metrics(x,y):
            ps,ss=ev.scores(x.cpu(),y.cpu()); return [float(ps),float(ss),float(ev.batch_lpips(x,y,device))]
    with torch.inference_mode(),(a.output/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['capture','storage']+[f'{group}_{m}' for group in ['cover','measurement','scene_vs_clean_resize','scene_vs_full'] for m in ['psnr','ssim','lpips']])
        for i,path in enumerate(files):
            b=load_bayer(path,c); ref=full(c,b,a.lambda_reg)
            raw=rgb(np.stack([A@b[:,:,j]@B.T for j in range(4)],-1)); lo=float(raw.min()); span=max(float(raw.max()-lo),1e-12)
            m=((raw-lo)/span).astype(np.float32); clean=solve(raw)
            panels=[('Full measurement',norm(rgb(b))),('Full reconstruction',ref),('128 RGB measurement',m),('Clean resize reconstruction',clean)]
            prefix=a.output/f'{i:03d}'; np.save(str(prefix)+'_measurement.npy',m); np.save(str(prefix)+'_normalization.npy',[lo,span])
            if not a.optical_only:
                cover=next(cov)[None].to(device).clamp(0,1); t=tensor(m)
                if cover.shape!=t.shape: raise ValueError(f'Cover {cover.shape} != measurement {t.shape}')
                s=H(cover*2-1,t*2-1); panels.append(('Cover',arr(cover)))
                for storage in ['float','8bit']:
                    cont=s if storage=='float' else ev.quantize(s,8)
                    container=ev.to_01(cont).clamp(0,1)
                    if storage=='8bit':
                        png=str(prefix)+'_8bit_container.png'; Image.fromarray(np.rint(arr(container)*255).astype(np.uint8)).save(png)
                        container=tensor(np.asarray(Image.open(png)).astype(np.float32)/255); cont=container*2-1
                    rec=ev.to_01(ev.reveal(R,cont)).clamp(0,1); r=arr(rec); scene=solve(r*span+lo)
                    cm=metrics(container,cover); mm=metrics(rec,t); sm=metrics(tensor(scene),tensor(clean)); fm=metrics(tensor(scene),tensor(ref))
                    writer.writerow([str(path),storage,*cm,*mm,*sm,*fm]); f.flush()
                    print(f'{path.name} {storage}: cover={cm}, measurement={mm}, scene vs clean={sm}, scene vs full={fm}',flush=True)
                    np.save(str(prefix)+f'_{storage}_recovered.npy',r)
                    panels.extend([(storage+' container',arr(container)),(storage+' recovered measurement',r),(storage+' reconstruction',scene)])
            n=(len(panels)+3)//4; fig,axes=plt.subplots(n,4,figsize=(12,3*n),squeeze=False)
            for ax in axes.flat: ax.axis('off')
            for ax,(title,img) in zip(axes.flat,panels): ax.imshow(np.clip(img,0,1)); ax.set_title(title,fontsize=9)
            fig.tight_layout(); fig.savefig(str(prefix)+'_comparison.png',dpi=150); plt.close(fig)
            for title,img in panels:
                Image.fromarray(np.rint(np.clip(img,0,1)*255).astype(np.uint8)).save(str(prefix)+'_'+title.lower().replace(' ','_')+'.png')
            print(f'Saved {path}: {b.shape} -> {m.shape}',flush=True)
if __name__=='__main__': main()
