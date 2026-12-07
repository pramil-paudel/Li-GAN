#!/usr/bin/env python3
"""Self-contained optical privacy benchmark; no local helper modules required."""
"""Shared per-image scoring and oracle summaries. All images HWC RGB [0,1]."""
import csv, json, math
from pathlib import Path
import numpy as np
from skimage.metrics import structural_similarity

def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def scorer(no_lpips, device):
    model=None
    if not no_lpips:
        import torch, lpips
        model=lpips.LPIPS(net='alex').to(device).eval()
    def score(x,y):
        x=np.asarray(x,dtype=np.float32); y=np.asarray(y,dtype=np.float32)
        if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Invalid metric inputs')
        mse=float(np.mean((x-y)**2,dtype=np.float64))
        d={'psnr':float('inf') if mse==0 else -10*math.log10(mse),'ssim':float(structural_similarity(x,y,data_range=1,channel_axis=-1))}
        if model is not None:
            def t(z): return torch.from_numpy(np.ascontiguousarray(z)).permute(2,0,1)[None].to(device)*2-1
            with torch.inference_mode(): d['lpips']=float(model(t(x),t(y)).item())
        return d
    return score

def summarize(out, rows):
    """Oracle is reference-aware upper bound within tested candidates, per metric."""
    metrics=[m for m in ('psnr','ssim','lpips') if m in rows[0]]
    def agg(rs):
        d={}
        for m in metrics:
            a=np.array([r[m] for r in rs],float)
            d[m+'_mean']=float(a.mean()); d[m+'_std']=float(a.std(ddof=1)) if len(a)>1 and np.isfinite(a).all() else float('nan')
        return d
    cand=[]; oracle=[]; summary=[]; global_best=[]
    for method,ref in sorted({(r['method'],r['reference']) for r in rows}):
        rr=[r for r in rows if r['method']==method and r['reference']==ref]
        names=sorted({r['candidate'] for r in rr}); samples=sorted({r['sample'] for r in rr})
        for name in names:
            rs=[r for r in rr if r['candidate']==name]
            if len(rs)!=len(samples): raise ValueError('Incomplete candidate results')
            cand.append(dict(method=method,reference=ref,family=rs[0]['family'],candidate=name,n=len(rs),**agg(rs)))
        wrong=[r for r in rr if r['family']!='correct']
        groups=[(f,[r for r in rr if r['family']==f]) for f in ['correct']+sorted({r['family'] for r in wrong})]
        for f in ('noise','shift'):
            def level(r):
                parts=r['candidate'].split('_')[1:]
                return parts[0] if f=='noise' else str(max(abs(int(t)) for t in parts))
            vals=[r for r in wrong if r['family']==f]
            for k in sorted({level(r) for r in vals},key=float):
                groups.append((f+'_'+k,[r for r in vals if level(r)==k]))
        unrelated=[r for r in wrong if r['family'] in ('mls','binary','gaussian','shuffle','external')]
        if unrelated: groups.append(('structurally_different',unrelated))
        groups.append(('all_wrong',wrong))
        for family,rs in groups:
            if not rs: continue
            base=dict(method=method,reference=ref,family=family,n_images=len(samples),n_candidates=len({r['candidate'] for r in rs}))
            summary.append(dict(**base,statistic='all_evaluations',**agg(rs)))
            if family=='correct': continue
            winners=[]
            for sample in samples:
                choices=[r for r in rs if r['sample']==sample]
                d={}
                for m in metrics:
                    w=(min if m=='lpips' else max)(choices,key=lambda r:r[m]); d[m]=w[m]
                    oracle.append(dict(method=method,reference=ref,family=family,sample=sample,metric=m,candidate=w['candidate'],value=w[m]))
                winners.append(d)
            summary.append(dict(**base,statistic='per_image_metric_oracle',**agg(winners)))
            for m in metrics:
                cs=[r for r in cand if r['method']==method and r['reference']==ref and r['candidate'] in {v['candidate'] for v in rs}]
                w=(min if m=='lpips' else max)(cs,key=lambda r:r[m+'_mean'])
                global_best.append(dict(method=method,reference=ref,family=family,metric=m,candidate=w['candidate'],mean=w[m+'_mean'],std=w[m+'_std']))
    for name,data in [('candidate_summary',cand),('family_summary',summary),('oracle_per_image',oracle),('best_fixed_candidate',global_best)]: write_csv(out/(name+'.csv'),data)
    lines=['| Method | Reference | Family | Statistic | Images | Candidates | '+' | '.join(metrics)+' |','|---|---|---|---|---:|---:|'+'---:|'*len(metrics)]
    def fmt(r,m):
        x,s=r[m+'_mean'],r[m+'_std']; return f'{x:.4f} ± {s:.4f}' if np.isfinite(s) else f'{x:.4f} (SD N/A)'
    for r in summary: lines.append('| '+' | '.join([str(r[k]) for k in ('method','reference','family','statistic','n_images','n_candidates')]+[fmt(r,m) for m in metrics])+' |')
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines),flush=True)

def figure(path, panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n=len(panels); cols=min(4,n); fig,axes=plt.subplots((n+cols-1)//cols,cols,figsize=(3*cols,3*((n+cols-1)//cols)),squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax,(title,img) in zip(axes.flat,panels): ax.imshow(np.clip(img,0,1)); ax.set_title(title,fontsize=9)
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)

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


import argparse, csv, json, random, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import rotate
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/RICE_FLATCAM/fc_captures')
KEYS=[a+'1'+k for a in ('P','Q') for k in ('r','gb','gr','b')]

def select(a):
    if a.split_json.is_file():
        manifest = json.loads(a.split_json.read_text())
        ids = manifest['subjects']['test']
        groups = {s: [] for s in ids}
        for rel in manifest['captures']['test']:
            p = Path(rel)
            if p.is_absolute() or '..' in p.parts or p.parts[0] not in groups:
                raise ValueError(f'Invalid test capture: {rel}')
            groups[p.parts[0]].append(a.captures/p)
    else:
        # Exact split algorithm from train_flatcam_v3.py (default seed 123).
        groups = {p.name: sorted(x for x in p.rglob('*') if x.is_file() and x.suffix.lower()=='.png') for p in sorted(a.captures.iterdir()) if p.is_dir()}
        groups = {k:v for k,v in groups.items() if v}
        if len(groups)!=87: raise ValueError('Expected 87 subjects; supply the training --split-json manifest.')
        ids = sorted(groups); random.Random(a.split_seed).shuffle(ids); ids=ids[78:]
        groups = {s:groups[s] for s in ids}
        print('Manifest not found; recreating split using training split algorithm.',flush=True)
    if len(groups)!=9 or any(not v for v in groups.values()): raise ValueError('Expected nine nonempty test subjects')
    rng = random.Random(a.seed)
    ids = sorted(groups); rng.shuffle(ids)
    for s in ids:
        groups[s] = sorted(set(groups[s])); rng.shuffle(groups[s])
    selected=[]
    while len(selected)<a.max_images:
        before=len(selected)
        for s in ids:
            if groups[s] and len(selected)<a.max_images: selected.append(groups[s].pop())
        if len(selected)==before: raise ValueError('Not enough test captures')
    for p in selected:
        if not p.is_file(): raise FileNotFoundError(p)
    return selected


def candidates(c,seed,trials,random_count):
    rng=np.random.default_rng(seed)
    yield 'correct','correct',c
    for level in (.01,.05,.10,.25,.50):
        for i in range(trials):
            d=dict(c)
            for key in KEYS:
                p=c[key]; n=rng.normal(size=p.shape); d[key]=p+n*(level*np.linalg.norm(p)/max(np.linalg.norm(n),1e-15))
            yield 'noise',f'noise_{level:g}_{i}',d
    for s in (1,2,4,8,16):
        for sign in (-1,1):
            d=dict(c)
            for key in KEYS: d[key]=np.roll(c[key],s*sign,axis=0)
            yield 'shift',f'shift_{s*sign}',d
    for i in range(random_count):
        d=dict(c)
        for axis in ('P','Q'):
            perm=rng.permutation(c[axis+'1r'].shape[0])
            for ch in ('r','gb','gr','b'):
                k=axis+'1'+ch; d[k]=c[k][perm,:]
        yield 'shuffle',f'shuffle_{i:02}',d
    for i in range(random_count):
        d=dict(c)
        for axis in ('P','Q'):
            mask=rng.integers(0,2,size=c[axis+'1r'].shape).astype(float); mask=(mask-mask.mean())/max(mask.std(),1e-15)
            for ch in ('r','gb','gr','b'):
                k=axis+'1'+ch; d[k]=mask*c[k].std()+c[k].mean()
        yield 'binary',f'binary_{i:02}',d

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--captures',type=Path,default=ROOT); p.add_argument('--calib',type=Path,default=HERE/'flatcam_calibdata.mat'); p.add_argument('--split-json',type=Path,default=HERE/'training/rice_flatcam_lensless__v3_global_original_loss/split.json'); p.add_argument('--split-seed',type=int,default=123); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-images',type=int,default=100); p.add_argument('--visuals',type=int,default=10); p.add_argument('--trials',type=int,default=3); p.add_argument('--random-count',type=int,default=20); p.add_argument('--lambda-reg',type=float,default=.0003); p.add_argument('--output',type=Path,default=Path('results/flatcam_psf_privacy')); p.add_argument('--device',default='cpu'); p.add_argument('--no-lpips',action='store_true'); p.add_argument('--single-capture',type=Path,help='Explicit smoke test; not held-out benchmark'); p.add_argument('--alternative-calib',type=Path,action='append',default=[],help='Optional independently calibrated compatible MAT file; verify geometry yourself'); a=p.parse_args()
    if min(a.max_images,a.trials,a.random_count)<1 or a.lambda_reg<=0: p.error('Invalid parameters')
    files=[a.single_capture] if a.single_capture else select(a); rels=[str(x) if a.single_capture else str(x.relative_to(a.captures)) for x in files]; a.output.mkdir(parents=True,exist_ok=True)
    c=loadmat(a.calib); h,w=map(int,c['cSize'].ravel()); A,B=area(h),area(w); score=scorer(a.no_lpips,a.device)
    specs=[]; solvers=[]
    def add(family,name,d):
        err={k:float(np.linalg.norm(d[k]-c[k])/max(np.linalg.norm(c[k]),1e-15)) for k in KEYS}; specs.append(dict(family=family,name=name,relative_matrix_errors=err)); solvers.append((family,name,solver(d,A,B,a.lambda_reg)))
        print('Prepared',name,flush=True)
    for family,name,d in candidates(c,a.seed,a.trials,a.random_count): add(family,name,d)
    for i,path in enumerate(a.alternative_calib):
        d=loadmat(path)
        if any(d[k].shape!=c[k].shape for k in KEYS) or not np.array_equal(d['cSize'],c['cSize']): raise ValueError('Incompatible calibration: '+str(path))
        add('external',f'external_{i}',d); specs[-1]['path']=str(path); specs[-1]['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=dict(samples=rels,seed=a.seed,split_seed=a.split_seed,split_json=str(a.split_json),smoke_test=bool(a.single_capture),subject_counts=dict(Counter(Path(r).parts[0] for r in rels)) if not a.single_capture else {},calibration_sha256=hashlib.sha256(a.calib.read_bytes()).hexdigest(),lambda_reg=a.lambda_reg,candidates=specs)
    (a.output/'sample_manifest.json').write_text(json.dumps(manifest,indent=2)); rows=[]
    with (a.output/'metrics.csv').open('w',newline='') as f:
        writer=None
        for i,(path,key) in enumerate(zip(files,rels)):
            b=load_bayer(path,c); ref=full(c,b,a.lambda_reg); y=rgb(np.stack([A@b[:,:,j]@B.T for j in range(4)],-1)); y=((y-y.min())/max(float(y.max()-y.min()),1e-12)).astype(np.float32); clean=solvers[0][2](y); best=(-np.inf,None,None); by_family={}
            for family,name,solve in solvers:
                z=clean if family=='correct' else solve(y)
                for tag,target in [('clean',clean),('full',ref)]:
                    d=score(z,target); row=dict(sample=key,method='calibrated_svd',reference=tag,family=family,candidate=name,**d)
                    if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); rows.append(row)
                    if tag=='clean' and family!='correct':
                        if d['psnr']>best[0]: best=(d['psnr'],name,z.copy())
                        if family not in by_family or d['psnr']>by_family[family][0]: by_family[family]=(d['psnr'],name,z.copy())
            f.flush()
            if i<a.visuals: figure(a.output/f'{i:03}_comparison.png',[('Full reference',ref),('Fixed measurement',y),('Correct calibration',clean)]+[(f'{k} best: {v[1]}',v[2]) for k,v in by_family.items()]+[(f'Overall oracle: {best[1]}',best[2])])
            print(f'[{i+1}/{len(files)}] {key}',flush=True)
    summarize(a.output,rows)
if __name__=='__main__': main()
