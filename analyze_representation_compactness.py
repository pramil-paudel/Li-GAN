#!/usr/bin/env python3
"""DiffHide motivation: 50 matched RGB/simulated pairs + 50 physical captures.
No network training. Run from Li-GAN; uses existing simulated optical converter. FlatCam helpers included.
Five-fold held-out patch PCA; FlatCam folds are subject-disjoint. Gaussian control
matched on training-fold normalized spatial gradient energy. Outputs CSV/PDF/PNG.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key, '4')
import argparse, csv, hashlib, importlib, json, random
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate
from scipy.io import loadmat
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS')
HERE=Path(__file__).resolve().parent
K=(2,4,8,16,24,48)
SIZE=128
LABELS={'rgb':'RGB','gaussian':'Gaussian control','simulated':'Simulated lensless','flatcam':'Physical FlatCam','flatcam_proxy':'FlatCam reconstructed scene'}
STYLE={'rgb':('0.15','--'),'gaussian':('0.55',':'),'simulated':('0.15','-'),'flatcam':('0.45','-.'),'flatcam_proxy':('0.65','--')}

def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DATA/'IMAGENET_STEGO_SUBSET')
    p.add_argument('--captures',type=Path,default=DATA/'RICE_FLATCAM/fc_captures')
    p.add_argument('--calib',type=Path,default=HERE/'flatcam_calibdata.mat')
    p.add_argument('--split-json',type=Path,default=HERE/'training/rice_flatcam_lensless__v3_global_original_loss/split.json')
    p.add_argument('--split-seed',type=int,default=123)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--n',type=int,default=50)
    p.add_argument('--folds',type=int,default=5)
    p.add_argument('--converter',default='lensless.lenslessThree',help='Exact module used in simulated dataset generation/reconstruction')
    p.add_argument('--lambda-reg',type=float,default=.0003)
    p.add_argument('--output',type=Path,default=Path('results/representation_compactness'))
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--skip-scene',action='store_true',help='Only native-domain analysis; skip optical inversion and proxy scene analysis')
    return p.parse_args()

def check(x):
    x=np.asarray(x,dtype=np.float64)
    if x.shape==(3,SIZE,SIZE): x=x.transpose(1,2,0)
    if x.shape!=(SIZE,SIZE,3) or not np.isfinite(x).all() or x.min() < -1e-6 or x.max()>1+1e-6:
        raise ValueError(f'Invalid input shape/range {x.shape}: expected 128x128x3 in [0,1]')
    return np.clip(x,0,1)

def paired(root,n,seed):
    r=root/'test_secret'; m=root/'test_secret_lensless'; index={}
    for f in sorted(r.rglob('*')):
        if f.is_file() and f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}:
            key=str(f.relative_to(r).with_suffix(''))
            if key in index: raise ValueError('Duplicate RGB key '+key)
            index[key]=f
    ys={str(f.relative_to(m).with_suffix('')):f for f in m.rglob('*.npy')}
    if set(ys)-set(index): raise ValueError('Missing paired RGB files; inspect relative names')
    keys=random.Random(seed).sample(sorted(ys),n)
    x=[]; y=[]; paths=[]
    for key in keys:
        with Image.open(index[key]) as im: x.append(check(np.asarray(im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC))/255.))
        y.append(check(np.load(ys[key],allow_pickle=False)))
        paths.append({'id':key,'rgb':str(index[key]),'measurement':str(ys[key])})
    return np.stack(x),np.stack(y),paths

# Physical preprocessing and inverse copied from existing flatcam_psf_privacy.py.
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


def physical(a):
    # Exact preprocessing and calibration solver from previous optical benchmark.
    a.max_images=a.n
    files=select(a); c=loadmat(a.calib); h,w=map(int,c['cSize'].ravel()); A,B=area(h),area(w)
    solve=None if a.skip_scene else solver(c,A,B,a.lambda_reg)
    values=[]; ids=[]
    for f in files:
        b=load_bayer(f,c)
        values.append(check(norm(rgb(np.stack([A@b[:,:,i]@B.T for i in range(4)],-1)))))
        ids.append(str(f.relative_to(a.captures)))
        print('FlatCam',len(values),'/',a.n,flush=True)
    return np.stack(values),ids,solve

def patches(x):
    return x.reshape(32,4,32,4,3).transpose(0,2,1,3,4).reshape(-1,48)

def unpatch(p):
    return p.reshape(32,32,4,4,3).transpose(0,2,1,3,4).reshape(SIZE,SIZE,3)

def fit(x):
    p=np.concatenate([patches(t) for t in x]); mu=p.mean(0); p-=mu
    cov=p.T@p/(len(p)-1); eig,u=np.linalg.eigh(cov); eig=np.maximum(eig[::-1],0); u=u[:,::-1]
    if eig.sum()<=0: raise ValueError('Zero training variance')
    return mu,u,eig

def folds(ids,nfold,seed,grouped=False):
    groups=np.array([Path(s).parts[0] if grouped else s for s in ids]); unique=sorted(set(groups)); random.Random(seed).shuffle(unique)
    if len(unique)<nfold: raise ValueError('Not enough independent groups for folds')
    result=[]
    for f in range(nfold):
        te=np.flatnonzero(np.isin(groups,unique[f::nfold])); tr=np.flatnonzero(~np.isin(groups,unique[f::nfold])); result.append((tr,te))
    return result

def gradient(x):
    # Remove per-channel spatial means; scale invariant smoothness statistic.
    z=x-x.mean(axis=(0,1),keepdims=True); den=np.mean(z*z)
    return float((np.mean(np.diff(z,axis=0)**2)+np.mean(np.diff(z,axis=1)**2))/max(den,1e-15))

def blur(x,s): return gaussian_filter(x,(s,s,0),mode='reflect') if s else x.copy()

def match_blur(x,y):
    target=np.mean([gradient(v) for v in y]); grid=np.r_[0,np.geomspace(.25,12,40)]
    vals=np.array([np.mean([gradient(blur(v,s)) for v in x]) for s in grid]); i=np.argmin(abs(vals-target))
    return float(grid[i]),float(target),float(vals[i])

def spectrum(x):
    z=x-x.mean((0,1),keepdims=True)
    power=(abs(np.fft.fft2(z,axes=(0,1)))**2).sum(2)
    f=np.fft.fftfreq(SIZE); radius=np.hypot(f[:,None],f[None,:]); edges=np.linspace(0,np.sqrt(.5),33)
    energy=np.histogram(radius,bins=edges,weights=power)[0]; return energy/max(energy.sum(),1e-15)

def scores(x,y):
    mse=float(np.mean((x-y)**2)); return {'psnr':float(-10*np.log10(max(mse,1e-12))), 'ssim':float(structural_similarity(x,y,channel_axis=2,data_range=1.)), 'mse':mse}

def native_metrics(x,y,mu):
    p=patches(x); q=patches(y); den=float(np.sum((p-mu)**2)); err=float(np.sum((p-q)**2));
    return {'nmse':err/max(den,1e-15),'error_energy':err,'centered_energy':den,**scores(x,y)}

def write(path,rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r));
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def analyze(name,images,ids,split,rows,eigs,spectra,scene_rows,scene_fn=None,scene_ref=None,gaussian_target=None,blur_rows=None):
    for fold,(tr,te) in enumerate(split):
        xs=images
        if gaussian_target is not None:
            sigma,target,actual=match_blur(images[tr],gaussian_target[tr]); xs=np.stack([blur(x,sigma) for x in images]); blur_rows.append(dict(fold=fold,sigma=sigma,target_gradient=target,matched_gradient=actual))
        mu,u,e=fit(xs[tr]); p=e/e.sum(); cv=np.cumsum(p)
        eigs.append(dict(domain=name,fold=fold,effective_rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))),participation_ratio=float(1/np.sum(p*p)),k95=int(np.searchsorted(cv,.95)+1),variance8=float(cv[7]),**{f'v{k}':float(cv[k-1]) for k in range(1,49)}))
        for i in te:
            x=xs[i]; p=patches(x); z=(p-mu)@u; clean=scene_fn(x) if scene_fn else None
            if clean is not None and scene_ref is not None:
                base=scores(scene_ref[i],clean)
            spectra.append(dict(domain=name,sample=ids[i],fold=fold,gradient=gradient(x),**{f'b{j}':float(v) for j,v in enumerate(spectrum(x))}))
            for k in K:
                raw=unpatch(z[:,:k]@u[:,:k].T+mu)
                # Unclipped linear NMSE for exact PCA interpretation; clipped fidelity for valid image range.
                d=native_metrics(x,raw,mu); clipped=np.clip(raw,0,1); d.update(scores(x,clipped))
                rows.append(dict(domain=name,sample=ids[i],fold=fold,k=k,**d))
                if clean is not None:
                    sc=scene_fn(clipped); delta=scores(clean,sc); sr=dict(domain=name,sample=ids[i],fold=fold,k=k,clean_psnr=delta['psnr'],clean_ssim=delta['ssim'])
                    if scene_ref is not None:
                        gt=scores(scene_ref[i],sc); sr.update(rgb_psnr=gt['psnr'],rgb_ssim=gt['ssim'],uncompressed_rgb_psnr=base['psnr'],rgb_penalty=base['psnr']-gt['psnr'])
                    scene_rows.append(sr)
        print(name,'fold',fold+1,'done',flush=True)

def aggregate(rows,eigs,spec,scene,out,seed,B):
    domains=list(dict.fromkeys(r['domain'] for r in rows)); summaries=[]
    for d in domains:
        er=[r for r in eigs if r['domain']==d]
        for k in K:
            rs=[r for r in rows if r['domain']==d and r['k']==k]; sc=[r for r in scene if r['domain']==d and r['k']==k]
            entry=dict(domain=d,k=k,n=len(rs),**{v:float(np.mean([r[v] for r in rs])) for v in ('nmse','psnr','ssim')},pooled_nmse=sum(r['error_energy'] for r in rs)/max(sum(r['centered_energy'] for r in rs),1e-15),**{v:float(np.mean([r[v] for r in er])) for v in ('effective_rank','participation_ratio','k95','variance8')})
            if sc:
                for v in ('clean_psnr','clean_ssim','rgb_psnr','rgb_ssim','uncompressed_rgb_psnr','rgb_penalty'):
                    if v in sc[0]: entry[v]=float(np.mean([r[v] for r in sc]))
            summaries.append(entry)
    write(out/'summary.csv',summaries)
    # Paired image bootstrap for the simulated contrast (conditional on fitted fold bases).
    rng=np.random.default_rng(seed); contrasts=[]
    for k in K:
      for ref,d in [('rgb','simulated'),('rgb','gaussian'),('gaussian','simulated')]:
            aa={r['sample']:r for r in rows if r['domain']==ref and r['k']==k}
            bb={r['sample']:r for r in rows if r['domain']==d and r['k']==k}
            if not aa or set(aa)!=set(bb): continue
            for metric in ('nmse','psnr','ssim'):
                diff=np.array([bb[i][metric]-aa[i][metric] for i in sorted(aa)]); means=diff[rng.integers(0,len(diff),size=(B,len(diff)))].mean(1)
                contrasts.append(dict(domain=d,reference=ref,k=k,metric=metric,mean_difference=float(diff.mean()),ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975))))
    write(out/'paired_contrasts.csv',contrasts)
    plt.rcParams.update({'font.family':'STIXGeneral','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.6,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(7,2.05))
    for d in domains:
        c,ls=STYLE[d]; kw=dict(color=c,linestyle=ls,lw=1.15,label=LABELS[d]); ss=[r for r in spec if r['domain']==d]; ee=[r for r in eigs if r['domain']==d]; rr=[r for r in summaries if r['domain']==d]
        ax[0].plot((np.arange(32)+.5)*np.sqrt(.5)/32,np.maximum(1e-10,np.mean([[r[f'b{j}'] for j in range(32)] for r in ss],0)),**kw)
        ax[1].plot(np.arange(1,49),100*np.mean([[r[f'v{k}'] for k in range(1,49)] for r in ee],0),**kw)
        ax[2].plot(K[:-1],[max(r['pooled_nmse'],1e-12) for r in rr if r['k']!=48],marker='o',ms=2,**kw)
    ax[0].set(xlabel='Spatial frequency (cycles/pixel)',ylabel='Energy fraction',yscale='log'); ax[1].set(xlabel='Retained components',ylabel='Explained variance (%)'); ax[2].set(xlabel='Retained components',ylabel='Held-out normalized MSE',yscale='log');
    for i,t in enumerate(('(a) Spectrum','(b) Training PCA','(c) Held-out approximation')): ax[i].set_title(t,fontsize=8)
    for q in ax[1:]: q.axvline(8,color='.7',ls=':',lw=.7); q.set_xticks([2,8,16,24,48] if q is ax[1] else [2,8,16,24])
    handles,labels=ax[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1)); fig.tight_layout(rect=(0,0,1,.79),pad=.6,w_pad=1.1)
    for ext in ('pdf','png'): fig.savefig(out/f'fig_representation.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)
    if scene:
        fig,ax=plt.subplots(1,2,figsize=(7,2.05))
        for d in domains:
            rr=[r for r in summaries if r['domain']==d and 'clean_ssim' in r]; c,ls=STYLE[d]
            if not rr: continue
            ax[0].plot([r['k'] for r in rr],[r['clean_ssim'] for r in rr],label=LABELS[d],color=c,ls=ls,marker='o',ms=2)
            if 'rgb_psnr' in rr[0]:
                ax[1].plot([r['k'] for r in rr],[r['rgb_psnr'] for r in rr],label=LABELS[d],color=c,ls=ls,marker='o',ms=2)
                if d=='simulated': ax[1].axhline(rr[0]['uncompressed_rgb_psnr'],color=c,ls=':',lw=.8,label='Uncompressed lensless reference')
        ax[0].set(xlabel='Retained components',ylabel='SSIM vs uncompressed output'); ax[1].set(xlabel='Retained components',ylabel='PSNR vs original RGB (dB)')
        for q in ax: q.axvline(8,color='.7',ls=':',lw=.7); q.legend(frameon=False,fontsize=7)
        fig.tight_layout(pad=.6)
        for ext in ('pdf','png'): fig.savefig(out/f'fig_scene_utility.{ext}',dpi=600,bbox_inches='tight')
        plt.close(fig)
    r8=[r for r in summaries if r['k']==8]; lines=[r'\begin{table}[t]',r'\centering',r'\caption{Representation compactness at eight of 48 patch components. Fold-mean training statistics and pooled held-out NMSE.}',r'\label{tab:compactness}',r'\small',r'\begin{tabular}{lrrrr}',r'\toprule',r'Payload & $r_{\rm eff}$ & $k_{95}$ & $V_8$ (\%) & NMSE \\',r'\midrule']
    short={'rgb':'RGB','simulated':'Simulated','flatcam':'FlatCam','gaussian':'Gaussian','flatcam_proxy':'FlatCam proxy'}
    for r in r8: lines.append(f"{short[r['domain']]} & {r['effective_rank']:.2f} & {r['k95']:.1f} & {100*r['variance8']:.2f} & {r['pooled_nmse']:.4g} \\\\")
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}']); (out/'table_representation.tex').write_text('\n'.join(lines)+'\n')
    (out/'summary.json').write_text(json.dumps({'at_k8':r8,'paired_contrasts':contrasts},indent=2))

def main():
    a=options()
    if a.n<a.folds or a.folds<2 or a.bootstrap<1: raise ValueError('Invalid sample/fold/bootstrap count')
    a.output.mkdir(parents=True,exist_ok=False)
    x,y,manifest=paired(a.root,a.n,a.seed); f,ids,solve=physical(a)
    simids=[r['id'] for r in manifest]; sf=folds(simids,a.folds,a.seed); ff=folds(ids,a.folds,a.seed,True)
    rec=None; audit=[]; converter_hash=None; otf=[]
    if not a.skip_scene:
        import torch
        torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))
        lc=importlib.import_module(a.converter)
        converter_hash=hashlib.sha256(Path(lc.__file__).read_bytes()).hexdigest()
        def rec(v):
            t=torch.from_numpy(np.ascontiguousarray(v.transpose(2,0,1))).float()[None]
            with torch.inference_mode(): z=lc.partial_reconstruct_tensor_rev_V7_128(t)[0].cpu().numpy().transpose(1,2,0)
            return check(np.clip(z,0,1))
        if hasattr(lc,'_get_psf_fft'):
            power=np.abs(np.asarray(lc._get_psf_fft()['psf_fft']))**2
            if power.ndim==2:
                h,w=power.shape; radius=np.hypot(np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w)[None,:]); edges=np.linspace(0,np.sqrt(.5),33)
                sums=np.histogram(radius,bins=edges,weights=power/power.max())[0]; counts=np.histogram(radius,bins=edges)[0]
                otf=[dict(frequency=float((edges[i]+edges[i+1])/2),mean_relative_otf_power=float(sums[i]/max(counts[i],1))) for i in range(32)]
        if hasattr(lc,'convert_image_to_lensless_full'):
            for r,m in zip(manifest,y):
                with Image.open(r['rgb']) as im: z=np.asarray(lc.convert_image_to_lensless_full(im.convert('RGB')))
                h,w=z.shape[:2]; z=check(z[(h-SIZE)//2:(h+SIZE)//2,(w-SIZE)//2:(w+SIZE)//2]/255.)
                audit.append(dict(sample=r['id'],cached_vs_regenerated_mae=float(np.mean(abs(z-m)))))
    if audit:
        avg=float(np.mean([r['cached_vs_regenerated_mae'] for r in audit])); print(f'Cached vs regenerated mean MAE: {avg:.6f}',flush=True)
        if avg>0.01: print('WARNING: cached measurements differ from regenerated samples; confirm calibration and preprocessing before interpreting scene results.',flush=True)
    write(a.output/'optical_transfer.csv',otf)
    meta=dict(n=a.n,seed=a.seed,folds=a.folds,simulated_pairs=manifest,flatcam_ids=ids,simulated_test_folds=[[simids[i] for i in te] for _,te in sf],flatcam_test_folds=[[ids[i] for i in te] for _,te in ff],calibration_sha256=hashlib.sha256(a.calib.read_bytes()).hexdigest(),converter=a.converter,converter_sha256=converter_hash,lambda_reg=a.lambda_reg,notes=['FlatCam has no paired original RGB ground truth. Reconstructed proxy (area-resized to 128 for PCA) is not ground truth. Scene consistency uses native solver output resolution.','PCA is fit on disjoint folds of the 50 analysis images; FlatCam splits by subject.','Native NMSE uses unbounded PCA reconstruction and training patch mean; PSNR/SSIM use clipped output.','Gaussian smoothness match uses only fitting fold; no guarantee of identical optical transfer.','Bootstrap intervals conditional on fitted PCA bases, paired by simulated image.','V7 reconstruction is nonlinear and uses 8-bit conversion; report as pipeline-specific utility.'])
    meta['cached_vs_regenerated_mean_mae']=float(np.mean([r['cached_vs_regenerated_mae'] for r in audit])) if audit else None
    (a.output/'manifest.json').write_text(json.dumps(meta,indent=2)); write(a.output/'measurement_audit.csv',audit)
    rows=[]; eigs=[]; spectra=[]; scene=[]; blur_rows=[]
    for name,v,split,keys,fn,ref in [('rgb',x,sf,simids,lambda z:z,x),('simulated',y,sf,simids,rec,x),('flatcam',f,ff,ids,solve,None)]:
        analyze(name,v,keys,split,rows,eigs,spectra,scene,None if a.skip_scene else fn,ref)
    analyze('gaussian',x,simids,sf,rows,eigs,spectra,scene,gaussian_target=y,blur_rows=blur_rows)
    if solve is not None:
        proxy=[]
        for v in f:
            z=solve(v); A,B=area(z.shape[0]),area(z.shape[1]); proxy.append(check(np.stack([A@z[:,:,j]@B.T for j in range(3)],-1)))
        analyze('flatcam_proxy',np.stack(proxy),ids,ff,rows,eigs,spectra,scene)
    for name,r in [('per_image',rows),('pca_spectrum',eigs),('spectral_energy',spectra),('scene_reconstruction',scene),('gaussian_matching',blur_rows)]: write(a.output/f'{name}.csv',r)
    aggregate(rows,eigs,spectra,scene,a.output,a.seed,a.bootstrap)
    print('Complete:',a.output,flush=True)

if __name__=='__main__': main()
