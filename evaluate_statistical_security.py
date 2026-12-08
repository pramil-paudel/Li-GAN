#!/usr/bin/env python3
"""Empirical statistical concealment, not a proof of steganographic security.
Run from Li-GAN: python3 -u evaluate_statistical_security.py
Folder mode: --cover-dir PATH --container-dir PATH (matching RGB PNG names).
Requires numpy, scipy, matplotlib, Pillow; network mode uses the project driver.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import convolve
from scipy.spatial.distance import cdist, pdist
from scipy.special import rel_entr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS')
DATASETS={'imagenet':'IMAGENET_STEGO_SUBSET','div2k':'DIV2K_STEN','coco':'STEN_DATA_COCO_SUBSET'}
BASE='new_hiding_and_revealing_network_global_imagenet_lensless'
LABELS={'v3_global':'DiffHide-Global','v3':'DiffHide-Swin','trpsteg_v2':'TRPSteg-L'}
SPACES=['Pixel','HPF','DCT','FFT']
# Fixed bins, including all tails via clipping. All intensities in 8-bit steps.
EDGES={'Pixel':np.arange(-.5,256.5,1), 'HPF':np.sign(np.linspace(-1,1,257))*1020*np.abs(np.linspace(-1,1,257))**2,
       'DCT':2040*np.linspace(0,1,257)**3,'FFT':np.linspace(0,np.log1p(255*128),257)}
KERNEL=np.array([[0,-1,0],[-1,4,-1],[0,-1,0]],dtype=float)

def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=list(LABELS),default='v3_global')
    p.add_argument('--datasets',nargs='+',choices=list(DATASETS),default=['imagenet'])
    p.add_argument('--data-root',type=Path,default=DATA)
    p.add_argument('--ckpt-dir',type=Path)
    p.add_argument('--storage-bits',type=int,choices=[0,8],default=0)
    p.add_argument('--output',type=Path,default=ROOT/'results/statistical_security')
    p.add_argument('--cover-dir',type=Path); p.add_argument('--container-dir',type=Path)
    p.add_argument('--max-images',type=int,default=500); p.add_argument('--bs',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--seed',type=int,default=42); p.add_argument('--bootstrap',type=int,default=500)
    a=p.parse_args()
    if bool(a.cover_dir)!=bool(a.container_dir): p.error('Supply both folder paths')
    if min(a.max_images,a.bs,a.bootstrap)<1: p.error('Counts must be positive')
    return a

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def read_png(p):
    with Image.open(p) as im:
        if im.format!='PNG' or im.mode!='RGB' or im.size!=(128,128):
            raise ValueError(f'Expected RGB 128x128 PNG: {p}')
        return np.array(im)

def save_png(p,im):
    Image.fromarray(im).save(p,format='PNG'); return read_png(p)

def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def folder_pairs(a):
    def files(p): return {x.name:x for x in p.iterdir() if x.suffix.lower()=='.png'}
    c,s=files(a.cover_dir),files(a.container_dir)
    if c.keys()!=s.keys(): raise ValueError('Cover and container PNG filenames must match exactly')
    for name in sorted(c)[:a.max_images]:
        yield read_png(c[name]),read_png(s[name]),{'cover':str(c[name]),'container':str(s[name]),'measurement':'','measurement_psnr_db':''}

def network_pairs(a,ds,out,H,R,device):
    import torch
    from stego_run_two import load_folders
    c_loader,s_loader=load_folders(str(a.data_root/DATASETS[ds]),a.bs,0,secret_mode='lensless')[4:6]
    c_ds,s_ds=c_loader.dataset,s_loader.dataset
    if len(c_ds.dataset)!=len(s_ds.dataset): raise ValueError('Unequal source test counts')
    if len(c_ds)!=len(s_ds): raise ValueError('Unequal paired test counts')
    cp,sp=out/'png/cover',out/'png/stego'; cp.mkdir(parents=True); sp.mkdir(parents=True)
    n=0
    with torch.inference_mode():
        for cb,sb in zip(c_loader,s_loader):
            c,y=cb[0].to(device),sb[0].to(device)
            if c.shape!=y.shape or c.shape[1:]!=(3,128,128): raise ValueError('Unexpected input shapes')
            for t in (c,y):
                if not torch.isfinite(t).all() or t.min() < -1e-5 or t.max()>1.00001: raise ValueError('Expected finite [0,1] inputs')
            c,y=c.clamp(0,1),y.clamp(0,1)
            k=min(len(c),a.max_images-n); c,y=c[:k],y[:k]
            raw=H(c*2-1,y*2-1)
            if raw.shape!=c.shape or not torch.isfinite(raw).all(): raise ValueError('Invalid HNet output')
            def u8(t): return (t.clamp(0,1)*255).round().byte().permute(0,2,3,1).cpu().numpy()
            cu,su=u8(c),u8((raw+1)/2)
            reloaded=[]; covers=[]
            for i in range(k):
                name=f'{n+i:05d}.png'; covers.append(save_png(cp/name,cu[i])); reloaded.append(save_png(sp/name,su[i]))
            z=torch.from_numpy(np.stack(reloaded)).permute(0,3,1,2).to(device).float()/127.5-1
            pred=R(z); pred=pred[0] if isinstance(pred,tuple) else pred
            if pred.shape!=y.shape or not torch.isfinite(pred).all(): raise ValueError('Invalid RNet output')
            ps=-10*torch.log10((((pred+1)/2).clamp(0,1)-y).square().flatten(1).mean(1).clamp_min(1e-12))
            for i in range(k):
                j=n+i
                yield covers[i],reloaded[i],{'cover':str(c_ds.dataset.samples[c_ds.indices[j]][0]),'container':str(sp/f'{j:05d}.png'),'measurement':str(s_ds.dataset.npy_files[s_ds.indices[j]]),'measurement_psnr_db':float(ps[i])}
            n+=k
            if n%100==0 or n>=a.max_images: print(f'{ds}: {n} pairs',flush=True)
            if n>=a.max_images: break

def hist(x,edges):
    x=np.clip(x,edges[0],edges[-1]); h=np.histogram(x,bins=edges)[0].astype(float)
    return h/h.sum()

def blocks(x):
    # HWC, 8x8 spatial blocks, preserve channels.
    b=x.reshape(16,8,16,8,3).transpose(0,2,4,1,3)
    return dctn(b,axes=(-2,-1),norm='ortho')

def features(x):
    x=x.astype(float); hp=convolve(x,KERNEL[:,:,None],mode='reflect'); d=blocks(x)
    f=np.fft.fft2(x,axes=(0,1),norm='ortho'); fm=np.log1p(np.abs(f))
    h=np.stack([hist(x,EDGES['Pixel']),hist(hp,EDGES['HPF']),hist(np.abs(d),EDGES['DCT']),hist(fm,EDGES['FFT'])])
    # Compact multivariate vector: per-channel intensity and HPF moments,
    # per-frequency DCT magnitudes, and neighboring quantized HPF co-occurrences.
    vec=[]
    for ch in range(3):
        a=x[:,:,ch]; b=hp[:,:,ch]; q=np.clip(np.rint(b/4),-2,2).astype(int)+2
        vec.extend([a.mean(),a.std(),np.abs(b).mean(),b.std()])
        vec.extend(np.log1p(np.abs(d[:,:,ch]).mean(axis=(0,1))).ravel())
        vec.extend([fm[:,:,ch][mask].mean() for mask in BANDS])
        for u,v in ((q[:,:-1],q[:,1:]),(q[:-1,:],q[1:,:])):
            cnt=np.bincount((u*5+v).ravel(),minlength=25); vec.extend(cnt/cnt.sum())
    return h,np.array(vec),d

F=np.fft.fftfreq(128); RAD=np.hypot(F[:,None],F[None,:]) / np.sqrt(.5**2+.5**2)
BANDS=np.array([RAD<.15,(RAD>=.15)&(RAD<.45),RAD>=.45])
ZIG=sorted([(u,v) for u in range(8) for v in range(8)],key=lambda p:(sum(p),p[0] if sum(p)%2 else -p[0]))

def divergence(p,q):
    # Explicit tiny smoothing, common bin edges; units nats.
    p=(p+1e-12)/(p+1e-12).sum(axis=-1,keepdims=True); q=(q+1e-12)/(q+1e-12).sum(axis=-1,keepdims=True); m=(p+q)/2
    return np.sum(rel_entr(p,q),axis=-1), .5*np.sum(rel_entr(p,m)+rel_entr(q,m),axis=-1)

def kernel_mmd(c,s,n_bootstrap,seed):
    # Cover-fitted scale; floor prevents tiny-variance features dominating.
    scale=c.std(axis=0); floor=max(float(np.median(scale[scale>0]))*.01 if np.any(scale>0) else 1.,1e-8)
    scale=np.maximum(scale,floor); center=c.mean(axis=0); c=(c-center)/scale; s=(s-center)/scale
    dist=pdist(c,'sqeuclidean'); positive=dist[dist>0]; bw=float(np.median(positive)) if len(positive) else 1.
    z=np.concatenate([c,s]); K=np.exp(-cdist(z,z,'sqeuclidean')/(2*bw)); n=len(c)
    # Biased nonnegative MMD^2. No inferential permutation p-value:
    # cover-fitted preprocessing is asymmetric under swaps. Bootstrap is conditional
    # on this fixed feature transform and kernel.
    A=K[:n,:n]+K[n:,n:]-K[:n,n:]-K[n:,:n]
    val=max(0.,float(A.mean())); rng=np.random.default_rng(seed)
    # Descriptive paired bootstrap quantiles, not a calibrated confidence interval.
    weights=rng.multinomial(n,np.full(n,1/n),size=n_bootstrap)/n
    bs=np.einsum('bi,bi->b',weights@A,weights)
    # disjoint cover sets, same sample count as a matched stego subset, same kernel
    idx=rng.permutation(n); m=n//2; a,b=idx[:m],idx[m:2*m]
    def mm(i,j): return max(0.,float(K[np.ix_(i,i)].mean()+K[np.ix_(j,j)].mean()-2*K[np.ix_(i,j)].mean()))
    return val,np.quantile(bs,[.025,.975]).tolist(),mm(a,b),mm(a,a+n),bw,float(floor)

def style():
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'lines.linewidth':1.25,'pdf.fonttype':42,'savefig.dpi':600})

def save(fig,out,name):
    fig.tight_layout(pad=.7); fig.savefig(out/(name+'.pdf')); fig.savefig(out/(name+'.png'),dpi=600); plt.close(fig)

def plot(out,hc,hs,res,ds,energy,label):
    fig,axs=plt.subplots(1,3,figsize=(7,2.15))
    for i,ax in enumerate(axs):
        key=SPACES[i]; e=EDGES[key]; x=(e[:-1]+e[1:])/2
        ax.plot(x,hc[i]/np.diff(e),color='.45',ls='--',label='Cover'); ax.plot(x,hs[i]/np.diff(e),color='black',label=label)
        ax.set_xlabel(['Intensity (8-bit)','Laplacian response','|DCT coefficient|'][i]); ax.set_ylabel('Density'); ax.set_title(f'({chr(97+i)}) {key}',loc='left')
        if i==0: ax.legend(frameon=False)
        if i==1: ax.set_xlim(-128,128)
        if i==2: ax.set_xlim(0,128)
    save(fig,out,'fig_statistical_distributions')
    fig,axs=plt.subplots(1,3,figsize=(7,2.15))
    x=np.arange(-255,256); nz=np.flatnonzero(res>0); lim=max(4,int(np.max(np.abs(x[nz]))) if len(nz) else 4)
    axs[0].plot(x,res,color='black',drawstyle='steps-mid'); axs[0].set_xlim(-lim-.5,lim+.5); axs[0].set_xlabel('Stego − cover (8-bit steps)'); axs[0].set_ylabel('Probability'); axs[0].set_title('(a) Embedding residual',loc='left')
    axs[1].plot(np.arange(64),ds,color='black'); axs[1].set_xlabel('DCT zigzag index'); axs[1].set_ylabel('Mean absolute shift'); axs[1].set_title('(b) DCT shift',loc='left')
    axs[2].bar(['LF','MF','HF'],energy,color=['.85','.55','.25'],edgecolor='black',linewidth=.6); axs[2].set_ylim(0,105); axs[2].set_ylabel('Residual energy (%)'); axs[2].set_title('(c) Spectral energy',loc='left'); axs[2].grid(axis='y',alpha=.2)
    save(fig,out,'fig_embedding_characteristics')

def analyze(pairs,a,out,label):
    hc=[];hs=[];fc=[];fs=[];rows=[]; manifest=[]; residual=np.zeros(511); dct=np.zeros((8,8)); energy=np.zeros(3)
    for i,(c,s,m) in enumerate(pairs):
        ch,cv,cd=features(c); sh,sv,sd=features(s); hc.append(ch);hs.append(sh);fc.append(cv);fs.append(sv)
        r=s.astype(float)-c.astype(float); residual+=np.bincount((r.astype(int)+255).ravel(),minlength=511)
        dct+=np.abs(cd-sd).mean(axis=(0,1,2)); power=np.abs(np.fft.fft2(r,axes=(0,1),norm='ortho'))**2
        en=np.array([power[mask].sum() for mask in BANDS]); energy+=en
        rms=float(np.sqrt(np.mean(r*r))); kl,js=divergence(ch,sh)
        rows.append(dict(sample=i,residual_rms_steps=rms,changed_fraction=float(np.mean(r!=0)),cover_psnr_db=float(20*np.log10(255/max(rms,1e-10))),**{f'{k}_kl':float(v) for k,v in zip(SPACES,kl)},**{f'{k}_js':float(v) for k,v in zip(SPACES,js)}))
        manifest.append(dict(sample=i,**m))
    n=len(rows)
    if n<4: raise ValueError('Need at least four matched pairs')
    hc,hs,fc,fs=map(np.asarray,(hc,hs,fc,fs)); rng=np.random.default_rng(a.seed)
    hcm,hsm=hc.mean(0),hs.mean(0); kl,js=divergence(hcm,hsm)
    # Image-pair bootstrap, same index resampling for both distributions.
    bs=[]
    for _ in range(a.bootstrap):
        ix=rng.integers(n,size=n); bs.append(divergence(hc[ix].mean(0),hs[ix].mean(0)))
    ci=np.quantile(bs,[.025,.975],axis=0)
    # Matched-size control: independent disjoint covers vs paired stegos.
    ix=rng.permutation(n); m=n//2; i,j=ix[:m],ix[m:2*m]
    k0,j0=divergence(hc[i].mean(0),hc[j].mean(0)); k1,j1=divergence(hc[i].mean(0),hs[i].mean(0))
    table=[dict(feature=k,kl=float(kl[t]),kl_lo=float(ci[0,0,t]),kl_hi=float(ci[1,0,t]),js=float(js[t]),js_lo=float(ci[0,1,t]),js_hi=float(ci[1,1,t]),control_n=m,cover_cover_kl=float(k0[t]),matched_subset_kl=float(k1[t]),cover_cover_js=float(j0[t]),matched_subset_js=float(j1[t])) for t,k in enumerate(SPACES)]
    mm,mmci,mm0,mm1,bw,floor=kernel_mmd(fc,fs,a.bootstrap,a.seed)
    energy=100*energy/energy.sum() if energy.sum()>0 else energy
    summary=dict(n_pairs=n,mean_cover_psnr_db=float(np.mean([r['cover_psnr_db'] for r in rows])),mean_residual_rms_steps=float(np.mean([r['residual_rms_steps'] for r in rows])),mean_changed_fraction=float(np.mean([r['changed_fraction'] for r in rows])),mmd2=mm,mmd2_bootstrap_quantiles=mmci,mmd2_cover_cover=mm0,mmd2_matched_subset=mm1,control_n=m,mmd_kernel_squared_bandwidth=bw,mmd_scale_floor=floor,residual_energy_percent=dict(zip(['LF','MF','HF'],energy.tolist())),mean_measurement_psnr_db=float(np.mean([r['measurement_psnr_db'] for r in manifest])) if manifest[0]['measurement_psnr_db']!='' else None)
    csv_write(out/'per_image.csv',rows); csv_write(out/'manifest.csv',manifest); csv_write(out/'divergence.csv',table)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    np.savez_compressed(out/'features.npz',cover_hist=hc,stego_hist=hs,cover_features=fc,stego_features=fs,residual_hist=residual/residual.sum(),dct_shift=dct/n,energy_percent=energy,**{f'edges_{k}':v for k,v in EDGES.items()})
    plot(out,hcm,hsm,residual/residual.sum(),np.array([dct[u,v]/n for u,v in ZIG]),energy,label)
    print(json.dumps(summary,indent=2),flush=True)

def main():
    a=args_parse(); style(); label=LABELS[a.variant]; H=R=device=None; meta={}
    if not a.cover_dir:
        import torch
        import run_stego_v3 as drv
        device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
        ck=a.ckpt_dir or ROOT/'training'/(BASE+'__'+a.variant+('__qat8' if a.storage_bits else ''))/'checkPoints'
        for f in ('netH.pth','netR.pth'):
            if not (ck/f).is_file(): raise FileNotFoundError(ck/f)
        H,R=drv.build_networks(device,a.variant,a.storage_bits or None)
        drv.load_state(H,ck/'netH.pth'); drv.load_state(R,ck/'netR.pth'); H.eval(); R.eval(); H.hard_forward=True
        meta={'checkpoint':str(ck),'sha256':{f:sha(ck/f) for f in ('netH.pth','netR.pth')},'device':str(device),'storage_bits_training':a.storage_bits}
    for ds in (['folder'] if a.cover_dir else a.datasets):
        out=a.output/(a.variant+('__qat8' if a.storage_bits else ''))/ds; out.mkdir(parents=True,exist_ok=False)
        (out/'metadata.json').write_text(json.dumps(dict(meta,variant=a.variant,dataset=ds,max_images=a.max_images,seed=a.seed,bootstrap=a.bootstrap,mode='folder' if a.cover_dir else 'network',statistical_claim='empirical feature similarity only',mmd_bootstrap='descriptive quantiles of biased estimator; not a calibrated CI or hypothesis test',control='single seeded disjoint cover split, matched subset size; natural variation reference only',frequency_definition='radius normalized to diagonal Nyquist; LF<.15, MF<.45, HF otherwise'),indent=2))
        analyze(folder_pairs(a) if a.cover_dir else network_pairs(a,ds,out,H,R,device),a,out,label)
        print(f'Saved {out}',flush=True)
if __name__=='__main__': main()
