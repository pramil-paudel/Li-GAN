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
    p.add_argument('--secret-format', choices=['pair','measurement','tensor'], default='pair',
                   help='Original lensless contract: (measurement, clean calibrated scene); measurement = one-element tuple; tensor = bare measurement')
    p.add_argument('--cover-format', choices=['tensor','tuple'], default='tensor',
                   help='Cover batch contract; tuple includes an unused integer label')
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


def split_covers(root, seed):
    """Preserve the existing ImageNet cover partitions."""
    if root.name == 'train_cover':
        root = root.parent
    extensions = {'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}
    splits = {}
    for split, folder in (('train','train_cover'),
                          ('val','validation_cover'), ('test','test_cover')):
        source = root / folder
        if not source.is_dir():
            raise FileNotFoundError(f'Missing cover directory: {source}')
        pool = sorted({p.resolve() for p in source.rglob('*')
                       if p.is_file() and p.suffix.lower() in extensions})
        if not pool:
            raise ValueError(f'No supported cover images in {source}')
        splits[split] = pool
        print(f'Cover split {split}: {source}; {len(pool)} images', flush=True)
    for x, y in (('train','val'), ('train','test'), ('val','test')):
        if set(splits[x]) & set(splits[y]):
            raise ValueError(f'Overlapping cover paths: {x} and {y}')
    return splits


class Pairs(Dataset):
    def __init__(self, covers, secrets, seed, training=False):
        self.covers=list(covers); self.secrets=list(secrets); self.seed=seed; self.training=training
        if not self.covers or not self.secrets: raise ValueError('Empty cover or secret split')
        self.set_epoch(0)
    def set_epoch(self, epoch):
        rng=random.Random(self.seed+epoch if self.training else self.seed)
        self.order=list(range(len(self.covers))); rng.shuffle(self.order)
        # Cycle only within the same cover split when more captures than covers.
    def __len__(self): return len(self.secrets)
    def __getitem__(self,i):
        return self.cover(i), self.secret(i)
    def cover(self,i):
        p=self.covers[self.order[i%len(self.order)]]
        with Image.open(p) as im:
            im=im.convert('RGB').resize((128,128),Image.Resampling.BICUBIC)
            x=np.array(im,dtype=np.float32)/255
        return torch.from_numpy(x).permute(2,0,1)
    def secret(self,i):
        y=np.load(self.secrets[i],allow_pickle=False).astype(np.float32)
        if y.shape!=(128,128,3): raise ValueError(f'Bad secret shape {y.shape}')
        return torch.from_numpy(y).permute(2,0,1)


class Stream(Dataset):
    """FlatCam-only streams for the original zipped training loop."""
    def __init__(self, pairs, side, a, inverse=None):
        self.pairs, self.side = pairs, side
        self.secret_format, self.cover_format = a.secret_format, a.cover_format
        self.inverse = inverse
        self.indices = list(range(len(pairs)))
        self.reference_cache = a.cache / 'clean_scene128_v1' / f'{a.lambda_reg:.12g}'
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        idx = self.indices[i]
        if self.side == 0:
            x = self.pairs.cover(idx)
            return (x, 0) if self.cover_format == 'tuple' else x
        y = self.pairs.secret(idx)
        if self.secret_format == 'tensor': return y
        if self.secret_format == 'measurement': return (y,)
        # The old lensless loader exposes (measurement, scene). Supply a real
        # calibrated clean reconstruction, never a simulated ImageNet secret.
        src = self.pairs.secrets[idx]
        dst = self.reference_cache / src.relative_to(self.reference_cache.parent.parent)
        if dst.exists():
            scene = torch.from_numpy(np.load(dst, allow_pickle=False))
        else:
            with torch.no_grad():
                scene = self.inverse(y[None])
                scene = torch.nn.functional.interpolate(scene, size=(128,128), mode='area')[0].contiguous()
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + f'.{os.getpid()}.tmp.npy')
            np.save(tmp, scene.numpy()); os.replace(tmp, dst)
        return y, scene


def forward(H,R,x,y,bits):
    # Evaluation only; the original training routine owns all loss computation.
    x=x*2-1; y=y*2-1
    s=H(x,y).clamp(-1,1)
    if bits:
        s=((s+1)*127.5).round()/127.5-1
    r=R(s)
    if isinstance(r,(tuple,list)): r=r[0]
    return x,y,s,r,None


def psnr_each(x,y):
    return -10*torch.log10((x-y).square().flatten(1).mean(1).clamp_min(1e-12))


class CalibratedInverse(torch.nn.Module):
    """Batched equivalent of the verified pilot solver, using fixed SVD factors."""
    def __init__(self,c,A,B,lmbd):
        super().__init__()
        for i,k in enumerate(('r','gb','gr','b')):
            P=A@c['P1'+k]; Q=B@c['Q1'+k]; P-=P.mean(0); Q-=Q.mean(0)
            u,s,vt=np.linalg.svd(P,full_matrices=False)
            v,t,wt=np.linalg.svd(Q,full_matrices=False)
            st=s[:,None]*t[None,:]
            for name,value in [('u',u),('v',v),('vt',vt),('wt',wt),('gain',st/(st**2+lmbd))]:
                self.register_buffer(f'{name}{i}',torch.from_numpy(value.astype(np.float32)))

    def forward(self,y):
        out=[]
        for i,ch in enumerate((0,1,1,2)):
            u,v,vt,wt,gain=(getattr(self,f'{name}{i}') for name in ('u','v','vt','wt','gain'))
            z=y[:,ch]
            z=z-z.mean(-2,keepdim=True)-z.mean(-1,keepdim=True)+z.mean((-2,-1),keepdim=True)
            out.append(vt.T@((u.T@z@v)*gain)@wt)
        b=torch.stack(out,dim=1).clamp_min(0)
        rgb=torch.stack((b[:,0],(b[:,1]+b[:,2])/2,b[:,3]),dim=1)
        lo=rgb.amin((1,2,3),keepdim=True); hi=rgb.amax((1,2,3),keepdim=True)
        return (rgb-lo)/(hi-lo).clamp_min(1e-12)


def balanced_visual_indices(dataset, count):
    by_subject={}
    # Cache preserves the capture's original relative subject folder. The
    # manifest stores original paths; use its subject order for grouping.
    for i,subject in enumerate(dataset.subject_ids):
        by_subject.setdefault(subject,[]).append(i)
    rng=random.Random(dataset.seed+99)
    for ids in by_subject.values(): rng.shuffle(ids)
    selected=[]
    while len(selected)<count and any(by_subject.values()):
        for ids in by_subject.values():
            if ids and len(selected)<count: selected.append(ids.pop())
    return set(selected)


def save_panels(folder,tag,panels):
    fig,axes=plt.subplots(2,3,figsize=(9,6))
    for ax,(title,img) in zip(axes.flat,panels):
        ax.imshow(img.detach().cpu().permute(1,2,0).numpy().clip(0,1));ax.set_title(title);ax.axis('off')
    fig.tight_layout();fig.savefig(folder/f'{tag}.png',dpi=120);plt.close(fig)


@torch.no_grad()
def evaluate(H,R,loader,device,a,solve,folder,tag):
    H.eval();R.eval(); H.storage_bits=None; H.hard_forward=True; sums=np.zeros(3); n=0
    selected=balanced_visual_indices(loader.dataset,a.visuals)
    # Evaluate the entire validation set at the intended deployment precision.
    for x,y in loader:
        x=x.to(device);y=y.to(device)
        xx,yy,s,r,_=forward(H,R,x,y,8)
        c=(xx+1)/2; t=(yy+1)/2; z=(s+1)/2; m=((r+1)/2).clamp(0,1)
        clean=solve(t); recovered=solve(m)
        sums += [psnr_each(c,z).sum().item(),psnr_each(t,m).sum().item(),psnr_each(clean,recovered).sum().item()]
        for j in range(len(x)):
            if n+j in selected:
                save_panels(folder,f'{tag}_{n+j:05d}',[('Cover',c[j]),('Container',z[j]),('True measurement',t[j]),('Recovered measurement',m[j]),('Clean scene',clean[j]),('Recovered scene',recovered[j])])
        n+=len(x)
    return tuple(float(v/n) for v in sums)


def png_roundtrip(x):
    """Exact PNG encode/decode of [0,1] RGB tensor, not just rounding."""
    images=[]
    for img in x:
        u8=(img.detach().cpu().permute(1,2,0).numpy().clip(0,1)*255).round().astype(np.uint8)
        buf=io.BytesIO();Image.fromarray(u8).save(buf,format='PNG');buf.seek(0)
        with Image.open(buf) as png: images.append(np.array(png.convert('RGB'),dtype=np.float32)/255)
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2).to(x.device)


@torch.no_grad()
def final_test(H,R,loader,device,a,solve,folder,c,raw_paths):
    """Held-out subjects, float and PNG, per-image and mean PSNR/SSIM/LPIPS."""
    import lpips
    from skimage.metrics import structural_similarity
    from pilot_flatcam_hnet_rnet import load_bayer,full
    perceptual=lpips.LPIPS(net='alex').to(device).eval()
    H.eval();R.eval();H.storage_bits=None;H.hard_forward=True;selected=balanced_visual_indices(loader.dataset,a.visuals)
    metrics=['cover','measurement','scene_vs_clean_resize']
    if a.test_full_reference: metrics.append('scene_vs_full')
    fields=[f'{g}_{m}' for g in metrics for m in ('psnr','ssim','lpips')]
    def measure(x,y):
        ps=psnr_each(x,y).cpu().numpy()
        xa=x.cpu().permute(0,2,3,1).numpy();ya=y.cpu().permute(0,2,3,1).numpy()
        ss=np.array([structural_similarity(i,j,data_range=1.,channel_axis=-1) for i,j in zip(xa,ya)])
        lp=perceptual(x*2-1,y*2-1).flatten(1).mean(1).cpu().numpy()
        return np.stack((ps,ss,lp),axis=1)
    totals={k:[] for k in ('float','8bit')};per_subject={k:{} for k in totals};n=0
    with (a.output/'test_per_image.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['subject','capture','storage',*fields])
        for x,y in loader:
            x=x.to(device);y=y.to(device);clean=solve(y)
            z=((H(x*2-1,y*2-1).clamp(-1,1)+1)/2)
            if a.test_full_reference:
                ref=torch.from_numpy(np.stack([full(c,load_bayer(p,c),a.lambda_reg) for p in raw_paths[n:n+len(x)]])).permute(0,3,1,2).to(device)
            for storage,container in [('float',z),('8bit',png_roundtrip(z))]:
                r=R(container*2-1);r=r[0] if isinstance(r,(tuple,list)) else r
                r=((r+1)/2).clamp(0,1);scene=solve(r)
                groups=[measure(x,container),measure(y,r),measure(clean,scene)]
                if a.test_full_reference: groups.append(measure(ref,scene))
                vals=np.concatenate(groups,axis=1);totals[storage].extend(vals.tolist())
                for j,row in enumerate(vals):
                    subject=loader.dataset.subject_ids[n+j]
                    per_subject[storage].setdefault(subject,[]).append(row.tolist())
                    writer.writerow([subject,str(raw_paths[n+j]),storage,*map(float,row)])
                    if n+j in selected:
                        save_panels(folder,f'test_{storage}_{n+j:05d}',[('Cover',x[j]),('Container',container[j]),('True measurement',y[j]),('Recovered measurement',r[j]),('Clean scene',clean[j]),('Recovered scene',scene[j])])
            n+=len(x);f.flush()
            if n%100<len(x): print(f'Test {n}/{len(loader.dataset)}',flush=True)
    summary={}
    for storage,rows in totals.items():
        x=np.asarray(rows); macro=np.mean([np.mean(v,axis=0) for v in per_subject[storage].values()],axis=0)
        summary[storage]={'n':len(rows),'subjects':len(per_subject[storage]),'mean':dict(zip(fields,x.mean(0).tolist())), 'std':dict(zip(fields,x.std(0,ddof=1).tolist())), 'subject_macro_mean':dict(zip(fields,macro.tolist()))}
    (a.output/'test_metrics.json').write_text(json.dumps(summary,indent=2))
    print('TEST:',json.dumps(summary,indent=2),flush=True)


def main():
    a=args_parser()
    if min(a.epochs,a.bs,a.visuals)<1 or a.warmup<0: raise ValueError('Invalid training settings')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    from pilot_flatcam_hnet_rnet import area
    c=loadmat(a.calib);h,w=map(int,c['cSize'].ravel());A,B=area(h),area(w)
    subjects,files=split_subjects(a)
    a.output.mkdir(parents=True,exist_ok=True)
    manifest={'seed':a.seed,'subjects':subjects,'captures':{s:[str(p.relative_to(a.captures)) for p in ps] for s,ps in files.items()}}
    mf=a.output/'split.json'
    if mf.exists() and json.loads(mf.read_text())!=manifest: raise RuntimeError('Split changed; use a new output directory')
    mf.write_text(json.dumps(manifest,indent=2))
    for s in files: print(f'{s}: {len(subjects[s])} subjects, {len(files[s])} captures',flush=True)
    cached=prepare(a,files,c,A,B)
    if a.prepare_only: return
    import run_stego_v3 as drv
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    H,R=drv.build_networks(device,'v3_global')
    H.storage_bits=a.storage_bits or None; H.hard_forward=True
    # Use the original driver optimizer configuration and original training losses.
    from stego_run_two import train_epoch as original_train_epoch
    from tensorboardX import SummaryWriter
    opt_H,opt_R,sched_H,sched_R=drv.build_optimizers(H,R,a.lr,optimizer='adamw',schedule='cosine',epochs=a.epochs)
    cover_splits=split_covers(a.covers,a.seed)
    cover_manifest={s:[str(p) for p in ps] for s,ps in cover_splits.items()}
    cover_mf=a.output/'cover_split.json'
    if cover_mf.exists() and json.loads(cover_mf.read_text())!=cover_manifest:
        raise RuntimeError('Cover split changed; use a new output directory')
    cover_mf.write_text(json.dumps(cover_manifest,indent=2))
    loaders={}
    for s in ('train','val','test'):
        covers=cover_splits[s]
        ds=Pairs(covers,cached[s],a.seed+{'train':0,'val':1,'test':2}[s],s=='train')
        ds.subject_ids=[p.relative_to(a.captures).parts[0] for p in files[s]]
        loaders[s]=DataLoader(ds,batch_size=a.bs,shuffle=s=='train',num_workers=a.workers,pin_memory=device.type=='cuda')
        print(f'{s}: {len(covers)} covers, {len(ds)} pairs',flush=True)
    solve=CalibratedInverse(c,A,B,a.lambda_reg).to(device).eval()
    ck=a.output/'checkPoints'; ck.mkdir(exist_ok=True); vis=a.output/'visuals';vis.mkdir(exist_ok=True)
    # Do not construct the legacy simulated-secret datasets at all.
    pairs=loaders['train'].dataset
    cpu_inverse=CalibratedInverse(c,A,B,a.lambda_reg).eval() if a.secret_format=='pair' else None
    streams=[Stream(pairs,i,a,cpu_inverse if i==1 else None) for i in range(2)]
    train_loaders=tuple(DataLoader(d,batch_size=a.bs,shuffle=False,num_workers=a.workers,
                         pin_memory=device.type=='cuda',drop_last=False) for d in streams)
    print(f'[FlatCam] Training uses {len(pairs)} real measurements, {len(train_loaders[0])} batches; no simulated secrets.',flush=True)
    logs=a.output/'trainingLogs'; logs.mkdir(exist_ok=True)
    int_out=a.output/'output'/'int_output';int_out.mkdir(parents=True,exist_ok=True)
    gan_out=a.output/'output'/'gan_output';gan_out.mkdir(parents=True,exist_ok=True)
    opt=argparse.Namespace(niter=a.epochs,gan_niter=0,batchSize=a.bs,lr=a.lr,beta=a.beta,
        ngpu=1,debug=False,dataset=a.output.name,outPics=str(int_out),gan_outdir=str(gan_out),
        outckpts=str(ck),outlogs=str(logs),remark=a.output.name,hostname=socket.gethostname(),
        test='',workers=a.workers,gan_lr=drv.GAN_LR,gan_lambda_l1=drv.GAN_LAMBDA_L1,
        gan_perm_seed=drv.GAN_PERM_SEED,freq_loss=None,freq_weight=1.0,freq_active=False)
    state=ck/'last_training_state.pth'; start=0; best=-float('inf')
    if a.resume:
        st=torch.load(state,map_location=device);H.load_state_dict(st['H']);R.load_state_dict(st['R'])
        opt_H.load_state_dict(st['optimizerH']);opt_R.load_state_dict(st['optimizerR'])
        sched_H.load_state_dict(st['schedulerH']);sched_R.load_state_dict(st['schedulerR']);start=st['epoch']+1;best=st['best']
    elif state.exists(): raise FileExistsError('Existing run: use --resume or a new --output')
    csvpath=a.output/'metrics.csv'
    tb=SummaryWriter(log_dir=str(a.output/'tensorboard'))
    try:
        with csvpath.open('a' if a.resume else 'w',newline='') as f:
            writer=csv.writer(f)
            if not a.resume:writer.writerow(['epoch','train_total','train_loss_H','train_loss_R','val_cover_psnr','val_measurement_psnr','val_scene_psnr'])
            for e in range(start,a.epochs):
                pairs.set_epoch(e)
                order=list(range(len(pairs)));random.Random(a.seed+e).shuffle(order)
                for stream in streams: stream.indices=order
                H.storage_bits=a.storage_bits or None
                H.hard_forward=e>=a.warmup
                H.step_scale=1.0 if H.hard_forward else drv.V3_STEP_SCALE_START**(1.0-e/max(1,a.warmup-1))
                H.train();R.train()
                t_H,t_R,t_total=original_train_epoch(e,loaders=train_loaders,Hnet=H,Rnet=R,opt=opt,
                    device=device,logPath=str(logs/'training.log'),writer=tb,optimizerH=opt_H,optimizerR=opt_R)
                sched_H.step();sched_R.step()
                v=evaluate(H,R,loaders['val'],device,a,solve,vis,f'val_epoch_{e+1:03d}')
                writer.writerow([e+1,float(t_total),float(t_H),float(t_R),*v]);f.flush()
                print(f'VAL {e+1} (8bit): cover {v[0]:.3f}, measurement {v[1]:.3f}, scene {v[2]:.3f}',flush=True)
                if v[2]>best:
                    best=v[2];torch.save(H.state_dict(),ck/'netH.pth');torch.save(R.state_dict(),ck/'netR.pth')
                tmp=state.with_suffix('.tmp');torch.save(dict(H=H.state_dict(),R=R.state_dict(),optimizerH=opt_H.state_dict(),optimizerR=opt_R.state_dict(),schedulerH=sched_H.state_dict(),schedulerR=sched_R.state_dict(),epoch=e,best=best),tmp);os.replace(tmp,state)
    finally:
        tb.close()
    H.load_state_dict(torch.load(ck/'netH.pth',map_location=device));R.load_state_dict(torch.load(ck/'netR.pth',map_location=device))
    final_test(H,R,loaders['test'],device,a,solve,vis,c,files['test'])

if __name__=='__main__': main()
