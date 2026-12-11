#!/usr/bin/env python3
"""Held-out float/PNG evaluation for RGB controls and architecture ablations."""
import argparse,json
from pathlib import Path
import torch, lpips
from stego_run_two import load_folders, to_01
from run_diffhide_experiments import build_experiment_networks, load_state
from evaluate_v3 import metrics, png_roundtrip, summarize, write_csv, converter, reconstruct, hash_file

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--max-images',type=int,default=500)
    p.add_argument('--bs',type=int,default=4)
    a=p.parse_args()
    if a.bs<1 or a.max_images<1: p.error('positive counts required')
    root=a.run_dir
    if not (root/'DONE').is_file(): raise RuntimeError('Use a completed run, not a moving checkpoint')
    cfg=json.loads((root/'config.json').read_text()); mode=cfg.get('secret_mode','lensless')
    variant=cfg['variant']; abl=cfg.get('ablation','full'); bits=cfg['storage_bits']
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    H,R=build_experiment_networks(device,variant,bits,abl)
    ck=root/'checkPoints'; load_state(H,ck/'netH.pth'); load_state(R,ck/'netR.pth')
    H.eval(); R.eval(); H.hard_forward=True
    lp=lpips.LPIPS(net='alex',verbose=False).to(device).eval()
    lc=converter() if mode=='lensless' else None
    c_loader,s_loader=load_folders(cfg['data'],a.bs,0,secret_mode=mode)[4:6]
    c_ds,s_ds=c_loader.dataset,s_loader.dataset
    if len(c_ds.dataset)!=len(s_ds.dataset): raise ValueError('Unequal original cover and secret counts')
    a.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(cfg.get('seed',42))
    rows=[]; manifest=[]; n=0
    for cb,sb in zip(c_loader,s_loader):
        c=(cb[0] if isinstance(cb,(tuple,list)) else cb).to(device).clamp(0,1); y=sb[0].to(device).clamp(0,1); x=sb[1].clamp(0,1)
        k=min(len(c),a.max_images-n); c,y,x=c[:k],y[:k],x[:k]
        if not k: break
        if c.shape!=y.shape or c.shape[-2:]!=(128,128): raise ValueError('Unexpected input shape')
        raw=H(c*2-1,y*2-1).clamp(-1,1)
        if lc is not None: ref=metrics(reconstruct(lc,y),x,lp,device)
        for i in range(k):
            j=n+i; ci=c_ds.indices[j]; si=s_ds.indices[j]; sd=s_ds.dataset
            secret=sd.files[si] if mode=='rgb' else sd.npy_files[si]
            rgb=secret if mode=='rgb' else sd.gt_map[str(Path(secret).relative_to(sd.lensless_root).with_suffix(''))]
            manifest.append(dict(sample=j,cover=str(c_ds.dataset.samples[ci][0]),secret=str(secret),rgb_source=str(rgb)))
        for condition,z in [('float' if not bits else 'native',raw),('8bit',png_roundtrip(raw))]:
            rev=R(z); rev=rev[0] if isinstance(rev,tuple) else rev
            yhat=to_01(rev); cs=metrics(to_01(z),c,lp,device); ys=metrics(yhat,y,lp,device)
            if lc is not None: xs=metrics(reconstruct(lc,yhat),x,lp,device)
            for i in range(k):
                row=dict(container=condition,sample=n+i)
                for prefix,arr in [('cover',cs),('secret',ys)]:
                    row.update({prefix+'_'+m:float(arr[i,j]) for j,m in enumerate(('psnr','ssim','lpips'))})
                if lc is not None:
                    row.update({'scene_'+m:float(xs[i,j]) for j,m in enumerate(('psnr','ssim','lpips'))})
                    row['reconstruction_penalty']=float(ref[i,0]-xs[i,0])
                rows.append(row)
        n+=k
        if n>=a.max_images: break
    if not n: raise RuntimeError('No evaluation samples')
    write_csv(a.output/'per_image.csv',rows); write_csv(a.output/'manifest.csv',manifest)
    write_csv(a.output/'summary.csv',[dict(variant=variant,secret_mode=mode,ablation=abl,training_bits=bits or 0,**r) for r in summarize(rows,['container'])])
    (a.output/'metadata.json').write_text(json.dumps(dict(config=cfg,checkpoint=str(root),hashes={f:hash_file(ck/f) for f in ('netH.pth','netR.pth')},n=n,device=str(device),parameters_H=sum(p.numel() for p in H.parameters()),parameters_R=sum(p.numel() for p in R.parameters())),indent=2))
    print(a.output/'summary.csv')
if __name__=='__main__': main()
