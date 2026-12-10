#!/usr/bin/env python3
"""Export matched COCO cover/stego PNG pairs using pretrained hiding networks only."""
import argparse, csv, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import run_stego_v3 as drv

ROOT=Path('/home/p522p287/scratch/CODE/Li-GAN')
COCO=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/STEN_DATA_COCO_SUBSET')
BASE='new_hiding_and_revealing_network_global_imagenet_lensless'
MODELS={'trpsteg_v2':'TRPSteg-L','v3':'DiffHide-Swin','v3_global':'DiffHide-Global'}
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.ppm','.pgm'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def u8(t):
    return (t.clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()

class Pairs(Dataset):
    def __init__(self, rows):
        self.rows=rows
        self.transform=transforms.Compose([transforms.Resize((128,128),interpolation=InterpolationMode.BICUBIC),transforms.ToTensor()])
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        c,s=self.rows[i]
        with Image.open(c) as im: cover=self.transform(im.convert('RGB'))
        arr=np.load(s,allow_pickle=False)
        y=torch.from_numpy(arr).float()
        if y.shape==(128,128,3): y=y.permute(2,0,1).contiguous()
        if y.shape!=(3,128,128) or not torch.isfinite(y).all(): raise ValueError(f'Invalid measurement: {s}, {y.shape}')
        if y.min() < -1e-5 or y.max()>1.00001: raise ValueError(f'Expected [0,1] measurement: {s}')
        return cover,y.clamp(0,1),i

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coco',type=Path,default=COCO); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train',type=int,default=5000); p.add_argument('--val',type=int,default=500); p.add_argument('--test',type=int,default=500)
    p.add_argument('--bs',type=int,default=4); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--variants',nargs='+',choices=list(MODELS),default=list(MODELS))
    for v in MODELS: p.add_argument('--ckpt-'+v.replace('_','-'),type=Path,default=ROOT/'training'/f'{BASE}__{v}'/'checkPoints'/'netH.pth')
    a=p.parse_args()
    if min(a.train,a.test,a.bs)<1 or min(a.val,a.workers)<0 or len(set(a.variants))!=len(a.variants): p.error('Invalid counts or duplicate model')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required for this export')
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device=torch.device('cuda:0')
    splits={}; seen_cover=set(); seen_payload=set()
    for split,n in [('train',a.train),('validation',a.val),('test',a.test)]:
        if not n: continue
        cd=a.coco/f'{split}_cover'; sd=a.coco/f'{split}_secret_lensless'
        covers=sorted(x for x in cd.rglob('*') if x.is_file() and x.suffix.lower() in EXT)
        secrets=sorted(sd.rglob('*.npy'))
        if min(len(covers),len(secrets))<n: raise ValueError(f'{split}: need {n}, found {len(covers)} covers / {len(secrets)} measurements')
        # Match the existing sorted-index pairing convention, then select a seeded subset.
        indices=random.Random(a.seed+len(splits)).sample(range(min(len(covers),len(secrets))),n)
        rows=[(covers[i],secrets[i]) for i in indices]
        # Check exact file duplication across splits (not near-duplicates).
        ch={sha(c) for c,s in rows}; sh={sha(s) for c,s in rows}
        if len(ch)!=n or len(sh)!=n or ch&seen_cover or sh&seen_payload: raise ValueError(f'Duplicate cover/payload file in or across {split} split')
        seen_cover.update(ch); seen_payload.update(sh); splits[split]=rows
    ckpts={v:getattr(a,'ckpt_'+v) for v in a.variants}
    for v,ck in ckpts.items():
        if not ck.is_file(): raise FileNotFoundError(ck)
    a.output.mkdir(parents=True,exist_ok=False)
    meta=dict(seed=a.seed,device=torch.cuda.get_device_name(0),counts={s:len(r) for s,r in splits.items()},models={v:{'label':MODELS[v],'checkpoint':str(ck),'sha256':sha(ck)} for v,ck in ckpts.items()},format='RGB PNG uint8',size=128,normalization='[0,1] to [-1,1]',pairing='sorted index, seeded selection within original COCO splits')
    (a.output/'metadata.json').write_text(json.dumps(meta,indent=2))
    with (a.output/'manifest.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['split','filename','source_cover','source_measurement'])
        for split,rows in splits.items():
            for i,(c,s) in enumerate(rows): w.writerow([split,f'{i:06d}.png',str(c),str(s)])
    decoded_seen=set()
    for v in a.variants:
        print(f'Loading {MODELS[v]}: {ckpts[v]}',flush=True)
        H,R=drv.build_networks(device,v,None); drv.load_state(H,ckpts[v]); H.eval(); del R
        for split,rows in splits.items():
            dest=a.output/MODELS[v]/split
            (dest/'cover').mkdir(parents=True); (dest/'stego').mkdir()
            loader=DataLoader(Pairs(rows),batch_size=a.bs,num_workers=a.workers,shuffle=False,pin_memory=True)
            with torch.inference_mode():
                for c,y,ids in loader:
                    out=H(c.to(device)*2-1,y.to(device)*2-1)
                    if out.shape!=c.shape or not torch.isfinite(out).all(): raise RuntimeError(f'Invalid H output: {v} {split}')
                    ca=u8(c); sa=u8((out+1)/2)
                    for j,i in enumerate(ids.tolist()):
                        name=f'{i:06d}.png'
                        if v==a.variants[0]:
                            h=hashlib.sha256(ca[j].tobytes()).hexdigest()
                            if h in decoded_seen: raise ValueError(f'Duplicate resized cover: {split}/{name}')
                            decoded_seen.add(h)
                        Image.fromarray(ca[j]).save(dest/'cover'/name)
                        Image.fromarray(sa[j]).save(dest/'stego'/name)
                    if (ids[-1].item()+1)%100==0 or ids[-1].item()+1==len(rows): print(f'{MODELS[v]} {split}: {ids[-1].item()+1}/{len(rows)}',flush=True)
            assert len(list((dest/'cover').glob('*.png')))==len(rows)==len(list((dest/'stego').glob('*.png')))
        del H; torch.cuda.empty_cache()
    (a.output/'COMPLETE').write_text('All requested pairs exported successfully.\n')
    print(f'Completed: {a.output}',flush=True)
if __name__=='__main__': main()
