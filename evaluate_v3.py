#!/usr/bin/env python3
"""Evaluate three simulated-data architectures using identical storage and reconstruction.
Defaults to selected Global checkpoint on all three datasets. No PSF mismatch or steganalysis training.
"""
import argparse, csv, io, json, importlib, hashlib, os
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pytorch_msssim import ssim
import lpips
import run_stego_v3 as drv
from stego_run_two import load_folders, to_01
from hiding_reveal_v2 import phase_statistics, band_split
# Edit these settings to evaluate a different trained model with no CLI arguments.
PROJECT_ROOT = Path("/home/p522p287/scratch/CODE/Li-GAN")
DATA_ROOT = Path("/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS")
SELECTED_VARIANT = "v3_global"
SELECTED_RUN_DIR = PROJECT_ROOT / "training/new_hiding_and_revealing_network_global_imagenet_lensless__v3_global"
COCO_ROOT = str(DATA_ROOT / "STEN_DATA_COCO_SUBSET")



DISTORTIONS = ["float","16bit","8bit","jpeg95","jpeg90","jpeg75","noise1","noise2"]

def png_roundtrip(c):
    u8=((c.clamp(-1,1)+1)*127.5).round().byte().permute(0,2,3,1).cpu().numpy()
    result=[]
    for im in u8:
        buf=io.BytesIO(); Image.fromarray(im).save(buf,format="PNG"); buf.seek(0)
        with Image.open(buf) as img: result.append(np.array(img.convert("RGB")))
    return torch.from_numpy(np.stack(result)).permute(0,3,1,2).to(c.device).float()/127.5-1

def quantize(c, bits):
    L = 2 ** bits - 1
    return torch.round((c.clamp(-1, 1) + 1) * L / 2) * 2 / L - 1


def jpeg(c, quality):
    from PIL import Image
    out = []
    u8 = ((c.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for im in u8:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(np.asarray(Image.open(buf).convert("RGB")))
    t = torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().to(c.device)
    return t / 127.5 - 1


def distort(c, name, gen):
    if name == "float":
        return c
    if name == "16bit":
        return quantize(c, 16)
    if name == "8bit":
        return png_roundtrip(c)
    if name.startswith("jpeg"):
        return jpeg(c, int(name[4:]))
    if name.startswith("noise"):
        sigma = float(name[5:]) / 127.5                 # 8-bit units -> [-1, 1]
        n = torch.randn(c.shape, generator=gen, device="cpu").to(c.device) * sigma
        return quantize(c + n, 8)
    raise ValueError(name)



def converter():
    for name in ("lensless.lenslessThree","LenslessConverterThree","lenslessThree"):
        try: return importlib.import_module(name)
        except ImportError: continue
    raise ImportError("Missing lensless converter")

def reconstruct(lc, m):
    return lc.partial_reconstruct_tensor_rev_V7_128(m.cpu()).cpu().clamp(0,1)

def metrics(a,b,lp,device):
    a,b=a.to(device).float().clamp(0,1),b.to(device).float().clamp(0,1)
    if a.shape!=b.shape: raise ValueError(f"Metric shape mismatch: {a.shape} vs {b.shape}")
    ps=-10*torch.log10((a-b).square().flatten(1).mean(1)+1e-10)
    ss=ssim(a,b,data_range=1.,size_average=False)
    ls=lp(a*2-1,b*2-1).flatten(1).mean(1)
    return torch.stack([ps,ss,ls],1).cpu().numpy()

def hash_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def write_csv(path,rows):
    if not rows: return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def summarize(rows,keys):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for k,rs in groups.items():
        row=dict(zip(keys,k)); row["n"]=len(rs)
        for field in rs[0]:
            if field in keys or field=="sample": continue
            vals=np.array([r[field] for r in rs],dtype=float)
            row[field]=float(vals.mean()); row[field+"_std"]=float(vals.std(ddof=1)) if len(vals)>1 else None
        result.append(row)
    return result

@torch.no_grad()
def evaluate(H,R,lc,lp,ds,path,args,device,out):
    loaders=load_folders(str(path),args.bs,0,secret_mode="lensless")
    cov_l,sec_l=loaders[4:6]
    if len(cov_l.dataset)!=len(sec_l.dataset): raise ValueError("Unequal paired test lengths")
    # load_folders truncates to minimum; explicitly audit original dataset counts.
    if len(cov_l.dataset.dataset)!=len(sec_l.dataset.dataset): raise ValueError(f"Unequal source test counts: {ds}")
    if len(cov_l.dataset)==0: raise ValueError(f"Empty test split: {ds}")
    gen=torch.Generator().manual_seed(args.seed)
    rows=[]; diag=[]; refs=[]; manifest=[]; examples=[]; n=0
    for cb,sb in zip(cov_l,sec_l):
        c=(cb[0] if isinstance(cb,(tuple,list)) else cb).to(device).clamp(0,1)
        y,x=sb[0].to(device).clamp(0,1),sb[1].clamp(0,1)
        k=min(len(c),args.max_images-n) if args.max_images else len(c)
        if k<=0: break
        c,y,x=c[:k],y[:k],x[:k]
        if c.shape!=y.shape or c.shape[-2:]!=(128,128): raise ValueError("Expected matching 128x128 RGB/measurement tensors")
        raw=H(c*2-1,y*2-1).clamp(-1,1)
        clean=reconstruct(lc,y); ref=metrics(clean,x,lp,device)
        for i in range(k):
            j=n+i
            cv=cov_l.dataset.dataset.samples[cov_l.dataset.indices[j]][0]
            sv=sec_l.dataset.dataset.npy_files[sec_l.dataset.indices[j]]
            manifest.append(dict(dataset=ds,sample=j,cover=str(cv),measurement=str(sv)))
            refs.append(dict(dataset=ds,sample=j,clean_psnr=float(ref[i,0]),clean_ssim=float(ref[i,1]),clean_lpips=float(ref[i,2])))
            # Per-image diagnostics (RMS and threshold fraction, not actual changed count).
            r=raw[i:i+1]-(c[i:i+1]*2-1)
            br,bc=band_split(r),band_split(c[i:i+1]*2-1)
            diag.append(dict(dataset=ds,sample=j,residual_rms_steps=float((r*127.5).square().mean().sqrt()),
                fraction_ge_half_step=float(((r*127.5).abs()>=.5).float().mean()),
                actual_changed_fraction=float((quantize(raw[i:i+1],8)!=quantize(c[i:i+1]*2-1,8)).float().mean()),
                sublattice_spread=float(phase_statistics(raw[i:i+1],c[i:i+1]*2-1)["relative_spread"]),
                **{"resid_"+a:float(br[a]) for a in ("low","mid","high")},**{"cover_"+a:float(bc[a]) for a in ("low","mid","high")}))
        for d in args.conditions:
            z=distort(raw,d,gen); rev=R(z); rev=rev[0] if isinstance(rev,tuple) else rev
            yhat=to_01(rev); xhat=reconstruct(lc,yhat)
            cs=metrics(to_01(z),c,lp,device); ms=metrics(yhat,y,lp,device); xs=metrics(xhat,x,lp,device)
            for i in range(k):
                rows.append(dict(dataset=ds,container=d,sample=n+i,cover_psnr=float(cs[i,0]),cover_ssim=float(cs[i,1]),cover_lpips=float(cs[i,2]),
                    meas_psnr=float(ms[i,0]),meas_ssim=float(ms[i,1]),meas_lpips=float(ms[i,2]),scene_psnr=float(xs[i,0]),scene_ssim=float(xs[i,1]),scene_lpips=float(xs[i,2]),
                    reconstruction_penalty=float(ref[i,0]-xs[i,0])))
                if d=="8bit" and len(examples)<args.examples:
                    examples.append([c[i].cpu(),to_01(z[i]).cpu(),y[i].cpu(),yhat[i].cpu(),x[i].cpu(),clean[i],xhat[i]])
                if d=="8bit" and n+i<args.export_png:
                    for folder,t in (("cover",c[i]),("stego",to_01(z[i]))):
                        dest=out/"srnet_png"/ds/folder; dest.mkdir(parents=True,exist_ok=True)
                        Image.fromarray((t.clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()).save(dest/f"{n+i:05d}.png")
        n+=k
        if args.max_images and n>=args.max_images: break
    if not n: raise RuntimeError("No samples evaluated")
    if examples:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels=["Cover","8-bit stego","Measurement","Recovered measurement","Original scene","Clean reconstruction","Recovered scene"]
        fig,axs=plt.subplots(len(examples),7,figsize=(7.05,len(examples)*1.1),squeeze=False)
        for i,ex in enumerate(examples):
            for j,t in enumerate(ex):
                axs[i,j].imshow(t.permute(1,2,0).clamp(0,1)); axs[i,j].axis("off")
                if i==0: axs[i,j].set_title(labels[j].replace(" ","\n",1),fontsize=6)
        fig.tight_layout(pad=.3); fig.savefig(out/f"{ds}_examples.pdf"); fig.savefig(out/f"{ds}_examples.png",dpi=600); plt.close(fig)
    return rows,diag,refs,manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant",nargs="+",choices=drv.VARIANTS,default=[SELECTED_VARIANT])
    p.add_argument("--name",default=drv.BASE_NAME+"_lensless")
    p.add_argument("--run-dir", help="Exact trained model folder (single variant only)")
    p.add_argument("--imagenet",default=str(DATA_ROOT / "IMAGENET_STEGO_SUBSET"))
    p.add_argument("--div2k",default=str(DATA_ROOT / "DIV2K_STEN"))
    p.add_argument("--coco",default=COCO_ROOT,help="COCO root with train/validation/test cover, secret and secret_lensless folders")
    p.add_argument("--datasets",nargs="+",choices=["imagenet","div2k","coco"],default=["imagenet","div2k","coco"])
    p.add_argument("--conditions",nargs="+",choices=DISTORTIONS,default=DISTORTIONS)
    p.add_argument("--storage-bits",type=int,choices=[0,8],default=0,help="Select checkpoint family; evaluation tests all storage formats")
    p.add_argument("--bs",type=int,default=8); p.add_argument("--max-images",type=int,default=500)
    p.add_argument("--export-png",type=int,default=0); p.add_argument("--examples",type=int,default=4); p.add_argument("--seed",type=int,default=0)
    p.add_argument("--output",default=None)
    a=p.parse_args(); device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if a.bs<1 or min(a.max_images,a.export_png,a.examples)<0: p.error("Invalid counts")
    if a.run_dir and len(a.variant)!=1: p.error("--run-dir requires one variant")
    if a.run_dir is None and a.variant==[SELECTED_VARIANT] and a.storage_bits==0 and a.name==drv.BASE_NAME+"_lensless": a.run_dir=str(SELECTED_RUN_DIR)
    if a.output is None:
        base=Path(a.run_dir) if a.run_dir else PROJECT_ROOT/"results/simulated_comparison"
        a.output=str(base/"evaluation"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print(f"Evaluation output: {a.output}",flush=True)
    datasets=[(ds,path) for ds,path in [("imagenet",a.imagenet),("div2k",a.div2k),("coco",a.coco)] if ds in a.datasets]
    if any(path is None for _,path in datasets): p.error("Supply --coco when evaluating COCO")
    if len(set(a.conditions))!=len(a.conditions) or len(set(a.variant))!=len(a.variant): p.error("Duplicate conditions or variants")
    for ds,path in datasets:
        for split in ("train","validation","test"):
            for suffix in ("cover","secret","secret_lensless"):
                if not (Path(path)/f"{split}_{suffix}").is_dir(): raise FileNotFoundError(f"{ds}: {path}/{split}_{suffix}")
    for v in a.variant:
        root=Path(a.run_dir) if a.run_dir else PROJECT_ROOT/"training"/(f"{a.name}__{v}"+("__qat8" if a.storage_bits else ""))
        for f in ("netH.pth", "netR.pth"):
            if not (root/"checkPoints"/f).is_file(): raise FileNotFoundError(root/"checkPoints"/f)
    lc=converter(); lp=lpips.LPIPS(net="alex",verbose=False).to(device).eval()
    all_summary=[]
    for v in a.variant:
        root=Path(a.run_dir) if a.run_dir else PROJECT_ROOT/"training"/(f"{a.name}__{v}"+("__qat8" if a.storage_bits else ""))
        ck=root/"checkPoints"; out=Path(a.output)/(v+("__qat8" if a.storage_bits else ""))
        if out.exists(): raise FileExistsError(f"Choose a fresh --output: {out}")
        H,R=drv.build_networks(device,v,None); drv.load_state(H,ck/"netH.pth"); drv.load_state(R,ck/"netR.pth"); H.eval(); R.eval()
        out.mkdir(parents=True)
        (out/"metadata.json").write_text(json.dumps(dict(variant=v,checkpoint=str(root),checkpoint_storage_bits=a.storage_bits,
          hashes={f:hash_file(ck/f) for f in ("netH.pth","netR.pth")},datasets=datasets,conditions=a.conditions,batch_size=a.bs,max_images=a.max_images,seed=a.seed,
          params_H=sum(p.numel() for p in H.parameters()),params_R=sum(p.numel() for p in R.parameters())),indent=2))
        rows=[];diag=[];refs=[];manifest=[]
        for ds,path in datasets:
            print(v,ds,flush=True); r,d,f,m=evaluate(H,R,lc,lp,ds,path,a,device,out); rows+=r;diag+=d;refs+=f;manifest+=m
        for filename,data in [("per_image.csv",rows),("diagnostics_per_image.csv",diag),("clean_reference_per_image.csv",refs),("manifest.csv",manifest),("storage.csv",summarize(rows,["dataset","container"])),("diagnostics.csv",summarize(diag,["dataset"])),("clean_reference.csv",summarize(refs,["dataset"]))]: write_csv(out/filename,data)
        summary=summarize(rows,["dataset","container"])
        lines=[f"Model: {v} | Checkpoint: {root}", "dataset       condition    n    cover PSNR   meas PSNR   scene PSNR   scene SSIM"]
        for r in summary:
            lines.append(f"{r['dataset']:12} {r['container']:10} {r['n']:4d} {r['cover_psnr']:12.2f} {r['meas_psnr']:11.2f} {r['scene_psnr']:12.2f} {r['scene_ssim']:12.4f}")
        text="\n".join(lines)+"\n"
        (out/"report.txt").write_text(text); print(text,flush=True)
        all_summary += [dict(architecture=v,training_bits=a.storage_bits,**r) for r in summarize(rows,["dataset","container"])]
        del H,R
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    write_csv(Path(a.output)/"comparison.csv",all_summary)
if __name__=="__main__": main()
