#!/usr/bin/env python3
"""Evaluate trained FlatCam checkpoints on the original held-out subject split."""
import argparse, csv, hashlib, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from scipy.io import loadmat
import train_flatcam_v3 as fc
from pilot_flatcam_hnet_rnet import area
import run_stego_v3 as drv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--captures', type=Path, default=fc.DATA/'RICE_FLATCAM/fc_captures')
    p.add_argument('--cache', type=Path, default=fc.DATA/'RICE_FLATCAM/rgb128_area_cache')
    p.add_argument('--calib', type=Path, default=fc.HERE/'flatcam_calibdata.mat')
    p.add_argument('--bs', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--visuals', type=int, default=9)
    p.add_argument('--lambda-reg', type=float, default=.0003)
    p.add_argument('--test-full-reference', action='store_true')
    a=p.parse_args()
    run=a.run_dir
    manifest=json.loads((run/'split.json').read_text())
    covers=json.loads((run/'cover_split.json').read_text())
    a.seed=int(manifest['seed'])
    rel=[Path(x) for x in manifest['captures']['test']]
    subjects=set(manifest['subjects']['test'])
    if subjects & (set(manifest['subjects']['train']) | set(manifest['subjects']['val'])):
        raise ValueError('Subject split overlap')
    if not rel or any(x.is_absolute() or '..' in x.parts or x.parts[0] not in subjects for x in rel):
        raise ValueError('Invalid held-out capture manifest')
    if set(covers['test']) & (set(covers['train']) | set(covers['val'])):
        raise ValueError('Cover split overlap')
    raw=[a.captures/x for x in rel]
    cp=[Path(x) for x in covers['test']]
    for f in [*raw,*cp,run/'checkPoints/netH.pth',run/'checkPoints/netR.pth']:
        if not f.is_file(): raise FileNotFoundError(f)
    a.output.mkdir(parents=True, exist_ok=False)
    vis=a.output/'visuals';vis.mkdir()
    c=loadmat(a.calib);h,w=map(int,c['cSize'].ravel());A,B=area(h),area(w)
    cached=fc.prepare(a,{'test':raw},c,A,B)['test']
    ds=fc.Pairs(cp,cached,a.seed+2,False)
    ds.subject_ids=[x.parts[0] for x in rel]
    loader=DataLoader(ds,batch_size=a.bs,shuffle=False,num_workers=a.workers,pin_memory=torch.cuda.is_available())
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    H,R=drv.build_networks(device,'v3_global')
    for net,name in [(H,'netH.pth'),(R,'netR.pth')]:
        net.load_state_dict(torch.load(run/'checkPoints'/name,map_location=device),strict=True)
    solve=fc.CalibratedInverse(c,A,B,a.lambda_reg).to(device).eval()
    with (a.output/'manifest.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['index','subject','capture','cover'])
        for i,x in enumerate(rel):wr.writerow([i,x.parts[0],str(x),str(cp[ds.order[i%len(cp)]])])
    metadata={'run_dir':str(run.resolve()),'seed':a.seed,'subjects':sorted(subjects),'n':len(ds),'lambda_reg':a.lambda_reg,'full_reference':a.test_full_reference,'calibration_sha256':hashlib.sha256(a.calib.read_bytes()).hexdigest(),'checkpoints':{n:hashlib.sha256((run/'checkPoints'/n).read_bytes()).hexdigest() for n in ('netH.pth','netR.pth')}}
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print(f'Testing {len(ds)} captures from {len(subjects)} held-out subjects on {device}',flush=True)
    fc.final_test(H,R,loader,device,a,solve,vis,c,raw)
    summary=json.loads((a.output/'test_metrics.json').read_text())
    fields=list(summary['float']['mean'])
    with (a.output/'summary.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['storage','n','subjects',*fields,*[k+'_std' for k in fields]])
        for storage,v in summary.items():wr.writerow([storage,v['n'],v['subjects'],*[v['mean'][k] for k in fields],*[v['std'][k] for k in fields]])
    print('Saved:',a.output,flush=True)

if __name__=='__main__':main()
