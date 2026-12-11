#!/usr/bin/env python3
"""Train once on clean FlatCam scenes; compare paired clean and recovered test scenes."""
import argparse, csv, json, random, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path('/home/p522p287/scratch/DATA/STEN_DATA_LENSLESS/RICE_FLATCAM/classification_rgb128')

def read_csv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def write_csv(p, rows):
    if not rows: return
    with p.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class Scenes(Dataset):
    def __init__(self, root, rows, key='clean_link', augment=False):
        self.rows=rows; self.root=root; self.key=key; self.augment=augment
        self.mean=torch.tensor([.485,.456,.406])[:,None,None]
        self.std=torch.tensor([.229,.224,.225])[:,None,None]
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; p=self.root/r[self.key]; a=np.load(p,allow_pickle=False)
        if a.shape!=(3,128,128) or not np.isfinite(a).all() or a.min() < -1e-5 or a.max()>1.00001:
            raise ValueError(f'Invalid CHW [0,1] array: {p}')
        x=torch.from_numpy(a.astype(np.float32)).clamp(0,1)
        if self.augment and torch.rand(())<.5: x=x.flip(-1)
        return (x-self.mean)/self.std, int(r['class_index'])

def metrics(y,p,t,loss):
    y=np.asarray(y); p=np.asarray(p); t=np.asarray(t)
    classes=np.unique(y)
    f=[]
    for c in classes:
        tp=((y==c)&(p==c)).sum(); fp=((y!=c)&(p==c)).sum(); fn=((y==c)&(p!=c)).sum()
        f.append(2*tp/max(1,2*tp+fp+fn))
    return dict(n=len(y),loss=float(np.mean(loss)),top1_pct=100*float(np.mean(y==p)),top5_pct=100*float(np.mean(t)),macro_f1_pct=100*float(np.mean(f)))

def run(model,loader,device,opt=None):
    model.train(opt is not None); ys=[]; ps=[]; ts=[]; ls=[]
    with torch.set_grad_enabled(opt is not None):
        for x,y in loader:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
            z=model(x); l=nn.functional.cross_entropy(z,y,reduction='none')
            if opt is not None:
                opt.zero_grad(set_to_none=True); l.mean().backward(); opt.step()
            top=z.detach().topk(min(5,z.shape[1]),dim=1).indices
            ys.extend(y.cpu().tolist()); ps.extend(top[:,0].cpu().tolist()); ts.extend((top==y[:,None]).any(1).cpu().tolist()); ls.extend(l.detach().cpu().tolist())
    return metrics(ys,ps,ts,ls), (np.array(ys),np.array(ps),np.array(ts),np.array(ls))

def plots(out,history,summary=None):
    fig,ax=plt.subplots(1,2,figsize=(8,3.2))
    for split in ('train','val'):
        rr=[r for r in history if r['split']==split]; e=[r['epoch'] for r in rr]
        for a,k in zip(ax,['loss','top1_pct']): a.plot(e,[r[k] for r in rr],label=split.title())
    for a,l in zip(ax,['Cross-entropy','Top-1 accuracy (%)']): a.set(xlabel='Epoch',ylabel=l); a.legend(); a.grid(alpha=.2)
    fig.tight_layout(); save(fig,out,'training_validation')
    if summary:
        fig,ax=plt.subplots(1,2,figsize=(8,3.4),sharey=True)
        for a,g in zip(ax,['all','diffhide_test']):
            rr=[r for r in summary if r['group']==g]; x=np.arange(3)
            for i,r in enumerate(rr):
                b=a.bar(x+(i-.5)*.36,[r[k] for k in ('top1_pct','top5_pct','macro_f1_pct')],.36,label=r['condition']); a.bar_label(b,fmt='%.1f',fontsize=7,padding=2)
            a.set_xticks(x,['Top-1','Top-5','Macro F1']); a.set_ylim(0,110); a.set_title('All identities' if g=='all' else 'DiffHide-held-out identities'); a.grid(axis='y',alpha=.2)
        ax[0].set_ylabel('Score (%)'); ax[0].legend(fontsize=8); fig.tight_layout(); save(fig,out,'test_comparison')

def save(fig,out,name):
    for ext in ('png','pdf'): fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=BASE); p.add_argument('--output',type=Path,default=Path('results/flatcam_classifier')); p.add_argument('--epochs',type=int,default=30); p.add_argument('--bs',type=int,default=64); p.add_argument('--workers',type=int,default=4); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--seed',type=int,default=42); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--scratch',action='store_true',help='No ImageNet weights (offline fallback)'); p.add_argument('--train-only',action='store_true'); p.add_argument('--eval-only',action='store_true'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    if a.train_only and a.eval_only: p.error('Choose one mode')
    if a.epochs<1 or a.bs<1: p.error('Positive epochs and batch size required')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    root=a.root.resolve(); out=a.output.resolve(); info=json.loads((root/'split_info.json').read_text()); rows=read_csv(root/'manifest.csv'); labels=info['class_to_idx']; n=len(labels)
    if n<5 or sorted(labels.values())!=list(range(n)): raise ValueError('Invalid class mapping')
    splits={s:[r for r in rows if r['classification_split']==s] for s in ('train','val','test')}
    if len({r['capture_id'] for r in rows})!=len(rows) or sum(map(len,splits.values()))!=len(rows): raise ValueError('Duplicate capture or invalid split')
    for s,rr in splits.items():
        if len(rr)!=info['counts'][s] or {r['subject_id'] for r in rr}!=set(labels): raise ValueError(f'Incomplete {s} split')
        for r in rr:
            if int(r['class_index'])!=labels[r['subject_id']] or not (root/r['clean_link']).is_file(): raise ValueError(f'Invalid clean row: {r}')
    test=splits['test']; tm=read_csv(root/'test_manifest.csv')
    if {r['capture_id']:r for r in test}!={r['capture_id']:r for r in tm}: raise ValueError('Test manifest mismatch')
    if not a.train_only:
        missing=[r['recovered_path'] for r in test if not (root/r['recovered_path']).is_file()]
        if missing: raise SystemExit(f'{len(missing)} recovered files missing. Use --train-only now or finish generation first. Examples: {missing[:3]}')
        meta=root/'recovered/beta10_8bit/generation_metadata.json'
        if meta.exists() and json.loads(meta.read_text())['test_manifest_sha256']!=digest(root/'test_manifest.csv'): raise ValueError('Recovered generation manifest hash mismatch')
    print('Classes:',n,'Counts:',{s:len(v) for s,v in splits.items()},'Test groups:',Counter(r['diffhide_split'] for r in test),flush=True)
    if a.dry_run: return
    out.mkdir(parents=True,exist_ok=True); ck=out/'best_classifier.pth'; hp=out/'training_history.csv'; device=torch.device(a.device)
    def loader(rr,key='clean_link',train=False):
        return DataLoader(Scenes(root,rr,key,train),batch_size=a.bs,shuffle=train,num_workers=a.workers,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(a.seed))
    model=resnet18(weights=None if a.scratch or a.eval_only else ResNet18_Weights.DEFAULT); model.fc=nn.Linear(model.fc.in_features,n); model.to(device)
    fingerprint=digest(root/'manifest.csv')
    if not a.eval_only:
        if ck.exists(): raise SystemExit('Checkpoint already exists; use --eval-only or a different --output')
        (out/'config.json').write_text(json.dumps(dict(vars(a),root=str(root),output=str(out),class_to_idx=labels,manifest_sha256=fingerprint),indent=2))
        tr=loader(splits['train'],train=True); va=loader(splits['val']); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); history=[]; best=-1
        for epoch in range(1,a.epochs+1):
            for s,dl in [('train',tr),('val',va)]:
                m,_=run(model,dl,device,opt if s=='train' else None); history.append(dict(epoch=epoch,split=s,**m)); print(f'{epoch:03d} {s} {m}',flush=True)
                if s=='val' and m['top1_pct']>best:
                    best=m['top1_pct']; torch.save(dict(model=model.state_dict(),epoch=epoch,class_to_idx=labels,manifest_sha256=fingerprint),ck)
            scheduler.step(); write_csv(hp,history)
        for s in ('train','val'): write_csv(out/f'{s}.csv',[r for r in history if r['split']==s])
        plots(out,history)
        if a.train_only: return
    state=torch.load(ck,map_location=device,weights_only=True)
    if state['class_to_idx']!=labels or state['manifest_sha256']!=fingerprint: raise ValueError('Checkpoint split mismatch')
    model.load_state_dict(state['model']); print('Best epoch:',state['epoch'],flush=True)
    summary=[]; predictions=[]
    for condition,key in [('Clean','clean_link'),('DiffHide QAT-8','recovered_path')]:
        _,(y,pred,top,loss)=run(model,loader(test,key),device)
        for i,r in enumerate(test):
            if y[i]!=int(r['class_index']): raise ValueError('Test order mismatch')
            predictions.append(dict(condition=condition,capture_id=r['capture_id'],subject_id=r['subject_id'],diffhide_split=r['diffhide_split'],label=int(y[i]),prediction=int(pred[i]),correct=int(y[i]==pred[i]),top5=int(top[i]),loss=float(loss[i])))
        for group in ('all','diffhide_train','diffhide_val','diffhide_test'):
            mask=np.ones(len(test),bool) if group=='all' else np.array([r['diffhide_split']==group.removeprefix('diffhide_') for r in test])
            if mask.any(): summary.append(dict(condition=condition,group=group,**metrics(y[mask],pred[mask],top[mask],loss[mask])))
    for r in summary:
        base=next(t for t in summary if t['condition']=='Clean' and t['group']==r['group']); r['accuracy_drop_pp']=base['top1_pct']-r['top1_pct']; r['utility_retention_pct']=100*r['top1_pct']/base['top1_pct'] if base['top1_pct'] else ''
    write_csv(out/'test_summary.csv',summary); write_csv(out/'test_predictions.csv',predictions)
    for c,name in [('Clean','test_clean'),('DiffHide QAT-8','test_diffhide')]: write_csv(out/f'{name}.csv',[r for r in summary if r['condition']==c])
    history=[dict(r,epoch=int(r['epoch']),loss=float(r['loss']),top1_pct=float(r['top1_pct'])) for r in read_csv(hp)]; plots(out,history,summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
