#!/usr/bin/env python3
"""Inference profiling for the existing DiffHide builder; no training/checkpoints.
MACs count Conv2d, Linear and both attention matrix products, not elementwise
operations, normalization, softmax, interpolation or memory movement.
"""
import argparse, csv, gc, json, math, os, statistics, subprocess, sys
from pathlib import Path
import torch
from torch import nn

NAMES = {'trpsteg_v2':'TRPSteg-L','v3':'DiffHide-Swin','v3_global':'DiffHide-Global'}

def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

@torch.inference_mode()
def count_macs(model, args, expected):
    counts={'conv':0,'linear':0,'attention':0,'attention_blocks':0,'scores':0}
    handles=[]
    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            counts['conv'] += out.numel() * (m.in_channels//m.groups) * math.prod(m.kernel_size)
        elif isinstance(m, nn.Linear):
            counts['linear'] += out.numel()*m.in_features
        elif type(m).__name__ in ('WindowAttention','GlobalLayer'):
            b,n,c=inp[0].shape
            heads=next((getattr(m,k) for k in ('num_heads','heads','h') if hasattr(m,k)),None)
            if not isinstance(heads,int): raise RuntimeError('Unknown attention head configuration')
            counts['attention'] += 2*b*n*n*c
            counts['scores'] += b*heads*n*n
            counts['attention_blocks'] += 1
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)) or type(m).__name__ in ('WindowAttention','GlobalLayer'):
            handles.append(m.register_forward_hook(hook))
    try: model(*args)
    finally:
        for h in handles: h.remove()
    if counts['attention_blocks'] != expected:
        raise RuntimeError(f'Expected {expected} attention blocks, counted {counts}; inspect model implementation')
    total=sum(counts[k] for k in ('conv','linear','attention'))
    return dict(parameters=sum(p.numel() for p in model.parameters()), **counts, macs=total, estimated_flops=2*total)

@torch.inference_mode()
def bench(fn, batch, warmup, iterations, repeats):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    times=[]
    for _ in range(repeats):
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(iterations)]
        for start,end in events:
            start.record(); fn(); end.record()
        torch.cuda.synchronize()
        times.extend(s.elapsed_time(e) for s,e in events)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    base=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    out=fn(); torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated(); del out
    mean=statistics.mean(times)
    return dict(status='ok',mean_ms=mean,median_ms=statistics.median(times),std_ms=statistics.pstdev(times),p95_ms=sorted(times)[math.ceil(.95*len(times))-1],images_per_s=batch*1000/mean,baseline_mib=base/2**20,peak_mib=peak/2**20,incremental_mib=(peak-base)/2**20)

def worker(a):
    from run_stego_v3 import build_networks
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    device=torch.device('cuda:0'); variant=a.worker
    h,r=build_networks(device=device,variant=variant,storage_bits=a.storage_bits or None)
    h.eval(); r.eval(); h.hard_forward=True
    def inputs(b):
        g=torch.Generator(device=device).manual_seed(42)
        return tuple(torch.rand((b,3,128,128),device=device,generator=g)*2-1 for _ in range(2))
    c,s=inputs(1)
    with torch.inference_mode(): y=h(c,s)
    expected=(24,18) if variant=='trpsteg_v2' else (8,8)
    complexity=[]
    for stage,model,args,e in [('HNet',h,(c,s),expected[0]),('RNet',r,(y,),expected[1])]:
        complexity.append(dict(variant=variant,stage=stage,**count_macs(model,args,e)))
    del c,s,y
    rows=[]
    for b in a.batches:
        c,s=inputs(b)
        # Use a fixed synthetic container for standalone RNet timing; avoids
        # making RNet benchmarking dependent on HNet fitting at this batch.
        y=c
        for stage,fn in [('HNet',lambda:h(c,s)),('RNet',lambda:r(y)),('End-to-end',lambda:r(h(c,s)))]:
            print(variant,b,stage,flush=True)
            try: result=bench(fn,b,a.warmup,a.iterations,a.repeats)
            except torch.cuda.OutOfMemoryError:
                result=dict(status='OOM',**{k:None for k in ('mean_ms','median_ms','std_ms','p95_ms','images_per_s','baseline_mib','peak_mib','incremental_mib')})
            rows.append(dict(variant=variant,batch=b,stage=stage,**result))
            gc.collect(); torch.cuda.empty_cache()
        del fn,c,s,y
    return dict(complexity=complexity,benchmarks=rows,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda)

def latex(path, complexity, rows):
    def get(v,stage,key):
        return next((x[key] for x in rows if x['variant']==v and x['batch']==1 and x['stage']==stage),None)
    def fmt(x): return '--' if x is None else f'{x:.2f}'
    variants=list(NAMES)
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{Inference efficiency at batch size one, FP32. FLOPs estimate convolution, linear and attention matrix products only (2 FLOPs/MAC). Peak memory includes both networks and inputs.}',r'\label{tab:efficiency}',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrr}',r'\toprule',r'Metric & TRPSteg-L & Swin & Global \\',r'\midrule']
    for label,key,scale in [('Params (M)','parameters',1e6),('GFLOPs (est.)','estimated_flops',1e9)]:
        vals=[sum(x[key] for x in complexity if x['variant']==v)/scale if any(x['variant']==v for x in complexity) else None for v in variants]
        lines.append(label+' & '+' & '.join(map(fmt,vals))+r' \\')
    for label,stage,key in [('HNet (ms)','HNet','mean_ms'),('RNet (ms)','RNet','mean_ms'),('Total (ms)','End-to-end','mean_ms'),('Peak (MiB)','End-to-end','peak_mib'),('Images/s','End-to-end','images_per_s')]:
        lines.append(label+' & '+' & '.join(fmt(get(v,stage,key)) for v in variants)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    path.write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batches',nargs='+',type=int,default=[1,4,8]); p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--iterations',type=int,default=100); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--storage-bits',type=int,choices=[0,8],default=0)
    p.add_argument('--output',type=Path,default=Path('results/computational_efficiency'))
    p.add_argument('--worker',choices=NAMES,help=argparse.SUPPRESS)
    a=p.parse_args()
    if min(a.batches+[a.warmup,a.iterations,a.repeats])<1: p.error('positive counts required')
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
    if a.worker:
        result=worker(a); (a.output/f'{a.worker}.json').write_text(json.dumps(result,indent=2)); return
    a.output.mkdir(parents=True,exist_ok=False)
    all_results=[]
    for v in NAMES:
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',v,'--output',str(a.output),'--batches',*map(str,a.batches),'--warmup',str(a.warmup),'--iterations',str(a.iterations),'--repeats',str(a.repeats),'--storage-bits',str(a.storage_bits)]
        subprocess.run(cmd,check=True)
        all_results.append(json.loads((a.output/f'{v}.json').read_text()))
    complexity=[x for d in all_results for x in d['complexity']]; rows=[x for d in all_results for x in d['benchmarks']]
    write_csv(a.output/'architecture_complexity.csv',complexity); write_csv(a.output/'inference_benchmarks.csv',rows)
    latex(a.output/'table_computational_efficiency.tex',complexity,rows)
    (a.output/'summary.json').write_text(json.dumps(dict(config=vars(a)|{'output':str(a.output)},results=all_results),indent=2))
    print('Completed:',a.output)
if __name__=='__main__': main()
