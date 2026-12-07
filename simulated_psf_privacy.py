#!/usr/bin/env python3
"""Self-contained optical privacy benchmark; no local helper modules required."""

import numpy as np
import torch
from PIL import Image
from scipy.signal import max_len_seq


# ═══════════════════════════════════════════════════════════
#  Camera Parameters
# ═══════════════════════════════════════════════════════════
numScenePix = 128
numSensorPix = 256
numMaskPix = 127
#Genral Setting
unitMask = 2
unitSensor = 20
#Setting Two
# unitMask = 4
# unitSensor = 2
#Setting Three
# unitMask = 4
# unitSensor = 15
#setting 4
# unitMask = 2
# unitSensor = 15
d = 40000
std = 0.02

# Adaptive Wiener regularization parameter.
# Controls reconstruction quality: higher = smoother but blurrier,
# lower = sharper but noisier. Range: 0.0005 - 0.01
# WIENER_FRACTION = 0.003
WIENER_FRACTION = 0.001

z2a = lambda z: (1 - d / z)
a2z = lambda a: d / (1 - a)
depthList = z2a(np.array([50e4], dtype=np.float64))


# ═══════════════════════════════════════════════════════════
#  Grid Locations
# ═══════════════════════════════════════════════════════════
def make_locations():
    locSensor = np.linspace(
        -numSensorPix * unitSensor / 2 + unitSensor / 2,
        numSensorPix * unitSensor / 2 - unitSensor / 2,
        numSensorPix, dtype=np.float64,
    )
    locMask = np.linspace(
        -numMaskPix * unitMask / 2 + unitMask / 2,
        numMaskPix * unitMask / 2 - unitMask / 2,
        numMaskPix, dtype=np.float64,
    )
    return locSensor, locMask


locSensor, locMask = make_locations()


# ═══════════════════════════════════════════════════════════
#  Center Crop / Paste Helpers
# ═══════════════════════════════════════════════════════════
def center_crop_hwc(img_hwc, crop_hw):
    H, W = img_hwc.shape[:2]
    assert H >= crop_hw and W >= crop_hw
    ys = (H - crop_hw) // 2
    xs = (W - crop_hw) // 2
    return img_hwc[ys:ys + crop_hw, xs:xs + crop_hw, :]


def paste_center_hwc(dst_hwc, patch_hwc):
    H, W = dst_hwc.shape[:2]
    h, w = patch_hwc.shape[:2]
    ys = (H - h) // 2
    xs = (W - w) // 2
    dst_hwc[ys:ys + h, xs:xs + w, :] = patch_hwc
    return dst_hwc


def paste_center_hwc_feather(dst_u8, patch_u8, feather=16):
    H, W, _ = dst_u8.shape
    h, w, _ = patch_u8.shape
    ys = (H - h) // 2
    xs = (W - w) // 2

    out = dst_u8.astype(np.float32).copy()
    patch = patch_u8.astype(np.float32)

    yy = np.linspace(0, 1, h, dtype=np.float32)
    xx = np.linspace(0, 1, w, dtype=np.float32)
    Y, X = np.meshgrid(yy, xx, indexing="ij")

    d_edge = np.minimum.reduce([Y, 1 - Y, X, 1 - X]) * min(h, w)
    m = np.clip(d_edge / max(feather, 1), 0.0, 1.0)
    m = m * m * (3 - 2 * m)  # smoothstep
    m = m[..., None]

    region = out[ys:ys + h, xs:xs + w, :]
    out[ys:ys + h, xs:xs + w, :] = m * patch + (1 - m) * region
    return np.clip(out, 0, 255).astype(np.uint8)


def make_center_cropper(target_hw, full_hw):
    start = (full_hw - target_hw) // 2
    end = start + target_hw

    def _crop(x):
        return x[:, start:end, start:end]

    return _crop


# ═══════════════════════════════════════════════════════════
#  PSF / Mask Generation
# ═══════════════════════════════════════════════════════════
def generate_interp_matrix(depth_list, loc_sensor, loc_mask,
                           unit_mask, num_sensor_pix, num_mask_pix):
    num_depth = depth_list.size
    interp = np.zeros((num_sensor_pix, num_mask_pix, num_depth), dtype=np.float64)

    for di in range(num_depth):
        loc_interp = depth_list[di] * loc_sensor
        hi = np.minimum(len(loc_mask) - 1,
                        np.searchsorted(loc_mask, loc_interp, side="right"))
        lo = np.maximum(0, hi - 1)
        rows = np.arange(num_sensor_pix)

        w_lo = 1.0 - (loc_interp - loc_mask[lo]) / unit_mask
        w_hi = 1.0 - (loc_mask[hi] - loc_interp) / unit_mask
        w_lo = np.clip(w_lo, 0.0, 1.0)
        w_hi = np.clip(w_hi, 0.0, 1.0)

        interp[rows, lo, di] = w_lo
        interp[rows, hi, di] = w_hi

        oob = np.logical_or(loc_interp < loc_mask[0],
                            loc_interp > loc_mask[-1])
        interp[oob, :, di] = 0.0

    return interp


def create_mask_for_lensless():
    m = int(np.log2(numMaskPix + 1))
    mask_vec = max_len_seq(m)[0].reshape(numMaskPix, 1).astype(np.float64)
    mask_pattern = mask_vec @ mask_vec.T

    interp3 = generate_interp_matrix(
        depthList, locSensor, locMask, unitMask, numSensorPix, numMaskPix,
    )
    interp = interp3[:, :, 0]
    psf = interp @ mask_pattern @ interp.T
    return psf.astype(np.float64)


# Cache PSF and its FFT (computed once on first use)
_psf_cache = {}


def _get_psf_fft():
    """Compute and cache PSF FFT for reuse across calls."""
    if "psf_fft" not in _psf_cache:
        psf = create_mask_for_lensless()
        full_len = numSensorPix + numScenePix - 1
        psf_fft = np.fft.fft2(psf, s=(full_len, full_len))
        _psf_cache["psf"] = psf
        _psf_cache["psf_fft"] = psf_fft
        _psf_cache["full_len"] = full_len

        # Precompute adaptive Wiener denominator
        psf_power = np.abs(psf_fft) ** 2
        lambda_adaptive = WIENER_FRACTION * psf_power.max()
        _psf_cache["wiener_denom"] = psf_power + lambda_adaptive
        _psf_cache["lambda"] = lambda_adaptive
    return _psf_cache


# ═══════════════════════════════════════════════════════════
#  Forward: Scene → Lensless (full sensor)
# ═══════════════════════════════════════════════════════════
def convert_image_to_lensless_full(pil_image):
    """
    Scene PIL image → full 256×256 lensless measurement (uint8 HWC).
    """
    img = pil_image.convert("RGB").resize(
        (numScenePix, numScenePix), resample=Image.BICUBIC,
    )
    img = np.asarray(img, dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1).astype(np.float64)

    cache = _get_psf_fft()
    psf_fft = cache["psf_fft"]
    full_len = cache["full_len"]
    crop_sensor = make_center_cropper(numSensorPix, full_len)

    y = crop_sensor(
        np.fft.ifft2(
            psf_fft * np.fft.fft2(img, s=(full_len, full_len), axes=(1, 2)),
            axes=(1, 2),
        ).real
    )

    eps = 1e-8
    y = (y - y.min()) / max(y.max() - y.min(), eps)
    return (y * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)


# ═══════════════════════════════════════════════════════════
#  Forward: Batch tensor → Lensless center crop
# ═══════════════════════════════════════════════════════════
def convert_into_lensless(input_tensor, center_size=(128, 128)):
    """
    (B,3,128,128) tensor [0,1] or [-1,1] → (B,3,128,128) lensless center crop [0,1].
    """
    image_array = []
    with torch.no_grad():
        for img in input_tensor.detach().cpu():
            if img.min().item() < -0.05:
                img01 = img.clamp(-1.0, 1.0) * 0.5 + 0.5
            else:
                img01 = img.clamp(0.0, 1.0)

            img_np = (img01.numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            pil_img = Image.fromarray(img_np, "RGB")

            lensless_u8 = convert_image_to_lensless_full(pil_img)
            lensless_f32 = lensless_u8.astype(np.float32) / 255.0

            H, W, _ = lensless_f32.shape
            ch, cw = center_size
            sh, sw = (H - ch) // 2, (W - cw) // 2
            center = lensless_f32[sh:sh + ch, sw:sw + cw, :]
            image_array.append(center.transpose(2, 0, 1))

    return torch.from_numpy(np.stack(image_array)).float().to(input_tensor.device)


def convert_into_lensless_center(input_tensor, center_hw=128):
    """
    (B,3,128,128) tensor [0,1] → (B,3,128,128) center crop of lensless [0,1].
    """
    assert input_tensor.dim() == 4 and input_tensor.size(1) == 3
    outs = []
    with torch.no_grad():
        x = input_tensor.detach().cpu().float().clamp(0.0, 1.0).numpy()
        for i in range(x.shape[0]):
            rgb = (x[i].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            y_full = convert_image_to_lensless_full(Image.fromarray(rgb, "RGB"))
            y_center = center_crop_hwc(y_full, center_hw)
            y_t = torch.from_numpy(y_center).permute(2, 0, 1).float() / 255.0
            outs.append(y_t)
    return torch.stack(outs, dim=0).to(input_tensor.device)


# ═══════════════════════════════════════════════════════════
#  Reconstruction: Lensless → Scene (ADAPTIVE WIENER)
# ═══════════════════════════════════════════════════════════
def reconstruct_an_image(image):
    """
    Full 256×256 lensless (HWC uint8 or float) → 128×128 reconstructed scene (HWC uint8).

    Uses adaptive Wiener regularization: lambda = WIENER_FRACTION * max(|H|²)
    This works correctly regardless of unitSensor.
    """
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.float32)

    cache = _get_psf_fft()
    psf_fft = cache["psf_fft"]
    full_len = cache["full_len"]
    wiener_denom = cache["wiener_denom"]
    crop_img = make_center_cropper(numScenePix, full_len)

    # Wiener deconvolution with adaptive regularization
    xhat_fft = (
        np.conjugate(psf_fft)
        * np.fft.fft2(image, s=(full_len, full_len), axes=(1, 2))
    ) / wiener_denom

    xhat = crop_img(
        np.fft.fftshift(
            np.fft.ifft2(xhat_fft, axes=(1, 2)).real,
            axes=(1, 2),
        )
    )

    # Normalize
    eps = 1e-8
    if np.any(xhat):
        xhat = (xhat - xhat.min()) / max(xhat.max() - xhat.min(), eps)
    xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)
    return (xhat * 255.0).clip(0, 255).transpose(1, 2, 0).astype(np.uint8)
# ═══════════════════════════════════════════════════════════
#  V7 Postprocess: Center 128 → Reconstruct
# ═══════════════════════════════════════════════════════════
def partial_reconstruct_tensor_rev_V7_128(
    lensless_center_batch,
    renorm_after_paste=False,
):
    """
    (B,3,128,128) lensless center crop → (B,3,128,128) reconstructed scene [0,1].

    Pipeline per image:
      1. Use center 128 patch as scene, forward to get full 256 lensless estimate
      2. Paste original patch into center (Tukey cosine taper, alpha=0.4)
      3. Reconstruct using adaptive Wiener filter (per-channel normalization)
      4. Return 128×128 scene
    """
    from scipy.signal.windows import tukey as tukey_window

    assert lensless_center_batch.dim() == 4 and lensless_center_batch.size(1) == 3
    device = lensless_center_batch.device
    B = lensless_center_batch.size(0)
    outs = []
    eps = 1e-8
    pad_w = (numSensorPix - numScenePix) // 2  # 64

    # Precompute Tukey 2D window (alpha=0.4)
    ty = tukey_window(numScenePix, 0.4).astype(np.float32)
    tx = tukey_window(numScenePix, 0.4).astype(np.float32)
    tukey_2d = (ty[:, None] * tx[None, :])[..., None]  # (128,128,1)

    with torch.no_grad():
        for b in range(B):
            patch = lensless_center_batch[b]

            # Support [-1,1] or [0,1]
            if patch.min().item() < -0.05 or patch.max().item() > 1.05:
                patch01 = patch.clamp(-1, 1).mul(0.5).add(0.5)
            else:
                patch01 = patch.clamp(0, 1)

            # To CPU numpy
            patch_u8 = (patch01.detach().cpu().numpy() * 255.0).astype(np.uint8)
            patch_hwc_u8 = np.transpose(patch_u8, (1, 2, 0))

            # Full lensless estimate from patch
            y_full_u8 = convert_image_to_lensless_full(
                Image.fromarray(patch_hwc_u8, "RGB")
            )

            # Paste original patch into center (Tukey blend)
            y_full_f32 = y_full_u8.astype(np.float32)
            patch_f32 = patch_hwc_u8.astype(np.float32)
            region = y_full_f32[pad_w:pad_w+numScenePix, pad_w:pad_w+numScenePix, :]
            y_full_f32[pad_w:pad_w+numScenePix, pad_w:pad_w+numScenePix, :] = (
                tukey_2d * patch_f32 + (1 - tukey_2d) * region
            )
            y_fused_u8 = y_full_f32.clip(0, 255).astype(np.uint8)

            if renorm_after_paste:
                y01 = y_fused_u8.astype(np.float32) / 255.0
                cmin = y01.min(axis=(0, 1), keepdims=True)
                cmax = y01.max(axis=(0, 1), keepdims=True)
                y01 = (y01 - cmin) / np.maximum(cmax - cmin, eps)
                y_fused_u8 = (y01 * 255.0).round().clip(0, 255).astype(np.uint8)

            # Reconstruct with per-channel normalization
            image = y_fused_u8.transpose(2, 0, 1).astype(np.float32)
            cache = _get_psf_fft()
            psf_fft = cache["psf_fft"]
            full_len = cache["full_len"]
            wiener_denom = cache["wiener_denom"]
            crop_img = make_center_cropper(numScenePix, full_len)

            xhat_fft = (
                np.conjugate(psf_fft)
                * np.fft.fft2(image, s=(full_len, full_len), axes=(1, 2))
            ) / wiener_denom

            xhat = crop_img(
                np.fft.fftshift(
                    np.fft.ifft2(xhat_fft, axes=(1, 2)).real,
                    axes=(1, 2),
                )
            )

            # Per-channel normalization
            for c in range(3):
                ch = xhat[c]
                ch_min, ch_max = ch.min(), ch.max()
                xhat[c] = (ch - ch_min) / max(ch_max - ch_min, eps)

            xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)
            rec01 = xhat.clip(0, 1).astype(np.float32)
            rec_chw = torch.from_numpy(
                np.transpose(rec01, (0, 1, 2))
            ).contiguous()
            outs.append(rec_chw)

    return torch.stack(outs, dim=0).to(device)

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

import argparse, importlib, json, hashlib, random, csv
from pathlib import Path
import numpy as np
from scipy.signal import max_len_seq
from scipy.ndimage import shift
from PIL import Image
import torch


ROOT=Path('/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET')
def converter(name):
    if name:
        return importlib.import_module(name)
    import sys
    return sys.modules[__name__]

def candidates(lc,seed,trials):
    rng=np.random.default_rng(seed); correct=lc._get_psf_fft()['psf'].copy(); seen=set()
    def unique(p):
        p=np.maximum(p,0); total=p.sum()
        if total<=0: return None
        p=p/total*correct.sum(); key=hashlib.sha256(np.round(p/correct.sum(),12).tobytes()).hexdigest()
        if key in seen: return None
        seen.add(key); return p
    unique(correct); yield 'correct','correct',correct
    interp=lc.generate_interp_matrix(lc.depthList,lc.locSensor,lc.locMask,lc.unitMask,lc.numSensorPix,lc.numMaskPix)[:,:,0]
    order=int(np.log2(lc.numMaskPix+1)); ref=max_len_seq(order)[0]
    states=rng.permutation(np.arange(1,2**order-1)); n=0
    for state in states:
        v=max_len_seq(order,state=np.array([(int(state)>>i)&1 for i in range(order)]))[0].astype(float)
        p=unique(interp@np.outer(v,v)@interp.T)
        if p is not None:
            yield 'mls',f'mls_{int(state)}',p; n+=1
            if n==20: break
    if n<20: raise ValueError(f'Only {n} distinct effective MLS PSFs')
    n=0
    for i in range(1000):
        mask=(rng.random((lc.numMaskPix,lc.numMaskPix))<float(ref.mean())**2).astype(float)
        p=unique(interp@mask@interp.T)
        if p is not None:
            yield 'binary',f'binary_{i:03}',p; n+=1
            if n==20: break
    if n<20: raise ValueError('Too few distinct binary PSFs')
    yy,xx=np.indices(correct.shape); cy=(correct.shape[0]-1)/2; cx=(correct.shape[1]-1)/2
    for s in (1,2,3,5,8):
        p=unique(np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*s*s)))
        if p is not None: yield 'gaussian',f'gaussian_{s}',p
    # Perturb only the original nonzero bounding support, relative Frobenius norm before clipping.
    pos=np.argwhere(correct>0); lo=pos.min(0); hi=pos.max(0)+1; sl=tuple(slice(a,b) for a,b in zip(lo,hi))
    for level in (.01,.05,.10,.25,.50):
        for i in range(trials):
            noise=np.zeros_like(correct); noise[sl]=rng.normal(size=correct[sl].shape); noise*=level*np.linalg.norm(correct)/max(np.linalg.norm(noise),1e-15)
            p=unique(correct+noise)
            if p is not None: yield 'noise',f'noise_{level:g}_{i}',p
    for d in (1,2,4,8,16):
        for dy,dx in ((d,0),(-d,0),(0,d),(0,-d)):
            p=unique(shift(correct,(dy,dx),order=0,mode='constant',cval=0,prefilter=False))
            if p is not None: yield 'shift',f'shift_{dy}_{dx}',p

def install(lc,p):
    length=lc.numSensorPix+lc.numScenePix-1; h=np.fft.fft2(p,s=(length,length)); power=abs(h)**2; lam=lc.WIENER_FRACTION*power.max()
    lc._psf_cache.clear(); lc._psf_cache.update(psf=p,psf_fft=h,full_len=length,wiener_denom=power+max(lam,1e-15),**{'lambda':lam})

def direct(lc,y):
    cache=lc._get_psf_fft(); L=cache['full_len']; n=lc.numSensorPix; k=lc.numScenePix
    canvas=np.zeros((3,n,n)); off=(n-k)//2; canvas[:,off:off+k,off:off+k]=y.transpose(2,0,1)
    x=np.fft.fftshift(np.fft.ifft2(cache['psf_fft'].conj()*np.fft.fft2(canvas,s=(L,L),axes=(-2,-1))/cache['wiener_denom'],axes=(-2,-1)).real,axes=(-2,-1)); off=(L-k)//2; x=x[:,off:off+k,off:off+k]
    lo=x.min((-2,-1),keepdims=True); hi=x.max((-2,-1),keepdims=True)
    return ((x-lo)/np.maximum(hi-lo,1e-8)).transpose(1,2,0).astype(np.float32)

def v7(lc,y):
    t=torch.from_numpy(np.ascontiguousarray(y.transpose(2,0,1)))[None].float()
    return lc.partial_reconstruct_tensor_rev_V7_128(t)[0].cpu().numpy().transpose(1,2,0)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--output',type=Path,default=Path('results/psf_privacy_imagenet')); p.add_argument('--converter'); p.add_argument('--max-images',type=int,default=100); p.add_argument('--seed',type=int,default=42); p.add_argument('--trials',type=int,default=3); p.add_argument('--visuals',type=int,default=10); p.add_argument('--methods',nargs='+',choices=['direct','v7'],default=['direct','v7']); p.add_argument('--device',default='cpu'); p.add_argument('--no-lpips',action='store_true'); p.add_argument('--generate',action='store_true',help='Generate fresh measurements with correct converter instead of reading cached .npy'); a=p.parse_args()
    if min(a.max_images,a.trials)<1: p.error('Positive sample and trial counts required')
    lc=converter(a.converter); correct=lc._get_psf_fft()['psf'].copy(); keys=list(candidates(lc,a.seed,a.trials)); a.output.mkdir(parents=True,exist_ok=True)
    gtroot=a.root/'test_secret'; mr=a.root/'test_secret_lensless'; gt={}
    for f in sorted(gtroot.rglob('*')):
        if f.is_file() and f.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}:
            key=str(f.relative_to(gtroot).with_suffix(''))
            if key in gt: raise ValueError('Ambiguous scene '+key)
            gt[key]=f
    pool=sorted(gt if a.generate else [str(f.relative_to(mr).with_suffix('')) for f in mr.rglob('*.npy')]);
    if len(pool)<a.max_images: raise ValueError(f'Only {len(pool)} test samples')
    selected=random.Random(a.seed).sample(pool,a.max_images); score=scorer(a.no_lpips,a.device); rows=[]
    np.savez_compressed(a.output/'candidate_psfs.npz',**{n:v for _,n,v in keys})
    manifest={'samples':selected,'seed':a.seed,'root':str(a.root),'converter':lc.__name__,'converter_sha256':hashlib.sha256(Path(lc.__file__).read_bytes()).hexdigest(),'generated':a.generate,'methods':a.methods,'wiener_fraction':lc.WIENER_FRACTION,'candidates':[{'family':f,'name':n,'relative_psf_error':float(np.linalg.norm(v-correct)/np.linalg.norm(correct))} for f,n,v in keys]}
    (a.output/'sample_manifest.json').write_text(json.dumps(manifest,indent=2))
    try:
        with (a.output/'metrics.csv').open('w',newline='') as f:
            writer=None
            for i,key in enumerate(selected):
                install(lc,correct); im=Image.open(gt[key]).convert('RGB'); x=np.asarray(im.resize((lc.numScenePix,lc.numScenePix),Image.Resampling.BICUBIC),np.float32)/255
                generated=lc.convert_image_to_lensless_full(im); generated=lc.center_crop_hwc(generated,lc.numScenePix).astype(np.float32)/255
                if a.generate: y=generated
                else:
                    y=np.load(mr/(key+'.npy'),allow_pickle=False).astype(np.float32)
                    if y.shape==(3,lc.numScenePix,lc.numScenePix): y=y.transpose(1,2,0)
                if y.shape!=x.shape or not np.isfinite(y).all() or y.min()<-1e-6 or y.max()>1+1e-6: raise ValueError('Invalid measurement '+key)
                audit=float(np.mean(abs(y-generated))); y=np.clip(y,0,1); panels=[('RGB reference',x),('Fixed measurement',y)]
                for method in a.methods:
                    best=(-np.inf,None,None); clean=None
                    for family,name,psf in keys:
                        install(lc,psf); z=(direct if method=='direct' else v7)(lc,y)
                        if family=='correct': clean=z.copy(); panels.append((method+' correct',z))
                        for tag,target in [('rgb',x),('clean',clean)]:
                            d=score(z,target); row=dict(sample=key,method=method,reference=tag,family=family,candidate=name,measurement_audit_mae=audit,**d)
                            if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                            writer.writerow(row); rows.append(row)
                            if tag=='rgb' and family!='correct' and d['psnr']>best[0]: best=(d['psnr'],name,z.copy())
                    panels.append((f'{method} oracle PSNR: {best[1]}',best[2]))
                f.flush();
                if i<a.visuals: figure(a.output/f'{i:03}_comparison.png',panels)
                print(f'[{i+1}/{len(selected)}] {key}; cached vs regenerated MAE={audit:.6f}',flush=True)
    finally: install(lc,correct)
    summarize(a.output,rows)
if __name__=='__main__': main()
