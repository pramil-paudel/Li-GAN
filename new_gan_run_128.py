"""
new_gan_run_128.py  —  Improved GAN refiner for lensless steganography
======================================================================

Key changes from previous version:
  1. Wavelet-domain loss replaces raw L1 — preserves structure without blur
  2. Faster adversarial warmup (20% pivot, not 40%)
  3. VGG resized to 224 for correct feature scale
  4. D trains every 2 batches (not 4) at 0.25× G LR (not 0.1×)
  5. Charbonnier loss replaces L1 — differentiable, less gradient vanishing near zero
  6. Spectral-domain consistency loss — penalises FFT magnitude difference in LF band
  7. Optional: multi-scale generation target (secret + rec_lensless blend)
"""

import math
import os

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

from dataclasses import dataclass, field
from typing import List, Dict
from matplotlib.ticker import MaxNLocator

from torchvision.models import vgg16, VGG16_Weights

from stego_run import forward_h_r, print_log
from stego.Stego_Utlis import compute_metrics
from stego.SimpleGANTwo import (
    ConditionalGenerator, MultiScaleDiscriminator,
    d_loss_ms, g_adv_loss_ms, feature_matching_loss
)


# ─────────────────────────── tensor helpers ───────────────────────────────────

def to_m11(x):
    return x.mul(2.).sub(1.)

def to_01(x):
    return x.add(1.).mul(0.5)

def _scalar(v):
    return float(v.item()) if torch.is_tensor(v) else float(v)

def _to_grid_img(t):
    a = t.detach().cpu()
    if a.ndim == 4 and a.size(1) in (1, 3):
        a = a[0]
    if a.ndim == 3 and a.size(0) in (1, 3):
        a = a.permute(1, 2, 0)
    a = a.numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return a


# ─────────────────────────── running average ──────────────────────────────────

class Avg:
    def __init__(self):
        self.sum = 0.0
        self.cnt = 0

    def update(self, v, n=1):
        self.sum += float(v) * n
        self.cnt += n

    @property
    def avg(self):
        return self.sum / max(self.cnt, 1)


# ─────────────────────────── data utilities ───────────────────────────────────

def gan_swapped_zip(cover_loader, secret_loader, seed: int):
    rng = np.random.default_rng(seed)
    secret_batches = [b for b in secret_loader]
    idxs = np.arange(len(secret_batches))
    rng.shuffle(idxs)
    for i, cb in enumerate(cover_loader):
        sb = secret_batches[idxs[i % len(secret_batches)]]
        yield cb, sb


# ─────────────────────────── loss functions ───────────────────────────────────

def charbonnier_loss(pred, target, eps=1e-6):
    """Charbonnier loss — smooth L1 that doesn't vanish near zero."""
    return torch.sqrt((pred - target) ** 2 + eps ** 2).mean()


def wavelet_loss(pred, target):
    """
    Haar wavelet decomposition loss.
    Penalises LL (structure), LH/HL (edges), HH (texture) separately.
    This preserves sharpness better than raw L1/MSE which average everything.
    """
    def haar_2d(x):
        # x: (B, C, H, W) — H, W must be even
        ll = (x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] +
              x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2]) / 4.0
        lh = (x[:, :, 0::2, 0::2] + x[:, :, 0::2, 1::2] -
              x[:, :, 1::2, 0::2] - x[:, :, 1::2, 1::2]) / 4.0
        hl = (x[:, :, 0::2, 0::2] - x[:, :, 0::2, 1::2] +
              x[:, :, 1::2, 0::2] - x[:, :, 1::2, 1::2]) / 4.0
        hh = (x[:, :, 0::2, 0::2] - x[:, :, 0::2, 1::2] -
              x[:, :, 1::2, 0::2] + x[:, :, 1::2, 1::2]) / 4.0
        return ll, lh, hl, hh

    p_ll, p_lh, p_hl, p_hh = haar_2d(pred)
    t_ll, t_lh, t_hl, t_hh = haar_2d(target)

    # Structure (LL) gets more weight — this is what matters for recognition
    loss = (1.0 * charbonnier_loss(p_ll, t_ll) +
            0.5 * charbonnier_loss(p_lh, t_lh) +
            0.5 * charbonnier_loss(p_hl, t_hl) +
            0.2 * charbonnier_loss(p_hh, t_hh))
    return loss


def spectral_consistency_loss(pred, target, cutoff_frac=0.3):
    """
    FFT magnitude consistency in the LF band.
    Forces G to match the spectral shape of the target in frequencies
    that the PSF actually preserves — doesn't waste gradient on HF
    that the target itself doesn't have.
    """
    B, C, H, W = pred.shape
    cy, cx = H // 2, W // 2
    r_max = min(cy, cx)
    Y, X = torch.meshgrid(torch.arange(H, device=pred.device),
                           torch.arange(W, device=pred.device), indexing='ij')
    R = torch.sqrt((X - cx).float() ** 2 + (Y - cy).float() ** 2)
    mask = (R <= cutoff_frac * r_max).float()  # (H, W)

    loss = 0.0
    for c in range(C):
        fp = torch.fft.fftshift(torch.fft.fft2(pred[:, c]))
        ft = torch.fft.fftshift(torch.fft.fft2(target[:, c]))
        diff = (fp.abs() - ft.abs()) * mask.unsqueeze(0)
        loss = loss + diff.abs().mean()
    return loss / C


# ─────────────────────────── perceptual loss ──────────────────────────────────

class VGGPerceptual(torch.nn.Module):
    """VGG16 perceptual loss — now resizes to 224 for correct feature scale."""
    _CUT     = [4, 9, 16, 23]
    _WEIGHTS = [0.1, 0.2, 0.4, 0.3]

    def __init__(self, resize_to_224=True):   # ← changed default to True
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        cuts = self._CUT
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(*[vgg[i] for i in range(0,         cuts[0] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[0]+1, cuts[1] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[1]+1, cuts[2] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[2]+1, cuts[3] + 1)]),
        ])
        self.resize_to_224 = resize_to_224
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prep(self, x):
        if self.resize_to_224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, x):
        x = self._prep(x)
        feats, cur = [], x
        for blk in self.blocks:
            cur = blk(cur)
            feats.append(cur)
        return feats


def perceptual_loss(vgg: VGGPerceptual,
                    x01: torch.Tensor,
                    y01: torch.Tensor) -> torch.Tensor:
    """Multi-scale perceptual + CbCr chrominance."""
    feat_loss = 0.0
    for w, a, b in zip(vgg._WEIGHTS, vgg(x01), vgg(y01)):
        feat_loss = feat_loss + w * torch.mean(torch.abs(a - b))

    def rgb_to_cbcr(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        cb = -0.168736 * r - 0.331264 * g + 0.5      * b
        cr =  0.5      * r - 0.418688 * g - 0.081312 * b
        return torch.cat([cb, cr], dim=1)

    chroma = (rgb_to_cbcr(x01) - rgb_to_cbcr(y01)).abs().mean()
    return feat_loss + 0.15 * chroma   # ← reduced from 0.3 to let D drive color


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


def center_pad_to_256(img_128):
    C, H, W = img_128.shape
    assert H == 128 and W == 128
    out = torch.zeros((C, 256, 256), device=img_128.device, dtype=img_128.dtype)
    out[:, 64:192, 64:192] = img_128
    return out

def pad_batch_to_256(batch):
    return torch.stack([center_pad_to_256(x) for x in batch])


# ─────────────────────────── curriculum ───────────────────────────────────────

def compute_curriculum(epoch, total):
    """
    Faster warmup, stronger adversarial signal, wavelet replaces raw L1.

    Phase 1 (0–20%):  Pure reconstruction via wavelet + charbonnier + perceptual.
                      G learns structure and color without mode collapse risk.
    Phase 2 (20–100%): Adversarial + FM ramp in. Reconstruction decays slowly.
                       G refines toward photorealism while maintaining structure.
    """
    t = epoch / max(total - 1, 1)
    pivot = 0.20   # ← was 0.40 — faster adversarial onset

    if t < pivot:
        # Phase 1: pure reconstruction
        w_charb  = 8.0
        w_wav    = 4.0
        w_perc   = 3.0
        w_spec   = 1.0
        w_adv    = 0.0
        w_fm     = 0.0
    else:
        u = (t - pivot) / (1.0 - pivot)
        # Reconstruction decays but stays meaningful
        w_charb  = 8.0  * (1.0 - 0.6 * u)    # 8.0 → 3.2
        w_wav    = 4.0  * (1.0 - 0.5 * u)    # 4.0 → 2.0
        w_perc   = 3.0                         # constant
        w_spec   = 1.0  * (1.0 - 0.5 * u)    # 1.0 → 0.5
        # Adversarial ramps up more aggressively
        w_adv    = 0.8  * u                    # 0.0 → 0.8  (was 0.3)
        w_fm     = 1.5  * u                    # 0.0 → 1.5  (was 1.0)

    return w_charb, w_wav, w_perc, w_spec, w_adv, w_fm


def compute_d_controls(epoch):
    """D trains every 2 batches with mild noise."""
    return 2, 0.005   # ← was (4, 0.01) — D sees 2× more data, less noise


# ─────────────────────────── training history ─────────────────────────────────

@dataclass
class GanHistory:
    g_loss:  List[float] = field(default_factory=list)
    d_loss:  List[float] = field(default_factory=list)
    adv:     List[float] = field(default_factory=list)
    fm:      List[float] = field(default_factory=list)
    perc:    List[float] = field(default_factory=list)
    rec:     List[float] = field(default_factory=list)
    wav:     List[float] = field(default_factory=list)
    spec:    List[float] = field(default_factory=list)
    d_real:  List[float] = field(default_factory=list)
    d_fake:  List[float] = field(default_factory=list)
    w_adv:   List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        for key in self.__dataclass_fields__:
            getattr(self, key).append(float(stats.get(key, 0.0)))


# ─────────────────────────── train epoch ──────────────────────────────────────

def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer,
                    vgg: VGGPerceptual = None,
                    plateau_guard=None,
                    scaler_G=None, scaler_D=None):

    w_charb_e, w_wav_e, w_perc_e, w_spec_e, w_adv_epoch, w_fm_e = compute_curriculum(epoch, opt.gan_niter)
    d_stride, sigma_epoch = compute_d_controls(epoch)

    # LR reduction at phase boundary
    pivot_epoch = int(opt.gan_niter * 0.20)
    if epoch == pivot_epoch:
        for pg in optG.param_groups: pg['lr'] *= 0.5
        for pg in optD.param_groups: pg['lr'] *= 0.5
        print_log(f"[GAN] Phase 2 start — LRs halved at epoch {epoch}", logPath, debug=False)

    Hnet.eval(); Rnet.eval(); G.train(); D.train()
    Gm, Dm = Avg(), Avg()

    # accumulators
    sums = {k: 0.0 for k in ("adv", "fm", "perc", "rec", "wav", "spec", "d_real", "d_fake")}
    cnts = {k: 0   for k in sums}

    for batch_i, (cb, sb) in enumerate(gan_swapped_zip(cover_loader, secret_loader,
                                                        seed=opt.gan_perm_seed + epoch)):
        covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        with torch.no_grad():
            container, _, _, rev_secret, rev_partial, _, rec_lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=False
            )

        secret_target = rec_lensless
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:],
                                          mode="bicubic", align_corners=False)

        rev_partial_norm   = to_m11(rev_partial.clamp(0, 1))
        secret_target_norm = to_m11(secret_target.clamp(0, 1))

        # ── D step ───────────────────────────────────────────────────────
        if batch_i % d_stride == 0:
            optD.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = G(rev_partial_norm)

            real_in = add_instance_noise(secret_target_norm, sigma=sigma_epoch)
            fake_in = add_instance_noise(fake.detach(),      sigma=sigma_epoch)

            with torch.cuda.amp.autocast(enabled=scaler_D is not None):
                real_feats_ms = D(real_in)
                fake_feats_ms = D(fake_in)
                rp_feats_ms   = D(rev_partial_norm)
                loss_D = d_loss_ms(real_feats_ms, fake_feats_ms,
                                   rp_feats_ms=rp_feats_ms)
                d_real = sum(F.mse_loss(fs[-1], torch.ones_like(fs[-1]))
                             for fs in real_feats_ms) / len(real_feats_ms)
                d_fake = sum(F.mse_loss(fs[-1], torch.zeros_like(fs[-1]))
                             for fs in fake_feats_ms) / len(fake_feats_ms)

            if scaler_D is not None:
                scaler_D.scale(loss_D).backward()
                scaler_D.unscale_(optD)
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                scaler_D.step(optD); scaler_D.update()
            else:
                loss_D.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                optD.step()

            Dm.update(loss_D.item(), covers.size(0))
            sums["d_real"] += d_real.item(); cnts["d_real"] += 1
            sums["d_fake"] += d_fake.item(); cnts["d_fake"] += 1

        # ── G step ───────────────────────────────────────────────────────
        optG.zero_grad(set_to_none=True)

        w_charb, w_wav, w_perc, w_spec, w_adv_now, w_fm = compute_curriculum(epoch, opt.gan_niter)

        with torch.cuda.amp.autocast(enabled=scaler_G is not None):
            fake   = G(rev_partial_norm)
            fake01 = to_01(fake)
            tgt01  = to_01(secret_target_norm)

            # ── reconstruction losses ─────────────────────────────────
            charb = charbonnier_loss(fake01, tgt01)
            wav   = wavelet_loss(fake01, tgt01)
            p_loss = perceptual_loss(vgg, fake01.clamp(0, 1), tgt01.clamp(0, 1))
            spec  = spectral_consistency_loss(fake01, tgt01, cutoff_frac=0.3)

            # ── adversarial losses (phase 2 only) ─────────────────────
            adv = torch.tensor(0.0, device=device)
            fm  = torch.tensor(0.0, device=device)
            if w_adv_now > 0.0:
                fake_feats_ms = D(fake)
                adv = g_adv_loss_ms(fake_feats_ms)
                with torch.no_grad():
                    real_feats_ms = D(secret_target_norm)
                fm = feature_matching_loss(real_feats_ms, fake_feats_ms)

            loss_G = (w_charb  * charb  +
                      w_wav    * wav    +
                      w_perc   * p_loss +
                      w_spec   * spec   +
                      w_adv_now * adv   +
                      w_fm     * fm)

        if scaler_G is not None:
            scaler_G.scale(loss_G).backward()
            scaler_G.unscale_(optG)
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            scaler_G.step(optG); scaler_G.update()
        else:
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            optG.step()

        Gm.update(loss_G.item(), covers.size(0))
        for k, v in [("adv", adv), ("fm", fm), ("perc", p_loss),
                     ("rec", charb), ("wav", wav), ("spec", spec)]:
            sums[k] += _scalar(v); cnts[k] += 1

        # tensorboard
        step = epoch * 1000 + batch_i
        writer.add_scalar('gan/charb_term', _scalar(charb),  step)
        writer.add_scalar('gan/wav_term',   _scalar(wav),    step)
        writer.add_scalar('gan/perc_term',  _scalar(p_loss), step)
        writer.add_scalar('gan/spec_term',  _scalar(spec),   step)
        writer.add_scalar('gan/adv_term',   _scalar(adv),    step)
        writer.add_scalar('gan/fm_term',    _scalar(fm),     step)

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)

    return {
        "g_loss": Gm.avg,
        "d_loss": Dm.avg,
        "adv":    sums["adv"]    / max(1, cnts["adv"]),
        "fm":     sums["fm"]     / max(1, cnts["fm"]),
        "perc":   sums["perc"]   / max(1, cnts["perc"]),
        "rec":    sums["rec"]    / max(1, cnts["rec"]),
        "wav":    sums["wav"]    / max(1, cnts["wav"]),
        "spec":   sums["spec"]   / max(1, cnts["spec"]),
        "d_real": sums["d_real"] / max(1, cnts["d_real"]),
        "d_fake": sums["d_fake"] / max(1, cnts["d_fake"]),
        "w_adv":  w_adv_epoch,
    }


# ─────────────────────────── eval ─────────────────────────────────────────────

def gan_eval_once(kind, epoch, cover_loader, secret_loader,
                  Hnet, Rnet, G, device, outdir, logPath):
    Hnet.eval(); Rnet.eval(); G.eval()
    with torch.no_grad():
        cb = next(iter(cover_loader))
        sb = next(iter(secret_loader))
        covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        container, _, _, rev_secret, rev_partial, _, rec_lensless = forward_h_r(
            Hnet, Rnet, covers, secrets, device, stage_train=False
        )
        secret_target = rec_lensless
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:],
                                          mode="bicubic", align_corners=False)

        rev_partial_c = rev_partial.clamp(0, 1)
        gan_out       = to_01(G(to_m11(rev_partial_c))).clamp(0, 1)

        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
        plot_grid_gan(covers, container, secret_target.clamp(0, 1),
                      rev_partial_c, gan_out,
                      save_path, n=min(5, covers.size(0)))
        print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)


# ─────────────────────────── plotting (unchanged) ─────────────────────────────

def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out,
                  save_path, n=6, crop_border: int = 0, force_range: str = None):

    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output"]
    n = min(n, cover.size(0))

    # ── Resize cover/cont to 128 for display if needed ────────────────
    # Everything displayed at 128×128 — no black borders anywhere
    def _to_128(t):
        if t.shape[-1] != 128 or t.shape[-2] != 128:
            return F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=False)
        return t

    cover_128   = _to_128(cover.detach())
    cont_128    = _to_128(cont.detach())
    secret_128  = _to_128(secret_clean.detach())
    partial_128 = pad_batch_to_256(rev_partial.detach())  # already 128
    gan_128     = gan_out.detach()        # already 128

    stacks = [cover_128, cont_128, secret_128, partial_128, gan_128]

    # ── Metrics at 128×128 — no padding artifacts ─────────────────────
    mets = compute_metrics(secret_128[:n], gan_128[:n],
                           crop_border=crop_border, force_range=force_range)
    psnrs = np.array([m["PSNR"] for m in mets], dtype=float)
    ssims = np.array([m["SSIM"] for m in mets], dtype=float)
    rmses = np.array([m["RMSE"] for m in mets], dtype=float)

    partial_mets = compute_metrics(secret_128[:n], partial_128[:n])
    partial_psnrs = np.array([m["PSNR"] for m in partial_mets], dtype=float)

    # ── rest unchanged ────────────────────────────────────────────────
    r = len(stacks) + 1
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=110)
    fig.patch.set_facecolor("#f8f9fa")
    if r == 1: axes = np.array([axes])
    if n == 1: axes = axes.reshape(r, 1)

    for i, (row_title, stack) in enumerate(zip(titles, stacks)):
        for j in range(n):
            ax = axes[i, j]
            ax.axis("off")
            ax.set_facecolor("#ffffff")
            ax.imshow(_to_grid_img(stack[j]), interpolation="nearest")
            if i == 0:
                ax.set_title(f"#{j + 1}", fontsize=11)
        axes[i, 0].annotate(row_title, xy=(0, 0.5), xytext=(-42, 0),
                             xycoords='axes fraction', textcoords='offset points',
                             ha='right', va='center', fontsize=10, fontweight='bold')

    i = r - 1
    for j in range(n):
        ax = axes[i, j]
        ax.clear(); ax.axis("off"); ax.set_facecolor("#f8f9fa")
        delta = psnrs[j] - partial_psnrs[j]
        sign = "+" if delta >= 0 else ""
        txt = (f"PSNR : {psnrs[j]:.2f} dB ({sign}{delta:.2f})\n"
               f"SSIM : {ssims[j]:.3f}\n"
               f"RMSE : {rmses[j]:.2f}\n"
               f"Base : {partial_psnrs[j]:.2f} dB")
        ax.text(0.03, 0.95, txt, transform=ax.transAxes, va="top", ha="left",
                family="monospace", fontsize=9, linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#d9d9d9"))

    axes[i, 0].annotate("Metrics\n(vs GAN / Base)", xy=(0, 0.5), xytext=(-42, 0),
                          xycoords='axes fraction', textcoords='offset points',
                          ha='right', va='center', fontsize=10, fontweight='bold')

    psnr_m = psnrs.mean(); ssim_m = ssims.mean()
    rmse_m = rmses.mean(); base_m = partial_psnrs.mean()
    fig.suptitle(f"GAN Grid — PSNR {psnr_m:.2f} dB  SSIM {ssim_m:.3f}  RMSE {rmse_m:.2f}"
                 f"  |  Baseline {base_m:.2f} dB",
                 fontsize=13, y=0.995, fontweight="bold")
    plt.tight_layout(pad=1.6, h_pad=1.2)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_gan_training(history, outdir, fname="gan_training_curves.png",
                      keep_every_epoch=False, epoch=None):
    mpl.rcParams.update({
        "font.size": 12, "font.family": "DejaVu Sans",
        "axes.titlesize": 14, "axes.labelsize": 12,
        "axes.edgecolor": "#444444", "axes.linewidth": 1.0,
        "axes.grid": True, "grid.color": "#CCCCCC", "grid.alpha": 0.4,
        "legend.frameon": False, "lines.linewidth": 2.2,
        "savefig.dpi": 110,
    })
    os.makedirs(outdir, exist_ok=True)
    x = list(range(len(history.g_loss)))
    if not x: return None

    fig, axes = plt.subplots(5, 1, figsize=(10, 16), dpi=110)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].plot(x, history.g_loss, label="G loss")
    axes[0].plot(x, history.d_loss, label="D loss")
    axes[0].set_title("Generator vs Discriminator Loss")
    axes[0].legend()

    axes[1].plot(x, history.adv,  label="adv")
    axes[1].plot(x, history.fm,   label="feat match")
    axes[1].plot(x, history.perc, label="perc (VGG)")
    axes[1].plot(x, history.rec,  label="charbonnier")
    axes[1].set_title("Generator Terms")
    axes[1].legend()

    axes[2].plot(x, history.wav,  label="wavelet", color="tab:purple")
    axes[2].plot(x, history.spec, label="spectral", color="tab:brown")
    axes[2].set_title("Frequency-Domain Losses")
    axes[2].legend()

    axes[3].plot(x, history.d_real, label="D real")
    axes[3].plot(x, history.d_fake, label="D fake")
    axes[3].plot(x, history.d_loss, label="D total", ls="--")
    axes[3].set_title("Discriminator Terms")
    axes[3].legend()

    axes[4].plot(x, history.w_adv, label="w_adv")
    axes[4].set_title("Adversarial Weight Schedule")
    axes[4].legend()

    fig.suptitle("GAN Training Summary", fontsize=16, weight="bold", y=1.01)
    plt.tight_layout(pad=2.0, h_pad=2.0)

    if keep_every_epoch and epoch is not None:
        fname = f"gan_training_curves_e{epoch:03d}.png"
    save_path = os.path.join(outdir, fname)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ─────────────────────────── build ────────────────────────────────────────────

def build_gan(device, opt):
    G = ConditionalGenerator(base=64, style_dim=512).to(device)
    with torch.no_grad():
        _ = G(torch.zeros(1, 3, 128, 128, device=device))

    D = MultiScaleDiscriminator(in_ch=3, base=64).to(device)
    with torch.no_grad():
        _ = D(torch.zeros(1, 3, 128, 128, device=device))

    # D at 0.25× G LR (was 0.1×) — D needs to learn faster to provide useful gradients
    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr,        betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.25, betas=(0.5, 0.999))
    return G, D, optG, optD