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
from collections import deque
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


# ─────────────────────────── schedules ───────────────────────────────────────

def compute_adv_weights(epoch, total, warm=0.05):
    # kept for compat — actual weights come from compute_curriculum
    return compute_curriculum(epoch, total)[3]  # w_adv


def compute_d_controls(epoch):
    """D trains every 4 batches — strong enough to be a good teacher."""
    return 4, 0.01


def g_sched_fn(epoch, total):
    warm = 3
    if epoch < warm:
        return (epoch + 1) / warm
    t = min(1.0, (epoch - warm) / max(1, total - 1 - warm))
    return 0.5 + 0.5 * 0.5 * (1 + math.cos(math.pi * t))


# ─────────────────────────── perceptual loss ──────────────────────────────────

class VGGPerceptual(torch.nn.Module):
    """
    VGG16 perceptual loss at 4 scales.
    relu3_3 and relu4_3 capture grid-scale structure.
    _prep is NOT @torch.no_grad() — must stay in autograd graph.
    """
    _CUT     = [4, 9, 16, 23]
    _WEIGHTS = [0.1, 0.2, 0.4, 0.3]

    def __init__(self, resize_to_224=False):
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
    """Multi-scale RGB perceptual + CbCr chrominance anchor."""
    feat_loss = 0.0
    for w, a, b in zip(vgg._WEIGHTS, vgg(x01), vgg(y01)):
        feat_loss = feat_loss + w * torch.mean(torch.abs(a - b))

    def rgb_to_cbcr(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        cb = -0.168736 * r - 0.331264 * g + 0.5      * b
        cr =  0.5      * r - 0.418688 * g - 0.081312 * b
        return torch.cat([cb, cr], dim=1)

    chroma = (rgb_to_cbcr(x01) - rgb_to_cbcr(y01)).abs().mean()
    return feat_loss + 0.3 * chroma


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


def tv_loss(x):
    return ((x[..., 1:, :] - x[..., :-1, :]).abs().mean() +
            (x[..., :, 1:] - x[..., :, :-1]).abs().mean())

def center_pad_to_256(img_128):
    """
    img_128: (C,128,128)
    returns: (C,256,256) with center placement
    """
    C, H, W = img_128.shape
    assert H == 128 and W == 128, f"Expected 128x128, got {H}x{W}"

    out = torch.zeros((C, 256, 256), device=img_128.device, dtype=img_128.dtype)
    s = 64
    out[:, s:s+128, s:s+128] = img_128
    return out


def pad_batch_to_256(batch):
    """
    batch: (B,C,128,128)
    """
    return torch.stack([center_pad_to_256(x) for x in batch])


# -------------------- Main plotting --------------------
def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out,
                  save_path, n=6, crop_border: int = 0, force_range: str = None):

    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output"]
    n = min(n, cover.size(0))

    # -------------------- PAD EVERYTHING --------------------
    secret_256      = pad_batch_to_256(secret_clean.detach())
    rev_partial_256 = pad_batch_to_256(rev_partial.detach())
    gan_out_256     = pad_batch_to_256(gan_out.detach())

    stacks = [
        cover,
        cont,
        secret_256,
        rev_partial_256,
        gan_out_256
    ]

    # -------------------- METRICS (FIXED) --------------------
    mets = compute_metrics(
        secret_256[:n],
        gan_out_256[:n],
        crop_border=crop_border,
        force_range=force_range
    )

    psnrs = np.array([m["PSNR"] for m in mets], dtype=float)
    ssims = np.array([m["SSIM"] for m in mets], dtype=float)
    rmses = np.array([m["RMSE"] for m in mets], dtype=float)

    # baseline (partial)
    partial_mets = compute_metrics(
        secret_256[:n],
        rev_partial_256[:n]
    )
    partial_psnrs = np.array([m["PSNR"] for m in partial_mets], dtype=float)

    # -------------------- PLOTTING --------------------
    r = len(stacks) + 1
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=110)

    fig.patch.set_facecolor("#f8f9fa")

    if r == 1:
        axes = np.array([axes])
    if n == 1:
        axes = axes.reshape(r, 1)

    for i, (row_title, stack) in enumerate(zip(titles, stacks)):
        for j in range(n):
            ax = axes[i, j]
            ax.axis("off")
            ax.set_facecolor("#ffffff")

            ax.imshow(_to_grid_img(stack[j]), interpolation="nearest")

            if i == 0:
                ax.set_title(f"#{j + 1}", fontsize=11)

        axes[i, 0].annotate(
            row_title,
            xy=(0, 0.5),
            xytext=(-42, 0),
            xycoords='axes fraction',
            textcoords='offset points',
            ha='right',
            va='center',
            fontsize=10,
            fontweight='bold'
        )

    # -------------------- METRIC ROW --------------------
    i = r - 1
    for j in range(n):
        ax = axes[i, j]
        ax.clear()
        ax.axis("off")
        ax.set_facecolor("#f8f9fa")

        delta = psnrs[j] - partial_psnrs[j]
        sign = "+" if delta >= 0 else ""

        txt = (
            f"PSNR : {psnrs[j]:.2f} dB ({sign}{delta:.2f})\n"
            f"SSIM : {ssims[j]:.3f}\n"
            f"RMSE : {rmses[j]:.2f}\n"
            f"Base : {partial_psnrs[j]:.2f} dB"
        )

        ax.text(
            0.03, 0.95, txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            family="monospace",
            fontsize=9,
            linespacing=1.15,
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#ffffff",
                edgecolor="#d9d9d9"
            )
        )

    axes[i, 0].annotate(
        "Metrics\n(vs GAN / Base)",
        xy=(0, 0.5),
        xytext=(-42, 0),
        xycoords='axes fraction',
        textcoords='offset points',
        ha='right',
        va='center',
        fontsize=10,
        fontweight='bold'
    )

    # -------------------- SUMMARY --------------------
    psnr_m = psnrs.mean()
    ssim_m = ssims.mean()
    rmse_m = rmses.mean()
    base_m = partial_psnrs.mean()

    fig.suptitle(
        f"GAN Grid — PSNR {psnr_m:.2f} dB  SSIM {ssim_m:.3f}  RMSE {rmse_m:.2f}"
        f"  |  Baseline {base_m:.2f} dB",
        fontsize=13,
        y=0.995,
        fontweight="bold"
    )

    plt.tight_layout(pad=1.6, h_pad=1.2)

    outdir = os.path.dirname(save_path)
    if outdir:
        os.makedirs(outdir, exist_ok=True)

    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_gan_training(history, outdir, fname="gan_training_curves.png",
                      keep_every_epoch=False, epoch=None):
    mpl.rcParams.update({
        "font.size": 12, "font.family": "DejaVu Sans",
        "axes.titlesize": 14, "axes.labelsize": 12,
        "axes.edgecolor": "#444444", "axes.linewidth": 1.0,
        "axes.grid": True, "grid.color": "#CCCCCC", "grid.alpha": 0.4,
        "legend.frameon": False, "legend.loc": "best",
        "lines.linewidth": 2.2, "lines.solid_capstyle": "round",
        "axes.titlepad": 10, "axes.labelpad": 6, "savefig.dpi": 110,
    })
    os.makedirs(outdir, exist_ok=True)
    x = list(range(len(history.g_loss)))
    if not x:
        return None

    fig, axes = plt.subplots(4, 1, figsize=(10, 13), dpi=110)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].plot(x, history.g_loss, label="G loss")
    axes[0].plot(x, history.d_loss, label="D loss")
    axes[0].set_title("Generator vs Discriminator Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()

    axes[1].plot(x, history.adv,  label="adv (LSGAN)")
    axes[1].plot(x, history.fm,   label="feat match")
    axes[1].plot(x, history.perc, label="perc (VGG)")
    axes[1].plot(x, history.rec,  label="colour anchor (L1)")
    axes[1].set_title("Generator Terms")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Value"); axes[1].legend()

    axes[2].plot(x, history.d_real, label="D real")
    axes[2].plot(x, history.d_fake, label="D fake")
    axes[2].plot(x, history.d_loss, label="D total", linestyle="--")
    axes[2].set_title("Discriminator Terms")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Loss"); axes[2].legend()

    axes[3].plot(x, history.w_adv, label="w_adv")
    axes[3].set_title("Adversarial Weight Schedule")
    axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("Weight"); axes[3].legend()

    fig.suptitle("GAN Training Summary", fontsize=16, weight="bold", y=1.02)
    plt.tight_layout(pad=2.0, h_pad=2.0)

    if keep_every_epoch and epoch is not None:
        fname = f"gan_training_curves_e{epoch:03d}.png"
    save_path = os.path.join(outdir, fname)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ─────────────────────────── training history ─────────────────────────────────

@dataclass
class GanHistory:
    g_loss:  List[float] = field(default_factory=list)
    d_loss:  List[float] = field(default_factory=list)
    adv:     List[float] = field(default_factory=list)
    fm:      List[float] = field(default_factory=list)
    perc:    List[float] = field(default_factory=list)
    rec:     List[float] = field(default_factory=list)
    d_real:  List[float] = field(default_factory=list)
    d_fake:  List[float] = field(default_factory=list)
    w_adv:   List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        for key in ("g_loss", "d_loss", "adv", "fm", "perc",
                    "rec", "d_real", "d_fake", "w_adv"):
            getattr(self, key).append(float(stats[key]))


# ─────────────────────────── train / eval ─────────────────────────────────────

# ─────────────────────────── curriculum loss schedule ────────────────────────
#
# Phase 1 (0 - 40%): Pure reconstruction
#   G learns to remove artifact and correct colour via L1 + perceptual.
#   No adversarial — G builds a clean foundation first.
#   Expected: 22-23 dB by epoch 40.
#
# Phase 2 (40% - 100%): Generative refinement
#   L1/MSE decay, adversarial + FM ramp in.
#   G refines the clean foundation toward photorealism.
#   Expected: 24-25 dB by epoch 100.

def compute_curriculum(epoch, total):
    t = epoch / max(total - 1, 1)
    pivot = 0.4

    if t < pivot:
        # Phase 1: pure reconstruction
        w_l1   = 10.0
        w_mse  = 5.0
        w_perc = 2.0
        w_adv  = 0.0
        w_fm   = 0.0
    else:
        # Phase 2: reconstruction stays strong, adversarial ramps slowly
        u = (t - pivot) / (1.0 - pivot)   # 0 -> 1 over phase 2
        w_l1   = 10.0 * (1.0 - 0.5 * u)   # 10.0 -> 5.0  (was -> 1.0)
        w_mse  = 5.0  * (1.0 - 0.5 * u)   # 5.0  -> 2.5  (was -> 0.0)
        w_perc = 2.0                        # constant
        w_adv  = 0.3 * u                    # 0.0  -> 0.3  (was -> 1.0)
        w_fm   = 1.0 * u                    # 0.0  -> 1.0  (was -> 2.0)

    return w_l1, w_mse, w_perc, w_adv, w_fm


def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer,
                    vgg: VGGPerceptual = None,
                    plateau_guard=None,     # unused in generation mode
                    scaler_G=None, scaler_D=None):

    w_l1_e, w_mse_e, w_perc_e, w_adv_epoch, w_fm_e = compute_curriculum(epoch, opt.gan_niter)
    d_stride, sigma_epoch = compute_d_controls(epoch)

    # halve both LRs when entering phase 2 — G needs stability, D is already trained
    pivot_epoch = int(opt.gan_niter * 0.4)
    if epoch == pivot_epoch:
        for pg in optG.param_groups: pg['lr'] *= 0.5
        for pg in optD.param_groups: pg['lr'] *= 0.5
        print_log(f"[GAN] Phase 2 start — LRs halved at epoch {epoch}", logPath, debug=False)

    Hnet.eval(); Rnet.eval(); G.train(); D.train()
    Gm, Dm = Avg(), Avg()

    writer.add_scalar('gan/w_adv',    w_adv_epoch, epoch)
    writer.add_scalar('gan/w_l1',     w_l1_e,      epoch)
    writer.add_scalar('gan/w_perc',   w_perc_e,    epoch)
    writer.add_scalar('gan/d_stride', d_stride,     epoch)

    adv_sum = fm_sum = perc_sum = rec_sum = 0.0
    dreal_sum = dfake_sum = 0.0
    n_adv = n_fm = n_perc = n_rec = n_dreal = n_dfake = 0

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

        # ── D step ───────────────────────────────────────────────────────────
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
            dreal_sum += float(d_real.item()); n_dreal += 1
            dfake_sum += float(d_fake.item()); n_dfake += 1
            writer.add_scalar('gan/d_real', d_real.item(), epoch * 1000 + batch_i)
            writer.add_scalar('gan/d_fake', d_fake.item(), epoch * 1000 + batch_i)

        # ── G step ───────────────────────────────────────────────────────────
        optG.zero_grad(set_to_none=True)

        w_l1, w_mse, w_perc, w_adv_now, w_fm = compute_curriculum(epoch, opt.gan_niter)

        with torch.cuda.amp.autocast(enabled=scaler_G is not None):
            fake   = G(rev_partial_norm)
            fake01 = to_01(fake)
            tgt01  = to_01(secret_target_norm)

            # reconstruction (phase 1 dominant, decays in phase 2)
            l1_loss  = (fake01 - tgt01).abs().mean()
            mse_loss = F.mse_loss(fake01, tgt01)

            # perceptual — constant throughout
            p_loss = perceptual_loss(vgg, fake01.clamp(0, 1), tgt01.clamp(0, 1))

            # adversarial + FM (phase 2 only, zero in phase 1)
            adv = torch.tensor(0.0, device=device)
            fm  = torch.tensor(0.0, device=device)
            if w_adv_now > 0.0:
                fake_feats_ms = D(fake)
                adv = g_adv_loss_ms(fake_feats_ms)
                with torch.no_grad():
                    real_feats_ms = D(secret_target_norm)
                fm = feature_matching_loss(real_feats_ms, fake_feats_ms)

            loss_G = (w_l1       * l1_loss  +
                      w_mse      * mse_loss  +
                      w_perc     * p_loss    +
                      w_adv_now  * adv       +
                      w_fm       * fm)

        if scaler_G is not None:
            scaler_G.scale(loss_G).backward()
            scaler_G.unscale_(optG)
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            scaler_G.step(optG); scaler_G.update()
        else:
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            optG.step()

        writer.add_scalar('gan/l1_term',   _scalar(l1_loss),  epoch * 1000 + batch_i)
        writer.add_scalar('gan/mse_term',  _scalar(mse_loss), epoch * 1000 + batch_i)
        writer.add_scalar('gan/perc_term', _scalar(p_loss),   epoch * 1000 + batch_i)
        writer.add_scalar('gan/adv_term',  _scalar(adv),      epoch * 1000 + batch_i)
        writer.add_scalar('gan/fm_term',   _scalar(fm),       epoch * 1000 + batch_i)

        Gm.update(loss_G.item(), covers.size(0))
        adv_sum  += float(adv.item());      n_adv  += 1
        fm_sum   += float(fm.item());       n_fm   += 1
        perc_sum += float(p_loss.item());   n_perc += 1
        rec_sum  += float(l1_loss.item());  n_rec  += 1

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)

    w_l1, w_mse, w_perc, w_adv_now, w_fm = compute_curriculum(epoch, opt.gan_niter)
    return {
        "g_loss": Gm.avg,
        "d_loss": Dm.avg,
        "adv":    adv_sum  / max(1, n_adv),
        "fm":     fm_sum   / max(1, n_fm),
        "perc":   perc_sum / max(1, n_perc),
        "rec":    rec_sum  / max(1, n_rec),
        "d_real": dreal_sum / max(1, n_dreal),
        "d_fake": dfake_sum / max(1, n_dfake),
        "w_adv":  w_adv_now,
        "l1_lambda": w_l1,
        "w_perc":    w_perc,
    }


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


# ─────────────────────────── build ────────────────────────────────────────────

def build_gan(device, opt):
    G = ConditionalGenerator(base=64, style_dim=512).to(device)
    with torch.no_grad():
        _ = G(torch.zeros(1, 3, 128, 128, device=device))

    D = MultiScaleDiscriminator(in_ch=3, base=64).to(device)
    with torch.no_grad():
        _ = D(torch.zeros(1, 3, 128, 128, device=device))

    # D at 0.1x G LR — D learns boundary quickly, keeping it slow
    # prevents it dominating G's adversarial signal in phase 2
    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr,       betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.1, betas=(0.5, 0.999))
    return G, D, optG, optD