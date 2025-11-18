# gan_run.py
# Post-phase refiner GAN: utilities, train loop, and qualitative eval.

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

from stego_run import forward_h_r, print_log  # reuse core forward & logging
from stego.Stego_Utlis import compute_metrics
from stego.SimpleGAN import UNetRefiner, PatchDiscriminator64


# -------------------------- helpers --------------------------
def to_m11(x):  # [0,1] -> [-1,1]
    return x.mul(2.).sub(1.)


def to_01(x):  # [-1,1] -> [0,1]
    return x.add(1.).mul(0.5)


def _scalar(v):
    """Convert tensor → float safely for logging."""
    return float(v.item()) if torch.is_tensor(v) else float(v)


class Avg:
    def __init__(self): self.sum = 0.0; self.cnt = 0

    def update(self, v, n=1): self.sum += float(v) * n; self.cnt += n

    @property
    def avg(self): return self.sum / max(self.cnt, 1)


def gan_swapped_zip(cover_loader, secret_loader, seed: int):
    rng = np.random.default_rng(seed)
    secret_batches = [b for b in secret_loader]
    idxs = np.arange(len(secret_batches))
    rng.shuffle(idxs)
    for i, cb in enumerate(cover_loader):
        sb = secret_batches[idxs[i % len(secret_batches)]]
        yield cb, sb


def l1_lambda_schedule(epoch: int, total: int, high: float, low: float = 3.0) -> float:
    """Cosine decay: high → low over total epochs."""
    if total <= 1: return low
    t = min(max(epoch / (total - 1), 0.0), 1.0)
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t))


def compute_l1_lambda(epoch, total, high=12.0, low=1.0,
                      pivot=0.4, mse_start=0.45, mse_max_share=0.8):
    """
    Structural control:
    - L1 decays early for stability and structure.
    - MSE share ramps after ~55% for PSNR.
    Returns: (lambda_l1, alpha_mse)
    """
    if total <= 1:
        return low, mse_max_share

    # L1 decay to 'low' by pivot fraction
    t_l1 = min(epoch / max(1, int(total * pivot)), 1.0)
    lambda_l1 = low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t_l1))

    # MSE share ramp
    t = epoch / (total - 1)
    if t <= mse_start:
        alpha_mse = 0.0
    else:
        u = (t - mse_start) / max(1e-6, 1.0 - mse_start)
        alpha_mse = mse_max_share * 0.5 * (1 - math.cos(math.pi * min(1.0, u)))

    return float(lambda_l1), float(alpha_mse)


# --- gentler adversarial schedule (very mild) ---
def compute_w_adv(epoch, total, peak=0.15, warm=0.25, hold=0.35, end=0.03):
    T = max(total - 1, 1)
    t = epoch / T
    base = 0.01
    if t < warm:
        return base + (peak - base) * 0.5 * (1 - math.cos(math.pi * t / warm))
    if t < warm + hold:
        return float(peak)
    u = (t - warm - hold) / max(1e-6, 1.0 - (warm + hold))
    return float(end + (peak - end) * 0.5 * (1 + math.cos(math.pi * min(1.0, u))))


# --- decaying perceptual weight, tied to adv, returns (w_perc, w_adv_now) ---
def compute_w_perc(epoch, total, tie=1.0, max_w=0.12, decay_start=0.6):
    w_adv_now = compute_w_adv(epoch, total)
    t = epoch / max(total - 1, 1)
    if t > decay_start:
        u = (t - decay_start) / max(1e-6, 1.0 - decay_start)
        decay = 0.5 * (1 + math.cos(math.pi * min(1.0, u)))  # → 0 at end
        w_adv_now *= decay
    w_perc = min(max_w, tie * w_adv_now)
    # light EMA to avoid jitter
    if not hasattr(compute_w_perc, "_ema"):
        compute_w_perc._ema = w_perc
    compute_w_perc._ema = 0.85 * compute_w_perc._ema + 0.15 * w_perc
    return float(compute_w_perc._ema), float(w_adv_now)


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0: return x
    return x + sigma * torch.randn_like(x)


def compute_d_controls(epoch, cycle_len=20):
    phase = (epoch % cycle_len) / max(1, cycle_len)
    d_strength = 0.5 * (1.0 - math.cos(2 * math.pi * phase))  # 0..1
    stride_min, stride_max = 3, 9
    d_stride = int(round(stride_max - d_strength * (stride_max - stride_min)))
    sigma = 0.00 + d_strength * (0.06 - 0.00)
    return d_stride, sigma


def g_sched(epoch, total):
    warm = 3
    if epoch < warm: return (epoch + 1) / warm
    t = min(1.0, (epoch - warm) / max(1, total - 1 - warm))
    return 0.30 + 0.70 * 0.5 * (1 + math.cos(math.pi * t))


# --- small utilities ---
def _mean_rgb(x):  # colour anchor helper
    return x.mean(dim=[2, 3], keepdim=True)


def _to_grid_img(t):
    a = t.detach().cpu()
    if a.ndim == 4 and a.size(1) in (1, 3): a = a[0]
    if a.ndim == 3 and a.size(0) in (1, 3): a = a.permute(1, 2, 0)
    a = a.numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return a


def d_hinge_losses(pred_real, pred_fake):
    d_real = F.relu(1.0 - pred_real).mean()
    d_fake = F.relu(1.0 + pred_fake).mean()
    return d_real, d_fake, (d_real + d_fake)


def g_hinge_loss(pred_fake):
    return -pred_fake.mean()


# --------------------------- Feature Extractor -------------------
class VGGPerceptual(torch.nn.Module):
    """
    Lightweight VGG16 feature extractor for perceptual loss (frozen).
    """

    def __init__(self, resize_to_224=False):
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if VGG16_Weights is not None else None
        vgg = vgg16(weights=weights).features.eval()
        for p in vgg.parameters(): p.requires_grad_(False)
        # slices: relu1_2, relu2_2, relu3_3, relu4_3
        cut_idx = [4, 9, 16, 23]
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(*[vgg[i] for i in range(0, cut_idx[0] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cut_idx[0] + 1, cut_idx[1] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cut_idx[1] + 1, cut_idx[2] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cut_idx[2] + 1, cut_idx[3] + 1)]),
        ])
        self.resize_to_224 = resize_to_224
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def _prep(self, x):  # x in [0,1]
        if self.resize_to_224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, x):  # x in [0,1], 3ch
        x = self._prep(x)
        feats, cur = [], x
        for blk in self.blocks:
            cur = blk(cur)
            feats.append(cur)
        return feats


# --- Y-only perceptual to avoid colour tug-of-war ---
def rgb_to_y(x01):
    r, g, b = x01[:, 0:1], x01[:, 1:2], x01[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def perceptual_loss(vgg: VGGPerceptual, x01: torch.Tensor, y01: torch.Tensor) -> torch.Tensor:
    xY = rgb_to_y(x01).repeat(1, 3, 1, 1)
    yY = rgb_to_y(y01).repeat(1, 3, 1, 1)
    fx = vgg(xY)
    fy = vgg(yY)
    loss = 0.0
    for a, b in zip(fx, fy):
        loss = loss + torch.mean(torch.abs(a - b))
    return loss


# --- Optional: tiny TV loss to tame ringing ---
def tv_loss(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


# --- Plateau guard to damp adv/perc when stalled ---
from collections import deque


class PlateauGuard:
    def __init__(self, patience=8, eps=2e-4):
        self.hist = deque(maxlen=patience);
        self.eps = eps

    def update(self, val):
        self.hist.append(float(val))
        if len(self.hist) < self.hist.maxlen: return False
        return (max(self.hist) - min(self.hist)) < self.eps


# --- Feature matching fallback when D is strong ---
def discriminator_features(D, x):
    feats = []
    try:
        # try to walk children; capture activations post-conv/norm
        cur = x
        for m in D.children():
            cur = m(cur)
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.GroupNorm, nn.LeakyReLU)):
                feats.append(cur)
    except Exception:
        # safe fallback: single penultimate feature by reusing D forward if it exposes it
        feats = [D(x)]
    return feats


# -------------------------- visualization --------------------------
def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out, save_path, n=6,
                  crop_border: int = 0, force_range: str = None):
    import numpy as np
    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output"]
    stacks = [cover, cont, secret_clean, rev_partial, gan_out]
    n = min(n, cover.size(0))

    # metrics for Secret vs GAN
    mets = compute_metrics(secret_clean[:n], gan_out[:n],
                           crop_border=crop_border, force_range=force_range)
    psnrs = np.array([m["PSNR"] for m in mets], dtype=float)
    ssims = np.array([m["SSIM"] for m in mets], dtype=float)
    rmses = np.array([m["RMSE"] for m in mets], dtype=float)
    psnr_m, ssim_m, rmse_m = psnrs.mean(), ssims.mean(), rmses.mean()

    r = len(stacks) + 1
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=110)
    fig.patch.set_facecolor("#f8f9fa")
    if r == 1: axes = np.array([axes])
    if n == 1: axes = axes.reshape(r, 1)

    # image rows
    for i in range(len(stacks)):
        row_title, stack = titles[i], stacks[i]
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

    # metrics row
    i = r - 1
    for j in range(n):
        ax = axes[i, j]
        ax.clear();
        ax.axis("off");
        ax.set_facecolor("#f8f9fa")
        txt = (
            f"PSNR : {psnrs[j]:.2f} dB\n"
            f"SSIM : {ssims[j]:.3f}\n"
            f"RMSE : {rmses[j]:.2f}"
        )
        ax.text(0.03, 0.95, txt, transform=ax.transAxes,
                va="top", ha="left", family="monospace", fontsize=10, linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#d9d9d9"))
    axes[i, 0].annotate("Metrics\n(Secret vs GAN)", xy=(0, 0.5), xytext=(-42, 0),
                        xycoords='axes fraction', textcoords='offset points',
                        ha='right', va='center', fontsize=10, fontweight='bold')

    fig.suptitle(f"GAN Grid — Avg PSNR {psnr_m:.2f} dB • SSIM {ssim_m:.3f} • RMSE {rmse_m:.2f}",
                 fontsize=14, y=0.995, fontweight="bold")
    plt.tight_layout(pad=1.6, h_pad=1.2)

    outdir = os.path.dirname(save_path)
    if outdir: os.makedirs(outdir, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_gan_training(history, outdir: str, fname: str = "gan_training_curves.png",
                      keep_every_epoch: bool = False, epoch: int = None):
    mpl.rcParams.update({
        "font.size": 12, "font.family": "DejaVu Sans",
        "axes.titlesize": 14, "axes.labelsize": 12,
        "axes.edgecolor": "#444444", "axes.linewidth": 1.0,
        "axes.grid": True, "grid.color": "#CCCCCC", "grid.alpha": 0.4,
        "legend.frameon": False, "legend.loc": "best",
        "lines.linewidth": 2.2, "lines.solid_capstyle": "round",
        "axes.titlepad": 10, "axes.labelpad": 6, "savefig.dpi": 110,
    })
    COLOR_CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c",
                   "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=COLOR_CYCLE)

    os.makedirs(outdir, exist_ok=True)
    x = list(range(len(history.g_loss)))
    if not x: return None

    fig, axes = plt.subplots(4, 1, figsize=(10, 13), dpi=110)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    axes[0].plot(x, history.g_loss, label="G loss")
    axes[0].plot(x, history.d_loss, label="D loss")
    axes[0].set_title("GAN: Generator vs Discriminator Loss")
    axes[0].set_xlabel("Epoch");
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.4);
    axes[0].legend()

    axes[1].plot(x, history.adv, label="adv (hinge)")
    axes[1].plot(x, history.rec, label="rec (L1)")
    axes[1].plot(x, history.perc, label="perc (VGG)")
    axes[1].set_title("Generator Terms")
    axes[1].set_xlabel("Epoch");
    axes[1].set_ylabel("Value")
    axes[1].grid(True, alpha=0.4);
    axes[1].legend()

    axes[2].plot(x, history.d_real, label="D real")
    axes[2].plot(x, history.d_fake, label="D fake")
    axes[2].plot(x, history.d_loss, label="D total", linestyle="--")
    axes[2].set_title("Discriminator Terms")
    axes[2].set_xlabel("Epoch");
    axes[2].set_ylabel("Loss")
    axes[2].grid(True, alpha=0.4);
    axes[2].legend()

    axes[3].plot(x, history.l1_lambda, label="λ_L1")
    axes[3].plot(x, history.w_adv, label="w_adv")
    axes[3].plot(x, history.w_perc, label="w_perc")
    axes[3].set_title("Schedules: L1/Adv/Perceptual")
    axes[3].set_xlabel("Epoch");
    axes[3].set_ylabel("Weight")
    axes[3].grid(True, alpha=0.4);
    axes[3].legend()

    fig.suptitle("GAN Training Summary", fontsize=16, weight="bold", y=1.02)
    plt.tight_layout(pad=2.0, h_pad=2.0)

    if keep_every_epoch and epoch is not None:
        fname = f"gan_training_curves_e{epoch:03d}.png"
    save_path = os.path.join(outdir, fname)
    plt.savefig(save_path, bbox_inches="tight");
    plt.close(fig)
    return save_path


# -------------------------- training history --------------------------
@dataclass
class GanHistory:
    g_loss: List[float] = field(default_factory=list)
    d_loss: List[float] = field(default_factory=list)
    adv: List[float] = field(default_factory=list)
    rec: List[float] = field(default_factory=list)
    perc: List[float] = field(default_factory=list)
    d_real: List[float] = field(default_factory=list)
    d_fake: List[float] = field(default_factory=list)
    l1_lambda: List[float] = field(default_factory=list)
    w_adv: List[float] = field(default_factory=list)
    w_perc: List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        self.g_loss.append(float(stats["g_loss"]))
        self.d_loss.append(float(stats["d_loss"]))
        self.adv.append(float(stats["adv"]))
        self.rec.append(float(stats["rec"]))
        self.perc.append(float(stats["perc"]))
        self.d_real.append(float(stats["d_real"]))
        self.d_fake.append(float(stats["d_fake"]))
        self.l1_lambda.append(float(stats["l1_lambda"]))
        self.w_adv.append(float(stats["w_adv"]))  # note: now logs the decayed adv
        self.w_perc.append(float(stats["w_perc"]))


# -------------------------- train / eval --------------------------
def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer,
                    cur_l1=None, w_adv=None, d_stride=None, sigma_epoch=None):
    # --- schedules & controls ---
    if cur_l1 is None:
        cur_l1, alpha_mse = compute_l1_lambda(epoch, total=opt.gan_niter, high=opt.gan_lambda_l1, low=8.0)
    if d_stride is None or sigma_epoch is None:
        d_stride, sigma_epoch = compute_d_controls(epoch, cycle_len=getattr(opt, "gan_d_cycle", 20))
    # --- schedules & controls ---
    if cur_l1 is None:
        cur_l1, alpha_mse = compute_l1_lambda(
            epoch, total=opt.gan_niter,
            high=opt.gan_lambda_l1, low=10.0
        )

    if d_stride is None or sigma_epoch is None:
        d_stride, sigma_epoch = compute_d_controls(
            epoch, cycle_len=getattr(opt, "gan_d_cycle", 20)
        )

    # simple, explicit adv / perc schedule
    t = epoch / max(1, opt.gan_niter - 1)   # 0 → 1
    ADV_CAP = 0.006                         # much smaller
    if t < 0.30:            # 0–30%: no GAN, just rec+perc
        w_adv_epoch = 0.0
    elif t < 0.55:          # 30–55%: small constant GAN pressure
        w_adv_epoch = ADV_CAP
    elif t < 0.70:          # 55–70%: fade out
        u = (t - 0.55) / 0.15
        w_adv_epoch = ADV_CAP * (1.0 - u)
    else:                   # 70–100%: *no* GAN, only PSNR recovery
        w_adv_epoch = 0.0

    # perceptual: always smaller than L1 and gone at the very end
    if t < 0.20:
        w_perc_epoch = 0.01
    elif t < 0.70:
        w_perc_epoch = 0.02      # moderate mid-phase
    else:
        w_perc_epoch = 0.0       # final PSNR squeeze

    Hnet.eval(); Rnet.eval(); G.train(); D.train()
    Gm, Dm = Avg(), Avg()

    # log the schedules actually used this epoch
    writer.add_scalar('gan/l1_lambda', cur_l1, epoch)
    writer.add_scalar('gan/d_stride', d_stride, epoch)
    writer.add_scalar('gan/sigma_epoch', sigma_epoch, epoch)
    writer.add_scalar('gan/w_adv', w_adv_epoch, epoch)
    writer.add_scalar('gan/w_perc', w_perc_epoch, epoch)

    adv_sum = rec_sum = perc_sum = 0.0
    dreal_sum = dfake_sum = 0.0
    n_adv = n_rec = n_perc = 0
    n_dreal = n_dfake = 0

    # plateau guard (on reconstruction term)
    if not hasattr(gan_train_epoch, "_plat"):
        gan_train_epoch._plat = PlateauGuard(patience=8, eps=2e-4)

    # cache VGG once (224 for stable ImageNet features)
    if not hasattr(gan_train_epoch, "_vgg"):
        gan_train_epoch._vgg = VGGPerceptual(resize_to_224=True).to(device).eval()

    for batch_i, (cb, sb) in enumerate(gan_swapped_zip(cover_loader, secret_loader,
                                                       seed=opt.gan_perm_seed + epoch)):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        with torch.no_grad():
            container, _, _, rev_secret, rev_partial, _, rec_lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=False
            )

        # --- align sizes / scales (stay at 64x64 for losses) ---
        secret_target = rec_lensless
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:],
                                          mode="bicubic", align_corners=False)
        rev_partial = to_m11(rev_partial.clamp(0, 1))
        secret_target = to_m11(secret_target.clamp(0, 1))

        # ---------------- D step (cyclic frequency + instance noise) ----------------
        do_D = (batch_i % d_stride == 0)
        if do_D:
            optD.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = G(rev_partial)
            real_in = add_instance_noise(secret_target, sigma=sigma_epoch)
            fake_in = add_instance_noise(fake, sigma=sigma_epoch)

            pred_real = D(real_in)
            pred_fake = D(fake_in)

            d_real, d_fake, loss_D = d_hinge_losses(pred_real, pred_fake)
            loss_D.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), 0.5)
            optD.step()

            Dm.update(loss_D.item(), covers.size(0))
            dreal_sum += float(d_real.item());
            n_dreal += 1
            dfake_sum += float(d_fake.item());
            n_dfake += 1
            writer.add_scalar('gan/d_real', d_real.item(), epoch * 1000 + batch_i)
            writer.add_scalar('gan/d_fake', d_fake.item(), epoch * 1000 + batch_i)

        # ---------------- G step ----------------
        optG.zero_grad(set_to_none=True)

        fake = G(rev_partial)
        fake01 = to_01(fake)  # [0,1]
        tgt01 = to_01(secret_target)  # [0,1]

        # reconstruction (L1/MSE blend for PSNR)
        mse = F.mse_loss(fake01, tgt01)
        l1u = (fake01 - tgt01).abs().mean()
        rec = (1.0 - alpha_mse) * l1u + alpha_mse * mse
        # perceptual (Y-channel → VGG)
        p_loss = perceptual_loss(gan_train_epoch._vgg, fake01.clamp(0, 1), tgt01.clamp(0, 1))
        # adversarial (hinge) — compute only if nonzero weight
        adv = torch.tensor(0.0, device=device)
        if w_adv_epoch > 0.0:
            pred_fake = D(fake)  # logits in [-, +]
            adv = g_hinge_loss(pred_fake)  # = -E[D(fake)]
        # (optional) damp adv/perc if reconstruction has plateaued recently
        w_adv_now = w_adv_epoch
        w_perc_now = w_perc_epoch

        if gan_train_epoch._plat.update(float(rec.item())):
            w_adv_now *= 0.4
            w_perc_now *= 0.7
        λ_tv = 0.0
        tv = λ_tv * tv_loss(fake01) if λ_tv > 0 else 0.0
        loss_G = cur_l1 * rec + w_perc_now * p_loss + w_adv_now * adv + tv
        loss_G.backward()
        torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0 if epoch < 8 else 5.0)
        optG.step()

        # ---- logging (batch-level) ----
        writer.add_scalar('gan/adv_term', _scalar(adv), epoch * 1000 + batch_i)
        writer.add_scalar('gan/rec_term', _scalar(rec), epoch * 1000 + batch_i)
        writer.add_scalar('gan/perc_term', _scalar(p_loss), epoch * 1000 + batch_i)

        Gm.update(loss_G.item(), covers.size(0))
        adv_sum += float(adv.item());
        n_adv += 1
        rec_sum += float(rec.item());
        n_rec += 1
        perc_sum += float(p_loss.item());
        n_perc += 1

    # ---------------- epoch summary ----------------
    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)

    return {
        "g_loss": Gm.avg, "d_loss": Dm.avg,
        "adv": adv_sum / max(1, n_adv),
        "rec": rec_sum / max(1, n_rec),
        "perc": perc_sum / max(1, n_perc),
        "d_real": dreal_sum / max(1, n_dreal),
        "d_fake": dfake_sum / max(1, n_dfake),
        "l1_lambda": cur_l1,
        "w_adv": w_adv_epoch,
        "w_perc": w_perc_epoch,
    }


def gan_eval_once(kind, epoch, cover_loader, secret_loader, Hnet, Rnet, G, device, outdir, logPath):
    Hnet.eval();
    Rnet.eval();
    G.eval()
    with torch.no_grad():
        cb = next(iter(cover_loader))
        sb = next(iter(secret_loader))
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        container, _, _, rev_secret, rev_partial, _, rec_lensless = forward_h_r(
            Hnet, Rnet, covers, secrets, device, stage_train=False
        )

        secret_target = rec_lensless
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:], mode="bicubic",
                                          align_corners=False)
        rev_partial = rev_partial.clamp(0, 1)
        # rev_secret = rev_secret.clamp(0, 1)

        gan_out = G(to_m11(rev_partial))
        gan_out = to_01(gan_out).clamp(0, 1)

        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
        plot_grid_gan(covers, container, secret_target, rev_partial, gan_out, save_path,
                      n=min(5, covers.size(0)))
        print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)


# -------------------------- factory --------------------------
def build_gan(device, opt):
    G = UNetRefiner(base=64, res_scale=0.48).to(device)
    with torch.no_grad():
        _ = G(torch.zeros(1, 3, 64, 64, device=device))
    D = PatchDiscriminator64(in_ch=3, base=48).to(device)  # was 64

    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr * 1.0, betas=(0.5, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.2, betas=(0.5, 0.999))
    return G, D, optG, optD