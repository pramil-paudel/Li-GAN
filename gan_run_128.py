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
from stego.SimpleGANTwo import ArtifactRefiner, MultiScaleDiscriminator, d_ls_losses_ms, g_ls_loss_ms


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


# ─────────────────────────── loss schedules ───────────────────────────────────

def compute_l1_lambda(epoch, total, high=2.0, low=1.0, pivot=0.3):
    """
    Light anchor only — input is already clean so we don't need heavy
    pixel reconstruction pressure. Decays from high → low quickly.
    """
    if total <= 1:
        return float(low)
    t_l1 = min(epoch / max(1, int(total * pivot)), 1.0)
    return float(low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t_l1)))


def compute_alpha_mse(epoch, total, mse_start=0.3, mse_max_share=0.5):
    """
    MSE share ramps in earlier and caps lower — for polishing we want
    L1 texture sharpness, not MSE-induced blurring.
    """
    if total <= 1:
        return float(mse_max_share)
    t = epoch / (total - 1)
    if t <= mse_start:
        return 0.0
    u = (t - mse_start) / max(1e-6, 1.0 - mse_start)
    return float(mse_max_share * 0.5 * (1 - math.cos(math.pi * min(1.0, u))))


def compute_adv_perc_weights(epoch, total,
                              ADV_MAX=0.15, PERC_MAX=0.5,
                              warm=0.10, hold=0.75):
    """
    Polishing schedule — strong perceptual and adversarial signal throughout.
    No late lock-in phase: we want the GAN to keep refining right to the end.

      [0, warm)    — short warmup: ramp both weights in
      [warm, hold) — full refinement: ADV_MAX + PERC_MAX active
      [hold, 1]    — gentle cosine taper to avoid late-stage drift
    """
    t = epoch / max(1, total - 1)
    if t < warm:
        u = t / warm
        return ADV_MAX * u, PERC_MAX * u
    if t < hold:
        return ADV_MAX, PERC_MAX
    u = (t - hold) / max(1e-6, 1.0 - hold)
    decay = 0.5 * (1 + math.cos(math.pi * min(1.0, u)))  # 1 → 0
    return ADV_MAX * max(0.3, decay), PERC_MAX * max(0.3, decay)


def compute_d_controls(epoch, cycle_len=20):
    if epoch < 5:
        return 3, 0.02
    return 8, 0.02


def g_sched(epoch, total):
    warm = 3
    if epoch < warm:
        return (epoch + 1) / warm
    t = min(1.0, (epoch - warm) / max(1, total - 1 - warm))
    return 0.30 + 0.70 * 0.5 * (1 + math.cos(math.pi * t))


# ─────────────────────────── loss functions ───────────────────────────────────

def d_ls_losses(pred_real, pred_fake):
    """LSGAN discriminator: stable gradients when real/fake are already close."""
    d_real = F.mse_loss(pred_real, torch.ones_like(pred_real))
    d_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
    return d_real, d_fake, d_real + d_fake


def g_ls_loss(pred_fake):
    """LSGAN generator: push fake scores toward 1."""
    return F.mse_loss(pred_fake, torch.ones_like(pred_fake))


def tv_loss(x):
    return ((x[..., 1:, :] - x[..., :-1, :]).abs().mean() +
            (x[..., :, 1:] - x[..., :, :-1]).abs().mean())


def ssim_loss(x: torch.Tensor, y: torch.Tensor,
              window_size: int = 11, C1=0.01**2, C2=0.03**2) -> torch.Tensor:
    """
    Differentiable SSIM loss (1 - SSIM), computed per-channel then averaged.
    x, y: (B, C, H, W) in [0, 1]
    Returns scalar in [0, 1] where 0 = identical.
    """
    B, C, H, W = x.shape
    # Gaussian kernel
    coords = torch.arange(window_size, dtype=x.dtype, device=x.device) - window_size // 2
    g = torch.exp(-coords**2 / (2 * 1.5**2))
    g = g / g.sum()
    kernel = g[:, None] * g[None, :]                           # (w, w)
    kernel = kernel.expand(C, 1, window_size, window_size)     # (C, 1, w, w)

    pad = window_size // 2
    mu_x  = F.conv2d(x, kernel, padding=pad, groups=C)
    mu_y  = F.conv2d(y, kernel, padding=pad, groups=C)
    mu_xx = F.conv2d(x * x, kernel, padding=pad, groups=C)
    mu_yy = F.conv2d(y * y, kernel, padding=pad, groups=C)
    mu_xy = F.conv2d(x * y, kernel, padding=pad, groups=C)

    sig_x  = mu_xx - mu_x * mu_x
    sig_y  = mu_yy - mu_y * mu_y
    sig_xy = mu_xy - mu_x * mu_y

    num = (2 * mu_x * mu_y + C1) * (2 * sig_xy + C2)
    den = (mu_x**2 + mu_y**2 + C1) * (sig_x + sig_y + C2)

    return 1.0 - (num / den.clamp(min=1e-8)).mean()


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


def rgb_to_y(x01):
    r, g, b = x01[:, 0:1], x01[:, 1:2], x01[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


# ─────────────────────────── perceptual loss ──────────────────────────────────

class VGGPerceptual(torch.nn.Module):
    """
    VGG16 perceptual loss at 4 scales:
      block1: relu1_2  (idx 4)  — edges, colour
      block2: relu2_2  (idx 9)  — textures
      block3: relu3_3  (idx 16) — patterns, grid-scale structure
      block4: relu4_3  (idx 23) — semantic structure

    Blocks 3 and 4 are the key addition — the steganographic grid artifact
    exists at the spatial scale that relu3/relu4 features specifically encode.
    Shallow blocks alone (relu1, relu2) cannot see the grid structure.

    _prep does NOT use @torch.no_grad() — normalisation must stay in the
    autograd graph so gradients flow correctly back to G's output.
    """

    # VGG16 layer indices for each relu block end
    _CUT = [4, 9, 16, 23]
    # Per-block loss weights: upweight deeper blocks that capture grid structure
    _WEIGHTS = [0.1, 0.2, 0.4, 0.3]

    def __init__(self, resize_to_224=False):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)

        cuts = self._CUT
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(*[vgg[i] for i in range(0,          cuts[0] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[0]+1,  cuts[1] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[1]+1,  cuts[2] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[2]+1,  cuts[3] + 1)]),
        ])
        self.resize_to_224 = resize_to_224
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prep(self, x):
        # NOTE: no @torch.no_grad() here — normalisation must stay in autograd
        # graph so gradients flow back through x to G's output correctly.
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


def perceptual_loss(vgg: VGGPerceptual, x01: torch.Tensor, y01: torch.Tensor) -> torch.Tensor:
    """
    Multi-scale RGB perceptual loss + CbCr chrominance anchor.
    Features are normalised by spatial size so deeper (smaller) maps
    don't numerically dominate shallower (larger) ones.
    """
    feat_loss = 0.0
    for w, a, b in zip(vgg._WEIGHTS, vgg(x01), vgg(y01)):
        # normalise by number of elements so all blocks contribute equally
        feat_loss = feat_loss + w * torch.mean(torch.abs(a - b))

    def rgb_to_cbcr(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        cb = -0.168736 * r - 0.331264 * g + 0.5      * b
        cr =  0.5      * r - 0.418688 * g - 0.081312 * b
        return torch.cat([cb, cr], dim=1)

    chroma_loss = (rgb_to_cbcr(x01) - rgb_to_cbcr(y01)).abs().mean()
    return feat_loss + 0.3 * chroma_loss


# ─────────────────────────── plateau guard ────────────────────────────────────

class PlateauGuard:
    def __init__(self, patience=8, eps=2e-4):
        self.hist = deque(maxlen=patience)
        self.eps = eps

    def update(self, val) -> bool:
        self.hist.append(float(val))
        if len(self.hist) < self.hist.maxlen:
            return False
        return (max(self.hist) - min(self.hist)) < self.eps


# ─────────────────────────── visualisation ────────────────────────────────────

def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out, save_path, n=6,
                  crop_border: int = 0, force_range: str = None):
    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output"]
    stacks = [cover, cont, secret_clean, rev_partial, gan_out]
    n = min(n, cover.size(0))

    mets  = compute_metrics(secret_clean[:n], gan_out[:n],
                            crop_border=crop_border, force_range=force_range)
    psnrs = np.array([m["PSNR"] for m in mets], dtype=float)
    ssims = np.array([m["SSIM"] for m in mets], dtype=float)
    rmses = np.array([m["RMSE"] for m in mets], dtype=float)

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
        txt = f"PSNR : {psnrs[j]:.2f} dB\nSSIM : {ssims[j]:.3f}\nRMSE : {rmses[j]:.2f}"
        ax.text(0.03, 0.95, txt, transform=ax.transAxes,
                va="top", ha="left", family="monospace", fontsize=10, linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#d9d9d9"))
    axes[i, 0].annotate("Metrics\n(Secret vs GAN)", xy=(0, 0.5), xytext=(-42, 0),
                        xycoords='axes fraction', textcoords='offset points',
                        ha='right', va='center', fontsize=10, fontweight='bold')

    psnr_m, ssim_m, rmse_m = psnrs.mean(), ssims.mean(), rmses.mean()
    fig.suptitle(
        f"GAN Grid — Avg PSNR {psnr_m:.2f} dB  SSIM {ssim_m:.3f}  RMSE {rmse_m:.2f}",
        fontsize=14, y=0.995, fontweight="bold"
    )
    plt.tight_layout(pad=1.6, h_pad=1.2)
    outdir = os.path.dirname(save_path)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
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
    COLOR_CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    plt.rcParams["axes.prop_cycle"] = plt.cycler(color=COLOR_CYCLE)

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
    axes[0].set_title("GAN: Generator vs Discriminator Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()

    axes[1].plot(x, history.adv,  label="adv (LSGAN)")
    axes[1].plot(x, history.rec,  label="rec (L1+MSE)")
    axes[1].plot(x, history.perc, label="perc (VGG)")
    axes[1].set_title("Generator Terms")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Value"); axes[1].legend()

    axes[2].plot(x, history.d_real, label="D real")
    axes[2].plot(x, history.d_fake, label="D fake")
    axes[2].plot(x, history.d_loss, label="D total", linestyle="--")
    axes[2].set_title("Discriminator Terms")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Loss"); axes[2].legend()

    axes[3].plot(x, history.l1_lambda, label="λ_L1")
    axes[3].plot(x, history.w_adv,    label="w_adv")
    axes[3].plot(x, history.w_perc,   label="w_perc")
    axes[3].set_title("Schedules: L1 / Adv / Perceptual")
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
    g_loss:    List[float] = field(default_factory=list)
    d_loss:    List[float] = field(default_factory=list)
    adv:       List[float] = field(default_factory=list)
    rec:       List[float] = field(default_factory=list)
    perc:      List[float] = field(default_factory=list)
    d_real:    List[float] = field(default_factory=list)
    d_fake:    List[float] = field(default_factory=list)
    l1_lambda: List[float] = field(default_factory=list)
    w_adv:     List[float] = field(default_factory=list)
    w_perc:    List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        for key in ("g_loss", "d_loss", "adv", "rec", "perc",
                    "d_real", "d_fake", "l1_lambda", "w_adv", "w_perc"):
            getattr(self, key).append(float(stats[key]))


# ─────────────────────────── train / eval ─────────────────────────────────────

def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer,
                    vgg: VGGPerceptual = None,
                    plateau_guard: PlateauGuard = None,
                    scaler_G=None, scaler_D=None):
    """
    Single GAN epoch.

    vgg and plateau_guard are passed in from the caller so that state
    does not persist across experiments as function-level attributes.
    """
    # ── schedules (computed once, no duplication) ─────────────────────────────
    cur_l1   = compute_l1_lambda(epoch, total=opt.gan_niter, high=opt.gan_lambda_l1, low=3.0)
    alpha_mse = compute_alpha_mse(epoch, total=opt.gan_niter)
    w_adv_epoch, w_perc_epoch = compute_adv_perc_weights(epoch, total=opt.gan_niter)
    d_stride, sigma_epoch = compute_d_controls(epoch, cycle_len=getattr(opt, "gan_d_cycle", 20))

    Hnet.eval(); Rnet.eval(); G.train(); D.train()
    Gm, Dm = Avg(), Avg()

    writer.add_scalar('gan/l1_lambda',   cur_l1,        epoch)
    writer.add_scalar('gan/alpha_mse',   alpha_mse,     epoch)
    writer.add_scalar('gan/d_stride',    d_stride,      epoch)
    writer.add_scalar('gan/sigma_epoch', sigma_epoch,   epoch)
    writer.add_scalar('gan/w_adv',       w_adv_epoch,   epoch)
    writer.add_scalar('gan/w_perc',      w_perc_epoch,  epoch)

    adv_sum = rec_sum = perc_sum = 0.0
    dreal_sum = dfake_sum = 0.0
    n_adv = n_rec = n_perc = n_dreal = n_dfake = 0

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
            fake_in = add_instance_noise(fake.detach(), sigma=sigma_epoch)

            with torch.cuda.amp.autocast(enabled=scaler_D is not None):
                real_preds = D(real_in)
                fake_preds = D(fake_in)
                loss_D = d_ls_losses_ms(real_preds, fake_preds)
                d_real = sum(F.mse_loss(r, torch.ones_like(r))  for r in real_preds) / len(real_preds)
                d_fake = sum(F.mse_loss(f, torch.zeros_like(f)) for f in fake_preds) / len(fake_preds)

            if scaler_D is not None:
                scaler_D.scale(loss_D).backward()
                scaler_D.unscale_(optD)
                torch.nn.utils.clip_grad_norm_(D.parameters(), 0.5)
                scaler_D.step(optD)
                scaler_D.update()
            else:
                loss_D.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 0.5)
                optD.step()

            Dm.update(loss_D.item(), covers.size(0))
            dreal_sum += float(d_real.item()); n_dreal += 1
            dfake_sum += float(d_fake.item()); n_dfake += 1
            writer.add_scalar('gan/d_real', d_real.item(), epoch * 1000 + batch_i)
            writer.add_scalar('gan/d_fake', d_fake.item(), epoch * 1000 + batch_i)

        # ── G step ───────────────────────────────────────────────────────────
        optG.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=scaler_G is not None):
            fake    = G(rev_partial_norm)
            fake01  = to_01(fake)
            tgt01   = to_01(secret_target_norm)

            mse  = F.mse_loss(fake01, tgt01)
            l1u  = (fake01 - tgt01).abs().mean()
            rec  = (1.0 - alpha_mse) * l1u + alpha_mse * mse

            s_loss = ssim_loss(fake01.clamp(0, 1), tgt01.clamp(0, 1))
            p_loss = perceptual_loss(vgg, fake01.clamp(0, 1), tgt01.clamp(0, 1))

            adv = torch.tensor(0.0, device=device)
            if w_adv_epoch > 0.0:
                adv = g_ls_loss_ms(D(fake))

            # damp adv/perc if reconstruction has stalled
            w_adv_now, w_perc_now = w_adv_epoch, w_perc_epoch
            if plateau_guard is not None and plateau_guard.update(float(rec.item())):
                w_adv_now  *= 0.4
                w_perc_now *= 0.7

            tv = 1e-4 * tv_loss(fake01)
            loss_G = cur_l1 * rec + 2.0 * s_loss + w_perc_now * p_loss + w_adv_now * adv + tv

        if scaler_G is not None:
            scaler_G.scale(loss_G).backward()
            scaler_G.unscale_(optG)
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            scaler_G.step(optG)
            scaler_G.update()
        else:
            loss_G.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            optG.step()

        writer.add_scalar('gan/adv_term',  _scalar(adv),    epoch * 1000 + batch_i)
        writer.add_scalar('gan/rec_term',  _scalar(rec),    epoch * 1000 + batch_i)
        writer.add_scalar('gan/ssim_term', _scalar(s_loss), epoch * 1000 + batch_i)
        writer.add_scalar('gan/perc_term', _scalar(p_loss), epoch * 1000 + batch_i)

        Gm.update(loss_G.item(), covers.size(0))
        adv_sum  += float(adv.item());    n_adv  += 1
        rec_sum  += float(rec.item());    n_rec  += 1
        perc_sum += float(p_loss.item()); n_perc += 1

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)

    return {
        "g_loss":    Gm.avg,
        "d_loss":    Dm.avg,
        "adv":       adv_sum  / max(1, n_adv),
        "rec":       rec_sum  / max(1, n_rec),
        "perc":      perc_sum / max(1, n_perc),
        "d_real":    dreal_sum / max(1, n_dreal),
        "d_fake":    dfake_sum / max(1, n_dfake),
        "l1_lambda": cur_l1,
        "w_adv":     w_adv_epoch,
        "w_perc":    w_perc_epoch,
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

        rev_partial   = rev_partial.clamp(0, 1)
        gan_out       = to_01(G(to_m11(rev_partial))).clamp(0, 1)

        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
        plot_grid_gan(covers, container, secret_target, rev_partial, gan_out,
                      save_path, n=min(5, covers.size(0)))
        print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)


# ─────────────────────────── build ────────────────────────────────────────────

def build_gan(device, opt):
    G = ArtifactRefiner(base=64, res_scale=0.35).to(device)
    with torch.no_grad():
        _ = G(torch.zeros(1, 3, 128, 128, device=device))

    D = MultiScaleDiscriminator(in_ch=3, base=64).to(device)
    with torch.no_grad():
        _ = D(torch.zeros(1, 3, 128, 128, device=device))

    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr * 1.0,  betas=(0.5, 0.99))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.25, betas=(0.5, 0.999))
    return G, D, optG, optD