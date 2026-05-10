"""
new_gan_run_128.py — GAN refiner compatible with modified stego_run.py
=====================================================================

Compatible with the cleaned stego_run.py where:
  - secrets are already precomputed lensless .npy tensors
  - forward_h_r() does NOT perform lensless conversion
  - forward_h_r() does NOT return reconstruction tensors anymore

GAN behavior:
  - Hnet/Rnet are frozen during GAN phase
  - Rnet output is a recovered lensless measurement
  - This file reconstructs only inside GAN phase:
        recovered lensless  -> rev_partial
        GT lensless .npy    -> clean reconstruction target
  - G learns:
        rev_partial -> clean reconstruction target

Evaluation/report behavior:
  - Reports baseline recovered reconstruction vs GT reconstruction
  - Reports GAN output vs GT reconstruction
  - Metrics: PSNR, SSIM, RMSE, LPIPS
  - Writes grid + TXT + CSV reports
"""

import os
import csv

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

from dataclasses import dataclass, field
from typing import List, Dict
from matplotlib.ticker import MaxNLocator

from torchvision.models import vgg16, VGG16_Weights

import lensless.lenslessThree as lenslessConverter
from stego_run import forward_h_r, print_log
from stego.Stego_Utlis import compute_metrics
from stego.SimpleGANTwo import (
    ConditionalGenerator,
    MultiScaleDiscriminator,
    d_loss_ms,
    g_adv_loss_ms,
    feature_matching_loss,
)

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


REPORT_EVERY = 30


# ─────────────────────────── tensor helpers ───────────────────────────────────

def to_m11(x):
    """[0,1] -> [-1,1]."""
    return x.mul(2.0).sub(1.0)


def to_01(x):
    """[-1,1] -> [0,1]."""
    return x.add(1.0).mul(0.5)


def _scalar(v):
    return float(v.item()) if torch.is_tensor(v) else float(v)


def _to_grid_img(t):
    """
    Display helper matching stego_run.py behavior.

    Important:
      Do NOT min-max normalize each image here.
      Per-image min-max normalization changes color/contrast and makes
      the GAN grid look different from the stego_run validation grid.

    Behavior:
      - if tensor looks like [-1,1], convert to [0,1]
      - otherwise assume [0,1]
      - clip only for display
    """
    a = t.detach().cpu()
    if a.ndim == 4 and a.size(1) in (1, 3):
        a = a[0]
    if a.ndim == 3 and a.size(0) in (1, 3):
        a = a.permute(1, 2, 0)

    a = a.numpy().astype(np.float32)

    if a.min() < -0.05:
        a = a * 0.5 + 0.5

    return np.clip(a, 0, 1)


def _batch_to_tensor(batch, device):
    """
    Handles ImageFolder batches and LenslessNPYSecretDataset batches.

    If batch is:
        tensor
    returns tensor.

    If batch is:
        (tensor, label) or (lensless_tensor, gt_secret_tensor)
    returns batch[0].
    """
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    return x.to(device, non_blocking=True)


# ─────────────────────────── LPIPS helpers ────────────────────────────────────

_lpips_net = None


def get_lpips_fn(device):
    global _lpips_net
    if not LPIPS_AVAILABLE:
        return None
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _lpips_net


def batch_lpips(pred01, target01, device):
    """
    Mean LPIPS over a batch.

    Inputs:
        pred01, target01 in [0,1]
    """
    fn = get_lpips_fn(device)
    if fn is None:
        return 0.0

    pred_m11 = pred01.clamp(0, 1).mul(2).sub(1)
    targ_m11 = target01.clamp(0, 1).mul(2).sub(1)

    with torch.no_grad():
        score = fn(pred_m11, targ_m11)

    return score.mean().item()


def per_image_lpips(pred01, target01, device):
    """
    Per-image LPIPS list.

    Inputs:
        pred01, target01 in [0,1]
    """
    fn = get_lpips_fn(device)
    if fn is None:
        return [0.0] * pred01.size(0)

    pred_m11 = pred01.clamp(0, 1).mul(2).sub(1)
    targ_m11 = target01.clamp(0, 1).mul(2).sub(1)

    with torch.no_grad():
        score = fn(pred_m11, targ_m11).view(-1)

    return [float(v) for v in score.detach().cpu()]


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
    """
    Keeps GAN pairing shuffled while remaining compatible with the modified
    secret loader that returns precomputed lensless .npy tensors.
    """
    rng = np.random.default_rng(seed)
    secret_batches = [b for b in secret_loader]
    idxs = np.arange(len(secret_batches))
    rng.shuffle(idxs)

    for i, cb in enumerate(cover_loader):
        sb = secret_batches[idxs[i % len(secret_batches)]]
        yield cb, sb


# ─────────────────────────── loss functions ───────────────────────────────────

def charbonnier_loss(pred, target, eps=1e-6):
    """Charbonnier loss — smooth L1 that does not vanish near zero."""
    return torch.sqrt((pred - target) ** 2 + eps ** 2).mean()


def wavelet_loss(pred, target):
    """
    Haar wavelet decomposition loss.
    Penalises LL structure, LH/HL edges, and HH texture separately.
    """
    def haar_2d(x):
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

    return (
        1.0 * charbonnier_loss(p_ll, t_ll) +
        0.5 * charbonnier_loss(p_lh, t_lh) +
        0.5 * charbonnier_loss(p_hl, t_hl) +
        0.2 * charbonnier_loss(p_hh, t_hh)
    )


def spectral_consistency_loss(pred, target, cutoff_frac=0.3):
    """FFT magnitude consistency in the LF band."""
    B, C, H, W = pred.shape
    cy, cx = H // 2, W // 2
    r_max = min(cy, cx)

    Y, X = torch.meshgrid(
        torch.arange(H, device=pred.device),
        torch.arange(W, device=pred.device),
        indexing="ij",
    )
    R = torch.sqrt((X - cx).float() ** 2 + (Y - cy).float() ** 2)
    mask = (R <= cutoff_frac * r_max).float()

    loss = 0.0
    for c in range(C):
        fp = torch.fft.fftshift(torch.fft.fft2(pred[:, c]))
        ft = torch.fft.fftshift(torch.fft.fft2(target[:, c]))
        diff = (fp.abs() - ft.abs()) * mask.unsqueeze(0)
        loss = loss + diff.abs().mean()

    return loss / C


# ─────────────────────────── perceptual loss ──────────────────────────────────

class VGGPerceptual(torch.nn.Module):
    """VGG16 perceptual loss with resize to 224 for feature-scale stability."""

    _CUT = [4, 9, 16, 23]
    _WEIGHTS = [0.1, 0.2, 0.4, 0.3]

    def __init__(self, resize_to_224=True):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad_(False)

        cuts = self._CUT
        self.blocks = torch.nn.ModuleList([
            torch.nn.Sequential(*[vgg[i] for i in range(0, cuts[0] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[0] + 1, cuts[1] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[1] + 1, cuts[2] + 1)]),
            torch.nn.Sequential(*[vgg[i] for i in range(cuts[2] + 1, cuts[3] + 1)]),
        ])
        self.resize_to_224 = resize_to_224
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prep(self, x):
        if self.resize_to_224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, x):
        x = self._prep(x)
        feats = []
        cur = x
        for blk in self.blocks:
            cur = blk(cur)
            feats.append(cur)
        return feats


def perceptual_loss(vgg: VGGPerceptual, x01: torch.Tensor, y01: torch.Tensor) -> torch.Tensor:
    """Multi-scale perceptual + CbCr chrominance."""
    if vgg is None:
        return torch.tensor(0.0, device=x01.device)

    feat_loss = 0.0
    for w, a, b in zip(vgg._WEIGHTS, vgg(x01), vgg(y01)):
        feat_loss = feat_loss + w * torch.mean(torch.abs(a - b))

    def rgb_to_cbcr(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.cat([cb, cr], dim=1)

    chroma = (rgb_to_cbcr(x01) - rgb_to_cbcr(y01)).abs().mean()
    return feat_loss + 0.15 * chroma


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


# ─────────────────────────── GAN input creation ───────────────────────────────

def make_gan_pair_from_stego(Hnet, Rnet, covers, secrets, device):
    """
    Create GAN input/target pair using the modified stego_run.py.

    Modified forward_h_r() returns:
        container, _, _, rev_secret, None, _, lensless

    Here:
        rev_secret = recovered lensless signal from Rnet
        lensless   = GT precomputed lensless .npy target

    GAN input:
        rev_partial = reconstruct(rev_secret)

    GAN target:
        clean_target = reconstruct(lensless)
    """
    if hasattr(Rnet, "use_center_weight"):
        # Match stego_run.py eval behavior exactly.
        Rnet.use_center_weight = True

    with torch.no_grad():
        container, _, _, rev_secret, _, _, lensless = forward_h_r(
            Hnet, Rnet, covers, secrets, device, stage_train=False
        )

        rev_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(
            rev_secret
        ).to(device)

        clean_target = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(
            lensless
        ).to(device)

        rev_partial = rev_partial.clamp(0, 1)
        clean_target = clean_target.clamp(0, 1)

    return container, rev_secret, rev_partial, clean_target


# ─────────────────────────── curriculum ───────────────────────────────────────

def compute_curriculum(epoch, total):
    """
    GAN curriculum.

    Phase 1: reconstruction losses only.
    Phase 2: adversarial and feature matching ramp in.
    """
    t = epoch / max(total - 1, 1)
    pivot = 0.20

    if t < pivot:
        w_charb = 8.0
        w_wav = 4.0
        w_perc = 3.0
        w_spec = 1.0
        w_adv = 0.0
        w_fm = 0.0
    else:
        u = (t - pivot) / (1.0 - pivot)
        w_charb = 8.0 * (1.0 - 0.6 * u)
        w_wav = 4.0 * (1.0 - 0.5 * u)
        w_perc = 3.0
        w_spec = 1.0 * (1.0 - 0.5 * u)
        w_adv = 0.8 * u
        w_fm = 1.5 * u

    return w_charb, w_wav, w_perc, w_spec, w_adv, w_fm


def compute_d_controls(epoch):
    """D trains every 2 batches with mild noise."""
    return 2, 0.005


# ─────────────────────────── training history ─────────────────────────────────

@dataclass
class GanHistory:
    g_loss: List[float] = field(default_factory=list)
    d_loss: List[float] = field(default_factory=list)
    adv: List[float] = field(default_factory=list)
    fm: List[float] = field(default_factory=list)
    perc: List[float] = field(default_factory=list)
    rec: List[float] = field(default_factory=list)
    wav: List[float] = field(default_factory=list)
    spec: List[float] = field(default_factory=list)
    d_real: List[float] = field(default_factory=list)
    d_fake: List[float] = field(default_factory=list)
    w_adv: List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        for key in self.__dataclass_fields__:
            getattr(self, key).append(float(stats.get(key, 0.0)))


# ─────────────────────────── train epoch ──────────────────────────────────────

def gan_train_epoch(
    epoch,
    cover_loader,
    secret_loader,
    Hnet,
    Rnet,
    G,
    D,
    optG,
    optD,
    device,
    opt,
    logPath,
    writer,
    vgg: VGGPerceptual = None,
    plateau_guard=None,
    scaler_G=None,
    scaler_D=None,
):
    _, _, _, _, w_adv_epoch, _ = compute_curriculum(epoch, opt.gan_niter)
    d_stride, sigma_epoch = compute_d_controls(epoch)

    pivot_epoch = int(opt.gan_niter * 0.20)
    if epoch == pivot_epoch:
        for pg in optG.param_groups:
            pg["lr"] *= 0.5
        for pg in optD.param_groups:
            pg["lr"] *= 0.5
        print_log(f"[GAN] Phase 2 start — LRs halved at epoch {epoch}", logPath, debug=False)

    Hnet.eval()
    Rnet.eval()
    if hasattr(Rnet, "use_center_weight"):
        # Match stego_run.py validation/test grid behavior.
        Rnet.use_center_weight = True
    G.train()
    D.train()

    Gm = Avg()
    Dm = Avg()

    sums = {k: 0.0 for k in ("adv", "fm", "perc", "rec", "wav", "spec", "d_real", "d_fake")}
    cnts = {k: 0 for k in sums}

    for batch_i, (cb, sb) in enumerate(
        gan_swapped_zip(cover_loader, secret_loader, seed=opt.gan_perm_seed + epoch)
    ):
        covers = _batch_to_tensor(cb, device)
        secrets = _batch_to_tensor(sb, device)

        container, rev_secret, rev_partial, clean_target = make_gan_pair_from_stego(
            Hnet, Rnet, covers, secrets, device
        )

        rev_partial_norm = to_m11(rev_partial.clamp(0, 1))
        clean_target_norm = to_m11(clean_target.clamp(0, 1))

        # ── D step ───────────────────────────────────────────────────────
        if batch_i % d_stride == 0:
            optD.zero_grad(set_to_none=True)

            with torch.no_grad():
                fake = G(rev_partial_norm)

            real_in = add_instance_noise(clean_target_norm, sigma=sigma_epoch)
            fake_in = add_instance_noise(fake.detach(), sigma=sigma_epoch)

            with torch.cuda.amp.autocast(enabled=scaler_D is not None):
                real_feats_ms = D(real_in)
                fake_feats_ms = D(fake_in)
                rp_feats_ms = D(rev_partial_norm)

                loss_D = d_loss_ms(real_feats_ms, fake_feats_ms, rp_feats_ms=rp_feats_ms)

                d_real = sum(
                    F.mse_loss(fs[-1], torch.ones_like(fs[-1])) for fs in real_feats_ms
                ) / len(real_feats_ms)
                d_fake = sum(
                    F.mse_loss(fs[-1], torch.zeros_like(fs[-1])) for fs in fake_feats_ms
                ) / len(fake_feats_ms)

            if scaler_D is not None:
                scaler_D.scale(loss_D).backward()
                scaler_D.unscale_(optD)
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                scaler_D.step(optD)
                scaler_D.update()
            else:
                loss_D.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                optD.step()

            Dm.update(loss_D.item(), covers.size(0))
            sums["d_real"] += d_real.item()
            cnts["d_real"] += 1
            sums["d_fake"] += d_fake.item()
            cnts["d_fake"] += 1

        # ── G step ───────────────────────────────────────────────────────
        optG.zero_grad(set_to_none=True)

        w_charb, w_wav, w_perc, w_spec, w_adv_now, w_fm = compute_curriculum(
            epoch, opt.gan_niter
        )

        with torch.cuda.amp.autocast(enabled=scaler_G is not None):
            fake = G(rev_partial_norm)
            fake01 = to_01(fake).clamp(0, 1)
            tgt01 = clean_target.clamp(0, 1)

            charb = charbonnier_loss(fake01, tgt01)
            wav = wavelet_loss(fake01, tgt01)
            p_loss = perceptual_loss(vgg, fake01, tgt01)
            spec = spectral_consistency_loss(fake01, tgt01, cutoff_frac=0.3)

            adv = torch.tensor(0.0, device=device)
            fm = torch.tensor(0.0, device=device)

            if w_adv_now > 0.0:
                fake_feats_ms = D(fake)
                adv = g_adv_loss_ms(fake_feats_ms)

                with torch.no_grad():
                    real_feats_ms = D(clean_target_norm)
                fm = feature_matching_loss(real_feats_ms, fake_feats_ms)

            loss_G = (
                w_charb * charb +
                w_wav * wav +
                w_perc * p_loss +
                w_spec * spec +
                w_adv_now * adv +
                w_fm * fm
            )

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

        Gm.update(loss_G.item(), covers.size(0))

        for k, v in [
            ("adv", adv),
            ("fm", fm),
            ("perc", p_loss),
            ("rec", charb),
            ("wav", wav),
            ("spec", spec),
        ]:
            sums[k] += _scalar(v)
            cnts[k] += 1

        step = epoch * 1000 + batch_i
        writer.add_scalar("gan/charb_term", _scalar(charb), step)
        writer.add_scalar("gan/wav_term", _scalar(wav), step)
        writer.add_scalar("gan/perc_term", _scalar(p_loss), step)
        writer.add_scalar("gan/spec_term", _scalar(spec), step)
        writer.add_scalar("gan/adv_term", _scalar(adv), step)
        writer.add_scalar("gan/fm_term", _scalar(fm), step)

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar("gan/G_loss_avg", Gm.avg, epoch)
    writer.add_scalar("gan/D_loss_avg", Dm.avg, epoch)

    return {
        "g_loss": Gm.avg,
        "d_loss": Dm.avg,
        "adv": sums["adv"] / max(1, cnts["adv"]),
        "fm": sums["fm"] / max(1, cnts["fm"]),
        "perc": sums["perc"] / max(1, cnts["perc"]),
        "rec": sums["rec"] / max(1, cnts["rec"]),
        "wav": sums["wav"] / max(1, cnts["wav"]),
        "spec": sums["spec"] / max(1, cnts["spec"]),
        "d_real": sums["d_real"] / max(1, cnts["d_real"]),
        "d_fake": sums["d_fake"] / max(1, cnts["d_fake"]),
        "w_adv": w_adv_epoch,
    }


# ─────────────────────────── full eval/report ─────────────────────────────────

def _mean(values):
    return float(np.mean(values)) if len(values) > 0 else 0.0


def _write_report_files(kind, epoch, outdir, summary, rows):
    os.makedirs(outdir, exist_ok=True)

    txt_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_report.txt")
    csv_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_per_image_metrics.csv")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"GAN Evaluation Report — {kind} — epoch {epoch}\n")
        f.write("=" * 72 + "\n\n")

        f.write("Comparison target\n")
        f.write("  GT reconstructed image = partial_reconstruct_tensor_rev_V7_128(GT lensless .npy)\n")
        f.write("  Recovered reconstructed image = partial_reconstruct_tensor_rev_V7_128(Rnet(container))\n")
        f.write("  GAN output = G(recovered reconstructed image)\n\n")

        f.write("Baseline: recovered reconstructed vs GT reconstructed\n")
        f.write(f"  PSNR  : {summary['base_psnr']:.4f} dB\n")
        f.write(f"  SSIM  : {summary['base_ssim']:.4f}\n")
        f.write(f"  RMSE  : {summary['base_rmse']:.6f}\n")
        f.write(f"  LPIPS : {summary['base_lpips']:.6f}\n\n")

        f.write("GAN: GAN output vs GT reconstructed\n")
        f.write(f"  PSNR  : {summary['gan_psnr']:.4f} dB\n")
        f.write(f"  SSIM  : {summary['gan_ssim']:.4f}\n")
        f.write(f"  RMSE  : {summary['gan_rmse']:.6f}\n")
        f.write(f"  LPIPS : {summary['gan_lpips']:.6f}\n\n")

        f.write("Improvement: GAN - baseline\n")
        f.write(f"  ΔPSNR  : {summary['gan_psnr'] - summary['base_psnr']:.4f} dB\n")
        f.write(f"  ΔSSIM  : {summary['gan_ssim'] - summary['base_ssim']:.4f}\n")
        f.write(f"  ΔRMSE  : {summary['gan_rmse'] - summary['base_rmse']:.6f}\n")
        f.write(f"  ΔLPIPS : {summary['gan_lpips'] - summary['base_lpips']:.6f}\n")

    fieldnames = [
        "image_idx",
        "base_psnr", "base_ssim", "base_rmse", "base_lpips",
        "gan_psnr", "gan_ssim", "gan_rmse", "gan_lpips",
        "delta_psnr", "delta_ssim", "delta_rmse", "delta_lpips",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return txt_path, csv_path


def gan_eval_report(
    kind,
    epoch,
    cover_loader,
    secret_loader,
    Hnet,
    Rnet,
    G,
    device,
    outdir,
    logPath,
    writer=None,
    max_batches=None,
):
    """
    Full evaluation over a loader.

    Reports:
      Baseline: recovered reconstructed image vs GT reconstructed image
      GAN:      GAN output vs GT reconstructed image

    Metrics:
      PSNR, SSIM, RMSE, LPIPS
    """
    Hnet.eval()
    Rnet.eval()
    if hasattr(Rnet, "use_center_weight"):
        # Match stego_run.py validation/test grid behavior.
        Rnet.use_center_weight = True
    G.eval()

    os.makedirs(outdir, exist_ok=True)

    accum = {
        "base_psnr": [], "base_ssim": [], "base_rmse": [], "base_lpips": [],
        "gan_psnr": [], "gan_ssim": [], "gan_rmse": [], "gan_lpips": [],
    }
    rows = []
    global_idx = 0
    first_batch_saved = False

    with torch.no_grad():
        for batch_i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            if max_batches is not None and batch_i >= max_batches:
                break

            covers = _batch_to_tensor(cb, device)
            secrets = _batch_to_tensor(sb, device)

            container, rev_secret, rev_partial, clean_target = make_gan_pair_from_stego(
                Hnet, Rnet, covers, secrets, device
            )

            gan_out = to_01(G(to_m11(rev_partial.clamp(0, 1)))).clamp(0, 1)

            clean_target = clean_target.clamp(0, 1)
            rev_partial = rev_partial.clamp(0, 1)
            gan_out = gan_out.clamp(0, 1)

            base_mets = compute_metrics(clean_target, rev_partial)
            gan_mets = compute_metrics(clean_target, gan_out)

            base_lpips_vals = per_image_lpips(rev_partial, clean_target, device)
            gan_lpips_vals = per_image_lpips(gan_out, clean_target, device)

            bs = covers.size(0)
            for k in range(bs):
                b = base_mets[k]
                g = gan_mets[k]
                b_lp = float(base_lpips_vals[k])
                g_lp = float(gan_lpips_vals[k])

                row = {
                    "image_idx": global_idx,
                    "base_psnr": float(b["PSNR"]),
                    "base_ssim": float(b["SSIM"]),
                    "base_rmse": float(b["RMSE"]),
                    "base_lpips": b_lp,
                    "gan_psnr": float(g["PSNR"]),
                    "gan_ssim": float(g["SSIM"]),
                    "gan_rmse": float(g["RMSE"]),
                    "gan_lpips": g_lp,
                }
                row["delta_psnr"] = row["gan_psnr"] - row["base_psnr"]
                row["delta_ssim"] = row["gan_ssim"] - row["base_ssim"]
                row["delta_rmse"] = row["gan_rmse"] - row["base_rmse"]
                row["delta_lpips"] = row["gan_lpips"] - row["base_lpips"]
                rows.append(row)

                for key in accum:
                    accum[key].append(row[key])

                global_idx += 1

            if not first_batch_saved:
                save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
                plot_grid_gan(
                    cover=covers,
                    cont=container,
                    secret_clean=clean_target,
                    rev_partial=rev_partial,
                    gan_out=gan_out,
                    save_path=save_path,
                    n=min(5, covers.size(0)),
                )
                print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)
                first_batch_saved = True

    summary = {k: _mean(v) for k, v in accum.items()}
    txt_path, csv_path = _write_report_files(kind, epoch, outdir, summary, rows)

    if writer is not None:
        writer.add_scalar(f"gan_report/{kind}_base_psnr", summary["base_psnr"], epoch)
        writer.add_scalar(f"gan_report/{kind}_base_ssim", summary["base_ssim"], epoch)
        writer.add_scalar(f"gan_report/{kind}_base_rmse", summary["base_rmse"], epoch)
        writer.add_scalar(f"gan_report/{kind}_base_lpips", summary["base_lpips"], epoch)
        writer.add_scalar(f"gan_report/{kind}_gan_psnr", summary["gan_psnr"], epoch)
        writer.add_scalar(f"gan_report/{kind}_gan_ssim", summary["gan_ssim"], epoch)
        writer.add_scalar(f"gan_report/{kind}_gan_rmse", summary["gan_rmse"], epoch)
        writer.add_scalar(f"gan_report/{kind}_gan_lpips", summary["gan_lpips"], epoch)

    print_log(
        f"[GAN {kind}] epoch {epoch} report | "
        f"BASE: PSNR {summary['base_psnr']:.2f} SSIM {summary['base_ssim']:.3f} "
        f"RMSE {summary['base_rmse']:.4f} LPIPS {summary['base_lpips']:.4f} | "
        f"GAN: PSNR {summary['gan_psnr']:.2f} SSIM {summary['gan_ssim']:.3f} "
        f"RMSE {summary['gan_rmse']:.4f} LPIPS {summary['gan_lpips']:.4f} | "
        f"report: {txt_path} | csv: {csv_path}",
        logPath,
        debug=False,
    )

    return summary


# Backward-compatible one-batch/full-report wrapper.
def gan_eval_once(kind, epoch, cover_loader, secret_loader,
                  Hnet, Rnet, G, device, outdir, logPath):
    """
    Compatibility wrapper for old main.py.

    For val: runs report every REPORT_EVERY epochs, plus epoch 0.
    For test: always runs report.
    """
    should_run = (kind.lower() == "test") or (epoch == 0) or ((epoch + 1) % REPORT_EVERY == 0)
    if not should_run:
        return None

    return gan_eval_report(
        kind=kind,
        epoch=epoch,
        cover_loader=cover_loader,
        secret_loader=secret_loader,
        Hnet=Hnet,
        Rnet=Rnet,
        G=G,
        device=device,
        outdir=outdir,
        logPath=logPath,
        writer=None,
    )


# ─────────────────────────── plotting ─────────────────────────────────────────

def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out,
                  save_path, n=6, crop_border: int = 0, force_range: str = None):

    titles = ["Cover", "Container", "GT Reconstructed", "Recovered Reconstructed", "GAN Output"]
    n = min(n, cover.size(0))

    def _to_128(t):
        if t.shape[-1] != 128 or t.shape[-2] != 128:
            return F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=False)
        return t

    cover_128 = _to_128(cover.detach())
    cont_128 = _to_128(cont.detach())
    secret_128 = _to_128(secret_clean.detach()).clamp(0, 1)
    partial_128 = _to_128(rev_partial.detach()).clamp(0, 1)
    gan_128 = _to_128(gan_out.detach()).clamp(0, 1)

    stacks = [cover_128, cont_128, secret_128, partial_128, gan_128]

    # GAN vs GT reconstructed
    gan_mets = compute_metrics(secret_128[:n], gan_128[:n], crop_border=crop_border, force_range=force_range)
    gan_psnrs = np.array([m["PSNR"] for m in gan_mets], dtype=float)
    gan_ssims = np.array([m["SSIM"] for m in gan_mets], dtype=float)
    gan_rmses = np.array([m["RMSE"] for m in gan_mets], dtype=float)
    gan_lpips = np.array(per_image_lpips(gan_128[:n], secret_128[:n], secret_128.device), dtype=float)

    # Baseline recovered reconstruction vs GT reconstructed
    base_mets = compute_metrics(secret_128[:n], partial_128[:n], crop_border=crop_border, force_range=force_range)
    base_psnrs = np.array([m["PSNR"] for m in base_mets], dtype=float)
    base_ssims = np.array([m["SSIM"] for m in base_mets], dtype=float)
    base_rmses = np.array([m["RMSE"] for m in base_mets], dtype=float)
    base_lpips = np.array(per_image_lpips(partial_128[:n], secret_128[:n], secret_128.device), dtype=float)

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
            xycoords="axes fraction",
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    i = r - 1
    for j in range(n):
        ax = axes[i, j]
        ax.clear()
        ax.axis("off")
        ax.set_facecolor("#f8f9fa")

        d_psnr = gan_psnrs[j] - base_psnrs[j]
        d_ssim = gan_ssims[j] - base_ssims[j]
        d_rmse = gan_rmses[j] - base_rmses[j]
        d_lpips = gan_lpips[j] - base_lpips[j]

        sign_psnr = "+" if d_psnr >= 0 else ""
        sign_ssim = "+" if d_ssim >= 0 else ""
        sign_rmse = "+" if d_rmse >= 0 else ""
        sign_lpips = "+" if d_lpips >= 0 else ""

        txt = (
            f"GAN  PSNR : {gan_psnrs[j]:.2f} dB ({sign_psnr}{d_psnr:.2f})\n"
            f"GAN  SSIM : {gan_ssims[j]:.3f} ({sign_ssim}{d_ssim:.3f})\n"
            f"GAN  RMSE : {gan_rmses[j]:.4f} ({sign_rmse}{d_rmse:.4f})\n"
            f"GAN  LPIPS: {gan_lpips[j]:.4f} ({sign_lpips}{d_lpips:.4f})\n"
            f"Base PSNR : {base_psnrs[j]:.2f} dB\n"
            f"Base SSIM : {base_ssims[j]:.3f}\n"
            f"Base RMSE : {base_rmses[j]:.4f}\n"
            f"Base LPIPS: {base_lpips[j]:.4f}"
        )
        ax.text(
            0.03,
            0.95,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            family="monospace",
            fontsize=8.5,
            linespacing=1.10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#d9d9d9"),
        )

    axes[i, 0].annotate(
        "Metrics\n(vs GT Recon)",
        xy=(0, 0.5),
        xytext=(-42, 0),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=10,
        fontweight="bold",
    )

    fig.suptitle(
        f"GAN Grid — GAN PSNR {gan_psnrs.mean():.2f} dB  SSIM {gan_ssims.mean():.3f}  "
        f"LPIPS {gan_lpips.mean():.4f}  |  "
        f"Base PSNR {base_psnrs.mean():.2f} dB  SSIM {base_ssims.mean():.3f}  "
        f"LPIPS {base_lpips.mean():.4f}",
        fontsize=13,
        y=0.995,
        fontweight="bold",
    )

    plt.tight_layout(pad=1.6, h_pad=1.2)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_gan_training(history, outdir, fname="gan_training_curves.png", keep_every_epoch=False, epoch=None):
    mpl.rcParams.update({
        "font.size": 12,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.alpha": 0.4,
        "legend.frameon": False,
        "lines.linewidth": 2.2,
        "savefig.dpi": 110,
    })

    os.makedirs(outdir, exist_ok=True)
    x = list(range(len(history.g_loss)))
    if not x:
        return None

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

    axes[1].plot(x, history.adv, label="adv")
    axes[1].plot(x, history.fm, label="feat match")
    axes[1].plot(x, history.perc, label="perc (VGG)")
    axes[1].plot(x, history.rec, label="charbonnier")
    axes[1].set_title("Generator Terms")
    axes[1].legend()

    axes[2].plot(x, history.wav, label="wavelet", color="tab:purple")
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

    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.25, betas=(0.5, 0.999))

    return G, D, optG, optD