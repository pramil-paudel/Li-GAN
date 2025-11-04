# gan_run.py
# Post-phase refiner GAN: utilities, train loop, and qualitative eval.
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from stego_run import forward_h_r, print_log, make_dirs  # reuse core forward & logging
from stego.SimpleGAN import UNetRefiner, PatchDiscriminator128


# -------------------------- helpers --------------------------
# helpers (put near top of file)
def to_m11(x):  # [0,1] -> [-1,1]
    return x.mul(2.).sub(1.)

def to_01(x):   # [-1,1] -> [0,1]
    return x.add(1.).mul(0.5)

class Avg:
    def __init__(self): self.sum=0.0; self.cnt=0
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

def l1_lambda_schedule(epoch: int, total: int, high: float, low: float = 6.0) -> float:  # lowered floor (was 12.5)
    if total <= 1: return low
    t = min(max(epoch / (total - 1), 0.0), 1.0)
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t))

def smooth_labels_like(t: torch.Tensor, real: bool, eps: float = 0.05) -> torch.Tensor:
    return ((1.0 - eps) + eps * torch.rand_like(t)) if real else (eps * torch.rand_like(t))

def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0: return x
    return x + sigma * torch.randn_like(x)

def _mean_rgb(x):  # tiny colour anchor helper
    return x.mean(dim=[2,3], keepdim=True)

# simple viz
def _to_grid_img(t):
    a = t.detach().cpu()
    if a.ndim == 4 and a.size(1) in (1,3): a = a[0]
    if a.ndim == 3 and a.size(0) in (1,3): a = a.permute(1,2,0)
    a = a.numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return a

def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out, save_path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output", "GAN-Partial Δ"]
    stacks = [cover, cont, secret_clean, rev_partial, gan_out, gan_out - rev_partial]
    r = len(stacks)
    n = min(n, cover.size(0))
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=100)
    for i in range(r):
        for j in range(n):
            axes[i, j].axis("off")
            axes[i, j].imshow(_to_grid_img(stacks[i][j]))
            if i == 0: axes[i, j].set_title(f"#{j+1}", fontsize=11)
        axes[i, 0].annotate(titles[i], xy=(0,0.5), xytext=(-35,0), xycoords='axes fraction',
                            textcoords='offset points', ha='right', va='center', fontsize=10, fontweight='bold')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)

# -------------------------- train / eval --------------------------
def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer):
    Hnet.eval(); Rnet.eval(); G.train(); D.train()
    bce = nn.BCEWithLogitsLoss()
    l1  = nn.L1Loss()
    Gm, Dm = Avg(), Avg()

    # stronger adversarial influence earlier via lower L1; add gentle adv ramp
    cur_l1 = l1_lambda_schedule(epoch, total=opt.gan_niter, high=opt.gan_lambda_l1, low=6.0)
    writer.add_scalar('gan/l1_lambda', cur_l1, epoch)
    t = 0.0 if opt.gan_niter <= 1 else epoch / (opt.gan_niter - 1)
    w_adv = 1.0 + 1.0 * t  # 1 → 2 across GAN training
    adv_sum, rec_sum, n_batches = 0.0, 0.0, 0

    for batch_i, (cb, sb) in enumerate(gan_swapped_zip(cover_loader, secret_loader, seed=opt.gan_perm_seed + epoch)):
        covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        with torch.no_grad():
            container, _, _, rev_secret, rev_partial, _, _ = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=False
            )

        # size-match + ensure [0,1] scale into GAN
        secret_target = secrets
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:], mode="bicubic", align_corners=False)
        rev_partial   = rev_partial.clamp(0, 1)
        secret_target = secret_target.clamp(0, 1)
        rev_partial = to_m11(rev_partial)
        secret_target = to_m11(secret_target)
        # ---- D step ----
        do_D = (batch_i % 3 == 0)
        if do_D:
            optD.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake = G(rev_partial.detach())
            sigma = 0.03 if epoch < 30 else 0.01
            real_in = add_instance_noise(secret_target, sigma=sigma)
            fake_in = add_instance_noise(fake, sigma=sigma)
            pred_real = D(real_in)
            pred_fake = D(fake_in)
            d_real = bce(pred_real, smooth_labels_like(pred_real, real=True,  eps=0.05))
            d_fake = bce(pred_fake, smooth_labels_like(pred_fake, real=False, eps=0.05))
            loss_D = 0.5 * (d_real + d_fake)
            loss_D.backward()

            # Skip D update if it's already too strong (gives G room)
            if loss_D.item() > 0.15:
                optD.step()
            else:
                optD.zero_grad(set_to_none=True)

        # ---- G step ----
        optG.zero_grad(set_to_none=True)
        fake = G(rev_partial)
        pred_fake = D(fake)
        adv = bce(pred_fake, torch.ones_like(pred_fake))
        rec = l1(fake, secret_target)
        # tiny colour anchor to prevent greying
        color_pen = (_mean_rgb(fake) - _mean_rgb(secret_target)).abs().mean() * 1.0
        loss_G = w_adv * adv + cur_l1 * rec + color_pen
        loss_G.backward()
        optG.step()

        Gm.update(loss_G.item(), covers.size(0))
        Dm.update(loss_D.item(), covers.size(0))
        writer.add_scalar('gan/adv_term', adv.item(), epoch)
        writer.add_scalar('gan/rec_term', rec.item(), epoch)

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)
    adv_sum += float(adv.item())
    rec_sum += float(rec.item())
    n_batches += 1

    adv_mean = adv_sum / max(1, n_batches)
    rec_mean = rec_sum / max(1, n_batches)
    return {
        "g_loss": Gm.avg,
        "d_loss": Dm.avg,
        "adv": adv_mean,
        "rec": rec_mean,
        "l1_lambda": cur_l1,
        "w_adv": w_adv,
    }


def gan_eval_once(kind, epoch, cover_loader, secret_loader, Hnet, Rnet, G, device, outdir, logPath):
    Hnet.eval(); Rnet.eval(); G.eval()
    with torch.no_grad():
        cb = next(iter(cover_loader))
        sb = next(iter(secret_loader))
        covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        container, _, _, rev_secret, rev_partial, _, _ = forward_h_r(
            Hnet, Rnet, covers, secrets, device, stage_train=False
        )

        secret_target = secrets
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:], mode="bicubic", align_corners=False)
        rev_partial   = rev_partial.clamp(0, 1)
        secret_target = secret_target.clamp(0, 1)

        gan_out = G(rev_partial)
        gan_out = to_01(gan_out).clamp(0, 1)

        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
        plot_grid_gan(covers, container.detach(), secret_target, rev_partial, gan_out, save_path,
                      n=min(5, covers.size(0)))
        print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)

# -------------------------- training history + plots --------------------------
from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class GanHistory:
    g_loss: List[float] = field(default_factory=list)
    d_loss: List[float] = field(default_factory=list)
    adv:    List[float] = field(default_factory=list)
    rec:    List[float] = field(default_factory=list)
    l1_lambda: List[float] = field(default_factory=list)
    w_adv:  List[float] = field(default_factory=list)

    def append(self, stats: Dict[str, float]):
        self.g_loss.append(float(stats["g_loss"]))
        self.d_loss.append(float(stats["d_loss"]))
        self.adv.append(float(stats["adv"]))
        self.rec.append(float(stats["rec"]))
        self.l1_lambda.append(float(stats["l1_lambda"]))
        self.w_adv.append(float(stats["w_adv"]))

def plot_gan_training(history: GanHistory, outdir: str, fname: str = "gan_training_curves.png"):
    """
    Saves a single compact figure with:
      (Top)    G vs D loss
      (Middle) Adversarial vs L1(rec)
      (Bottom) λ_L1 schedule and w_adv ramp
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    os.makedirs(outdir, exist_ok=True)
    x = list(range(len(history.g_loss)))

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), dpi=110)

    # 1) G vs D
    axes[0].plot(x, history.g_loss, label="G loss")
    axes[0].plot(x, history.d_loss, label="D loss")
    axes[0].set_title("GAN: Generator vs Discriminator Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2) adv vs rec
    axes[1].plot(x, history.adv, label="adv (BCE)")
    axes[1].plot(x, history.rec, label="rec (L1)")
    axes[1].set_title("GAN: Adversarial vs Reconstruction Terms")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Value")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3) λ_L1 and w_adv
    axes[2].plot(x, history.l1_lambda, label="λ_L1")
    axes[2].plot(x, history.w_adv, label="w_adv")
    axes[2].set_title("Schedules: L1 Weight and Adv Ramp")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Weight")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    save_path = os.path.join(outdir, fname)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path
# -------------------------- factory --------------------------
def build_gan(device, opt):
    G = UNetRefiner(in_ch=3, base=128).to(device)
    D = PatchDiscriminator128(in_ch=3, base=96).to(device)
    # Adam (no weight decay) + TTUR: G faster, D slower
    optG = torch.optim.Adam(G.parameters(), lr=opt.gan_lr * 2.0, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=opt.gan_lr * 0.25, betas=(0.5, 0.999))
    return G, D, optG, optD