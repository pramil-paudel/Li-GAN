# stego_run.py
# Stego (H/R) data pipeline, plotting, forward, and train/eval loops.

import os

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

import lensless.lenslessConverterTwo as lenslessConverter
from stego.Stego_Utlis import compute_metrics
from stego.custom_loss import CombinedLossNew, loss_R_simple_two

# Try importing LPIPS (install: pip install lpips)
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

SECRET_SIZE = (128, 128)


# ──────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────
class Avg:
    """Running average tracker."""
    def __init__(self):
        self.sum = 0.0
        self.cnt = 0

    def reset(self):
        self.sum = 0.0
        self.cnt = 0

    @property
    def avg(self):
        return self.sum / max(self.cnt, 1)

    def update(self, v, n=1):
        self.sum += float(v) * n
        self.cnt += n


class StegoHistory:
    """Accumulates per-epoch metrics for train and val, and plots curves."""

    def __init__(self):
        self.train = {
            "loss_H": [], "loss_R": [], "loss_total": [],
        }
        self.val = {
            "loss_H": [], "loss_R": [], "loss_total": [],
            "psnr_cover": [], "psnr_secret": [], "lpips_cover": [],
        }

    def append_train(self, loss_H, loss_R, loss_total):
        self.train["loss_H"].append(loss_H)
        self.train["loss_R"].append(loss_R)
        self.train["loss_total"].append(loss_total)

    def append_val(self, loss_H, loss_R, loss_total,
                   psnr_cover, psnr_secret, lpips_cover):
        self.val["loss_H"].append(loss_H)
        self.val["loss_R"].append(loss_R)
        self.val["loss_total"].append(loss_total)
        self.val["psnr_cover"].append(psnr_cover)
        self.val["psnr_secret"].append(psnr_secret)
        self.val["lpips_cover"].append(lpips_cover)


def plot_stego_training(history, save_dir):
    """
    Plot 4-panel training curves and save to save_dir/stego_curves.png.

    Panels:
      1) Loss H  (train + val)
      2) Loss R  (train + val)
      3) PSNR    (val cover + val secret)
      4) LPIPS   (val cover)

    Returns the saved path.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=120)
    fig.suptitle("Stego Training Curves", fontsize=15, fontweight="bold", y=0.98)

    epochs_t = range(1, len(history.train["loss_H"]) + 1)
    epochs_v = range(1, len(history.val["loss_H"]) + 1)

    # ── Panel 1: Loss H ──
    ax = axes[0, 0]
    ax.plot(epochs_t, history.train["loss_H"], label="Train", color="#2196F3", linewidth=1.5)
    ax.plot(epochs_v, history.val["loss_H"], label="Val", color="#F44336", linewidth=1.5)
    ax.set_title("Cover Loss (H)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 2: Loss R ──
    ax = axes[0, 1]
    ax.plot(epochs_t, history.train["loss_R"], label="Train", color="#2196F3", linewidth=1.5)
    ax.plot(epochs_v, history.val["loss_R"], label="Val", color="#F44336", linewidth=1.5)
    ax.set_title("Secret Loss (R)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 3: PSNR ──
    ax = axes[1, 0]
    ax.plot(epochs_v, history.val["psnr_cover"], label="Cover PSNR", color="#4CAF50", linewidth=1.5)
    ax.plot(epochs_v, history.val["psnr_secret"], label="Secret PSNR", color="#FF9800", linewidth=1.5)
    ax.set_title("PSNR (dB)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PSNR")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Panel 4: LPIPS ──
    ax = axes[1, 1]
    lpips_vals = history.val["lpips_cover"]
    if any(v > 0 for v in lpips_vals):
        ax.plot(epochs_v, lpips_vals, label="Cover LPIPS", color="#9C27B0", linewidth=1.5)
        ax.set_title("LPIPS (lower = better)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LPIPS")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "LPIPS not available\npip install lpips",
                ha="center", va="center", fontsize=12, color="#999",
                transform=ax.transAxes)
        ax.set_title("LPIPS")
        ax.grid(True, alpha=0.3)

    # Add latest values as annotation
    if len(epochs_v) > 0:
        latest = (
            f"Latest Val  →  "
            f"PSNR(cov): {history.val['psnr_cover'][-1]:.2f} dB  |  "
            f"PSNR(sec): {history.val['psnr_secret'][-1]:.2f} dB  |  "
            f"LPIPS: {history.val['lpips_cover'][-1]:.4f}"
        )
        fig.text(0.5, 0.01, latest, ha="center", fontsize=10, color="#555",
                 style="italic")

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    save_path = os.path.join(save_dir, "stego_curves.png")
    make_dirs(save_dir)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def make_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)


def print_log(msg, path=None, console=True, debug=False):
    if console:
        print(msg)
    if debug or not path:
        return
    make_dirs(os.path.dirname(path))
    with open(path, "a+", encoding="utf-8") as f:
        f.write(msg + "\n")


def to_01(x):
    """Convert [-1,1] tensor to [0,1]."""
    return x.clamp(-1, 1).add(1).mul(0.5)


def _resize(x, size=(64, 64)):
    """Anti-aliased bicubic resize."""
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def center_pad_to_256(img_128):
    """Pad a (C,128,128) tensor to (C,256,256) with black border."""
    C, H, W = img_128.shape
    assert H == 128 and W == 128
    fill = -1.0 if img_128.min() < 0 else 0.0
    out = torch.full((C, 256, 256), fill, device=img_128.device, dtype=img_128.dtype)
    out[:, 64:192, 64:192] = img_128
    return out


# ──────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────
_lpips_net = None


def get_lpips_fn(device):
    """Lazy-load LPIPS network (singleton)."""
    global _lpips_net
    if not LPIPS_AVAILABLE:
        return None
    if _lpips_net is None:
        _lpips_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _lpips_net


def batch_psnr(pred, target):
    """Compute per-image PSNR (both inputs in [0,1]), return mean."""
    mse = (pred - target).pow(2).flatten(1).mean(1)
    psnr = -10.0 * torch.log10(mse + 1e-10)
    return psnr.mean().item()


def batch_lpips(pred, target, device):
    """Compute mean LPIPS over batch (inputs in [0,1], converted to [-1,1] internally)."""
    fn = get_lpips_fn(device)
    if fn is None:
        return 0.0
    # LPIPS expects [-1,1]
    pred_m11 = pred.clamp(0, 1).mul(2).sub(1)
    target_m11 = target.clamp(0, 1).mul(2).sub(1)
    with torch.no_grad():
        score = fn(pred_m11, target_m11)
    return score.mean().item()


# ──────────────────────────────────────────────────────────
#  Data Loading
# ──────────────────────────────────────────────────────────
class SharedIndexSampler(Sampler):
    """Sampler that can be seeded per-epoch for aligned cover/secret pairing."""
    def __init__(self, length, shuffle):
        self.length = length
        self.shuffle = shuffle
        self.generator = torch.Generator()

    def set_epoch(self, epoch):
        self.generator.manual_seed(epoch)

    def __iter__(self):
        if self.shuffle:
            return iter(torch.randperm(self.length, generator=self.generator).tolist())
        return iter(range(self.length))

    def __len__(self):
        return self.length


def _paired_subsets(ds1, ds2):
    n = min(len(ds1), len(ds2))
    return Subset(ds1, list(range(n))), Subset(ds2, list(range(n))), n


def _make_transform(img_size, train=True):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def load_folders(root, bs, workers, cover_size=128, secret_size=128):
    """Load train/val/test cover+secret pairs from folder structure."""

    def folder(path, size, train):
        return datasets.ImageFolder(path, transform=_make_transform(size, train))

    def make_loader(ds, sampler, drop_last):
        return DataLoader(
            ds, batch_size=bs, num_workers=workers, pin_memory=True,
            shuffle=False, sampler=sampler, drop_last=drop_last,
            persistent_workers=(workers > 0),
        )

    loaders = []
    splits = [
        ("train_cover", "train_secret", True, True),
        ("validation_cover", "validation_secret", False, False),
        ("test_cover", "test_secret", False, False),
    ]

    for cov_name, sec_name, is_train, drop_last in splits:
        cov_ds = folder(os.path.join(root, cov_name), cover_size, is_train)
        sec_ds = folder(os.path.join(root, sec_name), secret_size, is_train)
        cov_ds, sec_ds, n = _paired_subsets(cov_ds, sec_ds)
        sampler = SharedIndexSampler(n, shuffle=is_train)
        loaders.append(make_loader(cov_ds, sampler, drop_last))
        loaders.append(make_loader(sec_ds, sampler, drop_last))

    return tuple(loaders)  # (train_cov, train_sec, val_cov, val_sec, test_cov, test_sec)


# ──────────────────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────────────────
def to_grid_img(t, auto_norm=False):
    """Convert tensor to displayable HWC numpy [0,1]."""
    t = t.detach().cpu()
    if t.ndim == 4 and t.size(1) in (1, 3):
        t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3):
        t = t.permute(1, 2, 0)
    a = t.numpy().astype(np.float32)

    if auto_norm:
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    elif a.min() < -0.05:
        a = a * 0.5 + 0.5

    return np.clip(a, 0, 1)


def plot_grid_triplet(cover, cont, secret_lensless, rec_secret, partial_rec,
                      save_path, metrics=None, n=6):
    """
    6-row grid:
      Cover, Container, Secret, Recovered Secret, Partial Recon, Diff(Cont-Cov)
    """
    titles = [
        "Cover", "Container", "Secret",
        "Recovered Secret", "Partial Reconstruction", "Diff(Cont-Cov)",
    ]
    auto_norms = [False, False, False, False, False, True]

    n = min(n, cover.size(0))
    cont_01 = to_01(cont.detach())
    diff = cont_01 - cover.clamp(0, 1)

    stacks = [
        cover,
        cont.detach(),
        secret_lensless,
        torch.stack([center_pad_to_256(x) for x in rec_secret.detach()]),
        partial_rec.detach(),
        diff,
    ]

    rows = len(stacks)
    fig, axes = plt.subplots(rows, n, figsize=(4 * n, 3 * rows), dpi=100)

    for i in range(rows):
        for j in range(n):
            axes[i, j].axis("off")
            axes[i, j].imshow(to_grid_img(stacks[i][j], auto_norm=auto_norms[i]))
            if i == 0:
                axes[i, j].set_title(f"#{j + 1}", fontsize=11)
        axes[i, 0].annotate(
            titles[i], xy=(0, 0.5), xytext=(-35, 0),
            xycoords="axes fraction", textcoords="offset points",
            ha="right", va="center", fontsize=10, fontweight="bold",
        )

    if metrics:
        for j in range(min(n, len(metrics))):
            axes[-1, j].text(
                0.5, -0.25,
                f"PSNR {float(metrics[j]['PSNR']):.2f}\n"
                f"SSIM {float(metrics[j]['SSIM']):.3f}\n"
                f"RMSE {float(metrics[j]['RMSE']):.5f}",
                ha="center", va="top", fontsize=9,
                transform=axes[-1, j].transAxes,
            )

    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────
#  Forward Pass
# ──────────────────────────────────────────────────────────
def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):
    """
    Full hiding + reveal forward pass.

    Returns:
        container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless
    """
    # Resize secret to processing size
    secrets = _resize(secrets, size=SECRET_SIZE)

    # Convert to lensless domain (no gradient)
    with torch.no_grad():
        lensless = lenslessConverter.convert_into_lensless(secrets).to(covers.device)

    int_cont = covers

    # Normalize to [-1,1]
    covers_m11 = covers.clamp(0, 1).mul(2).sub(1)
    secrets_m11 = lensless.clamp(0, 1).mul(2).sub(1)

    # Hide
    container = Hnet(covers_m11, secrets_m11)

    # Cover fidelity loss
    loss_H = CombinedLossNew(factors=(0.90, 0.07, 0.03)).to(device)(container, covers)

    # Reveal
    rev_secret = Rnet(container)
    if isinstance(rev_secret, tuple):
        rev_secret = rev_secret[0]

    # Partial reconstructions
    rev_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(rev_secret).to(device)
    rec_lensless = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lensless).to(device)

    # Secret fidelity loss
    loss_R = loss_R_simple_two(rev_secret, lensless, container, w_neg=0.2)

    return container, int_cont, loss_H, rev_secret, rev_partial, loss_R, rec_lensless


# ──────────────────────────────────────────────────────────
#  Training Loop
# ──────────────────────────────────────────────────────────
def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                optimizerH, optimizerR, cut_off_epoch=100):
    train_cover, train_secret = loaders

    # Epoch-wise re-pairing
    for loader in [train_cover, train_secret]:
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)

    if epoch < cut_off_epoch:
        Hnet.train()
        Rnet.train()
    else:
        Hnet.eval()
        Rnet.eval()

    if hasattr(Rnet, "use_center_weight"):
        Rnet.use_center_weight = (epoch < cut_off_epoch)

    loss_H_avg, loss_R_avg, loss_total_avg = Avg(), Avg(), Avg()

    for cb, sb in zip(train_cover, train_secret):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        if epoch < cut_off_epoch:
            Hnet.zero_grad(set_to_none=True)
            Rnet.zero_grad(set_to_none=True)

            container, _, loss_H, rev_secret, _, loss_R, _ = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=True
            )

            bs = covers.size(0)
            loss_H_avg.update(loss_H.item(), bs)
            loss_R_avg.update(loss_R.item(), bs)
            loss_total_avg.update(loss_H.item() + loss_R.item(), bs)

            total = loss_H + opt.beta * loss_R
            total.backward()
            optimizerH.step()
            optimizerR.step()

    msg = (f"[Train] Epoch {epoch:03d}  "
           f"H: {loss_H_avg.avg:.4f}  R: {loss_R_avg.avg:.4f}  "
           f"Sum: {loss_total_avg.avg:.4f}")
    print_log(msg, logPath, debug=opt.debug)

    writer.add_scalar("train/loss_H", loss_H_avg.avg, epoch)
    writer.add_scalar("train/loss_R", loss_R_avg.avg, epoch)
    writer.add_scalar("train/loss_total", loss_total_avg.avg, epoch)

    return loss_H_avg.avg, loss_R_avg.avg, loss_total_avg.avg


# ──────────────────────────────────────────────────────────
#  Eval Loop (val / test) — now reports PSNR + LPIPS
# ──────────────────────────────────────────────────────────
def eval_loop(kind, loaders, Hnet, Rnet, opt, device, logPath, writer, out_dir, epoch):
    cover_loader, secret_loader = loaders
    Hnet.eval()
    Rnet.eval()

    if hasattr(Rnet, "use_center_weight"):
        Rnet.use_center_weight = True

    loss_H_avg = Avg()
    loss_R_avg = Avg()
    psnr_cover_avg = Avg()       # PSNR between cover and container
    psnr_secret_avg = Avg()      # PSNR between lensless and recovered secret
    lpips_cover_avg = Avg()      # LPIPS between cover and container

    with torch.no_grad():
        for i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
            secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

            container, _, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, False
            )

            bs = covers.size(0)
            loss_H_avg.update(loss_H.item(), bs)
            loss_R_avg.update(loss_R.item(), bs)

            # ── Metrics: Cover vs Container ──
            cover_01 = covers.clamp(0, 1)
            container_01 = to_01(container).clamp(0, 1)

            psnr_cover_avg.update(batch_psnr(container_01, cover_01), bs)
            lpips_cover_avg.update(batch_lpips(container_01, cover_01, device), bs)

            # ── Metrics: Secret vs Recovered Secret ──
            lensless_01 = lensless.clamp(0, 1)
            rev_secret_01 = to_01(rev_secret).clamp(0, 1)
            psnr_secret_avg.update(batch_psnr(rev_secret_01, lensless_01), bs)

            # ── Save grid for first batch ──
            if i == 0:
                try:
                    met = compute_metrics(cover_01, container_01)
                except Exception:
                    met = None

                plot_grid_triplet(
                    cover=covers,
                    cont=container.detach(),
                    secret_lensless=lensless,
                    rec_secret=rev_secret,
                    partial_rec=rev_partial,
                    save_path=f"{opt.outPics}/{kind}_epoch_{epoch}_b0.png",
                    metrics=met,
                    n=min(5, bs),
                )

    # ── Summary ──
    norm_R = loss_R_avg.avg / (loss_R_avg.avg + 1e-6) * loss_H_avg.avg
    total = loss_H_avg.avg + opt.beta * norm_R

    lpips_str = f"  LPIPS(cov): {lpips_cover_avg.avg:.4f}" if LPIPS_AVAILABLE else ""

    msg = (
        f"[{kind.upper()}] Epoch {epoch:03d}  "
        f"H: {loss_H_avg.avg:.6f}  R: {loss_R_avg.avg:.6f}  Total: {total:.6f}  |  "
        f"PSNR(cov): {psnr_cover_avg.avg:.2f} dB  "
        f"PSNR(sec): {psnr_secret_avg.avg:.2f} dB"
        f"{lpips_str}"
    )
    print_log(msg, logPath, debug=opt.debug)

    # Tensorboard
    writer.add_scalar(f"{kind}/loss_H", loss_H_avg.avg, epoch)
    writer.add_scalar(f"{kind}/loss_R", loss_R_avg.avg, epoch)
    writer.add_scalar(f"{kind}/loss_total", total, epoch)
    writer.add_scalar(f"{kind}/psnr_cover", psnr_cover_avg.avg, epoch)
    writer.add_scalar(f"{kind}/psnr_secret", psnr_secret_avg.avg, epoch)
    if LPIPS_AVAILABLE:
        writer.add_scalar(f"{kind}/lpips_cover", lpips_cover_avg.avg, epoch)

    return {
        "loss_H": loss_H_avg.avg,
        "loss_R": loss_R_avg.avg,
        "loss_total": total,
        "psnr_cover": psnr_cover_avg.avg,
        "psnr_secret": psnr_secret_avg.avg,
        "lpips_cover": lpips_cover_avg.avg,
    }