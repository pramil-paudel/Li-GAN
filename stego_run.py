# stego_run.py
# Stego (H/R) data pipeline, plotting, forward, and train/eval loops.

import os

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stego.Stego_Utlis import compute_metrics
from stego.custom_loss import CombinedLossNew, loss_R_simple_two
import lensless.lenslessConverterTwo as lenslessConverter
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
# -------------------------- small utils --------------------------
secret_scene_processing_size = (128, 128)

class Avg:
    def __init__(self): self.reset()

    def reset(self): self.sum = 0.0; self.cnt = 0

    @property
    def avg(self): return self.sum / max(self.cnt, 1)

    def update(self, v, n=1): self.sum += float(v) * n; self.cnt += n


def make_dirs(*paths):
    for p in paths: os.makedirs(p, exist_ok=True)


def print_log(msg, path=None, console=True, debug=False):
    if console: print(msg)
    if debug or not path: return
    make_dirs(os.path.dirname(path))
    with open(path, 'a+', encoding='utf-8') as f:
        f.write(msg + '\n')


# -------------------------- data --------------------------
class SharedIndexSampler(Sampler):
    def __init__(self, length, shuffle):
        self.length = length
        self.shuffle = shuffle
        self.generator = torch.Generator()

    def set_epoch(self, epoch): self.generator.manual_seed(epoch)

    def __iter__(self):
        if self.shuffle:
            return iter(torch.randperm(self.length, generator=self.generator).tolist())
        return iter(range(self.length))

    def __len__(self): return self.length


def _paired_subsets(ds1, ds2):
    n = min(len(ds1), len(ds2))
    idx = list(range(n))
    return Subset(ds1, idx), Subset(ds2, idx), n


def tfms_cover(train=True, img_size=128):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def tfms_secret(train=True, img_size=64):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def load_folders(root, bs, workers, cover_size=128, secret_size=128):
    # separate per-stream transforms
    def folder_cov(p, train):
        return datasets.ImageFolder(p, transform=tfms_cover(train=train, img_size=cover_size))

    def folder_sec(p, train):
        return datasets.ImageFolder(p, transform=tfms_secret(train=train, img_size=secret_size))

    def mkdl(ds, sampler, drop_last):
        return DataLoader(
            ds, batch_size=bs, num_workers=workers, pin_memory=True,
            shuffle=False, sampler=sampler, drop_last=drop_last,
            persistent_workers=(workers > 0)
        )

    # --- train ---
    train_cov_ds = folder_cov(os.path.join(root, 'train_cover'), train=True)
    train_sec_ds = folder_sec(os.path.join(root, 'train_secret'), train=True)
    train_cov_ds, train_sec_ds, train_len = _paired_subsets(train_cov_ds, train_sec_ds)
    train_sampler = SharedIndexSampler(train_len, shuffle=True)
    train_cover_loader = mkdl(train_cov_ds, train_sampler, drop_last=True)
    train_secret_loader = mkdl(train_sec_ds, train_sampler, drop_last=True)

    # --- val ---
    val_cov_ds = folder_cov(os.path.join(root, 'validation_cover'), train=False)
    val_sec_ds = folder_sec(os.path.join(root, 'validation_secret'), train=False)
    val_cov_ds, val_sec_ds, val_len = _paired_subsets(val_cov_ds, val_sec_ds)
    val_sampler = SharedIndexSampler(val_len, shuffle=False)
    val_cover_loader = mkdl(val_cov_ds, val_sampler, drop_last=False)
    val_secret_loader = mkdl(val_sec_ds, val_sampler, drop_last=False)

    # --- test ---
    test_cov_ds = folder_cov(os.path.join(root, 'test_cover'), train=False)
    test_sec_ds = folder_sec(os.path.join(root, 'test_secret'), train=False)
    test_cov_ds, test_sec_ds, test_len = _paired_subsets(test_cov_ds, test_sec_ds)
    test_sampler = SharedIndexSampler(test_len, shuffle=False)
    test_cover_loader = mkdl(test_cov_ds, test_sampler, drop_last=False)
    test_secret_loader = mkdl(test_sec_ds, test_sampler, drop_last=False)

    return (train_cover_loader, train_secret_loader,
            val_cover_loader, val_secret_loader,
            test_cover_loader, test_secret_loader)


# -------------------------- plotting --------------------------
def to_grid_img(t, auto_norm=False):
    """
    Convert tensor to displayable HWC numpy array in [0,1].

    Handles:
      - [-1,1] tensors  -> shift to [0,1]
      - [0,1]  tensors  -> use as-is
      - auto_norm=True  -> min/max stretch (only for diff maps)
    """
    t = t.detach().cpu()
    if t.ndim == 4 and t.size(1) in (1, 3):
        t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3):
        t = t.permute(1, 2, 0)
    a = t.numpy().astype(np.float32)

    if auto_norm:
        # stretch to [0,1] — only use for diff maps
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    elif a.min() < -0.05:
        # [-1,1] range — shift to [0,1]
        a = a * 0.5 + 0.5
    # else already [0,1], use as-is

    return np.clip(a, 0, 1)


def plot_grid_triplet(cover, cont, secret_lensless, rec_secret, partial_rec,
                      save_path, metrics=None, n=6):
    """
    Rows:
      Cover                : [0,1]   direct display
      Container            : [-1,1]  shift to [0,1]
      Secret               : [0,1]   direct display  (raw lensless target)
      Recovered Secret     : [-1,1]  shift to [0,1]  (Rnet tanh output)
      Partial Recon        : [0,1]   direct display
      Diff(Cont-Cov)       : small values, auto-norm to show residual
    """
    titles = [
        "Cover",
        "Container",
        "Secret",
        "Recovered Secret",
        "Partial Reconstruction",
        "Diff(Cont-Cov)"
    ]

    # auto_norm flags per row
    # True = stretch min/max (diff map), False = range-aware display
    auto_norms = [False, False, False, False, False, True]

    n = min(n, cover.size(0))
    diff = cont.detach() - cover  # compute diff before any conversion

    stacks = [
        cover,
        cont.detach(),
        secret_lensless,
        rec_secret.detach(),
        partial_rec.detach(),
        diff,
    ]

    r = len(stacks)
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=100)

    for i in range(r):
        for j in range(n):
            axes[i, j].axis("off")
            img = to_grid_img(stacks[i][j], auto_norm=auto_norms[i])
            axes[i, j].imshow(img)
            if i == 0:
                axes[i, j].set_title(f"#{j + 1}", fontsize=11)

        axes[i, 0].annotate(
            titles[i],
            xy=(0, 0.5), xytext=(-35, 0),
            xycoords='axes fraction', textcoords='offset points',
            ha='right', va='center', fontsize=10, fontweight='bold'
        )

    if metrics:
        for j in range(min(n, len(metrics))):
            psnr = float(metrics[j]["PSNR"])
            ssim = float(metrics[j]["SSIM"])
            rmse = float(metrics[j]["RMSE"])
            axes[-1, j].text(
                0.5, -0.25,
                f"PSNR {psnr:.2f}\nSSIM {ssim:.3f}\nRMSE {rmse:.5f}",
                ha='center', va='top', fontsize=9,
                transform=axes[-1, j].transAxes
            )

    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


# -------------------------- forward & loops --------------------------

def _resize_antialiased(x, size=(64, 64)):
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


# def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):
#     # Comment out 2, 7 and 8 for normal image testing
#
#     # 1) Resize secret to 64×64
#     secrets = _resize_antialiased(secrets, size=secret_scene_processing_size)
#
#     # # 2) Convert secret into lensless domain (no gradient propagation)
#     with torch.no_grad():
#         lensless = lenslessConverter.convert_into_lensless(secrets).to(covers.device)
#
#     # 3) Diagnostic LSB embedding (not used directly in forward pass)
#     # int_cont = embed_lsb_2bits_batch(covers, lensless)
#     int_cont = covers
#
#     # 4) Generate container
#     container = Hnet(covers, secrets)
#
#     # 5) Cover fidelity
#     loss_H = CombinedLossNew(factors=(0.90, 0.07, 0.03)).to(device)(container, covers)
#
#     # 6) Reveal
#     rev_secret = Rnet(container)
#     if isinstance(rev_secret, tuple):
#         rev_secret = rev_secret[0]
#
#     # 7) Partial reconstruction received image from the network
#     rev_partial = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(rev_secret).to(device)
#     # 8) Reconstruction to create ground truth of the lensless image
#     rec_lensless = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lensless).to(device)
#
#     # 8) Secret fidelity
#     loss_R = loss_R_simple_two(rev_secret, lensless, container, w_neg=0.2)
#
#     return container, int_cont, loss_H, rev_secret, rev_partial, loss_R, rec_lensless


def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):

    secrets = _resize_antialiased(secrets, size=secret_scene_processing_size)

    # normalise to [-1,1] for networks
    covers_11  = covers  * 2.0 - 1.0
    secrets_11 = secrets * 2.0 - 1.0

    with torch.no_grad():
        lensless = lenslessConverter.convert_into_lensless(secrets).to(covers.device)
        # lensless is [0,1] — normalise to [-1,1] to match rev_secret
        lensless_11 = lensless * 2.0 - 1.0

    int_cont = covers

    # Hnet now gets correct [-1,1] input
    container = Hnet(covers_11, secrets_11)       # [-1,1] in, [-1,1] out

    loss_H = CombinedLossNew(factors=(0.90, 0.07, 0.03)).to(device)(container, covers_11)

    rev_secret = Rnet(container)
    if isinstance(rev_secret, tuple):
        rev_secret = rev_secret[0]

    rev_partial  = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(rev_secret).to(device)
    rec_lensless = lenslessConverter.partial_reconstruct_tensor_rev_V7_128(lensless_11).to(device)

    loss_R = loss_R_simple_two(rev_secret, lensless_11, container, w_neg=0.2)

    # convert container back to [0,1] for display/metrics
    container_01 = container * 0.5 + 0.5

    return container_01, int_cont, loss_H, rev_secret, rev_partial, loss_R, rec_lensless

def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                optimizerH, optimizerR, cut_off_epoch=100):
    train_cover, train_secret = loaders

    # epoch-wise re-pairing (aligned permutation)
    if hasattr(train_cover.sampler, "set_epoch"):
        train_cover.sampler.set_epoch(epoch)
    if hasattr(train_secret.sampler, "set_epoch"):
        train_secret.sampler.set_epoch(epoch)

    if epoch < cut_off_epoch:
        Hnet.train();
        Rnet.train()
    else:
        Hnet.eval();
        Rnet.eval()

    if hasattr(Rnet, 'use_center_weight'):
        Rnet.use_center_weight = (epoch < cut_off_epoch)

    Hm, Rm, Sm = Avg(), Avg(), Avg()

    for cb, sb in zip(train_cover, train_secret):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        if epoch < cut_off_epoch:
            Hnet.zero_grad(set_to_none=True)
            Rnet.zero_grad(set_to_none=True)

            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=True
            )

            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))

            total = loss_H + opt.beta * loss_R
            total.backward()
            # (optional) gradient clipping:
            # torch.nn.utils.clip_grad_norm_(Hnet.parameters(), 1.0)
            # torch.nn.utils.clip_grad_norm_(Rnet.parameters(), 1.0)

            optimizerH.step();
            optimizerR.step()
            Sm.update(loss_H.item() + loss_R.item(), covers.size(0))

    msg = f"[Epoch {epoch}] H: {Hm.avg:.4f} | R: {Rm.avg:.4f} | Sum: {Sm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('train/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar('train/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar('train/sum_loss_avg', Sm.avg, epoch)


def eval_loop(kind, loaders, Hnet, Rnet, opt, device, logPath, writer, out_dir, epoch):
    cover_loader, secret_loader = loaders
    Hnet.eval();
    Rnet.eval()
    if hasattr(Rnet, 'use_center_weight'): Rnet.use_center_weight = True

    Hm, Rm = Avg(), Avg()
    with torch.no_grad():
        for i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
            secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

            container, _, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, False
            )

            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))

            if i == 0:
                try:
                    met = compute_metrics(torch.clamp(covers, 0, 1), torch.clamp(container.detach(), 0, 1))
                except Exception:
                    met = None
                save_path = f"{opt.outPics}/{kind}_epoch_{epoch}_b0.png"
                plot_grid_triplet(
                    cover=covers, cont=container.detach(),
                    secret_lensless=lensless, rec_secret=rev_secret, partial_rec=rev_partial,
                    save_path=save_path, metrics=met, n=min(5, covers.size(0))
                )

    norm_R = Rm.avg / (Rm.avg + 1e-6) * Hm.avg
    total = Hm.avg + opt.beta * norm_R
    msg = (f"{kind.title()} Epoch {epoch}: H={Hm.avg:.6f} R={Rm.avg:.6f} "
           f"NormR={norm_R:.6f} Total={total:.6f}")
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar(f'{kind}/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar(f'{kind}/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar(f'{kind}/sum_loss_avg', total, epoch)
    return total, Rm.avg
