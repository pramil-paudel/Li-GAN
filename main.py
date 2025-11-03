# Author : Pramil Paudel
# This project is an effective demonstration of covert communication with effective utilization of the lensless imaging system
import argparse
import math
import multiprocessing as mp
import os
import re
import socket
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Sampler, Subset
from torchvision import datasets
from torchvision import transforms as tvT
from torchvision.transforms import InterpolationMode

from image_combiner import embed_lsb_2bits_batch
from stego.HidingNetworkUpdated import SwinHidingNet6Ch
from stego.SwinReveal import RevealNet as RevealNet
from stego.SimpleGAN import UNetRefiner, PatchDiscriminator128
from stego.Stego_Utlis import compute_metrics
from stego.custom_loss import CombinedLossNew, loss_R_simple_two
import lensless.lenslessConverter as lenslessConverter

# ============================ Args (only used ones) ============================ #
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default="test")
parser.add_argument('--workers', type=int, default=0)
parser.add_argument('--batchSize', type=int, default=4)
parser.add_argument('--niter', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--ngpu', type=int, default=1)
parser.add_argument('--outPics', default='./output/int_output/')
parser.add_argument('--outckpts', default='./training/')
parser.add_argument('--outlogs', default='./training/')
parser.add_argument('--remark', default='test')
parser.add_argument('--test', default='')  # '' = train+test, 'test' = test-only with pretrained
parser.add_argument('--hostname', default=socket.gethostname())
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--beta', type=float, default=0.50)
# =========================== GAN Iteration =======================
parser.add_argument('--gan_niter', type=int, default=200, help='GAN phase epochs (0 = skip)')
parser.add_argument('--gan_lr', type=float, default=1e-4)
parser.add_argument('--gan_lambda_l1', type=float, default=50.0, help='L1 weight for G')
parser.add_argument('--gan_perm_seed', type=int, default=123, help='seed for swapped pairing')
parser.add_argument('--gan_outdir', default='output/final_output', help='where GAN grids are saved')

# ============================ Constants / Settings ============================ #
processing_image_size = (128, 128)
secret_scene_processing_size = (64, 64)
cut_off_epoch = 100  # switch to GAN stage after this many epochs
retrain = False  # load pretrained H/R if True or if --test == 'test'


# ============================ Small Utils ============================ #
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


def gan_swapped_zip(cover_loader, secret_loader, seed: int):
    rng = np.random.default_rng(seed)
    secret_batches = [b for b in secret_loader]
    idxs = np.arange(len(secret_batches))
    rng.shuffle(idxs)
    for i, cb in enumerate(cover_loader):
        sb = secret_batches[idxs[i % len(secret_batches)]]
        yield cb, sb


# ============================ Data Utils ============================ #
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


def tfms(train=True, img_size=128):
    return tvT.Compose([
        tvT.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        tvT.ToTensor(),
    ])


def _paired_subsets(cov_ds, sec_ds):
    """Truncate both datasets to the same smallest length to keep pairs aligned."""
    min_len = min(len(cov_ds), len(sec_ds))
    if len(cov_ds) != len(sec_ds):
        print(
            f"[load_folders] Warning: cover/secret counts differ ({len(cov_ds)} vs {len(sec_ds)}). Truncating to {min_len}.")
    idx = list(range(min_len))
    return Subset(cov_ds, idx), Subset(sec_ds, idx), min_len


def load_folders(root, bs, workers):
    def folder(p, train): return datasets.ImageFolder(p, tfms(train=train))

    def mkdl(ds, sampler, drop_last):
        return DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=True,
                          shuffle=False, sampler=sampler, drop_last=drop_last,
                          persistent_workers=(workers > 0))

    # ---- train ----
    train_cov_ds = folder(os.path.join(root, 'train_cover'), train=True)
    train_sec_ds = folder(os.path.join(root, 'train_secret'), train=True)
    train_cov_ds, train_sec_ds, train_len = _paired_subsets(train_cov_ds, train_sec_ds)
    train_sampler = SharedIndexSampler(train_len, shuffle=True)
    train_cover_loader = mkdl(train_cov_ds, train_sampler, drop_last=True)
    train_secret_loader = mkdl(train_sec_ds, train_sampler, drop_last=True)

    # ---- validation ----
    val_cov_ds = folder(os.path.join(root, 'validation_cover'), train=False)
    val_sec_ds = folder(os.path.join(root, 'validation_secret'), train=False)
    val_cov_ds, val_sec_ds, val_len = _paired_subsets(val_cov_ds, val_sec_ds)
    val_sampler = SharedIndexSampler(val_len, shuffle=False)
    val_cover_loader = mkdl(val_cov_ds, val_sampler, drop_last=False)
    val_secret_loader = mkdl(val_sec_ds, val_sampler, drop_last=False)

    # ---- test ----
    test_cov_ds = folder(os.path.join(root, 'test_cover'), train=False)
    test_sec_ds = folder(os.path.join(root, 'test_secret'), train=False)
    test_cov_ds, test_sec_ds, test_len = _paired_subsets(test_cov_ds, test_sec_ds)
    test_sampler = SharedIndexSampler(test_len, shuffle=False)
    test_cover_loader = mkdl(test_cov_ds, test_sampler, drop_last=False)
    test_secret_loader = mkdl(test_sec_ds, test_sampler, drop_last=False)

    return (train_cover_loader, train_secret_loader,
            val_cover_loader, val_secret_loader,
            test_cover_loader, test_secret_loader)


# ============================ NN Init & Plotting ============================ #

def weights_init(m):
    n = m.__class__.__name__
    if 'Conv' in n and hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 0.0, 0.02)
    if 'BatchNorm' in n and hasattr(m, 'weight') and m.weight is not None:
        nn.init.normal_(m.weight, 1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None: nn.init.zeros_(m.bias)


def to_grid_img(t):
    t = t.detach().cpu()
    if t.ndim == 4 and t.size(1) in (1, 3): t = t[0]
    if t.ndim == 3 and t.size(0) in (1, 3): t = t.permute(1, 2, 0)
    a = t.numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return np.clip(a, 0, 1)


def plot_grid_triplet(cover, int_cont, cont, secret_lensless, rec_secret, partial_rec, save_path, metrics=None, n=6):
    titles = ["Cover", "Int_Container", "Container", "Secret", "Recovered Secret", "Partial Reconstruction",
              "Diff(Cont-Cov)"]
    stacks = [cover, int_cont, cont, secret_lensless, rec_secret, partial_rec, cont - cover]
    r = len(stacks)
    n = min(n, cover.size(0))
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=100)
    for i in range(r):
        for j in range(n):
            axes[i, j].axis("off")
            img = to_grid_img(stacks[i][j])
            axes[i, j].imshow(img)
            if i == 0: axes[i, j].set_title(f"#{j + 1}", fontsize=11)
        axes[i, 0].annotate(titles[i], xy=(0, 0.5), xytext=(-35, 0), xycoords='axes fraction',
                            textcoords='offset points', ha='right', va='center', fontsize=10, fontweight='bold')
    if metrics:
        for j in range(min(n, len(metrics))):
            psnr, ssim, mse = float(metrics[j]["PSNR"]), float(metrics[j]["SSIM"]), float(metrics[j]["RMSE"])
            axes[-1, j].text(0.5, -0.25, f"PSNR {psnr:.2f}\nSSIM {ssim:.3f}\nRMSE {mse:.5f}",
                             ha='center', va='top', fontsize=9, transform=axes[-1, j].transAxes)
    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_grid_gan(cover, cont, secret_clean, rev_partial, gan_out, save_path, n=6):
    titles = ["Cover", "Container", "Clean Secret Target", "Rnet Partial", "GAN Output", "GAN-Partial Δ"]
    stacks = [cover, cont, secret_clean, rev_partial, gan_out, gan_out - rev_partial]
    r = len(stacks);
    n = min(n, cover.size(0))
    fig, axes = plt.subplots(r, n, figsize=(4 * n, 3 * r), dpi=100)
    for i in range(r):
        for j in range(n):
            axes[i, j].axis("off")
            axes[i, j].imshow(to_grid_img(stacks[i][j]))
            if i == 0: axes[i, j].set_title(f"#{j + 1}", fontsize=11)
        axes[i, 0].annotate(titles[i], xy=(0, 0.5), xytext=(-35, 0), xycoords='axes fraction',
                            textcoords='offset points', ha='right', va='center', fontsize=10, fontweight='bold')
    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches='tight');
    plt.close(fig)


# ============================ Device & Data Root ============================ #

def get_device_and_root():
    if torch.cuda.is_available():
        return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
    return torch.device("cpu"), "/Users/patthar/Documents/Projects/DATA/steg_data/", 4


# ============================ Forward ============================ #

def _resize_antialiased(x, size=(64, 64)):
    """Antialiased bicubic downsampling for smoother and colour-accurate resizing."""
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):
    """
    Executes a forward pass through the Hiding (Hnet) and Reveal (Rnet) networks.
    """
    # 1) Resize secret to 64×64
    secrets_64 = _resize_antialiased(secrets, size=secret_scene_processing_size)

    # 2) Convert secret into lensless domain (no gradient propagation)
    with torch.no_grad():
        lensless = lenslessConverter.convert_into_lensless(secrets_64).to(covers.device)

    # 3) Diagnostic LSB embedding (not used directly in forward pass)
    x_lsb = embed_lsb_2bits_batch(covers, secrets_64)

    # 4) Generate container from Hiding Network
    container = Hnet(covers, secrets_64)

    # 5) Cover fidelity loss
    loss_H = CombinedLossNew(factors=(0.90, 0.07, 0.03)).to(device)(container, covers)

    # 6) Reveal the secret
    rev_secret = Rnet(container)
    if isinstance(rev_secret, tuple):
        rev_secret = rev_secret[0]

    # 7) Partial reconstruction for visualization
    rev_partial = lenslessConverter.partial_reconstruct_tensor_rev_V6(rev_secret).to(device)

    # 8) Secret fidelity loss
    loss_R = loss_R_simple_two(rev_secret, lensless, container, w_neg=0.2)

    return container, x_lsb, loss_H, rev_secret, rev_partial, loss_R, lensless


# ============================ Train Loop ============================ #

def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                optimizerH, optimizerR):
    """
    One training epoch with epoch-wise re-pairing.
    """
    train_cover, train_secret = loaders

    # epoch-wise re-pairing (aligned permutation)
    if hasattr(train_cover.sampler, "set_epoch"):
        train_cover.sampler.set_epoch(epoch)
    if hasattr(train_secret.sampler, "set_epoch"):
        train_secret.sampler.set_epoch(epoch)

    # stage modes
    if epoch < cut_off_epoch:
        Hnet.train();
        Rnet.train()
    else:
        Hnet.eval();
        Rnet.eval()

    if hasattr(Rnet, 'use_center_weight'):
        Rnet.use_center_weight = (epoch < cut_off_epoch)

    Hm, Rm, Sm = Avg(), Avg(), Avg()

    for i, (cb, sb) in enumerate(zip(train_cover, train_secret)):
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

            # Optional gradient clipping:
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


# ============================ Eval Loop ============================ #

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

            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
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
                    cover=covers,
                    int_cont=int_cont,
                    cont=container.detach(),
                    secret_lensless=lensless,
                    rec_secret=rev_secret,
                    partial_rec=rev_partial,
                    save_path=save_path,
                    metrics=met,
                    n=min(5, covers.size(0))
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


# ============================ GAN Train/Eval ============================ #
def l1_lambda_schedule(epoch: int, total: int, high: float, low: float = 12.5) -> float:
    """
    Cosine decay from `high` → `low` across [0 .. total-1].
    Keeps early epochs rec-heavy, later epochs allow adversarial to shape detail.
    """
    if total <= 1:
        return low
    t = min(max(epoch / (total - 1), 0.0), 1.0)
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t))


def smooth_labels_like(t: torch.Tensor, real: bool, eps: float = 0.05) -> torch.Tensor:
    """
    For BCE targets, returns randomized soft labels shaped like `t`:
      real → uniform in [1-eps, 1]
      fake → uniform in [0, eps]
    """
    if real:
        return (1.0 - eps) + eps * torch.rand_like(t)
    else:
        return eps * torch.rand_like(t)


def add_instance_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Add tiny Gaussian noise to stabilize D. Use small sigma (e.g., 0.03 → 0.01).
    """
    if sigma <= 0:
        return x
    return x + sigma * torch.randn_like(x)


# ============================ GAN Train/Eval ============================ #

def gan_train_epoch(epoch, cover_loader, secret_loader, Hnet, Rnet, G, D, optG, optD,
                    device, opt, logPath, writer):
    """
    Train the post-phase GAN:
      - G: maps Rnet partial recon (rev_partial) → clean secret
      - D: discriminates real clean secret vs G(rev_partial)
    H/R stay frozen (eval mode).
    """
    Hnet.eval();
    Rnet.eval();
    G.train();
    D.train()

    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()

    Gm, Dm = Avg(), Avg()

    # cosine-decayed L1 lambda this epoch
    cur_l1 = l1_lambda_schedule(epoch, total=opt.gan_niter, high=opt.gan_lambda_l1, low=12.5)
    writer.add_scalar('gan/l1_lambda', cur_l1, epoch)

    for (cb, sb) in gan_swapped_zip(cover_loader, secret_loader, seed=opt.gan_perm_seed + epoch):
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        with torch.no_grad():
            # R/H forward to get partial recon; target is *clean* secret
            container, _, _, rev_secret, rev_partial, _, _ = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=False
            )

        # size-match GT secret to partial recon spatially
        secret_target = secrets
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:], mode="bicubic",
                                          align_corners=False)

        # ----- D step -----
        optD.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake = G(rev_partial.detach())

        # gentle regularization: instance noise (+ small label smoothing)
        sigma = 0.03 if epoch < 30 else 0.01
        real_in = add_instance_noise(secret_target, sigma=sigma)
        fake_in = add_instance_noise(fake, sigma=sigma)

        pred_real = D(real_in)
        pred_fake = D(fake_in)

        real_targets = smooth_labels_like(pred_real, real=True, eps=0.05)  # 0.95..1.0
        fake_targets = smooth_labels_like(pred_fake, real=False, eps=0.05)  # 0..0.05

        d_real = bce(pred_real, real_targets)
        d_fake = bce(pred_fake, fake_targets)
        loss_D = 0.5 * (d_real + d_fake)
        loss_D.backward()
        optD.step()

        # ----- G step -----
        optG.zero_grad(set_to_none=True)
        fake = G(rev_partial)  # forward again without detach for grads
        pred_fake = D(fake)
        adv = bce(pred_fake, torch.ones_like(pred_fake))  # standard "fool D"
        rec = l1(fake, secret_target)  # identity/rec guidance
        loss_G = adv + cur_l1 * rec
        loss_G.backward()
        optG.step()

        # meters + logs
        Gm.update(loss_G.item(), covers.size(0))
        Dm.update(loss_D.item(), covers.size(0))
        # log components so you can see when adv starts to matter
        global_step = epoch * len(cover_loader)
        writer.add_scalar('gan/adv_term', adv.item(), global_step)
        writer.add_scalar('gan/rec_term', rec.item(), global_step)

    msg = f"[GAN Epoch {epoch}] G: {Gm.avg:.4f} | D: {Dm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('gan/G_loss_avg', Gm.avg, epoch)
    writer.add_scalar('gan/D_loss_avg', Dm.avg, epoch)


def gan_eval_once(kind, epoch, cover_loader, secret_loader, Hnet, Rnet, G, device, outdir, logPath):
    """
    Simple qualitative dump: show cover, container, GT secret, Rnet partial, and refined output.
    """
    Hnet.eval();
    Rnet.eval();
    G.eval()
    with torch.no_grad():
        cb = next(iter(cover_loader))
        sb = next(iter(secret_loader))
        covers = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

        container, _, _, rev_secret, rev_partial, _, _ = forward_h_r(
            Hnet, Rnet, covers, secrets, device, stage_train=False
        )

        secret_target = secrets
        if secret_target.shape[-2:] != rev_partial.shape[-2:]:
            secret_target = F.interpolate(secret_target, size=rev_partial.shape[-2:], mode="bicubic",
                                          align_corners=False)

        gan_out = G(rev_partial)

        os.makedirs(outdir, exist_ok=True)
        save_path = os.path.join(outdir, f"{kind}_GAN_epoch_{epoch}_b0.png")
        plot_grid_gan(covers, container.detach(), secret_target, rev_partial, gan_out, save_path,
                      n=min(5, covers.size(0)))
        print_log(f"[GAN {kind}] wrote {save_path}", logPath, debug=False)


# ============================ Main ============================ #
if __name__ == '__main__':
    opt = parser.parse_args()

    device, DATA_BASE_FOLDER, default_bs = get_device_and_root()
    opt.batchSize = default_bs

    # Pretrained dirs (same as your originals)
    TRAINED_MODEL_DIRECTORY_FOR_TESTING = \
        "/scratch/p522p287/CODE/LiGANS/training/g020_May_27_2025_01-10-27_AM_test/"

    # Experiment naming
    cur_time = time.strftime('%b_%d_%Y_%I-%M-%S_%p', time.localtime())
    safe = lambda s: re.sub(r'[<>:"/\\|?*, ]', '_', s)
    exp = f"{safe(opt.hostname)}_{safe(cur_time)}_{safe(opt.remark)}"

    # Paths
    out_ckpt = os.path.join(opt.outckpts, exp, "checkPoints")
    out_logs = os.path.join(opt.outlogs, exp, "trainingLogs")
    out_pics = os.path.join(opt.outPics, exp, "output")
    make_dirs(out_ckpt, out_logs, out_pics)
    logPath = os.path.join(out_logs, f'{opt.dataset}_{opt.batchSize}_log.txt')
    writer = SummaryWriter(log_dir=os.path.join("runs", exp))

    # Data
    n_workers = min(opt.workers, mp.cpu_count())
    (train_cover_loader, train_secret_loader,
     val_cover_loader, val_secret_loader,
     test_cover_loader, test_secret_loader) = load_folders(DATA_BASE_FOLDER, opt.batchSize, n_workers)

    # Nets
    Hnet = SwinHidingNet6Ch(
        mid_channels=80,
        out_channels=3,
        patch_size=4,
        num_groups=2,  # keep compact — stable gradients
        inner_layers=2,
        win=4,  # proven better for local writing
        num_heads=4,
        mlp_ratio=4.0,
        drop=0.05,
        attn_drop=0.10,
        drop_path=0.10,
        use_film=False,
        pad=0,
        res_scale=0.31  # small bump from 0.30 — compromise
    ).to(device)
    Rnet = RevealNet(
        embed_dim=112,  # slightly wider
        depth=6,
        num_heads=8,
        window_size=8,
        scale_unshuffle=2.3,  # structure-leaning
        scale_hpf=2.0  # noise-controlled
    ).to(device)
    # Rnet = RevealNet(embed_dim=96, depth=6, num_heads=6, window_size=8).to(device)

    if retrain or opt.test == 'test':
        Hnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netH.pth"),
                                        map_location='cpu'))
        Rnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netR.pth"),
                                        map_location='cpu'))
    else:
        Hnet.apply(weights_init)
        Rnet.apply(weights_init)

    if opt.ngpu > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    last_epoch = 0

    # Optims & schedulers
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    schedulerH = ReduceLROnPlateau(opt_H, mode='min', factor=0.2, patience=5, verbose=True)
    schedulerR = ReduceLROnPlateau(opt_R, mode='min', factor=0.2, patience=5, verbose=True)

    print_log(str(opt), logPath, debug=opt.debug)

    # Train / Val or Test-only
    if opt.test == '':
        for epoch in range(last_epoch, opt.niter + last_epoch):
            train_epoch(
                epoch,
                loaders=(train_cover_loader, train_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer,
                optimizerH=opt_H, optimizerR=opt_R
            )
            val_total, val_R = eval_loop(
                'val',
                loaders=(val_cover_loader, val_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer,
                out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=epoch
            )
            schedulerH.step(val_total);
            schedulerR.step(val_R)
            torch.save(Hnet.state_dict(), os.path.join(out_ckpt, "netH.pth"))
            torch.save(Rnet.state_dict(), os.path.join(out_ckpt, "netR.pth"))

    # Final test
    eval_loop(
        'test',
        loaders=(test_cover_loader, test_secret_loader),
        Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
        logPath=logPath, writer=writer,
        out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=0
    )

    # -------------------- Optional GAN Refiner Phase --------------------
    if opt.gan_niter > 0:
        make_dirs(opt.gan_outdir)

        # Freeze H/R by not stepping their optims; keep them in eval() inside loops
        G = UNetRefiner(in_ch=3, base=32).to(device)
        D = PatchDiscriminator128(in_ch=3, base=64).to(device)

        G.apply(lambda m: None)  # weights are already initialized inside the class
        D.apply(lambda m: None)

        optG = torch.optim.AdamW(G.parameters(), lr=opt.gan_lr, betas=(0.5, 0.999))
        optD = torch.optim.AdamW(D.parameters(), lr=opt.gan_lr, betas=(0.5, 0.999))

        # Optional: tiny TV prior (set to 0.0 to disable)
        tv_lambda = 0.0

        for ge in range(opt.gan_niter):
            gan_train_epoch(
                ge,
                cover_loader=train_cover_loader,
                secret_loader=train_secret_loader,
                Hnet=Hnet, Rnet=Rnet,
                G=G, D=D, optG=optG, optD=optD,
                device=device, opt=opt, logPath=logPath, writer=writer,
            )
            gan_eval_once('val', ge, val_cover_loader, val_secret_loader, Hnet, Rnet, G, device, opt.gan_outdir,
                          logPath)

        # Final GAN "test" snapshot
        gan_eval_once('test', opt.gan_niter, test_cover_loader, test_secret_loader, Hnet, Rnet, G, device,
                      opt.gan_outdir, logPath)

    writer.close()
    print("completed !!")