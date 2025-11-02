# Author : Pramil Paudel
# This project is an effective demonstration of covet communication with effective utilization of the lensless imaging system
import argparse
import multiprocessing as mp
import re
import socket
import time

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Subset
from torchvision.transforms import InterpolationMode

from image_combiner import embed_lsb_2bits_batch
from stego.HidingNetworkUpdated import SwinHidingNet6Ch
from stego.custom_loss import loss_R_simple, CombinedLossNew, loss_R_simple_two

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stego.SwinReveal import RevealNet as RevealNet
from stego.Stego_Utlis import compute_metrics
import lensless.lenslessConverter as lenslessConverter
import utils.transformed as transforms
import os
from torch.utils.data import DataLoader, Sampler
from torchvision import datasets
from torchvision import transforms
# ============================ Args (only used ones) ============================ #
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default="test")
parser.add_argument('--workers', type=int, default=0)
parser.add_argument('--batchSize', type=int, default=2)
parser.add_argument('--niter', type=int, default=100)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--beta1', type=float, default=0.9)
parser.add_argument('--ngpu', type=int, default=1)
parser.add_argument('--outPics', default='./training/')
parser.add_argument('--outckpts', default='./training/')
parser.add_argument('--outlogs', default='./training/')
parser.add_argument('--remark', default='test')
parser.add_argument('--test', default='')  # '' = train+test, 'test' = test-only with pretrained
parser.add_argument('--hostname', default=socket.gethostname())
parser.add_argument('--debug', type=bool, default=False)
parser.add_argument('--beta', type=float, default=0.20)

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


def get_device_and_root():
    if torch.cuda.is_available():
        return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
    # return torch.device("cpu"), "C://Users/p522p287/Documents/PhDCS/data/", 4
    return torch.device("cpu"), "/Users/patthar/Documents/Projects/DATA/steg_data/", 4
    # return torch.device("cpu"), "/home/p522p287/Documents/data/steg_data/", 4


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
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])


def _paired_subsets(cov_ds, sec_ds):
    """Truncate both datasets to the same smallest length to keep pairs aligned."""
    min_len = min(len(cov_ds), len(sec_ds))
    if len(cov_ds) != len(sec_ds):
        print(f"[load_folders] Warning: cover/secret counts differ "
              f"({len(cov_ds)} vs {len(sec_ds)}). Truncating to {min_len}.")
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


# def load_folders(root, bs, workers):
#     def folder(p): return datasets.ImageFolder(p, tfms())
#
#     mkdl = lambda p, sh, dl: DataLoader(folder(p), batch_size=bs, num_workers=workers,
#                                         pin_memory=True, shuffle=sh, drop_last=dl)
#     train_cover = mkdl(os.path.join(root, 'train_cover'), True, True)
#     train_secret = mkdl(os.path.join(root, 'train_secret'), True, True)
#     val_cover = mkdl(os.path.join(root, 'validation_cover'), False, False)
#     val_secret = mkdl(os.path.join(root, 'validation_secret'), False, False)
#     test_cover = mkdl(os.path.join(root, 'test_cover'), False, False)
#     test_secret = mkdl(os.path.join(root, 'test_secret'), False, False)
#     return train_cover, train_secret, val_cover, val_secret, test_cover, test_secret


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
            psnr, ssim, mse = float(metrics[j]["PSNR"]), float(metrics[j]["SSIM"]), float(metrics[j]["MSE"])
            axes[-1, j].text(0.5, -0.25, f"PSNR {psnr:.2f}\nSSIM {ssim:.3f}\nMSE {mse:.5f}",
                             ha='center', va='top', fontsize=9, transform=axes[-1, j].transAxes)
    make_dirs(os.path.dirname(save_path))
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


# def safe_partial_reconstruct(converter, x):
#     if x.dim() == 3: x = x.unsqueeze(0)  # force (1,C,H,W)
#     return converter.partial_reconstruct_tensor_rev(x)


def _resize_antialiased(x, size=(64, 64)):
    """Antialiased bicubic downsampling for smoother and colour-accurate resizing."""
    try:
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        # Fallback for older PyTorch versions without 'antialias' flag
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)


def forward_h_r(Hnet, Rnet, covers, secrets, device, stage_train=True):
    """
    Executes a forward pass through the Hiding (Hnet) and Reveal (Rnet) networks.

    Steps:
        1. Resize the secret image to match the reveal network input (default 64×64).
        2. Convert the resized secret into the lensless (PSF) domain.
        3. Embed the secret into the cover (diagnostic LSB embedding).
        4. Generate the stego container via Hnet.
        5. Compute cover fidelity loss.
        6. Reconstruct the secret using Rnet and compute reveal loss.
        7. Return all relevant tensors and losses for monitoring/training.
    """

    # 1) Resize secret to 64×64 using antialiased bicubic interpolation
    secrets_64 = _resize_antialiased(secrets, size=secret_scene_processing_size)

    # 2) Convert secret into lensless domain (no gradient propagation)
    with torch.no_grad():
        lensless = lenslessConverter.convert_into_lensless(secrets_64).to(covers.device)

    # 3) Create diagnostic LSB embedding (not used directly in forward pass)
    x_lsb = embed_lsb_2bits_batch(covers, secrets_64)

    # 4) Generate container from Hiding Network
    # covers = covers.clamp(-1.0, 1.0)
    # secrets_64 = secrets_64.clamp(-1.0, 1.0)
    container = Hnet(covers, secrets_64)

    # 5) Compute cover fidelity loss (weighted combination of pixel, SSIM, perceptual)
    loss_H = CombinedLossNew(factors=(0.9, 0.05, 0.05)).to(device)(container, covers)

    # 6) Reconstruct the hidden secret using the Reveal Network
    rev_secret = Rnet(container)
    if isinstance(rev_secret, tuple):
        rev_secret = rev_secret[0]

    # 7) Partial reconstruction for visualization (e.g., to verify decoding quality)
    rev_partial = lenslessConverter.partial_reconstruct_tensor_rev(rev_secret).to(device)

    # 8) Compute secret fidelity loss (e.g., MSE with small negative weight)
    loss_R = loss_R_simple_two(rev_secret, lensless, container, w_neg=0.2)

    return container, x_lsb, loss_H, rev_secret, rev_partial, loss_R, lensless


# ============================ Steganographic Train Loops ============================ #
# ============================ Steganographic Train Loops ============================ #
def train_epoch(epoch, loaders, Hnet, Rnet, opt, device, logPath, writer,
                g_pack, optimizerH, optimizerR):
    """
    One training epoch with epoch-wise re-pairing:
      - Re-seeds the shared sampler so cover/secret get a fresh, aligned permutation.
      - Stage 1 (epoch < cut_off_epoch): joint optimization of Hnet and Rnet.
      - Validation/test loaders remain deterministic (no reshuffle).
    """
    train_cover, train_secret = loaders

    # --- epoch-wise re-pairing (CRITICAL) ---
    # Both train loaders use the same SharedIndexSampler instance.
    # Calling set_epoch() here produces a fresh (but aligned) random order each epoch.
    if hasattr(train_cover.sampler, "set_epoch"):
        train_cover.sampler.set_epoch(epoch)
    if hasattr(train_secret.sampler, "set_epoch"):
        train_secret.sampler.set_epoch(epoch)

    # --- train/eval modes by stage ---
    if epoch < cut_off_epoch:
        Hnet.train()
        Rnet.train()
    else:
        Hnet.eval()
        Rnet.eval()

    # Some RevealNet variants expose a center-weight switch; keep consistent with stage.
    if hasattr(Rnet, 'use_center_weight'):
        Rnet.use_center_weight = (epoch < cut_off_epoch)

    Hm, Rm, Sm = Avg(), Avg(), Avg()

    for i, (cb, sb) in enumerate(zip(train_cover, train_secret)):
        # Datasets may return (img, label); we only need the tensor.
        covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device, non_blocking=True)
        secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device, non_blocking=True)

        if epoch < cut_off_epoch:
            # ---- Joint optimization (H & R) ----
            Hnet.zero_grad(set_to_none=True)
            Rnet.zero_grad(set_to_none=True)

            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, stage_train=True
            )

            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))

            total = loss_H + opt.beta * loss_R
            total.backward()

            # Optional but usually helpful for stability with deeper RSTB:
            # torch.nn.utils.clip_grad_norm_(Hnet.parameters(), 1.0)
            # torch.nn.utils.clip_grad_norm_(Rnet.parameters(), 1.0)

            optimizerH.step()
            optimizerR.step()

            Sm.update(loss_H.item() + loss_R.item(), covers.size(0))

            # # --- lightweight gradient diagnostics (kept; useful to detect collapse) ---
            # def _grad_sum(m):
            #     s = 0.0
            #     for p in m.parameters():
            #         if p.grad is not None:
            #             s += p.grad.abs().sum().item()
            #     return s
            # print('H grad sum:', _grad_sum(Hnet))
            # print('R grad sum:', _grad_sum(Rnet))
            #
            # # --- quick qualitative dump on first batch of each epoch ---
            # if i == 0:
            #     with torch.no_grad():
            #         met = compute_metrics(torch.clamp(covers, 0, 1),
            #                               torch.clamp(container.detach(), 0, 1))
            #     plot_grid_triplet(
            #         cover=covers, int_cont=int_cont, cont=container.detach(),
            #         secret_lensless=lensless, rec_secret=rev_secret, partial_rec=rev_partial,
            #         save_path=f"{opt.outPics}/train_epoch_{epoch}_{i}.png",
            #         metrics=met, n=min(5, covers.size(0))
            #     )

    msg = f"[Epoch {epoch}] H: {Hm.avg:.4f} | R: {Rm.avg:.4f} | Sum: {Sm.avg:.4f}"
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar('train/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar('train/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar('train/sum_loss_avg', Sm.avg, epoch)


# ============================ Evaluation Loop ============================ #
def eval_loop(kind, loaders, Hnet, Rnet, opt, device, logPath, writer,
              g_pack, out_dir, epoch):
    """
    Evaluation loop (validation/test).
    - Runs Hnet/Rnet in eval mode.
    - Aggregates H (cover fidelity) and R (reveal) losses.
    - On the first batch, saves a qualitative grid to opt.outPics for visual tracking.
    """
    cover_loader, secret_loader = loaders
    Hnet.eval()
    Rnet.eval()
    if hasattr(Rnet, 'use_center_weight'):
        Rnet.use_center_weight = True

    Hm, Rm = Avg(), Avg()

    with torch.no_grad():
        for i, (cb, sb) in enumerate(zip(cover_loader, secret_loader)):
            # Some datasets return (img, label); we only need the tensor.
            covers  = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
            secrets = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)

            # Forward pass (stage_train=False)
            container, int_cont, loss_H, rev_secret, rev_partial, loss_R, lensless = forward_h_r(
                Hnet, Rnet, covers, secrets, device, False
            )

            # Accumulate losses
            Hm.update(loss_H.item(), covers.size(0))
            Rm.update(loss_R.item(), covers.size(0))

            # --- Qualitative grid: only once per eval call (first batch) ---
            if i == 0:
                try:
                    met = compute_metrics(torch.clamp(covers, 0, 1),
                                          torch.clamp(container.detach(), 0, 1))
                except Exception:
                    met = None  # keep going even if metric computation fails

                save_path = f"{opt.outPics}/{kind}_epoch_{epoch}_b0.png"
                plot_grid_triplet(
                    cover=covers,
                    int_cont=int_cont,
                    cont=container.detach(),
                    secret_lensless=lensless,      # true lensless target for reference
                    rec_secret=rev_secret,
                    partial_rec=rev_partial,
                    save_path=save_path,
                    metrics=met,
                    n=min(5, covers.size(0))
                )

    # Report
    norm_R = Rm.avg / (Rm.avg + 1e-6) * Hm.avg
    total = Hm.avg + opt.beta * norm_R
    msg = (f"{kind.title()} Epoch {epoch}: H={Hm.avg:.6f} R={Rm.avg:.6f} "
           f"NormR={norm_R:.6f} Total={total:.6f}")
    print_log(msg, logPath, debug=opt.debug)
    writer.add_scalar(f'{kind}/H_loss_avg', Hm.avg, epoch)
    writer.add_scalar(f'{kind}/R_loss_avg', Rm.avg, epoch)
    writer.add_scalar(f'{kind}/sum_loss_avg', total, epoch)
    return total, Rm.avg



# ============================ Main ============================ #
if __name__ == '__main__':
    opt = parser.parse_args()

    device, DATA_BASE_FOLDER, default_bs = get_device_and_root()
    opt.batchSize = default_bs  # keep your original device-based batch sizing

    # Pretrained dirs (same as your originals)
    TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/scratch/p522p287/CODE/LiGANS/training/g020_May_27_2025_01-10-27_AM_test/"
    TRAINED_MODEL_DIRECTORY_FOR_GAN = "/scratch/p522p287/CODE/LiGANS/training/g020_May_19_2025_05-20-02_PM_/"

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
    Hnet = SwinHidingNet6Ch(
        mid_channels=80,
        out_channels=3,
        patch_size=4,
        num_groups=2,
        inner_layers=2,
        win=4,
        num_heads=4,
        mlp_ratio=4.0,
        drop=0.05,
        attn_drop=0.15,
        drop_path=0.2,
        use_film=False,
        pad=0
    ).to(device)
    Rnet = RevealNet(embed_dim=96, depth=6, num_heads=6, window_size=8).to(device)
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

    # GAN pack (unchanged behaviour)
    # model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D, losses, iter_losses, last_epoch = G_utils.load_models(
    #     netG='unet128', netD='basic', chkpoint=0, learning_rate=1e-4, device=device,
    #     test_mode="skipping", len_data=len(train_cover_loader),
    #     batch_size=opt.batchSize, ngpu=1,
    #     test_directory=os.path.join(TRAINED_MODEL_DIRECTORY_FOR_GAN, "checkPoints/")
    # )
    # Temporary
    last_epoch = 0
    # g_pack = (model_G, model_D, opt_G, opt_D, scheduler_G, scheduler_D, losses, iter_losses)
    g_pack = None

    # Optims & schedulers
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    schedulerH = ReduceLROnPlateau(opt_H, mode='min', factor=0.2, patience=5, verbose=True)
    schedulerR = ReduceLROnPlateau(opt_R, mode='min', factor=0.2, patience=5, verbose=True)

    print_log(str(opt), logPath, debug=opt.debug)
    best_val = float('inf')

    # Train / Val or Test-only
    if opt.test == '':
        for epoch in range(last_epoch, opt.niter + last_epoch):
            train_epoch(
                epoch,
                loaders=(train_cover_loader, train_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer, g_pack=g_pack,
                optimizerH=opt_H, optimizerR=opt_R
            )
            val_total, val_R = eval_loop(
                'val',
                loaders=(val_cover_loader, val_secret_loader),
                Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                logPath=logPath, writer=writer, g_pack=g_pack,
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
        logPath=logPath, writer=writer, g_pack=g_pack,
        out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=0
    )
    writer.close()
    print("completed !!")
