import argparse
import math
import multiprocessing as mp
import os
import re
import socket
import time

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from gan_run import build_gan, gan_train_epoch, gan_eval_once, compute_l1_lambda, compute_w_adv, compute_d_controls
from stego.HidingNetworkUpdated import SwinHidingNet6Ch
from stego.SwinReveal import RevealNet as RevealNet
from stego_run import (
    load_folders, make_dirs, print_log, train_epoch, eval_loop
)
from gan_run import build_gan, gan_train_epoch, gan_eval_once, GanHistory, plot_gan_training
from torch.optim.lr_scheduler import LambdaLR


# -------------------------- args --------------------------
def build_args():
    parser = argparse.ArgumentParser()
    # ------------------ No of epochs ----------------------
    parser.add_argument('--niter', type=int, default=100)
    parser.add_argument('--gan_niter', type=int, default=100, help='GAN phase epochs (0 = skip)')
    # ------------------ Rest of the other Parameters -------
    parser.add_argument('--dataset', default="test")
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--batchSize', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--ngpu', type=int, default=1)
    parser.add_argument('--outPics', default='./training/output/int_output/')
    parser.add_argument('--outckpts', default='./training/')
    parser.add_argument('--outlogs', default='./training/')
    parser.add_argument('--remark', default='test')
    parser.add_argument('--test', default='')  # '' = train+test, 'test' = test-only with pretrained
    parser.add_argument('--hostname', default=socket.gethostname())
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--beta', type=float, default=0.50)
    # GAN
    parser.add_argument('--gan_lr', type=float, default=1e-4)
    parser.add_argument('--gan_lambda_l1', type=float, default=50.0, help='L1 weight for G')
    parser.add_argument('--gan_perm_seed', type=int, default=123, help='seed for swapped pairing')
    parser.add_argument('--gan_outdir', default='./training/output/final_output', help='where GAN grids are saved')
    return parser.parse_args()


# -------------------------- env --------------------------
def get_device_and_root():
    if torch.cuda.is_available():
        return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
    # return torch.device("cpu"), "/Users/patthar/Documents/Projects/DATA/steg_data/", 4
    # return torch.device("cpu"), "C://Users/p522p287/Documents/PhDCS/data/", 4
    return torch.device("cpu"), "/Users/patthar/Documents/Projects/DATA/steg_data/", 4
    # return torch.device("cpu"), "/home/p522p287/Documents/data/steg_data/", 4

# cosine cool-down for G; gentle decay for D (TTUR preserved)
g_sched = lambda e: 0.5 * (1 + math.cos(math.pi * min(1.0, e / max(1, opt.gan_niter - 1))))
d_sched = lambda e: 0.7 + 0.3 * (1 + math.cos(math.pi * min(1.0, e / max(1, opt.gan_niter - 1)))) / 2.0

# -------------------------- main --------------------------
if __name__ == '__main__':
    train_gan_only = False
    opt = build_args()

    device, DATA_BASE_FOLDER, default_bs = get_device_and_root()
    opt.batchSize = default_bs

    TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/home/p522p287/scratch/CODE/Li-GAN/training/g020_Nov_03_2025_03-27-52_AM_test/"

    # exp naming & paths
    cur_time = time.strftime('%b_%d_%Y_%I-%M-%S_%p', time.localtime())
    safe = lambda s: re.sub(r'[<>:\"/\\|?*, ]', '_', s)
    exp = f"{safe(opt.hostname)}_{safe(cur_time)}_{safe(opt.remark)}"

    out_ckpt = os.path.join(opt.outckpts, exp, "checkPoints")
    out_logs = os.path.join(opt.outlogs, exp, "trainingLogs")
    out_pics = os.path.join(opt.outPics, exp, "output")
    make_dirs(out_ckpt, out_logs, out_pics)
    logPath = os.path.join(out_logs, f'{opt.dataset}_{opt.batchSize}_log.txt')
    writer = SummaryWriter(log_dir=os.path.join("runs", exp))

    # data
    n_workers = min(opt.workers, mp.cpu_count())
    (train_cover_loader, train_secret_loader,
     val_cover_loader, val_secret_loader,
     test_cover_loader, test_secret_loader) = load_folders(DATA_BASE_FOLDER, opt.batchSize, n_workers)

    # nets
    # PSNR-oriented, small bump in capacity & lower regs
    Hnet = SwinHidingNet6Ch(
        mid_channels=92,  # 80 → 92 (≈15% bump for finer detail)
        out_channels=3,
        patch_size=4,
        num_groups=2,
        inner_layers=3,  # 2 → 3 (slightly deeper; good for PSNR)
        win=4,
        num_heads=4,  # keep heads stable for convergence
        mlp_ratio=4.25,  # 4.0 → 4.25 (tiny width boost)
        drop=0.02,  # lower regularization helps PSNR
        attn_drop=0.04,
        drop_path=0.06,
        use_film=False,
        pad=0,
        res_scale=0.36  # 0.31 → 0.36 (stronger residual, crisper recon)
    ).to(device)

    # Hnet = SwinHidingNet6Ch(
    #     mid_channels=80, out_channels=3, patch_size=4,
    #     num_groups=2, inner_layers=2, win=4,
    #     num_heads=4, mlp_ratio=4.0,
    #     drop=0.05, attn_drop=0.10, drop_path=0.10,
    #     use_film=False, pad=0, res_scale=0.31
    # ).to(device)

    Rnet = RevealNet(
        embed_dim=112, depth=6, num_heads=8, window_size=8,
        scale_unshuffle=2.3, scale_hpf=2.0
    ).to(device)

    # (optional) load pretrained
    if train_gan_only:
        Hnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netH.pth"),
                                        map_location='cpu'))
        Rnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netR.pth"),
                                        map_location='cpu'))

    if opt.ngpu > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    # optims & scheds
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=1e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    schedulerH = ReduceLROnPlateau(opt_H, mode='min', factor=0.2, patience=5, verbose=True)
    schedulerR = ReduceLROnPlateau(opt_R, mode='min', factor=0.2, patience=5, verbose=True)

    print_log(str(opt), logPath, debug=opt.debug)

    # ---------- Train / Val ----------
    if not train_gan_only:
        if opt.test == '':
            for epoch in range(opt.niter):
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
                schedulerH.step(val_total)
                schedulerR.step(val_R)
                torch.save(Hnet.state_dict(), os.path.join(out_ckpt, "netH.pth"))
                torch.save(Rnet.state_dict(), os.path.join(out_ckpt, "netR.pth"))

        # ---------- Final test ----------
        eval_loop(
            'test',
            loaders=(test_cover_loader, test_secret_loader),
            Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
            logPath=logPath, writer=writer,
            out_dir=TRAINED_MODEL_DIRECTORY_FOR_TESTING, epoch=0
        )

    # ---------- Optional GAN Refiner ----------
    history = GanHistory()
    if opt.gan_niter > 0:
        make_dirs(opt.gan_outdir)
        G, D, optG, optD = build_gan(device, opt)
        schedG = LambdaLR(optG, lr_lambda=g_sched)
        schedD = LambdaLR(optD, lr_lambda=d_sched)
        for ge in range(opt.gan_niter):
            stats = gan_train_epoch(
                ge,
                cover_loader=train_cover_loader,
                secret_loader=train_secret_loader,
                Hnet=Hnet, Rnet=Rnet,
                G=G, D=D, optG=optG, optD=optD,
                device=device, opt=opt, logPath=logPath, writer=writer,
            )
            history.append(stats)

            gan_eval_once('val', ge, val_cover_loader, val_secret_loader, Hnet, Rnet, G,
                          device, opt.gan_outdir, logPath)

            plot_path = plot_gan_training(history, opt.gan_outdir)

            print_log(f"[GAN] Curves saved to {plot_path}", logPath, debug=False)
            schedG.step()
            schedD.step()
        gan_eval_once('test', opt.gan_niter, test_cover_loader, test_secret_loader, Hnet, Rnet, G,
                      device, opt.gan_outdir, logPath)
    writer.close()
    print("completed !!")
