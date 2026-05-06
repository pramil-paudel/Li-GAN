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
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.lr_scheduler import ReduceLROnPlateau

# from gan_run_128 import build_gan, gan_train_epoch, gan_eval_once, GanHistory, plot_gan_training
from new_gan_run_128 import build_gan, gan_train_epoch, gan_eval_once, GanHistory, plot_gan_training, VGGPerceptual
from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128
from stego.SwinRevealNew128 import RevealNet128
from stego_run import (
    load_folders, make_dirs, print_log, train_epoch, eval_loop
)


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
    parser.add_argument('--outPics', default='./training')
    parser.add_argument('--outckpts', default='./training/')
    parser.add_argument('--outlogs', default='./training/')
    parser.add_argument('--remark', default='test')
    parser.add_argument('--test', default='')  # '' = train+test, 'test' = test-only with pretrained
    parser.add_argument('--hostname', default=socket.gethostname())
    parser.add_argument('--debug', type=bool, default=False)
    parser.add_argument('--beta', type=float, default=0.30)
    # GAN
    parser.add_argument('--gan_lr', type=float, default=1e-4)
    parser.add_argument('--gan_lambda_l1', type=float, default=50.0, help='L1 weight for G')
    parser.add_argument('--gan_perm_seed', type=int, default=123, help='seed for swapped pairing')
    # parser.add_argument('--gan_outdir', default='./training/output/final_output', help='where GAN grids are saved')
    return parser.parse_args()


# -------------------------- env --------------------------
def get_device_and_root():
    if torch.cuda.is_available():
        # return torch.device("cuda:0"), "/scratch/p522p287/DATA/coco2017/", 4
        return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
        # return torch.device("cuda:0"), "/scratch/p522p287/DATA/STEN_DATA/DIV2K_STEN/", 4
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
    opt.gan_lambda_l1 = 8.0   # restoration regime: enough pressure to remove grid artifacts

    device, DATA_BASE_FOLDER, default_bs = get_device_and_root()
    opt.batchSize = default_bs
    # TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/home/p522p287/scratch/CODE/Li-GAN/training/g020_Nov_03_2025_03-27-52_AM_test/"
    TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/home/p522p287/scratch/CODE/Li-GAN/training/g017_Mar_31_2026_01-52-53_AM_test/"
    # TRAINED_MODEL_DIRECTORY_FOR_TESTING = "/home/p522p287/scratch/CODE/Li-GAN/training/128_DIV2K_OP/"

    # exp naming & paths
    cur_time = time.strftime('%b_%d_%Y_%I-%M-%S_%p', time.localtime())
    safe = lambda s: re.sub(r'[<>:\"/\\|?*, ]', '_', s)
    exp = f"{safe(opt.hostname)}_{safe(cur_time)}_{safe(opt.remark)}"

    exp_root = os.path.join(opt.outPics, exp)
    out_ckpt = os.path.join(exp_root, "checkPoints")
    out_logs = os.path.join(exp_root, "trainingLogs")
    opt.outPics = os.path.join(exp_root, "output", "int_output")
    opt.gan_outdir = os.path.join(exp_root, "output", "gan_output")
    os.makedirs(opt.gan_outdir, exist_ok=True)

    make_dirs(out_ckpt, out_logs, opt.outPics)
    logPath = os.path.join(out_logs, f'{opt.dataset}_{opt.batchSize}_log.txt')
    writer = SummaryWriter(log_dir=os.path.join("runs", exp))

    # data
    n_workers = min(opt.workers, mp.cpu_count())
    (train_cover_loader, train_secret_loader,
     val_cover_loader, val_secret_loader,
     test_cover_loader, test_secret_loader) = load_folders(DATA_BASE_FOLDER, opt.batchSize, n_workers)

    # Hiding and Revealing Network for the stego purpose
    #Setting One
    # Hnet = SwinHidingNet6Ch(
    #     mid_channels=104,
    #     out_channels=3,
    #     patch_size=4,
    #     num_groups=2,
    #     inner_layers=3,
    #     win=4,
    #     num_heads=8,
    #     mlp_ratio=4.5,
    #     drop=0.018,
    #     attn_drop=0.035,
    #     drop_path=0.055,
    #     use_film=False,
    #     pad=0,
    #     res_scale=0.25
    # ).to(device)
    # Rnet = RevealNet(
    #     embed_dim=128,
    #     depth=8,
    #     num_heads=8,
    #     window_size=8,
    #     scale_unshuffle=2.0,
    #     scale_hpf=1.2
    # ).to(device)

    # Setting Two
    #Working Setup
    # Hnet = SwinHidingNet6Ch_Secret128(
    #     mid_channels=112,
    #     patch_size=4,
    #     num_groups=3,
    #     inner_layers=2,
    #     win=8,
    #     num_heads=8,
    #     mlp_ratio=4.0,
    #     drop=0.0,
    #     attn_drop=0.0,
    #     drop_path=0.02,
    #     use_film=True,
    #     pad=0,
    #     res_scale=0.45,
    #     secret_inject_gain=0.6,
    #     no_clamp_train=True
    # ).to(device)
    # Rnet = RevealNet128(
    #     embed_dim=128,
    #     depth=8,
    #     num_heads=8,
    #     window_size=8,
    #     mlp_ratio=4.0,
    #     scale_hpf=2.8
    # ).to(device)

    Hnet = SwinHidingNet6Ch_Secret128(
        mid_channels=112,
        patch_size=4,
        num_groups=4,
        inner_layers=2,
        win=8,
        num_heads=8,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.02,
        use_film=True,
        pad=0,
        res_scale=0.30,
        secret_inject_gain=0.85,
        no_clamp_train=True
    ).to(device)
    Rnet = RevealNet128(
        embed_dim=128,
        depth=8,
        num_heads=8,
        window_size=8,
        mlp_ratio=4.0,
        scale_hpf=0.8 #2.8
    ).to(device)

    # Rnet = RevealNet128(
    #     embed_dim=96,
    #     depth=6,
    #     num_heads=6,
    #     window_size=8,
    #     mlp_ratio=4.0
    # ).to(device)
    # (optional) load pretrained
    if train_gan_only:
        Hnet.load_state_dict(torch.load(os.path.join(TRAINED_MODEL_DIRECTORY_FOR_TESTING, "checkPoints", "netH.pth"),
                                        map_location='cpu'),  strict = False)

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
        vgg = VGGPerceptual(resize_to_224=True).to(device).eval()
        for ge in range(opt.gan_niter):
            stats = gan_train_epoch(
                ge,
                cover_loader=train_cover_loader,
                secret_loader=train_secret_loader,
                Hnet=Hnet, Rnet=Rnet,
                G=G, D=D, optG=optG, optD=optD,
                device=device, opt=opt, logPath=logPath, writer=writer,
                vgg=vgg,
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