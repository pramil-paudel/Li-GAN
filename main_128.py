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
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau

from new_gan_run_128 import (
    build_gan, gan_train_epoch, gan_eval_once,
    GanHistory, plot_gan_training, VGGPerceptual,
)
from stego.HidingNetwork128 import SwinHidingNet6Ch_Secret128
from stego.SwinRevealNew128 import RevealNet128
# from stego.SwinReveal128 import RevealNet128
from stego_run import (
    load_folders, make_dirs, print_log, train_epoch, eval_loop,
    StegoHistory, plot_stego_training,
)


# ──────────────────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────────────────

EXPERIMENT_NAME    = "div2k_abalation_beta0.3"
# DATA_DIR           = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
DATA_DIR           = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"
PRETRAINED_DIR     = "/home/p522p287/scratch/CODE/Li-GAN/training/div2k_abalation_beta0.3/"
OUTPUT_ROOT        = "./training"

# ---- Training ----
STEGO_EPOCHS       = 100
GAN_EPOCHS         = 100
BATCH_SIZE         = 4
LR                 = 1e-4
# Solution
# BETA               = 0.50
# Abalation Testing
BETA               = 0.30
GAN_ONLY           = False
# ---- GAN ----
GAN_LR             = 1e-4
GAN_LAMBDA_L1      = 8.0
GAN_PERM_SEED      = 123

# ---- Hiding Network (Hnet) ----
HNET_CFG = dict(
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0,
    drop=0.0, attn_drop=0.0, drop_path=0.02,
    use_film=True, pad=0, res_scale=0.38,
    secret_inject_gain=0.95, no_clamp_train=True,
)

# ---- Reveal Network (Rnet) ----
RNET_CFG = dict(
    embed_dim=128, depth=8, num_heads=8,
    window_size=8, mlp_ratio=4.0, scale_hpf=0.55,
)


# ──────────────────────────────────────────────────────────
#  CLI (overrides for quick sweeps, not the primary config)
# ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Swin-Stego + GAN Training")
    p.add_argument("--name",       default=EXPERIMENT_NAME,  help="Experiment name")
    p.add_argument("--data",       default=DATA_DIR,         help="Dataset root")
    p.add_argument("--epochs",     type=int, default=STEGO_EPOCHS)
    p.add_argument("--gan_epochs", type=int, default=GAN_EPOCHS)
    p.add_argument("--bs",         type=int, default=BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=LR)
    p.add_argument("--beta",       type=float, default=BETA)
    p.add_argument("--test_only",  action="store_true",      help="Skip training, run test with pretrained")
    p.add_argument("--gan_only",   default=GAN_ONLY,      help="Load pretrained stego, train GAN only")
    p.add_argument("--workers",    type=int, default=0)
    p.add_argument("--debug",      action="store_true")
    return p.parse_args()


# ──────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU")
    return dev


def setup_dirs(name):
    """Create experiment directory tree and return paths."""
    root     = os.path.join(OUTPUT_ROOT, name)
    ckpt     = os.path.join(root, "checkPoints")
    logs     = os.path.join(root, "trainingLogs")
    int_out  = os.path.join(root, "output", "int_output")
    gan_out  = os.path.join(root, "output", "gan_output")
    for d in [ckpt, logs, int_out, gan_out]:
        os.makedirs(d, exist_ok=True)
    return root, ckpt, logs, int_out, gan_out


def build_networks(device):
    """Build Hiding and Reveal networks."""
    Hnet = SwinHidingNet6Ch_Secret128(**HNET_CFG).to(device)
    Rnet = RevealNet128(**RNET_CFG).to(device)
    return Hnet, Rnet


def build_optimizers(Hnet, Rnet, lr):
    """Build AdamW optimizers and ReduceLROnPlateau schedulers."""
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_H = ReduceLROnPlateau(opt_H, mode="min", factor=0.2, patience=5, verbose=True)
    sched_R = ReduceLROnPlateau(opt_R, mode="min", factor=0.2, patience=5, verbose=True)
    return opt_H, opt_R, sched_H, sched_R


def load_pretrained(Hnet, Rnet, ckpt_dir):
    """Load pretrained Hnet and Rnet from checkpoint directory."""
    Hnet.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "checkPoints", "netH.pth"), map_location="cpu"),
        strict=False,
    )
    Rnet.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "checkPoints", "netR.pth"), map_location="cpu"),
    )
    print(f"Loaded pretrained from: {ckpt_dir}")


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = get_device()

    # Paths
    root, ckpt_dir, log_dir, int_out, gan_out = setup_dirs(args.name)
    log_file = os.path.join(log_dir, "training.log")
    writer = SummaryWriter(log_dir=os.path.join("runs", args.name))

    # Pack args into opt-like namespace (for compatibility with stego_run)
    opt = argparse.Namespace(
        niter=args.epochs, gan_niter=args.gan_epochs,
        batchSize=args.bs, lr=args.lr, beta=args.beta,
        ngpu=1, debug=args.debug, dataset=args.name,
        outPics=int_out, gan_outdir=gan_out,
        outckpts=ckpt_dir, outlogs=log_dir,
        remark=args.name, hostname=socket.gethostname(),
        test="" if not args.test_only else "test",
        workers=args.workers,
        gan_lr=GAN_LR, gan_lambda_l1=GAN_LAMBDA_L1, gan_perm_seed=GAN_PERM_SEED,
    )

    # Data
    n_workers = min(args.workers, mp.cpu_count())
    (train_cover, train_secret,
     val_cover,   val_secret,
     test_cover,  test_secret) = load_folders(args.data, args.bs, n_workers)

    # Networks
    Hnet, Rnet = build_networks(device)
    if args.gan_only:
        load_pretrained(Hnet, Rnet, PRETRAINED_DIR)

    if torch.cuda.device_count() > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    # Optimizers
    opt_H, opt_R, sched_H, sched_R = build_optimizers(Hnet, Rnet, args.lr)

    print_log(f"\n{'='*60}", log_file, debug=args.debug)
    print_log(f"Experiment: {args.name}", log_file, debug=args.debug)
    print_log(f"Data:       {args.data}", log_file, debug=args.debug)
    print_log(f"Device:     {device}", log_file, debug=args.debug)
    print_log(f"Stego epochs: {args.epochs}  |  GAN epochs: {args.gan_epochs}", log_file, debug=args.debug)
    print_log(f"Batch size: {args.bs}  |  LR: {args.lr}  |  Beta: {args.beta}", log_file, debug=args.debug)
    print_log(f"Output:     {root}", log_file, debug=args.debug)
    print_log(f"{'='*60}\n", log_file, debug=args.debug)

    # ── Phase 1: Stego Training ──
    history = StegoHistory()

    if not args.gan_only:
        if not args.test_only:
            for epoch in range(args.epochs):
                t_H, t_R, t_total = train_epoch(
                    epoch,
                    loaders=(train_cover, train_secret),
                    Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                    logPath=log_file, writer=writer,
                    optimizerH=opt_H, optimizerR=opt_R,
                )
                history.append_train(t_H, t_R, t_total)

                val_metrics = eval_loop(
                    "val",
                    loaders=(val_cover, val_secret),
                    Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
                    logPath=log_file, writer=writer,
                    out_dir=PRETRAINED_DIR, epoch=epoch,
                )
                history.append_val(**val_metrics)

                sched_H.step(val_metrics["loss_total"])
                sched_R.step(val_metrics["loss_R"])

                torch.save(Hnet.state_dict(), os.path.join(ckpt_dir, "netH.pth"))
                torch.save(Rnet.state_dict(), os.path.join(ckpt_dir, "netR.pth"))

                # Save curves every epoch (overwrites previous)
                plot_path = plot_stego_training(history, root)
                if (epoch + 1) % 10 == 0:
                    print_log(f"Curves saved to {plot_path}", log_file)

        # Test
        eval_loop(
            "test",
            loaders=(test_cover, test_secret),
            Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
            logPath=log_file, writer=writer,
            out_dir=PRETRAINED_DIR, epoch=0,
        )

    # ── Phase 2: GAN Refinement ──
    if args.gan_epochs > 0:
        history = GanHistory()
        G, D, optG, optD = build_gan(device, opt)

        g_sched = lambda e: 0.5 * (1 + math.cos(math.pi * min(1.0, e / max(1, args.gan_epochs - 1))))
        d_sched = lambda e: 0.7 + 0.3 * (1 + math.cos(math.pi * min(1.0, e / max(1, args.gan_epochs - 1)))) / 2.0
        schedG = LambdaLR(optG, lr_lambda=g_sched)
        schedD = LambdaLR(optD, lr_lambda=d_sched)

        vgg = VGGPerceptual(resize_to_224=True).to(device).eval()

        for ge in range(args.gan_epochs):
            stats = gan_train_epoch(
                ge,
                cover_loader=train_cover, secret_loader=train_secret,
                Hnet=Hnet, Rnet=Rnet,
                G=G, D=D, optG=optG, optD=optD,
                device=device, opt=opt, logPath=log_file, writer=writer,
                vgg=vgg,
            )
            history.append(stats)
            gan_eval_once("val", ge, val_cover, val_secret, Hnet, Rnet, G,
                          device, gan_out, log_file)
            plot_path = plot_gan_training(history, gan_out)
            print_log(f"[GAN] Curves saved to {plot_path}", log_file)

            schedG.step()
            schedD.step()

        gan_eval_once("test", args.gan_epochs, test_cover, test_secret,
                      Hnet, Rnet, G, device, gan_out, log_file)

    writer.close()
    print_log(f"\nExperiment '{args.name}' complete!", log_file)


if __name__ == "__main__":
    main()