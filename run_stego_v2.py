"""
Swin-Stego + GAN training driver, with the v2 architecture variants.

CHANGES FROM THE ORIGINAL DRIVER
--------------------------------
1. VARIANT selects an architecture arm. "baseline" reproduces the
   current networks exactly, so the first run confirms nothing moved
   before any flag is turned on.

2. The experiment name is suffixed with the variant, so arms cannot
   overwrite each other's checkpoints. This is the same failure that
   made the SRNet runs ambiguous: a shared output directory and no way
   to tell afterwards which model produced which number.

3. out_dir for eval_loop is now int_out, this run's own output folder.
   The original passed PRETRAINED_DIR, which writes validation images
   into a DIFFERENT experiment's directory -- here, the beta0.7 run was
   writing into beta0.3. int_out was created and returned but never
   used.

4. load_pretrained uses strict=True. With v2 flags changing which
   modules exist, strict=False would silently drop mismatched keys and
   leave those layers randomly initialized -- a partially-trained
   network that reports no error.

5. Optional per-epoch phase_statistics logging, the direct test of
   finding 3 (the PixelShuffle lattice signature), plus band_split of
   the residual against the cover.

6. Variants can carry a "loss" entry selecting a frequency loss
   (HiNet's lowband_match_loss or spectrum_match_loss). It is passed to
   train_epoch through opt -- see FREQ_LOSS at the bottom of this file.

7. Arm settings are MERGED over HNET_CFG rather than passed alongside
   it, so an arm can override a base value (cross_attn_only sets
   secret_inject_gain=0.0) without a duplicate-keyword TypeError.

WHAT STILL NEEDS EDITING ELSEWHERE
----------------------------------
estimate_cover=True changes RevealNet's contract: the cover estimator
must be supervised or it collapses to the identity and the branch does
nothing. That supervision lives in train_epoch, inside stego_run.py,
which this driver only calls. The frequency losses live there too.
See ESTIMATE_COVER and FREQ_LOSS at the bottom of this file.

Every architecture flag works without touching stego_run.py.
"""

import argparse
import math
import multiprocessing as mp
import os
import socket

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau

from new_gan_run_128 import (
    build_gan, gan_train_epoch, gan_eval_once,
    GanHistory, plot_gan_training, VGGPerceptual,
)
from stego_run_two import (
    load_folders, make_dirs, print_log, train_epoch, eval_loop,
    StegoHistory, plot_stego_training,
)

# v2 networks. The originals stay importable so "baseline" can be run
# through the untouched classes as a cross-check if you ever doubt the
# v2 defaults really are a no-op.
from hiding_reveal_v2 import (
    SwinHidingNet6Ch_Secret128_V2,
    RevealNet128_V2,
    phase_statistics,
    band_split,
)


# ──────────────────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────────────────

EXPERIMENT_NAME    = "div2k_new_update"
# DATA_DIR         = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
DATA_DIR           = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"
PRETRAINED_DIR     = "/home/p522p287/scratch/CODE/Li-GAN/training/div2k_abalation_beta0.3/"
OUTPUT_ROOT        = "./training"

# ---- Architecture variant ----
# One arm at a time. Turning on several at once makes a bad result
# uninterpretable -- you cannot tell which change caused it.
VARIANT = "baseline"

VARIANTS = {
    # Reproduces the current networks exactly.
    "baseline": dict(
        hnet=dict(spatial_film=False, learned_upsample=False, full_res_write=False),
        rnet=dict(learnable_hpf=False, keep_unshuffle=True, estimate_cover=False),
    ),
    # Finding 1: FiLM keeps spatial structure instead of collapsing to
    # per-channel scalars.
    "spatial_film": dict(
        hnet=dict(spatial_film=True, learned_upsample=False, full_res_write=False),
        rnet=dict(learnable_hpf=False, keep_unshuffle=True, estimate_cover=False),
    ),
    # Finding 2: the transformer's output is no longer band-limited by
    # bilinear 4x upsampling.
    "learned_upsample": dict(
        hnet=dict(spatial_film=False, learned_upsample=True, full_res_write=False),
        rnet=dict(learnable_hpf=False, keep_unshuffle=True, estimate_cover=False),
    ),
    # Finding 3: no PixelShuffle lattice in the write path. The reader
    # loses its addressing scheme, so it gets the matched principle
    # (cover estimation) and drops the now-pointless unshuffle.
    # REQUIRES the train_epoch edit -- see ESTIMATE_COVER below.
    "full_res_write": dict(
        hnet=dict(spatial_film=False, learned_upsample=False, full_res_write=True),
        rnet=dict(learnable_hpf=True, keep_unshuffle=False, estimate_cover=True),
    ),
    # The reader change alone, on the UNCHANGED writer. Worth running
    # before full_res_write: it isolates whether the reader or the
    # writer was the weaker half.
    # REQUIRES the train_epoch edit.
    "cover_est_only": dict(
        hnet=dict(spatial_film=False, learned_upsample=False, full_res_write=False),
        rnet=dict(learnable_hpf=True, keep_unshuffle=True, estimate_cover=True),
    ),

    # ---- Tier 1: frequency loss on top of full_res_write ----
    # HiNet's L_freq: LL wavelet subband of stego must match the cover.
    # Their ablation: SRNet detection 75.42% -> 55.86%.
    # REQUIRES the train_epoch edits (ESTIMATE_COVER and FREQ_LOSS).
    "full_res_lowband": dict(
        hnet=dict(full_res_write=True),
        rnet=dict(learnable_hpf=True, keep_unshuffle=False, estimate_cover=True),
        loss=dict(freq="lowband", freq_weight=None),   # None = use beta
    ),
    # Full-spectrum match instead. No published ablation; own arm.
    "full_res_spectrum": dict(
        hnet=dict(full_res_write=True),
        rnet=dict(learnable_hpf=True, keep_unshuffle=False, estimate_cover=True),
        loss=dict(freq="spectrum", freq_weight=None),
    ),
    # The loss alone on the unchanged writer -- separates "removing the
    # lattice" from "adding the loss" in the ablation table.
    "lowband_only": dict(
        hnet=dict(),
        rnet=dict(),
        loss=dict(freq="lowband", freq_weight=None),
    ),

    # ---- Tier 2: cross-attention (finding 4) ----
    # Payload reaches the transformer. Replaces FiLM.
    "cross_attn": dict(
        hnet=dict(cross_attn=True),
        rnet=dict(),
    ),
    # kv = [cover; payload]: global self-attention + cross-attention.
    "cross_attn_self": dict(
        hnet=dict(cross_attn=True, xattn_kv_includes_cover=True),
        rnet=dict(),
    ),
    # Strict: late injection closed, attention is the only payload path.
    # Run only if "cross_attn" comes back null.
    "cross_attn_only": dict(
        hnet=dict(cross_attn=True, secret_inject_gain=0.0),
        rnet=dict(),
    ),
}

# Defaults for any flag an arm does not mention, so every arm is fully
# specified in the log.
_HNET_FLAG_DEFAULTS = dict(spatial_film=False, learned_upsample=False,
                           full_res_write=False, cross_attn=False,
                           xattn_kv_includes_cover=False)
_RNET_FLAG_DEFAULTS = dict(learnable_hpf=False, keep_unshuffle=True,
                           estimate_cover=False)
_LOSS_DEFAULTS      = dict(freq=None, freq_weight=None)


def resolve_arm(variant: str) -> dict:
    """Fill every unmentioned flag with its default."""
    arm = VARIANTS[variant]
    return dict(
        hnet={**_HNET_FLAG_DEFAULTS, **arm.get("hnet", {})},
        rnet={**_RNET_FLAG_DEFAULTS, **arm.get("rnet", {})},
        loss={**_LOSS_DEFAULTS, **arm.get("loss", {})},
    )

# ---- Training ----
STEGO_EPOCHS       = 100
GAN_EPOCHS         = 100
BATCH_SIZE         = 4
LR                 = 1e-4
# Solution
# BETA             = 0.50
# Abalation Testing
BETA               = 0.70
GAN_ONLY           = False

# HiNet pre-trains with the frequency loss OFF, then enables it. Epochs
# before this one train without it.
FREQ_WARMUP_EPOCHS = 20

# ---- GAN ----
GAN_LR             = 1e-4
GAN_LAMBDA_L1      = 8.0
GAN_PERM_SEED      = 123

# ---- Diagnostics ----
# Per-epoch residual phase statistics. Under the PixelShuffle write the
# four sublattices should differ; under full_res_write they should
# converge. If relative_spread collapses and SRNet AUC falls with it,
# the lattice was the signature.
LOG_PHASE_STATS    = True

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
    p.add_argument("--variant",    default=VARIANT, choices=sorted(VARIANTS.keys()),
                   help="Architecture arm; appended to the experiment name")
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


def build_networks(device, variant: str):
    """
    Build Hiding and Reveal networks for the named variant.

    "baseline" passes every v2 flag as False, so the constructed
    networks are structurally identical to the originals and a
    checkpoint from either loads into the other.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Options: {sorted(VARIANTS)}")
    arm = resolve_arm(variant)

    # Merge, not **a, **b: an arm may override a base value (e.g.
    # secret_inject_gain), which would otherwise raise a duplicate-keyword
    # TypeError.
    Hnet = SwinHidingNet6Ch_Secret128_V2(**{**HNET_CFG, **arm["hnet"]}).to(device)
    Rnet = RevealNet128_V2(**{**RNET_CFG, **arm["rnet"]}).to(device)
    return Hnet, Rnet


def build_optimizers(Hnet, Rnet, lr):
    """Build AdamW optimizers and ReduceLROnPlateau schedulers."""
    opt_H = torch.optim.AdamW(Hnet.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_R = torch.optim.AdamW(Rnet.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_H = ReduceLROnPlateau(opt_H, mode="min", factor=0.2, patience=5, verbose=True)
    sched_R = ReduceLROnPlateau(opt_R, mode="min", factor=0.2, patience=5, verbose=True)
    return opt_H, opt_R, sched_H, sched_R


def load_pretrained(Hnet, Rnet, ckpt_dir, strict: bool = True):
    """
    Load pretrained Hnet and Rnet from a checkpoint directory.

    strict=True on purpose. The original used strict=False for Hnet,
    which silently ignores missing or unexpected keys -- so loading a
    baseline checkpoint into a variant whose modules differ would leave
    those layers randomly initialized and report nothing. A loud failure
    here is the point: it tells you the checkpoint does not match the
    architecture you asked for.
    """
    h_path = os.path.join(ckpt_dir, "checkPoints", "netH.pth")
    r_path = os.path.join(ckpt_dir, "checkPoints", "netR.pth")

    Hnet.load_state_dict(torch.load(h_path, map_location="cpu"), strict=strict)
    Rnet.load_state_dict(torch.load(r_path, map_location="cpu"), strict=strict)
    print(f"Loaded pretrained (strict={strict}) from: {ckpt_dir}")


@torch.no_grad()
def log_phase_stats(Hnet, loaders, device, log_file, epoch, debug=False):
    """
    One batch through HNet, then the residual's per-phase statistics.

    Cheap enough to run every epoch, and it is the only number that
    directly tests whether the lattice signature is present.
    """
    cover_loader, secret_loader = loaders
    was_training = Hnet.training
    Hnet.eval()
    try:
        cb = next(iter(cover_loader))
        sb = next(iter(secret_loader))
        cover = (cb[0] if isinstance(cb, (list, tuple)) else cb).to(device)
        secret = (sb[0] if isinstance(sb, (list, tuple)) else sb).to(device)
        if secret.shape[-2:] != cover.shape[-2:]:
            secret = torch.nn.functional.interpolate(
                secret, size=cover.shape[-2:], mode="bicubic", align_corners=False)

        cover_m11 = cover.clamp(0, 1).mul(2).sub(1)
        secret_m11 = secret.clamp(0, 1).mul(2).sub(1)
        container = Hnet(cover_m11, secret_m11)

        st = phase_statistics(container, cover_m11)
        print_log(
            f"[phase] epoch {epoch}  mean {st['mean_std_lsb']:.4f} LSB  "
            f"spread {st['spread']:.4f}  relative {st['relative_spread']:.4f}  "
            f"phases {['%.3f' % v for v in st['phase_std_lsb']]}",
            log_file, debug=debug,
        )
        br = band_split(container - cover_m11)
        bc = band_split(cover_m11)
        print_log(
            f"[band]  epoch {epoch}  residual low/mid/high "
            f"{br['low']:.3f}/{br['mid']:.3f}/{br['high']:.3f}   "
            f"cover {bc['low']:.3f}/{bc['mid']:.3f}/{bc['high']:.3f}",
            log_file, debug=debug,
        )
    except Exception as e:
        print_log(f"[phase] skipped: {e}", log_file, debug=debug)
    finally:
        if was_training:
            Hnet.train()


# ──────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────
def main():
    args = parse_args()
    device = get_device()

    # The variant is part of the run identity. Without this, two arms
    # write netH.pth to the same path and the second silently replaces
    # the first.
    run_name = f"{args.name}__{args.variant}"

    root, ckpt_dir, log_dir, int_out, gan_out = setup_dirs(run_name)
    log_file = os.path.join(log_dir, "training.log")
    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))

    # Pack args into opt-like namespace (for compatibility with stego_run)
    opt = argparse.Namespace(
        niter=args.epochs, gan_niter=args.gan_epochs,
        batchSize=args.bs, lr=args.lr, beta=args.beta,
        ngpu=1, debug=args.debug, dataset=run_name,
        outPics=int_out, gan_outdir=gan_out,
        outckpts=ckpt_dir, outlogs=log_dir,
        remark=run_name, hostname=socket.gethostname(),
        test="" if not args.test_only else "test",
        workers=args.workers,
        gan_lr=GAN_LR, gan_lambda_l1=GAN_LAMBDA_L1, gan_perm_seed=GAN_PERM_SEED,
        # read by train_epoch -- see FREQ_LOSS at the bottom of this file
        freq_loss=None, freq_weight=None, freq_active=False,
    )

    # Data
    n_workers = min(args.workers, mp.cpu_count())
    (train_cover, train_secret,
     val_cover,   val_secret,
     test_cover,  test_secret) = load_folders(args.data, args.bs, n_workers)

    # Networks
    Hnet, Rnet = build_networks(device, args.variant)
    if args.gan_only:
        load_pretrained(Hnet, Rnet, PRETRAINED_DIR, strict=True)

    if torch.cuda.device_count() > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    opt_H, opt_R, sched_H, sched_R = build_optimizers(Hnet, Rnet, args.lr)

    arm = resolve_arm(args.variant)
    opt.freq_loss = arm["loss"]["freq"]
    opt.freq_weight = (arm["loss"]["freq_weight"]
                       if arm["loss"]["freq_weight"] is not None else args.beta)
    n_params_h = sum(p.numel() for p in Hnet.parameters())
    n_params_r = sum(p.numel() for p in Rnet.parameters())

    print_log(f"\n{'='*60}", log_file, debug=args.debug)
    print_log(f"Experiment: {run_name}", log_file, debug=args.debug)
    print_log(f"Variant:    {args.variant}", log_file, debug=args.debug)
    print_log(f"  Hnet:     {arm['hnet']}", log_file, debug=args.debug)
    print_log(f"  Rnet:     {arm['rnet']}", log_file, debug=args.debug)
    print_log(f"  loss:     freq={opt.freq_loss}  weight={opt.freq_weight}  "
              f"warmup={FREQ_WARMUP_EPOCHS} epochs", log_file, debug=args.debug)
    print_log(f"  params:   Hnet {n_params_h:,}  Rnet {n_params_r:,}", log_file, debug=args.debug)
    print_log(f"Data:       {args.data}", log_file, debug=args.debug)
    print_log(f"Device:     {device}", log_file, debug=args.debug)
    print_log(f"Stego epochs: {args.epochs}  |  GAN epochs: {args.gan_epochs}", log_file, debug=args.debug)
    print_log(f"Batch size: {args.bs}  |  LR: {args.lr}  |  Beta: {args.beta}", log_file, debug=args.debug)
    print_log(f"Output:     {root}", log_file, debug=args.debug)
    print_log(f"{'='*60}\n", log_file, debug=args.debug)

    if arm["rnet"]["estimate_cover"]:
        print_log(
            "[WARN] estimate_cover=True. The cover estimator must be supervised in\n"
            "       train_epoch or it collapses to the identity and the branch is\n"
            "       inert -- the run will look like the baseline. See the\n"
            "       ESTIMATE_COVER note at the bottom of this file.",
            log_file, debug=args.debug,
        )
    if opt.freq_loss:
        print_log(
            f"[WARN] freq_loss={opt.freq_loss}. train_epoch must read opt.freq_loss\n"
            "       or the loss is never applied and the run equals its parent arm.\n"
            "       See the FREQ_LOSS note at the bottom of this file.",
            log_file, debug=args.debug,
        )

    # ── Phase 1: Stego Training ──
    history = StegoHistory()

    if not args.gan_only:
        if not args.test_only:
            for epoch in range(args.epochs):
                opt.freq_active = bool(opt.freq_loss) and epoch >= FREQ_WARMUP_EPOCHS
                if opt.freq_loss and epoch == FREQ_WARMUP_EPOCHS:
                    print_log(f"[freq] enabling {opt.freq_loss} loss at epoch {epoch}",
                              log_file, debug=args.debug)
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
                    out_dir=int_out, epoch=epoch,     # was PRETRAINED_DIR
                )
                history.append_val(**val_metrics)

                if LOG_PHASE_STATS:
                    log_phase_stats(Hnet, (val_cover, val_secret), device,
                                    log_file, epoch, debug=args.debug)

                sched_H.step(val_metrics["loss_total"])
                sched_R.step(val_metrics["loss_R"])

                torch.save(Hnet.state_dict(), os.path.join(ckpt_dir, "netH.pth"))
                torch.save(Rnet.state_dict(), os.path.join(ckpt_dir, "netR.pth"))

                plot_path = plot_stego_training(history, root)
                if (epoch + 1) % 10 == 0:
                    print_log(f"Curves saved to {plot_path}", log_file)

        eval_loop(
            "test",
            loaders=(test_cover, test_secret),
            Hnet=Hnet, Rnet=Rnet, opt=opt, device=device,
            logPath=log_file, writer=writer,
            out_dir=int_out, epoch=0,                 # was PRETRAINED_DIR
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
    print_log(f"\nExperiment '{run_name}' complete!", log_file)


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────────────────────────────────
#  ESTIMATE_COVER -- the one edit this driver cannot make for you
# ─────────────────────────────────────────────────────────────────────
#
#  RevealNet's forward signature is backward compatible: Rnet(container)
#  still returns the payload alone, so nothing breaks. But with
#  estimate_cover=True and no supervision, the estimator learns the
#  identity, residual_est goes to zero, and the branch contributes
#  nothing. The run completes and reports baseline-like numbers, which
#  reads as "the idea did not help" when in fact it was never trained.
#
#  In stego_run.py's train_epoch, where the reveal step currently is:
#
#      rev_secret = Rnet(container)
#      loss_R = <reveal loss>(rev_secret, secret)
#
#  use instead:
#
#      from stego.hiding_reveal_v2 import cover_estimation_loss
#
#      rev_secret, cover_hat = Rnet(container, return_cover_estimate=True)
#      loss_R = <reveal loss>(rev_secret, secret)
#      loss_R = loss_R + cover_estimation_loss(cover_hat, cover_m11, 0.1)
#
#  cover_m11 is the cover in the same [-1, 1] range the container uses;
#  pass whatever variable train_epoch already holds for it.
#
#  cover_estimation_loss returns zero when cover_hat is None, so the
#  same line is safe for every other variant -- add it once and leave
#  it in.
#
#  Weight: 0.05-0.2. The estimator only needs to be good enough to
#  expose the residual. Push it higher and RevealNet becomes a denoiser
#  that happens to decode.
#
#  Apply the same change in eval_loop only if you want the cover
#  estimate logged; metrics do not need it.
# ─────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────
#  FREQ_LOSS -- the second edit in train_epoch
# ─────────────────────────────────────────────────────────────────────
#
#  The driver sets three fields on opt:
#      opt.freq_loss    None | "lowband" | "spectrum"
#      opt.freq_weight  float (defaults to beta)
#      opt.freq_active  False during the first FREQ_WARMUP_EPOCHS
#
#  In stego_run.py's train_epoch, where the hiding loss is built:
#
#      from stego.hiding_reveal_v2 import (lowband_match_loss,
#                                          spectrum_match_loss)
#
#      loss_H = <hiding loss>(container, cover_m11)       # existing line
#      if getattr(opt, "freq_active", False):
#          fn = (lowband_match_loss if opt.freq_loss == "lowband"
#                else spectrum_match_loss)
#          loss_H = loss_H + fn(container, cover_m11, opt.freq_weight)
#
#  getattr keeps it safe for every arm and for older drivers. Like the
#  cover-estimation line, add it once and leave it in.
# ─────────────────────────────────────────────────────────────────────