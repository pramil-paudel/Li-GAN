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

8. "trpsteg" and "trpsteg_enc" arms run the TRPSteg networks (Wang et
   al., Entropy 2022; see trpsteg.py) through this same driver: same
   data, same losses, same metrics, same output folders. Only the
   network differs from your baseline, so the comparison is about
   architecture alone. Note this uses YOUR losses and beta, not the
   paper's MSE with beta = 1 -- for the paper's own setting use
   trpsteg_replicate.py.

9. TRPSteg revision 2 (checked against the paper's Algorithm 1):
   "trpsteg_v2" / "trpsteg_v2_enc" use the corrected permutation (second
   per-quadrant scramble), a linear output layer instead of sigmoid,
   LayerNorm after the patch embedding, 6 Swin layers per RSTB (paper
   Figure 2; revision 1 used 2), Adam as in the paper, and a
   cosine learning-rate schedule over TRP_EPOCHS (200, as in the paper)
   instead of ReduceLROnPlateau, which drove the hiding net's rate to
   ~0 by epoch 60 in the first run. The GAN phase is skipped for these
   arms; it does not change TRPSteg's numbers. "trpsteg" / "trpsteg_enc"
   keep the revision-1 settings so the first run stays reproducible.

10. LiGAN v3 ("v3", "v3_code16", "v3_step2", "v3_noest"; see
   hiding_reveal_v3.py): the secret enters only as a compact code fused
   at the token grid (no late injection), no PixelShuffle write lattice,
   and the container is 8-bit by construction (integer per-value steps),
   so training sees exactly what is saved. Logged per epoch: [rate], the
   fraction of 8-bit values changed.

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
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, ReduceLROnPlateau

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
# v3 networks: code path, no lattice, 8-bit container by construction.
from hiding_reveal_v3 import HidingNetV3, RevealNetV3
# TRPSteg reimplementation; trpsteg.py must sit next to this file.
from trpsteg import TRPStegHide, TRPStegReveal, encrypt, decrypt


# ──────────────────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────────────────

# ---- Secret type: the one switch for RGB vs lensless ----
# "lensless": secrets are the .npy measurements in <split>_secret_lensless/
# "rgb":      secrets are the images in <split>_secret/
# Both come from the same DATA_DIR, so covers, secrets and pairing are
# identical and only the secret's representation differs. The secret type
# is appended to the experiment name, so the two never share a folder.
SECRET_TYPE        = "lensless"     # "lensless" | "rgb"

BASE_NAME          = "new_hiding_and_revealing_network_global_imagenet"
EXPERIMENT_NAME    = f"{BASE_NAME}_{SECRET_TYPE}"
# DATA_DIR           = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/DIV2K_STEN/"
DATA_DIR         = "/scratch/p522p287/DATA/STEN_DATA_LENSLESS/IMAGENET_STEGO_SUBSET/"
PRETRAINED_DIR     = "/home/p522p287/scratch/CODE/Li-GAN/training/div2k_abalation_beta0.3/"
OUTPUT_ROOT        = "./training"

# ---- Architecture variant ----
# One arm at a time. Turning on several at once makes a bad result
# uninterpretable -- you cannot tell which change caused it.
VARIANT = "baseline"   # used only when RUN_SEQUENCE is empty

# Arms run one after another, in this order, in a single invocation.
# Each writes to its own folder and drops a DONE marker when it finishes,
# so if the job is killed (e.g. SLURM time limit) and resubmitted, the
# finished arms are skipped and the sequence resumes where it stopped.
# This run: LiGAN v3. Uncomment arms to add them back.
RUN_SEQUENCE = [
    "v3_global",          # global attention, direct output, float container
    # "v3",               # same with windowed Swin attention
    # "v3_code16",        # code_ch 16 (3x compression)
    # "v3_discrete",      # +-1 per-value choice with rate penalty (revisions 1-6)
    # "v3_noest",         # reveal without cover estimation
    # "baseline",
    # "full_res_write",
    # "full_res_lowband",
    # "lowband_only",
    # "trpsteg",          # revision 1, already run
    # "trpsteg_v2",
    # "trpsteg_v2_enc",   # same network, secret scrambled before hiding
]

# Arms that are NOT trained in this run but are drawn in the comparison
# plot and table from their existing logs, so TRPSteg is shown against
# them. Missing logs are skipped.
COMPARE_WITH = [
    "baseline",
    "full_res_write",
    "full_res_lowband",
    "lowband_only",
    "trpsteg",
]
SKIP_DONE      = True    # skip arms whose DONE marker exists
STOP_ON_ERROR  = False   # False: log the failure and continue to the next arm

# ---- TRPSteg training (revision 2 defaults) ----
TRP_EPOCHS     = 200        # paper: 200
TRP_GAN_EPOCHS = 0          # GAN phase does not change TRPSteg's numbers
TRP_OPTIMIZER  = "adam"     # paper: Adam, lr 1e-4
TRP_SCHEDULE   = "cosine"   # cosine decay to 0 over TRP_EPOCHS; "plateau" = your schedule

_TRP_DEFAULTS = dict(
    encrypt=False, out_act="linear", patch_norm=True, double_scramble=True,
    # Paper Figure 2: 6 STLs per RSTB; 4 RSTBs hiding, 3 extraction.
    hide_depths=(6, 6, 6, 6), reveal_depths=(6, 6, 6),
    optimizer=TRP_OPTIMIZER, schedule=TRP_SCHEDULE,
    epochs=TRP_EPOCHS, gan_epochs=TRP_GAN_EPOCHS,
)
# Revision 1: the settings of the first TRPSteg run. None = the driver's
# STEGO_EPOCHS / GAN_EPOCHS.
_TRP_REVISION_1 = dict(
    out_act="sigmoid", patch_norm=False, double_scramble=False,
    hide_depths=(2, 2, 2, 2), reveal_depths=(2, 2, 2),
    optimizer="adamw", schedule="plateau", epochs=None, gan_epochs=None,
)

# ---- Container storage ----
# None: float container, no rounding (tests the hiding/reveal design alone).
# 8:    container rounded to 8-bit inside training, as a PNG would store it.
# 16:   16-bit PNG/TIFF.
STORAGE_BITS       = None

# ---- LiGAN v3 (hiding_reveal_v3.py) ----
# Same transformer size as the v2 baseline. code_ch must match in both.
V3_HNET_CFG = dict(
    # Network size. Raise these if the direct output cannot reach the cover:
    # mid_channels (width, divisible by num_heads), num_groups x inner_layers
    # (Swin depth; inner_layers even). TRPSteg: width 96, 4 x 6 layers.
    mid_channels=112, patch_size=4, num_groups=4, inner_layers=2,
    win=8, num_heads=8, mlp_ratio=4.0, drop_path=0.02,
    code_ch=8, enc_width=64,
    upsample="bilinear",  # "shuffle" = revision 1 (striped residual)
    write_init="default", # "zero" deadlocked training (no secret info at start)
    # Write mode.
    #   "direct": container = net (no cover pass-through).
    #   "round":  container = cover + 0.38 * tanh(net).
    output="direct", res_scale=0.38, storage_bits=STORAGE_BITS,
    attn="window",        # "global": every token attends to all 1,024 tokens
    # Used only by output="discrete" (revisions 1-6, kept for the ablation):
    max_step=1, tau=1.0, zero_bias=1.0, rate_target=0.2, rate_weight=0.1,
)
V3_RNET_CFG = dict(
    embed_dim=128, patch_size=4, num_groups=2, inner_layers=4,
    win=8, num_heads=8, mlp_ratio=4.0,
    code_ch=8, dec_width=64, stem_ch=64, estimate_cover=True, res_gain=16.0,
    attn="window",
)
# Cosine schedule; GAN phase off so the test is quick. epochs None = STEGO_EPOCHS.
V3_TRAIN = dict(optimizer="adamw", schedule="cosine", epochs=None, gan_epochs=0)
# First epochs train with the continuous (unrounded) container so the reveal
# net gets a signal; afterwards exact 8-bit. Validation follows the same mode.
V3_SOFT_WARMUP_EPOCHS = 10
# output="discrete" only: the warm-up step is multiplied by a scale that
# falls geometrically from V3_STEP_SCALE_START to 1. Ignored by "round".
V3_STEP_SCALE_START   = 16.0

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
        loss=dict(freq="lowband", freq_weight=None),   # None = 1.0, same as cover term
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

    # ---- LiGAN v3 ----
    "v3": dict(model="v3"),
    "v3_code16": dict(model="v3", v3h=dict(code_ch=16), v3r=dict(code_ch=16)),
    "v3_discrete": dict(model="v3", v3h=dict(output="discrete")),   # revisions 1-6
    "v3_residual": dict(model="v3", v3h=dict(output="round")),      # cover + 0.38 tanh(net)
    # Global attention in both networks (32x32 grid, 1,024 tokens per layer).
    "v3_global": dict(model="v3", v3h=dict(attn="global"), v3r=dict(attn="global")),
    "v3_noest": dict(model="v3", v3r=dict(estimate_cover=False)),

    # ---- Published Swin baseline: TRPSteg (Entropy 2022) ----
    # Their network, your data and losses. hnet/rnet flags do not apply.
    # Revision 2 (use these): corrected permutation, linear output,
    # patch norm, Adam, cosine schedule, TRP_EPOCHS, no GAN phase.
    "trpsteg_v2": dict(model="trpsteg", trp=dict(encrypt=False)),
    # Same, with the paper's recursive permutation applied to the secret
    # before hiding and undone after recovery.
    "trpsteg_v2_enc": dict(model="trpsteg", trp=dict(encrypt=True)),
    # Revision 1, kept so the first run (29.8 / 24.8 dB) is reproducible.
    "trpsteg": dict(model="trpsteg", trp=dict(encrypt=False, **_TRP_REVISION_1)),
    "trpsteg_enc": dict(model="trpsteg", trp=dict(encrypt=True, **_TRP_REVISION_1)),
}

# TRPSteg network settings. dim=96 and heads=6 are from the paper
# (Figure 2, Sec. 3); window and mlp_ratio are assumed (SwinIR values).
# Layers per RSTB are per arm: hide_depths / reveal_depths above.
TRP_NET           = dict(dim=96, heads=6, window=8, mlp_ratio=2.0)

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
        model=arm.get("model", "v2"),
        trp={**_TRP_DEFAULTS, **arm.get("trp", {})},
        hnet={**_HNET_FLAG_DEFAULTS, **arm.get("hnet", {})},
        rnet={**_RNET_FLAG_DEFAULTS, **arm.get("rnet", {})},
        loss={**_LOSS_DEFAULTS, **arm.get("loss", {})},
        v3h={**V3_HNET_CFG, **arm.get("v3h", {})},
        v3r={**V3_RNET_CFG, **arm.get("v3r", {})},
    )


# ──────────────────────────────────────────────────────────
#  TRPSteg adapters
# ──────────────────────────────────────────────────────────
# Your pipeline passes [-1, 1] tensors and reads [-1, 1] back; TRPSteg
# works in [0, 1]. These wrappers convert at the boundary and, for the
# _enc arm, apply the permutation inside the networks, so stego_run.py
# needs no changes and its losses see the decrypted secret.
class TRPHideAdapter(nn.Module):
    def __init__(self, trp):
        super().__init__()
        self.encrypt_secret = bool(trp["encrypt"])
        self.double = bool(trp["double_scramble"])
        self.net = TRPStegHide(depths=tuple(trp["hide_depths"]), out_act=trp["out_act"],
                               patch_norm=trp["patch_norm"], **TRP_NET)

    def forward(self, cover_m11, secret_m11):
        c = (cover_m11 + 1) / 2
        s = (secret_m11 + 1) / 2
        if self.encrypt_secret:
            s = encrypt(s, double_scramble=self.double)
        return self.net(c, s) * 2 - 1


class TRPRevealAdapter(nn.Module):
    def __init__(self, trp):
        super().__init__()
        self.decrypt_secret = bool(trp["encrypt"])
        self.double = bool(trp["double_scramble"])
        self.net = TRPStegReveal(depths=tuple(trp["reveal_depths"]), out_act=trp["out_act"],
                                 patch_norm=trp["patch_norm"], **TRP_NET)

    def forward(self, container_m11):
        s = self.net((container_m11 + 1) / 2)
        if self.decrypt_secret:
            s = decrypt(s, double_scramble=self.double)
        return s * 2 - 1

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
    p.add_argument("--plot_only",  action="store_true",
                   help="No training: rebuild diagnostic plots from existing logs")
    p.add_argument("--variant",    default=None, choices=sorted(VARIANTS.keys()),
                   help="Architecture arm; appended to the experiment name")
    p.add_argument("--data",       default=DATA_DIR,         help="Dataset root")
    p.add_argument("--secret",     default=None, choices=["lensless", "rgb"],
                   help="Override SECRET_TYPE (also changes the experiment name)")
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

    if arm["model"] == "v3":
        if arm["v3h"]["code_ch"] != arm["v3r"]["code_ch"]:
            raise ValueError("v3: code_ch must match in v3h and v3r")
        return HidingNetV3(**arm["v3h"]).to(device), RevealNetV3(**arm["v3r"]).to(device)

    if arm["model"] == "trpsteg":
        return (TRPHideAdapter(arm["trp"]).to(device),
                TRPRevealAdapter(arm["trp"]).to(device))

    # Merge, not **a, **b: an arm may override a base value (e.g.
    # secret_inject_gain), which would otherwise raise a duplicate-keyword
    # TypeError.
    Hnet = SwinHidingNet6Ch_Secret128_V2(**{**HNET_CFG, **arm["hnet"]}).to(device)
    Rnet = RevealNet128_V2(**{**RNET_CFG, **arm["rnet"]}).to(device)
    return Hnet, Rnet


def build_optimizers(Hnet, Rnet, lr, optimizer="adamw", schedule="plateau", epochs=None):
    """
    optimizer: "adamw" (your default) or "adam" (TRPSteg paper).
    schedule:  "plateau" (ReduceLROnPlateau, your default) or "cosine"
               (decays to 0 over `epochs`; stepped once per epoch, no metric).
    """
    def make_opt(params):
        if optimizer == "adam":
            return torch.optim.Adam(params, lr=lr)
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)

    opt_H, opt_R = make_opt(Hnet.parameters()), make_opt(Rnet.parameters())
    if schedule == "cosine":
        sched_H = CosineAnnealingLR(opt_H, T_max=epochs)
        sched_R = CosineAnnealingLR(opt_R, T_max=epochs)
    else:
        sched_H = ReduceLROnPlateau(opt_H, mode="min", factor=0.2, patience=5, verbose=True)
        sched_R = ReduceLROnPlateau(opt_R, mode="min", factor=0.2, patience=5, verbose=True)
    return opt_H, opt_R, sched_H, sched_R


def step_schedulers(sched_H, sched_R, val_metrics):
    for s, key in ((sched_H, "loss_total"), (sched_R, "loss_R")):
        if isinstance(s, ReduceLROnPlateau):
            s.step(val_metrics[key])
        else:
            s.step()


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
        changed = ((container - cover_m11).abs() > 0.5 / 127.5).float().mean().item()
        print_log(f"[rate]  epoch {epoch}  fraction of 8-bit values changed {changed:.4f}",
                  log_file, debug=debug)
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
def run_one(args, variant, device):
    """One arm, start to finish. Was main(); args.variant is now `variant`."""
    args.variant = variant

    # The variant is part of the run identity. Without this, two arms
    # write netH.pth to the same path and the second silently replaces
    # the first.
    run_name = f"{args.name}__{args.variant}"

    # Per-arm training budget. TRPSteg arms may set their own; None or a
    # non-TRPSteg arm uses the driver's values. Local, so later arms in the
    # sequence are not affected.
    arm = resolve_arm(variant)
    is_trp = arm["model"] == "trpsteg"
    is_v3 = arm["model"] == "v3"
    trp = arm["trp"]
    tr = trp if is_trp else (V3_TRAIN if is_v3 else None)
    n_epochs = tr["epochs"] if (tr and tr["epochs"] is not None) else args.epochs
    n_gan = tr["gan_epochs"] if (tr and tr["gan_epochs"] is not None) else args.gan_epochs
    optimizer_name = tr["optimizer"] if tr else "adamw"
    schedule_name = tr["schedule"] if tr else "plateau"

    root, ckpt_dir, log_dir, int_out, gan_out = setup_dirs(run_name)
    log_file = os.path.join(log_dir, "training.log")
    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))

    # Pack args into opt-like namespace (for compatibility with stego_run)
    opt = argparse.Namespace(
        niter=n_epochs, gan_niter=n_gan,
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
     test_cover,  test_secret) = load_folders(args.data, args.bs, n_workers,
                                               secret_mode=args.secret)

    # Networks
    Hnet, Rnet = build_networks(device, args.variant)
    if args.gan_only:
        load_pretrained(Hnet, Rnet, PRETRAINED_DIR, strict=True)

    if torch.cuda.device_count() > 1:
        Hnet = nn.DataParallel(Hnet).to(device)
        Rnet = nn.DataParallel(Rnet).to(device)

    opt_H, opt_R, sched_H, sched_R = build_optimizers(
        Hnet, Rnet, args.lr, optimizer=optimizer_name,
        schedule=schedule_name, epochs=n_epochs)

    opt.freq_loss = arm["loss"]["freq"]
    # train_epoch computes loss_H + beta*loss_R, so the cover-fidelity term
    # has weight 1. HiNet weights L_freq equal to its cover term -> 1.0.
    opt.freq_weight = (arm["loss"]["freq_weight"]
                       if arm["loss"]["freq_weight"] is not None else 1.0)
    n_params_h = sum(p.numel() for p in Hnet.parameters())
    n_params_r = sum(p.numel() for p in Rnet.parameters())

    print_log(f"\n{'='*60}", log_file, debug=args.debug)
    print_log(f"Experiment: {run_name}", log_file, debug=args.debug)
    print_log(f"Variant:    {args.variant}", log_file, debug=args.debug)
    if is_v3:
        print_log("  Model:    LiGAN v3", log_file, debug=args.debug)
        print_log(f"  Hnet:     {arm['v3h']}", log_file, debug=args.debug)
        print_log(f"  Rnet:     {arm['v3r']}", log_file, debug=args.debug)
    elif is_trp:
        print_log(f"  Model:    TRPSteg  net={TRP_NET}", log_file, debug=args.debug)
        print_log(f"  TRP cfg:  {trp}", log_file, debug=args.debug)
    else:
        print_log(f"  Hnet:     {arm['hnet']}", log_file, debug=args.debug)
        print_log(f"  Rnet:     {arm['rnet']}", log_file, debug=args.debug)
    print_log(f"  loss:     freq={opt.freq_loss}  weight={opt.freq_weight}  "
              f"warmup={FREQ_WARMUP_EPOCHS} epochs", log_file, debug=args.debug)
    print_log(f"  params:   Hnet {n_params_h:,}  Rnet {n_params_r:,}", log_file, debug=args.debug)
    print_log(f"Data:       {args.data}", log_file, debug=args.debug)
    print_log(f"Secret:     {args.secret}", log_file, debug=args.debug)
    print_log(f"Device:     {device}", log_file, debug=args.debug)
    print_log(f"Stego epochs: {n_epochs}  |  GAN epochs: {n_gan}  |  "
              f"optimizer: {optimizer_name}  |  schedule: {schedule_name}",
              log_file, debug=args.debug)
    print_log(f"Batch size: {args.bs}  |  LR: {args.lr}  |  Beta: {args.beta}", log_file, debug=args.debug)
    print_log(f"Output:     {root}", log_file, debug=args.debug)
    print_log(f"{'='*60}\n", log_file, debug=args.debug)

    # Both are handled in stego_run.py's forward_h_r. Printed so the log
    # records that the terms were active.
    if (arm["v3r"]["estimate_cover"] if is_v3 else arm["rnet"]["estimate_cover"]):
        print_log("[info] estimate_cover=True: cover-estimation loss added to loss_R",
                  log_file, debug=args.debug)
    if opt.freq_loss:
        print_log(f"[info] freq_loss={opt.freq_loss}: added to loss_H from epoch "
                  f"{FREQ_WARMUP_EPOCHS}", log_file, debug=args.debug)

    # ── Phase 1: Stego Training ──
    history = StegoHistory()

    if not args.gan_only:
        if not args.test_only:
            for epoch in range(n_epochs):
                opt.freq_active = bool(opt.freq_loss) and epoch >= FREQ_WARMUP_EPOCHS
                if is_v3:
                    hn = getattr(Hnet, "module", Hnet)
                    hard = epoch >= V3_SOFT_WARMUP_EPOCHS
                    if hard:
                        scale = 1.0
                    else:
                        frac = epoch / max(1, V3_SOFT_WARMUP_EPOCHS - 1)
                        scale = V3_STEP_SCALE_START ** (1.0 - frac)
                    hn.hard_forward = hard
                    hn.step_scale = scale
                    if hn.output == "direct":
                        msg = ("direct, float" if hn.storage_bits is None else
                               (f"direct, exact {hn.storage_bits}-bit" if hard else "direct, no rounding"))
                    elif hn.output == "round" and hn.storage_bits is None:
                        msg = "float (no rounding)"
                    elif hn.output == "round":
                        msg = (f"rounded, exact {hn.storage_bits}-bit" if hard
                               else "soft (no rounding)")
                    else:
                        msg = "exact 8-bit, +-1 steps" if hard else f"soft, step scale {scale:.2f}"
                    print_log(f"[v3] epoch {epoch}: container {msg}", log_file, debug=args.debug)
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

                step_schedulers(sched_H, sched_R, val_metrics)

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
    if n_gan > 0:
        history = GanHistory()
        G, D, optG, optD = build_gan(device, opt)

        g_sched = lambda e: 0.5 * (1 + math.cos(math.pi * min(1.0, e / max(1, n_gan - 1))))
        d_sched = lambda e: 0.7 + 0.3 * (1 + math.cos(math.pi * min(1.0, e / max(1, n_gan - 1)))) / 2.0
        schedG = LambdaLR(optG, lr_lambda=g_sched)
        schedD = LambdaLR(optD, lr_lambda=d_sched)

        vgg = VGGPerceptual(resize_to_224=True).to(device).eval()

        for ge in range(n_gan):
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

        gan_eval_once("test", n_gan, test_cover, test_secret,
                      Hnet, Rnet, G, device, gan_out, log_file)

    writer.close()
    p = plot_arm_diagnostics(root, variant)
    if p:
        print_log(f"[plot] {p}", log_file)
    with open(os.path.join(root, "DONE"), "w") as f:
        f.write(f"{run_name}\n")
    print_log(f"\nExperiment '{run_name}' complete!", log_file)


# ──────────────────────────────────────────────────────────
#  Diagnostic plots, built from training.log
# ──────────────────────────────────────────────────────────
# Parsed from the log rather than collected in memory, so the same code
# works for runs made by older driver versions and for arms that were
# skipped because they were already DONE.
import re as _re

_RE_VAL   = _re.compile(r"\[VAL\] Epoch (\d+).*?PSNR\(cov\): ([\d.]+) dB\s+"
                        r"PSNR\(sec-lensless\): ([\d.]+) dB")
_RE_PHASE = _re.compile(r"\[phase\] epoch (\d+)\s+mean ([\d.]+) LSB\s+"
                        r"spread [\d.]+\s+relative ([\d.]+)")
_RE_BAND  = _re.compile(r"\[band\]\s+epoch (\d+)\s+residual low/mid/high "
                        r"([\d.]+)/([\d.]+)/([\d.]+)\s+cover ([\d.]+)/([\d.]+)/([\d.]+)")


def parse_run_log(log_path):
    """Per-epoch diagnostics from one arm's training.log, or None."""
    if not os.path.exists(log_path):
        return None
    val, phase, band = {}, {}, {}
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = _RE_VAL.search(line)
            if m:
                val[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            m = _RE_PHASE.search(line)
            if m:
                phase[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            m = _RE_BAND.search(line)
            if m:
                band[int(m.group(1))] = tuple(float(m.group(i)) for i in range(2, 8))
    if not val:
        return None
    ep = sorted(val)
    get = lambda d, i, e: d[e][i] if e in d else float("nan")
    return {
        "epoch":        ep,
        "psnr_cover":   [val[e][0] for e in ep],
        "psnr_secret":  [val[e][1] for e in ep],
        "resid_lsb":    [get(phase, 0, e) for e in ep],
        "phase_rel":    [get(phase, 1, e) for e in ep],
        "resid_high":   [get(band, 2, e) for e in ep],
        "resid_low":    [get(band, 0, e) for e in ep],
        "cover_high":   [get(band, 5, e) for e in ep],
    }


_PANELS = [
    ("psnr_cover",  "Cover PSNR (dB)",                 None),
    ("psnr_secret", "Secret PSNR, lensless (dB)",      None),
    ("resid_lsb",   "Residual std (LSB)",              0.5),   # rounding threshold
    ("phase_rel",   "Lattice spread (relative)",       None),
    ("resid_high",  "Residual energy in high band",    None),
    ("resid_low",   "Residual energy in low band",     None),
]


def _panel_axes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=130)
    return plt, fig, axes.ravel()


def plot_arm_diagnostics(root, variant):
    """Six panels for one arm, saved to <root>/diagnostics.png."""
    d = parse_run_log(os.path.join(root, "trainingLogs", "training.log"))
    if d is None:
        return None
    plt, fig, axes = _panel_axes()
    for ax, (key, title, ref) in zip(axes, _PANELS):
        ax.plot(d["epoch"], d[key], color="#2a78d6", lw=1.6)
        if key == "resid_high" and any(v == v for v in d["cover_high"]):
            ax.plot(d["epoch"], d["cover_high"], color="#8a8882", lw=1.2,
                    ls="--", label="cover")
            ax.legend(frameon=False, fontsize=8)
        if ref is not None:
            ax.axhline(ref, color="#8a8882", lw=0.9, ls=":")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("epoch", fontsize=9)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"{variant}: per-epoch diagnostics (validation)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    out = os.path.join(root, "diagnostics.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


_ARM_COLORS = ["#2a78d6", "#eb6834", "#1f9e6e", "#8e5bd6",
               "#d6a12a", "#d63a6a", "#4aa8c4", "#7a7a7a"]


def plot_comparison(name, variants):
    """
    All arms on one figure, saved to <OUTPUT_ROOT>/<name>__comparison.png,
    plus a final-epoch table printed and saved as CSV next to it.
    """
    runs = []
    for v in variants:
        root = os.path.join(OUTPUT_ROOT, f"{name}__{v}")
        d = parse_run_log(os.path.join(root, "trainingLogs", "training.log"))
        if d is not None:
            runs.append((v, d))
    if not runs:
        print("[plot] no arm logs found, nothing to compare")
        return None

    plt, fig, axes = _panel_axes()
    for ax, (key, title, ref) in zip(axes, _PANELS):
        for (v, d), c in zip(runs, _ARM_COLORS):
            ax.plot(d["epoch"], d[key], color=c, lw=1.5, label=v)
        if ref is not None:
            ax.axhline(ref, color="#8a8882", lw=0.9, ls=":")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("epoch", fontsize=9)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{name}: arm comparison (validation)", x=0.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUTPUT_ROOT, f"{name}__comparison.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    # final-epoch table
    cols = [k for k, _, _ in _PANELS]
    csv_path = os.path.join(OUTPUT_ROOT, f"{name}__comparison.csv")
    with open(csv_path, "w") as f:
        f.write("arm,epochs," + ",".join(cols) + "\n")
        print(f"\n{'arm':>20} {'ep':>4} " + " ".join(f"{c[:11]:>11}" for c in cols))
        for v, d in runs:
            last = [d[c][-1] for c in cols]
            f.write(f"{v},{len(d['epoch'])}," + ",".join(f"{x:.4f}" for x in last) + "\n")
            print(f"{v:>20} {len(d['epoch']):>4} " + " ".join(f"{x:>11.4f}" for x in last))
    print(f"\n[plot] {out}\n[plot] {csv_path}")
    return out


def main():
    args = parse_args()
    if args.secret and args.secret != SECRET_TYPE and args.name == EXPERIMENT_NAME:
        args.name = f"{BASE_NAME}_{args.secret}"
    args.secret = args.secret or SECRET_TYPE
    print(f"Secret type: {args.secret}   Experiment: {args.name}")
    device = get_device()

    if args.variant:                       # explicit single arm from the CLI
        sequence = [args.variant]
    elif RUN_SEQUENCE:
        sequence = list(RUN_SEQUENCE)
    else:
        sequence = [VARIANT]

    compare = list(dict.fromkeys(COMPARE_WITH + sequence))   # ordered, no repeats

    if args.plot_only:
        for v in sequence:
            root = os.path.join(OUTPUT_ROOT, f"{args.name}__{v}")
            p = plot_arm_diagnostics(root, v)
            print(f"[plot] {v}: {p or 'no log yet'}")
        plot_comparison(args.name, compare)
        return

    unknown = [v for v in sequence if v not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown arms in RUN_SEQUENCE: {unknown}. "
                         f"Options: {sorted(VARIANTS)}")

    print(f"\nRun sequence ({len(sequence)} arms): {' -> '.join(sequence)}\n")
    status = []
    for i, variant in enumerate(sequence, 1):
        root = os.path.join(OUTPUT_ROOT, f"{args.name}__{variant}")
        if SKIP_DONE and os.path.exists(os.path.join(root, "DONE")):
            print(f"[{i}/{len(sequence)}] {variant}: DONE marker found, skipping")
            status.append((variant, "skipped (done)"))
            continue

        print(f"\n{'#'*60}\n[{i}/{len(sequence)}] {variant}\n{'#'*60}")
        try:
            run_one(args, variant, device)
            status.append((variant, "ok"))
        except Exception as e:
            import traceback
            traceback.print_exc()
            status.append((variant, f"FAILED: {type(e).__name__}: {e}"))
            if STOP_ON_ERROR:
                break
        finally:
            # Free GPU memory before the next arm builds its networks.
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    plot_comparison(args.name, compare)

    print(f"\n{'='*60}\nSequence summary")
    for v, st in status:
        print(f"  {v:>20}  {st}")
    print('='*60)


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
#      opt.freq_weight  float (defaults to 1.0, the cover term's weight)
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