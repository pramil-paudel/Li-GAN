"""
hiding_reveal_v2.py
===================

Modified HNet and RevealNet addressing three structural findings in the
current architecture. Every change is behind a flag defaulting to the
ORIGINAL behaviour, so each can be ablated independently -- turning on
several at once makes a bad result uninterpretable.

Only the two top-level networks, FiLM and LearnedUpsample are defined
here. Every unchanged building block is imported from your combined
module -- the one holding SwinHidingNet6Ch_Secret128 and the color-fixed
RevealNet128 together, which already defines all five names this file
needs.

Nothing else in this file depends on where those blocks live, so a
rename only ever touches that one line.

-----------------------------------------------------------------------
FINDING 1 -- FiLM is spatially global
-----------------------------------------------------------------------
    self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(channels, channels, 1))

AdaptiveAvgPool2d(1) collapses the field to 1x1, so gamma and beta are
per-channel SCALARS. Everything shallow_secret computes spatially is
averaged away before it reaches the cover features. The payload enters
spatially only through secret64_to_mid at 64x64, which makes the "dual
injection" one spatial injection plus a global gain.

  FIX: spatial_film=True keeps gamma/beta as full-resolution fields.
  EXPECT: the payload can now spread across the whole feature map
  rather than entering at one lattice. Cover PSNR may drop -- the
  network has more places to write.

-----------------------------------------------------------------------
FINDING 2 -- the transformer's output is bilinearly upsampled 4x
-----------------------------------------------------------------------
patch_size=4 puts tokens at 32x32; deep_feat returns at 32x32 and is
F.interpolate'd to 128. Bilinear 4x upsampling cannot synthesize
anything above roughly 1/4 Nyquist, so the Swin stack contributes a
smooth low-frequency field and every high-frequency component comes
from the shallow path and write64.

  FIX: learned_upsample=True replaces the interpolate with a
  PixelShuffle-based learned upsample, letting the transformer
  contribute across the spectrum.
  EXPECT: the deep path starts mattering. This is also the honest
  answer to "why a transformer" -- right now it is answering for the
  low frequencies only.

-----------------------------------------------------------------------
FINDING 3 -- the PixelShuffle write leaves a periodic signature
-----------------------------------------------------------------------
residual_u is (B,12,64,64) and PixelShuffle(2) scatters it to
(B,3,128,128). The four positions of every 2x2 block come from four
DIFFERENT channels of write64, each with its own learned statistics, so
the residual carries a content-independent 2x2 periodicity. A detector
comparing the four sublattices sees that structure directly, and it is
present whatever the payload contains.

This is a plausible contributor to SRNet reaching AUC 0.970: the
detector may be finding the lattice rather than the payload.

  FIX: full_res_write=True writes the residual directly at 128x128 with
  a convolution and injects the raw secret at 128, removing the lattice
  entirely. The residual's spectrum is then set by the convolution, not
  by channel interleaving.
  EXPECT: this is the change most likely to move AUC. It is also the
  most invasive -- RNet's reading path was built around the lattice.

-----------------------------------------------------------------------
REVEALNET -- the matching read path
-----------------------------------------------------------------------
The PixelShuffle/PixelUnshuffle pair is an ADDRESSING SCHEME, not just
a resampling choice. HNet packs the payload as 12 channels at 64x64 and
shuffles up; RNet unshuffles back down. Phase position inside the 2x2
block IS the channel index of the payload, and the comment in the
original file says as much: the unshuffle is "aligned with the 64x64
write lattice". The two networks share a coordinate system.

So removing the lattice from HNet does not leave RNet merely
suboptimal -- it removes the addressing that made the decode easy.
PixelUnshuffle is lossless, so RNet can still learn the mapping either
way, but the inductive bias is gone.

  learnable_hpf=True lets the network scale the high-pass branch itself
  instead of fixing it at scale_hpf, so it can rebalance toward wherever
  the energy actually lands.
  keep_unshuffle=False drops the 64x64 reduction when HNet writes at
  full resolution. This removes the mismatched reader; it does not
  supply a matched one.

  estimate_cover=True IS the matched principle. The container is
  S = C + r, so isolating r is the entire decoding problem. Rather than
  hoping a fixed Sobel/Laplacian bank suppresses the cover, the network
  estimates C explicitly and subtracts. The cover is known at training
  time, so the estimator can be supervised directly
  (cover_estimation_loss) and cannot collapse to the identity.

  This replaces a lattice-based inductive bias with a signal-model one,
  which is why it transfers to a full-resolution write where the
  lattice bias does not.

-----------------------------------------------------------------------
SUGGESTED ORDER
-----------------------------------------------------------------------
Baseline first (all flags False) to confirm you reproduce the current
numbers. Then ONE arm at a time, measuring after each:

  - residual RMSE in LSB units and the per-phase sublattice statistics
  - the residual's band split (low/mid/high) from analyze_spectrum.py
  - cover PSNR, payload recovery, end-to-end reconstruction
  - SRNet AUC through the fixed pipeline

The phase statistics are the direct test of finding 3: if the four
sublattice variances converge under full_res_write and AUC falls, the
lattice was the signature.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────
#  BASE_MODULE -- the single thing to edit if your layout changes.
#
#  Point this at the module holding SwinHidingNet6Ch_Secret128 and the
#  color-fixed RevealNet128. That file already defines all five names
#  below, so one import covers both networks.
#
#  If you later split the two networks apart again, replace this single
#  import with two and nothing else in the file changes.
# ─────────────────────────────────────────────────────────────────────
from stego.SwinRevealNew128 import (   # <-- BASE_MODULE
    PatchEmbedding,
    PatchUnembedding,
    RSTB,
    PatchEmbedFullRes,
    PatchUnembedFullRes,
)


# =====================================================
#   FiLM -- spatial or global
# =====================================================
class FiLM(nn.Module):
    """
    spatial=False reproduces the original: AdaptiveAvgPool2d(1) makes
    gamma and beta per-channel scalars, so no spatial information from
    `cond` survives.

    spatial=True keeps them as full-resolution fields, so the payload
    modulates the cover features position by position. The 1x1 convs
    become 3x3 to give the modulation local context.
    """

    def __init__(self, channels: int, spatial: bool = False):
        super().__init__()
        self.spatial = bool(spatial)

        if self.spatial:
            self.to_gamma = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
            self.to_beta = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(channels, channels, 3, padding=1),
            )
        else:
            self.to_gamma = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))
            self.to_beta = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1))

    def forward(self, x, cond):
        gamma = torch.tanh(self.to_gamma(cond))
        beta = self.to_beta(cond)
        return x * (1 + gamma) + beta


# =====================================================
#   Learned upsample for the deep path
# =====================================================
class LearnedUpsample(nn.Module):
    """
    PixelShuffle-based upsample by `factor`, replacing bilinear
    interpolation so the transformer's output is not band-limited to
    1/factor of Nyquist.

    Note the irony: PixelShuffle is also what creates the lattice
    signature in the WRITE path. Here it is safe, because this feeds a
    fusion convolution rather than being added to the cover directly --
    the following 3x3 conv mixes the phases before anything is written.
    """

    def __init__(self, channels: int, factor: int = 4):
        super().__init__()
        self.factor = int(factor)
        self.proj = nn.Conv2d(channels, channels * (factor ** 2), 3, padding=1)
        self.shuffle = nn.PixelShuffle(factor)
        self.smooth = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.smooth(self.shuffle(self.proj(x)))


# =====================================================
#   HidingNet v2
# =====================================================
class SwinHidingNet6Ch_Secret128_V2(nn.Module):
    """
    All three flags False reproduces the original network exactly.

    spatial_film     (finding 1): FiLM keeps spatial structure.
    learned_upsample (finding 2): deep path upsampled by a learned
                                  module instead of bilinear.
    full_res_write   (finding 3): residual written at 128x128 by a
                                  convolution; no PixelShuffle lattice.
    """

    def __init__(
        self,
        mid_channels=96,
        patch_size=4,
        num_groups=5,
        inner_layers=2,
        win=8,
        num_heads=6,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.05,
        use_film=True,
        pad=0,
        res_scale=0.25,
        no_clamp_train=True,
        secret_inject_gain=0.5,
        # ---- v2 flags ----
        spatial_film=False,
        learned_upsample=False,
        full_res_write=False,
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.use_film = bool(use_film)
        self.res_scale = float(res_scale)
        self.no_clamp_train = bool(no_clamp_train)
        self.secret_inject_gain = float(secret_inject_gain)

        self.spatial_film = bool(spatial_film)
        self.learned_upsample = bool(learned_upsample)
        self.full_res_write = bool(full_res_write)

        self.shallow_cover = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(3, mid_channels, 3, padding=1),
            nn.GELU()
        )

        self.shallow_secret = nn.Sequential(
            nn.ReflectionPad2d(self.pad) if self.pad > 0 else nn.Identity(),
            nn.Conv2d(12, mid_channels // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(mid_channels // 2, mid_channels, 3, padding=1), nn.GELU(),
        )

        self.film = FiLM(mid_channels, spatial=self.spatial_film) if self.use_film else None
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_channels, mid_channels, 1), nn.Sigmoid()
        ) if not self.use_film else None

        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=self.patch_size)

        self.transformer = nn.ModuleList([
            RSTB(embed_dim=mid_channels, num_layers=inner_layers, win=win,
                 num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop,
                 attn_drop=attn_drop, drop_path=drop_path)
            for _ in range(num_groups)
        ])

        self.norm = nn.LayerNorm(mid_channels)
        self.patch_unembed = PatchUnembedding()

        self.deep_up = LearnedUpsample(mid_channels, factor=self.patch_size) \
            if self.learned_upsample else None

        self.fusion = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)

        if self.full_res_write:
            # Inject the raw secret at full resolution; write there too.
            # No 64x64 lattice anywhere in the write path.
            self.secret128_to_mid = nn.Conv2d(3, mid_channels, 3, padding=1)
            self.fuse128 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)
            self.write128 = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(mid_channels, mid_channels // 2, 3, padding=1), nn.GELU(),
                nn.Conv2d(mid_channels // 2, 3, 3, padding=1),
            )
        else:
            self.secret64_to_mid = nn.Conv2d(12, mid_channels, 3, padding=1)
            self.fuse64 = nn.Conv2d(mid_channels * 2, mid_channels, 3, padding=1)
            self.write64 = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, 3, padding=1), nn.GELU(),
                nn.Conv2d(mid_channels, 12, 3, padding=1)
            )
            self.ps = nn.PixelShuffle(2)

    def forward(self, cover_128, secret_128):
        secret_u = F.pixel_unshuffle(secret_128, 2)
        secret_u_128 = F.interpolate(secret_u, size=cover_128.shape[2:],
                                      mode="bilinear", align_corners=False)

        fC = self.shallow_cover(cover_128)
        fS = self.shallow_secret(secret_u_128)

        if self.use_film:
            fused_shallow = self.film(fC, fS)
        else:
            fused_shallow = fC + self.gate(fS) * fS

        tokens, Ht, Wt = self.patch_embed(fused_shallow)
        for grp in self.transformer:
            tokens, Ht, Wt = grp(tokens, Ht, Wt)
        tokens = self.norm(tokens)
        deep_feat = self.patch_unembed(tokens, Ht, Wt)

        # ---- finding 2: how the deep path returns to full resolution ----
        if deep_feat.shape[2:] != fused_shallow.shape[2:]:
            if self.learned_upsample:
                deep_feat = self.deep_up(deep_feat)
                if deep_feat.shape[2:] != fused_shallow.shape[2:]:
                    deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:],
                                               mode="bilinear", align_corners=False)
            else:
                deep_feat = F.interpolate(deep_feat, size=fused_shallow.shape[2:],
                                           mode="bilinear", align_corners=False)

        fused = self.fusion(torch.cat([fused_shallow, deep_feat], dim=1))

        # ---- finding 3: where the residual is written ----
        if self.full_res_write:
            s128 = F.gelu(self.secret128_to_mid(secret_128))
            fused = self.fuse128(torch.cat([fused, self.secret_inject_gain * s128], dim=1))
            residual_128 = torch.tanh(self.write128(fused)) * self.res_scale
        else:
            fused_64 = F.avg_pool2d(fused, 2)
            s64 = F.gelu(self.secret64_to_mid(secret_u))
            fused_64 = self.fuse64(torch.cat([fused_64, self.secret_inject_gain * s64], dim=1))
            residual_u = torch.tanh(self.write64(fused_64))
            residual_128 = self.ps(residual_u) * self.res_scale

        out = cover_128 + residual_128

        if (not self.training) or (not self.no_clamp_train):
            out = out.clamp(-1.0, 1.0)
        if self.pad > 0:
            out = out[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return out


# =====================================================
#   RevealNet v2
# =====================================================
class RevealNet128_V2(nn.Module):
    """
    learnable_hpf=True makes the high-pass emphasis a trained parameter
    instead of a fixed constant, so the network can rebalance toward
    wherever HNet actually puts the energy. Initialized at scale_hpf, so
    training starts from the current behaviour.

    keep_unshuffle=False drops the PixelUnshuffle(2) that was aligned
    with the 64x64 write lattice. Set it False when HNet runs with
    full_res_write=True; the transformer then works at 128x128, which
    costs about 4x the attention compute, so lower `depth` or raise the
    window if memory binds.
    """

    def __init__(self,
                 out_ch: int = 3,
                 embed_dim: int = 96,
                 depth: int = 6,
                 num_heads: int = 6,
                 window_size: int = 8,
                 mlp_ratio: float = 4.0,
                 scale_hpf: float = 1.0,
                 # ---- v2 flags ----
                 learnable_hpf: bool = False,
                 keep_unshuffle: bool = True,
                 estimate_cover: bool = False):
        super().__init__()
        self.keep_unshuffle = bool(keep_unshuffle)
        self.estimate_cover = bool(estimate_cover)

        if learnable_hpf:
            self.log_scale_hpf = nn.Parameter(torch.tensor(float(scale_hpf)).log())
            self.scale_hpf = None
        else:
            self.register_parameter("log_scale_hpf", None)
            self.scale_hpf = float(scale_hpf)

        self.register_buffer(
            "hpf_k",
            torch.tensor(
                [[[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                 [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                 [[0, 1, 0], [1, -4, 1], [0, 1, 0]]],
                dtype=torch.float32
            ).view(3, 1, 3, 3)
        )

        lf_ch, hf_ch = 16, 16
        fused_ch = lf_ch + hf_ch

        self.lf_conv = nn.Conv2d(3, lf_ch, 3, padding=1)
        self.hf_conv = nn.Conv2d(9, hf_ch, 3, padding=1)
        self.fuse_conv = nn.Conv2d(fused_ch, fused_ch, 1)

        if self.estimate_cover:
            # Explicit cover estimator. The fixed Sobel/Laplacian bank is
            # a crude, content-blind cover suppressor; this learns the
            # job instead. Supervised during training (see
            # cover_estimation_loss), so it cannot collapse to identity.
            self.cover_est = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 3, 3, padding=1),
            )
            # The isolated residual enters as its own branch alongside
            # lf/hf, so the network keeps the old paths as a fallback
            # rather than betting everything on the estimate.
            res_ch = 16
            self.res_conv = nn.Conv2d(3, res_ch, 3, padding=1)
            fused_ch = fused_ch + res_ch
            self.fuse_conv = nn.Conv2d(fused_ch, fused_ch, 1)

        embed_in = fused_ch * 4 if self.keep_unshuffle else fused_ch
        self.patch_embed = PatchEmbedFullRes(in_ch=embed_in, embed_dim=embed_dim)
        self.patch_unembed = PatchUnembedFullRes()

        self.rstb = RSTB(embed_dim=embed_dim, num_layers=depth, win=window_size,
                         num_heads=num_heads, mlp_ratio=mlp_ratio,
                         drop=0.0, attn_drop=0.0, drop_path=0.0)

        if self.keep_unshuffle:
            assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for PixelShuffle(2)"
            self.upsample = nn.PixelShuffle(2)
            head_in = embed_dim // 4
        else:
            self.upsample = nn.Identity()
            head_in = embed_dim

        self.head = nn.Sequential(
            nn.Conv2d(head_in, head_in, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(head_in, out_ch, 3, padding=1)
        )

        self.apply(self._init_weights)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _hpf_scale(self):
        if self.log_scale_hpf is not None:
            return self.log_scale_hpf.exp()
        return self.scale_hpf

    def fixed_hpf_128(self, x):
        k = self.hpf_k.to(dtype=x.dtype, device=x.device)
        outs = [F.conv2d(x[:, c:c + 1], k, padding=1) for c in range(x.size(1))]
        return torch.cat(outs, dim=1)

    def forward(self, x, return_cover_estimate: bool = False):
        """
        x: the container S.

        With estimate_cover=True this returns (payload, cover_estimate)
        when `return_cover_estimate` is set, so the training loop can
        supervise the estimator. Otherwise it returns the payload alone
        and the call site is unchanged.
        """
        B, C, H, W = x.shape
        assert C == 3, f"Expected 3 channels, got {C}"

        x_hpf = self.fixed_hpf_128(x)

        lf = F.gelu(self.lf_conv(x))
        hf = F.gelu(self.hf_conv(self._hpf_scale() * x_hpf))
        branches = [lf, hf]

        cover_hat = None
        if self.estimate_cover:
            # S = C + r, so isolating r is the whole decoding problem.
            # Estimating C and subtracting addresses it directly, rather
            # than hoping a fixed high-pass bank suppresses the cover.
            cover_hat = torch.tanh(self.cover_est(x))
            residual_est = x - cover_hat
            branches.append(F.gelu(self.res_conv(residual_est)))

        feat = self.fuse_conv(torch.cat(branches, dim=1))

        if self.keep_unshuffle:
            feat = F.pixel_unshuffle(feat, 2)

        tokens, hw = self.patch_embed(feat)
        tokens, _, _ = self.rstb(tokens, hw[0], hw[1])
        feat_out = self.patch_unembed(tokens, hw)
        feat_out = self.upsample(feat_out)

        payload = torch.tanh(self.head(feat_out))

        if return_cover_estimate:
            return payload, cover_hat
        return payload


def cover_estimation_loss(cover_hat, cover, weight: float = 1.0):
    """
    Auxiliary supervision for the cover estimator, used only when
    RevealNet runs with estimate_cover=True.

    Without it the estimator can settle on the identity, which drives
    residual_est to zero and makes the branch useless. The cover is
    available at training time, so the supervision is free:

        payload, cover_hat = Rnet(container, return_cover_estimate=True)
        loss_R = reveal_loss(payload, secret)
        loss_R = loss_R + cover_estimation_loss(cover_hat, cover, 0.1)

    Note what this does NOT need: the true residual. Supervising the
    cover implicitly supervises the residual, because the container is
    their sum.

    Keep the weight small (0.05-0.2). The estimator only needs to be
    good enough to expose the residual, and a large weight turns
    RevealNet into a denoiser that happens to decode.
    """
    if cover_hat is None:
        return torch.zeros((), device=cover.device, dtype=cover.dtype)
    return weight * F.l1_loss(cover_hat, cover)


# =====================================================
#   Diagnostic: the direct test of finding 3
# =====================================================
@torch.no_grad()
def phase_statistics(container: torch.Tensor, cover: torch.Tensor) -> dict:
    """
    Split the residual into the four sublattices of the 2x2 grid and
    report each one's standard deviation in LSB units.

    Under the PixelShuffle write each phase comes from a different
    channel of write64, so the four values should differ. Under
    full_res_write they should converge. `spread` is the figure to
    watch: if it falls sharply and SRNet AUC falls with it, the lattice
    was the signature the detector was finding.
    """
    r = (container - cover) * 127.5
    stds = []
    for dy in (0, 1):
        for dx in (0, 1):
            stds.append(r[:, :, dy::2, dx::2].std().item())
    mean_std = sum(stds) / len(stds)
    return {
        "phase_std_lsb": stds,
        "mean_std_lsb": mean_std,
        "spread": (max(stds) - min(stds)),
        "relative_spread": (max(stds) - min(stds)) / mean_std if mean_std > 0 else float("nan"),
    }
