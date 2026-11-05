"""
hiding_reveal_v2.py
===================

Modified HNet and RevealNet addressing four structural findings in the
current architecture, plus the frequency losses. Every change is behind a flag defaulting to the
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
FINDING 4 -- the spatial payload never reaches the transformer
-----------------------------------------------------------------------
The spatial secret enters at fuse64/fuse128, after the Swin blocks. The
transformer sees the payload only through FiLM.

  FIX: cross_attn=True -- cover tokens attend to payload tokens before
  the Swin blocks. Replaces FiLM. See CrossAttentionFusion.

-----------------------------------------------------------------------
FREQUENCY LOSSES  (see the bottom of this file)
-----------------------------------------------------------------------
lowband_match_loss    HiNet's L_freq (ICCV 2021, Eq. 5): the LL wavelet
                      subband of the stego image must match the cover's.
                      Pushes the payload into high-frequency subbands.
                      Their ablation: SRNet detection 75.42% -> 55.86%.
spectrum_match_loss   alternative: match the full magnitude spectrum.

Note for this codebase: your residual is already ~99% high-frequency,
so lowband_match_loss alone may move little. HiNet's high-frequency
residual is spread across wavelet subbands; yours is a period-2
lattice. Run it WITH full_res_write, and as its own arm.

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
#   Cross-attention fusion -- the payload reaches the transformer
# =====================================================
class CrossAttentionFusion(nn.Module):
    """
    Cover tokens are queries; payload tokens are keys and values.

    WHY THIS EXISTS
    ---------------
    In the original forward pass the spatial payload never reaches the
    transformer. It enters at `fuse128`/`fuse64`, AFTER the Swin blocks,
    so all joint cover-payload spatial reasoning is done by the last two
    convolutions. The transformer is a cover-only feature extractor with
    a global secret bias from FiLM (2C scalars).

    Attention over cover positions, keyed by payload content, is a
    LEARNED placement map: the weights decide which cover locations
    carry which payload content. That is the same mechanism as the
    hand-built EmbeddabilityMap in adaptive_stego.py, derived from the
    loss instead of from HILL cost. Run them as separate arms first --
    the hand-built map is the reliable one, this one may not find the
    same structure without loss pressure pointing that way.

    LAYERSCALE INITIALIZATION
    -------------------------
    gamma_attn and gamma_mlp start at zero, so at init this module
    returns q_tokens unchanged. The arm therefore begins at exactly the
    baseline's behaviour and departs from it only as training finds the
    attention useful. Without this, a randomly-initialized attention
    block injects noise into the fused tensor from step 0 and the early
    hiding loss spikes.

    COST
    ----
    At patch_size=4 on 128x128 input the token grid is 32x32 = 1024, so
    attention is 1024x1024 per head. F.scaled_dot_product_attention
    never materializes that matrix (flash/mem-efficient kernels), so the
    memory cost is roughly one extra RSTB. Expect ~15-20% step time.

    One block at the front is deliberate. Interleaving a second between
    Swin groups is the natural extension, but adds a second thing to
    attribute in the ablation -- measure one first.

    WHY CROSS AND NOT SELF  (kv_includes_cover settles it empirically)
    -----------------------------------------------------------------
    The Swin blocks are already self-attention, so "add self-attention"
    is not available -- there are eight blocks of it. Two things make it
    the wrong operator for this job:

      1. WINDOWED. win=8 means a token attends only inside its 8x8
         window. A lensless measurement is globally multiplexed: every
         sensor pixel carries contributions from the whole scene. A
         windowed operator is structurally unable to see that. Cross
         attention here is global.

      2. SYMMETRIC. Self-attention over the concatenated sequence
         [cover; payload] is the genuine alternative -- joint/early
         fusion. It costs 2Nx2N instead of NxN_kv, and half its output
         tokens (the payload half) are discarded, so you pay 2x for
         information you throw away. Its one extra capability is
         payload-to-payload mixing, which `shallow_secret`'s convs
         already do far more cheaply.

    The task is asymmetric -- the output lives on the cover grid and the
    payload is a source, not a destination -- so the operator should be
    too.

    That said, global COVER-to-COVER context might help, and pure cross
    attention gives none. kv_includes_cover=True sets
    kv = [cover; payload], which is global self-attention and cross
    attention in one block, keeping N outputs at Nx2N cost. Three rows:

      kv = payload           cross only, Nx N     (default)
      kv = [cover; payload]  cross + global self, Nx2N
      baseline               no block at all

    Row 2 minus row 1 is the answer to "why not self-attention,"
    measured rather than asserted.
    """

    def __init__(self, dim: int, num_heads: int = 6, mlp_ratio: float = 4.0,
                 drop: float = 0.0, layerscale_init: float = 0.0,
                 kv_includes_cover: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.kv_includes_cover = bool(kv_includes_cover)

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        hidden = int(dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

        # LayerScale: zero means identity at initialization.
        self.gamma_attn = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self.gamma_mlp = nn.Parameter(torch.full((dim,), float(layerscale_init)))

    def _heads(self, t):
        B, N, _ = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, q_tokens, kv_tokens):
        """
        q_tokens:  (B, N_q, C) cover tokens
        kv_tokens: (B, N_kv, C) payload tokens
        returns:   (B, N_q, C)
        """
        B, N_q, C = q_tokens.shape

        # kv_includes_cover makes this global self-attention AND cross
        # attention in one block. LayerNorm is per-token, so sharing
        # norm_kv across the two sources is safe despite their differing
        # statistics.
        kv_src = torch.cat([q_tokens, kv_tokens], dim=1) \
            if self.kv_includes_cover else kv_tokens

        q = self._heads(self.to_q(self.norm_q(q_tokens)))
        kv = self.to_kv(self.norm_kv(kv_src))
        k, v = kv.chunk(2, dim=-1)
        k = self._heads(k)
        v = self._heads(v)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N_q, C)
        attn = self.proj_drop(self.proj(attn))

        x = q_tokens + self.gamma_attn * attn
        x = x + self.gamma_mlp * self.mlp(self.norm_mlp(x))
        return x

    @torch.no_grad()
    def attention_map(self, q_tokens, kv_tokens):
        """
        Diagnostic only -- materializes the attention matrix explicitly,
        which forward() deliberately avoids. Call on a small eval batch.

        The question it answers: did the mechanism engage? Uniform
        attention means the block learned nothing and the arm is a null
        result, not a failed idea. Compare `entropy_frac` against 1.0
        (uniform) -- anything below ~0.9 means placement is being
        decided by content.
        """
        N_q = q_tokens.shape[1]
        kv_src = torch.cat([q_tokens, kv_tokens], dim=1) \
            if self.kv_includes_cover else kv_tokens

        q = self._heads(self.to_q(self.norm_q(q_tokens)))
        kv = self.to_kv(self.norm_kv(kv_src))
        k, _ = kv.chunk(2, dim=-1)
        k = self._heads(k)

        logits = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        w = logits.softmax(dim=-1)                       # (B, H, N_q, N_kv)

        n_kv = w.shape[-1]
        ent = -(w.clamp_min(1e-12).log() * w).sum(-1)    # (B, H, N_q)
        max_ent = torch.log(torch.tensor(float(n_kv), device=w.device))

        out = {
            "entropy_frac": (ent / max_ent).mean().item(),
            "top1_weight": w.max(dim=-1).values.mean().item(),
            "uniform_weight": 1.0 / n_kv,
            "layerscale_attn": self.gamma_attn.abs().mean().item(),
            "layerscale_mlp": self.gamma_mlp.abs().mean().item(),
        }

        if self.kv_includes_cover:
            # How the block splits its attention between global
            # self-attention (the cover half) and cross-attention (the
            # payload half). Near 0 for payload_mass means the self part
            # is doing all the work and pure cross attention was the
            # wrong call; near 1 means the cover half is dead weight and
            # kv_includes_cover is not worth its 2x cost.
            out["cover_mass"] = w[..., :N_q].sum(-1).mean().item()
            out["payload_mass"] = w[..., N_q:].sum(-1).mean().item()

        return out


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
    All flags False reproduces the original network exactly.

    spatial_film     (finding 1): FiLM keeps spatial structure.
    learned_upsample (finding 2): deep path upsampled by a learned
                                  module instead of bilinear.
    full_res_write   (finding 3): residual written at 128x128 by a
                                  convolution; no PixelShuffle lattice.
    cross_attn       (finding 4): the payload reaches the transformer.
                                  Replaces FiLM -- use_film is forced
                                  False, and film/gate are not built.
    xattn_kv_includes_cover:      cross attention also attends over the
                                  cover tokens (global self + cross in
                                  one block, 2x the attention cost).

    NOTE on cross_attn and the late injection
    -----------------------------------------
    cross_attn ADDS a transformer-stage payload path; it does not
    remove the late one (`secret128_to_mid`/`secret64_to_mid` before the
    write). That is deliberate -- removing both at once would make the
    arm unattributable. But it does mean the network can ignore the new
    path and keep using the late one, since LayerScale starts at zero
    while the late path already works. If the arm comes back null,
    re-run with secret_inject_gain=0.0, which closes the late path and
    makes cross attention the ONLY route the payload has. That is the
    strict test, and no code change is needed for it.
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
        cross_attn=False,
        xattn_kv_includes_cover=False,
    ):
        super().__init__()
        self.pad = int(pad)
        self.patch_size = int(patch_size)
        self.res_scale = float(res_scale)
        self.no_clamp_train = bool(no_clamp_train)
        self.secret_inject_gain = float(secret_inject_gain)

        self.spatial_film = bool(spatial_film)
        self.learned_upsample = bool(learned_upsample)
        self.full_res_write = bool(full_res_write)
        self.cross_attn = bool(cross_attn)

        # cross_attn REPLACES the shallow conditioning path -- it is the
        # arm, not an addition to FiLM. Keeping both leaves two routes
        # for the payload into the transformer and nothing in the
        # ablation is attributable. film/gate are not constructed at
        # all, so the parameter-count column stays honest.
        self.use_film = bool(use_film) and not self.cross_attn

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
        ) if not (self.use_film or self.cross_attn) else None

        self.patch_embed = PatchEmbedding(mid_channels, mid_channels, patch_size=self.patch_size)

        if self.cross_attn:
            # A separate patch embedding for the payload: sharing
            # patch_embed would force one projection to serve both a
            # natural image and a lensless measurement.
            self.patch_embed_secret = PatchEmbedding(
                mid_channels, mid_channels, patch_size=self.patch_size)
            self.xattn = CrossAttentionFusion(
                mid_channels, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop,
                kv_includes_cover=bool(xattn_kv_includes_cover))
        else:
            self.patch_embed_secret = None
            self.xattn = None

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

        if self.cross_attn:
            # No shallow fusion: the payload reaches the transformer in
            # token space instead, so the Swin blocks operate on a
            # tensor that actually contains it.
            fused_shallow = fC
        elif self.use_film:
            fused_shallow = self.film(fC, fS)
        else:
            fused_shallow = fC + self.gate(fS) * fS

        tokens, Ht, Wt = self.patch_embed(fused_shallow)

        if self.cross_attn:
            s_tokens, _, _ = self.patch_embed_secret(fS)
            tokens = self.xattn(tokens, s_tokens)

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

    @torch.no_grad()
    def attention_statistics(self, cover_128, secret_128):
        """
        Did the cross-attention block engage, or is it still the
        identity it was initialized as?

        Returns None when cross_attn is off. Call on a small eval batch
        -- it materializes the attention matrix, which forward() avoids.

        Reading the numbers:
          layerscale_attn ~ 0     the block is still the identity; the
                                  network found no use for it, or the
                                  late injection is covering for it
                                  (try secret_inject_gain=0.0)
          entropy_frac ~ 1.0      attention is uniform -- no placement
                                  decision is being made, so the arm is
                                  a null result rather than a failure
          entropy_frac < ~0.9     placement is content-dependent, which
                                  is the mechanism the arm is testing
          payload_mass ~ 0        (kv_includes_cover only) the self half
                                  does all the work
        """
        if not self.cross_attn:
            return None

        secret_u = F.pixel_unshuffle(secret_128, 2)
        secret_u_128 = F.interpolate(secret_u, size=cover_128.shape[2:],
                                      mode="bilinear", align_corners=False)
        fC = self.shallow_cover(cover_128)
        fS = self.shallow_secret(secret_u_128)

        tokens, _, _ = self.patch_embed(fC)
        s_tokens, _, _ = self.patch_embed_secret(fS)
        return self.xattn.attention_map(tokens, s_tokens)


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


# =====================================================
#   Frequency losses
# =====================================================
def _haar_ll(x: torch.Tensor) -> torch.Tensor:
    """LL subband of a one-level orthonormal Haar DWT: (sum of each 2x2 block)/2."""
    return F.avg_pool2d(x, 2) * 2.0


def lowband_match_loss(container: torch.Tensor, cover: torch.Tensor,
                       weight: float = 1.0) -> torch.Tensor:
    """
    HiNet's L_freq (Jing et al., ICCV 2021, Eq. 5).

    Penalises any difference between the LL subbands of stego and cover,
    so the network must place the payload in the LH/HL/HH subbands.

    HiNet's schedule: pre-train with this weight at 0, then enable it.
    Their weights were lambda_con = 10, lambda_rev = 1, lambda_freq = 10,
    i.e. the same weight as the cover-fidelity term. Scale to whatever
    weight your hiding loss uses.

        loss_H = beta * hiding_loss(container, cover)
        loss_H = loss_H + lowband_match_loss(container, cover, beta)
    """
    return weight * F.mse_loss(_haar_ll(container), _haar_ll(cover))


def spectrum_match_loss(container: torch.Tensor, cover: torch.Tensor,
                        weight: float = 1.0) -> torch.Tensor:
    """
    Alternative: match the stego image's full magnitude spectrum to the
    cover's. Log-magnitude so the DC/low-frequency terms do not dominate.
    No published ablation behind this one; run it as a separate arm.
    """
    def logmag(x):
        x = x - x.mean(dim=(-2, -1), keepdim=True)
        return torch.log1p(torch.fft.rfft2(x, norm="ortho").abs())
    return weight * F.l1_loss(logmag(container), logmag(cover))


@torch.no_grad()
def band_split(x: torch.Tensor) -> dict:
    """
    Fraction of AC energy in the low / mid / high thirds of the spectrum.
    Call on (container - cover) and on cover to size the gap before
    training:

        band_split(container - cover)   vs   band_split(cover)
    """
    x = x - x.mean(dim=(-2, -1), keepdim=True)
    P = torch.fft.fft2(x).abs() ** 2
    H, W = P.shape[-2:]
    fy = torch.fft.fftfreq(H, device=x.device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=x.device).view(1, -1)
    r = torch.sqrt(fy ** 2 + fx ** 2) / (0.5 * 2 ** 0.5)
    tot = P.sum()
    out = {}
    for name, lo, hi in (("low", 0.0, 1/3), ("mid", 1/3, 2/3), ("high", 2/3, 1.01)):
        m = (r >= lo) & (r < hi)
        out[name] = float((P * m).sum() / tot)
    return out