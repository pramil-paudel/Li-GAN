import os
import os
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity

from typing import Optional
import numpy as np
from skimage.metrics import structural_similarity

import numpy as np
import torch
from typing import Optional, List, Dict
from skimage.metrics import structural_similarity as ssim_metric

def _to_numpy_hwcx255(x: np.ndarray) -> np.ndarray:
    """Ensure shape (H, W, C) and float64 in 0..255."""
    if x.ndim == 4:  # (B,C,H,W) or (B,H,W,C) – handle outside per item
        raise ValueError("Pass one image at a time to _to_numpy_hwcx255.")
    if x.ndim == 3:
        # Could be (C,H,W) or (H,W,C). Heuristic: if first dim is small (<=4), treat as CHW.
        if x.shape[0] <= 4 and x.shape[0] <= x.shape[-1]:
            x = np.transpose(x, (1, 2, 0))  # CHW -> HWC
    elif x.ndim == 2:
        x = x[..., None]  # H,W -> H,W,1
    else:
        raise ValueError(f"Unsupported ndim={x.ndim}")
    return x.astype(np.float64)

def _autorange_to_255(img: np.ndarray, force_range: Optional[str]) -> np.ndarray:
    """
    Convert an image to 0..255 float64.
    force_range in {None, "m11", "01", "255"}.
    Auto-detect rules (per-image):
      - if min < -0.05 and max <= 1.05 -> assume [-1,1]
      - elif 0 - 0.05 <= min and max <= 1.05 -> assume [0,1]
      - elif max <= 255.5 and min >= -0.5 -> assume [0,255]
      - else: linear rescale by min/max to [0,255] (last resort)
    """
    mn, mx = float(np.nanmin(img)), float(np.nanmax(img))
    if force_range == "m11":
        out = (np.clip(img, -1.0, 1.0) * 0.5 + 0.5) * 255.0
        return out
    elif force_range == "01":
        out = np.clip(img, 0.0, 1.0) * 255.0
        return out
    elif force_range == "255":
        return np.clip(img, 0.0, 255.0)
    # autodetect
    if mn < -0.05 and mx <= 1.05:
        return (np.clip(img, -1.0, 1.0) * 0.5 + 0.5) * 255.0
    if mn >= -0.05 and mx <= 1.05:
        return np.clip(img, 0.0, 1.0) * 255.0
    if mn >= -0.5 and mx <= 255.5:
        return np.clip(img, 0.0, 255.0)
    # fallback: robust linear rescale to [0,255]
    eps = 1e-12
    out = (img - mn) / max(mx - mn, eps) * 255.0
    return np.clip(out, 0.0, 255.0)

def _safe_win_size(h: int, w: int, base: int = 7) -> int:
    # SSIM requires odd win_size <= min(H, W)
    m = min(h, w)
    ws = min(base, m)
    if ws % 2 == 0:
        ws = max(1, ws - 1)
    return max(3, ws)  # at least 3

def _to_numpy(img):
    if isinstance(img, torch.Tensor):
        return img.detach().cpu().numpy()
    return np.asarray(img)

def compute_metrics(
    batch1,
    batch2,
    crop_border: int = 0,
    force_range: Optional[str] = None  # {"m11","01","255", None}
) -> List[Dict[str, float]]:
    """
    Compute PSNR/SSIM/MSE_255/RMSE_255 on the 0..255 domain, regardless of input range.
    Inputs: torch.Tensor or np.ndarray with shapes (B,C,H,W), (B,H,W,C), (C,H,W), or (H,W,C).
    Returns: list of dicts per image with keys: PSNR, SSIM, MSE_255, RMSE_255
    """
    a = _to_numpy(batch1)
    b = _to_numpy(batch2)

    # Bring to batch-first list
    def _split_to_list(x):
        if x.ndim == 4:
            return [x[i] for i in range(x.shape[0])]
        else:
            return [x]

    imgs1 = _split_to_list(a)
    imgs2 = _split_to_list(b)
    assert len(imgs1) == len(imgs2), "Mismatched batch sizes."

    out = []
    for im1, im2 in zip(imgs1, imgs2):
        im1 = _to_numpy_hwcx255(im1)
        im2 = _to_numpy_hwcx255(im2)

        # Convert *content* to 0..255 float64
        im1_255 = _autorange_to_255(im1, force_range)
        im2_255 = _autorange_to_255(im2, force_range)

        # Optional border crop (on H/W)
        if crop_border > 0:
            im1_255 = im1_255[crop_border:-crop_border, crop_border:-crop_border, ...]
            im2_255 = im2_255[crop_border:-crop_border, crop_border:-crop_border, ...]

        # Clamp just in case
        im1_255 = np.clip(im1_255, 0.0, 255.0)
        im2_255 = np.clip(im2_255, 0.0, 255.0)

        # MSE/RMSE/PSNR in 0..255 domain
        diff = im1_255.astype(np.float64) - im2_255.astype(np.float64)
        mse = float(np.mean(diff * diff))
        rmse = float(np.sqrt(max(mse, 1e-12)))
        psnr = float(20.0 * np.log10(255.0 / max(rmse, 1e-12)))

        # SSIM (skimage) – specify data_range=255
        H, W, _ = im1_255.shape
        ws = _safe_win_size(H, W, base=7)
        ssim_val = float(ssim_metric(im1_255, im2_255, data_range=255.0, channel_axis=-1, win_size=ws))

        out.append({
            "PSNR": psnr,
            "SSIM": ssim_val,
            "MSE": mse,
            "RMSE": rmse
        })
    return out


def plot_grid_triplet_dual_metrics(cover_out, container_out, secret_out, reco_out, original_gt,
                                   num_samples=4, save_path=None, metrics=None):
    titles = ["Cover", "Container", "Secret", "Reconstructed", "GT", "Difference (Cont - Cov)"]
    tensors = [cover_out, container_out, secret_out, reco_out, original_gt]
    diff_tensors = container_out - cover_out
    tensors.append(diff_tensors)

    fig, axes = plt.subplots(nrows=7, ncols=num_samples, figsize=(4 * num_samples, 17), dpi=100)
    plt.subplots_adjust(hspace=0.3, wspace=0.05)

    def safe_tensor_to_image(t):
        t_np = t.detach().cpu().numpy()
        if t_np.ndim == 3 and t_np.shape[0] in [1, 3]:
            t_np = np.transpose(t_np, (1, 2, 0))
        elif t_np.ndim == 3:
            t_np = t_np
        else:
            t_np = np.squeeze(t_np)
        t_np = np.clip((t_np - t_np.min()) / (t_np.max() - t_np.min() + 1e-8), 0, 1)
        return t_np

    # Plot images
    for row_idx, (img_set, row_axes) in enumerate(zip(tensors, axes[:-1])):
        for col_idx, ax in enumerate(row_axes):
            ax.axis("off")
            if col_idx < len(img_set):
                img_np = safe_tensor_to_image(img_set[col_idx])
                ax.imshow(img_np)
            if row_idx == 0:
                ax.set_title(f"Sample {col_idx + 1}", fontsize=12)

    # Plot metrics text
    if metrics:
        for col_idx, ax in enumerate(axes[-1]):
            ax.axis("off")
            if col_idx < len(metrics):
                hide_text, reveal_text = metrics[col_idx]
                ax.text(0.5, 0.6, hide_text, fontsize=8, ha='center', va='top', wrap=True)
                ax.text(0.5, 0.1, reveal_text, fontsize=8, ha='center', va='top', wrap=True)

    # Row labels
    for i, label in enumerate(titles):
        axes[i, 0].annotate(label, xy=(0, 0.5), xytext=(-axes[i, 0].yaxis.labelpad - 30, 0),
                            xycoords='axes fraction', textcoords='offset points',
                            ha='right', va='center', fontsize=11, fontweight='bold')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Dual-metric grid saved at: {save_path}")

    plt.close(fig)
    plt.close('all')  # <<< CRITICAL TO AVOID FIGURE BUILDUP

    # Final cleanup
    del fig, axes, tensors, diff_tensors
    import gc
    gc.collect()


def plot_losses(losses, save_dir=None, title_prefix="Training", show=True):
    if not losses:
        print("No losses to plot.")
        return

    first_loss = losses[0]
    epochs = np.arange(len(losses))

    if len(first_loss) == 9:
        # WGAN mode
        loss_D, loss_G, D_real, D_fake, G_mse, G_adv, wass_D, gp, min_val_loss = zip(*losses)
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle(f"{title_prefix} Loss Curves (WGAN)", fontsize=16)

        axes[0, 0].plot(epochs, loss_D, label="Discriminator Loss")
        axes[0, 1].plot(epochs, loss_G, label="Generator Loss", color='orange')
        axes[1, 0].plot(epochs, G_mse, label="Generator MSE Loss", color='green')
        axes[1, 1].plot(epochs, G_adv, label="Generator Adversarial Loss", color='red')
        axes[2, 0].plot(epochs, wass_D, label="Wasserstein Distance", color='purple')
        axes[2, 1].plot(epochs, gp, label="Gradient Penalty", color='brown')

        titles = ["Discriminator Loss", "Generator Loss", "Generator MSE Loss",
                  "Generator Adversarial Loss", "Wasserstein Distance", "Gradient Penalty"]

        for ax, title in zip(axes.flat, titles):
            ax.set_title(title)
            ax.grid()
            ax.set_xlabel("Epochs")
            ax.legend()

    elif len(first_loss) == 7:
        # GAN mode
        loss_D, loss_G, D_real, D_fake, G_mse, G_adv, min_val_loss = zip(*losses)
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        fig.suptitle(f"{title_prefix} Loss Curves (GAN)", fontsize=16)

        axes[0, 0].plot(epochs, loss_D, label="Discriminator Loss")
        axes[0, 1].plot(epochs, loss_G, label="Generator Loss", color='orange')
        axes[1, 0].plot(epochs, G_mse, label="Generator MSE Loss", color='green')
        axes[1, 1].plot(epochs, G_adv, label="Generator Adversarial Loss", color='red')

        titles = ["Discriminator Loss", "Generator Loss", "Generator MSE Loss",
                  "Generator Adversarial Loss"]

        for ax, title in zip(axes.flat, titles):
            ax.set_title(title)
            ax.grid()
            ax.set_xlabel("Epochs")
            ax.legend()

    else:
        print("Unexpected losses format!")
        return

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plot_path = os.path.join(save_dir, "training_loss_plot.png")
        plt.savefig(plot_path)
        print(f"[plot_losses] Saved plot: {plot_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    del fig, axes
    import gc
    gc.collect()
