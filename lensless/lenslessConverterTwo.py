#!/usr/bin/env python3
"""
Scene: 128×128 RGB
Sensor (full lensless measurement): 256×256 RGB
Network I/O: central 128×128 crop from the 256×256 lensless measurement.

This script provides:
1) convert_image_to_lensless_full(): scene -> full 256×256 lensless (uint8)
2) convert_into_lensless_center():  (B,3,128,128) -> (B,3,128,128) center crop of lensless
3) reconstruct_an_image_fullsensor(): full 256×256 lensless -> 128×128 reconstructed scene (uint8)
4) partial_reconstruct_tensor_rev_V7_128(): consumes (B,3,128,128) lensless center patch and does V7-style postprocessing:
     - build a full 256×256 lensless estimate from the 128×128 patch
     - paste original patch into the center
     - reconstruct using full-sensor model
     - return (B,3,128,128) float in [0,1]
"""
import numpy as np
import torch
from PIL import Image
from scipy.signal import max_len_seq

# =========================
#   GLOBAL CAMERA PARAMS
# =========================
numScenePix = 128
numSensorPix = 256
numMaskPix = 127
unitMask = 2
unitSensor = 40
d = 40000
std = 0.02
z2a = lambda z: (1 - d / z)
a2z = lambda a: d / (1 - a)
depthList = z2a(np.array([50e4], dtype=np.float64))


# =========================
#   GRID LOCATIONS
# =========================
def make_locations():
    locSensor = np.linspace(
        -numSensorPix * unitSensor / 2 + unitSensor / 2,
        numSensorPix * unitSensor / 2 - unitSensor / 2,
        numSensorPix,
        dtype=np.float64
    )
    locMask = np.linspace(
        -numMaskPix * unitMask / 2 + unitMask / 2,
        numMaskPix * unitMask / 2 - unitMask / 2,
        numMaskPix,
        dtype=np.float64
    )
    return locSensor, locMask


locSensor, locMask = make_locations()


# =========================
#   CENTER CROP HELPERS
# =========================
def center_crop_hwc(img_hwc: np.ndarray, crop_hw: int) -> np.ndarray:
    """Center crop HWC image to crop_hw×crop_hw."""
    H, W = img_hwc.shape[:2]
    assert H >= crop_hw and W >= crop_hw, f"Cannot crop {crop_hw} from {H}x{W}"
    ys = (H - crop_hw) // 2
    xs = (W - crop_hw) // 2
    return img_hwc[ys:ys + crop_hw, xs:xs + crop_hw, :]


def paste_center_hwc(dst_hwc: np.ndarray, patch_hwc: np.ndarray) -> np.ndarray:
    """Paste patch into the center of dst (both HWC)."""
    H, W = dst_hwc.shape[:2]
    h, w = patch_hwc.shape[:2]
    ys = (H - h) // 2
    xs = (W - w) // 2
    dst_hwc[ys:ys + h, xs:xs + w, :] = patch_hwc
    return dst_hwc


def make_center_cropper(target_hw: int, full_hw: int):
    """Center cropper for CHW arrays (C,full_hw,full_hw) -> (C,target_hw,target_hw)."""
    start = (full_hw - target_hw) // 2
    end = start + target_hw

    def _crop(x: np.ndarray) -> np.ndarray:
        return x[:, start:end, start:end]

    return _crop


# =========================
#   PSF / MASK
# =========================
def generate_interp_matrix(depth_list, loc_sensor, loc_mask, unit_mask, num_sensor_pix, num_mask_pix):
    num_depth = depth_list.size
    interp = np.zeros((num_sensor_pix, num_mask_pix, num_depth), dtype=np.float64)

    for di in range(num_depth):
        loc_interp = depth_list[di] * loc_sensor

        hi = np.minimum(len(loc_mask) - 1, np.searchsorted(loc_mask, loc_interp, side="right"))
        lo = np.maximum(0, hi - 1)

        rows = np.arange(num_sensor_pix)

        w_lo = 1.0 - (loc_interp - loc_mask[lo]) / unit_mask
        w_hi = 1.0 - (loc_mask[hi] - loc_interp) / unit_mask

        w_lo = np.clip(w_lo, 0.0, 1.0)
        w_hi = np.clip(w_hi, 0.0, 1.0)

        interp[rows, lo, di] = w_lo
        interp[rows, hi, di] = w_hi

        oob = np.logical_or(loc_interp < loc_mask[0], loc_interp > loc_mask[-1])
        interp[oob, :, di] = 0.0

    return interp


def create_mask_for_lensless() -> np.ndarray:
    """
    Returns psf: (numSensorPix, numSensorPix) float64
    """
    m = int(np.log2(numMaskPix + 1))
    mask_vec = max_len_seq(m)[0].reshape(numMaskPix, 1).astype(np.float64)
    mask_pattern = mask_vec @ mask_vec.T  # (numMaskPix,numMaskPix)

    interp3 = generate_interp_matrix(
        depth_list=depthList,
        loc_sensor=locSensor,
        loc_mask=locMask,
        unit_mask=unitMask,
        num_sensor_pix=numSensorPix,
        num_mask_pix=numMaskPix
    )
    interp = interp3[:, :, 0]

    psf = interp @ mask_pattern @ interp.T
    return psf.astype(np.float64)


# =========================
#   FORWARD (scene -> lensless full sensor)
# =========================
def convert_image_to_lensless_full(pil_image: Image.Image) -> np.ndarray:
    """
    Input : PIL RGB
    Output: full lensless measurement uint8 HWC (numSensorPix,numSensorPix,3) = (256,256,3)
    """
    img = pil_image.convert("RGB").resize((numScenePix, numScenePix), resample=Image.BICUBIC)
    img = np.asarray(img, dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1).astype(np.float64)  # CHW

    psf = create_mask_for_lensless()

    full_len = numSensorPix + numScenePix - 1  # 256+128-1=383
    crop_sensor = make_center_cropper(numSensorPix, full_len)

    psf_fft = np.fft.fft2(psf, s=(full_len, full_len))
    img_fft = np.fft.fft2(img, s=(full_len, full_len), axes=(1, 2))
    y_fft = psf_fft * img_fft
    y_full = np.fft.ifft2(y_fft, axes=(1, 2)).real  # (C,383,383)

    y = crop_sensor(y_full)  # (C,256,256)

    # Normalize per-channel
    eps = 1e-8
    ch_min = np.amin(y, axis=(1, 2), keepdims=True)
    ch_max = np.amax(y, axis=(1, 2), keepdims=True)
    y = (y - ch_min) / np.maximum(ch_max - ch_min, eps)

    return (y * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)  # HWC


def convert_into_lensless(input_tensor: torch.Tensor, center_size=(128, 128)) -> torch.Tensor:
    """
    input_tensor: (B,3,128,128) in [0,1] or [-1,1]
    returns     : (B,3,128,128) lensless center crop in [0,1]
    """
    image_array = []
    eps = 1e-8

    with torch.no_grad():
        for img in input_tensor.detach().cpu():
            # ---- map to [0,1] if needed ----
            if img.min() < 0:
                img01 = img.clamp(-1, 1).mul(0.5).add(0.5)
            else:
                img01 = img.clamp(0, 1)

            # ---- tensor -> uint8 HWC ----
            img_np = (img01.numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            pil_img = Image.fromarray(img_np, "RGB")

            # ---- full lensless (256×256) uint8 ----
            lensless_full_u8 = convert_image_to_lensless_full(pil_img)  # (256,256,3) uint8

            # ---- center crop FIRST ----
            H, W, _ = lensless_full_u8.shape
            ch, cw = center_size
            sh = (H - ch) // 2
            sw = (W - cw) // 2
            center_u8 = lensless_full_u8[sh:sh + ch, sw:sw + cw, :]  # (128,128,3)

            # ---- then normalise the crop (per-channel) like your old pipeline ----
            center = center_u8.astype(np.float32) / 255.0
            cmin = center.min(axis=(0, 1), keepdims=True)
            cmax = center.max(axis=(0, 1), keepdims=True)
            center = (center - cmin) / np.maximum(cmax - cmin, eps)   # still [0,1]

            image_array.append(center.transpose(2, 0, 1))  # CHW

    return torch.from_numpy(np.stack(image_array)).float().to(input_tensor.device)


def convert_into_lensless_center(input_tensor: torch.Tensor, center_hw: int = 128) -> torch.Tensor:
    """
    input_tensor: (B,3,128,128) in [0,1]
    returns     : (B,3,128,128) in [0,1] (CENTER CROP from full 256×256 lensless)
    """
    assert input_tensor.dim() == 4 and input_tensor.size(1) == 3
    outs = []
    with torch.no_grad():
        x = input_tensor.detach().cpu().float().clamp(0.0, 1.0).numpy()
        for i in range(x.shape[0]):
            rgb = (x[i].transpose(1, 2, 0) * 255.0).round().astype(np.uint8)  # HWC 128
            y_full = convert_image_to_lensless_full(Image.fromarray(rgb, "RGB"))  # HWC 256
            y_center = center_crop_hwc(y_full, center_hw)  # HWC 128
            y_t = torch.from_numpy(y_center).permute(2, 0, 1).float() / 255.0
            outs.append(y_t)
    return torch.stack(outs, dim=0).to(input_tensor.device)


# =========================
#   RECON (full lensless sensor -> scene)
# =========================
def reconstruct_an_image_fullsensor(lensless_hwc: np.ndarray, apply_soft_lowpass: bool = True) -> np.ndarray:
    """
    Input : full lensless HWC (256,256,3), uint8 or float
    Output: reconstructed scene HWC (128,128,3), uint8
    """
    y = lensless_hwc.astype(np.float32) if lensless_hwc.dtype not in (np.float32, np.float64) else lensless_hwc.copy()

    if y.max() > 1.5:
        y = y / 255.0
    y = np.clip(y, 0.0, 1.0)
    y = y.transpose(2, 0, 1).astype(np.float32)  # CHW

    psf = create_mask_for_lensless()

    full_len = numSensorPix + numScenePix - 1  # 383
    crop_scene = make_center_cropper(numScenePix, full_len)

    H = np.fft.fft2(psf, s=(full_len, full_len))
    Y = np.fft.fft2(y, s=(full_len, full_len), axes=(1, 2))

    lam = float(np.sqrt(std))
    eps = 1e-8
    denom = (np.abs(H) ** 2) + max(lam, eps)

    Xhat = (np.conjugate(H) * Y) / denom

    if apply_soft_lowpass:
        fy = np.fft.fftfreq(full_len)[:, None]
        fx = np.fft.fftfreq(full_len)[None, :]
        freq_mag = np.sqrt(fx * fx + fy * fy)
        Xhat *= np.exp(- (freq_mag / 0.35) ** 4)

    x_full = np.fft.ifft2(Xhat, axes=(1, 2)).real
    x_full = np.fft.fftshift(x_full, axes=(1, 2))
    x = crop_scene(x_full)  # (C,128,128)

    ch_min = np.amin(x, axis=(1, 2), keepdims=True)
    ch_max = np.amax(x, axis=(1, 2), keepdims=True)
    x = (x - ch_min) / np.maximum(ch_max - ch_min, eps)

    return (x * 255.0).clip(0, 255).astype(np.uint8).transpose(1, 2, 0)


# =========================
#   V7 POSTPROCESS (CENTER 128 CONSUMER)
# =========================
def partial_reconstruct_tensor_rev_V7_128(
        lensless_center_batch: torch.Tensor,  # (B,3,128,128) lensless center patches in [-1,1] or [0,1]
) -> torch.Tensor:
    """
    V7-style postprocess for CENTER=128 when FULL SENSOR=256:

    For each sample:
      1) Take original 128×128 lensless patch (your network output).
      2) Pretend it's a scene -> generate a full 256×256 lensless estimate.
      3) Paste the original 128×128 patch into the center of that estimate.
      4) Reconstruct using full-sensor model (256 -> 128 scene).
      5) Return CHW float in [0,1].
    """
    assert lensless_center_batch.dim() == 4 and lensless_center_batch.size(1) == 3
    B = lensless_center_batch.size(0)
    outs = []

    with torch.no_grad():
        for b in range(B):
            patch = lensless_center_batch[b]

            # support [-1,1] or [0,1]
            if patch.min().item() < -0.05 or patch.max().item() > 1.05:
                patch01 = patch.clamp(-1, 1).mul(0.5).add(0.5)
            else:
                patch01 = patch.clamp(0, 1)

            patch_u8 = (patch01.cpu().numpy() * 255.0).round().astype(np.uint8)  # (3,128,128)
            patch_hwc_u8 = np.transpose(patch_u8, (1, 2, 0))  # (128,128,3)

            # full 256 lensless estimate (treat patch as "scene")
            y_est_full_u8 = convert_image_to_lensless_full(Image.fromarray(patch_hwc_u8, "RGB"))  # (256,256,3)

            # paste original patch into center
            y_fused_u8 = paste_center_hwc(y_est_full_u8, patch_hwc_u8)

            # reconstruct scene (128)
            rec_u8 = reconstruct_an_image_fullsensor(y_fused_u8, apply_soft_lowpass=True)  # (128,128,3)

            rec = rec_u8.astype(np.float32) / 255.0
            rec_chw = torch.from_numpy(np.transpose(rec, (2, 0, 1))).contiguous()
            outs.append(rec_chw)

    return torch.stack(outs, dim=0).to(lensless_center_batch.device)


# =========================
#   QUICK TEST
# =========================
if __name__ == "__main__":
    in_path = "img.png"  # change

    raw = Image.open(in_path).convert("RGB").resize((numScenePix, numScenePix), Image.BICUBIC)
    raw.save("scene_128.png")

    # full lensless 256
    lensless_full = convert_image_to_lensless_full(raw)
    Image.fromarray(lensless_full, "RGB").save("lensless_full_256.png")

    # center lensless 128 (what your model will use)
    lensless_center = center_crop_hwc(lensless_full, 128)
    Image.fromarray(lensless_center, "RGB").save("lensless_center_128.png")

    # reconstruct from full sensor (baseline)
    recon = reconstruct_an_image_fullsensor(lensless_full, apply_soft_lowpass=True)
    Image.fromarray(recon, "RGB").save("recon_from_full_256.png")

    print("Saved: scene_128.png, lensless_full_256.png, lensless_center_128.png, recon_from_full_256.png")
