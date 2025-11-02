import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.signal import max_len_seq
import matplotlib.pyplot as plt
import cv2
import numpy as np
from PIL import Image, ImageFilter
import random
import torch
import numpy as np
from PIL import Image



numScenePix = 64
numMaskPix = 63
unitMask = 2
numSensorPix = 128
unitSensor = 15
d = 40000  # sensor to mask distance
midScenePix = int(np.floor(numScenePix / 2))
midSensorPix = int(np.floor(numSensorPix / 2)) - 1
# helper functions
z2a = lambda z: (1 - d / z)
a2z = lambda a: d / (1 - a)
crop_sensor = lambda x: x[:, midScenePix: midScenePix + numSensorPix, midScenePix:midScenePix + numSensorPix]
crop_img = lambda x: x[:, midSensorPix: midSensorPix + numScenePix, midSensorPix: midSensorPix + numScenePix]
# create a list of predefined depth planes
depthList = z2a(np.array([50e4]))  # 50cm away   (100000:1km, 50000:500m, 100:1m)
# define functions for interpolation
locSensor = np.linspace(-numSensorPix * unitSensor / 2 + unitSensor / 2, numSensorPix * unitSensor / 2 - unitSensor / 2,
                        numSensorPix)
locMask = np.linspace(-numMaskPix * unitMask / 2 + unitMask / 2, numMaskPix * unitMask / 2 - unitMask / 2, numMaskPix)
std = 0.02


def create_mask_for_lensless():
    def generateInterpMatrix(depthList, locSensor, locMask):
        numDepth = depthList.size
        interpMatrix = np.zeros([numSensorPix, numMaskPix, numDepth])
        for di in np.arange(numDepth):
            locInterp = depthList[di] * locSensor
            hi = np.minimum(len(locMask) - 1, np.searchsorted(locMask, locInterp, 'right'))
            lo = np.maximum(0, hi - 1)
            interpMatrix[np.arange(len(lo)), lo, di] = 1 - (locInterp - locMask[lo]) / unitMask
            interpMatrix[np.arange(len(hi)), hi, di] = 1 - (locMask[hi] - locInterp) / unitMask
            rowsCast = np.where(np.logical_or(locInterp < locMask[0], locInterp > locMask[-1]))
            interpMatrix[rowsCast, :, di] = 0
        return interpMatrix

    # ------------------------------------------------------------------------------
    # create mask pattern
    maskVec = max_len_seq(int(np.log2(numMaskPix + 1)))[0].reshape(numMaskPix, 1)
    maskPattern = maskVec @ maskVec.T
    # print(maskPattern)
    # generate interpolation matrices for multiple depths
    interpMatrix = generateInterpMatrix(depthList, locSensor, locMask)[:, :, 0]
    psf = interpMatrix @ maskPattern @ interpMatrix.T
    return crop_img, crop_sensor, psf


def create_non_binary_mask_for_lensless():
    # linear interpolation matrix
    def generateInterpMatrix(depthList, locSensor, locMask):
        numDepth = depthList.size
        interpMatrix = np.zeros([numSensorPix, numMaskPix, numDepth])
        for di in np.arange(numDepth):
            locInterp = depthList[di] * locSensor
            hi = np.minimum(len(locMask) - 1, np.searchsorted(locMask, locInterp, 'right'))
            lo = np.maximum(0, hi - 1)
            # Here we modify the weights to be non-binary (smooth interpolation)
            interpMatrix[np.arange(len(lo)), lo, di] = 1 - (locInterp - locMask[lo]) / unitMask
            interpMatrix[np.arange(len(hi)), hi, di] = 1 - (locMask[hi] - locInterp) / unitMask

            # Smoothen the edges for the interpolation
            interpMatrix[np.arange(len(lo)), lo, di] = np.clip(interpMatrix[np.arange(len(lo)), lo, di], 0, 1)
            interpMatrix[np.arange(len(hi)), hi, di] = np.clip(interpMatrix[np.arange(len(hi)), hi, di], 0, 1)
            # Handling values outside the mask range
            rowsCast = np.where(np.logical_or(locInterp < locMask[0], locInterp > locMask[-1]))
            interpMatrix[rowsCast, :, di] = 0
        return interpMatrix

    # ------------------------------------------------------------------------------
    # Create mask pattern
    maskVec = max_len_seq(int(np.log2(numMaskPix + 1)))[0].reshape(numMaskPix, 1)
    maskPattern = maskVec @ maskVec.T

    # Generate interpolation matrices for multiple depths
    interpMatrix = generateInterpMatrix(depthList, locSensor, locMask)[:, :, 0]

    # Now the PSF will be non-binary
    psf = interpMatrix @ maskPattern @ interpMatrix.T

    return crop_img, crop_sensor, psf


def create_gaussian_weighted_psf():
    numSensorPix = 128
    numMaskPix = 128

    # Gaussian-weighted interpolation matrix
    def generateGaussianInterpMatrix(depthList, locSensor, locMask, numSensorPix, numMaskPix, sigma=0.5):
        numDepth = depthList.size
        interpMatrix = np.zeros([numSensorPix, numMaskPix, numDepth])

        for di in np.arange(numDepth):
            locInterp = depthList[di] * locSensor
            hi = np.minimum(len(locMask) - 1, np.searchsorted(locMask, locInterp, 'right'))
            lo = np.maximum(0, hi - 1)

            # Ensure indices stay within bounds
            lo = np.clip(lo, 0, len(locMask) - 1)
            hi = np.clip(hi, 0, len(locMask) - 1)

            valid_indices = np.arange(min(len(lo), numSensorPix))

            interpMatrix[valid_indices, lo[valid_indices], di] = 1 - (
                    locInterp[valid_indices] - locMask[lo[valid_indices]]) / unitMask
            interpMatrix[valid_indices, hi[valid_indices], di] = 1 - (
                    locMask[hi[valid_indices]] - locInterp[valid_indices]) / unitMask

            # Smoothen the edges for the interpolation
            interpMatrix[valid_indices, lo[valid_indices], di] = np.clip(
                interpMatrix[valid_indices, lo[valid_indices], di], 0, 1)
            interpMatrix[valid_indices, hi[valid_indices], di] = np.clip(
                interpMatrix[valid_indices, hi[valid_indices], di], 0, 1)

            # Handling values outside the mask range
            rowsCast = np.where(np.logical_or(locInterp < locMask[0], locInterp > locMask[-1]))
            interpMatrix[rowsCast, :, di] = 0

        return interpMatrix

    # Create a fixed but different mask pattern using a deterministic random seed
    np.random.seed(42)  # Ensures the pattern is different but fixed for each run
    maskPattern = np.random.randint(0, 2, (numMaskPix, numMaskPix))

    # Introduce variations in at least 900 locations
    random_indices = np.random.choice(numMaskPix * numMaskPix, 900, replace=False)
    maskPattern.flat[random_indices] = 1 - maskPattern.flat[random_indices]

    # Generate interpolation matrices for multiple depths
    interpMatrix = generateGaussianInterpMatrix(depthList, locSensor, locMask, numSensorPix, numMaskPix)[:, :, 0]

    # Apply transformation to create the new PSF
    psf = interpMatrix @ maskPattern @ interpMatrix.T

    return crop_img, crop_sensor, psf


def create_mask_for_lensless_second_version():
    unitMask = 20

    # Gaussian-weighted interpolation matrix
    def generateGaussianInterpMatrix(depthList, locSensor, locMask, numSensorPix, numMaskPix, sigma=0.5):
        numDepth = depthList.size
        interpMatrix = np.zeros([numSensorPix, numMaskPix, numDepth])

        for di in np.arange(numDepth):
            locInterp = depthList[di] * locSensor
            hi = np.minimum(len(locMask) - 1, np.searchsorted(locMask, locInterp, 'right'))
            lo = np.maximum(0, hi - 1)

            # Ensure indices stay within bounds
            lo = np.clip(lo, 0, len(locMask) - 1)
            hi = np.clip(hi, 0, len(locMask) - 1)

            valid_indices = np.arange(min(len(lo), numSensorPix))

            interpMatrix[valid_indices, lo[valid_indices], di] = 1 - (
                    locInterp[valid_indices] - locMask[lo[valid_indices]]) / unitMask
            interpMatrix[valid_indices, hi[valid_indices], di] = 1 - (
                    locMask[hi[valid_indices]] - locInterp[valid_indices]) / unitMask

            # Smoothen the edges for the interpolation
            interpMatrix[valid_indices, lo[valid_indices], di] = np.clip(
                interpMatrix[valid_indices, lo[valid_indices], di], 0, 1)
            interpMatrix[valid_indices, hi[valid_indices], di] = np.clip(
                interpMatrix[valid_indices, hi[valid_indices], di], 0, 1)

            # Handling values outside the mask range
            rowsCast = np.where(np.logical_or(locInterp < locMask[0], locInterp > locMask[-1]))
            interpMatrix[rowsCast, :, di] = 0

        return interpMatrix

    # Create a fixed but different mask pattern using a deterministic random seed
    np.random.seed(42)  # Ensures the pattern is different but fixed for each run
    maskPattern = np.random.randint(0, 2, (numMaskPix, numMaskPix))

    # Introduce variations in at least 900 locations
    random_indices = np.random.choice(numMaskPix * numMaskPix, 900, replace=False)
    maskPattern.flat[random_indices] = 1 - maskPattern.flat[random_indices]

    # Generate interpolation matrices for multiple depths
    interpMatrix = generateGaussianInterpMatrix(depthList, locSensor, locMask, numSensorPix, numMaskPix)[:, :, 0]

    # Apply transformation to create the new PSF
    psf = interpMatrix @ maskPattern @ interpMatrix.T

    return crop_img, crop_sensor, psf


def convert_image_to_lensless(image):
    # This returns an image with noise and lensless transformation
    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    image = image.resize((numScenePix, numScenePix)).convert("RGB")
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.double) / 255
    img_fft = np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])
    y_fft = psf_fft * img_fft
    y = crop_sensor(np.fft.ifft2(y_fft, axes=[1, 2]).real)
    y_im = y
    # Normalizing the image so that image disk writing makes little difference
    y_im -= np.amin(y_im, axis=(1, 2))[:, None, None]
    y_im /= np.amax(y_im, axis=(1, 2))[:, None, None]
    y_im = 255 * y_im
    y_im = y_im.transpose(1, 2, 0).astype(np.uint8)
    return y_im


def reconstruct_an_image_different_binary_pattern(image):
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.uint8)
    crop_img, crop_sensor, psf = create_mask_for_lensless_second_version()
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    lambda_snr = np.sqrt(std)
    xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / (
                np.abs(psf_fft) ** 2 + lambda_snr)
    xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))
    all_zero = not np.any(xhat)
    if not all_zero:
        xhat -= np.amin(xhat, axis=(1, 2))[:, None, None]
        xhat /= np.amax(xhat, axis=(1, 2))[:, None, None]
    xhat = xhat * 255
    xhat = xhat.transpose(1, 2, 0)
    return xhat


import numpy as np


def pad_psf_to_match_image(psf, image_size):
    """
    Pads the PSF to match the image size.

    :param psf: Input PSF (Point Spread Function) as NumPy array
    :param image_size: Tuple (H, W) of the target image
    :return: Padded PSF
    """
    h, w = image_size  # Target size
    ph, pw = psf.shape  # PSF size

    # Create zero-padded PSF with same center alignment
    pad_h = (h - ph) // 2
    pad_w = (w - pw) // 2

    psf_padded = np.pad(psf, ((pad_h, h - ph - pad_h), (pad_w, w - pw - pad_w)), mode='constant', constant_values=0)
    return psf_padded


def apply_low_pass_filter(psf_fft, image_size):
    """
    Apply an adaptive Gaussian low-pass filter in the frequency domain.

    :param psf_fft: FFT of the PSF
    :param image_size: Tuple (H, W) of the image
    :return: Filtered PSF in frequency domain
    """
    h, w = image_size
    center = (h // 2, w // 2)

    # Dynamically set sigma based on image size (prevents over-smoothing)
    sigma = max(h, w) // 50  # Adapt to image resolution

    # Create Gaussian filter in the frequency domain
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    gaussian_filter = np.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / (2 * sigma ** 2))

    return psf_fft * gaussian_filter


import numpy as np

def reconstruct_an_image_remove_checker(image):
    image = np.array(image)
    # --- minimal change: use float32 for FFT math ---
    image = image.transpose(2, 0, 1).astype(np.float32)   # was uint8

    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1

    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])

    # --- minimal change: epsilon in denom to avoid /0 ---
    lambda_snr = float(np.sqrt(std))
    eps = 1e-8
    denom = (np.abs(psf_fft) ** 2) + max(lambda_snr, eps)

    xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / denom

    # ✅ Minimal anti-checkerboard / anti-ringing filter (fast, no noticeable blur)
    fy = np.fft.fftfreq(fullLength)[:, None]
    fx = np.fft.fftfreq(fullLength)[None, :]
    freq_mag = np.sqrt(fx*fx + fy*fy)
    xhat_fft *= np.exp(- (freq_mag / 0.4)**4)  # Tweaked cutoff 0.4 → balanced (lower=stronger)

    xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))

    # --- minimal change: safe per-channel normalize ---
    all_zero = not np.any(xhat)
    if not all_zero:
        ch_min = np.amin(xhat, axis=(1, 2), keepdims=True)
        ch_max = np.amax(xhat, axis=(1, 2), keepdims=True)
        span = np.maximum(ch_max - ch_min, eps)
        xhat = (xhat - ch_min) / span

    xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)

    xhat = xhat * 255.0
    xhat = xhat.transpose(1, 2, 0).astype(np.uint8)
    return xhat


def reconstruct_an_image(image):
    image = np.array(image)
    # --- minimal change: use float32 for FFT math ---
    image = image.transpose(2, 0, 1).astype(np.float32)   # was uint8

    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1

    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])

    # --- minimal change: epsilon in denom to avoid /0 ---
    lambda_snr = float(np.sqrt(std))
    eps = 1e-8
    denom = (np.abs(psf_fft) ** 2) + max(lambda_snr, eps)

    xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / denom
    xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))

    # --- minimal change: safe per-channel normalize ---
    all_zero = not np.any(xhat)
    if not all_zero:
        # per-channel min/max with keepdims
        ch_min = np.amin(xhat, axis=(1, 2), keepdims=True)
        ch_max = np.amax(xhat, axis=(1, 2), keepdims=True)
        span = np.maximum(ch_max - ch_min, eps)
        xhat = (xhat - ch_min) / span

    # --- minimal change: scrub NaN/Inf just in case ---
    xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)

    xhat = xhat * 255.0
    xhat = xhat.transpose(1, 2, 0).astype(np.uint8)
    return xhat


# def reconstruct_an_image(image):
#     image = np.array(image)
#     image = image.transpose(2, 0, 1).astype(np.uint8)
#     crop_img, crop_sensor, psf = create_mask_for_lensless()
#     fullLength = numSensorPix + numScenePix - 1
#     psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
#     lambda_snr = np.sqrt(std)
#     xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / (
#                 np.abs(psf_fft) ** 2 + lambda_snr)
#     xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))
#     all_zero = not np.any(xhat)
#     if not all_zero:
#         xhat -= np.amin(xhat, axis=(1, 2))[:, None, None]
#         xhat /= np.amax(xhat, axis=(1, 2))[:, None, None]
#     xhat = xhat * 255
#     xhat = xhat.transpose(1, 2, 0)
#     return xhat


from scipy.ndimage import gaussian_filter


def estimate_noise(image):
    """
    Estimate noise level using Laplacian variance.
    """
    image = np.array(image)
    if image.ndim == 3 and image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.dtype != np.uint8:
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    return np.var(cv2.Laplacian(image, cv2.CV_64F))


def pad_psf(psf, target_size):
    """
    Pads the PSF to match the image size before performing FFT operations.
    """
    h, w = target_size
    ph, pw = psf.shape
    pad_h = (h - ph) // 2
    pad_w = (w - pw) // 2
    return np.pad(psf, ((pad_h, h - ph - pad_h), (pad_w, w - pw - pad_w)), mode='constant')


def safe_normalize(xhat):
    """
    Normalizes image safely by avoiding division by zero.
    """
    min_val = np.amin(xhat, axis=(1, 2), keepdims=True)
    max_val = np.amax(xhat, axis=(1, 2), keepdims=True)

    # 🔥 Avoid division by zero
    max_val[max_val == 0] = 1

    return (xhat - min_val) / max_val


def wiener_filter(psf_fft, image_fft, reg_factor=0.01):
    """
    Applies Wiener filtering in the frequency domain.
    """
    psf_fft_conj = np.conjugate(psf_fft)
    power_spectrum = np.abs(psf_fft) ** 2

    return (psf_fft_conj * image_fft) / (power_spectrum + reg_factor + 1e-8)  # 🔥 Add small epsilon


import numpy as np

import numpy as np


def reconstruct_an_image_fixed(image, sigma=100, lambda_scale=1):
    image = np.array(image).transpose(2, 0, 1).astype(np.float32)

    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1

    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])

    # 🔥 Frequency-domain Gaussian Filtering (reduces ringing/artifacts)
    h, w = psf_fft.shape
    center_x, center_y = h // 2, w // 2
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    gaussian_filter = np.exp(-((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * sigma ** 2))
    psf_fft_filtered = psf_fft * gaussian_filter

    lambda_snr = np.sqrt(std) * lambda_scale

    image_fft = np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])
    xhat_fft = (np.conjugate(psf_fft_filtered) * image_fft) / (np.abs(psf_fft_filtered) ** 2 + lambda_snr)

    xhat_ifft = np.fft.ifft2(xhat_fft, axes=[1, 2]).real
    xhat_shifted = np.fft.fftshift(xhat_ifft, axes=[1, 2])
    xhat = crop_img(xhat_shifted)

    if np.any(xhat):
        xhat -= np.min(xhat, axis=(1, 2), keepdims=True)
        xhat /= (np.max(xhat, axis=(1, 2), keepdims=True) + 1e-6)

    xhat = (xhat * 255).astype(np.uint8).transpose(1, 2, 0)
    return xhat


from PIL import Image

def partial_reconstruct_tensor_rev_V4(input_tensor):
    """
    V4: float32-safe path with range fix for Rnet outputs.
    - Maps [-1,1] -> [0,1] once at the start.
    - Pads 64->128 and runs FFT recon entirely in float32.
    - Applies your original normalization + fftshift.
    - Converts to uint8 only at the very end (for visualization/return).

    Expects: input_tensor (B, C=3, 64, 64), from Rnet.
    Returns: (B, C=3, 128, 128) in [0,1] as torch.float32.
    """
    outs = []
    eps = 1e-8
    with torch.no_grad():
        for img_tensor in input_tensor:
            # ---- Range fix: [-1,1] -> [0,1] (stay float32) ----
            img01 = img_tensor.clamp(-1.0, 1.0).mul(0.5).add(0.5)        # [0,1], CHW
            img_hwc = img01.detach().cpu().float().numpy().transpose(1, 2, 0)  # HWC float32

            # ---- Pad 64 -> 128 (centered), keep float32 ----
            assert img_hwc.shape[:2] == (64, 64), "Input must be 64×64."
            padded = np.zeros((128, 128, img_hwc.shape[2]), dtype=np.float32)
            h_offset = w_offset = 32
            padded[h_offset:h_offset+64, w_offset:w_offset+64, :] = img_hwc

            # ---- Reconstruction math (your logic, inlined, kept float32) ----
            img_f = padded.transpose(2, 0, 1).astype(np.float32)  # C,H,W in [0,1]

            crop_img, crop_sensor, psf = create_mask_for_lensless()
            fullLength = numSensorPix + numScenePix - 1

            psf_fft = np.fft.fft2(psf.astype(np.float32), s=[fullLength, fullLength])

            lambda_snr = float(np.sqrt(std))
            denom = (np.abs(psf_fft) ** 2) + max(lambda_snr, eps)

            xhat_fft = (np.conjugate(psf_fft) *
                        np.fft.fft2(img_f, s=[fullLength, fullLength], axes=[1, 2])) / denom
            xhat = np.fft.ifft2(xhat_fft, axes=[1, 2]).real
            xhat = np.fft.fftshift(xhat, axes=[1, 2])  # preserve your original shift
            xhat = crop_img(xhat)

            # ---- Per-channel normalize to [0,1] (your logic) ----
            if np.any(xhat):
                ch_min = np.amin(xhat, axis=(1, 2), keepdims=True)
                ch_max = np.amax(xhat, axis=(1, 2), keepdims=True)
                span = np.maximum(ch_max - ch_min, eps)
                xhat = (xhat - ch_min) / span

            xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)

            # ---- Only now convert for return: [0,1] torch float ----
            rec_chw01 = torch.from_numpy(xhat.transpose(1, 2, 0)).permute(2, 0, 1).contiguous().float()
            rec_chw01 = rec_chw01.clamp(0.0, 1.0)
            outs.append(rec_chw01)

    return torch.stack(outs)


def partial_reconstruct_tensor_rev_v3(input_tensor):
    """
    Combined version with range fix for Rnet outputs:
      - Map [-1,1] → [0,1] before any uint8 conversion.
      - Then keep your original pad → FFT recon → normalize → uint8 → tensor flow.
    """
    image_array = []
    with torch.no_grad():
        for img_tensor in input_tensor:
            # ---- range fix for Rnet outputs ([-1,1] -> [0,1]) ----
            img01 = img_tensor.clamp(-1.0, 1.0).mul(0.5).add(0.5)  # now in [0,1]

            # ---- to uint8 HWC (as before) ----
            img_np = (img01.cpu().numpy().transpose(1, 2, 0) * 255.0)
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)

            # ---- pad 64 -> 128 (centered), same as pad_64_to_128 ----
            assert img_np.shape[:2] == (64, 64), "Input must be 64×64."
            padded = np.zeros((128, 128, 3), dtype=np.uint8)
            h_offset = w_offset = 32
            padded[h_offset:h_offset+64, w_offset:w_offset+64] = img_np

            # optional PIL hop (to mirror your original flow)
            pil_img = Image.fromarray(padded, 'RGB')
            image = np.array(pil_img)

            # ---- reconstruct_an_image (inlined; unchanged logic) ----
            img_f = image.transpose(2, 0, 1).astype(np.float32)   # C,H,W

            crop_img, crop_sensor, psf = create_mask_for_lensless()
            fullLength = numSensorPix + numScenePix - 1

            psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])

            lambda_snr = float(np.sqrt(std))
            eps = 1e-8
            denom = (np.abs(psf_fft) ** 2) + max(lambda_snr, eps)

            xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(img_f, s=[fullLength, fullLength], axes=[1, 2])) / denom
            xhat = np.fft.ifft2(xhat_fft, axes=[1, 2]).real
            xhat = np.fft.fftshift(xhat, axes=[1, 2])  # keep as in your original
            xhat = crop_img(xhat)

            all_zero = not np.any(xhat)
            if not all_zero:
                ch_min = np.amin(xhat, axis=(1, 2), keepdims=True)
                ch_max = np.amax(xhat, axis=(1, 2), keepdims=True)
                span = np.maximum(ch_max - ch_min, eps)
                xhat = (xhat - ch_min) / span

            xhat = np.nan_to_num(xhat, nan=0.0, posinf=1.0, neginf=0.0)
            xhat = (xhat * 255.0).transpose(1, 2, 0).astype(np.uint8)

            # ---- back to torch CHW in [0,1] (as before) ----
            rec_tensor = torch.from_numpy(xhat.transpose(2, 0, 1).astype(np.float32)) / 255.0
            rec_tensor = rec_tensor.clamp(0.0, 1.0)
            image_array.append(rec_tensor)

    return torch.stack(image_array)

def reconstruct_individual_image_tensor(image):
    with torch.no_grad():
        data = image.numpy()
        image_c = np.array(data)
        print(image_c.shape)
        image_c = image_c.transpose(1, 2, 0)
        image_c = reconstruct_an_image(image_c)
    return image_c


def reconstruct_individual_image(image):
    with torch.no_grad():
        image_c = np.array(image)
        image_c = Image.fromarray(image_c, "RGB")
        image_c.save("this_is_input.png")
        image_c = reconstruct_an_image(image_c)
    return image_c


def reconstruct_tensor(input_tensor):
    image_array = []
    with torch.no_grad():
        for images in input_tensor.cpu().numpy():
            image_c = np.array(images)
            image_c = image_c.transpose(1, 2, 0)
            rec = reconstruct_an_image(image_c)
            image_array.append(rec.transpose(2, 0, 1))
        data = np.array(image_array)
    return data


def reconstruct_tensor_rev(input_tensor):
    image_array = []
    with torch.no_grad():
        for img_tensor in input_tensor:
            # Convert tensor to uint8 image
            img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            # Apply reconstruction steps
            pil_img = Image.fromarray(img_np)
            rec_img = reconstruct_an_image(pil_img)
            # Back to tensor, normalized to [0, 1]
            rec_tensor = torch.from_numpy(rec_img.transpose(2, 0, 1).astype(np.float32)) / 255.0
            rec_tensor = rec_tensor.clamp(0.0, 1.0)  # Ensure valid range
            image_array.append(rec_tensor)
    return torch.stack(image_array)


def partial_reconstruct_tensor_rev_different_psf(input_tensor):
    image_array = []
    with torch.no_grad():
        for images in input_tensor.cpu().numpy():
            image_c = np.array(images)
            image_c = image_c.transpose(1, 2, 0)
            image_c = Image.fromarray((image_c * 255).astype(np.uint8))
            # image_c = make_outer_black(image_c, center_size=(80, 80))
            # gausian_filter = smooth_image_gausian(image_c)
            rec = reconstruct_an_image_different_binary_pattern(image_c)
            image_array.append(rec.transpose(2, 0, 1))
    return torch.from_numpy(np.array(image_array).astype(np.uint8))


def combined_denoise(image, gaussian_radius=1, bilateral_params=(2, 50, 50)):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    smoothed_pil = image.filter(ImageFilter.GaussianBlur(radius=gaussian_radius))
    smoothed_cv = np.array(smoothed_pil)
    smoothed_cv = cv2.cvtColor(smoothed_cv, cv2.COLOR_RGB2BGR)
    d, sigma_color, sigma_space = bilateral_params
    denoised_image = cv2.bilateralFilter(smoothed_cv, d, sigma_color, sigma_space)
    return denoised_image


def smooth_image_gausian(image):
    return image.filter(ImageFilter.GaussianBlur(radius=2))


def pad_64_to_128(image_64):
    """
    Takes a 64×64 PIL image and returns a 128×128 image
    with the original image centered and zero-padded around.
    """
    image_array = np.array(image_64, dtype=np.uint8)
    assert image_array.shape[:2] == (64, 64), "Input must be 64×64."

    # create zeros (black) 128×128
    padded = np.zeros((128, 128, 3), dtype=np.uint8)

    # compute center placement (32px offset in both dims)
    h_offset = w_offset = 32
    padded[h_offset:h_offset+64, w_offset:w_offset+64] = image_array

    return Image.fromarray(padded, 'RGB')

def make_outer_black(image, center_size=(80, 80)):
    image_array = np.array(image, dtype=np.uint8)
    height, width, channels = image_array.shape

    mask = np.zeros((height, width), dtype=np.float32)
    center_h_start = (height - center_size[0]) // 2
    center_w_start = (width - center_size[1]) // 2
    center_h_end = center_h_start + center_size[0]
    center_w_end = center_w_start + center_size[1]

    mask[center_h_start:center_h_end, center_w_start:center_w_end] = 1.0
    mask = cv2.GaussianBlur(mask, (21, 21), sigmaX=10)
    mask = np.expand_dims(mask, axis=-1)

    blended_image = (image_array * mask).astype(np.uint8)
    return Image.fromarray(blended_image, 'RGB')


# def adaptive_blur(image, center_size=(80, 80), blur_size=(80, 80)):
#     # Convert image to numpy array
#     image_array = np.array(image, dtype=np.uint8)
#
#     # Get image dimensions
#     height, width, channels = image_array.shape
#
#     # Define the center region for black setting and blur
#     center_h_start = (height - center_size[0]) // 2
#     center_w_start = (width - center_size[1]) // 2
#     center_h_end = center_h_start + center_size[0]
#     center_w_end = center_w_start + center_size[1]
#
#     # Set the outer region to black
#     image_array[:center_h_start, :, :] = 0
#     image_array[center_h_end:, :, :] = 0
#     image_array[:, :center_w_start, :] = 0
#     image_array[:, center_w_end:, :] = 0
#
#     # Define the inner blur region
#     blur_h_start = (height - blur_size[0]) // 2
#     blur_w_start = (width - blur_size[1]) // 2
#     blur_h_end = blur_h_start + blur_size[0]
#     blur_w_end = blur_w_start + blur_size[1]
#
#     # Extract inner region to apply adaptive blur
#     inner_region = image_array[blur_h_start:blur_h_end, blur_w_start:blur_w_end]
#
#     # Calculate noise level in each region using variance
#     noise_level = cv2.Laplacian(inner_region, cv2.CV_64F).var()
#
#     # Define blur strength based on noise level (higher noise -> stronger blur)
#     if noise_level > 0:
#         blur_strength = 10
#     elif noise_level > 50:
#         blur_strength = 6
#     else:
#         blur_strength = 2
#
#     # Apply Gaussian Blur with adaptive strength
#     blurred_inner_region = cv2.GaussianBlur(inner_region, (blur_strength * 2 + 1, blur_strength * 2 + 1), sigmaX=blur_strength)
#
#     # Place blurred region back into image
#     image_array[blur_h_start:blur_h_end, blur_w_start:blur_w_end] = blurred_inner_region
#
#     # Gradient blending mask
#     mask = np.zeros((height, width), dtype=np.float32)
#     mask[blur_h_start:blur_h_end, blur_w_start:blur_w_end] = 1.0
#     mask = cv2.GaussianBlur(mask, (21, 21), sigmaX=10)
#
#     # Expand mask to have the same number of channels as the image
#     mask = np.expand_dims(mask, axis=-1)
#
#     # Blend the original and blurred images using the mask
#     blended_image = (image_array * (1 - mask) + image_array * mask).astype(np.uint8)
#
#     # Convert back to PIL image and apply additional Gaussian blur to the whole image
#     pil_image = Image.fromarray(blended_image)
#     return pil_image.filter(ImageFilter.GaussianBlur(radius=3))

def visulize_the_psf():
    np.set_printoptions(threshold=np.inf)

    _, _, psf_version_0 = create_mask_for_lensless()
    _, _, psf_version_1 = create_mask_for_lensless()
    _, _, psf_version_2 = create_mask_for_lensless_second_version()

    print(psf_version_0)

    # Plot both PSF images
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(psf_version_1, cmap='gray')
    axes[0].set_title("PSF - Version 1")
    axes[0].axis('off')

    axes[1].imshow(psf_version_2, cmap='gray')
    axes[1].set_title("PSF - Version 2")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()

    # Calculate pixel differences between the two PSFs
    diff_psf = np.abs(psf_version_1 - psf_version_2)
    num_different_pixels = np.sum(diff_psf > 1e-6)  # Count the number of pixels where the difference is significant

    print(f"Number of different pixels: {num_different_pixels}")


# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     from PIL import Image
#     import torchvision.transforms as T
#
#     pil_image = Image.open("ground_truth.png").convert("RGB").resize((64, 64))
#     transform = T.ToTensor()
#     dummy = transform(pil_image).unsqueeze(0)  # Batch dimension
#
#     lensless = convert_into_lensless(dummy)
#     rec = partial_reconstruct_tensor_rev(lensless)
#
#     def to_np(t):
#         t = t.detach().cpu().numpy()
#         t = t.transpose(1, 2, 0)
#         return t
#
#     plt.figure(figsize=(8, 3))
#     plt.subplot(1, 3, 1)
#     plt.imshow(to_np(dummy[0]))
#     plt.title("Original")
#     plt.axis('off')
#
#     plt.subplot(1, 3, 2)
#     plt.imshow(to_np(lensless[0]))
#     plt.title("Lensless")
#     plt.axis('off')
#
#     plt.subplot(1, 3, 3)
#     plt.imshow(to_np(rec[0]))
#     plt.title("Partial Reconstruct")
#     plt.axis('off')
#
#     plt.tight_layout()
#     plt.show()


# def convert_into_lensless(input_tensor):
#     image_array = []
#     with torch.no_grad():
#         for images in input_tensor.detach().cpu().numpy():
#             image = images.transpose(1, 2, 0)
#             pil_image = Image.fromarray((image * 255).astype(np.uint8))
#             lensless_np = convert_image_to_lensless(pil_image)
#             lensless_np = lensless_np.astype(np.float32) / 255.0
#             lensless_np = make_outer_black(lensless_np, center_size=(64, 64))
#             image_array.append(lensless_np.transpose(2, 0, 1))
#     return torch.from_numpy(np.array(image_array)).float()


def convert_into_lensless(input_tensor, center_size=(64, 64)):
    image_array = []
    with torch.no_grad():
        for images in input_tensor.detach().cpu().numpy():
            # Convert tensor to HxWxC uint8 image
            image = images.transpose(1, 2, 0)
            image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(image)

            # Get lensless version (NO resizing)
            lensless_np = convert_image_to_lensless(pil_image)  # HxWxC, uint8
            lensless_np = lensless_np.astype(np.float32) / 255.0  # Normalize to [0,1]

            # ✅ Extract ONLY the center 64×64 region
            lensless_h, lensless_w, _ = lensless_np.shape
            ch, cw = center_size
            start_h = (lensless_h - ch) // 2
            start_w = (lensless_w - cw) // 2
            center_patch = lensless_np[start_h:start_h + ch, start_w:start_w + cw, :]  # [64, 64, 3]
            image_array.append(center_patch.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(image_array)).float()

def _maybe_to_01(x: torch.Tensor) -> torch.Tensor:
    """Auto-map to [0,1] if values look like tanh output."""
    # Heuristic: if min<-0.05 or max>1.05, assume [-1,1]
    if (x.min().item() < -0.05) or (x.max().item() > 1.05):
        x = (x.clamp(-1, 1) + 1.0) * 0.5
    return x.clamp(0.0, 1.0)

def _pad_center_rgb_64_to_128(rgb01: np.ndarray) -> np.ndarray:
    """
    rgb01: (64,64,3) float32 in [0,1]
    return: (128,128,3) float32 in [0,1], centered
    """
    assert rgb01.shape == (64, 64, 3)
    canvas = np.zeros((128, 128, 3), dtype=np.float32)
    canvas[32:96, 32:96, :] = rgb01
    return canvas

def partial_reconstruct_tensor_rev_updated(rev_secret: torch.Tensor) -> torch.Tensor:
    """
    rev_secret: (B,3,64,64)  (either [-1,1] from tanh or [0,1])
    returns    : (B,3,128,128) float in [0,1]
    """
    assert rev_secret.dim() == 4 and rev_secret.size(1) == 3, \
        f"Expected (B,3,64,64), got {tuple(rev_secret.shape)}"
    B, _, H, W = rev_secret.shape
    assert (H, W) == (64, 64), f"Expected 64x64, got {(H,W)}"

    dev = rev_secret.device
    out = []

    with torch.no_grad():
        x01 = _maybe_to_01(rev_secret)  # (B,3,64,64) in [0,1]
        x01_np = x01.detach().cpu().numpy().astype(np.float32)  # to numpy

        for i in range(B):
            rgb64 = np.transpose(x01_np[i], (1, 2, 0))        # (64,64,3) HWC
            img128 = _pad_center_rgb_64_to_128(rgb64)         # (128,128,3) float [0,1]

            # Your recon expects HWC3 and already casts to float32, so pass float in [0,1]:
            rec = reconstruct_an_image_remove_checker(img128)                 # returns HWC (uint8 or float)

            # Back to torch CHW [0,1]
            if rec.ndim == 2:
                rec = np.stack([rec, rec, rec], axis=-1)
            elif rec.ndim == 3 and rec.shape[-1] == 1:
                rec = np.repeat(rec, 3, axis=-1)
            # else assume (H,W,3)

            rec_f = rec.astype(np.float32)
            if rec_f.max() > 1.5:   # likely uint8
                rec_f = rec_f / 255.0
            rec_f = np.clip(rec_f, 0.0, 1.0)
            out.append(torch.from_numpy(rec_f).permute(2, 0, 1))  # (3,128,128)

    return torch.stack(out, dim=0).to(dev)



def partial_reconstruct_tensor_rev(input_tensor):
    image_array = []
    with torch.no_grad():
        for img_tensor in input_tensor:
            # Convert tensor to uint8 image
            img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            # Apply reconstruction steps
            pil_img = Image.fromarray(img_np)
            pil_img = pad_64_to_128(pil_img)
            # smoothed = smooth_image_gausian(pil_img)
            rec_img = reconstruct_an_image(pil_img)
            # Back to tensor, normalized to [0, 1]
            rec_tensor = torch.from_numpy(rec_img.transpose(2, 0, 1).astype(np.float32)) / 255.0
            rec_tensor = rec_tensor.clamp(0.0, 1.0)  # Ensure valid range
            image_array.append(rec_tensor)
    return torch.stack(image_array)


def partial_reconstruct_tensor_rev_two(input_tensor):
    image_array = []
    with torch.no_grad():
        for img_tensor in input_tensor:
            img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            pil_img = make_outer_black(pil_img, center_size=(64, 64))
            smoothed = smooth_image_gausian(pil_img)
            rec_img = reconstruct_an_image(smoothed)
            rec_tensor = torch.from_numpy(rec_img.transpose(2, 0, 1).astype(np.uint8))
            image_array.append(rec_tensor)
    return torch.stack(image_array)


# ------------ TEST CODE ------------
# if __name__ == "__main__":
#     import matplotlib.pyplot as plt
#     from PIL import Image
#     import torchvision.transforms as T
#
#     pil_image = Image.open("ground_truth.png").convert("RGB").resize((64, 64))
#     transform = T.ToTensor()
#     dummy = transform(pil_image).unsqueeze(0)  # Batch dimension
#
#     lensless = convert_into_lensless(dummy)
#     rec = partial_reconstruct_tensor_rev(lensless)
#
#     def to_np(t):
#         t = t.detach().cpu().numpy()
#         t = t.transpose(1, 2, 0)
#         return t
#
#     plt.figure(figsize=(8, 3))
#     plt.subplot(1, 3, 1)
#     plt.imshow(to_np(dummy[0]))
#     plt.title("Original")
#     plt.axis('off')
#
#     plt.subplot(1, 3, 2)
#     plt.imshow(to_np(lensless[0]))
#     plt.title("Lensless")
#     plt.axis('off')
#
#     plt.subplot(1, 3, 3)
#     plt.imshow(to_np(rec[0]))
#     plt.title("Partial Reconstruct")
#     plt.axis('off')
#
#     plt.tight_layout()
#     plt.show()

if __name__ == '__main__':
    raw_image = Image.open("../gt_epoch0_batch0_idx0.png")
    lensless_image = convert_image_to_lensless(raw_image)
    lensless_image = Image.fromarray(lensless_image)
    lensless_image.save("lensless_image.png")

    #
    #
    # image_c = np.array(validation_image).astype(np.float32)  # Keep as float32 for FFT
    # # image_c = smooth_image_gausian(Image.fromarray(image_c.astype(np.uint8)))  # Keep smooth in correct dtype
    # image_c = make_outer_black(image_c, center_size=(32, 32))
    #
    # # Reconstruct
    # rec = reconstruct_an_image(image_c)
    #
    # # ✅ Clip properly without multiplying again
    # rec = np.clip(rec, 0, 255).astype(np.uint8)
    #
    # # Save
    # rec_image_pil = Image.fromarray(rec)
    # rec_image_pil.save("reconstructed_image.png")
