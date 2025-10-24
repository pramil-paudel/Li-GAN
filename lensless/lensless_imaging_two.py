'''
Created by Pramil Paudel for the development of the project where we are checking efficiency
of the Lensless camera images in the form of Image Steganography.
'''
import cv2
import numpy as np
import torch
from PIL import Image
from scipy.signal import max_len_seq

# Lensless Camera setting
# ------------------------------------------------------------------------------
# unit all in um

numScenePix = 64
numMaskPix = 63
unitMask = 5
numSensorPix = 128
unitSensor = 15
d = 40000  # sensor to mask distance
midScenePix = int(np.floor(numScenePix / 2))
midSensorPix = int(np.floor(numSensorPix / 2)) - 1
# helper functions
z2a = lambda z: (1 - d / z)
a2z = lambda a: d / (1 - a)
crop_sensor = lambda x: x[:, midScenePix: midScenePix + numSensorPix, midScenePix:midSensorPix + numSensorPix]
crop_img = lambda x: x[:, midSensorPix: midSensorPix + numScenePix, midSensorPix: midSensorPix + numScenePix]
# create a list of predefined depth planes
depthList = z2a(np.array([100000e4]))  # 50cm away   (100000:1km, 50000:500m, 100:1m)
# define functions for interpolation
locSensor = np.linspace(-numSensorPix * unitSensor / 2 + unitSensor / 2, numSensorPix * unitSensor / 2 - unitSensor / 2,
                        numSensorPix)
locMask = np.linspace(-numMaskPix * unitMask / 2 + unitMask / 2, numMaskPix * unitMask / 2 - unitMask / 2, numMaskPix)
std = 0.02


def create_mask_for_lensless(adaptive_smoothing=False):
    # linear interpolation matrix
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

    # create mask pattern
    maskVec = max_len_seq(int(np.log2(numMaskPix + 1)))[0].reshape(numMaskPix, 1)
    maskPattern = maskVec @ maskVec.T

    # generate interpolation matrices for multiple depths
    interpMatrix = generateInterpMatrix(depthList, locSensor, locMask)[:, :, 0]
    psf = interpMatrix @ maskPattern @ interpMatrix.T

    # Apply adaptive smoothing to PSF if needed
    if adaptive_smoothing:
        kernel_size = (5, 5)  # The larger the kernel, the more smoothing is applied
        sigma = 1.5           # Standard deviation for the Gaussian kernel
        psf = cv2.GaussianBlur(psf, kernel_size, sigma)

    return crop_img, crop_sensor, psf


def convert_image_to_lensless(image):
    # This returns an image with noise and lensless transformation
    crop_img, crop_sensor, psf = create_mask_for_lensless(adaptive_smoothing=True)
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    noise = np.random.normal(loc=0, scale=std, size=(numSensorPix, numSensorPix))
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


def multi_scale_reconstruct(image, scales=[1, 0.5, 0.25]):
    reconstructed_images = []
    for scale in scales:
        # Resize image for each scale
        scaled_image = image.resize((int(numScenePix * scale), int(numScenePix * scale))).convert("RGB")
        reconstructed_image = reconstruct_an_image_new(scaled_image)
        # Resize back to original size
        reconstructed_image = Image.fromarray(reconstructed_image).resize((numScenePix, numScenePix))
        reconstructed_images.append(np.array(reconstructed_image).astype(np.float32))

    # Average the multi-scale reconstructions
    final_reconstruction = np.mean(reconstructed_images, axis=0)
    final_reconstruction = np.clip(final_reconstruction, 0, 255).astype(np.uint8)
    return final_reconstruction


def reconstruct_an_image_new(image):
    # Convert the image to numpy array and change channel order to (C, H, W)
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.uint8)

    # Create lensless system mask (PSF)
    crop_img, crop_sensor, psf = create_mask_for_lensless(adaptive_smoothing=True)
    fullLength = numSensorPix + numScenePix - 1

    # Apply FFT to PSF
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])

    # Calculate lambda_snr for regularization (based on standard deviation)
    lambda_snr = np.sqrt(std)

    # Apply FFT to the image
    img_fft = np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])

    # Reconstruct the image using Wiener filter with regularization to reduce noise
    xhat_fft = (np.conjugate(psf_fft) * img_fft) / (np.abs(psf_fft) ** 2 + lambda_snr ** 2)

    # Inverse FFT to get the reconstructed image
    xhat = np.fft.ifft2(xhat_fft, axes=[1, 2]).real

    # Crop the reconstructed image to its original size
    xhat = crop_img(np.fft.fftshift(xhat, axes=[1, 2]))

    # Check if the reconstructed image is all zeros
    all_zero = not np.any(xhat)

    # Normalize the reconstructed image if it is not all zeros
    if not all_zero:
        xhat -= np.amin(xhat, axis=(1, 2))[:, None, None]
        xhat /= np.amax(xhat, axis=(1, 2))[:, None, None]

    # Scale the image to [0, 255] range for better visualization
    xhat = np.clip(xhat * 255, 0, 255)

    # Transpose back to (H, W, C) format for visualization
    xhat = xhat.transpose(1, 2, 0).astype(np.uint8)

    # Apply additional denoising filter to reduce remaining noise
    xhat = cv2.fastNlMeansDenoisingColored(xhat, None, h=10, templateWindowSize=7, searchWindowSize=21)

    return xhat


def reconstruct_an_image(image):
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.double)
    crop_img, crop_sensor, psf = create_mask_for_lensless(adaptive_smoothing=True)
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    lambda_snr = np.sqrt(std)
    xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / (np.abs(psf_fft) ** 2 + lambda_snr)
    xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))
    all_zero = not np.any(xhat)
    if not all_zero:
        xhat -= np.amin(xhat, axis=(1, 2))[:, None, None]
        xhat /= np.amax(xhat, axis=(1, 2))[:, None, None]
    xhat = xhat*255
    xhat = xhat.transpose(1, 2, 0)
    return xhat


def reconstruct_individual_image(image):
    with torch.no_grad():
        image_c = np.array(image)
        image_c = Image.fromarray(image_c,"RGB")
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
            image_array.append(rec.transpose(2,0,1))
        data = np.array(image_array)
    return data

def reconstruct_tensor_rev(input_tensor):
    image_array = []
    with torch.no_grad():
        for images in input_tensor.cpu().numpy():
            image_c = np.array(images)
            image_c = image_c.transpose(1, 2, 0)
            rec = reconstruct_an_image(image_c)
            image_array.append(rec.transpose(2,0,1))
    return torch.from_numpy(np.array(image_array).astype(np.uint8))


if __name__ == '__main__':
    im = Image.open("images/expected_lensless_image.png")
    rec = reconstruct_an_image_new(im)
    rec = rec.astype(np.uint8)
    image_from_y_im = Image.fromarray(rec, 'RGB')
    image_from_y_im.save("decoded_secret.png")