'''
Created by Pramil Paudel for the development of the project where we are checking efficiency
of the Lensless camera images in the form of Image Steganography.
'''
import os
import numpy as np
from PIL import Image
from scipy.signal import max_len_seq
from scipy.fftpack import dct, idct
# Lensless Camrea setting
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
crop_sensor = lambda x: x[:, midScenePix: midScenePix + numSensorPix, midScenePix:midScenePix + numSensorPix]
crop_img = lambda x: x[:, midSensorPix: midSensorPix + numScenePix, midSensorPix: midSensorPix + numScenePix]
# create a list of predefined depth planes
depthList = z2a(np.array([100000e4]))  # 50cm away   (100000:1km, 50000:500m, 100:1m)
# define functions for interpolation
locSensor = np.linspace(-numSensorPix * unitSensor / 2 + unitSensor / 2, numSensorPix * unitSensor / 2 - unitSensor / 2,
                        numSensorPix)
locMask = np.linspace(-numMaskPix * unitMask / 2 + unitMask / 2, numMaskPix * unitMask / 2 - unitMask / 2, numMaskPix)
std = 0.02


def create_mask_for_lensless():
    # linear interpolation matrix
    def generateInterpMatrix(depthList, locSensor, locMask):
        numDepth = depthList.size
        interpMatrix = np.zeros([numSensorPix, numMaskPix, numDepth])
        # print(interpMatrix)
        for di in np.arange(numDepth):
            locInterp = depthList[di] * locSensor
            hi = np.minimum(len(locMask) - 1, np.searchsorted(locMask, locInterp, 'right'))
            lo = np.maximum(0, hi - 1)
            interpMatrix[np.arange(len(lo)), lo, di] = 1 - (locInterp - locMask[lo]) / unitMask
            interpMatrix[np.arange(len(hi)), hi, di] = 1 - (locMask[hi] - locInterp) / unitMask
            rowsCast = np.where(np.logical_or(locInterp < locMask[0], locInterp > locMask[-1]))
            interpMatrix[rowsCast, :, di] = 0
        # print(interpMatrix)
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

def dct2(a):
    return dct(dct(a.T, norm='ortho').T, norm='ortho')

def idct2(a):
    return idct(idct(a.T, norm='ortho').T, norm='ortho')

def convert_image_to_lensless(image):
    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    noise = np.random.normal(loc=0, scale=std, size=(numSensorPix, numSensorPix))
    image = image.resize((numScenePix, numScenePix)).convert("RGB")
    # test_image_input = image
    # test_image_input.save("Modified_Input.jpg")
    image = np.array(image)
    image = image.transpose(2, 0, 1).astype(np.double) / 255
    img_fft = np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])
    y_fft = psf_fft * img_fft
    y = crop_sensor(np.fft.ifft2(y_fft, axes=[1, 2]).real)
    y = y+noise
    y_im = y
    y_im -= np.amin(y_im, axis=(1, 2))[:, None, None]
    y_im /= np.amax(y_im, axis=(1, 2))[:, None, None]
    y_im = 255 * y_im
    y_im = y_im.transpose(1, 2, 0).astype(np.uint8)
    return y_im

def reconstruct_an_image(data):
    image = np.array(data)
    image = image.transpose(2, 0, 1).astype(np.float32)
    crop_img, crop_sensor, psf = create_mask_for_lensless()
    fullLength = numSensorPix + numScenePix - 1
    psf_fft = np.fft.fft2(psf, s=[fullLength, fullLength])
    lambda_snr = np.sqrt(std)
    xhat_fft = (np.conjugate(psf_fft) * np.fft.fft2(image, s=[fullLength, fullLength], axes=[1, 2])) / (np.abs(psf_fft) ** 2 + lambda_snr)
    xhat = crop_img(np.fft.fftshift(np.fft.ifft2(xhat_fft, axes=[1, 2]).real, axes=[1, 2]))
    xhat -= np.amin(xhat, axis=(1, 2))[:, None, None]
    xhat /= np.amax(xhat, axis=(1, 2))[:, None, None]
    xhat = 255 * xhat
    xhat = xhat.transpose(1, 2, 0).astype(np.uint8)
    image_from_y_im = Image.fromarray(xhat, 'RGB')
    image_from_y_im.save("decoded_secret.png")
    return xhat

def dct_dctRGB(normal_image):
    normal_image = np.array(normal_image)
    normal_image = normal_image.transpose(2, 1, 0).astype(np.float32)
    dct_data = []
    for i in normal_image:
        dct_o = dct2(i)
        dct_data.append(dct_o)
    dct_image = np.asarray(dct_data).transpose(2,1,0).astype(np.float32)
    return dct_image


def inverse_dct_RGB(dct_image):
    dct_data_o = np.array(dct_image).transpose(2,1,0).astype(np.float32)
    print(dct_data_o.shape)
    idct_data = []
    for d in dct_data_o:
        print(d.shape)
        dct_i = idct2(d)
        idct_data.append(dct_i)
    image_data = np.array(idct_data).transpose(2,1,0).astype(np.uint8)
    output_from_dct = Image.fromarray(image_data, 'RGB')
    return output_from_dct
    # print(normal_image.shape)

def lensless_and_dct_translation(image):
    lensless_conversion = convert_image_to_lensless(image)
    dct_of_lensless = dct_dctRGB(lensless_conversion)
    return dct_of_lensless

def reconstruct_from_lensless_dct(image):
    output_from_dct = inverse_dct_RGB(image)
    reconstructed_data = reconstruct_an_image(output_from_dct)
    return reconstructed_data

if __name__ == '__main__':
    normal_image = Image.open("DCT_output.png")
    # lensless_conversion = convert_image_to_lensless(normal_image)
    # dct_image = dct_dctRGB(lensless_conversion)
    output_from_dct = inverse_dct_RGB(normal_image)
    # # # print(lensless_conversion)
    # # im = Image.open("test_65.JPEG")
    reconstruct_an_image(output_from_dct)