import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from scipy.signal import convolve2d, wiener


def create_psf(size, sigma):
    """
    Create a Point Spread Function (PSF) to simulate lensless imaging effect.
    The PSF is represented by a Gaussian function.
    """
    x = np.linspace(-size // 2, size // 2, size)
    y = np.linspace(-size // 2, size // 2, size)
    x, y = np.meshgrid(x, y)
    psf = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    psf /= psf.sum()  # Normalize the PSF
    return psf


def apply_lensless_effect(image, psf_size=21, psf_sigma=5):
    """
    Apply lensless transformation to the given image using a PSF.
    """
    # Create Point Spread Function (PSF)
    psf = create_psf(psf_size, psf_sigma)

    # Apply the PSF to each channel of the image using convolution
    lensless_image = np.zeros_like(image)
    for i in range(image.shape[2]):
        lensless_image[:, :, i] = convolve2d(image[:, :, i], psf, mode='same', boundary='wrap')

    return lensless_image


def reconstruct_image(lensless_image, psf_size=21, psf_sigma=5):
    """
    Reconstruct the original image from the lensless image using Wiener deconvolution.
    """
    # Create Point Spread Function (PSF)
    psf = create_psf(psf_size, psf_sigma)

    # Apply Wiener deconvolution to each channel of the image
    reconstructed_image = np.zeros_like(lensless_image)
    for i in range(lensless_image.shape[2]):
        reconstructed_image[:, :, i] = wiener(lensless_image[:, :, i], mysize=psf_size, noise=0.1)

    return reconstructed_image


def convert_image_to_lensless(input_image_path, output_image_path):
    """
    Load an image, convert it to lensless, reconstruct it, and save the results.
    """
    # Load the image
    image = cv2.imread(input_image_path)

    # Ensure the image is loaded successfully
    if image is None:
        raise FileNotFoundError(f"The file '{input_image_path}' was not found.")

    # Apply lensless effect
    lensless_image = apply_lensless_effect(image)

    # Reconstruct the original image
    reconstructed_image = reconstruct_image(lensless_image)

    # Save the lensless image
    cv2.imwrite(output_image_path, lensless_image)

    # Display original, lensless, and reconstructed images
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title('Original Image')
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title('Lensless Image')
    plt.imshow(cv2.cvtColor(lensless_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title('Reconstructed Image')
    plt.imshow(cv2.cvtColor(reconstructed_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    plt.tight_layout()
    plt.show()


# Example usage
input_image_path = '../analysis/data/5.png'  # Replace with your image path
output_image_path = 'images/lensless_output.png'
convert_image_to_lensless(input_image_path, output_image_path)