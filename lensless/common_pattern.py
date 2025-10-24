import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

# Define paths to the image pairs
noisy_image_paths = [
    "images/noisy/0.png",
    "images/noisy/1.png",
    "images/noisy/2.png",
    "images/noisy/3.png",
    "images/noisy/4.png",
]

clean_image_paths = [
    "images/clean/0.png",
    "images/clean/1.png",
    "images/clean/2.png",
    "images/clean/3.png",
    "images/clean/4.png",
]

# List to store noise patterns
noise_patterns = []

# Extract noise patterns from each pair of images
for noisy_path, clean_path in zip(noisy_image_paths, clean_image_paths):
    # Load the noisy and clean images
    noisy_image = cv2.imread(noisy_path)
    clean_image = cv2.imread(clean_path)

    # Ensure the images are loaded successfully
    if noisy_image is None:
        raise FileNotFoundError(f"The file '{noisy_path}' was not found.")
    if clean_image is None:
        raise FileNotFoundError(f"The file '{clean_path}' was not found.")

    # Ensure the images are of the same size
    if noisy_image.shape != clean_image.shape:
        raise ValueError("Images must be of the same size to extract the noise pattern.")

    # Extract the noise pattern (difference between noisy and clean images)
    noise_pattern = noisy_image.astype(np.uint8) - clean_image.astype(np.uint8)
    noise_patterns.append(noise_pattern)

# Calculate the regions where noise is dominant
noise_magnitude = [np.abs(noise) for noise in noise_patterns]
dominant_noise_mask = np.mean(noise_magnitude, axis=0) > np.std(noise_magnitude, axis=0)

# Apply the dominant noise mask to each noise pattern before averaging
masked_noise_patterns = [np.where(dominant_noise_mask, noise, 0) for noise in noise_patterns]

# Calculate the common noise pattern by averaging the masked noise patterns
common_noise_pattern = np.mean(masked_noise_patterns, axis=0)

# Normalize the common noise pattern to range [0, 255] for saving
normalized_common_noise = cv2.normalize(common_noise_pattern, None, 0, 255, cv2.NORM_MINMAX)
normalized_common_noise = normalized_common_noise.astype(np.uint8)

# Save the common noise pattern
cv2.imwrite('common_noise_pattern.png', normalized_common_noise)

# Display the common noise pattern using matplotlib
plt.figure(figsize=(10, 5))
plt.title('Common Noise Pattern')
plt.axis('off')
plt.imshow(cv2.cvtColor(normalized_common_noise, cv2.COLOR_BGR2RGB))
plt.tight_layout()
plt.show()

# Subtract the common noise pattern from the noisy images and show original and cleaned images
for noisy_path in noisy_image_paths:
    # Load the noisy image
    noisy_image = cv2.imread(noisy_path)

    # Ensure the image is loaded successfully
    if noisy_image is None:
        raise FileNotFoundError(f"The file '{noisy_path}' was not found.")

    # Subtract the common noise pattern
    denoised_image = noisy_image.astype(np.uint8) - common_noise_pattern

    # Clip values to the valid range [0, 255] and convert to uint8
    denoised_image = np.clip(denoised_image, 0, 255).astype(np.uint8)

    # Display the original and denoised images using matplotlib
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title('Original Noisy Image')
    plt.axis('off')
    plt.imshow(cv2.cvtColor(noisy_image, cv2.COLOR_BGR2RGB))

    plt.subplot(1, 2, 2)
    plt.title('Denoised Image')
    plt.axis('off')
    plt.imshow(cv2.cvtColor(denoised_image, cv2.COLOR_BGR2RGB))

    plt.tight_layout()
    plt.show()