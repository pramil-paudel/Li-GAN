# 🔒 Li-GAN: Privacy-Preserving Steganographic Communication via Lensless Imaging

**Author:** Pramil Paudel  
**Affiliation:** University of Kansas  
**Repository:** Li-GAN / Lensless Stego Framework

---

## 🧠 Overview

This repository presents a **novel privacy-preserving steganographic solution** that hides the **diffraction pattern of an image** using the **principles of lensless imaging systems**.  
Instead of embedding the clean image directly, the framework hides the **Point Spread Function (PSF)–based diffraction representation** of a secret image inside an innocuous cover image.  

This creates a new class of **PSF-driven stego communication**, providing:
- **Strong privacy protection** (hidden data cannot be directly interpreted without optical reconstruction),
- **High-quality containers** that are visually indistinguishable from normal images,
- **Physically grounded recoverability**, enabling partial or full secret recovery using inverse optical models or GAN-based refinement.

---

## 🔬 Conceptual Pipeline

The framework operates in **two main phases**:

### 1️⃣ Stego Phase (Lensless Encoding) : 64*64 Secret Image
- **Inputs:**  
  - Cover image `C` (128×128)  
  - Secret image `S` (64×64)
- **Process:**
  - The secret is first **converted into a lensless diffraction pattern** using a PSF-based optical model.
  - This **lensless representation** is embedded into the cover image using the `SwinHidingNet6Ch` transformer network.
  - The output is a **container image `C'`**, visually indistinguishable from the original cover.

- **Outputs:**  
  - Container image `C'`  
  - Hidden lensless information embedded within `C'`

### 2️⃣ GAN Refinement Phase (Post-Recovery Restoration)
- **Input:**  
  - The partially recovered secret (`Rnet` output) extracted from the container image.
- **Process:**
  - A lightweight **U-Net–based Refiner GAN** (`UNetRefiner`) enhances visual quality, restores structure, and compensates for information lost during the lensless conversion.
  - The **discriminator** (`PatchDiscriminator64`) operates on 64×64 images using **hinge loss** for stable adversarial learning.
  - The refiner’s objective combines **L1, MSE, perceptual (VGG), and soft adversarial** terms, focusing on *signal preservation* rather than style exaggeration.
- **Outputs:**
  - Refined secret image (`G_out`)  
  - Metrics: PSNR, SSIM, RMSE

---

## 🧩 Architecture Summary

| Module | Description |
|--------|--------------|
| **SwinHidingNet6Ch** | Transformer-based hiding network embedding a lensless secret into the cover image. |
| **RevealNet (Rnet)** | Decoder network that extracts the hidden lensless pattern from the container. |
| **UNetRefiner (G)** | GAN generator refining the recovered secret. |
| **PatchDiscriminator64 (D)** | Patch-based discriminator enforcing realism through soft adversarial loss. |
| **VGGPerceptual** | Pretrained VGG16 used for perceptual supervision in luminance (Y-channel) domain. |

---

## 📊 Training Stages

### Phase 1 — Stego Training

```bash
python main.py --phase stego --epochs 100
```

* ⚙️ Optimizes **cover–secret reconstruction losses**:

  * **L1 Loss** – pixel-level fidelity
  * **SSIM** – structural similarity
  * **Perceptual Loss** – high-level feature alignment (VGG16)
* 🎯 Embeds *lensless diffraction* of the secret while preserving the natural appearance of the container.

---

### Phase 2 — GAN Refinement

```bash
python main.py --phase gan --gan_niter 100
```

* Trains **Generator (G)** = `UNetRefiner` and **Discriminator (D)** = `PatchDiscriminator64` on recovered lensless outputs.
* Employs dynamic scheduling of λ<sub>L1</sub>, w<sub>adv</sub>, and w<sub>perc</sub> to maintain balance between realism and signal preservation.

**Total Generator Loss:**
[
\mathcal{L}*{G} =
\lambda*{L1},L_{rec} +
w_{perc},L_{perc} +
w_{adv},L_{adv} +
\lambda_{tv},L_{tv}
]

**Hinge Adversarial Loss:**
[
L_{adv} = -,\mathbb{E}[D(G(x))]
]

---

## 🧮 Metrics & Visualization

The framework reports:

* **True PSNR (dB)** – GAN output vs. restored lensless target
* **Clean PSNR (dB)** – GAN output vs. original secret
* **SSIM** – structural similarity index
* **RMSE** – root mean-square error

**Visualization Utility:**

```python
plot_grid_gan(cover, container, secret_target, rev_partial, gan_output, "results/grid_epoch_20.png")
```

Outputs a grid showing:

| Stage            | Description                                 |
| :--------------- | :------------------------------------------ |
| 🖼️ Cover        | Original cover image                        |
| 📦 Container     | Stego image with hidden diffraction pattern |
| 🎯 Secret Target | True clean secret                           |
| 🔍 Rnet Partial  | Partially recovered secret                  |
| 🧩 GAN Output    | Final refined restoration                   |

Each sample tile displays embedded metrics (PSNR, SSIM, RMSE) automatically.

---

## 💡 Highlights

* 🌀 **PSF-Based Privacy:** The secret is hidden as a physically meaningful *diffraction pattern*, not a visible image.
* 🧠 **Hybrid Optical + Deep Learning Model:** Combines optical simulation and neural hiding–revealing processes.
* 🎯 **High-Fidelity Containers:** Minimal perceptual deviation between cover and container.
* 🔐 **Privacy Guaranteed:** Without the PSF kernel or decoder, reconstruction is nearly impossible.
* 🧩 **Modular Design:** Each phase (Hiding, Revealing, GAN Refinement) is independent and reusable.
* ⚡ **Quantitative Gains:** Achieves 24DB PSNR