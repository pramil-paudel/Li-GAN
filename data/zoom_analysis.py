import cv2
import numpy as np
from pathlib import Path
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

# =========================
# Paths
# =========================
cover_path = "1_cover.png"
container_path = "2_container.png"

out_dir = Path("zoom_parts")
out_dir.mkdir(parents=True, exist_ok=True)

# =========================
# Settings
# =========================
ZOOM_BOX = (30, 30, 40, 40)  # x, y, width, height

# =========================
# Helper
# =========================
def save_rgb(path, img_rgb):
    """Save RGB image using cv2."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img_bgr)

def add_box_and_save(img_rgb, box, out_path, color=(255, 0, 0), thickness=2):
    """Draw rectangle on RGB image and save."""
    x, y, w, h = box
    img_box = img_rgb.copy()
    cv2.rectangle(img_box, (x, y), (x + w, y + h), color, thickness)
    save_rgb(out_path, img_box)
    return img_box

# =========================
# Load images
# =========================
cover = cv2.imread(cover_path)
container = cv2.imread(container_path)

if cover is None:
    raise FileNotFoundError(f"Could not read {cover_path}")
if container is None:
    raise FileNotFoundError(f"Could not read {container_path}")

cover = cv2.cvtColor(cover, cv2.COLOR_BGR2RGB)
container = cv2.cvtColor(container, cv2.COLOR_BGR2RGB)

if cover.shape != container.shape:
    raise ValueError(f"Shape mismatch: cover {cover.shape}, container {container.shape}")

# =========================
# Crop
# =========================
x, y, w, h = ZOOM_BOX

cover_crop = cover[y:y+h, x:x+w]
container_crop = container[y:y+h, x:x+w]

# =========================
# Residual maps
# =========================
residual = np.abs(container.astype(np.float32) - cover.astype(np.float32))

residual_10x = np.clip(residual * 10, 0, 255).astype(np.uint8)
residual_20x = np.clip(residual * 20, 0, 255).astype(np.uint8)

residual_10x_crop = residual_10x[y:y+h, x:x+w]
residual_20x_crop = residual_20x[y:y+h, x:x+w]

# =========================
# Save individual images
# =========================
save_rgb(out_dir / "A_cover.png", cover)
save_rgb(out_dir / "B_container.png", container)

cover_box = add_box_and_save(cover, ZOOM_BOX, out_dir / "A_cover_box.png")
container_box = add_box_and_save(container, ZOOM_BOX, out_dir / "B_container_box.png")

save_rgb(out_dir / "C_zoom_cover.png", cover_crop)
save_rgb(out_dir / "D_zoom_container.png", container_crop)

save_rgb(out_dir / "E_residual_10x.png", residual_10x)
save_rgb(out_dir / "F_residual_20x.png", residual_20x)

save_rgb(out_dir / "G_residual_10x_crop.png", residual_10x_crop)
save_rgb(out_dir / "H_residual_20x_crop.png", residual_20x_crop)

# =========================
# Optional combined preview
# =========================
fig, axes = plt.subplots(1, 6, figsize=(15, 3))

items = [
    (cover_box, "(A) Cover"),
    (container_box, "(B) Container"),
    (cover_crop, "(C) Zoom Cover"),
    (container_crop, "(D) Zoom Container"),
    (residual_10x, r"(E) $10\times |S-C|$"),
    (residual_20x, r"(F) $20\times |S-C|$")
]

for ax, (img, title) in zip(axes, items):
    ax.imshow(img)
    ax.set_title(title, fontsize=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig(out_dir / "combined_preview.png", dpi=600, bbox_inches="tight")
plt.savefig(out_dir / "combined_preview.pdf", bbox_inches="tight")
plt.show()

print(f"Saved all images to: {out_dir.resolve()}")