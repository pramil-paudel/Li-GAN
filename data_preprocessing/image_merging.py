from PIL import Image
import numpy as np

# ---- Helpers ----
def _bytes_to_2bit_chunks(data: np.ndarray):
    # data: uint8 array -> list of 2-bit integers [0..3], MSB-first per byte
    chunks = []
    for byte in data:
        chunks.append((byte >> 6) & 0b11)  # b7 b6
        chunks.append((byte >> 4) & 0b11)  # b5 b4
        chunks.append((byte >> 2) & 0b11)  # b3 b2
        chunks.append(byte & 0b11)         # b1 b0
    return np.array(chunks, dtype=np.uint8)
def _chunks2_to_bytes(chunks: np.ndarray):
    # chunks: length multiple of 4, each in [0..3] -> uint8 bytes
    assert len(chunks) % 4 == 0
    out = np.empty(len(chunks)//4, dtype=np.uint8)
    for i in range(0, len(chunks), 4):
        b7b6, b5b4, b3b2, b1b0 = chunks[i:i+4]
        out[i//4] = ((b7b6 & 3) << 6) | ((b5b4 & 3) << 4) | ((b3b2 & 3) << 2) | (b1b0 & 3)
    return out
# ---- Core functions ----
def embed_rgb_64x64_into_128x128(cover_path, secret_path, stego_path):
    # --- 1) Load and auto-resize if needed ---
    cover = Image.open(cover_path).convert("RGB")
    secret = Image.open(secret_path).convert("RGB")

    if cover.size != (128, 128):
        cover = cover.resize((128, 128), Image.LANCZOS)
    if secret.size != (64, 64):
        secret = secret.resize((64, 64), Image.LANCZOS)

    # --- 2) Convert to arrays ---
    C = np.array(cover, dtype=np.uint8)   # (128,128,3)
    S = np.array(secret, dtype=np.uint8)  # (64,64,3)

    # --- 3) Convert secret to 2-bit stream ---
    secret_bytes = S.flatten()  # 64*64*3 = 12288
    secret_2bit = _bytes_to_2bit_chunks(secret_bytes)  # 12288*4 = 49152

    # --- 4) Carriers = 128*128*3 = 49152 slots ---
    carriers = C.flatten()
    assert len(secret_2bit) == carriers.size  # should always match

    # --- 5) Embed 2 bits/channel ---
    stego_flat = (carriers & 0b11111100) | secret_2bit
    stego = stego_flat.reshape(C.shape)

    Image.fromarray(stego, mode="RGB").save(stego_path)
    return stego_path
def extract_rgb_64x64_from_128x128(stego_path, out_secret_path):
    stego = Image.open(stego_path).convert("RGB")
    if stego.size != (128, 128):
        raise ValueError("Stego must be 128x128 RGB.")

    A = np.array(stego, dtype=np.uint8)
    carriers = A.flatten()

    # Read the 2 LSBs from every channel: 49152 chunks
    chunks2 = carriers & 0b11

    # Reassemble into bytes: 49152 chunks -> 12288 bytes
    secret_bytes = _chunks2_to_bytes(chunks2)

    # Reshape into 64x64x3
    secret = secret_bytes.reshape(64, 64, 3)
    Image.fromarray(secret, mode="RGB").save(out_secret_path)
    return out_secret_path

# ---- Example usage ----
# embed_rgb_64x64_into_128x128("data/cover_128.png", "data/secret_64.png", "data/stego.png")
extract_rgb_64x64_from_128x128("data/stego.png", "data/recovered_secret.png")