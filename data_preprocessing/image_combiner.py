import torch
import torch.nn.functional as F

@torch.no_grad()
def _bytes_to_2bit_chunks_torch(secret_u8: torch.Tensor) -> torch.Tensor:
    """
    secret_u8: (B, 3, 64, 64) uint8
    returns:   (B, 128*128*3) uint8 with values in {0,1,2,3}
               Exactly 49,152 two-bit chunks per image (matches 128x128x3 carriers).
    """
    B = secret_u8.size(0)
    # Flatten bytes: B x (64*64*3)
    sb = secret_u8.permute(0, 2, 3, 1).reshape(B, -1)  # (B, 12288)

    # Extract 2-bit chunks in MSB-first order: [b7b6, b5b4, b3b2, b1b0]
    b7b6 = (sb >> 6) & 0b11
    b5b4 = (sb >> 4) & 0b11
    b3b2 = (sb >> 2) & 0b11
    b1b0 =  sb        & 0b11

    chunks = torch.stack([b7b6, b5b4, b3b2, b1b0], dim=-1)  # (B, 12288, 4)
    chunks = chunks.reshape(B, -1).to(torch.uint8)          # (B, 49152)
    return chunks

@torch.no_grad()
def embed_lsb_2bits_batch(cover_f32: torch.Tensor, secret_f32: torch.Tensor) -> torch.Tensor:
    """
    cover_f32 : (B, 3, 128, 128) in [0,1]
    secret_f32: (B, 3, 64, 64)   in [0,1]
    returns    : stego_f32 (B, 3, 128, 128) in [0,1], with 2-LSBs carrying the secret.
    """
    assert cover_f32.shape[1:] == (3, 128, 128), "Cover must be (B,3,128,128)"
    assert secret_f32.shape[1:] == (3, 64, 64),  "Secret must be (B,3,64,64)"

    device = cover_f32.device
    B = cover_f32.size(0)

    # Quantize to uint8
    cover_u8  = (cover_f32.clamp(0,1) * 255.0).round().to(torch.uint8)
    secret_u8 = (secret_f32.clamp(0,1) * 255.0).round().to(torch.uint8)

    # Convert secret bytes -> 2-bit chunks (B, 49152)
    s2 = _bytes_to_2bit_chunks_torch(secret_u8)             # values in 0..3

    # Flatten carriers (B, 49152)
    carriers = cover_u8.permute(0, 2, 3, 1).reshape(B, -1)  # HWC→flat
    # Clear last 2 bits and insert secret chunks
    stego_flat = (carriers & 0b11111100) | s2               # uint8

    # Reshape back to (B,3,128,128)
    stego_u8 = stego_flat.reshape(B, 128, 128, 3).permute(0, 3, 1, 2).contiguous()
    stego_f32 = stego_u8.to(torch.float32) / 255.0
    return stego_f32