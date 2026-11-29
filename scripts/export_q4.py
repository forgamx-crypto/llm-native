#!/usr/bin/env python3
"""Export HuggingFace Sarashina/Llama/GPT-2 safetensors to .asmbin v4 Q4_0_FP16.

Prerequisites:
    pip install numpy sentencepiece protobuf

Example (Sarashina2.2-3B-Instruct):
    hf download sbintuitions/sarashina2.2-3b-instruct-v0.1 --local-dir hf/sarashina2.2-3b-instruct-v0.1
    python scripts/export_q4.py ^
        --model-dir hf/sarashina2.2-3b-instruct-v0.1 ^
        --out models/sarashina2.2-3b-q4_0.v4.asmbin ^
        --max-seq-len 4096
"""

import os
import sys
import struct
import json
import zlib
import numpy as np

# Reuse tokenizer / chat-spec / reader helpers from export_weights.py in the same folder
EXPORTER_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EXPORTER_DIR)
import export_weights as ew  # noqa: E402


def quantize_matrix_q4_0_row_split(w: np.ndarray) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q4_0 (FP16 scales)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(0.0)).astype(np.float32)
    scale_f16 = scale_f32.astype(np.float16)
    scale_eff = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -8, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8)
    packed = u[:, :, :16] | (u[:, :, 16:] << 4)  # [M, nb, 16]
    s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    row_packed = np.concatenate([packed.reshape(M, K // 2), s_bytes], axis=1)
    assert row_packed.shape == (M, K // 2 + nb * 2)
    return row_packed.tobytes()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Export HF safetensors to .asmbin v4 Q4_0_FP16")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    args = ap.parse_args()

    # Monkey-patch quantize_matrix_q8_0_row_split with Q4_0 and patch quant_type in header
    orig_quant = ew.quantize_matrix_q8_0_row_split
    ew.quantize_matrix_q8_0_row_split = lambda w, scale_dtype="fp16": quantize_matrix_q4_0_row_split(w)
    try:
        ew.export_model(
            model_dir=args.model_dir,
            out_path=args.out,
            max_seq_len=args.max_seq_len,
            scale_dtype="fp16",
            fmt="v4",
            model_name=None,
        )
    finally:
        ew.quantize_matrix_q8_0_row_split = orig_quant

    # Update quant_type (offset 69) from 1 (Q8_0_FP16) to 2 (Q4_0_FP16) and recompute payload_crc32
    with open(args.out, "r+b") as f:
        hdr = bytearray(f.read(256))
        hdr[69] = ew.QUANT_Q4_0_FP16
        f.seek(256)
        crc = 0
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            crc = zlib.crc32(chunk, crc)
        struct.pack_into("<I", hdr, 116, crc & 0xFFFFFFFF)
        f.seek(0)
        f.write(hdr)

    print(f"Updated header quant_type=2 (Q4_0_FP16), payload_crc32=0x{crc & 0xFFFFFFFF:08x}")


if __name__ == "__main__":
    main()
