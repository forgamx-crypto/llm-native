#!/usr/bin/env python3
"""
Export Qwen3-0.6B or Sarashina2.2 (0.5B/1B) BF16 safetensors into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Formats:
  - v1 (--scale-dtype fp32): BPE tokenizer, FP32 block scales (Qwen3 legacy)
  - v2 (--scale-dtype fp16): BPE tokenizer, FP16 block scales (Qwen3)
  - v3 (SentencePiece Unigram / untied lm_head / optional QK-Norm):
      flags:
        bit 0 (1): FLAG_TIED_EMB    (1=tied lm_head, 0=separate lm_head @ HDR_OFF_LM_HEAD)
        bit 1 (2): FLAG_QK_NORM     (1=per-head QK-Norm, 0=no QK-Norm)
        bit 2 (4): FLAG_FP16_SCALES (1=fp16 block scales, 0=fp32 block scales)
        bit 3 (8): FLAG_UNIGRAM     (1=SentencePiece Unigram tokenizer, 0=GPT-2 BPE)

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - fp16 scales: [K int8 weights][K/32 * 2B fp16 scales] -> stride = K + (K >> 4)
    - fp32 scales: [K int8 weights][K/32 * 4B fp32 scales] -> stride = K + (K >> 3)
"""

import argparse
import glob
import json
import os
import struct
import time
import zlib
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V3 = 3
VERSION_V4 = 4

FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_UNIGRAM = 8
FLAG_DUMMY_PREFIX = 16
FLAG_CHAT_LLMJP = 32
FLAG_SMOLVLM = 64

HEADER_SIZE = 128
HEADER_V4_SIZE = 256
TOK_HEADER_SIZE = 64
CHAT_HEADER_V4_SIZE = 48
VISION_HEADER_SIZE = 128

# .asmbin v4 orthogonal component IDs (design report §4.2-4.3)
NORM_RMS = 0
NORM_LAYERNORM = 1
NORM_RMS_PLUS1 = 2

ACT_SWIGLU = 0
ACT_GEGLU_TANH = 1
ACT_GELU_TANH = 2
ACT_GELU_EXACT = 3
ACT_REGLU = 4
ACT_RELU2 = 5

POS_ROPE_SPLITHALF = 0
POS_ROPE_INTERLEAVED = 1
POS_LEARNED_WPE = 2
POS_ALIBI = 3
POS_NONE = 4

ROPE_SCALE_NONE = 0
BLOCK_PRENORM_SERIAL = 0

QUANT_Q8_0_FP32 = 0
QUANT_Q8_0_FP16 = 1
QUANT_Q4_0_FP16 = 2

TOK_FAM_BYTE_BPE = 0
TOK_FAM_SP_UNIGRAM = 1
TOK_FAM_SP_BPE = 2
TOK_FAM_TIKTOKEN = 3
TOK_FAM_WORDPIECE = 4
TOK_FAM_RAW_BYTE = 5

TOK_PRE_NONE = 0
TOK_PRE_QWEN2 = 1
TOK_PRE_GPT2 = 2
TOK_PRE_GPT2_DIGITS = 3
TOK_PRE_CL100K = 4
TOK_PRE_O200K = 5
TOK_PRE_SP_METASPACE = 6
TOK_PRE_WP_BASIC = 7

TOK_NORM_NONE = 0
TOK_NORM_NMT_NFKC_DARTS = 1
TOK_NORM_NFC = 2
TOK_NORM_LOWER_STRIP = 3

TOK_FLAG_DUMMY_PREFIX = 1 << 0
TOK_FLAG_BYTE_FALLBACK = 1 << 1
TOK_FLAG_REMOVE_EXTRA_WS = 1 << 2
TOK_FLAG_SPLIT_DIGITS = 1 << 3
TOK_FLAG_SP_BPE_MERGE_RANK = 1 << 4

ARCH_FLAG_TIED_EMB = 1 << 0
ARCH_FLAG_QK_NORM = 1 << 1
ARCH_FLAG_QKV_BIAS = 1 << 2
ARCH_FLAG_O_BIAS = 1 << 3
ARCH_FLAG_MLP_BIAS = 1 << 4
ARCH_FLAG_EMB_SCALE = 1 << 5
ARCH_FLAG_LOGIT_SOFTCAP = 1 << 6
ARCH_FLAG_HAS_VISION = 1 << 7
ARCH_FLAG_HAS_CHAT_SPEC = 1 << 8
ARCH_FLAG_HAS_LAYER_MAP = 1 << 9

CHAT_FLAG_SINGLE_TURN_RESET = 1 << 0
CHAT_FLAG_STRIP_FIRST_LEAD_SPACE = 1 << 1
CHAT_FLAG_USER_NO_DUMMY_PREFIX = 1 << 2
CHAT_FLAG_PREPEND_SPACE_NO_IMG = 1 << 3

# BPE hash table (19-bit for Qwen3 ~151k merges, 18-bit for SmolVLM ~48.9k merges)
BPE_HT_BITS = 19
BPE_HT_SIZE = 1 << BPE_HT_BITS  # 524,288 slots
BPE_HT_MASK = BPE_HT_SIZE - 1

# Unigram piece hash table (Sarashina2.2: 102,126 NORMAL pieces)
UNI_HT_BITS = 18
UNI_HT_SIZE = 1 << UNI_HT_BITS  # 262,144 slots (load factor ~0.390)
UNI_HT_MASK = UNI_HT_SIZE - 1
UNI_HT_SHIFT = 64 - UNI_HT_BITS  # 46

# SentencePiece BPE piece hash table (rinna/japanese-gpt-1b: 44,869 NORMAL pieces)
SP_BPE_HT_BITS = 17
SP_BPE_HT_SIZE = 1 << SP_BPE_HT_BITS  # 131,072 slots (load factor ~0.342)
SP_BPE_HT_MASK = SP_BPE_HT_SIZE - 1
SP_BPE_HT_SHIFT = 64 - SP_BPE_HT_BITS  # 47

FIB_MULT = 0x9E3779B97F4A7C15
FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
UNK_PENALTY = 10.0


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def fnv1a_64(data: bytes) -> int:
    h = FNV_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class SafetensorsReader:
    """Supports single-file or multi-shard safetensors in a model directory."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._files = {}
        self._index = {}  # tensor_name -> (path, meta, data_offset)

        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shard_names = sorted(set(wmap.values()))
            shard_paths = [os.path.join(model_dir, s) for s in shard_names]
        elif os.path.exists(single_path):
            shard_paths = [single_path]
        else:
            shard_paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
            if not shard_paths:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        self.total_bytes = sum(os.path.getsize(p) for p in shard_paths)
        for p in shard_paths:
            f = open(p, "rb")
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            data_offset = 8 + hdr_len
            self._files[p] = f
            for name, meta in hdr.items():
                if name != "__metadata__":
                    self._index[name] = (p, meta, data_offset)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def read_f32(self, name: str) -> np.ndarray:
        p, meta, data_offset = self._index[name]
        f = self._files[p]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        f.seek(data_offset + start)
        raw = f.read(end - start)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            return f32.reshape(shape)
        elif dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        elif dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


def build_bpe_tokenizer_blob(
    tok_json_path: str, vocab_size: int, ht_bits: int = BPE_HT_BITS, v4: bool = False
) -> tuple[bytes, int]:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    byte_to_tok = np.array([vocab.get(b2u[b], 0) for b in range(256)], dtype=np.uint32)

    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            try:
                tok_raw[tid] = bytes(u2b[ch] for ch in piece)
            except KeyError:
                tok_raw[tid] = piece.encode("utf-8")
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    ht_size = 1 << ht_bits
    ht_mask = ht_size - 1
    ht_shift = 64 - ht_bits

    ht_keys = np.zeros(ht_size, dtype=np.uint64)
    ht_merged = np.zeros(ht_size, dtype=np.uint32)
    ht_rank = np.full(ht_size, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> ht_shift
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & ht_mask
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer (BPE): {len(merges)} merges in {ht_size} slots (bits={ht_bits}, shift={ht_shift}, "
        f"load={len(merges)/ht_size:.3f}, avg_probe={total_probes/len(merges):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(ht_size, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    if v4:
        struct.pack_into(
            "<QQQQQQIIHHI",
            buf,
            0,
            off_byte_to_tok,
            off_tok_offsets,
            off_tok_bytes,
            off_merge_ht,
            0,
            0,
            0,
            ht_shift,
            0,
            0,
            0,
        )
    else:
        struct.pack_into(
            "<QQQQQQfIII",
            buf,
            0,
            off_byte_to_tok,
            off_tok_offsets,
            off_tok_bytes,
            off_merge_ht,
            0,
            0,
            0.0,
            ht_shift,
            0,
            0,
        )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf), ht_mask


def _pack_unigram_blob(
    vocab_size: int,
    byte_to_tok: np.ndarray,
    tok_dec: list[bytes],
    norm_raw: list[bytes],
    ht_hashes: np.ndarray,
    ht_tok_id: np.ndarray,
    ht_score: np.ndarray,
    min_score: float,
    max_piece_bytes: int,
    max_piece_chars: int,
    n_normal: int,
    total_probes: int,
    max_probe: int,
    hash_collisions: int,
    label: str = "Unigram",
    v4: bool = False,
) -> tuple[bytes, int]:
    unk_score = float(np.float32(min_score - UNK_PENALTY))

    # Build tok_offsets / tok_bytes (decoded)
    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_dec[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # Build norm_offsets / norm_bytes (raw NORMAL piece UTF-8 for exact HT verification)
    norm_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    nchunks = []
    ncur = 0
    for tid in range(vocab_size):
        b = norm_raw[tid]
        norm_offsets[tid] = ncur
        nchunks.append(b)
        ncur += len(b)
    norm_offsets[vocab_size] = ncur
    norm_bytes = b"".join(nchunks)

    # Pack UnigramHTEntry (16 bytes each: uint64 hash, uint32 tok_id, float32 score)
    ht_dtype = np.dtype([("hash", "<u8"), ("tok_id", "<u4"), ("score", "<f4")])
    ht_arr = np.empty(UNI_HT_SIZE, dtype=ht_dtype)
    ht_arr["hash"] = ht_hashes
    ht_arr["tok_id"] = ht_tok_id
    ht_arr["score"] = ht_score
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_b2t = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_b2t + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_ht = align64(off_tok_bytes + len(tok_bytes))
    off_norm_offsets = align64(off_ht + len(ht_bytes))
    off_norm_bytes = align64(off_norm_offsets + norm_offsets.nbytes)
    total_tok_size = align64(off_norm_bytes + len(norm_bytes))

    buf = bytearray(total_tok_size)
    if v4:
        assert max_piece_bytes <= 0xFFFF and max_piece_chars <= 0xFFFF
        struct.pack_into(
            "<QQQQQQfIHHI",
            buf,
            0,
            off_b2t,
            off_tok_offsets,
            off_tok_bytes,
            off_ht,
            off_norm_offsets,
            off_norm_bytes,
            unk_score,
            UNI_HT_SHIFT,
            max_piece_bytes,
            max_piece_chars,
            0,
        )
    else:
        struct.pack_into(
            "<QQQQQQfIII",
            buf,
            0,
            off_b2t,
            off_tok_offsets,
            off_tok_bytes,
            off_ht,
            off_norm_offsets,
            off_norm_bytes,
            unk_score,
            UNI_HT_SHIFT,
            max_piece_bytes,
            max_piece_chars,
        )
    buf[off_b2t : off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    buf[off_norm_offsets : off_norm_offsets + norm_offsets.nbytes] = norm_offsets.tobytes()
    buf[off_norm_bytes : off_norm_bytes + len(norm_bytes)] = norm_bytes

    print(
        f"Tokenizer ({label}): {n_normal:,} pieces in {UNI_HT_SIZE:,} slots "
        f"(load={n_normal/UNI_HT_SIZE:.3f}, avg_probe={total_probes/n_normal:.2f}, "
        f"max_probe={max_probe}, 64b_collisions={hash_collisions}), "
        f"max_chars={max_piece_chars}, max_bytes={max_piece_bytes}, unk_score={unk_score:.4f}"
    )
    print(
        f"  tok_bytes={len(tok_bytes):,} B, norm_bytes={len(norm_bytes):,} B, "
        f"ht={len(ht_bytes):,} B, total_tok_section={total_tok_size:,} B ({total_tok_size/(1024**2):.2f} MiB)"
    )
    return bytes(buf), UNI_HT_MASK


def build_unigram_tokenizer_blob(sp_model_path: str, vocab_size: int, v4: bool = False) -> tuple[bytes, int]:
    from sentencepiece import sentencepiece_model_pb2 as pb

    mp = pb.ModelProto()
    with open(sp_model_path, "rb") as f:
        mp.ParseFromString(f.read())

    assert len(mp.pieces) == vocab_size, f"tokenizer.model vocab {len(mp.pieces)} != config {vocab_size}"
    assert mp.trainer_spec.model_type == 1, f"Expected UNIGRAM (1), got {mp.trainer_spec.model_type}"

    byte_to_tok = np.zeros(256, dtype=np.uint32)
    byte_seen = [False] * 256
    tok_dec = [b""] * vocab_size
    norm_raw = [b""] * vocab_size

    ht_hashes = np.zeros(UNI_HT_SIZE, dtype=np.uint64)
    ht_tok_id = np.full(UNI_HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    ht_score = np.zeros(UNI_HT_SIZE, dtype=np.float32)

    min_score = 0.0
    max_piece_bytes = 0
    max_piece_chars = 0
    n_normal = 0
    max_probe = 0
    total_probes = 0
    hash_collisions = 0
    seen_hashes = {}

    for tid, p in enumerate(mp.pieces):
        ptype = p.type
        if ptype == 1:  # NORMAL
            piece_str = p.piece
            raw_b = piece_str.encode("utf-8")
            dec_b = piece_str.replace("\u2581", " ").encode("utf-8")
            tok_dec[tid] = dec_b
            norm_raw[tid] = raw_b

            sc = float(np.float32(p.score))
            if sc < min_score:
                min_score = sc
            if len(raw_b) > max_piece_bytes:
                max_piece_bytes = len(raw_b)
            if len(piece_str) > max_piece_chars:
                max_piece_chars = len(piece_str)

            h = fnv1a_64(raw_b)
            if h in seen_hashes:
                hash_collisions += 1
            seen_hashes[h] = tid

            slot = ((h * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> UNI_HT_SHIFT
            probes = 1
            while ht_tok_id[slot] != 0xFFFFFFFF:
                slot = (slot + 1) & UNI_HT_MASK
                probes += 1
            ht_hashes[slot] = h
            ht_tok_id[slot] = tid
            ht_score[slot] = np.float32(sc)
            n_normal += 1
            total_probes += probes
            if probes > max_probe:
                max_probe = probes
        elif ptype == 6:  # BYTE (<0xNN>)
            assert p.piece.startswith("<0x") and p.piece.endswith(">") and len(p.piece) == 6
            bval = int(p.piece[3:5], 16)
            byte_to_tok[bval] = tid
            byte_seen[bval] = True
            tok_dec[tid] = bytes([bval])
        else:
            tok_dec[tid] = b""

    assert all(byte_seen), "Missing byte fallback tokens in tokenizer.model"
    return _pack_unigram_blob(
        vocab_size, byte_to_tok, tok_dec, norm_raw,
        ht_hashes, ht_tok_id, ht_score,
        min_score, max_piece_bytes, max_piece_chars,
        n_normal, total_probes, max_probe, hash_collisions,
        label="Unigram/SentencePiece",
        v4=v4,
    )


def build_unigram_tokenizer_json_blob(
    tok_json_path: str, vocab_size: int, v4: bool = False
) -> tuple[bytes, int, bool]:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    assert tj["model"]["type"] == "Unigram", f"Expected Unigram in tokenizer.json, got {tj['model']['type']}"
    vocab = tj["model"]["vocab"]
    assert len(vocab) <= vocab_size, f"tokenizer.json vocab {len(vocab)} > config {vocab_size}"
    added_ids = {int(at["id"]) for at in tj.get("added_tokens", [])}

    # Detect dummy prefix normalizer (e.g., Replace("(?<!\n)^", "▁"))
    has_dummy_prefix = False
    norm_cfg = tj.get("normalizer") or {}
    norm_list = norm_cfg.get("normalizers", [norm_cfg]) if isinstance(norm_cfg, dict) else []
    for nc in norm_list:
        if nc.get("type") == "Replace" and nc.get("content") == "\u2581":
            pat = nc.get("pattern") or {}
            if "^" in pat.get("Regex", ""):
                has_dummy_prefix = True

    byte_to_tok = np.zeros(256, dtype=np.uint32)
    byte_seen = [False] * 256
    tok_dec = [b""] * vocab_size
    norm_raw = [b""] * vocab_size

    ht_hashes = np.zeros(UNI_HT_SIZE, dtype=np.uint64)
    ht_tok_id = np.full(UNI_HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    ht_score = np.zeros(UNI_HT_SIZE, dtype=np.float32)

    min_score = 0.0
    max_piece_bytes = 0
    max_piece_chars = 0
    n_normal = 0
    max_probe = 0
    total_probes = 0
    hash_collisions = 0
    seen_hashes = {}

    for tid, (piece_str, score) in enumerate(vocab):
        if tid in added_ids:
            tok_dec[tid] = b""
            continue
        if len(piece_str) == 6 and piece_str.startswith("<0x") and piece_str.endswith(">"):
            bval = int(piece_str[3:5], 16)
            byte_to_tok[bval] = tid
            byte_seen[bval] = True
            tok_dec[tid] = bytes([bval])
            continue

        raw_b = piece_str.encode("utf-8")
        dec_b = piece_str.replace("\u2581", " ").encode("utf-8")
        tok_dec[tid] = dec_b
        norm_raw[tid] = raw_b

        sc = float(np.float32(score))
        if sc < min_score:
            min_score = sc
        if len(raw_b) > max_piece_bytes:
            max_piece_bytes = len(raw_b)
        if len(piece_str) > max_piece_chars:
            max_piece_chars = len(piece_str)

        h = fnv1a_64(raw_b)
        if h in seen_hashes:
            hash_collisions += 1
        seen_hashes[h] = tid

        slot = ((h * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> UNI_HT_SHIFT
        probes = 1
        while ht_tok_id[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & UNI_HT_MASK
            probes += 1
        ht_hashes[slot] = h
        ht_tok_id[slot] = tid
        ht_score[slot] = np.float32(sc)
        n_normal += 1
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    assert all(byte_seen), "Missing byte fallback tokens in tokenizer.json"
    if len(vocab) < vocab_size:
        print(f"  Padded tokenizer tables from {len(vocab):,} to config vocab_size={vocab_size:,} (+{vocab_size - len(vocab)} unused slots)")
    blob, ht_mask = _pack_unigram_blob(
        vocab_size, byte_to_tok, tok_dec, norm_raw,
        ht_hashes, ht_tok_id, ht_score,
        min_score, max_piece_bytes, max_piece_chars,
        n_normal, total_probes, max_probe, hash_collisions,
        label=f"Unigram/HF tokenizer.json, dummy_prefix={has_dummy_prefix}",
        v4=v4,
    )
    return blob, ht_mask, has_dummy_prefix


def build_sp_bpe_tokenizer_blob(
    sp_model_path: str, vocab_size: int, v4: bool = True
) -> tuple[bytes, int, bool, bool, bool]:
    from sentencepiece import sentencepiece_model_pb2 as pb

    mp = pb.ModelProto()
    with open(sp_model_path, "rb") as f:
        mp.ParseFromString(f.read())

    assert len(mp.pieces) <= vocab_size, f"spiece.model vocab {len(mp.pieces)} > config {vocab_size}"
    assert mp.trainer_spec.model_type == 2, f"Expected BPE (2), got {mp.trainer_spec.model_type}"

    pcm = bytes(mp.normalizer_spec.precompiled_charsmap)
    has_dummy_prefix = bool(mp.normalizer_spec.add_dummy_prefix)
    remove_extra_ws = bool(mp.normalizer_spec.remove_extra_whitespaces)
    unk_id = int(mp.trainer_spec.unk_id)

    tok_dec = [b""] * vocab_size
    norm_raw = [b""] * vocab_size

    ht_hashes = np.zeros(SP_BPE_HT_SIZE, dtype=np.uint64)
    ht_tok_id = np.full(SP_BPE_HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)
    ht_score = np.zeros(SP_BPE_HT_SIZE, dtype=np.float32)

    max_piece_bytes = 0
    max_piece_chars = 0
    n_normal = 0
    max_probe = 0
    total_probes = 0
    hash_collisions = 0
    seen_hashes = {}

    for tid, p in enumerate(mp.pieces):
        if p.type == 1:  # NORMAL
            piece_str = p.piece
            raw_b = piece_str.encode("utf-8")
            dec_b = piece_str.replace("\u2581", " ").encode("utf-8")
            tok_dec[tid] = dec_b
            norm_raw[tid] = raw_b

            if len(raw_b) > max_piece_bytes:
                max_piece_bytes = len(raw_b)
            if len(piece_str) > max_piece_chars:
                max_piece_chars = len(piece_str)

            h = fnv1a_64(raw_b)
            if h in seen_hashes:
                hash_collisions += 1
            seen_hashes[h] = tid

            slot = ((h * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> SP_BPE_HT_SHIFT
            probes = 1
            while ht_tok_id[slot] != 0xFFFFFFFF:
                slot = (slot + 1) & SP_BPE_HT_MASK
                probes += 1
            ht_hashes[slot] = h
            ht_tok_id[slot] = tid
            ht_score[slot] = np.float32(p.score)
            n_normal += 1
            total_probes += probes
            if probes > max_probe:
                max_probe = probes
        else:
            tok_dec[tid] = b""

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_dec[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    norm_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    nchunks = []
    ncur = 0
    for tid in range(vocab_size):
        b = norm_raw[tid]
        norm_offsets[tid] = ncur
        nchunks.append(b)
        ncur += len(b)
    norm_offsets[vocab_size] = ncur
    norm_bytes = b"".join(nchunks)

    ht_dtype = np.dtype([("hash", "<u8"), ("tok_id", "<u4"), ("score", "<f4")])
    ht_arr = np.empty(SP_BPE_HT_SIZE, dtype=ht_dtype)
    ht_arr["hash"] = ht_hashes
    ht_arr["tok_id"] = ht_tok_id
    ht_arr["score"] = ht_score
    ht_bytes = ht_arr.tobytes()

    off_charsmap = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_charsmap + len(pcm))
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_ht = align64(off_tok_bytes + len(tok_bytes))
    off_norm_offsets = align64(off_ht + len(ht_bytes))
    off_norm_bytes = align64(off_norm_offsets + norm_offsets.nbytes)
    total_tok_size = align64(off_norm_bytes + len(norm_bytes))

    buf = bytearray(total_tok_size)
    if v4:
        assert max_piece_bytes <= 0xFFFF and max_piece_chars <= 0xFFFF
        struct.pack_into(
            "<QQQQQQIIHHI",
            buf,
            0,
            off_charsmap,
            off_tok_offsets,
            off_tok_bytes,
            off_ht,
            off_norm_offsets,
            off_norm_bytes,
            unk_id,
            SP_BPE_HT_SHIFT,
            max_piece_bytes,
            max_piece_chars,
            0,
        )
    else:
        struct.pack_into(
            "<QQQQQQIIII",
            buf,
            0,
            off_charsmap,
            off_tok_offsets,
            off_tok_bytes,
            off_ht,
            off_norm_offsets,
            off_norm_bytes,
            unk_id,
            SP_BPE_HT_SHIFT,
            max_piece_bytes,
            max_piece_chars,
        )
    buf[off_charsmap : off_charsmap + len(pcm)] = pcm
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht : off_ht + len(ht_bytes)] = ht_bytes
    buf[off_norm_offsets : off_norm_offsets + norm_offsets.nbytes] = norm_offsets.tobytes()
    buf[off_norm_bytes : off_norm_bytes + len(norm_bytes)] = norm_bytes

    print(
        f"Tokenizer (SP-BPE/nmt_nfkc): {n_normal:,} pieces in {SP_BPE_HT_SIZE:,} slots "
        f"(load={n_normal/SP_BPE_HT_SIZE:.3f}, avg_probe={total_probes/n_normal:.2f}, "
        f"max_probe={max_probe}, 64b_collisions={hash_collisions}), "
        f"unk_id={unk_id}, dummy_prefix={has_dummy_prefix}, rem_extra_ws={remove_extra_ws}, "
        f"max_chars={max_piece_chars}, max_bytes={max_piece_bytes}"
    )
    print(
        f"  charsmap={len(pcm):,} B, tok_bytes={len(tok_bytes):,} B, norm_bytes={len(norm_bytes):,} B, "
        f"ht={len(ht_bytes):,} B, total_tok_section={total_tok_size:,} B ({total_tok_size/(1024**2):.2f} MiB)"
    )
    return bytes(buf), SP_BPE_HT_MASK, has_dummy_prefix, remove_extra_ws, (len(pcm) > 0)


def pack_chat_spec_v4(
    chat_flags: int,
    t1_prefix: list[int],
    t2_prefix: list[int],
    user_suffix: list[int],
    think_skip_suffix: list[int],
    turn_close: list[int],
    img_prefix: list[int],
    img_suffix: list[int],
    extra_stop_ids: list[int],
) -> bytes:
    """Pack CHATH_V4 (48-byte fixed header + uint32 token ID pool, 64B aligned)."""
    slices = [
        t1_prefix,
        t2_prefix,
        user_suffix,
        think_skip_suffix,
        turn_close,
        img_prefix,
        img_suffix,
        extra_stop_ids,
    ]
    pool: list[int] = []
    descs: list[tuple[int, int]] = []
    for sl in slices:
        off = len(pool)
        cnt = len(sl)
        assert off <= 0xFFFF and cnt <= 0xFFFF
        descs.append((off, cnt))
        pool.extend(int(t) for t in sl)

    hdr = bytearray(CHAT_HEADER_V4_SIZE)
    struct.pack_into("<4sHH", hdr, 0, b"CHAT", 1, chat_flags)
    for idx, (off, cnt) in enumerate(descs):
        struct.pack_into("<HH", hdr, 8 + idx * 4, off, cnt)
    body = struct.pack(f"<{len(pool)}I", *pool) if pool else b""
    raw = bytes(hdr) + body
    pad = align64(len(raw)) - len(raw)
    return raw + (b"\x00" * pad)


def infer_model_name(
    model_dir: str,
    dim: int,
    is_smolvlm: bool,
    has_chat_llmjp: bool,
    use_unigram: bool,
    is_gpt2: bool = False,
    use_sp_bpe: bool = False,
) -> str:
    if is_smolvlm:
        return "SmolVLM-256M"
    if is_gpt2 and use_sp_bpe:
        return "rinna-japanese-gpt-1b"
    if has_chat_llmjp:
        return "llm-jp-3-1.8B"
    if use_unigram:
        if dim == 1280:
            return "Sarashina2.2-0.5B"
        if dim == 1792:
            return "Sarashina2.2-1B"
        if dim == 3072:
            return "Sarashina2.2-3B"
    base = os.path.basename(os.path.normpath(model_dir))
    return (base[:31] if base else "asm-llm-v4")


def build_chat_spec_v4(
    is_smolvlm: bool,
    has_chat_llmjp: bool,
    use_unigram: bool,
    eos_1: int,
    is_gpt2: bool = False,
    use_sp_bpe: bool = False,
) -> bytes:
    if is_gpt2 and use_sp_bpe:
        # rinna/japanese-gpt-1b 3-shot Japanese Q&A prompt (verified vs SentencePiece)
        rinna_prefix = [
            23544, 36489, 11418, 3144, 36533, 3718, 36631, 36370, 3983, 36489,
            10248, 1997, 2882, 2843, 16, 36375, 3,
            23544, 36489, 11114, 36385, 1925, 18, 37628, 89, 36390, 36631, 36370, 3983, 36489,
            1112, 18, 37628, 89, 36375, 3,
            23544, 36489, 2489, 36371, 3583, 16540, 36631, 36370, 3983, 36489,
            796, 36402, 36566, 16, 36375, 3,
            23544, 36489,
        ]
        rinna_suffix = [36370, 3983, 36489]
        return pack_chat_spec_v4(
            chat_flags=CHAT_FLAG_SINGLE_TURN_RESET | CHAT_FLAG_STRIP_FIRST_LEAD_SPACE,
            t1_prefix=rinna_prefix,
            t2_prefix=rinna_prefix,
            user_suffix=rinna_suffix,
            think_skip_suffix=[],
            turn_close=[],
            img_prefix=[],
            img_suffix=[],
            extra_stop_ids=[23544],  # ▁質問
        )
    if is_smolvlm:
        return pack_chat_spec_v4(
            chat_flags=CHAT_FLAG_PREPEND_SPACE_NO_IMG,
            t1_prefix=[1, 11126, 42],                 # <|im_start|>User:
            t2_prefix=[11126, 42],                    # User:
            user_suffix=[49279, 198, 9519, 9531, 42], # <end_of_utterance>\nAssistant:
            think_skip_suffix=[],
            turn_close=[49279, 198],                  # <end_of_utterance>\n
            img_prefix=[49189, 49152],                # <fake><global>
            img_suffix=[49189],                       # <fake>
            extra_stop_ids=[],
        )
    if has_chat_llmjp:
        return pack_chat_spec_v4(
            chat_flags=CHAT_FLAG_STRIP_FIRST_LEAD_SPACE | CHAT_FLAG_USER_NO_DUMMY_PREFIX,
            t1_prefix=[
                1, 46337, 78440, 60970, 29083, 76016, 56252, 70725, 78439, 75658,
                29083, 76811, 29179, 72952, 29131, 70147, 29083, 71559, 56856, 28949,
                18, 18, 27338, 49615, 28752, 18,
            ],
            t2_prefix=[279, 18, 18, 27338, 49615, 28752, 18],
            user_suffix=[18, 18, 27338, 279, 70147, 28752, 18],
            think_skip_suffix=[],
            turn_close=[eos_1],
            img_prefix=[],
            img_suffix=[],
            extra_stop_ids=[],
        )
    if use_unigram:
        # Sarashina2.2-0.5B / 1B / 3B: <|user|> ... </s> <|assistant|>
        return pack_chat_spec_v4(
            chat_flags=0,
            t1_prefix=[9],        # <|user|>
            t2_prefix=[9],        # <|user|>
            user_suffix=[2, 8],   # </s> <|assistant|>
            think_skip_suffix=[],
            turn_close=[2],       # </s>
            img_prefix=[],
            img_suffix=[],
            extra_stop_ids=[],
        )
    # Default Qwen3 chat template
    return pack_chat_spec_v4(
        chat_flags=0,
        t1_prefix=[151644, 872, 198],
        t2_prefix=[151644, 872, 198],
        user_suffix=[151645, 198, 151644, 77091, 198],
        think_skip_suffix=[151667, 271, 151668, 271],
        turn_close=[151645, 198],
        img_prefix=[],
        img_suffix=[],
        extra_stop_ids=[],
    )


def export_model(
    model_dir: str,
    out_path: str,
    max_seq_len: int = 4096,
    scale_dtype: str = "fp16",
    fmt: str = "v4",
    model_name: str | None = None,
):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    is_v4 = (fmt == "v4")

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        root_cfg = json.load(f)

    is_smolvlm = root_cfg.get("model_type") == "idefics3"
    is_gpt2 = root_cfg.get("model_type") == "gpt2"
    reader = SafetensorsReader(model_dir)

    if is_gpt2:
        cfg = root_cfg
        vcfg = None
        txt_pfx = "transformer"
        dim = int(cfg["n_embd"])
        hidden_dim = int(cfg.get("n_inner") or 4 * dim)
        n_layers = int(cfg["n_layer"])
        n_heads = int(cfg["n_head"])
        n_kv_heads = n_heads
        head_dim = dim // n_heads
        vocab_size = int(cfg["vocab_size"])
        n_positions = int(cfg.get("n_positions", cfg.get("n_ctx", 1024)))
        max_seq_len = min(max_seq_len, n_positions)
        rms_norm_eps = float(cfg.get("layer_norm_epsilon", 1e-5))
        rope_theta = 0.0
        tie_emb = bool(cfg.get("tie_word_embeddings", True))
        has_qk_norm = False
    elif is_smolvlm:
        cfg = root_cfg["text_config"]
        vcfg = root_cfg["vision_config"]
        txt_pfx = "model.text_model"
        tie_emb = bool(cfg.get("tie_word_embeddings", root_cfg.get("tie_word_embeddings", False)))
        vocab_size = int(cfg.get("vocab_size", root_cfg["vocab_size"]))
        dim = int(cfg["hidden_size"])
        hidden_dim = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", dim // n_heads))
        rms_norm_eps = float(cfg["rms_norm_eps"])
        rope_theta = float(cfg["rope_theta"])
        has_qk_norm = f"{txt_pfx}.layers.0.self_attn.q_norm.weight" in reader
    else:
        cfg = root_cfg
        vcfg = None
        txt_pfx = "model"
        tie_emb = bool(cfg.get("tie_word_embeddings", True))
        vocab_size = int(cfg["vocab_size"])
        dim = int(cfg["hidden_size"])
        hidden_dim = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", dim // n_heads))
        rms_norm_eps = float(cfg["rms_norm_eps"])
        rope_theta = float(cfg["rope_theta"])
        has_qk_norm = f"{txt_pfx}.layers.0.self_attn.q_norm.weight" in reader

    sp_path = os.path.join(model_dir, "tokenizer.model")
    spiece_path = os.path.join(model_dir, "spiece.model")
    tj_path = os.path.join(model_dir, "tokenizer.json")
    tc_path = os.path.join(model_dir, "tokenizer_config.json")

    use_sp_bpe = False
    use_unigram_sp = False
    use_unigram_json = False
    if os.path.exists(spiece_path) and not os.path.exists(tj_path):
        from sentencepiece import sentencepiece_model_pb2 as pb
        mp_chk = pb.ModelProto()
        with open(spiece_path, "rb") as f:
            mp_chk.ParseFromString(f.read())
        if mp_chk.trainer_spec.model_type == 2:
            use_sp_bpe = True
        else:
            sp_path = spiece_path
            use_unigram_sp = True
    elif os.path.exists(sp_path) and not os.path.exists(tj_path):
        use_unigram_sp = True
    elif os.path.exists(tj_path):
        with open(tj_path, "r", encoding="utf-8") as f:
            tj_head = json.load(f)
        if tj_head.get("model", {}).get("type") == "Unigram":
            use_unigram_json = True
        del tj_head
    use_unigram = use_unigram_sp or use_unigram_json

    has_chat_llmjp = False
    if (not is_smolvlm) and (not is_gpt2) and os.path.exists(tc_path):
        with open(tc_path, "r", encoding="utf-8") as f:
            tc = json.load(f)
        if "### 指示:" in (tc.get("chat_template") or ""):
            has_chat_llmjp = True

    if is_v4:
        version = VERSION_V4
    elif is_gpt2 or use_sp_bpe or is_smolvlm or use_unigram or (not tie_emb) or (not has_qk_norm):
        version = VERSION_V3
    else:
        version = VERSION_V2 if use_fp16 else VERSION_V1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    has_dummy_prefix = False
    remove_extra_ws = False
    has_nfkc_darts = False
    if use_sp_bpe:
        tok_blob, ht_mask, has_dummy_prefix, remove_extra_ws, has_nfkc_darts = build_sp_bpe_tokenizer_blob(
            spiece_path, vocab_size, v4=is_v4
        )
    elif use_unigram_json:
        tok_blob, ht_mask, has_dummy_prefix = build_unigram_tokenizer_json_blob(tj_path, vocab_size, v4=is_v4)
    elif use_unigram_sp:
        tok_blob, ht_mask = build_unigram_tokenizer_blob(sp_path, vocab_size, v4=is_v4)
    else:
        ht_bits = 18 if is_smolvlm else BPE_HT_BITS
        tok_blob, ht_mask = build_bpe_tokenizer_blob(tj_path, vocab_size, ht_bits=ht_bits, v4=is_v4)

    # EOS / BOS token IDs
    bos_cfg = cfg.get("bos_token_id", None)
    bos_id = int(bos_cfg) if isinstance(bos_cfg, int) else 0xFFFFFFFF
    if is_smolvlm:
        eos_1 = 49279  # <end_of_utterance>
        eos_2 = int(cfg.get("eos_token_id", 2))  # <|im_end|>
    else:
        eos_cfg = cfg.get("eos_token_id", 3 if is_gpt2 else (2 if use_unigram else 151645))
        if isinstance(eos_cfg, list):
            eos_1 = int(eos_cfg[0])
            eos_2 = int(eos_cfg[1]) if len(eos_cfg) > 1 else eos_1
        else:
            eos_1 = int(eos_cfg)
            eos_2 = eos_1 if (use_unigram or is_gpt2) else 151643

    resolved_name = model_name or infer_model_name(
        model_dir, dim, is_smolvlm, has_chat_llmjp, use_unigram, is_gpt2=is_gpt2, use_sp_bpe=use_sp_bpe
    )
    chat_blob = (
        build_chat_spec_v4(
            is_smolvlm, has_chat_llmjp, use_unigram, eos_1, is_gpt2=is_gpt2, use_sp_bpe=use_sp_bpe
        )
        if is_v4
        else b""
    )

    print(
        f"Model config: name={resolved_name!r}, format=v{version}, gpt2={is_gpt2}, dim={dim}, hidden={hidden_dim}, layers={n_layers}, "
        f"heads={n_heads}Q/{n_kv_heads}KV, head_dim={head_dim}, vocab={vocab_size}, max_seq={max_seq_len}, "
        f"tie_emb={tie_emb}, qk_norm={has_qk_norm}, unigram={use_unigram}, sp_bpe={use_sp_bpe}, "
        f"dummy_prefix={has_dummy_prefix}, rem_extra_ws={remove_extra_ws}, nfkc_darts={has_nfkc_darts}, "
        f"chat_llmjp={has_chat_llmjp}, smolvlm={is_smolvlm}, "
        f"eps={rms_norm_eps}, rope_theta={rope_theta}, bos={bos_id}, eos=({eos_1},{eos_2})"
    )

    payload_crc32 = 0
    full_crc32 = 0
    off_chat_spec = 0
    off_wpe = 0
    try:
        with open(out_path, "wb+") as out:
            # Reserve header (256B for v4, 128B for v1-v3)
            out.write(b"\x00" * (HEADER_V4_SIZE if is_v4 else HEADER_SIZE))

            # 1. Tokenizer section
            off_tokenizer = pad64(out)
            out.write(tok_blob)

            # 1b. Chat specification section (CHATH_V4)
            if is_v4 and chat_blob:
                off_chat_spec = pad64(out)
                out.write(chat_blob)

            # 2. Embeddings (and optional GPT-2 learned WPE)
            off_embed = pad64(out)
            if is_gpt2:
                emb = reader.read_f32("transformer.wte.weight")
                assert emb.shape == (vocab_size, dim), f"Unexpected wte shape {emb.shape}"
                print(f"Quantizing transformer.wte.weight {emb.shape} -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
                out.write(quantize_matrix_q8_0_row_split(emb, scale_dtype=scale_dtype))
                del emb

                off_wpe = pad64(out)
                wpe = reader.read_f32("transformer.wpe.weight")
                assert wpe.shape == (max_seq_len, dim), f"Unexpected wpe shape {wpe.shape}"
                print(f"Writing transformer.wpe.weight {wpe.shape} as FP32 ({wpe.nbytes:,} B)...")
                out.write(wpe.astype("<f4").tobytes())
                del wpe
            else:
                emb = reader.read_f32(f"{txt_pfx}.embed_tokens.weight")
                assert emb.shape == (vocab_size, dim), f"Unexpected embed shape {emb.shape}"
                if "lm_head.weight" in reader and tie_emb:
                    lmh = reader.read_f32("lm_head.weight")
                    max_diff = float(np.max(np.abs(emb - lmh)))
                    assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
                    print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
                    del lmh
                print(f"Quantizing embed_tokens {emb.shape} -> Q8_0 (scale_dtype={scale_dtype}, v{version})...")
                out.write(quantize_matrix_q8_0_row_split(emb, scale_dtype=scale_dtype))
                del emb

            # 3. Transformer layers (fixed 64-byte aligned stride, Design §4.4)
            off_layers = pad64(out)
            layer_stride = 0
            for l in range(n_layers):
                layer_start = pad64(out)
                if is_gpt2:
                    prefix = f"transformer.h.{l}"
                    ln1_w = reader.read_f32(f"{prefix}.ln_1.weight")
                    ln1_b = reader.read_f32(f"{prefix}.ln_1.bias")
                    ln2_w = reader.read_f32(f"{prefix}.ln_2.weight")
                    ln2_b = reader.read_f32(f"{prefix}.ln_2.bias")
                    c_attn_b = reader.read_f32(f"{prefix}.attn.c_attn.bias")
                    c_proj_b = reader.read_f32(f"{prefix}.attn.c_proj.bias")
                    c_fc_b = reader.read_f32(f"{prefix}.mlp.c_fc.bias")
                    mlp_proj_b = reader.read_f32(f"{prefix}.mlp.c_proj.bias")
                    assert ln1_w.shape == (dim,) and ln1_b.shape == (dim,)
                    assert ln2_w.shape == (dim,) and ln2_b.shape == (dim,)
                    assert c_attn_b.shape == (3 * dim,) and c_proj_b.shape == (dim,)
                    assert c_fc_b.shape == (hidden_dim,) and mlp_proj_b.shape == (dim,)
                    # Norm weights & biases
                    for vec in (ln1_w, ln1_b, ln2_w, ln2_b):
                        out.write(vec.astype("<f4").tobytes())
                    # Linear biases (64B aligned)
                    pad64(out)
                    for vec in (c_attn_b, c_proj_b, c_fc_b, mlp_proj_b):
                        out.write(vec.astype("<f4").tobytes())

                    # Conv1D weights [in, out] -> transpose to [out, in] for row-major Q8_0
                    gpt2_proj_specs = [
                        (f"{prefix}.attn.c_attn.weight", (dim, 3 * dim)),
                        (f"{prefix}.attn.c_proj.weight", (dim, dim)),
                        (f"{prefix}.mlp.c_fc.weight", (dim, hidden_dim)),
                        (f"{prefix}.mlp.c_proj.weight", (hidden_dim, dim)),
                    ]
                    for name, expected_in_out in gpt2_proj_specs:
                        pad64(out)
                        mat = reader.read_f32(name)
                        assert mat.shape == expected_in_out, f"{name}: got {mat.shape}, expected {expected_in_out}"
                        mat_t = np.ascontiguousarray(mat.T)
                        out.write(quantize_matrix_q8_0_row_split(mat_t, scale_dtype=scale_dtype))
                        del mat, mat_t
                else:
                    prefix = f"{txt_pfx}.layers.{l}"

                    in_norm = reader.read_f32(f"{prefix}.input_layernorm.weight")
                    post_norm = reader.read_f32(f"{prefix}.post_attention_layernorm.weight")
                    assert in_norm.shape == (dim,)
                    assert post_norm.shape == (dim,)

                    out.write(in_norm.astype("<f4").tobytes())
                    if has_qk_norm:
                        q_norm = reader.read_f32(f"{prefix}.self_attn.q_norm.weight")
                        k_norm = reader.read_f32(f"{prefix}.self_attn.k_norm.weight")
                        assert q_norm.shape == (head_dim,)
                        assert k_norm.shape == (head_dim,)
                        out.write(q_norm.astype("<f4").tobytes())
                        out.write(k_norm.astype("<f4").tobytes())
                    out.write(post_norm.astype("<f4").tobytes())

                    # 7 Q8_0 projection matrices in fixed order
                    proj_specs = [
                        (f"{prefix}.self_attn.q_proj.weight", (n_heads * head_dim, dim)),
                        (f"{prefix}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim)),
                        (f"{prefix}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim)),
                        (f"{prefix}.self_attn.o_proj.weight", (dim, n_heads * head_dim)),
                        (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim)),
                        (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim)),
                        (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim)),
                    ]
                    for name, expected_shape in proj_specs:
                        pad64(out)
                        mat = reader.read_f32(name)
                        assert mat.shape == expected_shape, f"{name}: got {mat.shape}, expected {expected_shape}"
                        out.write(quantize_matrix_q8_0_row_split(mat, scale_dtype=scale_dtype))

                layer_end = pad64(out)
                this_stride = layer_end - layer_start
                if l == 0:
                    layer_stride = this_stride
                else:
                    assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

                if (l + 1) % 6 == 0 or l == n_layers - 1:
                    print(f"  Exported text layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

            # 4. Final Norm
            off_final_norm = pad64(out)
            if is_gpt2:
                ln_f_w = reader.read_f32("transformer.ln_f.weight")
                ln_f_b = reader.read_f32("transformer.ln_f.bias")
                assert ln_f_w.shape == (dim,) and ln_f_b.shape == (dim,)
                out.write(ln_f_w.astype("<f4").tobytes())
                out.write(ln_f_b.astype("<f4").tobytes())
            else:
                final_norm = reader.read_f32(f"{txt_pfx}.norm.weight")
                assert final_norm.shape == (dim,)
                out.write(final_norm.astype("<f4").tobytes())

            # 5. Untied LM head (if tie_word_embeddings == false)
            off_lm_head = 0
            if not tie_emb:
                off_lm_head = pad64(out)
                lmh = reader.read_f32("lm_head.weight")
                assert lmh.shape == (vocab_size, dim), f"Unexpected lm_head shape {lmh.shape}"
                print(f"Quantizing untied lm_head {lmh.shape} -> Q8_0 (scale_dtype={scale_dtype})...")
                out.write(quantize_matrix_q8_0_row_split(lmh, scale_dtype=scale_dtype))
                del lmh

            # 6. Optional Vision + Connector section (SmolVLM / Idefics3)
            off_vision = 0
            if is_smolvlm:
                off_vision = pad64(out)
                v_dim = int(vcfg["hidden_size"])
                v_hidden = int(vcfg["intermediate_size"])
                v_layers = int(vcfg["num_hidden_layers"])
                v_heads = int(vcfg["num_attention_heads"])
                v_head_dim = v_dim // v_heads
                v_img_size = int(vcfg["image_size"])
                v_patch_size = int(vcfg["patch_size"])
                v_scale_factor = int(root_cfg["scale_factor"])
                v_ln_eps = float(vcfg["layer_norm_eps"])
                v_img_tok_id = int(root_cfg["image_token_id"])
                v_grid = v_img_size // v_patch_size
                v_n_patches = v_grid * v_grid
                v_n_img_toks = v_n_patches // (v_scale_factor * v_scale_factor)
                patch_in_dim = 3 * v_patch_size * v_patch_size
                conn_in_dim = v_dim * v_scale_factor * v_scale_factor

                print(
                    f"Exporting Vision+Connector: dim={v_dim}, hidden={v_hidden}, layers={v_layers}, "
                    f"heads={v_heads}, img={v_img_size}, patch={v_patch_size}, n_patches={v_n_patches}, "
                    f"scale={v_scale_factor}, img_toks={v_n_img_toks} (id={v_img_tok_id})"
                )

                # Reserve 128-byte Vision header
                out.write(b"\x00" * VISION_HEADER_SIZE)

                # Patch embedding weight [v_dim, 3*p*p] Q8_0 + bias [v_dim] FP32
                v_off_patch_w = pad64(out) - off_vision
                pw = reader.read_f32("model.vision_model.embeddings.patch_embedding.weight")
                assert pw.shape == (v_dim, 3, v_patch_size, v_patch_size)
                out.write(quantize_matrix_q8_0_row_split(pw.reshape(v_dim, patch_in_dim), scale_dtype=scale_dtype))
                del pw

                v_off_patch_b = pad64(out) - off_vision
                pb = reader.read_f32("model.vision_model.embeddings.patch_embedding.bias")
                assert pb.shape == (v_dim,)
                out.write(pb.astype("<f4").tobytes())

                # Position embedding [v_n_patches, v_dim] FP32 (exact, direct vec_add_avx2)
                v_off_pos_emb = pad64(out) - off_vision
                pos_emb = reader.read_f32("model.vision_model.embeddings.position_embedding.weight")
                assert pos_emb.shape == (v_n_patches, v_dim)
                out.write(pos_emb.astype("<f4").tobytes())
                del pos_emb

                # Vision encoder layers (fixed 64-byte aligned stride)
                v_off_layers = pad64(out) - off_vision
                v_layer_stride = 0
                for vl in range(v_layers):
                    vl_start = pad64(out)
                    vpfx = f"model.vision_model.encoder.layers.{vl}"
                    # 10 FP32 vectors (norm weights/biases + proj biases)
                    vec_specs = [
                        (f"{vpfx}.layer_norm1.weight", (v_dim,)),
                        (f"{vpfx}.layer_norm1.bias", (v_dim,)),
                        (f"{vpfx}.layer_norm2.weight", (v_dim,)),
                        (f"{vpfx}.layer_norm2.bias", (v_dim,)),
                        (f"{vpfx}.self_attn.q_proj.bias", (v_dim,)),
                        (f"{vpfx}.self_attn.k_proj.bias", (v_dim,)),
                        (f"{vpfx}.self_attn.v_proj.bias", (v_dim,)),
                        (f"{vpfx}.self_attn.out_proj.bias", (v_dim,)),
                        (f"{vpfx}.mlp.fc1.bias", (v_hidden,)),
                        (f"{vpfx}.mlp.fc2.bias", (v_dim,)),
                    ]
                    for vname, vshape in vec_specs:
                        v = reader.read_f32(vname)
                        assert v.shape == vshape, f"{vname}: {v.shape} != {vshape}"
                        out.write(v.astype("<f4").tobytes())

                    # 6 Q8_0 matrices (q/k/v contiguous, then out, fc1, fc2)
                    vmat_specs = [
                        (f"{vpfx}.self_attn.q_proj.weight", (v_dim, v_dim)),
                        (f"{vpfx}.self_attn.k_proj.weight", (v_dim, v_dim)),
                        (f"{vpfx}.self_attn.v_proj.weight", (v_dim, v_dim)),
                        (f"{vpfx}.self_attn.out_proj.weight", (v_dim, v_dim)),
                        (f"{vpfx}.mlp.fc1.weight", (v_hidden, v_dim)),
                        (f"{vpfx}.mlp.fc2.weight", (v_dim, v_hidden)),
                    ]
                    for vname, vshape in vmat_specs:
                        pad64(out)
                        vm = reader.read_f32(vname)
                        assert vm.shape == vshape, f"{vname}: {vm.shape} != {vshape}"
                        out.write(quantize_matrix_q8_0_row_split(vm, scale_dtype=scale_dtype))

                    vl_end = pad64(out)
                    vl_stride = vl_end - vl_start
                    if vl == 0:
                        v_layer_stride = vl_stride
                    else:
                        assert vl_stride == v_layer_stride, f"Vision layer {vl} stride mismatch"
                    if (vl + 1) % 4 == 0 or vl == v_layers - 1:
                        print(f"  Exported vision layer {vl + 1}/{v_layers} (stride={v_layer_stride:,} B)")

                # Post LayerNorm weight & bias (contiguous in v4: post_ln.b follows post_ln.w directly)
                v_off_post_ln_w = pad64(out) - off_vision
                plw = reader.read_f32("model.vision_model.post_layernorm.weight")
                assert plw.shape == (v_dim,)
                out.write(plw.astype("<f4").tobytes())

                v_off_post_ln_b = (out.tell() if is_v4 else pad64(out)) - off_vision
                plb = reader.read_f32("model.vision_model.post_layernorm.bias")
                assert plb.shape == (v_dim,)
                out.write(plb.astype("<f4").tobytes())

                # Connector modality_projection.proj.weight [dim, conn_in_dim] Q8_0 (no bias)
                v_off_conn_w = pad64(out) - off_vision
                cw = reader.read_f32("model.connector.modality_projection.proj.weight")
                assert cw.shape == (dim, conn_in_dim), f"Connector shape {cw.shape} != {(dim, conn_in_dim)}"
                out.write(quantize_matrix_q8_0_row_split(cw, scale_dtype=scale_dtype))
                del cw

                # Fill 128-byte Vision header
                if is_v4:
                    # VHDR_V4: file-start-relative offsets (design §4.3C)
                    vhdr = struct.pack(
                        "<4sIIIIIIIIIfIIIBBBBBBHQQQQQQQII",
                        b"VISN",
                        1,
                        v_dim,
                        v_hidden,
                        v_layers,
                        v_heads,
                        v_head_dim,
                        v_img_size,
                        v_patch_size,
                        v_scale_factor,
                        v_ln_eps,
                        v_img_tok_id,
                        v_n_patches,
                        v_n_img_toks,
                        0,  # v_enc_type: SigLIP_ViT
                        0,  # v_proj_type: PixelShuffle_Linear
                        0,  # v_norm_type: LayerNorm
                        0,  # v_act_type: GELU_tanh
                        0,  # v_pos_type: Learned_2D_Abs
                        0,  # v_norm_rgb: Minus1_Plus1
                        (1 << 2) | (1 << 3),  # has_post_ln | has_patch_bias
                        off_vision + v_off_patch_w,
                        off_vision + v_off_patch_b,
                        off_vision + v_off_pos_emb,
                        off_vision + v_off_layers,
                        v_layer_stride,
                        off_vision + v_off_post_ln_w,
                        off_vision + v_off_conn_w,
                        0,  # v_proj_hidden
                        0,  # v_reserved
                    )
                else:
                    vhdr = struct.pack(
                        "<IIIIIIIIfIIIQQQQQQQQ16s",
                        v_dim,
                        v_hidden,
                        v_layers,
                        v_heads,
                        v_head_dim,
                        v_img_size,
                        v_patch_size,
                        v_scale_factor,
                        v_ln_eps,
                        v_img_tok_id,
                        v_n_patches,
                        v_n_img_toks,
                        v_off_patch_w,
                        v_off_patch_b,
                        v_off_pos_emb,
                        v_off_layers,
                        v_layer_stride,
                        v_off_post_ln_w,
                        v_off_post_ln_b,
                        v_off_conn_w,
                        b"\x00" * 16,
                    )
                assert len(vhdr) == VISION_HEADER_SIZE
                end_pos = pad64(out)
                out.seek(off_vision)
                out.write(vhdr)
                out.seek(end_pos)

            file_size = pad64(out)

            if is_v4:
                # Stream-compute payload CRC32 over bytes [256 .. file_size)
                out.flush()
                out.seek(HEADER_V4_SIZE)
                crc = 0
                while True:
                    chunk = out.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    crc = zlib.crc32(chunk, crc)
                payload_crc32 = crc & 0xFFFFFFFF

                if use_sp_bpe:
                    tok_family = TOK_FAM_SP_BPE
                    tok_pretok = TOK_PRE_SP_METASPACE
                    tok_norm = TOK_NORM_NMT_NFKC_DARTS if has_nfkc_darts else TOK_NORM_NONE
                elif use_unigram:
                    tok_family = TOK_FAM_SP_UNIGRAM
                    tok_pretok = TOK_PRE_SP_METASPACE
                    tok_norm = TOK_NORM_NONE
                else:
                    tok_family = TOK_FAM_BYTE_BPE
                    tok_pretok = TOK_PRE_GPT2_DIGITS if is_smolvlm else TOK_PRE_NONE
                    tok_norm = TOK_NORM_NONE

                norm_type = NORM_LAYERNORM if is_gpt2 else NORM_RMS
                act_type = ACT_GELU_TANH if is_gpt2 else ACT_SWIGLU
                pos_type = POS_LEARNED_WPE if is_gpt2 else POS_ROPE_SPLITHALF

                tok_flags = (
                    (TOK_FLAG_DUMMY_PREFIX if has_dummy_prefix else 0)
                    | (TOK_FLAG_BYTE_FALLBACK if use_unigram else 0)
                    | (TOK_FLAG_REMOVE_EXTRA_WS if remove_extra_ws else 0)
                )
                arch_flags = (
                    (ARCH_FLAG_TIED_EMB if tie_emb else 0)
                    | (ARCH_FLAG_QK_NORM if has_qk_norm else 0)
                    | (ARCH_FLAG_QKV_BIAS if is_gpt2 else 0)
                    | (ARCH_FLAG_O_BIAS if is_gpt2 else 0)
                    | (ARCH_FLAG_MLP_BIAS if is_gpt2 else 0)
                    | (ARCH_FLAG_HAS_VISION if is_smolvlm else 0)
                    | (ARCH_FLAG_HAS_CHAT_SPEC if off_chat_spec else 0)
                )
                quant_type = QUANT_Q8_0_FP16 if use_fp16 else QUANT_Q8_0_FP32
                name_bytes = resolved_name.encode("utf-8")[:31]
                name_padded = name_bytes + b"\x00" * (32 - len(name_bytes))

                header = struct.pack(
                    "<4sIIIIIIIIIffIIIIBBBBBBBBBBHIffIIffffIIQQQQQQQQQQQQQ32s",
                    MAGIC,
                    VERSION_V4,
                    dim,
                    hidden_dim,
                    n_layers,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    vocab_size,
                    max_seq_len,
                    rms_norm_eps,
                    rope_theta,
                    eos_1,
                    eos_2,
                    bos_id,
                    HEADER_V4_SIZE,
                    norm_type,
                    act_type,
                    pos_type,
                    ROPE_SCALE_NONE,
                    BLOCK_PRENORM_SERIAL,
                    quant_type,
                    tok_family,
                    tok_pretok,
                    tok_norm,
                    tok_flags,
                    arch_flags,
                    0,            # rotary_ndims (0 = full head_dim)
                    0.0,          # rope_local_theta
                    1.0,          # rope_scale_factor
                    0,            # sliding_window
                    0,            # swa_pattern
                    0.0,          # emb_scale
                    0.0,          # attn_logit_cap
                    0.0,          # final_logit_cap
                    0.0,          # attn_scale
                    ht_mask,
                    payload_crc32,
                    file_size,
                    off_tokenizer,
                    off_chat_spec,
                    off_embed,
                    off_wpe,
                    off_layers,
                    layer_stride,
                    off_final_norm,
                    off_lm_head,
                    off_vision,
                    0,            # off_layer_map
                    0,            # off_rope_ext
                    0,            # reserved_off
                    name_padded,
                )
                assert len(header) == HEADER_V4_SIZE, f"Unexpected v4 header size {len(header)}"
                out.seek(0)
                out.write(header)
                out.flush()
                # Also compute full-file CRC32 for bridge transfer logging
                out.seek(0)
                fcrc = 0
                while True:
                    chunk = out.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    fcrc = zlib.crc32(chunk, fcrc)
                full_crc32 = fcrc & 0xFFFFFFFF
                flags = arch_flags
            else:
                # Write 128-byte v1-v3 legacy header
                flags = (
                    (FLAG_TIED_EMB if tie_emb else 0)
                    | (FLAG_QK_NORM if has_qk_norm else 0)
                    | (FLAG_FP16_SCALES if use_fp16 else 0)
                    | (FLAG_UNIGRAM if use_unigram else 0)
                    | (FLAG_DUMMY_PREFIX if has_dummy_prefix else 0)
                    | (FLAG_CHAT_LLMJP if has_chat_llmjp else 0)
                    | (FLAG_SMOLVLM if is_smolvlm else 0)
                )
                header = struct.pack(
                    "<4sIIIIIIIIIffIIIIQQQQQQQQ",
                    MAGIC,
                    version,
                    dim,
                    hidden_dim,
                    n_layers,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    vocab_size,
                    max_seq_len,
                    rms_norm_eps,
                    rope_theta,
                    eos_1,
                    eos_2,
                    ht_mask,
                    flags,
                    off_tokenizer,
                    off_embed,
                    off_layers,
                    layer_stride,
                    off_final_norm,
                    file_size,
                    off_lm_head,
                    off_vision,
                )
                assert len(header) == HEADER_SIZE
                out.seek(0)
                out.write(header)
    finally:
        reader.close()

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (name={resolved_name!r}, scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Source BF16  : {reader.total_bytes:,} bytes ({reader.total_bytes / (1024**2):.2f} MiB)")
    print(f"  Exported size: {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  Compression  : {file_size / reader.total_bytes * 100:.2f}% of BF16 safetensors")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    if is_v4:
        print(f"  off_chat_spec: {off_chat_spec:,}")
        print(f"  payload_crc32: 0x{payload_crc32:08x} | full_crc32: 0x{full_crc32:08x}")
    print(f"  off_embed    : {off_embed:,}")
    if off_wpe:
        print(f"  off_wpe      : {off_wpe:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    print(f"  off_lm_head  : {off_lm_head:,}")
    print(f"  off_vision   : {off_vision:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export HF safetensors to .asmbin v4/v3 Q8_0")
    ap.add_argument("--model-dir", default="models/sarashina2.2-0.5b-bf16", help="Directory containing config.json, *.safetensors, tokenizer.model/tokenizer.json")
    ap.add_argument("--out", default="models/sarashina2.2-0.5b-q8_0.v4.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16", help="Per-block Q8_0 scale dtype (fp16 compact, fp32 legacy)")
    ap.add_argument("--format", choices=["v4", "v3"], default="v4", help="Output package format (default: v4)")
    ap.add_argument("--model-name", default=None, help="Override UTF-8 model_name (max 31 bytes) in v4 header")
    args = ap.parse_args()
    export_model(
        args.model_dir,
        args.out,
        args.max_seq_len,
        scale_dtype=args.scale_dtype,
        fmt=args.format,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
