// asmbin.h - .asmbin v4 loader & memory layout (zero external deps, optional large pages)
#pragma once
#include "cpu.h"

#pragma pack(push, 1)
struct AsmbinV4Hdr {
    char magic[4];            // "ASML"
    uint32_t version;         // 4
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    float rms_eps;
    float rope_theta;
    uint32_t eos_1;
    uint32_t eos_2;
    uint32_t bos_id;
    uint32_t header_size;     // 256
    uint8_t norm_type;        // 0=RMSNorm, 1=LayerNorm
    uint8_t act_type;         // 0=SwiGLU, 2=GELU_tanh
    uint8_t pos_type;         // 0=RoPE_SplitHalf, 2=Learned_WPE
    uint8_t rope_scale_type;
    uint8_t block_type;
    uint8_t quant_type;       // 0=Q8_0_FP32, 1=Q8_0_FP16, 2=Q4_0_FP16
    uint8_t tok_family;       // 0=ByteBPE, 1=SP_Unigram, 2=SP_BPE
    uint8_t tok_pretok;       // 0=None, 2=GPT2, 3=GPT2_Digits, 6=SP_Metaspace
    uint8_t tok_norm;         // 0=None, 1=NMT_NFKC_Darts
    uint8_t tok_flags;        // b0=dummy_prefix, b1=byte_fallback, b2=remove_extra_ws, b3=split_digits
    uint16_t arch_flags;      // b0=TIED_EMB, b1=QK_NORM, b2=QKV_BIAS, b3=O_BIAS, b4=MLP_BIAS, b7=VISION, b8=CHAT
    uint32_t rotary_ndims;
    float rope_local_theta;
    float rope_scale_factor;
    uint32_t sliding_window;
    uint32_t swa_pattern;
    float emb_scale;
    float attn_logit_cap;
    float final_logit_cap;
    float attn_scale;
    uint32_t ht_mask;
    uint32_t payload_crc32;
    uint64_t file_size;
    uint64_t off_tokenizer;
    uint64_t off_chat_spec;
    uint64_t off_embed;
    uint64_t off_wpe;
    uint64_t off_layers;
    uint64_t layer_stride;
    uint64_t off_final_norm;
    uint64_t off_lm_head;
    uint64_t off_vision;
    uint64_t off_layer_map;
    uint64_t off_rope_ext;
    uint64_t reserved_off;
    char model_name[32];
};

struct TokhV4 {
    uint64_t off_aux;
    uint64_t off_dec_offs;
    uint64_t off_dec_bytes;
    uint64_t off_ht;
    uint64_t off_raw_offs;
    uint64_t off_raw_bytes;
    uint32_t unk_param;       // float unk_score for Unigram, uint32 unk_id for SP_BPE
    uint32_t ht_shift;
    uint16_t max_piece_bytes;
    uint16_t max_piece_chars;
    uint32_t off_b2t_extra;
};

struct ChatSliceSpec {
    uint16_t off_u32;
    uint16_t len_u32;
};

struct ChathV4 {
    char magic[4];            // "CHAT"
    uint16_t version;
    uint16_t flags;           // b0=SINGLE_TURN_RESET, b1=STRIP_FIRST_LEAD_SP, b2=USER_NO_DUMMY_PFX, b3=PREPEND_SPACE_NO_IMG
    ChatSliceSpec slices[8];
    uint64_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(AsmbinV4Hdr) == 256, "AsmbinV4Hdr size");
static_assert(sizeof(TokhV4) == 64, "TokhV4 size");
static_assert(sizeof(ChathV4) == 48, "ChathV4 size");

enum : uint16_t {
    ARCH_TIED_EMB = 1 << 0,
    ARCH_QK_NORM = 1 << 1,
    ARCH_QKV_BIAS = 1 << 2,
    ARCH_O_BIAS = 1 << 3,
    ARCH_MLP_BIAS = 1 << 4,
    ARCH_EMB_SCALE = 1 << 5,
    ARCH_LOGIT_SOFTCAP = 1 << 6,
    ARCH_HAS_VISION = 1 << 7,
    ARCH_HAS_CHAT_SPEC = 1 << 8,
    ARCH_HAS_LAYER_MAP = 1 << 9,
};

enum : uint8_t {
    QUANT_Q8_0_FP32 = 0,
    QUANT_Q8_0_FP16 = 1,
    QUANT_Q4_0_FP16 = 2,
};

enum : uint16_t {
    CHAT_FLAG_SINGLE_TURN_RESET = 1 << 0,
    CHAT_FLAG_STRIP_FIRST_LEAD_SP = 1 << 1,
    CHAT_FLAG_USER_NO_DUMMY_PFX = 1 << 2,
    CHAT_FLAG_PREPEND_SPACE_NO_IMG = 1 << 3,
};

static inline size_t align64(size_t n) { return (n + 63) & ~(size_t)63; }

static inline size_t quant_row_stride(uint8_t quant_type, uint32_t K) {
    if (quant_type == QUANT_Q8_0_FP32) return (size_t)K + (K >> 3);
    if (quant_type == QUANT_Q8_0_FP16) return (size_t)K + (K >> 4);
    if (quant_type == QUANT_Q4_0_FP16) return (size_t)(K >> 1) + (K >> 4);
    return 0;
}

struct LayerPtrs {
    const float* in_norm_w = nullptr;
    const float* in_norm_b = nullptr;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    const float* post_norm_w = nullptr;
    const float* post_norm_b = nullptr;
    const float* qkv_bias = nullptr;
    const float* o_bias = nullptr;
    const float* mlp_up_bias = nullptr;
    const float* mlp_down_bias = nullptr;
    const uint8_t* q_proj = nullptr;
    const uint8_t* k_proj = nullptr;
    const uint8_t* v_proj = nullptr;
    const uint8_t* o_proj = nullptr;
    const uint8_t* gate_proj = nullptr;  // or c_fc
    const uint8_t* up_proj = nullptr;
    const uint8_t* down_proj = nullptr;
};

struct AsmbinFile {
    BigBuf buf;
    AsmbinV4Hdr hdr{};
    std::string path;
    std::string name;
    double load_seconds = 0.0;
    std::vector<LayerPtrs> layers;
    const uint8_t* embed = nullptr;
    const float* wpe = nullptr;
    const float* final_norm = nullptr;
    const uint8_t* lm_head = nullptr;

    void unload() {
        layers.clear();
        buf.release();
        embed = nullptr;
        wpe = nullptr;
        final_norm = nullptr;
        lm_head = nullptr;
    }
    ~AsmbinFile() { unload(); }

    bool load(const std::string& filepath, bool try_large_pages, std::string& err) {
        unload();
        double t0 = now_sec();
        HANDLE fh = CreateFileW(u2w(filepath).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            err = strfmt("Failed to open file: %s (err=%lu)", filepath.c_str(), GetLastError());
            return false;
        }
        LARGE_INTEGER fsz;
        if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 256) {
            CloseHandle(fh);
            err = "File too small for .asmbin v4 header";
            return false;
        }
        DWORD rd = 0;
        if (!ReadFile(fh, &hdr, 256, &rd, nullptr) || rd != 256) {
            CloseHandle(fh);
            err = "Failed to read 256B header";
            return false;
        }
        if (memcmp(hdr.magic, "ASML", 4) != 0 || hdr.version != 4) {
            CloseHandle(fh);
            err = strfmt("Unsupported format (magic=%.4s, version=%u; require .asmbin v4)", hdr.magic, hdr.version);
            return false;
        }
        if (hdr.quant_type > QUANT_Q4_0_FP16) {
            CloseHandle(fh);
            err = strfmt("Unsupported quant_type=%u", hdr.quant_type);
            return false;
        }
        if (hdr.arch_flags & (ARCH_EMB_SCALE | ARCH_LOGIT_SOFTCAP | ARCH_HAS_LAYER_MAP)) {
            CloseHandle(fh);
            err = strfmt("Unsupported arch_flags=0x%04x", hdr.arch_flags);
            return false;
        }
        if ((uint64_t)fsz.QuadPart < hdr.file_size) {
            CloseHandle(fh);
            err = "File truncated relative to header file_size";
            return false;
        }
        buf = big_alloc((size_t)hdr.file_size, try_large_pages);
        if (!buf.p) {
            CloseHandle(fh);
            err = strfmt("Out of memory allocating %llu bytes", (unsigned long long)hdr.file_size);
            return false;
        }
        memcpy(buf.p, &hdr, 256);
        uint64_t pos = 256;
        while (pos < hdr.file_size) {
            DWORD chunk = (DWORD)std::min<uint64_t>(hdr.file_size - pos, 64ULL << 20);
            if (!ReadFile(fh, buf.p + pos, chunk, &rd, nullptr) || rd == 0) {
                CloseHandle(fh);
                unload();
                err = strfmt("ReadFile failed at offset %llu", (unsigned long long)pos);
                return false;
            }
            pos += rd;
        }
        CloseHandle(fh);

        path = filepath;
        char nbuf[33] = {0};
        memcpy(nbuf, hdr.model_name, 32);
        name = nbuf;
        if (name.empty()) name = base_name(filepath);

        embed = buf.p + hdr.off_embed;
        wpe = hdr.off_wpe ? (const float*)(buf.p + hdr.off_wpe) : nullptr;
        final_norm = (const float*)(buf.p + hdr.off_final_norm);
        lm_head = (hdr.arch_flags & ARCH_TIED_EMB) ? embed : (const uint8_t*)(buf.p + hdr.off_lm_head);

        // Precompute layer pointers
        layers.resize(hdr.n_layers);
        uint32_t q_dim = hdr.n_heads * hdr.head_dim;
        uint32_t kv_dim = hdr.n_kv_heads * hdr.head_dim;
        size_t dim_stride = quant_row_stride(hdr.quant_type, hdr.dim);
        size_t q_stride = quant_row_stride(hdr.quant_type, q_dim);

        for (uint32_t l = 0; l < hdr.n_layers; l++) {
            LayerPtrs& lp = layers[l];
            size_t off = (size_t)hdr.off_layers + (size_t)l * hdr.layer_stride;
            lp.in_norm_w = (const float*)(buf.p + off);
            off += hdr.dim * 4;
            if (hdr.norm_type == 1) {
                lp.in_norm_b = (const float*)(buf.p + off);
                off += hdr.dim * 4;
            }
            if (hdr.arch_flags & ARCH_QK_NORM) {
                lp.q_norm_w = (const float*)(buf.p + off);
                off += hdr.head_dim * 4;
                lp.k_norm_w = (const float*)(buf.p + off);
                off += hdr.head_dim * 4;
            }
            lp.post_norm_w = (const float*)(buf.p + off);
            off += hdr.dim * 4;
            if (hdr.norm_type == 1) {
                lp.post_norm_b = (const float*)(buf.p + off);
                off += hdr.dim * 4;
            }
            if (hdr.arch_flags & (ARCH_QKV_BIAS | ARCH_O_BIAS | ARCH_MLP_BIAS)) {
                off = align64(off);
                if (hdr.arch_flags & ARCH_QKV_BIAS) {
                    lp.qkv_bias = (const float*)(buf.p + off);
                    off += (q_dim + 2 * kv_dim) * 4;
                }
                if (hdr.arch_flags & ARCH_O_BIAS) {
                    lp.o_bias = (const float*)(buf.p + off);
                    off += hdr.dim * 4;
                }
                if (hdr.arch_flags & ARCH_MLP_BIAS) {
                    lp.mlp_up_bias = (const float*)(buf.p + off);
                    off += ((hdr.act_type == 0) ? 2 * hdr.hidden_dim : hdr.hidden_dim) * 4;
                    lp.mlp_down_bias = (const float*)(buf.p + off);
                    off += hdr.dim * 4;
                }
            }
            off = align64(off);
            lp.q_proj = buf.p + off;
            off = align64(off + (size_t)q_dim * dim_stride);
            lp.k_proj = buf.p + off;
            off = align64(off + (size_t)kv_dim * dim_stride);
            lp.v_proj = buf.p + off;
            off = align64(off + (size_t)kv_dim * dim_stride);
            lp.o_proj = buf.p + off;
            off = align64(off + (size_t)hdr.dim * q_stride);
            lp.gate_proj = buf.p + off;
            off = align64(off + (size_t)hdr.hidden_dim * dim_stride);
            if (hdr.act_type == 0) {
                lp.up_proj = buf.p + off;
                off = align64(off + (size_t)hdr.hidden_dim * dim_stride);
            }
            lp.down_proj = buf.p + off;
        }
        load_seconds = now_sec() - t0;
        return true;
    }
};
