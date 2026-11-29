// kernels.h - AVX2 + AVX-512 runtime-dispatched Q8_0 / Q4_0 GEMV & batched GEMM kernels
#pragma once
#include "asmbin.h"
#include "threadpool.h"

#ifdef __GNUC__
#define TGT_AVX2 __attribute__((target("avx2,fma,f16c")))
#define TGT_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma,f16c")))
#else
#define TGT_AVX2
#define TGT_AVX512
#endif

static constexpr uint32_t MAX_QUANT_K = 32768;
static constexpr uint32_t PREFILL_BM = 8;

struct QuantVec {
    alignas(64) int8_t q[MAX_QUANT_K];
    alignas(64) float s[MAX_QUANT_K / 32];
    alignas(64) int32_t sum8[MAX_QUANT_K / 32];  // 8 * sum(q[0..31]) for Q4_0 zero-point correction
};

TGT_AVX2 static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    lo = _mm_add_ps(lo, hi);
    hi = _mm_movehl_ps(lo, lo);
    lo = _mm_add_ps(lo, hi);
    hi = _mm_shuffle_ps(lo, lo, 0x55);
    lo = _mm_add_ss(lo, hi);
    return _mm_cvtss_f32(lo);
}

TGT_AVX2 static void quantize_x_avx2(const float* x, uint32_t K, QuantVec& out) {
    uint32_t nb = K >> 5;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i min_i8 = _mm256_set1_epi8(-127);
    const __m256i ones_i8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (uint32_t b = 0; b < nb; b++) {
        const float* xp = x + b * 32;
        __m256 x0 = _mm256_loadu_ps(xp);
        __m256 x1 = _mm256_loadu_ps(xp + 8);
        __m256 x2 = _mm256_loadu_ps(xp + 16);
        __m256 x3 = _mm256_loadu_ps(xp + 24);

        __m256 m0 = _mm256_max_ps(_mm256_and_ps(x0, abs_mask), _mm256_and_ps(x1, abs_mask));
        __m256 m1 = _mm256_max_ps(_mm256_and_ps(x2, abs_mask), _mm256_and_ps(x3, abs_mask));
        __m256 m = _mm256_max_ps(m0, m1);
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 0x01));
        float amax = _mm_cvtss_f32(m128);

        out.s[b] = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        __m256 vinv = _mm256_set1_ps(inv);

        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(x0, vinv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(x1, vinv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(x2, vinv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(x3, vinv));

        __m256i p01 = _mm256_packs_epi32(i0, i1);
        __m256i p23 = _mm256_packs_epi32(i2, i3);
        __m256i q8 = _mm256_packs_epi16(p01, p23);
        q8 = _mm256_permutevar8x32_epi32(q8, perm);
        q8 = _mm256_max_epi8(q8, min_i8);
        _mm256_store_si256((__m256i*)(out.q + b * 32), q8);

        // Compute 8 * sum(q8) for fast Q4_0 zero-point correction
        __m256i s16 = _mm256_maddubs_epi16(ones_i8, q8);
        __m256i s32 = _mm256_madd_epi16(s16, ones_i16);
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
        out.sum8[b] = _mm_cvtsi128_si32(s128) * 8;
    }
}

// ---------------- Q8_0 GEMV (AVX2, 2-row unrolled) ----------------
TGT_AVX2 static inline float dot_q8_row_avx2(const uint8_t* row, const QuantVec& x, uint32_t K, bool fp16_scales) {
    const uint32_t nb = K >> 5;
    const uint8_t* sp = row + K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        size_t off = (size_t)b * 32;
        _mm_prefetch((const char*)(sp + off), _MM_HINT_T0);
        _mm_prefetch((const char*)(sp + off + 64), _MM_HINT_T0);
        __m128 sc = fp16_scales ? _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(sp + b * 2)))
                                : _mm_loadu_ps((const float*)(sp + b * 4));
        sc = _mm_mul_ps(sc, _mm_load_ps(x.s + b));
        __m256 sc256 = _mm256_castps128_ps256(sc);
        sc256 = _mm256_insertf128_ps(sc256, sc, 1);

        __m256i x0 = _mm256_load_si256((const __m256i*)(x.q + off));
        __m256i x1 = _mm256_load_si256((const __m256i*)(x.q + off + 32));
        __m256i w0 = _mm256_loadu_si256((const __m256i*)(row + off));
        __m256i w1 = _mm256_loadu_si256((const __m256i*)(row + off + 32));
        __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x0), _mm256_sign_epi8(w0, x0)), ones16);
        __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x1), _mm256_sign_epi8(w1, x1)), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_permute_ps(sc256, 0x00), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_permute_ps(sc256, 0x55), acc1);

        __m256i x2 = _mm256_load_si256((const __m256i*)(x.q + off + 64));
        __m256i x3 = _mm256_load_si256((const __m256i*)(x.q + off + 96));
        __m256i w2 = _mm256_loadu_si256((const __m256i*)(row + off + 64));
        __m256i w3 = _mm256_loadu_si256((const __m256i*)(row + off + 96));
        __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x2), _mm256_sign_epi8(w2, x2)), ones16);
        __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x3), _mm256_sign_epi8(w3, x3)), ones16);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), _mm256_permute_ps(sc256, 0xAA), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), _mm256_permute_ps(sc256, 0xFF), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; b < nb; b++) {
        float sw;
        if (fp16_scales) { uint16_t h; memcpy(&h, sp + b * 2, 2); sw = _cvtsh_ss(h); }
        else memcpy(&sw, sp + b * 4, 4);
        __m256i xb = _mm256_load_si256((const __m256i*)(x.q + b * 32));
        __m256i wb = _mm256_loadu_si256((const __m256i*)(row + b * 32));
        __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(xb), _mm256_sign_epi8(wb, xb)), ones16);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_set1_ps(sw * x.s[b]), acc0);
    }
    return hsum256_ps(acc0);
}

TGT_AVX2 static void matmul_q8_0_avx2(const uint8_t* W, const QuantVec& x, float* out,
                                      uint32_t K, uint32_t r0, uint32_t r1, bool fp16_scales) {
    const uint32_t nb = K >> 5;
    const size_t stride = fp16_scales ? (K + nb * 2) : (K + nb * 4);
    for (uint32_t r = r0; r < r1; r++) {
        out[r] = dot_q8_row_avx2(W + (size_t)r * stride, x, K, fp16_scales);
    }
}

// ---------------- Q4_0 GEMV (AVX2) ----------------
// Block layout (16B): byte j (0..15) lo nibble = elem j, hi nibble = elem j+16, stored as (q+8) in [0..15].
// dot(w - 8, x) = dot_u8_i8(w, x) - 8 * sum(x)
TGT_AVX2 static void matmul_q4_0_avx2(const uint8_t* W, const QuantVec& x, float* out,
                                      uint32_t K, uint32_t r0, uint32_t r1) {
    const uint32_t nb = K >> 5;
    const uint32_t kb = K >> 1;
    const size_t stride = kb + nb * 2;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t* row = W + (size_t)r * stride;
        const uint8_t* sp = row + kb;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();

        uint32_t b = 0;
        for (; b + 4 <= nb; b += 4) {
            size_t qoff = (size_t)b * 16;
            _mm_prefetch((const char*)(sp + qoff), _MM_HINT_T0);

            __m128i hs = _mm_loadl_epi64((const __m128i*)(sp + b * 2));
            __m128 sc = _mm_mul_ps(_mm_cvtph_ps(hs), _mm_load_ps(x.s + b));
            float s0 = _mm_cvtss_f32(sc);
            float s1 = _mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0x55));
            float s2 = _mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0xAA));
            float s3 = _mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0xFF));

            auto do_blk = [&](uint32_t bi, float s, __m256& acc) {
                __m128i p = _mm_loadu_si128((const __m128i*)(row + (b + bi) * 16));
                __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), mask4);
                __m256i xv = _mm256_load_si256((const __m256i*)(x.q + (b + bi) * 32));
                __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones16);
                // Subtract 8*sum(x) from lane 0 only (so horizontal sum subtracts once)
                __m256i sub = _mm256_castsi128_si256(_mm_cvtsi32_si128(x.sum8[b + bi]));
                prod = _mm256_sub_epi32(prod, sub);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(s), acc);
            };
            do_blk(0, s0, acc0);
            do_blk(1, s1, acc1);
            do_blk(2, s2, acc2);
            do_blk(3, s3, acc3);
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; b < nb; b++) {
            uint16_t h;
            memcpy(&h, sp + b * 2, 2);
            float s = _cvtsh_ss(h) * x.s[b];
            __m128i p = _mm_loadu_si128((const __m128i*)(row + b * 16));
            __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), mask4);
            __m256i xv = _mm256_load_si256((const __m256i*)(x.q + b * 32));
            __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones16);
            __m256i sub = _mm256_castsi128_si256(_mm_cvtsi32_si128(x.sum8[b]));
            prod = _mm256_sub_epi32(prod, sub);
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(s), acc0);
        }
        out[r] = hsum256_ps(acc0);
    }
}

// ---------------- Batched GEMM for Prefill (AVX2) ----------------
// Amortizes weight DRAM bandwidth over B tokens at once (B <= PREFILL_BM).
TGT_AVX2 static void matmul_q8_0_batch_avx2(const uint8_t* W, const QuantVec* xs, uint32_t B,
                                            float* out, uint32_t out_stride, uint32_t K,
                                            uint32_t r0, uint32_t r1, bool fp16_scales) {
    const uint32_t nb = K >> 5;
    const size_t stride = fp16_scales ? (K + nb * 2) : (K + nb * 4);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t* row = W + (size_t)r * stride;
        const uint8_t* sp = row + K;
        __m256 acc[PREFILL_BM];
        for (uint32_t t = 0; t < B; t++) acc[t] = _mm256_setzero_ps();

        for (uint32_t b = 0; b < nb; b++) {
            if ((b & 1) == 0) _mm_prefetch((const char*)(sp + b * 32), _MM_HINT_T0);
            float sw;
            if (fp16_scales) {
                uint16_t h;
                memcpy(&h, sp + b * 2, 2);
                sw = _cvtsh_ss(h);
            } else {
                memcpy(&sw, sp + b * 4, 4);
            }
            __m256i wb = _mm256_loadu_si256((const __m256i*)(row + b * 32));
            for (uint32_t t = 0; t < B; t++) {
                __m256i xb = _mm256_load_si256((const __m256i*)(xs[t].q + b * 32));
                __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(xb), _mm256_sign_epi8(wb, xb)), ones16);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pb), _mm256_set1_ps(sw * xs[t].s[b]), acc[t]);
            }
        }
        for (uint32_t t = 0; t < B; t++) out[(size_t)t * out_stride + r] = hsum256_ps(acc[t]);
    }
}

TGT_AVX2 static void matmul_q4_0_batch_avx2(const uint8_t* W, const QuantVec* xs, uint32_t B,
                                            float* out, uint32_t out_stride, uint32_t K,
                                            uint32_t r0, uint32_t r1) {
    const uint32_t nb = K >> 5;
    const uint32_t kb = K >> 1;
    const size_t stride = kb + nb * 2;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask4 = _mm256_set1_epi8(0x0F);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t* row = W + (size_t)r * stride;
        const uint8_t* sp = row + kb;
        __m256 acc[PREFILL_BM];
        for (uint32_t t = 0; t < B; t++) acc[t] = _mm256_setzero_ps();

        for (uint32_t b = 0; b < nb; b++) {
            if ((b & 3) == 0) _mm_prefetch((const char*)(sp + b * 16), _MM_HINT_T0);
            uint16_t h;
            memcpy(&h, sp + b * 2, 2);
            float sw = _cvtsh_ss(h);
            __m128i p = _mm_loadu_si128((const __m128i*)(row + b * 16));
            __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), mask4);

            for (uint32_t t = 0; t < B; t++) {
                __m256i xv = _mm256_load_si256((const __m256i*)(xs[t].q + b * 32));
                __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), ones16);
                __m256i sub = _mm256_castsi128_si256(_mm_cvtsi32_si128(xs[t].sum8[b]));
                prod = _mm256_sub_epi32(prod, sub);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(sw * xs[t].s[b]), acc[t]);
            }
        }
        for (uint32_t t = 0; t < B; t++) out[(size_t)t * out_stride + r] = hsum256_ps(acc[t]);
    }
}

// ---------------- AVX-512 Runtime-Dispatched Path ----------------
// Note: Target machine (Ryzen 9 3900X) does not have AVX-512; this path is
// selected automatically via CPUID on AVX-512 capable CPUs (unverified on hardware).
TGT_AVX512 static inline float hsum512_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

TGT_AVX512 static inline __m512i sign_epi8_512(__m512i a, __m512i b) {
    __mmask64 neg = _mm512_movepi8_mask(b);
    return _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a);
}

TGT_AVX512 static void matmul_q8_0_avx512(const uint8_t* W, const QuantVec& x, float* out,
                                        uint32_t K, uint32_t r0, uint32_t r1, bool fp16_scales) {
    const uint32_t nb = K >> 5;
    const size_t stride = fp16_scales ? (K + nb * 2) : (K + nb * 4);
    const __m512i ones16 = _mm512_set1_epi16(1);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t* row = W + (size_t)r * stride;
        const uint8_t* sp = row + K;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();

        uint32_t b = 0;
        for (; b + 4 <= nb; b += 4) {
            size_t off = (size_t)b * 32;
            _mm_prefetch((const char*)(sp + off), _MM_HINT_T0);
            _mm_prefetch((const char*)(sp + off + 64), _MM_HINT_T0);

            __m128 sc;
            if (fp16_scales) sc = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(sp + b * 2)));
            else sc = _mm_loadu_ps((const float*)(sp + b * 4));
            sc = _mm_mul_ps(sc, _mm_load_ps(x.s + b));

            __m512i x01 = _mm512_load_si512((const void*)(x.q + off));
            __m512i w01 = _mm512_loadu_si512((const void*)(row + off));
            __m512i p01 = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(x01), sign_epi8_512(w01, x01)), ones16);
            __m512 s01 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(_mm_cvtss_f32(sc))),
                                            _mm256_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0x55))), 1);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p01), s01, acc0);

            __m512i x23 = _mm512_load_si512((const void*)(x.q + off + 64));
            __m512i w23 = _mm512_loadu_si512((const void*)(row + off + 64));
            __m512i p23 = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(x23), sign_epi8_512(w23, x23)), ones16);
            __m512 s23 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0xAA)))),
                                            _mm256_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 0xFF))), 1);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p23), s23, acc1);
        }
        float sum = hsum512_ps(_mm512_add_ps(acc0, acc1));
        for (; b < nb; b++) {
            float sw;
            if (fp16_scales) { uint16_t h; memcpy(&h, sp + b * 2, 2); sw = _cvtsh_ss(h); }
            else memcpy(&sw, sp + b * 4, 4);
            __m256i xb = _mm256_load_si256((const __m256i*)(x.q + b * 32));
            __m256i wb = _mm256_loadu_si256((const __m256i*)(row + b * 32));
            __m256i pb = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(xb), _mm256_sign_epi8(wb, xb)), _mm256_set1_epi16(1));
            sum += hsum256_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(pb), _mm256_set1_ps(sw * x.s[b])));
        }
        out[r] = sum;
    }
}

TGT_AVX512 static void matmul_q4_0_avx512(const uint8_t* W, const QuantVec& x, float* out,
                                        uint32_t K, uint32_t r0, uint32_t r1) {
    const uint32_t nb = K >> 5;
    const uint32_t kb = K >> 1;
    const size_t stride = kb + nb * 2;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i mask4 = _mm512_set1_epi8(0x0F);

    for (uint32_t r = r0; r < r1; r++) {
        const uint8_t* row = W + (size_t)r * stride;
        const uint8_t* sp = row + kb;
        __m512 acc = _mm512_setzero_ps();
        uint32_t b = 0;
        for (; b + 2 <= nb; b += 2) {
            _mm_prefetch((const char*)(sp + b * 16), _MM_HINT_T0);
            uint16_t h0, h1;
            memcpy(&h0, sp + b * 2, 2);
            memcpy(&h1, sp + b * 2 + 2, 2);
            float s0 = _cvtsh_ss(h0) * x.s[b];
            float s1 = _cvtsh_ss(h1) * x.s[b + 1];

            __m128i p0 = _mm_loadu_si128((const __m128i*)(row + b * 16));
            __m128i p1 = _mm_loadu_si128((const __m128i*)(row + b * 16 + 16));
            __m256i w0 = _mm256_set_m128i(_mm_srli_epi16(p0, 4), p0);
            __m256i w1 = _mm256_set_m128i(_mm_srli_epi16(p1, 4), p1);
            __m512i w = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1), mask4);
            __m512i xv = _mm512_load_si512((const void*)(x.q + b * 32));
            __m512i prod = _mm512_madd_epi16(_mm512_maddubs_epi16(w, xv), ones16);
            __m512i sub = _mm512_setr_epi32(x.sum8[b], 0, 0, 0, 0, 0, 0, 0, x.sum8[b + 1], 0, 0, 0, 0, 0, 0, 0);
            prod = _mm512_sub_epi32(prod, sub);
            __m512 sv = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(s0)), _mm256_set1_ps(s1), 1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), sv, acc);
        }
        float sum = hsum512_ps(acc);
        for (; b < nb; b++) {
            uint16_t h;
            memcpy(&h, sp + b * 2, 2);
            float s = _cvtsh_ss(h) * x.s[b];
            __m128i p = _mm_loadu_si128((const __m128i*)(row + b * 16));
            __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(p, 4), p), _mm256_set1_epi8(0x0F));
            __m256i xv = _mm256_load_si256((const __m256i*)(x.q + b * 32));
            __m256i prod = _mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), _mm256_set1_epi16(1));
            __m256i sub = _mm256_castsi128_si256(_mm_cvtsi32_si128(x.sum8[b]));
            prod = _mm256_sub_epi32(prod, sub);
            sum += hsum256_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(prod), _mm256_set1_ps(s)));
        }
        out[r] = sum;
    }
}

// ---------------- Vector & Norm Kernels (AVX2) ----------------
TGT_AVX2 static void dequant_row(const uint8_t* W, uint32_t row_idx, float* out, uint32_t K, uint8_t qtype) {
    size_t stride = quant_row_stride(qtype, K);
    const uint8_t* row = W + (size_t)row_idx * stride;
    uint32_t nb = K >> 5;
    if (qtype == QUANT_Q4_0_FP16) {
        const uint8_t* sp = row + (K >> 1);
        for (uint32_t b = 0; b < nb; b++) {
            uint16_t h;
            memcpy(&h, sp + b * 2, 2);
            float s = _cvtsh_ss(h);
            const uint8_t* p = row + b * 16;
            for (int j = 0; j < 16; j++) {
                out[b * 32 + j] = (float)((int)(p[j] & 0x0F) - 8) * s;
                out[b * 32 + j + 16] = (float)((int)(p[j] >> 4) - 8) * s;
            }
        }
        return;
    }
    bool fp16 = (qtype == QUANT_Q8_0_FP16);
    const uint8_t* sp = row + K;
    for (uint32_t b = 0; b < nb; b++) {
        float s;
        if (fp16) { uint16_t h; memcpy(&h, sp + b * 2, 2); s = _cvtsh_ss(h); }
        else memcpy(&s, sp + b * 4, 4);
        __m256 sv = _mm256_set1_ps(s);
        const int8_t* qp = (const int8_t*)(row + b * 32);
        for (int c = 0; c < 4; c++) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(qp + c * 8));
            __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            _mm256_storeu_ps(out + b * 32 + c * 8, _mm256_mul_ps(f, sv));
        }
    }
}

TGT_AVX2 static void rmsnorm_avx2(float* out, const float* x, const float* w, uint32_t n, float eps) {
    __m256 ss = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        ss = _mm256_fmadd_ps(v, v, ss);
    }
    float sum = hsum256_ps(ss);
    for (; i < n; i++) sum += x[i] * x[i];
    float inv = 1.0f / sqrtf(sum / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}

TGT_AVX2 static void layernorm_avx2(float* out, const float* x, const float* w, const float* b, uint32_t n, float eps) {
    __m256 s = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) s = _mm256_add_ps(s, _mm256_loadu_ps(x + i));
    float mean = hsum256_ps(s);
    for (; i < n; i++) mean += x[i];
    mean /= (float)n;

    __m256 vm = _mm256_set1_ps(mean);
    __m256 vs = _mm256_setzero_ps();
    for (i = 0; i + 8 <= n; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vm);
        vs = _mm256_fmadd_ps(d, d, vs);
    }
    float var = hsum256_ps(vs);
    for (; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8) {
        __m256 norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vinv);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(norm, _mm256_loadu_ps(w + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

TGT_AVX2 static inline void vec_add_avx2(float* dst, const float* src, uint32_t n) {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    for (; i < n; i++) dst[i] += src[i];
}

TGT_AVX2 static inline float dot_f32_avx2(const float* a, const float* b, uint32_t n) {
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float s = hsum256_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

TGT_AVX2 static inline void saxpy_f32_avx2(float* dst, const float* src, uint32_t n, float alpha) {
    __m256 va = _mm256_set1_ps(alpha);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    for (; i < n; i++) dst[i] += alpha * src[i];
}

static inline void softmax_f32(float* x, uint32_t n) {
    float mx = x[0];
    for (uint32_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

TGT_AVX2 static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5 = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one = _mm256_set1_ps(1.0f);

    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.37626266f)), _mm256_set1_ps(-88.37626266f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);
    __m256 y = _mm256_fmadd_ps(p0, x, p1);
    y = _mm256_fmadd_ps(y, x, p2);
    y = _mm256_fmadd_ps(y, x, p3);
    y = _mm256_fmadd_ps(y, x, p4);
    y = _mm256_fmadd_ps(y, x, p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, one);
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
}

TGT_AVX2 static inline void silu_mul_f32(float* gate, const float* up, uint32_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(s, u));
    }
    for (; i < n; i++) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static inline void gelu_tanh_f32(float* x, uint32_t n) {
    constexpr float k = 0.7978845608f;  // sqrt(2/pi)
    for (uint32_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
}
