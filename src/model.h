// model.h - Transformer inference engine (decode GEMV + batched GEMM prefill)
#pragma once
#include "kernels.h"
#include "tokenizer.h"

struct GenMetrics {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double prefill_tps() const { return prefill_ms > 0 ? prompt_tokens / (prefill_ms * 1e-3) : 0.0; }
    double decode_tps() const {
        int n = gen_tokens > 1 ? gen_tokens - 1 : gen_tokens;
        return decode_ms > 0 ? n / (decode_ms * 1e-3) : 0.0;
    }
};

class ModelRunner {
public:
    AsmbinFile file;
    Tokenizer tok;
    bool loaded = false;
    bool use_avx512 = false;

    bool init_model(const std::string& path, bool try_large_pages, bool allow_avx512, std::string& err) {
        unload();
        if (!file.load(path, try_large_pages, err)) return false;
        const auto& h = file.hdr;
        if (h.dim > MAX_QUANT_K || h.hidden_dim > MAX_QUANT_K || h.n_heads * h.head_dim > MAX_QUANT_K) {
            file.unload();
            err = "Model dimensions exceed MAX_QUANT_K";
            return false;
        }
        tok.init(file);
        use_avx512 = allow_avx512;

        q_dim_ = h.n_heads * h.head_dim;
        kv_dim_ = h.n_kv_heads * h.head_dim;
        kv_head_stride_ = (size_t)h.max_seq_len * h.head_dim;
        layer_kv_stride_ = (size_t)h.n_kv_heads * kv_head_stride_;

        size_t kv_floats = (size_t)h.n_layers * layer_kv_stride_;
        k_cache_.assign(kv_floats, 0.0f);
        v_cache_.assign(kv_floats, 0.0f);

        inv_freq_.resize(h.head_dim / 2);
        if (h.pos_type == 0) {
            for (uint32_t i = 0; i < h.head_dim / 2; i++) {
                inv_freq_[i] = 1.0f / powf(h.rope_theta, (float)(2 * i) / (float)h.head_dim);
            }
        }

        // Batch buffers for prefill (PREFILL_BM tokens)
        bx_.resize((size_t)PREFILL_BM * h.dim);
        bxb_.resize((size_t)PREFILL_BM * h.dim);
        bqkv_.resize((size_t)PREFILL_BM * (q_dim_ + 2 * kv_dim_));
        batt_out_.resize((size_t)PREFILL_BM * q_dim_);
        bgate_.resize((size_t)PREFILL_BM * h.hidden_dim * 2);
        bxs_.resize(PREFILL_BM);

        att_scr_.resize((size_t)h.n_heads * h.max_seq_len);
        logits_.resize(h.vocab_size);
        cos_buf_.resize(h.head_dim / 2);
        sin_buf_.resize(h.head_dim / 2);
        rng_state_ = 0x85ebca6bULL;
        loaded = true;
        return true;
    }

    void unload() {
        loaded = false;
        file.unload();
        k_cache_.clear();
        v_cache_.clear();
        bx_.clear();
        bxb_.clear();
        bqkv_.clear();
        batt_out_.clear();
        bgate_.clear();
        att_scr_.clear();
        logits_.clear();
    }

    // ---------------- Parallel Dispatchers ----------------
    void dispatch_gemv(ThreadPool& pool, const uint8_t* W, const QuantVec& x, float* out, uint32_t M, uint32_t K) {
        struct Ctx {
            const uint8_t* W;
            const QuantVec* x;
            float* out;
            uint32_t M, K;
            uint8_t qtype;
            bool avx512;
        } ctx{W, &x, out, M, K, file.hdr.quant_type, use_avx512};

        pool.run([](void* p, int tid, int nth) {
            auto* c = (Ctx*)p;
            uint32_t chunk = (c->M + (uint32_t)nth - 1) / (uint32_t)nth;
            uint32_t r0 = (uint32_t)tid * chunk;
            uint32_t r1 = std::min(c->M, r0 + chunk);
            if (r0 >= r1) return;
            if (c->qtype == QUANT_Q4_0_FP16) {
                if (c->avx512) matmul_q4_0_avx512(c->W, *c->x, c->out, c->K, r0, r1);
                else matmul_q4_0_avx2(c->W, *c->x, c->out, c->K, r0, r1);
            } else {
                bool fp16 = (c->qtype == QUANT_Q8_0_FP16);
                if (c->avx512) matmul_q8_0_avx512(c->W, *c->x, c->out, c->K, r0, r1, fp16);
                else matmul_q8_0_avx2(c->W, *c->x, c->out, c->K, r0, r1, fp16);
            }
        }, &ctx);
    }

    void dispatch_gemm(ThreadPool& pool, const uint8_t* W, const QuantVec* xs, uint32_t B,
                       float* out, uint32_t out_stride, uint32_t M, uint32_t K) {
        if (B == 1) {
            dispatch_gemv(pool, W, xs[0], out, M, K);
            return;
        }
        struct Ctx {
            const uint8_t* W;
            const QuantVec* xs;
            uint32_t B;
            float* out;
            uint32_t out_stride, M, K;
            uint8_t qtype;
        } ctx{W, xs, B, out, out_stride, M, K, file.hdr.quant_type};

        pool.run([](void* p, int tid, int nth) {
            auto* c = (Ctx*)p;
            uint32_t chunk = (c->M + (uint32_t)nth - 1) / (uint32_t)nth;
            uint32_t r0 = (uint32_t)tid * chunk;
            uint32_t r1 = std::min(c->M, r0 + chunk);
            if (r0 >= r1) return;
            if (c->qtype == QUANT_Q4_0_FP16) {
                matmul_q4_0_batch_avx2(c->W, c->xs, c->B, c->out, c->out_stride, c->K, r0, r1);
            } else {
                bool fp16 = (c->qtype == QUANT_Q8_0_FP16);
                matmul_q8_0_batch_avx2(c->W, c->xs, c->B, c->out, c->out_stride, c->K, r0, r1, fp16);
            }
        }, &ctx);
    }

    void compute_rope_tables(uint32_t pos) {
        uint32_t half = file.hdr.head_dim >> 1;
        for (uint32_t i = 0; i < half; i++) {
            float a = (float)pos * inv_freq_[i];
            cos_buf_[i] = cosf(a);
            sin_buf_[i] = sinf(a);
        }
    }

    void apply_rope_cached(float* vec, uint32_t n_heads) const {
        uint32_t hd = file.hdr.head_dim;
        uint32_t half = hd >> 1;
        for (uint32_t h = 0; h < n_heads; h++) {
            float* p = vec + (size_t)h * hd;
            for (uint32_t i = 0; i < half; i++) {
                float x0 = p[i];
                float x1 = p[i + half];
                float c = cos_buf_[i];
                float s = sin_buf_[i];
                p[i] = x0 * c - x1 * s;
                p[i + half] = x1 * c + x0 * s;
            }
        }
    }

    void gqa_attention(ThreadPool& pool, uint32_t l, uint32_t pos, const float* q, float* att_out) {
        struct Ctx {
            const AsmbinV4Hdr* h;
            const float* q;
            const float* kc;
            const float* vc;
            float* scr;
            float* out;
            uint32_t pos;
            uint32_t gqa;
            float scale;
            size_t kv_head_stride;
        };
        uint32_t gqa = file.hdr.n_heads / file.hdr.n_kv_heads;
        float scale = (file.hdr.attn_scale > 0.0f) ? file.hdr.attn_scale : (1.0f / sqrtf((float)file.hdr.head_dim));
        size_t lbase = (size_t)l * layer_kv_stride_;
        Ctx ctx{&file.hdr, q, k_cache_.data() + lbase, v_cache_.data() + lbase,
                att_scr_.data(), att_out, pos, gqa, scale, kv_head_stride_};

        pool.run([](void* p, int tid, int nth) {
            auto* c = (Ctx*)p;
            uint32_t nh = c->h->n_heads;
            uint32_t hd = c->h->head_dim;
            uint32_t msl = c->h->max_seq_len;
            for (uint32_t h = (uint32_t)tid; h < nh; h += (uint32_t)nth) {
                uint32_t kvh = h / c->gqa;
                const float* kh = c->kc + (size_t)kvh * c->kv_head_stride;
                const float* vh = c->vc + (size_t)kvh * c->kv_head_stride;
                const float* qh = c->q + (size_t)h * hd;
                float* scr = c->scr + (size_t)h * msl;
                for (uint32_t t = 0; t <= c->pos; t++) {
                    scr[t] = dot_f32_avx2(qh, kh + (size_t)t * hd, hd) * c->scale;
                }
                softmax_f32(scr, c->pos + 1);
                float* oh = c->out + (size_t)h * hd;
                memset(oh, 0, hd * sizeof(float));
                for (uint32_t t = 0; t <= c->pos; t++) {
                    saxpy_f32_avx2(oh, vh + (size_t)t * hd, hd, scr[t]);
                }
            }
        }, &ctx);
    }

    // Batched prefill forward over tokens [0..N-1] starting at pos0
    void forward_prefill(ThreadPool& pool, const uint32_t* tokens, uint32_t N, uint32_t pos0, bool compute_logits) {
        const auto& h = file.hdr;
        uint32_t dim = h.dim;
        uint32_t hid = h.hidden_dim;
        uint32_t qkv_dim = q_dim_ + 2 * kv_dim_;

        for (uint32_t base = 0; base < N; base += PREFILL_BM) {
            uint32_t B = std::min<uint32_t>(PREFILL_BM, N - base);
            for (uint32_t t = 0; t < B; t++) {
                float* x = bx_.data() + (size_t)t * dim;
                dequant_row(file.embed, tokens[base + t], x, dim, h.quant_type);
                if (h.pos_type == 2 && file.wpe) {
                    vec_add_avx2(x, file.wpe + (size_t)(pos0 + base + t) * dim, dim);
                }
            }
            if (B == 1 && h.pos_type == 0) compute_rope_tables(pos0 + base);

            for (uint32_t l = 0; l < h.n_layers; l++) {
                const LayerPtrs& lp = file.layers[l];
                if (l + 1 < h.n_layers) {
                    _mm_prefetch((const char*)file.layers[l + 1].q_proj, _MM_HINT_T0);
                }
                for (uint32_t t = 0; t < B; t++) {
                    const float* x = bx_.data() + (size_t)t * dim;
                    float* xb = bxb_.data() + (size_t)t * dim;
                    if (h.norm_type == 1) layernorm_avx2(xb, x, lp.in_norm_w, lp.in_norm_b, dim, h.rms_eps);
                    else rmsnorm_avx2(xb, x, lp.in_norm_w, dim, h.rms_eps);
                    quantize_x_avx2(xb, dim, bxs_[t]);
                }
                dispatch_gemm(pool, lp.q_proj, bxs_.data(), B, bqkv_.data(), qkv_dim, qkv_dim, dim);

                for (uint32_t t = 0; t < B; t++) {
                    float* qkv = bqkv_.data() + (size_t)t * qkv_dim;
                    if ((h.arch_flags & ARCH_QKV_BIAS) && lp.qkv_bias) vec_add_avx2(qkv, lp.qkv_bias, qkv_dim);
                    float* q = qkv;
                    float* k = qkv + q_dim_;
                    float* v = k + kv_dim_;
                    if ((h.arch_flags & ARCH_QK_NORM) && lp.q_norm_w) {
                        for (uint32_t i = 0; i < h.n_heads; i++) rmsnorm_avx2(q + i * h.head_dim, q + i * h.head_dim, lp.q_norm_w, h.head_dim, h.rms_eps);
                        for (uint32_t i = 0; i < h.n_kv_heads; i++) rmsnorm_avx2(k + i * h.head_dim, k + i * h.head_dim, lp.k_norm_w, h.head_dim, h.rms_eps);
                    }
                    uint32_t pos = pos0 + base + t;
                    if (h.pos_type == 0) {
                        if (B > 1) compute_rope_tables(pos);
                        apply_rope_cached(q, h.n_heads);
                        apply_rope_cached(k, h.n_kv_heads);
                    }
                    size_t lbase = (size_t)l * layer_kv_stride_;
                    for (uint32_t kvh = 0; kvh < h.n_kv_heads; kvh++) {
                        size_t off = lbase + (size_t)kvh * kv_head_stride_ + (size_t)pos * h.head_dim;
                        memcpy(k_cache_.data() + off, k + kvh * h.head_dim, h.head_dim * sizeof(float));
                        memcpy(v_cache_.data() + off, v + kvh * h.head_dim, h.head_dim * sizeof(float));
                    }
                    gqa_attention(pool, l, pos, q, batt_out_.data() + (size_t)t * q_dim_);
                    quantize_x_avx2(batt_out_.data() + (size_t)t * q_dim_, q_dim_, bxs_[t]);
                }

                dispatch_gemm(pool, lp.o_proj, bxs_.data(), B, bxb_.data(), dim, dim, q_dim_);
                for (uint32_t t = 0; t < B; t++) {
                    float* xb = bxb_.data() + (size_t)t * dim;
                    if ((h.arch_flags & ARCH_O_BIAS) && lp.o_bias) vec_add_avx2(xb, lp.o_bias, dim);
                    vec_add_avx2(bx_.data() + (size_t)t * dim, xb, dim);
                }

                for (uint32_t t = 0; t < B; t++) {
                    const float* x = bx_.data() + (size_t)t * dim;
                    float* xb = bxb_.data() + (size_t)t * dim;
                    if (h.norm_type == 1) layernorm_avx2(xb, x, lp.post_norm_w, lp.post_norm_b, dim, h.rms_eps);
                    else rmsnorm_avx2(xb, x, lp.post_norm_w, dim, h.rms_eps);
                    quantize_x_avx2(xb, dim, bxs_[t]);
                }

                if (h.act_type == 0) {
                    dispatch_gemm(pool, lp.gate_proj, bxs_.data(), B, bgate_.data(), hid * 2, hid * 2, dim);
                    for (uint32_t t = 0; t < B; t++) {
                        float* gu = bgate_.data() + (size_t)t * hid * 2;
                        if ((h.arch_flags & ARCH_MLP_BIAS) && lp.mlp_up_bias) vec_add_avx2(gu, lp.mlp_up_bias, hid * 2);
                        silu_mul_f32(gu, gu + hid, hid);
                        quantize_x_avx2(gu, hid, bxs_[t]);
                    }
                } else {
                    dispatch_gemm(pool, lp.gate_proj, bxs_.data(), B, bgate_.data(), hid, hid, dim);
                    for (uint32_t t = 0; t < B; t++) {
                        float* g = bgate_.data() + (size_t)t * hid;
                        if ((h.arch_flags & ARCH_MLP_BIAS) && lp.mlp_up_bias) vec_add_avx2(g, lp.mlp_up_bias, hid);
                        gelu_tanh_f32(g, hid);
                        quantize_x_avx2(g, hid, bxs_[t]);
                    }
                }
                dispatch_gemm(pool, lp.down_proj, bxs_.data(), B, bxb_.data(), dim, dim, hid);
                for (uint32_t t = 0; t < B; t++) {
                    float* xb = bxb_.data() + (size_t)t * dim;
                    if ((h.arch_flags & ARCH_MLP_BIAS) && lp.mlp_down_bias) vec_add_avx2(xb, lp.mlp_down_bias, dim);
                    vec_add_avx2(bx_.data() + (size_t)t * dim, xb, dim);
                }
            }

            if (compute_logits && base + B == N) {
                float* x = bx_.data() + (size_t)(B - 1) * dim;
                if (h.norm_type == 1) layernorm_avx2(x, x, file.final_norm, file.final_norm + dim, dim, h.rms_eps);
                else rmsnorm_avx2(x, x, file.final_norm, dim, h.rms_eps);
                quantize_x_avx2(x, dim, bxs_[0]);
                dispatch_gemv(pool, file.lm_head, bxs_[0], logits_.data(), h.vocab_size, dim);
            }
        }
    }

    uint32_t sample_token(float temperature, float top_p = 0.95f) {
        uint32_t V = file.hdr.vocab_size;
        if (temperature <= 0.0f) {
            uint32_t best = 0;
            float bval = logits_[0];
            for (uint32_t i = 1; i < V; i++) {
                if (logits_[i] > bval) { bval = logits_[i]; best = i; }
            }
            return best;
        }
        float mx = logits_[0];
        for (uint32_t i = 1; i < V; i++) if (logits_[i] > mx) mx = logits_[i];
        std::vector<std::pair<float, uint32_t>> probs;
        probs.reserve(V);
        float sum = 0.0f;
        float inv_t = 1.0f / temperature;
        for (uint32_t i = 0; i < V; i++) {
            float p = expf((logits_[i] - mx) * inv_t);
            probs.emplace_back(p, i);
            sum += p;
        }
        std::sort(probs.begin(), probs.end(), [](auto& a, auto& b) { return a.first > b.first; });
        float cum = 0.0f;
        size_t cut = probs.size();
        for (size_t i = 0; i < probs.size(); i++) {
            cum += probs[i].first / sum;
            if (cum >= top_p) { cut = i + 1; break; }
        }
        rng_state_ ^= rng_state_ >> 12;
        rng_state_ ^= rng_state_ << 25;
        rng_state_ ^= rng_state_ >> 27;
        float r = (float)((rng_state_ * 0x2545F4914F6CDD1DULL) >> 40) / (float)(1ULL << 24);
        float target = r * cum * sum;
        float acc = 0.0f;
        for (size_t i = 0; i < cut; i++) {
            acc += probs[i].first;
            if (acc >= target) return probs[i].second;
        }
        return probs[0].second;
    }

    std::string generate(ThreadPool& pool, const std::string& prompt, int max_tokens, float temp,
                         GenMetrics& metrics, bool raw_mode = false,
                         const std::function<void(const std::string&)>& on_chunk = nullptr) {
        auto prompt_toks = tok.build_chat_prompt(prompt, false, raw_mode);
        return generate_tokens(pool, prompt_toks, max_tokens, temp, metrics, on_chunk);
    }

    std::string generate_tokens(ThreadPool& pool, const std::vector<uint32_t>& prompt_toks, int max_tokens, float temp,
                                GenMetrics& metrics, const std::function<void(const std::string&)>& on_chunk = nullptr) {
        double t_all0 = now_sec();
        uint32_t n_prompt = (uint32_t)prompt_toks.size();
        if (n_prompt == 0 || n_prompt >= file.hdr.max_seq_len) return "";

        metrics = {};
        metrics.prompt_tokens = (int)n_prompt;

        double tp0 = now_sec();
        forward_prefill(pool, prompt_toks.data(), n_prompt, 0, true);
        double tp1 = now_sec();
        metrics.prefill_ms = (tp1 - tp0) * 1000.0;

        uint32_t pos = n_prompt;
        int limit = max_tokens > 0 ? max_tokens : 256;
        uint32_t next = sample_token(temp);
        std::string raw_out, emitted;
        double td0 = now_sec();
        double td_last = td0;

        for (int step = 0; step < limit && pos < file.hdr.max_seq_len; step++) {
            if (tok.is_stop_token(next)) break;
            metrics.gen_tokens++;
            raw_out += tok.decode_token(next, step == 0);
            if (on_chunk) {
                size_t valid = utf8_complete_prefix(raw_out);
                if (valid > emitted.size()) {
                    on_chunk(raw_out.substr(emitted.size(), valid - emitted.size()));
                    emitted.assign(raw_out.data(), valid);
                }
            }
            if (step + 1 >= limit || pos + 1 >= file.hdr.max_seq_len) break;
            forward_prefill(pool, &next, 1, pos, true);
            pos++;
            next = sample_token(temp);
            td_last = now_sec();
        }
        if (on_chunk && emitted.size() < raw_out.size()) on_chunk(raw_out.substr(emitted.size()));
        metrics.decode_ms = (td_last - td0) * 1000.0;
        metrics.total_ms = (now_sec() - t_all0) * 1000.0;
        return raw_out;
    }

private:
    uint32_t q_dim_ = 0, kv_dim_ = 0;
    size_t kv_head_stride_ = 0, layer_kv_stride_ = 0;
    std::vector<float> k_cache_, v_cache_, inv_freq_, att_scr_, logits_, cos_buf_, sin_buf_;
    std::vector<float> bx_, bxb_, bqkv_, batt_out_, bgate_;
    std::vector<QuantVec> bxs_;
    uint64_t rng_state_ = 0;
};
