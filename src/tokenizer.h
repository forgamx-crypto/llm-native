// tokenizer.h - .asmbin v4 tokenizer (SP_Unigram, SP_BPE+Darts NFKC, ByteBPE) & CHATH_V4
#pragma once
#include "asmbin.h"

static constexpr uint64_t FNV_OFFSET_BASIS = 0xCBF29CE484222325ULL;
static constexpr uint64_t FNV_PRIME = 0x100000001B3ULL;
static constexpr uint64_t FIB_MULT_64 = 0x9E3779B97F4A7C15ULL;

#pragma pack(push, 1)
struct UnigramHtEntry {
    uint64_t hash;
    uint32_t tok_id;
    float score;
};
struct BpeHtEntry {
    uint64_t key;
    uint32_t merged_id;
    uint32_t rank;
};
#pragma pack(pop)

struct Tokenizer {
    const AsmbinV4Hdr* hdr = nullptr;
    const uint8_t* tok_base = nullptr;
    TokhV4 th{};
    const uint32_t* b2t = nullptr;
    const uint32_t* dec_offs = nullptr;
    const char* dec_bytes = nullptr;
    const uint8_t* ht_raw = nullptr;
    const uint32_t* raw_offs = nullptr;
    const char* raw_bytes = nullptr;
    const uint8_t* charsmap = nullptr;
    const ChathV4* chat = nullptr;
    const uint32_t* chat_pool = nullptr;

    void init(const AsmbinFile& af) {
        hdr = &af.hdr;
        tok_base = af.buf.p + hdr->off_tokenizer;
        memcpy(&th, tok_base, sizeof(th));
        b2t = (const uint32_t*)(tok_base + (th.off_b2t_extra ? th.off_b2t_extra : th.off_aux));
        dec_offs = (const uint32_t*)(tok_base + th.off_dec_offs);
        dec_bytes = (const char*)(tok_base + th.off_dec_bytes);
        ht_raw = tok_base + th.off_ht;
        raw_offs = th.off_raw_offs ? (const uint32_t*)(tok_base + th.off_raw_offs) : nullptr;
        raw_bytes = th.off_raw_bytes ? (const char*)(tok_base + th.off_raw_bytes) : nullptr;
        charsmap = (hdr->tok_norm == 1) ? (tok_base + th.off_aux) : nullptr;
        if (hdr->off_chat_spec) {
            chat = (const ChathV4*)(af.buf.p + hdr->off_chat_spec);
            chat_pool = (const uint32_t*)((const uint8_t*)chat + 48);
        } else {
            chat = nullptr;
            chat_pool = nullptr;
        }
    }

    static inline int utf8_clen(unsigned char b) {
        if (b < 0x80) return 1;
        if (b < 0xE0) return 2;
        if (b < 0xF0) return 3;
        return 4;
    }

    static inline uint64_t fnv1a_64(const uint8_t* p, size_t n) {
        uint64_t h = FNV_OFFSET_BASIS;
        for (size_t i = 0; i < n; i++) {
            h ^= p[i];
            h *= FNV_PRIME;
        }
        return h;
    }

    bool uht_lookup(const uint8_t* p, size_t n, uint64_t h, uint32_t& out_tid, float& out_score) const {
        const auto* ht = (const UnigramHtEntry*)ht_raw;
        uint64_t slot = (h * FIB_MULT_64) >> th.ht_shift;
        uint64_t mask = hdr->ht_mask;
        for (;;) {
            const UnigramHtEntry& e = ht[slot];
            if (e.tok_id == 0xFFFFFFFFu) return false;
            if (e.hash == h) {
                uint32_t s = raw_offs[e.tok_id];
                uint32_t l = raw_offs[e.tok_id + 1] - s;
                if (l == n && memcmp(raw_bytes + s, p, n) == 0) {
                    out_tid = e.tok_id;
                    out_score = e.score;
                    return true;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    // SentencePiece Unigram Viterbi DP (exact match to tokenizer.asm)
    void encode_unigram(const std::string& text, bool add_dummy_prefix, std::vector<uint32_t>& out) const {
        if (text.empty()) return;
        std::string norm;
        norm.reserve(text.size() + 16);
        if (add_dummy_prefix) norm.append("\xE2\x96\x81");
        for (unsigned char c : text) {
            if (c == ' ') norm.append("\xE2\x96\x81");
            else norm.push_back((char)c);
        }
        size_t n = norm.size();
        if (n == 0) return;

        float unk_score;
        memcpy(&unk_score, &th.unk_param, 4);

        std::vector<float> dp_score(n + 1, -1.0e30f);
        std::vector<uint32_t> dp_prev(n + 1, 0);
        std::vector<uint32_t> dp_tok(n + 1, 0);
        dp_score[0] = 0.0f;

        const uint8_t* np = (const uint8_t*)norm.data();
        for (size_t pos = 0; pos < n;) {
            size_t clen = std::min<size_t>((size_t)utf8_clen(np[pos]), n - pos);
            if (dp_score[pos] <= -1.0e29f) {
                pos += clen;
                continue;
            }
            bool has_single = false;
            size_t end = pos;
            uint64_t h = FNV_OFFSET_BASIS;
            for (uint16_t ci = 0; ci < th.max_piece_chars && end < n; ci++) {
                size_t step = std::min<size_t>((size_t)utf8_clen(np[end]), n - end);
                if (end + step - pos > th.max_piece_bytes) break;
                for (size_t k = 0; k < step; k++) {
                    h ^= np[end + k];
                    h *= FNV_PRIME;
                }
                end += step;
                uint32_t tid = 0;
                float sc = 0.0f;
                if (uht_lookup(np + pos, end - pos, h, tid, sc)) {
                    if (ci == 0) has_single = true;
                    float cand = dp_score[pos] + sc;
                    if (cand > dp_score[end]) {
                        dp_score[end] = cand;
                        dp_prev[end] = (uint32_t)pos;
                        dp_tok[end] = tid;
                    }
                }
            }
            if (!has_single) {
                size_t uend = pos + clen;
                float cand = dp_score[pos] + unk_score;
                if (cand > dp_score[uend]) {
                    dp_score[uend] = cand;
                    dp_prev[uend] = (uint32_t)pos;
                    dp_tok[uend] = 0;  // SAR_TOK_UNK
                }
            }
            pos += clen;
        }

        std::vector<uint32_t> rev;
        size_t cur = n;
        while (cur > 0) {
            uint32_t prev = dp_prev[cur];
            uint32_t tid = dp_tok[cur];
            if (tid == 0) {
                for (size_t i = cur; i > prev; i--) rev.push_back(b2t[np[i - 1]]);
            } else {
                rev.push_back(tid);
            }
            cur = prev;
        }
        for (size_t i = rev.size(); i > 0; i--) out.push_back(rev[i - 1]);
    }

    // Darts Double-Array Trie common_prefix_search + SP-BPE greedy merge (rinna)
    void encode_sp_bpe(const std::string& text, bool add_dummy_prefix, std::vector<uint32_t>& out) const {
        if (text.empty()) return;
        const uint32_t* trie = nullptr;
        const char* pool = nullptr;
        if (charsmap) {
            uint32_t trie_bytes = *(const uint32_t*)charsmap;
            trie = (const uint32_t*)(charsmap + 4);
            pool = (const char*)(charsmap + 4 + trie_bytes);
        }

        std::string norm;
        norm.reserve(text.size() * 2 + 16);
        if (add_dummy_prefix) norm.append("\xE2\x96\x81");
        bool prev_sp = true;
        bool remove_extra_ws = (hdr->tok_flags & 0x04) != 0;

        auto push_norm_str = [&](const char* s, size_t l) {
            for (size_t i = 0; i < l; i++) {
                if (s[i] == ' ') {
                    if (remove_extra_ws && prev_sp) continue;
                    norm.append("\xE2\x96\x81");
                    prev_sp = true;
                } else {
                    norm.push_back(s[i]);
                    prev_sp = false;
                }
            }
        };

        for (size_t pos = 0; pos < text.size();) {
            if (trie) {
                uint32_t node = 0;
                uint32_t u0 = trie[0];
                node ^= (u0 >> 10) << ((u0 & 0x200) >> 6);
                int32_t best_val = -1;
                size_t best_len = 0;
                for (size_t i = pos; i < text.size(); i++) {
                    uint8_t c = (uint8_t)text[i];
                    if (c == 0) break;
                    node ^= c;
                    uint32_t u = trie[node];
                    if ((u & 0x800000FFu) != c) break;
                    node ^= (u >> 10) << ((u & 0x200) >> 6);
                    if (u & 0x100u) {
                        uint32_t leaf = trie[node];
                        best_val = (int32_t)(leaf & 0x7FFFFFFFu);
                        best_len = (i + 1) - pos;
                    }
                }
                if (best_val >= 0) {
                    const char* rep = pool + best_val;
                    push_norm_str(rep, strlen(rep));
                    pos += best_len;
                    continue;
                }
            }
            size_t clen = std::min<size_t>((size_t)utf8_clen((unsigned char)text[pos]), text.size() - pos);
            push_norm_str(text.data() + pos, clen);
            pos += clen;
        }
        if (norm.empty()) return;

        // Build UTF-8 char linked list
        struct Sym { uint32_t off, len; int prev, next; };
        std::vector<Sym> syms;
        for (size_t i = 0; i < norm.size();) {
            uint32_t cl = (uint32_t)std::min<size_t>((size_t)utf8_clen((unsigned char)norm[i]), norm.size() - i);
            int idx = (int)syms.size();
            syms.push_back({(uint32_t)i, cl, idx - 1, -1});
            if (idx > 0) syms[idx - 1].next = idx;
            i += cl;
        }
        const uint8_t* np = (const uint8_t*)norm.data();
        for (;;) {
            float best_sc = -1.0e30f;
            int best_i = -1;
            uint32_t best_tid = 0;
            for (int i = 0; i >= 0; i = syms[i].next) {
                int j = syms[i].next;
                if (j < 0) break;
                uint32_t mlen = syms[i].len + syms[j].len;
                uint64_t h = fnv1a_64(np + syms[i].off, mlen);
                uint32_t tid = 0;
                float sc = 0.0f;
                if (uht_lookup(np + syms[i].off, mlen, h, tid, sc)) {
                    if (sc > best_sc) { best_sc = sc; best_i = i; best_tid = tid; }
                }
            }
            if (best_i < 0) break;
            (void)best_tid;
            int j = syms[best_i].next;
            syms[best_i].len += syms[j].len;
            syms[best_i].next = syms[j].next;
            if (syms[j].next >= 0) syms[syms[j].next].prev = best_i;
        }

        uint32_t unk_id = th.unk_param;
        for (int i = 0; i >= 0; i = syms[i].next) {
            uint64_t h = fnv1a_64(np + syms[i].off, syms[i].len);
            uint32_t tid = 0;
            float sc = 0.0f;
            if (uht_lookup(np + syms[i].off, syms[i].len, h, tid, sc)) {
                out.push_back(tid);
            } else if (hdr->tok_flags & 0x02) {
                for (uint32_t k = 0; k < syms[i].len; k++) out.push_back(b2t[np[syms[i].off + k]]);
            } else {
                out.push_back(unk_id);
            }
        }
    }

    // ByteBPE merge chunk (SmolVLM)
    void encode_bpe_chunk(const uint8_t* p, size_t n, std::vector<uint32_t>& out) const {
        if (n == 0) return;
        std::vector<uint32_t> ids(n);
        for (size_t i = 0; i < n; i++) ids[i] = b2t[p[i]];
        const auto* ht = (const BpeHtEntry*)ht_raw;
        uint64_t mask = hdr->ht_mask;
        while (ids.size() >= 2) {
            uint32_t best_rank = 0xFFFFFFFFu;
            uint32_t best_merged = 0;
            size_t best_pos = 0;
            for (size_t i = 0; i + 1 < ids.size(); i++) {
                uint64_t key = ((uint64_t)ids[i] << 32) | ids[i + 1];
                uint64_t slot = (key * FIB_MULT_64) >> th.ht_shift;
                for (;;) {
                    const BpeHtEntry& e = ht[slot];
                    if (e.rank == 0xFFFFFFFFu) break;
                    if (e.key == key) {
                        if (e.rank < best_rank) {
                            best_rank = e.rank;
                            best_merged = e.merged_id;
                            best_pos = i;
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            if (best_rank == 0xFFFFFFFFu) break;
            ids[best_pos] = best_merged;
            ids.erase(ids.begin() + (ptrdiff_t)best_pos + 1);
        }
        out.insert(out.end(), ids.begin(), ids.end());
    }

    void encode_byte_bpe(const std::string& text, std::vector<uint32_t>& out) const {
        if (hdr->tok_pretok == 0) {
            encode_bpe_chunk((const uint8_t*)text.data(), text.size(), out);
            return;
        }
        auto is_alpha = [](unsigned char c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80;
        };
        auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
        size_t i = 0, n = text.size();
        const uint8_t* p = (const uint8_t*)text.data();
        while (i < n) {
            size_t j = i;
            if (hdr->tok_pretok == 3 && is_digit(p[i])) {
                j = i + 1;
            } else if (p[i] == '\'') {
                if (i + 1 < n && (p[i + 1] == 's' || p[i + 1] == 't' || p[i + 1] == 'm' || p[i + 1] == 'd')) j = i + 2;
                else if (i + 2 < n && ((p[i + 1] == 'r' && p[i + 2] == 'e') || (p[i + 1] == 'v' && p[i + 2] == 'e') || (p[i + 1] == 'l' && p[i + 2] == 'l'))) j = i + 3;
                else j = i + 1;
            } else if (p[i] == ' ' && i + 1 < n && is_alpha(p[i + 1])) {
                j = i + 2;
                while (j < n && is_alpha(p[j])) j++;
            } else if (is_alpha(p[i])) {
                j = i + 1;
                while (j < n && is_alpha(p[j])) j++;
            } else if (p[i] == ' ' && i + 1 < n && is_digit(p[i + 1]) && hdr->tok_pretok != 3) {
                j = i + 2;
                while (j < n && is_digit(p[j])) j++;
            } else if (is_ws(p[i])) {
                j = i + 1;
                while (j < n && is_ws(p[j])) j++;
            } else {
                j = i + 1;
                while (j < n && !is_alpha(p[j]) && !is_digit(p[j]) && !is_ws(p[j]) && p[j] != '\'') j++;
            }
            encode_bpe_chunk(p + i, j - i, out);
            i = j;
        }
    }

    void encode_raw(const std::string& text, bool add_dummy_prefix, std::vector<uint32_t>& out) const {
        if (hdr->tok_family == 1) encode_unigram(text, add_dummy_prefix, out);
        else if (hdr->tok_family == 2) encode_sp_bpe(text, add_dummy_prefix, out);
        else encode_byte_bpe(text, out);
    }

    void append_slice(int idx, std::vector<uint32_t>& out) const {
        if (!chat || idx < 0 || idx >= 8) return;
        uint16_t len = chat->slices[idx].len_u32;
        uint16_t off = chat->slices[idx].off_u32;
        for (uint16_t i = 0; i < len; i++) out.push_back(chat_pool[off + i]);
    }

    bool is_stop_token(uint32_t tid) const {
        if (tid == hdr->eos_1 || tid == hdr->eos_2) return true;
        if (!chat) return false;
        uint16_t len = chat->slices[7].len_u32;
        uint16_t off = chat->slices[7].off_u32;
        for (uint16_t i = 0; i < len; i++) {
            if (chat_pool[off + i] == tid) return true;
        }
        return false;
    }

    std::vector<uint32_t> build_chat_prompt(const std::string& prompt, bool is_cont = false, bool raw_mode = false) const {
        std::vector<uint32_t> out;
        bool dummy_pfx = (hdr->tok_flags & 0x01) != 0;
        if (raw_mode || !chat) {
            encode_raw(prompt, dummy_pfx, out);
            return out;
        }
        append_slice(is_cont ? 1 : 0, out);
        bool user_dummy = dummy_pfx && !(chat->flags & CHAT_FLAG_USER_NO_DUMMY_PFX);
        std::string p = prompt;
        if (chat->flags & CHAT_FLAG_PREPEND_SPACE_NO_IMG) p = " " + p;
        encode_raw(p, user_dummy, out);
        append_slice(2, out);
        append_slice(3, out);  // think_skip when think=0
        return out;
    }

    std::string decode_token(uint32_t tid, bool strip_first_lead_sp = false) const {
        if (tid >= hdr->vocab_size) return "";
        uint32_t s = dec_offs[tid];
        uint32_t e = dec_offs[tid + 1];
        if (e <= s) return "";
        if (strip_first_lead_sp) {
            bool do_strip = (chat && (chat->flags & CHAT_FLAG_STRIP_FIRST_LEAD_SP)) || (hdr->tok_flags & 0x01);
            if (do_strip && dec_bytes[s] == ' ') {
                s++;
                if (e <= s) return "";
            }
        }
        return std::string(dec_bytes + s, e - s);
    }
};
