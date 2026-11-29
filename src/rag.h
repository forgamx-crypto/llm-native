// rag.h - Lightweight UTF-8 Japanese+English BM25 Retriever (zero external deps)
#pragma once
#include "util.h"
#include <unordered_map>

struct RagChunk {
    std::string source;
    std::string text;
    std::unordered_map<std::string, int> tf;
    int len = 0;
};

struct RagHit {
    std::string source;
    std::string text;
    double score = 0.0;
};

class RagIndex {
public:
    std::string docs_dir;

    void clear() {
        chunks_.clear();
        df_.clear();
        sources_.clear();
        avg_len_ = 0.0;
    }

    size_t chunk_count() const { return chunks_.size(); }
    size_t doc_count() const { return sources_.size(); }

    std::vector<std::string> list_sources() const {
        return std::vector<std::string>(sources_.begin(), sources_.end());
    }

    // Extract UTF-8 char byte offsets [0, ..., text.size()]
    static std::vector<size_t> utf8_offsets(const std::string& s) {
        std::vector<size_t> offs;
        offs.reserve(s.size() + 1);
        for (size_t i = 0; i < s.size();) {
            offs.push_back(i);
            unsigned char c = (unsigned char)s[i];
            size_t adv = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
            i = std::min(s.size(), i + adv);
        }
        offs.push_back(s.size());
        return offs;
    }

    // Tokenize into lowercase ASCII words + Japanese/Unicode 1/2/3-grams
    static std::vector<std::string> tokenize(const std::string& s) {
        std::vector<std::string> toks;
        auto offs = utf8_offsets(s);
        size_t nc = offs.size() - 1;
        size_t i = 0;
        auto is_ascii_alnum = [](unsigned char c) {
            return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
        };
        auto is_ws_or_punct = [](unsigned char c) {
            return c <= 0x20 || (c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) ||
                   (c >= 0x5B && c <= 0x60) || (c >= 0x7B && c <= 0x7E);
        };

        while (i < nc) {
            size_t b0 = offs[i], b1 = offs[i + 1];
            unsigned char c0 = (unsigned char)s[b0];
            if (b1 - b0 == 1 && is_ascii_alnum(c0)) {
                size_t j = i + 1;
                while (j < nc && offs[j + 1] - offs[j] == 1 && is_ascii_alnum((unsigned char)s[offs[j]])) j++;
                std::string w;
                w.reserve(j - i);
                for (size_t k = i; k < j; k++) {
                    char ch = s[offs[k]];
                    if (ch >= 'A' && ch <= 'Z') ch += 32;
                    w.push_back(ch);
                }
                toks.push_back(std::move(w));
                i = j;
            } else if (b1 - b0 == 1 && is_ws_or_punct(c0)) {
                i++;
            } else {
                // Non-ASCII run (Japanese/CJK)
                size_t j = i + 1;
                while (j < nc && offs[j + 1] - offs[j] > 1) j++;
                for (size_t k = i; k < j; k++) {
                    // Skip common Japanese punctuation (U+3000..U+3002, U+FF0C, etc.)
                    std::string c1 = s.substr(offs[k], offs[k + 1] - offs[k]);
                    if (c1 == "、" || c1 == "。" || c1 == "　" || c1 == "「" || c1 == "」" || c1 == "（" || c1 == "）") continue;
                    toks.push_back(c1);
                    if (k + 1 < j) toks.push_back(s.substr(offs[k], offs[k + 2] - offs[k]));
                    if (k + 2 < j) toks.push_back(s.substr(offs[k], offs[k + 3] - offs[k]));
                }
                i = j;
            }
        }
        return toks;
    }

    int add_document(const std::string& source, const std::string& content, size_t chunk_chars = 240, size_t overlap = 40) {
        if (content.empty()) return 0;
        auto offs = utf8_offsets(content);
        size_t nc = offs.size() - 1;
        if (nc == 0) return 0;
        bool new_src = true;
        for (auto& s : sources_) if (s == source) { new_src = false; break; }
        if (new_src) sources_.push_back(source);

        int added = 0;
        size_t step = (chunk_chars > overlap) ? (chunk_chars - overlap) : chunk_chars;
        for (size_t pos = 0; pos < nc; pos += step) {
            size_t end = std::min(nc, pos + chunk_chars);
            std::string sub = content.substr(offs[pos], offs[end] - offs[pos]);
            // Trim whitespace
            size_t a = sub.find_first_not_of(" \t\r\n");
            if (a != std::string::npos) {
                size_t b = sub.find_last_not_of(" \t\r\n");
                sub = sub.substr(a, b - a + 1);
                if (!sub.empty()) {
                    add_chunk(source, std::move(sub));
                    added++;
                }
            }
            if (end == nc) break;
        }
        recompute_avg();
        return added;
    }

    int load_directory(const std::string& dir) {
        docs_dir = dir;
        if (dir.empty() || GetFileAttributesW(u2w(dir).c_str()) == INVALID_FILE_ATTRIBUTES) return 0;
        int files = 0;
        scan_dir_rec(dir, "", files);
        return files;
    }

    std::vector<RagHit> search(const std::string& query, int top_k = 3) const {
        if (chunks_.empty() || top_k <= 0) return {};
        auto qtoks = tokenize(query);
        if (qtoks.empty()) return {};
        // Deduplicate query terms
        std::unordered_map<std::string, int> qtf;
        for (auto& t : qtoks) qtf[t]++;

        const double N = (double)chunks_.size();
        const double k1 = 1.5;
        const double b = 0.75;
        const double avg = avg_len_ > 0.0 ? avg_len_ : 1.0;

        std::vector<std::pair<double, size_t>> scored;
        scored.reserve(chunks_.size());

        for (size_t i = 0; i < chunks_.size(); i++) {
            const RagChunk& ch = chunks_[i];
            double sc = 0.0;
            for (auto& q : qtf) {
                auto it = ch.tf.find(q.first);
                if (it == ch.tf.end()) continue;
                auto df_it = df_.find(q.first);
                double df = (df_it != df_.end()) ? (double)df_it->second : 0.0;
                double idf = log(1.0 + (N - df + 0.5) / (df + 0.5));
                double tf = (double)it->second;
                double norm = tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * ((double)ch.len / avg)));
                // Weight longer n-grams / ASCII words slightly higher than 1-char CJK
                double w = (q.first.size() >= 4) ? 1.5 : 1.0;
                sc += idf * norm * w;
            }
            if (sc > 0.0) scored.emplace_back(sc, i);
        }

        std::sort(scored.begin(), scored.end(), [](auto& x, auto& y) { return x.first > y.first; });
        std::vector<RagHit> out;
        for (size_t i = 0; i < scored.size() && (int)i < top_k; i++) {
            const RagChunk& ch = chunks_[scored[i].second];
            out.push_back({ch.source, ch.text, scored[i].first});
        }
        return out;
    }

    static std::string build_augmented_prompt(const std::string& query, const std::vector<RagHit>& hits) {
        if (hits.empty()) return query;
        std::string p = "以下の参考情報を踏まえて、質問に簡潔に答えてください。\n\n";
        for (size_t i = 0; i < hits.size(); i++) {
            p += strfmt("[参考%zu: %s]\n%s\n\n", i + 1, hits[i].source.c_str(), hits[i].text.c_str());
        }
        p += "質問: " + query;
        return p;
    }

private:
    std::vector<RagChunk> chunks_;
    std::unordered_map<std::string, int> df_;
    std::vector<std::string> sources_;
    double avg_len_ = 0.0;

    void add_chunk(const std::string& source, std::string&& text) {
        auto toks = tokenize(text);
        RagChunk ch;
        ch.source = source;
        ch.text = std::move(text);
        ch.len = (int)toks.size();
        for (auto& t : toks) ch.tf[t]++;
        for (auto& kv : ch.tf) df_[kv.first]++;
        chunks_.push_back(std::move(ch));
    }

    void recompute_avg() {
        if (chunks_.empty()) { avg_len_ = 0.0; return; }
        double sum = 0.0;
        for (auto& c : chunks_) sum += c.len;
        avg_len_ = sum / (double)chunks_.size();
    }

    static bool is_text_ext(const std::string& fn) {
        std::string low = fn;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c += 32;
        return ends_with(low, ".txt") || ends_with(low, ".md") || ends_with(low, ".csv") ||
               ends_with(low, ".json") || ends_with(low, ".log");
    }

    void scan_dir_rec(const std::string& root, const std::string& rel, int& files) {
        std::string cur = rel.empty() ? root : (root + "\\" + rel);
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW(u2w(cur + "\\*").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return;
        do {
            std::string name = w2u(fd.cFileName);
            if (name == "." || name == "..") continue;
            std::string subrel = rel.empty() ? name : (rel + "/" + name);
            std::string full = cur + "\\" + name;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                scan_dir_rec(root, subrel, files);
            } else if (is_text_ext(name)) {
                HANDLE fh = CreateFileW(u2w(full).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (fh != INVALID_HANDLE_VALUE) {
                    LARGE_INTEGER fsz;
                    if (GetFileSizeEx(fh, &fsz) && fsz.QuadPart > 0 && fsz.QuadPart <= (8LL << 20)) {
                        std::string data((size_t)fsz.QuadPart, '\0');
                        DWORD rd = 0;
                        if (ReadFile(fh, &data[0], (DWORD)fsz.QuadPart, &rd, nullptr) && rd > 0) {
                            data.resize(rd);
                            add_document(subrel, data);
                            files++;
                        }
                    }
                    CloseHandle(fh);
                }
            }
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
};
