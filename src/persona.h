// persona.h - Character personas, persistent chat history, hierarchical summary memory, and context budget
#pragma once
#include "model.h"
#include "rag.h"
#include "json.h"

struct ChatTurn {
    std::string user;
    std::string assistant;
};

struct CharacterInfo {
    std::string id;
    std::string path;
    std::string prompt;
};

class PersonaManager {
public:
    std::string chars_dir = "characters";
    std::string hist_dir = "history";
    std::string mem_dir = "memory";
    int summary_threshold = 20;   // Summarize when history turns >= threshold
    int keep_recent_turns = 2;    // Keep N newest turns uncompacted after summarization
    int ctx_budget_tokens = 1536; // Default prompt token budget (clamped to model max_seq_len - reserve)
    int max_summary_chars = 1000; // Max UTF-8 chars for summary memory

    std::vector<CharacterInfo> characters;
    std::string active_char;
    std::vector<ChatTurn> history;
    std::string summary_memory;

    std::atomic<bool> summarizing{false};
    double last_summary_sec = 0.0;

    void init_dirs(const std::string& base_dir) {
        chars_dir = base_dir + "\\characters";
        hist_dir = base_dir + "\\history";
        mem_dir = base_dir + "\\memory";
        CreateDirectoryW(u2w(chars_dir).c_str(), nullptr);
        CreateDirectoryW(u2w(hist_dir).c_str(), nullptr);
        CreateDirectoryW(u2w(mem_dir).c_str(), nullptr);
        reload_characters();
    }

    static std::string read_text_file(const std::string& path) {
        HANDLE fh = CreateFileW(u2w(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return "";
        LARGE_INTEGER fsz;
        std::string out;
        if (GetFileSizeEx(fh, &fsz) && fsz.QuadPart > 0 && fsz.QuadPart <= (2LL << 20)) {
            out.resize((size_t)fsz.QuadPart);
            DWORD rd = 0;
            if (ReadFile(fh, &out[0], (DWORD)fsz.QuadPart, &rd, nullptr)) out.resize(rd);
            else out.clear();
        }
        CloseHandle(fh);
        // Strip UTF-8 BOM if present
        if (out.size() >= 3 && (unsigned char)out[0] == 0xEF && (unsigned char)out[1] == 0xBB && (unsigned char)out[2] == 0xBF) {
            out.erase(0, 3);
        }
        return out;
    }

    static bool write_text_file(const std::string& path, const std::string& data) {
        HANDLE fh = CreateFileW(u2w(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh == INVALID_HANDLE_VALUE) return false;
        DWORD wr = 0;
        bool ok = WriteFile(fh, data.data(), (DWORD)data.size(), &wr, nullptr) && wr == data.size();
        CloseHandle(fh);
        return ok;
    }

    static std::string trim_utf8_chars(const std::string& s, size_t max_chars) {
        auto offs = RagIndex::utf8_offsets(s);
        size_t nc = offs.size() - 1;
        if (nc <= max_chars) return s;
        return s.substr(0, offs[max_chars]);
    }

    static size_t count_utf8_chars(const std::string& s) {
        return RagIndex::utf8_offsets(s).size() - 1;
    }

    static bool needs_datetime(const std::string& q) {
        static const char* kws[] = {
            "今日", "きょう", "日付", "何日", "何曜日", "曜日", "時刻", "何時",
            "いま何", "今何", "現在時刻", "今の時間", "何年", "何月",
            "date", "today", "time", "day"
        };
        std::string low = q;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c += 32;
        for (const char* k : kws) {
            if (low.find(k) != std::string::npos) return true;
        }
        return false;
    }

    static std::string current_datetime_ja() {
        static const char* wdays[] = {"日", "月", "火", "水", "木", "金", "土"};
        SYSTEMTIME st;
        GetLocalTime(&st);
        const char* wd = (st.wDayOfWeek < 7) ? wdays[st.wDayOfWeek] : "";
        return strfmt("%04d年%02d月%02d日(%s) %02d:%02d",
                      st.wYear, st.wMonth, st.wDay, wd, st.wHour, st.wMinute);
    }

    void reload_characters() {
        characters.clear();
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW(u2w(chars_dir + "\\*.md").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                std::string fn = w2u(fd.cFileName);
                std::string id = fn;
                if (ends_with(id, ".md")) id.resize(id.size() - 3);
                std::string full = chars_dir + "\\" + fn;
                characters.push_back({id, full, read_text_file(full)});
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
        std::sort(characters.begin(), characters.end(), [](auto& a, auto& b) { return a.id < b.id; });
        if (active_char.empty() && !characters.empty()) {
            select_character(characters[0].id);
        } else if (!active_char.empty()) {
            // Refresh prompt if file changed on disk
            for (auto& c : characters) {
                if (c.id == active_char) return;
            }
            if (!characters.empty()) select_character(characters[0].id);
            else active_char.clear();
        }
    }

    const CharacterInfo* get_active_character() const {
        for (auto& c : characters) if (c.id == active_char) return &c;
        return nullptr;
    }

    bool select_character(const std::string& id) {
        if (id.empty()) {
            active_char.clear();
            history.clear();
            summary_memory.clear();
            return true;
        }
        bool found = false;
        for (auto& c : characters) if (c.id == id) { found = true; break; }
        if (!found) return false;
        active_char = id;
        load_state_for_active();
        return true;
    }

    void load_state_for_active() {
        history.clear();
        summary_memory.clear();
        if (active_char.empty()) return;
        std::string hraw = read_text_file(hist_dir + "\\" + active_char + ".json");
        if (!hraw.empty()) {
            JVal jv;
            if (JParser(hraw.data(), hraw.size()).parse(jv) && jv.t == JVal::ARR) {
                for (auto& item : jv.a) {
                    ChatTurn t;
                    t.user = item.str("user");
                    t.assistant = item.str("assistant");
                    if (!t.user.empty() || !t.assistant.empty()) history.push_back(std::move(t));
                }
            }
        }
        summary_memory = read_text_file(mem_dir + "\\" + active_char + ".md");
    }

    void save_history() const {
        if (active_char.empty()) return;
        std::string json = "[\n";
        for (size_t i = 0; i < history.size(); i++) {
            if (i) json += ",\n";
            json += "  {\"user\":" + jesc(history[i].user) + ",\"assistant\":" + jesc(history[i].assistant) + "}";
        }
        json += "\n]\n";
        write_text_file(hist_dir + "\\" + active_char + ".json", json);
    }

    void save_summary() const {
        if (active_char.empty()) return;
        write_text_file(mem_dir + "\\" + active_char + ".md", summary_memory);
    }

    void clear_history(bool clear_summary_too = true) {
        history.clear();
        if (clear_summary_too) {
            summary_memory.clear();
            if (!active_char.empty()) DeleteFileW(u2w(mem_dir + "\\" + active_char + ".md").c_str());
        }
        if (!active_char.empty()) DeleteFileW(u2w(hist_dir + "\\" + active_char + ".json").c_str());
    }

    void append_turn(const std::string& user, const std::string& assistant) {
        if (active_char.empty()) return;
        history.push_back({user, assistant});
        save_history();
    }

    // Build token sequence respecting context budget:
    // Fixed order: Persona -> Summary Memory -> RAG excerpts -> Recent History -> Current Question
    std::vector<uint32_t> build_prompt_tokens(
        const Tokenizer& tok,
        const std::string& user_query,
        const std::vector<RagHit>& rag_hits,
        int max_gen_tokens,
        int& out_budget_used,
        int& out_budget_limit,
        int& out_history_included,
        int& out_history_dropped) const
    {
        const auto& h = *tok.hdr;
        int reserve = std::max(64, max_gen_tokens) + 16;
        int model_cap = std::max(128, (int)h.max_seq_len - reserve);
        int budget = std::min(ctx_budget_tokens, model_cap);
        out_budget_limit = budget;

        const CharacterInfo* ch = get_active_character();
        bool dummy_pfx = (h.tok_flags & 0x01) != 0;
        bool user_dummy = dummy_pfx && (!tok.chat || !(tok.chat->flags & CHAT_FLAG_USER_NO_DUMMY_PFX));

        auto encode_turn_user = [&](const std::string& text, bool is_first) {
            std::vector<uint32_t> v;
            if (tok.chat) {
                tok.append_slice(is_first ? 0 : 1, v);
                std::string p = text;
                if (tok.chat->flags & CHAT_FLAG_PREPEND_SPACE_NO_IMG) p = " " + p;
                tok.encode_raw(p, user_dummy, v);
                tok.append_slice(2, v);
                tok.append_slice(3, v);
            } else {
                tok.encode_raw(text + "\n", dummy_pfx, v);
            }
            return v;
        };

        auto encode_turn_assistant = [&](const std::string& text) {
            std::vector<uint32_t> v;
            tok.encode_raw(text, false, v);
            if (tok.chat) tok.append_slice(4, v);  // turn_close (e.g. </s>)
            return v;
        };

        // 1) Fixed preamble: Optional DateTime (only when asked) + Persona + Summary Memory + RAG
        bool inject_dt = needs_datetime(user_query);
        std::string dt_line = inject_dt ? ("現在は" + current_datetime_ja() + "です。") : "";
        std::string sys_prefix;
        if (inject_dt) {
            sys_prefix += "[現在日時]\n" + dt_line + "\n\n";
        }
        if (ch && !ch->prompt.empty()) {
            sys_prefix += "[性格・設定]\n" + ch->prompt + "\n\n";
        }
        if (!summary_memory.empty()) {
            sys_prefix += "[これまでの会話の記憶]\n" + summary_memory + "\n\n";
        }

        std::string rag_block;
        if (!rag_hits.empty()) {
            rag_block = "[参考情報]\n";
            for (size_t i = 0; i < rag_hits.size(); i++) {
                rag_block += strfmt("(%zu:%s) %s\n", i + 1, rag_hits[i].source.c_str(), rag_hits[i].text.c_str());
            }
            rag_block += "\n";
        }

        // Current query tokens (without prefix, to measure)
        std::vector<uint32_t> cur_toks = encode_turn_user(sys_prefix + rag_block + user_query, history.empty());

        // If sys_prefix + rag_block + user_query itself exceeds budget, shrink RAG first
        if ((int)cur_toks.size() > budget && !rag_hits.empty()) {
            for (int keep = (int)rag_hits.size() - 1; keep >= 0; keep--) {
                rag_block.clear();
                if (keep > 0) {
                    rag_block = "[参考情報]\n";
                    for (int i = 0; i < keep; i++) {
                        rag_block += strfmt("(%d:%s) %s\n", i + 1, rag_hits[i].source.c_str(), rag_hits[i].text.c_str());
                    }
                    rag_block += "\n";
                }
                cur_toks = encode_turn_user(sys_prefix + rag_block + user_query, history.empty());
                if ((int)cur_toks.size() <= budget) break;
            }
        }

        int rem = std::max(0, budget - (int)cur_toks.size());

        // 2) Pack recent history from newest to oldest within remaining budget
        std::vector<std::vector<uint32_t>> hist_blocks;
        int inc = 0;
        for (int i = (int)history.size() - 1; i >= 0; i--) {
            bool is_first = (i == 0);
            std::string u_txt = is_first ? (sys_prefix + history[i].user) : history[i].user;
            auto ut = encode_turn_user(u_txt, is_first);
            auto at = encode_turn_assistant(history[i].assistant);
            int need = (int)(ut.size() + at.size());
            // When history is included, sys_prefix moves from current query to first included turn
            std::string dt_tag = inject_dt ? ("[" + dt_line + "]\n") : "";
            if (inc == 0) {
                auto cur_no_sys = encode_turn_user(dt_tag + rag_block + user_query, false);
                int delta = (int)cur_no_sys.size() - (int)cur_toks.size();
                if (need + delta > rem) break;
                rem -= (need + delta);
            } else {
                if (need > rem) break;
                rem -= need;
            }
            ut.insert(ut.end(), at.begin(), at.end());
            hist_blocks.push_back(std::move(ut));
            inc++;
        }

        out_history_included = inc;
        out_history_dropped = (int)history.size() - inc;

        std::vector<uint32_t> final_toks;
        if (inc == 0) {
            final_toks = std::move(cur_toks);
        } else {
            // Re-encode the oldest included turn so it carries sys_prefix + Turn1 prefix cleanly
            int oldest_idx = (int)history.size() - inc;
            if (oldest_idx > 0) {
                auto ut = encode_turn_user(sys_prefix + history[oldest_idx].user, true);
                auto at = encode_turn_assistant(history[oldest_idx].assistant);
                ut.insert(ut.end(), at.begin(), at.end());
                hist_blocks.back() = std::move(ut);
            }
            for (int i = (int)hist_blocks.size() - 1; i >= 0; i--) {
                final_toks.insert(final_toks.end(), hist_blocks[i].begin(), hist_blocks[i].end());
            }
            std::string dt_tag = inject_dt ? ("[" + dt_line + "]\n") : "";
            auto cur_q = encode_turn_user(dt_tag + rag_block + user_query, false);
            final_toks.insert(final_toks.end(), cur_q.begin(), cur_q.end());
        }

        if ((int)final_toks.size() > budget) {
            final_toks.resize((size_t)budget);
        }
        out_budget_used = (int)final_toks.size();
        return final_toks;
    }

    // Build summarization prompt (existing summary + oldest turns -> <= 1000 chars)
    std::string build_summary_prompt(size_t turns_to_compact) const {
        std::string p = "以下の会話内容を、今後の会話で必要な事実（名前・好み・約束・前提・決定事項）を残して日本語1000文字以内で簡潔に要約してください。\n\n";
        if (!summary_memory.empty()) {
            p += "[既存の要約]\n" + summary_memory + "\n\n";
        }
        p += "[今回要約する会話]\n";
        size_t lim = std::min(turns_to_compact, history.size());
        for (size_t i = 0; i < lim; i++) {
            p += "ユーザー: " + history[i].user + "\nアシスタント: " + history[i].assistant + "\n";
        }
        p += "\n要約:";
        return p;
    }
};
