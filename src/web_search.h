// web_search.h - API-key-free Japanese Wikipedia + NHK News RSS fetcher via WinHTTP
#pragma once
#include "rag.h"
#include "json.h"
#include <winhttp.h>

class WebSearcher {
public:
    static std::string url_encode(const std::string& s) {
        static const char hex[] = "0123456789ABCDEF";
        std::string out;
        out.reserve(s.size() * 3);
        for (unsigned char c : s) {
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                c == '-' || c == '_' || c == '.' || c == '~') {
                out.push_back((char)c);
            } else {
                out.push_back('%');
                out.push_back(hex[c >> 4]);
                out.push_back(hex[c & 0xF]);
            }
        }
        return out;
    }

    static std::string strip_tags(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        bool in_tag = false;
        for (size_t i = 0; i < s.size(); i++) {
            char c = s[i];
            if (c == '<') { in_tag = true; continue; }
            if (c == '>') { in_tag = false; continue; }
            if (!in_tag) out.push_back(c);
        }
        auto replace_all = [&](const char* from, const char* to) {
            size_t fl = strlen(from), tl = strlen(to), p = 0;
            while ((p = out.find(from, p)) != std::string::npos) {
                out.replace(p, fl, to);
                p += tl;
            }
        };
        replace_all("&amp;", "&");
        replace_all("&lt;", "<");
        replace_all("&gt;", ">");
        replace_all("&quot;", "\"");
        replace_all("&#39;", "'");
        replace_all("&nbsp;", " ");
        return out;
    }

    static std::string http_get(const std::wstring& host, INTERNET_PORT port, const std::wstring& path, bool https) {
        std::string body;
        HINTERNET hSes = WinHttpOpen(L"llm-native/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!hSes) return body;
        WinHttpSetTimeouts(hSes, 3000, 3000, 3000, 4000);
        HINTERNET hCon = WinHttpConnect(hSes, host.c_str(), port, 0);
        if (hCon) {
            DWORD flags = https ? WINHTTP_FLAG_SECURE : 0;
            HINTERNET hReq = WinHttpOpenRequest(hCon, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
            if (hReq) {
                if (WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
                    WinHttpReceiveResponse(hReq, nullptr)) {
                    DWORD avail = 0;
                    while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
                        std::string chunk(avail, '\0');
                        DWORD rd = 0;
                        if (WinHttpReadData(hReq, &chunk[0], avail, &rd) && rd > 0) {
                            chunk.resize(rd);
                            body += chunk;
                            if (body.size() > (512U << 10)) break;
                        } else break;
                    }
                }
                WinHttpCloseHandle(hReq);
            }
            WinHttpCloseHandle(hCon);
        }
        WinHttpCloseHandle(hSes);
        return body;
    }

    static bool wants_news(const std::string& q) {
        static const char* kws[] = {"ニュース", "最新", "最近", "今日", "本日", "速報", "話題", "news"};
        std::string low = q;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c += 32;
        for (const char* k : kws) if (low.find(k) != std::string::npos) return true;
        return false;
    }

    // Simplify Japanese question into cleaner search query for Wikipedia search API
    static std::string clean_query(const std::string& q) {
        std::string s = q;
        static const char* drops[] = {
            "について教えてください", "について教えて", "とは何ですか", "って何ですか",
            "とは？", "って何？", "を教えてください", "を教えて", "教えてください", "教えて",
            "とは", "ですか", "？", "?"
        };
        for (const char* d : drops) {
            size_t p = 0;
            size_t dl = strlen(d);
            while ((p = s.find(d, p)) != std::string::npos) s.erase(p, dl);
        }
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return q;
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    }

    static std::vector<RagHit> fetch_nhk_news(int max_items = 4) {
        std::vector<RagHit> out;
        std::string xml = http_get(L"www.nhk.or.jp", INTERNET_DEFAULT_HTTPS_PORT, L"/rss/news/cat0.xml", true);
        if (xml.empty()) return out;
        size_t pos = 0;
        std::string joined;
        int cnt = 0;
        while (cnt < max_items && (pos = xml.find("<item>", pos)) != std::string::npos) {
            size_t end = xml.find("</item>", pos);
            if (end == std::string::npos) break;
            std::string item = xml.substr(pos, end - pos);
            auto tag_val = [&](const char* tag) -> std::string {
                std::string o = "<" + std::string(tag) + ">";
                std::string c = "</" + std::string(tag) + ">";
                size_t p1 = item.find(o);
                if (p1 == std::string::npos) return "";
                p1 += o.size();
                size_t p2 = item.find(c, p1);
                if (p2 == std::string::npos) return "";
                std::string v = strip_tags(item.substr(p1, p2 - p1));
                size_t cd1 = v.find("<![CDATA[");
                if (cd1 != std::string::npos) {
                    v = v.substr(cd1 + 9);
                    size_t cd2 = v.rfind("]]>");
                    if (cd2 != std::string::npos) v.resize(cd2);
                }
                return v;
            };
            std::string title = tag_val("title");
            std::string desc = tag_val("description");
            if (!title.empty()) {
                if (!joined.empty()) joined += "\n";
                joined += "・" + title;
                if (!desc.empty()) joined += "（" + desc + "）";
                cnt++;
            }
            pos = end + 7;
        }
        if (!joined.empty()) {
            auto offs = RagIndex::utf8_offsets(joined);
            if (offs.size() - 1 > 450) joined = joined.substr(0, offs[450]) + "...";
            out.push_back({"web:NHKニュース主要", joined, 10.0});
        }
        return out;
    }

    static std::vector<RagHit> fetch_wikipedia_ja(const std::string& query) {
        std::vector<RagHit> out;
        std::string cq = clean_query(query);
        std::string path = "/w/api.php?action=query&list=search&srsearch=" + url_encode(cq) + "&srlimit=2&format=json&utf8=1";
        std::string raw = http_get(L"ja.wikipedia.org", INTERNET_DEFAULT_HTTPS_PORT, u2w(path), true);
        if (raw.empty()) return out;
        JVal jv;
        if (!JParser(raw.data(), raw.size()).parse(jv)) return out;
        const JVal* qobj = jv.get("query");
        const JVal* sarr = qobj ? qobj->get("search") : nullptr;
        if (!sarr || sarr->t != JVal::ARR || sarr->a.empty()) return out;

        for (size_t i = 0; i < sarr->a.size() && i < 2; i++) {
            std::string title = sarr->a[i].str("title");
            std::string snip = strip_tags(sarr->a[i].str("snippet"));
            std::string extract;
            if (i == 0 && !title.empty()) {
                std::string spath = "/api/rest_v1/page/summary/" + url_encode(title);
                std::string sraw = http_get(L"ja.wikipedia.org", INTERNET_DEFAULT_HTTPS_PORT, u2w(spath), true);
                JVal sj;
                if (!sraw.empty() && JParser(sraw.data(), sraw.size()).parse(sj)) {
                    extract = sj.str("extract");
                }
            }
            std::string txt = !extract.empty() ? extract : snip;
            auto offs = RagIndex::utf8_offsets(txt);
            if (offs.size() - 1 > 320) txt = txt.substr(0, offs[320]) + "...";
            if (!txt.empty()) {
                out.push_back({"wiki:" + title, txt, 10.0 - (double)i});
            }
        }
        return out;
    }

    static std::vector<RagHit> search(const std::string& query) {
        std::vector<RagHit> hits;
        if (wants_news(query)) {
            auto nh = fetch_nhk_news(4);
            hits.insert(hits.end(), nh.begin(), nh.end());
        }
        auto wh = fetch_wikipedia_ja(query);
        hits.insert(hits.end(), wh.begin(), wh.end());
        return hits;
    }
};
