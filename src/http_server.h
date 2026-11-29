// http_server.h - 127.0.0.1 OpenAI-compatible HTTP server + minimal Web UI
#pragma once
#include "model.h"
#include "json.h"
#include "rag.h"
#include "persona.h"
#include "web_search.h"

struct ModelEntry {
    std::string id;
    std::string filename;
    std::string path;
    uint64_t size_bytes = 0;
    AsmbinV4Hdr hdr{};
};

static std::vector<ModelEntry> scan_models_dir(const std::string& dir) {
    std::vector<ModelEntry> list;
    std::wstring pat = u2w(dir + "\\*.v4.asmbin");
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return list;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string fn = w2u(fd.cFileName);
        std::string full = dir + "\\" + fn;
        std::string id = fn;
        const std::string suf = ".v4.asmbin";
        if (ends_with(id, suf)) id.resize(id.size() - suf.size());

        HANDLE fh = CreateFileW(u2w(full).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fh != INVALID_HANDLE_VALUE) {
            AsmbinV4Hdr hdr{};
            DWORD rd = 0;
            if (ReadFile(fh, &hdr, 256, &rd, nullptr) && rd == 256 && memcmp(hdr.magic, "ASML", 4) == 0 && hdr.version == 4) {
                LARGE_INTEGER fsz;
                GetFileSizeEx(fh, &fsz);
                list.push_back({id, fn, full, (uint64_t)fsz.QuadPart, hdr});
            }
            CloseHandle(fh);
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(list.begin(), list.end(), [](auto& a, auto& b) { return a.id < b.id; });
    return list;
}

static const char* WEBUI_HTML = R"HTML(<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM + RAG + ネット検索</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0f1419;color:#e6edf3;margin:0;padding:20px;max-width:940px;margin-inline:auto}
h1{font-size:1.25rem;margin:0 0 12px}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;background:#161b22;border:1px solid #30363d;padding:10px 12px;border-radius:8px;margin-bottom:10px}
select,input,textarea,button{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 10px;font:inherit}
button{background:#238636;border-color:#2ea043;cursor:pointer;font-weight:600}
button.sec{background:#21262d;border-color:#30363d}
button.warn{background:#8b2635;border-color:#a43243}
details{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 12px;margin-bottom:10px}
summary{cursor:pointer;font-weight:600}
#log{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;min-height:220px;max-height:420px;overflow-y:auto;white-space:pre-wrap;line-height:1.5;margin-bottom:10px}
.row{display:flex;gap:8px} textarea{flex:1;min-height:60px}
.meta{font-size:.84rem;color:#8b949e}
.rag-hits{font-size:.82rem;color:#a5d6ff;margin-top:6px;white-space:pre-wrap}
</style></head><body>
<h1>LLM + RAG + ネット検索 <span class="meta">(CPU Native / 性格・記憶対応)</span></h1>
<div class="bar">
  <select id="model"></select>
  <button onclick="loadModel()">ロード</button>
  <button class="sec" onclick="unloadModel()">アンロード</button>
  <span id="status" class="meta">接続中...</span>
</div>
<details>
  <summary>モデル フォルダ / ファイル指定（<span id="mdir_disp">-</span>）</summary>
  <div style="display:grid;gap:8px;margin-top:10px">
    <div class="row">
      <input id="mdir_in" placeholder="モデルフォルダのパス" style="flex:1">
      <button class="sec" onclick="pickPath('folder','asmbin','mdir_in')">参照...</button>
      <button onclick="setModelsDir()">フォルダ変更</button>
    </div>
    <div class="row">
      <input id="mfile_in" placeholder="直接ロードする .v4.asmbin ファイルのフルパス" style="flex:1">
      <button class="sec" onclick="pickPath('file','asmbin','mfile_in')">参照...</button>
      <button onclick="loadModelFile()">ファイル直接ロード</button>
    </div>
  </div>
</details>
<div class="bar">
  <span>性格:</span>
  <select id="char" onchange="selectChar()"></select>
  <button class="sec" onclick="reloadChars()">性格再読込</button>
  <button class="warn" onclick="clearHist()">履歴を消す</button>
  <label style="display:flex;align-items:center;gap:4px;cursor:pointer"><input type="checkbox" id="use_rag"> RAG使用</label>
  <label style="display:flex;align-items:center;gap:4px;cursor:pointer"><input type="checkbox" id="use_web"> ネット検索(Wiki/ニュース)</label>
  <span id="mem_stat" class="meta"></span>
</div>
<details>
  <summary>性格・記憶エディタ（<span id="edit_char_name">-</span>）</summary>
  <div style="display:grid;gap:8px;margin-top:10px">
    <div class="row">
      <input id="edit_cid" placeholder="キャラクター名 (例: default)" style="width:200px">
      <button onclick="saveChar()">性格を保存 / 新規作成</button>
    </div>
    <textarea id="edit_char_txt" placeholder="性格・口調・役割を Markdown で記述..." style="min-height:90px"></textarea>
    <div class="row" style="align-items:center">
      <span class="meta">記憶要約（<span id="edit_mem_len">0</span> / 1000字）:</span>
      <button class="sec" onclick="saveMem()">記憶要約を保存</button>
    </div>
    <textarea id="edit_mem_txt" placeholder="自動生成された要約メモリをここで直接確認・修正できます..." style="min-height:90px"></textarea>
  </div>
</details>
<details>
  <summary>RAG ナレッジ管理（<span id="rag_stat">0 チャンク</span>）</summary>
  <div style="display:grid;gap:8px;margin-top:10px">
    <div class="row">
      <input id="rdir_in" placeholder="RAG フォルダのパス" style="flex:1">
      <button class="sec" onclick="pickPath('folder','text','rdir_in')">参照...</button>
      <button onclick="reloadRag()">フォルダ読込</button>
    </div>
    <div class="row">
      <input id="rfile_in" placeholder="追加するテキストファイルのパス (.txt/.md/.csv/.json/.log)" style="flex:1">
      <button class="sec" onclick="pickPath('file','text','rfile_in')">参照...</button>
      <button onclick="addRagFile()">ファイル追加</button>
    </div>
    <div class="row">
      <input id="rag_src" placeholder="出典名 (例: memo.txt)" style="width:220px">
      <button onclick="addRag()">テキスト追加</button>
      <button class="sec" onclick="clearRag()">クリア</button>
    </div>
    <textarea id="rag_txt" placeholder="ここに検索させたいテキスト（仕様書・メモ・記事など）を貼り付けて「テキスト追加」..." style="min-height:72px"></textarea>
  </div>
</details>
<div id="log"></div>
<div class="row">
  <textarea id="prompt" placeholder="メッセージを入力...">あなたは誰ですか？</textarea>
  <button onclick="sendChat()">送信</button>
</div>
<div id="metrics" class="meta" style="margin-top:8px"></div>
<div id="hits" class="rag-hits"></div>
<script>
async function refresh(){
  const [h,m,r,c]=await Promise.all([
    fetch('/health').then(r=>r.json()),
    fetch('/v1/models').then(r=>r.json()),
    fetch('/v1/rag/status').then(r=>r.json()),
    fetch('/v1/characters').then(r=>r.json())
  ]);
  const sel=document.getElementById('model'); sel.innerHTML='';
  m.data.forEach(x=>{const o=document.createElement('option');o.value=x.id;o.textContent=x.id+(x.loaded?' (loaded)':'');if(x.loaded)o.selected=true;sel.appendChild(o);});
  document.getElementById('status').textContent=`${h.simd} | threads=${h.threads} | loaded=${h.loaded_model||'none'}`;
  document.getElementById('mdir_disp').textContent=m.models_dir||'-';
  if(!document.getElementById('mdir_in').value && m.models_dir) document.getElementById('mdir_in').value=m.models_dir;
  document.getElementById('rag_stat').textContent=`${r.docs} 文書 / ${r.chunks} チャンク`;
  if(!document.getElementById('rdir_in').value && r.dir) document.getElementById('rdir_in').value=r.dir;
  if(r.chunks>0 && !window._ragInit){document.getElementById('use_rag').checked=true; window._ragInit=true;}

  const csel=document.getElementById('char'); csel.innerHTML='';
  const o0=document.createElement('option'); o0.value=''; o0.textContent='(性格なし/単発)'; csel.appendChild(o0);
  c.characters.forEach(x=>{const o=document.createElement('option');o.value=x.id;o.textContent=x.id;if(x.id===c.active_character)o.selected=true;csel.appendChild(o);});
  document.getElementById('mem_stat').textContent=`履歴=${c.history_turns}往復 | 要約=${c.summary_chars}字${c.summarizing?' (要約中...)':''}`;
  document.getElementById('edit_char_name').textContent=c.active_character||'(未選択)';
  if(window._lastChar !== c.active_character || window._forceLoadEditor){
    document.getElementById('edit_cid').value=c.active_character||'';
    document.getElementById('edit_char_txt').value=c.active_prompt||'';
    document.getElementById('edit_mem_txt').value=c.summary_memory||'';
    document.getElementById('edit_mem_len').textContent=c.summary_chars||0;
    window._lastChar=c.active_character;
    window._forceLoadEditor=false;
  }
  const log=document.getElementById('log');
  if(c.history && c.history.length){
    log.textContent=c.history.map(t=>`あなた: ${t.user}\nAI: ${t.assistant}`).join('\n\n');
    log.scrollTop=log.scrollHeight;
  } else if(!window._busy){
    log.textContent=c.summary_memory?`[記憶要約]\n${c.summary_memory}`:'(履歴なし)';
  }
}
async function pickPath(mode,filter,targetId){
  const r=await fetch('/v1/ui/pick-path',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,filter})}).then(r=>r.json());
  if(r.path) document.getElementById(targetId).value=r.path;
}
async function setModelsDir(){
  const dir=document.getElementById('mdir_in').value.trim();
  if(!dir) return;
  const r=await fetch('/v1/models/dir',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dir})}).then(r=>r.json());
  if(r.error){alert(r.error.message);return;}
  await refresh();
}
async function loadModelFile(){
  const p=document.getElementById('mfile_in').value.trim();
  if(!p) return;
  document.getElementById('status').textContent='ロード中...';
  const r=await fetch('/v1/model/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:p})}).then(r=>r.json());
  if(r.error) alert(r.error.message);
  await refresh();
}
async function addRagFile(){
  const path=document.getElementById('rfile_in').value.trim();
  if(!path) return;
  const r=await fetch('/v1/rag/add-file',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})}).then(r=>r.json());
  if(r.error){alert(r.error.message);return;}
  document.getElementById('use_rag').checked=true;
  await refresh();
}
async function loadModel(){
  document.getElementById('status').textContent='ロード中...';
  await fetch('/v1/model/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:document.getElementById('model').value})});
  await refresh();
}
async function unloadModel(){ await fetch('/v1/model/unload',{method:'POST'}); await refresh(); }
async function selectChar(){
  window._forceLoadEditor=true;
  await fetch('/v1/characters/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({character:document.getElementById('char').value})});
  await refresh();
}
async function reloadChars(){ window._forceLoadEditor=true; await fetch('/v1/characters/reload',{method:'POST'}); await refresh(); }
async function saveChar(){
  const character=document.getElementById('edit_cid').value.trim();
  const prompt=document.getElementById('edit_char_txt').value;
  if(!character){alert('キャラクター名を入力してください');return;}
  const r=await fetch('/v1/characters/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({character,prompt})}).then(r=>r.json());
  if(r.error){alert(r.error.message);return;}
  window._forceLoadEditor=true;
  await refresh();
}
async function saveMem(){
  const summary=document.getElementById('edit_mem_txt').value;
  const r=await fetch('/v1/memory/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({summary})}).then(r=>r.json());
  if(r.error){alert(r.error.message);return;}
  window._forceLoadEditor=true;
  await refresh();
}
document.getElementById('edit_mem_txt').addEventListener('input',function(){
  document.getElementById('edit_mem_len').textContent=Array.from(this.value).length;
});
async function clearHist(){
  window._forceLoadEditor=true;
  await fetch('/v1/history/clear',{method:'POST',headers:{'Content-Type':'application/json'},body:'{"clear_summary":true}'});
  await refresh();
}
async function addRag(){
  const source=document.getElementById('rag_src').value.trim()||'note.txt';
  const content=document.getElementById('rag_txt').value;
  if(!content.trim()) return;
  await fetch('/v1/rag/add',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source,content})});
  document.getElementById('rag_txt').value='';
  document.getElementById('use_rag').checked=true;
  await refresh();
}
async function reloadRag(){
  const dir=document.getElementById('rdir_in').value.trim();
  await fetch('/v1/rag/reload',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dir})});
  if(dir) document.getElementById('use_rag').checked=true;
  await refresh();
}
async function clearRag(){ await fetch('/v1/rag/clear',{method:'POST'}); await refresh(); }
async function sendChat(){
  if(window._busy) return;
  const ta=document.getElementById('prompt');
  const p=ta.value;
  if(!p.trim()) return;
  const rag=document.getElementById('use_rag').checked;
  const web_search=document.getElementById('use_web').checked;
  const ch=document.getElementById('char').value;
  window._busy=true;
  ta.value='';
  document.getElementById('log').textContent+='\n\nあなた: '+p+'\nAI: 生成中...';
  document.getElementById('hits').textContent='';
  const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:document.getElementById('model').value,character:ch,temperature:0,rag,web_search,messages:[{role:'user',content:p}]})}).then(r=>r.json());
  window._busy=false;
  if(r.error){document.getElementById('log').textContent='Error: '+r.error.message;return;}
  const mm=r.asm_llm_meta;
  document.getElementById('metrics').textContent=`prefill=${mm.prefill_tok_s.toFixed(2)} tok/s | decode=${mm.decode_tok_s.toFixed(2)} tok/s | budget=${mm.budget_used}/${mm.budget_limit} tok | hist=${mm.history_included} (drop=${mm.history_dropped}) | rag=${mm.rag_used?'ON':'OFF'} | web=${mm.web_used?'ON':'OFF'}`;
  if(mm.rag_hits && mm.rag_hits.length){
    document.getElementById('hits').textContent='参照チャンク:\n'+mm.rag_hits.map((x,i)=>`[${i+1}] ${x.source} (score=${x.score.toFixed(2)}): ${x.preview}`).join('\n');
  }
  await refresh();
}
document.getElementById('prompt').addEventListener('keydown',function(e){
  if(e.key==='Enter' && !e.shiftKey && !e.isComposing){
    e.preventDefault();
    sendChat();
  }
});
refresh();
</script></body></html>)HTML";

class HttpServer {
public:
    CpuInfo ci;
    ThreadPool& pool;
    ModelRunner& runner;
    RagIndex& rag;
    PersonaManager& persona;
    std::string models_dir;
    bool try_large_pages = true;
    bool allow_avx512 = false;
    std::string loaded_id;
    std::string loaded_filename;
    double start_time = now_sec();
    CRITICAL_SECTION lock{};

    HttpServer(const CpuInfo& c, ThreadPool& p, ModelRunner& r, RagIndex& rg, PersonaManager& pm, std::string mdir, bool lp, bool a512)
        : ci(c), pool(p), runner(r), rag(rg), persona(pm), models_dir(std::move(mdir)), try_large_pages(lp), allow_avx512(a512) {
        InitializeCriticalSection(&lock);
    }
    ~HttpServer() { DeleteCriticalSection(&lock); }

    bool serve(const std::string& host, int port) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
        SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) return false;
        int yes = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        addr.sin_port = htons((u_short)port);
        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 16) != 0) {
            closesocket(srv);
            return false;
        }
        logf("[http] Listening on http://%s:%d/ (models_dir=%s)", host.c_str(), port, models_dir.c_str());
        for (;;) {
            SOCKET cli = accept(srv, nullptr, nullptr);
            if (cli == INVALID_SOCKET) break;
            handle_client(cli);
            closesocket(cli);
        }
        closesocket(srv);
        WSACleanup();
        return true;
    }

private:
    static void send_all(SOCKET s, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = send(s, data + sent, (int)std::min<size_t>(len - sent, 65536), 0);
            if (n <= 0) break;
            sent += (size_t)n;
        }
    }

    static void send_resp(SOCKET s, int code, const char* status, const char* ctype, const std::string& body) {
        std::string hdr = strfmt(
            "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n",
            code, status, ctype, body.size());
        send_all(s, hdr.data(), hdr.size());
        if (!body.empty()) send_all(s, body.data(), body.size());
    }

    static bool read_http_req(SOCKET s, std::string& method, std::string& path, std::string& body) {
        std::string buf;
        char tmp[4096];
        size_t hdr_end = std::string::npos;
        while (buf.size() < 65536) {
            int n = recv(s, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, (size_t)n);
            hdr_end = buf.find("\r\n\r\n");
            if (hdr_end != std::string::npos) break;
        }
        if (hdr_end == std::string::npos) return false;
        std::string hdr = buf.substr(0, hdr_end);
        size_t sp1 = hdr.find(' ');
        size_t sp2 = hdr.find(' ', sp1 + 1);
        size_t nl = hdr.find("\r\n");
        if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
        method = hdr.substr(0, sp1);
        path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t q = path.find('?');
        if (q != std::string::npos) path.resize(q);

        size_t clen = 0;
        std::string low = hdr;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c += 32;
        size_t p = low.find("content-length:");
        if (p != std::string::npos && p < nl + hdr.size()) {
            clen = (size_t)strtoull(hdr.c_str() + p + 15, nullptr, 10);
        }
        body = buf.substr(hdr_end + 4);
        while (body.size() < clen && body.size() < (4ULL << 20)) {
            int n = recv(s, tmp, sizeof(tmp), 0);
            if (n <= 0) break;
            body.append(tmp, (size_t)n);
        }
        if (body.size() > clen) body.resize(clen);
        return true;
    }

    const ModelEntry* find_model(const std::vector<ModelEntry>& list, const std::string& q) {
        for (auto& m : list) {
            if (m.id == q || m.filename == q) return &m;
        }
        return nullptr;
    }

    bool ensure_loaded(const std::string& q, std::string& err, bool& reused) {
        if (runner.loaded && (q.empty() || q == loaded_id || q == loaded_filename || q == runner.file.path)) {
            reused = true;
            return true;
        }
        if (!q.empty()) {
            DWORD attr = GetFileAttributesW(u2w(q).c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
                reused = false;
                if (!runner.init_model(q, try_large_pages, allow_avx512, err)) return false;
                loaded_filename = base_name(q);
                loaded_id = loaded_filename;
                const std::string suf = ".v4.asmbin";
                if (ends_with(loaded_id, suf)) loaded_id.resize(loaded_id.size() - suf.size());
                logf("[model] Loaded file %s (%llu B, %.2fs, large_pages=%s)",
                     q.c_str(), (unsigned long long)runner.file.hdr.file_size, runner.file.load_seconds,
                     runner.file.buf.large ? "true" : "false");
                return true;
            }
        }
        auto list = scan_models_dir(models_dir);
        const ModelEntry* m = q.empty() ? (list.empty() ? nullptr : &list[0]) : find_model(list, q);
        if (!m) {
            err = "Model not found: " + q;
            return false;
        }
        reused = false;
        if (!runner.init_model(m->path, try_large_pages, allow_avx512, err)) return false;
        loaded_id = m->id;
        loaded_filename = m->filename;
        logf("[model] Loaded %s (%llu B, %.2fs, large_pages=%s)",
             m->filename.c_str(), (unsigned long long)m->size_bytes, runner.file.load_seconds,
             runner.file.buf.large ? "true" : "false");
        return true;
    }

    static std::string pick_path_dialog(bool folder, const std::string& filter_kind) {
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        std::string res;
        if (folder) {
            IFileOpenDialog* dlg = nullptr;
            if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_IFileOpenDialog, (void**)&dlg)) && dlg) {
                DWORD opts = 0;
                dlg->GetOptions(&opts);
                dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST);
                if (SUCCEEDED(dlg->Show(nullptr))) {
                    IShellItem* item = nullptr;
                    if (SUCCEEDED(dlg->GetResult(&item)) && item) {
                        PWSTR p = nullptr;
                        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &p)) && p) {
                            res = w2u(p);
                            CoTaskMemFree(p);
                        }
                        item->Release();
                    }
                }
                dlg->Release();
            }
        } else {
            wchar_t buf[MAX_PATH * 4] = {0};
            OPENFILENAMEW ofn{};
            ofn.lStructSize = sizeof(ofn);
            ofn.lpstrFile = buf;
            ofn.nMaxFile = (DWORD)(sizeof(buf) / sizeof(buf[0]));
            ofn.lpstrFilter = (filter_kind == "asmbin")
                ? L"asmbin v4 (*.v4.asmbin)\0*.v4.asmbin\0All Files (*.*)\0*.*\0"
                : L"Text/Docs (*.txt;*.md;*.csv;*.json;*.log)\0*.txt;*.md;*.csv;*.json;*.log\0All Files (*.*)\0*.*\0";
            ofn.nFilterIndex = 1;
            ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
            if (GetOpenFileNameW(&ofn)) res = w2u(buf);
        }
        CoUninitialize();
        return res;
    }

    static DWORD WINAPI bg_summarize_proc(LPVOID p) {
        auto* self = (HttpServer*)p;
        EnterCriticalSection(&self->lock);
        if (self->runner.loaded && !self->persona.active_char.empty() &&
            (int)self->persona.history.size() >= self->persona.summary_threshold) {
            std::string target_char = self->persona.active_char;
            size_t keep = (size_t)std::max(0, self->persona.keep_recent_turns);
            size_t compact_cnt = self->persona.history.size() > keep ? (self->persona.history.size() - keep) : self->persona.history.size();
            if (compact_cnt > 0) {
                std::string sprompt = self->persona.build_summary_prompt(compact_cnt);
                GenMetrics met;
                double t0 = now_sec();
                std::string sum = self->runner.generate(self->pool, sprompt, 256, 0.0f, met);
                sum = PersonaManager::trim_utf8_chars(sum, (size_t)self->persona.max_summary_chars);
                if (self->persona.active_char == target_char && !sum.empty()) {
                    self->persona.summary_memory = sum;
                    self->persona.history.erase(self->persona.history.begin(), self->persona.history.begin() + (ptrdiff_t)compact_cnt);
                    self->persona.save_summary();
                    self->persona.save_history();
                    self->persona.last_summary_sec = now_sec() - t0;
                    logf("[memory] Compacted %zu turns for '%s' into %zu chars in %.2fs",
                         compact_cnt, target_char.c_str(), PersonaManager::count_utf8_chars(sum), self->persona.last_summary_sec);
                }
            }
        }
        self->persona.summarizing.store(false);
        LeaveCriticalSection(&self->lock);
        return 0;
    }

    void maybe_spawn_summarizer() {
        if (persona.active_char.empty()) return;
        if ((int)persona.history.size() < persona.summary_threshold) return;
        bool expected = false;
        if (persona.summarizing.compare_exchange_strong(expected, true)) {
            HANDLE h = CreateThread(nullptr, 0, &HttpServer::bg_summarize_proc, this, 0, nullptr);
            if (h) CloseHandle(h);
            else persona.summarizing.store(false);
        }
    }

    void handle_client(SOCKET s) {
        std::string method, path, body;
        if (!read_http_req(s, method, path, body)) return;
        if (method == "OPTIONS") { send_resp(s, 204, "No Content", "text/plain", ""); return; }

        if (method == "GET" && path == "/") {
            send_resp(s, 200, "OK", "text/html; charset=utf-8", WEBUI_HTML);
            return;
        }
        if (method == "GET" && path == "/health") {
            EnterCriticalSection(&lock);
            auto list = scan_models_dir(models_dir);
            std::string json = strfmt(
                "{\"status\":\"ok\",\"platform\":\"windows\",\"backend\":\"native-cpu\",\"simd\":\"%s\","
                "\"threads\":%d,\"physical_cores\":%d,\"logical_cpus\":%d,\"large_pages\":%s,"
                "\"uptime_seconds\":%.2f,\"loaded_model\":%s,\"loaded_model_file\":%s,"
                "\"quant_type\":%u,\"models_count\":%zu,\"rag_docs\":%zu,\"rag_chunks\":%zu}",
                allow_avx512 ? "avx512" : "avx2",
                pool.size(), ci.physical, ci.logical,
                (runner.loaded && runner.file.buf.large) ? "true" : "false",
                now_sec() - start_time,
                runner.loaded ? jesc(loaded_id).c_str() : "null",
                runner.loaded ? jesc(loaded_filename).c_str() : "null",
                runner.loaded ? (unsigned)runner.file.hdr.quant_type : 0u,
                list.size(), rag.doc_count(), rag.chunk_count());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "GET" && path == "/v1/rag/status") {
            EnterCriticalSection(&lock);
            auto srcs = rag.list_sources();
            std::string slist = "[";
            for (size_t i = 0; i < srcs.size(); i++) {
                if (i) slist += ',';
                slist += jesc(srcs[i]);
            }
            slist += ']';
            std::string json = strfmt("{\"docs\":%zu,\"chunks\":%zu,\"dir\":%s,\"sources\":%s}",
                                      rag.doc_count(), rag.chunk_count(), jesc(rag.docs_dir).c_str(), slist.c_str());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/rag/add") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string src = req.str("source", "note.txt");
            std::string content = req.str("content");
            EnterCriticalSection(&lock);
            int added = rag.add_document(src, content);
            std::string json = strfmt("{\"added_chunks\":%d,\"docs\":%zu,\"chunks\":%zu}", added, rag.doc_count(), rag.chunk_count());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/rag/reload") {
            JVal req;
            std::string dir;
            if (!body.empty() && JParser(body.data(), body.size()).parse(req)) dir = req.str("dir");
            EnterCriticalSection(&lock);
            if (dir.empty()) dir = rag.docs_dir;
            rag.clear();
            int files = rag.load_directory(dir);
            std::string json = strfmt("{\"reloaded_files\":%d,\"docs\":%zu,\"chunks\":%zu}", files, rag.doc_count(), rag.chunk_count());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/rag/clear") {
            EnterCriticalSection(&lock);
            rag.clear();
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", "{\"cleared\":true}");
            return;
        }
        if (method == "GET" && path == "/v1/characters") {
            EnterCriticalSection(&lock);
            std::string clist = "[";
            for (size_t i = 0; i < persona.characters.size(); i++) {
                if (i) clist += ',';
                clist += strfmt("{\"id\":%s,\"prompt_chars\":%zu}",
                                jesc(persona.characters[i].id).c_str(),
                                PersonaManager::count_utf8_chars(persona.characters[i].prompt));
            }
            clist += "]";
            std::string hlist = "[";
            for (size_t i = 0; i < persona.history.size(); i++) {
                if (i) hlist += ',';
                hlist += strfmt("{\"user\":%s,\"assistant\":%s}",
                                jesc(persona.history[i].user).c_str(),
                                jesc(persona.history[i].assistant).c_str());
            }
            hlist += "]";
            const CharacterInfo* ac = persona.get_active_character();
            std::string json = strfmt(
                "{\"active_character\":%s,\"active_prompt\":%s,\"characters\":%s,\"history_turns\":%zu,\"history\":%s,"
                "\"summary_chars\":%zu,\"summary_memory\":%s,\"summary_threshold\":%d,\"ctx_budget_tokens\":%d,\"summarizing\":%s}",
                jesc(persona.active_char).c_str(),
                jesc(ac ? ac->prompt : "").c_str(),
                clist.c_str(), persona.history.size(), hlist.c_str(),
                PersonaManager::count_utf8_chars(persona.summary_memory), jesc(persona.summary_memory).c_str(),
                persona.summary_threshold, persona.ctx_budget_tokens,
                persona.summarizing.load() ? "true" : "false");
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/characters/select") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string cid = req.str("character");
            EnterCriticalSection(&lock);
            bool ok = persona.select_character(cid);
            LeaveCriticalSection(&lock);
            if (!ok) {
                send_resp(s, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"Character not found\"}}");
                return;
            }
            send_resp(s, 200, "OK", "application/json; charset=utf-8", strfmt("{\"active_character\":%s}", jesc(cid).c_str()));
            return;
        }
        if (method == "POST" && path == "/v1/characters/reload") {
            EnterCriticalSection(&lock);
            persona.reload_characters();
            std::string cid = persona.active_char;
            size_t cnt = persona.characters.size();
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8",
                      strfmt("{\"reloaded\":true,\"count\":%zu,\"active_character\":%s}", cnt, jesc(cid).c_str()));
            return;
        }
        if (method == "POST" && path == "/v1/characters/save") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string cid = req.str("character");
            std::string prompt_txt = req.str("prompt");
            bool bad = cid.empty() || cid.find("..") != std::string::npos ||
                       cid.find('/') != std::string::npos || cid.find('\\') != std::string::npos ||
                       cid.find(':') != std::string::npos;
            if (bad) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid character name\"}}");
                return;
            }
            EnterCriticalSection(&lock);
            std::string fpath = persona.chars_dir + "\\" + cid + ".md";
            bool ok = PersonaManager::write_text_file(fpath, prompt_txt);
            if (ok) {
                persona.reload_characters();
                persona.select_character(cid);
            }
            LeaveCriticalSection(&lock);
            if (!ok) {
                send_resp(s, 500, "Internal Server Error", "application/json", "{\"error\":{\"message\":\"Failed to write character file\"}}");
                return;
            }
            send_resp(s, 200, "OK", "application/json; charset=utf-8",
                      strfmt("{\"saved\":true,\"character\":%s}", jesc(cid).c_str()));
            return;
        }
        if (method == "POST" && path == "/v1/memory/save") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string sum = PersonaManager::trim_utf8_chars(req.str("summary"), (size_t)persona.max_summary_chars);
            EnterCriticalSection(&lock);
            if (persona.active_char.empty()) {
                LeaveCriticalSection(&lock);
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"No active character\"}}");
                return;
            }
            persona.summary_memory = sum;
            persona.save_summary();
            size_t chars = PersonaManager::count_utf8_chars(persona.summary_memory);
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8",
                      strfmt("{\"saved\":true,\"summary_chars\":%zu}", chars));
            return;
        }
        if (method == "POST" && path == "/v1/history/clear") {
            bool clear_sum = true;
            JVal req;
            if (!body.empty() && JParser(body.data(), body.size()).parse(req)) clear_sum = req.boolean("clear_summary", true);
            EnterCriticalSection(&lock);
            persona.clear_history(clear_sum);
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", "{\"cleared\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/memory/config") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            EnterCriticalSection(&lock);
            if (req.get("summary_threshold")) persona.summary_threshold = std::max(2, (int)req.num("summary_threshold", 20));
            if (req.get("keep_recent_turns")) persona.keep_recent_turns = std::max(0, (int)req.num("keep_recent_turns", 2));
            if (req.get("ctx_budget_tokens")) persona.ctx_budget_tokens = std::max(256, (int)req.num("ctx_budget_tokens", 1536));
            int st = persona.summary_threshold, kr = persona.keep_recent_turns, cb = persona.ctx_budget_tokens;
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8",
                      strfmt("{\"summary_threshold\":%d,\"keep_recent_turns\":%d,\"ctx_budget_tokens\":%d}", st, kr, cb));
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            EnterCriticalSection(&lock);
            auto list = scan_models_dir(models_dir);
            std::string json = "{\"object\":\"list\",\"data\":[";
            for (size_t i = 0; i < list.size(); i++) {
                if (i) json += ',';
                const auto& m = list[i];
                bool is_loaded = runner.loaded && loaded_id == m.id;
                json += strfmt(
                    "{\"id\":%s,\"object\":\"model\",\"owned_by\":\"llm-native\",\"filename\":%s,"
                    "\"size_bytes\":%llu,\"version\":%u,\"quant_type\":%u,\"dim\":%u,\"n_layers\":%u,"
                    "\"vocab_size\":%u,\"max_seq_len\":%u,\"loaded\":%s}",
                    jesc(m.id).c_str(), jesc(m.filename).c_str(),
                    (unsigned long long)m.size_bytes, m.hdr.version, m.hdr.quant_type,
                    m.hdr.dim, m.hdr.n_layers, m.hdr.vocab_size, m.hdr.max_seq_len,
                    is_loaded ? "true" : "false");
            }
            json += strfmt("],\"loaded_model\":%s,\"models_dir\":%s}",
                           runner.loaded ? jesc(loaded_id).c_str() : "null", jesc(models_dir).c_str());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/models/dir") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string dir = req.str("dir");
            DWORD attr = GetFileAttributesW(u2w(dir).c_str());
            if (dir.empty() || attr == INVALID_FILE_ATTRIBUTES || !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
                send_resp(s, 400, "Bad Request", "application/json; charset=utf-8",
                          strfmt("{\"error\":{\"message\":%s}}", jesc("Directory not found: " + dir).c_str()));
                return;
            }
            EnterCriticalSection(&lock);
            models_dir = dir;
            auto list = scan_models_dir(models_dir);
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8",
                      strfmt("{\"models_dir\":%s,\"models_count\":%zu}", jesc(dir).c_str(), list.size()));
            return;
        }
        if (method == "POST" && path == "/v1/ui/pick-path") {
            JVal req;
            std::string mode = "file", filter = "asmbin";
            if (!body.empty() && JParser(body.data(), body.size()).parse(req)) {
                mode = req.str("mode", "file");
                filter = req.str("filter", "asmbin");
            }
            std::string picked = pick_path_dialog(mode == "folder", filter);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", strfmt("{\"path\":%s}", jesc(picked).c_str()));
            return;
        }
        if (method == "POST" && path == "/v1/rag/add-file") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string fpath = req.str("path");
            std::string content = PersonaManager::read_text_file(fpath);
            if (content.empty()) {
                send_resp(s, 400, "Bad Request", "application/json; charset=utf-8",
                          strfmt("{\"error\":{\"message\":%s}}", jesc("Failed to read file: " + fpath).c_str()));
                return;
            }
            EnterCriticalSection(&lock);
            int added = rag.add_document(base_name(fpath), content);
            std::string json = strfmt("{\"added_chunks\":%d,\"docs\":%zu,\"chunks\":%zu}", added, rag.doc_count(), rag.chunk_count());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        if (method == "POST" && path == "/v1/model/unload") {
            EnterCriticalSection(&lock);
            runner.unload();
            loaded_id.clear();
            loaded_filename.clear();
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", "{\"unloaded\":true}");
            return;
        }
        if (method == "POST" && path == "/v1/model/load") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string mname = req.str("model");
            EnterCriticalSection(&lock);
            std::string err;
            bool reused = false;
            bool ok = ensure_loaded(mname, err, reused);
            std::string resp = ok
                ? strfmt("{\"loaded\":true,\"reused\":%s,\"model\":%s,\"filename\":%s,\"load_seconds\":%.3f,\"large_pages\":%s}",
                         reused ? "true" : "false", jesc(loaded_id).c_str(), jesc(loaded_filename).c_str(),
                         runner.file.load_seconds, runner.file.buf.large ? "true" : "false")
                : strfmt("{\"error\":{\"message\":%s}}", jesc(err).c_str());
            LeaveCriticalSection(&lock);
            send_resp(s, ok ? 200 : 400, ok ? "OK" : "Bad Request", "application/json; charset=utf-8", resp);
            return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            JVal req;
            if (!JParser(body.data(), body.size()).parse(req)) {
                send_resp(s, 400, "Bad Request", "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
                return;
            }
            std::string mname = req.str("model");
            float temp = (float)req.num("temperature", 0.0);
            int max_toks = (int)req.num("max_tokens", 256);
            bool use_rag = req.boolean("rag", false) || req.boolean("use_rag", false);
            bool use_web = req.boolean("web_search", false) || req.boolean("use_web", false);
            int rag_top_k = (int)req.num("rag_top_k", 3);
            bool use_memory = req.boolean("use_memory", true);
            const JVal* req_char = req.get("character");
            std::string prompt;
            const JVal* msgs = req.get("messages");
            if (msgs && msgs->t == JVal::ARR) {
                for (auto& m : msgs->a) {
                    if (m.str("role") == "user") prompt = m.str("content");
                }
            }
            if (prompt.empty()) prompt = req.str("prompt");

            EnterCriticalSection(&lock);
            std::string err;
            bool reused = false;
            if (!ensure_loaded(mname, err, reused)) {
                LeaveCriticalSection(&lock);
                send_resp(s, 400, "Bad Request", "application/json; charset=utf-8",
                          strfmt("{\"error\":{\"message\":%s}}", jesc(err).c_str()));
                return;
            }
            if (req_char && req_char->t == JVal::STR) {
                if (!persona.select_character(req_char->s)) {
                    LeaveCriticalSection(&lock);
                    send_resp(s, 404, "Not Found", "application/json; charset=utf-8",
                              strfmt("{\"error\":{\"message\":%s}}", jesc("Character not found: " + req_char->s).c_str()));
                    return;
                }
            }
            std::vector<RagHit> hits;
            bool web_hit = false;
            if (use_web) {
                auto wh = WebSearcher::search(prompt);
                if (!wh.empty()) web_hit = true;
                hits.insert(hits.end(), wh.begin(), wh.end());
            }
            if (use_rag && rag.chunk_count() > 0) {
                auto rh = rag.search(prompt, rag_top_k);
                hits.insert(hits.end(), rh.begin(), rh.end());
            }
            GenMetrics met;
            std::string reply;
            int b_used = 0, b_limit = 0, h_inc = 0, h_drop = 0;
            bool mem_active = use_memory && !persona.active_char.empty();
            if (mem_active) {
                auto ptoks = persona.build_prompt_tokens(runner.tok, prompt, hits, max_toks, b_used, b_limit, h_inc, h_drop);
                reply = runner.generate_tokens(pool, ptoks, max_toks, temp, met);
                persona.append_turn(prompt, reply);
                maybe_spawn_summarizer();
            } else {
                std::string final_prompt = RagIndex::build_augmented_prompt(prompt, hits);
                reply = runner.generate(pool, final_prompt, max_toks, temp, met);
                b_used = met.prompt_tokens;
                b_limit = (int)runner.file.hdr.max_seq_len;
            }
            std::string hits_json = "[";
            for (size_t i = 0; i < hits.size(); i++) {
                if (i) hits_json += ',';
                std::string prev = hits[i].text;
                size_t cap = std::min<size_t>(prev.size(), 120);
                prev = prev.substr(0, utf8_complete_prefix(prev.substr(0, cap)));
                hits_json += strfmt("{\"source\":%s,\"score\":%.3f,\"preview\":%s}",
                                    jesc(hits[i].source).c_str(), hits[i].score, jesc(prev).c_str());
            }
            hits_json += "]";
            std::string json = strfmt(
                "{\"id\":\"chatcmpl-native\",\"object\":\"chat.completion\",\"created\":%lld,"
                "\"model\":%s,\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":%s},\"finish_reason\":\"stop\"}],"
                "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                "\"asm_llm_meta\":{\"elapsed_ms\":%.2f,\"prefill_ms\":%.2f,\"decode_ms\":%.2f,"
                "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"threads\":%d,\"simd\":\"%s\","
                "\"character\":%s,\"budget_used\":%d,\"budget_limit\":%d,\"history_included\":%d,\"history_dropped\":%d,"
                "\"summary_chars\":%zu,\"summarizing\":%s,\"rag_used\":%s,\"web_used\":%s,\"rag_hits\":%s}}",
                (long long)time(nullptr), jesc(loaded_id).c_str(), jesc(reply).c_str(),
                met.prompt_tokens, met.gen_tokens, met.prompt_tokens + met.gen_tokens,
                met.total_ms, met.prefill_ms, met.decode_ms, met.prefill_tps(), met.decode_tps(),
                pool.size(), allow_avx512 ? "avx512" : "avx2",
                mem_active ? jesc(persona.active_char).c_str() : "null",
                b_used, b_limit, h_inc, h_drop,
                PersonaManager::count_utf8_chars(persona.summary_memory),
                persona.summarizing.load() ? "true" : "false",
                !hits.empty() ? "true" : "false", web_hit ? "true" : "false", hits_json.c_str());
            LeaveCriticalSection(&lock);
            send_resp(s, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }
        send_resp(s, 404, "Not Found", "application/json", "{\"error\":{\"message\":\"Not found\"}}");
    }
};
