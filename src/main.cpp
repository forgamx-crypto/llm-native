// main.cpp - Windows native CPU-fastest LLM runner (CLI bench + 127.0.0.1:8911 OpenAI API)
#include "http_server.h"

static void print_usage() {
    printf(
        "llm-native v" LLMN_VERSION " (Windows x86-64 CPU native runner)\n"
        "Usage:\n"
        "  llm-native.exe [options]\n\n"
        "Options:\n"
        "  --bench                 Run single-prompt benchmark and exit\n"
        "  --model <path|id>       Model path or ID (in models-dir)\n"
        "  --models-dir <dir>      Directory of *.v4.asmbin (default: ./models or <exe>/models)\n"
        "  --prompt <text>         Prompt text for --bench\n"
        "  --temp <float>          Sampling temperature (default: 0.0)\n"
        "  --max-tokens <int>      Max generated tokens (default: 256)\n"
        "  --threads <int>         Worker threads (default: physical core count)\n"
        "  --host <ip>             HTTP bind host (default: 127.0.0.1)\n"
        "  --port <int>            HTTP bind port (default: 8911)\n"
        "  --no-large-pages        Disable VirtualAlloc MEM_LARGE_PAGES attempt\n"
        "  --no-pin                Disable thread pinning to physical cores\n"
        "  --force-avx2            Force AVX2 path even if AVX-512 is detected\n"
        "  --raw                   Bypass CHATH_V4 chat template\n"
        "  --idle-check <sec>      After --bench, sleep N sec and measure idle CPU%%\n"
        "  -h, --help              Show this help\n");
}

static std::string default_models_dir() {
    if (GetFileAttributesW(L"models") != INVALID_FILE_ATTRIBUTES) return "models";
    std::string d = exe_dir() + "\\models";
    if (GetFileAttributesW(u2w(d).c_str()) != INVALID_FILE_ATTRIBUTES) return d;
    return "models";
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    // Re-read Windows argv as UTF-8
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    std::vector<std::string> args;
    if (wargv) {
        for (int i = 0; i < wargc; i++) args.push_back(w2u(wargv[i]));
        LocalFree(wargv);
    } else {
        for (int i = 0; i < argc; i++) args.emplace_back(argv[i]);
    }

    CpuInfo ci = detect_cpu();
    bool bench = false;
    bool raw_mode = false;
    bool try_lp = true;
    bool pin = true;
    bool force_avx2 = false;
    int threads = ci.physical;
    int max_tokens = 256;
    float temp = 0.0f;
    std::string host = "127.0.0.1";
    int port = 8911;
    std::string model_arg;
    std::string models_dir = default_models_dir();
    std::string base_dir = (GetFileAttributesW(L"characters") != INVALID_FILE_ATTRIBUTES) ? "." : exe_dir();
    std::string rag_dir = (GetFileAttributesW(L"rag-docs") != INVALID_FILE_ATTRIBUTES) ? "rag-docs" : (exe_dir() + "\\rag-docs");
    int summary_turns = 20;
    int ctx_budget = 1536;
    bool use_rag_bench = false;
    std::string prompt = "日本の首都はどこですか？";
    int idle_check = 0;

    for (size_t i = 1; i < args.size(); i++) {
        const std::string& a = args[i];
        auto next = [&](std::string& out) -> bool {
            if (i + 1 >= args.size()) return false;
            out = args[++i];
            return true;
        };
        std::string v;
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--bench") bench = true;
        else if (a == "--raw") raw_mode = true;
        else if (a == "--no-large-pages") try_lp = false;
        else if (a == "--no-pin") pin = false;
        else if (a == "--force-avx2") force_avx2 = true;
        else if (a == "--model" && next(v)) model_arg = v;
        else if (a == "--models-dir" && next(v)) models_dir = v;
        else if (a == "--base-dir" && next(v)) base_dir = v;
        else if (a == "--summary-turns" && next(v)) summary_turns = atoi(v.c_str());
        else if (a == "--ctx-budget" && next(v)) ctx_budget = atoi(v.c_str());
        else if (a == "--rag-dir" && next(v)) rag_dir = v;
        else if (a == "--rag") use_rag_bench = true;
        else if (a == "--prompt" && next(v)) prompt = v;
        else if (a == "--temp" && next(v)) temp = strtof(v.c_str(), nullptr);
        else if (a == "--max-tokens" && next(v)) max_tokens = atoi(v.c_str());
        else if (a == "--threads" && next(v)) threads = atoi(v.c_str());
        else if (a == "--host" && next(v)) host = v;
        else if (a == "--port" && next(v)) port = atoi(v.c_str());
        else if (a == "--idle-check" && next(v)) idle_check = atoi(v.c_str());
        else { fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!ci.avx2 || !ci.fma || !ci.f16c) {
        fprintf(stderr, "[FATAL] CPU lacks AVX2+FMA+F16C required by llm-native.\n");
        return 1;
    }
    if (threads < 1) threads = 1;
    if (threads > ci.physical) {
        logf("[WARN] --threads %d exceeds physical core count (%d); SMT siblings often reduce matmul bandwidth! Disabling 1:1 physical core pinning.",
             threads, ci.physical);
        pin = false;
    }

    bool use_avx512 = !force_avx2 && ci.avx512f && ci.avx512bw && ci.avx512vl;
    logf("[cpu] %s | physical=%d logical=%d | simd=%s (avx512=%s) | threads=%d (pin=%s)",
         ci.brand.c_str(), ci.physical, ci.logical,
         use_avx512 ? "avx512" : "avx2+fma+f16c",
         (ci.avx512f && ci.avx512bw && ci.avx512vl) ? "detected" : "none",
         threads, pin ? "on" : "off");

    ThreadPool pool;
    pool.start(threads, ci, pin);
    ModelRunner runner;
    RagIndex rag;
    int rag_files = rag.load_directory(rag_dir);
    if (rag_files > 0) {
        logf("[rag] Loaded %d files (%zu chunks) from %s", rag_files, rag.chunk_count(), rag_dir.c_str());
    }
    PersonaManager persona;
    persona.summary_threshold = std::max(2, summary_turns);
    persona.ctx_budget_tokens = std::max(256, ctx_budget);
    persona.init_dirs(base_dir);
    logf("[persona] characters=%zu (active=%s) | summary_threshold=%d | ctx_budget=%d",
         persona.characters.size(), persona.active_char.empty() ? "none" : persona.active_char.c_str(),
         persona.summary_threshold, persona.ctx_budget_tokens);

    if (bench) {
        std::string mpath = model_arg;
        if (mpath.empty()) {
            auto list = scan_models_dir(models_dir);
            if (list.empty()) { fprintf(stderr, "[ERROR] No .v4.asmbin found in %s\n", models_dir.c_str()); return 1; }
            mpath = list[0].path;
        } else if (GetFileAttributesW(u2w(mpath).c_str()) == INVALID_FILE_ATTRIBUTES) {
            auto list = scan_models_dir(models_dir);
            for (auto& m : list) if (m.id == model_arg || m.filename == model_arg) { mpath = m.path; break; }
        }
        std::string err;
        if (!runner.init_model(mpath, try_lp, use_avx512, err)) {
            fprintf(stderr, "[ERROR] Model load failed: %s\n", err.c_str());
            return 1;
        }
        logf("[load] %s | quant=%u | size=%llu B | load=%.3fs | large_pages=%s",
             runner.file.name.c_str(), runner.file.hdr.quant_type,
             (unsigned long long)runner.file.hdr.file_size,
             runner.file.load_seconds, runner.file.buf.large ? "true" : "false");

        GenMetrics met;
        std::string final_prompt = prompt;
        if (use_rag_bench && rag.chunk_count() > 0) {
            auto hits = rag.search(prompt, 3);
            final_prompt = RagIndex::build_augmented_prompt(prompt, hits);
        }
        std::string reply = runner.generate(pool, final_prompt, max_tokens, temp, met, raw_mode);
        if (idle_check == -1) {
            reply = runner.generate(pool, final_prompt, max_tokens, temp, met, raw_mode);
        }
        printf("=== BENCH RESULT ===\n");
        printf("Model      : %s (quant=%u)\n", runner.file.name.c_str(), runner.file.hdr.quant_type);
        printf("Threads    : %d (physical=%d)\n", threads, ci.physical);
        printf("SIMD       : %s\n", use_avx512 ? "AVX-512" : "AVX2+FMA+F16C");
        printf("LargePages : %s\n", runner.file.buf.large ? "yes" : "no (normal pages)");
        printf("LoadTime   : %.3f s\n", runner.file.load_seconds);
        printf("PromptTok  : %d\n", met.prompt_tokens);
        printf("GenTok     : %d\n", met.gen_tokens);
        printf("Prefill    : %.2f ms (%.2f tok/s)\n", met.prefill_ms, met.prefill_tps());
        printf("Decode     : %.2f ms (%.2f tok/s)\n", met.decode_ms, met.decode_tps());
        printf("Total      : %.2f ms (%.3f s)\n", met.total_ms, met.total_ms * 1e-3);
        printf("Reply      : %s\n", reply.c_str());
        fflush(stdout);

        if (idle_check > 0) {
            Sleep(1000);
            double c0 = process_cpu_seconds();
            double w0 = now_sec();
            Sleep((DWORD)idle_check * 1000);
            double dc = process_cpu_seconds() - c0;
            double dw = now_sec() - w0;
            double sys_pct = (dc / (dw * ci.logical)) * 100.0;
            printf("IdleCPU    : %.2f%% of system (%d logical, %.3fs over %.2fs)\n", sys_pct, ci.logical, dc, dw);
        }
        return 0;
    }

    HttpServer srv(ci, pool, runner, rag, persona, models_dir, try_lp, use_avx512);
    if (!model_arg.empty()) {
        auto list = scan_models_dir(models_dir);
        std::string mpath = model_arg;
        for (auto& m : list) if (m.id == model_arg || m.filename == model_arg) { mpath = m.path; break; }
        std::string err;
        if (runner.init_model(mpath, try_lp, use_avx512, err)) {
            srv.loaded_id = base_name(mpath);
            const std::string suf = ".v4.asmbin";
            if (ends_with(srv.loaded_id, suf)) srv.loaded_id.resize(srv.loaded_id.size() - suf.size());
            srv.loaded_filename = base_name(mpath);
            logf("[load] Preloaded %s in %.3fs", srv.loaded_filename.c_str(), runner.file.load_seconds);
        } else {
            logf("[WARN] Preload failed: %s", err.c_str());
        }
    }
    if (!srv.serve(host, port)) {
        fprintf(stderr, "[FATAL] Failed to bind http://%s:%d/\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
