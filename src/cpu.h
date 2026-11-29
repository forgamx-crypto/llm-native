// cpu.h - CPUID feature detection, physical core topology, large pages
#pragma once
#include "util.h"

struct CpuInfo {
    std::string brand;
    bool avx2 = false, fma = false, f16c = false;
    bool avx512f = false, avx512bw = false, avx512vl = false;
    int logical = 0;
    int physical = 0;
    std::vector<GROUP_AFFINITY> core_first_lp;  // one entry per physical core (first SMT sibling)
};

static inline void cpuidex(int out[4], int leaf, int sub) { __cpuidex(out, leaf, sub); }

static CpuInfo detect_cpu() {
    CpuInfo ci;
    int r[4];
    cpuidex(r, 0x80000000, 0);
    unsigned maxext = (unsigned)r[0];
    if (maxext >= 0x80000004) {
        char b[49] = {0};
        for (int i = 0; i < 3; i++) {
            cpuidex(r, 0x80000002 + i, 0);
            memcpy(b + 16 * i, r, 16);
        }
        ci.brand = b;
        while (!ci.brand.empty() && ci.brand.back() == ' ') ci.brand.pop_back();
        size_t k = ci.brand.find_first_not_of(' ');
        if (k != std::string::npos) ci.brand = ci.brand.substr(k);
    }
    cpuidex(r, 0, 0);
    int maxleaf = r[0];
    bool osxsave = false, avx = false;
    if (maxleaf >= 1) {
        cpuidex(r, 1, 0);
        ci.fma = (r[2] >> 12) & 1;
        osxsave = (r[2] >> 27) & 1;
        avx = (r[2] >> 28) & 1;
        ci.f16c = (r[2] >> 29) & 1;
    }
    uint64_t xcr0 = osxsave ? _xgetbv(0) : 0;
    bool os_avx = (xcr0 & 0x6) == 0x6;
    bool os_avx512 = (xcr0 & 0xE6) == 0xE6;
    if (maxleaf >= 7) {
        cpuidex(r, 7, 0);
        ci.avx2 = avx && os_avx && ((r[1] >> 5) & 1);
        ci.avx512f = os_avx512 && ((r[1] >> 16) & 1);
        bool dq = os_avx512 && ((r[1] >> 17) & 1);
        ci.avx512bw = dq && ((r[1] >> 30) & 1);
        ci.avx512vl = dq && ((r[1] >> 31) & 1);
    }
    if (!os_avx) ci.fma = ci.f16c = false;

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<uint8_t> buf(len);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        DWORD off = 0;
        while (off < len) {
            auto* info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (info->Relationship == RelationProcessorCore) {
                GROUP_AFFINITY ga = info->Processor.GroupMask[0];
                KAFFINITY m = ga.Mask;
                int lps = 0;
                for (KAFFINITY t = m; t; t &= t - 1) lps++;
                ci.logical += lps;
                GROUP_AFFINITY first = {};
                first.Group = ga.Group;
                first.Mask = m & (~m + 1);  // lowest set bit
                ci.core_first_lp.push_back(first);
            }
            off += info->Size;
        }
    }
    ci.physical = (int)ci.core_first_lp.size();
    if (ci.physical == 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        ci.logical = (int)si.dwNumberOfProcessors;
        ci.physical = ci.logical;
    }
    return ci;
}

static inline void pin_current_thread(const CpuInfo& ci, int core) {
    if (ci.core_first_lp.empty()) return;
    GROUP_AFFINITY ga = ci.core_first_lp[(size_t)core % ci.core_first_lp.size()];
    SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
}

// ---------------- large-page aware allocation ----------------
static bool g_lock_priv_tried = false;
static bool g_lock_priv_ok = false;

static bool enable_lock_memory_privilege() {
    if (g_lock_priv_tried) return g_lock_priv_ok;
    g_lock_priv_tried = true;
    HANDLE tok;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
    TOKEN_PRIVILEGES tp = {};
    if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
        g_lock_priv_ok = (GetLastError() == ERROR_SUCCESS);
    }
    CloseHandle(tok);
    return g_lock_priv_ok;
}

struct BigBuf {
    uint8_t* p = nullptr;
    size_t size = 0;
    bool large = false;
    void release() {
        if (p) VirtualFree(p, 0, MEM_RELEASE);
        p = nullptr;
        size = 0;
        large = false;
    }
};

// Allocates zero-initialised, page-aligned memory. Tries large pages first when
// requested; silently falls back to normal pages if the privilege is missing.
static BigBuf big_alloc(size_t n, bool try_large) {
    BigBuf b;
    if (n == 0) n = 1;
    if (try_large && enable_lock_memory_privilege()) {
        size_t lp = GetLargePageMinimum();
        if (lp) {
            size_t m = (n + lp - 1) / lp * lp;
            void* p = VirtualAlloc(nullptr, m, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p) {
                b.p = (uint8_t*)p;
                b.size = m;
                b.large = true;
                return b;
            }
        }
    }
    void* p = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (p) {
        b.p = (uint8_t*)p;
        b.size = n;
    }
    return b;
}
