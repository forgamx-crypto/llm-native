// threadpool.h - persistent pinned worker pool with spin-then-sleep dispatch
#pragma once
#include "cpu.h"

class ThreadPool {
public:
    typedef void (*JobFn)(void* ctx, int tid, int nth);

    ~ThreadPool() { stop(); }

    void start(int nthreads, const CpuInfo& ci, bool pin) {
        stop();
        n_ = std::max(1, nthreads);
        ci_ = ci;
        pin_ = pin;
        quit_.store(false);
        gen_.store(0);
        if (pin_) pin_current_thread(ci_, 0);
        for (int i = 1; i < n_; i++) {
            auto* arg = new std::pair<ThreadPool*, int>(this, i);
            HANDLE h = CreateThread(nullptr, 0, &ThreadPool::entry, arg, 0, nullptr);
            threads_.push_back(h);
        }
    }

    void stop() {
        if (threads_.empty()) return;
        quit_.store(true);
        gen_.fetch_add(1);
        WakeByAddressAll((void*)&gen_);
        WaitForMultipleObjects((DWORD)threads_.size(), threads_.data(), TRUE, 5000);
        for (HANDLE h : threads_) CloseHandle(h);
        threads_.clear();
    }

    int size() const { return n_; }

    // Runs fn(ctx, tid, n) on all threads (tid 0 = caller) and waits for completion.
    void run(JobFn fn, void* ctx) {
        if (n_ == 1) { fn(ctx, 0, 1); return; }
        fn_ = fn;
        ctx_ = ctx;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1);  // seq_cst publish
        if (sleepers_.load() > 0) WakeByAddressAll((void*)&gen_);
        fn(ctx, 0, n_);
        while (done_.load(std::memory_order_acquire) < n_ - 1) _mm_pause();
    }

    double spin_seconds = 0.003;  // busy-wait window before a worker sleeps

private:
    int n_ = 1;
    CpuInfo ci_;
    bool pin_ = true;
    std::vector<HANDLE> threads_;
    JobFn fn_ = nullptr;
    void* ctx_ = nullptr;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    alignas(64) std::atomic<bool> quit_{false};

    static DWORD WINAPI entry(LPVOID p) {
        auto* a = (std::pair<ThreadPool*, int>*)p;
        ThreadPool* self = a->first;
        int tid = a->second;
        delete a;
        self->worker(tid);
        return 0;
    }

    void worker(int tid) {
        if (pin_) pin_current_thread(ci_, tid);
        uint32_t seen = gen_.load();
        for (;;) {
            uint32_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                double t0 = now_sec();
                int spins = 0;
                while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                    _mm_pause();
                    if (++spins >= 256) {
                        spins = 0;
                        if (now_sec() - t0 > spin_seconds) {
                            sleepers_.fetch_add(1);
                            while ((g = gen_.load()) == seen) WaitOnAddress((volatile void*)&gen_, &seen, sizeof(seen), INFINITE);
                            sleepers_.fetch_sub(1);
                            break;
                        }
                    }
                }
            }
            seen = g;
            if (quit_.load()) return;
            fn_(ctx_, tid, n_);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
};
