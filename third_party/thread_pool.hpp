#pragma once

#include <vector>
#include <thread>
#include <mutex>
#include <functional>
#include <atomic>
#include <chrono>
#include <cstdint>

// Spinning fork-join pool. parallel_for publishes a job in one atomic word (generation, chunk
// count, next chunk); the caller and size() - 1 workers claim chunks from it. Idle workers spin
// for a while (decode issues hundreds of short parallel_fors per token) and then sleep on the
// word. Calls from inside a pool task run inline.
class ThreadPool {
    std::vector<std::thread> workers;
    std::mutex call_mutex;
    // [63:32] generation, [31:16] chunk count, [15:0] next chunk to claim.
    std::atomic<uint64_t> work{0};
    std::atomic<int> done{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    const std::function<void(int, int)>* job = nullptr;
    int job_start = 0, job_end = 0, job_chunk = 1;
    int num_threads = 1;
    static inline thread_local bool in_pool = false;

    static void cpu_relax() {
#if defined(__aarch64__) || defined(_M_ARM64)
        __builtin_arm_yield();
#elif defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }

    // Claims and runs chunks of the job published as generation `gen`.
    void run_chunks(uint64_t gen) {
        uint64_t w = work.load(std::memory_order_acquire);
        while (true) {
            if ((w >> 32) != gen) return;
            uint32_t chunks = (w >> 16) & 0xffff, next = w & 0xffff;
            if (next >= chunks) return;
            if (!work.compare_exchange_weak(w, w + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            int s = job_start + static_cast<int>(next) * job_chunk;
            int e = std::min(job_end, s + job_chunk);
            if (s < e) (*job)(s, e);
            done.fetch_add(1, std::memory_order_release);
            w = work.load(std::memory_order_acquire);
        }
    }

    void worker_loop() {
        in_pool = true;
        uint64_t seen_gen = 0;
        while (true) {
            uint64_t w = work.load(std::memory_order_acquire);
            auto t0 = std::chrono::steady_clock::now();
            int spins = 0;
            while ((w >> 32) == seen_gen) {
                if (stop.load(std::memory_order_relaxed)) return;
                cpu_relax();
                if ((++spins & 1023) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(5)) {
                    sleepers.fetch_add(1);
                    w = work.load();
                    if ((w >> 32) == seen_gen && !stop.load()) work.wait(w);
                    sleepers.fetch_sub(1);
                    t0 = std::chrono::steady_clock::now();
                }
                w = work.load(std::memory_order_acquire);
            }
            seen_gen = w >> 32;
            run_chunks(seen_gen);
        }
    }

public:
    ThreadPool(int threads = 0) {
        if (threads <= 0) {
            threads = std::thread::hardware_concurrency();
            if (threads <= 0) threads = 4;
        }
        num_threads = threads;
        for (int i = 0; i < num_threads - 1; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    int size() const { return num_threads; }

    void parallel_for(int start, int end, const std::function<void(int, int)>& fn) {
        int total = end - start;
        if (total <= 0) return;
        int n_chunks = std::min(num_threads, total);
        int chunk_size = (total + n_chunks - 1) / n_chunks;
        if (in_pool || n_chunks == 1) {
            for (int s = start; s < end; s += chunk_size) fn(s, std::min(end, s + chunk_size));
            return;
        }

        std::unique_lock<std::mutex> lock(call_mutex);
        job = &fn;
        job_start = start;
        job_end = end;
        job_chunk = chunk_size;
        done.store(0, std::memory_order_relaxed);
        uint64_t gen = (work.load(std::memory_order_relaxed) >> 32) + 1;
        work.store((gen << 32) | (static_cast<uint64_t>(n_chunks) << 16));
        if (sleepers.load() > 0) work.notify_all();

        in_pool = true;
        run_chunks(gen);
        in_pool = false;
        while (done.load(std::memory_order_acquire) < n_chunks) cpu_relax();
    }

    ~ThreadPool() {
        stop.store(true);
        work.fetch_add(uint64_t(1) << 32);
        work.notify_all();
        for (std::thread& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }
};
