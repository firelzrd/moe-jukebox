// the protocol of shared copies with threads in place of GPUs: late, slow, absent and leaving helpers
#include "jukebox/share.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
using namespace jukebox;
static void nap(int ns) { const auto t = std::chrono::steady_clock::now(); while (std::chrono::steady_clock::now() - t < std::chrono::nanoseconds(ns)) { std::this_thread::yield(); } }
int main() {
    constexpr int n_jobs = 2, n_rows = 6; constexpr int64_t stride = 640, chunk = 64;
    long wrong = 0, by_helper = 0;
    for (int mode = 0; mode < 5; ++mode) { // 0 no helper, 1 helpers, 2 slow helpers that leave chunks, 3 fast helpers, the owner leaves chunks, 4 helpers come and go
        std::vector<Job> jobs(n_jobs, Job{});
        std::atomic<bool> stop{false}; std::atomic<long> helped{0}, bad{0};
        std::vector<std::thread> th;
        const auto helper = [&](int seed) {
            std::mt19937 g(seed); int idle = 0;
            while (!stop) {
                bool open = false;
                for (Job & j : jobs) {
                    const uint64_t s = load(&j.state); const uint32_t sh = load(&j.shared);
                    if (g()%8 == 0) { nap(2000); } // looks at an old state
                    if (!claimable(s, sh, mode == 2 ? 3 : 0)) { continue; }
                    open = true;
                    if (!claim_help(&j, s)) { continue; }
                    const int64_t c = (uint32_t) s; const int64_t offs = c%j.per_row*j.chunk; const int32_t * r = j.rows + 2*(c/j.per_row);
                    if (mode == 2) { nap(3000); }
                    memcpy(j.dst + r[1]*j.stride + offs, j.src + r[0]*j.stride + offs, std::min(j.chunk, j.size - offs));
                    finish(&j); helped++;
                    break;
                }
                // leaves only when nothing is open, as the kernel does
                if (mode == 4 && !open && ++idle > 50) { idle = 0; nap(20000); }
                std::this_thread::yield();
            }
        };
        for (int i = 0; mode > 0 && i < 3; ++i) { th.emplace_back(helper, i); }
        std::vector<std::thread> own;
        for (int o = 0; o < n_jobs; ++o) {
            own.emplace_back([&, o] {
                std::mt19937 g(100 + o); Job & j = jobs[o];
                std::vector<char> src(16*stride), dst(16*stride);
                for (int it = 0; it < 8000; ++it) {
                    for (char & c : src) { c = (char) g(); }
                    std::fill(dst.begin(), dst.end(), 0);
                    const uint32_t id = begin(&j);
                    const int n = 1 + g()%n_rows; const int64_t size = 1 + g()%stride;
                    j.per_row = (uint32_t) ((size + chunk - 1)/chunk); j.src = src.data(); j.dst = dst.data(); j.stride = stride; j.size = size; j.chunk = chunk;
                    for (int k = 0; k < n; ++k) { j.rows[2*k] = g()%16; j.rows[2*k + 1] = k; }
                    post(&j, id, n*j.per_row, true);
                    const auto work = [&] {
                        for (int64_t c; (c = claim_own(&j, mode == 3 ? 4 : 0)) >= 0; finish(&j)) {
                            const int64_t offs = c%j.per_row*chunk; const int32_t * r = j.rows + 2*(c/j.per_row);
                            if (mode == 3) { nap(1000); }
                            memcpy(dst.data() + r[1]*stride + offs, src.data() + r[0]*stride + offs, std::min(chunk, size - offs));
                        }
                    };
                    work();
                    while (!finished(&j)) { std::this_thread::yield(); }
                    for (int k = 0; k < n; ++k) { bad += memcmp(dst.data() + k*stride, src.data() + j.rows[2*k]*stride, size) != 0; }
                    for (size_t b = n*stride; b < dst.size(); ++b) { if (dst[b] != 0) { bad++; break; } }
                }
            });
        }
        for (auto & t : own) { t.join(); }
        stop = true;
        for (auto & t : th) { t.join(); }
        printf("mode %d: %ld wrong, %ld chunks by helpers\n", mode, bad.load(), helped.load());
        wrong += bad; by_helper += helped;
    }
    printf(wrong == 0 && by_helper > 0 ? "share: all passed\n" : "share: FAILED\n");
    return wrong != 0;
}
