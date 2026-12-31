// What copies and the CPU cost, learned while running. Host code, no CUDA.
#pragma once
#include "policy.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace jukebox {

// time = a + b*n, a >= 0. Old measurements fade
struct LineFit {
    double  w = 0, x = 0, y = 0, xx = 0, xy = 0;
    double  a = 0, b = 0;
    int64_t n = 0;

    void add(double xi, double yi) {
        // a rare stall must not change the split
        if (n >= 16) {
            yi = std::min(yi, 3.0*(a + b*xi));
        }
        const double keep = n < 16 ? 1.0 : 0.99;
        w  = keep*w  + 1.0;
        x  = keep*x  + xi;
        y  = keep*y  + yi;
        xx = keep*xx + xi*xi;
        xy = keep*xy + xi*yi;
        n++;
        const double var = w*xx - x*x;
        b = var > 0.05*w*w ? (w*xy - x*y)/var : 0.0;
        a = (y - b*x)/w;
        if (b <= 0.0 || a < 0.0) {
            a = 0.0;
            b = xy/xx;
        }
    }
};

struct CostOptions {
    double host_extra_ns = 20000.0; // of the CPU part, not seen by its timer: the arguments and the result pass the bus, the threads start
    double copy_extra_ns = 0.0;     // of the copies, not seen by the timer of the GPU: e.g. streams of two GPUs that wait for each other
    float  gain          = 0.0f;    // see Costs
    int    n_min         = 8;       // measurements before the costs are used
};

// Learns the costs and writes them to `costs`, one for each number of tokens 1..max_tokens, in pinned host memory that the kernels read.
class CostModel {
public:
    CostModel() = default;
    CostModel(Costs * costs, int max_tokens, const CostOptions & opt) : costs(costs), opt(opt), host(max_tokens) {
        std::fill(costs, costs + max_tokens, Costs{});
    }

    explicit operator bool() const { return costs != nullptr; }

    void add_copy(int n_experts, double ns, int n_tokens)       { copy.add(n_experts, ns); update(n_tokens); }
    void add_background(int n_experts, double ns)               { background.add(n_experts, ns); }
    void add_host(int n_experts, double ns, int n_tokens)       { host[n_tokens - 1].add(n_experts, ns); update(n_tokens); }

    const LineFit & copies() const                { return copy.n > 0 ? copy : background; } // until there is a normal copy
    const LineFit & background_copies() const     { return background; }
    const LineFit & on_host(int n_tokens) const   { return host[n_tokens - 1]; }

private:
    void update(int n_tokens) {
        const LineFit & c = copies();
        const LineFit & h = host[n_tokens - 1];
        volatile Costs & o = costs[n_tokens - 1];
        o.copy_a = (float) (c.a + opt.copy_extra_ns);
        o.copy_b = (float) c.b;
        o.host_a = (float) (h.a + opt.host_extra_ns);
        o.host_b = (float) h.b;
        o.gain   = opt.gain;
        o.back   = background.n >= opt.n_min ? (float) (background.a + background.b) : 0.0f;
        std::atomic_thread_fence(std::memory_order_release);
        o.valid  = c.n >= opt.n_min && h.n >= opt.n_min;
    }

    Costs *              costs = nullptr;
    CostOptions          opt;
    LineFit              copy;
    LineFit              background;
    std::vector<LineFit> host;
};

} // namespace jukebox
