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

// Whether to share the misses with the CPU at all, by the time that the tokens really take. The costs above do not know everything: a call of
// the CPU costs time in each layer even if it gets no expert, and an expert that it computes is not in the cache for the next tokens.
// Both ways take turns: with, without, then with again. After a change the tokens are slower for a while, these are not counted: the engine
// has a new graph, and without the CPU the cache gets other experts, which takes some hundred tokens. So the turn without the CPU is a long
// one, unless its start is far slower already.
class Chooser {
public:
    static constexpr int block   = 72;   // tokens of a turn
    static constexpr int skip    = 40;   // of these not counted
    static constexpr int longer  = 320;  // tokens that the turn without the CPU goes on
    static constexpr int counted = 96;   // the last ones of these count
    static constexpr int settle  = 64;   // tokens before the first trial
    static constexpr int lasting = 4096; // tokens until the next trial, a quarter of it after a close one

    // for the next graph
    bool split() const { return choice; }

    // at the start of the graph of one token. ns: the time now. used: whether this graph shares the misses
    // ready: the costs are known. Before that the misses are shared, so that they can be measured
    void token(double ns, bool used, bool ready) {
        const double t = ns - last;
        if (last > 0 && turn >= 0) {
            // not the time between two requests, nor a stall
            const bool pause = t > 1e9 || (typical > 0 && t > 4*typical);
            if (used_last == way(turn) && !pause) {
                typical = typical > 0 ? 0.9*typical + 0.1*t : t;
                if (++pos > (turn == 2 ? longer - counted : skip)) {
                    sum[used_last] += t;
                    n[used_last]++;
                }
                // no need to go on if the first tokens without the CPU are far slower
                const bool clear = turn == 1 && n[0] >= 8 && sum[0]*n[1] > 1.5*sum[1]*n[0];
                if (pos == (turn == 2 ? longer : block) || clear) {
                    end_turn();
                }
            }
        } else if (last > 0 && ready && --rest <= 0) {
            turn    = 0;
            // the misses are shared already, unless the last trial was against it
            pos     = choice ? skip : 0;
            typical = 0;
            choice  = true;
            sum[0]  = sum[1] = 0;
            n[0]    = n[1]   = 0;
        }
        last      = ns;
        used_last = used;
    }

    // something else is computed: the time until the next token is not that of a token
    void pause() { last = 0; }

    int    n_trials() const         { return trials; }
    double token_ns(bool s) const   { return mean[s]; } // in the last trial

private:
    static bool way(int turn) { return turn == 0 || turn == 3; }

    void end_turn() {
        pos = 0;
        turn++;
        if (turn == 2 || turn == 4) {
            const double with    = sum[1]/n[1];
            const double without = sum[0]/n[0];
            const double ratio   = with/without;
            if (turn == 4 || ratio > 1.0 || ratio < 0.75) {
                // about the same speed: without, the cache may still get better
                choice  = ratio < 0.95;
                mean[0] = without;
                mean[1] = with;
                rest    = ratio > 0.9 && ratio < 1.1 ? lasting/4 : lasting;
                turn    = -1;
                trials++;
                return;
            }
        }
        if (turn == 2) { // what the cache had at first does not count
            sum[0] = 0;
            n[0]   = 0;
        }
        choice = way(turn);
    }

    bool   choice    = true;
    bool   used_last = true;
    int    turn      = -1; // -1: no trial
    int    pos       = 0;
    int    rest      = settle;
    int    trials    = 0;
    double last      = 0;
    double typical   = 0;
    double sum[2]    = {};
    double mean[2]   = {};
    int    n[2]      = {};
};

} // namespace jukebox
