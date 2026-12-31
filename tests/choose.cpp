// the choice between both ways by the time of the tokens
#include "jukebox/costs.h"
#include <cmath>
#include <cstdio>
#include <random>

static int bad = 0;

struct Result {
    double with;   // share of the tokens that the CPU helped with
    double loss;   // time over that of the better way all along
    bool   split;
    int    trials;
};

// The cache takes 100 tokens to adapt to the way without the CPU, until then these tokens are up to 30% slower.
// slow: how much slower the tokens are right after a change, it fades within `fade` tokens. cold: the same at the start, for both ways
static Result run(double with, double without, double noise, int n_tokens, int ready_at, double slow, double fade, double cold, int seed, jukebox::Chooser & c) {
    std::mt19937 g(seed);
    std::normal_distribution<double> d(1.0, noise);
    double now = 1e9, spent = 0, best = 0;
    int    n = 0, since = 1000;
    bool   before = true;
    for (int i = 0; i < n_tokens; ++i) {
        const bool split = c.split();
        since  = split != before ? 0 : since + 1;
        before = split;
        c.token(now, split, i >= ready_at);
        const double f = std::max(0.3, d(g))*(1 + cold*std::exp(-i/100.0));
        const double t = (split ? with : without)*f*(1 + slow*std::exp(-since/fade))*(split ? 1.0 : 1 + 0.3*std::exp(-since/100.0));
        spent += t;
        best  += std::min(with, without)*f;
        now   += t + (i%97 == 0 ? 5e9 : 0) + (i%50 == 0 ? 8*with : 0); // the user thinks, a stall
        if (i%211 == 0) {
            c.pause();
        }
        n += split;
    }
    return { (double) n/n_tokens, spent/best - 1, c.split(), c.n_trials() };
}

static void ck(bool ok, const char * what, double x) {
    printf("%s %s: %.3f\n", ok ? "ok  " : "BAD ", what, x);
    bad += !ok;
}

int main() {
    // ms per token with and without the CPU, measured
    const struct { double with, without; const char * what; } cases[] = {
        { 7.71, 14.02, "x16  900" }, { 4.67, 5.88, "x16 1800" }, { 2.66, 2.39, "x16 3000" },
        { 8.88, 14.55, "x4   900" }, { 4.56, 6.05, "x4  1800" }, { 2.72, 2.38, "x4  3000" }, { 13.2, 12.3, "small experts" } };
    for (const auto & x : cases) {
        int    wrong = 0;
        double loss  = 0;
        for (int s = 0; s < 1000; ++s) {
            jukebox::Chooser c;
            const Result r = run(x.with*1e6, x.without*1e6, 0.2, 1600, 40, 0.8, 12, 0.5, s, c);
            wrong += r.split != (x.with < x.without);
            loss  += r.loss/1000;
        }
        ck(wrong < 50 && loss < 0.08, x.what, loss); // one trial costs the time of up to 80 tokens
        printf("     wrong in %d of 1000\n", wrong);
    }
    { jukebox::Chooser c; const Result r = run(10e6, 11e6, 0.15, 6000, 1 << 30, 0, 1, 0, 1, c); ck(r.split && r.trials == 0 && r.with == 1.0, "nothing measured", r.with); }
    { jukebox::Chooser c; run(13e6, 12e6, 0.1, 3000, 0, 0.8, 12, 0, 1, c); const bool a = c.split(); run(8e6, 12e6, 0.1, 5000, 0, 0.8, 12, 0, 2, c); ck(!a && c.split(), "the machine changes", c.n_trials()); }
    printf(bad ? "%d FAILED\n" : "choose: all passed\n", bad);
    return bad != 0;
}
