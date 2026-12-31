// the decisions and the learned costs, without a GPU
#include "jukebox/costs.h"
#include <cmath>
#include <cstdio>
#include <random>
using namespace jukebox;
static int bad = 0;
static void ck(bool ok, const char * s) { printf("%s %s\n", ok ? "ok  " : "FAIL", s); bad += !ok; }
int main() {
    std::mt19937 g(3);
    const auto u = [&](double a, double b) { return a + (b - a)*(g()/4294967296.0); };
    {
        bool ok = true;
        for (int i = 0; i < 100000; ++i) {
            const Costs c = { (float) u(0, 1e5), (float) u(1e4, 2e6), (float) u(0, 1e5), (float) u(1e4, 1e6), 0, 0, 1 };
            const int n = g()%20; const int64_t busy = g()%3 ? 0 : (int64_t) u(0, 3e6);
            const auto t = [&](int k) { return std::max(k < n ? busy + c.copy_a + (n - k)*c.copy_b : 0.0f, k > 0 ? c.host_a + k*c.host_b : 0.0f); };
            const int k = split_misses(c, n, busy);
            ok &= k >= 0 && k <= n;
            for (int j = 0; j <= n; ++j) { ok &= t(k) <= t(j) && (j >= k || t(j) > t(k)); }
        }
        ck(ok, "the split is the fastest one, with the most copies on ties");
        const Costs x4 = { 0, 1.4e6f, 2e4f, 1.4e5f, 0, 0, 1 };
        ck(split_misses(x4, 3, 0) == 3, "a slow bus leaves all misses to the CPU");
        ck(split_misses({ 0, 1e5f, 2e4f, 1e5f, 0, 0, 1 }, 4, 10000000) == 4, "a busy bus as well");
        ck(split_misses(x4, 0, 0) == 0, "no misses");
    }
    {
        int32_t carry = 0; long sum = 0; bool ok = true;
        for (int i = 0; i < 10000; ++i) { const int k = share_misses(49152, 3, &carry); ok &= k >= 0 && k <= 3; sum += k; }
        ck(ok && std::labs(sum - 22500) <= 1, "a fixed share is right on average");
    }
    ck(victim_score(100, 0, 8) == 100*128 && victim_score(100, 7, 8) == 100 && victim_score(100, 0, 8) > victim_score(12700, 7, 8), "a frequent expert may be older");
    {
        Costs c[2]; CostOptions o; o.gain = 1.5f; o.copy_extra_ns = 5000; CostModel m(c, 2, o);
        for (int i = 0; i < 400; ++i) {
            const int n = 1 + g()%4;
            m.add_copy(n, (3e4 + n*3e5)*u(.97, 1.03), 1);
            if (i == 6) { ck(!c[0].valid, "not used before there are enough measurements"); }
            m.add_host(n, i == 200 ? 1e9 : n*1.4e5*u(.97, 1.03), 1); // one long stall
        }
        ck(c[0].valid && !c[1].valid, "each number of tokens on its own");
        ck(std::fabs(c[0].copy_a + 3*c[0].copy_b - (5e3 + 3e4 + 9e5)) < 3e4 && std::fabs(c[0].host_a + 3*c[0].host_b - (2e4 + 4.2e5)) < 2e4 && c[0].gain == 1.5f, "the costs are learned, a stall does not matter");
    }
    printf(bad ? "%d failed\n" : "policy: all passed\n", bad);
    return bad != 0;
}
