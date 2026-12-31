// The decisions of the expert cache as plain functions, for kernels, for the host and for simulators.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define JUKEBOX_HD static __host__ __device__ inline
#else
#define JUKEBOX_HD static inline
#endif

namespace jukebox {

// Times measured by the host (see costs.h), in ns. Kernels read them from pinned host memory.
struct Costs {
    float copy_a; // copies of n experts take copy_a + n*copy_b
    float copy_b;
    float host_a; // n experts on the CPU take host_a + n*host_b
    float host_b;
    float gain;   // a miss that the CPU computes is also copied in the background if its CRF is at least gain times the CRF
                  // of the expert that it replaces, 0 for no such copies
    float back;   // one copy in the background, 0 if not measured yet: as the others
    int   valid;  // 0: not measured yet
};

// the time of the copies of some rows, written to host memory by the GPU: one for each block of the kernel
struct CopyTime {
    int64_t t0; // ns of the device
    int64_t t1;
    int32_t n;  // rows, written last
    int32_t pad;
};

constexpr int copy_blocks = 2; // of the kernel. More loads in flight do not make the bus faster

// How many of n misses the CPU computes, so that the copies and the CPU end together. busy: ns until the bus is free.
// On ties more misses are copied: they are in the cache for the next tokens.
JUKEBOX_HD int split_misses(const Costs & c, int n, int64_t busy) {
    int   n_host = 0;
    float best   = -1.0f;
    for (int k = 0; k <= n; ++k) {
        const float t_copy = k < n ? busy + c.copy_a + (n - k)*c.copy_b : 0.0f;
        const float t_host = k > 0 ?        c.host_a +       k*c.host_b : 0.0f;
        const float t      = t_copy > t_host ? t_copy : t_host;
        if (best < 0.0f || t < best) {
            best   = t;
            n_host = k;
        }
    }
    return n_host;
}

// A fixed share of the misses for the CPU, in 1/65536. The carry keeps it right on average.
JUKEBOX_HD int share_misses(uint32_t share, int n, int32_t * carry) {
    const uint64_t acc = (uint64_t) n*share + (uint32_t) *carry;
    *carry = (int32_t) (acc & 0xffff);
    return (int) (acc >> 16 < (uint64_t) n ? acc >> 16 : (uint64_t) n);
}

// The least recently used expert of each class competes with age/2^class, times 2^(n_class - 1). The highest score is replaced.
JUKEBOX_HD int64_t victim_score(int64_t age, int cls, int n_class) {
    return age << (n_class - 1 - cls);
}

} // namespace jukebox
