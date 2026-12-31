// A copy that several GPUs may work on at once: the GPU that needs the bytes (the owner) and helpers with a link of their own to the source.
// The bytes are divided into chunks and each side takes the next one when it is done with the last one. So a helper that is late or absent
// costs nothing, a slow link gets few chunks, and nobody plans the parts ahead.
//
// The job is in memory of the owner. The helpers need native atomics there (cudaDevP2PAttrNativeAtomicSupported).
// A helper touches a source or a destination only between a successful claim() and its finish(), and the owner does not leave before all
// chunks are finished: after that all of it can be used again, however late a helper looks at the job.
#pragma once
#include "policy.h"

namespace jukebox {

constexpr uint32_t closed   = 0xffffffff;
constexpr int      max_rows = 64; // copies of more rows are not shared

struct Job {
    uint64_t     state;   // number of the job << 32 | next chunk
    uint32_t     total;   // chunks
    uint32_t     shared;  // chunks that helpers may see: total or 0
    uint32_t     done;
    uint32_t     helped;  // number of the last job that a helper took a chunk of
    uint32_t     gate;    // blocks of the owner that may go on
    uint32_t     per_row; // chunks
    const char * src;
    char       * dst;
    int64_t      stride;  // bytes from row to row
    int64_t      size;    // bytes of a row to copy
    int64_t      chunk;   // bytes
    int32_t      rows[2*max_rows]; // source and destination row of each copy
};

#if defined(__CUDA_ARCH__)
JUKEBOX_HD uint64_t load(uint64_t * p)                          { return atomicCAS((unsigned long long *) p, 0ull, 0ull); }
JUKEBOX_HD uint32_t load(uint32_t * p)                          { return atomicCAS(p, 0u, 0u); }
JUKEBOX_HD void     store(uint64_t * p, uint64_t v)             { atomicExch((unsigned long long *) p, (unsigned long long) v); }
JUKEBOX_HD void     store(uint32_t * p, uint32_t v)             { atomicExch(p, v); }
JUKEBOX_HD bool     swap(uint64_t * p, uint64_t a, uint64_t b)  { return atomicCAS((unsigned long long *) p, (unsigned long long) a, (unsigned long long) b) == a; }
JUKEBOX_HD void     add(uint32_t * p, uint32_t v)               { atomicAdd(p, v); }
JUKEBOX_HD void     fence()                                     { __threadfence_system(); }
#else
JUKEBOX_HD uint64_t load(uint64_t * p)                          { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
JUKEBOX_HD uint32_t load(uint32_t * p)                          { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
JUKEBOX_HD void     store(uint64_t * p, uint64_t v)             { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
JUKEBOX_HD void     store(uint32_t * p, uint32_t v)             { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
JUKEBOX_HD bool     swap(uint64_t * p, uint64_t a, uint64_t b)  { return __atomic_compare_exchange_n(p, &a, b, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); }
JUKEBOX_HD void     add(uint32_t * p, uint32_t v)               { __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
JUKEBOX_HD void     fence()                                     { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
#endif

// the owner, one thread: begin(), fill in all fields from per_row on, then post(). All chunks of the job before are finished
JUKEBOX_HD uint32_t begin(Job * j) {
    const uint32_t id = (uint32_t) (load(&j->state) >> 32) + 1;
    store(&j->state, (uint64_t) id << 32 | closed); // before any other field: a claim of the old job fails from here on
    fence();
    return id;
}

JUKEBOX_HD void post(Job * j, uint32_t id, uint32_t total, bool shared) {
    store(&j->total, total);
    store(&j->shared, shared ? total : 0);
    store(&j->done, 0u);
    fence();
    store(&j->state, (uint64_t) id << 32);
}

// the owner: the next chunk, or -1 if it has nothing left to do but wait(). The last `leave` chunks are left to a helper that is at work
JUKEBOX_HD int64_t claim_own(Job * j, uint32_t leave) {
    const uint32_t total = load(&j->total);
    for (;;) {
        const uint64_t s    = load(&j->state);
        const uint32_t next = (uint32_t) s;
        if (next >= total || (total - next <= leave && load(&j->helped) == (uint32_t) (s >> 32))) {
            return -1;
        }
        if (swap(&j->state, s, s + 1)) {
            return next;
        }
    }
}

JUKEBOX_HD bool finished(Job * j) {
    return load(&j->done) == load(&j->total);
}

// true if a helper should take a chunk. It leaves the last `leave` ones to the owner, who is done with them sooner.
// Only one side may leave chunks to the other one
JUKEBOX_HD bool claimable(uint64_t state, uint32_t shared, uint32_t leave) {
    const uint32_t next = (uint32_t) state;
    return next != closed && next < shared && shared - next > leave;
}

// a helper: read state, then shared, then claim() with that state. True if it got chunk (uint32_t) state
JUKEBOX_HD bool claim_help(Job * j, uint64_t state) {
    if (!swap(&j->state, state, state + 1)) {
        return false;
    }
    store(&j->helped, (uint32_t) (state >> 32));
    return true;
}

// the bytes of the chunk are written
JUKEBOX_HD void finish(Job * j) {
    fence();
    add(&j->done, 1u);
}

} // namespace jukebox
