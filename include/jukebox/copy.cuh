// Copies of missing experts from host memory by kernels, alone or with the help of other GPUs (see share.h)
#pragma once
#include "cache.cuh"
#include "share.h"

namespace jukebox {

constexpr int help_blocks = 4;

// all threads of n_part blocks, this one is number i_part
static __device__ __forceinline__ void copy_bytes(char * d, const char * s, const int64_t size, const int i_part, const int n_part) {
    const int64_t i0 = (int64_t) i_part*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) n_part*blockDim.x;

    int64_t n_vec = 0;
    if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
        const int4 * s4 = (const int4 *) s;
        int4       * d4 = (int4 *) d;
        n_vec = size/16;
        int64_t i = i0;
        // several loads in flight
        for (; i + 3*di < n_vec; i += 4*di) {
            const int4 a0 = s4[i + 0*di];
            const int4 a1 = s4[i + 1*di];
            const int4 a2 = s4[i + 2*di];
            const int4 a3 = s4[i + 3*di];
            d4[i + 0*di] = a0;
            d4[i + 1*di] = a1;
            d4[i + 2*di] = a2;
            d4[i + 3*di] = a3;
        }
        for (; i < n_vec; i += di) {
            d4[i] = s4[i];
        }
    }
    for (int64_t i = 16*n_vec + i0; i < size; i += di) {
        d[i] = s[i];
    }
}

// fills: [2*n] destination row of each copy, then its source row, -1 for no copy
// size bytes of each row, rows are stride bytes apart on both sides
// job:   NULL for no help. In memory of this GPU, zero at first, for one kernel at a time
// leave: the last chunks that a helper at work gets
// times: [copy_blocks] in host memory or NULL
// a grid of copy_blocks blocks
static __device__ __forceinline__ void copy_rows(
        const int32_t * fills, const int n, const char * src, char * dst, const int64_t stride, const int64_t size,
        Job * job, const int64_t chunk, const uint32_t leave, CopyTime * times) {
    __shared__ int64_t s_chunk;

    const int64_t t0 = times != nullptr ? time_ns() : 0;
    int n_rows = 0;
    for (int k = 0; k < n; ++k) {
        n_rows += fills[n + k] >= 0;
    }
    if (n_rows == 0) {
        return;
    }

    if (job == nullptr || n_rows > max_rows) {
        for (int k = 0; k < n; ++k) {
            if (fills[n + k] >= 0) {
                copy_bytes(dst + fills[k]*stride, src + fills[n + k]*stride, size, blockIdx.x, gridDim.x);
            }
        }
    } else {
        const int64_t per_row = (size + chunk - 1)/chunk;
        if (threadIdx.x == 0) {
            if (blockIdx.x == 0) {
                const uint32_t id = begin(job);
                job->per_row = (uint32_t) per_row;
                job->src     = src;
                job->dst     = dst;
                job->stride  = stride;
                job->size    = size;
                job->chunk   = chunk;
                for (int k = 0, i = 0; k < n; ++k) {
                    if (fills[n + k] >= 0) {
                        job->rows[2*i + 0] = fills[n + k];
                        job->rows[2*i + 1] = fills[k];
                        i++;
                    }
                }
                post(job, id, (uint32_t) (n_rows*per_row), true);
                store(&job->gate, gridDim.x - 1);
            } else {
                // each other block takes one
                for (;;) {
                    const uint32_t g = load(&job->gate);
                    if (g > 0 && atomicCAS(&job->gate, g, g - 1) == g) {
                        break;
                    }
                }
            }
        }
        for (;;) {
            __syncthreads();
            if (threadIdx.x == 0) {
                s_chunk = claim_own(job, leave);
            }
            __syncthreads();
            const int64_t c = s_chunk;
            if (c < 0) {
                break;
            }
            const volatile int32_t * row = job->rows + 2*(c/per_row);
            const int64_t offs = (c%per_row)*chunk;
            copy_bytes(dst + row[1]*stride + offs, src + row[0]*stride + offs, min(chunk, size - offs), 0, 1);
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                finish(job);
            }
        }
        if (threadIdx.x == 0) {
            while (!finished(job)) {
            }
        }
    }

    if (times != nullptr) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            volatile CopyTime * t = times + blockIdx.x;
            t->t0 = t0;
            t->t1 = time_ns();
            __threadfence_system();
            t->n  = n_rows;
        }
    }
}

// A kernel on another GPU that can read the sources and write to the owner: helps with jobs[0..n_jobs), the first ones first, until there was
// nothing to do for idle ns, or after life ns. It may start and end at any time, blocks need not run at the same time.
// n_jobs is at most 32
static __device__ __forceinline__ void help(Job * jobs, const int n_jobs, const uint32_t leave, const int64_t idle, const int64_t life) {
    __shared__ uint64_t s_state[32];
    __shared__ int      s_ok[32];
    __shared__ int      s_job; // -1: nothing now, -2: end
    __shared__ uint32_t s_next;

    const int64_t t0 = time_ns();
    int64_t       t1 = t0; // of the last chunk
    for (;;) {
        __syncthreads();
        // all jobs in one round trip
        if (threadIdx.x < (unsigned) n_jobs) {
            Job * j = jobs + threadIdx.x;
            const uint64_t state = load(&j->state);
            s_state[threadIdx.x] = state;
            s_ok[threadIdx.x]    = claimable(state, load(&j->shared), leave);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int  res  = -1;
            bool open = false;
            for (int i = 0; i < n_jobs && res < 0; ++i) {
                if (s_ok[i]) {
                    open = true;
                    if (claim_help(jobs + i, s_state[i])) {
                        res    = i;
                        s_next = (uint32_t) s_state[i];
                    }
                }
            }
            const int64_t t = time_ns();
            if (open) {
                t1 = t;
            } else if (t - t1 > idle || t - t0 > life) {
                res = -2;
            }
            s_job = res;
        }
        __syncthreads();
        const int i = s_job;
        if (i == -2) {
            break;
        }
        if (i < 0) {
            continue;
        }

        // this kernel may have seen older jobs here: read the memory again
        volatile Job * j = jobs + i;
        const int64_t c       = s_next;
        const int64_t per_row = j->per_row;
        const int64_t stride  = j->stride;
        const int64_t size    = j->size;
        const int64_t chunk   = j->chunk;
        const char *  src     = j->src;
        char *        dst     = j->dst;
        const int64_t row_src = j->rows[2*(c/per_row) + 0];
        const int64_t row_dst = j->rows[2*(c/per_row) + 1];
        const int64_t offs    = (c%per_row)*chunk;
        copy_bytes(dst + row_dst*stride + offs, src + row_src*stride + offs, min(chunk, size - offs), 0, 1);
        __threadfence_system(); // each thread: its bytes are in the memory of the other GPU before the count
        __syncthreads();
        if (threadIdx.x == 0) {
            finish(jobs + i);
        }
    }
}

} // namespace jukebox
