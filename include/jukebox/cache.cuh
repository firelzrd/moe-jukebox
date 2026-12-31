// The expert cache on the GPU: which slot each selected expert gets, which misses are copied, which ones the CPU computes.
// Functions for the inside of a kernel of the engine, so that they become part of it: no kernel, launch or synchronization of their own.
// They work in place on memory of the engine, all places come as pointers.
//
//   experts of a group of layers share n_slots slots. A slot belongs to one of n_class lists by the frequency of its expert (CRF)
//   assign()  at the start of a layer: slots for the selected experts, before the experts are computed
//   book()    the part that the layer need not wait for. It must run before the next assign() on the same state
//
// Both take one block of at least 32 threads, and all threads of the block call them.
#pragma once
#include "policy.h"

namespace jukebox {

constexpr int lanes      = 32; // threads of a warp
constexpr int ring_size  = 4;  // background copies that may be under way
constexpr int max_tokens = 8;  // of an assign() that leaves misses to the CPU

struct State {
    int32_t     * map;      // [n_expert, n_layer] slot of each expert, -1 if not cached. Not used by book()
    int32_t     * key_of;   // [n_slots] layer*n_expert + expert, -1 if empty
    int32_t     * prev;     // [n_slots] the lists, by last use
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots] class
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled; // [1] slots in use
    int32_t     * log;      // [3 + 2*selected experts] from assign() to book(): hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer] decayed number of uses
    int64_t     * last_use; // [n_expert, n_layer] clock of the layer at the last use, -1 if not used
    int64_t     * clock;    // [n_layer + 2] tokens seen by each layer, then the hits and the misses of all layers
    const float * decay;    // [n_decay + n_class] decay of the CRF after d tokens, then the least CRF of each class
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;  // at most 32
    int32_t       n_decay;
    int32_t       n_log;
};

// what assign() decides, [n_ids] each, in the order of the ids
struct Decision {
    int32_t * slot;        // of each selected expert, n_slots + z for one that the CPU computes
    int32_t * copy_expert; // the expert to copy into that slot, once per expert, else -1
    int32_t * hit_slot;    // the slot if the expert was cached, else -1
    int32_t * copy_slot;   // the slot if the expert is copied, else -1
    int32_t * host_expert; // the expert if the CPU computes it, else -1. Only with a carry
};

// the globaltimer of the GPU. Those of two GPUs differ
static __device__ __forceinline__ int64_t time_ns() {
    int64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// bytes of shared memory that assign() needs
static __host__ __device__ __forceinline__ size_t assign_shared_bytes(int64_t n_expert, int64_t n_ids) {
    return (2*n_expert + 4*n_ids)*sizeof(int32_t);
}

static __device__ __forceinline__ void move(const State & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ __forceinline__ void use(const State & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ __forceinline__ int class_of(const State & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// true if a copy in the background may still write the slot
static __device__ __forceinline__ bool in_flight(const int32_t * bg, const int32_t s) {
    bool res = false;
    for (int i = 0; bg != nullptr && i < ring_size; ++i) {
        res = res || bg[2*i] == s;
    }
    return res;
}

// an empty slot, else the least recently used slot of each list that this layer does not select, with the max age/2^class
// called by a warp, lane c searches list c
static __device__ __forceinline__ int32_t victim(const State & st, const int il, const int32_t * s_slot, const int lane, const int32_t * bg) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || ((key / st.n_expert != il || s_slot[key % st.n_expert] == -2) && !in_flight(bg, s))) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = victim_score(st.clock[key / st.n_expert] - st.last_use[key], lane, st.n_class);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, lanes);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = lanes/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, lanes);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, lanes);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, lanes);
    return score < 0 ? -1 : s;
}

// ids:     [n_ids] the selected experts, n_ids/n_tokens per token
// carry:   [n_layer] or NULL. If given, the CPU may compute misses once all slots are in use: as many as costs says, or the share share_q
//          (in 1/65536) while costs is NULL or not measured. Such an expert gets one of n_zero slots after the cached ones that no
//          other expert of its tokens has; the engine keeps zeros there and adds the result of the CPU. A miss that gets none is copied
// costs:   in host memory that the GPU can read, or NULL
// bg:      [2*ring_size + 2] or NULL: background copies, (slot, expert) of each entry of the ring, -1 if none, then the time at which the bus is
//          done with the copies so far. The stream must have waited for the copy of entry `ring` before this kernel
// smem:    shared memory of assign_shared_bytes()
// ready(): called before ids and the state are read, e.g. for a kernel that starts before the one that writes them has ended
template <class Ready>
static __device__ __forceinline__ void assign(
        const State & st, const Decision & out, const int32_t * __restrict__ ids,
        const int il, const int n_ids, const int n_tokens,
        int32_t * carry, const uint32_t share_q, const int n_zero, const Costs * costs_ptr,
        int32_t * bg, const int ring, int32_t * smem, Ready ready) {
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int s_bg;   // the miss left to the host that is copied in the background, as index in s_uniq, -1 if none
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ready();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        out.copy_expert[i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        const bool full = *st.n_filled == st.n_slots;
        Costs costs = {};
        int64_t now  = 0;
        int64_t busy = 0; // ns until the bus is free
        if (costs_ptr != nullptr) {
            costs = *costs_ptr;
            now   = time_ns();
        }
        if (bg != nullptr) {
            bg[2*ring + 0] = -1; // the main stream waited for this copy
            bg[2*ring + 1] = -1;
            busy = max(*(int64_t *) (bg + 2*ring_size) - now, (int64_t) 0);
        }
        if (carry != nullptr && costs.valid) {
            n_keep = full ? split_misses(costs, n, busy) : 0;
        } else if (carry != nullptr) {
            n_keep = share_misses(full ? share_q : 0, n, &carry[il]);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[max_tokens] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;

        s_bg = -1;
        if (bg != nullptr) {
            int64_t & t_free = *(int64_t *) (bg + 2*ring_size);
            if (n > n_keep) {
                t_free = now + busy + (int64_t) (costs.copy_a + (n - n_keep)*costs.copy_b);
            } else if (busy == 0 && full && costs.valid && costs.gain > 0.0f) {
                // the bus is idle: the miss with the highest CRF
                const float * crf = st.crf + (int64_t) il*st.n_expert;
                for (int i = 0; i < n_keep; ++i) {
                    if (s_bg < 0 || crf[s_uniq[s_miss[i]]] > crf[s_uniq[s_bg]]) {
                        s_bg = s_miss[i];
                    }
                }
                if (s_bg >= 0) {
                    t_free = now + (int64_t) (costs.back > 0.0f ? costs.back : costs.copy_a + costs.copy_b);
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < lanes) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = victim(st, il, s_slot, lane, bg);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                move(st, v, class_of(st, il*st.n_expert + e));
                out.copy_expert[s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }

        // the host computes this expert now, the next tokens find it in the cache
        if (bg != nullptr && s_bg >= 0) {
            const int32_t v = victim(st, il, s_slot, lane, bg);
            if (lane == 0) {
                const int32_t key   = il*st.n_expert + s_uniq[s_bg];
                const int32_t key_v = v >= 0 ? st.key_of[v] : -1;
                const int64_t d     = key_v >= 0 ? st.clock[key_v / st.n_expert] - st.last_use[key_v] : 0;
                const float   crf_v = key_v >= 0 && d < st.n_decay ? st.crf[key_v]*st.decay[d] : 0.0f;
                if (key_v >= 0 && st.crf[key] >= costs_ptr->gain*crf_v) {
                    st.map[key_v] = -1;
                    st.key_of[v]  = key;
                    st.map[key]   = v;
                    move(st, v, class_of(st, key));
                    bg[2*ring + 0] = v;
                    bg[2*ring + 1] = s_uniq[s_bg];
                } else {
                    *(int64_t *) (bg + 2*ring_size) = 0;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = out.copy_expert[s_pos[s_first[e] - 1]] >= 0;
        out.slot[i]        = s;
        out.hit_slot[i]    = copied || host ? -1 : s;
        out.copy_slot[i]   = copied ? s : -1;
        if (carry != nullptr) {
            out.host_expert[i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __device__ __forceinline__ void book(const State & st, const int il) {
    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            move(st, st.log[3 + 2*k + 1], class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

} // namespace jukebox
