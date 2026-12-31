# MoE Jukebox

Runs mixture-of-experts models whose experts do not fit in VRAM. Like a jukebox, it keeps the records that are played most at hand and changes them quickly.

- **Cache.** The experts stay in RAM, the ones in use have a copy in VRAM. Which one is replaced depends on how often and how recently each was used.
- **Split.** A missing expert is either copied to the GPU or computed on the CPU, whichever ends sooner. The times are measured while the model runs, so there is nothing to tune for a machine.
- **Background copies.** While the link is idle, an expert that the CPU computes now is also copied for the next tokens.
- **All links at once.** With [bunsui](https://github.com/firelzrd/bunsui), a second GPU helps with the copies of the first one over its own link and NVLink. The copy is divided into chunks that each GPU takes when it is free, so a late helper costs nothing.

## Speed

OLMoE-1B-7B (Q4, 16 layers of 64 experts), one token at a time, 1536 tokens of text, ms per token. Two RTX 3090 with NVLink, GPU0 on PCIe 3.0 x16, GPU1 on x4, 8-core CPU, 4 threads. VRAM is what the experts get.

| | VRAM | expert cache of llama.cpp | + split and background copies | + bunsui |
|---|---|---|---|---|
| GPU0 (x16) | 900 MiB | 14.3 | 7.4 | **7.1** |
| GPU1 (x4) | 900 MiB | 53.4 | 8.5 | **8.3** |
| GPU0 (x16) | 1800 MiB | | 4.1 | **4.0** |
| GPU1 (x4) | 1800 MiB | | 4.7 | **4.4** |
| both, half of the layers each | 1800 MiB | 8.1 | 4.3 | **4.2** |

An empty cell was not measured. Without the split, every miss is copied, and bunsui alone takes GPU1 from 53.4 to 13.2 ms.

In further runs with bunsui (900 MiB on each GPU alone, 1800 MiB on both), all cached experts were compared with those in RAM at the end: no wrong byte. The perplexity is 3.624 if all misses are copied, and 3.62 to 3.64 with the split, because the CPU and the GPU round differently.

## What is in here

| | |
|---|---|
| `include/jukebox/policy.h` | the decisions as plain functions: split, share, score. For kernels, host code and simulators |
| `include/jukebox/cache.cuh` | the lookup and the bookkeeping, for the inside of a CUDA kernel |
| `include/jukebox/copy.cuh`, `share.h` | the copies, alone or shared with other GPUs |
| `include/jukebox/costs.h` | learns what copies and the CPU cost |
| `patches/` | llama.cpp with all of it, and the experimental swap |

The headers do not depend on an engine. They are inlined into the kernels of the engine and work in place on its memory, so the lookup adds no kernel, launch or synchronization. Only a GPU that helps another one runs a kernel of its own.

## Use with llama.cpp

```sh
git clone https://github.com/firelzrd/bunsui
git clone https://github.com/firelzrd/moe-jukebox
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 9bee00577
git apply ../moe-jukebox/patches/llama.cpp-9bee00577.patch
cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_BUNSUI_DIR=$PWD/../bunsui
cmake --build build -j

LLAMA_MOE_CACHE_BALANCE=1 LLAMA_MOE_CACHE_BACKGROUND=1.5 \
build/bin/llama-server -m model.gguf -ngl 99 -cmoe -lm none \
    --moe-cache-mib 14000 --moe-cache-cpu-share 0.5
```

`-cmoe` keeps the experts in RAM, `--moe-cache-mib` is the VRAM for them, divided among the GPUs like the layers. The expert cache itself (`--moe-cache-mib`) is part of llama.cpp. This patch adds the measured split, the background copies and the help of other GPUs.

| Variable | |
|---|---|
| `LLAMA_MOE_CACHE_BALANCE=1` | the measured split. Needs a `--moe-cache-cpu-share` above 0, which is used until there are measurements |
| `LLAMA_MOE_CACHE_BACKGROUND=1.5` | background copies of experts used at least 1.5 times as much as the one they replace, 0 for none |
| `GGML_CUDA_BUNSUI=0` | no help of other GPUs |
| `LLAMA_MOE_CACHE_CHECK=1` | compares all cached experts with those in RAM (slow) |

## Experimental: models larger than the RAM

A second patch, to be applied after the first one, keeps only a part of the experts in RAM. The others are only in VRAM, and when one of them is replaced, it changes places with the expert that comes in. So the experts must fit in VRAM and RAM together, not in RAM alone. It is off by default.

```sh
git apply ../moe-jukebox/patches/llama.cpp-9bee00577-swap.patch

LLAMA_MOE_CACHE_SWAP=1 LLAMA_MOE_CACHE_BALANCE=1 LLAMA_MOE_CACHE_BACKGROUND=1.5 \
build/bin/llama-server -m model.gguf -ngl 99 -cmoe -lm mmap --no-warmup \
    --moe-cache-mib 14000 --moe-cache-host-mib 40000 --moe-cache-cpu-share 0.5
```

`--moe-cache-host-mib` is the RAM for the experts, it is pinned. If they do not fit in both, the log says so and nothing is swapped. The model file is never changed.

OLMoE as above, 3720 MiB of experts with 1800 MiB of VRAM and 2000 MiB of RAM: 4.6 ms per token on GPU0 and 4.8 ms on GPU1, against 4.0 and 4.4 ms with all experts in RAM. No expert was lost or damaged, and a greedy text of 48 tokens was the same as without swapping.

Not tried yet: a model that is really larger than the RAM. Known weakness: prompts, or ends of prompts, of 9 to 31 tokens are slow (16 ms per token).

## Limits

- The experts must fit in RAM, except with the experimental patch.
- NVIDIA GPUs. The help of another GPU needs native atomics between the two, e.g. over NVLink.
- Leave two CPU threads free (`-t`), else the CPU does not take part.
- The split depends on measured times, and the CPU and the GPU round differently. So the output is not the same bit by bit from run to run.
- Long prompts in large batches use nearly all experts and do not go through the cache.

## Tests

```sh
cmake -B build && cmake --build build && ctest --test-dir build
```

They need no GPU.

## License

MIT, see [LICENSE](LICENSE).
