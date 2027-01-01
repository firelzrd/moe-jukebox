# MoE Jukebox

Runs mixture-of-experts models whose experts do not fit in VRAM. Like a jukebox, it keeps the records that are played most at hand and changes them quickly.

- **Cache.** The experts stay in RAM, the ones in use have a copy in VRAM. Which one is replaced depends on how often and how recently each was used.
- **Split.** A missing expert is either copied to the GPU or computed on the CPU, whichever ends sooner. The times are measured while the model runs, so there is nothing to tune for a machine.
- **Only if it helps.** With small experts, a fast link or few misses, plain copies can be faster than the split. Both are tried while the model generates, and the faster way stays.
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

### A model of 95B

Mistral 5 Nano 95B-A7B (MXFP4, 28 of its 40 layers have experts), 44.6 GiB of experts, on the same machine with 64 GB of RAM and 8 threads. A prompt of 1227 tokens, 256 generated tokens, tokens/s. The split was always on.

| One GPU (x16), VRAM for the experts | expert cache of llama.cpp | MoE Jukebox | |
|---|---|---|---|
| 4 GB | 29.6 | **49.0** | +65% |
| 8 GB | 45.1 | **60.8** | +35% |
| 14 GB | 61.5 | **69.0** | +12% |

For comparison, on the same GPU: 17.3 with all experts on the CPU, and 29.6 with the experts of 9 whole layers in VRAM (14.3 GiB) and the others on the CPU.

| Two GPUs, 32 GB of VRAM for the experts | prompt | generation |
|---|---|---|
| 21 whole layers in VRAM (33.5 GiB), the others on the CPU | 426 | 53.1 |
| expert cache of llama.cpp | 266 | 65.8 |
| MoE Jukebox | **449** | **75.5** |
| MoE Jukebox with the experimental swap, 24 GB of RAM for the experts | 406 | 71.8 |

- **Prompts on two GPUs:** llama.cpp computes the experts of large batches on the first GPU only, which cannot use the cache of the second one. Here each layer runs on the GPU that caches it. Without this, the prompt was read at 291 tokens/s, and with the swap at 97.
- bunsui gives 2 to 3% here (66.7 to 69.0 on one GPU with 14 GB, 73.4 to 74.8 on two, measured before the change for prompts).
- With 14 GB and 1200 generated tokens, the choice described below took plain copies: 13.3 ms per token against 15.2 with the split.
- The greedy texts differ a little between the ways. The quality was measured on OLMoE only, not on this model.

### Split or plain copies

The tables above are with the split all the time (now `LLAMA_MOE_CACHE_BALANCE=2`). With `=1` the engine chooses. OLMoE again, but 1600 generated tokens including the trials, ms per token, two runs each:

| | VRAM | always split | plain copies | chosen by itself |
|---|---|---|---|---|
| GPU0 (x16) | 900 MiB | 7.4, 7.9 | 14.3, 14.3 | 8.0, 8.0 (split) |
| GPU0 (x16) | 1800 MiB | 4.8, 4.7 | 6.0, 6.0 | 4.6, 4.9 (split) |
| GPU0 (x16) | 3000 MiB | 2.6, 2.5 | 2.3, 2.3 | 2.4, 2.6 (plain) |
| GPU1 (x4) | 900 MiB | 9.1, 9.1 | 14.9, 14.9 | 9.0, 8.7 (split) |
| GPU1 (x4) | 1800 MiB | 4.7, 4.5 | 6.2, 6.2 | 4.9, 3.9 (split) |
| GPU1 (x4) | 3000 MiB | 2.6, 2.6 | 2.4, 2.4 | 2.5, 2.6 (plain) |

Qwen4-35B-A3B (Q2_K, 40 layers of 256 experts of 1.2 MB) on GPU0 with about 4.1 GiB of VRAM for the experts, together with another change to the attention: 92.9 and 88.1 tokens/s chosen by itself (plain copies both times), 92.1 and 91.8 with plain copies, 1800 generated tokens. So 1.5% of the speed went into the trial on average. In shorter runs of 1000 tokens, always splitting gave 84.7 and 84.9 tokens/s, plain copies 88.5 and 89.5.

The trial costs time. If both ways are about as fast, the first one ends after about 600 generated tokens, later ones follow every 1000 to 4000 tokens. The result is kept until the model is unloaded. For short runs, set the way yourself: `LLAMA_MOE_CACHE_BALANCE=2`, or `--moe-cache-cpu-share 0` without the variable for plain copies.

## What is in here

| | |
|---|---|
| `include/jukebox/policy.h` | the decisions as plain functions: split, share, score. For kernels, host code and simulators |
| `include/jukebox/cache.cuh` | the lookup and the bookkeeping, for the inside of a CUDA kernel |
| `include/jukebox/copy.cuh`, `share.h` | the copies, alone or shared with other GPUs |
| `include/jukebox/costs.h` | learns what copies and the CPU cost, and whether the split makes the tokens faster |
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
| `LLAMA_MOE_CACHE_BALANCE=1` | the measured split, as long as it is faster than plain copies. 2: always split. Needs a `--moe-cache-cpu-share` above 0, which is used until there are measurements |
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
- The choice between split and plain copies uses the tokens that are generated one at a time. With speculative decoding it does not change.
- Long prompts in large batches use nearly all experts. They read the cached ones from VRAM, but do not change the cache.

## Tests

```sh
cmake -B build && cmake --build build && ctest --test-dir build
```

They need no GPU.

## License

MIT, see [LICENSE](LICENSE).
