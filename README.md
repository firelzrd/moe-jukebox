# MoE Jukebox

Runs mixture-of-experts models whose experts do not fit in VRAM. Like a jukebox, it keeps the records that are played most at hand and changes them quickly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-dark.svg">
  <img src="docs/how-light.svg" width="100%" alt="The experts are in RAM, those in use also in VRAM. A missing expert is copied to the GPU, with the help of a second GPU, or computed on the CPU, whichever ends sooner">
</picture>

- **Cache.** The experts stay in RAM, the ones in use have a copy in VRAM. Which one is replaced depends on how often and how recently each was used.
- **Copy or compute.** A missing expert is either copied to the GPU or computed on the CPU, whichever ends sooner. The times are measured while the model runs, so there is nothing to tune for a machine. If plain copies alone are faster, it can notice that and use them.
- **Background copies.** While the link is idle, an expert that the CPU computes now is also copied for the next tokens.
- **All links at once.** A second GPU helps with the copies of the first one.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/one-gpu-dark.svg">
  <img src="docs/one-gpu-light.svg" width="100%" alt="Tokens per second of a 95B model on one GPU, numbers in the table below">
</picture>

With 4 GB of VRAM for the experts, it is 1.7 times as fast as llama.cpp with 14.3 GiB of whole layers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/two-gpus-dark.svg">
  <img src="docs/two-gpus-light.svg" width="100%" alt="Prompt and generation of the same model on two GPUs, numbers in the table below">
</picture>

<details>
<summary>Numbers and conditions</summary>

Mistral 5 Nano 95B-A7B (MXFP4, 28 of its 40 layers have experts), 44.6 GiB of experts. Two RTX 3090 with NVLink, GPU0 on PCIe 3.0 x16, GPU1 on x4, 8-core CPU, 8 threads, 64 GB of RAM. A prompt of 1227 tokens, 256 generated tokens, tokens/s. The split was always on.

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
- With 14 GB and 1200 generated tokens, the [choice by itself](docs/measurements.md#split-or-plain-copies) took plain copies: 13.3 ms per token against 15.2 with the split.
- The greedy texts differ a little between the ways. The quality was measured on OLMoE only, not on this model.

</details>

More, with the small OLMoE-1B-7B, the quality and the choice between split and plain copies: [docs/measurements.md](docs/measurements.md).

## Engines

| | | |
|---|---|---|
| llama.cpp | all of it, one or more GPUs | the patches in this repository, see below |
| llama.cpp with HIA | MoE Jukebox together with an attention for long contexts | [EZInfer, `engine/llama.cpp`](https://github.com/firelzrd/EZInfer/tree/engine/llama.cpp) |
| QEngine with HIA | the CPU computes a part of the missing experts. One GPU, Agnes-3.1-Flash and Qwen4-35B-A3B | [EZInfer, `engine/qengine`](https://github.com/firelzrd/EZInfer/tree/engine/qengine) |

QEngine has an expert cache of its own, MoE Jukebox adds the CPU. Agnes-3.1-Flash ([KF4 weights](https://huggingface.co/firelzrd/Agnes-3.1-Flash-QEngine)) on one RTX 3090, generated tokens per second:

| Free VRAM | Text | QEngine | + MoE Jukebox |
|---|---|---|---|
| 12 GB | Rust code | 79 to 81 | **122 to 123** |
| 12 GB | JSON | 62 to 84 | **92 to 110** |
| 12 GB | English prose, three texts | 51 to 70 | **92 to 120** |
| 16 GB | Rust code | 136 to 138 | **183 to 186** |
| 16 GB | JSON | 110 to 155 | **151 to 196** |
| 16 GB | English prose, three texts | 85 to 124 | **120 to 176** |

Every question was asked twice. The second answer is mostly the faster one, because its experts are still in the cache. With all 24 GB of the card free, MoE Jukebox changes nothing: hardly an expert is missing.

<details>
<summary>Conditions</summary>

`engine/qengine` of EZInfer through its server, one conversation, greedy, no thinking, up to 500 tokens per answer, measured on January 2, 2027. The answers with and without MoE Jukebox differ a little in text and length. PCIe 3.0 x16, 8 CPU threads, `--max-ctx 32768`, drafts of the model's own MTP head. Another process held the rest of the VRAM. Without MoE Jukebox: `FLASH_JUKEBOX=0`.

</details>

MoE Jukebox decides **which** expert is copied, when, and what the CPU does. [bunsui](https://github.com/firelzrd/bunsui) is the library below it that carries the copies over the links of all GPUs at once.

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
- With several GPUs, each one needs room to compute large batches: on the 95B model, about 1 GiB each, so leave it free beside `--moe-cache-mib`.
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
