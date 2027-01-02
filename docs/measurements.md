# More measurements

The 95B model is in the [README](../README.md#speed).

## OLMoE-1B-7B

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

## Split or plain copies

The table above and those of the 95B model are with the split all the time (now `LLAMA_MOE_CACHE_BALANCE=2`). With `=1` the engine chooses. OLMoE again, but 1600 generated tokens including the trials, ms per token, two runs each:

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
