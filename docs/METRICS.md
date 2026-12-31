# Metrics

Every figure comes from the project's own dated documents or from counts taken on 2026-12-31. Machines: **RTX 3060** =
a desktop with an NVIDIA RTX 3060 12 GB; **M1 Pro** = a MacBook Pro; **laptop** = an x86-64 laptop (6 cores, 12 threads,
AVX2) with an AMD RDNA2 integrated GPU. Other jobs were sometimes running; where the document says so, so does this
page.

## Size (counted 2026-12-31)
| Measure | Value |
|---|---|
| Commits | 1,729 (2026-11-24 to 2026-12-22) |
| Rust lines: core / runtime / training / compute | 13,559 / 121,036 / 83,066 / 233,492 |
| Rust lines: own drivers / API layers / reasoning engine | 71,877 / 162,308 / 50,486 |
| Kernel-language files | 84 files, 7,326 lines |
| Test attributes (grep for `#[test]`, includes ignored) | about 4,100 |
| Markdown documents | 303 |
| Integration run, 2026-12-02 | 1,414 passed, 0 failed, 12 ignored across 132 targets of the compute, driver and API crates |
| Third-party crates in the core, runtime, API layers and NVIDIA driver | none |

## Training: 29.4M-parameter language model, RTX 3060, from random weights
Same card, model, tokenizer, data and batch, 3 rounds of 180 s (record: 2026-12-05):

| | First run (2026-12-04, Vulkan) | Tensorkiln, CUDA | PyTorch eager | PyTorch + `torch.compile` |
|---|---|---|---|---|
| Tokens/s, steady round | 11,375 | **93,897** | 54,467 | 90,901 |
| Card time per step | 716 ms (wall) | **86.0 ms** | 150 ms (wall) | about 89.4 ms |
| Held-out loss after 3 rounds | 2.3840 | **1.7437** | 1.8505 | 1.7583 |
| Peak card memory | 6,844 MiB | **1,919 MiB** | 3,094 MiB | 1,927 MiB |

Loss is compared at equal wall time, so a faster trainer takes more steps; at the first comparison (2026-12-04) the loss
per token matched PyTorch's.

| Device path (training, 2026-12-05 to 2026-12-08) | Tokens/s |
|---|---|
| Vulkan, best | 72,352 |
| Own compiler to PTX, vendor `ptxas` | 90,022 |
| Own compiler to machine code, no `ptxas` (5-minute run) | 93,728 (94,487 warm) |
| Open kernel driver with own userspace driver, no vendor software beyond firmware | 52,198 |

Open on the machine-code path: several single kernels still trail the PTX path (flash queries 228 to 232 us against
212 us a call; scatter rank 121 against 94 us).

Apple GPU, same model, batch 16:

| | Tokens/s | Date |
|---|---|---|
| MLX 0.32.5 | 18,555 | 2026-12-08 |
| Tensorkiln Metal | 11,263 (MLX 1.65x faster) | 2026-12-08 |
| MLX | 18,902 | 2026-12-10 |
| Tensorkiln Metal | 19,360 (ratio 1.02) | 2026-12-10 |

## Inference: Qwen2.5-0.5B on the RTX 3060
Medians over 10 prompts, Q8_0 weights, 2026-12-08:

| Setting | Decode tok/s | Prompt tok/s (about 40 tokens) | First token ms |
|---|---|---|---|
| Vulkan | 99 | 835 | 47 |
| CUDA | 254 | 1,214 | 33 |
| Own machine code | 202 | 643 | 61 |
| Open driver | 130 | 448 | 88 |
| llama.cpp CUDA (llama-bench, 2026-12-03) | 360.4 | 22,457 (512-token prompt) | not measured |

Reading: the best own path decodes at 70% of llama.cpp. Not an equal-conditions prompt comparison: the table's prompt
column uses a 40-token prompt through the server, llama.cpp's uses a 512-token benchmark.

Decode progress on Vulkan (2026-12-02 to 2026-12-03, `serve_bench`, 10 prompts, 48 tokens, medians; llama.cpp 315.5 in that
session): 39.6, then 55.5, 70.6, 72.6, 78.5 tokens/s as attention stopped at the last visible key, barriers were limited
to compute, independent dispatches overlapped and keys spread over ranges. Prompt speed in the same table went from 128
to 760 tokens/s against llama.cpp's 5,299.

A decode step on the Vulkan path: 7.35 ms of kernels, 10.2 to 10.4 ms wall (2026-12-03). Host-side argmax over a
150,000-logit vocabulary: 195 us down to about 20 us (2026-12-10).

## Inference: CPU against llama.cpp
| Model | Greedy completions equal | Perplexity (ours / llama.cpp) |
|---|---|---|
| Qwen2.5-0.5B Q8_0 | 10 of 10 | 10.2114 / 10.2114 |
| Qwen3-0.6B Q8_0 | 5 of 5 | 11.4028 / 11.4028 |
| Granite 3.1 1B-A400M Q8_0 (mixture of experts) | 5 of 5 | 8.1073 / 8.1073 |
| Qwen2.5-0.5B Q4_K_M | 5 of 5 | 10.9030 / 10.9030 |
| Llama-3.2-1B Q8_0 | 5 of 5 | 8.7070 / 8.7070 |

Tokenizer strings equal `llama-tokenize` on 16 test strings for Qwen2.5 and on 4 for each of the others.

CPU speed against llama.cpp on the laptop, 5 alternating pairs, 6 threads, machine loaded (ratio of medians, ours over
llama.cpp):

| Weights | Prompt | Decode |
|---|---|---|
| Q8_0 | 0.53 | 1.02 |
| Q4_K_M | 0.28 | 0.77 |

Decode level on Q8_0, behind on Q4_K_M, prompt processing behind on both. Single pairs swung between 0.4 and 1.4.

## Own GPU drivers and Apple (decode tokens/s, Qwen2.5-0.5B)
| Device | Q8_0 decode | Date and machine |
|---|---|---|
| AMD, batch 256 launches | 38.5 | Vulkan 38.3, 2026-12-09, laptop |
| AMD, batch 24 | 42.9 (prompts 327 and 463 against Vulkan 274 and 438) | 2026-12-09, laptop |
| Intel Gen9 | leads on decode, trails on prompts | 2026-12-08, UHD 630 |
| Metal against MLX 8-bit | 149 against 176 | 2026-12-08, M1 Pro |
| Metal against MLX 8-bit | 224.5 against 215.7 | 2026-12-10, M1 Pro |

Same-session Apple scoreboard (2026-12-10, M1 Pro, greedy tokens equal to the CPU's):

| Measure | Tensorkiln Metal | MLX | Ratio |
|---|---|---|---|
| 8-bit decode | 224.5 | 215.7 | 1.04 |
| 4-bit decode | 293.5 | 265.5 | 1.11 |
| 8-bit prompt, 40 tokens | 1,974 | 1,869 | 1.06 |
| 8-bit prompt, 64 tokens | 3,072 | 3,032 | 1.01 |
| Training, batch 16 | 19,360 | 18,902 | 1.02 |
| 4-bit prompt, 40 / 64 tokens | 1,704 / 2,615 | 1,854 / 3,018 | 0.92 / 0.87 |

The MLX models are MLX's own conversions, close to but not the same as the GGUF weights, so speeds are compared, tokens
are not.

## Conformance of the API translation layers (laptop unless stated)
| Layer | Result | Date |
|---|---|---|
| SYCL conformance suite | 1,582 of 1,642 cases (96.3%) | 2026-12-03 |
| WebGPU conformance suite through Dawn's binding | 84,388 of 290,163 cases (29.1%) | 2026-12-03 |
| wgpu-py tests | 151 of 179 | 2026-12-03 |
| OpenGL ES 2 (dEQP) | 72.2% | 2026-12-02, before several features landed |
| OpenGL ES 3 sample / ES 3.1 sample (dEQP) | 45.4% / 6.1% | 2026-12-02 |
| Metal shading language reader on Apple's shader test corpus | 19,779 of 22,710 programs read; 1,852 equal in the differential run, 0 run failures | 2026-12-03, M1 Pro |
| Direct3D 12 own tests under Wine | compute 28 of 28, graphics 7 of 7, features 25 of 25 | 2026-12-03 |
| SYCL oneAPI samples | 23 of 28 built pass | 2026-12-03 |

## Engines against upstream references (2026-12-02 to 2026-12-03)
| Measure | Result |
|---|---|
| Audio-lip-sync UNet against upstream PyTorch | within 2.6e-6 |
| Sound-effects model on the RTX 3060 | whole request 72 s against 312 s on the CPU; output equal within one 16-bit step; DAC check 123.4 dB |
| Weights held once (sound-effects model) | 7.5 GB against about 13 GB |

## Not kept (measured losses)
See Challenges, table in section 4: four changes that lowered decode speed from 89 to 93 down to 58 to 80 tokens/s.
