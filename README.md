# Tensorkiln

A machine-learning stack in Rust that trains models, runs them, and compiles its own GPU kernels, from one shared
contract layer down to GPU machine code. No PyTorch, cuBLAS, cuDNN or FlashAttention library sits in the training path.

**Demo video:** coming soon

The source code is private. This repository documents the design, decisions, problems and measurements.

## Maturity, stated honestly
Research-grade engineering, not a product. 1,729 commits between 2026-11-24 and 2026-12-22.
- Wins that are measured: training a 29.4M-parameter language model on an RTX 3060 faster than PyTorch with
  `torch.compile` (93,897 against 90,901 tokens/s, 2026-12-05); CPU inference bit-equal with llama.cpp on five
  model families; Apple GPU path level with or ahead of MLX on most listed measures (2026-12-10).
- Losses that are measured: GPU decode on the RTX 3060 reaches 254 tokens/s on CUDA against llama.cpp's 360;
  Apple 4-bit prompts trail MLX (0.87 to 0.92); the API translation layers pass 29.1% of the WebGPU conformance
  suite and 6.1% of a GLES 3.1 sample.
- Not retired: none of the C++ inference engines it replicates is switched off yet.
- Single-card results. The multi-machine training path works to its first weight sync and was stopped because the link
  made it slower than one card.

## What it is
Five layers over one set of contracts:
- **Core:** the tensor IR, dtypes, model package format, a reference interpreter, and the `Executor`, `Device` and
  `Collective` traits every other layer implements.
- **Compute:** a kernel language written once and compiled to SPIR-V, PTX, NVIDIA machine code (SASS), AMD, Intel Gen9
  and Apple Metal code, plus own userspace GPU drivers and eight graphics and compute API translation layers
  (CUDA, Vulkan, OpenCL, Direct3D 12, Metal, OpenGL, WebGPU, SYCL).
- **Runtime:** inference for Qwen2.5, Qwen3, Qwen3.5, Llama 3.2 and Granite models from GGUF files, LoRA adapters, an
  OpenAI-style server, and Rust ports of speech, audio, video and upscaling engines.
- **Train:** classical learners, deep layers, objectives, LoRA and full fine-tuning, distributed training, evaluation.
- **Web:** the same engine in the browser on WebGL 2.

## Built on others' work
- CPU numerics (exp, SiLU, softmax, RoPE) and one tokenizer are ports of llama.cpp / ggml code (MIT), which is why
  results can match bit for bit.
- The speech, audio and video engines are Rust ports of [audio.cpp](https://github.com/0xShug0/audio.cpp) (Apache-2.0)
  and whisper.cpp (MIT) algorithms, plus LTX-Video components.
- CUDA export tables are ported from ZLUDA (MIT/Apache-2.0); Apple instruction bit layouts derive from applegpu
  (BSD-3-Clause); some Intel and NVIDIA hardware layouts and latencies follow Mesa (MIT).

## Stack
Rust 1.99.1 (MSRV 1.85) · SPIR-V · PTX · SASS · Metal Shading Language · Vulkan · CUDA driver API · WebGL 2 · GGUF ·
ONNX · llama.cpp, MLX and PyTorch as measurement references only

## Documents
[Architecture](docs/ARCHITECTURE.md) · [Decisions](docs/DECISIONS.md) · [Challenges](docs/CHALLENGES.md) ·
[Metrics](docs/METRICS.md)
