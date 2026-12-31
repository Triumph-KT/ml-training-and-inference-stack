# Architecture

```mermaid
flowchart TB
  subgraph Contracts
    CORE[Core: IR, dtypes, package format, reference interpreter, Executor / Device / Collective traits]
  end
  subgraph Engines
    TRAIN[Train: autodiff, learners, LoRA, fine-tune, distributed]
    RT[Runtime: GGUF inference, server, speech / audio / video engines]
    WEB[Web: WebGL 2 build]
  end
  subgraph Compute
    KL[Kernel language and compilers]
    EMIT[Emitters: SPIR-V, PTX, SASS, AMD, Intel Gen9, Metal, x86-64, AArch64]
    DRV[Own GPU drivers: NVIDIA, AMD, Intel, Apple]
    API[API layers: CUDA, Vulkan, OpenCL, D3D12, Metal, OpenGL, WebGPU, SYCL]
  end
  TRAIN & RT & WEB --> CORE
  TRAIN & RT --> KL
  KL --> EMIT
  EMIT --> VK[Vendor Vulkan driver]
  EMIT --> CU[Vendor CUDA driver]
  EMIT --> DRV
  DRV --> HW[(GPU)]
  VK & CU --> HW
  API --> KL
  REF[Reference interpreter and CPU executor] -. checks every device .-> EMIT
  LLAMA[llama.cpp / MLX / PyTorch / ONNX Runtime] -. measured against .-> RT & TRAIN
```

| Part | Design |
|---|---|
| Contracts | One crate of about 13,600 lines holds the graph IR, dtypes, the model package format, a reference interpreter that serves as the oracle, and three traits (`Executor`, `Device`, `Collective`). Training, inference and every device depend on it and on nothing above it |
| Kernel language | Every GPU kernel is written once (84 kernel files, about 7,300 lines). Emitters turn it into SPIR-V, PTX, NVIDIA SASS, AMD, Intel and Metal code and into x86-64 and AArch64 for the CPU backend. A kernel library is not duplicated per vendor |
| Four NVIDIA settings | `vulkan` (own compiler to SPIR-V, vendor driver to machine code), `cuda` (own compiler to PTX, vendor `ptxas`), `sass` (own compiler all the way to SM86 machine code, vendor driver only loads it), `nouveau` (same machine code, own userspace driver over the open kernel driver; only firmware from the vendor). Same engine and kernels in each; results are compared token for token |
| Device order | `auto` walks an ordered list per purpose: serving order and training order are separate lists, and a device joins a list only after it measures faster than Vulkan on its machine. Training programs take their device from the order and never hardcode one |
| Runtime | Model loader for GGUF, a tokenizer family written by hand (byte-level BPE, SentencePiece, Qwen and Llama pre-tokenizers, no regex crate), sampling in llama.cpp's order, an executor that keeps launch plans by fingerprint, and a server with OpenAI-style routes |
| Numerics | Default numerics are fast; a `GgmlCompatible` setting follows llama.cpp bit for bit for reference checks |
| Train | Reverse-mode autodiff over the shared IR, a graph fuser that collapses chains between matmuls into single kernels, flash attention forward and backward, a fused cross-entropy, a one-pass multi-tensor AdamW, and the step recorded once and replayed as one submission |
| Own drivers | NVIDIA SM86 (run on an RTX 3060), AMD RDNA2 (an integrated laptop GPU), Intel Gen9 (UHD 630), Apple. Each talks to the render node with `open`, `ioctl` and `mmap` from Rust declarations; no C is compiled |
| API layers | Eight translation layers that load as the real library names (`libcuda`, a Vulkan ICD, `d3d12.dll` under Wine, and so on), each tested against that API's public conformance suite or the vendor's own sample programs |
| Browser | A workspace member that runs the engine on WebGL 2 |
| Research | A reasoning-as-graph-edits engine scaffolded on the same contracts, with models trained on it; reported only as a consumer of the stack, not as a result |

## Testing shape
- Every device is checked against the reference interpreter; GPU results are compared with the CPU executor, and
  greedy decode tokens must equal the CPU's.
- CPU inference is checked against llama.cpp: tokenizer strings, greedy completions and perplexity.
- Numeric routines are checked against independent references (a correctly rounded oracle, ONNX Runtime fixtures,
  PyTorch and MLX for training and Apple results).
- A memory-capped runner wraps every test binary: each runs in its own scope capped at half of physical memory, so a
  runaway test dies alone.
- The documentation rule: a change that makes a number stale updates that number, with date and machine, in the same
  merge.

## Branches
The five layers were built on parallel branches (core ABI, compute, runtime, training, CI; 34, 76, 115, 76 and 82
commits). They were merged into one trunk on 2026-12-02; the compute, driver and API crates then passed 1,414 tests
across 132 test targets (12 ignored, 0 failed).
