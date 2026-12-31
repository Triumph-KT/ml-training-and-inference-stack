# Key decisions

| Decision | Why | Trade-off accepted |
|---|---|---|
| Own the whole path: engine, kernel language, compilers, drivers | A speed gap can be traced to its cause only when every layer is readable; the training gap to PyTorch closed through 22 named fixes found by profiling each layer | A very large surface to maintain; every vendor path needs its own compiler work |
| One kernel language, many emitters | Write a kernel once and test it once against the reference interpreter | A portable kernel starts behind hand-tuned vendor code; tile shapes and layouts are per-device settings |
| A reference interpreter as the oracle | Every device and every optimisation can be checked for equal results | Slow; runs only in tests |
| Four NVIDIA settings kept side by side (Vulkan, CUDA, own machine code, open kernel driver) | Shows exactly which part of the vendor stack each speed depends on | Four paths to keep in agreement; the open-driver path needs a reboot into another kernel |
| Rust only, no C bindings, third-party crates pinned and pure Rust | One toolchain, cross-compilation that works, no vendor SDK needed to build | Audio and image codecs written or vetted by hand; a short approved-crate list with reasons |
| Fast numerics by default, a bit-exact switch behind it | Production speed by default, llama.cpp bit equality when verifying | Two numeric modes to test |
| CPU path bit-equal with llama.cpp as the correctness gate | An independent, widely used reference; any drift shows as a different token | The tokenizers and samplers had to be rebuilt in llama.cpp's exact order |
| Device order lists for serving and training, set by measurement | A device is promoted only after it beats Vulkan on its own machine | Slow devices (AMD for training) stay out even where they work |
| Training never hardcodes a device; it takes `TRAIN_ORDER` | A run meant to count cannot silently land on a test GPU | Test code that opens "the first GPU" must be staged on the right machine |
| Stop the multi-machine training path | Proven to the first weight sync, then measured slower than one card because of the link between sites | Single-card results only |
| Close AMD and Intel work once the point is proven | Both own drivers serve ahead of Vulkan and train, which was the aim | Intel prompt speed trails; no further tuning |
| Keep measured dead ends in the docs | A reverted change is information (four fusion experiments, below) | Longer documents |
| Update every stale number in the same merge, with date and machine | Benchmarks drift; an undated number is a claim nobody can check | More work per change |
| PyTorch, MLX and llama.cpp are references, never dependencies | Comparison is the point; nothing in the product path calls them | A separate script per reference run |
| Cap memory of every test binary | A runaway test once exhausted a laptop; now it dies alone | A cap that must be raised for real-model suites |
