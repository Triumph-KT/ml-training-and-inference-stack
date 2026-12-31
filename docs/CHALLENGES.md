# Problems faced and how they were solved

### 1. The first pretraining run was 8x slower than PyTorch
The first from-scratch run of a 29.4M-parameter language model on an RTX 3060 (2026-12-04) ran at 11,375 tokens/s;
PyTorch on the same card trained 4.8x faster eager and 8.0x faster with `torch.compile`. Profiling each layer produced a
list of 22 fixes: dense elementwise fast paths, a fuser that collapses chains between matmuls into single kernels,
flash attention with an online softmax on f16 tensor cores, a fused cross-entropy that never materialises the logits,
one multi-tensor AdamW pass (about 1,100 launches and 60 to 80 ms became 2 launches and about 3 ms), strided matmul
operands in place of transpose copies, and the whole step planned once and replayed. Result on 2026-12-05: 93,897
tokens/s against 90,901 for `torch.compile`, with 110 run records kept.

### 2. A recorded step would not replay
Recording the step once and replaying it as one submission failed because the first batch differed between steps by one
launch: the write of the learning rate, which travels as push constants. Giving the function's inputs their own device
write made every batch identical; 1,040 batches then replayed, and the card stopped idling between steps.

### 3. Decode was host-bound, not kernel-bound
On the RTX 3060, Qwen2.5-0.5B decode lagged llama.cpp. Kernels were 7.35 ms of a step, but the step took 10.2 to
10.4 ms. Per-launch timestamps showed the card waiting while the host recorded work. Fixes: attention stops at the last
visible key (39.6 to 55.5 tokens/s), compute-only barriers, overlapping independent dispatches, q, k and v stacked into
one matmul (344 launches a step down to 248), repeated batches replayed from recorded command buffers. Moving to CUDA
and to own machine code lifted decode to 254 and 202 tokens/s. llama.cpp's own CUDA build still decodes at 360.

### 4. Four attempted speed-ups made things slower
Measured, then reverted, with greedy tokens still equal to the CPU's in every variant:

| Change | Result |
|---|---|
| RMSNorm inside the next matmul | 58 to 60 tokens/s against 89 to 93; each workgroup repeated the norm's serial sum |
| Attention's split ranges merged by the last range in one launch | one workgroup merged serially: 168.7 us against 70 us for two launches |
| RMSNorm folded into the one-row matmuls by scaling the sums | 78.6 to 80.4 against 89 to 93; each row of lanes reread the input |
| Sixteen-byte loads in the q8_0 matvec | faster on one shape (182 against 150 GB/s), slower on the SwiGLU product (76.6 against 133.2 GB/s) |

### 5. A half-precision overflow on a real model
The RMS norm squared values in f16 and overflowed on a real language model's residual stream. A square now runs in f32
inside the fused kernels. It showed up on the residual stream of a real model.

### 6. Silent wrong answers in translation layers
The Direct3D 12 layer dropped texel offsets on sample instructions: a silently wrong texel, not a crash. Fixed on
2026-12-03 for every sample form, with the layer's own Wine test programs extended (compute 28 of 28, graphics 7 of 7).
A float-division sequence in the machine-code reader produced NaNs that differed in bit pattern but not in meaning; exact
operations now compare NaN-ness, not NaN bits. Narrowing f32 to f16 on x86 now keeps a NaN's payload so half-float
copies are bit exact.

### 7. A GPU stayed idle while the host recorded
On the AMD driver the GPU time of a decode step summed to 18.2 ms against Vulkan's 18.6, yet the step took 25.5 ms against
23.7: one submission a step meant the card started late. Smaller batches (24 launches) overlap recording and execution
and lead Vulkan in every column (2026-12-09).

### 8. Races found by running tests in parallel
A scratch directory shared by parallel SPIR-V compiles raced (fixed with a unique directory per compile) and a Metal
scatter-rank kernel raced (fixed 2026-12-10). A GPU race in the SYCL layer's tests under four test threads is recorded
in the docs and remains open.

### 9. Merging parallel branches
Merging the training, runtime and compute branches on 2026-12-02 produced a run of compile
errors: duplicated module lines, ambiguous integers, a duplicated Apple f64 block. They were closed commit by commit and
the integration run recorded 1,414 passing tests across 132 targets.

### 10. A distributed run that lost to one card
The two-machine path (an RTX 3060 plus an M1 Pro, two sites joined by a VPN) trained correctly to its first weight sync.
The link made it slower than the RTX 3060 alone, so the path was stopped and the effort moved to single-card speed.

### 11. A test that opened the wrong GPU
A test that opens "the first GPU" finds the laptop's integrated card on the laptop, so a benchmark can run on the wrong
device. Runs that count are staged on the intended machine, and training programs take their device from the order
list.

### 12. Runaway test binaries
One test run exhausted a laptop's memory. Every test, bench and example binary now runs in a systemd scope capped at half
of physical memory, with the cap adjustable for the real-model suites.
