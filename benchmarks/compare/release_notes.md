## What's in this update: a CUDA backend for turbo.cpp

turbo.cpp started as a CPU engine (C++20, AVX2, OpenMP). This update runs the same models on NVIDIA GPUs,
with hand-written CUDA kernels, built in seven milestones:

1. **Build + bandwidth baseline**: optional CUDA build and a memory-bandwidth benchmark (the ceiling every kernel is measured against).
2. **Ops refactor**: all compute behind device-dispatched ops with reusable buffers; CPU output stayed bit-identical.
3. **GPU memory + kernels**: weights, KV cache and activations on the GPU; a CUDA kernel for every op, each tested against the CPU.
4. **Fast decode**: int8 `dp4a` matrix-vector kernels that stream quantized weights at ~91% of the GPU's DRAM peak.
5. **Fast prefill**: FP16 tensor-core GEMM (cuBLAS) for prompts and a tiled flash-attention kernel.
6. **Long context**: flash-decoding, an FP16 KV cache and fused kernels; decode at 4k context became 2× faster.
7. **Offload + sampling**: run part of a model on the CPU (`-ngl N`) when it does not fit in VRAM; top-k sampling on the GPU.

Correctness: GPU logits are checked against an exact reference (top-1 agreement 39/39 on Llama-3.2-3B, closer than the
CPU path), 101 unit tests, and `compute-sanitizer` clean (memcheck, racecheck, synccheck, initcheck).
