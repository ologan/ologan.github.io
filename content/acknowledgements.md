---
title: "Acknowledgements"
description: "The open-source projects, kernel libraries, standards, and research that Ologan and Sleek build on and learn from."
---

Software at the GPU kernel and runtime layer never starts from zero. **Sleek** builds directly on open specifications,
compilers, interop standards, and years of open kernel engineering published by the broader NVIDIA, systems, and ML
research communities. We gratefully acknowledge the projects and teams below.

## Core GPU &amp; kernel ecosystem

### NVIDIA CUDA, PTX &amp; CUTLASS / CuTe DSL

Sleek exists because [NVIDIA CUTLASS and CuTe DSL](https://github.com/NVIDIA/cutlass) exposed the full Blackwell
machine in Python &mdash; from TMA descriptors and warp-group specialisation to `tcgen05` tensor memory and block-scaled
FP8/FP4 instructions &mdash; backed by a JIT compiler and open reference examples. CuTe DSL is Sleek's kernel
compilation back end: every kernel Sleek generates is an ordinary, readable CuTe DSL module. Equally foundational is
the [NVIDIA PTX ISA specification](https://docs.nvidia.com/cuda/parallel-thread-execution/), whose memory consistency
and asynchronous proxy contracts form the basis of the synchronisation rules checked by `sleek-ptx`.

### Dao Lab &mdash; FlashAttention, QuACK, SonicMoE &amp; CODA

The open kernel work from **Dao Lab** has shaped both how modern Blackwell kernels are structured and the bar they are
measured against:

- **[FlashAttention](https://github.com/Dao-AILab/flash-attention):** FlashAttention established the algorithmic and
  systems foundation for IO-aware attention on NVIDIA GPUs, and FlashAttention-4 serves as our primary speed and
  correctness benchmark reference on Blackwell.
- **[QuACK](https://github.com/Dao-AILab/quack):** A direct demonstration of how far CuTe DSL can be pushed across
  GEMM epilogues, quantised stores, norms, softmax, and reductions on Hopper, Blackwell, and RTX 50 cards. QuACK's
  architecture, epilogue front end, and attention to numerical precision and barrier checking informed how we think
  about maintainable CuTe DSL code.
- **[SonicMoE](https://github.com/Dao-AILab/sonic-moe):** IO- and tile-aware Mixture-of-Experts kernels on Hopper and
  Blackwell that set a clear reference for grouped GEMM shapes and scheduling on modern hardware.
- **[CODA](https://github.com/open-lm-engine/coda-kernels)** (*Rewriting Transformer Blocks as GEMM-Epilogue Programs*,
  [arXiv:2605.19269](https://arxiv.org/abs/2605.19269)): Formulating surrounding Transformer operations as composable
  GEMM-plus-epilogue programs directly reinforces the principle behind Sleek's typed kernel generator &mdash; keeping
  data on-chip while separating mathematical intent from low-level hardware scheduling.

### PyTorch

[PyTorch](https://pytorch.org/) is the standard that almost the entire ML ecosystem builds around: autograd,
distributed training, thousands of operators, and model libraries. Sleek does not attempt to replace it. Instead,
Sleek's runtime adopts PyTorch's familiar tensor semantics (`shape`, `stride()`, `dtype`, views, `copy_`, `to`,
`fill_`) so engineers moving between the two do not have to relearn basic conventions, and exchanges GPU buffers with
PyTorch at zero copy via DLPack so teams can use both side by side.

## Interoperability, runtime &amp; packaging foundations

### DLPack

[DLPack](https://github.com/dmlc/dlpack) is the open in-memory tensor exchange standard that lets Sleek stay minimal.
Because both `__dlpack__` and `sleek.from_dlpack` speak the same protocol, a `torch.Tensor`, a NumPy array, a CuTe DSL
kernel, and a Sleek tensor can share GPU or host memory with zero copies and without `sleek` ever importing `torch`.

### Apache TVM-FFI

[Apache TVM-FFI](https://github.com/apache/tvm-ffi) provides the framework-agnostic ABI (`--enable-tvm-ffi`) that
Sleek uses to call compiled CuTe DSL kernels cleanly from Python on Sleek's current CUDA stream, keeping kernel
compilation decoupled from any specific ML framework.

### NumPy

[NumPy](https://numpy.org/) serves two critical roles in Sleek: it backs CPU tensor storage with a familiar host array
interface, and it runs the independent numerical reference oracle against which Sleek checks GPU kernel outputs when
producing verification records.

### Hugging Face `safetensors` &amp; open models

[Hugging Face `safetensors`](https://github.com/huggingface/safetensors) defined a clean, safe, zero-pickle flat
tensor layout that `sleek.io` reads and writes directly into device memory with full header validation. Open reference
models such as SmolLM2 also give us compact, reproducible end-to-end inference workloads for testing the runtime without
external framework dependencies.

### Rust, PyO3, Maturin &amp; uv

Sleek's native runtime (`sleek._native`) is written in [Rust](https://www.rust-lang.org/) using
[PyO3](https://pyo3.rs/) and packaged with [Maturin](https://www.maturin.rs/) into a 3.15 MB `0.1.0` `abi3` wheel that loads
`libcuda.so.1` dynamically at run time &mdash; requiring no CUDA toolkit to build or install.
[uv](https://docs.astral.sh/uv/) makes multi-package development environments and wheel testing fast and reproducible.

## Research &amp; benchmarking methodology

### Hazy Research / ThunderKittens

The systems write-ups and open kernels from [Hazy Research's ThunderKittens](https://github.com/HazyResearch/ThunderKittens)
contributed practical lessons on Blackwell memory-model reasoning, warp-group scheduling, and honest benchmarking
protocols for power- and thermal-limited data-centre GPUs such as the B200.

---

<p style="color: var(--color-text-muted); font-size: 0.9rem;">
  Ologan and Sleek are independent software efforts and are not affiliated with, sponsored by, or endorsed by the
  organisations or projects listed above. If a paper, project, or individual report contributed to Sleek and should be
  credited here, please let us know at <a href="mailto:hello@ologan.com">hello@ologan.com</a>.
</p>
