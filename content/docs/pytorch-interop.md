---
title: "PyTorch Interop"
navTitle: "PyTorch Interop"
description: "Use verified Sleek Blackwell kernels inside PyTorch via zero-copy DLPack and sleek.torch custom ops, CUDAGraph-safe AdamW, stream routing, and TorchInductor integration."
url: "/docs/guides/pytorch-interop/"
group: "start"
weight: 17
---

<div class="zone-row">{{< zone "gpu" "Local RTX 50 · $0.00" >}} {{< zone "remote" "B200 / B300 · Zero Copy" >}}</div>

You do not need to leave PyTorch to benefit from Sleek. Core `sleek` never imports `torch`, whilst the optional **`sleek.torch`** bridge registers Sleek's Blackwell CuTe DSL AOT kernels as native `torch.library.custom_op` operators that participate cleanly in `loss.backward()`, `torch.compile(fullgraph=True)`, and `torch.cuda.CUDAGraph`.

## 1. Drop-in Blackwell ops (`sleek.torch`)

Swap a single line in your existing PyTorch `nn.Module` &mdash; inputs and outputs remain ordinary CUDA `torch.Tensor`s on PyTorch's active stream:

```python
import torch
import sleek.torch as st

# Differentiable Blackwell attention (BlockMask, score_mod, zero-copy 5-D score_bias + dBias)
out = st.attention(q, k, v, causal=True)

# Differentiable Mamba-2 SSD fwd + bwd (3-way bit-exact RTX 50 / B200 / B300)
y = st.mamba2_ssd_chunk_scan(x, dt, A, B_ssm, C_ssm, chunk_size=64, D=D, z=z)
y.sum().backward()

# Fused chunked linear + cross-entropy (-82.5% VRAM at V=128K), SwiGLU, and RMSNorm
loss = st.linear_cross_entropy(hidden, lm_head.weight, targets)
h = st.rms_norm(x, weight, eps=1e-5)
```

## 2. Zero-copy DLPack bridge &amp; stream safety

Exchange GPU buffers directly between PyTorch and core `sleek` with zero copies and automatic autograd protection:

```python
import torch
import sleek
from sleek.ptx import resolve_stream

t = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)

# PyTorch requires .detach() before __dlpack__(); pass readonly=True to block in-place mutation
s = sleek.from_dlpack(t.detach(), readonly=True)
assert s.data_ptr() == t.data_ptr() and s.is_readonly

# Inside custom wrappers, resolve_stream() reads PyTorch's active CUDA stream without hard-syncing
stream = resolve_stream(ref=t)

# Hand a Sleek CUDA tensor back to PyTorch at zero copy
back = torch.from_dlpack(sleek.zeros((1024, 1024), dtype=sleek.bfloat16, device="cuda"))
```

- **Read-only guard:** `sleek.from_dlpack(obj)` honours producer `DLPACK_FLAG_BITMASK_READ_ONLY` flags and accepts `readonly=True` to block in-place writes. Because PyTorch's `__dlpack__()` rejects tensors with `requires_grad=True` (`BufferError`), export via `sleek.from_dlpack(t.detach(), readonly=True)` to prevent silent PyTorch autograd version-counter corruption (omit `readonly=True` only when intentionally mutating a writable buffer).
- **Stream &amp; capture discipline:** Every `sleek.torch` op resolves PyTorch's active `torch.cuda.current_stream()` automatically (including during `torch.cuda.CUDAGraph` capture) and keeps zero host syncs on the hot path. Helper conversions `st.to_sleek_tensor(t)` and `st.from_sleek_tensor(s)` preserve device and dtype cleanly.

## 3. `CUDAGraph`-capturable `sleek.torch.AdamW` &amp; custom `@kernel` wrapping

Replace PyTorch's optimiser with Sleek's zero-sync Blackwell `AdamW` (supporting masterless BF16 stochastic rounding with hardware `cvt.rs.bf16x2.f32` on B200/B300, or standard FP32 master weights), or wrap any custom `@kernel` as a differentiable PyTorch op:

```python
import sleek.torch as st

opt = st.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, stochastic_rounding=True)

# Wrap any @sleek.dsl.kernel or CompiledKernel as a torch.library.custom_op
my_op = st.wrap_kernel(compiled_kernel)
```

## 4. Verifying parity against PyTorch references

To audit a Sleek kernel against a PyTorch reference with ULP, rel-L2, bitwise, and NaN/Inf accounting, pass host/NumPy or Sleek tensors to `sleek.check.check(...)` (see [Forensics &amp; Benchmarking](/docs/guides/forensics-and-bench/)):

```python
import sleek

rep = sleek.check.check(
    sleek_out.cpu(),
    torch_ref.detach().cpu().view(torch.uint16).numpy(),
    tol=sleek.check.ulp(2),
    dtype=sleek.bfloat16,
)
assert rep.passed
```

<details>
<summary>Full <code>sleek.torch</code> operator, graph &amp; Inductor catalogue</summary>

- **Attention &amp; KV:** `attention` (BF16 fwd+bwd, FP8 `E4M3` fwd, `BlockMask`, `score_mod`, `score_bias`+`dBias`, `key_mask`, `doc_id`, paged decode), `PagedKVCache`, `create_block_mask`, `causal_block_mask`, `prefix_lm_block_mask`, `sliding_window_block_mask`, `document_block_mask`.
- **Sequence &amp; SSM (differentiable):** `mamba2_ssd_chunk_scan` (+ `mamba2_ssd_step`, `SSDWorkspace`, `SSDBwdWorkspace`), `causal_conv1d` (+ `causal_conv1d_step`, `Conv1dBwdWorkspace`), `gated_ema_scan` (+ `gated_ema_step`, `EMABwdWorkspace`).
- **GEMM, quantisation &amp; MLA:** `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm` (differentiable), `quantize_fp8_1x128`, `quantize_fp8_128x128`, `splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm` (+ `SplitKWorkspace`, `choose_split_k`), `mla_paged_decode` (+ `MLACache`), `pack_w4_groupwise`, `w4a16_linear`, `tma_reduce_add_rows`.
- **Fused training ops &amp; optimiser:** `rms_norm`, `add_rms_norm`, `swiglu`, `cross_entropy`, `linear_cross_entropy`, `AdamW`, `wrap_kernel`.
- **Determinism, graphs &amp; TorchInductor:** `enable_batch_invariance()` (0-bit exact `M=1 == M=16` invariance), `ParameterizedGraphModule` / `parameterized_graph` (dynamic-shape single-graph `nn.Module` wrapper), and `SleekInductorPass` / `install_inductor_pass()` (official TorchInductor `post_grad_custom_post_pass`).

</details>

Ready to try a completely torch-free training step? Continue to [Static-Slab Autograd vs. PyTorch](/docs/guides/autograd/) or [Ops &amp; Kernels](/docs/guides/ops-and-kernels/).
