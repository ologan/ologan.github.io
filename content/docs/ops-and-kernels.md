---
title: "Ops & Kernels"
navTitle: "Ops & Kernels"
description: "Unified sleek.kernel front door, BF16 and FP8 FlashAttention-4, Split-K and Stream-K GEMMs, FP8/NVFP4 block-scaled ops, Mamba-2 SSD/GDN/GDP, MLA, and explicit CuTe DSL AOT device ops."
url: "/docs/guides/ops-and-kernels/"
group: "core"
weight: 22
---

<div class="zone-row">{{< zone "cpu" "Plan & AOT compile: Local CPU ($0.00)" >}} {{< zone "gpu" "RTX 50 (sm_120a)" >}} {{< zone "remote" "B200 / B300 (sm_100f / sm_103f)" >}}</div>

Sleek separates explicit kernel dispatch into three clean entry points: **`sleek.kernel(...)`** for verified catalogue and custom `@kernel` programs, **`sleek.attention(...)`** for FlashAttention-4-class Blackwell attention, and **`sleek.ops`** for zero-spill CuTe DSL AOT primitive libraries. Every op compiles offline with `0 B` local-memory stack spills, checks synchronisation with `sleek-ptx`, and never imports PyTorch.

## 1. Unified `sleek.kernel(...)` front door

Look up any shipped Blackwell kernel, inspect its target-independent math hash on CPU, and prepare a zero-overhead launch handle:

```python
import sleek

# Inspect plans purely on CPU ($0.00, no GPU required)
k120 = sleek.kernel("bf16_gemm", target="sm_120a")
k100 = sleek.kernel("bf16_gemm", target="sm_100f")
assert k120.plan().numeric_hash() == k100.plan().numeric_hash()

# On a Blackwell GPU, bind arguments once for zero-overhead CUDA Graph replay
launch = k120.prepare(a=a, b=b, c=c)
launch()
```

For your own `@kernel` or `AttentionVariant`, call `fn = sleek.compile(spec)` (or `sleek.kernel.compile(spec)`). The returned `CompiledKernel` or `CompiledAttention` caches its `.so` binary by content hash and accepts both `sleek.Tensor` and CUDA `torch.Tensor` inputs directly.

## 2. Unified Blackwell attention (`sleek.attention`)

`sleek.attention` covers BF16 forward and deterministic backward (`D = 64 / 128 / 256`), FlexAttention-style `BlockMask` and symbolic `score_mod`, zero-copy 5-D `score_bias` + fused FP32 `dBias`, `PagedKVCache` decode, and Blackwell FP8 (`E4M3`) forward with causal V-scale leak protection (`bf16_diagonal_band=True`):

```python
import sleek
from sleek.dsl import prefix_lm_block_mask

# BF16 causal GQA with optional PDL & persistent scheduling
out, lse = sleek.attention(q, k, v, causal=True, pdl=True, return_lse=True)

# Sparse Prefix-LM + logit softcapping via CSR BlockMask
bm = prefix_lm_block_mask(256, 2048, batch=2, heads=8, q_block_size=128, kv_block_size=128)
out_sparse = sleek.attention(q, k, v, block_mask=bm, softcap=30.0)

# FP8 (E4M3) causal forward with exact 0-bit diagonal isolation
out_fp8 = sleek.attention(
    q_fp8, k_fp8, v_fp8,
    precision="fp8",
    q_scale=qs, k_scale=ks, v_scale=vs,
    causal=True,
    bf16_diagonal_band=True,
    v_bf16=v_bf16,
)
```

## 3. Explicit Blackwell ops (`sleek.ops`)

`sleek.ops` is a lazy, stdlib-only L3 umbrella over Sleek's CuTe DSL AOT primitive families plus explicit basic device operations (so `sleek.Tensor` never hides slow implicit conversions behind `NoKernelError`):

```python
import sleek
from sleek import ops

# Explicit basic device ops (CuTe DSL AOT, CUDAGraph-safe)
x_bf16 = ops.cast(x_f32, sleek.bfloat16)
x_contig = ops.copy_strided(x_strided_2d)
rows = ops.gather_rows(table_2d, ops.algorithms.Bounded(row_indices, row_count))

# Decode Split-K BF16 GEMM (deterministic or single-kernel 2-D hardware TMA reduce-store)
sk = ops.choose_split_k(8, 1024, 16384, precision="bf16")
ws = ops.SplitKWorkspace.allocate(8, 1024, sk, ref=a)
c_det = ops.splitk_bf16_gemm(a, b, split_k=sk, mode="deterministic", workspace=ws)
c_tma = ops.splitk_bf16_gemm(a, b, split_k=sk, mode="tma_reduce")

# Load-balanced Stream-K GEMM (0 B spills across sm_120a / sm_100f / sm_103f; refuses deterministic=True)
c_sk = ops.splitk.streamk_bf16_gemm(a, b)
```

<details>
<summary>Complete <code>sleek.ops</code> family catalogue (FP8, NVFP4, MoE, SSM, MLA &amp; CUB algorithms)</summary>

Access every sub-family as a lazy attribute on `sleek.ops` (`from sleek import ops`, then `ops.splitk.streamk_bf16_gemm(...)`, `ops.ssm.causal_conv1d(...)`, or `ops.algorithms.radix_sort(...)`) rather than via submodule `import sleek.ops.<family>`.

| Domain | Canonical access (`from sleek import ops`) | Highlights |
|---|---|---|
| **Explicit basic device ops** | `sleek.ops.{cast,copy_strided,gather_rows}` | CuTe DSL AOT device casts (`float32`/`bfloat16`/`float16`), 2-D strided copies, and `CUDAGraph`-safe row gathers. |
| **Split-K &amp; Stream-K GEMMs** | `sleek.ops.{splitk_bf16_gemm,splitk_fp8_blockwise_gemm,choose_split_k,SplitKWorkspace}`, `sleek.ops.splitk.{splitk_f16_gemm,streamk_bf16_gemm,streamk_f16_gemm}` | Deterministic ascending reduction or single-kernel 2-D TMA reduce-store (`2.42×–6.46×` on decode shapes up to `3,297 GB/s` on B300); Stream-K balances irregular waves (`0 B` spills, refuses `deterministic=True`). |
| **DeepSeek FP8 blockwise &amp; MoE** | `sleek.ops.{quantize_fp8_1x128,quantize_fp8_128x128,fp8_blockwise_gemm,fp8_blockwise_grouped_gemm}` | Auto-dispatched 2-CTA `tcgen05` `1×128 × 128×128` dense (`1,491 TF/s` B300) and ragged MoE (`1,388 TF/s` B300); DSL MoE supports opt-in `grouped_gemm.online_tma_desc` (`SLK-FENCE-006` verified) and `grouped_gemm.tile_schedule="clc"` (uncapped Peled-POR). |
| **NVFP4 &amp; MXFP8 block-scaled** | `sleek.dsl.{BlockScaled,NVFP4,NVFP4_SM103,MXFP8_E4M3,MXFP4}`, `sleek.quant.{nvfp4_modelopt_linear,pack_w4_groupwise,w4a16_linear}` | Native Blackwell Ultra `sm_103a` `K = 96` (`NVFP4_SM103`), OCP `MXFP8`/`MXFP4`, ModelOpt NVFP4, and W4A16 weight-only decode (`3.76×` smaller weights). |
| **State-space &amp; conv1d (`ssm`)** | `sleek.ops.{mamba2_ssd_chunk_scan,mamba2_ssd_chunk_scan_bwd,mamba2_ssd_step,gated_deltanet_chunk_scan,gated_deltaproduct_chunk_scan,GDPWorkspace}`, `sleek.ops.ssm.{causal_conv1d,causal_conv1d_extract_state}` | Trainable &amp; servable Mamba-2 SSD (`15.27 M tok/s` prefill, `4,980 GB/s` decode, 27/27 3-way bit-exact grads), Gated DeltaNet, Gated DeltaProduct (`GDPWorkspace.slice_for`), and stateful causal depthwise conv1d (`K ∈ {2,3,4}`). |
| **MLA, Paged KV &amp; TMA reduce** | `sleek.ops.{MLACache,mla_paged_decode,PagedKVCache,tma_reduce_add_rows,encode_tma_2d_f32}` | Absorbed paged MLA (`3,332 GB/s` B300, `21×–85×` KV compression), copy-on-write SHA-256 `PagedKVCache`, and 1-D/2-D hardware TMA reduce-store. |
| **Device-wide algorithms** | `sleek.ops.algorithms` (`reduce`, `scan`, `select`, `partition`, `unique`, `histogram`, `radix_sort`, `batched_topk`, `segmented_radix_sort`, `gated_ema_scan`) | CPU-planned (`op.plan()`), caller-owned `Workspace`, `<= 1.10×` CUB above 64k elements, zero hidden host syncs. |

</details>

### Chunked prefill &amp; batched GQA prefill

For chunked hybrid and transformer prefill without re-allocating state or breaking `CUDAGraph` capture:

- **Stateful causal conv1d:** `sleek.ops.ssm.causal_conv1d(..., conv_state_in=..., conv_state_out=...)` accepts zero-copy input/output state buffers (`[B, K - 1, D]`, or `[K - 1, D]` when `B=1`; disallowed with `doc_id`). Pair with `sleek.ops.ssm.causal_conv1d_extract_state(x, conv_state=..., conv_state_in=..., kernel_size=...)`: when `T < K - 1` and `conv_state_in` is provided, it shifts `conv_state_in` left by `T` and appends `x` race-free (even when `conv_state` aliases `conv_state_in`).
- **Batched 4-D GQA prefill:** `sleek.models.attention.prefill(..., pos_dev=..., kv_layout="bhsd")` accepts 4-D `B >= 1` caches (`"bhsd"` or `"bshd"`) with lockstep `pos_dev[1]` or per-sequence `pos_dev[B]` (`CUDAGraph`-safe; requires `q_offset=0` and `window=0` when `pos_dev` is set, dispatching the portable CuTe DSL Layer-2 AOT kernel).
- **Zero-copy GDP workspace slicing:** `sleek.ops.GDPWorkspace.slice_for(batch_size, seq_len)` returns a zero-copy `GDPWorkspace` view for smaller chunk shapes with zero allocations (`CUDAGraph`-safe; requires `batch_size * nchunks_need <= self.batch_size * self.nchunks`).

See [PyTorch Interop](/docs/guides/pytorch-interop/) to drop these exact kernels into a PyTorch model, or [Your First Verified Kernel](/docs/guides/first-kernel/) to author your own typed `@kernel`.
