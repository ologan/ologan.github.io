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

| Domain | Canonical access | Highlights |
|---|---|---|
| **Explicit basic device ops** | `sleek.ops.{cast,copy_strided,gather_rows}` | CuTe DSL AOT device casts (`float32`/`bfloat16`/`float16`), 2-D strided copies, and `CUDAGraph`-safe row gathers. |
| **Split-K &amp; Stream-K GEMMs** | `sleek.ops.{splitk_bf16_gemm,splitk_fp8_blockwise_gemm,choose_split_k,SplitKWorkspace}`, `sleek.ops.splitk.{splitk_f16_gemm,streamk_bf16_gemm,streamk_f16_gemm}`, `sleek.splitk.splitk_reduce_scaled` | Deterministic ascending reduction or single-kernel 2-D TMA reduce-store (`2.42×–6.46×` on decode shapes up to `3,297 GB/s` on B300); Stream-K balances irregular waves (`0 B` spills, refuses `deterministic=True`); `splitk_reduce_scaled` auto-dispatches scalar or per-row `s_a`. |
| **DeepSeek FP8 blockwise &amp; MoE** | `sleek.ops.{quantize_fp8_1x128,quantize_fp8_128x128,fp8_blockwise_gemm,fp8_blockwise_grouped_gemm}` | Auto-dispatched 2-CTA `tcgen05` `1×128 × 128×128` dense (`1,491 TF/s` B300) and ragged MoE (`1,388 TF/s` B300); DSL MoE supports opt-in `grouped_gemm.online_tma_desc` (`SLK-FENCE-006` verified) and `grouped_gemm.tile_schedule="clc"` (uncapped Peled-POR). |
| **NVFP4, MXFP8 &amp; column protection** | `sleek.dsl.{BlockScaled,NVFP4,NVFP4_RNE,NVFP4_SM103,QuantPolicy,MXFP8_E4M3,MXFP4}`, `sleek.quant.{quantize_blockscaled,multi_linear_gemm,nvfp4_modelopt_linear,audit_quant_columns,compute_smooth_scales,extract_sparse_col_residual,add_sparse_col_residual,pack_w4_groupwise,w4a16_linear}` | Single-pass per-row NVFP4 quantisation (`NVFP4_RNE`, or `NVFP4`/`NVFP4_SM103` with `QuantPolicy(scale_rule="nv_rne")`), native `sm_103a` `K = 96`, batched mixed-format `multi_linear_gemm`, sparse-column residual protection (`0 B` spills, PDL, `relu2`), and W4A16 weight-only decode (`3.76×` smaller weights). |
| **State-space &amp; conv1d (`ssm`)** | `sleek.ops.{mamba2_ssd_chunk_scan,mamba2_ssd_chunk_scan_bwd,mamba2_ssd_step,gated_deltanet_chunk_scan,gated_deltaproduct_chunk_scan,GDPWorkspace}`, `sleek.ops.ssm.{causal_conv1d,causal_conv1d_extract_state}`, `sleek.ssm.{pack_state_int8,unpack_state_int8}` | Trainable &amp; servable Mamba-2 SSD (`15.27 M tok/s` prefill, `4,980 GB/s` decode, 27/27 3-way bit-exact grads), Gated DeltaNet, Gated DeltaProduct (`GDPWorkspace.slice_for`, `state_slot_ids`, `doc_state`, `state_dtype`), stateful causal depthwise conv1d (`doc_id` / `doc_slot_ids` / `state_slot_ids`), and symmetric INT8 state compression. |
| **MLA, Paged KV &amp; TMA reduce** | `sleek.ops.{MLACache,mla_paged_decode,PagedKVCache,paged_kv_decode,paged_kv_prefill,write_and_decode_paged_kv,gather_paged_kv,resolve_paged_kv_splits,paged_kv_decode_scratch_shapes,rope_and_write_paged_kv,tma_reduce_add_rows,encode_tma_2d_f32}` | Absorbed paged MLA (`3,332 GB/s` B300, `21×–85×` KV compression), FP8/INT8/asymmetric `PagedKVCache`, Split-KV decode, fused write+decode, host-RAM offload (`sleek.paged_kv`), and 1-D/2-D hardware TMA reduce-store. |
| **Device-wide algorithms** | `sleek.ops.algorithms` (`reduce`, `scan`, `select`, `partition`, `unique`, `histogram`, `radix_sort`, `batched_topk`, `segmented_radix_sort`, `gated_ema_scan`) | CPU-planned (`op.plan()`), caller-owned `Workspace`, `<= 1.10×` CUB above 64k elements, zero hidden host syncs. |

</details>

### Chunked prefill &amp; batched GQA prefill

For chunked hybrid and transformer prefill without re-allocating state or breaking `CUDAGraph` capture:

- **Stateful causal conv1d:** `sleek.ops.ssm.causal_conv1d(..., conv_state_in=..., conv_state_out=...)` accepts zero-copy input/output state buffers (`[B, K - 1, D]`, or `[K - 1, D]` when `B=1`; or `[num_slots, K - 1, D]` when paired with `doc_id` / `doc_slot_ids`). Pair with `sleek.ops.ssm.causal_conv1d_extract_state(x, conv_state=..., conv_state_in=..., kernel_size=...)`: when `T < K - 1` and `conv_state_in` is provided, it shifts `conv_state_in` left by `T` and appends `x` race-free (even when `conv_state` aliases `conv_state_in`).
- **Batched 4-D GQA prefill:** `sleek.models.attention.prefill(..., pos_dev=..., kv_layout="bhsd")` accepts 4-D `B >= 1` caches (`"bhsd"` or `"bshd"`) with lockstep `pos_dev[1]` or per-sequence `pos_dev[B]` (`CUDAGraph`-safe; requires `q_offset=0` and `window=0` when `pos_dev` is set, dispatching the portable CuTe DSL Layer-2 AOT kernel).
- **Zero-copy GDP workspace slicing:** `sleek.ops.GDPWorkspace.slice_for(batch_size, seq_len)` returns a zero-copy `GDPWorkspace` view for smaller chunk shapes with zero allocations (`CUDAGraph`-safe; requires `batch_size * nchunks_need <= self.batch_size * self.nchunks`).

## 4. Per-row NVFP4, sparse-column protection, SSMs &amp; `@kernel` broadcasting

### Per-row NVFP4 quantisation, per-row Split-K reduce &amp; batched multi-linear GEMM

- **Per-row NVFP4 activation quantisation:** Call `sleek.quant.quantize_blockscaled(x, sleek.dsl.NVFP4_RNE, scale_granularity="per_row")` directly for `cutlass_128x4` (K-major `axis=-1`). Passing `sleek.dsl.NVFP4` or `sleek.dsl.NVFP4_SM103` (`sm103_8x4x4`) requires `policy=sleek.dsl.QuantPolicy(scale_rule="nv_rne")` because standalone NVFP4 GPU kernels implement `nv_rne` (their default `nv` / `nv_ceil` rule raises `NotImplementedError`). It runs a single-pass `0 B`-spill `1×16` CuTe DSL kernel, placing per-row scales in `BlockScaledTensor.tensor_scale` (`(M,)`, `inv_tensor_scale=None`). Inspect precompilation specs via the lazy exports `sleek.quant.list_nvfp4_quant_aot_specs` and `sleek.quant.list_nvfp4_quant_per_row_aot_specs`.
- **Automatic per-row Split-K reduce:** `sleek.splitk.splitk_reduce_scaled(partials_f32, s_a, s_b, ...)` reduces `[split_k, ...]` partials in ascending order and fuses `* (sa * s_b[0])` — dispatching scalar `s_a[0]` when `s_a.numel() == 1` and per-row `s_a[row]` when `s_a.numel() > 1` (requiring `s_a.shape in ((M,), (M, 1))` and rank `>= 3` `partials_f32`).
- **Fused batched mixed-format projections (`multi_linear_gemm`):** Build a descriptor table across heterogeneous `BF16` + `MXFP8` + `NVFP4` weight segments with `desc_np, total_ctas = sleek.quant.build_multi_linear_desc(segments, rows_per_cta=64)` (or `rows_per_cta=4` for decode `multi_linear_gemv`), upload `desc_np` to GPU as `desc_gpu`, allocate scratch with `sleek.quant.multi_linear_gemm_scratch_shape(...)` when `split_k > 1`, and launch via `sleek.quant.multi_linear_gemm(x, desc_gpu, total_ctas, n_segs, ...)`.

### Massive-activation column protection (`sleek.quant`)

Audit weight quantisation outliers, compute SmoothQuant/AWQ column scales, and keep a compact coalesced FP/BF16 residual for hot columns without slowing the main quantised GEMM:

```python
from sleek.quant import (
    SparseColumnResidual,
    add_sparse_col_residual,
    audit_quant_columns,
    compute_smooth_scales,
    extract_sparse_col_residual,
)

audit = audit_quant_columns(w_ref, w_quant, act_rms=act_rms, col_err_thresh=0.2, top_k=8)
smooth = compute_smooth_scales(w_ref, act_rms, alpha=0.5)
if audit.flagged_indices.size > 0:
    res: SparseColumnResidual = extract_sparse_col_residual(
        w_ref, w_quant, audit.flagged_indices, dtype="bfloat16"
    )
    # extract_sparse_col_residual returns CPU tensors; move them to CUDA before launching:
    col_idx_gpu = res.col_indices.to("cuda")
    delta_w_gpu = res.delta_w.to("cuda")
    # After the main quantised GEMM (supports epilogue="none" or "relu2", strided output slices, PDL & CUDAGraph):
    add_sparse_col_residual(out, x, col_idx_gpu, delta_w_gpu, epilogue="none")
```

### Document-boundary &amp; slot-indexed SSMs + INT8 state compression (`sleek.ssm`)

- **Document-boundary &amp; slot-indexed updates:** Packed variable-length sequences reset cleanly at document boundaries via `doc_id` and map directly into slot pools without host copies:
  - `sleek.ssm.causal_conv1d(..., doc_id=..., doc_slot_ids=...)` and `causal_conv1d_extract_state(..., doc_id=..., doc_slot_ids=...)` index `doc_id -> slot` directly on GPU (`int32[num_docs]`; `doc_slot_ids` requires `doc_id`, and `causal_conv1d` also requires `conv_state_in` or `conv_state_out`).
  - `sleek.ssm.causal_conv1d_step(..., state_slot_ids=...)` and `causal_conv1d_l2norm_step(..., state_slot_ids=...)` update arbitrary active slots in place (`int32[B]`).
  - `sleek.ssm.gated_deltaproduct_chunk_scan(..., doc_id=..., state_slot_ids=..., doc_state=..., validate_doc_alignment=..., keep_start_gate=..., state_dtype=...)` and `gated_deltaproduct_step` / `gated_deltaproduct_step_fused` / `gated_deltaproduct_step_gated_norm` accept `state_slot_ids` and configurable `state_dtype`.
- **Symmetric INT8 recurrent state compression:** Compress 4-D `[num_slots, H_v, d_k, d_v]` FP32 or BF16 recurrent states with zero PyTorch and optional indirect `slot_ids: int32[B]` (masked OOB slots are safe no-ops):

```python
from sleek.ssm import pack_state_int8, unpack_state_int8

packed, scale = pack_state_int8(state, scale_axis="v", slot_ids=slot_ids)
# Pre-allocated state_out is required whenever slot_ids is provided:
restored = unpack_state_int8(packed, scale, state_out, scale_axis="v", slot_ids=slot_ids)
```

### `@kernel` `[M, 1]` row-input broadcasting (`sleek.dsl`)

2-D `[M, 1]` inputs now broadcast automatically across columns in `@kernel` `map`, `rows`, `cta_rows`, `cta_reduce`, and `dual_quantize` families — matching PyTorch/NumPy row-vector semantics without manual expansion or extra memory traffic.

See [PyTorch Interop](/docs/guides/pytorch-interop/) to drop these exact kernels into a PyTorch model, or [Your First Verified Kernel](/docs/guides/first-kernel/) to author your own typed `@kernel`.
