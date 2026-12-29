# Specialized Blackwell Modules & Zero-Copy PyTorch Interop Reference

Companion module catalog for `sleek-kernels/SKILL.md`.

---

## 1. CuTe-AOT & Blackwell Kernel Modules (`0 B` Spills, `CUDAGraph`-Safe, `SLEEK_AOT_OFFLINE=1` Ready)

- **`sleek.ops` (L3 umbrella):** Re-exports all 27 promoted Blackwell primitives (`PagedKVCache`, `MLACache`, `mla_paged_decode`, `mamba2_ssd_*`, `gated_deltanet_*`, `gated_deltaproduct_*`, `splitk_*`, `fp8_blockwise_*`, `quantize_fp8_*`, `tma_reduce_add_rows`, `encode_tma_2d_f32`) and subpackages (`ssm`, `splitk`, `blockwise_fp8`, `tma_reduce`, `mla`, `paged_kv`, `algorithms`), plus explicit CuTe DSL AOT `cast`, `copy_strided`, and `gather_rows`.
- **`sleek.ssm`:**
  - Differentiable Mamba-2 SSD (`mamba2_ssd_chunk_scan`, `mamba2_ssd_chunk_scan_bwd`, `mamba2_ssd_step`, `SSDWorkspace`, `SSDBwdWorkspace`).
  - Gated DeltaNet (`gated_deltanet_chunk_scan`, `gated_deltanet_chunk_scan_bwd`, `gated_deltanet_step`, `GDNWorkspace`, `GDNBwdWorkspace`).
  - Gated DeltaProduct (`gated_deltaproduct_chunk_scan`, `gated_deltaproduct_chunk_scan_bwd`, `gated_deltaproduct_step`, `GDPWorkspace`, `GDPBwdWorkspace`, `n_h` Householder updates, `save_intermediates`).
  - `doc_id` isolation across SSD/GDN/GDP, plus causal depthwise 1-D conv (`causal_conv1d`, `causal_conv1d_bwd`, `causal_conv1d_step`, `Conv1dBwdWorkspace`, `K in {2, 3, 4}`, fused SiLU, `doc_id` resets).
- **`sleek.quant`:**
  - Declarative `BlockScaled` (`BlockScaledTensor`, `QuantPolicy`, `quantize_blockscaled`), ModelOpt NVFP4 (`nvfp4_modelopt_linear`, `nvfp4_modelopt_dequant_bf16`, `pack_nvfp4_modelopt_np`, `dequantize_nvfp4_modelopt_np`).
  - OCP MXFP8 (`mxfp8_linear_infer`, `mxfp8_dequant_bf16`, `pack_mxfp8_np`, `dequantize_mxfp8_np`).
  - W4A16 decode (`pack_w4_groupwise`, `w4a16_linear`), `NF4_CODEBOOK`, BF16-SR (`supports_hw_bf16_sr`, `sr_f32_to_bf16_u16_np`), and `lowbias32` PRNG primitives.
- **`sleek.splitk`:**
  - Blackwell Split-K & Stream-K GEMMs (`splitk_bf16_gemm`, `splitk_f16_gemm`, `splitk_fp8_blockwise_gemm`, `SplitKWorkspace`, `choose_split_k`, `mode="deterministic"` & single-kernel 2-D TMA reduce-store `mode="tma_reduce"`, deterministic `batch_invariant=True`, plus `streamk_bf16_gemm` / `streamk_f16_gemm`).
- **`sleek.mla`:** `MLACache` and `mla_paged_decode` for DeepSeek-style absorbed paged Multi-Head Latent Attention decode.
- **`sleek.blockwise_fp8`:** `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, and `fp8_blockwise_grouped_gemm` (auto-dispatched 2-CTA `tcgen05` on B200/B300, warp-MMA on `sm_120a`).
- **`sleek.tma_reduce`:** `tma_reduce_add_rows` and `encode_tma_2d_f32` for hardware 1-D/2-D TMA `cp.reduce.async.bulk.*.add` reductions.
- **`sleek.attention` FP8 `E4M3` & GPU Dynamic CSR `BlockMask`:** FP8 `E4M3` FA4 forward with causal scale-leak guard (`bf16_diagonal_band=True`), deterministic `D=64/128/256` attention backward across `sm_120a`/`sm_100f`/`sm_103f`, and zero-host-sync GPU CSR `BlockMask` construction (`sleek.dsl.block_mask.{allocate_document_block_mask_gpu, build_document_block_mask_gpu}` with `doc_id < 0` padding).
- **Schedule synthesis & next-gen targets:**
  - Sleek's built-in proof-carrying e-graph pass simplifies symbolic `score_mod` expressions and `StepGraph`s with rewrite proofs shown in `sleek.explain(...)`.
  - `sleek.dsl.synthesize` / `sleek synthesize <target-kernel> --target sm_100f --compile` prunes resource budgets, runs uncapped Peled-POR BFS, enforces CPU `0 B` spills + `fence_lint=PASS`, deduplicates PTX, and records `[synthesised]` provenance.
  - Inspect empirical compile-only Vera Rubin (`sm_107a`/`sm_107f`, `576`-col `.exclusive` TMEM) and Thor (`sm_110a`/`sm_110f`) capabilities via `sleek.dsl.arch.capability_matrix(include_nextgen=True)`.

---

## 2. Optional Zero-Copy PyTorch Interop (`sleek.torch`)

Integrate Sleek kernels inside existing PyTorch models without copying tensors:
- Pass CUDA `torch.Tensor`s directly into any `sleek.compile(...)` callable (stream-aware via `torch.cuda.current_stream()`), or convert explicitly with `sleek.from_dlpack(t)`.
- `sleek.from_dlpack(t)` marks PyTorch tensors with `requires_grad=True` read-only by default so in-place writes cannot silently bypass PyTorch's autograd version counter (pass `readonly=False` only when intentionally mutating a writable buffer; producer-read-only buffers still refuse).
- **Zero-copy Blackwell drop-ins (`pip install ologan-sleek` alone, `torch.compile(fullgraph=True)` + `CUDAGraph` safe):**
  - Differentiable `mamba2_ssd_chunk_scan`, `mamba2_ssd_step`, `causal_conv1d`, `causal_conv1d_step`, `gated_ema_scan`, `gated_ema_step`.
  - `mla_paged_decode` / `MLACache`, `splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm`.
  - `quantize_fp8_{1x128,128x128}`, differentiable `fp8_blockwise_gemm` & `fp8_blockwise_grouped_gemm`.
  - `pack_w4_groupwise` / `w4a16_linear`, `tma_reduce_add_rows`, `linear_cross_entropy`, and masterless BF16-SR `AdamW`.
- **FlexAttention, fused ops, batch-invariance & Inductor integration:**
  - `sleek.torch.attention(...)` (BF16 fwd + deterministic `D=64/128/256` bwd across `sm_120a`/`sm_121a`/`sm_100f`/`sm_103f`, FP8 `E4M3` fwd, fused FP32 L2 `dBias`, unified `PagedKVCache`).
  - Fused `sleek.torch.{rms_norm, add_rms_norm, swiglu, cross_entropy}`, `sleek.torch.wrap_kernel(..., outputs=..., backward=...)`, `sleek.torch.enable_batch_invariance()`, `sleek.torch.ParameterizedGraphModule`, and `sleek.torch.SleekInductorPass`.
- **Building custom PTX kernels on Sleek's public API:** Use `sleek.target` (`resolve_target`, `resolve_sm_count`, `ptx_version_for`, `supports_pdl`, `supports_clc`, `supports_v8_256b`, `supports_f32x2`), `sleek.ptx` (`compile_ptx_to_cubin`, `compile_ptx_batch`, `NativeKernel`, `typed_ptx`/`Sig`/`In`/`Out`, `alloc_like`, `alloc_empty`, `dtype_name`, `encode_tma_*`), and `sleek.quant` (`BlockScaled`, `nvfp4_modelopt_linear`, `mxfp8_linear_infer`, `NF4_CODEBOOK`, `supports_hw_bf16_sr`, `lowbias32_np`, `sr_f32_to_bf16_u16_np`).
