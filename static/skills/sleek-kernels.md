---
name: sleek-kernels
description: >-
  Write, port, audit, verify, and benchmark NVIDIA Blackwell GPU kernels with
  Sleek (`ologan-sleek` / `sleek-ptx`): `@kernel` DSL authoring, implementing new
  attention architectures (3-tier reuse ladder: `AttentionVariant`, Peled-POR
  schedule synthesis, `ExternalKernel.from_cute`), CPU static preflight (`explain`,
  `inspect`, `audit`, `0 B` spills, `fence_lint`), portable `sm_120a` / `sm_100f` /
  `sm_103f` targeting, single-container Modal B200/B300 verification & autotuning,
  and zero-copy PyTorch interop.
---

# Developing & Verifying Blackwell Kernels with Sleek

Use this skill when writing a new GPU kernel, porting a PyTorch or CuTe DSL op
to Sleek, implementing a custom attention architecture, auditing PTX/SASS, or
verifying and benchmarking kernels on local Blackwell GPUs or Modal B200/B300.

## Core Design Laws (Read First)

1. **No hidden device math:** Core Sleek has only `numpy` and `sleek-ptx` as dependencies. Unbacked tensor ops raise `sleek.NoKernelError`.
2. **Explicit types & rounding:** Casts, accumulators, and dtypes (`BF16`, `FP16`, `FP32`, `FP8`, `MXFP8`, `NVFP4`) are explicit in the kernel specification.
3. **CPU preflight before spending GPU time:** Always run `sleek explain` and `sleek inspect` (and `--dry-run` before Modal) so spills (`STACK > 0`), missing proxy fences, or GLIBC mismatches fail on CPU for `$0.00`.
4. **Never launch single-kernel cloud sweeps:** Batch variants, shapes, or A/B comparisons into **one** Modal container via `sleek compare`, `sleek tune`, `sleek batch`, or `Executor.session()`.
5. **DSL-First & Composable Architecture:** Prefer Sleek's typed `@sleek.dsl.kernel`, `sleek.fuse`, `sleek.attention`, `sleek.models.{layers,attention,serving}`, `sleek.ssm`, `sleek.quant`, `sleek.splitk`, and `sleek.algorithms` primitives before writing raw inline PTX. Only drop to hand-written CuTe DSL (`ExternalKernel.from_cute`) or raw PTX when an instruction or schedule genuinely cannot yet be expressed cleanly in Sleek DSL — and keep custom kernels minimal, zero-spill, and reusable.

## Choose Your Tier on the 3-Tier Reuse Ladder

| Need | Tier | Entry point |
|---|---|---|
| Standard GEMM + epilogue, norm, elementwise, SwiGLU, reduction | **Tier 1 (`@kernel`)** | `@sleek.dsl.kernel(target=...)` + `sleek.compile(...)` |
| Attention with custom logits/mask/softmax (Softcap, ALiBi, Sinks, Sliding Window, `BlockMask`, `doc_id`, zero-copy `score_bias` + fused `dBias`, `key_mask`, custom `score_mod`/`mask_mod`) | **Tier 1 (`sleek.attention` / `AttentionVariant`)** | `sleek.attention(q, k, v, ...)` (or `sleek.dsl.attention.AttentionVariant` + `sleek.explain(...)`; inherits `sm_120a`/`sm_121a` warp-MMA **and** `sm_100f`/`sm_103f` `tcgen05` fwd+deterministic 3-kernel bwd, simplified joint-CSE `diff_score()`, float64 oracle) |
| Structurally new attention/pipeline (Sigmoid Attention, Differential, MLA, custom TMEM/warp roles) | **Tier 2 (Budgets & POR)** | `sleek.dsl.arch.hardware_budget` + `sleek.dsl.schedule.auto_attention_schedule` / `verify_schedule` (Peled POR deadlock/race proof on CPU) |
| Completely hand-written CuTe DSL kernel | **Tier 3 (`ExternalKernel`)** | `ExternalKernel.from_cute(...)` (derives `Contract`, runs CPU preflight, runs identically on local/B200/B300) |

For target details (`sm_120a` vs `sm_100f` vs `sm_103f`), attention backward flags, and schedule synthesis snippets, see [references/attention-and-targets.md](https://ologan.com/skills/sleek-kernels/references/attention-and-targets.md).

## Standard Kernel Workflow (Zero-Cost CPU -> Local GPU -> Cloud)

### 1. Scaffold & Author
```bash
sleek doctor --no-gpu                    # sanity check environment without a GPU
sleek init attention my_attn.py          # Tier 1 custom attention starter
sleek init external my_kernel.py         # Tier 3 custom CuTe DSL starter
```

Minimal `@kernel` example:
```python
import sleek
from sleek.dsl import BF16, dims, kernel, stdlib

M, N, K = dims(M=None, N=None, K=None)

@kernel(target="sm_120a")
def linear_silu(a: BF16[M, K], b: BF16[N, K]):
    return {"c": BF16(stdlib.silu(a @ b.T))}

fn = sleek.compile(linear_silu, use_tuned=True)    # optional TuneCache lookup (exact or nearest-shape)
fn(a=a, b=b, c=c)                                  # accepts sleek.Tensor or zero-copy CUDA torch.Tensor
print(sleek.explain(linear_silu))                  # polymorphic across Program, AttentionVariant, ExternalKernel, BlockMask, Trainer, ...
```

### 2. Explain & Static CPU Preflight (`$0.00`)
```bash
sleek explain my_attn.py --target sm_100f
sleek inspect my_attn.py --target sm_100f   # checks REG, STACK == 0, sleek-ptx fence_lint, GLIBC <= 2.39, SASS mix
```
You can also audit any third-party `.ptx`, `.cubin`, `.o`, `.so`, `.py`, or TorchInductor/Helion cache directory on CPU, enforce the 26-rule `sleek-ptx` CI gate (or expose it over stdio MCP), or verify cross-card kernel ports without PyTorch:
```bash
sleek audit path/to/kernel.ptx --target sm_100f
sleek-ptx rules                              # 26 stable SLK-* rules (23 error + 3 advice: SLK-FENCE-002, SLK-TCGEN05-005, SLK-TCGEN05-007)
sleek-ptx check kernel.cubin --max-stack 0 --strict --sarif   # SARIF 2.1.0 CI gate (--strict escalates advice)
sleek-ptx check --inductor-cache /tmp/torchinductor_$USER     # scan TorchInductor / Helion cache dirs (add --anti-hack for agent integrity checks)
sleek-ptx mcp                                # stdlib JSON-RPC 2.0 MCP server (5 tools: ptx_check, ptx_lint, ptx_rules, ptx_fingerprint, ptx_pdl_lint)
sleek verify-port --ref ref.ptx --port port.ptx --live --shape 1024 --dtype bfloat16 --record-out port_record.json
```
- `sleek verify-port` runs static PTX lint/fingerprint diffing plus deterministic adversarial probes (normal, signed zeros, subnormals, wide range, optional non-finite) with NaN-safe byte-exact SHA-256 digests and ULP bounds, writing Markdown reports and Schema-3 external port records (`same_bytes_as_ref` / `within_bound_of_ref`); pass `--ref-backend` / `--port-backend` (`local`, `modal:B200`, `modal:B300`), `--modal-max-usd`, `--dry-run-plan`, or `--spec PATH` for cross-card manifests.

### 3. Verify & Benchmark Locally (`$0.00`)
```bash
sleek verify my_attn.py --backend local --write-record
sleek bench my_attn.py --backend local --reps 40
```
- Confirm torch-free behavior with `SLEEK_DSL_BLOCK=torch` when developing core kernels.
- Set `SLEEK_LINEINFO=1` during compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) SASS/PTX line correlation.
- **Profile early before optimizing:** Capture an `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` timeline (wrapping phases in `sleek.cuda.graph_region(...)`) and focused `ncu` sections (`SpeedOfLight`, `LaunchStats`, `Occupancy`, `WarpStateStats`, `SourceCounters`) on v1 before writing v2 kernels so ALU, DRAM, occupancy, and launch bottlenecks are measured, not guessed.
- **Blackwell & CUDA 13.5 performance checklist:** Before finalizing fast kernels, check multi-tensor descriptor fusion (`N -> 1` launch), **PDL** (`griddepcontrol.wait`/`launch_dependents` + `NativeKernel.launch(..., pdl=True)` + `sleek-ptx` `pdl_lint`; call `CUDAGraph.upgrade_pdl_edges()` **only** on homogeneous pure-PTX graphs where 100% of consumer kernels pass `pdl_lint` (`entry_wait_ok=True`) — never blindly on mixed CuTe/FA4/Trainer graphs where missing entry waits cause read-before-write races), native Blackwell ISA (`cvt.rs.bf16x2.f32` on `sm_100a`/`sm_103a`, `.f32x2` dual-issue, `CREDUX`/`redux.sync`, division-free inner loops, `<= 64` regs/thread when latency/BW-bound, `0 B` spills), and CUDA 13.5 graphs (`ParameterizedGraph`, `MEMCPY_BATCH`, flat depth-1 `IF`/`WHILE`, and `l2_persist_window(..., auto_limit=True)` — for `CUDAGraph`s, call `set_persisting_l2_cache_size(...)` before capture and enter `l2_persist_window(...)` **during capture** (`during_capture` binding; wrapping only `graph.replay()` is a no-op), and A/B `miss_prop="streaming"` vs `"normal"`, since `"streaming"` can regress hybrid models whose non-pinned stages reuse L2).
- **Parallel CPU AOT cache warmup, ISA capability queries & NUMA locality:** Warm cold CuTe AOT and PTX caches up front on CPU in parallel — pooling multi-target/multi-subsystem specs into a flat parallel precompile batch (`precompile_*_kernels(...)` / `sleek.ptx.compile_ptx_batch(...)`) instead of serial per-target loops or `1`-worker cold builds — **before** running sequential GPU tests or benchmarks so GPU runs hit a 100% warm cache in seconds. Query Blackwell ISA features via `sleek.ptx.{supports_pdl, supports_v8_256b, supports_f32x2}` (and live SM count via `resolve_sm_count`), and use `sleek numa show` / `sleek numa exec --role gpu|cpu` to keep GPU host threads and pinned DMA buffers on the GPU's PCIe-local NUMA node while offloading heavy CPU compilation to remote nodes.
- Use `sleek verify` / `np.testing.assert_allclose(...)` (comparing against Sleek's pure-NumPy oracle or a reference tensor), `sleek.cuda.time_graph(fn, flush_l2_mb=64)` (1-line CUDA-Graphed CUDA-Event timing with optional L2 flush and `sleek.explain(report)`), and `sleek.timing.compare(...)` for controlled local timings.

### 4. Verify, Compare & Autotune on Modal B200 / B300 (Pennies, Batched)
Always preview cost first (`--dry-run`) and pass a hard `--max-usd` cap:
```bash
sleek verify my_attn.py --backend modal:B200 --dry-run
sleek verify my_attn.py --fwd-bwd --backend modal:B300 --bench-dims T=2048 --max-usd 0.50
sleek compare my_attn.py --targets sm_100f,sm_103f --backend modal:B300 --max-usd 0.50
sleek tune my_attn.py --backend modal:B200 --max-usd 0.50
```
- `sleek tune` compiles candidate schedules in parallel on CPU, prunes spills and duplicate PTX for `$0.00`, and packs every survivor into **one** Modal container with interleaved `A/B/C/C/B/A` CUDA-graph timing and 95% CIs.
- `VerdictCache` skips redundant remote launches when `.so`, PTX, inputs, and oracle are unchanged (`--fresh` to override).
- Check cumulative remote spend anytime with `sleek spend`.

## Specialized Blackwell Modules, Schedule Synthesis & Next-Gen Targets

- **Pure-PTX Blackwell Kernels (zero CUTLASS, `0 B` spills, `fence_lint=PASS`, `CUDAGraph`-safe, `SLEEK_PTX_OFFLINE=1` ready):**
  - `sleek.ssm`: Differentiable Mamba-2 SSD (`mamba2_ssd_chunk_scan`, `mamba2_ssd_chunk_scan_bwd`, `mamba2_ssd_step`, `SSDWorkspace`, `SSDBwdWorkspace`), Gated DeltaNet (`gated_deltanet_chunk_scan`, `gated_deltanet_chunk_scan_bwd`, `gated_deltanet_step`, `GDNWorkspace`, `GDNBwdWorkspace`), and Gated DeltaProduct (`gated_deltaproduct_chunk_scan`, `gated_deltaproduct_chunk_scan_bwd`, `gated_deltaproduct_step`, `GDPWorkspace`, `GDPBwdWorkspace`, `n_h` Householder updates, `save_intermediates`) with `doc_id` isolation across SSD/GDN/GDP, plus causal depthwise 1-D conv (`causal_conv1d`, `causal_conv1d_bwd`, `causal_conv1d_step`, `Conv1dBwdWorkspace`, `K in {2, 3, 4}`, fused SiLU, `doc_id` resets).
  - `sleek.quant`: ModelOpt NVFP4 (`nvfp4_modelopt_linear`, `nvfp4_modelopt_dequant_bf16`, `pack_nvfp4_modelopt_np`, `dequantize_nvfp4_modelopt_np`) and OCP MXFP8 (`mxfp8_linear_infer`, `mxfp8_dequant_bf16`, `pack_mxfp8_np`, `dequantize_mxfp8_np`) inference/oracles, W4A16 decode (`pack_w4_groupwise`, `w4a16_linear`), `NF4_CODEBOOK`, BF16-SR, and `lowbias32` PRNG primitives.
  - `sleek.splitk`: Blackwell Split-K BF16 & DeepSeek FP8 decode GEMMs (`splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm`, `SplitKWorkspace`, `choose_split_k`, `mode="deterministic"` & single-kernel 2-D TMA reduce-store `mode="tma_reduce"`, deterministic `batch_invariant=True`).
  - `sleek.mla`: `MLACache` and `mla_paged_decode` for DeepSeek-style absorbed paged Multi-Head Latent Attention decode.
  - `sleek.blockwise_fp8`: `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, and `fp8_blockwise_grouped_gemm` (auto-dispatched 2-CTA `tcgen05` on B200/B300, warp-MMA on `sm_120a`).
  - `sleek.tma_reduce`: `tma_reduce_add_rows` and `encode_tma_2d_f32` for hardware 1-D/2-D TMA `cp.reduce.async.bulk.*.add` reductions.
  - `sleek.attention` FP8 `E4M3` & GPU Dynamic CSR `BlockMask`: FP8 `E4M3` FA4 forward with causal scale-leak guard (`bf16_diagonal_band=True`), deterministic `D=64/128/256` attention backward across `sm_120a`/`sm_100f`/`sm_103f`, and zero-host-sync GPU CSR `BlockMask` construction (`sleek.dsl.block_mask.{allocate_document_block_mask_gpu, build_document_block_mask_gpu}` with `doc_id < 0` padding).
- **Tier-1 Proof-Carrying E-Graph, Tier-2 Offline Schedule Synthesizer & Next-Gen Targets:**
  - `sleek.dsl._core.egraph` simplifies symbolic `score_mod` expressions and `StepGraph`s with rewrite proofs in `sleek.explain(...)`.
  - `sleek.dsl.synthesize` / `sleek synthesize <target-kernel> --target sm_100f --compile` prunes resource budgets, runs uncapped Peled-POR BFS, enforces CPU `0 B` spills + `fence_lint=PASS`, deduplicates PTX, and records `[synthesised]` provenance.
  - Inspect empirical compile-only Vera Rubin (`sm_107a`/`sm_107f`, `576`-col `.exclusive` TMEM) and Thor (`sm_110a`/`sm_110f`) capabilities via `sleek.dsl.arch.capability_matrix(include_nextgen=True)`.

## Optional Zero-Copy PyTorch Interop (`sleek.torch`)

When integrating a Sleek kernel inside an existing PyTorch model without copying tensors:
- Pass CUDA `torch.Tensor`s directly into any `sleek.compile(...)` callable (stream-aware via `torch.cuda.current_stream()`), or convert explicitly with `sleek.from_dlpack(t)`.
- `sleek.from_dlpack(t)` automatically marks PyTorch tensors with `requires_grad=True` read-only so in-place writes cannot silently bypass PyTorch's autograd version counter (pass `readonly=False` only when intentionally mutating a writable buffer; producer-read-only buffers still refuse).
- **Zero-CUTLASS pure-PTX drop-ins (`pip install ologan-sleek` alone, `torch.compile(fullgraph=True)` + `CUDAGraph` safe):** differentiable `mamba2_ssd_chunk_scan`, `mamba2_ssd_step`, differentiable `causal_conv1d`, `causal_conv1d_step`, differentiable `gated_ema_scan`, `gated_ema_step`, `mla_paged_decode` / `MLACache`, `splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm`, `quantize_fp8_{1x128,128x128}`, differentiable `fp8_blockwise_gemm` & `fp8_blockwise_grouped_gemm`, `pack_w4_groupwise` / `w4a16_linear`, `tma_reduce_add_rows`, `linear_cross_entropy`, and masterless BF16-SR `AdamW`.
- **FlexAttention, fused ops, batch-invariance & graph/Inductor integration:** `sleek.torch.attention(...)` (BF16 fwd + deterministic `D=64/128/256` bwd across `sm_120a`/`sm_121a`/`sm_100f`/`sm_103f`, FP8 `E4M3` fwd, fused FP32 L2 `dBias`, unified `PagedKVCache`), fused `sleek.torch.{rms_norm, add_rms_norm, swiglu, cross_entropy}`, `sleek.torch.wrap_kernel(..., outputs=..., backward=...)`, `sleek.torch.enable_batch_invariance()`, `sleek.torch.ParameterizedGraphModule`, and `sleek.torch.SleekInductorPass`.
- For pure-PTX Blackwell kernels and quantization experiments outside core Sleek, build on public `sleek.ptx` (`compile_ptx_to_cubin`, `compile_ptx_batch`, `supports_pdl`, `supports_v8_256b`, `supports_f32x2`, `NativeKernel`, `alloc_like`, `alloc_empty`, `dtype_name`, `encode_tma_*`) and `sleek.quant` (`nvfp4_modelopt_linear`, `mxfp8_linear_infer`, `NF4_CODEBOOK`, `supports_hw_bf16_sr`, `lowbias32_np`, `sr_f32_to_bf16_u16_np`, `emit_ptx_*`).

## Further Reading

- Online docs: `https://ologan.com/docs/`
- Repository guides (when checked out): `docs/guides/first-kernel.md`, `docs/guides/architecture.md`, `docs/guides/custom-attention.md`, `docs/guides/remote-modal.md`, `docs/reference/cli.md`
- Runnable showcases: `showcases/05-custom-attention-research/`, `showcases/06-autotune-blackwell/`, `showcases/07-flex-attention-blackwell/`
