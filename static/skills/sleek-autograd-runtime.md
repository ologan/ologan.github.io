---
name: sleek-autograd-runtime
description: >-
  Build zero-PyTorch static-slab autograd training loops, single-CUDAGraph steps,
  explicit memory arenas/workspaces, safetensors I/O, and device-wide parallel
  algorithms (`sleek.algorithms`) with Sleek. Use when implementing training
  steps, optimizing VRAM via static lifetime packing, capturing CUDA graphs,
  cross-compiling offline training bundles, or using Sleek's runtime primitives.
---

# Sleek Static-Slab Autograd & Explicit CUDA Runtime

Use this skill when building training steps with `sleek.autograd`, capturing
`CUDAGraph`s, managing explicit memory/arenas, loading safetensors weights, or
running device-wide algorithms (`sleek.algorithms`) without PyTorch.

## 1. Static-Slab Autograd (`sleek.autograd`)

Every training step is traced once on CPU into a static `StepGraph`, packed into
a liveness-planned `SlabPlan` (reusing transient activation/gradient slots with
optional `0xA5` poison verification), lowered to cached Blackwell `@kernel`s,
and captured with `AdamW` into **one** zero-allocation `CUDAGraph`.

### High-Level 5-Line Path: `ag.Trainer`
- Pass `np.ndarray` params to debug on CPU, or CUDA `sleek.Tensor` params to run a single captured `CUDAGraph` on GPU.
- Built-in support for transparent `< 2 ms` static `StepGraph` e-graph optimization (`optimize=True` by default: exact-contract proof-carrying equality saturation automatically fuses `rms_norm(x + r, w) -> add_rms_norm`, `silu(g) * u -> swiglu`, `cross_entropy(linear(h, w), t) -> linear_cross_entropy`, scale chains, and dead pure ops — never crossing checkpoint boundaries or pruning protected `aux` outputs — with rewrite proofs in `sleek.explain(step)` / `step.optimizations`, and `optimize=False` opt-out), `AdamW` (FP32 master weights or masterless BF16 stochastic rounding `optimizer="adamw_sr"` / `stochastic_rounding=True`, per-parameter `param_lr_scales` / `param_wd_scales`, `max_grad_norm` global clipping, cosine or WSD `lr_schedule="wsd"` / `ag.wsd_lr` schedules, scaled FP16 loss scaling via `ag.GradScaler` / `grad_scaler=...`, `locality_domain`, `green_ctx`, and automatic Linux PCIe NUMA placement via `Trainer(numa_bind=True)`), custom pluggable `StaticArenaOptimizer` instances/factories via `ag.Trainer(..., optimizer=...)`, forward-only `CUDAGraph` `trainer.eval_step(feed)`, auxiliary telemetry outputs (`return loss, aux` / `aux_names` / `trainer.last_aux`), `post_step_fn` (folds custom post-optimizer ops like `nGPT` hyperspherical retractions into the same single training `CUDAGraph`), automatic CUDA 13.5 `MEMCPY_BATCH` batch loading, static-arena single-`CUDAGraph` `micro_steps` gradient accumulation (`single_graph_micro_steps=True`, `0` loop allocs), `ag.mxfp8_linear` (MXFP8-Hybrid — benchmark the BF16 crossover: wins at wider hidden dimensions like `D >= 2048`, while narrow widths such as `D = 768` often favour native BF16) and `ag.nvfp4_linear`, zero-sync MoE autograd (`moe_router_topk`, `moe_load_balance_loss`, `moe_permute`, `moe_unpermute`, `moe_update_bias_`, `grouped_linear`), $O(1)$ in-place fan-out gradient accumulation for weight-tied / looped graphs, region-based checkpointing (`with ag.region(name, recompute=...):` / `ag.checkpoint(fn, *args, name=..., recompute=...)` including nested `recompute=False` save sub-regions), plan-time `liveness_report()` (`.explain()` / `.to_dict()`), 100%-accounted VRAM `summary()` / `explain()`, `$0.00` CPU `Trainer.plan_memory(..., device="b200")`, zero-PyTorch Perfetto traces (`export_chrome_trace`), bit-exact `verify_graph_parity()` (`.explain()` / `.to_dict()`), and safe zero-pickle `.npz` checkpoints (`trainer.save(...)` / `trainer.load(...)` restores GPU buffers in-place with 0-bit `CUDAGraph` resume).
- Available primitives include `linear`, `mxfp8_linear`, `nvfp4_linear`, `grouped_linear`, `cast`, `embedding` (deterministic `ex.segsum` backward), `rope` / `rope_cos_sin` / `qk_norm_rope` / `qkv_split_transpose`, `transpose`, `layer_norm`, `add_layer_norm`, `rms_norm`, `rms_norm_gated`, `add_rms_norm` (fused residual + RMSNorm with cached forward `rstd`), `gelu` (`approximate="tanh"` or `"none"`), `geglu` / `geglu_packed`, `swiglu` / `swiglu_packed`, `silu`, `softmax`, `attention` (unified Blackwell fwd **and** deterministic 3-kernel `D=64/128/256` bwd on both local `sm_120a`/`sm_121a` and datacenter `sm_100f`/`sm_103f`, with `score_mod`/`mask_mod`/`BlockMask`/`doc_mask`/`doc_id`/`softcap`/`alibi`/`window`/`sink_logit`), `mamba2_ssd_chunk_scan`, `gated_deltanet_chunk_scan`, `gated_deltaproduct_chunk_scan`, `causal_conv1d`, `gated_ema_scan`, zero-sync MoE ops (`moe_router_topk`, `moe_load_balance_loss`, `moe_permute`, `moe_unpermute`, `moe_update_bias_`), `gather_rows`, `segment_broadcast`, `pad_channels`, `slice_channels`, `l2_normalize`, `causal_shift`, `stop_gradient`, `cross_entropy` (cached forward `lse`), `linear_cross_entropy` (chunked fused LM-head loss avoiding `[M, V]` logits), `linear_logprobs` (chunked log-probs with optional `temperature` and `return_entropy`), `mean_all`, `sum_last`, `mean_last`, `region`, `checkpoint`, `custom_vjp(..., fwd_gpu=..., bwd_gpu=..., deterministic=...)`, and stateless counter RNG keys (`rng_key`, `fold_in`, `split_key`).
- Scaffold a runnable starter anytime with `sleek init autograd my_train.py`.
- **Built-in guardrails:** `ag.Trainer` refuses disconnected parameters in `params` at CPU trace time (`allow_unused_params=True` to opt out), `sleek.autograd` refuses implicit outer-product broadcasts (`(N, 1) + (N,) -> (N, N)`), `cross_entropy` refuses inputs produced by `softmax` / `sigmoid`, and `custom_vjp(..., deterministic=False)` refuses placement inside `recompute=True` checkpoint regions (check `ag.is_recomputing()` to guard Python side effects).

### Explicit Path: `ag.value_and_grad` -> Verify -> Inspect VRAM -> Capture
```python
import sleek.autograd as ag

step = ag.value_and_grad(
    loss_fn,
    specs={"x": ((M, D), "float32"), "w": ((H, D), "float32")},
    argnums=(1,),
)

# 1. Exact float64 central finite-difference gradient check on CPU ($0.00)
report = step.check_grad({"x": x_np, "w": w_np}, eps=1e-4, rtol=1e-3, atol=1e-5)
assert report.passed, report.explain()

# 2. Inspect static liveness-packed transient VRAM savings before touching a GPU
plan = step.slab_plan
print(plan.naive_transient_bytes, "->", plan.planned_transient_bytes)

# 3. Lower to GPU and capture single CUDAGraph with AdamW
runner = step.compile_gpu({"x": x_g, "w": w_g})
opt = ag.AdamW({"w": w_g}, lr=1e-2, max_grad_norm=1.0)
runner.capture_train_step(opt)
runner.train_step()
```

### Pure-CPU Cross-Compilation & Offline Execution
Precompile every kernel in a training step on CPU for datacenter Blackwell, then run zero-recompile offline on B200 or B300:
```python
step.precompile("sm_100f")
# On target B200/B300 host: set SLEEK_AOT_OFFLINE=1
```

## 2. Explicit Memory, Streams & `CUDAGraph` Discipline

- **Tensors & copies:** `sleek.from_numpy(arr).to("cuda")`, `sleek.empty(shape, dtype=..., device="cuda")` (stream-ordered driver pool), `.copy_()`, `.fill_()`, `.cpu().numpy()`, and zero-copy `sleek.from_dlpack(obj)` (automatically marks PyTorch `requires_grad=True` tensors read-only by default). Non-contiguous GPU `reshape()` raises `NoKernelError` instead of silently copying, and `bool(cuda_tensor)` raises `TypeError` instead of triggering a hidden device-to-host sync.
- **Capture discipline:** Warm up kernels outside capture on a dedicated stream, synchronize, then enter `with sleek.cuda.graph(g, stream=st):`. Allocations, synchronous host/device copies (`cpu()`, `item()`, `tolist()`, `sync=True` copies), and uncached kernel compilation inside capture raise `CaptureError` loudly; async pinned `non_blocking=True` DMA remains supported, and touched tensors stay alive via the graph.
- **Zero-overhead replay, timing & observability:** Use `CUDAGraph.upload()`, `CUDAGraph.replay_n(count)`, `CUDAGraph.node_summary()`, `CUDAGraph.edges()`, `CUDAGraph.upgrade_pdl_edges()` (**safety rule:** call `upgrade_pdl_edges()` only on homogeneous pure-PTX graphs where 100% of consumer kernels pass `pdl_lint` (`entry_wait_ok=True`); never blindly on mixed CuTe/FA4/Trainer graphs where missing `griddepcontrol.wait` causes read-before-write races — rely on per-kernel `NativeKernel.launch(..., pdl=True)` otherwise), `sleek.cuda.time_graph(fn, flush_l2_mb=64)` (1-line CUDA-Graphed CUDA-Event timing returning `TimingReport` with `.explain()` / `.to_dict()`), `sleek.cuda.graph_region(name)` (records exact node ranges in `g.regions`/`g.explain()`/`g.to_dict()` and forwards optional NVTX ranges for `nsys --cuda-graph-trace=node`), `CUDAGraph.debug_dot(path)` (`cuGraphDebugDotPrint`), `sleek.cuda.driver_version()`, `sleek.cuda.graph_capabilities()`, `sleek.cuda.l2_persist_window(..., auto_limit=True)` (automatically raises the per-context persisting L2 cache limit via `cuCtxSetLimit`; for `CUDAGraph`s, call `sleek.cuda.set_persisting_l2_cache_size(...)` before capture and enter `l2_persist_window(...)` **during capture** (`during_capture` binding) so `accessPolicyWindow` bakes into captured graph nodes — wrapping only `graph.replay()` is a no-op; A/B `miss_prop="streaming"` vs `"normal"` because `"streaming"` can regress hybrid models whose non-pinned stages still reuse L2), `sleek.cuda.device_graph_mem_trim()`, `sleek.cuda.memcpy_batch(...)` (CUDA 13.5 `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`), `sleek.cuda.GraphBuilder` (explicit `MEMCPY_BATCH`, `CONDITIONAL` `IF`/`WHILE`/`SWITCH`, PDL edges, and `device_updatable` nodes), `GpuAutogradRunner.verify_graph_parity()`, `GpuAutogradRunner.profile_regions()`, `SLEEK_LINEINFO=1` (forwards `CUTE_DSL_LINEINFO=1` for `ncu`), `PreparedCall`, and `sleek.arena` / `sleek.memory_plan` (`device_preset("b200" | "b300" | "rtx5090" | ...)`). Profile training/eval steps early with `nsys --cuda-graph-trace=node` + `profile_regions()` + `ncu`, reuse `Trainer` / `CUDAGraph` instances across seeds/checkpoints via in-place state resets (`trainer.reset_weights(...)`), and prefetch CPU batches asynchronously so the GPU never sits idle between replays.
- **NUMA locality (`sleek.numa`):** Use `sleek numa init` / `sleek.numa.apply()` / `Trainer(numa_bind=True)` (or `sleek numa exec --role gpu`) on multi-NUMA hosts to pin GPU host threads and pinned DMA memory to the GPU's PCIe-local NUMA node while keeping background CPU work on remote nodes.
- **Parameterized Dynamic-Shape CUDA Graphs & Zero-`nvcc` Conditional `IF`/`WHILE` Graphs (`sleek.graph`):** When shapes or buffer pointers vary across calls without bucket padding or private-pool VRAM fragmentation, trace once with `SymInt`/`SymPtr`/`SymFloat` (`strict_trace=True` catches unsafe concretizations; `local_dispatch` isolates per-node guards from the graph cache), execute through Rust `NativePatchExecutor` (`memory_mode="liveness_arena" | "caching_allocator"`, progressive cold-stream chunking `4->8->16`, post-launch `Tensor` wrapping, Tier-1 `NativeKernel`/`memcpy_batch`, Tier-2 Sleek `@kernel` + `ctx.call_attention(...)` incl. 128-byte `CUtensorMap` `cuTensorMapReplaceAddress`, Tier-3 opt-in `opaque_call` ABI-padding-aware dual-capture byte-diffing), and mark NCCL/NVSHMEM/RDMA buffers `address_pinned=True` (`t.pin_address()`). For GPU-driven loops and multi-stage dynamic compute with zero `nvcc`, use `sleek.graph` pure-PTX conditional runners: `WhileGraphRunner` / `DecodeWhileRunner`, `PredicateWhileRunner`, `PingPongWhileRunner` (zero-`MEMCPY` `unroll_k=2` buffer swapping), `BudgetedWhileRunner`, flat sibling `IfGraphRunner` / `StagedIfGraphRunner` (`StageSpec`, `StagedIfPlan`), and flat depth-1 mixed `child` + `IF` + gated `WHILE` `StagedConditionalGraphRunner` (`StagedConditionalPlan`, respecting CUDA 13.5's `max_conditional_depth <= 1` rule), or `sleek.models.CausalLM.generate(..., use_while_graph=True)`. Inspect with `sleek.explain(pg)`.

```python
st = sleek.cuda.Stream()
with sleek.cuda.stream(st):
    fn(a=a, b=b, c=c)          # warmup outside capture
    st.synchronize()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=st):
        fn(a=a, b=b, c=c)
    g.replay()
```

## 3. Device-Wide Parallel Algorithms (`sleek.algorithms`)

All device-wide primitives separate CPU planning from explicit scratch ownership so they stay 100% `CUDAGraph`-capturable (also includes pure-PTX `0 B`-spill ragged/sequence primitives: `gather_rows_bounded` / `scatter_rows_bounded`, segmented causal `gated_ema_scan` / `gated_ema_scan_bwd` / `gated_ema_step`, and deterministic atomic-free ragged segment ops `prefix_chunk_indices`, `segment_broadcast`, `segment_reduce_add`, `gather_rows_batched`, `scatter_rows_batched`):
```python
import sleek.algorithms as alg

plan = alg.select.plan(x_i32, pred=lambda v: (v > 0) & (v < 100))   # CPU-only immutable AlgPlan
ws = alg.Workspace(plan.workspace.nbytes)                           # explicit stream-owned scratch
kept = alg.select(x_i32, pred=lambda v: (v > 0) & (v < 100), workspace=ws)
```

## 4. Strict Safetensors I/O (`sleek.io`)

Use `sleek.io` for strict, zero-pickle flat tensor file loading/saving (`pread`/`mmap`/staged host-to-device paths backed by the Rust runtime).

## 5. Continuous-Batching Paged-KV, OpenAI SSE & Tensor-Parallel Serving (`sleek.models.serving`, `sleek.models.server`, `sleek.models.tp`)

Serve `CausalLM` models without PyTorch using static VRAM workspaces, prefix-block sharing, W4A16 decode, single-`CUDAGraph` decode replay, OpenAI SSE HTTP serving, and Megatron-LM tensor parallelism:
- `ContinuousBatchEngine` (or `ContinuousBatchEngine.from_weights(cfg, weights, ...)`) runs chunked paged prefill (`paged_kv_prefill`), fused RoPE + KV scatter (`rope_and_write_paged_kv`), content-hashed copy-on-write prefix sharing (`BlockAllocator`), and zero-allocation single-`CUDAGraph` batched paged decode; `PagedKVCache` also supports `kv_layer_map` for shared-KV architectures.
- `SleekServingServer` (`sleek serve <model> --weights-dtype bf16|nvfp4|nf4 [--dual-die]`) exposes a zero-PyTorch, zero-FastAPI pure-stdlib OpenAI-compatible SSE HTTP server (`/health`, `/v1/models`, `/metrics`, `/v1/completions`, `/v1/chat/completions`, constant-time Bearer `--api-key`).
- `PagedWorkspace` pre-allocates per-layer `PagedKVCache` pools, static scratch activations, and pinned host metadata buffers with optional CUDA 13.5 `locality_domain` co-location.
- `GpuSampler` executes pure-PTX greedy and top-k/top-p sampling (`lowbias32` counter PRNG) on GPU so only `4 * B` bytes of `int32` token IDs cross PCIe per decode step.
- Pass `weights_quant="nvfp4"` or `"nf4"` for W4A16 weight-only decode (`~3.8x` linear VRAM compression), `prefill_green_ctx` / `decode_green_ctx` for dual-die CUDA 13.5 `GreenContext` tail-latency isolation, and `tp_group=TPGroup.from_multicast_rank(...)` / `TPGroup.from_process_group(...)` (with `TransformerConfig.sharded_for_tp` + `Weights.from_safetensors(..., tp_rank=..., tp_world_size=...)` / `Weights.shard_from(...)`) for multi-GPU TP serving (`SimulatedTPTeam` verifies 2-rank parity on 1 GPU).
- **Looped-Transformer, Batched Attention, Speculative Serving & ModelOpt NVFP4/MXFP8 Primitives:** `sleek.models.layers` exposes declarative CuTe DSL & pure-PTX building blocks (`adaln_rmsnorm_bf16`, `res_add_adaln_rmsnorm_bf16`, `gated_rmsnorm_bf16`, `fused_res_adaln_adapter`, `loop_state_update_bf16`, `bf16_gemv_dsl`), `sleek.models.attention` provides batched `"bhsd"`/`"bshd"` fused KV-write + GQA decode, `sleek.models.serving` adds 128-bit 2-stage batched `argmax_step`/`argmax_batch` & 0-host-sync `spec_prepare_verify`, `sleek.quant` offers ModelOpt NVFP4 (`nvfp4_modelopt_linear`), OCP MXFP8 (`mxfp8_linear_infer`), and fused multi-projection `multi_linear_gemv`, and `sleek.ssm` supplies pure-PTX Gated DeltaNet & Gated DeltaProduct (`n_h in {1..4}`) chunk-scan & decode kernels.

## 6. Multi-GPU Collectives, NVSwitch `multimem` & Static-Slab DDP (`sleek.dist`, `sleek.autograd`)

Zero-PyTorch multi-GPU collectives and distributed data-parallel training built on the CUDA Driver API and runtime-loaded NCCL:
- `sleek.dist.topology_info()` probes device count, P2P links, NVSwitch multicast support, and `nvlink_multimem_ready`; set `SLEEK_CUDA_DEVICE=<rank>` before importing `sleek` in multi-process workers.
- `sleek.dist.ProcessGroup` wraps dynamic `dlopen(libnccl)` (`init_all`, `init_rank`, `all_reduce`, `reduce_scatter`, `all_gather`, `broadcast`, `send`/`recv`, `nccl_group()`), staying `CUDAGraph`-capturable (`capture_error_mode="thread_local"`) without a compile-time NCCL dependency; `ProcessGroup.close()` and `CUDAGraph.reset()` safely destroy captured graphs before `ncclCommDestroy`.
- `sleek.dist.MulticastArena` (single-process) and `sleek.dist.MulticastRank` + `init_multicast_rank_ipc` (cross-process POSIX-FD `SCM_RIGHTS`) expose CUDA VMM NVSwitch multicast memory and pure-PTX 1-shot `multimem` AllReduce (`all_reduce`, fused `all_reduce_rms_norm`, `graph_barrier=True` per-CTA device-side epoch barriers, `0 B` spills).
- `ag.Trainer(..., dist_group=pg_or_mc, broadcast_init=True)` packs gradients into a static 16-byte-aligned address-pinned FP32 `StaticDDPBucket`, captures `ddp_pack`, `ddp_all_reduce`, and `ddp_unpack_avg` inside the same single training `CUDAGraph` on a dedicated non-blocking stream (`0` loop allocs), accounts for bucket bytes in `plan_memory(..., world_size=...)` and `summary()`, and ships `NoOpDDPGroup` + `SimulatedDDPTeam` for single-GPU/CPU verification.

## Trade-Offs & Determinism Rules

- Static-slab autograd requires **fixed shapes and static control flow** per captured training graph (bucketing or recompiling per shape signature). For dynamic shapes or varying buffer pointers without bucket padding, use `sleek.graph.ParameterizedGraph`; for arbitrary dynamic Python control flow, mix individual Sleek kernels inside PyTorch via `sleek.torch` / DLPack.
- Always use explicit seeded RNG instances (`np.random.default_rng((seed, worker_id, step))`) rather than global mutable NumPy PRNG state.

## Further Reading

- Online docs: `https://ologan.com/docs/guides/autograd/`, `https://ologan.com/docs/guides/parameterized-graphs/`, & `https://ologan.com/docs/runtime/`
- Repository guides (when checked out): `docs/guides/autograd.md`, `docs/guides/parameterized-graphs.md`, `docs/guides/architecture.md`, `docs/guides/numa.md`, `docs/runtime/index.md`, `docs/reference/cli.md`
- Runnable showcases: `showcases/08-static-autograd-blackwell/`, `showcases/11-paged-serving-blackwell/`, `showcases/12-multi-gpu-blackwell/`
