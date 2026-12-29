# Sleek Autograd, Graph, Serving & Multi-GPU API Reference

Detailed surface catalog for `sleek-autograd-runtime/SKILL.md`.

---

## 1. `sleek.autograd` (`ag.Trainer` & Primitives)

### `ag.Trainer` Capabilities
- **Static `StepGraph` e-graph optimization (`optimize=True` by default):** `< 2 ms` exact-contract proof-carrying equality saturation automatically fuses `rms_norm(x + r, w) -> add_rms_norm`, `silu(g) * u -> swiglu`, `cross_entropy(linear(h, w), t) -> linear_cross_entropy`, scale chains, and dead pure ops — never crossing checkpoint boundaries or pruning protected `aux` outputs (inspect rewrite proofs in `sleek.explain(step)` / `step.optimizations`; `optimize=False` to opt out).
- **Optimizers & schedules:**
  - `AdamW` with FP32 master weights or masterless BF16 stochastic rounding (`optimizer="adamw_sr"` / `stochastic_rounding=True`), per-parameter `param_lr_scales` / `param_wd_scales`, `max_grad_norm` global clipping, cosine or WSD (`lr_schedule="wsd"` / `ag.wsd_lr`), scaled FP16 loss scaling (`ag.GradScaler` / `grad_scaler=...`), and custom pluggable `StaticArenaOptimizer` instances/factories (`optimizer=...`).
  - `post_step_fn` folds custom post-optimizer ops (e.g., `nGPT` hyperspherical retractions) into the same single training `CUDAGraph`.
- **Execution, eval & telemetry:**
  - Forward-only `CUDAGraph` `trainer.eval_step(feed)`; auxiliary telemetry outputs (`return loss, aux` / `aux_names` / `trainer.last_aux`).
  - Automatic CUDA 13.5 `MEMCPY_BATCH` batch loading; static-arena single-`CUDAGraph` `micro_steps` gradient accumulation (`single_graph_micro_steps=True`, `0` loop allocs).
  - `locality_domain`, `green_ctx`, and automatic Linux PCIe NUMA placement (`Trainer(numa_bind=True)`).
- **Memory planning, verification & checkpoints:**
  - Region-based checkpointing (`with ag.region(name, recompute=...):` / `ag.checkpoint(fn, *args, name=..., recompute=...)` including nested `recompute=False` save sub-regions) and $O(1)$ in-place fan-out gradient accumulation for weight-tied / looped graphs.
  - Plan-time `liveness_report()` (`.explain()` / `.to_dict()`), 100%-accounted VRAM `summary()` / `explain()`, `$0.00` CPU `Trainer.plan_memory(..., device="b200")`.
  - Zero-PyTorch Perfetto traces (`export_chrome_trace`), bit-exact `verify_graph_parity()` (`.explain()` / `.to_dict()`), and safe zero-pickle `.npz` checkpoints (`trainer.save(...)` / `trainer.load(...)` restores GPU buffers in-place with 0-bit `CUDAGraph` resume).

### Available Autograd Primitives
- **Linear & low-precision:** `linear`, `mxfp8_linear` (MXFP8-Hybrid — wins at wider hidden widths like `D >= 2048`; narrow widths like `D = 768` often favor native BF16), `nvfp4_linear`, `grouped_linear`, `cast`, `embedding` (deterministic `ex.segsum` backward).
- **Norms, activations & positional:** `rope` / `rope_cos_sin` / `qk_norm_rope` / `qkv_split_transpose`, `transpose`, `layer_norm`, `add_layer_norm`, `rms_norm`, `rms_norm_gated`, `add_rms_norm` (fused residual + RMSNorm with cached forward `rstd`), `gelu` (`approximate="tanh"` or `"none"`), `geglu` / `geglu_packed`, `swiglu` / `swiglu_packed`, `silu`, `softmax`, `l2_normalize`.
- **Attention & sequence:** `attention` (unified Blackwell fwd + deterministic 3-kernel `D=64/128/256` bwd on `sm_120a`/`sm_121a`/`sm_100f`/`sm_103f`, with `score_mod`/`mask_mod`/`BlockMask`/`doc_mask`/`doc_id`/`softcap`/`alibi`/`window`/`sink_logit`), `mamba2_ssd_chunk_scan`, `gated_deltanet_chunk_scan`, `gated_deltaproduct_chunk_scan`, `causal_conv1d`, `gated_ema_scan`.
- **MoE, routing & indexing:** zero-sync `moe_router_topk`, `moe_load_balance_loss`, `moe_permute`, `moe_unpermute`, `moe_update_bias_`, `gather_rows`, `segment_broadcast`, `pad_channels`, `slice_channels`, `causal_shift`, `stop_gradient`.
- **Losses, reductions & control:** `cross_entropy` (cached forward `lse`), `linear_cross_entropy` (chunked fused LM-head loss avoiding `[M, V]` logits), `linear_logprobs` (chunked log-probs with optional `temperature` and `return_entropy`), `mean_all`, `sum_last`, `mean_last`, `region`, `checkpoint`, `custom_vjp(..., fwd_gpu=..., bwd_gpu=..., deterministic=...)`, and stateless counter RNG keys (`rng_key`, `fold_in`, `split_key`).

---

## 2. CUDA 13.5 Runtime, Graph Observability & Dynamic Graphs (`sleek.cuda`, `sleek.graph`)

- **Replay, timing & observability:**
  - `CUDAGraph.upload()`, `CUDAGraph.replay_n(count)`, `CUDAGraph.node_summary()`, `CUDAGraph.edges()`, `CUDAGraph.debug_dot(path)` (`cuGraphDebugDotPrint`).
  - `sleek.cuda.time_graph(fn, flush_l2_mb=64)` (returns `TimingReport` with `.explain()` / `.to_dict()`), `sleek.cuda.graph_region(name)` (records exact node ranges in `g.regions`/`g.explain()`/`g.to_dict()` + optional NVTX ranges).
  - `sleek.cuda.driver_version()`, `sleek.cuda.graph_capabilities()`, `sleek.cuda.device_graph_mem_trim()`, `sleek.cuda.memcpy_batch(...)` (CUDA 13.5 `CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`), `sleek.cuda.GraphBuilder` (explicit `MEMCPY_BATCH`, `CONDITIONAL` `IF`/`WHILE`/`SWITCH`, PDL edges, and `device_updatable` nodes).
  - `GpuAutogradRunner.verify_graph_parity()`, `GpuAutogradRunner.profile_regions()`, `SLEEK_LINEINFO=1`, `sleek.memory` (`Workspace`, `Layout`, `Region`, `Arena`, `preset("b200" | "b300" | "rtx5090" | ...)`, `plan`, `show` / `sleek mem show`), `sleek.probe` (`ProbeRing`, `sleek probe show`), and `sleek.bisect` (`snapshot`, `compare_snapshots`, `bisect`).
- **`ParameterizedGraph` (`sleek.graph`):**
  - Declarative facades: `sleek.graph.capture`, `sleek.graph.while_`, `sleek.graph.if_`; fail-closed `ParameterizedGraph(..., upgrade_pdl="auto")`.
  - Trace once with `SymInt`/`SymPtr`/`SymFloat` (`strict_trace=True` catches unsafe concretizations; `local_dispatch` isolates per-node guards from the graph cache).
  - Execute via Rust `NativePatchExecutor` (`memory_mode="liveness_arena" | "caching_allocator"`, progressive cold-stream chunking `4->8->16`, post-launch `Tensor` wrapping, Tier-1 `NativeKernel`/`memcpy_batch`, Tier-2 Sleek `@kernel` + `ctx.call_attention(...)` incl. 128-byte `CUtensorMap` `cuTensorMapReplaceAddress`, Tier-3 opt-in `opaque_call` ABI-padding-aware dual-capture byte-diffing).
  - Mark NCCL/NVSHMEM/RDMA buffers `address_pinned=True` (`t.pin_address()`). Inspect with `sleek.explain(pg)`.
- **Zero-`nvcc` conditional `IF`/`WHILE` runners (`sleek.graph`):**
  - `WhileGraphRunner` / `DecodeWhileRunner`, `PredicateWhileRunner`, `PingPongWhileRunner` (zero-`MEMCPY` `unroll_k=2` buffer swapping), `BudgetedWhileRunner`.
  - Flat sibling `IfGraphRunner` / `StagedIfGraphRunner` (`StageSpec`, `StagedIfPlan`) and flat depth-1 mixed `child` + `IF` + gated `WHILE` `StagedConditionalGraphRunner` (`StagedConditionalPlan`, respecting CUDA 13.5's `max_conditional_depth <= 1` rule), or `sleek.models.CausalLM.generate(..., use_while_graph=True)`.

---

## 3. Continuous-Batching Serving & Multi-GPU (`sleek.models`, `sleek.dist`)

- **Paged-KV & OpenAI SSE serving (`sleek.models.serve`):**
  - `ContinuousBatchEngine` (`.from_weights(cfg, weights, ...)`): chunked paged prefill (`paged_kv_prefill`), fused RoPE + KV scatter (`rope_and_write_paged_kv`), content-hashed copy-on-write prefix sharing (`BlockAllocator`), zero-allocation single-`CUDAGraph` batched paged decode; `PagedKVCache` supports `kv_layer_map` for shared-KV models.
  - `SleekServingServer` (`sleek serve <model> --weights-dtype bf16|nvfp4|nf4 [--dual-die]`): zero-PyTorch, zero-FastAPI pure-stdlib OpenAI SSE HTTP server (`/health`, `/v1/models`, `/metrics`, `/v1/completions`, `/v1/chat/completions`, constant-time Bearer `--api-key`).
  - `PagedWorkspace` (static pools + optional `locality_domain`), `GpuSampler` (pure-PTX greedy / top-k / top-p with `lowbias32` PRNG; only `4 * B` bytes cross PCIe per step), `weights_quant="nvfp4"` or `"nf4"` (`~3.8x` linear VRAM compression), `prefill_green_ctx` / `decode_green_ctx` dual-die isolation.
  - **Looped-transformer, speculative & ModelOpt primitives:** `sleek.models.layers` (`adaln_rmsnorm_bf16`, `res_add_adaln_rmsnorm_bf16`, `gated_rmsnorm_bf16`, `fused_res_adaln_adapter`, `loop_state_update_bf16`, `bf16_gemv_dsl`), `sleek.models.attention` (batched `"bhsd"`/`"bshd"` fused KV-write + GQA decode), `sleek.models.serve` (128-bit 2-stage batched `argmax_step`/`argmax_batch`, 0-host-sync `spec_prepare_verify`), `sleek.quant` (`nvfp4_modelopt_linear`, `mxfp8_linear_infer`, fused `multi_linear_gemv`), `sleek.ssm` (Gated DeltaNet & Gated DeltaProduct `n_h in {1..4}`).
- **Multi-GPU TP, NCCL, NVSwitch `multimem` & Static-Slab DDP (`sleek.dist`, `sleek.models.tp`):**
  - `sleek.dist.topology_info()` probes device count, P2P links, NVSwitch multicast, and `nvlink_multimem_ready`; set `SLEEK_CUDA_DEVICE=<rank>` before importing `sleek` in multi-process workers.
  - `sleek.dist.ProcessGroup`: dynamic `dlopen(libnccl)` (`init_all`, `init_rank`, `all_reduce`, `reduce_scatter`, `all_gather`, `broadcast`, `send`/`recv`, `nccl_group()`), `CUDAGraph`-capturable (`capture_error_mode="thread_local"`), safe `ProcessGroup.close()` / `CUDAGraph.reset()` teardown ordering.
  - `sleek.dist.MulticastArena` / `MulticastRank` + `init_multicast_rank_ipc` (POSIX-FD `SCM_RIGHTS`): CUDA VMM NVSwitch multicast + pure-PTX 1-shot `multimem` AllReduce (`all_reduce`, fused `all_reduce_rms_norm`, `graph_barrier=True`, `0 B` spills).
  - `TPGroup.from_multicast_rank(...)` / `TPGroup.from_process_group(...)`, `TransformerConfig.sharded_for_tp`, `Weights.from_safetensors(..., tp_rank=..., tp_world_size=...)` / `Weights.shard_from(...)`, `SimulatedTPTeam`.
  - `ag.Trainer(..., dist_group=pg_or_mc, broadcast_init=True)`: static 16B-aligned address-pinned FP32 `StaticDDPBucket` (`ddp_pack`, `ddp_all_reduce`, `ddp_unpack_avg` inside the single training `CUDAGraph`, accounted in `plan_memory(..., world_size=...)` and `summary()`, plus `NoOpDDPGroup` + `SimulatedDDPTeam`).
