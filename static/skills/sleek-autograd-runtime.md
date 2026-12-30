---
name: sleek-autograd-runtime
description: >-
  Build zero-PyTorch static-slab autograd training loops, single-CUDAGraph steps,
  explicit memory arenas/workspaces, safetensors I/O, device-wide parallel
  algorithms (`sleek.algorithms`), continuous-batching serving, and multi-GPU
  DDP/TP with Sleek.
---

# Sleek Static-Slab Autograd & Explicit CUDA Runtime

Use this skill when building training steps with `sleek.autograd`, capturing `CUDAGraph`s, managing explicit memory/arenas, loading safetensors weights, running device-wide algorithms (`sleek.algorithms`), serving `CausalLM` models, or running multi-GPU DDP/TP without PyTorch.

For the full catalog of autograd ops, CUDA 13.5 graph runners, serving primitives, and `sleek.dist` collectives, see [references/api-catalog.md](https://ologan.com/skills/sleek-autograd-runtime/references/api-catalog.md). For PDL, L2 persistence, profiling, and NUMA tuning rules, see `sleek-perf-profiling`.

---

## 1. Static-Slab Autograd (`sleek.autograd`)

Every training step is traced once on CPU into a static `StepGraph`, packed into a liveness-planned `SlabPlan` (reusing transient activation/gradient slots with optional `0xA5` poison verification), lowered to cached Blackwell `@kernel`s, and captured with `AdamW` into **one** zero-allocation `CUDAGraph`.

### High-Level Path: `ag.Trainer`

- Pass `np.ndarray` params to debug on CPU, or CUDA `sleek.Tensor` params to run a single captured `CUDAGraph` on GPU.
- Scaffold a runnable starter anytime with `sleek init autograd my_train.py`.
- Key capabilities (details in [references/api-catalog.md](https://ologan.com/skills/sleek-autograd-runtime/references/api-catalog.md)):
  - Transparent `< 2 ms` static `StepGraph` e-graph fusion (`optimize=True`: `add_rms_norm`, `swiglu`, `linear_cross_entropy`, rewrite proofs in `sleek.explain(step)`).
  - `AdamW` (FP32 masters or masterless BF16-SR `optimizer="adamw_sr"`), pluggable `StaticArenaOptimizer`, WSD/cosine schedules, `GradScaler`, `post_step_fn`, `eval_step`, `aux` telemetry, `MEMCPY_BATCH`, single-graph `micro_steps`, `ag.mxfp8_linear` / `ag.nvfp4_linear`, zero-sync MoE, region checkpointing, `$0.00` CPU `Trainer.plan_memory(...)`, and zero-pickle `.npz` checkpoints (`trainer.save` / `trainer.load`).
- **Built-in guardrails:**
  - `ag.Trainer` refuses disconnected parameters at CPU trace time (`allow_unused_params=True` to opt out).
  - `sleek.autograd` refuses implicit outer-product broadcasts (`(N, 1) + (N,) -> (N, N)`).
  - `cross_entropy` refuses inputs produced by `softmax` / `sigmoid`.
  - `custom_vjp(..., deterministic=False)` refuses placement inside `recompute=True` checkpoint regions (check `ag.is_recomputing()` to guard Python side effects).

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

```python
step.precompile("sm_100f")       # or `sleek aot warm --target sm_100f` / `sleek.aot.warm(...)`
# On target B200/B300 host: set SLEEK_AOT_OFFLINE=1 (pinned offline_index.json)
```

---

## 2. Explicit Memory, Streams, Forensics & `CUDAGraph` Discipline

- **Memory planning (`sleek.memory`):** Use `sleek.memory` (`Workspace`, `Layout`, `Region`, `Arena`, `preset("b200" | "b300" | ...)`, `plan`, and text/SVG `show` / `sleek mem show`) to budget VRAM on CPU for `$0.00` before touching a GPU.
- **Tensors & copies:** `sleek.from_numpy(arr).to("cuda")`, `sleek.empty(shape, dtype=..., device="cuda")` (stream-ordered driver pool), `.copy_()`, `.fill_()`, `.cpu().numpy()`, and zero-copy `sleek.from_dlpack(obj)` (marks PyTorch `requires_grad=True` tensors read-only by default). Non-contiguous GPU `reshape()` raises `NoKernelError` instead of silently copying, and `bool(cuda_tensor)` raises `TypeError` instead of triggering a hidden D2H sync.
- **Capture discipline:** Warm up kernels outside capture on a dedicated stream, synchronize, then enter `with sleek.cuda.graph(g, stream=st):` (or `sleek.graph.capture`). Allocations, synchronous host/device copies (`cpu()`, `item()`, `tolist()`, `sync=True`), and uncached compilation inside capture raise `CaptureError` loudly; async pinned `non_blocking=True` DMA remains supported, and touched tensors stay alive via the graph.
- **Dynamic shapes & conditional graphs:** Use `sleek.graph.ParameterizedGraph` (`SymInt`/`SymPtr`/`SymFloat`, Rust `NativePatchExecutor`, fail-closed `upgrade_pdl="auto"`) for varying shapes/pointers without re-capture, and `sleek.graph.{while_,if_}` / pure-PTX conditional runners (`WhileGraphRunner`, `IfGraphRunner`, `StagedConditionalGraphRunner`, `max_conditional_depth <= 1`) for GPU-driven control flow with zero `nvcc`.
- **In-graph forensics & parity:** Attach `sleek.probe` (`ProbeRing`, `0 B` spills, 16-bin log2 histogram; `sleek probe show`) inside captured graphs, locate first divergent DAG nodes with `sleek.bisect` (`sleek bisect`), and check numerical parity torch-free with `sleek.check`.
- **Performance & NUMA rules:** Load `sleek-perf-profiling` for `CUDAGraph.upgrade_pdl_edges()` mixed-graph safety, `l2_persist_window` during-capture binding, `nsys --cuda-graph-trace=node` + `profile_regions()`, and `sleek.numa.apply()` / `Trainer(numa_bind=True)` PCIe-local NUMA placement.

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

---

## 3. Device-Wide Parallel Algorithms (`sleek.algorithms`)

All device-wide primitives separate CPU planning from explicit scratch ownership so they stay 100% `CUDAGraph`-capturable (also includes pure-PTX `0 B`-spill ragged/sequence primitives: `gather_rows_bounded`, `scatter_rows_bounded`, segmented causal `gated_ema_scan` / `_bwd` / `_step`, and atomic-free ragged segment ops `prefix_chunk_indices`, `segment_broadcast`, `segment_reduce_add`, `gather_rows_batched`, `scatter_rows_batched`):

```python
import sleek.algorithms as alg

plan = alg.select.plan(x_i32, pred=lambda v: (v > 0) & (v < 100))   # CPU-only immutable AlgPlan
ws = alg.Workspace(plan.workspace.nbytes)                           # explicit stream-owned scratch
kept = alg.select(x_i32, pred=lambda v: (v > 0) & (v < 100), workspace=ws)
```

---

## 4. Safetensors I/O, Embeddings, Rerankers, Paged-KV Serving & Multi-GPU (`sleek.io`, `sleek.models`, `sleek.dist`)

- **Strict Safetensors I/O (`sleek.io`):** Zero-pickle flat tensor file loading/saving (`pread`/`mmap`/staged H2D via Rust).
- **Embeddings, rerankers & encoders (`sleek.models`):**
  - `TextEmbeddingModel`: supports causal decoder backbones and bidirectional encoders (`bert`, `roberta`, `xlm-roberta`, with `roberta`/`xlm-roberta` applying `pad_token_id + 1` position offsets and capping `max_sequence_length = max_position_embeddings - position_id_offset`), Matryoshka `dim` truncation before FP32 L2 normalization, zero `KVCache`, and zero full `[T, vocab_size]` `lm_head` allocation.
  - `CrossEncoderReranker`: causal yes/no cross-encoder backed by `TextEmbeddingModel` using only a 2-row `[no_token_id, yes_token_id]` `lm_head` slice (`BF16[2, H]`), with zero `KVCache` and zero full `lm_head`.
  - Optional `ologan-sleek[tokenizer]` extra (`tokenizers>=0.20,<2`) transparently supports both `tokenizers 0.x` and `1.0+` (`CompiledTokenizer`, compiling raw uncompiled `tokenizers>=1.0` objects once at model init).
- **Serving (`sleek.models.serve`, `sleek.models.tp`):** `ContinuousBatchEngine` (chunked paged prefill, copy-on-write prefix sharing, W4A16 `nvfp4`/`nf4` decode, single-`CUDAGraph` batched paged decode, `GpuSampler`), `SleekServingServer` (`sleek serve <model>` pure-stdlib OpenAI SSE HTTP server, including OpenAI-compatible `POST /v1/embeddings` with `input`, `dimensions`, and `encoding_format: "float" | "base64"` little-endian `float32` — co-served with `engine` or embeddings-only with `engine=None`, running all embedding calls on the dedicated `sleek-gpu-scheduler` thread), dual-die `GreenContext` isolation, and Megatron-LM tensor parallelism (`TPGroup`).
- **Multi-GPU (`sleek.dist`, `ag.Trainer` DDP):** `ProcessGroup` (`dlopen(libnccl)`, `CUDAGraph`-capturable), `MulticastArena` / `MulticastRank` (CUDA VMM NVSwitch `multimem` AllReduce), and `ag.Trainer(..., dist_group=...)` (`StaticDDPBucket` captured inside the single training `CUDAGraph`). See [references/api-catalog.md](https://ologan.com/skills/sleek-autograd-runtime/references/api-catalog.md) for all entry points.

---

## Trade-Offs & Determinism Rules

- Static-slab autograd requires **fixed shapes and static control flow** per captured training graph (bucket or recompile per shape signature). For dynamic shapes/pointers without bucket padding, use `sleek.graph.ParameterizedGraph`; for arbitrary dynamic Python control flow, mix individual Sleek kernels inside PyTorch via `sleek.torch` / DLPack.
- Always use explicit seeded RNG instances (`np.random.default_rng((seed, worker_id, step))`) rather than global mutable NumPy PRNG state.

## Further Reading

- Online docs: `https://ologan.com/docs/guides/autograd/`, `https://ologan.com/docs/guides/parameterized-graphs/`, `https://ologan.com/docs/runtime/`
- Repository guides: `docs/guides/autograd.md`, `docs/guides/parameterized-graphs.md`, `docs/guides/architecture.md`, `docs/guides/numa.md`, `docs/api-v1.md`, `docs/reference/cli.md`
- Runnable showcases: `showcases/08-static-autograd-blackwell/`, `showcases/11-paged-serving-blackwell/`, `showcases/12-multi-gpu-blackwell/`
