---
title: "Static-Slab Autograd vs. PyTorch"
navTitle: "Static-Slab Autograd"
description: "How Sleek's static-slab autograd compares with PyTorch's dynamic tape: liveness-packed VRAM, zero loop allocations, single-CUDAGraph replay, and bit-exact cross-card parity."
url: "/docs/guides/autograd/"
group: "systems"
weight: 26
---

<div class="zone-flow" aria-label="Execution workflow: trace, plan, and precompile on Local CPU, then train on Local GPU or Remote Modal B200/B300">
  <div class="zone-flow-stage">
    <span class="zone-flow-label">1. Trace, plan &amp; precompile</span>
    {{< zone "cpu" "Local CPU · $0.00" >}}
  </div>
  <span class="zone-flow-arrow" aria-hidden="true">&rarr;</span>
  <div class="zone-flow-stage">
    <span class="zone-flow-label">2. Train (single CUDAGraph)</span>
    <div class="zone-flow-targets">
      {{< zone "gpu" "Local GPU · $0.00" >}}
      <span class="zone-flow-or">or</span>
      {{< zone "remote" "Modal B200 / B300" >}}
    </div>
  </div>
</div>

PyTorch builds a dynamic autograd tape on every step and manages device memory with a runtime caching allocator &mdash;
the right default when you need arbitrary Python control flow or 2,000+ operators. **Sleek takes the opposite design:**
it traces a fixed training step once on CPU, packs every activation into a single liveness-planned VRAM slab, and
replays forward, backward, and `AdamW` inside one `CUDAGraph` with zero runtime allocations.

{{< visual name="autograd-slab" num="1" caption="PyTorch dynamic tape vs. Sleek static-slab autograd, with measured transient activation VRAM on a live 4-layer `BF16` causal Transformer (`B=2, T=256, d=512, 4` heads, SwiGLU, `39` param tensors) on `B200` and `B300` (`39/39` bit-exact, zero PyTorch)." >}}

## Side-by-side comparison

<div class="table-wrap">
<table class="cmp-table">
  <thead>
    <tr>
      <th>Dimension</th>
      <th>PyTorch Autograd</th>
      <th>Sleek Static-Slab Autograd</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Dynamic per-step Python control flow</strong><br>(data-dependent branches &amp; variable shapes every step)</td>
      <td class="cell-yes">{{< yes "yes" "fresh dynamic tape<br>every iteration" >}}</td>
      <td class="cell-no">{{< no "no" "static step graph<br>traced once per shape" >}}</td>
    </tr>
    <tr>
      <td><strong>2,000+ ops &amp; multi-node distributed ecosystem</strong><br>(FSDP, multi-node DDP, Hugging Face Trainer)</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "focused Blackwell op set;<br>single-GPU &amp; NVLink 5 DDP slab" >}}</td>
    </tr>
    <tr>
      <td>Runs on Hopper, AMD, CPU training, mobile</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "NVIDIA Blackwell GPUs<br>+ CPU oracle" >}}</td>
    </tr>
    <tr>
      <td>Exact peak activation VRAM known on CPU<br>before allocating a byte</td>
      <td class="cell-no">{{< no "no" "discovered at runtime<br>under caching allocator" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`SlabPlan` + `tr.summary()`<br>on CPU ($0.00)" >}}</td>
    </tr>
    <tr>
      <td>Zero GPU allocations inside the training loop</td>
      <td class="cell-no">{{< no "no" "allocator manages pools<br>every step" >}}</td>
      <td class="cell-yes">{{< yes "yes" "one static slab;<br>`0` loop allocs verified" >}}</td>
    </tr>
    <tr>
      <td>Single <code>CUDAGraph</code> for fwd + bwd + <code>AdamW</code><br>(without private graph memory pools)</td>
      <td class="cell-no">{{< no "no" "requires separate warmup<br>&amp; private pools" >}}</td>
      <td class="cell-yes">{{< yes "yes" "built into `ag.Trainer`<br>&amp; `micro_steps`" >}}</td>
    </tr>
    <tr>
      <td>Static activation checkpointing with freed-slot<br>NaN-poisoning proof</td>
      <td class="cell-no">{{< no "no" "`torch.utils.checkpoint`<br>hooks dynamic tape" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`ag.checkpoint`<br>(-60% slab VRAM,<br>`poison_freed=True`)" >}}</td>
    </tr>
    <tr>
      <td>Offline CPU cross-compilation to <code>B200</code> &amp; <code>B300</code><br>with bit-exact cross-card weights</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`step.precompile(\"sm_100f\")`,<br>39/39 `B200 == B300`" >}}</td>
    </tr>
    <tr>
      <td>Safe zero-pickle checkpoints with 0-bit graph resume</td>
      <td class="cell-no">{{< no "no" "`torch.save`<br>uses pickle by default" >}}</td>
      <td class="cell-yes">{{< yes "yes" "in-place `.npz` restore<br>(`tr.save` / `tr.load`)" >}}</td>
    </tr>
    <tr>
      <td>Zero-copy tensor exchange with the other</td>
      <td class="cell-yes">{{< yes "yes" "DLPack" >}}</td>
      <td class="cell-yes">{{< yes "yes" "DLPack,<br>without importing `torch`" >}}</td>
    </tr>
  </tbody>
</table>
</div>

## How static-slab autograd works

### 1. Trace &amp; liveness-pack on Local CPU

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · no GPU required" >}}</div>

- `ag.value_and_grad` traces a pure Python loss function into a static `StepGraph` of forward and reverse-mode ops
  (no global tape, no monkey-patched tensor wrappers), then runs a `< 2 ms` static fusion pass (`optimize=True` by
  default, folding `rms_norm(x + r, w) -> add_rms_norm`, `silu(g) * u -> swiglu`, scale chains, and dead pure ops
  without crossing checkpoint boundaries; proofs shown in `sleek.explain(step)`).
- `SlabPlan` computes exact birth and death intervals for every transient activation and packs non-overlapping buffers
  into **one contiguous VRAM slab** (`76–81%` smaller than naive unpacked buffers on 1–2 layer causal Transformers).
- Label source-aligned regions with `with ag.region(name, recompute=...):` or wrap blocks in
  `ag.checkpoint(fn, *args, name=..., recompute=True)` to free internal activations immediately after the block's
  forward pass and rematerialise only the intermediates actually needed by backward (with automatic early-stop pruning
  and nested `recompute=False` save sub-regions, e.g. save attention while recomputing MLP) &mdash; trimming peak slab
  VRAM a further `60%` on a 4-layer Transformer (`16.79 MB` vs. `41.98 MB`).
- Call `step.liveness_report()` (or `tr.liveness_report()`) on CPU (`$0.00`) to see **why** every transient tensor stays
  alive (`CHECKPOINT_INPUT`, `SAVED_FOR_BACKWARD`, `RECOMPUTE_TEMP`, `BACKWARD_GRAD`, `FWD_TEMP`), what drives peak
  VRAM, how many ops early-stop pruning skipped, and automatic bloat warnings if a checkpoint keeps more boundary inputs
  than it frees.
- Predict a data-centre run on a laptop CPU with `ag.Trainer.plan_memory(..., device=mem.preset("b200"))` (or
  `device="b200"`) &mdash; accounting for 100% of bytes (parameters, gradients, static slabs, `AdamW` moments/master
  weights, accumulation arena, batch slots, and `cuda_graph_private_pool_bytes = 0`).
- To prove no live buffer is ever overwritten, `poison_freed=True` fills every freed slab slice with `0xFF` (`NaN`)
  immediately upon release and verifies `0`-bit diff against unpoisoned execution.

### 2. Cross-compile once offline

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

- `step.precompile("sm_100f")` emits fused Blackwell kernels (`tcgen05` FlashAttention, SwiGLU, norms, RoPE,
  `cross_entropy`, `AdamW`), checks every kernel with `sleek-ptx` fence lint, and caches portable `.so` binaries.
- With `SLEEK_AOT_OFFLINE=1`, the exact same `sm_100f` bundle runs **zero-recompile** and **bit-exact** across both
  NVIDIA B200 and NVIDIA B300 (`39/39` identical weight SHA-256 digests on a 4-layer Transformer).

### 3. Replay inside one CUDA graph

<div class="zone-row">{{< zone "gpu" "Local GPU · $0.00" >}} {{< zone "remote" "Remote · Modal B200 / B300" >}}</div>

- `ag.Trainer` captures the entire training step &mdash; forward, backward, global `max_grad_norm` gradient clipping,
  `schedule.cosine` / `schedule.wsd` learning-rate schedules, `optim.AdamW` or masterless BF16-SR `optim.AdamWSR`
  weight updates, optional FP16 `GradScaler`, and custom `post_step_fn` hooks (e.g., `nGPT` hyperspherical weight
  retractions) &mdash; into a single `CUDAGraph` (using CUDA 13.5 `MEMCPY_BATCH` automatically when loading multi-tensor
  CUDA batches), automatically annotating each named region (`fwd/layer_0`, `recompute/layer_0`, `bwd/layer_0`,
  `adamw_step`, `post_step`) in `CUDAGraph.regions`, `g.explain()`, Graphviz `g.debug_dot("step.dot")`, and optional NVTX
  traces (`nsys --cuda-graph-trace=node`). It also supports forward-only `tr.eval_step(batch)`, protected auxiliary
  telemetry (`return loss, aux`), `ag.mxfp8_linear` / `ag.nvfp4_linear`, zero-sync MoE ops (`moe_router_topk`,
  `grouped_linear`), and full deterministic attention backward natively on **both** workstation Blackwell (`sm_120a`)
  and data-centre B200/B300 (`sm_100f`/`sm_103f`).
- Call `tr.verify_graph_parity(batch)` to zero GPU output buffers between eager and captured replay and verify `0`-bit
  diff without mutating weights, or `tr.runner.profile_regions()` to compare per-region CUDA-event latencies against
  full-graph `replay_n`.
- For `micro_steps > 1`, gradient accumulation reuses a static arena with zero allocations per micro-step.
- `tr.save()` and `tr.load()` write and restore zero-pickle `.npz` checkpoints directly into the existing GPU buffers
  in place, so the captured `CUDAGraph` resumes with `0`-bit divergence and no recapture.

### 4. Static-Slab DDP across `2× B200` NVLink 5 (`sleek.dist` + `ag.Trainer`)

<div class="zone-row">{{< zone "gpu" "Simulated local team" >}} {{< zone "remote" "Live 2× B200 NVLink 5" >}}</div>

Pass a `sleek.dist` communicator to `ag.Trainer` to replicate parameters across GPUs (`broadcast_init=True`) and pack every gradient into one contiguous `StaticDDPBucket` using CuTe DSL AOT `0 B`-spill pack and unpack+scale kernels — all captured inside the **same single `CUDAGraph`**:

- **Zero loop allocations &amp; zero teardown deadlocks:** Both dynamic `dlopen("libnccl.so.2")` (`38` graph nodes) and hardware NVLink `multimem` with device-side `graph_barrier=True` (`36` graph nodes) run live on `2× NVIDIA B200` at **`0.1522 ms/step`** with **`0` loop allocations**, **bit-exact `rank0 == rank1`** parameters after every step, and automatic weakref-tracked `CUDAGraph.reset()` before communicator teardown.
- **CPU memory planning before launch:** `ag.Trainer.plan_memory(..., world_size=2)` accounts for `ddp_vmm_aligned_bytes` alongside parameters, slabs, and `AdamW` state before touching a GPU.
- **PyTorch-side differentiable Blackwell ops:** Keeping an outer PyTorch loop? `sleek.torch` also wraps Blackwell primitives (including end-to-end differentiable Mamba-2 SSD via `register_autograd` over 9 zero-atomic CuTe DSL AOT backward kernels) with `torch.compile(fullgraph=True, dynamic=True)` and zero-sync `CUDAGraph` workspaces. See [Scaling Beyond One GPU](/blog/tp2-nvlink5-serving-ddp-and-sleek-serve/) and [Trainable Mamba-2 SSD on Blackwell](/blog/mamba2-ssd-fwd-bwd-pure-ptx-blackwell/).

## PyTorch footguns eliminated by design

Because the training step is traced once on CPU into an immutable static graph before any GPU memory is allocated, common silent dynamic-autograd failures are either impossible structurally or caught immediately at trace time:

- **No forgotten `zero_grad()` or `loss.item()` memory leaks:** `ag.Trainer` owns and overwrites its static gradient slabs every step (accumulation requires explicit `micro_steps=K`), returns plain Python `float` losses, and attaches no dynamic tape to tensors.
- **No silent in-place history corruption or `eval()` / `no_grad()` split:** Traced `Var` handles are immutable SSA values (buffer reuse belongs exclusively to `SlabPlan`, verifiable with `poison_freed=True`), and training plans (`ag.Trainer`) stay separate from stateless compiled kernels.
- **Disconnected parameters fail loudly:** `ag.Trainer` checks at trace time that every tensor in `params` contributes to the loss (opt out explicitly with `allow_unused_params=True`).
- **No silent outer-product broadcasts:** `(N, 1) + (N,) -> (N, N)` raises `ValueError` at CPU trace time while standard bias/row broadcasts (`(M, N) + (N,) -> (M, N)`) remain allowed.
- **No probabilities into `cross_entropy`:** Passing `ag.softmax(...)` or `ag.sigmoid(...)` into `ag.cross_entropy` raises `ValueError` at CPU trace time instead of silently double-normalising.
- **Replay-safe checkpointing &amp; stateless RNG:** Marking a custom op `ag.custom_vjp(..., deterministic=False)` refuses placement inside a `recompute=True` checkpoint region at CPU trace time unless wrapped in `recompute=False`. Guard Python side effects with `ag.is_recomputing()`, and derive region-independent randomness with stateless counter keys (`ag.rng_key`, `ag.fold_in`, `ag.split_key`).

## When to use which

<div class="callout">
  <p>
    <strong>Use PyTorch</strong> when you need dynamic per-step control flow, rapid exploration across 2,000+ operators,
    or multi-node FSDP training. <strong>Use Sleek static-slab autograd</strong> when you want fixed-shape Blackwell
    single-GPU or NVLink 5 DDP training steps with a guaranteed VRAM ceiling, zero allocator overhead, and bit-exact cross-card verification &mdash;
    or keep your outer loop in PyTorch and call verified Sleek kernels through zero-copy <a href="/sleek/#zero-copy-dlpack-with-pytorch">DLPack</a>.
  </p>
</div>

## Minimal code example

### High-level `ag.Trainer` with `ag.checkpoint`

<div class="zone-row">{{< zone "cpu" "Works on Local CPU ($0.00)" >}} {{< zone "gpu" "Same code on Local GPU" >}}</div>

Pass NumPy arrays to run on CPU, or `sleek.Tensor(..., device="cuda")` to run as a single `CUDAGraph` on Blackwell:

```python
import sleek
from sleek import autograd as ag

def mlp_block(x, gamma, w_gate, w_up, w_down):
    h = ag.rms_norm(x, gamma, eps=1e-5)
    return x + ag.linear(ag.swiglu(ag.linear(h, w_gate), ag.linear(h, w_up)), w_down)

def loss_fn(x, targets, w_head, **layer_params):
    h = x
    for i in range(4):
        h = ag.checkpoint(
            mlp_block, h,
            layer_params[f"gamma_{i}"], layer_params[f"w_gate_{i}"],
            layer_params[f"w_up_{i}"], layer_params[f"w_down_{i}"],
            name=f"layer_{i}",
        )
    return ag.cross_entropy(ag.linear(h, w_head), targets)

tr = ag.Trainer(
    loss_fn,
    params=params,                                      # dict of NumPy arrays (CPU) or sleek CUDA tensors
    batch={
        "x": ag.spec((256, 512), sleek.bfloat16),
        "targets": ag.spec((256,), sleek.int32),
    },
    optimizer=ag.optim.AdamW(lr=3e-2, weight_decay=0.01, max_grad_norm=1.0),
    schedule=ag.schedule.wsd(lr=3e-2, warmup=10, total=1000, decay=100),
    runtime=ag.Runtime(pdl=True),
    micro_steps=2,                                      # static-arena grad accum, 0 loop allocs
)

info = tr.summary()                                     # 100% VRAM breakdown + graph_pool == 0
print(tr.liveness_report().explain())                   # why each transient tensor is alive at peak
loss = tr.step([micro_batch_0, micro_batch_1])          # single CUDAGraph replay on GPU
ckpt = tr.save("step.npz", meta={"step": tr.step_count})
tr.load(ckpt)                                           # in-place restore, 0-bit CUDAGraph resume
```

### Pure-functional `value_and_grad` + `float64` gradient check

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before ever touching a GPU, verify analytical gradients against central finite differences in `float64`:

```python
step = ag.value_and_grad(
    lambda x, gamma, w_gate, w_up, w_down: ag.mean_all(mlp_block(x, gamma, w_gate, w_up, w_down)),
    specs={"x": ((8, 16), "float32"), "gamma": ((16,), "float32"),
           "w_gate": ((32, 16), "float32"), "w_up": ((32, 16), "float32"), "w_down": ((16, 32), "float32")},
    argnums=(0, 1, 2, 3, 4),
)
report = step.check_grad(sample_inputs, eps=1e-4, rtol=1e-3, atol=1e-5)
assert report.passed                                    # float64 finite-diff verification on CPU
print(step.explain())                                   # prints exact SlabPlan byte savings & op schedule
```

See [The runtime](/docs/runtime/) for tensors, streams, and CUDA graphs, or [Remote B200 / B300 with `.so` Bundles &amp; Modal](/docs/guides/remote-modal/) to cross-compile and run on Modal for pennies.
