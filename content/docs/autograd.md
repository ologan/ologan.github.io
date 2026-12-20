---
title: "Static-Slab Autograd vs. PyTorch"
description: "How Sleek's static-slab autograd compares with PyTorch's dynamic tape: liveness-packed VRAM, zero loop allocations, single-CUDAGraph replay, and bit-exact cross-card parity."
url: "/docs/guides/autograd/"
weight: 25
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
      <td><strong>2,000+ ops &amp; multi-node distributed ecosystem</strong><br>(FSDP, DDP, Hugging Face Trainer)</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "focused Blackwell op set;<br>single-GPU slab" >}}</td>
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
  (no global tape, no monkey-patched tensor wrappers).
- `SlabPlan` computes exact birth and death intervals for every transient activation and packs non-overlapping buffers
  into **one contiguous VRAM slab** (`76–81%` smaller than naive unpacked buffers on 1–2 layer causal Transformers).
- Wrapping a block in `ag.checkpoint(fn, *args)` frees its internal activations immediately after the block's forward
  pass and rematerializes only the intermediates actually needed by backward &mdash; trimming peak slab VRAM a further
  `60%` on a 4-layer Transformer (`16.79 MB` vs. `41.98 MB`).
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
  `cosine_lr`, and `AdamW` weight update &mdash; into a single `CUDAGraph`.
- For `micro_steps > 1`, gradient accumulation reuses a static arena with zero allocations per micro-step.
- `tr.save()` and `tr.load()` write and restore zero-pickle `.npz` checkpoints directly into the existing GPU buffers
  in place, so the captured `CUDAGraph` resumes with `0`-bit divergence and no recapture.

## When to use which

<div class="callout">
  <p>
    <strong>Use PyTorch</strong> when you need dynamic per-step control flow, rapid exploration across 2,000+ operators,
    or multi-node FSDP/DDP training. <strong>Use Sleek static-slab autograd</strong> when you want fixed-shape Blackwell
    training steps with a guaranteed VRAM ceiling, zero allocator overhead, and bit-exact cross-card verification &mdash;
    or keep your outer loop in PyTorch and call verified Sleek kernels through zero-copy <a href="/sleek/#zero-copy-dlpack-with-pytorch">DLPack</a>.
  </p>
</div>

## Minimal code example

### High-level `ag.Trainer` with `ag.checkpoint`

<div class="zone-row">{{< zone "cpu" "Works on Local CPU ($0.00)" >}} {{< zone "gpu" "Same code on Local GPU" >}}</div>

Pass NumPy arrays to run on CPU, or `sleek.Tensor(..., device="cuda")` to run as a single `CUDAGraph` on Blackwell:

```python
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
        )
    return ag.cross_entropy(ag.linear(h, w_head), targets)

tr = ag.Trainer(
    loss_fn,
    params=params,                                      # dict of NumPy arrays (CPU) or sleek CUDA tensors
    batch_specs={"x": ((256, 512), "bfloat16"), "targets": ((256,), "int32")},
    lr=3e-2, weight_decay=0.01, max_grad_norm=1.0,
    warmup_steps=10, total_steps=1000, micro_steps=2,   # static-arena grad accum, 0 loop allocs
)

info = tr.summary()                                     # exact slab_peak_bytes known before step 0
loss = tr.step([micro_batch_0, micro_batch_1])          # single CUDAGraph replay on GPU
ckpt = tr.save("step.npz", meta={"step": tr.step_count})
tr.load(ckpt)                                           # in-place restore, 0-bit CUDAGraph resume
```

### Pure-functional `value_and_grad` + `float64` gradient check

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before ever touching a GPU, verify analytical gradients against central finite differences in `float64`:

```python
step = ag.value_and_grad(
    mlp_block,
    specs={"x": ((8, 16), "float32"), "gamma": ((16,), "float32"),
           "w_gate": ((32, 16), "float32"), "w_up": ((32, 16), "float32"), "w_down": ((16, 32), "float32")},
    argnums=(0, 1, 2, 3, 4),
)
report = step.check_grad(sample_inputs, eps=1e-4, rtol=1e-3, atol=1e-5)
assert report.passed                                    # float64 finite-diff verification on CPU
print(step.explain())                                   # prints exact SlabPlan byte savings & op schedule
```

See [The runtime](/docs/runtime/) for tensors, streams, and CUDA graphs, or [Remote B200 / B300 with `.so` Bundles &amp; Modal](/docs/guides/remote-modal/) to cross-compile and run on Modal for pennies.
