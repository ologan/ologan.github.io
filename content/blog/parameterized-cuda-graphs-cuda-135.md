---
title: "Teaching CUDA Graphs to Think on Their Feet"
slug: "parameterized-cuda-graphs-cuda-135"
date: 2026-12-20
draft: false
wave: 5
description: "Traditional CUDA graphs are cast in concrete: change a shape, a memory address, or an early-stop token and they break. How Sleek builds parameterised dynamic CUDA graphs on CUDA 13.5 across RTX 5070 Ti, B200, and B300: up to 4.3x faster blocks, 1.9x faster early-stopping decode, -69% peak VRAM, and 206x faster startup than torch.compile."
tags: ["blackwell", "cuda-graphs", "cuda-13-5", "inference", "autograd", "rust"]
---
**A modern NVIDIA Blackwell GPU can crunch an entire Transformer block in 50 microseconds -- yet
Python often spends 200 to 500 microseconds just deciding what to launch next. NVIDIA's built-in
cure is CUDA Graphs: record the whole chain of GPU operations once, then fire all of them with one
single command.**

There is just one catch: **traditional CUDA graphs are cast in concrete.** Change a prompt from
135 tokens to 136, hand the graph a fresh tensor sitting at a different memory address, or let a
language model stop early when it finishes a sentence -- and the concrete fractures. To cope,
modern AI stacks pile costly workarounds on top of concrete: hundreds of padded shape buckets
wasting up to half your compute, locked private memory pools inflating VRAM, host polling loops
overshooting past the end of a reply, and multi-second `torch.compile` stalls on cold start.

**What if a CUDA graph did not have to be cast in concrete?**

<figure class="figure-plate">
  <div class="figure-plate-frame" style="padding: 0.75rem 0;">
    <img class="figure-plate-img" src="/images/cuda-graphs-concrete-block.webp" width="1440" height="810" alt="Editorial illustration of a rigid computation graph encased in a cracking concrete block as mismatched geometric inputs strike from the left, while a flexible green dynamic graph breaks free on the right" style="border: 0;">
  </div>
  <figcaption class="figure-caption">Traditional CUDA graphs lock shapes, memory addresses, and control flow into concrete. Sleek breaks the graph free into a single reusable dynamic blueprint on CUDA 13.5.</figcaption>
</figure>

Across three generations of NVIDIA Blackwell silicon -- a desktop **RTX 5070 Ti** (`sm_120a`) and
cloud **NVIDIA B200** (`sm_100a`) and **B300** (`sm_103a`) GPUs (running the exact same portable
`sm_100f` binary unchanged on both B200 and B300 for **$0.19 combined**) -- here is what breaking
CUDA graphs out of concrete delivers today, 100% PyTorch-free:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">4.26&times;&ndash;4.28&times;</div>
    <div class="metric-label">Rotating-pool TMA SwiGLU<br>on B200 &amp; RTX 5070 Ti (<code>3.63&times;</code> B300)</div>
  </div>
  <div class="metric">
    <div class="metric-val">1.55&times;&ndash;1.90&times;</div>
    <div class="metric-label">1-launch <code>WHILE</code> early-EOS<br>0 overshoot passes across all 3 GPUs</div>
  </div>
  <div class="metric">
    <div class="metric-val">&minus;60.8% to &minus;68.8%</div>
    <div class="metric-label">VRAM saved<br><code>liveness_arena</code> on all 3 GPUs</div>
  </div>
  <div class="metric">
    <div class="metric-val">2.00&times; / 206&times;</div>
    <div class="metric-label">vs <code>torch.compile</code> (<code>reduce-oh</code>)<br>faster runtime / faster cold capture</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The story in five acts</strong> &mdash; each concept is introduced in plain English before the numbers:</p>
  <ol>
    <li><a href="#the-problem">Act 1 &middot; The problem: why traditional CUDA graphs are cast in concrete</a></li>
    <li><a href="#the-breakthrough">Act 2 &middot; The breakthrough: CUDA 13.5 primitives + parameterised dynamic graphs</a></li>
    <li><a href="#measured-across-three-gpus">Act 3 &middot; Measured across RTX 5070 Ti, B200, and B300 (full breakdown)</a>
      <ul>
        <li><a href="#tma-shipping-labels">Patching Blackwell's 128-byte TMA "shipping labels" vs <code>torch.compile</code></a></li>
        <li><a href="#liveness-arena">Cutting peak VRAM by 60%&ndash;69% with a shared liveness arena</a></li>
        <li><a href="#gpu-while-decode">Single-launch GPU <code>WHILE</code> decode (real LLMs, zero <code>nvcc</code>, zero overshoot)</a></li>
        <li><a href="#training-post-step">Folding custom training steps &amp; <code>MEMCPY_BATCH</code> into one graph</a></li>
        <li><a href="#under-the-hood-three-gpus">Three-GPU architectural sweep: RTX 5070 Ti vs B200 vs B300</a></li>
      </ul>
    </li>
    <li><a href="#five-real-traps">Act 4 &middot; Battle-tested reality: five CUDA 13.5 driver traps we hit &amp; guarded</a></li>
    <li><a href="#when-not-to-use">Act 5 &middot; Honest trade-offs &amp; how to reproduce every number</a></li>
  </ol>
</nav>

---

## Act 1: Why traditional CUDA graphs are cast in concrete {#the-problem}

{{< primer tone="slate" label="Concept · What is a CUDA graph?" >}}
Normally, when Python runs a neural network layer by layer, the CPU dispatches one small GPU job at
a time ("run RMSNorm", "run matrix multiply #1", "run SiLU", "run matrix multiply #2") down the
driver queue. For fast Blackwell kernels that finish in microseconds, the GPU spends more time
**waiting for the CPU** than doing maths.

A **CUDA graph** lets you press *Record* while running a sequence of GPU operations once, save the
entire dependency graph inside the driver, and replay all 200+ kernels later with **one single CPU
call**.
{{< /primer >}}

That works wonderfully in a static benchmark where every tensor keeps the exact same shape at the
exact same address forever. In real AI serving and training, however, rigid graphs smash straight
into three concrete walls:

1. **Changing shapes &rarr; combinatorial buckets and wasted compute.**
   Real prompts are not all 256 or 512 tokens long. Traditional serving engines cope by capturing
   dozens or hundreds of static "buckets" (64, 128, 256, 512, 1024, 2048...) sequentially at
   startup -- burning minutes on cold start -- and padding every real request up to the next
   bucket. A 135-token input padded into a 256-token bucket forces `+90%` padding overhead (nearly
   half of all GPU compute burned on dummy zeros).
2. **Moving memory addresses &rarr; extra copies and locked private VRAM pools.**
   When inputs arrive from a rotating request pool, a KV-cache page, or an upstream layer
   allocating fresh tensors, a frozen graph still points at yesterday's memory. Frameworks work
   around that by either copying inputs into fixed slots (burning bandwidth) or trapping every
   graph bucket inside its own locked private memory pool that cannot share VRAM with the rest of
   your programme.
3. **Unknown stop times &rarr; host polling and wasted overshoot passes.**
   When a language model generates text, nobody knows ahead of time whether it will finish at
   token 4 or token 64. Because a vanilla graph cannot loop on the GPU, serving loops replay chunks
   of `k` graphs (say `k = 8`) and ask the CPU to check for the end-of-sequence (`EOS`) token
   afterwards -- routinely executing 5 to 7 wasted full-model passes after the sentence already
   ended.

Put all three walls side by side against what a dynamic graph engine can do instead, and the whole
architecture snaps into focus:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame" style="padding: 1rem 0;">
    <a href="/images/parameterized-cuda-graphs.webp" target="_blank" rel="noopener" title="Open full-resolution Before vs. After diagram">
      <img class="figure-plate-img" src="/images/parameterized-cuda-graphs.webp" width="1600" height="900" alt="Before vs. After comparison of static-shape bucketed CUDA graphs versus parameterised dynamic-shape CUDA graphs: collapsing 250+ static buckets into 1 to 3 reusable symbolic templates with exact-fit execution, sub-microsecond per-node patching, and unified shared VRAM">
    </a>
  </div>
  <figcaption class="figure-caption"><strong>Fig. 1</strong> &mdash; Before vs. After: how parameterised dynamic CUDA graphs eliminate combinatorial shape buckets, padding waste, and locked private memory pools. Click to view full resolution.</figcaption>
</figure>

---

## Act 2: The breakthrough -- CUDA 13.5 primitives + parameterised dynamic graphs {#the-breakthrough}

So why wasn't everyone already doing the green side of Fig. 1 years ago? Because until recently,
the CUDA driver simply did not expose all the levers needed to mutate modern GPU graphs cleanly and
cheaply.

### What NVIDIA unlocked in CUDA 12.x &rarr; 13.5

Across CUDA 12.4 through **CUDA 13.5**, NVIDIA quietly shipped five low-level hardware and driver
primitives that change what a CUDA graph can be:

- **In-place live parameter patching (`cuGraphExecKernelNodeSetParams_v2`):** update a kernel's
  launch grid, scalar dimensions, and buffer pointers directly on an instantiated graph without
  re-capturing or re-instantiating.
- **Safe TMA address replacement (`cuTensorMapReplaceAddress`):** swap the base device address
  inside a 128-byte Hopper/Blackwell Tensor Memory Accelerator (`CUtensorMap`) descriptor in place,
  instead of rebuilding descriptors on the CPU every call.
- **GPU-driven conditional loops (`CU_GRAPH_COND_TYPE_WHILE` + `cuGraphAddChildGraphNode`):**
  wrap an entire captured multi-layer graph inside a GPU-controlled `WHILE` loop that checks its
  own stopping condition on-device.
- **Batched 1-D copies (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH` in CUDA 13.5):** coalesce many memory
  copies into a single graph node -- and toggle individual copies off dynamically by setting
  `size = 0` without altering graph topology.
- **Programmatic Dependent Launch edges (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`):** let a
  downstream kernel start its prologue while its predecessor finishes writing, trimming dead air
  between chained layers.

Those are raw C driver building blocks -- NVIDIA gives you the levers, not a Python dynamic-shape
graph compiler. That is where Sleek picks up the ball and runs with it.

### How Sleek turns those levers into `ParameterizedGraph`

Instead of casting a frozen concrete mould for every shape and buffer address, Sleek's
`ParameterizedGraph` builds **one editable blueprint** in pure-Python stdlib and compiles the hot
path down to a tiny, zero-allocation Rust engine (`crates/sleek-native`, `NativePatchExecutor`).

{{< primer tone="ochre" label="Analogy · Editable blueprint vs. concrete mould" >}}
Think of a standard CUDA graph like a rubber stamp carved with today's exact date and street
address -- tomorrow you have to carve a brand-new stamp. A **parameterised graph** is a single
precision stencil with sliding brass slots for the shape, grid, and memory addresses. Before
stamping, a flat Rust loop slides the updated values into the slots in **0.18 to 0.57 microseconds
per node** and presses the stamp once.
{{< /primer >}}

Here is how Sleek makes dynamic graphs both fast and impossible to misuse silently:

- **Trace once with symbolic placeholders (`SymInt`, `SymPtr`, `SymTensor`).** On the first call,
  Sleek traces your function symbolically and emits two compact artefacts: a flat Rust array of
  **safety guards** (alignment, divisibility, bounds) and a two-phase CSE bytecode programme
  (`SymExprProgram`) that recomputes every launch grid, arena offset, and patched parameter in
  Rust with zero Python allocations on the hot path.
- **Refuse silent concretisation loudly (`strict_trace=True`).** A classic footgun in graph
  tracers is accidentally calling `int(seq_len)` or `tensor.data_ptr()` during tracing, silently
  baking a stale constant into the graph. Sleek traps that immediately with
  `UnsafeConcretizationError` unless you explicitly guard (`ctx.guard_int(...)`) or pin
  (`address_pinned=True`) the value.
- **Prevent `2^K` cache explosion (`LocalDispatchScope`).** If `K` kernels inside a pipeline each
  choose between a fast 16-byte vectorised path and a scalar tail path, whole-graph caching
  multiplies into `2^K` variants. Sleek attaches those choices *locally to each individual node*
  and swaps only that node's `CUfunction` in Rust -- keeping **1 single graph**.
- **Progressive chunking hides patching latency (`chunking="auto"`).** On cold streams with 12 or
  more ops, Sleek splits the blueprint into geometric chunks (`4`, then `8`, then `12`...). Rust
  patches and launches chunk 0 immediately, then patches chunks 1 and 2 *while the GPU is already
  busy running chunk 0*.
- **Distributed-memory safe (`StaticAddress`).** Buffers registered with NCCL, NVSHMEM, or RDMA
  must never move. Mark them `address_pinned=True` (or `t.pin_address()`) and Sleek emits a
  `PinnedPtrEq` guard without ever rewriting their device address.

```python
import sleek
from sleek.graph import NativeKernel, ParameterizedGraph, ceil_div

k = NativeKernel(ptx_source, "vec_affine")

def pipeline(ctx, x, alpha):
    n = x.shape[0]
    g = (ceil_div(n, 256), 1, 1)
    h = ctx.alloc((n,), sleek.float32, name="hidden")
    out = ctx.alloc((n,), sleek.float32, name="out")
    ctx.launch(k, grid=g, block=(256, 1, 1), args=[h, x, alpha, 1.0, n])
    ctx.launch(k, grid=g, block=(256, 1, 1), args=[out, h, 0.5, 0.0, n])
    return out

pg = ParameterizedGraph(
    pipeline,
    dynamic_dims={0: (0,)},
    memory_mode="liveness_arena",
    chunking="auto",
)

# One blueprint serves arbitrary unbucketed lengths & fresh input pointers
for n in (37, 128, 333, 1024, 4097):
    y = pg(sleek.zeros((n,), dtype=sleek.float32, device="cuda"), 2.0)

print(sleek.explain(pg))
```

---

## Act 3: Measured across RTX 5070 Ti, B200, and B300 {#measured-across-three-gpus}

Every Sleek number below ran 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch`) under CUDA `13.5` with
all **11/11** graph capabilities active and verified **bit-for-bit (`0`-bit diff)** against eager
execution. For B200 and B300, we compiled **one** portable `sm_100f` bundle offline on CPU
(`$0.00`, `0 B` spills, `fence_lint=pass`) and ran that exact binary unchanged on both cloud GPUs
for **`$0.0904`** (B200) and **`$0.1025`** (B300) -- **`$0.19` combined**.

<div class="bench-panel bench-panel-wide" aria-label="Three-Blackwell-GPU visual scoreboard across RTX 5070 Ti, B200, and B300">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Baseline (eager / Poll-8 / static / VMM) = 100%</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Sleek CUDA 13.5 dynamic graph (shorter bar = faster or smaller)</span>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">RTX 5070 Ti</div>
        <span class="gpu-card-meta">16 GB &middot; sm_120a &middot; $0.00</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">TMA SwiGLU (rotating)</span>
          <span class="mini-pair-gain">4.28&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti TMA SwiGLU: 500.7 microseconds eager reduced to 116.9 microseconds with Sleek ParameterizedGraph (4.28x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">500.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 23.35%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">116.9 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>WHILE</code> Early-EOS (210-node)</span>
          <span class="mini-pair-gain">1.81&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti Early-EOS 210-node chain: 988 microseconds with Poll-8 reduced to 545 microseconds with 1-launch WHILE (1.81x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">988 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 55.16%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">545 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Mixed Peak VRAM</span>
          <span class="mini-pair-gain">&minus;68.8%</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti mixed graph and eager peak VRAM: 64.0 MiB static reduced to 20.0 MiB with liveness_arena (-68.8%)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">64.0 MiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 31.25%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">20.0 MiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">10-Node Patch vs VMM</span>
          <span class="mini-pair-gain">26&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti 10-node Rust SetParams vs 4 MiB VMM remap: 148.1 microseconds reduced to 5.69 microseconds (26x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">148.1 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 3.84%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">5.69 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B200</div>
        <span class="gpu-card-meta">178 GB &middot; sm_100a &middot; $0.09</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">TMA SwiGLU (rotating)</span>
          <span class="mini-pair-gain">4.26&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 TMA SwiGLU: 215.7 microseconds eager reduced to 50.6 microseconds with Sleek ParameterizedGraph (4.26x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">215.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 23.46%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">50.6 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>WHILE</code> Early-EOS (210-node)</span>
          <span class="mini-pair-gain">1.90&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 Early-EOS 210-node chain: 1,704 microseconds with Poll-8 reduced to 896 microseconds with 1-launch WHILE (1.90x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">1,704 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 52.58%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">896 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Mixed Peak VRAM</span>
          <span class="mini-pair-gain">&minus;68.8%</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 mixed graph and eager peak VRAM: 64.0 MiB static reduced to 20.0 MiB with liveness_arena (-68.8%)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">64.0 MiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 31.25%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">20.0 MiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">10-Node Patch vs VMM</span>
          <span class="mini-pair-gain">63&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 10-node Rust SetParams vs 4 MiB VMM remap: 143.1 microseconds reduced to 2.26 microseconds (63x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">143.1 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 1.58%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">2.26 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B300</div>
        <span class="gpu-card-meta">268 GB &middot; sm_103a &middot; $0.10</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">TMA SwiGLU (rotating)</span>
          <span class="mini-pair-gain">3.63&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 TMA SwiGLU: 175.3 microseconds eager reduced to 48.3 microseconds with Sleek ParameterizedGraph (3.63x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">175.3 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 27.55%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">48.3 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>WHILE</code> Early-EOS (210-node)</span>
          <span class="mini-pair-gain">1.85&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 Early-EOS 210-node chain: 1,255 microseconds with Poll-8 reduced to 677 microseconds with 1-launch WHILE (1.85x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">1,255 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 53.94%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">677 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Mixed Peak VRAM</span>
          <span class="mini-pair-gain">&minus;68.8%</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 mixed graph and eager peak VRAM: 64.0 MiB static reduced to 20.0 MiB with liveness_arena (-68.8%)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">64.0 MiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 31.25%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">20.0 MiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">10-Node Patch vs VMM</span>
          <span class="mini-pair-gain">91&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 10-node Rust SetParams vs 4 MiB VMM remap: 167.7 microseconds reduced to 1.85 microseconds (91x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">167.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 1.10%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1.85 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>Also verified across the sweep:</strong> Data-centre TMA SwiGLU (<code>2048 &times; 2048 &times; 4096</code>, 256 MiB L2 flush) runs at <strong>122.3 &mu;s</strong> on B200 (<strong>1.79&times;</strong>) and <strong>118.0 &mu;s</strong> on B300 (<strong>1.72&times;</strong>) with &minus;14.3% arena (48 vs 56 MiB); 6-block Triangle Attention cuts VRAM by <strong>&minus;60.8%</strong> on all three GPUs; and local 2-layer <code>nGPT</code> training hits <strong>1.25&times;</strong> (<strong>712k tok/s</strong>).
  </p>
</div>

### 3.1 Patching Blackwell's 128-byte TMA "shipping labels" vs `torch.compile` {#tma-shipping-labels}

{{< primer tone="slate" label="Concept · What is a TMA descriptor (CUtensorMap)?" >}}
On older GPUs, threads calculated memory addresses one element at a time using a plain 8-byte base
pointer. On Hopper and Blackwell GPUs, dedicated hardware called the **TMA engine** (Tensor Memory
Accelerator) copies entire 2-D or 4-D tiles straight from VRAM into fast on-chip memory in one shot.

To tell that hardware where to fetch from, the CPU hands the kernel a **128-byte "shipping label"**
called a `CUtensorMap` encoding base address, dimensions, strides, and swizzle pattern. Rebuilding
nine shipping labels on the CPU on every call is expensive; overwriting raw bytes blindly is
unsafe. NVIDIA's `cuTensorMapReplaceAddress` updates *only* the destination address cleanly in place.
{{< /primer >}}

When you drop any Sleek `@kernel`, CuTe-DSL kernel, or third-party library into `ParameterizedGraph`,
Sleek runs a **dual-capture probe** once at trace time: it captures the kernel with disjoint probe
buffers, diffs every parameter byte in Rust, recognises every 128-byte `CUtensorMap` via
`cuTensorMapReplaceAddress` round-trip verification, and **refuses loudly** if even one unexpected
byte differs.

We tested a complete BF16 **RMSNorm + SwiGLU MLP** (five kernels: `rms_norm_bf16`, three TMA
`bf16_gemm` projections, and `swiglu_bf16` -- **9 separate 128-byte TMA descriptors**) rotating
across **four disjoint GPU tensor pools** with a full **L2 cache flush** (`64 MiB` on desk,
`256 MiB` on B200/B300) before every timed run:

<div class="bench-panel bench-panel-wide" aria-label="BF16 TMA SwiGLU steady-state latency and cold capture comparison against PyTorch and torch.compile">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Sleek <code>ParameterizedGraph</code></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>PyTorch Eager (cuBLASLt)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-warn"></span><code>torch.compile</code> overhead</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Sleek Eager (rebuilds 9 TMA maps)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>Multi-second cold compile</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Steady-state latency (rotating pool)</div>
        <span class="visual-scale-note">L2 flushed &middot; linear scale</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek Eager</strong> <span class="bar-sub">(RTX 5070 Ti &middot; 9 host TMA maps)</span></span>
          <span class="bar-val">500.7 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti Sleek Eager: 500.7 microseconds">
          <span class="bar-fill bar-fill-muted" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><code>torch.compile(reduce-overhead)</code> <span class="bar-sub">(RTX 5070 Ti)</span></span>
          <span class="bar-val bar-val-warn">233.5 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti torch.compile reduce-overhead: 233.5 microseconds">
          <span class="bar-fill bar-fill-warn" style="width: 46.63%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><code>torch.compile(default)</code> <span class="bar-sub">(RTX 5070 Ti)</span></span>
          <span class="bar-val bar-val-warn">221.9 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti torch.compile default: 221.9 microseconds">
          <span class="bar-fill bar-fill-warn" style="width: 44.32%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>PyTorch Eager</strong> <span class="bar-sub">(RTX 5070 Ti &middot; cuBLASLt)</span></span>
          <span class="bar-val">150.8 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti PyTorch Eager: 150.8 microseconds">
          <span class="bar-fill bar-fill-mid" style="width: 30.12%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG &middot; RTX 5070 Ti</strong> <span class="bar-sub">(6.7 &mu;s patch)</span></span>
          <span class="bar-val bar-val-ok">116.9 &mu;s <span class="bar-mult bar-mult-ok">4.28&times; &middot; 2.00&times; vs ro</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti Sleek ParameterizedGraph: 116.9 microseconds (4.28x faster than Sleek eager, 2.00x faster than torch.compile reduce-overhead)">
          <span class="bar-fill bar-fill-ok" style="width: 23.35%;"></span>
        </div>
      </div>
      <div class="bar-subhead">Cloud Blackwell &middot; same portable <code>sm_100f</code> binary (same microsecond scale)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG &middot; B200</strong> <span class="bar-sub">(vs 215.7 &mu;s &middot; 3.45 &mu;s patch)</span></span>
          <span class="bar-val bar-val-ok">50.6 &mu;s <span class="bar-mult bar-mult-ok">4.26&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 Sleek ParameterizedGraph: 50.6 microseconds vs 215.7 microseconds eager (4.26x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 10.11%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG &middot; B300</strong> <span class="bar-sub">(vs 175.3 &mu;s &middot; 3.31 &mu;s patch)</span></span>
          <span class="bar-val bar-val-ok">48.3 &mu;s <span class="bar-mult bar-mult-ok">3.63&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 Sleek ParameterizedGraph: 48.3 microseconds vs 175.3 microseconds eager (3.63x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 9.65%;"></span>
        </div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Cold compile / capture startup</div>
        <span class="visual-scale-note">Exact linear scale</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><code>torch.compile(default)</code> <span class="bar-sub">(RTX 5070 Ti fresh cold)</span></span>
          <span class="bar-val bar-val-bad">2,367.3 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="torch.compile default cold compile time: 2,367.3 milliseconds">
          <span class="bar-fill bar-fill-bad" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><code>torch.compile(reduce-overhead)</code> <span class="bar-sub">(RTX 5070 Ti cold)</span></span>
          <span class="bar-val bar-val-warn">1,530.2 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="torch.compile reduce-overhead cold compile time: 1,530.2 milliseconds">
          <span class="bar-fill bar-fill-warn" style="width: 64.64%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>B200 / B300</strong> <span class="bar-sub">(first-touch cold)</span></span>
          <span class="bar-val bar-val-ok">47.5&ndash;58.6 ms <span class="bar-mult bar-mult-ok">26&times;&ndash;50&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Sleek ParameterizedGraph first-touch cold capture on B200 and B300: 47.5 to 58.6 milliseconds (2.48% of torch.compile default)">
          <span class="bar-fill bar-fill-ok" style="width: 2.48%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>RTX 5070 Ti</strong> <span class="bar-sub">(cold capture)</span></span>
          <span class="bar-val bar-val-ok">7.4 ms <span class="bar-mult bar-mult-ok">206&times;&ndash;320&times; faster</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Sleek ParameterizedGraph cold capture on RTX 5070 Ti: 7.4 milliseconds (0.31% of torch.compile default)">
          <span class="bar-fill bar-fill-ok" style="width: 0.31%; min-width: 3px;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>B200 / B300</strong> <span class="bar-sub">(warm capture)</span></span>
          <span class="bar-val bar-val-ok">4.9&ndash;5.5 ms <span class="bar-mult bar-mult-ok">278&times;&ndash;483&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Sleek ParameterizedGraph warm capture on B200 and B300: 4.9 to 5.5 milliseconds (0.23% of torch.compile default)">
          <span class="bar-fill bar-fill-ok" style="width: 0.23%; min-width: 2px;"></span>
        </div>
      </div>
      <div class="zoom-callout">
        <span class="zoom-badge zoom-badge-ok">206&times;&ndash;320&times; faster</span>
        <span>
          At true linear scale, Sleek's <strong>7.4 ms</strong> RTX 5070 Ti capture is <strong>0.31%</strong> of <code>torch.compile(default)</code> (2,367 ms) and <strong>0.48%</strong> of <code>reduce-overhead</code> (1,530 ms). Every Sleek run verifies bit-exact (<code>0</code>-bit diff); PyTorch's CUDAGraphTrees runs at <code>235.5 &mu;s</code> static / <code>237.6 &mu;s</code> rotating.
        </span>
      </div>
    </div>
  </div>
</div>

Even at larger data-centre dimensions (`M = 2048, K = 2048, F = 4096`, `256 MiB` L2 flush), the
exact same `sm_100f` binary cuts latency from `219.2 µs` to **`122.3 µs`** on **B200**
(**`1.79×`**) and from `202.8 µs` to **`118.0 µs`** on **B300** (**`1.72×`**)
with `3.3–3.8 µs` Rust patching and `4.9–5.5 ms` capture time.

### 3.2 Cutting peak VRAM by 60%&ndash;69% with a shared liveness arena {#liveness-arena}

{{< primer tone="sage" label="Concept · What is a liveness arena?" >}}
Suppose a 6-layer stack produces intermediate buffers `A`, `B`, `C`, `D`, `E`, `F` one after
another. Once layer 2 finishes reading `A` to produce `B`, `A` is dead -- nothing will ever read it
again.

A **liveness arena** works like a well-run hotel: instead of keeping 6 separate rooms locked and
mostly empty inside a private graph pool, Sleek computes each tensor's exact check-in and check-out
step (interval graph colouring), packs them into **one compact shared slab**, and returns that slab
to the stream pool the instant the graph launches.
{{< /primer >}}

- **Mixed graph + eager peak VRAM (`12 × 4 MiB` chain alongside live eager work):** Static
  pinned graph peaks at `64.0 MiB` (`44.0 MiB` intermediates). Sleek `liveness_arena` (releasing
  capture probes immediately after tracing) drops peak delta to **`20.0 MiB`** (**&minus;68.8%**,
  arena `8.0` vs `44.0 MiB` = **&minus;81.8%**) identically on **RTX 5070 Ti**, **B200**, and **B300**.
- **6-Block Zero-Copy Triangle Attention (`ctx.call_attention`, Evoformer-style stack):** Building
  on [our earlier Triangle Attention post](/blog/triangle-attention-on-sleek/), chaining **6
  blocks** inside `ParameterizedGraph(..., memory_mode="liveness_arena")` packs all 6 output and
  `LSE` buffers into **3 arena colours** and live-patches all **24 `tcgen05` TMA descriptors** in
  `5.0–6.5 µs` on B200/B300:

<div class="bench-panel bench-panel-wide" aria-label="Shared liveness_arena VRAM savings and 6-block Zero-Copy Triangle Attention latency across RTX 5070 Ti, B200, and B300">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Kept memory / Eager baseline</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>Eliminated VRAM waste</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Sleek <code>liveness_arena</code> / <code>ParameterizedGraph</code></span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">VRAM saved by <code>liveness_arena</code></div>
        <span class="visual-scale-note">Exact linear scale</span>
      </div>
      <div class="bar-subhead bar-subhead-first">Mixed graph + eager peak VRAM (12 &times; 4 MiB &middot; identical on all 3 GPUs)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Static pinned graph</strong> <span class="bar-sub">(44.0 MiB private pool)</span></span>
          <span class="bar-val">64.0 MiB</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="Static pinned graph peak VRAM: 64.0 MiB total (20.0 MiB live plus 44.0 MiB eliminated by liveness_arena)">
          <span class="seg seg-keep" style="width: 31.25%;" title="Retained peak delta: 20.0 MiB"><span>20 MiB</span></span>
          <span class="seg seg-waste" style="width: 68.75%;" title="Eliminated by liveness_arena: 44.0 MiB"><span>&minus;44.0 MiB freed</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek <code>liveness_arena</code></strong> <span class="bar-sub">(arena 8 vs 44 MiB)</span></span>
          <span class="bar-val bar-val-ok">20.0 MiB <span class="bar-mult bar-mult-ok">&minus;68.8%</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Sleek liveness_arena peak VRAM: 20.0 MiB (-68.8% vs static pinned graph)">
          <span class="bar-fill bar-fill-ok" style="width: 31.25%;"></span>
        </div>
      </div>
      <div class="bar-subhead">6-Block Triangle Attention arena (3 colours &middot; bias + key_mask)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>DC <code>N=128, S=512</code> &middot; Naive</strong> <span class="bar-sub">(B200 &amp; B300)</span></span>
          <span class="bar-val">166.0 MiB</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="Data-centre 6-block Triangle Attention naive arena: 166.0 MiB total (65.0 MiB needed plus 101.0 MiB saved)">
          <span class="seg seg-keep" style="width: 39.16%;" title="Packed arena: 65.0 MiB"><span>65 MiB</span></span>
          <span class="seg seg-waste" style="width: 60.84%;" title="VRAM saved: 101.0 MiB"><span>101 MiB saved</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>DC <code>N=128, S=512</code> &middot; Packed</strong> <span class="bar-sub">(3 colours)</span></span>
          <span class="bar-val bar-val-ok">65.0 MiB <span class="bar-mult bar-mult-ok">&minus;60.8%</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Data-centre 6-block Triangle Attention packed arena: 65.0 MiB (-60.8%)">
          <span class="bar-fill bar-fill-ok" style="width: 39.16%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Desk <code>N=64, S=256</code> &middot; Naive</strong> <span class="bar-sub">(all 3 GPUs)</span></span>
          <span class="bar-val">41.50 MiB</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="Desktop 6-block Triangle Attention naive arena: 41.50 MiB (16.25 MiB needed plus 25.25 MiB saved)">
          <span class="seg seg-keep" style="width: 9.79%;"></span>
          <span class="seg seg-waste" style="width: 15.21%;" title="25.25 MiB saved"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Desk <code>N=64, S=256</code> &middot; Packed</strong> <span class="bar-sub">(saves 25.3 MiB)</span></span>
          <span class="bar-val bar-val-ok">16.25 MiB <span class="bar-mult bar-mult-ok">&minus;60.8%</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="Desktop 6-block Triangle Attention packed arena: 16.25 MiB (-60.8%)">
          <span class="bar-fill bar-fill-ok" style="width: 9.79%;"></span>
        </div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">6-Block Triangle Attention latency</div>
        <span class="visual-scale-note">N=64, S=256 &middot; linear scale</span>
      </div>
      <div class="bar-subhead bar-subhead-first">RTX 5070 Ti (sm_120a)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Eager 6-block stack</span>
          <span class="bar-val">1.258 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 6-block Triangle Attention eager: 1.258 milliseconds">
          <span class="bar-fill bar-fill-muted" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG</strong> <span class="bar-sub">(7.51 &mu;s patch)</span></span>
          <span class="bar-val bar-val-ok">1.124 ms <span class="bar-mult bar-mult-ok">1.12&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 6-block Triangle Attention Sleek ParameterizedGraph: 1.124 milliseconds (1.12x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 89.35%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B200 (sm_100a &middot; 24 live TMA descriptors)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Eager 6-block stack</span>
          <span class="bar-val">0.601 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 6-block Triangle Attention eager: 0.601 milliseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 47.77%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG</strong> <span class="bar-sub">(24 TMA in 5.05 &mu;s)</span></span>
          <span class="bar-val bar-val-ok">0.550 ms <span class="bar-mult bar-mult-ok">1.09&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 6-block Triangle Attention Sleek ParameterizedGraph: 0.550 milliseconds (1.09x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 43.72%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B300 (sm_103a &middot; 24 live TMA descriptors)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Eager 6-block stack</span>
          <span class="bar-val">0.567 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 6-block Triangle Attention eager: 0.567 milliseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 45.07%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Sleek PG</strong> <span class="bar-sub">(24 TMA in 6.10 &mu;s)</span></span>
          <span class="bar-val bar-val-ok">0.521 ms <span class="bar-mult bar-mult-ok">1.09&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 6-block Triangle Attention Sleek ParameterizedGraph: 0.521 milliseconds (1.09x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 41.41%;"></span>
        </div>
      </div>
      <p class="bench-footnote">
        <strong>Data-centre shape (<code>N=128, S=512</code>):</strong> B200 drops <code>3.604 &rarr; 3.549 ms</code> (<code>1.02&times;</code>, <code>5.82 &mu;s</code> patch) and B300 drops <code>3.440 &rarr; 3.395 ms</code> (<code>1.01&times;</code>, <code>6.45 &mu;s</code> patch) while freeing <strong>101 MiB</strong> of VRAM.
      </p>
    </div>
  </div>
</div>

### 3.3 Single-launch GPU `WHILE` decode (real LLMs, zero `nvcc`, zero overshoot) {#gpu-while-decode}

{{< primer tone="slate" label="Concept · GPU-driven WHILE loops & PDL edges" >}}
1. **Conditional `WHILE` graph nodes.** Instead of making the CPU replay chunks of 8 graphs and
   poll for `EOS`, CUDA lets you nest an entire 30-layer decode graph inside a **GPU-controlled
   `WHILE` loop**. A 1-thread GPU kernel checks the newest token after every step and flips
   `cudaGraphSetConditional` to `0` the instant `EOS` appears. One CPU launch generates the entire
   reply with **zero** mid-generation host syncs and **zero** overshoot passes.
2. **Programmatic Dependent Launch (PDL) edges.** Instead of waiting for kernel A to drain
   completely before kernel B begins setup, PDL edges (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`) let
   kernel B run its prologue early and wait on a fast hardware fence (`griddepcontrol.wait`) right
   before reading kernel A's output.
{{< /primer >}}

Normally, calling `cudaGraphSetConditional` requires compiling CUDA C++ with `nvcc`. Sleek avoids
that completely: our pure-PTX 8.4 control kernels in `sleek.graph.conditional` declare
`.extern .func cudaGraphSetConditional` directly and load through the CUDA driver JIT
(`cuModuleLoadData`) -- **zero `nvcc`**, shipping straight out of a 3 MB wheel.

Wired directly into `sleek.models.CausalLM.generate(...)` alongside verified-safe PDL edges and
opt-in graphed prefill (`1.12×–1.17×` on MobileLLM-R1-140M):

<div class="bench-panel bench-panel-wide" aria-label="Single-launch GPU WHILE decode on real Hugging Face LLMs and 210-node Early-EOS chain across RTX 5070 Ti, B200, and B300">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Eager / useful decode steps</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>Wasted Poll-8 overshoot passes</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>1-launch GPU <code>WHILE</code> + PDL (0 overshoot)</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Real Hugging Face LLMs (RTX 5070 Ti)</div>
        <span class="visual-scale-note">Zero PyTorch &middot; exact parity</span>
      </div>
      <div class="bar-subhead bar-subhead-first">64-token generation (Eager &rarr; 1-launch <code>WHILE</code>)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>SmolLM2-135M</strong> Eager <span class="bar-sub">(30 layers &middot; 213 nodes)</span></span>
          <span class="bar-val">113.2 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="SmolLM2-135M 64-token eager generation: 113.2 milliseconds">
          <span class="bar-fill bar-fill-muted" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>SmolLM2-135M</strong> <code>WHILE</code> + PDL <span class="bar-sub">(1,309 tok/s)</span></span>
          <span class="bar-val bar-val-ok">53.1 ms <span class="bar-mult bar-mult-ok">2.13&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="SmolLM2-135M 64-token 1-launch WHILE plus PDL: 53.1 milliseconds (2.13x faster, 1,309 tokens per second)">
          <span class="bar-fill bar-fill-ok" style="width: 46.91%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>MobileLLM-R1-140M</strong> Eager <span class="bar-sub">(15L &middot; 138 nodes)</span></span>
          <span class="bar-val">97.4 ms</span>
        </div>
        <div class="bar-track" role="img" aria-label="MobileLLM-R1-140M 64-token eager generation: 97.4 milliseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 86.04%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>MobileLLM-R1-140M</strong> <code>WHILE</code> <span class="bar-sub">(1,546 tok/s)</span></span>
          <span class="bar-val bar-val-ok">44.5 ms <span class="bar-mult bar-mult-ok">2.19&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="MobileLLM-R1-140M 64-token 1-launch WHILE plus PDL: 44.5 milliseconds (2.19x faster, 1,546 tokens per second)">
          <span class="bar-fill bar-fill-ok" style="width: 39.31%;"></span>
        </div>
      </div>
      <div class="bar-subhead">Early-EOS at step 4 (Poll-8 &rarr; 1-launch <code>WHILE</code>)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>SmolLM2-135M</strong> Poll-8 <span class="bar-sub">(5 wasted overshoot passes)</span></span>
          <span class="bar-val">10.45 ms</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="SmolLM2-135M Early-EOS Poll-8: 10.45 milliseconds including 5 wasted overshoot passes">
          <span class="seg seg-keep" style="width: 64.50%;" title="Useful decode steps"><span>useful</span></span>
          <span class="seg seg-waste" style="width: 35.50%;" title="5 wasted overshoot passes"><span>5 overshoot</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>SmolLM2-135M</strong> 1-launch <code>WHILE</code> <span class="bar-sub">(0 overshoot)</span></span>
          <span class="bar-val bar-val-ok">6.74 ms <span class="bar-mult bar-mult-ok">1.55&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="SmolLM2-135M Early-EOS 1-launch WHILE: 6.74 milliseconds (1.55x faster, zero overshoot)">
          <span class="bar-fill bar-fill-ok" style="width: 64.50%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>MobileLLM-R1-140M</strong> Poll-8 <span class="bar-sub">(5 wasted passes)</span></span>
          <span class="bar-val">8.09 ms</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="MobileLLM-R1-140M Early-EOS Poll-8: 8.09 milliseconds including 5 wasted overshoot passes">
          <span class="seg seg-keep" style="width: 48.13%;" title="Useful decode steps"><span>useful</span></span>
          <span class="seg seg-waste" style="width: 29.28%;" title="5 wasted overshoot passes"><span>5 overshoot</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>MobileLLM-R1-140M</strong> 1-launch <code>WHILE</code> <span class="bar-sub">(0 overshoot)</span></span>
          <span class="bar-val bar-val-ok">5.03 ms <span class="bar-mult bar-mult-ok">1.61&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="MobileLLM-R1-140M Early-EOS 1-launch WHILE: 5.03 milliseconds (1.61x faster, zero overshoot)">
          <span class="bar-fill bar-fill-ok" style="width: 48.13%;"></span>
        </div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">210-Node Early-EOS across 3 GPUs</div>
        <span class="visual-scale-note">Step 4 of 64 &middot; linear scale</span>
      </div>
      <div class="bar-subhead bar-subhead-first">RTX 5070 Ti (sm_120a)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Host Poll-8 <span class="bar-sub">(overshoots past EOS)</span></span>
          <span class="bar-val">988 &mu;s</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="RTX 5070 Ti 210-node Early-EOS Poll-8: 988 microseconds (545 useful plus 443 wasted overshoot)">
          <span class="seg seg-keep" style="width: 31.98%;"><span>545</span></span>
          <span class="seg seg-waste" style="width: 26.00%;" title="Wasted overshoot: 443 microseconds"><span>+443</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>1-launch GPU <code>WHILE</code></strong> <span class="bar-sub">(0 overshoot)</span></span>
          <span class="bar-val bar-val-ok">545 &mu;s <span class="bar-mult bar-mult-ok">1.81&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 210-node Early-EOS 1-launch WHILE: 545 microseconds (1.81x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 31.98%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B200 (sm_100a)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Host Poll-8 <span class="bar-sub">(overshoots past EOS)</span></span>
          <span class="bar-val">1,704 &mu;s</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B200 210-node Early-EOS Poll-8: 1,704 microseconds (896 useful plus 808 wasted overshoot)">
          <span class="seg seg-keep" style="width: 52.58%;"><span>896 &mu;s useful</span></span>
          <span class="seg seg-waste" style="width: 47.42%;" title="Wasted overshoot: 808 microseconds"><span>+808 &mu;s wasted</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>1-launch GPU <code>WHILE</code></strong> <span class="bar-sub">(0 overshoot)</span></span>
          <span class="bar-val bar-val-ok">896 &mu;s <span class="bar-mult bar-mult-ok">1.90&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 210-node Early-EOS 1-launch WHILE: 896 microseconds (1.90x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 52.58%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B300 (sm_103a)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Host Poll-8 <span class="bar-sub">(overshoots past EOS)</span></span>
          <span class="bar-val">1,255 &mu;s</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B300 210-node Early-EOS Poll-8: 1,255 microseconds (677 useful plus 578 wasted overshoot)">
          <span class="seg seg-keep" style="width: 39.73%;"><span>677 &mu;s</span></span>
          <span class="seg seg-waste" style="width: 33.92%;" title="Wasted overshoot: 578 microseconds"><span>+578 wasted</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>1-launch GPU <code>WHILE</code></strong> <span class="bar-sub">(0 overshoot)</span></span>
          <span class="bar-val bar-val-ok">677 &mu;s <span class="bar-mult bar-mult-ok">1.85&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 210-node Early-EOS 1-launch WHILE: 677 microseconds (1.85x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 39.73%;"></span>
        </div>
      </div>
      <p class="bench-footnote">
        <strong>Verified-safe PDL edges:</strong> <code>SmolLM2-135M</code> trims sustained decode <code>0.793 &rarr; 0.764 ms/tok</code> (<code>212</code> PDL edges); <code>MobileLLM-R1-140M</code> trims <code>0.663 &rarr; 0.647 ms/tok</code> (<code>107</code> PDL edges) plus <code>1.12&times;&ndash;1.17&times;</code> opt-in graphed prefill.
      </p>
    </div>
  </div>
</div>

```python
from sleek.models import CausalLM, InferenceWorkspace

model = CausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", device="cuda")
ws = InferenceWorkspace.allocate(
    model.cfg, max_seq=1024, max_prefill=512, device="cuda"
)

# One GPU launch runs the whole decode loop and halts on exact EOS (0 overshoot)
tokens = model.generate(
    prompt_ids, ws, max_new_tokens=64, use_graph=True, use_while_graph=True
)
```

### 3.4 Folding custom training steps &amp; `MEMCPY_BATCH` into one graph {#training-post-step}

{{< primer tone="ochre" label="Concept · post_step_fn & CUDA 13.5 MEMCPY_BATCH" >}}
1. **`Trainer(..., post_step_fn=...)`** captures custom post-optimiser work (EMA updates, weight
   clamping, hyperspherical retraction) directly inside Sleek's single training `CUDAGraph` under a
   named `post_step` region instead of launching kernels eagerly from Python after every step.
2. **CUDA 13.5 `MEMCPY_BATCH` (`cuMemcpyBatchAsync_v2`)** coalesces multiple independent memory
   copies (like loading `ids`, `targets`, `offsets`, `positions`, and `seed` into graph slots) into
   **one single driver call** -- and lets dynamic graphs disable individual copies via `size = 0`.
{{< /primer >}}

On our 2-layer **nGPT** normalised-Transformer training experiment on FineWeb-Edu (`B = 16, T = 256`,
4,096 tokens/step, RTX 5070 Ti), every optimiser step must project 16 weight matrices back onto the
unit hypersphere:

<div class="bench-panel bench-panel-wide" aria-label="nGPT 2-layer single-graph training step and CUDA 13.5 MEMCPY_BATCH batch load comparison">
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title"><code>nGPT</code> 2-layer training step</div>
        <span class="visual-scale-note">FineWeb-Edu &middot; RTX 5070 Ti</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>369-node graph + 16 eager retracts</strong></span>
          <span class="bar-val">7.220 ms</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="nGPT 2-layer step before post_step_fn: 7.220 milliseconds (5.753 ms graph plus 1.467 ms from 16 eager weight retractions)">
          <span class="seg seg-keep" style="width: 79.68%;"><span>5.75 ms graph</span></span>
          <span class="seg seg-waste" style="width: 20.32%;" title="16 eager Python retracts: +1.467 ms"><span>16 eager</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>385-node single graph (<code>post_step_fn</code>)</strong> <span class="bar-sub">(712k tok/s)</span></span>
          <span class="bar-val bar-val-ok">5.753 ms <span class="bar-mult bar-mult-ok">1.25&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="nGPT 2-layer step with post_step_fn: 5.753 milliseconds (1.25x faster, 712,000 tokens per second, less than 1e-6 loss parity)">
          <span class="bar-fill bar-fill-ok" style="width: 79.68%;"></span>
        </div>
      </div>
      <p class="bench-footnote">
        <code>B = 16, T = 256</code> (4,096 tokens/step) on a desktop GPU, <code>&lt; 1e-6</code> exact loss parity.
      </p>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">5-tensor batch load (<code>MEMCPY_BATCH</code>)</div>
        <span class="visual-scale-note">Exact linear scale</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">RTX 5070 Ti &middot; <code>5&times; copy_</code></span>
          <span class="bar-val">33.04 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 5 separate copy calls: 33.04 microseconds">
          <span class="bar-fill bar-fill-muted" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>RTX 5070 Ti &middot; <code>1&times; MEMCPY_BATCH</code></strong></span>
          <span class="bar-val bar-val-ok">26.30 &mu;s <span class="bar-mult bar-mult-ok">1.26&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti single MEMCPY_BATCH call: 26.30 microseconds (1.26x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 79.60%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">NVIDIA B300 &middot; <code>5&times; copy_</code></span>
          <span class="bar-val">19.57 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 5 separate copy calls: 19.57 microseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 59.23%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>NVIDIA B300 &middot; <code>1&times; MEMCPY_BATCH</code></strong></span>
          <span class="bar-val bar-val-ok">17.65 &mu;s <span class="bar-mult bar-mult-ok">1.11&times;</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 single MEMCPY_BATCH call: 17.65 microseconds (1.11x faster)">
          <span class="bar-fill bar-fill-ok" style="width: 53.42%;"></span>
        </div>
      </div>
      <p class="bench-footnote">
        B200 batch load: <code>29.15 &rarr; 28.13 &mu;s</code> (<code>1.04&times;</code>). Dynamic 32-copy updates (16 toggled off via <code>size = 0</code>): <code>20.49 &mu;s</code> (5070 Ti), <strong><code>10.50 &mu;s</code></strong> (B200), <strong><code>9.23 &mu;s</code></strong> (B300).
      </p>
    </div>
  </div>
</div>

### 3.5 Three-GPU architectural sweep: RTX 5070 Ti vs B200 vs B300 {#under-the-hood-three-gpus}

Side-by-side primitives across all three Blackwell tiers (`scripts/run_r80_modal_b200_b300.py`,
all running CUDA `13.5` with `11/11` capabilities active):

<div class="bench-panel bench-panel-wide" aria-label="Three-GPU architectural sweep: Rust SetParams vs VMM remap and 9-length unbucketed cold-stream sweep across RTX 5070 Ti, B200, and B300">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Sleek Rust <code>SetParams</code> / Progressive <code>[4,8,12]</code></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>Monolithic PG (single chunk)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>5-bucket static baseline</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-warn"></span>VMM remap / unhidden stall</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>Peak VMM remap cost</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Host <code>SetParams</code> vs 4 MiB VMM remap</div>
        <span class="visual-scale-note">Exact linear scale</span>
      </div>
      <div class="bar-subhead bar-subhead-first">4 MiB VMM virtual-memory remap (baseline)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>NVIDIA B300</strong> &middot; VMM 4 MiB remap</span>
          <span class="bar-val bar-val-bad">167.7 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 VMM 4 MiB remap: 167.7 microseconds">
          <span class="bar-fill bar-fill-bad" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>RTX 5070 Ti</strong> &middot; VMM 4 MiB remap</span>
          <span class="bar-val bar-val-warn">148.1 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti VMM 4 MiB remap: 148.1 microseconds">
          <span class="bar-fill bar-fill-warn" style="width: 88.31%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>NVIDIA B200</strong> &middot; VMM 4 MiB remap</span>
          <span class="bar-val bar-val-warn">143.1 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 VMM 4 MiB remap: 143.1 microseconds">
          <span class="bar-fill bar-fill-warn" style="width: 85.33%;"></span>
        </div>
      </div>
      <div class="bar-subhead">Sleek Rust <code>SetParams</code> &middot; 10 nodes (same microsecond scale)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>RTX 5070 Ti</strong> <span class="bar-sub">(0.57 &mu;s/node &middot; 100 nodes: 39.3 &mu;s)</span></span>
          <span class="bar-val bar-val-ok">5.69 &mu;s <span class="bar-mult bar-mult-ok">26&times; faster</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 10-node Rust SetParams: 5.69 microseconds (26x faster than VMM remap)">
          <span class="bar-fill bar-fill-ok" style="width: 3.39%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>NVIDIA B200</strong> <span class="bar-sub">(0.23 &mu;s/node &middot; 100 nodes: 18.9 &mu;s)</span></span>
          <span class="bar-val bar-val-ok">2.26 &mu;s <span class="bar-mult bar-mult-ok">63&times; faster</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 10-node Rust SetParams: 2.26 microseconds (63x faster than VMM remap)">
          <span class="bar-fill bar-fill-ok" style="width: 1.35%; min-width: 3px;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>NVIDIA B300</strong> <span class="bar-sub">(0.18 &mu;s/node &middot; 100 nodes: 16.6 &mu;s)</span></span>
          <span class="bar-val bar-val-ok">1.85 &mu;s <span class="bar-mult bar-mult-ok">91&times; faster</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 10-node Rust SetParams: 1.85 microseconds (91x faster than VMM remap)">
          <span class="bar-fill bar-fill-ok" style="width: 1.10%; min-width: 3px;"></span>
        </div>
      </div>
      <div class="zoom-callout">
        <span class="zoom-badge zoom-badge-ok">26&times;&ndash;91&times; faster</span>
        <span>
          At true linear scale, direct Rust <code>cuGraphExecKernelNodeSetParams_v2</code> takes <strong>1.1%&ndash;3.8%</strong> of a single 4 MiB VMM remap (143&ndash;168 &mu;s) and scales cleanly to 100 nodes in <code>16.6&ndash;39.3 &mu;s</code>.
        </span>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">9-length cold sweep (24 ops, T=64..2048)</div>
        <span class="visual-scale-note">Exact linear scale</span>
      </div>
      <div class="bar-subhead bar-subhead-first">RTX 5070 Ti (sm_120a &middot; $0.00 local)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">5-bucket static <span class="bar-sub">(padded)</span></span>
          <span class="bar-val">2,053 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 9-length sweep 5-bucket static: 2,053 microseconds">
          <span class="bar-fill bar-fill-muted" style="width: 100%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Monolithic PG <span class="bar-sub">(1 chunk)</span></span>
          <span class="bar-val">1,537 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 9-length sweep monolithic ParameterizedGraph: 1,537 microseconds">
          <span class="bar-fill bar-fill-mid" style="width: 74.87%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Progressive <code>[4, 8, 12]</code></strong> <span class="bar-sub">(0% padding)</span></span>
          <span class="bar-val bar-val-ok">1,371 &mu;s <span class="bar-mult bar-mult-ok">&minus;33.2% vs bucket</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="RTX 5070 Ti 9-length sweep progressive chunking: 1,371 microseconds (-33.2% vs 5-bucket)">
          <span class="bar-fill bar-fill-ok" style="width: 66.78%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B200 (sm_100a &middot; $0.09 Modal)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Monolithic PG <span class="bar-sub">(patch stall exposed)</span></span>
          <span class="bar-val bar-val-warn">1,587 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 9-length sweep monolithic ParameterizedGraph: 1,587 microseconds">
          <span class="bar-fill bar-fill-warn" style="width: 77.30%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">5-bucket static <span class="bar-sub">(padded)</span></span>
          <span class="bar-val">1,234 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 9-length sweep 5-bucket static: 1,234 microseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 60.11%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Progressive <code>[4, 8, 12]</code></strong> <span class="bar-sub">(0% pad)</span></span>
          <span class="bar-val bar-val-ok">1,277 &mu;s <span class="bar-mult bar-mult-ok">&minus;19.6% vs mono</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B200 9-length sweep progressive chunking: 1,277 microseconds (-19.6% vs monolithic)">
          <span class="bar-fill bar-fill-ok" style="width: 62.20%;"></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B300 (sm_103a &middot; $0.10 Modal)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">5-bucket static <span class="bar-sub">(padded)</span></span>
          <span class="bar-val">1,160 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 9-length sweep 5-bucket static: 1,160 microseconds">
          <span class="bar-fill bar-fill-muted-2" style="width: 56.50%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name">Monolithic PG <span class="bar-sub">(1 chunk)</span></span>
          <span class="bar-val">1,131 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 9-length sweep monolithic ParameterizedGraph: 1,131 microseconds">
          <span class="bar-fill bar-fill-mid" style="width: 55.09%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Progressive <code>[4, 8, 12]</code></strong> <span class="bar-sub">(0% padding)</span></span>
          <span class="bar-val bar-val-ok">1,099 &mu;s <span class="bar-mult bar-mult-ok">&minus;5.2% vs bucket</span></span>
        </div>
        <div class="bar-track" role="img" aria-label="NVIDIA B300 9-length sweep progressive chunking: 1,099 microseconds (-5.2% vs 5-bucket)">
          <span class="bar-fill bar-fill-ok" style="width: 53.53%;"></span>
        </div>
      </div>
    </div>
  </div>
</div>

Progressive geometric chunking (`[4, 8, 12]`) consistently hides CPU patching latency behind GPU
execution on every card -- beating monolithic patching by **`10.8%`** on RTX 5070 Ti, **`19.6%`**
on B200, and **`2.8%`** on B300, while serving all 9 unbucketed lengths from **1 variant with 0%
padding waste**.

---

## Act 4: Battle-tested reality -- five CUDA 13.5 driver traps we hit &amp; guarded {#five-real-traps}

{{< primer tone="rust" label="Field Notes · Systems-level war stories" >}}
If you only want the high-level takeaways, jump straight to Act 5. If you build CUDA runtimes
yourself, these five live traps we hit on CUDA 13.5 (`620.85.02`) may save you days of debugging.
{{< /primer >}}

1. **Uninitialised padding bytes inside 128-byte `CUtensorMap` and C tensor structs.**
   `CUtensorMap` is **128 bytes** (128-byte aligned), not 64 bytes, and compiled C/LLVM kernel
   wrappers leave stack garbage in the reserved tail `[64..128]` of `CUtensorMap` and the 4-byte
   alignment tail `[12..16]` of 1-D structs (`{void *data; int32_t dim0;}`). Even two captures with
   *identical* pointers differ in those dead bytes.
   - *Guard:* Sleek runs paired same-pointer control captures (`A1, B1, A2, B2`) and isolates
     fluctuating bytes **strictly inside proven ABI padding zones** (`CUtensorMap[64..128]` after
     `cuTensorMapReplaceAddress` verifies `[0..64]`, and the trailing 4 bytes of 8-byte-aligned
     multi-field structs of size &ge; 16). Scalar parameters (`≤ 8 B`) and active payload bytes
     are never relaxed, so unexplained or stateful diffs still fail loud.
2. **PDL edges require `griddepcontrol.wait` inside the consumer kernel.**
   Upgrading an edge to `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` starts the consumer early; without
   `griddepcontrol.wait`, hardware races corrupt outputs silently.
   - *Guard:* `CUDAGraph.upgrade_pdl_edges()` is strictly opt-in, and `CausalLM` only enables it
     when every kernel in the decode graph is statically verified PDL-safe.
3. **Python cyclic GC invalidating an active stream capture.**
   If Python's garbage collector runs inside `with sleek.cuda.graph(g):` and drops an older
   `CUDAGraph`, `BuiltGraph`, `NativeKernel`, or `NativePatchExecutor`, destructors calling
   `cuModuleUnload`, `cuCtxSynchronize`, or `cuGraphExecDestroy` immediately fail the active capture
   with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`.
   - *Guard:* Every synchronising Rust `Drop` in `sleek-native` checks `CAPTURES > 0` and defers
     teardown via `memory::run_or_defer(...)` until capture finishes.
4. **CUDA 13.5 `cuMemcpyBatchAsync_v2` rejects the legacy NULL stream (`0`).**
   Unlike `cuMemcpyDtoDAsync`, passing `hStream == 0` returns `CUDA_ERROR_INVALID_VALUE`.
   - *Guard:* Sleek lazily creates a `CU_STREAM_DEFAULT` blocking stream whenever `stream == 0`,
     preserving exact legacy stream-0 ordering transparently.
5. **Driver `620.85.02` segfault on legacy `CU_GRAPH_NODE_TYPE_MEMCPY` inside a `WHILE` child graph.**
   Nesting a captured child graph that contains a legacy `CU_GRAPH_NODE_TYPE_MEMCPY` node inside a
   `WHILE` body segfaults inside `libcuda.so`'s `cuGraphInstantiateWithFlags`. Both `MEMSET` and
   CUDA 13.5's new **`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH`** instantiate and run cleanly in the exact
   same `WHILE` loop.
   - *Guard:* `WhileGraphRunner` and `DecodeWhileRunner` inspect `body_graph.node_summary()` before
     instantiation and refuse legacy `MEMCPY` nodes with a clear `RuntimeError` pointing callers to
     `sleek.cuda.memcpy_batch(...)` or `graph.replay_n(count)` -- zero segfaults.

---

## Act 5: Honest trade-offs &amp; how to reproduce every number {#when-not-to-use}

No single graph strategy wins every workload:

- **Ultra-tiny single-kernel micro-ops (&lt; 15 &mu;s) with fixed addresses:** reading a changing
  scalar directly from a device buffer (`7.44 µs`) still beats host Rust patching (`10.04 µs`).
- **Fixed-shape training loops:** when every step has the exact same shape (like our `nGPT` run),
  Sleek's static-slab single `CUDAGraph` (`ag.Trainer` + `post_step_fn`) has **zero** per-step
  patching overhead (`0.0 µs`). Save `ParameterizedGraph` for workloads where shapes, block
  counts, or buffer pointers genuinely vary.
- **Legacy `copy_()` inside a `WHILE` body on 620.x drivers:** use `sleek.cuda.memcpy_batch(...)`
  inside `WHILE` loops (or `graph.replay_n(count)`) until NVIDIA patches `cuGraphInstantiateWithFlags`.

**What came next:** In our follow-up post,
[A Dual-Die GPU Is Not a Flat Box of SMs](/blog/blackwell-locality-domains-green-contexts-cuda-135/),
we extend `ParameterizedGraph` with `green_ctx=` spatial SM pinning, unified `cuGraphExecNodeSetParams`
patching across Green Contexts, `ParameterizedGraph(upgrade_pdl=True)` (`1.15×–1.17×` on B200), and
per-slice Perfetto swimlanes via `export_chrome_trace()`.

### Reproduce every number yourself

Everything in this post ships in **Sleek `0.1.2`** (BSD-3-Clause) and runs torch-free (`SLEEK_DSL_BLOCK=torch`):

```bash
# 1. Install Sleek 0.1.2 and verify CUDA 13.5 driver & 11/11 graph capabilities
pip install "ologan-sleek[compile]>=0.1.2"
sleek doctor

# 2. Clone the public repo and run pure-CPU symbolic graph + conditional PTX tests
git clone https://github.com/ologan/sleek.git && cd sleek
SLEEK_DSL_BLOCK=torch pytest -q \
  tests/test_parameterized_graphs.py \
  tests/test_cuda135_integration.py

# 3. Run GPU graph verification & the reproducible release benchmark suite
SLEEK_DSL_BLOCK=torch pytest -q tests/test_graphs.py
SLEEK_DSL_BLOCK=torch python scripts/run_release_benchmarks.py --out results/benchmarks/local.json
```

*Measured on an NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`), NVIDIA B200 178 GB (`sm_100a`), and
NVIDIA B300 SXM6 AC 268 GB (`sm_103a`), all running CUDA `13.5` (`ptxas 13.5.79`,
`nvidia-cutlass-dsl 4.9.0`, Python 3.14); PyTorch comparisons run against `torch 2.13.0+cu130`.
See the [Parameterised Dynamic-Shape CUDA Graphs guide](/docs/guides/parameterized-graphs/),
the follow-up [Dual-Die Locality Domains &amp; Green Contexts post](/blog/blackwell-locality-domains-green-contexts-cuda-135/),
the full [Benchmarks](/benchmarks/) and [Changelog](/changelog/) pages, and source code at
[github.com/ologan/sleek](https://github.com/ologan/sleek).*
