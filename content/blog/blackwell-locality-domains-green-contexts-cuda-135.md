---
title: "A Dual-Die GPU Is Not a Flat Box of SMs"
slug: "blackwell-locality-domains-green-contexts-cuda-135"
date: 2026-12-21
draft: false
wave: 5
description: "Inside NVIDIA B200 and B300, SMs and HBM live on two separate dies with asymmetric supplemental SMs ([76, 72] on B200 vs [74, 74] on B300). How Sleek unifies CUDA 13.5 Locality Domains, Green Contexts, retained-locality CUDA Graphs, and PTX 9.5 into one cohesive abstraction -- cutting noisy-neighbour tail latency by 12.2x to 24.4x across RTX 5070 Ti, B200, and B300."
tags: ["blackwell", "cuda-13-5", "green-contexts", "locality-domains", "cuda-graphs", "ptx-9-5", "rust"]
---
**Ask a freshly booted NVIDIA B200 how many Streaming Multiprocessors it has, and CUDA answers
`148`. Ask an NVIDIA B300 the exact same question, and CUDA also answers `148`. Most GPU software
stops right there and treats both chips as one flat, uniform sea of 148 identical cores.**

Ask the **CUDA 13.5** locality-domain APIs the follow-up question -- *where do those 148 SMs
actually sit on the two silicon dies?* -- and the hardware tells a much more interesting story:

- On **NVIDIA B200**, the two dies share **`70 + 70 = 140`** uniform SMs, plus **`6`** extra
  *supplemental* SMs on Die 0 and **`2`** on Die 1 (**`[76, 72]`**).
- On **NVIDIA B300**, the two dies share **`70 + 70 = 140`** uniform SMs, plus **`4`**
  supplemental SMs on Die 0 and **`4`** on Die 1 (**`[74, 74]`**).

Meanwhile, if a heavy background job (say a KV-cache compression pass, speculative verifier, or
batch prefill) shares the same flat default context as a latency-sensitive decode branch, the
heavy job floods every SM across both dies -- inflating the lightweight branch's median latency
from **`8.58 µs`** to **`209.15 µs`** on B200 (**24.4× slower**).

In **CUDA 13.4 and 13.5**, NVIDIA tied three powerful ideas together: **Locality Domains** (pinning
compute and HBM memory to the same die), **Green Contexts** (carving hard spatial SM partitions
with dedicated workqueues), and **retained-locality CUDA Graphs** (capturing a multi-die fork/join
graph once and keeping every node pinned to its original SMs even when replayed on another stream).
In Sleek, rather than bolting on a dozen disjoint wrapper functions, we unified all of them around
**one clean spatial object -- `GreenContext` -- that composes directly with `Stream`, `Tensor`,
`Arena`, `CUDAGraph`, `ParameterizedGraph`, `BuiltGraph`, and Perfetto traces.**

Measured live across three Blackwell generations -- a desktop **RTX 5070 Ti** ({{< term "sm_120a" >}}), cloud
**NVIDIA B200** (`sm_100a`), and cloud **NVIDIA B300** (`sm_103a`, running the exact same portable
{{< term "sm_100f" >}} cubins unchanged on both B200 and B300 for **`$0.07` combined**), 100% PyTorch-free:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">24.4&times;</div>
    <div class="metric-label">B200 noisy-neighbour cut<br><code>209 &rarr; 8.6 &mu;s</code> (<code>22.6&times;</code> B300)</div>
  </div>
  <div class="metric">
    <div class="metric-val">12.2&times;</div>
    <div class="metric-label">Desktop RTX 5070 Ti isolation<br><code>144.4 &rarr; 11.8 &mu;s</code> (<code>10.9&times;</code> at p95)</div>
  </div>
  <div class="metric">
    <div class="metric-val">148 / 148</div>
    <div class="metric-label">Dual-die SMs unlocked<br>B200 <code>[76, 72]</code> &middot; B300 <code>[74, 74]</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">17 / 17</div>
    <div class="metric-label">CUDA 13.5 capabilities active<br><code>0 B</code> spills &middot; <code>sm_100f</code> portable</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The story in five acts</strong> &mdash; plain-English concepts first, live silicon numbers throughout:</p>
  <ol>
    <li><a href="#why-flat-gpus-are-over">Act 1 &middot; The problem: dual-die silicon &amp; the noisy-neighbour trap</a></li>
    <li><a href="#one-cohesive-abstraction">Act 2 &middot; The architecture: unifying Locality Domains, Green Contexts, and Graphs</a></li>
    <li><a href="#measured-three-blackwell-gpus">Act 3 &middot; Measured live on RTX 5070 Ti, NVIDIA B200, and NVIDIA B300</a>
      <ul>
        <li><a href="#die-topology-visual">Uniform vs. supplemental SMs across three Blackwell chips</a></li>
        <li><a href="#noisy-neighbour-isolation">Noisy-neighbour tail-latency isolation (12.2&times;&ndash;24.4&times;)</a></li>
        <li><a href="#retained-locality-and-pg">Retained cross-die locality in <code>fork_join</code> &amp; <code>ParameterizedGraph</code></a></li>
      </ul>
    </li>
    <li><a href="#three-cuda135-silicon-traps">Act 4 &middot; Three CUDA 13.5 traps we caught on real silicon (and guarded)</a></li>
    <li><a href="#ptx95-tools-and-repro">Act 5 &middot; Empirical PTX ISA 9.5 matrix, <code>sleek-ptx symbols</code>, CompileIQ ACFs &amp; reproduction</a></li>
  </ol>
</nav>

---

## Act 1: Why the flat-GPU mental model is over {#why-flat-gpus-are-over}

{{< primer tone="slate" label="Concept · What is a Locality Domain?" >}}
A data-centre Blackwell GPU (B200 or B300) is physically **two compute dies** stitched together
over a high-speed chiplet interconnect, each with its own local HBM memory stacks and L2 cache
slice. CUDA 13.5 exposes each die (or NUMA-like partition on future multi-die GPUs such as Vera
Rubin) as a zero-based **locality domain** (`0`, `1`, ...).

When a kernel running on **Die 0** reads weights stored in **Die 0's** HBM, traffic stays local.
When compute and memory land on opposite dies by accident, every fetch pays cross-die latency and
interconnect bandwidth.
{{< /primer >}}

For fifteen years, CUDA programmes got away with treating a GPU as one homogeneous pool of
Streaming Multiprocessors (SMs) attached to one uniform slab of memory. Two realities on modern
Blackwell hardware break that illusion:

1. **Spatial interference ("the noisy neighbour").**
   Two CUDA streams on the same default context share the exact same SM pool. Launch a saturated
   background compute kernel on stream B (e.g., an async prefill, activation checkpoint
   recomputation, or MoE routing pass) and a tiny latency-critical kernel on stream A (e.g., a
   decode attention step or all-reduce trigger). Stream A's thread blocks sit behind stream B's
   waves in the hardware scheduler. Instead of finishing in **9 µs**, stream A waits **200+ µs**
   for stream B to drain.
2. **Physical asymmetry across dies.**
   Dual-die chips undergo manufacturing binning: one die can yield slightly more healthy SMs than
   the other. Prior to CUDA 13.5, partitioning SMs cleanly forced an awkward choice: either throw
   away the extra *supplemental* SMs to keep partitions equal, or abandon die locality altogether.
   CUDA 13.5 gives you an explicit knob -- **uniform** SM counts for predictable latency and
   identical grids, or **maximum** SM counts (`SUPPLEMENTAL_SMS`) to harvest every single healthy
   SM on each die -- plus two new {{< term "ptx" >}} 9.5 special registers (`%locality_domain_id` and
   `%locality_domain_supplemental_sm`) so kernels themselves know which silicon they landed on.

{{< primer tone="ochre" label="Concept · What is a Green Context?" >}}
A **Green Context** (`CUgreenCtx`) is a lightweight, driver-enforced slice of a GPU that owns a
fixed subset of SMs -- optionally pinned to a specific **locality domain** -- paired with balanced
hardware workqueues. Streams created inside a Green Context can **only** schedule thread blocks
onto that context's SMs.

Think of the default CUDA context as an open-plan kitchen where a catering order can block every
burner, and Green Contexts as reserving dedicated burners on the left side of the stove exclusively
for express orders -- with their ingredients stored in the fridge right underneath them.
{{< /primer >}}

In raw CUDA C, wiring all of this together is daunting: querying `cuDeviceGetAttribute` codes
`149`, `157`, and `161`, splitting `CUdevResource` descriptors with `cuDevSmResourceSplit`,
generating descriptors with `cuDevResourceGenerateDesc`, attaching workqueue configs, creating
matching `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` memory pools, spawning green streams,
manually wiring fork/join events inside a CUDA Graph capture, and calling `cuPointerGetAttribute`
to verify no tensor accidentally crossed a die boundary.

If you bolt those calls on as loose low-level wrappers, you end up with a pile of sharp-edged
features nobody wants to maintain. Sleek took a different path.

---

## Act 2: One cohesive spatial abstraction in Sleek {#one-cohesive-abstraction}

Instead of adding separate "green" variants of every class, Sleek treats a
**`sleek.cuda.GreenContext`** as a first-class **spatial execution slice** of the GPU. Every
existing Sleek primitive -- `Stream`, `Tensor`, `Arena`, `VmmArena`, `CUDAGraph`,
`ParameterizedGraph`, `BuiltGraph`, and Perfetto trace export -- composes with it naturally:

| What you want to do | Sleek unified API | What happens under the hood (`crates/sleek-native`) |
|---|---|---|
| Inspect die topology &amp; supplemental SMs | `sleek.cuda.locality_info()` / `sleek doctor` | Queries `LOCALITY_DOMAIN_COUNT`, uniform/max split probe, GPC alignment, RDMA locality, and MPS state |
| Claim one slice per die | `sleek.cuda.partition_by_locality(mode="uniform" \| "max")` | Splits SMs per domain with balanced workqueues + immediate `cuCtxFromGreenCtx` materialisation |
| Carve custom disjoint SM slices | `sleek.cuda.split_sms([32, 56], locality_domain=0)` | Exact `cuDevSmResourceSplit` with actionable GPC-alignment diagnostics |
| Create a localised stream | `gc.stream()` | Returns a normal `sleek.cuda.Stream` holding `Arc<GreenCtxOwner>` (zero dangling handles) |
| Pin tensors, pools &amp; arenas to the die | `gc.empty(...)`, `gc.arena(...)`, `sleek.empty(..., locality_domain=d)` | Lazily binds a `DEVICE_LOCALITY_DOMAIN` `CUmemoryPool` / VMM handle on `gc`'s die |
| Catch accidental cross-die tensors | `sleek.cuda.audit_locality(stream, tensors, strict=True)` | Checks both requested and live driver ordinals; raises `LocalityMismatchError` loudly |
| Capture multi-die fork/join CUDA Graph | `sleek.cuda.fork_join(parent, [(gc0.stream(), fn0), (gc1.stream(), fn1)])` | Forks/joins via events inside `with sleek.cuda.graph(g):`; nodes retain their SMs on replay |
| Dynamic shapes inside a Green Context | `ParameterizedGraph(fn, green_ctx=gc, check_locality=True)` | Captures on `gc.stream()`, audits inputs, patches in-place via unified `cuGraphExecNodeSetParams` |
| Profile per-slice concurrency | `graph.export_chrome_trace("trace.json")` | Emits dedicated Perfetto `tid` swimlanes per Green Context (`GreenCtx #id (N SMs, domain d)`) |

Look how little code it takes to split a GPU across its physical dies, allocate die-local memory,
capture a cross-die fork/join CUDA Graph, verify zero cross-die mistakes, and replay it on a plain
regular stream while preserving every SM restriction:

```python
import sleek

# 1. Inspect hardware topology (works on 1-die desktop & 2-die B200/B300)
topo = sleek.cuda.locality_info()
print(sleek.explain(topo))

# 2. Partition all dies ("uniform" = equal SMs, "max" = supplemental SMs)
dies = sleek.cuda.partition_by_locality(mode="max")
die0 = dies[0]
die1 = dies[1] if len(dies) > 1 else dies[0]

# 3. Allocate tensors directly on each die's localised memory pool
x0 = die0.empty((4096,), dtype=sleek.float32)
x1 = die1.empty((4096,), dtype=sleek.float32)

# Fail-loud guardrail catches cross-die mistakes before they stall HBM
if len(dies) > 1:
    sleek.cuda.audit_locality(die0.stream(), [x0], strict=True)  # OK
    # audit_locality(die0.stream(), [x1], strict=True) -> raises!

# 4. Capture a fork/join CUDA Graph across localised streams
g = sleek.cuda.CUDAGraph()
parent = sleek.cuda.Stream()
with sleek.cuda.graph(g, stream=parent):
    sleek.cuda.fork_join(
        parent,
        [
            (die0.stream(), lambda s: run_latency_branch(x0, stream=s)),
            (die1.stream(), lambda s: run_background_branch(x1, stream=s)),
        ],
    )

# Replaying on a normal stream STILL pins each node to its original die!
replay_stream = sleek.cuda.Stream()
g.replay(stream=replay_stream)
g.export_chrome_trace("locality_trace.json")  # Open in ui.perfetto.dev
```

And if your latency-sensitive slice also needs dynamic shapes or rotating buffer pointers without
shape buckets (see our earlier deep dive on
[Parameterised Dynamic-Shape CUDA Graphs](/blog/parameterized-cuda-graphs-cuda-135/)), you pass
**one keyword argument**:

```python
from sleek.graph import ParameterizedGraph

pg = ParameterizedGraph(
    pipeline_fn,
    dynamic_dims={0: (0,)},
    green_ctx=die0,       # Captures on die0.stream(), retains SM pinning
    check_locality=True,  # Audits incoming dynamic tensors vs die0
)
```

---

## Act 3: Measured live on RTX 5070 Ti, NVIDIA B200, and NVIDIA B300 {#measured-three-blackwell-gpus}

Every number below ran 100% PyTorch-free (`SLEEK_DSL_BLOCK=torch`) under **CUDA `13.5`** with all
**`17/17`** native graph &amp; locality capabilities active and **`0 B`** local stack spills. For
the data-centre GPUs, we compiled **one** portable `sm_100f` cubin bundle offline on CPU (`$0.00`)
and executed those exact bytes unchanged on both **NVIDIA B200** (`$0.0344`, `16.39 s` container
wall time) and **NVIDIA B300** (`$0.0380`, `15.19 s` container wall time) -- **`$0.0724` combined**.

### 3.1 Uniform vs. supplemental SMs across three Blackwell chips {#die-topology-visual}

Running `sleek.cuda.locality_info()` and `sleek.cuda.partition_by_locality(mode="uniform" | "max")`
across all three cards reveals how Blackwell's physical silicon actually maps to CUDA 13.5 locality
domains:

<div class="bench-panel bench-panel-wide" aria-label="Uniform versus maximum supplemental SM distribution per locality domain across RTX 5070 Ti, NVIDIA B200, and NVIDIA B300">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Uniform SMs per domain (<code>mode="uniform"</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Supplemental SMs unlocked by <code>mode="max"</code> (<code>SUPPLEMENTAL_SMS</code>)</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">SMs per locality domain</div>
        <span class="visual-scale-note">Linear scale &middot; max 76</span>
      </div>
      <div class="bar-subhead bar-subhead-first">RTX 5070 Ti (sm_120a &middot; 1 domain &middot; 70 total SMs)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Die 0</strong> <span class="bar-sub">(uniform 70 &middot; +0 supplemental)</span></span>
          <span class="bar-val">70 SMs</span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="RTX 5070 Ti Die 0: 70 uniform SMs, 0 supplemental SMs">
          <span class="seg seg-keep" style="width: 92.11%;"><span>70 uniform</span></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B200 (sm_100a &middot; 2 domains &middot; 148 total SMs &middot; asymmetric)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Die 0</strong> <span class="bar-sub">(uniform 70 + 6 supplemental)</span></span>
          <span class="bar-val bar-val-ok">76 SMs <span class="bar-mult bar-mult-ok">+6</span></span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B200 Die 0: 70 uniform SMs plus 6 supplemental SMs equals 76 SMs">
          <span class="seg seg-keep" style="width: 92.11%;"><span>70 uniform</span></span>
          <span class="seg bar-fill-ok" style="width: 7.89%;" title="+6 supplemental SMs"><span>+6</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Die 1</strong> <span class="bar-sub">(uniform 70 + 2 supplemental)</span></span>
          <span class="bar-val bar-val-ok">72 SMs <span class="bar-mult bar-mult-ok">+2</span></span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B200 Die 1: 70 uniform SMs plus 2 supplemental SMs equals 72 SMs">
          <span class="seg seg-keep" style="width: 92.11%;"><span>70 uniform</span></span>
          <span class="seg bar-fill-ok" style="width: 2.63%; min-width: 18px;" title="+2 supplemental SMs"><span>+2</span></span>
        </div>
      </div>
      <div class="bar-subhead">NVIDIA B300 (sm_103a &middot; 2 domains &middot; 148 total SMs &middot; symmetric)</div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Die 0</strong> <span class="bar-sub">(uniform 70 + 4 supplemental)</span></span>
          <span class="bar-val bar-val-ok">74 SMs <span class="bar-mult bar-mult-ok">+4</span></span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B300 Die 0: 70 uniform SMs plus 4 supplemental SMs equals 74 SMs">
          <span class="seg seg-keep" style="width: 92.11%;"><span>70 uniform</span></span>
          <span class="seg bar-fill-ok" style="width: 5.26%;" title="+4 supplemental SMs"><span>+4</span></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Die 1</strong> <span class="bar-sub">(uniform 70 + 4 supplemental)</span></span>
          <span class="bar-val bar-val-ok">74 SMs <span class="bar-mult bar-mult-ok">+4</span></span>
        </div>
        <div class="bar-track bar-track-segmented" role="img" aria-label="NVIDIA B300 Die 1: 70 uniform SMs plus 4 supplemental SMs equals 74 SMs">
          <span class="seg seg-keep" style="width: 92.11%;"><span>70 uniform</span></span>
          <span class="seg bar-fill-ok" style="width: 5.26%;" title="+4 supplemental SMs"><span>+4</span></span>
        </div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Hardware locality verification</div>
        <span class="visual-scale-note">CUDA 13.5 &middot; 17/17 active</span>
      </div>
      <div class="bar-subhead bar-subhead-first">What changes between desktop and dual-die silicon</div>
      <p><strong>1. Reclaiming the missing 8 SMs.</strong> In <code>mode="uniform"</code>, both B200 and B300 report <code>[70, 70] = 140</code> SMs so symmetric two-die workloads get identical grids. Switching to <code>mode="max"</code> enables CUDA 13.5's <code>SUPPLEMENTAL_SMS</code> flag and reclaims all <strong>148 / 148</strong> SMs (<code>+5.7%</code> compute) &mdash; revealing B200's asymmetric <code>[76, 72]</code> die binning vs. B300's symmetric <code>[74, 74]</code> layout.</p>
      <p><strong>2. True hardware memory pinning on B200 &amp; B300.</strong> Every <code>MemoryPool</code>, <code>Tensor</code>, and <code>VmmArena</code> created with <code>locality_domain=0</code> or <code>1</code> reports the exact matching live ordinal from <code>cuPointerGetAttribute</code> (<code>0</code> and <code>1</code>), and both server cards report <code>gpudirect_rdma_localized = True</code> (attribute <code>161</code>).</p>
      <p><strong>3. Identical developer workflow on desktop.</strong> On the single-domain RTX 5070 Ti (<code>LOCALITY_DOMAIN_COUNT = 1</code>), the exact same Sleek code runs locally with zero changes &mdash; letting you develop and test SM slicing, <code>fork_join</code>, and Perfetto swimlanes for <strong>$0.00</strong> before bursting to B200/B300.</p>
    </div>
  </div>
</div>

### 3.2 Three-GPU visual scoreboard &amp; noisy-neighbour latency isolation {#noisy-neighbour-isolation}

To measure real spatial isolation rather than synthetic API overhead, we run a concurrent
two-branch GPU workload:

- **Background noisy neighbour:** a register-bound FMA compute kernel sized to saturate the compute
  slice (`256` blocks × `1,600` iterations on desktop; `384` blocks × `4,000` iterations on B200/B300).
- **Latency-sensitive branch:** a tiny `16`-block (desktop) or `32`-block (B200/B300) `4`-iteration
  kernel timed with CUDA events across 25 measured trials after warmup.

We compare two identical runs: (A) both streams on the **shared monolithic primary context**, versus
(B) each stream pinned to its own **disjoint `GreenContext`** (`16` vs `48` SMs on RTX 5070 Ti;
`32` SMs on Die 0 vs `56` SMs on Die 1 on B200 and B300):

<div class="bench-panel bench-panel-wide" aria-label="Three-Blackwell-GPU visual scoreboard for CUDA 13.5 locality domains, Green Contexts, and PTX 9.5">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Shared monolithic context / radian-multiply trig = 100%</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Isolated Sleek <code>GreenContext</code> / PTX 9.5 <code>.2pi</code> (shorter = faster)</span>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">RTX 5070 Ti</div>
        <span class="gpu-card-meta">70 SMs &middot; 1 die &middot; $0.00</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour Median</span>
          <span class="mini-pair-gain">12.23&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti noisy-neighbour median latency: 144.42 microseconds shared reduced to 11.81 microseconds isolated (12.23x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">144.4 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 8.18%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">11.81 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour p95</span>
          <span class="mini-pair-gain">10.88&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti noisy-neighbour p95 latency: 146.56 microseconds shared reduced to 13.47 microseconds isolated (10.88x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">146.6 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 9.19%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">13.47 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Worst-Case Max Latency</span>
          <span class="mini-pair-gain">9.85&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti worst-case max latency: 146.91 microseconds shared reduced to 14.91 microseconds isolated (9.85x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">146.9 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 10.15%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">14.91 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">PTX 9.5 32-op SFU <code>.2pi</code></span>
          <span class="mini-pair-gain">1.014&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti PTX 9.5 32-op SFU cycle trig versus radian multiply on 2 million elements: 44.89 microseconds reduced to 44.29 microseconds">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">44.89 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 98.67%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">44.29 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B200</div>
        <span class="gpu-card-meta">148 SMs &middot; [76, 72] &middot; $0.034</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour Median</span>
          <span class="mini-pair-gain">24.38&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 noisy-neighbour median latency: 209.15 microseconds shared reduced to 8.58 microseconds isolated across Die 0 and Die 1 (24.38x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">209.2 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.10%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">8.58 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour p95</span>
          <span class="mini-pair-gain">21.68&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 noisy-neighbour p95 latency: 210.91 microseconds shared reduced to 9.73 microseconds isolated (21.68x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">210.9 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.61%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">9.73 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Worst-Case Max Latency</span>
          <span class="mini-pair-gain">21.41&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 worst-case max latency: 211.71 microseconds shared reduced to 9.89 microseconds isolated (21.41x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">211.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.67%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">9.89 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">PTX 9.5 32-op SFU <code>.2pi</code></span>
          <span class="mini-pair-gain">1.014&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 PTX 9.5 32-op SFU cycle trig versus radian multiply on 2 million elements: 31.90 microseconds reduced to 31.45 microseconds">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">31.90 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 98.59%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">31.45 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B300</div>
        <span class="gpu-card-meta">148 SMs &middot; [74, 74] &middot; $0.038</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour Median</span>
          <span class="mini-pair-gain">22.62&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 noisy-neighbour median latency: 202.69 microseconds shared reduced to 8.96 microseconds isolated across Die 0 and Die 1 (22.62x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">202.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.42%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">8.96 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Noisy-Neighbour p95</span>
          <span class="mini-pair-gain">20.93&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 noisy-neighbour p95 latency: 203.68 microseconds shared reduced to 9.73 microseconds isolated (20.93x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">203.7 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.78%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">9.73 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Worst-Case Max Latency</span>
          <span class="mini-pair-gain">20.93&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 worst-case max latency: 204.26 microseconds shared reduced to 9.76 microseconds isolated (20.93x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">204.3 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 4.78%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">9.76 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">PTX 9.5 32-op SFU <code>.2pi</code></span>
          <span class="mini-pair-gain">1.014&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 PTX 9.5 32-op SFU cycle trig versus radian multiply on 2 million elements: 30.81 microseconds reduced to 30.37 microseconds">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">30.81 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 98.58%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">30.37 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>Apples-to-apples across all 3 GPUs:</strong> All three cards ran the identical <code>N = 2M</code> 32-op SFU kernel (<code>44.29 &mu;s</code> RTX 5070 Ti &rarr; <code>31.45 &mu;s</code> B200 &rarr; <code>30.37 &mu;s</code> B300, <code>max_err = 3.28e-7</code>) and 1-op trig kernel (<code>11.74</code> &rarr; <code>6.78</code> &rarr; <code>6.21 &mu;s</code>). The exact same <code>sm_100f</code> PTX 9.5 cubins compiled offline on CPU ran untouched on both NVIDIA B200 (<code>sm_100a</code>) and NVIDIA B300 (<code>sm_103a</code>) with <code>0 B</code> local stack spills.
  </p>
</div>

Look at the **p95 and worst-case maximum** numbers in particular: under the shared context, every
single trial of the lightweight branch gets trapped behind the heavy kernel (`146–212 µs`). Under
isolated Green Contexts, **not even the slowest outlier** crosses `10 µs` on B200 (`9.89 µs`) or
B300 (`9.76 µs`), and even on a single-die desktop RTX 5070 Ti the worst case stays at `14.91 µs`
vs. `146.91 µs` -- a clean **`9.9×–21.4×`** reduction in tail latency without touching a single
line of kernel maths.

### 3.3 Proving retained cross-die locality inside CUDA Graphs &amp; `ParameterizedGraph` {#retained-locality-and-pg}

Claiming that a captured CUDA Graph "retains locality" is easy; proving it from inside the GPU
hardware is better. Our PTX 9.5 telemetry probe kernel reads three hardware special registers on
every CTA:

```ptx
mov.u32 %r1, %smid;
mov.u32 %r2, %locality_domain_id;
mov.u32 %r3, %locality_domain_supplemental_sm;
```

We capture a `sleek.cuda.fork_join(...)` graph across two localised Green Contexts, **close the
capture**, and replay the executable graph on an **ordinary, non-green CUDA stream**. Here is what
the hardware special registers recorded on every card:

- **RTX 5070 Ti (`16` vs `48` SMs on Die 0):** Branch A ran on **exactly `16` distinct SMs**,
  Branch B ran on **exactly `48` distinct SMs**, intersection = **empty set** (`disjoint = True`),
  `%locality_domain_id = [0]`, `%locality_domain_supplemental_sm = [0]`.
- **NVIDIA B200 (`32` SMs on Die 0 vs `56` SMs on Die 1):** Branch A ran on **exactly `32` SMs
  strictly inside `%locality_domain_id = [0]`**, Branch B ran on **exactly `56` SMs strictly inside
  `%locality_domain_id = [1]`**, intersection = **empty set**, even when launched from a regular
  non-green stream.
- **NVIDIA B300 (`32` SMs on Die 0 vs `56` SMs on Die 1):** Identical result -- **exactly `32` SMs
  on Die 0** and **exactly `56` SMs on Die 1**, strictly disjoint, zero overlap.
- **`ParameterizedGraph(fn, green_ctx=die0)` across changing input sizes (`N = 128` &rarr; `N = 384`):**
  Served both shapes from **`1` single graph variant**, patched in-place on the CPU without
  re-capture, and every dynamically dispatched CTA stayed strictly inside `die0`'s **`16/16` SMs**
  (RTX 5070 Ti) or **`32/32` SMs on Die 0** (B200 and B300).
- **Unified `BuiltGraph` in-place updates:** In-place updates for `KERNEL`, `MEMCPY_1D`,
  `MEMSET_1D`, `MEMCPY_BATCH`, `CHILD_GRAPH`, `EVENT_RECORD`, `EVENT_WAIT`, and per-node
  `set_node_enabled(node, False/True)` all passed on all three GPUs.

---

## Act 4: Three CUDA 13.5 traps we caught on real silicon {#three-cuda135-silicon-traps}

{{< primer tone="rust" label="Field Notes · Systems-level war stories" >}}
Reading `cuda.h` headers is never enough. Here are three real CUDA 13.5 driver behaviours we
uncovered while testing on RTX 5070 Ti, B200, and B300 -- and how Sleek handles each one so you
never have to debug them at 2 a.m.
{{< /primer >}}

1. **`cuGraphExecNodeSetParams` returns `CUDA_ERROR_INVALID_CONTEXT (201)` until you call `cuCtxFromGreenCtx`.**
   Updating parameters of a kernel node that was captured inside a Green Context fails immediately
   under legacy `cuGraphExecKernelNodeSetParams_v2` (`rc = 1`). Switching to CUDA 13.5's unified
   `cuGraphExecNodeSetParams` fixes that -- *except* the driver still rejects the call with
   `CUDA_ERROR_INVALID_CONTEXT (201)` if you have never materialised the `CUcontext` view of that
   `CUgreenCtx` handle via `cuCtxFromGreenCtx`! Likewise, updating a Green-Context-pinned
   `MEMCPY_1D`, `MEMSET_1D`, `MEMCPY_BATCH`, or `EVENT_RECORD` node fails if you overwrite its
   `copyCtx` / `ctx` field with the primary context.
   - *How Sleek fixes it cleanly:* `driver::green_ctx_create(...)` calls `cuCtxFromGreenCtx` once
     right after creating the Green Context, and `driver::preserve_node_ctx(...)` reads back each
     node's existing context handle before calling unified `cuGraphExecNodeSetParams`. Neither
     `ParameterizedGraph(green_ctx=...)` nor `BuiltGraph.update_*` ever needs `cuCtxPushCurrent`
     on the hot path.
2. **GPC co-scheduled alignment (`CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION = 915`).**
   An RTX 5070 Ti has 70 SMs spread across 6 Graphics Processing Clusters (GPCs) with
   `smCoscheduledAlignment = 8`. Without backfill, strict 8-SM co-scheduled blocks fit at most
   `6 × 8 = 48` SMs (`8` per GPC) -- so asking `cuDevSmResourceSplit` for `[32, 32]` SMs with
   `coscheduledSmCount = 8` and `backfill = False` fails with error `915`, even though `32 + 32 = 64 < 70`!
   - *How Sleek fixes it cleanly:* `split_sms(...)` defaults to `coscheduled_sm_count=0`, exposes
     `discover_sm_split(...)` so callers can probe exact hardware capacities before committing, and
     wraps driver error `915` with a plain-English message naming the exact fix
     (`coscheduled_sm_count=0` or `backfill=True`).
3. **Single-domain GPUs report `driver_locality_domain == -1` even on localised allocations.**
   Per CUDA 13.5's `CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID` contract, allocating with
   `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` and `localityDomainId = 0` succeeds on a
   single-domain desktop GPU (RTX 5070 Ti), but `cuPointerGetAttribute(LOCALITY_DOMAIN_ORDINAL)`
   returns `-1` (meaning "full device, single domain") whereas dual-die B200 and B300 return the
   true physical ordinal `0` or `1`.
   - *How Sleek fixes it cleanly:* Every localised `Tensor`, `MemoryPool`, and `VmmArena` tracks
     **both** `.locality_domain` (what your programme requested, so `audit_locality` catches bugs
     locally on your workstation) and `.driver_locality_domain` (the live hardware ordinal reported
     by `libcuda`, `-1` on 1-die cards and `0`/`1` on B200/B300).

---

## Act 5: Empirical PTX ISA 9.5 matrix, `sleek-ptx`, CompileIQ ACFs &amp; reproduction {#ptx95-tools-and-repro}

Release notes often blur the line between raw PTX ISA instructions and C++/CCCL compiler lowerings.
We tested every **PTX ISA 9.5** feature directly against `ptxas V13.5.79` across Blackwell and
next-generation targets (`sm_120a`, `sm_100f`, `sm_103f`, `sm_107a`) and wired the verified ground
truth straight into `sleek.dsl.arch.capability_matrix()` and `sleek-ptx`:

| PTX ISA 9.5 feature | Exact PTX syntax verified in `ptxas 13.5.79` | Blackwell (`sm_120a` / `sm_100f` / `sm_103f`) | Next-gen (`sm_107a`) | Practical note |
|---|---|---|---|---|
| Locality special registers | `%locality_domain_id`, `%locality_domain_supplemental_sm` | Supported | Supported | Live hardware read verified on all 3 GPUs |
| Cycle-based fast trig (`.2pi`) | `sin.approx.2pi.ftz.f32`, `cos.approx.2pi.ftz.f32` | Supported | Supported | `.ftz` modifier is mandatory; `max_err = 3.28e-7`, `1.014×` on 32-op SFU kernels |
| 16-bit scoped atomics | `atom.cas.<sem>.<scope>.b16` | Supported | Supported | Verified live on RTX 5070 Ti, B200, and B300 (`0 B` spills) |
| 128-bit scoped atomics | `atom.{cas,exch}.<sem>.<scope>.b128` | Supported | Supported | Uses `.reg .b128`, **not** paired `.u64` vectors; verified live on all 3 GPUs |
| Restricted bulk wait | `cp.async.bulk.wait_group.sync_restrict::proxy::async` | Supported | Supported | Recognised by `sleek-ptx` `fence_lint` |
| Hardware trace mark | `trace.mark <imm>` | No | Supported | Tracked in `sleek-ptx` fingerprints for forward-readiness |
| 1-byte atomics &amp; FP32/FP64 atomic min/max | C++ / CCCL / NVCC lowerings | Lowered | Lowered | Not raw PTX 9.5 opcodes; emitted as CAS/bit-mask sequences by NVCC/CCCL |

### Developer tools &amp; forward-readiness

Three smaller CUDA 13.5 upgrades round out the developer workflow cleanly:

- **Human-readable ELF symbol tables (`sleek-ptx symbols`):** CUDA 13.5 upgraded
  `cuobjdump --dump-elf-symbols` from raw hex tables to human-readable entries. Our standalone
  zero-GPU package [`sleek-ptx`](/docs/ptx/) parses them cleanly via `sleek-ptx symbols FILE` and
  `sleek-ptx sass --symbols FILE`, surfacing entry points and reserved shared-memory symbols in
  plain text or `--json`.
- **Provenance-hashed CompileIQ ACFs (`SLEEK_PTXAS_ACF`):** Pass an NVIDIA CompileIQ Advanced
  Controls File via `acf_path=...` or `SLEEK_PTXAS_ACF=/path/to/controls.acf` and Sleek forwards
  `--apply-controls=<path>` to `ptxas`. Following Sleek's strict no-silent-drift rule, a missing
  ACF file raises `FileNotFoundError` immediately, and the file's SHA-256 hash is folded straight
  into the cubin cache key and `toolchain_signature()`.
- **Cluster MPS &amp; Vera Rubin readiness:** MPS weighted timeslicing, cgroup-v2 routing,
  Confidential Computing, and PCIe P2P rules belong to host/cluster administrators rather than
  inside a single Python process -- so `sleek doctor` and `sleek.cuda.locality_info()` inspect and
  report active MPS state (`CUDA_MPS_PIPE_DIRECTORY`, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`),
  hardware locality domains, and localised GPUDirect RDMA support cleanly. Meanwhile, Sleek's
  driver constants already track `CU_CLUSTER_SCHEDULING_POLICY_RUBIN_DSMEM_LOCALITY` and
  `sleek-ptx` fingerprints `trace.mark`, `fabric.*`, and `tensormap.query`, so multi-die Vera
  Rubin GPUs will drop directly into the exact same `GreenContext` + `fork_join` model.

### Honest trade-offs

- **Don't slice a single saturated training job just for the sake of it.** If one monolithic
  kernel already wants all 148 SMs (such as a large GEMM or FlashAttention prefill), splitting it
  into two smaller Green Contexts adds no magic speed -- unless you are explicitly pinning each
  slice to its own die's HBM to avoid cross-die traffic, or protecting a concurrent latency-critical
  branch from a noisy neighbour.
- **Remember the `1.014×` reality check on `.2pi` trig.** At `N = 2M`, a bandwidth-bound
  single-pass RoPE kernel runs in `11.74` vs `11.74 µs` on RTX 5070 Ti, `6.78` vs `6.86 µs` on
  B200, and `6.21` vs `6.26 µs` on B300 because HBM bandwidth dominates; `.2pi` saves one
  `mul.ftz.f32` per angle and shines most when fused inside compute-heavy phase/sinusoidal kernels
  (32-op SFU at `N = 2M`: `44.29` vs `44.89 µs` on RTX 5070 Ti, `31.45` vs `31.90 µs` on B200,
  `30.37` vs `30.81 µs` on B300).

### Reproduce every number yourself

Everything in this post runs **100% PyTorch-free** (`SLEEK_DSL_BLOCK=torch`) on any Blackwell GPU
with CUDA 13.5:

```bash
# 1. Inspect your GPU's CUDA 13.5 locality domains, supplemental SMs, & 17/17 graph caps
sleek doctor

# 2. Run Showcase 10 (topology, retained-locality fork/join, noisy-neighbour A/B,
#    PTX 9.5 .2pi trig, cross-domain guardrail, & multi-lane Perfetto trace export)
git clone https://github.com/ologan/sleek.git && cd sleek
SLEEK_DSL_BLOCK=torch python showcases/10-locality-green-graphs/run.py \
  --trace-out /tmp/r89_locality_trace.json

# 3. Run the CUDA 13.5 locality, Green Context, unified graph, & PTX 9.5 test suite
SLEEK_DSL_BLOCK=torch pytest -q \
  packages/sleek-ptx/tests/test_ptx95_and_symbols.py \
  tests/test_r89_cuda135_locality_green_graphs.py
```

*Measured on an NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`), NVIDIA B200 178 GB (`sm_100a`,
`$0.0344` on Modal), and NVIDIA B300 SXM6 AC 268 GB (`sm_103a`, `$0.0380` on Modal), all running
CUDA `13.5` (`ptxas 13.5.79`, Python 3.14). See the
[Parameterised Dynamic-Shape CUDA Graphs post](/blog/parameterized-cuda-graphs-cuda-135/), our
[ZipSR-AdamW Blackwell reproduction](/blog/zipsr-adamw-blackwell-reproduction/), the
[`sleek-ptx` documentation](/docs/ptx/), [Benchmarks](/benchmarks/), our [Changelog](/changelog/),
and source code at [github.com/ologan/sleek](https://github.com/ologan/sleek).*
