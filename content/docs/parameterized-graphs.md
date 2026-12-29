---
title: "Parameterised Dynamic-Shape CUDA Graphs"
navTitle: "CUDA 13.5 Graphs"
description: "One captured CUDA graph across dynamic sequence lengths and buffer addresses: symbolic tracing, Rust patching, liveness-planned arenas, progressive chunking, and CUDA 13.5 conditional and batched-copy primitives."
url: "/docs/guides/parameterized-graphs/"
group: "systems"
weight: 28
---

<div class="zone-flow" aria-label="Execution workflow: trace once symbolically on CPU and GPU, patch in microseconds in Rust across dynamic shapes and addresses">
  <div class="zone-flow-stage">
    <span class="zone-flow-label">1. Trace once symbolically</span>
    {{< zone "cpu" "SymInt / SymPtr guards" >}}
  </div>
  <span class="zone-flow-arrow" aria-hidden="true">&rarr;</span>
  <div class="zone-flow-stage">
    <span class="zone-flow-label">2. Patch &amp; replay in Rust</span>
    <div class="zone-flow-targets">
      {{< zone "gpu" "RTX 50 (sm_120a)" >}}
      <span class="zone-flow-or">or</span>
      {{< zone "remote" "B200 / B300 (sm_100f)" >}}
    </div>
  </div>
</div>

Traditional CUDA graphs are frozen at capture time: change an input buffer address or a sequence length by a single
token and you must either recapture the graph, copy inputs into static padded buckets, or accept fragmented private
graph memory pools.

**`sleek.graph.ParameterizedGraph`** solves both dynamic pointers and dynamic shapes natively across Sleek's Rust
driver core (`crates/sleek-native`) and pure-Python symbolic tracer (`python/sleek/graph/`), accelerated by
**CUDA 13.5** graph APIs (with graceful optional `dlsym` fallback on CUDA 12.x and 13.0&ndash;13.4 drivers). For the
story, architecture walkthrough, and three-GPU Blackwell charts, see
[Teaching CUDA Graphs to Think on Their Feet](/blog/parameterized-cuda-graphs-cuda-135/).

## Core architecture

1. **Symbolic host-side tracing (`SymInt`, `SymPtr`, `SymTensor`, `SymFloat`):**
   - Traces once using concrete shape hints while emitting both **guards** (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge`,
     `DivisibleBy`, `PtrAligned`, `Int32Bounds`, `PinnedPtrEq`) and a flat two-phase bytecode update DAG
     (`SymExprProgram`) evaluated in Rust.
   - **Strict unsafe-concretisation guard (`strict_trace=True`):** silently calling `int(sym)`, `range(sym)`, or
     reading `sym_tensor.data_ptr()` raises `UnsafeConcretizationError` unless explicitly guarded (`ctx.guard_int(x)`)
     or address-pinned (`address_pinned=True`).
   - **Meta-function isolation (`local_dispatch`):** per-kernel dispatch checks (such as vectorised 16-byte vs. scalar
     paths) swap a single node's `CUfunction` in Rust without fragmenting the top-level graph variant cache.
2. **Three-tier kernel integration:**
   - **Tier 1 (`NativeKernel`, `ctx.copy`, `ctx.fill`, `ctx.memcpy_batch`):** direct PTX/cubin kernels loaded through
     `cuModuleLoadData` + `cuFuncGetParamInfo` record symbolic grids, blocks, shared memory, and arguments directly.
   - **Tier 2 (`ctx.call_kernel`, `ctx.call_attention`):** Sleek `@kernel` and `CompiledAttention` callables extract
     alignment and divisibility guards from their manifest and patch 128-byte Blackwell TMA `CUtensorMap` descriptors
     safely via NVIDIA's official `cuTensorMapReplaceAddress`. External JITs plug in via
     `sleek.graph.register_kernel_parameterizer(...)`.
   - **Tier 3 (`ctx.opaque_call`):** opt-in specialisation for opaque libraries using Rust ABI-padding-aware
     `dual_capture_diff` byte-diffing across disjoint probe allocations. Any unexplained differing byte raises
     `ParameterizationError` loudly.
3. **Rust fast path (`NativePatchExecutor`), liveness arenas &amp; progressive chunking:**
   - Evaluates guards in nanoseconds and updates graph nodes via `cuGraphExecKernelNodeSetParams_v2` /
     `cuTensorMapReplaceAddress` (`~0.18–0.23 µs/node` on B200/B300, `26×–91×` faster than a 4 MiB VMM remap).
   - Packs pure intermediates into **one** 512-byte-aligned interval-coloured device arena
     (`memory_mode="liveness_arena"`, cutting mixed graph+eager peak VRAM by **`68.8%`** and 6-block Triangle Attention
     arena VRAM by **`60.8%`**) with zero intermediate Python `Tensor` objects, or uses Sleek's stream-ordered pool
     (`memory_mode="caching_allocator"`). Capture probe tensors are released immediately after tracing.
   - **Progressive chunking (`chunking="auto"`):** splits graphs with `≥ 12` ops into geometric chunks (`4 -> 8 -> 16`)
     so early GPU execution hides CPU patching of later chunks on cold streams, and constructs output `sleek.Tensor`
     wrappers *after* `cuGraphLaunch` returns.
4. **Alignment &amp; distributed `StaticAddress` safety:**
   - Every Sleek CUDA allocation guarantees `≥ 256 B` base alignment.
   - Mark RDMA, NCCL, or NVSHMEM buffers with `sleek.empty(..., address_pinned=True)` or `t.pin_address()` so
     `ParameterizedGraph` emits a `PinnedPtrEq` guard and never rewrites their registered device address.

## Quick example

<div class="zone-row">{{< zone "gpu" "Local RTX 50 · $0.00" >}} {{< zone "remote" "Same API on B200 / B300" >}}</div>

```python
import sleek
from sleek.graph import ParameterizedGraph, ceil_div
from sleek.ptx import NativeKernel

k = NativeKernel(ptx_source, "vec_affine")

def pipeline(ctx, x, alpha):
    n = x.shape[0]
    grid = (ceil_div(n, 256), 1, 1)
    h = ctx.alloc((n,), sleek.float32, name="hidden")
    out = ctx.alloc((n,), sleek.float32, name="out")
    ctx.launch(k, grid=grid, block=(256, 1, 1), args=[h, x, alpha, 1.0, n])
    ctx.launch(k, grid=grid, block=(256, 1, 1), args=[out, h, 0.5, 0.0, n])
    return out

pg = ParameterizedGraph(
    pipeline,
    dynamic_dims={0: (0,)},
    memory_mode="liveness_arena",
    chunking="auto",
    upgrade_pdl="auto",             # fail-closed static PDL verification before enabling PDL edges
)

# One symbolic capture handles arbitrary unbucketed lengths & fresh input addresses
for n in (37, 128, 333, 1024, 4097):
    y = pg(sleek.zeros((n,), dtype=sleek.float32, device="cuda"), 2.0)

print(sleek.explain(pg))
```

## Declarative graph facades (`sleek.graph.{capture,while_,if_}`)

For common graph workflows without manual stream/builder plumbing, `sleek.graph` provides three fail-loud top-level
facades:

- **`sleek.graph.capture(step, *args, warmup=1, dynamic=None, upload=True, **kwargs)`:** captures a static `CUDAGraph`
  (when `dynamic=None`) or returns a configured `ParameterizedGraph` (when `dynamic=True` for pointer-only patching or
  `dynamic={arg_idx: (dim_idx, ...)}` for symbolic shapes, supporting `upgrade_pdl="auto"`).
- **`sleek.graph.while_(cond, body, *, max_iters, strategy="auto", ...)`:** builds a GPU-driven conditional `WHILE`
  graph with automatic strategy selection across `countdown`, `decode` (early-EOS token decode), `predicate`,
  `pingpong` (zero-`MEMCPY` `unroll_k=2` buffer swapping), and `budgeted` loops.
- **`sleek.graph.if_(cond, then_fn, else_fn=None, ...)`:** builds a depth-1 CUDA 13.5 conditional `IF` or `IF`/`ELSE`
  graph runner (`IfGraphRunner` / `IfElseGraphRunner`) obeying CUDA's `max_conditional_depth <= 1` rule.

## CUDA 13.5 native graph APIs (`sleek.cuda` &amp; `sleek.graph`)

Inspect active driver and graph feature support anytime via `sleek doctor` or Python:

```python
import sleek.cuda as sc

print(sc.driver_version())       # e.g. (13, 5)
print(sc.graph_capabilities())   # memcpy_batch, conditional_nodes, pdl_edges, tma_replace_addr, ...
```

- **Batched 1D copies (`CU_GRAPH_NODE_TYPE_MEMCPY_BATCH = 14`):** `sc.memcpy_batch(dsts, srcs, sizes)` captures
  natively (routing legacy stream `0` cleanly onto a blocking stream so stream-0 ordering is preserved) and
  `GraphBuilder.add_memcpy_batch_node(...)` / `BuiltGraph.update_memcpy_batch(...)` disable individual copies dynamically
  by setting `sizes[i] = 0`. Used automatically by `ag.Trainer` when loading `≥ 2` contiguous CUDA batch tensors.
- **Zero-`nvcc` GPU `WHILE` / `IF` / `SWITCH` conditionals:** `GraphBuilder.add_conditional_node(...)` +
  `add_child_graph_node(...)` compose captured `CUDAGraph`s inside GPU-driven loops. Pure-PTX 8.4 helpers
  (`sleek.graph.build_while_graph`, `build_decode_while_graph`) bind `.extern .func cudaGraphSetConditional` directly
  via `cuModuleLoadData` with zero `nvcc`, powering single-launch zero-overshoot EOS decode in
  `sleek.models.CausalLM.generate(..., use_while_graph=True)` (`1.55×–1.61×` early-EOS speedup on `SmolLM2-135M` and
  `MobileLLM-R1-140M`; `1.85×–1.90×` on 210-node chains on B200/B300).
- **Programmatic Dependent Launch (PDL) edges:** `GraphBuilder.add_edge(u, v, pdl=True)`, `CUDAGraph.edges()`,
  `CUDAGraph.upgrade_pdl_edges()`, and fail-closed `ParameterizedGraph(..., upgrade_pdl="auto")` overlap
  epilogue/prologue work safely only when kernels are verified to emit `griddepcontrol.wait` (`+2.4%` to `+3.9%`
  steady-state decode speed on `CausalLM`).
- **Device-updatable kernel nodes &amp; capture-safe teardown:** `GraphBuilder.add_kernel_node(..., device_updatable=True)`
  exposes `cudaGraphDeviceNode_t` handles for GPU-side updates, while capture-safe deferred `Drop` in `sleek-native`
  ensures Python garbage collection during active graph capture never triggers `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`.
- **Single-graph training hooks (`ag.Trainer(..., post_step_fn=...)`):** fold custom post-optimiser ops (such as `nGPT`
  hyperspherical weight retractions) into the same captured training `CUDAGraph` under a named `post_step` region
  (`7.22 ms -> 5.75 ms/step`, `1.25×` on RTX 5070 Ti).

See [The runtime](/docs/runtime/) for standard static `CUDAGraph`s and memory plans, [Static-Slab Autograd](/docs/guides/autograd/)
for fixed-shape training graphs, and [Benchmarks](/benchmarks/) for full reproducible RTX 5070 Ti, B200, and B300 tables.
