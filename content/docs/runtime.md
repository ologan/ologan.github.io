---
title: "The runtime"
navTitle: "The Runtime"
description: "Core Sleek runtime: explicit GPU/host/meta tensors, zero-copy DLPack, streams, CUDA graphs, GreenContexts, sleek.memory arenas & CPU plans, sleek.target/ptx, safetensors I/O, and v0.3.0 migration notes."
group: "core"
weight: 20
---

`sleek` holds tensors on the GPU and on the host, moves bytes between them, and launches kernels on streams and in
CUDA graphs. There is no hidden dynamic tape, no hidden caching allocator, and no operator dispatcher: a computation is
an explicit kernel you launch directly, or a static graph you plan before allocating a byte.

What the core runtime gives you:

- **Tensors** (`sleek.Tensor`) with PyTorch's names and semantics across `cuda`, `cpu` (optional `pin_memory=True`),
  and zero-byte `meta` devices, plus zero-copy **DLPack** both ways (`sleek.from_dlpack`, honouring
  `DLPACK_FLAG_BITMASK_READ_ONLY` and `readonly=True` for detached `requires_grad=True` PyTorch tensors).
- **Streams, events, `GreenContext`s &amp; CUDA graphs** (`sleek.cuda`, `sleek.graph`): explicit stream control,
  CUDA 13.5 spatial SM slicing and locality domains (`LocalityMismatchError` guard), zero-overhead `.prepare(...)`
  handles (backed internally by Rust `CEntryBatch`), graph upload/batched replay, and native L2 persistence windows.
- **Arenas &amp; CPU memory plans** (`sleek.memory`): Protocol-only `Workspace`, `Layout`, `Arena`, `VmmArena`, Blackwell
  `preset(...)`, `planning(...)`, and `MemoryPlan.show(format="text"|"svg")` (`sleek mem show`).
- **Target queries &amp; PTX escape hatch** (`sleek.target`, `sleek.ptx`): SM target resolution, ISA feature predicates,
  live SM count probing, `NativeKernel`, `compile_ptx_to_cubin`, and typed `sleek.ptx.typed_ptx`.
- **Flat tensor files** (`sleek.io`): validated, zero-pickle `safetensors` I/O straight into device memory.

Importing `sleek` loads only the Python standard library, and nothing touches CUDA until a tensor is placed on the GPU.
The native Rust module loads `libcuda.so.1` dynamically at run time (no CUDA toolkit required). Select a GPU with
`CUDA_VISIBLE_DEVICES` or `SLEEK_CUDA_DEVICE`.

> **Looking for higher-level subsystems?** They now live in focused guides:
> [Ops &amp; Kernels](/docs/guides/ops-and-kernels/) (`sleek.kernel`, `sleek.attention`, `sleek.ops`, per-row NVFP4, sparse-column protection, SSM INT8 state compression &amp; `[M, 1]` broadcasting),
> [AOT &amp; Caching](/docs/guides/aot-and-caching/) (`sleek.aot`, `preload=True` / `.load()`, `ExternalKernel` offline persistence, 2-level CAS, `sleekd`),
> [Static-Slab Autograd](/docs/guides/autograd/),
> [Parameterised CUDA 13.5 Graphs](/docs/guides/parameterized-graphs/),
> [Serving &amp; Multi-GPU](/docs/guides/serving-and-dist/) (`sleek serve`, `sleek.paged_kv` FP8/INT8 KV &amp; host-RAM offload, `GpuSamplingState`, `sleek.dist`),
> [Embeddings, Reranking &amp; Encoders](/docs/guides/embeddings-and-reranking/) (`TextEmbeddingModel`, `CrossEncoderReranker`, `BidirectionalEncoder`), and
> [Forensics &amp; Benchmarking](/docs/guides/forensics-and-bench/) (`sleek.bench`, `check`, `probe`, `bisect`).

## Tensors

<div class="zone-row">{{< zone "cpu" "Host & meta: Local CPU" >}} {{< zone "gpu" "Device ops: Local GPU" >}}</div>

```python
import numpy as np
import sleek

x = sleek.from_numpy(np.arange(12, dtype=np.float32)).reshape(3, 4)
assert (x.shape, x.stride(), x.dtype) == ((3, 4), (4, 1), sleek.float32)

col = x[:, 1]                              # a view: the same memory
col.fill_(-1.0)
assert x.numpy()[0].tolist() == [0.0, -1.0, 2.0, 3.0]

b = sleek.zeros(4, dtype=sleek.bfloat16)   # NumPy has no bfloat16: the host holds its bits
assert b.numpy().dtype == np.uint16
```

### Element types &amp; Blackwell low-precision formats

Sleek uses PyTorch's dtype names so tensors move smoothly across DLPack:

| Category | Sleek dtypes | Notes / Blackwell Tensor Core mapping |
|---|---|---|
| Standard | `bool`, `uint8`&ndash;`uint64`, `int8`&ndash;`int64`, `float16`, `bfloat16`, `float32`, `float64` | Native host and GPU types (`bfloat16` stored as `uint16` bits on host). |
| FP8 payloads | `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz` | 8-bit floating-point elements (`E4M3` / `E5M2`). |
| Scale factor | `float8_e8m0fnu` | Unsigned 8-bit power-of-two block scale (`E8M0`). |
| Packed FP4 | `float4_e2m1fn_x2` | Two 4-bit FP4 (`E2M1`) values packed per byte (DLPack 2&times;4-bit lanes). |

Blackwell block-scaled Tensor Core formats pair a low-precision data tensor with a separate scale-factor tensor:
**MXFP8** (`float8_e4m3fn`/`e5m2` + `float8_e8m0fnu` per 32), **MXFP4** (`float4_e2m1fn_x2` + `float8_e8m0fnu` per 32),
and **NVFP4** (`float4_e2m1fn_x2` + `float8_e4m3fn` per 16). For non-NumPy dtypes (`bfloat16`, FP8, FP4), `.numpy()`
returns exact raw bits (`uint16` or `uint8`) with zero silent conversion, and `.view(dtype)` reinterprets bits of the
same width.

An implicit operation on a GPU tensor that Sleek will not run behind your back raises `NoKernelError` (for example an
implicit device cast, non-pitched strided copy, non-contiguous `reshape()`, or indexing gather). Calling `bool(tensor)`
on a CUDA tensor raises `TypeError` (preventing hidden device-to-host syncs). When you want explicit device casts,
strided copies, or row gathers, call `sleek.ops.cast`, `sleek.ops.copy_strided`, or `sleek.ops.gather_rows` directly
(see [Ops &amp; Kernels](/docs/guides/ops-and-kernels/)).

The `meta` device tracks shapes, dtypes, and strides with zero memory allocated:

```python
import sleek

w = sleek.empty(4096, 4096, dtype=sleek.bfloat16, device="meta")
assert (w.shape, w.stride(), w.numel() * w.dtype.itemsize) == ((4096, 4096), (4096, 1), 32 << 20)
```

On the GPU, copies and CuTe DSL TVM-FFI kernels follow Sleek's current stream:

<div class="zone-row" style="margin-top: 0.2rem;">{{< zone "gpu" "Needs a GPU" >}}</div>

```python
# Needs a GPU
import numpy as np
import sleek

x = sleek.from_numpy(np.arange(8, dtype=np.float32)).to("cuda")
y = sleek.empty_like(x)
side = sleek.cuda.Stream()
side.wait_stream(sleek.cuda.current_stream())     # x was copied on the current stream
with sleek.cuda.stream(side):
    y.copy_(x)                                     # runs on `side`
side.synchronize()
assert y.cpu().numpy().tolist() == list(range(8))
```

## CUDA graphs &amp; `GreenContext` locality {#cuda-graphs}

<div class="zone-row">{{< zone "gpu" "Local GPU" >}}</div>

`sleek.cuda.graph` captures work into a `CUDAGraph`, keeps alive every tensor the graph touches, and raises
`CaptureError` on any allocation, uncached compile, or synchronous host/device transfer during capture:

```python
# Needs a GPU
import sleek

y = sleek.zeros(1024, device="cuda")
g = sleek.cuda.CUDAGraph()
with sleek.cuda.graph(g):           # captured on a side stream, not run
    y.fill_(2.0)
g.replay()
sleek.cuda.synchronize()
assert float(y.cpu().numpy().sum()) == 2048.0

try:
    with sleek.cuda.graph(sleek.cuda.CUDAGraph()):
        sleek.empty(16, device="cuda")
except sleek.CaptureError as e:
    print("refused:", e)
```

- **Zero-overhead dispatch &amp; hardware controls:** Call `.prepare(...)` on a `sleek.kernel(...)` handle to
  eliminate Python dispatch overhead (backed internally by Rust `CEntryBatch` for multi-kernel sequences); use
  `CUDAGraph.upload()` and `CUDAGraph.replay_n(count)` on captured graphs, plus `sleek.cuda.l2_persist_window(..., miss_prop="streaming", auto_limit=True)`
  and `sleek.cuda.max_active_clusters(cm, cn)` for Blackwell cache and cluster controls.
- **Inspectable graphs:** Wrap stages in `with sleek.cuda.graph_region(name):` to populate `g.regions`, `g.explain()`,
  Graphviz `g.debug_dot("step.dot")`, and optional NVTX markers (`nsys --cuda-graph-trace=node`).
- **CUDA 13.5 `GreenContext` &amp; locality domains:** Partition SMs spatially with `GreenContext`, pin allocations to a
  localised `MemoryPool`, and enforce domain boundaries loudly via `LocalityMismatchError`.
- **Dynamic shapes &amp; conditionals:** For unbucketed sequence lengths, TMA pointer patching, and `sleek.graph.{capture,while_,if_}`,
  see [Parameterised Dynamic-Shape CUDA Graphs](/docs/guides/parameterized-graphs/).

## Static-slab autograd {#static-slab-autograd}

For fixed-shape, zero-allocation Blackwell training inside a single `CUDAGraph` (with `ag.checkpoint`, grouped
`ag.Trainer` configuration, `AdamW`/`AdamWSR`, and Static-Slab DDP), see the full
[Static-Slab Autograd vs. PyTorch](/docs/guides/autograd/) guide.

## Target queries &amp; PTX escape hatch (`sleek.target`, `sleek.ptx`)

<div class="zone-row">{{< zone "cpu" "Target queries: Local CPU" >}} {{< zone "gpu" "NativeKernel: Local GPU" >}}</div>

- **`sleek.target`:** Blackwell SM target resolution (`resolve_target`), live SM count probing without creating a
  primary CUDA context (`resolve_sm_count`), PTX ISA version (`ptx_version_for`), and feature predicates
  (`is_sm10x_target`, `supports_pdl`, `supports_clc`, `supports_v8_256b`, `supports_f32x2`).
- **`sleek.ptx`:** Low-level PTX escape hatch (`compile_ptx_to_cubin`, `compile_ptx_batch`, `NativeKernel`,
  `encode_tma_2d_f32`, `alloc_like`, `resolve_stream`) plus the typed **`sleek.ptx.typed_ptx`** decorator
  (`Sig`/`In`/`Out`/`ScalarParam`/`grid`) with automatic `sleek-ptx` lint and `0 B` spill verification.

```python
import sleek

tgt = sleek.target.resolve_target()
print(tgt, "SMs:", sleek.target.resolve_sm_count(tgt), "PDL:", sleek.target.supports_pdl(tgt))
```

## Flat tensor files (`sleek.io`) {#flat-tensor-files}

<div class="zone-row">{{< zone "cpu" "read / save: Local CPU" >}} {{< zone "gpu" "load to device: Local GPU" >}}</div>

`sleek.io` reads and writes named tensors in the zero-pickle `safetensors` layout (4096-byte aligned), validating the
entire header up front and raising `FlatFileError` on any mismatch:

```python
import numpy as np
import sleek
from sleek import io

io.save("weights.flat", {"w": sleek.from_numpy(np.ones((2, 3), np.float32))}, {"note": "example"})
flat = io.read("weights.flat", expect={"w": (sleek.float32, (2, 3))})
assert flat.metadata == {"note": "example"} and flat.array("w").numpy().sum() == 6.0
```

- **`read(path, expect=None)`** &mdash; validates names, dtypes, and shapes into one read-only host buffer.
- **`load(path, into=None, method="direct")`** &mdash; loads directly into device memory (`direct` parallel `O_DIRECT`,
  `parallel`, `pinned`, `read`, or `mmap`).
- **`load_safetensors_dir(path, into=None)`** &mdash; handles single or sharded Hugging Face checkpoints
  (`model.safetensors.index.json`) with bit-exact tied-weight verification (`allow_tied_aliases`).
- **`read_header(path)`, `residency(path)`, `evict(path)`** &mdash; header inspection and OS page-cache control.

## Memory model

Sleek does not ship a custom caching allocator. Device and host allocations are direct, explicit, and predictable:

- **Device memory (`cuda`):** Backed by CUDA's stream-ordered pool (`cuMemAllocAsync` / `cuMemFreeAsync`, 512-byte
  alignment); trim unused blocks anytime with `sleek.cuda.empty_cache()`. Allocating inside capture raises `CaptureError`.
- **Page-locked host memory (`pin_memory=True`):** Calls `cuMemHostAlloc` directly for exact byte counts (deferred free
  during active graph capture); reuse pinned buffers across steps.
- **Large pageable uploads (`>= 8 MiB`):** Automatically stream through a reusable `128 MiB` (`8 × 16 MiB`) pinned
  staging ring in Rust so CPU copies overlap DMA without pinning the entire checkpoint.

## Arenas {#arenas}

<div class="zone-row">{{< zone "cpu" "Layout & meta: Local CPU ($0.00)" >}} {{< zone "gpu" "Device backing: Local GPU" >}}</div>

`sleek.memory` consolidates Sleek's L1 `Workspace` protocol, `Layout`, `Region`, `Arena`, `VmmArena`, Blackwell device
`preset(...)`, `plan(...)`, `planning(...)`, and `MemoryPlan.show(format="text"|"svg")` (with thin compatibility
re-exports retained at `sleek.arena` and `sleek.memory_plan`).

A `Layout` places named regions in ordered groups within one element space; an `Arena` backs each role (for instance
values and gradients) with one contiguous storage sharing identical offsets, verifiable on `meta` before allocating on GPU:

```python
import sleek
from sleek import memory as mem

layout = mem.Layout([("weights", [("w0", (64, 32)), ("w1", (32, 8))]),
                     ("biases", [("b0", (32,)), ("b1", (8,))])], align=16)
arena = mem.Arena(layout, {"value": sleek.bfloat16, "grad": sleek.float32})  # meta: no memory
assert layout.total == 2352 and layout.span("biases") == (2304, 2352)        # b1: 8 elements padded to 16
assert arena.view("grad", "w1").shape == (32, 8)
```

## Memory plans {#memory-plans}

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 (no GPU required)" >}}</div>

Inside `mem.planning(device)` (`sleek.memory.planning`), every GPU allocation returns a planned tensor without touching
VRAM, recording exact peak bytes, active `graph_region`, and lifetimes in a `Plan` object (`.peak_bytes`,
`.summary()`, `.explain()`). Pick a nominal Blackwell preset via
`mem.preset("b200" | "b300" | "rtx6000pro" | "rtx5090" | "rtx5070ti")` on a laptop CPU, or `mem.device_record()` on a
GPU host. For explicit `Arena` or `Workspace` objects (including model workspaces such as `EmbeddingWorkspace` and
`EncoderWorkspace` &mdash; see [Embeddings, Reranking &amp; Encoders](/docs/guides/embeddings-and-reranking/#static-cpu-vram-planning)),
call `mem.plan(arena, device="b200")` to build a `MemoryPlan` that you can render via `mp.show(format="text"|"svg")` or
save with `mp.save_json("plan.json")` for `sleek mem show plan.json`:

```python
import sleek
from sleek import memory as mem

# 1. Context-managed allocation tracker -> Plan (.peak_bytes, .summary(), .explain())
with mem.planning(mem.preset("b200")) as plan:
    with sleek.cuda.graph_region("weights"):
        a = sleek.empty(1000, dtype=sleek.float32, device="cuda")
    with sleek.cuda.graph_region("activations"):
        b = sleek.zeros(256, 4, dtype=sleek.bfloat16, device="cuda")
assert plan.peak_bytes == 1000 * 4 + 256 * 4 * 2
assert plan.summary()["fits"] and plan.summary()["cuda_graph_private_pool_bytes"] == 0

# 2. Arena / Workspace planner -> MemoryPlan (.show(format="text"|"svg"), .save_json(...))
mp = mem.plan(arena, device="b200")
mp.save_json("plan.json")       # render offline via `sleek mem show plan.json` or mp.show(format="svg")
```

## Timing &amp; forensics {#timing}

For interleaved A/B roofline benchmarking (`sleek.bench`), ULP/bitwise parity checks (`sleek.check`), in-graph
numerics probes (`sleek.probe`), and first-divergence DAG bisect (`sleek.bisect`), see
[Forensics &amp; Benchmarking](/docs/guides/forensics-and-bench/). For lower-level rotating-input CUDA graph timing,
`sleek.timing.compare({name: launch})` remains available.

## Errors {#errors}

| Exception | Raised for |
|---|---|
| `SleekError` *(internal base class)* | Structured `RuntimeError` base class inherited by `sleek.NoKernelError` and `sleek.LocalityMismatchError` (not exported at top level), carrying a stable `SLK-*` `.code`, actionable `Fix:` `.hint`, and optional `.docs` pointer |
| `sleek.NoKernelError` | Subclass of `SleekError`: an implicit operation on a GPU tensor that Sleek refuses without an explicit kernel or `sleek.ops.*` call |
| `sleek.LocalityMismatchError` | Subclass of `SleekError`: a localised `GreenContext` or stream accessed a tensor explicitly pinned to a different locality domain |
| `sleek.CudaError` | A driver call that failed; `args` is `(message, driver error name, code)` |
| `sleek.OutOfMemoryError` | A `CudaError` for GPU or page-locked host memory exhaustion |
| `sleek.CaptureError` | Something not allowed while a CUDA graph is captured (allocation, synchronous host/device copy, or uncached kernel compilation) |
| `sleek.io.FlatFileError` | A flat file whose header, names, dtypes, shapes, or size are not as they must be |

## `v0.3.0` API Cleanup &amp; Migration Notes {#v030-migration}

Sleek `v0.3.0` slimmed the top-level `sleek.__all__` surface (`90` &rarr; `57` symbols: 10 tensor constructors, 23
subpackages/surfaces, 5 exceptions, and 19 dtypes — preserving stdlib-only lazy `import sleek`) and consolidated
overlapping modules into clear architectural layers:

- **27 algorithm-family symbols moved to `sleek.ops`:** `PagedKVCache`, `MLACache`, `mla_paged_decode`,
  `SSD*`/`GDN*`/`GDP*` workspaces &amp; scan/step functions, `SplitKWorkspace`/`choose_split_k`/`splitk_*`,
  `quantize_fp8_*`/`fp8_blockwise_*`, and `tma_reduce_add_rows`/`encode_tma_2d_f32` now live under `sleek.ops.*`
  (alongside explicit `cast`, `copy_strided`, and `gather_rows`).
- **Target &amp; PTX split:** SM target and ISA queries (`resolve_target`, `ptx_version_for`, `is_sm10x_target`,
  `supports_pdl`, `supports_clc`, `supports_v8_256b`, `supports_f32x2`, `resolve_sm_count`) moved into `sleek.target`;
  `NativeKernel` and `compile_ptx_to_cubin` live in the `sleek.ptx` package (removed from top-level `sleek` and
  `sleek.graph`).
- **Unified facades &amp; retired shims:** `CompiledKernel` / `CompiledAttention` moved into `sleek.kernel` (retiring
  legacy `kernels` and `kernel_handle` modules); `create_block_mask` lives in `sleek.dsl`; `StepGraph`, `SlabPlan`, and
  `TensorSpec` live solely in `sleek.graph`; serving modules (`server`/`serving`) merged into `sleek.models.serve`;
  `PreparedCall` is internal (use `k.prepare(...)` on `sleek.kernel(...)`); dead hand-PTX `sleek.quant` `emit_ptx_*`
  fragment helpers were deleted.
- **Grouped `ag.Trainer` kwargs:** pass `batch=`, `optimizer=ag.optim.AdamW(...)`, `schedule=ag.schedule.wsd(...)`,
  and `runtime=ag.Runtime(...)` (see [Static-Slab Autograd](/docs/guides/autograd/)).

<details>
<summary>Full <code>v0.3.0</code> symbol rename table (from <code>docs/v030_migration_ledger.json</code>)</summary>

| Removed / moved pre-`v0.3.0` export | `v0.3.0` canonical location |
|---|---|
| Top-level `PagedKVCache`, `MLACache`, `mla_paged_decode` | `sleek.ops.PagedKVCache`, `sleek.ops.MLACache`, `sleek.ops.mla_paged_decode` |
| Top-level `{mamba2_ssd,gated_deltanet,gated_deltaproduct}_*` &amp; `SSD`/`GDN`/`GDP` workspaces | `sleek.ops.*` (or `sleek.ops.ssm.*`) |
| Top-level `SplitKWorkspace`, `choose_split_k`, `splitk_bf16_gemm`, `splitk_fp8_blockwise_gemm` | `sleek.ops.*` (or `sleek.ops.splitk.*`) |
| Top-level `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm` | `sleek.ops.*` (or `sleek.ops.blockwise_fp8.*`) |
| Top-level `tma_reduce_add_rows`, `encode_tma_2d_f32` | `sleek.ops.tma_reduce_add_rows`, `sleek.ops.encode_tma_2d_f32` |
| Top-level or `sleek.graph` `NativeKernel`; top-level `compile_ptx_to_cubin` | `sleek.ptx.NativeKernel`, `sleek.ptx.compile_ptx_to_cubin` |
| `sleek.ptx.{resolve_target,ptx_version_for,is_sm10x_target,supports_*,resolve_sm_count}` | `sleek.target.*` |
| Top-level `CompiledKernel`, `CompiledAttention`; retired `kernel_handle` &amp; `kernels` modules | `sleek.kernel.CompiledKernel`, `sleek.kernel.CompiledAttention`, `sleek.kernel` |
| Top-level `create_block_mask` | `sleek.dsl.create_block_mask` |
| `sleek.dsl` &amp; `sleek.models.training` `{StepGraph,SlabPlan,TensorSpec}` | `sleek.graph.{StepGraph,SlabPlan,TensorSpec}` |
| `sleek.models.{server,serving}` | `sleek.models.serve` |
| `sleek.arena` / `sleek.memory_plan` | `sleek.memory` *(thin compatibility re-exports retained)* |
| Top-level `PreparedCall` | Internal (`k.prepare(...)` on `sleek.kernel(...)`) |

</details>
