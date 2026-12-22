---
title: "The runtime"
description: "Minimal GPU/host tensors, zero-copy DLPack, streams, CUDA graphs, safetensors I/O, arenas, memory plans, and interleaved timing."
weight: 20
---

`sleek` holds tensors on the GPU and on the host, moves bytes between them, and launches kernels on streams and in
CUDA graphs. There is no hidden dynamic tape, no hidden caching allocator, and no operator dispatcher: a computation is
a compiled kernel you launch directly (or trace statically into a single pre-sized VRAM slab with `sleek.autograd`).

What it gives you:

- **Tensors** with torch's names and semantics for what they share (`shape`, `stride()`, `dtype`, views, `copy_`, `to`,
  `fill_`), across three devices:
  - `cuda` &mdash; GPU device memory.
  - `cpu` &mdash; host NumPy arrays (page-locked when `pin_memory=True`).
  - `meta` &mdash; shapes, dtypes, and strides only, with zero memory allocated.
- **DLPack** both ways, without copies: torch, NumPy, and kernels compiled with the CuTe DSL take Sleek tensors, and
  Sleek takes torch's and NumPy's. `sleek.from_dlpack(obj)` honours producer `DLPACK_FLAG_BITMASK_READ_ONLY` flags and
  automatically marks tensors with `requires_grad=True` read-only by default (preventing silent PyTorch autograd
  version-counter corruption; pass `readonly=False` only when intentionally mutating a writable buffer).
- **Streams, events, and CUDA graphs** (`sleek.cuda`): explicit stream control, zero-overhead kernel binding
  (`PreparedCall` / `CEntryBatch`), graph upload and batched replay (`replay_n`), plus native L2 persistence and
  cluster-occupancy queries.
- **Static-slab autograd** (`sleek.autograd`): reverse-mode differentiation (`value_and_grad`, `ag.Trainer`) with zero
  PyTorch and no hidden tape (see [Static-slab autograd](#static-slab-autograd)):
  - Liveness-packed VRAM slab captured into a single CUDA graph.
  - Activation checkpointing (`ag.checkpoint`).
  - Fused Blackwell ops (`tcgen05` FlashAttention, SwiGLU, norms, RoPE, `AdamW`).
  - Offline CPU cross-compilation (`step.precompile("sm_100f")`) and zero-pickle checkpoints.
- **Flat tensor files** (`sleek.io`): the safetensors layout, checked before anything is installed, loaded straight into
  device memory.
- **Arenas** (`sleek.arena`), **memory plans** made before anything is allocated (`sleek.memory_plan`), and an
  interleaved **timing** protocol for competing kernels (`sleek.timing`).
- **Multi-GPU NVLink 5 &amp; dynamic NCCL** (`sleek.dist`): cross-process POSIX-FD `MulticastRank` hardware NVLink `multimem`
  inside `CUDAGraph` (`30.04 µs/replay`), dynamic `dlopen("libnccl.so.2")` `ProcessGroup` with zero static link bloat,
  `TP=2` continuous-batching serving (`ContinuousBatchEngine` + `sleek serve`), and Static-Slab DDP (`ag.Trainer`).
- **Blackwell sequence &amp; decode primitives** (`sleek.ssm`, `sleek.splitk`, `sleek.mla`, `sleek.blockwise_fp8`): pure-PTX
  `0 B`-spill Mamba-2 SSD forward + 9-gradient analytic backward, Split-K BF16 &amp; FP8 blockwise GEMMs with deterministic
  and single-kernel 2-D hardware TMA reduce-store, absorbed MLA decode, and 2-CTA `tcgen05` FP8 blockwise GEMMs.

Importing `sleek` loads only the standard library, and nothing touches CUDA until a tensor is placed on the GPU. The
native module needs the NVIDIA driver (`libcuda`) at run time, and no CUDA toolkit. By default Sleek drives device 0;
select a GPU with `CUDA_VISIBLE_DEVICES` or set `SLEEK_CUDA_DEVICE` for multi-process `sleek.dist` workers.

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

- **MXFP8:** `float8_e4m3fn` (or `float8_e5m2`) data + `float8_e8m0fnu` scale per 32 elements.
- **MXFP4:** `float4_e2m1fn_x2` data + `float8_e8m0fnu` scale per 32 elements.
- **NVFP4:** `float4_e2m1fn_x2` data + `float8_e4m3fn` scale per 16 elements.

For dtypes that NumPy does not natively support (`bfloat16`, FP8, FP4), the host holds their raw bits in an unsigned
integer array of the same byte width (`uint16` or `uint8`). Calling `.numpy()` returns those exact raw bits with no
silent conversion, and `.view(dtype)` reinterprets bits of the same width.

An operation that would need a kernel Sleek does not have raises `NoKernelError` instead of doing something slow: a
dtype conversion on the device, a copy between two strided layouts that is not a 2-D pitched copy, a non-contiguous
device `reshape()`, or gathering with an index tensor. Calling `bool(tensor)` on a CUDA tensor raises `TypeError`
(preventing hidden device-to-host syncs), and `bool(tensor)` on a multi-element host tensor raises `RuntimeError`. Do
such work in your own kernel, or on the host with NumPy, where you can see it.

The `meta` device has shapes, dtypes, and strides and no memory, for checking a layout before anything is allocated:

```python
import sleek

w = sleek.empty(4096, 4096, dtype=sleek.bfloat16, device="meta")
assert (w.shape, w.stride(), w.numel() * w.dtype.itemsize) == ((4096, 4096), (4096, 1), 32 << 20)
```

On the GPU, copies follow the current stream, and so do kernels compiled with the CuTe DSL for TVM-FFI
(`--enable-tvm-ffi`): they take Sleek tensors as they are and launch on Sleek's current stream.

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

## CUDA graphs

<div class="zone-row">{{< zone "gpu" "Local GPU" >}}</div>

`sleek.cuda.graph` captures what the block issues into a `CUDAGraph`; `replay()` runs it again on the current stream.
A graph keeps alive every tensor its work touches, so dropping your references cannot free memory a replay still uses.
Allocating, compiling an uncached kernel (`sleek.compile` / `sleek.hosted`), or performing synchronous host/device
transfers (`cpu()`, `item()`, `tolist()`, `numpy(force=True)`, or synchronous `copy_()`) during a capture raises
`CaptureError` (allocate, warm up, and transfer before capturing, or use pinned memory with `non_blocking=True`);
frees during a capture wait for its end.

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

`sleek.PreparedCall(kernel, *args)` (and `CEntryBatch` for multi-kernel sequences) binds compiled kernels to their
arguments once so calls launch with zero Python conversion overhead. `CUDAGraph.upload()` and `replay_n(count)` reduce
replay launch latency, while `l2_persist_window(...)` and GPC-aware `max_active_clusters(cm, cn)` expose Blackwell
hardware controls directly from Rust.

To keep captured graphs inspectable rather than opaque blobs, wrap logical stages in
`with sleek.cuda.graph_region(name):` during capture: `g.regions`, `g.explain()`, and `g.to_dict()` report exact node ranges per region
(via `cuStreamGetCaptureInfo_v2`) alongside `private_pool_bytes = 0`, `g.debug_dot("step.dot", verbose=True)` exports
the Graphviz topology via `cuGraphDebugDotPrint`, and optional NVTX markers (`sleek.cuda.nvtx_range`) bridge
automatically to `nvtx` or `libnvToolsExt.so.1` for `nsys --cuda-graph-trace=node`. Set `SLEEK_LINEINFO=1` during kernel
compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) source correlation. For one-line CUDA-graphed
latency timing with optional L2 flushes, call `sleek.cuda.time_graph(fn, flush_l2_mb=64)`.

When buffer pointers or sequence lengths vary across calls without bucket padding, use
[Parameterised Dynamic-Shape CUDA Graphs](/docs/guides/parameterized-graphs/) (`sleek.graph.ParameterizedGraph`,
`memory_mode="liveness_arena"`, `cuTensorMapReplaceAddress` TMA patching, and CUDA 13.5 `memcpy_batch`, `WHILE`/`IF`
conditionals, and PDL edges).

## Static-slab autograd

<div class="zone-row">{{< zone "cpu" "Trace & precompile: Local CPU" >}} {{< zone "gpu" "Train: Local GPU" >}} {{< zone "remote" "Train: Modal B200 / B300" >}}</div>

`sleek.autograd` provides reverse-mode training with zero PyTorch and no hidden dynamic tape (see [Static-Slab Autograd vs. PyTorch](/docs/guides/autograd/) for a full side-by-side comparison, liveness diagram, and code examples):

- **Static VRAM slab &amp; checkpointing:**
  - `ag.Trainer` and pure-functional `value_and_grad` pack all activations into one liveness-planned device slab
    (`76.1%`&ndash;`80.6%` VRAM savings on 1&ndash;2 layer causal Transformers).
  - The full forward, backward, and optimiser step captures into a single CUDA graph.
  - `ag.checkpoint` recomputes selected subgraphs during backward, cutting peak slab VRAM a further `60%` on 4-layer
    Transformers (`39/39` bit-exact across B200 and B300).
- **Fused Blackwell ops:**
  - **Attention:** 2-CTA `tcgen05` FlashAttention (forward + deterministic 3-kernel backward).
  - **Norms, activations &amp; loss:** `layer_norm`, `rms_norm`, `swiglu`, `softmax`, `rope`, `transpose`, `cross_entropy`.
  - **Embeddings:** `embedding` with deterministic `ex.segsum` backward.
- **Optimiser &amp; gradient accumulation:**
  - 100% CUDA-graph-capturable `AdamW` with global `max_grad_norm` clipping and `cosine_lr`.
  - Static-arena `micro_steps` gradient accumulation with zero per-step allocations.
- **Offline CPU cross-compilation:**
  - `step.precompile("sm_100f")` with `SLEEK_AOT_OFFLINE=1` compiles the whole training step on local CPU.
  - Runs zero-recompile and `24/24` bit-exact across B200 and B300 (`1.11M tok/s` on a 1-layer B200 step).
- **Extensibility, verification &amp; checkpoints:**
  - `custom_vjp` for custom backward rules and `float64` `check_grad` for numerical gradient checks.
  - Zero-pickle `.npz` `save_checkpoint` / `load_checkpoint` restores GPU buffers in place for bit-exact `CUDAGraph`
    resume.
- **Multi-GPU Static-Slab DDP (`sleek.dist`):**
  - `ag.Trainer` replicates parameters (`broadcast_init=True`), packs gradients into a single contiguous `StaticDDPBucket`,
    and executes `all_reduce` + `AdamW` inside the same `CUDAGraph` (`0.1522 ms/step`, bit-exact `rank0 == rank1`, `0`
    loop allocations on `2× B200` NVLink 5).

## Multi-GPU NVLink 5 &amp; Zero-PyTorch Serving (`sleek.dist`, `sleek.models`)

<div class="zone-row">{{< zone "gpu" "Local GPU · sleek serve" >}} {{< zone "remote" "2× B200 NVLink 5 · TP=2 & DDP" >}}</div>

- **Cross-process NVLink multicast (`sleek.dist`):** `MulticastRank` exports and imports VMM multicast handles across
  processes via POSIX `SCM_RIGHTS` file descriptors and coordinates replays with device-side per-CTA epoch barriers
  (`graph_barrier=True`, `30.04 µs/replay` on `2× B200`). `ProcessGroup` loads `libnccl.so.2` via `dlopen` (`RTLD_LOCAL`),
  keeping `ldd sleek/_native.abi3.so` free of static `libcuda` or `libnccl` links, and tracks captured graphs via weakrefs
  so `.close()` resets every `CUgraphExec` before communicator teardown (eliminating NCCL `>= 2.26` teardown deadlocks).
- **Tensor-Parallel serving &amp; stdlib OpenAI SSE server (`sleek.models`):** `ContinuousBatchEngine` supports `TP=2`
  sharding (`100%` 64/64 token parity vs. `TP=1` on `2× B200` with `0` loop allocations), copy-on-write SHA-256 prefix
  sharing, W4A16 (`nvfp4`/`nf4`) weight compression, dual-die `GreenContext` isolation, and a pure-stdlib OpenAI-compatible
  HTTP/SSE server (`sleek serve <model>`). See [Scaling Beyond One GPU](/blog/tp2-nvlink5-serving-ddp-and-sleek-serve/).

## Blackwell Sequence &amp; Decode Primitives (`sleek.ssm`, `sleek.splitk`)

<div class="zone-row">{{< zone "gpu" "RTX 5070 Ti (sm_120a)" >}} {{< zone "remote" "B200 / B300 (sm_100f)" >}}</div>

- **Trainable &amp; servable Mamba-2 SSD (`sleek.ssm`):** 15 pure-PTX 8.8/9.5 Tensor-Core kernels (`0 B` spills across
  `sm_120a`, `sm_100f`, `sm_103f`, and compile-only Vera Rubin `sm_107f`) covering chunked prefill (`mamba2_ssd_chunk_scan`,
  `15.21 M tok/s` B300), single-token recurrent decode (`mamba2_ssd_step`, `4,980 GB/s` B300), and zero-atomic 9-gradient
  analytic backward (`mamba2_ssd_chunk_scan_bwd`, `5.167 ms` fwd+bwd on B300, 27/27 gradient digests 3-way bit-exact across
  RTX 5070 Ti, B200, and B300), with full `register_autograd` support in `sleek.torch`. See
  [Trainable &amp; Servable Mamba-2 SSD in Pure Blackwell PTX](/blog/mamba2-ssd-fwd-bwd-pure-ptx-blackwell/).
- **Blackwell Split-K GEMMs (`sleek.splitk`):** Pure-PTX BF16 and DeepSeek `1×128 / 128×128` FP8 blockwise Split-K GEMMs
  with `mode="deterministic"` (0-bit ascending reduction, 3-way bit-exact) and single-kernel `mode="tma_reduce"`
  (`cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`, `0 B` workspace for FP32, `2.42×–6.46×` faster
  on decode shapes up to `3,297 GB/s` on B300). See [Blackwell Split-K GEMMs with 2-D Hardware TMA Reduce-Store](/blog/blackwell-splitk-tma-reduce-store/).

## Flat tensor files

<div class="zone-row">{{< zone "cpu" "read / save: Local CPU" >}} {{< zone "gpu" "load to device: Local GPU" >}}</div>

`sleek.io.save` writes named tensors in the safetensors layout, in the order given, with the data section aligned to
4096 bytes. Every reader checks the whole header first and raises `FlatFileError` naming the field at fault; nothing
is unpickled.

```python
import numpy as np
import sleek
from sleek import io

io.save("weights.flat", {"w": sleek.from_numpy(np.ones((2, 3), np.float32))}, {"note": "example"})
flat = io.read("weights.flat", expect={"w": (sleek.float32, (2, 3))})
assert flat.metadata == {"note": "example"} and flat.array("w").numpy().sum() == 6.0
```

- **`read(path, expect=None)`** &mdash; loads the full data section into one read-only host buffer.
  - Validates names, dtypes, and shapes against `expect` up front.
  - Inspect values on CPU first, then install into GPU tensors with `copy_`.
- **`load(path, into=None, method="direct")`** &mdash; copies tensors directly into device memory (into `into` or newly allocated tensors). Available `method` options:
  - `direct` &mdash; parallel `O_DIRECT` readers through page-locked buffers (bypasses the OS page cache).
  - `parallel` &mdash; the same parallel readers through the OS page cache.
  - `pinned` &mdash; single reader through a page-locked buffer.
  - `read` &mdash; standard buffered file read.
  - `mmap` &mdash; memory-mapped file read.
- **`load_safetensors_dir(path, into=None)`** &mdash; loads standard checkpoint directories.
  - Supports a single `model.safetensors` file or shards listed in `model.safetensors.index.json`.
  - When `allow_tied_aliases` is enabled, a tied weight stored twice is accepted only if both copies match bit for bit.
- **Inspection &amp; cache control:**
  - `read_header(path)` &mdash; returns the validated metadata header without reading tensor data.
  - `residency(path)` / `evict(path)` &mdash; measure or drop the file's OS page-cache pages for cold-load benchmarks.

<div class="zone-row" style="margin-top: 0.2rem;">{{< zone "gpu" "Needs a GPU" >}}</div>

```python
# Needs a GPU
import numpy as np
import sleek
from sleek import io

io.save("w.flat", {"w": sleek.from_numpy(np.arange(6, dtype=np.float32))})
out = io.load("w.flat", method="pinned")
stats = out.pop(None)                   # timings and byte counts
assert out["w"].is_cuda and out["w"].cpu().numpy().tolist() == list(range(6))
print(stats["bytes"], "bytes")
```

## Memory model

Sleek does not ship a custom caching allocator. Device and host allocations are direct, explicit, and easy to predict:

- **Device memory (`cuda`):**
  - Backed by CUDA's default stream-ordered pool (`cuMemAllocAsync` / `cuMemFreeAsync`, 512-byte alignment, release
    threshold `u64::MAX`).
  - Freed on the stream that allocated it; call `sleek.cuda.empty_cache()` to trim unused blocks back to the driver.
  - Allocating during CUDA graph capture raises `CaptureError` instead of creating a hidden private graph pool.
- **Page-locked host memory (`pin_memory=True`):**
  - Calls `cuMemHostAlloc` directly for the exact requested byte count &mdash; no power-of-two rounding and no host
    caching pool.
  - Calls `cuMemFreeHost` on drop (deferred while a CUDA graph capture is active, since `cuMemFreeHost` synchronises the
    device).
  - Reuse pinned buffers allocated once with `sleek.empty(..., pin_memory=True)` instead of allocating every step;
    calling `t.pin_memory()` on a pageable tensor allocates a second buffer and copies into it.
- **Large pageable host-to-device copies (`>= 8 MiB`):**
  - Automatically stream through a single reusable `128 MiB` (`8 x 16 MiB`) page-locked staging ring in Rust.
  - Overlaps CPU copies with DMA so you do not need to pin an entire source tensor or checkpoint for a one-off upload.

## Arenas

<div class="zone-row">{{< zone "cpu" "Layout & meta: Local CPU" >}} {{< zone "gpu" "Device backing: Local GPU" >}}</div>

A `Layout` places named regions, in ordered groups, in one element space; an `Arena` holds one contiguous storage per
role (say, values and gradients) with the same offsets, and a view per region. On the `meta` device an arena has no
memory, so its sizes can be checked before it is allocated on the GPU with the very same offsets.

```python
import sleek
from sleek.arena import Arena, Layout

layout = Layout([("weights", [("w0", (64, 32)), ("w1", (32, 8))]),
                 ("biases", [("b0", (32,)), ("b1", (8,))])], align=16)
arena = Arena(layout, {"value": sleek.bfloat16, "grad": sleek.float32})     # meta: no memory
assert layout.total == 2352 and layout.span("biases") == (2304, 2352)       # b1: 8 elements padded to 16
assert arena.view("grad", "w1").shape == (32, 8)
```

## Memory plans

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 (no GPU required)" >}}</div>

Inside `sleek.memory_plan.planning(device)`, every request for GPU memory returns a planned tensor at an address that
is not memory, and the plan records the request, its caller, its active `sleek.cuda.graph_region`, and its lifetime:
the peak of a program is known before a byte is allocated, and without a GPU. `device` describes the GPU planned for
(`memory_plan.device_record()` reads exact numbers on a GPU host, or pick a nominal Blackwell preset via
`memory_plan.device_preset("b200" | "b300" | "rtx6000pro" | "rtx5090" | "rtx5070ti")` on a laptop CPU). Inspect
headroom and regions with `plan.by_region()`, `plan.summary()`, and `plan.explain()`.

```python
import sleek
from sleek import memory_plan

with memory_plan.planning(memory_plan.device_preset("b200")) as plan:
    with sleek.cuda.graph_region("weights"):
        a = sleek.empty(1000, dtype=sleek.float32, device="cuda")
    with sleek.cuda.graph_region("activations"):
        b = sleek.zeros(256, 4, dtype=sleek.bfloat16, device="cuda")
assert plan.peak_bytes == 1000 * 4 + 256 * 4 * 2
assert plan.summary()["fits"] and plan.summary()["cuda_graph_private_pool_bytes"] == 0
```

## Timing

<div class="zone-row">{{< zone "gpu" "Local GPU" >}}</div>

`sleek.timing.compare({name: launch})` times competing launches the same way for all: each candidate's launches are
captured once as a short CUDA graph over rotating input sets (so that consecutive calls do not find their inputs in
L2), the graphs are replayed interleaved in rotating order, and each candidate gets the median over at least five
rounds. A candidate that allocates during capture is reported with an error and no time.

## Errors

| Exception | Raised for |
|---|---|
| `NoKernelError` | An operation on a GPU tensor that Sleek has no kernel for |
| `CudaError` | A driver call that failed; `args` is `(message, driver error name, code)` |
| `OutOfMemoryError` | A `CudaError` for GPU or page-locked host memory exhaustion |
| `CaptureError` | Something not allowed while a CUDA graph is captured (allocation, synchronous host/device copy, or uncached kernel compilation) |
| `sleek.io.FlatFileError` | A flat file whose header, names, dtypes, shapes, or size are not as they must be |
