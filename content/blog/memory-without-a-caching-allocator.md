---
title: "Memory without a caching allocator: pin_memory=True, staging pools and CPU memory plans"
slug: "memory-without-a-caching-allocator"
date: 2026-12-19
draft: false
wave: 3
description: "Why PyTorch's `pin_memory=True` takes up to **2× host RAM** (`3 µs` cached reuse for dynamic shapes), and why Sleek bets on exact `cuMemHostAlloc`, a **128 MiB** H2D staging ring, and CPU memory plans."
tags: ["pytorch", "memory", "runtime", "blackwell"]
---
**Someone recently remarked that PyTorch's `pin_memory=True` can allocate up to 2× more host RAM than you asked for.
We measured it on our Linux box: a 130 MiB pinned tensor took 256.3 MiB of RSS, and kept holding it after `del`.
PyTorch has a very good reason for doing that -- and Sleek makes the opposite trade-off.**

## Why PyTorch's `pin_memory=True` takes up to 2× RAM

In PyTorch, page-locked host memory goes through `CachingHostAllocator`. Like a slab allocator, it rounds allocations
up to powers of two and keeps freed blocks in a cache so the next request of a similar size returns without calling
the CUDA driver or the OS.

On a dynamic workload -- a `DataLoader` whose batches vary slightly in sequence length, or a script creating and
dropping pinned tensors every step -- that design is brilliant. Re-allocating a 16 MiB pinned tensor in a loop took
**3 microseconds** on our machine because PyTorch handed back a cached block without touching `cuMemHostAlloc`.

The cost shows up when your tensor sits just past a power-of-two boundary, or when shapes vary across steps. Here is
what we measured on our RTX 5070 Ti workstation (`PyTorch 2.13.0+cu130` vs Sleek, touching every 4 KiB page):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th class="num">Requested<br><span class="th-unit">(MiB)</span></th>
      <th class="num">PyTorch pinned<br>RSS <span class="th-unit">(MiB)</span></th>
      <th class="num">PyTorch<br>after <code>del</code></th>
      <th class="num">Sleek pinned<br>RSS <span class="th-unit">(MiB)</span></th>
      <th class="num">Sleek<br>after <code>del</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="num"><strong>17</strong></td>
      <td class="num cell-warn-2">33.87 <span class="cmp-note">(1.99&times;)</span></td>
      <td class="num cell-bad-1">{{< no "33.88 MiB" "cached" >}}</td>
      <td class="num cell-good-2">17.13 <span class="cmp-note">(1.01&times;)</span></td>
      <td class="num cell-good-2">{{< yes "0.13 MiB" >}}</td>
    </tr>
    <tr>
      <td class="num"><strong>65</strong></td>
      <td class="num cell-warn-2">128.00 <span class="cmp-note">(1.97&times;)</span></td>
      <td class="num cell-bad-1">{{< no "128.00 MiB" "cached" >}}</td>
      <td class="num cell-good-2">65.00 <span class="cmp-note">(1.00&times;)</span></td>
      <td class="num cell-good-3">{{< yes "0.00 MiB" >}}</td>
    </tr>
    <tr>
      <td class="num"><strong>130</strong></td>
      <td class="num cell-warn-2">256.32 <span class="cmp-note">(1.97&times;)</span></td>
      <td class="num cell-bad-1">{{< no "256.32 MiB" "cached" >}}</td>
      <td class="num cell-good-2">130.00 <span class="cmp-note">(1.00&times;)</span></td>
      <td class="num cell-good-3">{{< yes "0.00 MiB" >}}</td>
    </tr>
    <tr>
      <td class="num"><strong>260</strong></td>
      <td class="num cell-warn-2">512.04 <span class="cmp-note">(1.97&times;)</span></td>
      <td class="num cell-bad-1">{{< no "512.04 MiB" "cached" >}}</td>
      <td class="num cell-good-2">260.00 <span class="cmp-note">(1.00&times;)</span></td>
      <td class="num cell-good-3">{{< yes "0.00 MiB" >}}</td>
    </tr>
  </tbody>
</table>
</div>

And if you already hold a pageable CPU tensor and call `t.pin_memory()`, both frameworks allocate a second buffer and
copy into it, so both copies briefly coexist in host RAM. To avoid that peak in either framework, allocate pinned up
front (`empty(..., pin_memory=True)`).

## The honest trade-off in Sleek

Sleek does not ship a host caching allocator. `sleek.empty(..., pin_memory=True)` calls `cuMemHostAlloc` directly for
the exact byte count and `cuMemFreeHost` on drop (deferred only if a CUDA graph capture is active, because
`cuMemFreeHost` synchronises the device).

That means Sleek uses 1.00× the bytes you asked for and returns them immediately -- **and it is ~6,600× slower if you
allocate and drop pinned tensors in a tight loop**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>16 MiB pinned buffer pattern <span class="th-unit">(median of 20)</span></th>
      <th class="num">Time <span class="th-unit">(ms)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>PyTorch <code>torch.empty(..., pin_memory=True)</code> + <code>del</code></td>
      <td class="num cell-good-3">{{< yes "0.003" "3 µs, cached" >}}</td>
    </tr>
    <tr>
      <td>Sleek <code>sleek.empty(..., pin_memory=True)</code> + <code>del</code></td>
      <td class="num cell-bad-2">{{< no "19.963" "driver alloc + free" >}}</td>
    </tr>
    <tr>
      <td>Sleek pre-allocated pinned buffer reused (<code>buf[:]</code>)</td>
      <td class="num cell-good-2">{{< yes "0.017" "17 µs, zero driver calls" >}}</td>
    </tr>
  </tbody>
</table>
</div>

If your shapes change on every iteration and you want an allocator to hide that for you, PyTorch's caching allocators
are the right tool. Sleek is built for the opposite case: fixed-shape loops where you allocate buffers once, reuse
them, and want every megabyte accounted for.

### Reproduce it yourself

Save as [repro_pin.py](/blog/repro_pin.py) (Linux + NVIDIA GPU) and run `python3 repro_pin.py torch` and
`python3 repro_pin.py sleek`:

```python
import gc, statistics, sys, time

def rss_mib():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0

mode = sys.argv[1] if len(sys.argv) > 1 else "torch"
if mode == "torch":
    import torch
    _ = torch.empty(1, device="cuda"); torch.cuda.synchronize()
    alloc = lambda n: torch.empty(n, dtype=torch.uint8, pin_memory=True)
    touch = lambda t: t.__setitem__(slice(None, None, 4096), 1)
    flush = lambda: (torch.cuda.empty_cache(),
                     getattr(torch._C, "_host_emptyCache", lambda: None)())
else:
    import sleek
    _ = sleek.empty(1, dtype=sleek.uint8, device="cuda"); sleek.cuda.synchronize()
    alloc = lambda n: sleek.empty(n, dtype=sleek.uint8, device="cpu", pin_memory=True)
    touch = lambda t: t.numpy().__setitem__(slice(None, None, 4096), 1)
    flush = lambda: None

for mib in (17, 65, 130, 260):
    flush(); gc.collect()
    r0 = rss_mib()
    t = alloc(mib << 20); touch(t)
    r1 = rss_mib()
    del t; gc.collect()
    r2 = rss_mib()
    print(f"{mode:5s} req={mib:3d} MiB  rss=+{r1 - r0:6.2f} MiB  after_del=+{r2 - r0:6.2f} MiB")

flush()
for _ in range(2): x = alloc(16 << 20); del x
ts = []
for _ in range(20):
    t0 = time.perf_counter(); x = alloc(16 << 20); del x
    ts.append((time.perf_counter() - t0) * 1e3)
print(f"{mode:5s} 16 MiB alloc+del median: {statistics.median(ts):.3f} ms")
```

## Don't pin the whole tensor just to copy it once

Often you don't actually want a permanently pinned 260 MiB tensor -- you just want a fast host-to-device copy from a
NumPy array or checkpoint without taking a 2× host RAM hit.

For contiguous pageable CPU-to-GPU copies of **8 MiB or larger**, Sleek automatically streams chunks through a single
reusable **128 MiB** (`8 × 16 MiB`) page-locked staging pool in Rust, overlapping 4 CPU copy threads with DMA. You
never pin the source tensor at all:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th class="num">Payload<br><span class="th-unit">(MiB)</span></th>
      <th class="num">PyTorch pageable<br><span class="th-unit">(ms / GB/s)</span></th>
      <th class="num">Sleek pageable<br><span class="th-unit">(staged)</span></th>
      <th class="num">PyTorch pinned<br><span class="th-unit">(ms / GB/s)</span></th>
      <th class="num">Sleek pinned<br><span class="th-unit">(ms / GB/s)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="num"><strong>64</strong></td>
      <td class="num">9.06 <span class="cmp-note">(7.40 GB/s)</span></td>
      <td class="num cell-good-1">7.59 <span class="cmp-note">(8.84 GB/s)</span></td>
      <td class="num">4.74 <span class="cmp-note">(14.16 GB/s)</span></td>
      <td class="num cell-good-1">4.71 <span class="cmp-note">(14.26 GB/s)</span></td>
    </tr>
    <tr>
      <td class="num"><strong>128</strong></td>
      <td class="num">17.69 <span class="cmp-note">(7.59 GB/s)</span></td>
      <td class="num cell-good-2">12.29 <span class="cmp-note">(10.92 GB/s)</span></td>
      <td class="num">9.42 <span class="cmp-note">(14.25 GB/s)</span></td>
      <td class="num cell-good-1">9.38 <span class="cmp-note">(14.32 GB/s)</span></td>
    </tr>
  </tbody>
</table>
</div>

Pinned-to-GPU hits the same PCIe ceiling in both (~14.3 GB/s). For pageable copies, Sleek's fixed 128 MiB ring is up
to 44% faster than the driver's pageable path while capping pinned staging RAM at 128 MiB regardless of payload size.
Checkpoint loading in `sleek.io.load` uses the same fixed-ring pattern (`O_DIRECT` straight into device memory).

## On the GPU: planned memory instead of dynamic caching

Sleek applies the same philosophy to VRAM. For ad-hoc device tensors it delegates straight to CUDA's native
stream-ordered default memory pool (`cuMemAllocAsync` / `cuMemFreeAsync`, 512-byte alignment, no custom caching
allocator). For real workloads, it gives you four static tools instead:

1. **Know your peak on CPU before touching a GPU (`sleek.memory_plan`).**
   Wrap your build code in `sleek.memory_plan.planning(gpu)` with `CUDA_VISIBLE_DEVICES=""` — or run
   `ag.Trainer.plan_memory(..., device="b200")` directly on a static training step — and Sleek returns planned
   tensors with distinct synthetic addresses, never initialises CUDA, tracks lifetimes via weak references, and
   reports exact `peak_bytes`, `live_bytes`, `pinned_bytes`, and a per-call-site breakdown (`plan.by_site()`).
2. **Pack parameters into contiguous slabs (`sleek.arena`).**
   A `Layout` lays out all parameter regions with 16-byte vector alignment; an `Arena` allocates one contiguous 1-D
   buffer per role (weights, gradients, optimiser states) with zero per-tensor fragmentation, and can be sized on the
   `meta` device first.
3. **Pack transient activations by liveness (`sleek.graph` / `sleek.autograd`).**
   In Sleek's static graph and [static-slab autograd](/docs/guides/autograd/) layer (`sleek.graph.StepGraphRunner` and
   `sleek.autograd`), transient tensors are packed into disjoint byte slabs with `verify_no_overlap()`, checked up front
   by `check_step_graph_budget()`, and can optionally poison freed slices with `0xFF` bytes (NaN in FP32/BF16/FP8) to
   catch use-after-free bugs in tests. For dynamic-shape graphs that reuse a single interval-coloured arena across
   variable sequence lengths (`-60.8%` to `-68.8%` peak VRAM), see
   [shared liveness arenas in ParameterizedGraph](/blog/parameterized-cuda-graphs-cuda-135/#liveness-arena).
4. **Refuse silent allocations during capture (`CaptureError`).**
   Inside `with sleek.cuda.graph(g):`, any allocation raises `CaptureError` immediately instead of silently spinning
   up a private graph memory pool.

You can try `sleek.memory_plan` on any CPU machine right now without a GPU (`CUDA_VISIBLE_DEVICES=""`):

```python
import sleek
from sleek import memory_plan

gpu = {
    "name": "planned RTX 5070 Ti", "major": 12, "minor": 0,
    "total_memory": 16 << 30, "multi_processor_count": 70,
    "L2_cache_size": 48 << 20, "max_threads_per_multi_processor": 1536,
    "shared_memory_per_block_optin": 101376, "warp_size": 32, "clock_rate": 2482000,
}
with memory_plan.planning(gpu) as plan:
    w = sleek.empty(4096, 4096, dtype=sleek.bfloat16, device="cuda")      # 32 MiB
    tmp = sleek.empty(2048, 4096, dtype=sleek.bfloat16, device="cuda")    # 16 MiB
    stage = sleek.empty(130 << 20, dtype=sleek.uint8, pin_memory=True)    # 130 MiB host
    del tmp
    out = sleek.empty(2048, 4096, dtype=sleek.bfloat16, device="cuda")    # reuses peak slot

print(f"cuda_init={sleek._native.is_initialized()} "
      f"peak={plan.peak_bytes >> 20} MiB pinned={plan.pinned_bytes >> 20} MiB")
# -> cuda_init=False peak=48 MiB pinned=130 MiB
```

None of this replaces PyTorch's `CUDACachingAllocator` for dynamic research code -- PyTorch's expandable segments and
OOM retry heuristics are hard-won engineering for arbitrary graphs. When your loop has known shapes and you want zero
hidden copies, exact pinned RSS, and a byte-exact peak known on the CPU before launch, a thinner model buys you a lot
of clarity.

For the API and runnable examples, see the [runtime memory model](/docs/runtime/#memory-model),
[arenas](/docs/runtime/#arenas), [memory plans](/docs/runtime/#memory-plans),
[CUDA graphs](/docs/runtime/#cuda-graphs) documentation, the [Changelog](/changelog/), and our
[ZipSR-AdamW Blackwell reproduction](/blog/zipsr-adamw-blackwell-reproduction/) for a full
static-slab training memory study on Blackwell.
