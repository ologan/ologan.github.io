---
title: "Memory without a caching allocator: pin_memory=True, staging pools and CPU memory plans"
slug: "memory-without-a-caching-allocator"
date: 2026-12-19
draft: false
wave: 3
description: "Why PyTorch's `pin_memory=True` takes up to **2× host RAM** (`3 us` cached reuse for dynamic shapes), and why Sleek bets on exact `cuMemHostAlloc`, a **128 MiB** H2D staging ring, and CPU memory plans."
tags: ["pytorch", "memory", "runtime", "blackwell"]
---
**Someone recently remarked that PyTorch's `pin_memory=True` can allocate up to 2x more host RAM than you asked for.
We measured it on our Linux box: a 130 MiB pinned tensor took 256.3 MiB of RSS, and kept holding it after `del`.
PyTorch has a very good reason for doing that -- and Sleek makes the opposite tradeoff.**

## Why PyTorch's `pin_memory=True` takes up to 2x RAM

In PyTorch, page-locked host memory goes through `CachingHostAllocator`. Like a slab allocator, it rounds allocations
up to powers of two and keeps freed blocks in a cache so the next request of a similar size returns without calling
the CUDA driver or the OS.

On a dynamic workload -- a `DataLoader` whose batches vary slightly in sequence length, or a script creating and
dropping pinned tensors every step -- that design is brilliant. Re-allocating a 16 MiB pinned tensor in a loop took
**3 microseconds** on our machine because PyTorch handed back a cached block without touching `cuMemHostAlloc`.

The cost shows up when your tensor sits just past a power-of-two boundary, or when shapes vary across steps. Here is
what we measured on our RTX 5070 Ti workstation (`PyTorch 2.13.0+cu130` vs Sleek, touching every 4 KiB page):

| requested size | PyTorch `pin_memory=True` RSS | PyTorch after `del` | Sleek `pin_memory=True` RSS | Sleek after `del` |
|---|---|---|---|---|
| 17 MiB | 33.87 MiB (1.99x) | 33.88 MiB (cached) | 17.13 MiB (1.01x) | 0.13 MiB |
| 65 MiB | 128.00 MiB (1.97x) | 128.00 MiB (cached) | 65.00 MiB (1.00x) | 0.00 MiB |
| 130 MiB | 256.32 MiB (1.97x) | 256.32 MiB (cached) | 130.00 MiB (1.00x) | 0.00 MiB |
| 260 MiB | 512.04 MiB (1.97x) | 512.04 MiB (cached) | 260.00 MiB (1.00x) | 0.00 MiB |

And if you already hold a pageable CPU tensor and call `t.pin_memory()`, both frameworks allocate a second buffer and
copy into it, so both copies briefly coexist in host RAM. To avoid that peak in either framework, allocate pinned up
front (`empty(..., pin_memory=True)`).

## The honest tradeoff in Sleek

Sleek does not ship a host caching allocator. `sleek.empty(..., pin_memory=True)` calls `cuMemHostAlloc` directly for
the exact byte count and `cuMemFreeHost` on drop (deferred only if a CUDA graph capture is active, because
`cuMemFreeHost` synchronises the device).

That means Sleek uses 1.00x the bytes you asked for and returns them immediately -- **and it is ~6,600x slower if you
allocate and drop pinned tensors in a tight loop**:

| 16 MiB pinned buffer pattern (median of 20) | time |
|---|---|
| PyTorch `torch.empty(..., pin_memory=True)` + `del` | 0.003 ms (3 us, cached) |
| Sleek `sleek.empty(..., pin_memory=True)` + `del` | 19.963 ms (driver alloc + free) |
| Sleek pre-allocated pinned buffer reused (`buf[:]`) | 0.017 ms (17 us, zero driver calls) |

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
NumPy array or checkpoint without taking a 2x host RAM hit.

For contiguous pageable CPU-to-GPU copies of **8 MiB or larger**, Sleek automatically streams chunks through a single
reusable **128 MiB** (`8 x 16 MiB`) page-locked staging pool in Rust, overlapping 4 CPU copy threads with DMA. You
never pin the source tensor at all:

| host-to-device copy (median of 7, RTX 5070 Ti) | PyTorch pageable | Sleek pageable (staged) | PyTorch pinned | Sleek pinned |
|---|---|---|---|---|
| 64 MiB | 9.06 ms (7.40 GB/s) | 7.59 ms (8.84 GB/s) | 4.74 ms (14.16 GB/s) | 4.71 ms (14.26 GB/s) |
| 128 MiB | 17.69 ms (7.59 GB/s) | 12.29 ms (10.92 GB/s) | 9.42 ms (14.25 GB/s) | 9.38 ms (14.32 GB/s) |

Pinned-to-GPU hits the same PCIe ceiling in both (~14.3 GB/s). For pageable copies, Sleek's fixed 128 MiB ring is up
to 44% faster than the driver's pageable path while capping pinned staging RAM at 128 MiB regardless of payload size.
Checkpoint loading in `sleek.io.load` uses the same fixed-ring pattern (`O_DIRECT` straight into device memory).

## On the GPU: planned memory instead of dynamic caching

Sleek applies the same philosophy to VRAM. For ad-hoc device tensors it delegates straight to CUDA's native
stream-ordered default memory pool (`cuMemAllocAsync` / `cuMemFreeAsync`, 512-byte alignment, no custom caching
allocator). For real workloads, it gives you four static tools instead:

1. **Know your peak on CPU before touching a GPU (`sleek.memory_plan`).**
   Wrap your build code in `sleek.memory_plan.planning(gpu)` with `CUDA_VISIBLE_DEVICES=""`: Sleek returns planned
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
   catch use-after-free bugs in tests.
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
[arenas](/docs/runtime/#arenas), [memory plans](/docs/runtime/#memory-plans), and
[CUDA graphs](/docs/runtime/#cuda-graphs) documentation.
