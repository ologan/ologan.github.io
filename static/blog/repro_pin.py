#!/usr/bin/env python3
"""Reproduce pinned host RSS and 16 MiB alloc+del latency for PyTorch or Sleek.

Usage:
    python3 repro_pin.py torch
    python3 repro_pin.py sleek
"""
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
