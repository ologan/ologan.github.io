---
title: "Forensics & Benchmarking"
navTitle: "Forensics & Bench"
description: "Interleaved A/B roofline benchmarking (sleek.bench), torch-free ULP/bitwise parity (sleek.check), in-graph numerics probes (sleek.probe), bit-exact DAG bisect (sleek.bisect), and structured SleekError codes."
url: "/docs/guides/forensics-and-bench/"
group: "verify"
weight: 36
---

<div class="zone-row">{{< zone "cpu" "check / bisect: Local CPU ($0.00)" >}} {{< zone "gpu" "bench / probe: Local GPU" >}}</div>

Fast GPU code breaks silently: warm-L2 timing exaggerates speedups, loose `allclose` hides ULP and subnormal drift, `CUDA_LAUNCH_BLOCKING` breaks captured graphs, and multi-layer divergence is tedious to track down. Sleek ships four focused forensics modules &mdash; **`sleek.bench`**, **`sleek.check`**, **`sleek.probe`**, and **`sleek.bisect`** &mdash; alongside structured `SLK-*` exceptions.

## 1. A/B roofline benchmarking (`sleek.bench`)

`sleek.bench.bench` captures candidates inside CUDA graphs, flushes L2 between replays, alternates `A/B/B/A` rounds to cancel thermal boost drift, computes median and 95% confidence intervals, and prints hardware roofline utilisation (plus optional SVG output):

```python
import sleek

rep = sleek.bench.bench(
    candidate_fn,
    baseline=baseline_fn,
    rounds=7,
    l2_flush=True,
    work={"bytes": 2 * M * K * 2, "flops": 2 * M * N * K, "precision": "bf16"},
)
print(rep.explain())
```

Or run directly from the terminal on any `MOD.py::FN` callable:

```bash
sleek bench my_ops.py::cand --vs my_ops.py::base --rounds 7 --bytes 67108864 --precision bf16 --svg bench.svg
```

## 2. Torch-free ULP &amp; bitwise parity (`sleek.check`)

`sleek.check.check` verifies any callable or tensor against a reference across FP32, BF16, FP8 (`E4M3`/`E5M2`/`E8M0`), and packed FP4 (`float4_e2m1fn_x2`), reporting rel-L2, max-ULP, max-abs, bitwise diff count, NaN/Inf/subnormal mismatches, and canonical edge-shape probes (`EDGE_SHAPE_PROBES = (1, 17, 127, 128, 129, 255, 256, 257)`):

```python
import numpy as np
import sleek

rep = sleek.check.check(
    my_kernel,
    reference_numpy_fn,
    inputs={"x": np.random.randn(257, 128).astype(np.float32)},
    tol=sleek.check.ulp(1),
)
assert rep.passed
print(rep.explain())
```

## 3. In-graph zero-sync numerics telescope (`sleek.probe`)

`sleek.probe` records per-tensor health inside a live `CUDAGraph` with **zero host syncs** and **`0 B` stack spills** (backed by a CuTe DSL AOT butterfly-reduction kernel). Each slot captures `amax`, `nan_count`, `inf_count`, `zero_count`, `subnormal_count`, target-format saturation and underflow (`float8_e4m3fn`, `float8_e5m2`, `float4_e2m1fn_x2`), and a 16-bin IEEE log2 exponent histogram into a pre-allocated `ProbeRing`:

```python
import sleek

ring = sleek.probe.ProbeRing(capacity=64, names=("attn_out", "mlp_out"), target_format="float8_e4m3fn", device="cuda")

# Warm once eagerly, then safe inside a captured CUDAGraph (zero allocations, zero host sync)
sleek.probe.probe(attn_out, name="attn_out", ring=ring, step=0)
sleek.probe.probe(mlp_out, name="mlp_out", ring=ring, step=0)

# Save and inspect after replay
sleek.probe.save_npz(ring, "run_probe.npz")
print(sleek.probe.show(ring, only_alerts=False))
```

```bash
sleek probe show run_probe.npz --alerts --top 20
```

## 4. Bit-exact first-divergence bisect (`sleek.bisect`)

When two targets (`sm_120a` vs. `sm_100f`), schedule pins, or commits disagree at the end of a multi-op pipeline, `sleek.bisect` hashes every node's outputs (prefix SHA-256 + optional raw bits) and binary-searches the exact first divergent node:

```python
import sleek

rep = sleek.bisect.bisect(run_a, run_b, inputs=sample_inputs, label_a="sm_120a", label_b="sm_100f")
print(rep.explain())
assert rep.exact_match
```

```bash
sleek bisect snapshot step_a.py::run --inputs inputs.npz --out snap_a.npz
sleek bisect snapshot step_b.py::run --inputs inputs.npz --out snap_b.npz
sleek bisect compare snap_a.npz snap_b.npz
```

## 5. Structured `SleekError` diagnostics

Every Python-raised Sleek runtime exception (such as top-level `sleek.NoKernelError` and `sleek.LocalityMismatchError`) inherits from Sleek's internal `SleekError` base class (a `RuntimeError` subclass; not exported directly on `sleek`) carrying a stable `SLK-*` error code (`.code`), an actionable `Fix:` message (plus optional `.hint` and `.docs` fields):

```python
import sleek

try:
    x_cuda.to(sleek.float32)              # implicit device cast refused
except sleek.NoKernelError as err:
    print(err.code)                       # SLK-NO-KERNEL
    print(err)                            # [SLK-NO-KERNEL] ... Fix: call sleek.ops.cast(x, sleek.float32) ...
```

<details>
<summary>Exception hierarchy quick reference</summary>

| Exception | Inherits from | When it fires |
|---|---|---|
| `sleek.NoKernelError` | Internal `SleekError` (`RuntimeError`) | Implicit device operation with no kernel (`SLK-NO-KERNEL`); use an explicit kernel or `sleek.ops.*`. |
| `sleek.LocalityMismatchError` | Internal `SleekError` (`RuntimeError`) | Localised `GreenContext`/stream accessed a tensor pinned to a different locality domain (`SLK-LOCALITY-MISMATCH`). |
| `sleek.CudaError` | `RuntimeError` (native Rust) | CUDA Driver API error; `args` carries `(message, driver_error_name, code)`. |
| `sleek.OutOfMemoryError` | `CudaError` | GPU or page-locked host memory exhaustion. |
| `sleek.CaptureError` | `RuntimeError` (native Rust) | Allocation, synchronous copy, or uncached kernel compile attempted during `CUDAGraph` capture. |

</details>

Pair these runtime forensics tools with static checking in [PTX Checks &amp; Unified Linting](/docs/ptx/) and [Schema-3 Verification Records](/docs/guides/verification-records/).
