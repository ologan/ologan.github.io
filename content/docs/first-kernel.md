---
title: "Your First Verified Kernel"
navTitle: "First Verified Kernel"
description: "Write a custom typed Sleek kernel, inspect its plan and mathform on CPU, compile a cached .so, and verify on local GPU or Modal."
url: "/docs/guides/first-kernel/"
group: "start"
weight: 15
---

This guide walks through writing a custom typed Sleek kernel, inspecting its plan and mathform on CPU, checking its
PTX statically, and executing it with a Schema-3 verification record.

## 1. Define a Typed Kernel

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · Zero PyTorch" >}}</div>

Save a typed kernel program in a `.py` file (for example, `affine_bf16.py`):

```python
from sleek.dsl import BF16, F32, dims, f32, kernel, make_plan

R, C = dims(R=1, C=1)

@kernel(target="sm_120a")                  # pass lint="warn" or lint="error" (or SLEEK_LINT=1) for static checks
def affine_bf16(x: BF16[R, C], scale: F32[C], bias: F32[C]):
    return {"y": BF16(f32(x) * scale + bias)}

plan = make_plan(affine_bf16)
print("program:", affine_bf16.name, "numeric_hash:", plan.numeric_hash())
```

You can also inspect any shipped catalogue program across multiple Blackwell targets purely on CPU via the unified
`sleek.kernel(...)` front door &mdash; no CUDA driver, no compiler, and no PyTorch required:

```python
import sleek

k120 = sleek.kernel("bf16_gemm", target="sm_120a")
k100 = sleek.kernel("bf16_gemm", target="sm_100f")
assert k120.plan().numeric_hash() == k100.plan().numeric_hash()
print("bf16_gemm numeric_hash (sm_120a == sm_100f):", k120.plan().numeric_hash())
```

## 2. Inspect the Plan, Mathform &amp; Static Lint

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before compiling or touching a GPU, inspect every derived, measured, synthesised, pinned, and arbitrary choice Sleek
makes for any Blackwell target, and run the unified static linter (`sleek lint`) across your Python/DSL code and PTX:

```bash
sleek explain bf16_gemm --target sm_100f
sleek explain bf16_gemm --target sm_120a
sleek lint affine_bf16.py
```

## 3. Compile on CPU &amp; Run Anywhere

<div class="zone-row">{{< zone "cpu" "Build: Local CPU" >}} {{< zone "gpu" "Run: Local GPU" >}} {{< zone "remote" "Run: Modal B200 / B300" >}}</div>

Compile to a portable `.so` in the content-addressed cache (`$SLEEK_HOME/cache/aot/` and the two-level CAS managed by
`sleek cache`):

```bash
sleek build rms_norm_bf16 --target sm_100f
sleek inspect rms_norm_bf16 --target sm_100f
```

Then verify and benchmark on either your local GPU (`$0.00`) or Modal (`B200` / `B300`), or cross-verify across targets:

```bash
sleek verify rms_norm_bf16 --backend local --write-record
sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record
sleek verify rms_norm_bf16 --local sm_120a --remote sm_100f
```

For quick local ULP/bitwise parity checks and interleaved A/B roofline benchmarking of any Python callable, use
`sleek.check` and `sleek.bench` (`sleek bench MOD.py::FN --vs MOD.py::BASE`). See
[Remote B200 / B300 with `.so` Bundles, Forecast &amp; Modal](/docs/guides/remote-modal/) for batched sessions,
CPU-only `sleek forecast`, and spend guardrails, and [CLI Reference](/docs/reference/cli/) for all options.
