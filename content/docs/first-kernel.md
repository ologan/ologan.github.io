---
title: "Your First Verified Kernel"
description: "Write a custom typed Sleek kernel, inspect its plan and mathform on CPU, compile a cached .so, and verify on local GPU or Modal."
url: "/docs/guides/first-kernel/"
weight: 15
---

This guide walks through writing a custom typed Sleek kernel, inspecting its plan and mathform on CPU, checking its
PTX statically, and executing it with a Schema-3 verification record.

## 1. Define a Typed Kernel

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · Zero PyTorch" >}}</div>

Save a typed kernel program in a `.py` file (for example, `affine_bf16.py`):

```python
from sleek.dsl import BF16, F32, dims, f32, kernel
from sleek.dsl._core.plan import make_plan

R, C = dims(R=1, C=1)

@kernel(target="sm_120a")
def affine_bf16(x: BF16[R, C], scale: F32[C], bias: F32[C]):
    return {"y": BF16(f32(x) * scale + bias)}

plan = make_plan(affine_bf16)
print("program:", affine_bf16.name, "numeric_hash:", plan.numeric_hash())
```

You can also inspect any shipped catalog program across multiple Blackwell targets purely on CPU &mdash; no CUDA
driver, no compiler, and no PyTorch required:

```python
from sleek.dsl._core.catalog import load_catalog
from sleek.dsl._core.plan import make_plan

cat = load_catalog()
p120 = cat.program("bf16_gemm")
p120.target = "sm_120a"
p100 = cat.program("bf16_gemm")
p100.target = "sm_100f"

pl120 = make_plan(p120)
pl100 = make_plan(p100)
assert pl120.numeric_hash() == pl100.numeric_hash()
print("bf16_gemm numeric_hash (sm_120a == sm_100f):", pl120.numeric_hash())
```

## 2. Inspect the Plan &amp; Mathform

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before compiling or touching a GPU, inspect every derived, measured, and arbitrary choice Sleek makes for any
Blackwell target:

```bash
sleek explain bf16_gemm --target sm_100f
sleek explain bf16_gemm --target sm_120a
```

## 3. Compile on CPU &amp; Run Anywhere

<div class="zone-row">{{< zone "cpu" "Build: Local CPU" >}} {{< zone "gpu" "Run: Local GPU" >}} {{< zone "remote" "Run: Modal B200 / B300" >}}</div>

Compile to a portable `.so` in the content-addressed cache (`$SLEEK_HOME/cache/aot/`):

```bash
sleek build rms_norm_bf16 --target sm_100f
```

Then verify and benchmark on either your local GPU (`$0.00`) or Modal (`B200` / `B300`):

```bash
sleek verify rms_norm_bf16 --backend local --write-record
sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record
```

See [Iterate on Blackwell B200 / B300 with `.so` Bundles &amp; Modal](/docs/guides/remote-modal/) for batched
sessions and spend guardrails, and [CLI Reference](/docs/reference/cli/) for all options.
