---
title: "Verify and benchmark on B200 and B300 for pennies: sleek CLI and sleek.remote"
slug: "remote-b200-for-pennies"
date: 2026-12-21
draft: false
wave: 3
description: "Compile Blackwell kernels once locally on CPU into a content-addressed `.so` cache, lint PTX statically, and execute on local GPU (**$0.00**) or Modal B200/B300 for pennies (**$0.0231** for a 3-kernel batch)."
tags: ["blackwell", "modal", "cli", "runtime"]
---
**Most GPU developers do not have a B200 or B300 sitting under their desk. Renting one interactively to edit code,
install PyTorch, and wait for JIT compilation burns dollars before your kernel runs once. In Sleek `0.1.3`, the
same `sleek` CLI compiles once locally on your CPU, checks PTX statically, and executes the compact `.so` on either
your local GPU (`$0.00`) or Modal B200 / B300 for a couple of cents.**

{{< zone-strip >}}

## 1. Install and explore with zero GPU

Sleek `0.1.3` ships portable `manylinux_2_28` wheels for both `x86_64` and `aarch64` (`3.73 MB`), plus
the 35 KB stdlib-only `sleek-ptx` package. To add the CuTe DSL compiler and Modal SDK:

```console
$ pip install "ologan-sleek[all]"
$ sleek doctor --no-gpu
$ sleek explain bf16_gemm --target sm_100f
```

`sleek doctor --no-gpu` and `sleek explain` run on any Linux laptop with no CUDA driver installed. Every derived,
measured, and arbitrary decision in the kernel plan prints with its reason before a single line of PTX is compiled
([CLI reference](/docs/reference/cli/)).

## 2. Compile once on CPU into a content-addressed `.so` cache

When you run `sleek build`, compilation happens locally with `CUDA_VISIBLE_DEVICES=""`:

```console
$ sleek build rms_norm_bf16 --target sm_100f
```

Under the hood, Sleek:

1. Emits and compiles a standalone C-ABI shared library (`.so`) + header (`.h`) + `manifest.json`.
2. Runs `sleek-ptx` fence lint and structural fingerprinting (`raw`, `norm`, `bag`).
3. Verifies `GLIBC <= 2.39` symbol portability so the `.so` loads cleanly inside Ubuntu 24.04 Modal containers.
4. Stores the build under `$SLEEK_HOME/cache/aot/<target>/<key>/`. Running `sleek build` again is an instant
   `CACHE HIT` (`0.0 s`).

For pure-PTX kernels compiled via `sleek.compile_ptx_to_cubin`, the same offline discipline applies: point
`SLEEK_PTX_CUBIN_CACHE` at a directory of precompiled `.cubin` bundles and set `SLEEK_PTX_OFFLINE=1` inside the
container so remote runs load cached cubins directly with zero live `ptxas` calls.

## 3. Check the cost before spending a cent (`--dry-run`)

Every remote command supports `--dry-run` (`$0.00`):

```console
$ sleek run rms_norm_bf16 --backend modal:B200 --dry-run
$ sleek bench rms_norm_bf16 --backend modal:B300 --dry-run
```

Before creating any cloud container, Sleek's `BudgetLedger` computes worst-case billable seconds (boot estimate +
timeout + 2-second scaledown window) and refuses to launch with `BudgetExceededError` if it would exceed your
`--max-usd` cap (default `$0.50`).

## 4. Flip one flag between local GPU and Modal B200 / B300

Verify against Sleek's pure-NumPy oracle and stamp a local Schema-3 verification record on your desk card (`$0.00`):

```console
$ sleek verify rms_norm_bf16 --backend local --write-record
$ sleek bench rms_norm_bf16 --backend local --reps 40
```

Run the exact same workflow on a remote B200 or B300:

```console
$ sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record
$ sleek bench rms_norm_bf16 --backend modal:B300 --target sm_100f --dims R=4096,C=2048 --reps 40 --max-usd 0.50
```

Notice the second command: a single `sm_100f` `.so` binary compiled for B200 runs **zero-recompile** on NVIDIA B300
(`sm_103a`) as well.

## 5. Batch multiple kernels into one $0.02 container

In Python, `Executor.session()` amortises one container boot across a sweep of kernels or shapes:

```python
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
with ex.session(job="my-sweep", input_mode="oracle") as sess:
    sess.add("rms_norm_bf16", dims={"R": 256, "C": 576})
    sess.add("residual_add_bf16", dims={"R": 256, "C": 576})
    sess.add("bf16_gemm", dims={"M": 1024, "N": 1024, "K": 1024})

for v in sess.verdicts:
    for kv in v.kernels:
        print(kv.name, kv.status, f"oracle_pass={kv.oracle_pass}", f"median={kv.median_us:.1f} us")
```

To run the exact same script locally with zero changes, swap `"modal:B200"` to `"local"`.

Here is what that exact 3-kernel batch measured on a live Modal NVIDIA B200 (`sm_100f`, 148 SMs) using the initial
`0.1.0` release wheels (same workflow in `0.1.2`) -- zero PyTorch, zero remote CuTe DSL compiler, **11.0 seconds wall time, `$0.0231`
total GPU bill**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Kernel <span class="th-unit">(sm_100f)</span></th>
      <th class="num">Oracle</th>
      <th class="num">max_abs_err</th>
      <th class="num">B200 median<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">Local<br>memory</th>
      <th class="num">Deterministic</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>rms_norm_bf16</code></td>
      <td class="num cell-good-1">{{< yes "pass" >}}</td>
      <td class="num">0.006692</td>
      <td class="num"><strong>8.432</strong></td>
      <td class="num cell-good-1">{{< yes "0 B" >}}</td>
      <td class="num cell-good-1">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>residual_add_bf16</code></td>
      <td class="num cell-good-1">{{< yes "pass" >}}</td>
      <td class="num cell-good-2">0.0</td>
      <td class="num"><strong>7.744</strong></td>
      <td class="num cell-good-1">{{< yes "0 B" >}}</td>
      <td class="num cell-good-1">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>bf16_gemm</code> <span class="cmp-note">(1024&sup3;, tcgen05)</span></td>
      <td class="num cell-good-1">{{< yes "pass" >}}</td>
      <td class="num">0.03088</td>
      <td class="num"><strong>16.384</strong></td>
      <td class="num cell-good-1">{{< yes "0 B" >}}</td>
      <td class="num cell-good-1">{{< yes "yes" >}}</td>
    </tr>
  </tbody>
</table>
</div>

All three Schema-3 verification records stamped cleanly from the remote B200 verdicts.

## Guardrails and honest limits

- **Per-kernel subprocess watchdog:** containers launch with `scaledown_window=2` and `max_containers=1`, and a
  per-kernel watchdog prevents a deadlock or sticky CUDA error from burning your budget.
- **Zero credential handling:** Sleek never reads, logs, or transmits `~/.modal.toml` or `MODAL_TOKEN_*`;
  authentication is handled solely by `modal setup`.
- **What this is not:** `sleek.remote` is built for kernel verification, cross-card qualification, and targeted
  benchmarks -- not multi-node distributed training. For large training runs, use a dedicated cluster and PyTorch
  (exchanging verified Sleek kernels over zero-copy DLPack when helpful).

For end-to-end studies built on this exact workflow, see
[FlashAttention-4 for ~$4 on Modal](/blog/fa4-for-four-dollars/),
[Zero-copy Triangle Attention on Blackwell](/blog/triangle-attention-on-sleek/), and our
[ZipSR-AdamW Blackwell reproduction](/blog/zipsr-adamw-blackwell-reproduction/), along with
[Benchmarks](/benchmarks/) and the [Changelog](/changelog/). For complete flags, environment variables
(`SLEEK_HOME`, `SLEEK_MODAL_MAX_USD`, `SLEEK_PTX_CUBIN_CACHE`, `SLEEK_PTX_OFFLINE`), and setup steps, see the
[remote Modal guide](/docs/guides/remote-modal/), [your first verified kernel](/docs/guides/first-kernel/),
[verification records](/docs/guides/verification-records/), [CLI reference](/docs/reference/cli/), and
[install guide](/docs/install/).
