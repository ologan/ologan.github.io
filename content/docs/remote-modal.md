---
title: "Remote B200 / B300 with .so Bundles & Modal"
description: "Compile kernels once locally on CPU into cached .so bundles and verify or benchmark on local GPU or Modal B200/B300 for pennies."
url: "/docs/guides/remote-modal/"
weight: 40
---

Sleek splits kernel development cleanly across three environments: build and verify statically **locally on CPU**
(`$0.00`), iterate on a **local GeForce GPU** (`$0.00`), or ship the exact same `.so` binary to **Modal B200 / B300**
for pennies with zero remote JIT and a hard USD cap.

{{< zone-strip >}}

Because compilation happens once locally into a content-addressed `.so` cache (`$SLEEK_HOME/cache/aot/`) and only the
compact `.so` bundle (10&ndash;350 KiB) crosses the network to Modal, a typical B200/B300 iteration takes
**11&ndash;25 seconds** and costs pennies ($0.02&ndash;$0.06). Moreover, a single `sm_100f` `.so` binary runs
**zero-recompile** on both NVIDIA B200 (`sm_100a`) and NVIDIA B300 (`sm_103a`).

## Prerequisites

Install Sleek with the `compile` (for local CPU AOT compilation) and `remote` (for Modal) extras:

```bash
pip install "ologan-sleek[all]"
modal setup   # one-time Modal authentication (stored locally by Modal; Sleek never reads or logs tokens)
```

Verify your environment without touching a GPU:

```bash
sleek doctor --no-gpu
```

## 1. Build &amp; Cache a Portable `.so` Locally

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Compile any catalog program on CPU (`CUDA_VISIBLE_DEVICES=""`) for Blackwell data-centre (`sm_100f`) or native B300
(`sm_103f`):

```bash
sleek build rms_norm_bf16 --target sm_100f
```

Sleek automatically:

1. Compiles the kernel on CPU into a C-ABI shared library (`.so`) + header (`.h`) + `manifest.json`.
2. Runs `sleek-ptx` fence lint and PTX fingerprinting.
3. Checks `GLIBC <= 2.39` portability so the `.so` loads cleanly inside Ubuntu 24.04 Modal containers.
4. Caches the result under `$SLEEK_HOME/cache/aot/<target>/<key>/`. Running `sleek build` again is an instant
   `CACHE HIT` (`0.0 s`).

## 2. Preflight Cost Estimate (`--dry-run`)

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before spending anything on Modal, inspect bundle size and worst-case cost:

```bash
sleek run rms_norm_bf16 --backend modal:B200 --dry-run
sleek bench rms_norm_bf16 --backend modal:B300 --dry-run
```

## 3. Switch Seamlessly Between Local GPU and Modal

<div class="zone-row">{{< zone "gpu" "Local GPU · $0.00" >}}</div>

Run and verify against the NumPy oracle on a local GPU (`$0.00`):

```bash
sleek verify rms_norm_bf16 --backend local --write-record
sleek bench rms_norm_bf16 --backend local --reps 40
```

<div class="zone-row">{{< zone "remote" "Remote · Modal B200 / B300" >}}</div>

Run the exact same workflow on Modal B200 or B300 (with a hard `--max-usd` cap, default `$0.50`, logged in
`$SLEEK_HOME/modal_ledger.md`):

```bash
sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record
sleek bench rms_norm_bf16 --backend modal:B300 --target sm_100f --dims R=4096,C=2048 --reps 40 --max-usd 0.50
```

Passing `--write-record` stamps a local [Schema-3 Verification Record](/docs/guides/verification-records/) once all
remote oracle checks pass.

## 4. Batch Multiple Kernels in One Modal Container (Python API)

<div class="zone-row">{{< zone "cpu" "Estimate: Local CPU · $0.00" >}} {{< zone "remote" "Run: Modal B200 / B300" >}}</div>

To amortise one Modal container boot across an entire sweep of kernels or shapes, use `Executor.session()`. Preflight
cost estimation runs on CPU with zero GPU spend:

```python
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
est = ex.estimate()
assert est["backend"] == "modal:B200" and est["target"] == "sm_100f"
print(f"Estimated worst-case cost: ${est['worst_case_usd']:.4f} (cap ${est['ledger_cap_usd']:.2f})")
```

Then batch multiple kernels or shapes into ONE remote container launch (~$0.02&ndash;$0.05 total):

```python
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
with ex.session(job="my-sweep", input_mode="oracle") as sess:
    sess.add("rms_norm_bf16", dims={"R": 256, "C": 576})
    sess.add("residual_add_bf16", dims={"R": 256, "C": 576})

for v in sess.verdicts:
    for kv in v.kernels:
        print(kv.name, kv.status, f"oracle_pass={kv.oracle_pass}", f"median={kv.median_us:.1f} us")
```

To run the exact same Python script locally with zero changes, swap `"modal:B200"` to `"local"`.

## Spend Guardrails &amp; Security

- **Hard cap before launch:** `BudgetLedger` checks worst-case billable seconds (`boot_est + timeout +
  scaledown_window`) against `--max-usd` (or `SLEEK_MODAL_MAX_USD`) *before* creating a Modal container and raises
  `BudgetExceededError` if it would exceed your cap.
- **Minimal idle billing:** Containers launch with `scaledown_window=2` and `max_containers=1`, guarded by a
  per-kernel subprocess watchdog so hangs or sticky CUDA errors cannot burn GPU seconds.
- **Zero credential handling:** Sleek never reads, logs, or transmits `~/.modal.toml` or `MODAL_TOKEN_*`;
  authentication is handled solely by the `modal` SDK.
