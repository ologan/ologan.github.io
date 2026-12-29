---
title: "Remote B200 / B300 with .so Bundles, Forecast & Modal"
navTitle: "Remote B200 / B300"
description: "Forecast step time and VRAM on CPU, compile kernels once locally into cached .so bundles / two-level CAS closures, replay preflight air-gapped, and execute on local GPU or Modal/Vast.ai/Verda for pennies."
url: "/docs/guides/remote-modal/"
group: "reference"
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

Install Sleek (which includes the CuTe DSL AOT compiler out of the box) with the `[remote]` extra for Modal:

```bash
pip install "ologan-sleek[remote]"
modal setup   # one-time Modal authentication (stored locally by Modal; Sleek never reads or logs tokens)
```

Verify your environment without touching a GPU:

```bash
sleek doctor --no-gpu
```

## 1. Build &amp; Cache a Portable `.so` Locally

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Compile any catalogue program on CPU (`CUDA_VISIBLE_DEVICES=""`) for Blackwell data-centre (`sm_100f`) or native B300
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

## 2. Forecast &amp; Preflight Before Spending (`sleek forecast` &amp; `--dry-run`)

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Before renting a cloud GPU, estimate step time, VRAM headroom, and USD cost purely on CPU with `sleek forecast`, preview
exact bundle sizes and worst-case billing with `--dry-run`, or replay a packaged `.tar.gz` bundle air-gapped under
`python -I`:

```bash
sleek forecast --to B200 --backend modal --model-params 135000000 --steps 500 --local-step-ms 4.2 --max-usd 1.00
sleek run rms_norm_bf16 --backend modal:B200 --dry-run
sleek bench rms_norm_bf16 --backend modal:B300 --dry-run
sleek remote preflight --replay bundle.tar.gz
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

## 5. Air-Gapped Script Jobs, Multi-Cloud Backends &amp; CAS Tiers

<div class="zone-row">{{< zone "cpu" "Dry-run AOT record: Local CPU" >}} {{< zone "remote" "Execute: Modal / Vast.ai / Verda" >}}</div>

Beyond single catalogue kernels, `sleek.remote.run` (`sleek remote run` or shorthand `sleek run SCRIPT.py --gpu B200`)
runs full Python training or benchmark scripts air-gapped across pluggable **Modal**, **Vast.ai**, **Verda**, or local
subprocess backends:

- **Local dry-run AOT recording:** exercises your script on local CPU with `SLEEK_AOT_RECORD`, precompiles the exact
  used kernel closure (`sleek aot warm --from-record`), and ships only compiled artefacts (`SLEEK_AOT_OFFLINE=1`) so zero
  remote compilation happens on paid GPUs.
- **Cross-target verification:** `sleek verify PROGRAM --local sm_120a --remote sm_100f` chains local and remote
  compilation, static lint, and `VerdictCache`-backed verification in one command.
- **Two-level CAS tiers:** push or pull compiled blobs across local directories, Modal Volumes, HTTP, or S3 with
  SHA-256 verification (`sleek cache push modal://my-vol/cas --target sm_100f`, `sleek cache export bundle.tar.gz --closure`).
- **Async-signal-safe checkpoints:** `sleek.remote.Checkpointer` writes atomic checkpoints safely on preemption signals.

```bash
sleek run train.py --gpu B200 --backend modal --max-usd 1.00 --dry-run
sleek remote run train.py --gpu B200 --backend modal --max-usd 1.00 --result metrics.json
```

## Spend Guardrails &amp; Security

- **Hard cap before launch:** `BudgetLedger` (`flock`-locked Ledger v2) requires a mandatory `--max-usd` cap for paid
  backends, checks worst-case billable seconds (`boot_est + timeout + scaledown_window`) *before* creating a remote GPU
  job, and raises `BudgetExceededError` if it would exceed your cap.
- **Minimal idle billing:** Containers launch with `scaledown_window=2` and `max_containers=1`, guarded by a
  per-kernel subprocess watchdog so hangs or sticky CUDA errors cannot burn GPU seconds.
- **Zero credential handling:** Sleek never reads, logs, or transmits `~/.modal.toml` or `MODAL_TOKEN_*`;
  authentication is handled solely by the `modal` SDK.
