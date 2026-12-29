---
name: sleek-modal-preflight
description: >-
  8-Gate Go / No-Go pre-flight checklist for paid or multi-minute Modal GPU
  runs (NVIDIA B200, B300, A100-80GB training, calibration, benchmarking, or
  profiling) with Sleek: air-gapped CPU precompilation, isolated local
  dry-runs, persistent Volume caching, `cuEventRecord` profiling (never `nsys`
  on Modal), atomic checkpoints & idempotent resume, Blackwell PDL/L2/MXFP8
  checks, thermal timeout sizing, and `--max-usd` budget discipline.
---

# Modal GPU Pre-Flight Checklist (8-Gate Go / No-Go)

Run every applicable gate **before** launching a paid or multi-minute Modal GPU job. Do not skip a gate to "save five minutes" — one missed cubin, unverified branch, or undersized timeout wastes cloud credits and forces re-runs. Copy-paste code patterns and the pricing formula live in [references/modal-patterns.md](https://ologan.com/skills/sleek-modal-preflight/references/modal-patterns.md).

## Gate 1 — Target Arch & Air-Gapped CPU Precompile (`$0.00`)

- **Choose arch explicitly:** Use portable `sm_100f` / `sm_103f` for cross-SKU zero-recompile cubins; use arch-specific `sm_100a` / `sm_103a` when hardware-specific instructions require it (e.g., `cvt.rs.bf16x2.f32`, arch-specific `tcgen05`, CLC).
- **Precompile 100% of branches on CPU** using parallel `sleek.ptx.compile_ptx_batch` / AOT precompile helpers: trunk, eval, checkpoint reload, cooldown/hot-swap forks, and every enabled precision arm.
- **Static safety gates:** Assert `STACK == 0 B`, `fence_lint=PASS`, and `GLIBC <= 2.39` / `GLIBCXX <= 3.4.33` (Modal Ubuntu 24.04 base image).
- **Prove true air-gap:** Run containers with `SLEEK_PTX_OFFLINE=1`, `SLEEK_AOT_OFFLINE=1`, and `SLEEK_PTXAS_GUARD=1` (zero `nvcc`/`ptxas` at runtime), verify closure replay locally with `sleek remote preflight --replay <bundle.tar.gz>` (`sleek.remote.replay_bundle`), and confirm `air_gapped_ptxas_calls == 0` so a late branch can never fail at runtime with missing compiler tools.

## Gate 2 — Exact Reference Parity & Isolated `--local-dry-run` (`$0.00` GPU)

- **Reference parity first:** Verify exact parameter initialization, weight-decay mask (`ndim >= 2` / embedding rules), tokenization, and IEEE-754 FP32 eval equivalence before spending cloud credits.
- **Isolated local subprocess:** Build a local bundle (or `sm_120a` bundle if you have a local Blackwell GPU) and run `--local-dry-run` in a clean subprocess (fresh cache directory, zero host cache leaks, `SLEEK_DSL_BLOCK=torch` for torch-free Sleek paths) exercising **every** branch end-to-end: trunk -> atomic checkpoint -> reload -> resume-skip -> fork/hot-swap -> eval -> JSON receipt.

## Gate 3 — Persistent Modal Volume Caching (`gpu=None`, `$0.00` GPU)

- Populate a dedicated **dataset/eval Volume** (`/data`) in a CPU-only Modal container (`gpu=None`) with SHA-256, header, and size checks plus a written `manifest.json`. Never stream multi-GB HuggingFace downloads while paying GPU $/s.
- Mount a **separate persistent output Volume** (`/out`) for checkpoints, telemetry JSONL, and final receipts so partial progress survives crashes or timeouts.

## Gate 4 — Cheap Calibration & Hardware `cuEventRecord` Profile (`~$0.10–$0.35`)

- Run a short calibration (`< 3 min`) to confirm batch/micro-step geometry, VRAM headroom, and steady step latency before scaling to a multi-dollar job.
- **Never burn Modal credits on `nsys`:** Modal's container sandbox drops CUPTI `.nsys-rep` captures. Use hardware `cuEventRecord` (`sleek.cuda.Event(enable_timing=True)`) hooks around `NativeKernel.launch`, `CompiledKernel.__call__`, and `CompiledAttention` for `0.5 µs` per-kernel breakdowns (see [references/modal-patterns.md](https://ologan.com/skills/sleek-modal-preflight/references/modal-patterns.md)).
- Reserve **`ncu 2025.2.1`** (avoid `2026.2` on B200, which can return NaN counters) strictly for focused single-kernel hardware PMC passes (`-c 1`).

## Gate 5 — Atomic Checkpoints & Idempotent Resume

- Write every checkpoint and JSON receipt atomically (`.tmp.<pid>` + `fsync` -> `os.replace`, or use `sleek.remote.Checkpointer` with async-signal-safe `SIGTERM` preemption handling), then call **`out_vol.commit()` immediately** (and `out_vol.reload()` at container start).
- Implement idempotent resume-skip (`_plan_arm_resume()`) that validates checkpoint schema and step metadata so retries skip finished trunks or branches without re-billing completed work.

## Gate 6 — Blackwell & CUDA 13.5 Performance Gate

- **Single `CUDAGraph` per step:** `0` allocations inside capture; reuse `Trainer` / `CUDAGraph` via in-place state resets rather than re-capturing per branch/seed.
- **B200 mixed-graph PDL safety law:** NEVER blindly call `CUDAGraph.upgrade_pdl_edges()` on mixed `Trainer` graphs containing kernels without `griddepcontrol.wait` (CuTe GEMMs, FA4, or DSL elementwise) — on 148-SM B200 this causes read-before-write races (`loss=nan`). Call `upgrade_pdl_edges()` only on homogeneous pure-PTX graphs where 100% of consumers pass `pdl_lint` (`entry_wait_ok=True`); otherwise rely on per-kernel `NativeKernel.launch(..., pdl=True)`.
- **A/B `l2_persist_window`:** Bind during `CUDAGraph` capture (`set_persisting_l2_cache_size` before capture) and benchmark `miss_prop="streaming"` vs `"normal"` — `"streaming"` can regress hybrid models whose non-pinned stages reuse L2.
- **MXFP8-Hybrid crossover check:** Verify during calibration; MXFP8-Hybrid wins at wider hidden sizes (`D >= 2048`), while narrow widths (`D = 768`) often run faster in native BF16 due to quantization tax.

## Gate 7 — Thermal Steady-State Timeout Margin

- Expect **`6–10%` sustained-clock slowdown** over 30–60 min runs compared to 10-step cold-boost calibration peaks.
- Size Modal container `timeout >= 1.30 ×` (extrapolated steady-state train wall + all evals + checkpoint commits + container startup), with `max_containers=1` and `scaledown_window=2`.
- Use a dedicated Volume-backed Modal `@app.function(..., timeout=timeout_s)` for any run longer than ~10–15 minutes.

## Gate 8 — Pricing, Hard `--max-usd` Cap & Spend Discipline

- Always preview cost first with `--dry-run` or `sleek forecast --to B200` and enforce a hard `--max-usd` cap (`sleek.remote.run` / `sleek run --gpu` / `sleek verify` refuse paid launches without an explicit positive cap and record actual spend in `flock`-protected Ledger v2 under `WatchdogTeardown`):
  ```bash
  sleek forecast --to B200 my_kernel.py
  sleek verify my_kernel.py --backend modal:B200 --dry-run
  sleek verify my_kernel.py --backend modal:B200 --max-usd 0.25
  sleek run train.py --gpu B200 --max-usd 0.50 --dry-run
  sleek spend    # inspect cumulative Sleek remote spend
  ```
- Batch multiple shapes, variants, or A/B comparisons into **one** Modal container (`sleek compare`, `sleek tune`, `sleek batch`, or `Executor.session()`) to avoid paying container startup overhead per kernel.
- Never print, log, or commit `~/.modal.toml` or `MODAL_TOKEN_*` credentials. Check current Modal SKU pricing at launch time and log actual wall seconds and cost for every run (pass or fail).
