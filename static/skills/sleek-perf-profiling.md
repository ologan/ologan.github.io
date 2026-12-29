---
name: sleek-perf-profiling
description: >-
  Blackwell kernel, CUDA Graph, prefill/decode, and training performance &
  profiling playbook for Sleek: early `nsys`/`ncu` profiling before optimizing,
  multi-regime roofline & prefill host-tax audits, PDL/CLC/L2/CUDA 13.5
  checklists, experiment harness utilization, and Linux PCIe NUMA locality.
---

# Blackwell Performance, Profiling (`nsys` / `ncu`) & CUDA 13.5 Playbook

Use this skill **before** writing a v2 kernel optimization, running a head-to-head benchmark, or launching a multi-run GPU sweep on NVIDIA Blackwell (`sm_120a`, `sm_121a`, `sm_100a`/`sm_100f`, `sm_103a`/`sm_103f`).

For the full 10-area Blackwell ISA, graph compression, PDL, CLC, L2 persistence, and CUDA 13.5 tuning checklist, see [references/blackwell-checklist.md](https://ologan.com/skills/sleek-perf-profiling/references/blackwell-checklist.md).

---

## 1. Profile Early — Measure Before Guessing

Never guess whether a kernel or training step is launch-bound, memory-bound, ALU-bound, or CPU-starved. Capture **timeline (`nsys`) + kernel counters (`ncu`)** on your v1 baseline first.

### A. System & `CUDAGraph` Node Timeline (`nsys`)

- Wrap logical phases in `with sleek.cuda.graph_region("stage_name"):` so both `CUDAGraph.explain()` and `nsys` show exact per-stage node ranges.
- Capture with `--cuda-graph-trace=node` (required to see individual kernels inside a captured `CUDAGraph` rather than one opaque `cuGraphLaunch` bar):
  ```bash
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --stats=true \
    -o /tmp/profile_v1 --force-overwrite=true <cmd>
  nsys stats --report cuda_gpu_kern_sum /tmp/profile_v1.nsys-rep
  ```
- Inspect first:
  1. **GPU idle gaps / CPU serialization** (host prep, Python syncs, re-tracing, non-batched HtoD copies).
  2. **Launch count & per-kernel launch tax** (e.g., 64 single-tensor launches vs 1 descriptor-table multi-tensor launch).
  3. **Top-5 GPU time consumers** (`GpuAutogradRunner.profile_regions()` also gives zero-dependency per-region CUDA-event timings).
- **Cloud sandbox / Modal `nsys` caveat:** Use `nsys` locally or on bare-metal/VM hosts with CUPTI access. In sandboxed containers (such as Modal) that drop CUPTI `.nsys-rep` traces, use hardware `cuEventRecord` hooks (`sleek.cuda.Event(enable_timing=True)`, see `sleek-modal-preflight`), and reserve `ncu 2025.2.1` strictly for focused single-kernel PMC passes.

### B. Kernel Roofline & Stall Diagnosis (`ncu`)

- Compile with `SLEEK_LINEINFO=1` (forwards `CUTE_DSL_LINEINFO=1`) for SASS/PTX line correlation.
- Capture minimal focused passes (`-k regex:<name> -c 1`, `--clock-control none` or `base`):
  ```bash
  ncu --clock-control none -k regex:<kernel> -c 1 \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --section WarpStateStats --section ComputeWorkloadAnalysis \
    --section MemoryWorkloadAnalysis \
    --export /tmp/k_ncu --force-overwrite <cmd>
  ncu --import /tmp/k_ncu.ncu-rep --page details --csv > /tmp/k_details.csv
  ```
- For per-instruction SASS stalls, add `--section SourceCounters --import-source yes`.
- **Non-root `ERR_NVGPUCTRPERM` & `ncu` version note:** On hosts where non-root PMC counters are restricted, combine local `nsys` + `sleek.cuda.time_graph(..., flush_l2_mb=64)` + `sleek inspect` SASS mix (or capture `ncu` in a privileged VM/container; on B200 prefer `ncu 2025.2.1` and avoid `2026.2`, which can return NaN counters).
- Always measure **real wall timing without `ncu`** (under `ncu`, kernels serialize and replay 20–40×).

---

## 2. Multi-Regime Roofline & Sanity-Check Gate (Never Profile Only `B = 1`)

A kernel hitting speed-of-light at `B = 1` can hide a `3–5×` cliff at `B = 8`, `B = 16`, `B = 64`, or small prefill `T = 6`:

1. **Profile every dispatch regime (`nsys` + `ncu` + CPU `cProfile`):** Whenever paths switch across regimes (`B = 1` GEMV, `B = 4/8` multi-tok GEMV, `B = 16` GEMV→GEMM crossover, `B = 64+` batched GEMM, prefill `T = 6, 128, 512+`), profile **every** regime.
2. **Enforce physics, dtype-ratio, and host-dispatch sanity checks before trusting any table:**
   - **Dtype bandwidth-ratio check:** In memory-bound regimes (`AI < ridge`), if a 2×–4× smaller weight dtype (NVFP4 / MXFP8) fails to beat BF16 clearly — or loses to BF16 — treat it immediately as a P0 kernel/dispatch bug and run `ncu`. In compute-bound prefill (`T >= 256..512`), verify weight-only `W4A16` matches the BF16 TC roofline rather than regressing behind it.
   - **Monotonic scaling check:** Aggregate throughput (`tok/s`) must not dip as batch size `B` increases (a `B = 8 -> B = 16` cliff usually signals an occupancy, Split-K, or `grid_y=2` weight-double-read bug).
   - **Flat-latency / eager Python-dispatch check:** If tiny prefill (`T=6`) takes nearly as long as `T=512`, or `>5×` a `B=8` graphed decode step, it is a P0 host Python-dispatch bottleneck. Run `cProfile` + `cuda.Event` and capture reusable fixed-length/bucketed prefill `CUDAGraph`s.
   - **Format-specific crossover checks:**
     - *BF16 `M = 8..128`:* Coarse `128×128` (`sm_12x`) or 2-CTA `256×256` (`sm_10x`) tiles under-saturate SMs; route low/medium-`M` BF16 linear through `sleek.splitk.splitk_bf16_gemm` (`tile_m in {16, 64}, BN=64, BK=64`).
     - *Fused multi-projection GEMV cap:* Cap multi-linear GEMV at `b_tile = 8` so `B = 16` never launches `grid_y = 2` and double-reads weights.
     - *NVFP4 vs MXFP8 at `M = 5..8`:* Always A/B per format in a 1-node `CUDAGraph`. NVFP4 SIMT `e2m1` decode hits an SM/occupancy cliff at `M = 5..8` where Split-K TC (`tile_m = 16`) wins `1.1×–2.1×`, whereas MXFP8's cheaper `e4m3` decode often stays faster on SMEM GEMV through `M = 8` (expose `split_k = 1` when 0-bit row-by-row identity is needed for speculative verification).
   - **Counter-signature triage (`ncu`):**
     - High `L1/TEX %` (`>70%`) + low `DRAM %` (`<35%`) → strided activation loads, missing bank-conflict-free SMEM staging, or serialized per-token branches.
     - Low `DRAM %` + low `Achieved Occupancy` (`<25%`) + small grid (`< num_sms`) → missing Split-K or oversized `BM/BN` tile on narrow `N`.
     - High `mio_throttle` / `long_scoreboard` / `barrier` stalls with full grid → single-buffered K-loop (`AB_STAGES=1`), scalar `ld.shared.b32` instead of `ldmatrix`, or scalar epilogue stores.
3. **Re-profile after every major fix (Amdahl shift):** Previously minor kernels (`5%–10%`) become `20%–35%` of the faster step and must be re-checked against their physical roofline.

---

## 3. High-GPU-Utilization Experiment Harness Hygiene

1. **Zero redundant kernel re-compilation:** Cache compiled `@kernel`, `CompiledAttention`, and `NativeKernel` handles at module/class scope rather than inside per-run closures, and precompile all targets/variants in parallel on CPU (`sleek.ptx.compile_ptx_batch`) before starting GPU benchmarks.
2. **Reuse `Trainer` & `CUDAGraph` across seeds/checkpoints:** Reset parameters and optimizer state in-place (`trainer.reset_weights(...)`) instead of tearing down and re-capturing graphs when model topology is identical.
3. **Overlap CPU data prep with GPU replay:** Prefetch batches on a 1-thread `queue.Queue` background producer while the GPU executes `CUDAGraph.replay()`.
4. **Separate exclusive latency runs from throughput sweeps:** Run all latency (`ms/step`, `µs`, `TB/s`), Pareto, and `nsys`/`ncu` benchmarks single-process on an idle GPU with L2 flushing (`flush_l2_mb=64..128`); use `sleek.bench` / `sleek bench MOD.py::FN` for interleaved A/B timings with 95% CIs, rooflines, and SVG charts, and `sleek forecast --to B200` for CPU-only remote projections.
5. **Cross-check `gpu_step_wall / total_run_wall`:** Log both pure GPU time and total wall time; if host setup/eval overhead exceeds `15%`, profile it with `cProfile` before scaling up.

---

## 4. Quiet GPU-Local NUMA Transfer-Station Discipline (Multi-NUMA Linux)

On multi-socket or multi-NUMA Linux hosts, keep the NUMA node physically closest to the GPU's PCIe root complex quiet as a dedicated scheduling and pinned-DMA transfer station (eliminates launch jitter and H2D/D2H memory-controller contention):

```bash
sleek numa show                                  # inspect PCIe-local vs remote NUMA domains
sleek numa probe                                 # verify active CPU/memory affinity
sleek numa init                                  # initialize default PCIe-local NUMA affinity
sleek numa exec --role gpu -- python bench.py    # pin GPU launch & DMA to PCIe-local node
sleek numa exec --role cpu -- pytest -n 16       # offload heavy CPU builds/tests to remote nodes
```

In Python, call `sleek.numa.apply()` at startup or pass `ag.Trainer(..., numa_bind=True)`.
