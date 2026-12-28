---
name: sleek-perf-profiling
description: >-
  Blackwell kernel, CUDA Graph, prefill/decode, and training performance &
  profiling playbook for Sleek: early `nsys`/`ncu` profiling before optimizing,
  multi-regime roofline & prefill host-tax audits, PDL (Programmatic Dependent
  Launch) safety laws, CUDA 13.5 Parameterized/Conditional Graphs, contiguous
  L2 persistence windows, Blackwell ISA checklist, and Linux PCIe NUMA locality.
---

# Blackwell Performance, Profiling (`nsys` / `ncu`) & CUDA 13.5 Checklist

Use this skill **before** writing a v2 kernel optimization, running a head-to-head benchmark, or launching a multi-run GPU experiment sweep on NVIDIA Blackwell (`sm_120a`, `sm_121a`, `sm_100a`/`sm_100f`, `sm_103a`/`sm_103f`).

## 1. Profile Early — Measure Before Guessing

Never spend an iteration guessing whether a kernel or training step is launch-bound, memory-bound, ALU-bound, or CPU-starved. Capture **timeline (`nsys`) + kernel counters (`ncu`)** on your v1 baseline immediately:

### A. System & `CUDAGraph` Node Timeline (`nsys`)
- Wrap logical phases in `with sleek.cuda.graph_region("stage_name"):` so both `CUDAGraph.explain()` and `nsys` show exact per-stage node ranges.
- Capture with `--cuda-graph-trace=node` (required to see individual kernels inside a captured `CUDAGraph` rather than one opaque `cuGraphLaunch` bar):
  ```bash
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --stats=true \
    -o /tmp/profile_v1 --force-overwrite=true <cmd>
  nsys stats --report cuda_gpu_kern_sum /tmp/profile_v1.nsys-rep
  ```
- Inspect first:
  1. **GPU idle gaps / CPU serialization** (host prep, Python syncs, re-tracing, non-batched HtoD copies between steps).
  2. **Launch count & per-kernel launch tax** (e.g., 64 single-tensor launches vs 1 descriptor-table multi-tensor launch).
  3. **Top-5 GPU time consumers** inside a training step (`GpuAutogradRunner.profile_regions()` gives zero-dependency per-region CUDA-event timings).
- **Cloud sandbox / Modal `nsys` caveat:** Use `nsys` locally or on bare-metal/VM hosts with CUPTI access. In sandboxed cloud containers (such as Modal) that drop CUPTI `.nsys-rep` traces, use hardware `cuEventRecord` hooks (`sleek.cuda.Event(enable_timing=True)`, see `sleek-modal-preflight`), and reserve `ncu 2025.2.1` strictly for focused single-kernel PMC passes.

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
- **Non-root `ERR_NVGPUCTRPERM` & `ncu` version note:** On hosts where non-root PMC counters are restricted, combine local `nsys` + `sleek.cuda.time_graph(..., flush_l2_mb=64)` + `sleek audit` SASS mix (or capture `ncu` in a privileged/cloud container; on B200 prefer `ncu 2025.2.1` and avoid `2026.2`, which can return NaN counters).
- Always measure **real wall timing without `ncu`** (under `ncu`, kernels serialize and replay 20–40×).

### C. Multi-Regime Roofline & Sanity-Check Gate (Never Profile Only `B = 1`!)
Never accept a multi-batch, multi-dtype, or multi-shape benchmark table on raw wall-time alone — a kernel that hits speed-of-light at `B = 1` can hide a 3–5× cliff at `B = 8`, `B = 16`, or `B = 64`:

1. **Profile every dispatch regime (`nsys` + `ncu`) — including prefill `T` lengths & CPU `cProfile`:** Whenever a model or kernel switches paths across regimes (`B = 1` GEMV, `B = 4/8` multi-tok GEMV, `B = 16` GEMV→GEMM crossover, `B = 64+` batched GEMM, and prefill `T = 6, 128, 512+`), profile **every** regime.
2. **Enforce physics, dtype-ratio, and host-dispatch sanity checks before trusting any table:**
   - *Dtype bandwidth-ratio check:* In memory-bound regimes (`AI < ridge`), if a 2×–4× smaller weight dtype (NVFP4 / MXFP8) fails to beat BF16 clearly — or loses to BF16 — **treat it immediately as a P0 kernel/dispatch bug** and run `ncu`. In compute-bound prefill (`T >= 256..512`), verify weight-only `W4A16` matches the BF16 TC roofline rather than regressing behind it.
   - *Monotonic scaling check:* Aggregate throughput (`tok/s`) must not dip as batch size `B` increases (a `B = 8 -> B = 16` cliff usually signals an occupancy, Split-K, or `grid_y=2` weight-double-read bug).
   - *Flat-latency / eager Python-dispatch check (especially prefill `T=6` vs `T=512`!):* If a tiny prefill (`T=6`) takes nearly as long as `T=512`, or `>5×` a `B=8` graphed decode step, **it is an automatic P0 host Python-dispatch bottleneck**. Run `cProfile` + `cuda.Event`, capture reusable fixed-length or bucketed prefill `CUDAGraph`s (verifying `0-bit` eager-vs-graph parity and omitting `upgrade_pdl_edges()` whenever TC GEMMs lack `entry_wait`), and eliminate per-launch Python overhead.
   - *Format-specific & tile-saturation crossover checks:*
     - **BF16 `M = 8..128`:** Coarse `128×128` (`sm_12x`) or 2-CTA `256×256` (`sm_10x`) tiles under-saturate SMs; route low/medium-`M` BF16 linear through `sleek.splitk.splitk_bf16_gemm` (`tile_m in {16, 64}, BN=64, BK=64`) and defer to large-tile 2-CTA `tcgen05` only in saturated large-`M`/wide-`N` prefill.
     - **Fused multi-projection GEMV cap:** Cap multi-linear GEMV at `b_tile = 8` so `B = 16` never launches `grid_y = 2` and double-reads weights.
     - **NVFP4 vs MXFP8 at `M = 5..8`:** Always A/B per format in a 1-node `CUDAGraph` (zero Python tax). NVFP4 SIMT `e2m1` decode hits an SM/occupancy cliff at `M = 5..8` where Split-K TC (`tile_m = 16`) wins `1.1×–2.1×`, whereas MXFP8's cheaper `e4m3` decode often stays faster on SMEM GEMV through `M = 8` (expose `split_k = 1` when 0-bit row-by-row identity is needed for speculative verification).
   - *Counter-signature triage (`ncu`):*
     - High `L1/TEX %` (`>70%`) + low `DRAM %` (`<35%`) → strided activation loads, missing bank-conflict-free SMEM staging, or serialized per-token branches.
     - Low `DRAM %` + low `Achieved Occupancy` (`<25%`) + small grid (`< num_sms`) → missing Split-K or oversized `BM/BN` tile on narrow `N`.
     - High `mio_throttle` / `long_scoreboard` / `barrier` stalls with full grid → single-buffered K-loop (`AB_STAGES=1`), scalar `ld.shared.b32` instead of `ldmatrix`, or scalar epilogue stores.
3. **Re-profile after every major fix (Amdahl shift):** After fixing the dominant bottleneck, re-run `nsys` + `ncu` across all regimes before moving to cloud GPUs — previously minor kernels (`5%–10%`) become `20%–35%` of the new step.

## 2. Blackwell & CUDA 13.5 Performance Checklist

Audit every kernel, optimizer, or training/prefill/decode loop against **every row** before declaring a performance result final:

| Area | Check / Lever | Sleek Surface |
|---|---|---|
| **Arch-Specific Target** | Target **`sm_100a`** on B200 (`sm_103a` on B300, `sm_120a` on GeForce Blackwell) via `SLEEK_TARGET=sm_100a` / `target="sm_100a"` when targeting a specific GPU — arch-specific targets unlock native `cvt.rs.bf16x2.f32`, full SM100a/SM103a `ptxas` scheduling, arch-specific `tcgen05`, and CLC. Use `sm_100f`/`sm_103f` when zero-recompile cross-SKU binary portability is the goal. | `SLEEK_TARGET=sm_100a`, `sleek.ptx.resolve_target(..., prefer_arch_specific=True)` |
| **Graph Compression & Launch Collapse** | After v1 `CUDAGraph` capture (`graph.to_dict()`), compute **`step_ms / total_nodes`**. When average `µs/node` sits near the hardware launch/wave-tail floor (`~1.4–2.0 µs` on 70-SM `sm_120a`, `~4.5–6.0 µs` on 148-SM B200), **graph compression** is your #1 lever: eliminate `memcpy` nodes (zero-copy views / in-place fused writes / `MEMCPY_BATCH`), collapse shared-input projections into **1** GPU-descriptor launch, fuse epilogues (`relu2`, `row_mul`, `res_add`), and fuse layer seams (`res_add + rmsnorm + adapter`). | `CUDAGraph.to_dict()`, static GPU descriptor + CTA-range table, fused epilogues/norms/seams |
| **Kernel Fusion & Grid-Barrier Discipline** | Investigate fusions from the top of the profile, verifying exact mathematical granularity and non-aliasing outputs. **Target-aware trade-off:** grid-barrier fusions often win strongly on 148-SM B200 while regressing slightly on 70-SM `sm_120a` — gate by `supports_clc(target)` and live-A/B both. **Monotonic ticket barrier laws (`CUDAGraph`-safe):** (1) cap `G <= min_resident_ctas` (and power-of-2 `G` for `uint32` tickets); (2) allocate a dedicated `bar_slot` per fixed call site, zeroed **once** at workspace init — never reset in `reset_state()` and never share across different `G` values; (3) emit `griddepcontrol.launch_dependents` only after the final phase. | Per-site `bar_slots`, `atom.acq_rel.gpu` + `ld.acquire.gpu` monotonic ticket barrier |
| **Optimal TMA Layouts (2D–5D) & Minimal Loop Instructions** | Make the streaming axis 100% contiguous and 128B/256B-aligned for both 2D–5D TMA tensor maps (`cp.async.bulk.tensor.{2d..5d}`) and SM10x `L2::256B` loads (e.g., head-major `[B, H_kv, max_seq, HD]` `bhsd` or 5D tiled/paged KV). Hoist all base pointers and byte strides out of inner loops so each iteration advances with a single `add.u64`, unroll small compile-time axes, and A/B TMA SMEM tile loads vs register-streaming `ld.global.nc.L2::256B.v4/v8.b32`. | `sleek.ptx.encode_tma_*`, `bhsd` / 5D tiled layouts, `sleek audit` |
| **PDL (Overlap)** | Emit `griddepcontrol.wait` / `griddepcontrol.launch_dependents`, pass `pdl=True` to `NativeKernel.launch`, and verify every PDL kernel with `sleek-ptx` `pdl_lint` (`entry_wait_ok=True`). **Safety law (B200 148-SM):** NEVER blindly call `CUDAGraph.upgrade_pdl_edges()` on mixed graphs containing kernels without `griddepcontrol.wait` (CuTe GEMMs, FA4, DSL elementwise) — this causes read-before-write races (`loss=nan`). Use `upgrade_pdl_edges()` only on homogeneous pure-PTX graphs where 100% of consumers pass `pdl_lint`; otherwise rely on per-kernel `NativeKernel.launch(..., pdl=True)`. | `NativeKernel.launch(..., pdl=True)`, `sleek-ptx` `ptx_pdl_lint`, `CUDAGraph.upgrade_pdl_edges()` |
| **CLC (Dynamic Work-Stealing)** | Use Blackwell hardware **Cluster Launch Control** (`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128` + `query_cancel.is_canceled` / `get_first_ctaid.x`) on large persistent or heterogeneous mixed-format grids to eliminate 148-SM tail-wave imbalance without atomic contention. | `supports_clc(target)`, pure-PTX / CuTe CLC loop |
| **Prefill `CUDAGraph` & Eager Host-Tax Audit** | **Never leave prefill 100% eager on deep/looped models:** eager Python launch overhead (`300–1,500+` calls) can add `90–250 ms` of flat host tax, masking `2–25 ms` of Blackwell GPU compute. Capture reusable fixed-length/bucketed prefill `CUDAGraph`s (verifying `0-bit` eager-vs-graph parity and omitting `upgrade_pdl_edges()` when TC GEMMs lack `entry_wait`), and benchmark both memory-bound (`T=6..128`) and compute-bound (`T=512..2048`) lengths. | Captured prefill `CUDAGraph`, `CUDAGraph.upload()`, `cProfile` |
| **CUDA 13.5 Graphs (`ParameterizedGraph`, `IF`, `WHILE`, `MEMCPY_BATCH`, `replay_n`)** | Use: (1) `ParameterizedGraph` (`SymInt`/`SymPtr`/`SymFloat`, `NativePatchExecutor`) to patch dynamic shapes/pointers without re-capture; (2) Conditional `WHILE` (`build_decode_while_graph`) for zero-host-sync GPU-driven decode; (3) Flat depth-1 `IF` / `IF+WHILE` (`max_conditional_depth <= 1`); (4) `sleek.cuda.memcpy_batch` for single-call multi-tensor async D2D copies; (5) `CUDAGraph.upload()` + `CUDAGraph.replay_n()`. | `sleek.graph.ParameterizedGraph`, `sleek.graph.conditional`, `sleek.cuda.memcpy_batch`, `CUDAGraph.replay_n()` |
| **CUDA 13.5 `locality_domain` & `GreenContext`** | Co-locate weight arenas, workspace slabs, and execution streams/graphs on matching `locality_domain` and `GreenContext` SM partitions for deterministic tail latency and dual-die/MIG isolation. | `locality_domain=...`, `sleek.cuda.GreenContext`, `green_ctx.stream()` |
| **Contiguous L2-Persist Slab & `l2_persist_window`** | Pack hot decode residuals, small activations (`M <= 8`), and recurrent/conv states into **one contiguous slab ordered by read priority**. **CUDA 13.5 Graph Law:** call `set_persisting_l2_cache_size(...)` **before capture** and enter `l2_persist_window(...)` **during capture** (`during_capture` binding; wrapping only `graph.replay()` is a no-op). Sweep window sizes matched to `persisting_l2_cache_max_size`, A/B `miss_prop="normal"` vs `"streaming"`, and pair with `ld.global.nc` streaming weight loads. | `sleek.cuda.l2_persist_window(..., auto_limit=True)`, `set_persisting_l2_cache_size`, `sleek.arena.Arena` |
| **Blackwell ISA, Wide Loads & Occupancy** | Emit `ld.global.nc.v4.b32`, native 256-bit `ld.global.L2::256B.v8.b32` when `supports_v8_256b(target)`, native `cvt.rs.bf16x2.f32`, `.f32x2` dual-issue FMA/ADD/MUL (`supports_f32x2`), `redux.sync`/`CREDUX`, `tcgen05` 2-CTA / TMA multicast, and O(1) division-free LUTs. Use cooperative multi-warp-per-row (`wpr in {2, 4}`) for narrow `N` on 148-SM B200 and small-`K` sub-warps (`8/16` lanes/row) to avoid idle lanes. | `sleek.ptx.{supports_v8_256b, supports_f32x2}`, `sleek.quant.supports_hw_bf16_sr`, `sleek inspect`, `sleek audit` |
| **Spills, Timing & NUMA** | Target `<= 64` regs/thread when memory- or latency-bound (`32–48r` unlocks full 64 warps/SM), enforce `STACK == 0 B`, `fence_lint=PASS`, cold-L2 timing (`flush_l2_mb=64..128`), and PCIe-local NUMA placement (`sleek.numa`). | `sleek-ptx check --max-stack 0 --strict`, `sleek.cuda.time_graph`, `sleek.numa` |

## 3. High-GPU-Utilization Experiment Harness Hygiene

Never let a Blackwell GPU sit idle on serial Python overhead:

1. **Zero redundant kernel re-compilation:** Cache compiled `@kernel`, `CompiledAttention`, and `NativeKernel` handles at module/class scope rather than inside per-run closures, and precompile all targets/variants in parallel on CPU (`sleek.ptx.compile_ptx_batch`) before starting GPU benchmarks.
2. **Reuse `Trainer` & `CUDAGraph` across seeds/checkpoints:** Reset parameters and optimizer state in-place (`trainer.reset_weights(...)`) instead of tearing down and re-capturing graphs when model topology is identical.
3. **Overlap CPU data prep with GPU replay:** Prefetch batches on a 1-thread `queue.Queue` background producer while the GPU executes `CUDAGraph.replay()`.
4. **Separate exclusive latency runs from throughput sweeps:** Run all latency (`ms/step`, `µs`, `TB/s`), Pareto, and `nsys`/`ncu` benchmarks single-process on an idle GPU with L2 flushing (`flush_l2_mb=64..128`).
5. **Cross-check `gpu_step_wall / total_run_wall`:** Log both pure GPU time and total wall time; if host setup/eval overhead exceeds `15%`, profile it with `cProfile` before scaling up.

## 4. Quiet GPU-Local NUMA Transfer-Station Discipline (Multi-NUMA Linux)

On multi-socket or multi-NUMA Linux workstations/servers, treat the NUMA node physically closest to the GPU's PCIe root complex as a **quiet scheduling and pinned-DMA transfer station**:

- **Why it matters:** Keeping the GPU-local NUMA node's cores, L3 cache, and DRAM channels free of background compilation and preprocessing eliminates launch jitter, graph-replay latency bubbles, and pinned H2D/D2H memory-controller contention.
- **Inspect and apply with `sleek.numa`:**
  ```bash
  sleek numa show                                  # inspect PCIe-local vs remote NUMA domains
  sleek numa probe                                 # verify active CPU/memory affinity
  sleek numa exec --role gpu -- python bench.py    # pin GPU launch & DMA to PCIe-local node
  sleek numa exec --role cpu -- pytest -n 16       # offload heavy CPU builds/tests to remote nodes
  ```
- **In Python:** Call `sleek.numa.apply()` at startup or pass `ag.Trainer(..., numa_bind=True)` to pin GPU host threads and pinned staging buffers automatically.
