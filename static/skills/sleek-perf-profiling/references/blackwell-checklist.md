# Blackwell & CUDA 13.5 Performance Optimization Checklist

Deep reference for `sleek-perf-profiling/SKILL.md`. Audit every applicable row before declaring a kernel, optimizer, or training/prefill/decode loop final on NVIDIA Blackwell (`sm_120a`, `sm_121a`, `sm_100a`/`sm_100f`, `sm_103a`/`sm_103f`).

---

## 1. Arch-Specific vs. Portable Targets

- Target **`sm_100a`** on B200 (`sm_103a` on B300, `sm_120a` on GeForce Blackwell) via `SLEEK_TARGET=sm_100a` or `sleek.target.resolve_target(..., prefer_arch_specific=True)` when optimizing for a specific GPU.
- Arch-specific targets unlock native `cvt.rs.bf16x2.f32`, full SM100a/SM103a `ptxas` scheduling, arch-specific `tcgen05`, and Cluster Launch Control (CLC).
- Use portable `sm_100f` / `sm_103f` when zero-recompile cross-SKU binary portability is the goal.

## 2. Graph Compression & Launch Collapse

- Immediately after v1 `CUDAGraph` capture (`graph.to_dict()`), compute **`step_ms / total_nodes`**.
- When average `µs/node` sits near the hardware launch / wave-tail floor (`~1.4–2.0 µs` on 70-SM `sm_120a`, `~4.5–6.0 µs` on 148-SM B200), **graph compression** is the #1 lever:
  - Eliminate `memcpy` nodes (zero-copy views, in-place fused writes, `sleek.cuda.memcpy_batch`).
  - Collapse shared-input projections (even across mixed `BF16`/`MXFP8`/`NVFP4` formats) into **1** static GPU-descriptor + CTA-range launch.
  - Fuse epilogues (`relu2`, `row_mul`, `res_add`) and layer seams (`res_add + (adaln_)rmsnorm + low-rank adapter`).

## 3. Kernel Fusion & Monotonic Ticket Grid-Barriers

- Investigate fusions top-down from `nsys` / `cuEventRecord` profiles, verifying exact mathematical granularity and non-aliasing outputs.
- **Target-aware trade-off:** Grid-barrier fusions often win strongly on 148-SM B200 (`~5.5 µs` launch floor) while regressing slightly on 70-SM `sm_120a` (`~1.4 µs` PDL floor) — gate by `supports_clc(target)` and live-A/B both targets.
- **Monotonic ticket barrier safety laws (`CUDAGraph`-safe, zero deadlock):**
  1. Cap `G <= min_resident_ctas` (and power-of-2 `G` for `uint32` tickets so 32-bit wraparound never splits a wave).
  2. Allocate a dedicated `bar_slot` per fixed call site, zeroed **once** at workspace init — never reset in `reset_state()` and never share across different grid sizes `G`.
  3. Emit `griddepcontrol.launch_dependents` only after the final phase.

## 4. Optimal TMA Layouts (2D–5D) & Minimal Loop Instructions

- Design tensor layouts before writing decode/attention/GEMM loops so the streaming axis is **100% contiguous and 128B/256B-aligned** for both 2D–5D TMA tensor maps (`cp.async.bulk.tensor.{2d..5d}`, `sleek.ptx.encode_tma_*`) and SM10x `L2::256B` loads (e.g., head-major `[B, H_kv, max_seq, HD]` `bhsd` or 5D tiled/paged KV).
- Hoist all base pointers and byte strides out of inner loops so each iteration advances with a single `add.u64` (zero `mul.wide`/`mad.lo`/`shl` per iteration), unroll small compile-time axes, and A/B TMA SMEM tile loads vs register-streaming `ld.global.nc.L2::256B.v4/v8.b32` (`sleek inspect`).

## 5. PDL (Programmatic Dependent Launch) Safety Law

- Emit `griddepcontrol.wait` / `griddepcontrol.launch_dependents`, pass `pdl=True` to `NativeKernel.launch`, and verify every PDL kernel with `sleek-ptx` `ptx_pdl_lint` (`entry_wait_ok=True`).
- **Safety law (B200 148-SM):** NEVER blindly call `CUDAGraph.upgrade_pdl_edges()` on mixed graphs containing kernels without `griddepcontrol.wait` (CuTe GEMMs, FA4, DSL elementwise) — this causes read-before-write races (`loss=nan`).
- Use `upgrade_pdl_edges()` **only** on homogeneous pure-PTX graphs where 100% of consumers pass `pdl_lint`; otherwise rely on per-kernel `NativeKernel.launch(..., pdl=True)`.

## 6. CLC (Dynamic Work-Stealing)

- Use Blackwell hardware **Cluster Launch Control** (`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128` + `query_cancel.is_canceled` / `get_first_ctaid.x`, gated on `supports_clc(target)`) on large persistent or heterogeneous mixed-format grids to eliminate 148-SM tail-wave imbalance without atomic contention.

## 7. Prefill `CUDAGraph` & Eager Host-Tax Audit

- Never leave prefill 100% eager on deep or looped models (`52–124+` layers): eager Python launch overhead (`300–1,500+` calls) can add `90–250 ms` of flat host tax, masking `2–25 ms` of Blackwell GPU compute.
- Capture reusable fixed-length or bucketed prefill `CUDAGraph`s (`CUDAGraph.upload()`), verifying `0-bit` eager-vs-graph parity and omitting `upgrade_pdl_edges()` when TC GEMMs lack `entry_wait`.
- Benchmark both memory-bound (`T=6..128`) and compute-bound (`T=512..2048`) lengths; run `cProfile` whenever small-`T` latency is flat vs large-`T`.

## 8. CUDA 13.5 Graph Primitives, `locality_domain` & `GreenContext`

- Audit all 5 CUDA 13.5 graph primitives:
  1. `sleek.graph.ParameterizedGraph` (`SymInt`/`SymPtr`/`SymFloat`, `NativePatchExecutor`) to patch dynamic shapes/pointers without re-capture.
  2. Conditional `WHILE` (`build_decode_while_graph`) for zero-host-sync GPU-driven decode.
  3. Flat depth-1 `IF` / `IF+WHILE` (`max_conditional_depth <= 1`, `sleek.graph.conditional`).
  4. `sleek.cuda.memcpy_batch` for single-call multi-tensor async D2D state copies.
  5. `CUDAGraph.upload()` + native Rust `CUDAGraph.replay_n()`.
- Co-locate weight arenas, workspace slabs, and execution streams/graphs on matching `locality_domain` and `sleek.cuda.GreenContext` SM partitions for deterministic tail latency and dual-die/MIG isolation.

## 9. Contiguous L2-Persist Slab & `l2_persist_window`

- Pack hot decode residuals, small activations (`M <= 8`), and recurrent/conv states into **one contiguous slab ordered by read priority** (`sleek.arena.Arena`).
- **CUDA 13.5 Graph Law:** Call `sleek.cuda.set_persisting_l2_cache_size(...)` **before capture** and enter `sleek.cuda.l2_persist_window(..., auto_limit=True)` **during capture** (`during_capture` binding; wrapping only `graph.replay()` is a proven no-op).
- Sweep window sizes matched to `persisting_l2_cache_max_size`, A/B `miss_prop="normal"` vs `"streaming"` (`"streaming"` can regress hybrid models whose non-pinned stages reuse L2), and pair with `ld.global.nc` streaming weight loads.

## 10. Blackwell ISA, Wide Loads, Occupancy & Timing

- Emit `ld.global.nc.v4.b32`, native 256-bit `ld.global.L2::256B.v8.b32` when `sleek.target.supports_v8_256b(target)`, native `cvt.rs.bf16x2.f32` (`sleek.quant.supports_hw_bf16_sr`), `.f32x2` dual-issue FMA/ADD/MUL (`sleek.target.supports_f32x2`), `redux.sync`/`CREDUX`, `tcgen05` 2-CTA / TMA multicast, and O(1) division-free LUTs.
- Use cooperative multi-warp-per-row (`wpr in {2, 4}`) for narrow `N` on 148-SM B200 and small-`K` sub-warps (`8/16` lanes/row) to avoid idle lanes.
- Target `<= 64` regs/thread when memory- or latency-bound (`32–48r` unlocks full 64 warps/SM), enforce `STACK == 0 B` (`sleek-ptx check --max-stack 0 --strict`), cold-L2 timing (`sleek.cuda.time_graph(..., flush_l2_mb=64..128)`), and PCIe-local NUMA placement (`sleek.numa`).
