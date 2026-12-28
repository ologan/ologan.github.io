---
name: sleek-adversarial-review
description: >-
  Iterative adversarial review playbook for Blackwell CuTe DSL / PTX kernels,
  CUDA Graph capture, stream/PyTorch interop, integer/NaN edge cases, and
  offline AOT caches (`SLEEK_AOT_OFFLINE=1`) using independent read-only
  review passes and a stdlib AST hygiene pre-scanner.
---

# Iterative Adversarial Review Playbook (Blackwell Kernels, Graphs & Runtime)

Use this skill whenever reviewing a complex GPU kernel design plan before writing code, or auditing implemented CuTe DSL / PTX kernels, CUDA Graph capture paths, and PyTorch stream interop before shipping or running paid cloud GPUs. Hand this playbook directly to independent read-only reviewer agents.

---

## 1. The Iterative Adversarial Review Protocol

1. **Strict Role Separation (Fresh Eyes Every Pass):**
   - **Reviewers:** Use a fresh, read-only review pass (`v1`, `v2`, `v3`, ...) that inspects code and artifacts without mutating files or running GPU jobs. Never reuse the author context to review its own edits.
   - **Mandatory Sibling-Pattern Sweep (Zero Whack-a-Mole):** Whenever fixing any finding (e.g., unwrapped `.copy_()`/`.contiguous()`, missing capture retention, `stream=0` collapse), grep **all owned files** for every sibling occurrence of that same pattern and fix all of them in **one pass**. Verify the fix itself did not introduce a stream/sync/lifetime regression.
2. **Scope Discipline (Core Libraries vs. Experiments):**
   - **Core libraries & architecture plans:** Full-module, invariant-complete audit across all 7 failure classes below.
   - **Experiment scripts & one-off runners:** **Diff-scoped audit only.** Inspect the lines added or modified in the current task (`git diff`) plus their direct callers/callees.
3. **Convergence Rule (Block on `CRITICAL` / `HIGH` Only):**
   - Iterate **`Review -> Fix (with sibling sweep) -> Fresh Review`** until a fresh pass returns **`0 CRITICAL` and `0 HIGH`** (`CLEAN (ZERO SHOW-STOPPERS)` / `GO (ZERO BLOCKERS)`).
   - **Do NOT trigger extra rounds for `MEDIUM`-only or `MINOR`-only reports.** Only proven `CRITICAL` / `HIGH` show-stoppers (real correctness bug, GPU deadlock, cross-stream data race, dangling tensor/kernel lifetime, out-of-bounds GPU access, silent wrong-format/wrong-kernel codegen, or offline AOT breakage) block convergence.
4. **Automated AST Pre-Scan First (`< 1 s`, Zero Wasted Review Cycles):**
   - Run the bundled stdlib AST linter [scripts/lint_gpu_hygiene.py](https://ologan.com/skills/sleek-adversarial-review/scripts/lint_gpu_hygiene.py) **before** launching a reviewer and **after** every fix pass:
     ```bash
     python3 scripts/lint_gpu_hygiene.py path/to/file.py path/to/dir/
     # Or diff-scoped in a git repo (add --experiments to forbid private sleek.*._* imports):
     python3 scripts/lint_gpu_hygiene.py --repo . --diff HEAD --experiments
     ```
   - Let deterministic tooling catch mechanical bugs (`from __future__ import annotations` in CuTe modules, stateful `inline_ptx(..., has_side_effects=False)`, unwrapped `.copy_()`/`.zero_()`/`.contiguous()` in `stream=` functions, `stream=0` collapse, `.dtype.name` on foreign `torch.Tensor`, and dynamic shifts inside `@cute.jit`/`@cute.kernel`) so review effort focuses on deep semantic & concurrency bugs.
5. **Evidence-First Verification (Zero Hand-Waving):**
   - Inspect actual files on disk (grep callers, inspect generated `.ptx`, run tiny read-only CPU/mock checks).
   - Every reported **Critical / High show-stopper** must include: (1) exact `file:line`, (2) concrete reproducible failure trace, and (3) minimal surgical fix listing sibling sites.
6. **Blackwell+ Target Scope Only:**
   - Sleek targets **NVIDIA Blackwell+** (`sm_100a/f`, `sm_103a/f`, `sm_107a/f`, `sm_120a/f`, `sm_121a/f`, and future `sm_1xx`). Pre-Blackwell GPUs (`sm_80`, `sm_86`, `sm_89`, `sm_90`) are intentionally rejected loudly at target validation — do not file blockers requesting pre-Blackwell fallbacks.
7. **Standard Report Format:**
   - `1. CRITICAL / HIGH SHOW-STOPPERS` (write `None.` if truly zero)
   - `2. MEDIUM / MINOR NOTES` (non-blocking; tagged `[MEDIUM]` / `[MINOR]`, exact `file:line`)
   - `3. FINAL VERDICT:` `CLEAN (ZERO SHOW-STOPPERS)` when `CRITICAL == 0 and HIGH == 0`, else `BLOCKED (<C> critical, <H> high, <M> medium, <m> minor)`.

---

## 2. Show-Stopper Taxonomy (7 High-Yield Blackwell Failure Classes)

### Class A — Blackwell PTX, CuTe DSL & Hardware Concurrency / Deadlocks
1. **`tcgen05` / `mbarrier` arrival-count & phase mismatches:**
   - Verify every `mbarrier.init` arrival count in generated PTX matches the exact arriving thread/commit count (e.g., `consumer_group=2` vs single-commit `tcgen05.commit...arrive::one` causes a 100% B200/B300 deadlock, catchable on CPU PTX audit before spending `$0.01`).
   - Verify `mbarrier.try_wait.parity` phase toggling and `fence.proxy.async.shared::cta` around TMA / CLC loads (also run `sleek-ptx check --max-stack 0 --strict`).
2. **Divergent warp collectives (`shfl.sync` / `redux.sync` / `bar.sync`):**
   - Never wrap `shfl.sync.*(..., membermask=0xFFFFFFFF)` or `sync_threads()` inside an **intra-warp divergent** predicate (e.g., sub-warp `n` crossing tail `N`). Inspect generated `.ptx` for `@%p bra` jumping around `shfl.sync` or `bar.sync`; keep collectives warp-/CTA-uniform and guard only memory writes.
3. **Cross-CTA monotonic ticket barriers (`atom.acq_rel.gpu` + `ld.acquire.gpu`):**
   - **Co-residency cap:** `G <= min_resident_ctas` accounting for `GreenContext` `stream.sm_count`, registers, and SMEM. Never query device attributes during `CUDAGraph` capture.
   - **Power-of-2 wraparound:** For `uint32` tickets (`((old // G) + 1) * G`), require power-of-2 `G` (or `uint64` tickets) so wraparound never splits a wave and deadlocks.
   - **Ambient stream leak & slot isolation:** Never fall back to current stream `sm_count` when given an explicit primary-context `stream`, zero-init each call site's `bar_slot` once at workspace init, never reset `bar_slot` in `reset_state()`, and never share a `bar_slot` across different `G` values.
4. **PDL (`griddepcontrol`) & CLC (`clusterlaunchcontrol`) hazards:**
   - Gate `pdl` with `supports_pdl(target)` in **both** runtime launchers and AOT precompile builders (respecting explicit `enable_pdl=False`), and emit `griddepcontrol.launch_dependents` only after the final phase of a multi-phase kernel.
   - Gate `use_clc` by `supports_clc(target)` and verify `0 B` spills plus offline AOT coverage for every runtime `(use_clc, v8_256b)` combination.
5. **Inline PTX / NVVM compiler traps:**
   - Set `has_side_effects=False` **only** on pure ALU/conversion/dequant instructions — never on loads, stores, barriers, shuffles, atomics, `mbarrier`, or CLC.
   - Prevent NVVM dead-argument elimination on conditionally unused `.entry` parameters so the launch ABI never shifts.
   - Guard early-clobber outputs (`=f` vs `=&f`) inside multi-instruction inline PTX blocks.
   - Enforce fail-closed spills (`stack_bytes is not None and not isinstance(stack_bytes, bool) and stack_bytes == 0`) across all targets (`sm_120a`, `sm_100a`, `sm_100f`, `sm_103a`, `sm_103f`, `sm_107f`).

### Class B — CUDA Graph Capture Safety (Lifetimes & `CaptureError`)
1. **Dangling tensor / kernel handle lifetime:** Every custom launcher `.launch()` / `.call()` must retain its kernel object AND **100% of live CUDA tensors** (inputs, outputs, scales, bias, descriptors, Split-K partials, workspaces, barrier slots) for the lifetime of the captured graph.
2. **Cold-miss & auto-allocation `CaptureError`:** Resolve **all** stages (primary, Stage-2 reduction, fallback kernels) before launching Stage 1, forbid implicit output/workspace allocations and host/driver queries during capture, and raise `CaptureError` loudly.

### Class C — Stream Semantics & Foreign PyTorch (`torch.Tensor`) Interop
Audit every launcher and helper across all **6 stream scenarios**:

| Scenario | State (`sleek_cur`, `torch_cur`, `capturing`) | Passed `stream=` | Required Execution & Alloc Stream |
|---|---|---|---|
| **S1a** | `sleek=0`, `torch=ts`, `cap=0` | `0` or `default_stream()` | **`0`** (explicit default) |
| **S1b/c** | `sleek=s`, `torch=0` or `ts`, `cap=0` | `0` or `default_stream()` | **`0`** (NOT `s`) |
| **S2a** | `sleek=s`, `torch=0`, `cap=0` | `None` | **`s`** (Sleek side stream) |
| **S2b** | `sleek=s`, `torch=ts`, `cap=0` | `None` | **`s`** (Sleek wins over torch) |
| **S3** | `sleek=s`, `torch=0` or `ts`, `cap=1` | `None` | **`s`** (capture stream) |
| **S4** | any | `s2` (explicit) | **`s2`** |
| **S5** | `sleek=0`, `torch=ts`, `cap=0` | `None` | **`ts`** for `torch.Tensor`, **`0`** for Sleek/CuPy |

Recurring stream bugs to hunt:
1. **Explicit `stream=0` collapse:** Never collapse `stream=0` / `torch.cuda.default_stream()` into `None` (`stream or 0` / `0 if stream is None`).
2. **Double stream resolution:** Never resolve `eff_stream` once and then pass `stream=None` into a nested helper or Stage-2 kernel.
3. **Foreign host tensor ops & stream recording:** Wrap `.zero_()`, `.fill_()`, `.copy_()`, `.contiguous()`, and `alloc_like()` inside the resolved stream context and record the active foreign stream on **all** live foreign inputs and outputs.
4. **Non-torch foreign CUDA arrays (CuPy) & `.dtype.name`:** Gate `torch.cuda.*` calls on actual PyTorch CUDA tensors; use `sleek.ptx.dtype_name(t)` instead of `t.dtype.name` (which fails on `torch.Tensor`).
5. **Thread safety:** Cached launcher objects shared across threads must keep mutable call/arg buffers in `threading.local()`.

### Class D — Integer Overflow, Shift UB, NaN/Inf & Memory Safety
1. **Signed `Int32` & grid-dimension overflow:** Audit loop counters, stride multiplies, tail indices (`t <= act - 8` instead of `t + 8 <= act`), and host launch limits (`grid_x <= 0x7FFFFFFF`, `grid_y <= 65535`, `grid_z <= 65535`). Verify host ctypes signatures match `@cute.jit` parameter widths 1:1.
2. **MLIR / PTX shift-by-bitwidth UB:** Guard dynamic shifts (`sh < 32` with `sh & 31`).
3. **NaN, `±inf`, subnormal & degenerate shapes:** Remember PTX `min.f32`/`max.f32` swallow `NaN`; guard `SiLU(-inf) -> 0.0`, `inv_temp` underflow on extreme temperatures, subnormal quantization scale underflow (`0/0`), and zero-extent inputs (`M == 0` / `B == 0` / `T == 0` must never launch `grid=(0, 1, 1)`).
4. **Vector alignment, aliasing & validation:** Match host pointer alignment checks to vector width (`v8` 32B with `v4` 16B fallback; `v4`/TMA 16B; `v2` 8B), check aliasing between all outputs and inputs **and pairwise among multiple outputs**, and validate device, writability, and exact dtypes.

### Class E — AOT Caching & Air-Gapped Offline Execution (`SLEEK_AOT_OFFLINE=1`)
1. **Precompile vs. runtime key parity:** Confirm precompile builders and runtime launchers resolve the exact same target (`sm_100a` vs `sm_100f`), `pdl` flag, and `(use_clc, v8_256b)` configuration.
2. **Cache resilience:** Guard metadata reads against corrupt sibling entries, avoid coarse `(mtime, size)` hot-reload keys, and verify fallback paths when `cuobjdump`/`nvdisasm` are absent on target hosts.

### Class F — Package Hygiene & Torch-Free Invariants
- Keep core kernel modules `SLEEK_DSL_BLOCK=torch` clean with zero top-level `torch` or `cutlass` imports (preserving fast `<50 ms` `import sleek`).
- Never place `from __future__ import annotations` in modules defining `@cute.jit` / `@cute.kernel` functions (breaks CuTe AST/type inspection).
- Keep experiment/application code strictly on Sleek's public API (zero private `sleek.*._*` imports).

### Class G — Pre-Code Plan & Architecture Review
Before writing code for a large refactor or new kernel family:
1. Verify every claimed file path, symbol, and caller on disk.
2. Trace cache/hash blast radius to prevent unintended invalidations.
3. Confirm non-overlapping API signatures and file ownership across parallel tracks.
4. Check alignment with upstream CuTe DSL idioms and Sleek's minimal, explicit design.

---

## 3. Fast Read-Only Audit Commands (Zero GPU Required)

```bash
# 1. Automated AST hygiene pre-scan (< 1 s)
python3 scripts/lint_gpu_hygiene.py path/to/kernels/
python3 scripts/lint_gpu_hygiene.py --repo . --diff HEAD --experiments

# 2. Static Blackwell PTX & spill gate
sleek-ptx check path/to/kernel.ptx --max-stack 0 --strict

# 3. Verify lazy/torch-free import hygiene
SLEEK_DSL_BLOCK=torch CUDA_VISIBLE_DEVICES="" python3 -c \
  "import sleek, sys; assert 'torch' not in sys.modules and 'cutlass' not in sys.modules"
```
