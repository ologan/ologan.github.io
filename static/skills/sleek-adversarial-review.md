---
name: sleek-adversarial-review
description: >-
  Iterative adversarial review playbook for Blackwell CuTe DSL / PTX kernels,
  CUDA Graph capture, stream/PyTorch interop, integer/NaN edge cases, and
  offline AOT caches (`SLEEK_AOT_OFFLINE=1`) using independent read-only
  review passes, work-type bug catalogs, and a stdlib AST hygiene pre-scanner.
---

# Iterative Adversarial Review Playbook (Blackwell Kernels, Graphs & Runtime)

Use this skill when reviewing a complex GPU kernel design plan before writing code, or auditing implemented CuTe DSL / PTX kernels, CUDA Graph capture paths, PyTorch stream interop, and offline AOT bundles before shipping or running paid cloud GPUs. Hand this playbook and the matching work-type catalog(s) directly to independent read-only reviewer agents.

---

## 1. The Iterative Adversarial Review Protocol

1. **Strict Role Separation (Fresh Eyes Every Pass):**
   - Use a fresh, read-only review pass (`v1`, `v2`, `v3`, ...) that inspects code and artifacts without mutating files or running GPU jobs. Never reuse the author context to review its own edits.
   - **Mandatory Sibling-Pattern Sweep (Zero Whack-a-Mole):** Whenever fixing any finding (e.g., unwrapped `.copy_()`/`.contiguous()`, missing capture retention, `stream=0` collapse), grep **all owned files** for every sibling occurrence of that same pattern and fix all of them in **one pass**. Verify the fix itself did not introduce a stream, sync, or lifetime regression.
2. **Scope Discipline (Core Libraries vs. Experiments):**
   - **Core libraries & architecture plans:** Full-module, invariant-complete audit against the applicable catalogs below.
   - **Experiment scripts & one-off runners:** **Diff-scoped audit only.** Inspect the lines added or modified in the current task (`git diff`) plus their direct callers/callees.
3. **Convergence Rule (Block on `CRITICAL` / `HIGH` Only):**
   - Iterate **`Review -> Fix (with sibling sweep) -> Fresh Review`** until a fresh pass returns **`0 CRITICAL` and `0 HIGH`** (`CLEAN (ZERO SHOW-STOPPERS)` / `GO (ZERO BLOCKERS)`).
   - **Do NOT trigger extra rounds for `MEDIUM`-only or `MINOR`-only reports.** Only proven `CRITICAL` / `HIGH` show-stoppers (real correctness bug, GPU deadlock, cross-stream data race, dangling tensor/kernel lifetime, out-of-bounds GPU access, silent wrong-format/wrong-kernel codegen, or offline AOT breakage) block convergence.
4. **Automated Static Lint Pre-Scan First (`< 1 s`, Zero Wasted Review Cycles):**
   - Run `sleek lint` (71 rules uniting `sleek-ptx`, Python/DSL, and AOT checks with `--diff HEAD`, `--fix`, and SARIF) — or the bundled stdlib compatibility shim [scripts/lint_gpu_hygiene.py](https://ologan.com/skills/sleek-adversarial-review/scripts/lint_gpu_hygiene.py) — **before** launching a reviewer and **after** every fix pass:
     ```bash
     sleek lint path/to/file.py path/to/dir/
     # Or diff-scoped in a git repo (standalone shim works without sleek installed):
     python3 scripts/lint_gpu_hygiene.py --repo . --diff HEAD --experiments
     ```
   - Let deterministic tooling catch mechanical bugs (`from __future__ import annotations` in CuTe modules, stateful `inline_ptx(..., has_side_effects=False)`, top-level `torch`/`cutlass` imports, unwrapped `.copy_()`/`.zero_()`/`.contiguous()` in `stream=` functions, `stream=0` collapse, `.dtype.name` on foreign `torch.Tensor`, and dynamic shifts inside `@cute.jit`/`@cute.kernel`) so review effort focuses on deep semantic and concurrency bugs.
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

## 2. Work-Type Bug Catalogs (Load Only What Matches)

Instead of auditing against unrelated checklists, load the companion catalog(s) matching the work under review:

| Work Type Being Audited | Catalog Reference | Key Failure Classes Covered |
|---|---|---|
| **Blackwell PTX, CuTe DSL & Kernels** | [references/catalog-kernels-ptx.md](https://ologan.com/skills/sleek-adversarial-review/references/catalog-kernels-ptx.md) | `tcgen05`/`mbarrier` deadlocks, divergent `shfl.sync`/`bar.sync`, ticket barriers, PDL/CLC, inline PTX traps, `0 B` spills, `Int32`/shift/NaN UB, alignment & aliasing |
| **CUDA Graphs, Streams, PyTorch & Autograd** | [references/catalog-graphs-streams.md](https://ologan.com/skills/sleek-adversarial-review/references/catalog-graphs-streams.md) | Capture tensor/kernel retention, cold-miss/alloc `CaptureError`, 6-scenario stream matrix, `stream=0` collapse, foreign `.zero_()`/`.copy_()`, `l2_persist_window`, `AdamW` `"master"` FP32 trap |
| **Offline AOT, Packaging & Harnesses** | [references/catalog-aot-packaging.md](https://ologan.com/skills/sleek-adversarial-review/references/catalog-aot-packaging.md) | `SLEEK_AOT_OFFLINE=1` ABI & key parity, corrupt `aot_meta.json`, `SLEEK_DSL_BLOCK=torch`, `from __future__ import annotations`, OOM subprocess probes, sweep checkpointing |

### Pre-Code Design Plan Review Checklist

When reviewing a design or refactor plan **before** writing code (in addition to the matching domain catalog above):
1. Verify every claimed file path, symbol, line number, and caller directly on disk before retiring or changing any export.
2. Trace transitive AST and AOT cache/hash blast radius to prevent unintended invalidations.
3. Confirm non-overlapping API signatures, cache hooks, error regexes, and file ownership across parallel tracks.
4. Verify alignment with upstream CuTe DSL idioms and Sleek's minimal, explicit design.

---

## 3. Fast Read-Only Audit Commands (Zero GPU Required)

```bash
# 1. Automated static lint pre-scan (< 1 s)
sleek lint path/to/kernels/
python3 scripts/lint_gpu_hygiene.py --repo . --diff HEAD --experiments

# 2. Static Blackwell PTX & spill gate
sleek-ptx check path/to/kernel.ptx --max-stack 0 --strict

# 3. Verify lazy / torch-free import hygiene
SLEEK_DSL_BLOCK=torch CUDA_VISIBLE_DEVICES="" python3 -c \
  "import sleek, sys; assert 'torch' not in sys.modules and 'cutlass' not in sys.modules"
```
