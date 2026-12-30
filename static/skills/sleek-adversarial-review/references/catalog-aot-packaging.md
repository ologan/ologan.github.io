# External Bug Catalog: Offline AOT Caches, Packaging & User Harness Hygiene

Load this catalog alongside `sleek-adversarial-review/SKILL.md` when auditing `SLEEK_AOT_OFFLINE=1` / `SLEEK_PTX_OFFLINE=1` bundles, AOT cache loaders, user experiment harnesses, or package/import hygiene.

---

## 1. Offline AOT Caches & ABI Collisions (`SLEEK_AOT_OFFLINE=1`)

1. **Silent ABI-incompatible relocatable cache hit (`export_name` + `factory_kwargs` drift):**
   - Changing a CuTe factory's kernel ABI, output shape, or launch semantics while reusing the same `export_name` and omitting a distinguishing flag in `factory_kwargs` lets relocatable offline lookup match an older `.so` on persistent Volumes or warm caches and silently corrupt outputs.
   - **Check:** Keep raw factory defaults backwards-compatible, pass opt-in ABI flags explicitly in `factory_kwargs`, bump `export_name` whenever output/launch ABI changes, and add a CPU `SLEEK_AOT_OFFLINE=1` test proving old-shaped `aot_meta.json` entries are rejected.
2. **Precompile vs. runtime key/target parity:**
   - Verify precompile builders and runtime launch paths resolve the **exact same target** (`sm_100a` vs `sm_100f`, `sm_103a` vs `sm_103f`), **exact same `pdl` flag** (including `enable_pdl=False`), and **exact same `(use_clc, v8_256b)` grid**.
   - Avoid duplicating hardcoded factory specs in downstream bundle scripts when a canonical `*_spec()` / `list_*_aot_specs()` helper exists.
3. **Name-prefix capability heuristics:**
   - Detecting kernel capabilities via loose string prefixes (`nk.name.startswith(...)`) risks false positives/negatives across old and new kernel versions (causing misaligned vector stores or double-scaling). Tie capability dispatch strictly to versioned export prefixes paired with explicit `factory_kwargs`.
4. **Cache resilience & tool-free fallbacks:**
   - Filter relocatable cache candidates by `module_cache_key` (newest-first) to prevent stale shadowing.
   - Wrap sibling `aot_meta.json` reads in `try ... except (OSError, ValueError, TypeError): continue` + `isinstance(meta, dict)` so one corrupt cache file never aborts offline lookup.
   - Key worker hot-reload checks on `(realpath, sha256_bytes)` rather than coarse `(mtime, size)` (which misses same-length edits within 1–4 ms).
   - Verify fallback code paths on target hosts lacking `cuobjdump`/`nvdisasm` (no stale kwargs passed to `compile_ptx_to_cubin`).
5. **Cross-Python-version (`3.12–3.15`) and `-OO` offline cache drift from `ast.dump()` & `co_consts`/`co_names`:**
   - **Failure signature:** Hashing `ast.dump()` or bytecode `co_consts`/`co_names` makes cache keys drift across Python `3.12–3.15` and `-OO` docstring stripping, causing spurious offline AOT cache misses; CPython's col-0 `RESUME` opcode breaks naive lambda span matching, and `inspect.getsource()` raises `tokenize.TokenError` on multiline-string lambdas.
   - **Fix:** Normalize file-backed ASTs via `ast.unparse()` (bit-identical across Python `3.11–3.15`), omit bytecode/const hashes on normal file-backed `def`s, match lambdas by non-empty 2D `lam.body` spans (dropping CPython's col-0 `RESUME`), and handle `tokenize.TokenError` from `inspect.getsource()` on multiline-string lambdas.
   - **Verification check:** Compute cache keys for file-backed `def`s and lambdas (including multiline-string lambdas) across Python `3.12–3.15` and under `python -OO`, asserting identical offline cache keys and zero unhandled `TokenError`.

---

## 2. Package Hygiene, Imports & CuTe AST Rules

1. **Torch-free & lazy import invariants:**
   - Keep core Sleek kernel modules `SLEEK_DSL_BLOCK=torch` clean with zero top-level `torch`, `cutlass`, or `cuda` imports (preserving fast `<50 ms` `import sleek`).
2. **No `from __future__ import annotations` in CuTe factory modules:**
   - Postponed string annotations break CuTe DSL AST/type inspection inside modules defining `@cute.jit` / `@cute.kernel` functions (caught automatically by `scripts/lint_gpu_hygiene.py` rule `E001`).
3. **Public-API-only boundary in applications & experiments:**
   - Keep application and experiment scripts strictly on public `sleek.*` / `sleek_ptx.*` APIs (zero `sleek.*._*` private imports; checked by `lint_gpu_hygiene.py --experiments` rule `E004`).

---

## 3. Experiment Runner, OOM Probe & Cloud Sweep Safety

1. **Isolated CUDA OOM subprocess probes:**
   - Never initialize a parent CUDA context (not even `empty_cache()` or `release_gpu_memory()`) before spawning a subprocess intended to probe clean-VRAM OOM behavior.
   - Match structured OOM error types/codes rather than bare `'oom'` / `'alloc'` substrings (which can false-match names or log paths).
2. **Monotonic sweep OOM handling & graceful timeout flushing:**
   - Always `break` on `OutOfMemoryError` in monotonically increasing batch/sequence sweeps, clear all graph caches in `finally:`, and check a graceful `stop_at_gpu_s` wall deadline between arms with atomic checkpoint/JSON flushes (`tmp` + `fsync` + `os.replace`) so cloud timeouts never lose completed results.
3. **Receipt path hygiene:**
   - Before publishing JSON receipts or benchmarks, sanitize local host paths across every path-bearing key (`data_dir`, `checkpoint_path`, `tokenizer_json`, `reason`, `error`) to basenames or repo-relative paths.
4. **Strict `stack_bytes` predicates (reject `None`, `bool`, and `float`):**
   - Check `isinstance(sb, int) and not isinstance(sb, bool) and sb <= max_stack_bytes` across every cache, manifest, preflight, and publish boundary; never coerce missing/`bool`/`None` metadata to `0`.
5. **Offline `find_ptxas()` bypass & `ptxas_ver` cache-key mismatch:**
   - Enforce offline/guard flags before probing `PATH`, `CUDA_HOME`, or `/usr/local/cuda/bin/ptxas`, and do not re-key guarded offline lookups with `ptxas=unknown` against online-compiled cubin entries keyed by the real `ptxas` version.
6. **Non-finite `json.loads()` values bypassing spend/budget ledgers:**
   - Pass a rejecting `parse_constant` to `json.loads()` on budget/ledger files and verify every monetary/duration field is finite, non-`bool`, and non-negative so `NaN` or `Infinity` rows cannot bypass caps.
7. **Argparse `required=False` / multi-mode flag shadowing:**
   - Always set `required=True` on `add_subparsers` when the fallback action expects subparser-only flags, wire every flag consumed by dispatched handlers, and default `--backend=None` on dual local/remote commands so `--gpu` never silently routes to `local`.
8. **Substring pre-filter hiding `SyntaxError` & raw-regex autofix drift:**
   - Always validate Python syntax (e.g. `compile(..., "exec")`) even when a lint trigger pre-filter returns `False` so broken files are never cached as clean; keep trigger lists aligned with every rule helper; use AST-span edits with UTF-8 offsets (pure side-effect-free bases, multiline `__future__`, PEP 263 cookies).
9. **CAS blob writes outside the GC lock:**
   - Hold the GC lock atomically across blob writes and L2 metadata commits (and tier pulls) so concurrent garbage collection can never delete a freshly staged blob before it is referenced.
