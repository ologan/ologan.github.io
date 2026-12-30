---
title: "AOT & Caching"
navTitle: "AOT & Caching"
description: "Precompile Blackwell kernels once on CPU with sleek.aot, share binaries via Sleek's two-level early-cutoff CAS (sleek cache), run air-gapped with SLEEK_AOT_OFFLINE=1, and parallelise builds with sleekd."
url: "/docs/guides/aot-and-caching/"
group: "core"
weight: 24
---

<div class="zone-row">{{< zone "cpu" "Compile & CAS: Local CPU ($0.00)" >}} {{< zone "remote" "Push / pull: Modal · HTTP · S3" >}}</div>

Kernel compilation belongs on a cheap CPU, never on a rented B200 or inside a live training loop. Sleek provides a unified Layer-2 AOT registry (**`sleek.aot`**), a pure-stdlib two-level content-addressed store (**`sleek cache`**), an air-gapped offline index (**`SLEEK_AOT_OFFLINE=1`**), and a machine-wide Unix-socket compile daemon (**`sleekd`**).

## 1. Record and prewarm used kernels (`sleek.aot`)

Instead of precompiling hundreds of unused shapes, record the exact kernel specs exercised during a dry-run, then warm only that closure for your target GPU (`sm_120a`, `sm_100f`, or `sm_103f`):

```python
import sleek

# Inspect registered AOT families and current cache status on CPU
print(sleek.aot.list_registered())
print(sleek.aot.status(target="sm_100f"))

# Record specs during a local run, then precompile strictly those specs for B200/B300
with sleek.aot.record("aot_used.jsonl"):
    ...  # exercise your model or step once

sleek.aot.warm(targets=["sm_100f"], from_record="aot_used.jsonl")
```

Or drive the exact same workflow from the CLI:

```bash
SLEEK_AOT_RECORD=aot_used.jsonl python my_step.py --dry-run
sleek aot warm --targets sm_100f --from-record aot_used.jsonl
sleek aot status --target sm_100f
```

## 2. Eager loading &amp; `ExternalKernel` offline AOT persistence

- **Preload before `CUDAGraph` capture:** Pass `preload=True` to `sleek.compile(spec, preload=True)` or call `.load(stream=None)` on `DSLKernelHandle` (`sleek.kernel(...)`), `CompiledKernel`, or `CompiledAttention` outside `sleek.cuda.graph(...)`. It is a safe no-op on CPU-only hosts and raises `CaptureError` if called while capturing.
- **Persistent `ExternalKernel` AOT caching:** `sleek.dsl.external.ExternalKernel.from_cute(...)` specs now persist cleanly in the content-addressed offline AOT cache using pruned AST dependency signatures over the referenced callables — enforcing `sleek-ptx` fence/PDL lint, `0 B` local-memory stack spills, and fail-loud `SLEEK_AOT_OFFLINE=1` lookup.
- **Registered `sleek.aot` domains (`22` total):** `sleek.aot.list_registered()` includes `"models_serve"` (sampling, argmax &amp; speculative verify), `"paged_kv_extended"` (FP8/INT8/asymmetric, Split-KV, fused write+decode &amp; gather), `"paged_kv_offload"` (host-RAM INT8/FP8 pack/unpack), and `"quant_sparse_col"` (massive-activation sparse-column residual protection), alongside `"ssm"` (which includes `state_compress_aot_spec` for `pack_state_int8` / `unpack_state_int8`).

## 3. Air-gapped offline execution (`SLEEK_AOT_OFFLINE=1`)

In production and on paid cloud GPUs, set `SLEEK_AOT_OFFLINE=1`:

- **Fail-loud atomic index:** Sleek resolves every compiled binary from an atomic, content-pinned `offline_index.json` rather than unindexed timestamps. A missing or stale entry raises immediately instead of silently falling back to runtime JIT or stale cubins.
- **Fast warm hits:** Toolchain and `ptxas --version` signatures are memoised (`15.2×` median warm cache-hit speedup), whilst `nvdisasm -c` SASS disassembly stays opt-in (`SLEEK_AOT_SASS=1`) without relaxing the strict `stack_bytes == 0` spill gate.
- **Portable target routing:** `sm_100f` binaries run zero-recompile across B200 and B300; block-scaled ops automatically route `sm_103f` &rarr; `sm_103a` when required by hardware instructions.

## 4. Two-level early-cutoff CAS (`sleek cache`)

Sleek's pure-stdlib content-addressed store splits compilation into two cache levels so formatting edits or Python refactors that leave normalised PTX unchanged never re-run `ptxas`:

1. **Level 1 (Logical key):** maps normalised symbol-level AST and plan specs to `(ptx_norm_sha, l2_key, metadata)`.
2. **Level 2 (Binary key):** hashes `(ptx_norm_sha, ptxas_flags, max_regs, fmad, target, ptxas_ver, ...)` to immutable SHA-256 blobs under `blobs/<sha[:2]>/<sha>`.

Inspect, garbage-collect, share across remote tiers (`file://`, `modal://`, `http(s)://`, `s3://`), or package a self-contained closure tarball with SHA-256 verification:

```bash
sleek cache status
sleek cache gc --max-gib 4 --keep-generations 2 --dry-run

# Share compiled blobs with a Modal Volume or export an air-gapped closure tarball
sleek cache push modal://my-sleek-vol/cas --target sm_100f
sleek cache pull modal://my-sleek-vol/cas --record aot_used.jsonl
sleek cache export closure.tar.gz --closure --target sm_100f
sleek cache import closure.tar.gz
```

## 5. Machine-wide compile daemon (`sleekd`)

When multiple test processes or parallel workers compile kernels on the same workstation, Sleek's Unix-socket compile daemon **`sleekd`** deduplicates in-flight compilations, schedules longest builds first, enforces a single machine-wide CPU worker cap (`SLEEK_CPU_LIMIT`), and strictly refuses to connect or spawn workers whenever `SLEEK_AOT_OFFLINE=1` is active.

<details>
<summary>Key AOT &amp; caching environment variables</summary>

| Variable | Effect |
|---|---|
| `SLEEK_HOME` | Root directory for AOT caches (`cache/aot/`, `cache/cas/`), build artefacts, and ledgers (default `~/.cache/sleek`). |
| `SLEEK_AOT_OFFLINE` | Set to `1` for strictly air-gapped execution via pinned `offline_index.json` (fails loud on miss; disables `sleekd`). |
| `SLEEK_AOT_RECORD` | File path for JSONL recording of exercised AOT specs (`sleek aot warm --from-record`). |
| `SLEEK_AOT_SASS` | Set to `1` to opt into `nvdisasm -c` SASS opcode disassembly (`stack_bytes == 0` always remains enforced). |
| `SLEEK_CPU_LIMIT` | Caps parallel CPU worker processes across `sleek` builds and `sleekd`. |
| `SLEEK_PTXAS_ACF` | Path to a CompileIQ `.acf` controls file folded into cache keys and toolchain provenance. |

</details>

See [Remote B200 / B300 with `.so` Bundles, Forecast &amp; Modal](/docs/guides/remote-modal/) to ship recorded AOT closures to cloud GPUs for pennies.
