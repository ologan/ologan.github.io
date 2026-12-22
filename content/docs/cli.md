---
title: "CLI Reference"
description: "Commands and environment variables for the sleek and sleek-ptx command-line tools."
url: "/docs/reference/cli/"
weight: 45
---

Sleek installs two command-line tools:

- **`sleek`** (`python -m sleek`): environment diagnostics, catalog inspection, CPU-only planning &amp; `.so` AOT
  compilation, and local / Modal GPU execution, verification, and benchmarking.
- **`sleek-ptx`** (`python -m sleek_ptx`): standalone, zero-dependency PTX fence lint, structural fingerprinting,
  instruction-bag diffing, and SASS inspection.

## `sleek`

### Local CPU &amp; offline tools

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · no GPU required" >}}</div>

| Command | Summary |
|---|---|
| `sleek --version` / `-V` | Print the installed `sleek` version and exit. |
| `sleek doctor [--no-gpu] [--json]` | Inspect installed package, active CUDA device, `sleek-ptx`, `nvidia-cutlass-dsl`, `modal`, `$SLEEK_HOME`, bundled Schema-3 verification records, and bundled Agent Skills (`--no-gpu` skips CUDA probing completely). |
| `sleek catalog [--target sm_100f] [--filter SUBSTR] [--json]` | List shipped catalog programs and whether a Schema-3 verification record exists for `--target`. |
| `sleek explain PROGRAM [--target sm_100f]` | Pure-CPU explanation of mathform, derived/arbitrary/pinned plan fields, and provenance (no GPU required). |
| `sleek build PROGRAM [--target sm_100f] [--pin K=V] [--fresh] [--json]` | Compile `PROGRAM` on CPU (`CUDA_VISIBLE_DEVICES=""`) into `$SLEEK_HOME/cache/aot/<target>/`, check `GLIBC <= 2.39`, fingerprint PTX, and run `sleek-ptx` fence lint. |
| `sleek inspect TARGET [--target sm_100f] [--pin K=V] [--allow-spill] [--json]` | CPU-only static preflight report: hardware capability budget, `REG`, `STACK` spill check, Blackwell SASS opcode mix, `sleek-ptx` `fence_lint`, and `GLIBC` portability. |
| `sleek audit PATH [--target sm_100f] [--allow-spill] [--modal] [--json]` | Zero-install CPU triage for any raw `.ptx`, `.cubin`/`.o`/`.so`, or `.py` kernel: runs `sleek-ptx` `fence_lint` (zero CUDA toolkit required for `.ptx`), optional `ptxas`/`cuobjdump` `REG`/`STACK` spill check, and `GLIBC` portability. |
| `sleek synthesize SPACE_OR_PROGRAM [--target sm_100f] [--head-dim 128] [--top-k 8] [--compile] [--json]` | Tier-2 Peled-POR offline schedule synthesiser for built-in spaces (`gemm`, `attn_fwd`, `attn_bwd`, `blockwise_fp8`, `fp8_attn`) or catalog programs: resource pruning, uncapped POR deadlock/race verification, and optional CPU `0 B`-spill + `fence_lint` + `ptx_norm` deduplication (supports compile-only Vera Rubin `sm_107f`). |
| `sleek verify-port --ref A --port B [--static-only\|--live] [--probe-suite adversarial] [--record-out PATH] [--json]` | Audit cross-card or port equivalence between reference and ported kernels (`.ptx`, `.cubin`, `.so`, or `file.py:fn`) using deterministic edge-case probes (signed zeros, subnormals, wide range, NaN/Inf) and emit a NaN-safe SHA-256 / Schema-3 report. |
| `sleek init {gemm\|fused\|attention\|external\|autograd} PATH [--force]` | Scaffold a ready-to-run `@kernel`, `AttentionVariant`, `ExternalKernel.from_cute`, or zero-PyTorch static-slab `ag.Trainer` starter file. |
| `sleek cache [list\|path\|prune] [--json]` | Inspect or prune the local content-addressed AOT `.so` cache. |
| `sleek spend [--ledger PATH] [--max-usd 0.50] [--recent 10] [--json]` | Summarise Modal GPU spend and remaining budget from `$SLEEK_HOME/modal_ledger.md`. |
| `sleek skills [list\|path\|install] [--claude\|--all] [--global] [--dest DIR] [--skill NAME] [--force] [--dry-run] [--json]` | List, locate, or install Sleek's bundled Agent Skills (`sleek-kernels`, `sleek-autograd-runtime`) into `.agents/skills/` (default), `.claude/skills/`, or both. |

### Local GPU &amp; Remote Modal execution

<div class="zone-row">{{< zone "gpu" "Local GPU · $0.00" >}} {{< zone "remote" "Remote · Modal B200 / B300" >}}</div>

All commands below accept `--dry-run` to estimate bundle size and worst-case USD cost on local CPU (`$0.00`) before touching a cloud container.

| Command | Summary |
|---|---|
| `sleek run PROGRAM [--backend local\|modal:B200\|modal:B300] [--dims K=V,...] [--scalars K=V,...] [--use-tuned] [--max-usd 0.50] [--dry-run] [--json]` | Reuse cached `.so` (or build on CPU) and execute on the selected backend. |
| `sleek verify PROGRAM [--backend local\|modal:B200\|modal:B300] [--backward\|--fwd-bwd] [--write-record] [--record-dir DIR] [--max-usd 0.50] [--dry-run]` | Verify `PROGRAM` (or its 3-kernel `--backward` / 4-stage `--fwd-bwd` pipeline) against Sleek's pure-NumPy oracle on the chosen backend and optionally write a Schema-3 verification record JSON locally. |
| `sleek bench PROGRAM [--backend local\|modal:B200\|modal:B300] [--backward\|--fwd-bwd] [--reps 40] [--warmup 10] [--max-usd 0.50] [--dry-run]` | Time `PROGRAM` from its compact `.so` bundle using CUDA Graph replay on local GPU or Modal. |
| `sleek compare BASE [CAND] [--backend local\|modal:B200\|modal:B300] [--targets sm_100f,sm_103f] [--backward] [--reps 40]` | Interleaved (`A/B/B/A`) CUDA-graphed comparison of two kernels or portable `sm_100f` vs native `sm_103f` inside one container. |
| `sleek tune PROGRAM [--backend local\|modal:B200\|modal:B300] [--backward] [--max-candidates 6] [--max-usd 0.50]` | CPU-pruned, single-container schedule autotuner; saves winning pins to `$SLEEK_HOME/cache/tune/` (reuse with `--use-tuned`). |
| `sleek serve MODEL [--host 127.0.0.1] [--port 8000] [--weights-dtype bf16\|nvfp4\|nf4] [--dual-die] [--api-key SECRET]` | Pure-stdlib, zero-PyTorch OpenAI-compatible HTTP/SSE inference server (`/health`, `/v1/models`, `/metrics`, `/v1/completions`, `/v1/chat/completions`) backed by continuous-batching `ContinuousBatchEngine`, CoW prefix caching, and single-`CUDAGraph` decode. |

### Environment Variables

| Variable | Effect |
|---|---|
| `SLEEK_HOME` | Relocates all Sleek caches (`cache/aot/`, `dsl/build/`, `modal_ledger.md`, `records/`). Defaults to `~/.cache/sleek`. |
| `SLEEK_CUDA_DEVICE` | Primary CUDA device ordinal for multi-process runs (`TP=2` serving and Static-Slab DDP workers). Defaults to `0`. |
| `SLEEK_DSL_BUILD` | Overrides the DSL build directory directly. |
| `SLEEK_MODAL_MAX_USD` | Default hard USD spend cap for `--backend modal:...` when `--max-usd` is omitted (default `$0.50`). |
| `SLEEK_AOT_OFFLINE` | Set to `1` to enforce offline `.so` cache execution only (refuses any runtime JIT compilation). |
| `SLEEK_PTX_CUBIN_CACHE` | Directory path for caching precompiled pure-PTX `.cubin` + stats `.json` files used by `sleek.compile_ptx_to_cubin`. |
| `SLEEK_PTX_OFFLINE` | Set to `1` to load pure-PTX cubins exclusively from `SLEEK_PTX_CUBIN_CACHE` without invoking `ptxas` (raises on cache miss). |
| `SLEEK_PTXAS_ACF` | Path to a CompileIQ Advanced Controls File (`.acf`) forwarded to `ptxas --apply-controls=...`; its SHA-256 is folded into cache keys and toolchain provenance (missing paths fail loudly). |
| `SLEEK_LINEINFO` | Set to `1` during kernel compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) SASS/PTX source-line correlation. |
| `SLEEK_DSL_BLOCK` | Optional comma-separated module names blocked from import (for example `SLEEK_DSL_BLOCK=torch` to assert zero PyTorch imports). |
| `SLEEK_CPU_LIMIT` | Optional ceiling on parallel CPU worker processes during multi-program checks. |
| `SLEEK_ROOT` | Overrides the catalog/locks/baselines root directory. |

## `sleek-ptx`

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · stdlib only" >}}</div>

See [PTX checks](/docs/ptx/) and the [Blackwell PTX Rule Book](/docs/ptx-rules/) for `sleek-ptx check`, `sleek-ptx rules`, `sleek-ptx lint`, `sleek-ptx fingerprint`, `sleek-ptx diff`, `sleek-ptx sass` (including `--symbols`), and `sleek-ptx symbols`.
