---
title: "CLI Reference"
navTitle: "CLI Reference"
description: "Commands and environment variables for the sleek and sleek-ptx command-line tools."
url: "/docs/reference/cli/"
group: "reference"
weight: 45
---

Sleek installs two command-line tools:

- **`sleek`** (`python -m sleek`): environment diagnostics, catalogue inspection, unified static linting, CPU-only planning, forecasting &amp; `.so` AOT / two-level CAS management, forensics (`mem`, `probe`, `bisect`, `numa`), and local / remote GPU execution, verification, benchmarking, and serving.
- **`sleek-ptx`** (`python -m sleek_ptx`): standalone, zero-dependency PTX fence lint (27 `SLK-*` rules), OASIS SARIF 2.1.0 CI gate, MCP server, structural fingerprinting, instruction-bag diffing, and SASS inspection.

## `sleek`

### Local CPU &amp; offline tools

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · no GPU required" >}}</div>

| Command | Summary |
|---|---|
| `sleek --version` / `-V` | Print the installed `sleek` version and exit. |
| `sleek doctor [--no-gpu] [--json]` | Inspect installed package, active CUDA device, `sleek-ptx`, `nvidia-cutlass-dsl`, `modal`, `$SLEEK_HOME`, bundled Schema-3 verification records, and bundled Agent Skills (`--no-gpu` skips CUDA probing completely). |
| `sleek catalog [--target sm_100f] [--filter SUBSTR] [--json]` | List shipped catalogue programs and whether a Schema-3 verification record exists for `--target`. |
| `sleek explain PROGRAM [--target sm_100f]` | Pure-CPU explanation of mathform, derived/arbitrary/pinned plan fields, and provenance (no GPU required). |
| `sleek build PROGRAM [--target sm_100f] [--pin K=V] [--fresh] [--json]` | Compile `PROGRAM` on CPU (`CUDA_VISIBLE_DEVICES=""`) into `$SLEEK_HOME/cache/aot/<target>/`, check `GLIBC <= 2.39`, fingerprint PTX, and run `sleek-ptx` fence lint. |
| `sleek inspect TARGET [--target sm_100f] [--pin K=V] [--allow-spill] [--json]` | CPU-only static preflight report: hardware capability budget, `REG`, `STACK` spill check, Blackwell SASS opcode mix, `sleek-ptx` `fence_lint`, and `GLIBC` portability. |
| `sleek lint [PATHS...] [--profile user\|strict\|internal] [--select ...] [--ignore ...] [--diff [REF]] [--format text\|concise\|json\|sarif\|github] [--fix] [--max-stack 0] [--inductor-cache DIR] [--rules] [--explain RULE]` | Unified zero-PyTorch static linter (`sleek.lint`): unites all 27 `sleek-ptx` rules (**68 unified rules** total) with `SLK-PTX-001..004` (DSL-first raw-PTX checks), `SLK-PY-*` (`SLK-PY-020` private-import guard), `SLK-AOT-001..003`, `SLK-BASELINE-DRIFT`, `SLK-LINT-001..002`, and config-driven `SLK-INT-*` (`[tool.sleek.lint]` in `pyproject.toml`, inline `# sleek: ignore[RULE] -- reason`, safe `--fix`, stat-indexed disk cache). *(Deprecated `sleek audit` forwards here; use `sleek inspect` for single-artefact `REG`/`STACK`/`SASS`/`GLIBC` stats.)* |
| `sleek forecast --to B200\|B300\|RTX5090\|RTX5070Ti [--backend modal\|vast\|verda] [--ptx FILE] [--flops N] [--bytes N] [--vram-gb G] [--model-params N] [--local-step-ms MS] [--steps N] [--max-usd USD] [--json]` | CPU-only step-time, VRAM fit, and cloud-cost forecast before renting a remote GPU. |
| `sleek aot [list\|warm\|status\|prune] [--targets ...] [--names ...] [--from-record AOTLOG] [--dry-run] [--json]` | Manage the unified Layer-2 AOT precompile registry (`sleek.aot`), including usage-driven warming from `SLEEK_AOT_RECORD` JSONL logs. |
| `sleek cache {status\|gc\|push\|pull\|export\|import} [URI\|OUT] [--closure] [--target ...] [--record AOTLOG] [--json]` | Manage Sleek's two-level content-addressed artefact store (CAS) with L1&rarr;L2 early cutoff, GC, closure tarballs, and local/`modal://`/`http(s)://`/`s3://` tiers (legacy `list`, `path`, and `prune` subcommands preserved). |
| `sleek mem show PLAN.json [--format text\|svg] [--out PATH] [--width 40]` | Render a saved `sleek.memory.MemoryPlan` JSON as terminal bars or a clean SVG diagram. |
| `sleek probe show RUN.npz [--top 20] [--tensor NAME] [--alerts] [--json]` | Inspect saved in-graph `sleek.probe.ProbeRing` numerics snapshots (`amax`, NaN/Inf, saturation, underflow, and 16-bin log2 exponent histograms). |
| `sleek bisect {snapshot\|compare\|run} ... [--inputs INPUTS.npz] [--out SNAP.npz] [--linear] [--json]` | Capture per-node SHA-256 digests/raw bits and binary-search the first divergent DAG node across configs, targets, pins, or commits. |
| `sleek remote preflight --replay BUNDLE.tar.gz [--allow-spill] [--allow-lint-fail] [--json]` | Replay a remote `.tar.gz` bundle air-gapped on local CPU under `python -I` to verify zero spills, clean PTX lint, and closure completeness before spending. |
| `sleek numa [show\|probe\|init\|exec] [--device N] [--role gpu\|cpu] [--json]` | Inspect Linux PCIe GPU-to-NUMA topology, benchmark pinned HtoD/DtoH transfers, save `~/.config/sleek/numa.json`, or `exec` pinned with CPU + memory policy (no `numactl` required). |
| `sleek synthesize SPACE_OR_PROGRAM [--target sm_100f] [--head-dim 128] [--top-k 8] [--compile] [--json]` | Tier-2 Peled-POR offline schedule synthesiser for built-in spaces (`gemm`, `attn_fwd`, `attn_bwd`, `blockwise_fp8`, `fp8_attn`) or catalogue programs: resource pruning, uncapped POR deadlock/race verification, and optional CPU `0 B`-spill + `fence_lint` + `ptx_norm` deduplication (supports compile-only Vera Rubin `sm_107f`). |
| `sleek verify-port --ref A --port B [--static-only\|--live] [--ref-backend ...] [--port-backend ...] [--probe-suite adversarial] [--record-out PATH] [--json]` | Audit cross-card or port equivalence between reference and ported kernels (`.ptx`, `.cubin`, `.so`, or `file.py:fn`) using deterministic edge-case probes (signed zeros, subnormals, wide range, NaN/Inf) and emit a NaN-safe SHA-256 / Schema-3 report. |
| `sleek init {gemm\|fused\|attention\|external\|autograd} PATH [--force]` | Scaffold a ready-to-run `@kernel`, `AttentionVariant`, `ExternalKernel.from_cute`, or zero-PyTorch static-slab `ag.Trainer` starter file. |
| `sleek spend [--ledger PATH] [--max-usd 0.50] [--recent 10] [--json]` | Summarise remote GPU spend and remaining budget from the local spend ledger (`$SLEEK_HOME/modal_ledger.md`). |
| `sleek skills [list\|path\|install] [--claude\|--all] [--global] [--dest DIR] [--skill NAME] [--force] [--dry-run] [--json]` | List, locate, or install all 7 bundled Agent Skills (`sleek-quickstart`, `sleek-ptx`, `sleek-kernels`, `sleek-autograd-runtime`, `sleek-perf-profiling`, `sleek-modal-preflight`, `sleek-adversarial-review`) into `.agents/skills/` (default), `.claude/skills/`, or both. |

### Local GPU &amp; Remote execution

<div class="zone-row">{{< zone "gpu" "Local GPU · $0.00" >}} {{< zone "remote" "Remote · Modal / Vast.ai / Verda" >}}</div>

All commands below accept `--dry-run` to estimate bundle size and worst-case USD cost on local CPU (`$0.00`) before touching a cloud GPU.

| Command | Summary |
|---|---|
| `sleek run PROGRAM [--backend local\|modal:B200\|modal:B300] [--dims K=V,...] [--scalars K=V,...] [--use-tuned] [--max-usd 0.50] [--dry-run] [--json]` | Reuse cached `.so` (or build on CPU) and execute on the selected backend. Pass `sleek run SCRIPT.py --gpu B200 [--backend modal\|vast\|verda] --max-usd CAP` as shorthand for air-gapped remote script jobs (`sleek remote run`). |
| `sleek remote run SCRIPT.py --gpu B200 [--backend modal\|vast\|verda\|local] --max-usd CAP [--result PATH] [--dry-run] [--json]` | Run a Python script air-gapped on Modal, Vast.ai, Verda, or local subprocess with local dry-run AOT recording, `flock`-locked Ledger v2 USD cap, and result retrieval. |
| `sleek verify PROGRAM [--backend local\|modal:B200\|modal:B300] [--local sm_120a --remote sm_100f] [--backward\|--fwd-bwd] [--write-record] [--record-dir DIR] [--max-usd 0.50] [--dry-run]` | Verify `PROGRAM` (or its 3-kernel `--backward` / 4-stage `--fwd-bwd` pipeline) against Sleek's pure-NumPy oracle and optionally write a Schema-3 record, or pass `--local` / `--remote` for cross-target compile/lint/verify-port checks backed by `VerdictCache`. |
| `sleek bench PROGRAM\|MOD.py::FN [--vs MOD.py::BASE] [--backend local\|modal:B200\|modal:B300] [--backward\|--fwd-bwd] [--rounds 7] [--bytes N] [--flops N] [--precision bf16] [--svg OUT.svg] [--reps 40] [--warmup 10] [--max-usd 0.50] [--dry-run]` | Time a catalogue/kernel program from its compact `.so` bundle using CUDA Graph replay, or run interleaved A/B callable benchmarking (`MOD.py::FN`) with 95% confidence intervals, hardware roofline utilisation, and optional SVG chart. |
| `sleek compare BASE [CAND] [--backend local\|modal:B200\|modal:B300] [--targets sm_100f,sm_103f] [--backward] [--reps 40]` | Interleaved (`A/B/B/A`) CUDA-graphed comparison of two kernels or portable `sm_100f` vs native `sm_103f` inside one container. |
| `sleek tune PROGRAM [--backend local\|modal:B200\|modal:B300] [--backward] [--max-candidates 6] [--max-usd 0.50]` | CPU-pruned, single-container schedule autotuner; saves winning pins to `$SLEEK_HOME/cache/tune/` (reuse with `--use-tuned`). |
| `sleek batch SPEC.json [--backend local\|modal:B200\|modal:B300] [--jobs 4] [--max-usd 0.50] [--dry-run]` | Execute a JSON sweep of kernels, shapes, and pins inside one amortised container. |
| `sleek serve MODEL [--host 127.0.0.1] [--port 8000] [--weights-dtype bf16\|nvfp4\|nf4] [--dual-die] [--api-key SECRET]` | Pure-stdlib, zero-PyTorch OpenAI-compatible HTTP/SSE inference server (`/health`, `/v1/models`, `/metrics`, `/v1/completions`, `/v1/chat/completions`) backed by `sleek.models.serve.ContinuousBatchEngine`, CoW prefix caching, and single-`CUDAGraph` decode. |

### Environment Variables

| Variable | Effect |
|---|---|
| `SLEEK_HOME` | Relocates all Sleek caches (`cache/aot/`, `cache/cas/`, `dsl/build/`, `modal_ledger.md`, `records/`). Defaults to `~/.cache/sleek`. |
| `SLEEK_CUDA_DEVICE` | Primary CUDA device ordinal for multi-process runs (`TP=2` serving and Static-Slab DDP workers). Defaults to `0`. |
| `SLEEK_TARGET` | Default Blackwell SM target override (for example `sm_100f`, `sm_120a`) read by `sleek.target.resolve_target`. |
| `SLEEK_DSL_BUILD` | Overrides the DSL build directory directly. |
| `SLEEK_MODAL_MAX_USD` | Default hard USD spend cap for `--backend modal:...` when `--max-usd` is omitted (default `$0.50`). |
| `SLEEK_AOT_OFFLINE` | Set to `1` to enforce air-gapped `.so` cache execution via atomic pinned `offline_index.json` (fails loud on stale/missing keys and refuses compile daemon `sleekd` builds). |
| `SLEEK_AOT_RECORD` | Path to a JSONL log file recording exercised AOT specs for usage-driven prewarming (`sleek aot warm --from-record`). |
| `SLEEK_AOT_SASS` | Set to `1` to opt into `nvdisasm -c` SASS disassembly during AOT compilation (strict `stack_bytes == 0` checks always remain active). |
| `SLEEK_LINT` | Set to `warn` or `error` (or `1`) to enable the opt-in Layer-2 static lint hook on `@kernel(...)` definitions. |
| `SLEEK_PTX_CUBIN_CACHE` | Directory path for caching precompiled `.cubin` + stats `.json` files used by `sleek.ptx.compile_ptx_to_cubin`. |
| `SLEEK_PTX_OFFLINE` | Set to `1` to load PTX cubins exclusively from `SLEEK_PTX_CUBIN_CACHE` without invoking `ptxas` (raises on cache miss). |
| `SLEEK_PTXAS_ACF` | Path to a CompileIQ Advanced Controls File (`.acf`) forwarded to `ptxas --apply-controls=...`; its SHA-256 is folded into cache keys and toolchain provenance (missing paths fail loudly). |
| `SLEEK_LINEINFO` | Set to `1` during kernel compilation to forward `CUTE_DSL_LINEINFO=1` for Nsight Compute (`ncu`) SASS/PTX source-line correlation. |
| `SLEEK_DSL_BLOCK` | Optional comma-separated module names blocked from import (for example `SLEEK_DSL_BLOCK=torch` to assert zero PyTorch imports). |
| `SLEEK_CPU_LIMIT` | Optional ceiling on parallel CPU worker processes during multi-program checks and `sleekd` daemon workers. |
| `SLEEK_ROOT` | Overrides the catalogue/locks/baselines root directory. |

## `sleek-ptx`

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · stdlib only" >}}</div>

See [PTX checks](/docs/ptx/) and the [Blackwell PTX Rule Book](/docs/ptx-rules/) for `sleek-ptx check` (including `--inductor-cache` and `--anti-hack`), `sleek-ptx rules`, `sleek-ptx mcp`, `sleek-ptx lint`, `sleek-ptx fingerprint`, `sleek-ptx diff`, `sleek-ptx sass` (including `--symbols`), and `sleek-ptx symbols`.
