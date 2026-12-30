---
title: "PTX checks & unified linting (sleek-ptx / sleek lint)"
navTitle: "PTX & Unified Lint"
description: "Static synchronisation lint (27 SLK-* rules), OASIS SARIF 2.1.0 CI gating, stdio MCP server, register-erased PTX fingerprinting, SASS inspection, and unified Layer-2 sleek lint (68 rules)."
group: "verify"
weight: 32
---

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · no GPU required" >}}</div>

`sleek-ptx` reads the PTX of compiled GPU kernels and answers two questions:

- **Is the synchronisation in order?** The *fence lint* checks that shared memory refilled by asynchronous copies is
  released only after the reads of it are fenced, that `cp.async` groups are committed, waited, and ordered by a
  barrier before they are read, that mbarrier byte and arrival counts add up where they can be proven, and the
  lifecycle rules of Blackwell tensor memory (`tcgen05`).
- **Is this the same kernel as before?** The *fingerprint* hashes each function three ways, from exact text to the bare
  multiset of instructions, so that a renamed or renumbered build matches and a changed one does not.

It needs only the Python standard library and works on the PTX of any kernel, not only Sleek's. Sleek itself uses it
to accept a kernel and to find the record that verified it.

## Install

`sleek-ptx` ({{< fact "ptx_wheel_kb_str" >}}, stdlib only) is included automatically with `ologan-sleek`, or can be installed standalone with zero dependencies:

```bash
pip install sleek-ptx              # standalone from PyPI (stdlib only)
# or from a source checkout:
pip install ./packages/sleek-ptx
```

## Five minutes

The examples use the two small kernels written for the tests. Copy `bulk_ring.ptx` and `bulk_two_phase.ptx` from
`packages/sleek-ptx/tests/data/` into an empty folder and run the commands there.

`bulk_ring.ptx` is a ring of two shared-memory stages: a producer warp fills a stage with a 1-D bulk copy, consumer
warps wait, read, fence their reads, and release the stage. The lint finds the refilled barrier, the empty barrier
that releases it, and checks that the release is fenced on every path:

```console
$ sleek-ptx lint bulk_ring.ptx
[lint] bulk_ring.ptx: bulk_ring: refills 1, empty barriers 1, releases 1, fenced 1, fence+warp-sync 1
[lint] bulk_ring.ptx: PASS
```

Remove the fence from the other kernel and the lint refuses it, naming what is missing and where:

```console
$ grep -v 'fence.proxy.async' bulk_two_phase.ptx > no_fence.ptx
$ sleek-ptx lint no_fence.ptx
[lint] no_fence.ptx: bulk_two_phase: refills 1, empty barriers 0, releases 0, fenced 0, fence+warp-sync 0
[lint] no_fence.ptx:88: bulk_two_phase: [SLK-FENCE-001] (error) missing fence.proxy.async between the reads of the stage and its refill (no mbarrier.try_wait on an empty barrier either) (at: cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes 	[%r5], [%rd6], %r1, [%r4])
  fix: Insert an unpredicated `fence.proxy.async.shared::cta;` after the last `ld.shared`/`ldmatrix` reading the stage (before releasing `mbarrier.arrive` or subsequent bulk refill) and after the last generic shared-memory write (`st.shared`/`stmatrix`/`red.shared`/`atom.shared`) before any bulk TMA store or reduce (`cp.async.bulk` / `cp.reduce.async.bulk`).
[lint] no_fence.ptx:89: bulk_two_phase: [SLK-FENCE-001] (error) missing fence.proxy.async between the reads of the stage and its refill (no mbarrier.try_wait on an empty barrier either) (at: cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes 	[%r6], [%rd11], %r2, [%r4])
  fix: Insert an unpredicated `fence.proxy.async.shared::cta;` after the last `ld.shared`/`ldmatrix` reading the stage (before releasing `mbarrier.arrive` or subsequent bulk refill) and after the last generic shared-memory write (`st.shared`/`stmatrix`/`red.shared`/`atom.shared`) before any bulk TMA store or reduce (`cp.async.bulk` / `cp.reduce.async.bulk`).
[lint] no_fence.ptx: FAIL
```

A renamed kernel keeps its `norm` and `bag` hashes; only the exact text hash, `raw`, changes. The difference between
the two-phase kernel and its control is the one line removed:

```console
$ sed 's/bulk_ring/tile_ring/g' bulk_ring.ptx > renamed.ptx
$ sleek-ptx fingerprint bulk_ring.ptx renamed.ptx | grep entry
  entry bulk_ring: total=157 raw=a499d343b1beacc9 norm=2ff37b5d81623f63 bag=fa3b8acadc14cdcc
  entry tile_ring: total=157 raw=1385315cf42ae177 norm=2ff37b5d81623f63 bag=fa3b8acadc14cdcc
$ sleek-ptx diff bulk_two_phase.ptx no_fence.ptx
only in A (1 lines):
     1  fence.proxy.async.shared::cta
only in B (0 lines):
```

## The commands

| Command | What it prints |
|---|---|
| `sleek-ptx lint FILE.ptx ...` | Per function: refilled barriers, empty barriers, releases, fenced releases, fenced and warp-synchronised releases; structured `SLK-*` rule IDs and `fix:` hints; per file a verdict (`PASS`, `FAIL`, or `VACUOUS`). Supports `--json`, `--sarif` (OASIS SARIF 2.1.0), `--strict` (promotes `advice` to `error`), `--rules`, `--anti-hack`, and `--pdl-entry-wait`. |
| `sleek-ptx check FILE ...` | Unified single-command CI gate for `.ptx`, `.cubin`, `.o`, `.so`, `.fatbin`, or `--inductor-cache DIR` (TorchInductor / Helion caches): runs all 27 `SLK-*` rules (fence, `mbarrier`, `tcgen05`, named and loop back-edge barriers, ISA, PDL, optional `--anti-hack`), SASS `STACK <= --max-stack` spill budgets, and optional `--baseline LOCK.json` / `--write-baseline LOCK.json` fingerprint drift checks (`--sarif`, `--json`, `--strict`). |
| `sleek-ptx rules` | Lists all 27 static `SLK-*` rules with severities, categories, hardware contracts, and fixes (`--json` supported). See the full [Blackwell PTX Rule Book](/docs/ptx-rules/) with failing/fixed PTX examples and GitHub Actions SARIF YAML. |
| `sleek-ptx mcp` | Launches the pure-stdlib JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for coding agents (`ptx_check`, `ptx_rules`, `ptx_sass_stats`, `ptx_fingerprint_diff`, `verify_port_static`). |
| `sleek-ptx fingerprint FILE.ptx ...` | Per function: instruction count, the `raw`, `norm`, and `bag` hashes, the instruction classes, and the mbarrier operations. `--json` prints everything. |
| `sleek-ptx diff A B` | The instructions only in A and only in B, registers erased. A and B may be files or folders of PTX files. |
| `sleek-ptx sass FILE ...` | Registers, stack, and SASS instruction counts of the device code in an object (`.o`, `.so`, `.cubin`). Needs `cuobjdump` and `nvdisasm` (`--no-sass`: only `cuobjdump`; `--symbols`: include parsed ELF symbol table). |
| `sleek-ptx symbols FILE ...` | Human-readable CUDA ELF symbol table (name, section, binding, type, size) via `cuobjdump --dump-elf-symbols` (`--json` supported). |

For auditing two compiled kernels (or one portable binary across cards such as RTX 5070 Ti, B200, and B300) against deterministic edge-case probes (signed zeros, subnormals, wide range, NaN/Inf), use `sleek verify-port --ref A --port B` to emit a NaN-safe byte-exact SHA-256 and Schema-3 port equivalence report. For pull-request gating in GitHub Actions, see the reusable composite action (`.github/actions/sleek-ptx-check`) and 27-rule corpus audit (`F1 = 1.0000`, `55/55` unique clean PTX bodies, `56` true negatives, `48/48` fault cases, `0` false positives) in the [Blackwell PTX Rule Book](/docs/ptx-rules/).

## Unified Layer-2 static linter (`sleek lint` &amp; `sleek.lint`)

When `ologan-sleek` is installed, **`sleek lint`** (and the Python API `sleek.lint.check` / `check_source`) extends all
27 `sleek-ptx` rules (**68 unified rules** total) across Python, `@kernel` DSL, PTX/CUBIN, and AOT manifests in a single zero-PyTorch command:

- **Additional rule families (`27 + 1 + 4 + 22 + 3 + 9 + 2 = 68`):** `SLK-BASELINE-DRIFT` (fingerprint lockfile
  drift), `SLK-PTX-001..004` (DSL-first raw-PTX/fragment hygiene), `SLK-PY-*` (`22` rules: CUDA Graph capture hazards,
  stream/interop checks, and `SLK-PY-020` private-import enforcement in the default `user` profile), `SLK-AOT-001..003`
  (AOT manifest &amp; offline cache invariants), config-driven `SLK-INT-*` (`9` rules configured under
  `[tool.sleek.lint]` in `pyproject.toml`, ignoring `[tool.ruff]` suppressions), and `SLK-LINT-001..002` (suppression
  and config meta-checks).
- **Workflow ergonomics:** safe deterministic `--fix` autofixes, inline `# sleek: ignore[RULE] -- reason` suppressions,
  `--diff [REF]` PR scoping, `text`/`concise`/`json`/`sarif`/`github` reporters, stat-indexed disk caching, opt-in
  `@kernel(..., lint="warn"|"error")` / `SLEEK_LINT=1`, `.pre-commit-hooks.yaml`, and the reusable
  `.github/actions/sleek-lint/action.yml` GitHub Action.

```bash
sleek lint src/ build/*.ptx --format sarif > sleek-lint.sarif
sleek lint --rules
sleek lint --explain SLK-PY-020
```

Exit status: `0` when every file was read and, for `lint`, none failed; `1` when `lint` failed a file; `2` for a usage
error, a file that cannot be read, or a missing CUDA tool. `python -m sleek_ptx` is the same command.

## What the lint checks

**Release after a fence.** A stage that an asynchronous copy refills (a TMA tensor copy, or a 1-D bulk copy with a
producer acquire) is released by a plain `mbarrier.arrive` on its *empty* barrier. Every path to that arrive must pass
a `fence.proxy.async` after the last generic read of shared memory. The empty barrier is the one the producer waits on,
within 64 instructions, before it arms the stage's full barrier.

**Plain `cp.async`.** A read of a staged tile needs the copy committed (`cp.async.commit_group`), waited
(`cp.async.wait_group N` with the group older than `N`), and ordered by a `bar.sync` after the wait; a refill of the
tile needs a `bar.sync` after the last read of it. Tiles are told apart by their constant offsets.

**1-D bulk copies.** A copy needs an `mbarrier.arrive.expect_tx` on its barrier before it; a read needs the
`mbarrier.try_wait` that completes it; a refill without a ring needs `bar.sync` and `fence.proxy.async` after the
reads. A bounded wait that reads an abort flag (a debug build's watchdog) counts as the wait it guards.

**Counts.** Per barrier and phase, the bytes an `expect_tx` announces are compared with the sizes of the bulk copies
that complete on it, and a constant `mbarrier.init` count with the arrivals of a single thread. Each check is proven,
refused (provably wrong: the same terms with another constant), or unproven (the evaluator cannot equate the terms, or
the number of arriving threads is not known). Only a refusal fails the kernel.

**Tensor memory (`tcgen05`) and bulk TMA stores/reductions.** Allocation and deallocation balanced with the same `cta_group`; MMA and copy stages
released by `tcgen05.commit` with a matching `cta_group` (and `multicast::cluster` for two CTAs); any bulk TMA store or hardware reduce-store (`cp.async.bulk.tensor` / `cp.reduce.async.bulk.tensor.2d...add.tile`) after generic shared-memory writes (`st.shared`, `stmatrix`, `red.shared`, `atom.shared`) ordered by an unpredicated shared-space `fence.proxy.async.shared::cta` (`SLK-FENCE-001` / `SLK-TCGEN05-003`); `mbarrier.init` followed by `fence.mbarrier_init`; `tcgen05.wait::ld` and
`tcgen05.wait::st` between tensor-memory loads or stores and the arrive that publishes them.

## What it cannot see

The lint is a pattern check on PTX, not a proof about the hardware. It does not resolve which stage a read touches, so
a fence after an unrelated read still passes. It trusts that a fence on every path orders the reads that matter. It
does not read SASS. A count whose terms it cannot equate (a size computed through `min()`, an elected arrival) stays
unproven, so such a fault is not caught. Where the producer's acquire is missing and no other wait precedes the arm,
the ring is not recognised and the kernel passes as a kernel without a ring. Run the kernel's tests on the GPU as well.

## Fingerprints and records

- `raw`: the function's text, comments and blank lines removed.
- `norm`: names normalised as well: the function's own name, called functions, and global symbols become `S<n>`,
  labels `L<n>`, registers are renumbered per class in order of first use; literals are kept, since they carry tile
  sizes and byte counts.
- `bag`: the sorted multiset of normalised instructions. The same `bag` with a different `norm` means the same
  instructions in another order.

A compiled module may hold several kernels. `module_fingerprint(*paths)` gives one `(norm, bag)` for all of them;
Sleek finds the verification record of a module by that pair, its target, and its toolchain.

## From Python

```python
from sleek_ptx import (
    check_artifact,
    fingerprint_text,
    lint_text,
    module_fingerprint,
    reasons,
    verdict,
)

text = open("bulk_two_phase.ptx").read()
reports = lint_text(text)                     # one report per function
print(verdict(reports))                       # "pass", "fail" or "vacuous"
for function, line, missing in reasons(reports):
    print(function, missing, line)

print(fingerprint_text(text))                 # norm + bag hashes directly from PTX text
print(module_fingerprint("bulk_two_phase.ptx"))
print(check_artifact(path="bulk_two_phase.ptx"))  # unified check over .ptx/.cubin/.o/.so/.fatbin
```
