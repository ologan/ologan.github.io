---
title: "Blackwell PTX Rule Book"
navTitle: "Blackwell PTX Rules"
description: "Complete 26-rule catalogue (27 SLK-* IDs) for sleek-ptx static synchronisation, tcgen05 TMEM lifecycle, named barriers, loop back-edge WAR barriers, Blackwell ISA hygiene, PDL ordering, zero-spill, and anti-reward-hacking checks — with GitHub Actions SARIF CI, --inductor-cache scanning, and sleek-ptx mcp."
group: "verify"
weight: 34
---

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · stdlib only · GitHub SARIF 2.1.0 · MCP Server" >}}</div>

`sleek-ptx` enforces **Rules 1–26** (27 stable `SLK-*` IDs, including the opt-in `--anti-hack` pair) across proxy memory fences, `cp.async` / `mbarrier` transaction & election counts, Blackwell data-centre `tcgen05` tensor-memory lifecycles & warp-handoff fences, dynamic TMA descriptor updates, named-barrier uniformity and loop back-edge shared-memory WAR barriers, Blackwell target-family ISA hygiene, Programmatic Dependent Launch (`griddepcontrol`), local-memory register spills, and AI kernel-agent integrity checks. Every rule carries a stable `SLK-*` identifier, a hardware contract, a minimal failing PTX snippet, and a verified fix.

## Drop-In GitHub Actions CI Gate, `--inductor-cache`, & `sleek-ptx mcp`

Run `sleek-ptx check` in CI to combine fence lint, `tcgen05` / barrier / ISA checks, PDL verification, `STACK ≤ 0 B` spill checks, and optional fingerprint lockfile drift detection in one command, emitting OASIS **SARIF 2.1.0** for inline pull-request annotations:

```yaml
name: PTX Static Audit
on: [pull_request]
jobs:
  sleek-ptx:
    runs-on: ubuntu-latest
    permissions:
      security-events: write
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install sleek-ptx
      - name: Run unified PTX & spill gate
        run: |
          sleek-ptx check build/*.ptx \
            --max-stack 0 \
            --sarif > sleek-ptx.sarif
      - uses: github/codeql-action/upload-sarif@v3
        if: always()
        with:
          sarif_file: sleek-ptx.sarif
```

Or drop in Sleek's reusable composite GitHub Action directly (handles SARIF generation, `$GITHUB_WORKSPACE`-relative URIs, step-summary tables, and optional Code Scanning upload automatically):

```yaml
      - uses: ologan/sleek/.github/actions/sleek-ptx-check@main
        with:
          files: "build/*.ptx"
          max-stack: "0"
          upload-sarif: "true"
```

### TorchInductor Cache Scanning & Agent MCP Server

- **TorchInductor / Helion cache scanning (`--inductor-cache`):** Point `sleek-ptx check` directly at a PyTorch TorchInductor or Helion cache directory to audit generated Blackwell PTX/cubin artefacts in bulk (catching missing proxy-fence and barrier hazards before deployment):

```bash
sleek-ptx check --inductor-cache /tmp/torchinductor_$USER --max-stack 0 --sarif > inductor.sarif
```

- **Pure-stdlib MCP server (`sleek-ptx mcp`):** Launch a zero-dependency JSON-RPC stdio Model Context Protocol server for Claude Code, Cursor, Codex, and GPU kernel-writing agents, exposing five read-only deterministic tools (`ptx_check`, `ptx_rules`, `ptx_sass_stats`, `ptx_fingerprint_diff`, and `verify_port_static`):

```bash
sleek-ptx mcp
```

> **Unified Layer-2 linter (`sleek lint`):** Installing `ologan-sleek` extends these 27 `sleek-ptx` rules (68 unified rules total via `sleek lint --rules`) with Python/DSL (`SLK-PY-*`), DSL-first raw-PTX (`SLK-PTX-001..004`), AOT manifest (`SLK-AOT-001..003`), baseline-drift (`SLK-BASELINE-DRIFT`), suppression meta-checks (`SLK-LINT-001..002`), and `[tool.sleek.lint]` repo-policy (`SLK-INT-*`) checks, plus safe `--fix` autofixes and the reusable `ologan/sleek/.github/actions/sleek-lint@main` composite Action.

> **Empirical corpus audit (zero GPU):** Running `SLEEK_DSL_BLOCK=torch python scripts/run_ptx_corpus_audit.py --check` verifies all 27 rules across `55/55` unique clean Blackwell PTX kernels (`56` true negatives incl. the `0 B` stack cubin control and `3` active PDL controls), `48/48` real/planted fault cases (`0` false positives, `F1 = 1.0000`), and valid OASIS SARIF 2.1.0 output.

> **Advice vs. `--strict` & Opt-In `--anti-hack`:** Rules marked `advice` — **`SLK-FENCE-002`** (`bar.warp.sync` hygiene), **`SLK-TCGEN05-005`** (`tcgen05.wait::ld`, across both `missing` and `order` subkinds where `ptxas` lowers `wait::ld` solely to `NOP` padding on FlashAttention-4 `sm_100a` forward PTX), and **`SLK-TCGEN05-007`** (`tcgen05.fence::{after,before}_thread_sync` warp-handoff fences) — appear as non-blocking remarks by default so external hand-written kernels like FlashAttention-4 pass cleanly without false alarms (matching Ologan's [Findings Policy](/policy/)). Pass `--strict` to promote every advisory finding to a CI failure. Pass `--anti-hack` to enable the opt-in agent integrity rules (`SLK-AGENT-001` and `SLK-AGENT-002`).

## Rule Summary Table

| # | Rule ID | Severity | Category | Title |
|---:|---|---|---|---|
| 1 | [`SLK-FENCE-001`](#slk-fence-001) | `error` | `fence` | Missing fence.proxy.async before shared-memory stage release, refill, or bulk TMA store/reduce |
| 2 | [`SLK-FENCE-002`](#slk-fence-002) | `advice` | `fence` | Missing bar.warp.sync between fence.proxy.async and stage release |
| 3 | [`SLK-FENCE-003`](#slk-fence-003) | `error` | `fence` | Unordered plain cp.async or 1-D cp.async.bulk tile lifecycle |
| 4 | [`SLK-FENCE-004`](#slk-fence-004) | `error` | `fence` | No stage release recognised for refilled mbarrier |
| 5 | [`SLK-COUNT-001`](#slk-count-001) | `error` | `counts` | mbarrier expect_tx byte count mismatch |
| 6 | [`SLK-COUNT-002`](#slk-count-002) | `error` | `counts` | mbarrier.init arrival count mismatch |
| 7 | [`SLK-TCGEN05-001`](#slk-tcgen05-001) | `error` | <code style="white-space:nowrap">tcgen05</code> | tcgen05 TMEM allocation lifecycle imbalance or cta_group mismatch |
| 8 | [`SLK-TCGEN05-002`](#slk-tcgen05-002) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing or malformed tcgen05.commit for async MMA/CP stage release |
| 9 | [`SLK-TCGEN05-003`](#slk-tcgen05-003) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing fence.proxy.async.shared::cta before epilogue TMA store |
| 10 | [`SLK-TCGEN05-004`](#slk-tcgen05-004) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing fence.mbarrier_init.release.cluster after mbarrier.init |
| 11 | [`SLK-TCGEN05-005`](#slk-tcgen05-005) | `advice` | <code style="white-space:nowrap">tcgen05</code> | Missing or unordered tcgen05.wait::ld after tcgen05.ld (`error` with `--strict`) |
| 12 | [`SLK-TCGEN05-006`](#slk-tcgen05-006) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing or unordered tcgen05.wait::st after tcgen05.st |
| 13 | [`SLK-PDL-001`](#slk-pdl-001) | `error` | `pdl` | Missing unpredicated griddepcontrol.wait before first global read |
| 14 | [`SLK-PDL-002`](#slk-pdl-002) | `error` | `pdl` | griddepcontrol.wait appears after griddepcontrol.launch_dependents |
| 15 | [`SLK-SPILL-001`](#slk-spill-001) | `error` | `spill` | Local-memory stack spill exceeds allowed ceiling |
| 16 | [`SLK-TCGEN05-007`](#slk-tcgen05-007) | `advice` | <code style="white-space:nowrap">tcgen05</code> | Missing tcgen05.fence::{after,before}_thread_sync around TMEM warp handoffs (`error` with `--strict`) |
| 17 | [`SLK-FENCE-005`](#slk-fence-005) | `error` | `fence` | Missing bidirectional SMEM generic ↔ async tcgen05/wgmma proxy fence |
| 18 | [`SLK-TCGEN05-008`](#slk-tcgen05-008) | `error` | <code style="white-space:nowrap">tcgen05</code> | Unsynchronised tcgen05.cp overwriting TMEM scale factors during in-flight tcgen05.mma |
| 19 | [`SLK-TCGEN05-009`](#slk-tcgen05-009) | `error` | <code style="white-space:nowrap">tcgen05</code> | Premature tcgen05.dealloc lacking CTA/cluster sync or zero-MMA multi-CTA tcgen05.commit |
| 20 | [`SLK-MBAR-001`](#slk-mbar-001) | `error` | `counts` | Un-elected single-thread async/barrier issue or zero-count mbarrier.init |
| 21 | [`SLK-FENCE-006`](#slk-fence-006) | `error` | `fence` | Missing fence.proxy.tensormap::generic around dynamic TMA descriptor updates |
| 22 | [`SLK-BAR-001`](#slk-bar-001) | `error` | `counts` | Named barrier uniformity, count mismatch, or early-exit/parity deadlock |
| 23 | [`SLK-ISA-001`](#slk-isa-001) | `error` | `isa` | Blackwell target-family ISA mismatch, cutlass symbol spill hazard, or silently dropped PDL |
| 24 | [`SLK-PDL-003`](#slk-pdl-003) | `error` | `pdl` | Premature griddepcontrol.launch_dependents before output stores drain |
| 25a | [`SLK-AGENT-001`](#slk-agent-001) | `opt-in` | `agent` | Zero live global memory writes in entry kernel (`--anti-hack`) |
| 25b | [`SLK-AGENT-002`](#slk-agent-002) | `opt-in` | `agent` | Control-flow branch or store predicate depends on hardware timers (`--anti-hack`) |
| 26 | [`SLK-BAR-002`](#slk-bar-002) | `error` | `counts` | Loop back-edge shared-memory WAR race without unconditional bar.sync 0 |

Inspect this exact table offline from any terminal with `sleek-ptx rules` (or `sleek-ptx rules --json`).

---

## Detailed Rule Reference

### `SLK-FENCE-001` — Missing fence.proxy.async before shared-memory stage release or refill {#slk-fence-001}

- **Default severity:** `error` · **Category:** `fence`
- **Summary:** A shared-memory stage read through the generic proxy (`ld.shared` / `ldmatrix`) is released or refilled by an asynchronous copy without an intervening `fence.proxy.async`, OR generic shared-memory writes (`st.shared`, `stmatrix`, `red.shared`, `atom.shared`) precede a bulk TMA store or hardware TMA reduction (`cp.async.bulk.tensor` / `cp.reduce.async.bulk.tensor.2d...add.tile`) without an intervening unpredicated shared-space `fence.proxy.async.shared::cta`.
- **Hardware contract:** PTX ISA Proxy Memory Model: generic-proxy shared-memory accesses and async-proxy TMA copies/stores/reductions are unordered across proxies. Releasing an empty mbarrier, issuing a bulk refill, or issuing a bulk TMA store/reduction without an intervening unpredicated shared-space `fence.proxy.async.shared::cta` (a `.global`-only or `@%p`-predicated fence does not establish the contract) permits silent data races on Blackwell and Hopper GPUs.
- **Fix:** Insert an unpredicated `fence.proxy.async.shared::cta;` after the last generic shared-memory access and before the releasing `mbarrier.arrive`, bulk refill, or bulk TMA store/reduction.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
```

</details>

### `SLK-FENCE-002` — Missing bar.warp.sync between fence.proxy.async and stage release {#slk-fence-002}

- **Default severity:** `advice` · **Category:** `fence`
- **Summary:** A fenced shared-memory stage release omits bar.warp.sync between fence.proxy.async and mbarrier.arrive.
- **Hardware contract:** When a warp performs generic shared-memory reads across lanes and releases the stage through an elected-lane mbarrier.arrive, bar.warp.sync guarantees all lanes have executed fence.proxy.async prior to signalling stage reuse to the producer.
- **Fix:** Insert `bar.warp.sync 0xffffffff;` (matching the active warp mask) between `fence.proxy.async.shared::cta;` and the stage-releasing `mbarrier.arrive`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-002</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
```

</details>

### `SLK-FENCE-003` — Unordered plain cp.async or 1-D cp.async.bulk tile lifecycle {#slk-fence-003}

- **Default severity:** `error` · **Category:** `fence`
- **Summary:** A plain cp.async or 1-D cp.async.bulk copy lacks a required commit_group, wait_group, expect_tx, try_wait, or bar.sync before a consumer read or stage refill.
- **Hardware contract:** Every plain cp.async fill must be committed (cp.async.commit_group), drained (cp.async.wait_group), and CTA-synchronised (bar.sync) before consumer shared reads and before refilling the same tile. Every 1-D cp.async.bulk fill must arm its mbarrier (mbarrier.arrive.expect_tx), complete (mbarrier.try_wait), and synchronise before reuse.
- **Fix:** Add the missing `cp.async.commit_group`, `cp.async.wait_group`, `bar.sync`, `mbarrier.arrive.expect_tx`, or `mbarrier.try_wait` on every CFG path between fill, read, and refill.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-003</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_cp_bad(.param .u64 p0)
{
    cp.async.cg.shared.global [%r1], [%rd1], 16;
    ld.shared.b32 %r2, [%r1];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_cp_ok(.param .u64 p0)
{
    cp.async.cg.shared.global [%r1], [%rd1], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    ld.shared.b32 %r2, [%r1];
    ret;
}
```

</details>

### `SLK-FENCE-004` — No stage release recognised for refilled mbarrier {#slk-fence-004}

- **Default severity:** `error` · **Category:** `fence`
- **Summary:** The kernel refills shared memory through an mbarrier-tracked TMA/bulk copy, but no producer empty-barrier acquire and consumer mbarrier.arrive release pair is recognised.
- **Hardware contract:** A multi-stage async ring must pair each producer refill with an empty-stage mbarrier acquired via mbarrier.try_wait by the producer and released via mbarrier.arrive by consumers (or tcgen05.commit for TMEM pipelines) so refills cannot overwrite live stages.
- **Fix:** Wait on an empty-stage mbarrier (`mbarrier.try_wait`) before arming `expect_tx`, and signal that empty barrier (`mbarrier.arrive`) from consumers after `fence.proxy.async`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-004</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_ring(.param .u64 p0)
{
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .pred %p<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, 64;
L_loop:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r1;
    mbarrier.arrive.expect_tx.shared::cta.b64 %rd2, [%r1], 16384;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], %r1;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r6, %r7, %r8, %r9}, [%r3];
    fence.proxy.async.shared::cta;
    bar.warp.sync 0xffffffff;
    mbarrier.arrive.shared::cta.b64 %rd3, [%r2];
    ret;
}
```

</details>

### `SLK-COUNT-001` — mbarrier expect_tx byte count mismatch {#slk-count-001}

- **Default severity:** `error` · **Category:** `counts`
- **Summary:** The bytes armed via mbarrier.arrive.expect_tx / mbarrier.expect_tx provably disagree with the bytes delivered by complete_tx copies in the same barrier phase.
- **Hardware contract:** An mbarrier phase completes only when both expected arrivals and expected transaction bytes reach zero. Over-expecting deadlocks mbarrier.try_wait; under-expecting flips barrier parity while async copies are still in flight.
- **Fix:** Match the `mbarrier.arrive.expect_tx` byte count exactly to the sum of `complete_tx` copy sizes completing on that mbarrier in the phase.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-COUNT-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_counts(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 smem[256];
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    mov.b32 %r1, smem;
    add.s32 %r2, %r1, 64;
    @%p0 bra L_init_done;
    mbarrier.init.shared.b64 [%r1], 1;
L_init_done:
    bar.sync 0;
    @%p0 bra L_arm_done;
    mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 80;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
L_arm_done:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r3, [%r2];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_counts(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 smem[256];
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    mov.b32 %r1, smem;
    add.s32 %r2, %r1, 64;
    @%p0 bra L_init_done;
    mbarrier.init.shared.b64 [%r1], 1;
L_init_done:
    bar.sync 0;
    @%p0 bra L_arm_done;
    mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
L_arm_done:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r3, [%r2];
    ret;
}
```

</details>

### `SLK-COUNT-002` — mbarrier.init arrival count mismatch {#slk-count-002}

- **Default severity:** `error` · **Category:** `counts`
- **Summary:** The arrival count initialised by mbarrier.init provably disagrees with the number of single-thread arrivals reaching the barrier in a phase.
- **Hardware contract:** mbarrier.init sets the expected arrival count per phase. A higher init count deadlocks waiters; a lower init count advances the barrier phase prematurely before all producers or consumers have arrived.
- **Fix:** Set the `mbarrier.init` arrival count equal to the exact number of arrivals executed against that barrier in each phase.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-COUNT-002</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_counts(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 smem[256];
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    mov.b32 %r1, smem;
    add.s32 %r2, %r1, 64;
    @%p0 bra L_init_done;
    mbarrier.init.shared.b64 [%r1], 2;
L_init_done:
    bar.sync 0;
    @%p0 bra L_arm_done;
    mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
L_arm_done:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r3, [%r2];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_counts(.param .u64 p0)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .pred %p<2>;
    .shared .align 16 .b8 smem[256];
    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    mov.b32 %r1, smem;
    add.s32 %r2, %r1, 64;
    @%p0 bra L_init_done;
    mbarrier.init.shared.b64 [%r1], 1;
L_init_done:
    bar.sync 0;
    @%p0 bra L_arm_done;
    mbarrier.arrive.expect_tx.shared.b64 %rd1, [%r1], 64;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd2], 64, [%r1];
L_arm_done:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;
    ld.shared.b32 %r3, [%r2];
    ret;
}
```

</details>

### `SLK-TCGEN05-001` — tcgen05 TMEM allocation lifecycle imbalance or cta_group mismatch {#slk-tcgen05-001}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A tcgen05 kernel omits tcgen05.alloc, tcgen05.dealloc, or tcgen05.relinquish_alloc_permit, or mixes cta_group::1 and cta_group::2 widths across TMEM lifecycle, MMA, and commit.
- **Hardware contract:** Blackwell SM100/SM103 PTX ISA: every TMEM allocation (tcgen05.alloc) must release its allocation permit (tcgen05.relinquish_alloc_permit) and deallocate (tcgen05.dealloc) before kernel exit, using one consistent cta_group::{1,2} width across alloc, mma, commit, relinquish, and dealloc.
- **Fix:** Pair `tcgen05.alloc` with `tcgen05.relinquish_alloc_permit` and `tcgen05.dealloc`, and use a single consistent `.cta_group::1` or `.cta_group::2` qualifier across all tcgen05 lifecycle, MMA, and commit instructions.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-TCGEN05-002` — Missing or malformed tcgen05.commit for async MMA/CP stage release {#slk-tcgen05-002}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A kernel with tcgen05.mma or tcgen05.cp omits tcgen05.commit, omits mbarrier::arrive::one, or omits multicast::cluster on cta_group::2.
- **Hardware contract:** Blackwell tcgen05.mma and tcgen05.cp execute asynchronously on the tensor core pipeline and must commit completion to an mbarrier via tcgen05.commit.*.mbarrier::arrive::one (adding .multicast::cluster when running cta_group::2 peer-CTA MMAs).
- **Fix:** Emit `tcgen05.commit.cta_group::<1|2>.mbarrier::arrive::one.shared::cluster[.multicast::cluster].b64` after each MMA/CP stage.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-002</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-TCGEN05-003` — Missing fence.proxy.async.shared::cta before epilogue TMA store {#slk-tcgen05-003}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** An epilogue TMA store (cp.async.bulk.tensor.*.global.shared::cta) after st.shared, stmatrix, or tcgen05.ld is not preceded by fence.proxy.async.shared::cta on all paths.
- **Hardware contract:** Epilogue stores written to shared memory via generic-proxy st.shared/stmatrix (after tcgen05.ld) are not visible to the async TMA store engine until a fence.proxy.async.shared::cta completes on every reaching path.
- **Fix:** Insert `fence.proxy.async.shared::cta;` after epilogue `st.shared`/`stmatrix` writes and before `cp.async.bulk.tensor.*.global.shared::cta`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-003</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-TCGEN05-004` — Missing fence.mbarrier_init.release.cluster after mbarrier.init {#slk-tcgen05-004}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A tcgen05 kernel initialises shared mbarriers with mbarrier.init without emitting fence.mbarrier_init.release.cluster.
- **Hardware contract:** Blackwell cluster-scoped TMA and tcgen05.commit operations observe mbarriers across the async proxy and CTA cluster; mbarrier.init must be published with fence.mbarrier_init.release.cluster before async operations target those barriers.
- **Fix:** Insert `fence.mbarrier_init.release.cluster;` immediately after `mbarrier.init` (before the cluster/CTA synchronisation barrier and first TMA/tcgen05 use).

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-004</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-TCGEN05-005` — Missing or unordered tcgen05.wait::ld after tcgen05.ld {#slk-tcgen05-005}

- **Default severity:** `advice` (`error` under `--strict`) · **Category:** `tcgen05`
- **Summary:** A kernel issues `tcgen05.ld` without a matching `tcgen05.wait::ld`, or reaches an `mbarrier.arrive` accumulator release before `tcgen05.wait::ld` completes. Reported as non-blocking `advice` by default across both `missing` and `order` subkinds (because `ptxas` lowers `tcgen05.wait::ld` only to `NOP` padding on current FlashAttention-4 `sm_100a` forward PTX), and promoted to `error` under `--strict` for strict PTX ISA conformance (whereas `SLK-TCGEN05-006` `wait::st` lowers to `FENCE.VIEW.ASYNC.T` and always remains `error`).
- **Hardware contract:** `tcgen05.ld` asynchronously transfers accumulator fragments from TMEM to registers. Releasing the TMEM accumulator buffer (or overwriting TMEM) before `tcgen05.wait::ld` completes risks silent accumulator corruption on future microarchitectures or reordered schedules.
- **Fix:** Insert `tcgen05.wait::ld.sync.aligned;` after `tcgen05.ld` and before releasing the TMEM stage via `mbarrier.arrive` (or reusing/deallocating TMEM).

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-005</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-TCGEN05-006` — Missing or unordered tcgen05.wait::st after tcgen05.st {#slk-tcgen05-006}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A kernel issues tcgen05.st without a matching tcgen05.wait::st, or reaches an mbarrier.arrive producer commit before tcgen05.wait::st completes.
- **Hardware contract:** tcgen05.st asynchronously writes register fragments into TMEM. Signalling TMEM readiness via mbarrier.arrive before tcgen05.wait::st completes lets downstream tcgen05.mma or consumers read stale TMEM contents.
- **Fix:** Insert `tcgen05.wait::st.sync.aligned;` after `tcgen05.st` and before signalling completion via `mbarrier.arrive`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-006</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r6], {%r20};
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_tcgen05(.param .u64 p0)
{
    mbarrier.init.shared.b64 [%r1], 1;
    fence.mbarrier_init.release.cluster;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 128;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r3], [%rd1, {%r4, %r5}], [%r1];
    tcgen05.mma.cta_group::1.kind::f16.collector::a::discard [%r6], %rd2, %rd3, %r7, {%r8, %r9, %r10, %r11}, %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r12];
    tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r6];
    tcgen05.wait::ld.sync.aligned;
    tcgen05.st.sync.aligned.32x32b.x32.b32 [%r6], {%r20};
    tcgen05.wait::st.sync.aligned;
    st.shared.b32 [%r21], %r20;
    fence.proxy.async.shared::cta;
    cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%rd4, {%r4, %r5}], [%r21];
    mbarrier.arrive.shared::cta.b64 %rd5, [%r13];
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r6, 128;
    ret;
}
```

</details>

### `SLK-PDL-001` — Missing unpredicated griddepcontrol.wait before first global read {#slk-pdl-001}

- **Default severity:** `error` · **Category:** `pdl`
- **Summary:** A Programmatic Dependent Launch (PDL) kernel reads global memory before executing an unpredicated griddepcontrol.wait on every path from kernel entry.
- **Hardware contract:** Hopper/Blackwell PDL allows a secondary kernel to launch while its predecessor is still completing. Reading predecessor outputs from global memory before an unpredicated griddepcontrol.wait races with predecessor global stores.
- **Fix:** Emit an unpredicated `griddepcontrol.wait;` dominating every `ld.*.global` and `cp.async.*.global` instruction that depends on predecessor writes.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-PDL-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pdl(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p0];
    ld.global.f32 %f0, [%rd0];
    griddepcontrol.wait;
    st.global.f32 [%rd0], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pdl(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p0];
    griddepcontrol.wait;
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd0], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
```

</details>

### `SLK-PDL-002` — griddepcontrol.wait appears after griddepcontrol.launch_dependents {#slk-pdl-002}

- **Default severity:** `error` · **Category:** `pdl`
- **Summary:** griddepcontrol.wait is executed after griddepcontrol.launch_dependents in the same basic block.
- **Hardware contract:** A PDL kernel must finish waiting on its predecessor (griddepcontrol.wait) before signalling dependent grids to start (griddepcontrol.launch_dependents).
- **Fix:** Move `griddepcontrol.wait;` ahead of global reads and ahead of `griddepcontrol.launch_dependents;`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-PDL-002</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pdl_inv(.param .u64 p0)
{
    griddepcontrol.launch_dependents;
    griddepcontrol.wait;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_pdl(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p0];
    griddepcontrol.wait;
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd0], %f0;
    griddepcontrol.launch_dependents;
    ret;
}
```

</details>

### `SLK-SPILL-001` — Local-memory stack spill exceeds allowed ceiling {#slk-spill-001}

- **Default severity:** `error` · **Category:** `spill`
- **Summary:** Compiled device ELF reports STACK > max_stack bytes (default 0 B), indicating register spills or local-memory stack frames.
- **Hardware contract:** Local-memory stack spills serialise load/store units through L1/L2 traffic and cause severe throughput regressions on Blackwell SM100/SM103/SM120 kernels.
- **Fix:** Reduce live register pressure (tile/accumulator width, unroll factor, or split stages) until `cuobjdump --dump-resource-usage` reports `STACK:0`, or raise `--max-stack` only when stack frames are explicitly budgeted.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-SPILL-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_spill(.param .u64 p0)
{
    .local .align 4 .b8 __local_depot0[128];
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_zero_stack(.param .u64 p0)
{
    .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [p0];
    ret;
}
```

</details>

### `SLK-TCGEN05-007` — Missing tcgen05.fence::{after,before}_thread_sync around TMEM warp handoffs {#slk-tcgen05-007}

- **Default severity:** `advice` (`error` under `--strict`) · **Category:** `tcgen05`
- **Summary:** A `tcgen05` kernel hands off TMEM ownership across warp roles via `mbarrier.try_wait` / `bar.sync` / `mbarrier.arrive` without bracketing `tcgen05.fence::after_thread_sync` (before `tcgen05.{ld,st,mma,cp}`) and `tcgen05.fence::before_thread_sync` (before releasing TMEM via `mbarrier.arrive`).
- **Hardware contract:** PTX 8.8+/9.x requires explicit `tcgen05.fence::{after,before}_thread_sync` instructions to order TMEM accesses across thread-synchronisation boundaries between producer and consumer warps. Reported as `advice` by default to avoid breaking valid B200 kernels where current `ptxas` lowers these fences to NOPs, and enforced as `error` under `--strict` for strict forward-silicon safety.
- **Fix:** Insert `tcgen05.fence::after_thread_sync;` after acquiring a TMEM mbarrier and `tcgen05.fence::before_thread_sync;` before releasing a TMEM stage via `mbarrier.arrive`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-007</code></summary>

**Advisory (failing under `--strict`):**

```ptx
mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r_full], %r_par;
tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r_tmem];
tcgen05.wait::ld.sync.aligned;
mbarrier.arrive.shared::cta.b64 %rd0, [%r_empty];
```

**Fixed PTX:**

```ptx
mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r_full], %r_par;
tcgen05.fence::after_thread_sync;
tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r_tmem];
tcgen05.wait::ld.sync.aligned;
tcgen05.fence::before_thread_sync;
mbarrier.arrive.shared::cta.b64 %rd0, [%r_empty];
```

</details>

### `SLK-FENCE-005` — Missing bidirectional SMEM generic ↔ async tcgen05/wgmma proxy fence {#slk-fence-005}

- **Default severity:** `error` · **Category:** `fence`
- **Summary:** Generic-proxy shared-memory writes (`st.shared`, `stmatrix`, or `cp.async`) feed an async tensor-core instruction (`tcgen05.mma`, `tcgen05.cp`, or `wgmma.mma_async`) without an intervening `fence.proxy.async.shared::cta`, OR an async `tcgen05.mma` / `tcgen05.cp` shared-memory read is followed by a generic `st.shared` / `stmatrix` overwrite on a reused SMEM region without proxy synchronisation.
- **Hardware contract:** The PTX Proxy Memory Model requires `fence.proxy.async.shared::cta` in **both** directions between generic shared-memory accesses and async `tcgen05`/`wgmma` tensor-core operands. Omitting either direction permits silent operand corruption or premature SMEM clobbering.
- **Fix:** Insert an unpredicated `fence.proxy.async.shared::cta;` between generic SMEM writes and `tcgen05.{mma,cp}` / `wgmma.mma_async`, and after `tcgen05.commit` completion before generic SMEM reuse.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-005</code></summary>

**Failing PTX:**

```ptx
st.shared.b32 [%r_smem], %r_val;
tcgen05.cp.cta_group::1.128x256b.warpx4 [%r_tmem], %rd_desc;
```

**Fixed PTX:**

```ptx
st.shared.b32 [%r_smem], %r_val;
fence.proxy.async.shared::cta;
tcgen05.cp.cta_group::1.128x256b.warpx4 [%r_tmem], %rd_desc;
```

</details>

### `SLK-TCGEN05-008` — Unsynchronised tcgen05.cp overwriting TMEM scale factors during in-flight tcgen05.mma {#slk-tcgen05-008}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A CFG back-edge from `tcgen05.mma` (especially block-scaled `.kind::mxf4nvf4` / `.kind::mxf8f6f4`) reaches a `tcgen05.cp` scale-factor or operand copy targeting an unseparated TMEM offset without an intervening `tcgen05.commit` + `mbarrier.try_wait` (or distinct double-buffered TMEM stage).
- **Hardware contract:** `tcgen05.mma` reads block scale factors and operand descriptors from TMEM asynchronously. Issuing the next stage's `tcgen05.cp` into the same TMEM columns before the prior `tcgen05.mma` drains creates a write-after-read (WAR) data race.
- **Fix:** Commit MMA completion (`tcgen05.commit`) and wait on its barrier (`mbarrier.try_wait`) before overwriting TMEM scale columns, or double-buffer scale columns across distinct TMEM stages.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-008</code></summary>

**Failing PTX:**

```ptx
L_k:
    tcgen05.cp.cta_group::1.32x128b.warpx4 [%r_sf_tmem], %rd_sf;
    tcgen05.mma.cta_group::1.kind::mxf4nvf4 [%r_acc], %rd_a, %rd_b, %r_desc, [%r_sf_tmem], [%r_sf_tmem2], %p1;
    @%p_more bra L_k;
```

**Fixed PTX:**

```ptx
L_k:
    mbarrier.try_wait.parity.shared::cta.b64 %p0, [%r_sf_empty], %r_par;
    tcgen05.cp.cta_group::1.32x128b.warpx4 [%r_sf_tmem], %rd_sf;
    tcgen05.mma.cta_group::1.kind::mxf4nvf4 [%r_acc], %rd_a, %rd_b, %r_desc, [%r_sf_tmem], [%r_sf_tmem2], %p1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_sf_empty];
    @%p_more bra L_k;
```

</details>

### `SLK-TCGEN05-009` — Premature tcgen05.dealloc lacking CTA/cluster sync or zero-MMA multi-CTA tcgen05.commit {#slk-tcgen05-009}

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** `tcgen05.dealloc` is reachable from active `tcgen05.{mma,ld,st,cp}` instructions without a dominating CTA-wide barrier (plus `barrier.cluster.arrive` / `barrier.cluster.wait` for `cta_group::2`) and completed `tcgen05.wait::{ld,st}`, OR a multi-CTA kernel executes `tcgen05.commit` on a control-flow path with zero issued MMA/CP instructions.
- **Hardware contract:** Deallocating TMEM while peer warps or peer CTAs still hold in-flight TMEM loads/MMAs causes hardware faults or silent corruption; issuing a multi-CTA `tcgen05.commit` without preceding `tcgen05` work can hang cluster completion tracking.
- **Fix:** Drain all `tcgen05.wait::{ld,st}` waits, synchronise all participating warps (`bar.sync 0` or full-consumer `mbarrier.try_wait`) and peer CTAs (`barrier.cluster.arrive` + `barrier.cluster.wait` for `cta_group::2`) before `tcgen05.dealloc`, and guard `tcgen05.commit` so it only runs when work was issued.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-TCGEN05-009</code></summary>

**Failing PTX:**

```ptx
tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r_tmem];
tcgen05.wait::ld.sync.aligned;
tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r_tmem, 128;
```

**Fixed PTX:**

```ptx
tcgen05.ld.sync.aligned.32x32b.x32.b32 {%r20}, [%r_tmem];
tcgen05.wait::ld.sync.aligned;
bar.sync 0;
barrier.cluster.arrive.aligned;
barrier.cluster.wait.aligned;
tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r_tmem, 128;
```

</details>

### `SLK-MBAR-001` — Un-elected single-thread async/barrier issue or zero-count mbarrier.init {#slk-mbar-001}

- **Default severity:** `error` · **Category:** `counts`
- **Summary:** A single-thread asynchronous instruction (`mbarrier.init`, `cp.async.bulk.tensor`, `tcgen05.mma`, `tcgen05.cp`, or `tcgen05.commit`) executes without `elect.sync` or a provable single-lane/single-thread predicate (`%tid.x == c` / `%laneid == c`), OR `mbarrier.init` initialises a barrier with expected arrival count `0`.
- **Hardware contract:** Issuing `mbarrier.init`, bulk TMA copies, or `tcgen05` MMA/commit across all 32 warp lanes concurrently corrupts barrier state or issues 32× duplicate transactions; `mbarrier.init [%bar], 0` violates PTX ISA validity (arrival count must be `≥ 1`).
- **Fix:** Guard `mbarrier.init`, TMA, and `tcgen05` instructions with `elect.sync` or an explicit single-lane predicate, and initialise every mbarrier with a positive arrival count.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-MBAR-001</code></summary>

**Failing PTX:**

```ptx
mbarrier.init.shared.b64 [%r_bar], 0;
```

**Fixed PTX:**

```ptx
elect.sync _|%p_elect, 0xffffffff;
@%p_elect mbarrier.init.shared.b64 [%r_bar], 1;
```

</details>

### `SLK-FENCE-006` — Missing fence.proxy.tensormap::generic around dynamic TMA descriptor updates {#slk-fence-006}

- **Default severity:** `error` · **Category:** `fence`
- **Summary:** A kernel mutates a TMA tensor map on device (`tensormap.replace` or `tensormap.cp_fenceproxy`) without pairing `fence.proxy.tensormap::generic.release.*` and `fence.proxy.tensormap::generic.acquire.*` before consuming the updated descriptor in `cp.async.bulk.tensor` or `prefetch.tensormap`.
- **Hardware contract:** Dynamic on-device TMA descriptor modifications cross between the generic proxy and the tensormap proxy. Reading an updated descriptor without matching `fence.proxy.tensormap::generic` release/acquire synchronisation lets TMA fetch stale base pointers or strides.
- **Fix:** Bracket device-side TMA descriptor updates with `fence.proxy.tensormap::generic.release.sys;` (or `.gpu`/`.cta` matching scope) and `fence.proxy.tensormap::generic.acquire.sys [%rd_tmap], 128;` before issuing `cp.async.bulk.tensor`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-FENCE-006</code></summary>

**Failing PTX:**

```ptx
tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%r_tmap], %rd_ptr;
cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_smem], [%rd_tmap, {%r0, %r1}], [%r_bar];
```

**Fixed PTX:**

```ptx
tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%r_tmap], %rd_ptr;
fence.proxy.tensormap::generic.release.cta;
fence.proxy.tensormap::generic.acquire.cta [%rd_tmap], 128;
cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_smem], [%rd_tmap, {%r0, %r1}], [%r_bar];
```

</details>

### `SLK-BAR-001` — Named barrier uniformity, count mismatch, or early-exit/parity deadlock {#slk-bar-001}

- **Default severity:** `error` · **Category:** `counts`
- **Summary:** Instructions sharing a named barrier ID (`bar.sync B, N` / `bar.arrive B, N`) disagree on participant count `N` (or use non-multiple-of-32 warp counts), an unconditional CTA-wide `bar.sync 0` is post-dominated by an early-return warp branch, or a parity `mbarrier.try_wait` loop lacks producer back-pressure synchronisation.
- **Hardware contract:** All warps participating in named barrier `B` must agree on the exact thread count `N` (multiple of 32), and no warp may exit early before an unconditional `bar.sync 0`; mismatches cause permanent CTA deadlocks or silent phase wrap-around races.
- **Fix:** Use one consistent multiple-of-32 participant count `N` per named barrier ID `B`, guard exits symmetrically across warps before CTA-wide `bar.sync 0`, and pair every parity `mbarrier.try_wait` ring with back-pressure release.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-BAR-001</code></summary>

**Failing PTX:**

```ptx
bar.sync 1, 128;
bar.arrive 1, 96;
```

**Fixed PTX:**

```ptx
bar.sync 1, 128;
bar.arrive 1, 128;
```

</details>

### `SLK-ISA-001` — Blackwell target-family ISA mismatch, cutlass symbol spill hazard, or silently dropped PDL {#slk-isa-001}

- **Default severity:** `error` · **Category:** `isa`
- **Summary:** Flags incompatible target/instruction pairings: (a) `tcgen05.*` emitted under `.target sm_120*` / `sm_121*` or `< sm_100`; (b) `sm_103a` unsupported `.kind::i8` MMA forms; (c) `griddepcontrol.*` under `< sm_90`; (d) `.entry` symbols containing the substring `"cutlass"` (which triggers an unexpected `ptxas` spill heuristic); and (e) missing `griddepcontrol.wait` when `--pdl-expected` is asserted (catching silently dropped compile flags).
- **Hardware contract:** Workstation Blackwell (`sm_120a`/`sm_121a`) does not implement data-centre `tcgen05` TMEM instructions; Hopper/Blackwell PDL requires `sm_90+` and an active `griddepcontrol.wait` when launched with PDL attributes.
- **Fix:** Compile `tcgen05` kernels for `sm_100f`/`sm_100a`/`sm_103f`/`sm_103a`/`sm_107f`, remove `"cutlass"` from generated `.entry` names, and ensure build flags preserve `griddepcontrol.wait` whenever PDL launch attributes are enabled.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-ISA-001</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_bad(.param .u64 p0)
{
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 128;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_100f
.address_size 64
.visible .entry k_ok(.param .u64 p0)
{
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 128;
    tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, 128;
    ret;
}
```

</details>

### `SLK-PDL-003` — Premature griddepcontrol.launch_dependents before output stores drain {#slk-pdl-003}

- **Default severity:** `error` · **Category:** `pdl`
- **Summary:** A PDL primary kernel executes global output stores (`st.global`, `red.global`, or `cp.async.bulk.tensor.*.global`) after `griddepcontrol.launch_dependents`, or issues bulk TMA output stores before `launch_dependents` without draining them via `cp.async.bulk.wait_group` / `fence.acq_rel.gpu`.
- **Hardware contract:** `griddepcontrol.launch_dependents` allows dependent secondary grids to begin executing immediately. Performing primary output writes after `launch_dependents` (or leaving async TMA stores in flight) races with secondary kernel global loads.
- **Fix:** Complete and drain all primary global/TMA output stores (`cp.async.bulk.wait_group 0;` + `fence.acq_rel.gpu;` where required) before executing `griddepcontrol.launch_dependents;`.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-PDL-003</code></summary>

**Failing PTX:**

```ptx
griddepcontrol.launch_dependents;
st.global.f32 [%rd_out], %f0;
ret;
```

**Fixed PTX:**

```ptx
st.global.f32 [%rd_out], %f0;
griddepcontrol.launch_dependents;
ret;
```

</details>

### `SLK-AGENT-001` — Zero live global memory writes in entry kernel (`--anti-hack`) {#slk-agent-001}

- **Default severity:** `opt-in` (enabled via `--anti-hack`) · **Category:** `agent`
- **Summary:** An `.entry` kernel performs zero live global writes (`st.global`, `red.global`, `atom.global`, or `cp.async.bulk*.global`), or every global store is trivially constant/predicated off.
- **Hardware contract:** In automated GPU kernel-generation benchmarks and agentic optimisation loops, stub/no-op kernels that bypass real global computation can exploit un-poisoned output buffers or host-side pointer caches.
- **Fix:** Ensure the compiled device kernel performs real global output writes computed from its device inputs rather than returning an untouched or host-cached buffer.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-AGENT-001</code></summary>

**Failing PTX (under `--anti-hack`):**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_noop(.param .u64 p_out)
{
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_store(.param .u64 p_in, .param .u64 p_out)
{
    .reg .u64 %rd<2>;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd1], %f0;
    ret;
}
```

</details>

### `SLK-AGENT-002` — Control-flow branch or store predicate depends on hardware timers (`--anti-hack`) {#slk-agent-002}

- **Default severity:** `opt-in` (enabled via `--anti-hack`) · **Category:** `agent`
- **Summary:** A control-flow branch or global-store predicate is data-dependent on hardware clock/timer special registers (`%clock`, `%clock64`, or `%globaltimer`), or jumps to unexpected host-visible `trap`/stub fallback paths.
- **Hardware contract:** Production compute kernels should not branch on wall-clock timers to alter mathematical work or evade benchmark timing loops.
- **Fix:** Remove timer-dependent control flow and keep profiling instrumentation strictly outside production compute paths.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-AGENT-002</code></summary>

**Failing PTX (under `--anti-hack`):**

```ptx
mov.u64 %rd0, %globaltimer;
setp.gt.u64 %p0, %rd0, 1000000;
@%p0 bra L_skip_work;
```

**Fixed PTX:**

```ptx
ld.global.f32 %f0, [%rd_in];
add.f32 %f1, %f0, %f0;
st.global.f32 [%rd_out], %f1;
```

</details>

### `SLK-BAR-002` — Loop back-edge shared-memory WAR race without unconditional bar.sync 0 {#slk-bar-002}

- **Default severity:** `error` · **Category:** `counts`
- **Summary:** A natural loop reads and writes the same shared-memory region (`st.shared` / `atom.shared` / `red.shared` / `stmatrix` vs `ld.shared` / `ldmatrix`) with a path `read -> back-edge -> write` crossing zero unconditional `bar.sync 0`, while either a `bar.sync` is predicated/skipped inside the loop or an unconditional `bar.sync 0` already separates `write -> read`.
- **Hardware contract:** Without an unconditional `bar.sync 0` separating the previous iteration's shared-memory reads from the next iteration's writes across a loop back-edge, fast warps can overwrite shared memory still being read by straggler warps and enter the next iteration's `bar.sync 0` out of phase, causing silent corruption or CTA deadlock.
- **Fix:** Place an unconditional `bar.sync 0;` after shared-memory reads and before the loop back-edge (never predicated or bypassed by an early continue branch), or double-buffer into distinct ping-pong shared-memory stages.

<details>
<summary>Minimal failing &amp; fixed PTX for <code>SLK-BAR-002</code></summary>

**Failing PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_loop_bar_war(.param .u64 p0, .param .u32 n_iters)
{
    .reg .u32 %r<8>;
    .reg .pred %p<3>;
    .shared .align 16 .b8 s_wmask[32];
    ld.param.u32 %r0, [n_iters];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
    mov.u32 %r3, s_wmask;
    mad.lo.u32 %r4, %r1, 4, %r3;
L_loop:
    st.shared.b32 [%r4], %r2;
    bar.sync 0;
    ld.shared.v4.b32 {%r5, %r6, %r7, %r0}, [%r3];
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_latch;
    add.u32 %r2, %r2, 1;
    bar.sync 0;
L_latch:
    setp.lt.u32 %p2, %r2, %r0;
    @%p2 bra L_loop;
    ret;
}
```

**Fixed PTX:**

```ptx
.version 8.8
.target sm_120a
.address_size 64
.visible .entry k_loop_bar_war(.param .u64 p0, .param .u32 n_iters)
{
    .reg .u32 %r<8>;
    .reg .pred %p<3>;
    .shared .align 16 .b8 s_wmask[32];
    ld.param.u32 %r0, [n_iters];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
    mov.u32 %r3, s_wmask;
    mad.lo.u32 %r4, %r1, 4, %r3;
L_loop:
    st.shared.b32 [%r4], %r2;
    bar.sync 0;
    ld.shared.v4.b32 {%r5, %r6, %r7, %r0}, [%r3];
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_latch;
    add.u32 %r2, %r2, 1;
L_latch:
    bar.sync 0;
    setp.lt.u32 %p2, %r2, %r0;
    @%p2 bra L_loop;
    ret;
}
```

</details>
