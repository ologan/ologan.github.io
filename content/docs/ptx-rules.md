---
title: "Blackwell PTX Rule Book"
description: "Complete 15-rule catalogue for sleek-ptx static synchronisation, tcgen05 TMEM lifecycle, PDL ordering, and zero-spill checks — with failing/fixed PTX examples and GitHub Actions SARIF CI setup."
weight: 31
---

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 · stdlib only · GitHub SARIF 2.1.0" >}}</div>

`sleek-ptx` enforces **15 static rules** across proxy memory fences, `cp.async` / `mbarrier` transaction counts, Blackwell datacentre `tcgen05` tensor-memory lifecycles, Programmatic Dependent Launch (`griddepcontrol`), and local-memory register spills. Every rule carries a stable `SLK-*` identifier, a hardware contract, a minimal failing PTX snippet, and a verified fix.

## Drop-In GitHub Actions CI Gate (SARIF Inline PR Annotations)

Run `sleek-ptx check` in CI to combine fence lint, PDL verification, `STACK <= 0 B` spill checks, and optional fingerprint lockfile drift detection in one command, emitting OASIS **SARIF 2.1.0** for inline pull-request annotations:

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
          paths: "build/*.ptx"
          max-stack: "0"
          upload-sarif: "true"
```

> **Empirical 15-rule corpus audit (zero GPU):** Running `SLEEK_DSL_BLOCK=torch python scripts/run_ptx_corpus_audit.py --check` verifies all `15/15` rules across `43` unique clean PTX kernels (+ `2` active PDL true-negative controls and `1` zero-stack cubin) and `25` real/planted fault cases: **`TN = 44, FP = 0, TP = 25, FN = 0` (`Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`)** at **`25.8 kernels/s`** with valid OASIS SARIF 2.1.0 output.

> **Advice vs. `--strict`:** Rules marked `advice` (such as `SLK-FENCE-002` warp-sync hygiene, or conservative CFG ordering warnings on `SLK-TCGEN05-005` under `severity_mode="ci"`) appear as non-blocking notes by default so external hand-written kernels like FlashAttention pass cleanly without false alarms. Pass `--strict` to promote every advisory finding to a CI failure.

## Rule Summary Table

| Rule ID | Severity | Category | Title |
|---|---|---|---|
| [`SLK-FENCE-001`](#slk-fence-001) | `error` | `fence` | Missing fence.proxy.async before shared-memory stage release or refill |
| [`SLK-FENCE-002`](#slk-fence-002) | `advice` | `fence` | Missing bar.warp.sync between fence.proxy.async and stage release |
| [`SLK-FENCE-003`](#slk-fence-003) | `error` | `fence` | Unordered plain cp.async or 1-D cp.async.bulk tile lifecycle |
| [`SLK-FENCE-004`](#slk-fence-004) | `error` | `fence` | No stage release recognised for refilled mbarrier |
| [`SLK-COUNT-001`](#slk-count-001) | `error` | `counts` | mbarrier expect_tx byte count mismatch |
| [`SLK-COUNT-002`](#slk-count-002) | `error` | `counts` | mbarrier.init arrival count mismatch |
| [`SLK-TCGEN05-001`](#slk-tcgen05-001) | `error` | <code style="white-space:nowrap">tcgen05</code> | tcgen05 TMEM allocation lifecycle imbalance or cta_group mismatch |
| [`SLK-TCGEN05-002`](#slk-tcgen05-002) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing or malformed tcgen05.commit for async MMA/CP stage release |
| [`SLK-TCGEN05-003`](#slk-tcgen05-003) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing fence.proxy.async.shared::cta before epilogue TMA store |
| [`SLK-TCGEN05-004`](#slk-tcgen05-004) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing fence.mbarrier_init.release.cluster after mbarrier.init |
| [`SLK-TCGEN05-005`](#slk-tcgen05-005) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing or unordered tcgen05.wait::ld after tcgen05.ld |
| [`SLK-TCGEN05-006`](#slk-tcgen05-006) | `error` | <code style="white-space:nowrap">tcgen05</code> | Missing or unordered tcgen05.wait::st after tcgen05.st |
| [`SLK-PDL-001`](#slk-pdl-001) | `error` | `pdl` | Missing unpredicated griddepcontrol.wait before first global read |
| [`SLK-PDL-002`](#slk-pdl-002) | `error` | `pdl` | griddepcontrol.wait appears after griddepcontrol.launch_dependents |
| [`SLK-SPILL-001`](#slk-spill-001) | `error` | `spill` | Local-memory stack spill exceeds allowed ceiling |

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

- **Default severity:** `error` · **Category:** `tcgen05`
- **Summary:** A kernel issues tcgen05.ld without a matching tcgen05.wait::ld, or reaches an mbarrier.arrive accumulator release before tcgen05.wait::ld completes.
- **Hardware contract:** tcgen05.ld asynchronously transfers accumulator fragments from TMEM to registers. Releasing the TMEM accumulator buffer (or overwriting TMEM) before tcgen05.wait::ld completes causes silent accumulator corruption.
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
