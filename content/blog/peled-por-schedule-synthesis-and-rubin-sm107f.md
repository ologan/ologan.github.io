---
title: "When Fewer Pipeline Stages Run 1.64× Faster: Peled-POR Schedule Synthesis, 2-CTA Blackwell Kernels, and Vera Rubin"
slug: "peled-por-schedule-synthesis-and-rubin-sm107f"
date: 2026-12-22T09:10:00+01:00
draft: false
wave: 6
description: "Why cutting FP8 FlashAttention-4 pipeline stages from 4 to 2 unlocks 2 CTAs per SM and runs 1.56×–1.64× faster on B200 and B300 with 0-bit parity, plus 2-CTA tcgen05 DeepSeek FP8 GEMMs (5.0× speedup), deterministic D=256 backward, Peled-POR schedule synthesis, and compile-only Vera Rubin sm_107f 576-column exclusive TMEM schedules."
tags: ["blackwell", "rubin", "supercompilation", "peled-por", "tcgen05", "fp8", "flashattention", "ptx-9-5"]
---
**Conventional GPU performance folklore has a tidy rule of thumb: add more asynchronous pipeline stages to hide memory latency. Yet when Sleek's offline formal schedule synthesiser (`sleek synthesize`) searched our Blackwell FP8 FlashAttention-4 design space on CPU, it proved the exact opposite.**

Cutting `kv_stages` in half (`4 → 2`) slashed shared memory from **`148.7 KiB` to `83.1 KiB`**, dropped the kernel underneath Blackwell's half-SM occupancy cliff, unlocked **two concurrent CTAs per SM**, and jumped live throughput by **`1.56×–1.64×`** — reaching **`556.2`/`798.4 TF/s`** on NVIDIA B200 and **`584.3`/`839.0 TF/s`** on NVIDIA B300 with **exact `0`-bit output identity** across every stage depth and across both cards.

That single result sits at the centre of two consecutive engineering rounds on Sleek's zero-PyTorch Blackwell stack: first building frontier 2-CTA {{< term "tcgen05" >}} FP8 blockwise GEMM/MoE, causal-safe FP8 FlashAttention-4 forward, and deterministic `D=256` attention backward kernels; then placing a formal {{< term "peled-por" >}} offline schedule synthesiser (`sleek.dsl.synthesize`) on top — verified live on air-gapped B200 and B300 silicon for **`$0.1219` on the first try (zero retries)**, and extended compile-only to **Vera Rubin** ({{< term "sm_107f" >}}) under `ptxas 13.5.79` and PTX 9.5:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.64&times;</div>
    <div class="metric-label">FP8 FA4 <code>kv_stages=4 &rarr; 2</code> (2 CTAs/SM)<br><code>556/798 TF/s</code> B200 &middot; <code>584/839 TF/s</code> B300</div>
  </div>
  <div class="metric">
    <div class="metric-val">5.02&times;</div>
    <div class="metric-label">2-CTA <code>tcgen05</code> FP8 blockwise vs <code>warp_mma</code><br><code>1,491 TF/s</code> dense &middot; <code>1,388 TF/s</code> MoE (B300)</div>
  </div>
  <div class="metric">
    <div class="metric-val">576 cols</div>
    <div class="metric-label">Vera Rubin <code>sm_107f</code> <code>.exclusive</code> TMEM<br><code>327 KiB</code> SMEM &middot; <code>0 B</code> spills &middot; compile-only</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.12</div>
    <div class="metric-label">Round 96 B200 + B300 synthesis spend<br><code>101</code> cubins + <code>6</code> <code>.so</code> &middot; 1st-try green</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The five acts</strong> &mdash; plain-English intuition, live B200/B300 silicon receipts, and compile-only Rubin findings:</p>
  <ol>
    <li><a href="#act1-why-hand-tuning-breaks">Act 1 &middot; Why hand-tuning warp-specialised Blackwell kernels breaks down</a></li>
    <li><a href="#act2-frontier-2cta-baseline">Act 2 &middot; Frontier 2-CTA <code>tcgen05</code> kernels before synthesis &mdash; Round 95&rsquo;s baseline</a></li>
    <li><a href="#act3-peled-por-synthesis">Act 3 &middot; Inside Tier-2 Peled-POR schedule synthesis (<code>sleek.dsl.synthesize</code>) &amp; <code>[synthesised]</code> provenance</a></li>
    <li><a href="#act4-vera-rubin-sm107f">Act 4 &middot; Targeting Vera Rubin (<code>sm_107f</code>) before hardware exists (compile-only)</a></li>
    <li><a href="#act5-tradeoffs-and-receipt">Act 5 &middot; Honest trade-offs, exact Modal spend receipt &amp; local <code>$0.00</code> reproduction</a></li>
  </ol>
</nav>

---

## Act 1: Why Hand-Tuning Warp-Specialised Blackwell Kernels Breaks Down {#act1-why-hand-tuning-breaks}

{{< primer tone="slate" label="Concept · Warp-specialised pipelines, occupancy cliffs, and why brute-force search stalls" >}}
On data-centre Blackwell GPUs (B200 and B300), high-throughput kernels split each thread block (CTA) into dedicated warp roles: one warp drives the asynchronous **TMA** copy engine to stream tiles from HBM3e into shared memory, another warp feeds 5th-generation **tcgen05** Tensor Cores accumulating into dedicated **Tensor Memory (TMEM)**, and consumer warps run softmax, FP32 blockwise rescaling, and epilogue stores — all coordinated by shared-memory **mbarrier** parity rings.

Because every SM shares three hard ceilings simultaneously — **227 KiB** of shared memory, **512 columns** of TMEM, and a **65,536-register** CTA pool — nudging a single knob such as pipeline stage depth, accumulator depth, or `setmaxnreg` register split creates sharp step-function cliffs. Cross `113.5 KiB` of shared memory by even a few kilobytes and residency drops instantaneously from **2 CTAs/SM to 1 CTA/SM**, throwing away half your active warps. Meanwhile, brute-force GPU autotuning over naive parameter grids either burns cloud dollars compiling broken schedules or trips silent deadlocks, barrier-phase races, and `12 B` local-memory spills.
{{< /primer >}}

A human kernel engineer working on one schedule at a time naturally gravitates toward deep rings (`kv_stages=4` or `ab_stages=6`) because deeper rings look safer on paper. Once a hand-tuned pipeline finally passes numerical checks without hanging, almost nobody goes back to re-verify 20 alternative stage depths, register splits, and cluster geometries by hand — because one misplaced {{< term "mbarrier" >}} parity flip hangs the GPU, and one register-pressure cliff silently emits `LDL`/`STL` stack spills that erase the win.

In our [previous Blackwell engineering post](/blog/blackwell-serving-mla-fp8-multimem-and-ptx-ci/), we shipped Tier-1 proof-carrying e-graph algebraic supercompilation alongside a 15-rule static [Blackwell PTX Rule Book](/docs/ptx-rules/). The natural next layer is **Tier-2 schedule synthesis**: let the compiler enumerate legal warp-specialised schedules, prove deadlock-freedom and TMEM/SMEM race-freedom on CPU at `$0.00`, reject every single spilling or unfenced candidate before touching a GPU, and send only verified, deduplicated, zero-spill cubins to silicon in one short batched pass.

---

## Act 2: Frontier 2-CTA `tcgen05` Kernels Before Synthesis — Round 95's Baseline {#act2-frontier-2cta-baseline}

Before asking a synthesiser to search schedules, we first pushed three core Blackwell kernels to the frontier in pure {{< term "ptx" >}} 8.8 — compiled on CPU into portable {{< term "sm_100f" >}} cubins (zero PyTorch imported, `0 B` local-memory stack spills, `sleek-ptx` `fence_lint == "pass"`, unfenced controls failing lint) and verified live on both **NVIDIA B200** (`sm_100`) and **NVIDIA B300 SXM6 AC** (`sm_103`):

### 1. Native 2-CTA `tcgen05` DeepSeek `1×128 / 128×128` FP8 Blockwise GEMM (Dense & MoE)

Earlier, Sleek's DeepSeek-V3/R1 `1×128 × 128×128` FP8 blockwise GEMM ran on portable warp-level {{< term "mma.sync" >}}, hitting `271–282 TF/s` on B200/B300 (a solid baseline for [our zero-PyTorch DeepSeek-V3/R1 block](/blog/deepseek-v3-block-zero-pytorch-blackwell/), yet well below data-centre Blackwell's 5th-generation Tensor Core ceiling). In Round 95, we wired native **2-CTA cluster launches** into `crates/sleek-native` (`CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14`, `cluster: Option<[u32; 3]>` via `cuLaunchKernelEx`, monotonic high-water `FUNC_MAX_SMEM`, and non-sticky cluster probes; 45/45 Rust tests passing), promoted zero-PyTorch 2-D/3-D {{< term "tma" >}} tensor-map encoders into Layer-2 `sleek.ptx`, and emitted a pure-PTX 8.8 `.reqnctapercluster 2, 1, 1` `tcgen05.mma.cta_group::2.kind::f8f6f4` pipeline.

Every 2-CTA cluster computes a `256 × 128` output tile (`128 × 128` per CTA), decouples per-`K=128` FP32 scale promotion in four epilogue warps (`232` regs/thread) from the `40`-reg TMA/MMA producers, verifies deadlock-freedom with **uncapped Peled-POR (`1,826` states, `truncated=False`)**, and lowers straight into hardware `UTCQMMA.2CTA` SASS with **`0` `LDL`/`STL` spill instructions**. Across both dense and ragged MoE grouped GEMMs, throughput jumped **`4.88×–5.02×`** overnight:

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">2-CTA <code>tcgen05</code> DeepSeek FP8 Blockwise GEMM vs. <code>mma.sync</code> Warp-MMA (Round 95 Baseline)</div>
    <div class="visual-scale-note">TFLOPS (higher is better) &middot; portable <code>sm_100f</code> cubins &middot; <code>0 B</code> spills &middot; zero PyTorch</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; UTCQMMA.2CTA &middot; 0 B spills</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Dense 4096&sup3; (8192&times;4096&sup2;: 1,406.6 TF/s)</span><span class="mini-pair-gain">4.89&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">warp_mma</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:20.4%"></div></div><span class="bar-val">276.1 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">tcgen05</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,351.3 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">MoE Grouped E=8&times;512&times;4096&sup2;</span><span class="mini-pair-gain">4.88&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">warp_mma</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:20.5%"></div></div><span class="bar-val">265.2 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">tcgen05</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,295.1 TF/s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; bit-exact B200 == B300</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Dense 4096&sup3; (8192&times;4096&sup2;: 1,483.7 TF/s)</span><span class="mini-pair-gain">5.02&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">warp_mma</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:19.9%"></div></div><span class="bar-val">287.7 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">tcgen05</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,444.8 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">MoE Grouped E=8&times;512&times;4096&sup2;</span><span class="mini-pair-gain">4.92&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">warp_mma</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:20.3%"></div></div><span class="bar-val">275.6 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">tcgen05</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,357.1 TF/s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

Mutated-offset `CUDAGraph` replay passes bit-exactly on both B200 and B300, and `fp8_blockwise_gemm` / `fp8_blockwise_grouped_gemm` auto-dispatch to `tcgen05` on `sm_10x` while falling back transparently to `warp_mma` on desktop GeForce {{< term "sm_120a" >}}.

### 2. Verified FP8 (`E4M3`) FlashAttention-4 Forward & the Causal Scale-Leak Trap

Next, we emitted pure-PTX 8.8 FP8 (`E4M3`) FlashAttention-4 forward across `sm_120a`, `sm_100f`, and {{< term "sm_103f" >}} (`BM=128, BS=128, D ∈ {64, 128}`), backed by a hashed `SoftmaxOrder` with `p_round="e4m3"` and an exponent-exact `2^8 = 256.0` probability bias (`FP8_P_BIAS_LOG2 = 8.0`) so small attention probabilities keep full `E4M3` mantissa precision without subnormal underflow. All variants verify with uncapped Peled-POR (`890`/`897` states, `truncated=False`), `0 B` spills, `fence_lint == "pass"`, and a pure-NumPy float64 bound-mode oracle (`fp8_attention_oracle_f64`, LSE max-abs error `1e-6`–`2e-6`).

Along the way, we enforced a subtle correctness invariant that many FP8 attention implementations overlook:

{{< primer tone="sage" label="Safety Trap · Why shared FP8 V scales silently leak future tokens in causal attention" >}}
Suppose you quantise the value tensor `V` to FP8 `E4M3` using a single scale factor per tensor, per head, or per KV tile (`per_block`). Even if the attention kernel zeroes out every causal mask entry for keys `j > i`, the **scale factor `v_scale` itself was computed using the maximum magnitude across future tokens `j > i` in that same tensor or diagonal tile**.

Change a single future token's value vector and `v_scale` shifts, subtly re-quantising the past tokens inside the same block and altering earlier causal outputs. On live B200 and B300 silicon, our leak control measured a **`0.11719` max-abs causal output leak** from an unprotected shared `v_scale`.

Sleek refuses this silently unsafe configuration at compile time with **`E-ATTN-CAUSAL-SCALE-LEAK`**. To run causal FP8 attention safely, either pass `v_scale_granularity="per_channel"`, use `"per_block"` paired with **`bf16_diagonal_band=True`** (which computes the straddling causal diagonal tile in unquantised BF16 whilst keeping all strictly-past blocks in fast FP8 — proving **exact `0`-bit causal isolation** on live B200 and B300), or opt in explicitly with `allow_causal_scale_leak=True` (`OPT_CONTRACT('attn_fp8_shared_v_scale')`).
{{< /primer >}}

On Round 95's hand-picked `kv_stages=4` baseline (`4×32×4096×128`), FP8 FA4 forward ran at `356.0 TF/s` causal / `486.8 TF/s` bidirectional on B200 and `371.7 TF/s` causal / `511.4 TF/s` bidirectional on B300 (cross-card bit-exact digest `7999e21fc7465076`). Keep those four numbers in mind — Act 3 is about to blow right past them without touching a single line of math.

### 3. Deterministic `D=256` Attention Backward — Closing `LIMITS.md` §1.1 to 100%

Round 95's third track closed the final remaining gap in Sleek's attention compiler (`LIMITS.md` §1.1): full deterministic `D=256` attention backward on both `sm_120a` (`32×32×256`, `70 KiB` SMEM, `151` regs, `0 B` spills) and `sm_100f`/`sm_103f` (1-CTA `128×64×256`, exact `512/512` TMEM packing, `219 KiB` SMEM, `(32, 224, 224, 32)` `CTAPOOL`, 4-D hardware TMA bulk `dQ` reduction building on [Sleek's TMA reduce-store primitives](/blog/blackwell-splitk-tma-reduce-store/), uncapped Peled-POR `5,919` states, `0 B` spills, full `score_mod`/`score_bias`/`block_mask`/`softcap`/`alibi` + fused `dBias` support).

Best of all, determinism carries **zero speed penalty**: on `2×16×4×2048×256`, deterministic `D=256` backward hits **`285.7 TF/s` on B200** (vs. `285.4 TF/s` nondeterministic) and **`302.2 TF/s` on B300** (vs. `302.4 TF/s` nondeterministic) — matching nondeterministic throughput 100% while passing 5/5 variants (`err_dq ≤ 8.6e-4`, `err_dbias = 0.0`, bit-exact cross-card digest `0ac5369f2320d286`).

| Round 95 Baseline Benchmark<br><span class="th-unit">Portable `sm_100f` · `0 B` spills</span> | NVIDIA B200<br><span class="th-unit">`sm_100`</span> | NVIDIA B300<br><span class="th-unit">`sm_103`</span> | Cross-Card `B200 == B300` |
|---|---:|---:|---|
| **Dense `4096³` FP8 Blockwise** (`tcgen05` vs `warp_mma`) | **`1,351.3 TF/s`** (`4.89×`) | **`1,444.8 TF/s`** (`5.02×`) | Bit-exact (`e37582816b4c9554`) |
| **Dense `8192×4096²` FP8 Blockwise** | **`1,406.6 TF/s`** (`195.4 µs`) | **`1,483.7 TF/s`** (`185.3 µs`) | Pass (`max_abs=2e-6` FP32) |
| **MoE `E=8×512×4096²` Grouped FP8** (`tcgen05` vs `warp_mma`) | **`1,295.1 TF/s`** (`4.88×`) | **`1,357.1 TF/s`** (`4.92×`) | Bit-exact (`b004bc391ba487cf`) |
| **FP8 `E4M3` FA4 Fwd** (`4×32×4096×128`, `kv=4`, causal / bidir) | `356.0` / `486.8 TF/s` | `371.7` / `511.4 TF/s` | Bit-exact (`7999e21fc7465076`) |
| **Causal V-Scale Leak Control** vs. `bf16_diagonal_band=True` | `0.11719` → **`0`-bit isolated** | `0.11719` → **`0`-bit isolated** | Exact `0`-bit isolation |
| **Deterministic `D=256` Attn Bwd** (`2×16×4×2048×256`, det / nondet) | **`285.7`** vs `285.4 TF/s` | **`302.2`** vs `302.4 TF/s` | Bit-exact (`0ac5369f2320d286`) |

---

## Act 3: Inside Tier-2 Peled-POR Schedule Synthesis (`sleek.dsl.synthesize`) {#act3-peled-por-synthesis}

Once Round 95 established our clean, zero-spill kernel baselines, Round 96 built **Tier-2 schedule supercompilation** (`sleek.dsl._core.ws.synthesize` in pure stdlib, `sleek.dsl.synthesize` at Layer 2 with zero `numpy`/`torch` imports, and the `sleek synthesize` CLI).

{{< primer tone="clay" label="Concept · How Peled Partial-Order Reduction proves zero deadlocks on CPU at $0.00" >}}
Suppose a warp-specialised kernel coordinates 6 to 16 warps exchanging tiles over shared-memory **mbarrier** channels and TMEM slots. Exploring every arbitrary interleaving of independent warp steps blows up exponentially. Yet two local steps on disjoint warps — say, Warp 5 updating a TMA coordinate while Warp 0 rescales a softmax row — **commute**: running A then B lands in the exact same state as B then A.

**Peled Partial-Order Reduction (Peled-POR)** exploits that commutativity. At every state, Sleek's verifier computes a minimal *ample set* of transitions that preserves every reachable deadlock, barrier-phase mismatch, and unsynchronised TMEM/SMEM hazard. Because the reduced state graph is dramatically smaller, Sleek runs **uncapped explicit-state BFS (`stage_cap=None`, refusing any candidate with `truncated=True`)** on a plain laptop CPU in milliseconds — giving a mathematical proof of concurrency safety at `$0.00`, rather than hoping a 5-second GPU stress test happened to hit the worst scheduling order.
{{< /primer >}}

### The 4-Stage Offline Synthesis Funnel

Every built-in declarative schedule space (`gemm`, `attn_fwd`, `attn_bwd`, `blockwise_fp8`, `fp8_attn`) or catalogue program (`bf16_gemm`, `grouped_bf16_gemm`, and friends) passes through the same four-stage funnel:

1. **Stage 1 — Static Resource-Conservation Pruning (CPU, `$0.00`):** Enforces SMEM capacity, TMEM column limits, CTA thread limits, and `CTAPOOL` register conservation via `enumerate_reg_splits` (`65,536` registers across 8/16 warps, `64,512` across 12 warps) by construction. Impossible schedules die in microseconds.
2. **Stage 2 — Uncapped Peled-POR Verification & Roofline Pre-Ranking (CPU, `$0.00`):** Runs uncapped explicit-state BFS (`stage_cap=None`) over every surviving candidate's `Tcgen05Spec`, discarding any schedule that deadlocks, races on TMEM/SMEM, violates prologue/tail TMEM lifecycle rules, or truncates.
3. **Stage 3 — `ptxas` `0 B` Spill Gate, `sleek-ptx` Lint & `ptx_norm` Deduplication (CPU, `$0.00`):** Compiles top-k survivors on CPU (`CUDA_VISIBLE_DEVICES=""` — using isolated subprocesses for CuTeDSL programs so multi-candidate builds never collide on `CUTE_DSL_DUMP_DIR`), enforces **`STACK == 0 B`**, runs `sleek-ptx` `fence_lint=pass` and `pdl_lint`, and drops structurally identical PTX duplicates via `ptx_norm`. **On our 2-CTA FP8 MoE grouped GEMM space, Stage 3 caught and pruned all 7 spilling `acc_stages=1` candidates (`STACK=12 B`) on CPU before a single cloud GPU ever booted.**
4. **Stage 4 — Single-Container Air-Gapped Silicon Timing:** Bundles all surviving portable `sm_100f` artefacts (**`101` cubins + `6` linked `bf16_gemm` `.so` libraries**) and times them once on B200 (`$0.0640`) and once on B300 (`$0.0579`) — skipping Stage 4 automatically on `compile_only` targets such as Vera Rubin.

### Discovery 1: Halving `kv_stages` (`4 → 2`) Unlocks `1.56×–1.64×` Faster FP8 FlashAttention-4

On paper, `kv_stages=4` (`148.7 KiB` total SMEM) looked like the balanced choice for FP8 `E4M3` FlashAttention-4 (`D=128`). When `sleek synthesize` swept `kv_stages ∈ {2, 3, 4, 5, 6}` through uncapped Peled-POR and `0 B`-spill compilation and timed all five zero-spill survivors on live B200 and B300 silicon, a dramatic step-function cliff jumped off the chart:

- **`kv_stages=4..6` (`148.7 KiB` to `209.0 KiB` dynamic):** Exceeds half of Blackwell's `227 KiB` SMEM ceiling (`113.5 KiB`), capping every SM to **1 resident CTA**. Throughput stalls flat at `352.9–355.8 TF/s` causal / `487.0–489.1 TF/s` bidirectional on B200 (`368.9–372.1` / `509.9–513.1 TF/s` on B300).
- **`kv_stages=3` (`115,712 B` = `113.0 KiB` dynamic):** Squeaks just inside `2 × 113.0 ≤ 227 KiB`, immediately jumping to `545.7`/`792.7 TF/s` on B200 and `571.1`/`833.9 TF/s` on B300.
- **`kv_stages=2` (`83.1 KiB` total / `82,944 B` dynamic — promoted default!):** Fits **two concurrent CTAs per SM cleanly across every SM resource simultaneously**: SMEM (`2 × 83.1 KiB ≤ 227 KiB`), TMEM (`2 × 256 = 512` columns — exact 100% TMEM utilisation!), and registers (`159` `ptxas` regs rounded to 8-reg allocation granularity → `2 × 160 × 192 = 61,440 ≤ 65,536`). Two active CTAs per SM hide softmax and TMA latency far better than a deeper single-CTA pipeline ever could, climbing to **`556.2`/`798.4 TF/s` on B200** and **`584.3`/`839.0 TF/s` on B300** (`698` POR states, `ptx_norm=176f0b0dec38475a`, `0 B` spills):

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">Peled-POR Synthesised FP8 (<code>E4M3</code>) FA4 <code>D=128</code>: <code>kv_stages=4</code> vs. <code>kv_stages=2</code></div>
    <div class="visual-scale-note">TFLOPS (higher is better) &middot; <code>4&times;32&times;4096&times;128</code> &middot; 0-bit exact across all 5 stage depths &amp; both GPUs</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">148.7 KiB (1 CTA/SM) &rarr; 83.1 KiB (2 CTAs/SM)</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Causal D=128 (1,545.3 &rarr; 988.4 &mu;s)</span><span class="mini-pair-gain">1.56&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">kv=4 (1 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:64.0%"></div></div><span class="bar-val">355.8 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">kv=2 (2 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">556.2 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Bidir D=128 (2,248.3 &rarr; 1,377.2 &mu;s)</span><span class="mini-pair-gain">1.63&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">kv=4 (1 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:61.3%"></div></div><span class="bar-val">489.1 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">kv=2 (2 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">798.4 TF/s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; 256&times;2 = 512 TMEM cols</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Causal D=128 (1,477.5 &rarr; 940.9 &mu;s)</span><span class="mini-pair-gain">1.57&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">kv=4 (1 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:63.7%"></div></div><span class="bar-val">372.1 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">kv=2 (2 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">584.3 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Bidir D=128 (2,142.8 &rarr; 1,310.6 &mu;s)</span><span class="mini-pair-gain">1.64&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">kv=4 (1 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:61.2%"></div></div><span class="bar-val">513.1 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">kv=2 (2 CTA)</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">839.0 TF/s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

Every single stage depth `kv_stages ∈ {2, 3, 4, 5, 6}` produces the **exact same bit-for-bit output hash** on both B200 and B300 (`d128_causal`: `c9e3bd0be1684e40`, `d128_bidir`: `0c5a79f22597f10c`, `d64_causal`: `4a686023edaf30ac`). We immediately promoted `kv_stages=2` to the new default.

### Discovery 2: 2-CTA FP8 MoE (`+8.3%` / `+9.0%`), Leaner Dense GEMM, and `bf16_gemm` Confirmation

Across the 2-CTA `blockwise_fp8` and `bf16_gemm` synthesis suites (every survivor verified 0-bit exact across B200 and B300):

- **2-CTA FP8 MoE Grouped (`E=8×512×4096²`):** After CPU Stage 3 pruned all 7 spilling `acc_stages=1` (`STACK=12 B`) candidates, live silicon crowned **`ab_stages=4/5, acc_stages=2`** at **`1,340.6 TF/s` (`102.52 µs`, `+8.3%` vs. `ab_stages=3`'s `1,238.4 TF/s`) on B200** and **`1,387.5 TF/s` (`99.06 µs`, `+9.0%` vs. `1,272.6 TF/s`) on B300** (exact cross-card digest `3576a73557c23254`).
- **2-CTA FP8 Dense (`4096³` & `8192×4096²`):** **`ab_stages=4, acc_stages=2`** reached **`1,417.9 TF/s` (`96.93 µs`) on B200** and **`1,457.9 TF/s` (`94.27 µs`) on B300** at `4096³` — nudging past `ab_stages=6` (`1,406.2` / `1,457.8 TF/s`) whilst shedding **`49,152 B` (`48 KiB` / `49.2 KB`, two `24 KiB` pipeline stages)** of SMEM (`166,912 B → 117,760 B`). At `8192×4096²`, synthesis peaked at **`1,447.3 TF/s` (B200)** and **`1,491.2 TF/s` (B300)** (all 14 survivors bit-exact, digest `b5eaacf02904d9d3`), while single-buffered `acc_stages=1` dropped to `810.6–869.2 TF/s`, quantifying the exact cost of starving epilogue overlap.
- **Dense `bf16_gemm` (`synthesize_program_schedules`):** Sweeping 6 linked CuTeDSL `.so` survivors confirmed that Sleek's existing `gemm_default` (`cluster=(2, 1)`) already hits the peak at **`2,030.5 TF/s` (`135.38 µs`) on B200** and **`2,095.4 TF/s` (`131.18 µs`) on B300** at `8192×4096²` (`1,717.1` / `1,763.4 TF/s` at `4096³`), beating `ab_stages=4` (`1,915.7` / `1,972.1 TF/s`) and larger `2×2`–`4×4` clusters (`1,442.5–1,861.8 TF/s`, 6/6 bit-exact digest `a418389c276fe1ad`).

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">Peled-POR Synthesised 2-CTA FP8 Blockwise MoE &amp; Dense GEMM Schedule Sweep</div>
    <div class="visual-scale-note">TFLOPS (higher is better) &middot; Stage-3 pruned all 7 spilling <code>acc=1</code> MoE candidates on CPU &middot; 0-bit exact</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 0 B spills &middot; acc_stages=2</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">MoE E=8&times;512&times;4096&sup2; (111.0 &rarr; 102.5 &mu;s)</span><span class="mini-pair-gain">+8.3% vs ab=3</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">ab=3</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:92.4%"></div></div><span class="bar-val">1,238.4 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">ab=5</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,340.6 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Dense 4096&sup3; (saves 49,152 B SMEM vs ab=6)</span><span class="mini-pair-gain">+3.4% vs ab=3</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">ab=3</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:96.7%"></div></div><span class="bar-val">1,371.0 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">ab=4</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,417.9 TF/s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; bit-exact B200 == B300</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">MoE E=8&times;512&times;4096&sup2; (108.0 &rarr; 99.1 &mu;s)</span><span class="mini-pair-gain">+9.0% vs ab=3</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">ab=3</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:91.7%"></div></div><span class="bar-val">1,272.6 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">ab=4/5</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,387.5 TF/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Dense 8192&times;4096&sup2; (224.1 &rarr; 184.3 &mu;s)</span><span class="mini-pair-gain">+21.6% vs ab=2</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">ab=2</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:82.3%"></div></div><span class="bar-val">1,226.6 TF/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">ab=4</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">1,491.2 TF/s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

### First-Class `[synthesised]` Plan Provenance & `SYNTHESIZED_SCHEDULES`

Synthesised schedules are not opaque magic numbers tucked away in a launcher. We promoted `"synthesised"` to a first-class `Field.provenance` value in `Plan.text()` and `sleek explain`, guarded by `E-PROV` structural checks (requiring a non-empty `evidence_ref`, zero `reference.py` lookups, and automatic cross-card `"inherited"` demotion when a schedule measured on one card is reused on another) — with **zero churn** across all `751` existing `sm_120a`/`sm_100f` committed plan locks (`LOCK_SCHEMA=15`).

Every winner lives in the immutable `SYNTHESIZED_SCHEDULES` registry (`plan/synthesized_table.py`), which records exact TMEM columns, SMEM bytes, uncapped POR state counts, `ptxas` register/stack counts, `fence_lint` verdict, `ptx_norm` fingerprint, and an explicit `silicon_status ∈ {"measured", "unmeasured_compile_only", "unmeasured_cpu_only"}`. Its constructor raises `ValueError` if any unmeasured entry attempts to populate `median_us`, `tflops`, or `speedup_vs_default` — making fabricated next-generation numbers structurally impossible.

---

## Act 4: Targeting Vera Rubin (`sm_107f`) Before Hardware Exists {#act4-vera-rubin-sm107f}

**Strict disclaimer up front: Vera Rubin hardware is not yet available in our lab, so every `sm_107f` schedule below is strictly labelled `silicon_status="unmeasured_compile_only"` with `median_us=null` and `tflops=null`.** We claim zero runtime timings or TFLOPS on Rubin. What we *can* verify rigorously today on CPU — using `ptxas 13.5.79` (PTX 9.5 `.version 9.5`), `nvdisasm`, uncapped Peled-POR, and `sleek-ptx` — is ISA legality, hardware capacity packing, deadlock freedom, `0 B` spills, and SASS lowering.

### The Adversarial Audit Catch That Saved Our Rubin ISA Support

Before running synthesis, our initial `ptxas 13.5.79` probe saw that individual `tcgen05.alloc` instructions accept power-of-2 column counts (`32..512`), and successfully assembled two separate allocations (`512 + 64 = 576` columns). That looked tempting — until an independent read-only adversarial audit checked CUTLASS 4.9.0 and `nvdisasm` directly and flagged a **critical Vera Rubin ISA error**:

- Allocating more than `512` TMEM columns (`544` or `576`) on `sm_107*` **must use a single PTX 9.5 `.exclusive` `tcgen05.alloc` / `tcgen05.dealloc`**, not two non-exclusive allocations.
- Disassembling the corrected `sm_107f` cubin with `nvdisasm` confirms that PTX 9.5 `.exclusive` lowers cleanly to **`UTCATOMSWS.2CTA.FIND_AND_SET`** in hardware SASS.

We fixed `ws/spec.py` (`tmem_round_up_cols`, `tmem_needs_exclusive`, strict `512`-column cap preserved on `sm_100*`/`sm_103*`/`sm_110*`), `ws/verify.py`, and `emit/sm10x/blockwise_fp8.py` before emitting the Rubin receipt.

### Widening SMEM Descriptors to 15 Bits (`0x7FFF`) for `327 KiB` Shared Memory

A second Vera Rubin hardware boundary showed up in shared-memory addressing. Blackwell's `227 KiB` SMEM fits inside a 14-bit (`0x3FFF`) 16-byte-aligned descriptor offset (`262,144 B` ceiling). Vera Rubin raises configurable SMEM to **`334,848 B` (`327 KiB`)**, crossing `256 KiB`. Both `emit/sm10x/blockwise_fp8.py` and `emit/sm10x/attn/fp8.py` now emit 15-bit `0x7FFF` SMEM descriptors on `sm_107f`/`sm_107a` alongside non-power-of-2 stage wraps up to `kv_stages=8` and `ab_stages=8`.

### Verified Compile-Only Vera Rubin (`sm_107f`) Receipt (`r96_rubin_sm107f_synthesis.json`)

Every compiled Vera Rubin entry below was verified on CPU with `ptxas 13.5.79 --gpu-name=sm_107f`, uncapped Peled-POR (`truncated=False`), **`0 B` stack spills**, and `sleek-ptx` `fence_lint=pass` (with unfenced racy controls failing lint):

| Rubin `sm_107f` Schedule<br><span class="th-unit">`unmeasured_compile_only` · `ptxas 13.5.79`</span> | Synthesised Pins | TMEM Cols | SMEM Bytes | Uncapped POR | Regs / Spills | `ptx_norm` |
|---|---|---:|---:|---:|---:|---|
| **`blockwise_fp8_dense`** | `ab=8, acc=4, aux=64` | **`576` (`.exclusive`)** | `216,064 B` (`211 KiB`) | `2,302` (`False`) | `232` / **`0 B`** | `eccc19ec9e4335aa` |
| **`blockwise_fp8_grouped`** | `ab=8, acc=4, aux=64` | **`576` (`.exclusive`)** | `221,184 B` (`216 KiB`) | `2,302` (`False`) | `232` / **`0 B`** | `e742ec565e7f74f0` |
| **`attn_fp8_d128`** | `kv_stages=8` | `256` | **`279,552 B`** (`273 KiB`) | `1,274` (`False`) | `159` / **`0 B`** | `e7566fe59cb65e33` |
| **`attn_fp8_d128_bf16diag`** | `kv=8, bf16_diag=True` | `512` (dual-O) | **`313,344 B`** (`306 KiB`) | `1,364` (`False`) | `171` / **`0 B`** | `a316b52addcf8008` |

Both FP8 FlashAttention-4 Rubin schedules (`279,552 B` and `313,344 B`) exceed Blackwell's `227 KiB` ceiling yet fit cleanly inside Rubin's `327 KiB` budget (`≤ 334,848 B`). In addition, `r96_rubin_sm107f_synthesis.json` verifies three abstract POR-only Rubin spaces — `gemm_por` (`164/224` survivors across `106,667` states), `attn_fwd_d128_por` (`31/56` across `42,397` states, top `kv_stages=7` at `315,392 B`), and `attn_bwd_d128_por` (`24/24` across `97,836` states, top `q_stages=3, reg_split=(104, 176, 176, 56)` at `265,216 B`) — and `sleek synthesize --compile` explicitly exits with code `2` if asked to compile an abstract POR-only space rather than fabricating a compiler check.

---

## Act 5: Honest Trade-Offs, Exact Modal Spend Receipt & Local `$0.00` Reproduction {#act5-tradeoffs-and-receipt}

### Honest Engineering Trade-Offs

- **Analytical CPU ranking is a pre-filter, not a silicon oracle:** Stage 2's analytical roofline score naturally ranks deeper pipelines higher; it cannot foresee every SM residency cliff before timing. That is precisely why Stage 2 proves *concurrency legality*, Stage 3 eliminates *spills and duplicates*, and Stage 4 times the top-k survivors live on hardware — keeping `kv_stages=2` in the surviving set is what uncovered the `1.64×` B200/B300 win.
- **Rubin's fastest live schedule may also be leaner than `kv_stages=8`:** Our `sm_107f` `kv_stages=8` (`273 KiB`) and `bf16_diagonal_band` (`306 KiB`) cubins prove that Rubin's `327 KiB` SMEM and 15-bit descriptors assemble cleanly at `0 B` spills today. Once real Rubin hardware arrives, Stage 4 timing may well show that a shallower stage depth unlocking 2 CTAs/SM wins on silicon — just as `kv_stages=2` did on Blackwell.
- **Negative synthesis results still pay for themselves:** Confirming that `bf16_gemm` `cluster=(2, 1)` already beats `2×2`–`4×4` and `ab_stages=4` (`2,030.5`/`2,095.4 TF/s`) tells us immediately where *not* to spend further optimisation effort.
- **`bf16_diagonal_band=True` trades SMEM and TMEM for `0`-bit causal isolation:** Enabling the BF16 diagonal band adds `33,792 B` of diagonal staging SMEM and doubles TMEM to `512` columns (dual-O). Prefer `v_scale_granularity="per_channel"` when your quantiser provides channel-wise scales, and turn on `bf16_diagonal_band=True` whenever you need per-block `V` scales with provably zero future-token leakage.

### Exact Cloud Verification Receipt (Rounds 95 & 96)

Every cubin and `.so` was compiled offline on CPU (`0` remote compiles, `0` PyTorch imports, `0 B` stack spills) and executed air-gapped on Modal B200 and B300 containers — with Round 96 landing **`$0.1219` total on the very first run, zero retries**:

| Modal Run | Target Silicon | Wall Time | Worker Time | Est. Cost | What Was Verified |
|---|---|---:|---:|---:|---|
| **Round 95 · B200 green** | `1× NVIDIA B200` (`sm_100f`) | `21.93 s` | `7.00 s` | **`$0.0461`** | 2-CTA FP8 dense/MoE (`4.89×`), FP8 FA4 + causal leak, det `D=256` bwd |
| **Round 95 · B300 green** | `1× NVIDIA B300` (`sm_100f`) | `15.87 s` | `8.10 s` | **`$0.0397`** | Portable `sm_100f` cross-card bit-exact parity (`5.02×` dense, `302.2 TF/s` `D=256` bwd) |
| *(Round 95 · 3 short dry runs)* | `B200` / `B300` | — | — | `$0.1453` | Caught three harness script typos before the clean pass |
| **Round 95 Subtotal** | **B200 + B300 (5 calls)** | — | — | **`$0.2311`** | **Tracks A, B & C verified bit-exact across both cards** |
| **Round 96 · B200 1st-try** | `1× NVIDIA B200` (`sm_100f`) | `30.48 s` | `2.12 s` | **`$0.0640`** | `101` cubins + `6` `.so`: `kv=2` `1.56×–1.63×`, MoE `+8.3%`, `bf16_gemm` `2,030.5 TF/s` |
| **Round 96 · B300 1st-try** | `1× NVIDIA B300` (`sm_100f`) | `23.17 s` | `3.53 s` | **`$0.0579`** | `101` cubins + `6` `.so`: `kv=2` `1.57×–1.64×`, MoE `+9.0%`, `bf16_gemm` `2,095.4 TF/s` |
| **Round 96 Subtotal** | **B200 + B300 (2 calls · 0 retries)** | **`53.65 s`** | **`5.65 s`** | **`$0.1219`** | **100% first-try green · `B200 == B300` bit-exact on all 4 suites** |
| **Combined Rounds 95 + 96** | **B200 + B300** | — | — | **`$0.3530`** | **`$0.2077` across the 4 green runs · `0` PyTorch · `0 B` spills** |

### Reproduce Locally on CPU (`$0.00`)

You do not need a B200, B300, or Vera Rubin GPU to run the Peled-POR schedule synthesiser, inspect `[synthesised]` provenance, or audit the compile-only Rubin receipt. See the [CLI Reference](/docs/reference/cli/), the [Blackwell PTX Rule Book](/docs/ptx-rules/), and our full [Benchmarks](/benchmarks/) scoreboard (backed by {{< term "schema-3" >}} records):

```bash
# 1. Synthesise FP8 FlashAttention-4 schedules on CPU (uncapped Peled-POR + 0 B spill + fence_lint)
CUDA_VISIBLE_DEVICES="" sleek synthesize fp8_attn --target sm_100f --head-dim 128 --compile

# 2. Synthesise compile-only Vera Rubin (sm_107f) 576-col .exclusive TMEM & 327 KiB SMEM schedules
CUDA_VISIBLE_DEVICES="" sleek synthesize blockwise_fp8 --target sm_107f --compile
CUDA_VISIBLE_DEVICES="" sleek synthesize fp8_attn --target sm_107f --head-dim 128 --compile

# 3. Inspect a catalogue program's CPU plan & provenance, plus the immutable synthesised table
CUDA_VISIBLE_DEVICES="" sleek explain bf16_gemm --target sm_100f
python -c "from sleek.dsl._core.plan.synthesized_table import format_synthesized_table; print(format_synthesized_table())"

# 4. Inspect the saved Vera Rubin sm_107f compile-only synthesis receipt
python -c "import json; d = json.load(open('results/benchmarks/r96_rubin_sm107f_synthesis.json')); print(d['silicon_status'], d['ptxas_version'], list(d['table_entries']))"
```
