---
title: "Reproducing ZipSR-AdamW on Blackwell for Nine Cents"
slug: "zipsr-adamw-blackwell-reproduction"
date: 2026-12-21
draft: false
wave: 5
description: "An independent, clean-room Blackwell PTX reproduction of 4-bit ZipSR-AdamW and ZE-EDEN (Li et al.; Lngel Kyo / A2O Labs): 1.0625 B/param state, 2.19×–2.38× faster on RTX 5070 Ti, and live NVIDIA B200 + B300 verification on Modal for $0.0944."
ogImage: "/images/zipsr-adamw-track-zipper-og.jpg"
tags: ["blackwell", "optimisers", "quantisation", "ptx", "modal", "pytorch"]
---
<figure class="figure-plate" style="margin-top: -0.75rem;">
  <div class="figure-plate-frame" style="border-top: 0; padding: 0 0 0.75rem;">
    <img class="figure-plate-img" src="/images/zipsr-adamw-track-zipper.webp" width="1440" height="810" alt="Archival technical illustration of runners dragging weighted sleds along wide terracotta and slate-blue training track lanes while a brass zipper below draws those lanes through fine stippled stochastic-rounding dust into a single narrow forest-green lane with one unencumbered runner sprinting ahead" style="border: 0;">
  </div>
  <figcaption class="figure-caption">Standard AdamW turns training into wide lanes dragging heavy FP32 master-weight and moment sleds (<code>12.00 B/param</code>). ZipSR-AdamW zips those lanes through stochastic rounding into a single <code>1.0625 B/param</code> 4-bit lane plus a tiny shared block scale &mdash; an <code>11.29&times;</code> collapse in optimiser state.</figcaption>
</figure>

**Training a one-billion-parameter language model in BF16 should take about 2 GiB for the weights.
In practice, AdamW quietly multiplies that bill by seven — demanding 12 bytes per parameter of
FP32 master weights and moments before a single activation is stored. Two recent open research
efforts showed how to collapse that optimiser state to 1.0625 bytes per parameter (`11.29×`
smaller) without sacrificing convergence.**

This independent reproduction builds directly on two open efforts: the original paper
(*[Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization](https://arxiv.org/abs/2610.12444)*
by **Hanyang Li, Shao Tang, Daniel Thomas Braithwaite, Gregory Dexter, Leonardo Neves, Aman Gupta,
Hiroto Udagawa, Abhishek Shivanna, Daniel Silva, and Rohan Ramanath**;
[github.com/nubank/adamw4bit](https://github.com/nubank/adamw4bit)) and the open **ZipSR-AdamW**
Triton repository by **Lngel Kyo / A2O Labs**
([github.com/a2o-labs/zipsr-adamw](https://github.com/a2o-labs/zipsr-adamw);
[Hugging Face benchmarks](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)).
Li et al. pinpointed why naive 4-bit second-moment quantisation destabilises training near *v* = 0
and introduced **ZIP-SR** (Zero-Inclusive Preconditioner-Space Stochastic Rounding) alongside
**ZE-EDEN**; Lngel Kyo / A2O Labs then synthesised masterless BF16 stochastic rounding and 4-bit
ZIP-SR into an open, practical approx. `3 B/param` Triton optimiser — developed transparently on
**AMD / ROCm** — and shared public convergence benchmarks for the community.

Developing an open optimiser in Triton on AMD/ROCm is a genuine strength for open science: it proves
the maths stands independently of any single hardware vendor and invites anyone to inspect and
reproduce it. We wanted to put those ideas through an independent, clean-room test on a completely
different stack: **zero PyTorch, zero Triton, pure NVIDIA Blackwell PTX**, verified end-to-end
across a desktop **RTX 5070 Ti** (`sm_120a`), cloud **NVIDIA B200** (`sm_100a`/`sm_100f`), and
cloud **NVIDIA B300** (`sm_103a`/`sm_103f`).

The reproduction confirmed two things that pleased us immediately. First, the algorithmic insight
holds cleanly without heroic tuning. Second, our live B200 and B300 silicon A/B **empirically
validates cross-vendor software stochastic rounding**: native Blackwell hardware
`cvt.rs.bf16x2.f32` is only **`0.5%–1.0%` faster** than exact IEEE-safe software bit-add SR inside
a full optimiser step — meaning portable Triton kernels on AMD/ROCm and portable `sm_100f`/`sm_103f`
Blackwell binaries leave virtually nothing on the table. Best of all, running our entire **B200 +
B300 verification suite** took **43 seconds** on Modal for **`$0.0944`** — less than a dime.

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.0625 B/p</div>
    <div class="metric-label">4-bit optimiser state<br><code>11.29&times;</code> smaller than FP32 master</div>
  </div>
  <div class="metric">
    <div class="metric-val">2.19&times;&ndash;2.38&times;</div>
    <div class="metric-label">RTX 5070 Ti speedup<br>vs. FP32 master (<code>1.11&times;</code> vs. PyTorch BF16)</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.0944</div>
    <div class="metric-label">Live B200 + B300 verify<br><code>4.85 s</code> GPU worker &middot; <code>42.97 s</code> wall</div>
  </div>
  <div class="metric">
    <div class="metric-val">0 B</div>
    <div class="metric-label">Stack spills across 5 targets<br><code>40</code> regs on <code>sm_120a</code>/<code>100</code>/<code>103</code></div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The story in five acts</strong> &mdash; plain-English intuition first, live 3-GPU Blackwell measurements throughout:</p>
  <ol>
    <li><a href="#optimiser-memory-tax">Act 1 &middot; The optimiser memory tax (and why naive shortcuts break)</a></li>
    <li><a href="#preconditioner-space-rounding">Act 2 &middot; Why preconditioner-space rounding works (Li et al. &amp; A2O Labs)</a></li>
    <li><a href="#clean-room-blackwell-ptx">Act 3 &middot; An independent clean-room Blackwell PTX reproduction (outside core Sleek)</a></li>
    <li><a href="#empirical-reproduction">Act 4 &middot; Empirical reproduction: convergence, 3-GPU speed, roofline crossover &amp; 16 GB fit</a>
      <ul>
        <li><a href="#convergence-sweep">6-way 500-step Zipfian causal Transformer convergence</a></li>
        <li><a href="#three-gpu-scoreboard">Three-GPU Blackwell scoreboard &amp; PyTorch 2.13 comparison</a></li>
        <li><a href="#roofline-crossover">Honest physics: the GDDR7 vs. HBM3e roofline crossover</a></li>
        <li><a href="#what-fits-16gb">What fits on a 16 GB workstation GPU</a></li>
      </ul>
    </li>
    <li><a href="#nine-cents-and-repro">Act 5 &middot; Verifying on B200 &amp; B300 for nine cents, honest trade-offs &amp; reproduction</a></li>
  </ol>
</nav>

---

## Act 1: The optimiser memory tax (and why shortcuts break) {#optimiser-memory-tax}

In standard BF16 mixed-precision training, each model parameter carries a surprisingly heavy
entourage. Even when the forward and backward passes run in 2-byte `bfloat16`, classic AdamW keeps
a 4-byte `float32` master copy of the weights, a 4-byte `float32` first moment *m*, and a 4-byte
`float32` second moment *v*. Excluding gradients, that is **`14.00 bytes per parameter`**: only
`14%` goes to the BF16 weights the model actually computes with, while **`86%` (`12.00 B/param`)
is optimiser state**.

Masterless BF16-SR (`AdamW-SR`) eliminates the 4-byte FP32 master copy, dropping the non-gradient
budget to `10.00 B/param`. Quantising *m* and *v* to 4-bit blockwise states (block size `128`,
with two FP32 block scales = `8 B / 128 = 0.0625 B/param`) collapses optimiser state all the way
to **`1.0625 B/param`**, bringing weights plus optimiser state down to **`3.0625 B/param`**:

<div class="bench-panel bench-panel-wide" aria-label="Per-parameter memory budget comparing FP32-master AdamW, Masterless AdamW-SR, and 4-bit ZipSR-AdamW">
  <div class="bench-legend" aria-label="Byte budget colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>BF16 weights (<code>2.00 B/p</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>FP32 master copy (<code>4.00 B/p</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>FP32 moments <code>m</code> + <code>v</code> (<code>8.00 B/p</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>4-bit <code>m_q</code> + <code>v_q</code> + scales (<code>1.0625 B/p</code>)</span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">Non-gradient parameter &amp; optimiser bytes per parameter</div>
      <span class="visual-scale-note">Linear scale &middot; max 14.0 B/p</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(12.00 B/p optimiser state &middot; 28.0 B/p step traffic)</span></span>
        <span class="bar-val">14.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW: 2 bytes BF16 weights, 4 bytes FP32 master, 8 bytes FP32 m and v, totalling 14.00 bytes per parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 57.14%;"><span>8B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>AdamW BF16-SR</strong> <span class="bar-sub">(8.00 B/p state &middot; 1.50&times; smaller state &middot; 22.0 B/p traffic)</span></span>
        <span class="bar-val">10.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Masterless AdamW BF16-SR: 2 bytes BF16 weights plus 8 bytes FP32 m and v, totalling 10.00 bytes per parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-keep-slate" style="width: 57.14%;"><span>8B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (4-bit)</strong> <span class="bar-sub">(1.0625 B/p state &middot; 11.29&times; smaller state &middot; 8.125 B/p traffic)</span></span>
        <span class="bar-val bar-val-ok">3.0625 B/p <span class="bar-mult bar-mult-ok">4.57&times; total</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW: 2 bytes BF16 weights plus 1.0625 bytes 4-bit moments and scales, totalling 3.0625 bytes per parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg bar-fill-ok" style="width: 7.59%; min-width: 54px;"><span>1.0625B</span></span>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>Memory savings at 1B scale:</strong> Dropping optimiser state from <code>12.00 B/p</code> to <code>1.0625 B/p</code> saves <code>10.94 GiB</code> per billion parameters &mdash; turning a <code>1.2B</code> training step on a 16 GB workstation GPU from an immediate OOM (<code>22.43 GiB</code>) into a comfortable fit (<code>6.45 GiB</code>).
  </p>
</div>

Why hasn't every trainer simply dropped the FP32 master weights and stored 4-bit moments from day
one? Because two stubborn numerical traps wait right underneath the surface. The first trap strikes
the **weights** as soon as you remove the FP32 master copy:

{{< primer tone="ochre" label="Concept · Why BF16 Weights Stall" >}}
`bfloat16` keeps FP32's 8-bit exponent range, but trims the mantissa to just **7 explicit bits**.
Near `w = 1.0`, the spacing between adjacent representable BF16 numbers — one Unit in the Last
Place (ULP) — is `2^-7 = 7.8125e-3`.

Now suppose your cosine learning-rate schedule decays to `lr = 2.5e-4`, which is **`31.25×`
smaller than a single BF16 ULP**. Under ordinary Round-to-Nearest-Even (RTN), computing
`1.0 − 2.5e-4 = 0.99975` rounds right back to `1.00000` on every single step. Learning silently
freezes.

We verified this live on an RTX 5070 Ti across `16,384` BF16 parameters over `400` constant steps
(`lr = 2.5e-4`, analytical target `0.900000`):

- **`BF16-RTN` (no stochastic rounding):** finishes at **`1.000000`** — 100% frozen after 400 steps.
- **`AdamW BF16-SR` & `ZipSR-AdamW` (stochastic rounding):** both land at **`0.899712`**
  (within `0.032%` of `0.900000`), because stochastic rounding steps down by 1 ULP with probability
  `Δ / ULP = 1 / 31.25`, making every sub-ULP step unbiased in expectation.
{{< /primer >}}

Once stochastic rounding fixes BF16 weight updates, the second — and subtler — trap hits the
**4-bit second moment *v***.

---

## Act 2: Why preconditioner-space rounding works (Li et al. & A2O Labs) {#preconditioner-space-rounding}

In AdamW, the second moment *v* does not enter the parameter update linearly. It enters through the
**inverse square-root preconditioner**:

```text
psi(v) = 1 / (sqrt(v) + eps)      with eps = 1e-8
```

Suppose a parameter has a small second moment *v* sitting in the bottom bin of a zero-inclusive
4-bit codebook, between `v_lo = 0.0` and `v_hi = 1e-4`. At `v = 2.5e-5`, the true preconditioner
is `psi(v) = 1 / (0.005 + 1e-8) = 200.0`.

If you apply naive **state-space stochastic rounding** directly to *v*, you round `v` down to `0.0`
with linear probability `(v_hi − v) / (v_hi − v_lo) = 75%`. Whenever `v` rounds to `0.0`, however,
`psi(0) = 1 / eps = 100,000,000`! Even though `E[v_hat] = v` is unbiased in *state space*, the
expected preconditioner explodes to `0.75 × 10^8 + 0.25 × 100 = 75,000,025` — a **`375,001×`
preconditioner blow-up** that blasts the parameter with a giant spurious step.

That exact diagnosis is the core contribution of **Li et al. (arXiv:2610.12444)**, brought into an
end-to-end masterless BF16-SR optimiser by **Lngel Kyo / A2O Labs**. Instead of asking for
unbiasedness in *v*, **ZIP-SR (Update-SR)** asks for unbiasedness in **preconditioner space**:

```text
E[ psi(v_hat) ] = psi(v)
```

Solving `p_lo * psi(v_lo) + (1 - p_lo) * psi(v_hi) = psi(v)` directly in floating point suffers
from catastrophic cancellation when `psi(v_lo) = 1/eps = 1e8` swamps `psi(v_hi) = 100`. Letting
`a = sqrt(v) + eps`, `a_lo = sqrt(v_lo) + eps`, and `a_hi = sqrt(v_hi) + eps`, a quick algebraic
rearrangement cancels all four reciprocals into **one cancellation-free division** that stays fully
24-bit accurate in FP32 all the way down to `eps = 1e-8`:

```text
p_lo = (a_lo * (a_hi - a)) / (a * (a_hi - a_lo))
```

Look what happens at `v = 2.5e-5`: `p_lo` drops from **`0.75`** (`75%`) to **`1.00e-6`** (one in a
million!), while the expected preconditioner becomes **exact** (`E[psi(v_hat)] = 200.00`).

Alongside Update-SR, Li et al. also introduced **ZE-EDEN** (*Zero-Excluding* 4-bit codebook on
`(0, 1]` with per-block **harmonic-mean preconditioner calibration**): every element rounds to its
nearest positive codebook level in harmonic space, and a warp-butterfly reduction multiplies the
block scale by a single positive calibration factor so the block-average preconditioner matches the
unquantised block exactly — eliminating stochastic variance in *v* altogether while never touching
`v = 0`.

{{< primer tone="slate" label="Concept · State Space vs Preconditioner Space" >}}
Measured from our exact near-zero stress check (`v ∈ (0, 1e-4)`, `eps = 1e-8`, `results_rtx5070ti.json`):

| Second moment <span class="th-unit"><em>v</em></span> | Exact <span class="th-unit"><code>ψ(v)</code></span> | State-SR <span class="th-unit"><code>P(v → 0)</code></span> | State-SR <span class="th-unit"><code>E[ψ]</code></span> blow-up | ZipSR <span class="th-unit"><code>P(v → 0)</code></span> | ZipSR exact <span class="th-unit"><code>E[ψ]</code></span> |
|---:|---:|---:|---:|---:|---:|
| `1.0e-5` | `316.23` | `90.0%` | **`284,606×`** | **`2.16e-6`** | **`316.23`** (`1.00×`) |
| `2.5e-5` | `200.00` | `75.0%` | **`375,001×`** | **`1.00e-6`** | **`200.00`** (`1.00×`) |
| `5.0e-5` | `141.42` | `50.0%` | **`353,554×`** | **`4.14e-7`** | **`141.42`** (`1.00×`) |
| `8.0e-5` | `111.80` | `20.0%` | **`178,886×`** | **`1.18e-7`** | **`111.80`** (`1.00×`) |

In `100,000` Monte Carlo trials, state-space SR triggers `20,000–90,000` catastrophic `1/ε` spikes,
while preconditioner-space Update-SR triggers `0` or `1` rare event and remains analytically
unbiased.
{{< /primer >}}

---

## Act 3: An independent clean-room Blackwell PTX reproduction {#clean-room-blackwell-ptx}

A core design rule in [Sleek](/sleek/) is keeping the core library disciplined and free of
one-off research clutter. Rather than hard-coding every paper into core Sleek, we added only
**generic, reusable Blackwell building blocks** to core Sleek — and wrote the entire `ZipSRAdamW`
and `TorchZipSRAdamW` implementation cleanly **outside** the library in
[`sleek-experiments/zipsr-adamw/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw):

- **`sleek.quant`:** generic NF4 codebook constants, `supports_hw_bf16_sr(target)`, stateless
  `lowbias32` counter PRNG, exact IEEE-safe BF16 stochastic rounding PTX emitters, and
  register-only 16-entry `selp` codebook lookup & binary-search emitters.
- **`sleek.autograd.StaticArenaOptimizer`:** static 16-byte-aligned scalar arena, fused GPU L2
  gradient-norm clipping, pure-PTX GPU step counter `tick_u32` (zero host-device syncs inside CUDA
  Graphs), `set_lr`, `locality_domain` support, and zero-pickle checkpointing.
- **`sleek.compile_ptx_to_cubin` & `ag.Trainer(optimizer=...)`:** offline CPU cross-compilation
  with mandatory `0 B` spill auditing and pluggable custom optimiser factories inside Sleek's
  [static-slab single-CUDAGraph autograd trainer](/blog/memory-without-a-caching-allocator/).

### Microarchitecture on NVIDIA Blackwell

Each fused `ZipSRAdamW` kernel assigns **one 32-thread warp per 128-element quantisation block**
(`4` elements per thread). That mapping eliminates shared memory and inter-warp barriers completely:

1. **Register-only 16-entry codebooks (`0 B` spills):** Both NF4 (*m*) and ZIP-SR / ZE-EDEN (*v*)
   codebook lookups and 4-level binary-search brackets lower to branchless `selp.f32` / `selp.u32`
   trees directly in registers — zero constant-cache stalls, zero local-memory array indexing.
2. **Warp-butterfly block reductions:** Blockwise `max(|m|)`, `max(v)`, and ZE-EDEN's harmonic-mean
   calibration ratio reduce across 32 lanes via five `shfl.sync.bfly.b32` instructions in registers.
3. **Stateless counter PRNG (`0 B` RNG state in VRAM):** Every stochastic rounding decision hashes
   `(seed, step, param_id, element_index)` through `lowbias32`, making every step bit-reproducible
   with zero auxiliary RNG buffers.
4. **`40` registers and `0 B` stack spills across all 5 Blackwell targets:** Offline CPU compilation
   (`ptxas 13.5`) confirms `40` registers and **`0 B` local-memory stack spills** for both `zipsr`
   and `ze_eden` across `sm_120a`, `sm_100f`, `sm_103f`, `sm_100a`, and `sm_103a` (`57` regs / `0 B`
   for `naive_rtn`, `24–28` regs / `0 B` for `adamw_bf16_sr`, and `16` regs / `0 B` for
   `tick_u32_clip`).

{{< primer tone="rust" label="Silicon Discovery · cvt.rs.bf16x2.f32 on B200 & B300" >}}
Blackwell data-centre GPUs introduce a dedicated hardware stochastic-rounding instruction:
`cvt.rs.bf16x2.f32`. Testing directly against `ptxas 13.5` revealed an important portability rule:
`cvt.rs.bf16x2.f32` is accepted **only** on architecture-specific targets (`sm_100a` and `sm_103a`)
— never on portable family targets (`sm_100f`, `sm_103f`) or desktop Blackwell (`sm_120a`).

So how much performance does hardware `cvt.rs.bf16x2.f32` actually buy inside a real optimiser?
We compiled both versions offline on CPU and ran them head-to-head on live **NVIDIA B200** and
**NVIDIA B300** silicon:

- **B200 (`67.11M` params):** `zipsr` HW `817.15 µs` vs. SW bit-add `821.25 µs` (**`+0.50%`**);
  `adamw_sr` HW `428.03 µs` vs. SW `430.08 µs` (**`+0.48%`**).
- **B300 (`67.11M` params):** `zipsr` HW `788.48 µs` vs. SW bit-add `792.58 µs` (**`+0.52%`**);
  `adamw_sr` HW `401.57 µs` vs. SW `405.50 µs` (**`+0.98%`**).
- **Unbiasedness check (`50` steps, `lr = 1e-3`, expected `0.95000`):** Both HW `cvt.rs` and SW
  bit-add SR produced the **exact same `0.95021` mean** on both B200 and B300.

This is wonderful news in two directions: on NVIDIA Blackwell, shipping one portable `sm_100f`
binary gives up barely half a percent versus chip-locked `sm_100a`/`sm_103a` cubins; and across
vendors, **A2O Labs' software-SR Triton implementation on AMD/ROCm gives up virtually nothing to
dedicated hardware stochastic-rounding silicon!**
{{< /primer >}}

---

## Act 4: Empirical reproduction — convergence, 3-GPU speed, roofline crossover & 16 GB fit {#empirical-reproduction}

Every figure and table below comes directly from live runs recorded in
[`results_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_rtx5070ti.json),
[`results_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_modal_b200.json),
and
[`results_modal_b300.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_modal_b300.json).

### 4.1 6-way 500-step Zipfian causal Transformer convergence {#convergence-sweep}

To test convergence end-to-end inside a real Transformer training loop, we trained a 4-layer causal
Transformer (`D = 256`, `H = 4`, `D_ff = 512`, `V = 512`, `T = 64`, `B = 16`, **`2,885,888`
parameters**) for `500` steps on a deterministic Zipfian (`rank^-1.15`) Markov + 50% prefix-copy
corpus (`64` batches, cosine LR `4e-4 → 4e-5` with `25`-step warmup, `betas = (0.9, 0.95)`,
`wd = 0.01`, `max_grad_norm = 1.0`). Every run starts from identical initial weights
(`loss = 6.85579`) and executes inside **one captured `CUDAGraph` (`454` nodes)** with zero
PyTorch (`SLEEK_DSL_BLOCK=torch`):

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel training loss chart comparing 6 AdamW and ZipSR-AdamW variants over 500 steps on a 2.89M Zipfian causal Transformer: BF16-RTN stalls 0.110 nats above FP32 master while AdamW BF16-SR and 1.0625 B/param 4-bit ZipSR variants closely track FP32 master">
      <svg viewBox="0 0 920 338" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <defs>
          <marker id="arr-zoom-zipsr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-accent)"/>
          </marker>
        </defs>
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Full 500-Step Loss Trajectory</text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5">4-LAYER CAUSAL TRANSFORMER · 2.89M PARAMS · COSINE LR 4e-4 TO 4e-5</text>
        <text x="510" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Zoomed Tail: Steps 150–500 (Sub-ULP Regime)</text>
        <text x="510" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5">BF16-RTN STALLS +0.110 NATS · 1.0625 B/P ZIPSR TRACKS FP32</text>
        <rect x="62" y="54" width="350" height="212" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="62" y1="118.2" x2="412" y2="118.2" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="182.5" x2="412" y2="182.5" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="246.7" x2="412" y2="246.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="54" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">7.0</text>
        <text x="54" y="121" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5.0</text>
        <text x="54" y="186" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.0</text>
        <text x="54" y="250" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">1.0</text>
        <text x="62" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">1</text>
        <text x="166.5" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
        <text x="271.7" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
        <text x="412" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
        <text x="237" y="295" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">Training step</text>
        <rect x="166.5" y="241.9" width="245.5" height="20.9" fill="var(--color-accent-tint)" stroke="var(--color-accent)" stroke-width="0.9" stroke-dasharray="3 2"/>
        <line x1="414" y1="252" x2="496" y2="178" stroke="var(--color-accent)" stroke-width="1" stroke-dasharray="3 2" marker-end="url(#arr-zoom-zipsr)"/>
        <polyline points="62.0,58.6 68.3,132.9 75.3,186.3 82.3,212.0 89.4,224.3 96.4,230.0 103.4,226.2 110.4,232.0 117.4,239.1 124.4,236.4 131.4,240.1 138.5,238.1 145.5,241.1 152.5,242.9 159.5,244.1 166.5,244.0 173.5,243.6 180.5,244.6 187.6,246.5 194.6,246.9 201.6,246.8 208.6,247.1 215.6,246.3 222.6,248.1 229.6,247.8 236.6,249.9 243.7,249.1 250.7,250.2 257.7,249.9 264.7,250.8 271.7,252.3 278.7,252.8 285.7,251.9 292.8,251.8 299.8,252.4 306.8,253.0 313.8,252.3 320.8,254.4 327.8,252.0 334.8,253.0 341.9,254.8 348.9,253.9 355.9,254.6 362.9,255.3 369.9,252.8 376.9,253.9 383.9,254.7 391.0,256.7 398.0,255.1 405.0,255.7 412.0,256.5" stroke="var(--color-fail)" stroke-width="1.6" stroke-dasharray="4 2.5" stroke-linejoin="round"/>
        <polyline points="62.0,58.6 68.3,143.0 75.3,192.4 82.3,213.1 89.4,224.7 96.4,230.3 103.4,226.5 110.4,231.8 117.4,239.4 124.4,236.9 131.4,240.5 138.5,238.8 145.5,241.5 152.5,243.0 159.5,244.7 166.5,244.2 173.5,244.5 180.5,245.1 187.6,246.9 194.6,247.2 201.6,247.5 208.6,248.0 215.6,247.0 222.6,248.6 229.6,248.5 236.6,250.3 243.7,249.9 250.7,250.9 257.7,249.9 264.7,251.6 271.7,252.9 278.7,253.9 285.7,252.8 292.8,252.8 299.8,253.6 306.8,253.9 313.8,253.2 320.8,255.4 327.8,253.8 334.8,255.3 341.9,256.5 348.9,255.8 355.9,256.5 362.9,256.9 369.9,254.7 376.9,255.8 383.9,256.6 391.0,259.9 398.0,258.6 405.0,259.3 412.0,258.9" stroke="var(--color-warn)" stroke-width="1.5" stroke-linejoin="round"/>
        <polyline points="62.0,58.6 68.3,143.8 75.3,193.7 82.3,213.9 89.4,225.4 96.4,230.6 103.4,226.8 110.4,231.8 117.4,239.5 124.4,237.0 131.4,240.6 138.5,239.3 145.5,241.7 152.5,243.1 159.5,244.9 166.5,244.4 173.5,244.6 180.5,245.2 187.6,247.2 194.6,247.2 201.6,247.7 208.6,248.2 215.6,247.0 222.6,248.7 229.6,248.7 236.6,250.4 243.7,250.3 250.7,250.7 257.7,250.0 264.7,251.7 271.7,253.1 278.7,254.1 285.7,253.1 292.8,253.0 299.8,253.9 306.8,254.0 313.8,253.5 320.8,255.7 327.8,253.9 334.8,255.7 341.9,256.8 348.9,256.5 355.9,257.0 362.9,257.4 369.9,255.2 376.9,256.6 383.9,257.2 391.0,260.4 398.0,259.0 405.0,259.6 412.0,259.7" stroke="var(--color-ok)" stroke-width="1.6" stroke-linejoin="round"/>
        <polyline points="62.0,58.6 68.3,143.2 75.3,194.4 82.3,214.5 89.4,225.8 96.4,230.9 103.4,227.2 110.4,232.1 117.4,239.7 124.4,237.3 131.4,240.8 138.5,239.6 145.5,241.7 152.5,243.3 159.5,245.0 166.5,244.8 173.5,244.4 180.5,245.4 187.6,247.1 194.6,247.3 201.6,247.6 208.6,248.3 215.6,247.1 222.6,248.6 229.6,248.9 236.6,250.3 243.7,250.2 250.7,251.0 257.7,250.2 264.7,252.1 271.7,253.3 278.7,254.1 285.7,253.3 292.8,253.1 299.8,254.0 306.8,254.4 313.8,253.7 320.8,256.1 327.8,254.4 334.8,255.4 341.9,256.9 348.9,256.6 355.9,257.5 362.9,257.6 369.9,255.4 376.9,256.9 383.9,257.2 391.0,260.8 398.0,259.1 405.0,259.9 412.0,259.9" stroke="var(--color-text)" stroke-width="1.5" stroke-linejoin="round"/>
        <rect x="510" y="54" width="376" height="212" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="510" y1="102.9" x2="886" y2="102.9" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="510" y1="151.8" x2="886" y2="151.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="510" y1="200.8" x2="886" y2="200.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="510" y1="249.7" x2="886" y2="249.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="502" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">1.15</text>
        <text x="502" y="106" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">1.00</text>
        <text x="502" y="155" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0.85</text>
        <text x="502" y="204" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0.70</text>
        <text x="502" y="253" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0.55</text>
        <text x="510" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
        <text x="617.4" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">250</text>
        <text x="724.9" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">350</text>
        <text x="832.3" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">450</text>
        <text x="886" y="281" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
        <text x="698" y="295" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">Training step (zoomed cosine decay)</text>
        <polyline points="510.0,82.0 520.7,83.2 531.5,89.4 542.2,108.1 553.0,109.2 563.7,112.9 574.5,117.5 585.2,107.0 595.9,122.9 606.7,124.2 617.4,140.9 628.2,140.2 638.9,144.1 649.7,137.1 660.4,154.8 671.1,168.9 681.9,178.8 692.6,170.0 703.4,168.1 714.1,175.2 724.9,177.1 735.6,171.7 746.3,192.6 757.1,176.8 767.8,193.1 778.6,205.7 789.3,201.6 800.1,210.0 810.8,209.8 821.5,190.8 832.3,205.4 843.0,210.2 853.8,244.0 864.5,230.3 875.3,235.2 886.0,234.9" stroke="var(--color-ink-plum)" stroke-width="1.3" stroke-dasharray="2 2.5" stroke-linejoin="round"/>
        <polyline points="510.0,82.9 520.7,80.3 531.5,89.4 542.2,107.8 553.0,108.7 563.7,112.8 574.5,118.1 585.2,107.1 595.9,121.6 606.7,125.7 617.4,139.3 628.2,139.3 638.9,146.7 649.7,138.0 660.4,156.8 671.1,169.9 681.9,177.0 692.6,169.4 703.4,166.9 714.1,176.8 724.9,180.6 735.6,173.8 746.3,196.0 757.1,180.2 767.8,192.3 778.6,206.5 789.3,204.1 800.1,211.8 810.8,214.0 821.5,192.5 832.3,205.7 843.0,210.0 853.8,244.6 864.5,228.0 875.3,237.2 886.0,237.1" stroke="var(--color-ink-slate)" stroke-width="1.6" stroke-linejoin="round"/>
        <polyline points="510.0,83.2 520.7,79.2 531.5,89.2 542.2,107.1 553.0,108.8 563.7,111.3 574.5,118.5 585.2,106.7 595.9,121.9 606.7,125.0 617.4,139.7 628.2,138.6 638.9,146.7 649.7,138.7 660.4,157.7 671.1,170.0 681.9,177.4 692.6,169.4 703.4,168.1 714.1,177.2 724.9,180.9 735.6,173.6 746.3,197.9 757.1,180.4 767.8,191.4 778.6,206.3 789.3,203.2 800.1,212.0 810.8,213.2 821.5,191.2 832.3,206.1 843.0,209.3 853.8,246.2 864.5,228.3 875.3,236.4 886.0,236.6" stroke="var(--color-text)" stroke-width="1.8" stroke-linejoin="round"/>
        <polyline points="510.0,79.6 520.7,81.1 531.5,87.0 542.2,107.4 553.0,107.7 563.7,112.3 574.5,118.0 585.2,105.7 595.9,122.5 606.7,122.9 617.4,140.1 628.2,138.7 638.9,143.1 649.7,136.1 660.4,153.7 671.1,167.4 681.9,177.9 692.6,168.0 703.4,166.6 714.1,175.4 724.9,177.2 735.6,171.3 746.3,194.0 757.1,175.9 767.8,194.5 778.6,205.3 789.3,202.0 800.1,207.1 810.8,211.1 821.5,189.3 832.3,202.7 843.0,208.8 853.8,242.2 864.5,227.1 875.3,234.0 886.0,235.0" stroke="var(--color-ok)" stroke-width="1.9" stroke-linejoin="round"/>
        <polyline points="510.0,77.7 520.7,79.8 531.5,85.9 542.2,104.5 553.0,107.8 563.7,111.1 574.5,116.3 585.2,105.9 595.9,121.6 606.7,121.0 617.4,139.0 628.2,135.6 638.9,144.8 649.7,135.2 660.4,152.9 671.1,165.1 681.9,175.5 692.6,164.7 703.4,165.1 714.1,172.4 724.9,175.4 735.6,168.2 746.3,191.2 757.1,174.3 767.8,190.2 778.6,202.0 789.3,195.3 800.1,202.5 810.8,206.0 821.5,184.2 832.3,195.3 843.0,203.3 853.8,236.6 864.5,223.2 875.3,230.8 886.0,226.4" stroke="var(--color-warn)" stroke-width="1.8" stroke-linejoin="round"/>
        <polyline points="510.0,75.5 520.7,71.4 531.5,81.4 542.2,100.2 553.0,104.8 563.7,103.6 574.5,106.9 585.2,98.5 595.9,116.6 606.7,113.5 617.4,134.8 628.2,126.9 638.9,138.3 649.7,135.0 660.4,144.6 671.1,159.4 681.9,164.1 692.6,155.1 703.4,154.1 714.1,161.0 724.9,166.8 735.6,159.2 746.3,181.1 757.1,156.5 767.8,166.1 778.6,185.1 789.3,175.3 800.1,182.6 810.8,190.4 821.5,164.8 832.3,175.7 843.0,184.3 853.8,203.8 864.5,188.0 875.3,194.1 886.0,201.9" stroke="var(--color-fail)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round"/>
        <rect x="706" y="88" width="168" height="36" fill="var(--color-fail-tint)" stroke="var(--color-fail)" stroke-width="0.9"/>
        <text x="790" y="103" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="middle">BF16-RTN STALL GAP</text>
        <text x="790" y="117" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">+0.110 nats vs. FP32 master</text>
        <line x1="874" y1="124" x2="884" y2="196" stroke="var(--color-fail)" stroke-width="0.9" stroke-dasharray="2 2"/>
        <line x1="62" y1="308" x2="886" y2="308" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="66" y1="323" x2="86" y2="323" stroke="var(--color-text)" stroke-width="2"/>
        <text x="91" y="326" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">FP32 master</text>
        <line x1="176" y1="323" x2="196" y2="323" stroke="var(--color-fail)" stroke-width="2" stroke-dasharray="4 2"/>
        <text x="201" y="326" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9">BF16-RTN (no SR)</text>
        <line x1="316" y1="323" x2="336" y2="323" stroke="var(--color-ink-slate)" stroke-width="2"/>
        <text x="341" y="326" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9">AdamW BF16-SR</text>
        <line x1="444" y1="323" x2="464" y2="323" stroke="var(--color-ok)" stroke-width="2.2"/>
        <text x="469" y="326" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9">ZipSR ZE-EDEN</text>
        <line x1="572" y1="323" x2="592" y2="323" stroke="var(--color-warn)" stroke-width="2"/>
        <text x="597" y="326" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9">ZipSR Update-SR</text>
        <line x1="714" y1="323" x2="734" y2="323" stroke="var(--color-ink-plum)" stroke-width="1.6" stroke-dasharray="2 2"/>
        <text x="739" y="326" fill="var(--color-ink-plum)" font-family="var(--font-mono)" font-size="9">4-bit State-RTN</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Exact 500-step training loss trajectories from <code>results_rtx5070ti.json</code> (RTX 5070 Ti, 100% PyTorch-free, single 454-node <code>CUDAGraph</code>). Left: full convergence from <code>6.86</code> to <code>0.59</code> nats. Right: zoomed tail (steps 150&ndash;500), where <code>adamw_bf16_rtn</code> visibly peels away by <code>+0.110</code> nats as cosine LR enters the sub-ULP zone, while <code>1.0625 B/p</code> ZipSR variants track FP32 master closely.</figcaption>
</figure>

Here is the complete 6-way table with every variant reported transparently:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Optimiser Variant</th>
      <th class="num">State<br><span class="th-unit">(MiB)</span></th>
      <th class="num">Bytes /<br><span class="th-unit">param</span></th>
      <th class="num">State<br><span class="th-unit">ratio</span></th>
      <th class="num">Final<br><span class="th-unit">loss</span></th>
      <th class="num">Epoch mean<br><span class="th-unit">(last 64)</span></th>
      <th class="num">Gap vs.<br><span class="th-unit">FP32</span></th>
      <th class="num">Step<br><span class="th-unit">(ms)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>adamw_fp32_master</code><br><span class="cmp-note">FP32 master + m + v</span></td>
      <td class="num">33.03</td>
      <td class="num">12.001</td>
      <td class="num">1.00&times;</td>
      <td class="num">0.59012</td>
      <td class="num"><strong>0.63734</strong></td>
      <td class="num">0.00000</td>
      <td class="num">2.096</td>
    </tr>
    <tr>
      <td class="nowrap"><code>adamw_bf16_rtn</code><br><span class="cmp-note">BF16 weights, no SR</span></td>
      <td class="num">22.02</td>
      <td class="num">8.001</td>
      <td class="num">1.50&times;</td>
      <td class="num">0.69641</td>
      <td class="num cell-bad-2">0.74689</td>
      <td class="num cell-bad-2">+0.10955</td>
      <td class="num">2.084</td>
    </tr>
    <tr>
      <td class="nowrap"><code>adamw_bf16_sr</code><br><span class="cmp-note">Masterless BF16-SR</span></td>
      <td class="num">22.02</td>
      <td class="num">8.001</td>
      <td class="num">1.50&times;</td>
      <td class="num">0.58855</td>
      <td class="num cell-good-2">0.63671</td>
      <td class="num cell-good-2">-0.00063</td>
      <td class="num">2.085</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_naive_rtn</code><br><span class="cmp-note">4-bit state-RTN + BF16-SR</span></td>
      <td class="num cell-good-2">2.93</td>
      <td class="num cell-good-2">1.064</td>
      <td class="num cell-good-3">11.28&times;</td>
      <td class="num">0.59522</td>
      <td class="num cell-good-1">0.64173</td>
      <td class="num cell-good-1">+0.00439</td>
      <td class="num">2.071</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_ze_eden</code><br><span class="cmp-note">4-bit ZE-EDEN + BF16-SR</span></td>
      <td class="num cell-good-2">2.93</td>
      <td class="num cell-good-2">1.064</td>
      <td class="num cell-good-3">11.28&times;</td>
      <td class="num">0.59520</td>
      <td class="num cell-good-1">0.64450</td>
      <td class="num cell-good-1">+0.00716</td>
      <td class="num">2.109</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_update_sr</code><br><span class="cmp-note">4-bit Update-SR + BF16-SR</span></td>
      <td class="num cell-good-2">2.93</td>
      <td class="num cell-good-2">1.064</td>
      <td class="num cell-good-3">11.28&times;</td>
      <td class="num">0.62127</td>
      <td class="num cell-good-1">0.66059</td>
      <td class="num">+0.02325</td>
      <td class="num">2.113</td>
    </tr>
  </tbody>
</table>
</div>

**An honest note on `zipsr_naive_rtn` in this sweep:** on this compact 2.89M-parameter, 500-step
run, `zipsr_naive_rtn` also converged cleanly (`+0.0044` nats vs. FP32 master), right alongside
`zipsr_ze_eden` (`+0.0072` nats) and ahead of `zipsr_update_sr` (`+0.0233` nats, which reflects the
variance of stochastic *v* rounding over a short 500-step horizon). Why? Because in a dense 2.89M
model trained for 500 steps, almost all active weights move quickly away from *v* ≈ 0 before
state-space RTN can accumulate drift. The regime where **Li et al.** and **A2O Labs** demonstrate
Update-SR's and ZE-EDEN's decisive advantage is long-horizon, multi-billion-token LLM pretraining
and large sparse vocabularies — precisely where rare-token rows linger in the *v* ≈ 0 zone and
cumulative state-quantisation bias erodes validation perplexity. Meanwhile, BF16 weight stochastic
rounding is already unmistakable at 500 steps: removing it stalls `adamw_bf16_rtn` by a full
**`+0.110` nats**.

### 4.2 Three-GPU Blackwell scoreboard & PyTorch 2.13 comparison {#three-gpu-scoreboard}

Next, we timed standalone optimiser steps inside captured CUDA graphs with full L2 flushes before
every trial (`64 MiB` on RTX 5070 Ti, `128 MiB` on B200 and B300) at both `16.78M` (`4096 × 4096`)
and `67.11M` (`8192 × 8192`) parameters:

<div class="bench-panel bench-panel-wide" aria-label="Three-Blackwell-GPU visual scoreboard for ZipSR-AdamW across RTX 5070 Ti, NVIDIA B200, and NVIDIA B300">
  <div class="bench-legend" aria-label="Scoreboard bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Baseline / reference bar = 100%</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>ZipSR / hardware-SR comparison (shorter = faster or smaller)</span>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">RTX 5070 Ti</div>
        <span class="gpu-card-meta">16 GB GDDR7 &middot; sm_120a &middot; $0.00</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>zipsr</code> vs. FP32 Master (67M)</span>
          <span class="mini-pair-gain">2.19&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti 67.11M parameters: FP32 master 2481.15 microseconds reduced to 1132.54 microseconds with ZipSR Update-SR (2.19x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">2,481 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 45.65%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1,133 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>ze_eden</code> vs. FP32 Master (67M)</span>
          <span class="mini-pair-gain">2.38&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti 67.11M parameters: FP32 master 2481.15 microseconds reduced to 1042.43 microseconds with ZipSR ZE-EDEN (2.38x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">2,481 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 42.01%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1,042 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>zipsr</code> vs. PyTorch BF16 (67M)</span>
          <span class="mini-pair-gain">1.11&times;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti 67.11M parameters: PyTorch fused BF16 1257.47 microseconds reduced to 1132.54 microseconds with ZipSR (1.11x faster)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">1,257 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 90.06%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1,133 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>TorchZipSR</code> vs. Pure Sleek</span>
          <span class="mini-pair-gain">0.54% &Delta;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="RTX 5070 Ti 67.11M parameters: TorchZipSRAdamW 1138.69 microseconds versus pure zero-PyTorch Sleek 1132.54 microseconds (0.54 percent delta)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">1,139 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 99.46%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1,133 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B200</div>
        <span class="gpu-card-meta">178 GB HBM3e &middot; sm_100 &middot; $0.068</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>zipsr</code> HW vs. SW SR (67M)</span>
          <span class="mini-pair-gain">+0.50% &Delta;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 67.11M parameters: ZipSR software bit-add SR 821.25 microseconds versus hardware cvt.rs 817.15 microseconds (0.50 percent delta)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">821.3 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 99.50%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">817.2 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>ze_eden</code> HW (67M)</span>
          <span class="mini-pair-gain">89.1 B/s</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 67.11M parameters: ZipSR HW 817.15 microseconds versus ZE-EDEN HW 753.63 microseconds (89.05 billion parameters per second)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">817.2 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 92.23%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">753.6 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>adamw_sr</code> HW vs. SW (67M)</span>
          <span class="mini-pair-gain">+0.48% &Delta;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B200 67.11M parameters: AdamW BF16-SR software 430.08 microseconds versus hardware cvt.rs 428.03 microseconds">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">430.1 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 99.52%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">428.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">State HBM at 67.11M</span>
          <span class="mini-pair-gain">11.29&times; less</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="67.11M optimiser state: 768 MiB FP32 master reduced to 68 MiB with ZipSR (11.29x smaller)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">768 MiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 8.85%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">68 MiB</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">NVIDIA B300</div>
        <span class="gpu-card-meta">268 GB HBM3e &middot; sm_103 &middot; $0.026</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>zipsr</code> HW vs. SW SR (67M)</span>
          <span class="mini-pair-gain">+0.52% &Delta;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 67.11M parameters: ZipSR software bit-add SR 792.58 microseconds versus hardware cvt.rs 788.48 microseconds (0.52 percent delta)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">792.6 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 99.48%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">788.5 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>ze_eden</code> HW (67M)</span>
          <span class="mini-pair-gain">92.0 B/s</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 67.11M parameters: ZipSR HW 788.48 microseconds versus ZE-EDEN HW 729.09 microseconds (92.04 billion parameters per second)">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">788.5 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 92.47%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">729.1 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>adamw_sr</code> HW vs. SW (67M)</span>
          <span class="mini-pair-gain">+0.98% &Delta;</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 67.11M parameters: AdamW BF16-SR software 405.50 microseconds versus hardware cvt.rs 401.57 microseconds">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">405.5 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 99.03%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">401.6 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">FP32 Master (67M HBM3e)</span>
          <span class="mini-pair-gain">6.70 TB/s</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NVIDIA B300 67.11M parameters: ZipSR HW 788.48 microseconds versus FP32 master 280.58 microseconds at 6.70 TB/s effective HBM3e bandwidth">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">788.5 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 35.58%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">280.6 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>All timings L2-flushed inside CUDA graphs:</strong> <code>16.78M</code> shows the exact same pattern &mdash; RTX 5070 Ti <code>zipsr</code> <code>290.82 &mu;s</code> (<code>2.13&times;</code> vs. FP32 <code>620.54 &mu;s</code>), <code>ze_eden</code> <code>268.29 &mu;s</code> (<code>2.31&times;</code>); B200 <code>zipsr</code> HW <code>210.98 &mu;s</code> vs. SW <code>212.99 &mu;s</code> (<code>+0.95%</code>); B300 <code>zipsr</code> HW <code>204.80 &mu;s</code> vs. SW <code>206.85 &mu;s</code> (<code>+1.00%</code>).
  </p>
</div>

Here is the full **`67.11M`-parameter** (`8192 × 8192`) table across all three GPUs, including
PyTorch `2.13` `torch.optim.AdamW(fused=True, capturable=True)`, `sleek.torch.AdamW`, and drop-in
`TorchZipSRAdamW`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Optimiser Variant<br><span class="th-unit">67.11M params (8192&times;8192)</span></th>
      <th class="num">State<br><span class="th-unit">(MiB)</span></th>
      <th class="num">RTX 5070 Ti<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">5070 Ti<br><span class="th-unit">vs. FP32</span></th>
      <th class="num">NVIDIA B200<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">NVIDIA B300<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">B300<br><span class="th-unit">(B p/s)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>adamw_fp32_master</code> <span class="cmp-note">(Sleek, 12 B/p)</span></td>
      <td class="num">768.0</td>
      <td class="num">2,481.15</td>
      <td class="num">1.00&times;</td>
      <td class="num cell-good-2">280.61</td>
      <td class="num cell-good-2">280.58</td>
      <td class="num">239.18</td>
    </tr>
    <tr>
      <td class="nowrap"><code>torch_fused_adamw_fp32</code> <span class="cmp-note">(PyTorch 2.13)</span></td>
      <td class="num">512.0*</td>
      <td class="num">2,472.96</td>
      <td class="num">1.00&times;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>adamw_bf16_sr</code> <span class="cmp-note">(Sleek SW / HW)</span></td>
      <td class="num">512.0</td>
      <td class="num">1,918.98</td>
      <td class="num">1.29&times;</td>
      <td class="num">428.03<br><span class="cmp-note">SW: 430.08</span></td>
      <td class="num">401.57<br><span class="cmp-note">SW: 405.50</span></td>
      <td class="num">167.12</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_torch_adamw_sr</code> <span class="cmp-note">(<code>sleek.torch</code>)</span></td>
      <td class="num">512.0</td>
      <td class="num">1,929.22</td>
      <td class="num">1.29&times;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>torch_fused_adamw_bf16</code> <span class="cmp-note">(PyTorch 2.13, RTN)</span></td>
      <td class="num">256.0</td>
      <td class="num">1,257.47</td>
      <td class="num">1.97&times;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>zipsr_update_sr</code></strong> <span class="cmp-note">(Sleek 1.0625 B/p)</span></td>
      <td class="num cell-good-3">68.0</td>
      <td class="num cell-good-2">1,132.54</td>
      <td class="num cell-good-2">2.19&times;</td>
      <td class="num">817.15<br><span class="cmp-note">SW: 821.25</span></td>
      <td class="num">788.48<br><span class="cmp-note">SW: 792.58</span></td>
      <td class="num">85.11</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>TorchZipSRAdamW</code></strong> <span class="cmp-note">(PyTorch drop-in)</span></td>
      <td class="num cell-good-3">68.0</td>
      <td class="num cell-good-2">1,138.69</td>
      <td class="num cell-good-2">2.18&times;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>zipsr_ze_eden</code></strong> <span class="cmp-note">(Sleek 1.0625 B/p)</span></td>
      <td class="num cell-good-3">68.0</td>
      <td class="num cell-good-3">1,042.43</td>
      <td class="num cell-good-3">2.38&times;</td>
      <td class="num">753.63</td>
      <td class="num">729.09</td>
      <td class="num">92.04</td>
    </tr>
  </tbody>
</table>
</div>

*\*`torch_fused_adamw_fp32` holds FP32 weights (`256 MiB`) directly plus `512 MiB` FP32 moments
(`12 B/p` combined weight + state). `torch_fused_adamw_bf16` stores `256 MiB` BF16 moments with
RTN — no stochastic rounding — yet Sleek `ZipSR` still beats it by **`1.11×`** (`1,132.54` vs.
`1,257.47 µs`) while using **`3.76×` less state** and preserving unbiased convergence. And drop-in
`TorchZipSRAdamW` (`1,138.69 µs`) stays within **`0.54%`** of zero-PyTorch Sleek.*

### 4.3 Honest physics: the GDDR7 vs. HBM3e roofline crossover {#roofline-crossover}

Look closely at the table above — there is a fascinating hardware roofline lesson hiding in plain
sight, and it is worth stating plainly rather than glossing over it:

- **On desktop GDDR7 (`RTX 5070 Ti`, `70` SMs, approx. `896 GB/s` → `12.8 GB/s per SM`):**
  Optimiser updates are fiercely memory-bandwidth-bound. Cutting memory traffic `3.45×` (from
  `28.0 B/p` for FP32 master down to `8.125 B/p` for 4-bit ZipSR) translates directly into a
  **`2.19×` (`zipsr`) to `2.38×` (`ze_eden`) wall-clock speedup**.
- **On data-centre HBM3e (`B200` / `B300`, `148` SMs, approx. `8.0 TB/s` → `54.1 GB/s per SM`):**
  Each SM is fed **`4.2×` more memory bandwidth** than on desktop GDDR7! At `54.1 GB/s/SM`, simple
  FP32-master AdamW rockets up to **`6.70 TB/s`** (`280.6 µs` for `67.11M` params), while 4-bit
  ZipSR's per-element NF4 + ZIP-SR `selp` decode, 4-level binary search, `sqrt`, warp-butterfly
  reduction, and `lowbias32` PRNG cross over into the **ALU-bound** regime at **`729–817 µs`**
  (`82–92 billion params/s`).

Does that make 4-bit ZipSR slow on B200 or B300? Not remotely: in real Transformer pretraining, the
optimiser step is a tiny fraction (`< 1–3%`) of a forward + backward pass (`< 0.82 ms` per 67M
parameters), whereas reclaiming **`10.94 GiB` of HBM per billion parameters** lets you increase
micro-batch size, lengthen context windows, or drop an entire ZeRO / FSDP sharding degree. Even
so, knowing where the GDDR7-to-HBM3e compute crossover sits is exactly the kind of ground truth you
only see when you measure on real desktop and data-centre silicon side by side.

### 4.4 What fits on a 16 GB workstation GPU {#what-fits-16gb}

Where `1.0625 B/param` changes what you can physically train is on a single 16 GB desktop card
(`15.2 GiB` usable after CUDA context overhead). Combining `ZipSRAdamW` with Sleek's chunked
`ag.linear_cross_entropy` (never materialising full `[B·T, V]` FP32 logits) and `ag.checkpoint`
static-slab activation packing shrinks total training VRAM dramatically — confirmed first by
Sleek's live pure-CPU `Trainer.plan_memory` verifier on a traced Transformer block + 32K LM head
(`483.01 → 42.77 MiB` optimiser state, `218.00 → 46.00 MiB` activation slab, `944.52 → 332.28 MiB`
total = **`2.84×` reduction**), and scaled across full `125M`, `350M`, and `1.2B` models:

<div class="bench-panel bench-panel-wide" aria-label="Full-step training VRAM budget for 125M, 350M, and 1.2B Transformers on a 16 GB GPU">
  <div class="bench-legend" aria-label="VRAM bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>FP32 master + materialised logits (OOM on 1.2B)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>AdamW BF16-SR + fused LCE + <code>ag.checkpoint</code></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>ZipSR-AdamW (1.0625 B/p) + fused LCE + <code>ag.checkpoint</code></span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">Total full-step training VRAM (16 GB GPU usable ceiling: 15.2 GiB)</div>
      <span class="visual-scale-note">Linear scale &middot; max 22.43 GiB</span>
    </div>
    <div class="bar-subhead bar-subhead-first">125M Transformer (123.6M params &middot; B=4, T=1024 &middot; V=50,257)</div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name">FP32 master + materialised <span class="bar-sub">(1.38 GiB opt &middot; 1.53 GiB logits)</span></span>
        <span class="bar-val">4.36 GiB</span>
      </div>
      <div class="bar-track" role="img" aria-label="125M FP32 master plus materialised logits: 4.36 GiB">
        <span class="bar-fill bar-fill-muted" style="width: 19.44%;"></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR + LCE + checkpoint</strong> <span class="bar-sub">(0.12 GiB opt &middot; 0.10 GiB logits)</span></span>
        <span class="bar-val bar-val-ok">0.91 GiB <span class="bar-mult bar-mult-ok">4.77&times; smaller</span></span>
      </div>
      <div class="bar-track" role="img" aria-label="125M ZipSR plus fused LCE and checkpoint: 0.91 GiB (4.77x smaller)">
        <span class="bar-fill bar-fill-ok" style="width: 4.06%;"></span>
      </div>
    </div>
    <div class="bar-subhead">350M Transformer (359.8M params &middot; B=2, T=1024 &middot; V=50,257)</div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name">FP32 master + materialised <span class="bar-sub">(4.02 GiB opt &middot; 0.77 GiB logits)</span></span>
        <span class="bar-val">7.46 GiB</span>
      </div>
      <div class="bar-track" role="img" aria-label="350M FP32 master plus materialised logits: 7.46 GiB">
        <span class="bar-fill bar-fill-muted" style="width: 33.26%;"></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR + LCE + checkpoint</strong> <span class="bar-sub">(0.36 GiB opt &middot; 0.10 GiB logits)</span></span>
        <span class="bar-val bar-val-ok">2.00 GiB <span class="bar-mult bar-mult-ok">3.74&times; smaller</span></span>
      </div>
      <div class="bar-track" role="img" aria-label="350M ZipSR plus fused LCE and checkpoint: 2.00 GiB (3.74x smaller)">
        <span class="bar-fill bar-fill-ok" style="width: 8.92%;"></span>
      </div>
    </div>
    <div class="bar-subhead">1.2B Llama-3.2-Class Transformer (1,235.8M params &middot; B=2, T=1024 &middot; V=128,256)</div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name">FP32 master + materialised <span class="bar-sub">(13.81 GiB opt &middot; 1.96 GiB logits)</span></span>
        <span class="bar-val bar-val-bad">22.43 GiB (OOM)</span>
      </div>
      <div class="bar-track" role="img" aria-label="1.2B FP32 master plus materialised logits: 22.43 GiB, out of memory on 16 GB GPU">
        <span class="bar-fill bar-fill-bad" style="width: 100%;"></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name">AdamW BF16-SR + LCE + checkpoint <span class="bar-sub">(9.21 GiB opt &middot; 0.76 GiB margin)</span></span>
        <span class="bar-val">14.44 GiB</span>
      </div>
      <div class="bar-track" role="img" aria-label="1.2B AdamW BF16-SR plus fused LCE and checkpoint: 14.44 GiB">
        <span class="bar-fill bar-fill-mid" style="width: 64.38%;"></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR + LCE + checkpoint</strong> <span class="bar-sub">(1.22 GiB opt &middot; 8.75 GiB spare headroom!)</span></span>
        <span class="bar-val bar-val-ok">6.45 GiB (FIT) <span class="bar-mult bar-mult-ok">3.48&times; smaller</span></span>
      </div>
      <div class="bar-track" role="img" aria-label="1.2B ZipSR plus fused LCE and checkpoint: 6.45 GiB, comfortably fits on a 16 GB GPU with 8.75 GiB headroom">
        <span class="bar-fill bar-fill-ok" style="width: 28.76%;"></span>
      </div>
    </div>
  </div>
</div>

---

## Act 5: Verifying on B200 & B300 for nine cents, honest trade-offs & reproduction {#nine-cents-and-repro}

One of the quiet joys of independent research today is that you never have to choose between
developing on your preferred primary workstation (whether that is an AMD/ROCm box or a desktop
GeForce card) and publishing camera-ready **NVIDIA B200 and B300** numbers in your paper or README.

Following our [pennies-per-verification workflow](/blog/remote-b200-for-pennies/), we compiled all
**14 Blackwell cubins** (`sm_100a`, `sm_103a`, `sm_100f`, `sm_103f`) plus `2` portable `sm_100f`
AOT `.so` kernels offline on a local CPU (`$0.00`), verified `0 B` spills and `100%` offline cache
hits on a local RTX 5070 Ti (`$0.00`), and then dispatched bare CUDA `13.5` containers on Modal —
zero PyTorch, zero remote `ptxas`, `scaledown_window=2`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Execution Stage</th>
      <th>Zone</th>
      <th class="num">Measured Time</th>
      <th class="num">Measured Cost</th>
      <th>What It Proves</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Offline precompile (<code>14</code> cubins + <code>2</code> AOT <code>.so</code>) &amp; <code>0 B</code> spill audit</td>
      <td class="nowrap">{{< zone "cpu" "Local CPU" >}}</td>
      <td class="num">&lt; 10 s</td>
      <td class="num cell-good-3">{{< yes "$0.00" >}}</td>
      <td><code>40</code> regs / <code>0 B</code> spills across 5 Blackwell targets; pure-CPU unit suite</td>
    </tr>
    <tr>
      <td>Dry-run offline cache check, 6-way convergence &amp; PyTorch 2.13 A/B</td>
      <td class="nowrap">{{< zone "gpu" "Local RTX 5070 Ti" >}}</td>
      <td class="num">&approx; 90 s</td>
      <td class="num cell-good-3">{{< yes "$0.00" >}}</td>
      <td>100% cache hit, sub-ULP proof, 500-step sweep, <code>2.19&times;&ndash;2.38&times;</code> GDDR7 speedup</td>
    </tr>
    <tr>
      <td>Live B200 qualification (HW <code>cvt.rs</code> vs. SW SR + 16M/67M L2-flushed)</td>
      <td class="nowrap">{{< zone "remote" "Modal B200" >}}</td>
      <td class="num">32.40 s wall<br><span class="cmp-note">2.39 s GPU worker</span></td>
      <td class="num cell-good-2">{{< yes "$0.0680" >}}<br><span class="cmp-note">$0.0021/s</span></td>
      <td>HW vs. SW SR parity (<code>0.95021</code>, <code>+0.50%</code>), HBM3e roofline on <code>sm_100</code></td>
    </tr>
    <tr>
      <td>Live B300 qualification (HW <code>cvt.rs</code> vs. SW SR + 16M/67M L2-flushed)</td>
      <td class="nowrap">{{< zone "remote" "Modal B300" >}}</td>
      <td class="num">10.57 s wall<br><span class="cmp-note">2.46 s GPU worker</span></td>
      <td class="num cell-good-2">{{< yes "$0.0264" >}}<br><span class="cmp-note">$0.0025/s</span></td>
      <td>HW vs. SW SR parity (<code>0.95021</code>, <code>+0.52%</code>), HBM3e roofline on <code>sm_103</code></td>
    </tr>
    <tr>
      <td><strong>Total cloud bill across both data-centre Blackwell generations</strong></td>
      <td class="nowrap"><strong>B200 + B300</strong></td>
      <td class="num"><strong>42.97 s wall</strong><br><span class="cmp-note">4.85 s GPU total</span></td>
      <td class="num cell-good-3"><strong>$0.0944</strong></td>
      <td>Reproducible JSON artefacts committed alongside the experiment</td>
    </tr>
  </tbody>
</table>
</div>

### Honest trade-offs

Every engineering choice carries boundaries worth stating upfront:

1. **128-element block padding on tiny 1-D norms:** Each quantisation block spans `128` elements,
   so small 1-D `RMSNorm` weights (`D = 256` or `768`) are negligible in absolute bytes, whereas
   very tiny scalar/bias tensors round up to one 128-element block (`136 B`). Keep small 1-D norms
   in FP32 parameters as standard practice (which our convergence sweep does).
2. **GDDR7 speedup vs. HBM3e compute crossover:** Expect a large wall-clock optimiser speedup
   (`2.19×–2.38×`) on GDDR7 / PCIe GPUs where bandwidth per SM is approx. `12–15 GB/s/SM`, and expect an
   ALU-bound sub-millisecond step (`729–817 µs` per `67M` params) traded for **`10.94 GiB/B` of HBM
   savings** on `8 TB/s` HBM3e data-centre GPUs.
3. **`sm_100a` portability trade-off:** Because hardware `cvt.rs.bf16x2.f32` only saves `0.5%–1.0%`
   inside a full optimiser step, prefer portable `sm_100f` / `sm_103f` cubins (`use_hw_cvt_rs=False`
   or explicit `target="sm_100f"`) whenever you want one compiled artefact to run cleanly across both
   B200 and B300.
4. **When FP32-master AdamW still wins:** If your model already fits comfortably in HBM with plenty
   of headroom and you want the absolute simplest, highest-throughput optimiser step (`6.70 TB/s` on
   B200/B300) with zero quantisation variance, classic FP32-master or masterless `AdamW BF16-SR`
   remains the right default.

### Using `ZipSRAdamW` — zero-PyTorch Sleek or drop-in PyTorch

Inside Sleek's pure zero-PyTorch [autograd trainer](/docs/autograd/), pass `ZipSRAdamW` via the
pluggable `optimizer=` factory — it captures cleanly into a single `CUDAGraph`:

```python
import sleek.autograd as ag
from zipsr_adamw import ZipSRAdamW

trainer = ag.Trainer(
    loss_fn,
    params=params_gpu,
    batch_specs=batch_specs,
    lr=4e-4,
    warmup_steps=25,
    total_steps=500,
    optimizer=lambda p: ZipSRAdamW(
        p, lr=4e-4, betas=(0.9, 0.95), mode="zipsr", seed=42
    ),
)
loss = trainer.step(batch)
```

Or drop `TorchZipSRAdamW` straight into an existing PyTorch harness — including inside
`torch.cuda.CUDAGraph` — within **`0.54%`** of zero-PyTorch Sleek's speed:

```python
import torch
from zipsr_adamw import TorchZipSRAdamW

opt = TorchZipSRAdamW(
    model.named_parameters(),
    lr=4e-4,
    betas=(0.9, 0.95),
    mode="zipsr",      # or "ze_eden"
    max_grad_norm=1.0,
)
opt.prepare()          # pre-allocates static state before CUDA Graph capture

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    opt.step()
```

### Reproduce every number in one checkout

```bash
git clone https://github.com/ologan/sleek-experiments.git
cd sleek-experiments/zipsr-adamw

# 1. CPU-only 0 B-spill compile audit & 16 GB VRAM budget ($0.00):
SLEEK_DSL_BLOCK=torch python bench_zipsr_adamw.py --compile-only

# 2. Local Blackwell convergence sweep + PyTorch 2.13 comparison ($0.00):
python bench_zipsr_adamw.py --with-torch

# 3. Precompile on CPU & verify live on Modal B200 + B300 (~$0.094 total):
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only
python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
```

### Acknowledgements

Our sincere thanks to **Hanyang Li, Shao Tang, Daniel Thomas Braithwaite, Gregory Dexter, Leonardo
Neves, Aman Gupta, Hiroto Udagawa, Abhishek Shivanna, Daniel Silva, and Rohan Ramanath**
([arXiv:2610.12444](https://arxiv.org/abs/2610.12444),
[`nubank/adamw4bit`](https://github.com/nubank/adamw4bit)) and to **Lngel Kyo / A2O Labs**
([`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw),
[`lngel/zipsr-adamw-benchmarks`](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks))
for publishing clear, principled, reproducible work in the open — making an independent cross-stack
Blackwell reproduction both straightforward and a pleasure to build.

*Measured on an NVIDIA GeForce RTX 5070 Ti 16 GB (`sm_120a`), NVIDIA B200 178 GB (`sm_100a` /
`sm_100f`, `$0.0680` on Modal), and NVIDIA B300 SXM6 AC 268 GB (`sm_103a` / `sm_103f`, `$0.0264`
on Modal), all running CUDA `13.5` and Sleek `0.1.3`. Explore the standalone experiment at
[github.com/ologan/sleek-experiments/tree/main/zipsr-adamw](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw),
our [autograd docs](/docs/autograd/), [`sleek-ptx`](/docs/ptx/), [Benchmarks](/benchmarks/),
[Changelog](/changelog/), and recent deep dives on
[Zero-Copy Triangle Attention](/blog/triangle-attention-on-sleek/),
[Parameterised CUDA Graphs](/blog/parameterized-cuda-graphs-cuda-135/), and
[Blackwell Locality Domains & Green Contexts](/blog/blackwell-locality-domains-green-contexts-cuda-135/).*
