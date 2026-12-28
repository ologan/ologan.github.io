---
title: "ZipSR-Muon on Blackwell (with A2O Labs): Breaking the 4-Bit Orthogonalisation Wall with INT8-RTN + UE8M0"
slug: "zipsr-muon-blackwell"
date: 2026-12-28T11:35:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Joint cross-stack study with A2O Labs (Lngel Kyo / a2o-labs/zipsr-adamw) across RTX 5070 Ti (Sleek v0.2.3) and air-gapped Modal B200: why 4-bit Muon momentum hits an orthogonalisation wall, how our shared 3.008 B/2D-param INT8-RTN + UE8M0 + Polar Express spec matches FP32 Muon at 124M–355M, live 1.0B 16 GiB fit vs. FP32-Muon OOM, 5/5 SHA-256 bit-exact parity, and A2O's Dion M_t + 2D PRNG gates."
displayTags: ["blackwell", "optimisers", "muon", "quantisation", "ptx", "modal"]
---
<div class="callout callout-warn" role="note" aria-label="Unlisted review draft notice">
  <p><span class="badge badge-draft">Unlisted Draft &middot; Joint A2O Labs Review</span> Part 2 of our Blackwell Optimiser Compression Trilogy is a joint cross-stack study with <strong>A2O Labs (Lngel Kyo / <a href="https://github.com/a2o-labs/zipsr-adamw"><code>a2o-labs/zipsr-adamw</code></a>)</strong>, now updated to <strong>Sleek <code>v0.2.3</code></strong> with live <code>1.0B</code> single-16 GiB fit + FP32-Muon OOM receipts in <a href="https://github.com/ologan/sleek-experiments/tree/main/zipsr-muon"><code>sleek-experiments/zipsr-muon/</code></a>.</p>
</div>

Can you compress **Muon**'s 2D momentum buffer to 4 bits the same way [ZipSR-AdamW](/blog/zipsr-adamw-scaling-355m-1b-blackwell/) compresses AdamW? Across two completely disjoint stacks — bare-metal Blackwell PTX in [Sleek](https://github.com/ologan/sleek) and Triton/PyTorch in `a2o-labs/zipsr-adamw` — both teams independently hit the exact same detective twist: **dropping FP32 master weights costs zero, whilst 4-bit Muon momentum crashes into a hard orthogonalisation wall.**

**TL;DR:**

- **The honest 4-bit failure:** `NF4`, `FP4-E2M1`, and `INT4` Muon momentum all degrade validation loss by **`+0.168` to `+0.275` nats** at `124M` (`+0.112` at `355M`) because Newton-Schulz and Polar Express amplify 4-bit quantisation noise in small singular directions toward unit norm. Yet removing the 4-byte FP32 master weight via BF16-SR costs **`−0.0014` nats** (free).
- **The shared `3.008 B/2D-param` breakthrough:** Deterministic row-wise block-128 **`INT8-RTN + UE8M0`** + 5-step **Polar Express** shatters the wall — matching FP32 Muon within **`+0.00230`** at `124M` (`100M` tok, beating FP32 AdamW by `−0.290`) and **`+0.00637`** at `355M` (`65.5M` tok, `17.5×` tighter than 4-bit NF4).
- **Live `1.0B` single-`16 GiB` fit proof (`Sleek v0.2.3`):** Cuts `1.0B` persistent optimiser state **`4.40×`** vs. FP32 Muon (`6.34×` vs. FP32 AdamW), training `1.0B` live on one RTX 5070 Ti at **`13.218 GiB` accounted (`0 B` plan error, `14.977 GiB` driver peak, `11.07 → 7.58` val drop, `0-bit` parity)** where isolated FP32-Master Muon hits live CUDA OOM (`19.117 GiB`).
- **Bit-portable cross-stack contract:** **`5/5` SHA-256 bit-exact parity** on A2O Labs' golden blocks (live `sm_120a` PTX), **`4/4` PASS** on A2O's 2D Marchenko-Pastur PRNG gate, `1.069×` faster `v0.2.3` RTX 5070 Ti step (`19.51 ms`), and air-gapped Modal B200 execution (`3.07 / 11.42 / 38.46 ms`, `0` runtime `ptxas` calls).

<div class="bench-panel bench-panel-wide" aria-label="ZipSR-Muon INT8-RTN + UE8M0 executive scorecard across per-parameter memory footprint, FineWeb-10B convergence, live 1.0B 16 GiB fit, and Modal B200 speed">
  <div class="bench-legend" aria-label="Scorecard colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>ZipSR-Muon <code>INT8-RTN + UE8M0</code> (Sleek)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master copy / 4-bit wall / live OOM</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>FP32 momentum <code>B</code> (or AdamW <code>m + v</code>)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>BF16 weights / FP32 baseline</span></span>
  </div>
  <div class="visual-block" style="margin-bottom: 1.15rem;">
    <div class="visual-block-head">
      <div class="bench-block-title">2D Trunk Memory Footprint: BF16 Weights + Optimiser State</div>
      <span class="visual-scale-note">Linear scale &middot; max 14.0 B/param</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(12.00 B/p state: 4B master + 8B m,v)</span></span>
        <span class="bar-val">14.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 14.00 bytes per parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 57.14%;"><span>8B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master Muon</strong> <span class="bar-sub">(8.00 B/2D-p state: 4B master + 4B FP32 B)</span></span>
        <span class="bar-val">10.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master Muon uses 10.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Masterless BF16-SR + FP32 B</strong> <span class="bar-sub">(4.00 B/2D-p state &middot; &minus;0.0014 nats vs. FP32 Muon)</span></span>
        <span class="bar-val">6.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Masterless BF16-SR with FP32 momentum uses 6.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-Muon INT8-RTN + UE8M0</strong> <span class="bar-sub">(1.0078 B/2D-p state &middot; 1B int8 + 1/128B UE8M0)</span></span>
        <span class="bar-val bar-val-ok">3.008 B/p <span class="bar-mult bar-mult-ok">7.94&times; less 2D state</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-Muon INT8-RTN plus UE8M0 uses 3.008 bytes per 2D parameter, 7.94 times smaller 2D state">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg bar-fill-ok" style="width: 7.20%; min-width: 58px;"><span>1.008B</span></span>
      </div>
    </div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">1. Orthogonalisation Fidelity</div>
        <div class="gpu-card-meta">FineWeb-10B &middot; 124M &amp; 355M</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">124M 100M-tok val (&darr;)</span><span class="mini-pair-gain">+0.0023 vs M0</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">AdamW 4.389</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 93.3%;"></span></div><span class="mini-bar-tag">FP32-M 4.096</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 93.4%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">INT8-M 4.099</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M 65.5M-tok gap (&darr;)</span><span class="mini-pair-gain">17.5&times; vs NF4</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">NF4 +0.1116</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 5.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">INT8 +0.0064</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">PE vs NS-5 INT8 gap (&darr;)</span><span class="mini-pair-gain">4.94&times; tighter</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">NS-5 +0.0190</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 20.3%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">PE +0.0038</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">2. Live 1.0B Single-16 GiB Fit</div>
        <div class="gpu-card-meta">Sleek v0.2.3 &middot; RTX 5070 Ti &middot; 0 B err</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B persistent opt state</span><span class="mini-pair-gain">4.40&times; less</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 7.64 GiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 22.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">INT8 1.74 GiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B live GPU memory</span><span class="mini-pair-gain">FITS 14.98G drv</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">19.12G LIVE OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 78.3%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">13.22G acct / FIT</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Live 1.0B 20-step val</span><span class="mini-pair-gain">&minus;3.49 nats</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">s0 11.070</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 68.5%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">s20 7.581</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">3. Air-Gapped Modal B200</div>
        <div class="gpu-card-meta">0 ptxas calls &middot; cvt.rs + CLC PDL</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">124M step (194 nodes)</span><span class="mini-pair-gain">0-bit parity</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 8.0%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">3.07 ms (4b 2.78)</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M step (688 nodes)</span><span class="mini-pair-gain">0-bit parity</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 29.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">11.42 ms (4b 10.08)</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B step (1,828 nodes)</span><span class="mini-pair-gain">6.44 GiB used</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">38.46 ms (4b 36.53)</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Why 2D compression unlocks large single-GPU Muon runs:</strong> Keeping full FP32 <code>Emb32/LN32</code> protection means <code>124M</code> compresses only <code>68.2%</code> of parameters (<code>2.06&times;</code> persistent). By <code>355M</code> (<code>85.1%</code> 2D) it reaches <code>3.25&times;</code> persistent, and by <code>1.0B</code> (<code>91.9%</code> 2D) it hits <code>4.40&times;</code> vs. FP32 Muon and <code>6.34&times;</code> vs. FP32 AdamW — verified live on RTX 5070 Ti at <code>13.22 GiB</code> accounted / <code>14.98 GiB</code> driver peak vs. live <code>19.12 GiB</code> FP32-Muon OOM.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">3.008 B/p</div>
    <div class="metric-label">2D weights + INT8-RTN state<br><code>7.94&times;</code> less 2D state vs. FP32 Muon</div>
  </div>
  <div class="metric">
    <div class="metric-val">+0.0023 nat</div>
    <div class="metric-label">124M 100M-tok FineWeb gap<br><code>+0.0011</code> w/ Kahan &middot; <code>&minus;0.290</code> vs. AdamW</div>
  </div>
  <div class="metric">
    <div class="metric-val">14.98 GiB</div>
    <div class="metric-label">Live 1.0B RTX 5070 Ti peak<br><code>0 B</code> plan err &middot; FP32 Muon <code>19.12 GiB</code> OOM</div>
  </div>
  <div class="metric">
    <div class="metric-val">5 / 5</div>
    <div class="metric-label">SHA-256 A2O golden parity<br>live <code>sm_120a</code> PTX &middot; <code>19.51 ms</code> (<code>1.069&times;</code>)</div>
  </div>
</div>

<nav class="trilogy-nav" aria-label="Blackwell Optimiser Compression Trilogy">
  <div class="trilogy-nav-head">
    <span class="trilogy-nav-label">Blackwell Optimiser Compression Trilogy</span>
    <span class="trilogy-nav-sub">Ologan (Sleek v0.2.3) &times; A2O Labs &middot; Zero PyTorch &middot; Unlisted Review Drafts</span>
  </div>
  <div class="trilogy-grid">
    <a class="trilogy-card" href="/blog/zipsr-adamw-scaling-355m-1b-blackwell/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 1 · AdamW</span>
      </div>
      <div class="trilogy-card-title">ZipSR-AdamW (124M → 1.0B)</div>
      <div class="trilogy-card-metric">6.18× less state · 1.94 B/p · 16 GiB fit</div>
      <p class="trilogy-card-takeaway">4-bit preconditioner-space states scale monotonically from 124M to 1.0B, unlock 1.0B on a single 16 GiB GPU, and accelerate B200 MXFP8.</p>
      <span class="trilogy-card-cta">Read draft &rarr;</span>
    </a>
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2 · Muon</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon (INT8-RTN + UE8M0)</div>
      <div class="trilogy-card-metric">3.008 B/2D-p · +0.0023 nat · 5/5 SHA-256</div>
      <p class="trilogy-card-takeaway">Why 4-bit Muon hits an orthogonalisation wall, how shared INT8-RTN + UE8M0 + Polar Express shatters it, and live 1.0B 16 GiB fit.</p>
    </div>
    <a class="trilogy-card" href="/blog/zipsr-dion-blackwell/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 3 · Dion</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Dion (Decoupled M⊥)</div>
      <div class="trilogy-card-metric">ρ⊥ 1.0025 · 1.341 B/2D-p · 1.89× BF16-I/O</div>
      <p class="trilogy-card-takeaway">Fixing coupled block-scale inflation with decoupled BF16 (P, R) + INT8-RTN M⊥ and 120/120 zero-spill pure-PTX Blackwell kernels.</p>
      <span class="trilogy-card-cta">Read draft &rarr;</span>
    </a>
  </div>
</nav>

This report is a **joint study with A2O Labs (Lngel Kyo, [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**, building on **A2O Labs' ZipSR-AdamW** ([arXiv:2612.32866](https://arxiv.org/abs/2612.32866)) and **ZIP-SR / ZE-EDEN** ([Li et al., arXiv:2610.12444](https://arxiv.org/abs/2610.12444)). Working across two completely disjoint stacks — bare-metal Blackwell PTX in [Sleek](https://github.com/ologan/sleek) (zero PyTorch, zero Triton) and Triton/PyTorch `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`) paired with the `ZipSRKernelBackend` protocol (`scalar_abi="sleek"`) in `a2o-labs/zipsr-adamw` — we locked one **100% bit-portable `3.008 B/2D-param` checkpoint specification** backed by A2O Labs' `5/5` SHA-256 golden suite, Dion `M_t` error-feedback oracle, and 2D Marchenko-Pastur PRNG gate.

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; joint study with A2O Labs covering the 4-bit failure, our shared bit-portable <code>INT8-RTN + UE8M0</code> spec, 124M and 355M pretraining, live 1.0B 16 GiB fit proof, Blackwell PTX / B200 engineering, and cross-stack verification:</p>
  <ol>
    <li><a href="#four-bit-wall">The honest failure: why 4-bit Muon momentum hits an orthogonalisation wall</a></li>
    <li><a href="#winning-recipe">The shared recipe with A2O Labs: <code>INT8-RTN + UE8M0</code> + Polar Express + tail-Kahan</a></li>
    <li><a href="#fineweb-pretraining">End-to-end FineWeb-10B pretraining: 124M (100M tok) &amp; 355M (65.5M tok)</a></li>
    <li><a href="#honest-memory-accounting">Honest memory accounting &amp; live <code>v0.2.3</code> <code>1.0B</code> single-16 GiB fit proof</a></li>
    <li><a href="#blackwell-b200-engineering">Sleek <code>v0.2.3</code> microbench, air-gapped B200 execution &amp; zero-recapture tail-Kahan</a></li>
    <li><a href="#cross-stack-and-dion">Joint verification with A2O Labs: 5/5 SHA-256 parity, Dion <code>M_t</code> oracle &amp; 2D PRNG gate</a></li>
    <li><a href="#source-and-reproduce">Source code, raw JSON receipts &amp; reproducing every table</a></li>
  </ol>
</nav>

---

## 1. The Honest Failure: Why 4-Bit Muon Momentum Hits an Orthogonalisation Wall {#four-bit-wall}

After 4-bit **ZipSR-AdamW** matched FP32 AdamW across 2.1 billion tokens ([124M study](/blog/zipsr-adamw-gpt2-124m-2b-b200/)) and scaled cleanly through `1.0B` ([Part 1](/blog/zipsr-adamw-scaling-355m-1b-blackwell/)), the natural next question was obvious: *can we compress **Muon**'s 2D momentum buffer `B` to 4 bits the exact same way?*

In AdamW, each coordinate is updated elementwise, so independent blockwise 4-bit quantisation noise averages harmlessly across steps. **Muon is fundamentally different.** Before updating a 2D weight matrix, Muon passes its momentum buffer `B` through a 5-step odd matrix polynomial (**Newton-Schulz** or **Polar Express**, [Amsel et al., arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) that approximates the matrix sign function `msign(B) = U Vᵀ`, mapping *every* non-zero singular value `σ_i(B)` toward `1`.

{{< primer tone="ochre" label="Mechanism · Why Orthogonalisation Amplifies 4-Bit Momentum Noise" >}}
Suppose a 2D momentum matrix `B` has condition number `κ = σ_max / σ_min ≈ 100–1000`, which is routine in transformer projections. Storing `B` in 4-bit (`NF4`, `FP4-E2M1`, or `INT4`, block-128) introduces an isotropic perturbation `E_q` whose singular values sit right on top of `B`'s small singular values (`σ_min(B) ≈ σ(E_q)`).

Inside `msign(B + E_q)`, Newton-Schulz / Polar Express cannot distinguish small-singular-value signal from 4-bit noise — it amplifies **both** toward unit singular value `1`. Worse still, **stochastic rounding (SR)** injects `≈ 1.4×` more Frobenius noise (`||E_q||_F`) than deterministic Round-to-Nearest-Even (**RTN**), making every orthogonalised step noisier.
{{< /primer >}}

A **pure-CPU spectral perturbation oracle** (`||msign(B + E_q) − msign(B)||_F` on `64 × 128` matrices at `κ ∈ {10, 100, 1000}`) followed by a **17-arm GPT-2 124M FineWeb-10B ablation** (`39.32M` tokens/arm, `mxfp8_hybrid`, RTX 5070 Ti) exposed two crisp facts:

1. **Masterless BF16-SR weights are free (`−0.00137` nats):** Keeping `B` in FP32 whilst dropping the 4-byte FP32 master weight via BF16-SR reached **`4.90663`** vs. **`4.90800`** for full FP32-master Muon.
2. **Every 4-bit momentum format hits a hard wall (`+0.168` to `+0.275` nats), and deterministic RTN beats SR on every format:** Across `NF4`, `FP4-E2M1`, and `INT4`, 4-bit momentum degraded val loss by **`+0.168` to `+0.215`** under RTN and **`+0.246` to `+0.275`** under SR. Even adding `bf16_int8_kahan`, NorMuon, CWD, and `split_qkv` (`5.07359`) could not rescue a 4-bit momentum buffer — because the corruption occurs *upstream*, inside the polar factor itself.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel chart of the 124M FineWeb-10B ablation: left panel compares momentum quantisation loss gaps showing INT8-RTN + UE8M0 with Polar Express at +0.0038 nats versus +0.0190 for Vanilla NS-5 and +0.169 to +0.277 for 4-bit formats; right panel plots CPU spectral perturbation at kappa=100 against real 124M validation loss showing exact Spearman rank correlation rho=1.000 across all six formats">
<svg viewBox="0 0 920 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="20" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600"><tspan fill="var(--color-fail)" text-decoration="underline">4-Bit Momentum Wall</tspan> (124M, 39.3M tok)</text>
        <text x="20" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">FINEWEB VAL GAP Δ VS. MATCHING FP32-B BASELINE (LOWER IS BETTER)</text>
        <text x="524" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">CPU Spectral Oracle (<tspan fill="var(--color-ok)" text-decoration="underline">ρ = 1.000</tspan>)</text>
        <text x="524" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">6-FOR-6 EXACT RANK MATCH · POLAR EXPRESS · κ = 100</text>
        <line x1="172" y1="54" x2="172" y2="256" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="261.3" y1="54" x2="261.3" y2="256" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
        <line x1="350.6" y1="54" x2="350.6" y2="256" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
        <line x1="422" y1="54" x2="422" y2="256" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
        <text x="172" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">0.00</text>
        <text x="261.3" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">+0.10</text>
        <text x="350.6" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">+0.20</text>
        <text x="422" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">+0.28</text>
        <text x="297" y="285" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">FineWeb val loss penalty (nats)</text>
        <text x="164" y="72" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">INT8-RTN (PE)</text>
        <rect x="172" y="61" width="4" height="16" fill="var(--color-ok)"/>
        <text x="182" y="72" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9" font-weight="600">+0.0038 (M6 vs M1)</text>
        <text x="164" y="100" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">INT8-RTN (NS-5)</text>
        <rect x="172" y="89" width="16.9" height="16" fill="var(--color-warn)"/>
        <text x="195" y="100" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9">+0.0190 (4.94× wider)</text>
        <text x="164" y="128" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4-bit NF4-RTN</text>
        <rect x="172" y="117" width="151.0" height="16" fill="var(--color-accent)"/>
        <text x="328" y="128" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9">+0.1691</text>
        <text x="164" y="156" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4-bit E2M1-RTN</text>
        <rect x="172" y="145" width="180.1" height="16" fill="var(--color-accent)"/>
        <text x="357" y="156" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9">+0.2017</text>
        <text x="164" y="184" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4-bit INT4-RTN</text>
        <rect x="172" y="173" width="193.0" height="16" fill="var(--color-accent)"/>
        <text x="370" y="184" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9">+0.2162</text>
        <text x="164" y="212" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4-bit NF4-SR</text>
        <rect x="172" y="201" width="221.3" height="16" fill="var(--color-fail)"/>
        <text x="398" y="212" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9">+0.2478</text>
        <text x="164" y="240" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4-bit E2M1-SR</text>
        <rect x="172" y="229" width="246.9" height="16" fill="var(--color-fail)"/>
        <text x="415" y="240" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="end">+0.2766</text>
        <rect x="524" y="54" width="352" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="524" y1="102" x2="876" y2="102" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="524" y1="150" x2="876" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="524" y1="198" x2="876" y2="198" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="641.3" y1="54" x2="641.3" y2="246" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="758.7" y1="54" x2="758.7" y2="246" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="516" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.20</text>
        <text x="516" y="105" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.12</text>
        <text x="516" y="153" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.04</text>
        <text x="516" y="201" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.96</text>
        <text x="516" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.88</text>
        <text x="524" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">0.0</text>
        <text x="641.3" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">2.0</text>
        <text x="758.7" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">4.0</text>
        <text x="876" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">6.0</text>
        <text x="700" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">CPU spectral perturbation ||msign(B+Eq) − msign(B)||_F</text>
        <line x1="524" y1="229.2" x2="876" y2="229.2" stroke="var(--color-ink-slate)" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="870" y="241" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">FP32 Muon M0 (4.908)</text>
        <polyline points="565.8,227.7 776.6,128.5 801.9,109.0 804.4,100.3 821.0,81.3 841.4,64.1" stroke="var(--color-border-strong)" stroke-width="1.5" stroke-dasharray="3 2"/>
        <circle cx="565.8" cy="227.7" r="4.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
        <circle cx="776.6" cy="128.5" r="3.8" fill="var(--color-accent)"/>
        <circle cx="801.9" cy="109.0" r="3.8" fill="var(--color-accent)"/>
        <circle cx="804.4" cy="100.3" r="3.8" fill="var(--color-accent)"/>
        <circle cx="821.0" cy="81.3" r="3.8" fill="var(--color-fail)"/>
        <circle cx="841.4" cy="64.1" r="3.8" fill="var(--color-fail)"/>
        <rect x="576" y="186" width="144" height="32" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
        <text x="648" y="199" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">INT8-RTN + UE8M0</text>
        <text x="648" y="211" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">pert 0.71 · val 4.9105</text>
        <text x="768" y="135" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">NF4-RTN</text>
        <text x="794" y="117" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">E2M1-RTN</text>
        <text x="795" y="98" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">INT4-RTN</text>
        <text x="812" y="83" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">NF4-SR</text>
        <text x="832" y="67" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">E2M1-SR</text>
        <line x1="20" y1="298" x2="876" y2="298" stroke="var(--color-border)" stroke-width="0.8"/>
        <rect x="24" y="307" width="12" height="8" fill="var(--color-ok)"/>
        <text x="42" y="314" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8">INT8-RTN + UE8M0 (Polar Express)</text>
        <rect x="248" y="307" width="12" height="8" fill="var(--color-warn)"/>
        <text x="266" y="314" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8">INT8-RTN (Vanilla NS-5)</text>
        <rect x="422" y="307" width="12" height="8" fill="var(--color-accent)"/>
        <text x="440" y="314" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.8">4-bit RTN (wall)</text>
        <rect x="556" y="307" width="12" height="8" fill="var(--color-fail)"/>
        <text x="574" y="314" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.8">4-bit SR (noisy + wall)</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Left: exact momentum quantisation penalty (<code>&Delta;</code> vs. matching BF16-SR + FP32-<code>B</code> baseline) across the 124M FineWeb-10B screen (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json"><code>results_zipsr_muon_screen124m.json</code></a>). Right: our pure-CPU spectral perturbation oracle (<code>&kappa; = 100</code>) predicts the exact validation-loss ranking of all six Polar Express formats (<code>6-for-6</code>, Spearman <code>&rho; = 1.000</code>).</figcaption>
</figure>

---

## 2. The Shared Recipe with A2O Labs: `INT8-RTN + UE8M0` + Polar Express + Tail-Kahan {#winning-recipe}

Once both teams independently diagnosed the `0`-cost BF16-SR masterless result and the 4-bit orthogonalisation wall, we collaborated with **Lngel Kyo / A2O Labs** to lock one **`3.008 B/2D-param`** specification — guaranteeing **100% bit-portable checkpoints** between Sleek's bare-metal Blackwell PTX (`ZipSRMuon`) and `a2o-labs/zipsr-adamw`'s Triton `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`, with `scalar_abi="sleek"` on the `ZipSRKernelBackend` protocol):

1. **Masterless BF16-SR weights (`2.00 B/2D-p`):** Drops the 4-byte FP32 master at zero quality cost (`−0.0014` nats), using hardware `cvt.rs.bf16x2.f32` on `sm_100a` and IEEE-safe software bit-add SR on `sm_120a`/`sm_100f`/`sm_103f`. Optional **ULP-relative signed `int8` Kahan** (`+1.0 B/2D-p`) can run permanently or hot-swap at cooldown with zero graph recapture.
2. **Deterministic row-wise block-128 `INT8-RTN + UE8M0` momentum (`1.0078 B/2D-p`):** Each 128-element row block stores `128` signed `int8` values (`[−127, +127]`) plus **one** unsigned `UE8M0` power-of-two exponent byte (`e8m0 = clamp(ceil(log2(max|B|/127)) + 127, 0, 254)`), rounded with IEEE-754 **ties-to-even** (`cvt.rni.s32.f32` / `np.rint`) and a locked zero-block sentinel (`amax == 0 ⇒ UE8M0 = 127, s = 1.0, q = 0`). Total 2D footprint including BF16 weights: **`3.008 B/2D-param`** — **`7.94×` smaller** 2D state than FP32 Muon (`8.00 B/2D-p`) and **`11.91×` smaller** than FP32 AdamW.
3. **Zero-quantisation fresh Nesterov in registers:** Inside the single-pass fused unpack kernel (`muon_int8_e8m0_ema_unpack_ptx`, `≤ 40` regs, `0 B` spills across all 5 Blackwell targets), `B_new = β·B_old + (1 − β)·g_clipped` and the Nesterov look-ahead `X_raw = (1 − β)·g_clipped + β·B_new` are formed in FP32 registers and written straight to BF16 chunk scratch *before* `B_new` is quantised back to `INT8-RTN + UE8M0`.
4. **5-step Polar Express beats Vanilla NS-5 by `4.94×` on INT8 fidelity:** In a clean `2 × 2` grid `{Vanilla NS-5, Polar Express} × {FP32 B, INT8-RTN + UE8M0}` (`39.3M` tokens), Polar Express starts ahead on FP32 `B` (`4.90663` vs. `4.92157`) and suffers a **`4.94×` smaller** INT8 quantisation gap (`+0.00384` vs. `+0.01896`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>2&times;2 Attribution Arm<br><span class="th-unit">124M &middot; 39.32M tok &middot; BF16-SR weights</span></th>
      <th>Orthogonaliser<br><span class="th-unit">5-step BF16 TC</span></th>
      <th>Momentum <code>B</code><br><span class="th-unit">2D state B/p</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">INT8 Gap<br><span class="th-unit">&Delta; vs. FP32 B</span></th>
      <th class="num">CPU <code>&kappa;=100</code><br><span class="th-unit">SVD dist &darr;</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap">FP32-Master Muon<br><span class="cmp-note"><code>M0_fp32_muon</code> &middot; reference</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>8.000</code> incl. master)</td>
      <td class="num">4.90800</td>
      <td class="num"><span class="cmp-note">ref</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Masterless BF16-SR + FP32 B</strong><br><span class="cmp-note"><code>M1_bf16sr_fp32b_muon</code> &middot; &minus;0.00137 vs M0</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num cell-good-3"><strong>4.90663</strong></td>
      <td class="num"><span class="cmp-note">PE baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>ZipSR-Muon INT8-RTN + UE8M0</strong><br><span class="cmp-note"><code>M6_zipsr_muon_int8_e8m0_sr</code> &middot; winner</span></td>
      <td><strong>Polar Express</strong></td>
      <td><strong><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</strong></td>
      <td class="num cell-good-3"><strong>4.91047</strong></td>
      <td class="num cell-good-3"><strong>+0.00384</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:20.3%;"></span></div><span class="cmp-note">4.94&times; tighter</span></td>
      <td class="num cell-good-3"><strong>0.6824</strong></td>
    </tr>
    <tr>
      <td class="nowrap">Masterless BF16-SR (Vanilla NS-5)<br><span class="cmp-note"><code>M1_van_bf16sr_fp32b_vanilla_ns</code></span></td>
      <td>Vanilla NS-5</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num">4.92157</td>
      <td class="num"><span class="cmp-note">NS-5 baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">INT8-RTN + UE8M0 (Vanilla NS-5)<br><span class="cmp-note"><code>M8_zipsr_muon_int8_e8m0_vanilla_ns</code></span></td>
      <td>Vanilla NS-5</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</td>
      <td class="num cell-warn-1">4.94053</td>
      <td class="num cell-warn-1">+0.01896<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">4.94&times; wider</span></td>
      <td class="num cell-warn-1">1.6926</td>
    </tr>
    <tr>
      <td class="nowrap">INT8-RTN + NorMuon &amp; CWD (ablation)<br><span class="cmp-note"><code>M7_zipsr_muon_int8_e8m0_nm_cwd</code></span></td>
      <td>Polar Express</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.011</code>)</td>
      <td class="num cell-warn-1">4.93525</td>
      <td class="num cell-warn-1">+0.02862</td>
      <td class="num">&mdash;</td>
    </tr>
  </tbody>
</table>
</div>

*Why `M7` (`+NorMuon +CWD`) was excluded:* Adding NorMuon row normalisation and CWD at the shared LR cost `+0.02478` nats relative to clean `M6` (`4.93525` vs. `4.91047`). Keeping the recipe minimal — pure `INT8-RTN + UE8M0` + Polar Express + `split_qkv` — delivered both the cleanest implementation and the tightest loss parity.

---

## 3. End-to-End FineWeb-10B Pretraining: `124M` (`100M` tok) & `355M` (`65.5M` tok) {#fineweb-pretraining}

Promoting the winning `INT8-RTN + UE8M0` recipe to two full FineWeb-10B studies on a single RTX 5070 Ti (`16 GiB`, `mxfp8_hybrid`, `split_qkv = True`, WSD `1-sqrt`, `max_lr = 6e-4`, `muon_lr_mult = 1.5`, `wd = 0.1`):

1. **GPT-2 `124M` (`100.01M` tokens, `3,052` steps):** All five arms pass strict `0-bit` `CUDAGraph` parity (`576` nodes, `max_abs_diff = 0.0`) with `0` non-finite steps across `15,260` updates.
2. **GPT-2 `355M` (`65.54M` tokens, `1,000` steps, `BS = 4 × 16`):** Direct three-way head-to-head proving both the 4-bit NF4 failure and the INT8 breakthrough at `355M` scale.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel FineWeb-10B training loss curves on RTX 5070 Ti: left panel shows GPT-2 124M over 100M tokens where ZipSR-Muon INT8-SR and INT8-Kahan overlay FP32 Muon tightly while finishing 0.290 nats below FP32 AdamW; right panel shows GPT-2 355M over 65.5M tokens where 4-bit NF4 separates visibly above FP32 Muon while ZipSR-Muon INT8-SR overlays FP32 Muon within +0.0064 val nats">
<svg viewBox="0 0 920 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">GPT-2 124M <tspan fill="var(--color-ok)" text-decoration="underline">FineWeb-10B</tspan> (100M Tokens)</text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">INT8-MUON OVERLAYS FP32 MUON · −0.290 NATS VS. ADAMW</text>
        <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">GPT-2 355M <tspan fill="var(--color-ok)" text-decoration="underline">INT8 vs. 4-Bit Wall</tspan> (65.5M Tok)</text>
        <text x="516" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">17.5× TIGHTER GAP THAN 4-BIT NF4 · 3.07× LESS OPT STATE</text>
        <rect x="62" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="62" y1="86" x2="422" y2="86" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="118" x2="422" y2="118" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="150" x2="422" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="182" x2="422" y2="182" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="214" x2="422" y2="214" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="54" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">7.0</text>
        <text x="54" y="90" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.5</text>
        <text x="54" y="122" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.0</text>
        <text x="54" y="154" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.5</text>
        <text x="54" y="186" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.0</text>
        <text x="54" y="218" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.5</text>
        <text x="54" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.0</text>
        <text x="62" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">5M</text>
        <text x="156.7" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">30M</text>
        <text x="270.4" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">60M</text>
        <text x="422" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">100M</text>
        <text x="242" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Training tokens (3,052 WSD steps)</text>
        <polyline points="61.9,76.8 80.8,87.9 99.7,103.5 118.6,138.0 137.4,142.5 156.3,139.9 175.2,158.5 194.0,157.8 212.9,190.1 231.8,173.7 250.7,190.9 269.5,188.7 288.4,205.7 307.3,199.8 326.2,197.9 345.0,216.2 363.9,214.4 382.8,207.6 401.7,223.5 420.5,215.9 422.0,223.3" stroke="var(--color-bar-3)" stroke-width="1.6" stroke-dasharray="4 3" stroke-linejoin="round"/>
        <polyline points="61.9,79.4 80.8,92.3 99.7,106.9 118.6,144.3 137.4,149.0 156.3,144.1 175.2,164.5 194.0,163.2 212.9,195.9 231.8,181.2 250.7,197.1 269.5,193.7 288.4,211.3 307.3,203.9 326.2,201.2 345.0,220.7 363.9,216.7 382.8,210.0 401.7,225.9 420.5,218.3 422.0,224.9" stroke="var(--color-warn)" stroke-width="1.7" stroke-linejoin="round"/>
        <polyline points="61.9,87.9 80.8,105.0 99.7,125.6 118.6,170.9 137.4,180.0 156.3,180.1 175.2,201.8 194.0,195.2 212.9,219.0 231.8,205.5 250.7,220.8 269.5,212.8 288.4,231.0 307.3,222.3 326.2,219.9 345.0,235.3 363.9,232.3 382.8,225.8 401.7,241.5 420.5,234.9 422.0,240.8" stroke="var(--color-ink-slate)" stroke-width="2.4" stroke-linejoin="round"/>
        <polyline points="61.9,87.7 80.8,104.8 99.7,125.4 118.6,170.5 137.4,179.4 156.3,179.9 175.2,202.0 194.0,195.1 212.9,219.1 231.8,204.9 250.7,220.3 269.5,213.2 288.4,231.3 307.3,222.0 326.2,219.6 345.0,235.4 363.9,232.0 382.8,225.3 401.7,241.2 420.5,235.0 422.0,240.6" stroke="var(--color-ok)" stroke-width="1.8" stroke-dasharray="5 2" stroke-linejoin="round"/>
        <rect x="226" y="64" width="186" height="44" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
        <text x="319" y="77" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">FINAL FINEWEB VAL (100M)</text>
        <text x="319" y="90" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">FP32-M 4.0965 · INT8-SR 4.0988</text>
        <text x="319" y="102" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="middle">INT8-Kahan 4.0976 (+0.0011)</text>
        <text x="416" y="191" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.2" text-anchor="end">FP32 AdamW (4.389)</text>
        <text x="275" y="162" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.2">ZipSR-AdamW (4.357)</text>
        <rect x="516" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="516" y1="86" x2="876" y2="86" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="118" x2="876" y2="118" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="150" x2="876" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="182" x2="876" y2="182" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="214" x2="876" y2="214" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="508" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">7.2</text>
        <text x="508" y="90" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.7</text>
        <text x="508" y="122" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.2</text>
        <text x="508" y="154" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.7</text>
        <text x="508" y="186" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.2</text>
        <text x="508" y="218" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.7</text>
        <text x="508" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.2</text>
        <text x="516" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">3M</text>
        <text x="613.1" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">20M</text>
        <text x="727.4" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">40M</text>
        <text x="873.3" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">65.5M</text>
        <text x="696" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Training tokens (1,000 steps &middot; 65.5k tok/step)</text>
        <polyline points="517.6,68.2 536.3,100.4 555.0,109.6 573.8,117.4 592.5,152.4 611.2,154.2 629.9,158.0 648.7,172.3 667.4,183.1 686.1,183.3 704.8,188.9 723.6,192.8 742.3,206.3 761.0,209.1 779.7,219.8 798.5,223.2 817.2,232.5 835.9,221.7 854.6,229.9 873.3,231.6" stroke="var(--color-fail)" stroke-width="1.9" stroke-linejoin="round"/>
        <polyline points="517.6,73.4 536.3,103.0 555.0,111.5 573.8,119.9 592.5,156.9 611.2,160.2 629.9,166.3 648.7,180.4 667.4,192.1 686.1,191.7 704.8,204.0 723.6,204.3 742.3,216.3 761.0,217.6 779.7,227.4 798.5,231.1 817.2,239.0 835.9,228.4 854.6,236.5 873.3,238.3" stroke="var(--color-ink-slate)" stroke-width="2.4" stroke-linejoin="round"/>
        <polyline points="517.6,73.4 536.3,103.2 555.0,111.3 573.8,119.6 592.5,156.7 611.2,159.7 629.9,165.6 648.7,180.0 667.4,191.7 686.1,191.4 704.8,203.6 723.6,203.9 742.3,215.8 761.0,217.2 779.7,227.1 798.5,229.9 817.2,238.6 835.9,228.1 854.6,236.2 873.3,237.8" stroke="var(--color-ok)" stroke-width="1.8" stroke-dasharray="5 2" stroke-linejoin="round"/>
        <rect x="674" y="64" width="192" height="44" fill="var(--color-fail-tint)" stroke="var(--color-fail)" stroke-width="0.9"/>
        <text x="770" y="77" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">4-BIT NF4 WALL: +0.1116 NAT</text>
        <text x="770" y="90" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">FP32-M 4.2515 vs. NF4 4.3630</text>
        <text x="770" y="102" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="middle">INT8-SR 4.2578 (+0.0064)</text>
        <line x1="726" y1="108" x2="723.6" y2="191" stroke="var(--color-fail)" stroke-width="0.9" stroke-dasharray="2 2"/>
        <line x1="62" y1="296" x2="876" y2="296" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="66" y1="310" x2="90" y2="310" stroke="var(--color-ink-slate)" stroke-width="2.4"/>
        <text x="96" y="313" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8">FP32 Muon</text>
        <line x1="176" y1="310" x2="200" y2="310" stroke="var(--color-ok)" stroke-width="2" stroke-dasharray="5 2"/>
        <text x="206" y="313" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8">ZipSR-Muon INT8-RTN + UE8M0</text>
        <line x1="396" y1="310" x2="420" y2="310" stroke="var(--color-fail)" stroke-width="2"/>
        <text x="426" y="313" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.8">4-bit NF4 Muon (355M)</text>
        <line x1="576" y1="310" x2="600" y2="310" stroke="var(--color-warn)" stroke-width="1.8"/>
        <text x="606" y="313" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8">ZipSR-AdamW</text>
        <line x1="704" y1="310" x2="728" y2="310" stroke="var(--color-bar-3)" stroke-width="1.6" stroke-dasharray="4 3"/>
        <text x="734" y="313" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">FP32 AdamW</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Exact FineWeb-10B training curves plotted from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json"><code>results_zipsr_muon_train124m.json</code></a> and <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json"><code>results_zipsr_muon_train355m.json</code></a>. On both <code>124M</code> and <code>355M</code>, deterministic <code>INT8-RTN + UE8M0</code> tracks FP32 Muon almost line-for-line, whereas 4-bit NF4 peels away early and finishes <code>+0.1116</code> nats behind.</figcaption>
</figure>

### 3.1 GPT-2 `124M` (`100.01M` Tokens, `3,052` Steps) & `355M` (`65.54M` Tokens, `1,000` Steps)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale &amp; Optimiser Arm<br><span class="th-unit">RTX 5070 Ti &middot; <code>mxfp8_hybrid</code> &middot; WSD <code>1-sqrt</code></span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">&Delta; vs. FP32 Muon<br><span class="th-unit">nat</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (B/p)</span></th>
      <th class="num">Driver Peak<br><span class="th-unit">GiB</span></th>
      <th class="num">Speed<br><span class="th-unit">k tok/s (ms)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>124M</code> &middot; FP32 AdamW<br><span class="cmp-note"><code>T0_fp32_adamw</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-warn-1">4.38922</td>
      <td class="num cell-warn-1">+0.29274</td>
      <td class="num">1.391 <span class="cmp-note">(12.00)</span></td>
      <td class="num">7.334</td>
      <td class="num">103.9 <span class="cmp-note">(315.3)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>124M</code> &middot; 4-Bit ZipSR-AdamW (Kahan)<br><span class="cmp-note"><code>T1_zipsr_adamw_kahan</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-warn-1">4.35700</td>
      <td class="num cell-warn-1">+0.26052</td>
      <td class="num cell-good-2">0.605 <span class="cmp-note">(5.22)</span></td>
      <td class="num cell-good-2">6.476</td>
      <td class="num">104.6 <span class="cmp-note">(313.2)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; FP32-Master Muon</strong><br><span class="cmp-note"><code>T2_fp32_muon</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09648</strong></td>
      <td class="num">0.00000</td>
      <td class="num">1.162 <span class="cmp-note">(9.27)</span></td>
      <td class="num">7.007</td>
      <td class="num">99.0 <span class="cmp-note">(330.9)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; ZipSR-Muon INT8-SR</strong><br><span class="cmp-note"><code>T5_zipsr_muon_int8_sr</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09878</strong></td>
      <td class="num cell-good-3"><strong>+0.00230</strong><span class="cmp-note">&minus;0.290 vs AdamW</span></td>
      <td class="num cell-good-3"><strong>0.609</strong> <span class="cmp-note">(4.50 &middot; 1.91&times;)</span></td>
      <td class="num cell-good-2"><strong>6.478</strong><span class="cmp-note">&minus;0.53 GiB</span></td>
      <td class="num cell-good-1"><strong>99.4</strong> <span class="cmp-note">(329.6)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; ZipSR-Muon INT8-Kahan</strong><br><span class="cmp-note"><code>T6_zipsr_muon_int8_kahan</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09759</strong></td>
      <td class="num cell-good-3"><strong>+0.00111</strong><span class="cmp-note">51.7% tighter</span></td>
      <td class="num cell-good-2">0.688 <span class="cmp-note">(5.18)</span></td>
      <td class="num cell-good-1">6.596</td>
      <td class="num cell-good-1">99.3 <span class="cmp-note">(329.9)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code> &middot; FP32-Master Muon</strong><br><span class="cmp-note"><code>S0_355m_fp32_muon</code> &middot; 65.5M tok</span></td>
      <td class="num cell-good-3"><strong>4.25146</strong></td>
      <td class="num">0.00000</td>
      <td class="num">2.918 <span class="cmp-note">(8.59)</span></td>
      <td class="num">11.752</td>
      <td class="num">44.80 <span class="cmp-note">(1,462.8)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>355M</code> &middot; 4-Bit NF4 Muon (wall)<br><span class="cmp-note"><code>S1_355m_zipsr_muon_sr</code> &middot; 65.5M tok</span></td>
      <td class="num cell-bad-1">4.36304</td>
      <td class="num cell-bad-1">+0.11158<span class="cmp-note">4-bit wall</span></td>
      <td class="num cell-good-2">0.817 <span class="cmp-note">(2.24)</span></td>
      <td class="num">11.131</td>
      <td class="num">44.90 <span class="cmp-note">(1,459.7)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code> &middot; ZipSR-Muon INT8-SR</strong><br><span class="cmp-note"><code>S3_355m_zipsr_muon_int8_sr</code> &middot; 65.5M tok</span></td>
      <td class="num cell-good-3"><strong>4.25783</strong></td>
      <td class="num cell-good-3"><strong>+0.00637</strong><span class="cmp-note"><strong>17.5&times; tighter</strong></span></td>
      <td class="num cell-good-3"><strong>0.951</strong> <span class="cmp-note">(2.64 &middot; <strong>3.07&times;</strong>)</span></td>
      <td class="num cell-good-3"><strong>10.686</strong><span class="cmp-note">&minus;1.07 GiB peak</span></td>
      <td class="num cell-good-2"><strong>44.85</strong> <span class="cmp-note">(1,461.1)</span></td>
    </tr>
  </tbody>
</table>
</div>

At `355M`, `ZipSR-Muon INT8-SR` collapses the 4-bit validation-loss penalty by **`17.52×`** (`+0.11158 → +0.00637`), cuts total optimiser state **`3.07×`** (`2.918 → 0.951 GiB`, **`3.25×`** persistent), saves **`1.967 GiB`** accounted VRAM (**`1.066 GiB`** driver peak), and matches FP32 Muon throughput (`44.85k` vs. `44.80k tok/s`). *(At 355M `micro_steps = 16`, we opted into non-deterministic FP32 atomic `dQ` in FA4 backward for speed, keeping forward loss `0-bit` exact whilst backward grads showed expected atomic-order diffs; standalone optimiser graphs and the `1.0B` live proof below pass strict `0-bit` parity everywhere.)*

---

## 4. Honest Memory Accounting & Live `v0.2.3` `1.0B` Single-16 GiB Fit Proof {#honest-memory-accounting}

At `124M`, driver peak VRAM drops `−0.53 GiB` (`7.01 → 6.48 GiB`) — modest compared with `ZipSR-AdamW` (`−0.86 GiB`). Why? First, FP32 Muon already halves 2D moment state vs. AdamW (`8 B/2D-p` vs. `12 B/p`). Second, `Emb32` (`wte`/`wpe`) is **`31.8%`** of a 124M model, and uncheckpointed activations dominate total VRAM.

Scale up, and the picture flips dramatically: chunked Polar Express scratch stays pinned at `80–125 MiB` whilst the 2D trunk climbs from **`68.2%` (`124M`) → `91.9%` (`1.0B`)**, driving persistent state from **`4.50 B/p` → `1.89 B/p`** (`4.40×` smaller than FP32 Muon; `6.34×` smaller than FP32 AdamW):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model Scale<br><span class="th-unit"><code>L / H / D</code> &middot; stored params</span></th>
      <th class="num">2D Trunk<br><span class="th-unit">% of params</span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">FP32 Muon<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">ZipSR-Muon INT8<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">Compression<br><span class="th-unit">vs. M0 / AdamW</span></th>
      <th class="num">16 GiB Plan<br><span class="th-unit">FP32-M &rarr; INT8-M</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>124M</strong><br><span class="cmp-note">12/12/768 &middot; 124.5M</span></td>
      <td class="num">68.2%</td>
      <td class="num">1.391<span class="cmp-note">12.00</span></td>
      <td class="num">1.074<span class="cmp-note">9.27</span></td>
      <td class="num cell-good-1">0.521<span class="cmp-note">4.50</span></td>
      <td class="num">2.06&times; / 2.67&times;</td>
      <td class="num">5.68 &rarr; <strong>5.13 GiB</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>355M</strong><br><span class="cmp-note">24/16/1024 &middot; 354.9M</span></td>
      <td class="num">85.1%</td>
      <td class="num">3.966<span class="cmp-note">12.00</span></td>
      <td class="num">2.840<span class="cmp-note">8.59</span></td>
      <td class="num cell-good-2">0.873<span class="cmp-note">2.64</span></td>
      <td class="num cell-good-2"><strong>3.25&times;</strong> / 4.54&times;</td>
      <td class="num">10.35 &rarr; <strong>8.38 GiB</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>774M</strong><br><span class="cmp-note">36/20/1280 &middot; 774.1M</span></td>
      <td class="num">91.4%</td>
      <td class="num cell-bad-1">8.651<span class="cmp-note">17.88 GiB OOM</span></td>
      <td class="num">6.012<span class="cmp-note">8.34</span></td>
      <td class="num cell-good-3">1.403<span class="cmp-note">1.95</span></td>
      <td class="num cell-good-3"><strong>4.29&times;</strong> / 6.17&times;</td>
      <td class="num cell-good-2">15.17 &rarr; <strong>10.56 GiB</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>1.0B</strong><br><span class="cmp-note">32/24/1536 &middot; 985.5M</span></td>
      <td class="num">91.9%</td>
      <td class="num cell-bad-1">11.013<span class="cmp-note">22.41 GiB OOM</span></td>
      <td class="num cell-bad-1">7.636<span class="cmp-note">19.12 GiB OOM</span></td>
      <td class="num cell-good-3"><strong>1.736</strong><span class="cmp-note">1.89</span></td>
      <td class="num cell-good-3"><strong>4.40&times;</strong> / <strong>6.34&times;</strong></td>
      <td class="num cell-good-3">Live OOM &rarr; <strong>13.22 GiB</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 4.1 Live `v0.2.3` `1.0B` RTX 5070 Ti Verification (`results_zipsr_muon_fit1b_v023.json`)

To back the `1.0B` plan with live silicon rather than an estimate, we executed `--mode fit1b` on **Sleek `v0.2.3`** (`32L/24H/1536D`, `BS = 4 × 4 = 16,384 tok/step`, `mxfp8_hybrid`, `checkpoint_layers=True`, `recompute_logits=True`, `split_qkv=True`, `lr = 2.0e-4`, `muon_lr_mult = 1.5`, real FineWeb-10B shards):

- **Isolated FP32-Master Muon OOM confirmed live:** Before the parent process touched CUDA, an isolated subprocess attempting `1.0B` FP32-Master Muon (`19.117 GiB` planned) crashed with `OutOfMemoryError: ('cuMemAllocAsync: CUDA_ERROR_OUT_OF_MEMORY (2)', 'CUDA_ERROR_OUT_OF_MEMORY', 2)`.
- **Live `ZipSR-Muon INT8-RTN + UE8M0` trains cleanly at `0 B` plan error:** Accounted VRAM matched `plan_memory` to the exact byte (**`13.218 GiB` / `14,192,348,064 B`**, **`plan_error_bytes = 0`**), live driver peak stayed inside `15.526 GiB` at **`14.977 GiB`** (`1.824 GiB` total opt state = `1.8918 B/p` persistent + `90.04 MiB` scratch), FineWeb validation loss plunged from **`11.0701 → 7.5812` (`−3.489` nats)** in `20` steps at **`10,913 tok/s`** (`1,501.4 ms/step`), with **`0-bit` `CUDAGraph` parity PASS** (`3,882` graph nodes / `3,715` PDL edges / `max_abs_diff = 0.0`), `0` non-finite steps, and `wte_pad_max_abs = 0.0`.

---

## 5. Sleek `v0.2.3` Microbench, Air-Gapped Modal B200 & Zero-Recapture Tail-Kahan {#blackwell-b200-engineering}

Ported to **Sleek `v0.2.3`**, `ZipSRMuon` compiles **`185` pure-PTX kernels** + **`3` batched Tensor Core BF16 NS `@kernel` programs** across all **five** Blackwell targets (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`, with native `tcgen05 + CLC + PDL` on `sm_100a`/`sm_103a` and `0 B` stack spills, `fence_lint = PASS`, `pdl_lint = PASS`).

- **Live `v0.2.3` RTX 5070 Ti 7-arm microbench (`64 MiB` L2 flush, `7/7` `0-bit` parity):** Our winning `INT8-RTN + UE8M0` arm (`M6_zipsr_muon_int8_e8m0_sr`) runs in **`19.51 ms`** (`1.069×` faster than FP32 Muon `20.86 ms` and within `+0.03 ms` / `+0.16%` of 4-bit `M2` `19.48 ms`), with upgraded PDL graph edges and `g.upload()`.
- **Air-gapped Modal B200 (`0` runtime `ptxas` calls):** All six `124M / 355M / 1.0B × {4-bit, INT8-RTN + UE8M0}` graphs ran live on **NVIDIA B200** (`178.36 GiB` HBM3e, `sm_100a`/`sm_100f`, hardware `cvt.rs.bf16x2.f32`) in `69.22 s` total wall time with **`6/6` `0-bit` parity** (`3.07 / 11.42 / 38.46 ms` for `INT8-RTN`, using only `6.44 GiB` at `1.0B`).
- **Zero-recapture tail-Kahan (`ParameterizedGraph`):** Using [CUDA 13.5 Parameterized Graphs](/blog/parameterized-cuda-graphs-cuda-135/), `ZipSRMuon.build_parameterized_apply_graph()` puts `bf16_sr` and `bf16_int8_kahan` behind a `local_dispatch` switch — letting `opt.activate_tail_kahan()` flip weight updates into Kahan mode at WSD cooldown with **zero graph recapture**.

<details class="receipt-details">
  <summary>Full Sleek <code>v0.2.3</code> 7-arm RTX 5070 Ti microbench &amp; air-gapped Modal B200 step latency tables</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>RTX 5070 Ti Microbench Arm (<code>124M</code>)<br><span class="th-unit">Sleek <code>v0.2.3</code> &middot; <code>64 MiB</code> L2 flush</span></th>
            <th class="num">Median (min)</th>
            <th class="num">vs. FP32</th>
            <th class="num">Persistent</th>
            <th>0-Bit Parity</th>
          </tr>
        </thead>
        <tbody>
    <tr><td class="nowrap">FP32-Master Muon<br><span class="cmp-note"><code>M0_fp32_muon</code></span></td><td class="num">20.86 ms <span class="cmp-note">min 20.83</span></td><td class="num">1.000&times;</td><td class="num">9.27 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">Masterless BF16-SR + FP32 B<br><span class="cmp-note"><code>M1_bf16sr_fp32b</code></span></td><td class="num">20.11 ms <span class="cmp-note">min 20.09</span></td><td class="num">1.037&times;</td><td class="num">6.54 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + BF16-SR<br><span class="cmp-note"><code>M2_zipsr_muon_sr</code></span></td><td class="num">19.48 ms <span class="cmp-note">min 19.46</span></td><td class="num">1.071&times;</td><td class="num">4.17 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + INT8 Kahan<br><span class="cmp-note"><code>M3_zipsr_muon_kahan</code></span></td><td class="num">19.70 ms <span class="cmp-note">min 19.68</span></td><td class="num">1.059&times;</td><td class="num">4.85 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + Kahan + NorMuon/CWD<br><span class="cmp-note"><code>M4_zipsr_muon_kahan_nm_cwd</code></span></td><td class="num">19.94 ms <span class="cmp-note">min 19.93</span></td><td class="num">1.046&times;</td><td class="num">4.85 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">214 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap"><strong>INT8-RTN + UE8M0 + BF16-SR (winner)</strong><br><span class="cmp-note"><code>M6_zipsr_muon_int8_e8m0_sr</code></span></td><td class="num cell-good-3">19.51 ms <span class="cmp-note">min 19.49</span></td><td class="num cell-good-3">1.069&times;</td><td class="num">4.50 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">INT8-RTN + UE8M0 + NorMuon/CWD<br><span class="cmp-note"><code>M7_zipsr_muon_int8_e8m0_nm_cwd</code></span></td><td class="num">19.74 ms <span class="cmp-note">min 19.73</span></td><td class="num">1.056&times;</td><td class="num">4.50 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">214 nodes &middot; PDL</span></td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Modal B200 Scale</th>
            <th>Variant</th>
            <th class="num">Persistent B/p</th>
            <th class="num">Comp vs. M0 / AdamW</th>
            <th class="num">Median (min)</th>
            <th class="num">Nodes</th>
            <th class="num">VRAM</th>
            <th>0-Bit</th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><strong>124M</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">4.171</td><td class="num">2.22&times; / 2.88&times;</td><td class="num">2.785 ms <span class="cmp-note">(2.780)</span></td><td class="num">194</td><td class="num">1.812G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>124M</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-2"><strong>4.496</strong></td><td class="num">2.06&times; / 2.67&times;</td><td class="num cell-good-3"><strong>3.067 ms</strong> <span class="cmp-note">(3.051)</span></td><td class="num">194</td><td class="num">1.844G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>355M</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">2.237</td><td class="num">3.84&times; / 5.37&times;</td><td class="num">10.078 ms <span class="cmp-note">(10.070)</span></td><td class="num">688</td><td class="num">2.969G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>355M</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-2"><strong>2.642</strong></td><td class="num cell-good-2"><strong>3.25&times;</strong> / 4.54&times;</td><td class="num cell-good-3"><strong>11.415 ms</strong> <span class="cmp-note">(11.395)</span></td><td class="num">688</td><td class="num">3.094G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>1.0B</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">1.454</td><td class="num">5.73&times; / 8.26&times;</td><td class="num">36.528 ms <span class="cmp-note">(34.214)</span></td><td class="num">1,828</td><td class="num">6.031G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>1.0B</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-3"><strong>1.892</strong></td><td class="num cell-good-3"><strong>4.40&times;</strong> / <strong>6.34&times;</strong></td><td class="num cell-good-3"><strong>38.462 ms</strong> <span class="cmp-note">(37.748)</span></td><td class="num">1,828</td><td class="num cell-good-3"><strong>6.437G</strong></td><td class="cell-yes">PASS</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 6. Joint Verification with A2O Labs: `5/5` SHA-256 Parity, Dion `M_t` Oracle & 2D PRNG Gate {#cross-stack-and-dion}

To turn algorithmic alignment into a byte-exact cross-stack contract, **A2O Labs (Lngel Kyo)** contributed three standalone zero-torch verification harnesses — all verified directly against Sleek's NumPy reference and live Blackwell `sm_120a` PTX:

1. **`5/5` SHA-256 Golden-Block Parity (<span class="badge badge-pass">5 / 5 BIT-EXACT</span>):** Running A2O Labs' five 128-element edge-case blocks (normal `pos/neg`, exact half-integer ties-to-even catching `floor+0.5` drift, tiny subnormal `2^-127` underflow, full-scale `±127`, and all-zero `UE8M0 = 127` sentinel) through Sleek's live `sm_120a` PTX kernel matched every `q_int8` and `decoded_fp32` SHA-256 digest character-for-character, locking checkpoint portability with `MuonWithZipSRAux(muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0")` (`scalar_abi="sleek"` on `ZipSRKernelBackend`).
2. **2D Marchenko-Pastur PRNG Gate (<span class="badge badge-pass">4 / 4 PASS</span>):** Auditing four BF16-SR PRNGs on `512 × 512` matrices (`σ_max / MP_edge ≤ 1.08`), Sleek's `lowbias32` (`0.9945–0.9994`, full `512/512` rank), A2O's `philox_4x32_7` (`0.9771–1.0006`), and `pcg32_xsh_rr` all pass `4/4` groups cleanly — whilst an unmixed `lcg32_bare` control collapses its lower-16-bit slice to **rank `128/512`** (`σ_max / MP = 1.5765`, `FAIL`).
3. **Dion `M_t` Error-Feedback Oracle (and the clue to Part 3):** Looking ahead to distributed low-rank **Dion** (`d = 256, r = 64, 200` steps, undamped `m_perp_decay = 1.0`), deterministic `INT8-RTN` passes all gates under heavy-tail stress (`ρ⊥ = 1.066–1.072`) whilst `INT8-SR` blows up monotonically (`1.76–1.80`). In the well-gapped spiked regime, coupled `INT8-RTN` plateaus at `ρ⊥ = 1.280 / 1.308` (vs. `BF16 M_t = 1.020`). **A2O Labs traced this gap to coupled block-scale inflation** — the `~20×` larger rank-`r` projection `μ·P·Rᵀ` hijacking the shared `UE8M0` scale for `M⊥`. Decoupling `BF16 (P, R)` + `INT8-RTN UE8M0 M⊥` at zero damping drops `ρ⊥` to **`1.0025 / 1.0029`** (beating `BF16 M_t`) and cuts `Δ_sub` `5–6×` to `0.0048` — the exact subject of **[Part 3: ZipSR-Dion on Blackwell](/blog/zipsr-dion-blackwell/)**.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel chart: left panel shows 16 GiB RTX 5070 Ti single-GPU fit scaling verified live on Sleek v0.2.3 where FP32 AdamW (22.4 GiB) and FP32 Muon (19.1 GiB) hit OOM at 1.0B whilst ZipSR-Muon INT8-SR trains cleanly at 13.22 GiB accounted / 14.98 GiB driver peak; right panel shows Dion error-feedback orthogonal-complement norm ratio over 200 steps where deterministic INT8-RTN plateaus cleanly whilst INT8-SR blows up monotonically">
<svg viewBox="0 0 920 318" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">16 GiB RTX 5070 Ti: <tspan fill="var(--color-ok)" text-decoration="underline">Live 1.0B Fit</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">OOM</tspan></text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">LIVE v0.2.3 VERIFIED (0 B PLAN ERR · 14.98G DRV PEAK · 19.12G LIVE OOM)</text>
        <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Dion M_t Look-Ahead: <tspan fill="var(--color-ok)" text-decoration="underline">RTN</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">SR</tspan></text>
        <text x="516" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">ORTHOGONAL-COMPLEMENT RATIO ρ_⊥ · WELL-GAPPED SPIKED · 200 STEPS</text>
        <rect x="62" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="62" y1="102" x2="422" y2="102" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="150" x2="422" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="198" x2="422" y2="198" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="54" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">24</text>
        <text x="54" y="105" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">18</text>
        <text x="54" y="153" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">12</text>
        <text x="54" y="201" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6</text>
        <text x="54" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">0</text>
        <line x1="62" y1="122" x2="422" y2="122" stroke="var(--color-fail)" stroke-width="1.3" stroke-dasharray="4 3"/>
        <text x="68" y="116" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.3" font-weight="600">15.5 GiB usable VRAM ceiling</text>
        <rect x="78" y="198.7" width="18" height="47.3" fill="var(--color-bar-3)"/>
        <rect x="99" y="200.6" width="18" height="45.4" fill="var(--color-ink-slate)"/>
        <rect x="120" y="205.0" width="18" height="41.0" fill="var(--color-ok)"/>
        <text x="108" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">124M</text>
        <rect x="166" y="154.9" width="18" height="91.1" fill="var(--color-bar-3)"/>
        <rect x="187" y="163.2" width="18" height="82.8" fill="var(--color-ink-slate)"/>
        <rect x="208" y="179.0" width="18" height="67.0" fill="var(--color-ok)"/>
        <text x="196" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">355M</text>
        <rect x="254" y="104.5" width="18" height="141.5" fill="var(--color-fail)"/>
        <rect x="275" y="124.6" width="18" height="121.4" fill="var(--color-ink-slate)"/>
        <rect x="296" y="161.5" width="18" height="84.5" fill="var(--color-ok)"/>
        <text x="284" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">774M</text>
        <rect x="342" y="66.7" width="18" height="179.3" fill="var(--color-fail)"/>
        <rect x="363" y="93.0" width="18" height="153.0" fill="var(--color-fail)"/>
        <rect x="384" y="140.2" width="18" height="105.8" fill="var(--color-ok)"/>
        <text x="372" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9" font-weight="600" text-anchor="middle">1.0B</text>
        <text x="351" y="62" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">22.4</text>
        <text x="372" y="88" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">19.1</text>
        <text x="394" y="135" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">13.2</text>
        <text x="242" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Model scale (AdamW / FP32 Muon / ZipSR-Muon INT8)</text>
        <rect x="516" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <rect x="516" y="198" width="360" height="48" fill="var(--color-ok-tint)"/>
        <line x1="516" y1="102" x2="876" y2="102" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="150" x2="876" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="198" x2="876" y2="198" stroke="var(--color-ok)" stroke-width="1.1" stroke-dasharray="4 3"/>
        <text x="508" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">1.90</text>
        <text x="508" y="105" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">1.65</text>
        <text x="508" y="153" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">1.40</text>
        <text x="508" y="201" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">1.15</text>
        <text x="508" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">0.90</text>
        <text x="516" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">1</text>
        <text x="606" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">50</text>
        <text x="696" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">100</text>
        <text x="876" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">200</text>
        <text x="696" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Dion step (m_perp_decay = 1.0)</text>
        <polyline points="517.8,226.8 606.0,224.4 696.0,223.5 876.0,223.0" stroke="var(--color-ink-slate)" stroke-width="2.1"/>
        <circle cx="876.0" cy="223.0" r="3" fill="var(--color-ink-slate)"/>
        <polyline points="517.8,226.8 606.0,171.1 696.0,174.4 876.0,173.0" stroke="var(--color-ok)" stroke-width="2.2"/>
        <circle cx="606.0" cy="171.1" r="2.8" fill="var(--color-ok)"/>
        <circle cx="696.0" cy="174.4" r="2.8" fill="var(--color-ok)"/>
        <circle cx="876.0" cy="173.0" r="3.2" fill="var(--color-ok)"/>
        <polyline points="517.8,226.8 606.0,162.9 696.0,169.7 876.0,167.7" stroke="var(--color-warn)" stroke-width="1.6" stroke-dasharray="4 2"/>
        <polyline points="517.8,226.8 606.0,125.5 696.0,96.3 876.0,81.4" stroke="var(--color-fail)" stroke-width="2.1"/>
        <circle cx="606.0" cy="125.5" r="2.8" fill="var(--color-fail)"/>
        <circle cx="696.0" cy="96.3" r="2.8" fill="var(--color-fail)"/>
        <circle cx="876.0" cy="81.4" r="3.2" fill="var(--color-fail)"/>
        <polyline points="517.8,226.8 606.0,114.2 696.0,86.8 876.0,73.8" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="3 2"/>
        <text x="870" y="68" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">INT8-SR B64/128: 1.76 / 1.80 (blow-up)</text>
        <text x="870" y="160" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">INT8-RTN B64: 1.28 (plateaus)</text>
        <text x="870" y="216" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">BF16 M_t: 1.02 (in [0.90, 1.15] gate)</text>
        <line x1="62" y1="292" x2="876" y2="292" stroke="var(--color-border)" stroke-width="0.8"/>
        <rect x="66" y="301" width="10" height="8" fill="var(--color-bar-3)"/>
        <text x="82" y="308" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">FP32 AdamW</text>
        <rect x="168" y="301" width="10" height="8" fill="var(--color-ink-slate)"/>
        <text x="184" y="308" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6">FP32 Muon / BF16</text>
        <rect x="306" y="301" width="10" height="8" fill="var(--color-ok)"/>
        <text x="322" y="308" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6">INT8-RTN (fits / plateaus)</text>
        <rect x="492" y="301" width="10" height="8" fill="var(--color-fail)"/>
        <text x="508" y="308" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.6">OOM (&gt;15.5 GiB) / INT8-SR blow-up</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 3.</strong> Left: exact <code>16 GiB</code> RTX 5070 Ti scaling now verified live on Sleek <code>v0.2.3</code> (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_fit1b_v023.json"><code>results_zipsr_muon_fit1b_v023.json</code></a>) — turning <code>1.0B</code> training from a double live OOM into a <code>13.22 GiB</code> accounted / <code>14.98 GiB</code> driver peak fit. Right: A2O Labs' Dion <code>M_t</code> error-feedback oracle — deterministic <code>INT8-RTN</code> plateaus after step 50 whilst <code>INT8-SR</code> undergoes undamped blow-up (resolved to <code>&rho;&perp; = 1.0025</code> via decoupling in <a href="/blog/zipsr-dion-blackwell/">Part 3</a>).</figcaption>
</figure>

<details class="receipt-details">
  <summary>Full 5/5 A2O SHA-256 golden-block digests &amp; 4-PRNG 2D Marchenko-Pastur verification tables</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Golden Edge-Case Block<br><span class="th-unit">128 elements &middot; <code>cvt.rni.s32.f32</code></span></th>
            <th class="num"><code>UE8M0</code></th>
            <th class="num">Scale</th>
            <th><code>q_int8</code> SHA-256</th>
            <th><code>decoded_fp32</code> SHA-256</th>
            <th>Live <code>sm_120a</code></th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><code>block_0_normal_pos_neg</code></td><td class="num">121</td><td class="num"><code>2^-6</code> (0.015625)</td><td><code>990b55a3ac43ff5c</code></td><td><code>46075c29ab39c4ea</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_1_exact_half_integers</code><br><span class="cmp-note">catches <code>floor+0.5</code> drift</span></td><td class="num">127</td><td class="num"><code>2^0</code> (1.0)</td><td><code>bf7f2818490a5921</code></td><td><code>69f5140cf2a02bc5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_2_tiny_subnormal_underflow</code></td><td class="num">0</td><td class="num"><code>2^-127</code> (5.88e-39)</td><td><code>a5fcc28f828fb755</code></td><td><code>bcb81711860ec8e5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_3_full_scale_127</code></td><td class="num">129</td><td class="num"><code>2^2</code> (4.0)</td><td><code>6755f394a5eff879</code></td><td><code>b31678a439df9475</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_4_all_zero_sentinel</code></td><td class="num">127</td><td class="num"><code>2^0</code> (1.0)</td><td><code>38723a2e5e8a17aa</code></td><td><code>076a27c79e5ace2a</code></td><td class="cell-yes">EXACT</td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>PRNG (<code>512&times;512</code> 2D SR)</th>
            <th class="num"><code>raw_uniform</code></th>
            <th class="num"><code>raw_lo16</code> (rank)</th>
            <th class="num">SR <code>hi16</code></th>
            <th class="num">SR <code>lo16</code></th>
            <th class="num">Max |z|</th>
            <th class="num">Lag-128</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><code>philox_4x32_7</code> <span class="cmp-note">A2O Triton</span></td><td class="num">0.9771</td><td class="num">1.0006 (512)</td><td class="num">0.9961</td><td class="num">0.9901</td><td class="num">4.23</td><td class="num">1.88</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><strong><code>lowbias32</code></strong> <span class="cmp-note">Sleek PTX</span></td><td class="num cell-good-2">0.9948</td><td class="num cell-good-2">0.9955 (512)</td><td class="num cell-good-2">0.9945</td><td class="num cell-good-2">0.9994</td><td class="num cell-good-2">3.60</td><td class="num cell-good-2">1.46</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><code>pcg32_xsh_rr</code></td><td class="num">0.9905</td><td class="num">0.9973 (512)</td><td class="num">0.9973</td><td class="num">0.9868</td><td class="num">3.41</td><td class="num">1.90</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><code>lcg32_bare</code> <span class="cmp-note">control</span></td><td class="num">0.9884</td><td class="num cell-bad-2"><strong>1.5765 (128!)</strong></td><td class="num">1.0022</td><td class="num">0.9950</td><td class="num">3.80</td><td class="num">0.36</td><td class="cell-no">FAIL (lo16)</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 7. Source Code, Raw JSON Receipts & Reproducing Every Table {#source-and-reproduce}

Every pure-PTX kernel, batched Tensor Core Polar Express program, CPU verification test, study harness, and raw JSON receipt lives openly in [`ologan/sleek-experiments/zipsr-muon`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-muon) (zero PyTorch, public `sleek.*` APIs only):

- **Engineering report & code:** [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/REPORT.md), [`zipsr_muon.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon.py), [`zipsr_muon_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon_ptx.py), [`ns_kernels.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/ns_kernels.py), [`run_zipsr_muon_study.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/run_zipsr_muon_study.py), [`test_zipsr_muon_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/test_zipsr_muon_cpu.py).
- **Raw JSON receipts:** [`results_zipsr_muon_bench_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_bench_v023.json) (`v0.2.3` 7-arm bench), [`results_zipsr_muon_fit1b_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_fit1b_v023.json) (`v0.2.3` live `1.0B` 16 GiB fit + OOM probe), [`results_zipsr_muon_screen124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json), [`results_zipsr_muon_train124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json), [`results_zipsr_muon_train355m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json), [`results_zipsr_muon_b200_r121.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_b200_r121.json).

```bash
# 1. Pure-CPU tests (30/30): spectral oracle, plan_memory (124M..1.0B), fit1b smoke & 5-target PTX
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest zipsr-muon/test_zipsr_muon_cpu.py -q

# 2. Sleek v0.2.3 RTX 5070 Ti 7-arm L2-flushed microbench & live 1.0B single-16 GiB fit + OOM probe
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode bench   --out zipsr-muon/results_zipsr_muon_bench_v023.json
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode fit1b   --out zipsr-muon/results_zipsr_muon_fit1b_v023.json

# 3. 124M 17-arm screen, 100M-token 124M & 65.5M-token 355M FineWeb-10B pretraining studies
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode screen124m --attn-nondet-dq
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode train124m --winner-no-normuon --winner-no-cwd --attn-nondet-dq
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode train355m --attn-nondet-dq
```

This study is a joint collaboration between **Ologan (Sleek)** and **A2O Labs (Lngel Kyo / [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**. Next in the trilogy: **[Part 3: ZipSR-Dion on Blackwell](/blog/zipsr-dion-blackwell/)**, where we solve coupled block-scale inflation with decoupled `BF16 (P, R) + INT8-RTN M⊥` and ship `120/120` zero-spill pure-PTX Blackwell kernels.
