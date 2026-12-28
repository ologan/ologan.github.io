---
title: "ZipSR-Muon on Blackwell (with A2O Labs): Breaking the 4-Bit Orthogonalisation Wall with INT8-RTN + UE8M0"
slug: "zipsr-muon-blackwell"
date: 2026-12-25T19:30:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Joint cross-stack study with A2O Labs (Lngel Kyo / a2o-labs/zipsr-adamw) across RTX 5070 Ti and air-gapped Modal B200: why 4-bit Muon momentum hits an orthogonalisation wall, how our shared 3.008 B/2D-param INT8-RTN + UE8M0 + Polar Express spec matches FP32 Muon at 124M–355M while cutting 1.0B optimiser state 4.40×, 5/5 SHA-256 bit-exact checkpoint parity, and A2O's Dion M_t + 2D PRNG Marchenko-Pastur validation."
displayTags: ["blackwell", "optimisers", "muon", "quantisation", "ptx", "modal"]
---
**Can you compress Muon's 2D momentum buffer to 4 bits the same way ZipSR-AdamW compresses AdamW? In this joint cross-stack study with A2O Labs (Lngel Kyo / [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)), controlled FineWeb-10B pretraining ablations give an unambiguous no: 4-bit `NF4`, `FP4-E2M1`, and `INT4` momentum all hit a hard orthogonalisation wall (`+0.168` to `+0.275` validation loss at 124M; `+0.112` at 355M), because Newton-Schulz and Polar Express push 4-bit low-singular-value quantisation noise directly into the orthogonalised update. Yet dropping the 4-byte FP32 master weight via BF16 stochastic rounding costs essentially zero (`−0.0014` nats). Replacing 4-bit momentum with our shared deterministic row-wise block-128 `INT8-RTN + UE8M0` spec (`3.008 B/2D-param` total including BF16 weights) shatters the wall — matching FP32 Muon within `+0.00230` at 124M (`100M` tokens, beating FP32 AdamW by `−0.290`) and `+0.00637` at 355M (`65.5M` tokens, a `17.5×` tighter gap than 4-bit NF4), cutting 1.0B optimiser state `4.40×` vs. FP32 Muon (`6.34×` vs. FP32 AdamW), and running air-gapped on Modal NVIDIA B200 (`0` runtime `ptxas` calls) in `3.07 / 11.42 / 38.46 ms` across 124M / 355M / 1.0B with `0-bit` CUDA Graph parity.**

This technical report is a **joint study with A2O Labs (Lngel Kyo, [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**, extending our earlier Blackwell work on [4-bit ZipSR-AdamW reproduction](/blog/zipsr-adamw-blackwell-reproduction/) and [2.1B-token zero-PyTorch B200 pretraining](/blog/zipsr-adamw-gpt2-124m-2b-b200/) (building on **A2O Labs' ZipSR-AdamW**, [arXiv:2612.32866](https://arxiv.org/abs/2612.32866), and **ZIP-SR / ZE-EDEN**, [Li et al., arXiv:2610.12444](https://arxiv.org/abs/2610.12444)) into **Muon**. Working across two completely disjoint stacks — bare-metal Blackwell PTX in [Sleek](https://github.com/ologan/sleek) (zero PyTorch, zero Triton) and Triton/PyTorch `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`) paired with the `ZipSRKernelBackend` protocol (`scalar_abi="sleek"`) in `a2o-labs/zipsr-adamw` — both teams independently discovered the same two core results: **masterless BF16-SR weights cost `~0.000`**, whilst **4-bit Muon momentum hits a hard orthogonalisation wall**. From that shared diagnosis, we collaborated directly to lock one **100% bit-portable `3.008 B/2D-param` checkpoint specification** — deterministic block-128 symmetric **`INT8-RTN`** (`cvt.rni.s32.f32`, ties-to-even) + **`UE8M0`** power-of-two scales (`127` zero sentinel) + 5-step **Polar Express** ([arXiv:2505.16932](https://arxiv.org/abs/2505.16932)). A2O Labs contributed the standalone zero-torch `INT8-RTN + UE8M0` golden blocks (verified at **`5/5` SHA-256 bit-exact parity** on live Blackwell `sm_120a` PTX), the **Dion `M_t` undamped orthogonal-complement error-feedback oracle**, and the **2D uniform-spectrum Marchenko-Pastur PRNG gate**.

<div class="bench-panel bench-panel-wide" aria-label="ZipSR-Muon INT8-RTN + UE8M0 executive scorecard across per-parameter memory footprint, FineWeb-10B convergence, 124M to 1.0B scaling, and Modal B200 speed">
  <div class="bench-legend" aria-label="Scorecard colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>ZipSR-Muon <code>INT8-RTN + UE8M0</code> (Sleek)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master copy / 4-bit wall / OOM</span></span>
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
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW: 2 bytes BF16 weights, 4 bytes FP32 master, 8 bytes FP32 m and v, totalling 14.00 bytes per parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 57.14%;"><span>8B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master Muon (M0)</strong> <span class="bar-sub">(8.00 B/2D-p state: 4B master + 4B FP32 B)</span></span>
        <span class="bar-val">10.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master Muon: 2 bytes BF16 weights, 4 bytes FP32 master, 4 bytes FP32 momentum B, totalling 10.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Masterless BF16-SR + FP32 B (M1)</strong> <span class="bar-sub">(4.00 B/2D-p state &middot; &minus;0.0014 nats vs. M0)</span></span>
        <span class="bar-val">6.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Masterless BF16-SR with FP32 momentum: 2 bytes BF16 weights plus 4 bytes FP32 momentum, totalling 6.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-Muon INT8-RTN + UE8M0</strong> <span class="bar-sub">(1.0078 B/2D-p state &middot; 1B int8 + 1/128B UE8M0)</span></span>
        <span class="bar-val bar-val-ok">3.008 B/p <span class="bar-mult bar-mult-ok">7.94&times; less 2D state</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-Muon INT8-RTN plus UE8M0: 2 bytes BF16 weights plus 1.0078 bytes INT8 momentum and UE8M0 scale, totalling 3.008 bytes per 2D parameter, 7.94 times smaller 2D state than FP32 Muon">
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
        <div class="gpu-card-title">2. Memory Scaling (Emb32)</div>
        <div class="gpu-card-meta">124M to 1.0B &middot; 16 GiB fit</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M opt state (total)</span><span class="mini-pair-gain">3.07&times; less</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 2.92 GiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 32.6%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">INT8 0.95 GiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B persistent opt state</span><span class="mini-pair-gain">4.40&times; less</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 7.64 GiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 22.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">INT8 1.74 GiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B on 16 GiB 5070 Ti</span><span class="mini-pair-gain">FITS 13.2 GiB</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">19.1 GiB OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 69.1%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">13.2 GiB FIT</span></div>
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
  <p class="bench-footnote"><strong>Why 2D compression unlocks large single-GPU Muon runs:</strong> Keeping full FP32 <code>Emb32/LN32</code> protection means 124M models only compress <code>68.2%</code> of parameters, so full-model optimiser state falls <code>2.06&times;</code> (<code>1.074 &rarr; 0.521 GiB</code> persistent). By <code>355M</code> (<code>85.1%</code> 2D) it drops <code>3.25&times;</code> persistent (<code>3.07&times;</code> total incl. <code>80 MiB</code> scratch), and by <code>1.0B</code> (<code>91.9%</code> 2D) it drops <code>4.40&times;</code> vs. FP32 Muon and <code>6.34&times;</code> vs. FP32 AdamW &mdash; fitting a <code>1.0B</code> Muon step comfortably inside a single <code>16 GiB</code> workstation GPU (<code>13.22 GiB</code> accounted vs. <code>19.12 GiB</code> FP32 Muon OOM).</p>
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
    <div class="metric-val">17.5&times;</div>
    <div class="metric-label">355M gap vs. 4-bit NF4<br><code>+0.0064</code> vs. <code>+0.1116</code> &middot; <code>3.07&times;</code> less opt</div>
  </div>
  <div class="metric">
    <div class="metric-val">5 / 5</div>
    <div class="metric-label">SHA-256 A2O golden parity<br>live <code>sm_120a</code> PTX &middot; <code>0</code> B200 <code>ptxas</code></div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; joint study with A2O Labs covering the honest 4-bit failure, our shared bit-portable <code>INT8-RTN + UE8M0</code> spec, 124M and 355M FineWeb-10B pretraining, honest memory accounting through 1.0B, air-gapped B200 execution, and A2O's golden-block, Dion <code>M_t</code>, and 2D PRNG validation:</p>
  <ol>
    <li><a href="#four-bit-wall">The honest failure: why 4-bit Muon momentum hits an orthogonalisation wall</a></li>
    <li><a href="#winning-recipe">The shared recipe with A2O Labs: <code>INT8-RTN + UE8M0</code> + Polar Express + tail-Kahan</a></li>
    <li><a href="#fineweb-pretraining">End-to-end FineWeb-10B pretraining: 124M (100M tok) &amp; 355M (65.5M tok)</a></li>
    <li><a href="#honest-memory-accounting">Honest memory accounting: why 124M looks modest and 355M&ndash;1.0B wins big</a></li>
    <li><a href="#blackwell-b200-engineering">Air-gapped Modal B200 execution, Blackwell PTX &amp; zero-recapture tail-Kahan</a></li>
    <li><a href="#cross-stack-and-dion">Joint verification with A2O Labs: 5/5 SHA-256 parity, Dion <code>M_t</code> oracle &amp; 2D PRNG gate</a></li>
    <li><a href="#source-and-reproduce">Source code, raw JSON receipts &amp; reproducing every table</a></li>
  </ol>
</nav>

---

## 1. The Honest Failure: Why 4-Bit Muon Momentum Hits an Orthogonalisation Wall {#four-bit-wall}

After 4-bit **ZipSR-AdamW** matched FP32 AdamW across 2.1 billion tokens on Blackwell ([full study](/blog/zipsr-adamw-gpt2-124m-2b-b200/)), the natural next question was obvious: *can we compress **Muon**'s 2D momentum buffer `B` to 4 bits the exact same way?*

In AdamW, each coordinate is updated elementwise, so independent blockwise 4-bit quantisation noise averages harmlessly across steps as long as the preconditioner remains unbiased. **Muon is fundamentally different.** Before updating a 2D weight matrix, Muon passes its momentum buffer `B` through a 5-step odd matrix polynomial (**Newton-Schulz** or **Polar Express**, [Amsel et al., arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) that approximates the matrix sign function `msign(B) = U Vᵀ`, mapping *every* non-zero singular value `σ_i(B)` toward `1`.

That spectral flattening creates a brutal trap for 4-bit quantisation:

{{< primer tone="ochre" label="Mechanism · Why Orthogonalisation Amplifies 4-Bit Momentum Noise" >}}
Suppose a 2D momentum matrix `B` has condition number `κ = σ_max / σ_min ≈ 100–1000`, which is routine in transformer attention and MLP projections. When you store `B` in 4-bit (`NF4`, `FP4-E2M1`, or `INT4` with 128-element blocks), you introduce an isotropic quantisation perturbation `E_q` whose singular values sit right on top of `B`'s small singular values (`σ_min(B) ≈ σ(E_q)`).

Inside `msign(B + E_q)`, Newton-Schulz / Polar Express cannot tell true small-singular-value signal from 4-bit quantisation noise — it amplifies **both** toward unit singular value `1`. Worse still, applying **stochastic rounding (SR)** to the momentum buffer `B` injects roughly `1.4×` more Frobenius noise (`||E_q||_F`) than deterministic Round-to-Nearest-Even (**RTN**), making the orthogonalised update strictly *noisier* on every single step.
{{< /primer >}}

To test this cleanly before spending large GPU hours, we first built a **pure-CPU spectral perturbation oracle** (`||msign(B + E_q) − msign(B)||_F` on synthetic `64 × 128` matrices at `κ ∈ {10, 100, 1000}` under 5-step BF16 Polar Express and Vanilla NS-5), and then ran a **17-arm GPT-2 124M FineWeb-10B ablation** (`600` steps × `65,536` tokens = `39.32M` tokens per arm, `mxfp8_hybrid`, RTX 5070 Ti).

Two results jumped off the page immediately:

1. **Masterless BF16-SR weights are essentially free (`−0.00137` nats):** Keeping `B` in FP32 while dropping the 4-byte FP32 master weight via BF16 stochastic rounding (`M1_bf16sr_fp32b_muon`) reached **`4.90663`** vs. **`4.90800`** for full FP32-master Muon (`M0_fp32_muon`). The entire accuracy loss does *not* come from removing FP32 master weights.
2. **Every 4-bit momentum format hits a hard wall (`+0.168` to `+0.275` nats), and deterministic RTN beats SR on every single format:** Across `NF4`, `FP4-E2M1`, and `INT4`, 4-bit momentum degraded validation loss by **`+0.168` to `+0.215`** under RTN and **`+0.246` to `+0.275`** under SR (`+0.079` extra penalty for NF4-SR over NF4-RTN; `+0.075` for E2M1-SR over E2M1-RTN). Even adding `bf16_int8_kahan`, NorMuon row normalisation, Cautious Weight Decay, and QKV splitting (`M4`: `5.07359`) could not rescue a 4-bit momentum buffer — because the corruption happens *upstream* of the weight update, inside the polar factor itself.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel chart of the 124M FineWeb-10B ablation: left panel compares momentum quantisation loss gaps showing INT8-RTN + UE8M0 with Polar Express at +0.0038 nats versus +0.0190 for Vanilla NS-5 and +0.169 to +0.277 for 4-bit formats; right panel plots CPU spectral perturbation at kappa=100 against real 124M validation loss showing exact Spearman rank correlation rho=1.000 across all six formats">
      <svg viewBox="0 0 920 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="20" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Momentum Quantisation Wall (124M, 39.3M tok)</text>
        <text x="20" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">FINEWEB VAL GAP Δ VS. MATCHING FP32-B BASELINE (LOWER IS BETTER)</text>
        <text x="524" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">CPU Spectral Oracle Predicts Training (ρ = 1.000)</text>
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
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Left: exact momentum quantisation penalty (<code>&Delta;</code> vs. matching BF16-SR + FP32-<code>B</code> baseline) across the 124M FineWeb-10B screen (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json"><code>results_zipsr_muon_screen124m.json</code></a>). Dropping the FP32 master weight via BF16-SR costs <code>&minus;0.0014</code> nats (essentially zero), whilst every 4-bit momentum format hits a steep cliff. Right: our pure-CPU spectral perturbation oracle (<code>&kappa; = 100</code>) predicts the exact validation-loss ranking of all six Polar Express formats (<code>6-for-6</code>, Spearman <code>&rho; = 1.000</code>).</figcaption>
</figure>

---

## 2. The Shared Recipe with A2O Labs: `INT8-RTN + UE8M0` + Polar Express + Tail-Kahan {#winning-recipe}

Once both teams independently diagnosed the `0`-cost BF16-SR masterless result and the 4-bit orthogonalisation wall, we collaborated directly with **Lngel Kyo / A2O Labs** to lock one shared **`3.008 B/2D-param`** specification — guaranteeing **100% bit-portable checkpoints** between Sleek's bare-metal Blackwell PTX (`ZipSRMuon`) and `a2o-labs/zipsr-adamw`'s Triton `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`, with `scalar_abi="sleek"` on the `ZipSRKernelBackend` protocol):

1. **Masterless BF16 weights with stochastic rounding (`2.00 B/2D-p`):** Eliminates the 4-byte FP32 master weight at zero quality cost (`−0.0014` nats in our ablation), using native hardware `cvt.rs.bf16x2.f32` on `sm_100a` and IEEE-safe software bit-add SR on `sm_120a`/`sm_100f`/`sm_103f`. Optional **ULP-relative signed `int8` Kahan** compensation (`+1.0 B/2D-p`) can be enabled permanently or hot-swapped only during cooldown via `ParameterizedGraph` with zero recapture.
2. **Deterministic row-wise block-128 `INT8-RTN + UE8M0` momentum (`1.0078125 B/2D-p`):** Each 128-element row block stores `128` signed `int8` values (`[−127, +127]`) plus **one** unsigned `UE8M0` power-of-two exponent byte (`s = 2^ceil(log2(max|B|/127))`, `e8m0 = clamp(ceil(log2(max|B|/127)) + 127, 0, 254)`), rounded with IEEE-754 **round-to-nearest-even** (`cvt.rni.s32.f32` / `np.rint`) and a locked zero-block sentinel (`amax == 0 ⇒ UE8M0 = 127, s = 1.0, q = 0`). Total 2D footprint including BF16 weights: **`3.0078125 B/2D-param`** (`3.008 B/2D-p`) — **`7.94×` smaller** 2D optimiser state than FP32 Muon (`8.00 B/2D-p`) and **`11.91×` smaller** than FP32 AdamW (`12.00 B/p`).
3. **Zero-quantisation fresh Nesterov in registers:** Inside the single-pass fused unpack kernel (`muon_int8_e8m0_ema_unpack_ptx`, `≤ 40` regs, `0 B` spills across all four Blackwell targets), `B_new = β·B_old + (1 − β)·g_clipped` and the Nesterov look-ahead `X_raw = (1 − β)·g_clipped + β·B_new` are formed in FP32 registers and written straight to BF16 chunk scratch *before* `B_new` is quantised back to `INT8-RTN + UE8M0`. The current gradient enters Polar Express with zero momentum quantisation error.
4. **5-step Polar Express orthogonalisation beats Vanilla NS-5 by `4.94×` on INT8 fidelity:** In a clean `2 × 2` attribution grid `{Vanilla NS-5, Polar Express} × {FP32 B, INT8-RTN + UE8M0}` on identical BF16-SR weights (`NorMuon = False`, `CWD = False`, `39.3M` tokens), Polar Express starts ahead on FP32 `B` (`4.90663` vs. `4.92157`) and suffers a **`4.94×` smaller** INT8 quantisation gap than Vanilla NS-5 (`+0.00384` vs. `+0.01896`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Clean 2&times;2 Attribution Arm<br><span class="th-unit">124M &middot; 39.32M tok &middot; BF16-SR weights</span></th>
      <th>Orthogonaliser<br><span class="th-unit">5-step BF16 TC</span></th>
      <th>Momentum <code>B</code><br><span class="th-unit">2D state B/p</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">INT8 Gap<br><span class="th-unit">&Delta; vs. FP32 B</span></th>
      <th class="num">CPU <code>&kappa;=100</code><br><span class="th-unit">SVD dist &darr;</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>M0_fp32_muon</code><br><span class="cmp-note">FP32 master reference</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>8.000</code> incl. master)</td>
      <td class="num">4.90800</td>
      <td class="num"><span class="cmp-note">ref</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>M1_bf16sr_fp32b_muon</code></strong><br><span class="cmp-note">Masterless BF16-SR &middot; &minus;0.00137 vs M0</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num cell-good-3"><strong>4.90663</strong></td>
      <td class="num"><span class="cmp-note">PE baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>M6_zipsr_muon_int8_e8m0_sr</code></strong><br><span class="cmp-note">Winning recipe &middot; 3.008 B/2D-p total</span></td>
      <td><strong>Polar Express</strong></td>
      <td><strong><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</strong></td>
      <td class="num cell-good-3"><strong>4.91047</strong></td>
      <td class="num cell-good-3"><strong>+0.00384</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:20.3%;"></span></div><span class="cmp-note">4.94&times; tighter</span></td>
      <td class="num cell-good-3"><strong>0.6824</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><code>M1_van_bf16sr_fp32b_vanilla_ns</code><br><span class="cmp-note">Jordan quintic (3.4445, &minus;4.775, 2.0315)</span></td>
      <td>Vanilla NS-5</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num">4.92157</td>
      <td class="num"><span class="cmp-note">NS-5 baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>M8_zipsr_muon_int8_e8m0_vanilla_ns</code><br><span class="cmp-note">Same INT8 momentum, weaker poly</span></td>
      <td>Vanilla NS-5</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</td>
      <td class="num cell-warn-1">4.94053</td>
      <td class="num cell-warn-1">+0.01896<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">4.94&times; wider</span></td>
      <td class="num cell-warn-1">1.6926</td>
    </tr>
    <tr>
      <td class="nowrap"><code>M7_zipsr_muon_int8_e8m0_nm_cwd</code><br><span class="cmp-note">Honest ablation: +NorMuon +CWD +QKV</span></td>
      <td>Polar Express</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.011</code>)</td>
      <td class="num cell-warn-1">4.93525</td>
      <td class="num cell-warn-1">+0.02862</td>
      <td class="num">&mdash;</td>
    </tr>
  </tbody>
</table>
</div>

*Why `M7` (`+NorMuon +CWD`) was excluded from the main training runs:* Adding NorMuon row normalisation and Cautious Weight Decay at the shared learning rate cost `+0.02478` nats relative to clean `M6` (`4.93525` vs. `4.91047`). Keeping the recipe minimal — pure `INT8-RTN + UE8M0` + Polar Express + `split_qkv` — delivered both the cleanest implementation and the tightest loss parity.

---

## 3. End-to-End FineWeb-10B Pretraining: 124M (`100M` tok) & 355M (`65.5M` tok) {#fineweb-pretraining}

We next promoted the winning `INT8-RTN + UE8M0` recipe to two full FineWeb-10B pretraining studies on a single RTX 5070 Ti (`16 GiB`, `mxfp8_hybrid` Tensor Core compute, `split_qkv = True`, WSD `1-sqrt` learning-rate decay, `max_lr = 6e-4`, `muon_lr_mult = 1.5`, `wd = 0.1`, `0` PyTorch):

1. **GPT-2 124M across `100.01M` tokens (`3,052` steps × `32,768` tok/step):** Five full arms (`T0` FP32 AdamW, `T1` 4-bit ZipSR-AdamW Kahan, `T2` FP32 Muon, `T5` ZipSR-Muon `INT8-SR`, `T6` ZipSR-Muon `INT8-Kahan`) — all five passing strict `0-bit` `CUDAGraph` parity (`576` nodes, `max_abs_diff = 0.0`) and recording `0` non-finite steps across `15,260` total updates.
2. **GPT-2 355M across `65.54M` tokens (`1,000` steps × `65,536` tok/step, `BS = 4 × 16`):** Direct three-way head-to-head of `S0` FP32 Muon vs. `S1` 4-bit NF4 ZipSR-Muon vs. `S3` `INT8-RTN + UE8M0` ZipSR-Muon — proving both the 4-bit failure and the INT8 breakthrough at 355M scale.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel FineWeb-10B training loss curves on RTX 5070 Ti: left panel shows GPT-2 124M over 100M tokens where ZipSR-Muon INT8-SR and INT8-Kahan overlay FP32 Muon tightly while finishing 0.290 nats below FP32 AdamW; right panel shows GPT-2 355M over 65.5M tokens where 4-bit NF4 separates visibly above FP32 Muon while ZipSR-Muon INT8-SR overlays FP32 Muon within +0.0064 val nats">
      <svg viewBox="0 0 920 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">GPT-2 124M FineWeb-10B (100M Tokens)</text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">INT8-MUON OVERLAYS FP32 MUON · −0.290 NATS VS. ADAMW</text>
        <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">GPT-2 355M FineWeb-10B (65.5M Tokens)</text>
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
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Exact FineWeb-10B training curves plotted from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json"><code>results_zipsr_muon_train124m.json</code></a> and <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json"><code>results_zipsr_muon_train355m.json</code></a>. On both 124M and 355M, deterministic <code>INT8-RTN + UE8M0</code> tracks FP32 Muon almost line-for-line, whereas 4-bit NF4 peels away early and finishes <code>+0.1116</code> nats behind.</figcaption>
</figure>

### 3.1 GPT-2 124M (`100.01M` Tokens, `3,052` Steps, RTX 5070 Ti)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Arm<br><span class="th-unit">124M &middot; <code>mxfp8_hybrid</code> &middot; WSD <code>1-sqrt</code></span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">&Delta; vs. FP32 Muon<br><span class="th-unit">nat</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (B/p)</span></th>
      <th class="num">Peak VRAM<br><span class="th-unit">GiB (driver)</span></th>
      <th class="num">Speed<br><span class="th-unit">k tok/s (ms)</span></th>
      <th>0-Bit Parity<br><span class="th-unit">576 nodes</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>T0_fp32_adamw</code><br><span class="cmp-note">FP32 AdamW baseline</span></td>
      <td class="num cell-warn-1">4.38922</td>
      <td class="num cell-warn-1">+0.29274</td>
      <td class="num">1.391<span class="cmp-note">12.00 B/p</span></td>
      <td class="num">7.334</td>
      <td class="num">103.9<span class="cmp-note">315.3 ms</span></td>
      <td class="cell-yes">PASS (0.0)</td>
    </tr>
    <tr>
      <td class="nowrap"><code>T1_zipsr_adamw_kahan</code><br><span class="cmp-note">4-bit ZipSR-AdamW + Kahan</span></td>
      <td class="num cell-warn-1">4.35700</td>
      <td class="num cell-warn-1">+0.26052</td>
      <td class="num cell-good-2">0.605<span class="cmp-note">5.22 B/p</span></td>
      <td class="num cell-good-2">6.476</td>
      <td class="num">104.6<span class="cmp-note">313.2 ms</span></td>
      <td class="cell-yes">PASS (0.0)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>T2_fp32_muon</code></strong><br><span class="cmp-note">FP32 Master + FP32 B &middot; PE</span></td>
      <td class="num cell-good-3"><strong>4.09648</strong></td>
      <td class="num">0.00000</td>
      <td class="num">1.162<div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">9.27 B/p</span></td>
      <td class="num">7.007</td>
      <td class="num">99.0<span class="cmp-note">330.9 ms</span></td>
      <td class="cell-yes">PASS (0.0)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>T5_zipsr_muon_int8_sr</code></strong><br><span class="cmp-note">BF16-SR + <code>INT8-RTN+UE8M0</code></span></td>
      <td class="num cell-good-3"><strong>4.09878</strong></td>
      <td class="num cell-good-3"><strong>+0.00230</strong><span class="cmp-note">&minus;0.290 vs AdamW</span></td>
      <td class="num cell-good-3"><strong>0.609</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:52.4%;"></span></div><span class="cmp-note">4.50 B/p &middot; 1.91&times;</span></td>
      <td class="num cell-good-2"><strong>6.478</strong><span class="cmp-note">&minus;0.529 GiB</span></td>
      <td class="num cell-good-1"><strong>99.4</strong><span class="cmp-note">329.6 ms</span></td>
      <td class="cell-yes">PASS (0.0)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>T6_zipsr_muon_int8_kahan</code></strong><br><span class="cmp-note"><code>INT8-RTN+UE8M0</code> + INT8 Kahan</span></td>
      <td class="num cell-good-3"><strong>4.09759</strong></td>
      <td class="num cell-good-3"><strong>+0.00111</strong><span class="cmp-note">51.7% tighter</span></td>
      <td class="num cell-good-2">0.688<div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:59.2%;"></span></div><span class="cmp-note">5.18 B/p</span></td>
      <td class="num cell-good-1">6.596</td>
      <td class="num cell-good-1">99.3<span class="cmp-note">329.9 ms</span></td>
      <td class="cell-yes">PASS (0.0)</td>
    </tr>
  </tbody>
</table>
</div>

### 3.2 GPT-2 355M (`65.54M` Tokens, `1,000` Steps, RTX 5070 Ti)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Arm<br><span class="th-unit">355M &middot; <code>BS=4&times;16</code> &middot; <code>mxfp8_hybrid</code></span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">&Delta; vs. FP32 Muon<br><span class="th-unit">nat</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (B/p)</span></th>
      <th class="num">Accounted / Peak<br><span class="th-unit">GiB</span></th>
      <th class="num">Speed<br><span class="th-unit">k tok/s (ms)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>S0_355m_fp32_muon</code></strong><br><span class="cmp-note">FP32 Master + FP32 B &middot; PE</span></td>
      <td class="num cell-good-3"><strong>4.25146</strong></td>
      <td class="num">0.00000</td>
      <td class="num">2.918<div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">8.59 B/p</span></td>
      <td class="num">10.35 / 11.75</td>
      <td class="num">44.80<span class="cmp-note">1,462.8 ms</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>S1_355m_zipsr_muon_sr</code><br><span class="cmp-note">4-bit NF4-RTN + BF16-SR</span></td>
      <td class="num cell-bad-1">4.36304</td>
      <td class="num cell-bad-1">+0.11158<span class="cmp-note">4-bit wall</span></td>
      <td class="num cell-good-2">0.817<div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:28.0%;"></span></div><span class="cmp-note">2.24 B/p</span></td>
      <td class="num">8.25 / 11.13</td>
      <td class="num">44.90<span class="cmp-note">1,459.7 ms</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>S3_355m_zipsr_muon_int8_sr</code></strong><br><span class="cmp-note"><code>INT8-RTN + UE8M0</code> + BF16-SR</span></td>
      <td class="num cell-good-3"><strong>4.25783</strong></td>
      <td class="num cell-good-3"><strong>+0.00637</strong><span class="cmp-note">17.5&times; tighter</span></td>
      <td class="num cell-good-3"><strong>0.951</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:78px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:32.6%;"></span></div><span class="cmp-note">2.64 B/p &middot; 3.07&times;</span></td>
      <td class="num cell-good-3"><strong>8.38 / 10.69</strong><span class="cmp-note">&minus;1.07 GiB peak</span></td>
      <td class="num cell-good-2"><strong>44.85</strong><span class="cmp-note">1,461.1 ms</span></td>
    </tr>
  </tbody>
</table>
</div>

At `355M`, `ZipSR-Muon INT8-SR` collapses the 4-bit validation-loss penalty by **`17.52×`** (`+0.11158 → +0.00637`), cuts total optimiser state **`3.07×`** (`2.918 → 0.951 GiB`, **`3.25×`** on persistent state), saves **`1.967 GiB`** accounted VRAM (**`1.066 GiB`** driver peak VRAM), and matches FP32 Muon throughput (`44.85k` vs. `44.80k tok/s`). *(Note: at 355M `micro_steps = 16`, we opted into non-deterministic FP32 atomic `dQ` in FlashAttention-4 backward for speed, so forward loss stayed `0-bit` exact on all three arms whilst backward grads showed expected atomic-order rounding of `9.3e-10` on `S0` and `1.17e-3` on `S1`/`S3`; standalone optimiser graphs on both RTX 5070 Ti and Modal B200 pass strict `0-bit` parity everywhere.)*

---

## 4. Honest Memory Accounting: Why 124M Looks Modest and 355M–1.0B Wins Big {#honest-memory-accounting}

Look closely at the 124M table above: driver peak VRAM dropped from `7.01 GiB` (FP32 Muon) to `6.48 GiB` (`−0.53 GiB`), whereas `ZipSR-AdamW` vs. `FP32 AdamW` saved `−0.86 GiB` (`7.33 → 6.48 GiB`). Good engineering explains *why* rather than cherry-picking ratios:

1. **FP32 Muon already halves 2D moment state relative to AdamW:** Standard Muon keeps only *one* 4-byte momentum buffer `B` per 2D parameter (`8 B/2D-p` with master weights) instead of AdamW's two (`m + v`, `12 B/p`).
2. **At 124M, `Emb32` (`wte`/`wpe`) is `31.8%` of the entire model:** Keeping full FP32 `Emb32/LN32` protection (`12 B/p` on `39.5M` embedding and 1D parameters = `0.44 GiB`) leaves only `68.2%` of parameters (`84.9M`) inside the 2D Muon trunk. On top of that, non-checkpointed activations (`3.36 GiB` slab), gradients (`0.46 GiB`), accumulation buffers (`0.46 GiB`), and parameters (`0.23 GiB`) dominate total VRAM at 124M.
3. **Chunked scratch stays flat (`80–125 MiB`) as models grow `8×`:** Because `ZipSRMuon` orthogonalises homogeneous-shape buckets in fixed-budget chunks (`C = 8` at 124M, `C = 4` at 355M/774M, `C = 2` at 1.0B), the temporary BF16 Polar Express scratch stays pinned at `80–125 MiB` regardless of depth. As the 2D trunk climbs from **`68.2%` (124M)** to **`85.1%` (355M)** to **`91.9%` (1.0B)**, total persistent state plunges from **`4.50 B/p` → `2.64 B/p` → `1.89 B/p`** — flipping a `1.0B` training step on a single `16 GiB` workstation GPU from an immediate OOM under both FP32 AdamW (`22.41 GiB`) and FP32 Muon (`19.12 GiB`) into a comfortable **`13.22 GiB` fit** (`14.06 GiB` even with full INT8 Kahan!).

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
      <td class="num cell-bad-1">8.651<span class="cmp-note">17.69 GiB OOM</span></td>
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
      <td class="num cell-good-3">OOM &rarr; <strong>13.22 GiB</strong></td>
    </tr>
  </tbody>
</table>
</div>

*Persistent state excludes bounded chunk scratch (`90.0 / 80.0 / 125.1 / 90.0 MiB`), which is included in the `plan_memory` 16 GiB totals (`774M` and `1.0B` use layer checkpointing + logit recomputation, matching `test_zipsr_muon_cpu.py`). Adding ULP-relative `int8` Kahan brings 1.0B persistent state to `2.580 GiB` (`2.811 B/p`, `2.96×` vs. FP32 Muon, `14.06 GiB` total — still fitting 16 GiB).*

---

## 5. Air-Gapped Modal B200 Execution, Blackwell PTX & Zero-Recapture Tail-Kahan {#blackwell-b200-engineering}

Every kernel in `ZipSRMuon` is compiled strictly offline across four Blackwell targets — desktop **`sm_120a`** (RTX 5070 Ti) and datacentre **`sm_100a` / `sm_100f` / `sm_103f`** (B200 / B300) — with **`0 B` stack spills**, **`fence_lint = PASS`**, and **`pdl_lint = PASS`** across all **`148` pure-PTX kernels** (`≤ 40` regs on all `8` `int8_e8m0` unpack variants) plus **`3` batched Tensor Core BF16 NS `@kernel` programs** (`batched_bf16_gram`, `batched_bf16_sym`, `batched_bf16_affine` in [`ns_kernels.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/ns_kernels.py), `41 / 56 / 53` regs on `sm_100f`/`sm_103f` with `tcgen05` Cluster Launch Control (`clc`) + Programmatic Dependent Launch (`pdl`)).

- **Dual-target B200 dispatch:** On B200, pure-PTX weight-apply kernels target `sm_100a` to emit native hardware **`cvt.rs.bf16x2.f32`** stochastic rounding, whilst `resolve_ns_target("sm_100a") → "sm_100f"` routes the batched Tensor Core Polar Express GEMMs onto family-portable `tcgen05 + CLC + PDL` cubins.
- **Air-gapped Modal B200 verification (`0` runtime `ptxas` calls):** Using our [offline precompile & single-container Modal workflow](/blog/remote-b200-for-pennies/), all six `124M / 355M / 1.0B × {4-bit, INT8-RTN + UE8M0}` standalone graphs executed live on an NVIDIA B200 (`178.36 GiB` HBM3e, CUDA `13.5`) in **`69.22 s`** total wall time with **`0` runtime `ptxas` invocations**, hardware `cvt.rs.bf16x2.f32`, upgraded PDL graph edges, `g.upload()`, and **`6/6` `0-bit` `cuda_graph_bit_exact` parity**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale &amp; Target<br><span class="th-unit">Modal B200 &middot; <code>0</code> runtime <code>ptxas</code></span></th>
      <th>Variant<br><span class="th-unit">HW <code>cvt.rs</code> + <code>tcgen05 CLC PDL</code></span></th>
      <th class="num">Persistent<br><span class="th-unit">B/param</span></th>
      <th class="num">Compression<br><span class="th-unit">vs. FP32-M / AdamW</span></th>
      <th class="num">Median Step<br><span class="th-unit">ms (min)</span></th>
      <th class="num">Graph<br><span class="th-unit">nodes (PDL)</span></th>
      <th class="num">B200 VRAM<br><span class="th-unit">GiB used</span></th>
      <th>0-Bit<br><span class="th-unit">Parity</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>124M</strong><br><span class="cmp-note"><code>sm_100a</code> / <code>sm_100f</code></span></td>
      <td><code>zipsr_4bit</code></td>
      <td class="num">4.171</td>
      <td class="num">2.22&times; / 2.88&times;</td>
      <td class="num">2.785<span class="cmp-note">2.780 min</span></td>
      <td class="num">194</td>
      <td class="num">1.812</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>124M</strong><br><span class="cmp-note">winning recipe</span></td>
      <td><strong><code>zipsr_int8</code></strong></td>
      <td class="num cell-good-2"><strong>4.496</strong></td>
      <td class="num">2.06&times; / 2.67&times;</td>
      <td class="num cell-good-3"><strong>3.067</strong><span class="cmp-note">3.051 min</span></td>
      <td class="num">194</td>
      <td class="num">1.844</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>355M</strong><br><span class="cmp-note"><code>sm_100a</code> / <code>sm_100f</code></span></td>
      <td><code>zipsr_4bit</code></td>
      <td class="num">2.237</td>
      <td class="num">3.84&times; / 5.37&times;</td>
      <td class="num">10.078<span class="cmp-note">10.070 min</span></td>
      <td class="num">688</td>
      <td class="num">2.969</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>355M</strong><br><span class="cmp-note">winning recipe</span></td>
      <td><strong><code>zipsr_int8</code></strong></td>
      <td class="num cell-good-2"><strong>2.642</strong></td>
      <td class="num cell-good-2"><strong>3.25&times;</strong> / 4.54&times;</td>
      <td class="num cell-good-3"><strong>11.415</strong><span class="cmp-note">11.395 min</span></td>
      <td class="num">688</td>
      <td class="num">3.094</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>1.0B</strong><br><span class="cmp-note"><code>sm_100a</code> / <code>sm_100f</code></span></td>
      <td><code>zipsr_4bit</code></td>
      <td class="num">1.454</td>
      <td class="num">5.73&times; / 8.26&times;</td>
      <td class="num">36.528<span class="cmp-note">34.214 min</span></td>
      <td class="num">1,828</td>
      <td class="num">6.031</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>1.0B</strong><br><span class="cmp-note">winning recipe</span></td>
      <td><strong><code>zipsr_int8</code></strong></td>
      <td class="num cell-good-3"><strong>1.892</strong></td>
      <td class="num cell-good-3"><strong>4.40&times;</strong> / <strong>6.34&times;</strong></td>
      <td class="num cell-good-3"><strong>38.462</strong><span class="cmp-note">37.748 min</span></td>
      <td class="num">1,828</td>
      <td class="num cell-good-3"><strong>6.437</strong></td>
      <td class="cell-yes">PASS</td>
    </tr>
  </tbody>
</table>
</div>

On the desktop RTX 5070 Ti (`124M`, `64 MiB` L2 flush, `194` graph nodes, `0-bit` parity), standalone optimiser steps drop from **`20.903 ms`** (`M0` FP32 Muon) to **`20.142 ms`** (`M1` BF16-SR) and **`19.526 ms`** (`M2` compressed). Meanwhile, our `128 × 128` sub-ULP WSD tail stagnation test (`250` steps at `lr = 5e-4`, initial distance `3.864`) confirmed that naive `bf16_rtn` freezes completely (`0.0%` reduction, `0.0%` weights changed), whereas `bf16_sr` reduces distance **`47.60%`** (`2.025`), `bf16_int8_kahan` reaches **`55.20%`** (`1.731`), and `fp32_master` reaches **`59.36%`** (`1.570`).

Better still, using Sleek's [CUDA 13.5 Parameterized Graphs](/blog/parameterized-cuda-graphs-cuda-135/), `ZipSRMuon.build_parameterized_apply_graph()` binds both the `bf16_sr` and `bf16_int8_kahan` apply cubins behind a `local_dispatch` switch (`pg(opt._step_buf, int(opt.kahan_active))`). Calling `opt.activate_tail_kahan()` at the start of WSD cooldown flips every 2D Muon weight update from stochastic rounding to ULP-relative `int8` Kahan in place — preserving all momentum buffers with **zero graph recapture**.

---

## 6. Joint Verification with A2O Labs: `5/5` SHA-256 Parity, Dion `M_t` Oracle & 2D PRNG Gate {#cross-stack-and-dion}

To turn independent algorithmic convergence into a rock-solid cross-stack contract, **A2O Labs (Lngel Kyo)** contributed three standalone zero-torch verification harnesses — covering bit-exact `INT8-RTN + UE8M0` golden blocks, a forward-looking **Dion `M_t`** error-feedback oracle, and a **2D uniform-spectrum Marchenko-Pastur PRNG gate** — which we verified directly against Sleek's NumPy reference and live Blackwell `sm_120a` PTX.

### 6.1 Bit-Exact `5/5` SHA-256 Golden Block Parity (A2O Golden Suite × Live `sm_120a` PTX)

Cross-stack checkpoint portability fails silently when subtle rounding corners diverge — for example, `floor(x + 0.5)` instead of IEEE-754 ties-to-even (`cvt.rni.s32.f32` / `np.rint`), or `UE8M0 = 0` instead of `UE8M0 = 127` on all-zero blocks. Running A2O Labs' five standalone zero-torch `INT8-RTN + UE8M0` golden edge-case blocks (`block_size = 128`) directly through our pure-PTX `sm_120a` kernel and NumPy reference achieved **`5/5` SHA-256 bit-exact parity** on both quantised `int8` payloads and decoded FP32 outputs, locking byte-for-byte checkpoint compatibility between Sleek and `a2o-labs/zipsr-adamw` (`MuonWithZipSRAux` with `muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`; `ZipSRKernelBackend` `scalar_abi="sleek"`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Golden Edge-Case Block<br><span class="th-unit">128 elements &middot; <code>cvt.rni.s32.f32</code></span></th>
      <th class="num"><code>UE8M0</code><br><span class="th-unit">u8</span></th>
      <th class="num">Scale<br><span class="th-unit">FP32</span></th>
      <th><code>q_int8</code> SHA-256<br><span class="th-unit">first 16 hex</span></th>
      <th><code>decoded_fp32</code> SHA-256<br><span class="th-unit">first 16 hex</span></th>
      <th>Live <code>sm_120a</code><br><span class="th-unit">PTX Parity</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>block_0_normal_pos_neg</code></td>
      <td class="num">121</td>
      <td class="num"><code>2^-6</code> (0.015625)</td>
      <td><code>990b55a3ac43ff5c</code></td>
      <td><code>46075c29ab39c4ea</code></td>
      <td class="cell-yes">EXACT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>block_1_exact_half_integers</code><br><span class="cmp-note">catches <code>floor+0.5</code> drift on &minus;1.5, +0.5, +2.5</span></td>
      <td class="num">127</td>
      <td class="num"><code>2^0</code> (1.0)</td>
      <td><code>bf7f2818490a5921</code></td>
      <td><code>69f5140cf2a02bc5</code></td>
      <td class="cell-yes">EXACT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>block_2_tiny_subnormal_underflow</code></td>
      <td class="num">0</td>
      <td class="num"><code>2^-127</code> (5.88e-39)</td>
      <td><code>a5fcc28f828fb755</code></td>
      <td><code>bcb81711860ec8e5</code></td>
      <td class="cell-yes">EXACT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>block_3_full_scale_127</code></td>
      <td class="num">129</td>
      <td class="num"><code>2^2</code> (4.0)</td>
      <td><code>6755f394a5eff879</code></td>
      <td><code>b31678a439df9475</code></td>
      <td class="cell-yes">EXACT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>block_4_all_zero_sentinel</code></td>
      <td class="num">127</td>
      <td class="num"><code>2^0</code> (1.0)</td>
      <td><code>38723a2e5e8a17aa</code></td>
      <td><code>076a27c79e5ace2a</code></td>
      <td class="cell-yes">EXACT</td>
    </tr>
  </tbody>
</table>
</div>

### 6.2 A2O's Dion `M_t` Error-Feedback Oracle & 2D PRNG Marchenko-Pastur Gate

Looking ahead to distributed low-rank orthogonalised optimisers like **Dion** (where an undamped orthogonal-complement error-feedback buffer `M_t` with `m_perp_decay = 1.0` accumulates residuals across steps), does the same deterministic `INT8-RTN` principle hold? **A2O Labs** contributed a standalone zero-torch Dion `M_t` error-feedback oracle (`d = 256, r = 64, 200` steps, `μ = 0.95`) spanning two stress regimes (`heavy_tail_stress` with Student-t `df = 3` plus sparse spikes, and `well_gapped_spiked` low-noise signal), gating subspace drift (`Δ_sub ≤ 0.05`), orthogonal-complement norm ratio (`ρ_⊥ ∈ [0.90, 1.15]`), and orthonormality (`≤ 1e-5`).

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel chart: left panel shows 16 GiB RTX 5070 Ti plan_memory totals from 124M to 1.0B where FP32 AdamW and FP32 Muon OOM at 1.0B whilst ZipSR-Muon INT8-SR fits at 13.22 GiB; right panel shows Dion error-feedback orthogonal-complement norm ratio over 200 steps where deterministic INT8-RTN plateaus cleanly whilst INT8-SR blows up monotonically">
      <svg viewBox="0 0 920 318" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">16 GiB Single-GPU Fit Scaling (124M → 1.0B)</text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">PLAN_MEMORY TOTAL ACCOUNTED GIB · RTX 5070 TI CEILING 15.5 GIB</text>
        <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Dion M_t Look-Ahead: RTN Plateaus, SR Blows Up</text>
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
  <figcaption class="figure-caption"><strong>Figure 3.</strong> Left: exact <code>Trainer.plan_memory()</code> totals on a 16 GiB RTX 5070 Ti — <code>ZipSR-Muon INT8-SR</code> turns 1.0B training from a double OOM (<code>22.41 GiB</code> AdamW, <code>19.12 GiB</code> FP32 Muon) into a <code>13.22 GiB</code> fit. Right: Dion <code>M_t</code> error-feedback oracle over 200 steps in the well-gapped spiked regime — deterministic <code>INT8-RTN</code> plateaus cleanly after step 50 whilst <code>INT8-SR</code> undergoes undamped random-walk blow-up.</figcaption>
</figure>

The quantitative separation is stark across both regimes:

- **Heavy-tail stress (Student-t `df = 3` + spikes):** Deterministic **`INT8-RTN + UE8M0` Block-64** (`Δ_sub = 0.0308`, `ρ_⊥ = 1.0655`) and **Block-128** (`Δ_sub = 0.0353`, `ρ_⊥ = 1.0722`) both **pass all three gates** (`Δ_sub ≤ 0.05`, `ρ_⊥ ∈ [0.90, 1.15]`, `ortho_err ≤ 1.53e-7`), whilst `INT8-SR` fails `ρ_⊥` (`1.179` / `1.187`).
- **Well-gapped spiked regime:** Deterministic `INT8-RTN` Block-64 passes subspace drift (`Δ_sub = 0.0206 ≤ 0.05`) and plateaus cleanly on orthogonal-complement energy (`ρ_⊥ = 1.290 → 1.273 → 1.280`, sitting slightly above the tight `1.15` ceiling compared with `1.020` for `BF16`). *Follow-up lead:* A2O Labs traced this gap to **coupled block-scale inflation** — the ~20× larger rank-`r` projection `μ·P·Rᵀ` sets the shared `UE8M0` scale for `M_⊥`; decoupling BF16 `(P, R)` with `INT8-RTN + UE8M0` `M_⊥` at zero damping drops `ρ_⊥` from `1.308` to `1.0025 / 1.0029` (beating BF16 `M_t` at `1.020`) and cuts `Δ_sub` 5–6× to `0.0048` (see our standalone follow-up draft [ZipSR-Dion on Blackwell](/blog/zipsr-dion-blackwell/)). By contrast, `INT8-SR` grows monotonically (`1.528 → 1.680 → 1.757` for Block-64; `1.587 → 1.729 → 1.797` for Block-128) — an undamped random walk in the orthogonal complement.

Finally, because Muon updates are **2D matrices** whose singular-value spectrum governs every step, **A2O Labs** also contributed a standalone **2D uniform-spectrum Marchenko-Pastur PRNG gate** (`512 × 512`, `N = 262,144`, thresholds `σ_max / MP_edge ≤ 1.08`, `row/col max |z| < 5.0`, `lag-128 |z| < 4.0`) auditing four PRNGs used for BF16 stochastic rounding:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>PRNG<br><span class="th-unit">512&times;512 2D SR stress</span></th>
      <th class="num"><code>raw_uniform</code><br><span class="th-unit">&sigma;/MP (&le;1.08)</span></th>
      <th class="num"><code>raw_lo16</code><br><span class="th-unit">&sigma;/MP (rank)</span></th>
      <th class="num">Muon SR <code>hi16</code><br><span class="th-unit">&sigma;/MP</span></th>
      <th class="num">Muon SR <code>lo16</code><br><span class="th-unit">&sigma;/MP</span></th>
      <th class="num">Max Row/Col<br><span class="th-unit">|z| (&lt;5.0)</span></th>
      <th class="num">Lag-128<br><span class="th-unit">|z| (&lt;4.0)</span></th>
      <th>Verdict<br><span class="th-unit">4 groups</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>philox_4x32_7</code><br><span class="cmp-note">A2O Triton reference</span></td>
      <td class="num">0.9771</td>
      <td class="num">1.0006 (512)</td>
      <td class="num">0.9961</td>
      <td class="num">0.9901</td>
      <td class="num">4.23</td>
      <td class="num">1.88</td>
      <td class="cell-yes">4 / 4 PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>lowbias32</code></strong><br><span class="cmp-note">Sleek Blackwell PTX</span></td>
      <td class="num cell-good-2">0.9948</td>
      <td class="num cell-good-2">0.9955 (512)</td>
      <td class="num cell-good-2">0.9945</td>
      <td class="num cell-good-2">0.9994</td>
      <td class="num cell-good-2">3.60</td>
      <td class="num cell-good-2">1.46</td>
      <td class="cell-yes">4 / 4 PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><code>pcg32_xsh_rr</code><br><span class="cmp-note">PCG-XSH-RR baseline</span></td>
      <td class="num">0.9905</td>
      <td class="num">0.9973 (512)</td>
      <td class="num">0.9973</td>
      <td class="num">0.9868</td>
      <td class="num">3.41</td>
      <td class="num">1.90</td>
      <td class="cell-yes">4 / 4 PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><code>lcg32_bare</code><br><span class="cmp-note">unmixed LCG (control)</span></td>
      <td class="num">0.9884</td>
      <td class="num cell-bad-2"><strong>1.5765 (128!)</strong></td>
      <td class="num">1.0022</td>
      <td class="num">0.9950</td>
      <td class="num">3.80</td>
      <td class="num">0.36</td>
      <td class="cell-no">FAIL (lo16)</td>
    </tr>
  </tbody>
</table>
</div>

`lowbias32`, `philox_4x32_7`, and `pcg32_xsh_rr` all sit squarely on the Marchenko-Pastur edge (`0.977–1.001`) at full `512/512` rank, whereas a bare 32-bit LCG collapses its lower-16-bit slice to **rank `128/512`** and spikes `σ_max / MP` to **`1.5765`** (`71.34` vs. `45.25`) — a crisp reminder never to cut corners on PRNG bit mixing inside 2D stochastic-rounding kernels.

---

## 7. Source Code, Raw JSON Receipts & Reproducing Every Table {#source-and-reproduce}

Every pure-PTX kernel, batched Tensor Core Polar Express program, CPU verification test, study harness, and raw JSON receipt lives openly in [`ologan/sleek-experiments/zipsr-muon`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-muon), completely outside core [Sleek](https://github.com/ologan/sleek) (`pip install ologan-sleek`):

- **Engineering report:** [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/REPORT.md) (complete tables including full B200 receipt details)
- **Optimiser & PTX implementation:** [`zipsr_muon.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon.py), [`zipsr_muon_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon_ptx.py), [`ns_kernels.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/ns_kernels.py)
- **Study harness & CPU suite:** [`run_zipsr_muon_study.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/run_zipsr_muon_study.py), [`test_zipsr_muon_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/test_zipsr_muon_cpu.py)
- **Raw JSON receipts:** [`results_zipsr_muon_bench.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_bench.json), [`results_zipsr_muon_screen124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json), [`results_zipsr_muon_train124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json), [`results_zipsr_muon_train355m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json), [`results_zipsr_muon_b200_r121.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_b200_r121.json)

```bash
# 1. Pure-CPU verification, spectral oracle, plan_memory (124M..1.0B)
#    and 4-target PTX compile (zero CUDA, zero torch)
SLEEK_DSL_BLOCK=torch pytest zipsr-muon/test_zipsr_muon_cpu.py -v

# 2. Sub-ULP tail stagnation & RTX 5070 Ti L2-flushed microbench
python3 zipsr-muon/run_zipsr_muon_study.py --mode bench \
  --out zipsr-muon/results_zipsr_muon_bench.json

# 3. 124M 17-arm FineWeb-10B ablation screen (incl. 2x2 PE vs NS-5)
python3 zipsr-muon/run_zipsr_muon_study.py --mode screen124m \
  --attn-nondet-dq --out zipsr-muon/results_zipsr_muon_screen124m.json

# 4. 100M-token GPT-2 124M & 65.5M-token GPT-2 355M pretraining studies
python3 zipsr-muon/run_zipsr_muon_study.py --mode train124m \
  --arms T0_fp32_adamw,T1_zipsr_adamw_kahan,T2_fp32_muon,T5_zipsr_muon_int8_sr,T6_zipsr_muon_int8_kahan \
  --winner-no-normuon --winner-no-cwd --attn-nondet-dq
python3 zipsr-muon/run_zipsr_muon_study.py --mode train355m \
  --arms S0_355m_fp32_muon,S1_355m_zipsr_muon_sr,S3_355m_zipsr_muon_int8_sr \
  --attn-nondet-dq
```

This study is a joint cross-stack collaboration between **Ologan (Sleek)** and **A2O Labs (Lngel Kyo / [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**. Independently uncovering the `0`-cost BF16-SR masterless result and the 4-bit orthogonalisation wall across Triton/PyTorch (`MuonWithZipSRAux` with `muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`; `ZipSRKernelBackend` `scalar_abi="sleek"`) and bare-metal Blackwell PTX — then locking one shared `3.008 B/2D-param` `INT8-RTN + UE8M0` checkpoint spec backed by A2O's `5/5` SHA-256 golden suite, Dion `M_t` error-feedback oracle, and 2D Marchenko-Pastur PRNG gate — is open-source engineering at its best.
