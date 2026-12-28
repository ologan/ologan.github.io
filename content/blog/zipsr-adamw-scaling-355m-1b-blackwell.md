---
title: "Scaling ZipSR-AdamW Beyond 124M (355M / 774M / 1.0B) on NVIDIA Blackwell"
slug: "zipsr-adamw-scaling-355m-1b-blackwell"
date: 2026-12-28T11:30:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Zero-PyTorch NVIDIA Blackwell scaling study of 4-bit ZipSR-AdamW (Sleek v0.2.3) from 124M to 1.0B across RTX 5070 Ti (16 GiB) and NVIDIA B200: monotonic 2.65× → 6.18× optimiser compression, live 774M and 1.0B convergence on a single 16 GiB GPU where FP32 AdamW OOMs, unconfounded 355M 100M-token Cautious-2D and Kahan ablations, and 28/28 0-bit B200 parity with MXFP8 beating BF16 at every scale."
displayTags: ["blackwell", "optimisers", "quantisation", "ptx", "modal"]
---
<div class="callout callout-warn" role="note" aria-label="Unlisted review draft notice">
  <p><span class="badge badge-draft">Unlisted Draft &middot; A2O Labs Review</span> Part 1 of our Blackwell Optimiser Compression Trilogy extends our 124M validation of 4-bit <code>ZipSR-AdamW</code> across <strong>355M</strong>, <strong>774M</strong>, and <strong>1.0B</strong> parameters — unified entirely on <strong>Sleek <code>v0.2.3</code></strong> (zero PyTorch, zero Triton). All figures and tables come directly from persisted live GPU JSON receipts in <a href="https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw"><code>sleek-experiments/zipsr-adamw/</code></a>.</p>
</div>

At GPT-2 `124M`, fixed FP32 embeddings hide most of a 4-bit optimiser's memory win. Scale the transformer trunk to **`1.0B`**, and the exact same **`ZipSR-AdamW`** recipe jumps from **`2.65×`** to **`6.18×`** whole-model compression — shrinking optimiser state from **`11.01 GiB` to `1.78 GiB`** and unlocking live `774M` and `1.0B` FineWeb-10B pretraining on a single `16 GiB` desktop GPU where FP32 AdamW crashes with `CUDA_ERROR_OUT_OF_MEMORY`.

**TL;DR (all measurements live on Sleek `v0.2.3`, zero PyTorch):**

- **Monotonic compression (`2.65× → 6.18×`):** Protecting fixed `Emb32/LN32` dilutes from `31.8%` of parameters at `124M` down to `8.1%` at `1.0B`, cutting optimiser state from `4.53` to **`1.94 B/param`** and saving **`9.25 GiB`** of live B200 HBM3e at `1.0B`.
- **Single-`16 GiB` RTX 5070 Ti fit proof (`0 B` plan error):** `ZipSR-AdamW` trains `774M` (`65M` tokens, `12.49 GiB` driver peak) and `1.0B` (`50M` tokens, `15.09 GiB` driver peak) end-to-end on FineWeb-10B with `0-bit` `CUDAGraph` parity, whilst isolated FP32-master AdamW hits live CUDA OOM (`17.88` / `22.41 GiB`).
- **Unconfounded `355M` `100M`-token 4-arm ablation:** Pure 4-bit state quantisation (`use_cautious=False`) tracks FP32 AdamW within **`+0.0084` nats** whilst cutting live VRAM **`−4.04 GiB`** and running **`+1.1%` faster**; enabling **Cautious-2D** adds **`−0.0793` nats** (`−37.1` WikiText-103 PPL) at `0 B` VRAM, finishing **`−0.0710` nats** ahead of vanilla FP32 AdamW.
- **Live B200 (`sm_100a`) `v0.2.3` sweep (`28/28` `0-bit` exact, `12/12` hardware `cvt.rs.bf16x2.f32`):** `MXFP8-Hybrid` now beats `BF16` at **all four scales** (`1.035× → 1.075× → 1.107× → 1.125×`, `893k → 150k tok/s`), `NVFP4` crosses above `BF16` at `1.0B` (`1.020×`), and `bf16_zipsr_sr` runs faster than `bf16_fp32_adamw` (`61.25` vs. `61.83 ms`).

<div class="bench-panel bench-panel-wide" aria-label="ZipSR-AdamW Sleek v0.2.3 executive scorecard covering monotonic optimiser compression, 355M 100M-token convergence, single-16 GiB RTX 5070 Ti fit versus live FP32 OOM, and live NVIDIA B200 scaling">
  <div class="bench-legend" aria-label="Scorecard colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>ZipSR-AdamW 4-bit 2D state / live fit / B200 win</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master copy / live CUDA OOM</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>FP32 <code>Emb32/LN32</code> protected state (or FP32 <code>m + v</code>)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>FP32 AdamW baseline</span></span>
  </div>
  <div class="visual-block" style="margin-bottom: 1.15rem;">
    <div class="visual-block-head">
      <div class="bench-block-title">Full-Model Optimiser State Scaling: Fixed <code>Emb32/LN32</code> Dilutes from 31.8% to 8.1%</div>
      <span class="visual-scale-note">Linear scale &middot; max 12.0 B/stored param</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(all scales &middot; 4B FP32 master + 8B FP32 m,v)</span></span>
        <span class="bar-val">12.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 12.00 bytes per stored parameter across all scales">
        <span class="seg seg-waste" style="width: 33.33%;"><span>4.00B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 66.67%;"><span>8.00B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 124M</strong> <span class="bar-sub">(68.2% 4-bit 2D &middot; 0.526 GiB total)</span></span>
        <span class="bar-val">4.53 B/p <span class="bar-mult">2.65&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 124M uses 4.53 bytes per parameter, 2.65 times compression">
        <span class="seg seg-keep-slate" style="width: 31.73%;"><span>3.81B Emb32/LN32</span></span>
        <span class="seg bar-fill-ok" style="width: 6.04%; min-width: 44px;"><span>0.73B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 355M</strong> <span class="bar-sub">(85.1% 4-bit 2D &middot; 0.889 GiB total)</span></span>
        <span class="bar-val bar-val-ok">2.69 B/p <span class="bar-mult bar-mult-ok">4.46&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 355M uses 2.69 bytes per parameter, 4.46 times compression">
        <span class="seg seg-keep-slate" style="width: 14.88%;"><span>1.79B Emb32</span></span>
        <span class="seg bar-fill-ok" style="width: 7.53%; min-width: 48px;"><span>0.90B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 774M</strong> <span class="bar-sub">(91.4% 4-bit 2D &middot; 1.439 GiB total)</span></span>
        <span class="bar-val bar-val-ok">2.00 B/p <span class="bar-mult bar-mult-ok">6.01&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 774M uses 2.00 bytes per parameter, 6.01 times compression">
        <span class="seg seg-keep-slate" style="width: 8.54%; min-width: 48px;"><span>1.03B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.09%; min-width: 48px;"><span>0.97B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 1.0B</strong> <span class="bar-sub">(91.9% 4-bit 2D &middot; 1.782 GiB vs. 11.013 GiB FP32)</span></span>
        <span class="bar-val bar-val-ok">1.94 B/p <span class="bar-mult bar-mult-ok">6.18&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 1.0B uses 1.94 bytes per parameter, 6.18 times compression">
        <span class="seg seg-keep-slate" style="width: 8.04%; min-width: 46px;"><span>0.97B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.14%; min-width: 48px;"><span>0.98B</span></span>
      </div>
    </div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">1. 355M 100M-Tok H2H</div>
        <div class="gpu-card-meta">Sleek v0.2.3 &middot; 4 arms &middot; 5/80/15 WSD</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">FineWeb val raw (&darr;)</span><span class="mini-pair-gain">&minus;0.0710 vs FP32</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 99.8%;"></span></div><span class="mini-bar-tag">FP32 4.6498</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">noC 4.6582</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 98.3%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">C2D 4.5788</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">WikiText-103 PPL (&darr;)</span><span class="mini-pair-gain">&minus;30.1 vs FP32</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 97.3%;"></span></div><span class="mini-bar-tag">FP32 248.2</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 85.5%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">C2D 218.1</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M live driver peak</span><span class="mini-pair-gain">&minus;4.04 GiB</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 13.94G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 71.0%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 9.90G</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">2. Single-16 GiB Fit Proof</div>
        <div class="gpu-card-meta">RTX 5070 Ti (15.53 GiB) &middot; 0 B plan err</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M unckpt 4&times;16</span><span class="mini-pair-gain">44.6k tok/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 62.2%;"></span></div><span class="mini-bar-tag">FP32 13.94G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 45.1%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 10.11G</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">774M (65M tok run)</span><span class="mini-pair-gain">FITS 12.49G</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 79.8%;"></span></div><span class="mini-bar-tag bar-val-bad">17.88G OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 55.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">12.49G FIT</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B (50M tok run)</span><span class="mini-pair-gain">FITS 15.09G</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">22.41G OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 67.3%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">15.09G FIT</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">3. Live B200 (Sleek v0.2.3)</div>
        <div class="gpu-card-meta">sm_100a &middot; 28/28 0-bit &middot; HW cvt.rs</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">MXFP8 vs BF16 (all 4)</span><span class="mini-pair-gain">1.125&times; @ 1.0B</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 92.0%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">124M 1.035&times;</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1.0B 1.125&times;</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B live HBM3e peak</span><span class="mini-pair-gain">&minus;9.25 GiB</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 30.79G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 70.0%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">SR 21.54G</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B NVFP4 vs BF16</span><span class="mini-pair-gain">1.020&times; win</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 98.0%;"></span></div><span class="mini-bar-tag">BF16 61.25ms</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">NVFP4 60.05ms</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Why scaling amplifies 4-bit optimiser wins:</strong> With <code>emb_state_fp32=True</code> protecting a fixed <code>50,304</code>-vocabulary embedding table whilst 2D transformer weights grow quadratically as <code>12 &middot; L &middot; D&sup2;</code>, whole-model optimiser state drops from <code>4.53 B/p</code> (<code>124M</code>) to <code>1.94 B/p</code> (<code>1.0B</code>) — turning a live <code>22.41 GiB</code> CUDA OOM on a 16 GiB GPU into a verified <code>15.09 GiB</code> 50M-token training run.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">6.18&times;</div>
    <div class="metric-label">1.0B optimiser compression<br><code>1.94 B/p</code> vs. <code>12.00 B/p</code> &middot; <code>&minus;9.25 GiB</code> B200 HBM3e</div>
  </div>
  <div class="metric">
    <div class="metric-val">15.09 GiB</div>
    <div class="metric-label">Live 1.0B peak on 16 GiB GPU<br>50M-tok run &middot; FP32 hits <code>22.41 GiB</code> OOM</div>
  </div>
  <div class="metric">
    <div class="metric-val">&minus;0.0710 nat</div>
    <div class="metric-label">355M 100M-tok SR+C2D vs. FP32<br><code>+0.0084</code> pure 4-bit &middot; <code>&minus;30.1</code> WT-103 PPL</div>
  </div>
  <div class="metric">
    <div class="metric-val">+12.5%</div>
    <div class="metric-label">B200 v0.2.3 MXFP8 vs. BF16 (1.0B)<br>faster at all 4 scales &middot; <code>28/28</code> 0-bit parity</div>
  </div>
</div>

<nav class="trilogy-nav" aria-label="Blackwell Optimiser Compression Trilogy">
  <div class="trilogy-nav-head">
    <span class="trilogy-nav-label">Blackwell Optimiser Compression Trilogy</span>
    <span class="trilogy-nav-sub">Ologan (Sleek v0.2.3) &times; A2O Labs &middot; Zero PyTorch &middot; Unlisted Review Drafts</span>
  </div>
  <div class="trilogy-grid">
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 1 · AdamW</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-AdamW (124M → 1.0B)</div>
      <div class="trilogy-card-metric">6.18× less state · 1.94 B/p · 16 GiB fit</div>
      <p class="trilogy-card-takeaway">4-bit preconditioner-space states scale monotonically from 124M to 1.0B, unlock 1.0B on a single 16 GiB GPU, and accelerate B200 MXFP8.</p>
    </div>
    <a class="trilogy-card" href="/blog/zipsr-muon-blackwell/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2 · Muon</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon (INT8-RTN + UE8M0)</div>
      <div class="trilogy-card-metric">3.008 B/2D-p · +0.0023 nat · 5/5 SHA-256</div>
      <p class="trilogy-card-takeaway">Why 4-bit Muon hits an orthogonalisation wall, how shared INT8-RTN + UE8M0 + Polar Express shatters it, and live 1.0B 16 GiB fit.</p>
      <span class="trilogy-card-cta">Read draft &rarr;</span>
    </a>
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

This study builds independently on two foundational open research efforts — credited clearly and separately — and extends our earlier Blackwell work on [nine-cent three-GPU reproduction](/blog/zipsr-adamw-blackwell-reproduction/) and [2.10B-token GPT-2 124M B200 pretraining](/blog/zipsr-adamw-gpt2-124m-2b-b200/):

- **A2O Labs' `ZipSR-AdamW`** (**Lngel Kyo / A2O Labs**, [arXiv:2612.32866](https://arxiv.org/abs/2612.32866), [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)), which synthesises masterless BF16 stochastic rounding, `Emb32/LN32` FP32 protection, zero-division preconditioner-space rounding, and single-pass fused kernels into a practical `≈ 3 B/param` optimiser; and
- **ZIP-SR / ZE-EDEN** (**Hanyang Li et al. / Nubank**, *Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization*, [arXiv:2610.12444](https://arxiv.org/abs/2610.12444), [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)), which established the theoretical and algorithmic foundation for unbiased 4-bit second-moment quantisation in preconditioner space.

Every experiment below runs through [Sleek](https://github.com/ologan/sleek) (`ologan-sleek == 0.2.3`) with **zero PyTorch** (`SLEEK_DSL_BLOCK=torch`), **zero Triton**, single-`CUDAGraph` replay, and static-slab activation packing ([how Sleek eliminates caching allocators](/blog/memory-without-a-caching-allocator/)).

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; unified Sleek <code>v0.2.3</code> Blackwell scaling study from 124M through 1.0B across consumer <code>sm_120a</code> and datacentre <code>sm_100a</code>:</p>
  <ol>
    <li><a href="#compression-and-16gb-fit">Monotonic compression scaling (<code>124M &rarr; 1.0B</code>) &amp; single-16 GiB fit vs. live FP32 OOM proof</a></li>
    <li><a href="#gpt2-355m-head-to-head">Unconfounded <code>355M</code> <code>100M</code>-token 4-arm ablation: pure 4-bit vs. Cautious-2D vs. Kahan &amp; 85% Tail-Switch</a></li>
    <li><a href="#four-scale-curves">Four-scale quality curves (<code>124M &rarr; 1.0B</code>), real-data <code>BF16</code> vs. <code>MXFP8</code> parity &amp; seed variance</a></li>
    <li><a href="#b200-scaling">Live NVIDIA B200 (<code>sm_100a</code>) <code>v0.2.3</code> scaling: <code>28/28</code> 0-bit parity, <code>MXFP8</code> &amp; <code>NVFP4</code> wins</a></li>
    <li><a href="#reproducibility">Reproducibility, raw JSON receipts &amp; remaining datacentre horizon</a></li>
  </ol>
</nav>

---

## 1. Monotonic Compression Scaling (`124M → 1.0B`) & Single-16 GiB Fit Proof {#compression-and-16gb-fit}

Why does an `11.29×` dense 4-bit state reduction (`12.00 → 1.0625 B/param`) only translate into `2.65×` full-model optimiser compression at GPT-2 `124M`?

Pure geometry. Keeping `emb_state_fp32=True` (A2O Labs' `Emb32/LN32` protection rule) leaves the `50,304 × D` tied token-embedding table (`wte`) and positional embeddings (`wpe`) in full FP32 state (`12 B/param`), whilst every 2D transformer projection (`12 · L · D²` parameters) drops to `1.0625 B/param` (`zipsr_sr`) or `2.0625 B/param` (`zipsr_kahan`). At `124M`, embeddings account for **`31.8%`** of all stored parameters — so `3.81 B/p` out of `4.53 B/p` goes solely to `Emb32/LN32`. As models widen and deepen to `355M`, `774M`, and `1.0B`, the `12 · L · D²` 2D trunk grows quadratically whilst vocabulary size stays fixed, pushing the 4-bit 2D share from **`68.2%` → `85.1%` → `91.4%` → `91.9%`** and driving whole-model compression monotonically from **`2.65×` → `4.46×` → `6.01×` → `6.18×`** (`zipsr_sr`) and **`2.30×` → `3.39×` → `4.12×` → `4.19×`** (`zipsr_kahan`).

On a single consumer `16 GiB` GPU (**NVIDIA GeForce RTX 5070 Ti**, `15.526 GiB` driver-reported VRAM), that crossover pulls both **GPT-2 Large (`774M`)** and **GPT-2 `1.0B` (`985.4M`)** cleanly underneath the OOM cliff:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel Sleek v0.2.3 scaling chart: left panel shows monotonic optimiser compression from 2.65 times at 124M to 6.18 times at 1.0B for ZipSR-AdamW SR and 2.30 to 4.19 times for Kahan; right panel shows live RTX 5070 Ti 16 GiB memory where FP32 AdamW hits live CUDA OOM at 774M (17.88 GiB) and 1.0B (22.41 GiB) whilst ZipSR-AdamW SR trains 65M and 50M tokens cleanly at 12.49 GiB and 15.09 GiB live driver peak">
<svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.2" font-weight="600">Monotonic <tspan fill="var(--color-ok)" text-decoration="underline">Optimiser Compression</tspan> (124M → 1.0B)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">FIXED EMB32 DILUTES 31.8% → 8.1% · PURE-2D ASYMPTOTE 11.29×</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.2" font-weight="600">16 GiB RTX 5070 Ti: <tspan fill="var(--color-ok)" text-decoration="underline">Live Fit</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">FP32 OOM</tspan></text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">SLEEK v0.2.3 · 0 B PLAN ERROR + LIVE DRIVER PEAK · CEILING 15.53 GiB</text>
  <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="50.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0×</text>
  <line x1="58.0" y1="196.7" x2="434.0" y2="196.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="199.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">2×</text>
  <line x1="58.0" y1="143.3" x2="434.0" y2="143.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="146.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">4×</text>
  <line x1="58.0" y1="90.0" x2="434.0" y2="90.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="93.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">6×</text>
  <line x1="58.0" y1="223.3" x2="434.0" y2="223.3" stroke="var(--color-bar-3)" stroke-width="1.1" stroke-dasharray="4 3"/>
  <text x="50.0" y="226.3" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">1×</text>
  <rect x="66" y="65" width="160" height="30" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.85"/>
  <text x="146" y="77" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">68.2% → 91.9% 4-BIT 2D TRUNK</text>
  <text x="146" y="89" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">Dashed 1× = FP32 AdamW (12 B/p)</text>
  <rect x="76.0" y="179.3" width="26.0" height="70.7" fill="var(--color-ok)"/>
  <text x="89.0" y="174.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">2.65×</text>
  <rect x="108.0" y="188.7" width="26.0" height="61.3" fill="var(--color-ink-slate)"/>
  <text x="121.0" y="184.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">2.30×</text>
  <text x="105.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">124M</text>
  <text x="105.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">68.2% 2D</text>
  <text x="105.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">4.53 B/p</text>
  <rect x="170.0" y="131.1" width="26.0" height="118.9" fill="var(--color-ok)"/>
  <text x="183.0" y="126.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">4.46×</text>
  <rect x="202.0" y="159.6" width="26.0" height="90.4" fill="var(--color-ink-slate)"/>
  <text x="215.0" y="155.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">3.39×</text>
  <text x="199.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">355M</text>
  <text x="199.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">85.1% 2D</text>
  <text x="199.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">2.69 B/p</text>
  <rect x="264.0" y="89.7" width="26.0" height="160.3" fill="var(--color-ok)"/>
  <text x="277.0" y="85.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">6.01×</text>
  <rect x="296.0" y="140.1" width="26.0" height="109.9" fill="var(--color-ink-slate)"/>
  <text x="309.0" y="135.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">4.12×</text>
  <text x="293.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">774M</text>
  <text x="293.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">91.4% 2D</text>
  <text x="293.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">2.00 B/p</text>
  <rect x="358.0" y="85.2" width="26.0" height="164.8" fill="var(--color-ok)"/>
  <text x="371.0" y="80.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">6.18×</text>
  <rect x="390.0" y="138.3" width="26.0" height="111.7" fill="var(--color-ink-slate)"/>
  <text x="403.0" y="133.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">4.19×</text>
  <text x="387.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="387.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">91.9% 2D</text>
  <text x="387.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">1.94 B/p</text>
  <text x="246" y="302" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Model scale · 4-bit 2D trunk share · ZipSR-AdamW (SR) state</text>
  <rect x="506.0" y="58.0" width="386.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="506.5" y="58.5" width="385.0" height="74.6" fill="var(--color-fail-tint)"/>
  <text x="498.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0</text>
  <line x1="506.0" y1="204.8" x2="892.0" y2="204.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="208.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">6</text>
  <line x1="506.0" y1="159.6" x2="892.0" y2="159.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="162.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">12</text>
  <line x1="506.0" y1="114.5" x2="892.0" y2="114.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="117.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">18</text>
  <line x1="506.0" y1="69.3" x2="892.0" y2="69.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="72.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">24</text>
  <line x1="506.0" y1="133.1" x2="892.0" y2="133.1" stroke="var(--color-fail)" stroke-width="1.4" stroke-dasharray="5 3"/>
  <text x="514.0" y="72.5" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.9" font-weight="600">OOM zone (&gt;15.53 GiB VRAM)</text>
  <text x="514.0" y="128.6" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">15.53 GiB RTX 5070 Ti limit</text>
  <rect x="529.0" y="164.2" width="36.0" height="85.8" fill="var(--color-bar-3)"/>
  <rect x="529.0" y="145.0" width="36.0" height="19.2" fill="var(--color-surface-strong)" stroke="var(--color-bar-2)" stroke-width="1"/>
  <text x="547.0" y="140.5" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">13.94</text>
  <rect x="575.0" y="187.4" width="36.0" height="62.6" fill="var(--color-ok)"/>
  <rect x="575.0" y="173.9" width="36.0" height="13.5" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="593.0" y="169.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">10.11</text>
  <text x="593.0" y="200.9" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">−3.8G</text>
  <text x="570.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">355M</text>
  <text x="570.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">unckpt 4×16</text>
  <text x="570.0" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">acct 8.32 GiB</text>
  <rect x="658.0" y="115.4" width="36.0" height="134.6" fill="var(--color-fail)"/>
  <text x="676.0" y="110.9" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">17.88</text>
  <text x="676.0" y="128.9" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">OOM</text>
  <rect x="704.0" y="169.7" width="36.0" height="80.3" fill="var(--color-ok)"/>
  <rect x="704.0" y="156.0" width="36.0" height="13.7" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="722.0" y="151.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">12.49</text>
  <text x="722.0" y="183.2" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">FIT</text>
  <text x="699.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">774M</text>
  <text x="699.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">ckpt 4×8</text>
  <text x="699.0" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">acct 10.67 GiB</text>
  <rect x="787.0" y="81.3" width="36.0" height="168.7" fill="var(--color-fail)"/>
  <text x="805.0" y="76.8" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">22.41</text>
  <text x="805.0" y="94.8" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">OOM</text>
  <rect x="833.0" y="150.8" width="36.0" height="99.2" fill="var(--color-ok)"/>
  <rect x="833.0" y="136.4" width="36.0" height="14.4" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="851.0" y="130.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">15.09</text>
  <text x="851.0" y="164.3" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">FIT</text>
  <text x="828.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="828.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">ckpt 4×4</text>
  <text x="828.0" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">acct 13.18 GiB</text>
  <text x="699" y="302" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Scale (mxfp8_hybrid · GiB · hatched top = CUDA driver overhead)</text>
  <line x1="58" y1="314" x2="892" y2="314" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="58" y="324" width="11" height="8" fill="var(--color-ok)"/>
  <text x="74" y="331" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">ZipSR-AdamW (SR · fits 16 GiB)</text>
  <rect x="258" y="324" width="11" height="8" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1"/>
  <text x="274" y="331" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">Driver peak cap</text>
  <rect x="380" y="324" width="11" height="8" fill="var(--color-ink-slate)"/>
  <text x="396" y="331" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1">ZipSR-AdamW (Kahan)</text>
  <rect x="530" y="324" width="11" height="8" fill="var(--color-bar-3)"/>
  <text x="546" y="331" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1">FP32 AdamW (fits)</text>
  <rect x="666" y="324" width="11" height="8" fill="var(--color-fail)"/>
  <text x="682" y="331" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.1">Live v0.2.3 FP32 CUDA OOM</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Left: monotonic whole-model optimiser compression as fixed <code>Emb32/LN32</code> protection dilutes from <code>31.8%</code> (<code>124M</code>) to <code>8.1%</code> (<code>1.0B</code>). Right: pure-CPU <code>ag.Trainer.plan_memory()</code> (matching live GPU accounted memory to <code>0 B</code> error across all four scales) plus live CUDA driver peaks on an RTX 5070 Ti (<code>15.526 GiB</code>) from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json"><code>results_r121_scaling_deep.json</code></a>: isolated FP32 AdamW bursts into live CUDA OOM at both <code>774M</code> and <code>1.0B</code>, whilst <code>ZipSR-AdamW</code> trains full 5/80/15 WSD horizons underneath the ceiling.</figcaption>
</figure>

Two independent Sleek `v0.2.3` checks prove this live on silicon (`mxfp8_hybrid`, `seq_len=1024`, `enable_pdl=True`, `SLEEK_DSL_BLOCK=torch`):

1. **Byte-exact offline planning (`0 B` error):** Pure-CPU `ag.Trainer.plan_memory(..., device="rtx5070ti")` matched live GPU `trainer.summary()["total_accounted_bytes"]` to **`0 B` error** at all four scales (`5.049`, `8.320`, `10.668`, and `13.176 GiB`). Even `zipsr_kahan` fits inside `16 GiB` at both larger scales (`11.327 GiB` accounted at `774M`; `14.020 GiB` accounted at `1.0B`).
2. **Isolated live FP32 OOM probes + full FineWeb-10B runs:** In clean subprocesses at identical batch geometry, FP32-master AdamW threw live `OutOfMemoryError: ('cuMemAllocAsync: CUDA_ERROR_OUT_OF_MEMORY (2)', 'CUDA_ERROR_OUT_OF_MEMORY', 2)` at both `774M` (`17.880 GiB` required) and `1.0B` (`22.407 GiB` required). By contrast, `ZipSR-AdamW` (`zipsr_sr_cautious2d`) completed full `65.0M`-token (`774M`) and `50.0M`-token (`1.0B`) WSD runs with **`0-bit` `CUDAGraph` parity** (`max_abs_diff = 0.0`), `0` non-finite steps, and `wte_pad_max_abs = 0.0`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model Scale<br><span class="th-unit">Arch &middot; active params</span></th>
      <th>Batch &amp; Mode<br><span class="th-unit">tok/step &middot; ckpt</span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">plan GiB / probe</span></th>
      <th class="num">ZipSR-AdamW (SR)<br><span class="th-unit">plan GiB (opt comp)</span></th>
      <th class="num">Live ZipSR Peak<br><span class="th-unit">drv GiB (/ 15.53)</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">final (horizon)</span></th>
      <th class="num">Speed<br><span class="th-unit">tok/s (ms/st)</span></th>
      <th>0-Bit Parity<br><span class="th-unit">nodes / PDL</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong><br><span class="cmp-note">12L/12H/768D &middot; 124.4M</span></td>
      <td class="nowrap"><code>8 &times; 4</code> unckpt<br><span class="cmp-note">32,768 tok/st</span></td>
      <td class="num">5.914<span class="cmp-note">FIT</span></td>
      <td class="num cell-good-1">5.049<span class="cmp-note">2.65&times; opt (0.53G)</span></td>
      <td class="num cell-good-2"><strong>6.726</strong><span class="cmp-note">0 B plan err</span></td>
      <td class="num cell-good-3">4.3646<span class="cmp-note">100.0M tok</span></td>
      <td class="num">94,843<span class="cmp-note">345.5 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">2,224 / 2,020</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong><br><span class="cmp-note">24L/16H/1024D &middot; 354.8M</span></td>
      <td class="nowrap"><code>4 &times; 16</code> unckpt<br><span class="cmp-note">65,536 tok/st</span></td>
      <td class="num">11.397<span class="cmp-note">FIT &middot; 13.94G drv</span></td>
      <td class="num cell-good-2">8.320<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:73.0%;"></span></div><span class="cmp-note">4.46&times; opt (0.89G)</span></td>
      <td class="num cell-good-2"><strong>10.113</strong><span class="cmp-note">&minus;3.83 GiB vs FP32</span></td>
      <td class="num cell-good-3">4.5788<span class="cmp-note">100.0M tok</span></td>
      <td class="num">44,575<span class="cmp-note">1,470.2 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">17,848 / 16,276</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong><br><span class="cmp-note">36L/20H/1280D &middot; 774.0M</span></td>
      <td class="nowrap"><code>4 &times; 8</code> ckpt<br><span class="cmp-note">32,768 tok/st</span></td>
      <td class="num cell-bad-2"><strong>17.880</strong><span class="cmp-note">Live CUDA OOM</span></td>
      <td class="num cell-good-3">10.668<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:59.7%;"></span></div><span class="cmp-note">6.01&times; opt (1.44G)</span></td>
      <td class="num cell-good-3"><strong>12.490</strong><span class="cmp-note">0 B plan err</span></td>
      <td class="num cell-good-2">4.6903<span class="cmp-note">65.0M tok</span></td>
      <td class="num">19,264<span class="cmp-note">1,701.0 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">2,314 / 2,125</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong><br><span class="cmp-note">32L/24H/1536D &middot; 985.4M</span></td>
      <td class="nowrap"><code>4 &times; 4</code> ckpt<br><span class="cmp-note">16,384 tok/st</span></td>
      <td class="num cell-bad-2"><strong>22.407</strong><span class="cmp-note">Live CUDA OOM</span></td>
      <td class="num cell-good-3">13.176<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:58.8%;"></span></div><span class="cmp-note">6.18&times; opt (1.78G)</span></td>
      <td class="num cell-good-3"><strong>15.086</strong><span class="cmp-note">0 B plan err</span></td>
      <td class="num cell-good-2">4.8153<span class="cmp-note">50.0M tok</span></td>
      <td class="num">14,756<span class="cmp-note">1,110.4 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">2,061 / 1,892</span></td>
    </tr>
  </tbody>
</table>
</div>

---

## 2. Unconfounded `355M` `100M`-Token Ablation: Pure 4-Bit vs. Cautious-2D vs. Kahan {#gpt2-355m-head-to-head}

Earlier `ZipSR-AdamW` benchmarks compared ZipSR with **Cautious-2D masking enabled** directly against vanilla FP32 AdamW — conflating two independent effects: **4-bit optimiser state quantisation** and **Cautious-2D update masking**. At `355M` (`24L/16H/1024D`, `354.8M` active params), FP32-master AdamW still fits inside `16 GiB`, letting us run a strictly **unconfounded four-arm head-to-head** on identical silicon, data stream, and `seed = 42` (`Sleek v0.2.3`, uncheckpointed `BS = 4 × 16 = 65,536 tok/step`, `single_graph_micro_steps=True`, `mxfp8_hybrid`, **`1,526` steps = `100.01M` tokens/arm**, **5/80/15 WSD `1-sqrt → 0.0`**, `lr = 3.0e-4`, `wd = 0.1` 2D-only, `grad_clip = 1.0`).

In addition, we branched both SR arms at **85% cooldown start (`step 1,297`)** to test **85% Tail-Switch** (hot-swapping `SR → INT8 Kahan` strictly for the final 229 decay steps, zeroing `c_q` while keeping `m_q`, `v_q`, `s_m`, `s_v` intact) alongside a full-run `INT8 Kahan` arm:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel GPT-2 355M 100M-token controlled ablation: left panel plots FineWeb validation loss across all four arms with shaded 15 percent WSD decay showing FP32 AdamW and ZipSR SR without Cautious overlapping tightly while ZipSR SR plus Cautious-2D and Kahan plus Cautious-2D pull decisively below both; right panel decomposes the exact milli-nat deltas isolating +8.4 mnat pure 4-bit quantisation, -79.3 mnat pure Cautious-2D gain, -71.0 mnat net win vs FP32, and neutral -0.2 / +0.3 mnat Tail-Switch">
<svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">GPT-2 355M <tspan fill="var(--color-ok)" text-decoration="underline">4-Arm FineWeb Val</tspan> (100M Tokens)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">SLEEK v0.2.3 · UNCKPT 4×16 · 5/80/15 WSD · SEED 42 · 0-BIT PARITY</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600"><tspan fill="var(--color-ok)" text-decoration="underline">Clean Attribution</tspan>: Quantisation vs. Cautious-2D</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">FINAL FINEWEB VAL DELTA (MILLI-NATS · NEGATIVE = BETTER)</text>
  <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="371.3" y="58.5" width="55.3" height="191.0" fill="var(--color-warn-tint)"/>
  <line x1="371.3" y1="58.0" x2="371.3" y2="250.0" stroke="var(--color-warn)" stroke-width="1" stroke-dasharray="3 3"/>
  <text x="399.0" y="71.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">15% WSD</text>
  <line x1="58.0" y1="246.0" x2="434.0" y2="246.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="249.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">4.5</text>
  <line x1="58.0" y1="206.0" x2="434.0" y2="206.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="209.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">5.0</text>
  <line x1="58.0" y1="166.0" x2="434.0" y2="166.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="169.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">5.5</text>
  <line x1="58.0" y1="126.0" x2="434.0" y2="126.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="129.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">6.0</text>
  <line x1="58.0" y1="86.0" x2="434.0" y2="86.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="89.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">6.5</text>
  <text x="58.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0M</text>
  <line x1="150.2" y1="58.0" x2="150.2" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="150.2" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">25M</text>
  <line x1="242.3" y1="58.0" x2="242.3" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="242.3" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">50M</text>
  <line x1="334.5" y1="58.0" x2="334.5" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="334.5" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">75M</text>
  <line x1="426.6" y1="58.0" x2="426.6" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="426.6" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">100M</text>
  <polyline points="94.2,73.2 130.5,101.8 166.7,128.2 203.0,150.4 239.2,167.1 275.4,182.5 311.7,194.0 347.9,208.0 384.1,223.8 420.4,233.5 426.7,234.0" stroke="var(--color-bar-2)" stroke-width="2.0" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="426.7" cy="234.0" r="3.0" fill="var(--color-bar-2)"/>
  <polyline points="94.2,73.2 130.5,102.6 166.7,130.2 203.0,151.4 239.2,167.8 275.4,182.9 311.7,193.6 347.9,207.3 384.1,223.0 420.4,232.8 426.7,233.3" stroke="var(--color-warn)" stroke-width="1.9" stroke-dasharray="2 2" stroke-linejoin="round"/>
  <circle cx="426.7" cy="233.3" r="3.0" fill="var(--color-warn)"/>
  <polyline points="94.2,76.6 130.5,108.0 166.7,136.7 203.0,158.9 239.2,175.1 275.4,189.5 311.7,201.0 347.9,215.5 384.1,229.8 420.4,238.9 426.7,239.4" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <circle cx="426.7" cy="239.4" r="3.0" fill="var(--color-ink-slate)"/>
  <polyline points="94.2,78.2 130.5,108.6 166.7,135.9 203.0,158.7 239.2,175.4 275.4,189.3 311.7,201.1 347.9,215.7 384.1,230.4 420.4,239.2 426.7,239.7" stroke="var(--color-ok)" stroke-width="2.5" stroke-linejoin="round"/>
  <circle cx="426.7" cy="239.7" r="3.0" fill="var(--color-ok)"/>
  <rect x="182" y="64" width="186" height="68" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="275" y="77" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">FINAL 100M-TOK FINEWEB VAL (PPL)</text>
  <text x="275" y="90" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">FP32 AdamW: 4.6498 (104.6)</text>
  <text x="275" y="101" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">ZipSR SR (noC): 4.6582 (+8.4 mnat)</text>
  <text x="275" y="112" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">ZipSR Kahan+C2D: 4.5831 (−66.7 mnat)</text>
  <text x="275" y="123" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" font-weight="600" text-anchor="middle">ZipSR SR+C2D: 4.5788 (−71.0 mnat)</text>
  <text x="246" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Tokens seen (1,526 steps · 65,536 tok/step · step 0 = 11.0894)</text>
  <rect x="646.0" y="58.0" width="246.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="670.0" y1="58.0" x2="670.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="670.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">-80</text>
  <line x1="710.0" y1="58.0" x2="710.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="710.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">-60</text>
  <line x1="750.0" y1="58.0" x2="750.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="750.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">-40</text>
  <line x1="790.0" y1="58.0" x2="790.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="790.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">-20</text>
  <line x1="830.0" y1="58.0" x2="830.0" y2="250.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.2" stroke-dasharray="3 2"/>
  <text x="830.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0</text>
  <line x1="870.0" y1="58.0" x2="870.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="870.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">+20</text>
  <text x="640.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">Pure 4-bit (noC − FP32)</text>
  <rect x="830.0" y="68.0" width="16.7" height="16.0" fill="var(--color-warn)"/>
  <text x="850.7" y="79.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="start">+8.4 mnat</text>
  <text x="640.0" y="110.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">Pure Cautious-2D (C2D − noC)</text>
  <rect x="671.4" y="99.0" width="158.6" height="16.0" fill="var(--color-ok)"/>
  <text x="677.4" y="110.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="start">−79.3 mnat</text>
  <text x="640.0" y="141.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">Net SR+C2D vs. FP32</text>
  <rect x="688.1" y="130.0" width="141.9" height="16.0" fill="var(--color-ok)"/>
  <text x="694.1" y="141.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="start">−71.0 mnat</text>
  <text x="640.0" y="172.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">Full Kahan vs. SR (C2D)</text>
  <rect x="830.0" y="161.0" width="8.5" height="16.0" fill="var(--color-ink-slate)"/>
  <text x="842.5" y="172.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="start">+4.3 mnat</text>
  <text x="640.0" y="203.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">85% Tail-Switch (noC)</text>
  <rect x="829.7" y="192.0" width="2.2" height="16.0" fill="var(--color-bar-2)"/>
  <text x="825.7" y="203.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">−0.2 mnat</text>
  <text x="640.0" y="234.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">85% Tail-Switch (C2D)</text>
  <rect x="830.0" y="223.0" width="2.2" height="16.0" fill="var(--color-bar-2)"/>
  <text x="836.2" y="234.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="start">+0.3 mnat</text>
  <text x="769" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">FineWeb val Δ (milli-nats · ← better · worse →)</text>
  <line x1="58" y1="296" x2="892" y2="296" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="58" y1="312" x2="78" y2="312" stroke="var(--color-bar-2)" stroke-width="2.0" stroke-dasharray="4 3"/>
  <text x="84" y="315" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1">FP32 AdamW (vanilla)</text>
  <line x1="216" y1="312" x2="236" y2="312" stroke="var(--color-warn)" stroke-width="2.0" stroke-dasharray="2 2"/>
  <text x="242" y="315" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.1">ZipSR SR (no Cautious)</text>
  <line x1="384" y1="312" x2="404" y2="312" stroke="var(--color-ok)" stroke-width="2.5"/>
  <text x="410" y="315" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">ZipSR SR + Cautious-2D (winner)</text>
  <line x1="600" y1="312" x2="620" y2="312" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="5 2"/>
  <text x="626" y="315" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1">ZipSR Kahan + Cautious-2D</text>
  <text x="58" y="334" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.9">Seed-to-seed noise floor at 124M is ±2.1 mnat — Cautious-2D (−79.3 mnat) is 38× above noise, whilst 85% Tail-Switch (−0.2 / +0.3 mnat) is neutral.</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Strictly unconfounded <code>355M</code> <code>100M</code>-token FineWeb-10B ablation on Sleek <code>v0.2.3</code> (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json"><code>results_r121_scaling_deep.json</code></a>). Left: all four arms start bit-identically (<code>step 0 = 11.0894</code>, <code>step 1 = 11.0952</code>) before separating cleanly along Cautious-2D vs. non-Cautious tracks. Right: clean effect attribution in milli-nats — isolating pure 4-bit state compression (<code>+8.4 mnat</code>) from Cautious-2D (<code>&minus;79.3 mnat</code>) and testing 85% Tail-Switch and full-run Kahan.</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th><code>355M</code> Arm (<code>1,526</code> st &middot; <code>100.0M</code> tok)<br><span class="th-unit">Sleek <code>v0.2.3</code> &middot; unckpt <code>4&times;16</code> &middot; 5/80/15 WSD</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (drv peak)</span></th>
      <th class="num">Throughput<br><span class="th-unit">tok/s (ms/st)</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">raw (&Delta; vs. FP32)</span></th>
      <th class="num">Tail-50% SWA<br><span class="th-unit">fw (&Delta; vs. raw)</span></th>
      <th class="num">WikiText-103<br><span class="th-unit">raw / SWA PPL</span></th>
      <th>0-Bit Parity<br><span class="th-unit">NaN / pad</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>FP32-Master AdamW</strong><br><span class="cmp-note"><code>fp32_adamw</code> &middot; vanilla baseline</span></td>
      <td class="num">3.966<span class="cmp-note">13.942 GiB drv</span></td>
      <td class="num">44,026<span class="cmp-note">1,488.6 ms</span></td>
      <td class="num">4.64980<span class="cmp-note">ppl 104.56 (ref)</span></td>
      <td class="num">&mdash;<span class="cmp-note">see note*</span></td>
      <td class="num">248.21 / &mdash;<span class="cmp-note">5.5143 raw</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>ZipSR-AdamW (SR, No Cautious)</strong><br><span class="cmp-note"><code>zipsr_sr_nocautious</code> &middot; pure 4-bit</span></td>
      <td class="num cell-good-3"><strong>0.889</strong><span class="cmp-note">9.901 GiB drv (<strong>&minus;4.04G</strong>)</span></td>
      <td class="num cell-good-1">44,493<span class="cmp-note">1,472.9 ms (+1.1%)</span></td>
      <td class="num">4.65816<span class="cmp-note">+0.00836 vs FP32</span></td>
      <td class="num">4.66237<span class="cmp-note">+0.00422</span></td>
      <td class="num">255.22 / 258.93<span class="cmp-note">+7.01 PPL raw</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>&nbsp;&nbsp;&rdsh;</code> 85% Tail-Switch (Kahan)<br><span class="cmp-note">s1,297 &rarr; 1,526 (noC branch)</span></td>
      <td class="num">1.170<span class="cmp-note">10.576 GiB drv</span></td>
      <td class="num">43,977<span class="cmp-note">1,490.2 ms</span></td>
      <td class="num">4.65800<span class="cmp-note">&minus;0.00016 vs SR</span></td>
      <td class="num">4.66222<span class="cmp-note">&minus;0.00015 vs SR</span></td>
      <td class="num">255.73 / 259.42<span class="cmp-note">neutral</span></td>
      <td class="cell-yes">PASS<span class="cmp-note">wte_pad 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>ZipSR-AdamW (SR + Cautious-2D)</strong><br><span class="cmp-note"><code>zipsr_sr_cautious2d</code> &middot; recommended</span></td>
      <td class="num cell-good-3"><strong>0.889</strong><span class="cmp-note">10.113 GiB drv (<strong>&minus;3.83G</strong>)</span></td>
      <td class="num cell-good-2"><strong>44,575</strong><span class="cmp-note">1,470.2 ms (<strong>+1.2%</strong>)</span></td>
      <td class="num cell-good-3"><strong>4.57885</strong><span class="cmp-note"><strong>&minus;0.07095</strong> vs FP32</span></td>
      <td class="num cell-good-3"><strong>4.58270</strong><span class="cmp-note">+0.00385</span></td>
      <td class="num cell-good-3"><strong>218.09</strong> / 221.12<span class="cmp-note"><strong>&minus;30.12 PPL</strong> vs FP32</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>&nbsp;&nbsp;&rdsh;</code> 85% Tail-Switch (Kahan)<br><span class="cmp-note">s1,297 &rarr; 1,526 (C2D branch)</span></td>
      <td class="num">1.170<span class="cmp-note">11.051 GiB drv</span></td>
      <td class="num">43,991<span class="cmp-note">1,489.8 ms</span></td>
      <td class="num">4.57919<span class="cmp-note">+0.00034 vs SR</span></td>
      <td class="num">4.58294<span class="cmp-note">+0.00024 vs SR</span></td>
      <td class="num">218.69 / 221.71<span class="cmp-note">neutral</span></td>
      <td class="cell-yes">PASS<span class="cmp-note">wte_pad 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>ZipSR-AdamW (INT8 Kahan + C2D)</strong><br><span class="cmp-note"><code>zipsr_kahan_cautious2d</code> &middot; full run</span></td>
      <td class="num cell-good-2">1.170<span class="cmp-note">10.702 GiB drv (&minus;3.24G)</span></td>
      <td class="num cell-good-1">44,496<span class="cmp-note">1,472.9 ms (+1.1%)</span></td>
      <td class="num cell-good-2">4.58312<span class="cmp-note">&minus;0.06668 vs FP32</span></td>
      <td class="num cell-good-2">4.58689<span class="cmp-note">+0.00377</span></td>
      <td class="num cell-good-2">224.53 / 227.57<span class="cmp-note">&minus;23.68 PPL vs FP32</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
  </tbody>
</table>
</div>

*Key takeaways from the four-arm isolation:*

1. **Pure 4-bit compression costs only `+0.00836` nats while saving `4.04 GiB` and running faster:** Comparing `zipsr_sr_nocautious` directly against vanilla `fp32_adamw` isolates masterless BF16-SR + 4-bit preconditioner-space states with zero confounds — `4.46×` smaller optimiser state (`3.966 → 0.889 GiB`), **`−4.04 GiB`** live driver VRAM peak, **`+1.1%`** faster steps (`44,493` vs. `44,026 tok/s`), for a modest `+0.00836` nat FineWeb delta.
2. **Cautious-2D delivers a huge free gain (`−0.07931` nats / `−37.13` WT-103 PPL):** Enabling 2D Cautious masking costs `0 B` VRAM and `0 ms` latency whilst pulling `ZipSR-AdamW` **`−0.07095` nats** (`−30.12` WikiText-103 PPL) ahead of vanilla FP32 AdamW.
3. **Pure 4-bit SR holds its own without Kahan at `100M` tokens:** Neither 85% Tail-Switch (`−0.00016` noC / `+0.00034` C2D) nor full-run `INT8 Kahan` (`+0.00427` nats vs. SR) beat pure 4-bit SR under the `15%` WSD cooldown at `100M` tokens — making `bf16_sr_noeco` + Cautious-2D the cleanest default (`0.889 GiB`, `4.46×` compression). Meanwhile, `O(1)`-RAM Tail-50% linear SWA (`HostPolyakEMA`, `restore_row_rms=True`, `0 B` GPU VRAM) stays tightly bounded at `+0.00377` to `+0.00422` nats across all three ZipSR arms. *(\*Note: `fp32_adamw`'s raw evaluation and full 12-point curve are completely valid; its post-run SWA pass is omitted because our pre-fix `_make_eval_params_view` read `AdamW`'s arena `"master"` slot on `float32` LayerNorm/bias tensors, which remain at step-0 init — fixed in `run_r121_scaling_deep.py` with a `dt_p != "float32"` guard and regression test.)*

<details class="receipt-details">
  <summary>Full 355M step-by-step FineWeb-10B validation trajectory (steps 150 &rarr; 1,526 across all 4 arms)</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th class="num">Step<br><span class="th-unit">M tok</span></th>
            <th class="num">FP32 AdamW<br><span class="th-unit"><code>fp32_adamw</code></span></th>
            <th class="num">ZipSR SR (noC)<br><span class="th-unit"><code>nocautious</code></span></th>
            <th class="num">ZipSR SR+C2D<br><span class="th-unit"><code>cautious2d</code></span></th>
            <th class="num">ZipSR Kahan+C2D<br><span class="th-unit"><code>kahan_c2d</code></span></th>
            <th class="num">C2D &minus; FP32<br><span class="th-unit">nat</span></th>
            <th class="num">C2D &minus; noC<br><span class="th-unit">pure C2D</span></th>
          </tr>
        </thead>
        <tbody>
    <tr><td class="num">150<span class="cmp-note">9.8M</span></td><td class="num">6.6603</td><td class="num">6.6595</td><td class="num cell-good-2"><strong>6.5974</strong></td><td class="num">6.6173</td><td class="num cell-good-2">-0.0628</td><td class="num cell-good-2">-0.0620</td></tr>
    <tr><td class="num">300<span class="cmp-note">19.7M</span></td><td class="num">6.3023</td><td class="num">6.2930</td><td class="num cell-good-2"><strong>6.2180</strong></td><td class="num">6.2244</td><td class="num cell-good-2">-0.0843</td><td class="num cell-good-2">-0.0750</td></tr>
    <tr><td class="num">450<span class="cmp-note">29.5M</span></td><td class="num">5.9720</td><td class="num">5.9472</td><td class="num cell-good-2"><strong>5.8765</strong></td><td class="num">5.8667</td><td class="num cell-good-2">-0.0954</td><td class="num cell-good-2">-0.0707</td></tr>
    <tr><td class="num">600<span class="cmp-note">39.3M</span></td><td class="num">5.6953</td><td class="num">5.6830</td><td class="num cell-good-2"><strong>5.5910</strong></td><td class="num">5.5891</td><td class="num cell-good-2">-0.1044</td><td class="num cell-good-2">-0.0920</td></tr>
    <tr><td class="num">750<span class="cmp-note">49.2M</span></td><td class="num">5.4861</td><td class="num">5.4777</td><td class="num cell-good-2"><strong>5.3828</strong></td><td class="num">5.3864</td><td class="num cell-good-2">-0.1033</td><td class="num cell-good-2">-0.0949</td></tr>
    <tr><td class="num">900<span class="cmp-note">59.0M</span></td><td class="num">5.2937</td><td class="num">5.2887</td><td class="num cell-good-2"><strong>5.2083</strong></td><td class="num">5.2063</td><td class="num cell-good-2">-0.0854</td><td class="num cell-good-2">-0.0804</td></tr>
    <tr><td class="num">1,050<span class="cmp-note">68.8M</span></td><td class="num">5.1497</td><td class="num">5.1550</td><td class="num cell-good-2"><strong>5.0608</strong></td><td class="num">5.0629</td><td class="num cell-good-2">-0.0888</td><td class="num cell-good-2">-0.0942</td></tr>
    <tr><td class="num">1,200<span class="cmp-note">78.6M</span></td><td class="num">4.9750</td><td class="num">4.9839</td><td class="num cell-good-2"><strong>4.8790</strong></td><td class="num">4.8807</td><td class="num cell-good-2">-0.0960</td><td class="num cell-good-2">-0.1049</td></tr>
    <tr><td class="num"><strong>1,350</strong><span class="cmp-note">88.5M</span></td><td class="num">4.7772</td><td class="num">4.7874</td><td class="num cell-good-2"><strong>4.6945</strong></td><td class="num">4.7026</td><td class="num cell-good-2">-0.0827</td><td class="num cell-good-2">-0.0929</td></tr>
    <tr><td class="num"><strong>1,500</strong><span class="cmp-note">98.3M</span></td><td class="num">4.6562</td><td class="num">4.6654</td><td class="num cell-good-2"><strong>4.5852</strong></td><td class="num">4.5888</td><td class="num cell-good-2">-0.0710</td><td class="num cell-good-2">-0.0802</td></tr>
    <tr><td class="num"><strong>1,526</strong><span class="cmp-note">100.0M</span></td><td class="num">4.6498</td><td class="num">4.6582</td><td class="num cell-good-2"><strong>4.5788</strong></td><td class="num">4.5831</td><td class="num cell-good-2">-0.0710</td><td class="num cell-good-2">-0.0793</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 3. Four-Scale Quality Curves (`124M → 1.0B`), `BF16` vs. `MXFP8` Parity & Seed Variance {#four-scale-curves}

Beyond fit proofs, we ran full **5/80/15 WSD `1-sqrt → 0.0`** pretraining curves across all four scales (`zipsr_sr_cautious2d`, `mxfp8_hybrid`, `seed = 42`, `$0.00` cloud spend) on a single **16 GiB RTX 5070 Ti** — logging periodic **FineWeb-10B val loss** and held-out **WikiText-103 PPL** (`247K` tokens, zero PyTorch):

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel four-scale training curve chart on a single 16 GiB RTX 5070 Ti: left panel plots FineWeb-10B validation loss against tokens seen across 124M, 355M ZipSR Cautious-2D, 355M FP32 AdamW, 774M (65M tokens), and 1.0B (50M tokens); right panel plots held-out WikiText-103 perplexity on a log scale across the same five runs">
<svg viewBox="0 0 920 342" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600"><tspan fill="var(--color-ok)" text-decoration="underline">Four-Scale FineWeb Val</tspan> (Single 16 GiB GPU)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">SLEEK v0.2.3 · 5/80/15 WSD · 124M → 1.0B · 0-BIT PARITY · 0 NaNs</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">Held-Out <tspan fill="var(--color-accent)" text-decoration="underline">WikiText-103 PPL</tspan> (Log Scale)</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">247K HELD-OUT TOKENS · ZERO-PYTORCH EXACT EVAL</text>
  <rect x="58" y="56" width="376" height="200" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="506" y="56" width="386" height="200" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="58" y1="234.6" x2="434" y2="234.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="237.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">4.5</text>
  <line x1="58" y1="198.9" x2="434" y2="198.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="201.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">5.0</text>
  <line x1="58" y1="163.1" x2="434" y2="163.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="166.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">5.5</text>
  <line x1="58" y1="127.4" x2="434" y2="127.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="130.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">6.0</text>
  <line x1="58" y1="91.7" x2="434" y2="91.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="94.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">6.5</text>
  <line x1="506" y1="249.3" x2="892" y2="249.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="252.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">150</text>
  <line x1="506" y1="217.1" x2="892" y2="217.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="220.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">250</text>
  <line x1="506" y1="173.3" x2="892" y2="173.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="176.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">500</text>
  <line x1="506" y1="129.5" x2="892" y2="129.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="132.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1000</text>
  <line x1="506" y1="85.7" x2="892" y2="85.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="88.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2000</text>
  <text x="58.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">0M</text>
  <text x="506.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">0M</text>
  <line x1="147.5" y1="56" x2="147.5" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="147.5" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">25M</text>
  <line x1="597.9" y1="56" x2="597.9" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="597.9" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">25M</text>
  <line x1="237.0" y1="56" x2="237.0" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="237.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">50M</text>
  <line x1="689.8" y1="56" x2="689.8" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="689.8" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">50M</text>
  <line x1="326.6" y1="56" x2="326.6" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="326.6" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">75M</text>
  <line x1="781.7" y1="56" x2="781.7" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="781.7" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">75M</text>
  <line x1="416.1" y1="56" x2="416.1" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="416.1" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">100M</text>
  <line x1="873.6" y1="56" x2="873.6" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="873.6" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">100M</text>
  <polyline points="87.3,100.1 116.7,129.6 146.0,155.7 175.3,172.8 204.7,187.0 234.0,201.1 263.3,212.1 292.7,219.3 322.0,223.7 351.4,227.7 380.7,237.0 410.0,243.8 416.1,244.2" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="416.1" cy="244.2" r="3.0" fill="var(--color-ok)"/>
  <polyline points="536.1,87.3 566.2,108.8 596.3,131.4 626.5,147.5 656.6,160.9 686.7,193.4 716.8,203.5 746.9,212.1 777.0,218.1 807.2,220.3 837.3,233.7 867.4,246.2 873.6,246.4" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="873.6" cy="246.4" r="3.0" fill="var(--color-ok)"/>
  <polyline points="93.2,84.8 128.4,111.9 163.6,136.2 198.8,156.6 234.0,171.5 269.2,184.0 304.4,194.5 339.6,207.5 374.8,220.7 410.0,228.5 416.1,228.9" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="416.1" cy="228.9" r="3.0" fill="var(--color-ink-slate)"/>
  <polyline points="542.1,73.5 578.3,92.9 614.4,111.7 650.6,128.0 686.7,146.2 722.8,158.5 759.0,172.2 795.1,198.5 831.2,211.7 867.4,225.6 873.6,225.7" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="873.6" cy="225.7" r="3.0" fill="var(--color-ink-slate)"/>
  <polyline points="93.2,80.3 128.4,105.8 163.6,129.4 198.8,149.2 234.0,164.1 269.2,177.9 304.4,188.2 339.6,200.6 374.8,214.8 410.0,223.4 416.1,223.9" stroke="var(--color-bar-3)" stroke-width="1.7" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="416.1" cy="223.9" r="3.0" fill="var(--color-bar-3)"/>
  <polyline points="542.1,69.8 578.3,88.1 614.4,106.0 650.6,119.6 686.7,135.3 722.8,151.1 759.0,161.1 795.1,186.7 831.2,203.4 867.4,217.0 873.6,217.5" stroke="var(--color-bar-3)" stroke-width="1.7" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="873.6" cy="217.5" r="3.0" fill="var(--color-bar-3)"/>
  <polyline points="81.5,83.7 104.9,109.3 128.4,132.6 151.9,152.0 175.3,166.9 198.8,179.8 222.3,189.7 245.7,196.4 269.2,214.4 290.8,221.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="290.8" cy="221.0" r="3.0" fill="var(--color-accent)"/>
  <polyline points="530.1,72.2 554.2,89.7 578.3,108.3 602.4,127.9 626.5,139.6 650.6,150.7 674.6,168.1 698.7,181.6 722.8,204.4 745.0,213.4" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="745.0" cy="213.4" r="3.0" fill="var(--color-accent)"/>
  <polyline points="72.7,75.3 87.3,98.8 102.0,116.9 116.7,134.0 131.3,148.3 146.0,159.3 160.7,168.9 175.3,177.3 190.0,184.0 204.7,192.0 219.3,204.4 234.0,211.5 237.1,212.1" stroke="var(--color-warn)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="237.1" cy="212.1" r="3.0" fill="var(--color-warn)"/>
  <polyline points="521.1,65.2 536.1,87.1 551.2,92.4 566.2,105.8 581.3,118.6 596.3,130.2 611.4,143.1 626.5,152.4 641.5,165.3 656.6,176.8 671.6,195.3 686.7,204.7 689.8,204.9" stroke="var(--color-warn)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="689.8" cy="204.9" r="3.0" fill="var(--color-warn)"/>
  <text x="246" y="284" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">Tokens seen · lower is better</text>
  <text x="699" y="284" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">Tokens seen · held-out WikiText-103 perplexity</text>
  <line x1="58" y1="296" x2="892" y2="296" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="58" y1="312" x2="76" y2="312" stroke="var(--color-ok)" stroke-width="2.4"/>
  <text x="82" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9">124M (100M): 4.365 / 157 PPL</text>
  <line x1="296" y1="312" x2="314" y2="312" stroke="var(--color-ink-slate)" stroke-width="2.4"/>
  <text x="320" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9">355M ZipSR C2D (100M): 4.579 / 218 PPL</text>
  <line x1="584" y1="312" x2="602" y2="312" stroke="var(--color-bar-3)" stroke-width="2.4" stroke-dasharray="4 3"/>
  <text x="608" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9">355M FP32 AdamW (100M): 4.650 / 248 PPL</text>
  <line x1="58" y1="330" x2="76" y2="330" stroke="var(--color-accent)" stroke-width="2.4"/>
  <text x="82" y="333" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9">774M ZipSR C2D (65M · fits 12.5G): 4.690 / 265 PPL</text>
  <line x1="424" y1="330" x2="442" y2="330" stroke="var(--color-warn)" stroke-width="2.4"/>
  <text x="448" y="333" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9">1.0B ZipSR C2D (50M · fits 15.1G): 4.815 / 303 PPL</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 3.</strong> Full 5/80/15 WSD convergence trajectories on a single 16 GiB RTX 5070 Ti (Sleek <code>v0.2.3</code>, <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json"><code>results_r121_scaling_deep.json</code></a>). Every scale — including <code>774M</code> and <code>1.0B</code> where FP32 AdamW OOMs — converges smoothly with <code>0-bit</code> <code>CUDAGraph</code> parity and <code>0</code> non-finite steps.</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale &amp; Horizon<br><span class="th-unit"><code>zipsr_sr_cautious2d</code> &middot; 5/80/15 WSD</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (comp)</span></th>
      <th class="num">Driver Peak<br><span class="th-unit">GiB (/ 15.53)</span></th>
      <th class="num">Throughput<br><span class="th-unit">tok/s (ms/st)</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">raw / SWA (&Delta;)</span></th>
      <th class="num">WikiText-103<br><span class="th-unit">raw / SWA PPL</span></th>
      <th>0-Bit / NaN</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong> &middot; <code>100.0M</code> tok<br><span class="cmp-note">3,052 st &middot; <code>lr=6e-4</code></span></td>
      <td class="num">0.526 <span class="cmp-note">(2.65&times;)</span></td>
      <td class="num">6.726</td>
      <td class="num">94,843 <span class="cmp-note">(345.5 ms)</span></td>
      <td class="num cell-good-3"><strong>4.3646</strong> / 4.3669 <span class="cmp-note">(+2.3 mnat)</span></td>
      <td class="num cell-good-3"><strong>157.11</strong> / 158.91</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong> &middot; <code>100.0M</code> tok<br><span class="cmp-note">1,526 st &middot; <code>lr=3e-4</code></span></td>
      <td class="num cell-good-1">0.889 <span class="cmp-note">(4.46&times;)</span></td>
      <td class="num">10.113</td>
      <td class="num">44,575 <span class="cmp-note">(1,470.2 ms)</span></td>
      <td class="num cell-good-2"><strong>4.5788</strong> / 4.5827 <span class="cmp-note">(+3.9 mnat)</span></td>
      <td class="num cell-good-2"><strong>218.09</strong> / 221.12</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong> &middot; <code>65.0M</code> tok<br><span class="cmp-note">1,984 st &middot; <code>lr=2.5e-4</code></span></td>
      <td class="num cell-good-2">1.439 <span class="cmp-note">(6.01&times;)</span></td>
      <td class="num cell-good-2"><strong>12.490</strong> <span class="cmp-note">FP32 OOM</span></td>
      <td class="num">19,264 <span class="cmp-note">(1,701.0 ms)</span></td>
      <td class="num">4.6903 / 4.6943 <span class="cmp-note">(+4.0 mnat)</span></td>
      <td class="num">264.90 / 268.09</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong> &middot; <code>50.0M</code> tok<br><span class="cmp-note">3,052 st &middot; <code>lr=2.0e-4</code></span></td>
      <td class="num cell-good-3"><strong>1.782</strong> <span class="cmp-note">(<strong>6.18&times;</strong>)</span></td>
      <td class="num cell-good-3"><strong>15.086</strong> <span class="cmp-note">FP32 OOM</span></td>
      <td class="num">14,756 <span class="cmp-note">(1,110.4 ms)</span></td>
      <td class="num">4.8153 / 4.8200 <span class="cmp-note">(+4.7 mnat)</span></td>
      <td class="num">303.04 / 306.99</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
  </tbody>
</table>
</div>

*Reading the four scales honestly:* At `50M–100M` tokens (`0.05–0.80 tok/param`, far below Chinchilla-optimal `~20 tok/param`), larger models receive fewer updates per parameter under conservative peak LRs (`6e-4 → 2e-4`). What this table proves cleanly is **end-to-end numerical stability, monotonic convergence, bounded Tail-50% SWA (`+2.3` to `+4.7` mnat), and exact `16 GiB` feasibility** across an `8×` parameter span.

### 3.1 Real-Data `MXFP8-Hybrid` vs. `BF16` Parity (`D = 1024`) & `124M` Multi-Seed Variance

To validate both **FP8 training fidelity at `D = 1024`** and our **seed-to-seed noise floor** locally (`$0.00` cloud spend), we logged two matched RTX 5070 Ti checks in [`results_r121_pending_local.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_pending_local.json) (`zipsr_sr_cautious2d`, 5/80/15 WSD, `0-bit` parity, `0` NaNs):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Local Control Check<br><span class="th-unit">RTX 5070 Ti &middot; <code>results_r121_pending_local.json</code></span></th>
      <th class="num">Horizon<br><span class="th-unit">steps (M tok)</span></th>
      <th class="num">Throughput<br><span class="th-unit">tok/s (speedup)</span></th>
      <th class="num">Driver Peak<br><span class="th-unit">GiB</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">raw (SWA &Delta;)</span></th>
      <th class="num">WikiText-103<br><span class="th-unit">raw / SWA PPL</span></th>
      <th>0-Bit / NaN</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>355M Pure BF16</strong> <span class="cmp-note"><code>bf16</code> &middot; <code>D=1024</code> &middot; <code>seed=42</code></span></td>
      <td class="num">200 <span class="cmp-note">(13.11M)</span></td>
      <td class="num">30,695 <span class="cmp-note">(2,135.1 ms)</span></td>
      <td class="num">10.132</td>
      <td class="num">6.55329 <span class="cmp-note">(+2.2 mnat)</span></td>
      <td class="num">2,419.19 / 2,423.38</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>355M MXFP8-Hybrid</strong> <span class="cmp-note"><code>mxfp8_hybrid</code> &middot; <code>D=1024</code> &middot; <code>seed=42</code></span></td>
      <td class="num">200 <span class="cmp-note">(13.11M)</span></td>
      <td class="num cell-good-3"><strong>44,546</strong> <span class="cmp-note">(<strong>+45.1%</strong>)</span></td>
      <td class="num">10.733</td>
      <td class="num">6.55937 <span class="cmp-note">(+2.0 mnat)</span></td>
      <td class="num cell-good-2"><strong>2,418.68</strong> / 2,425.20</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>124M Seed 42</strong> <span class="cmp-note"><code>mxfp8_hybrid</code> &middot; <code>seed=42</code></span></td>
      <td class="num">1,000 <span class="cmp-note">(32.77M)</span></td>
      <td class="num">94,629 <span class="cmp-note">(346.3 ms)</span></td>
      <td class="num">7.319</td>
      <td class="num">5.28444 <span class="cmp-note">(+4.1 mnat)</span></td>
      <td class="num">702.42 / 707.95</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>124M Seed 1337</strong> <span class="cmp-note"><code>mxfp8_hybrid</code> &middot; <code>seed=1337</code></span></td>
      <td class="num">1,000 <span class="cmp-note">(32.77M)</span></td>
      <td class="num">94,472 <span class="cmp-note">(346.9 ms)</span></td>
      <td class="num">7.319</td>
      <td class="num">5.28738 <span class="cmp-note">(+4.1 mnat)</span></td>
      <td class="num">719.33 / 723.69</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
  </tbody>
</table>
</div>

- **`355M` (`D = 1024`) `mxfp8_hybrid` vs. `bf16`:** Matches pure `bf16` within **`+0.00608` nats** FineWeb (`+0.00585` SWA) and **`−0.51` PPL** WikiText-103 whilst running **`+45.1%` faster** on GeForce Blackwell (`sm_120a`, where BF16 FP32-accumulate Tensor Cores run at 50% rate).
- **Seed-to-seed noise floor (`124M`):** FineWeb raw averages **`5.28591 ± 0.00208` nats** (`WT-103 710.88 ± 11.96` PPL) — roughly **`38×` smaller** than the `355M` Cautious-2D gain (`−0.0793` nats) and **`4×` smaller** than the pure 4-bit quantisation delta (`+0.0084` nats).

---

## 4. Live NVIDIA B200 (`sm_100a`) `v0.2.3` Scaling: `28/28` 0-Bit Parity & `MXFP8` / `NVFP4` Wins {#b200-scaling}

Benchmarking all **28 configurations** (`124M / 355M / 774M / 1.0B` × `7` precision/optimiser arms) live on an **NVIDIA B200** (`178.35 GiB` HBM3e, `sm_100a`, CUDA `13.0`, [`results_r121_b200_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_b200_v023.json)) under **Sleek `v0.2.3`** confirms **`28/28` strict `0-bit` `CUDAGraph` parity** (`loss_bit_exact=True`, `max_abs_diff=0.0`) and **`12/12` live hardware `cvt.rs.bf16x2.f32`** execution on every SR arm:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel Sleek v0.2.3 NVIDIA B200 scaling figure: left panel plots MXFP8-Hybrid and NVFP4 speedup over BF16 ZipSR SR across 124M, 355M, 774M, and 1.0B showing MXFP8 beating BF16 at all four scales from 1.035x to 1.125x and NVFP4 crossing above BF16 to 1.020x at 1.0B; right panel plots live B200 driver peak HBM3e saved growing from 0.84 GiB at 124M to 9.25 GiB at 1.0B">
<svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">B200 <tspan fill="var(--color-ok)" text-decoration="underline">MXFP8</tspan> &amp; <tspan fill="var(--color-accent)" text-decoration="underline">NVFP4</tspan> vs. BF16 (Sleek v0.2.3)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">sm_100a · 28/28 0-BIT PARITY · 12/12 HW CVT.RS · MXFP8 WINS AT ALL 4 SCALES</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">B200 <tspan fill="var(--color-ok)" text-decoration="underline">Live HBM3e Saved</tspan> vs. FP32 AdamW</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">DRIVER PEAK VRAM REDUCTION (GiB) · SAME OR FASTER STEP TIME</text>
  <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="58.5" y="173.2" width="375.0" height="76.3" fill="var(--color-fail-tint)"/>
  <line x1="58.0" y1="237.2" x2="434.0" y2="237.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="240.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0.90×</text>
  <line x1="58.0" y1="205.2" x2="434.0" y2="205.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="208.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0.95×</text>
  <line x1="58.0" y1="173.2" x2="434.0" y2="173.2" stroke="var(--color-text-muted-accessible)" stroke-width="1.2" stroke-dasharray="5 3"/>
  <text x="50.0" y="176.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.00×</text>
  <line x1="58.0" y1="141.2" x2="434.0" y2="141.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="144.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.05×</text>
  <line x1="58.0" y1="109.2" x2="434.0" y2="109.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="112.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.10×</text>
  <line x1="58.0" y1="77.2" x2="434.0" y2="77.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="80.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.15×</text>
  <text x="66.0" y="167.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.7" font-weight="600" text-anchor="start">Faster than BF16 (&gt;1.00×)</text>
  <text x="428.0" y="186.2" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.6" text-anchor="end">BF16 faster (&lt;1.00×)</text>
  <text x="105.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">124M</text>
  <text x="105.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">D=768</text>
  <text x="199.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">355M</text>
  <text x="199.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">D=1024</text>
  <text x="293.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">774M</text>
  <text x="293.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">D=1280</text>
  <text x="387.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="387.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">D=1536</text>
  <polyline points="105.0,151.1 199.0,124.9 293.0,104.7 387.0,93.3" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <polyline points="105.0,224.8 199.0,212.5 293.0,178.1 387.0,160.3" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <circle cx="105.0" cy="151.1" r="4.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="105.0" y="142.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">1.035×</text>
  <circle cx="199.0" cy="124.9" r="4.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="199.0" y="115.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">1.075×</text>
  <circle cx="293.0" cy="104.7" r="4.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="293.0" y="95.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">1.107×</text>
  <circle cx="387.0" cy="93.3" r="4.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="393.0" y="84.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">1.125×</text>
  <polygon points="105.0,220.6 109.2,224.8 105.0,229.0 100.8,224.8" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="105.0" y="239.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">0.919×</text>
  <polygon points="199.0,208.3 203.2,212.5 199.0,216.7 194.8,212.5" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="199.0" y="227.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">0.939×</text>
  <polygon points="293.0,173.9 297.2,178.1 293.0,182.3 288.8,178.1" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="293.0" y="192.6" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">0.992×</text>
  <polygon points="387.0,156.1 391.2,160.3 387.0,164.5 382.8,160.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="393.0" y="151.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">1.020×</text>
  <rect x="64" y="64" width="202" height="30" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.85"/>
  <text x="165" y="76" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" font-weight="600" text-anchor="middle">v0.2.3: MXFP8 WINS EVEN AT 124M (1.035×)</text>
  <text x="165" y="88" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.2" text-anchor="middle">NVFP4 crosses above BF16 at 1.0B (1.020×)</text>
  <text x="246" y="294" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Scale &amp; width D · single-CUDAGraph speedup vs. BF16 ZipSR (SR)</text>
  <rect x="506.0" y="58.0" width="386.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="498.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0G</text>
  <line x1="506.0" y1="214.4" x2="892.0" y2="214.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="217.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2G</text>
  <line x1="506.0" y1="178.9" x2="892.0" y2="178.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="182.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">4G</text>
  <line x1="506.0" y1="143.3" x2="892.0" y2="143.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="146.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">6G</text>
  <line x1="506.0" y1="107.8" x2="892.0" y2="107.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="111.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">8G</text>
  <line x1="506.0" y1="72.2" x2="892.0" y2="72.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="498.0" y="75.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">10G</text>
  <rect x="526.0" y="235.0" width="25.0" height="15.0" fill="var(--color-ok)"/>
  <text x="538.5" y="230.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">0.84G</text>
  <rect x="557.0" y="236.1" width="25.0" height="13.9" fill="var(--color-ink-slate)"/>
  <text x="569.5" y="231.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">0.78G</text>
  <text x="554.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">124M</text>
  <text x="554.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">893k tok/s</text>
  <rect x="623.0" y="195.5" width="25.0" height="54.5" fill="var(--color-ok)"/>
  <text x="635.5" y="191.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">3.06G</text>
  <rect x="654.0" y="200.5" width="25.0" height="49.5" fill="var(--color-ink-slate)"/>
  <text x="666.5" y="196.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">2.78G</text>
  <text x="651.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">355M</text>
  <text x="651.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">369k tok/s</text>
  <rect x="719.0" y="121.7" width="25.0" height="128.3" fill="var(--color-ok)"/>
  <text x="731.5" y="117.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">7.22G</text>
  <rect x="750.0" y="133.3" width="25.0" height="116.7" fill="var(--color-ink-slate)"/>
  <text x="762.5" y="128.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">6.56G</text>
  <text x="747.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">774M</text>
  <text x="747.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">164k tok/s</text>
  <rect x="816.0" y="85.6" width="25.0" height="164.4" fill="var(--color-ok)"/>
  <text x="828.5" y="81.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">9.25G</text>
  <rect x="847.0" y="100.6" width="25.0" height="149.4" fill="var(--color-ink-slate)"/>
  <text x="859.5" y="96.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">8.41G</text>
  <text x="844.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="844.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">150k tok/s</text>
  <rect x="516" y="65" width="206" height="31" fill="var(--color-surface-elevated)" stroke="var(--color-border-strong)" stroke-width="0.85"/>
  <text x="619" y="77" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">1.0B BF16 SR: 21.54G vs. 30.79G FP32</text>
  <text x="619" y="89" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">−9.25 GiB HBM3e · 61.25 vs. 61.83 ms</text>
  <text x="699" y="294" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Scale · MXFP8-Hybrid ZipSR (SR) peak throughput</text>
  <line x1="58" y1="312" x2="892" y2="312" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="58" y="323" width="11" height="8" fill="var(--color-ok)"/>
  <text x="74" y="330" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">MXFP8-Hybrid / ZipSR (SR, HW cvt.rs)</text>
  <polygon points="316,322 321,327 316,332 311,327" fill="var(--color-accent)"/>
  <text x="328" y="330" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.1">NVFP4 ZipSR (SR · 1.020× at 1.0B)</text>
  <rect x="556" y="323" width="11" height="8" fill="var(--color-ink-slate)"/>
  <text x="572" y="330" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1">ZipSR (INT8 Kahan) HBM3e saved</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 4.</strong> Live NVIDIA B200 (<code>sm_100a</code>) Sleek <code>v0.2.3</code> results from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_b200_v023.json"><code>results_r121_b200_v023.json</code></a>. Left: single-<code>CUDAGraph</code> <code>MXFP8-Hybrid</code> beats <code>BF16</code> at all four scales (<code>1.035&times; &rarr; 1.125&times;</code>), whilst <code>NVFP4</code> crosses above <code>BF16</code> at <code>1.0B</code> (<code>1.020&times;</code>). Right: live B200 driver peak HBM3e saved vs. <code>bf16_fp32_adamw</code> reaches <code>9.25 GiB</code> (SR) and <code>8.41 GiB</code> (Kahan) at <code>1.0B</code>.</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit">B200 &middot; tok/step</span></th>
      <th class="num">BF16 + FP32 AdamW<br><span class="th-unit">ms (tok/s) &middot; drv GiB</span></th>
      <th class="num">BF16 + ZipSR (SR)<br><span class="th-unit">ms (tok/s) &middot; drv GiB</span></th>
      <th class="num">MXFP8 + ZipSR (SR)<br><span class="th-unit">ms (tok/s) &middot; vs BF16</span></th>
      <th class="num">MXFP8 + Kahan<br><span class="th-unit">ms (tok/s)</span></th>
      <th class="num">NVFP4 + ZipSR (SR)<br><span class="th-unit">ms (tok/s) &middot; vs BF16</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong><br><span class="cmp-note">16,384 tok/st</span></td>
      <td class="num">18.904<span class="cmp-note">866,674 &middot; 8.34G</span></td>
      <td class="num">18.991<span class="cmp-note">862,714 &middot; 7.49G</span></td>
      <td class="num cell-good-2"><strong>18.357</strong><span class="cmp-note">892,501 (+3.5%)</span></td>
      <td class="num cell-good-3"><strong>18.202</strong><span class="cmp-note">900,127 tok/s</span></td>
      <td class="num">20.656<span class="cmp-note">793,200 (0.919&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong><br><span class="cmp-note">16,384 tok/st</span></td>
      <td class="num">47.631<span class="cmp-note">343,976 &middot; 20.22G</span></td>
      <td class="num">47.750<span class="cmp-note">343,123 &middot; 17.15G</span></td>
      <td class="num cell-good-2"><strong>44.401</strong><span class="cmp-note">369,005 (+7.5%)</span></td>
      <td class="num cell-good-1">44.699<span class="cmp-note">366,542 tok/s</span></td>
      <td class="num">50.875<span class="cmp-note">322,047 (0.939&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong><br><span class="cmp-note">8,192 tok/st</span></td>
      <td class="num">55.651<span class="cmp-note">147,204 &middot; 26.44G</span></td>
      <td class="num cell-good-1">55.341<span class="cmp-note">148,029 &middot; 19.22G</span></td>
      <td class="num cell-good-3"><strong>49.992</strong><span class="cmp-note">163,867 (+10.7%)</span></td>
      <td class="num cell-good-2">50.354<span class="cmp-note">162,690 tok/s</span></td>
      <td class="num">55.772<span class="cmp-note">146,885 (0.992&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong><br><span class="cmp-note">8,192 tok/st</span></td>
      <td class="num">61.826<span class="cmp-note">132,501 &middot; 30.79G</span></td>
      <td class="num cell-good-2"><strong>61.254</strong><span class="cmp-note">133,737 &middot; <strong>21.54G (&minus;9.25G)</strong></span></td>
      <td class="num cell-good-3"><strong>54.454</strong><span class="cmp-note">150,439 (<strong>+12.5%</strong>)</span></td>
      <td class="num cell-good-2">55.181<span class="cmp-note">148,456 tok/s</span></td>
      <td class="num cell-good-1"><strong>60.046</strong><span class="cmp-note">136,428 (<strong>+2.0%</strong>)</span></td>
    </tr>
  </tbody>
</table>
</div>

*Live B200 10-step FP32 loss &amp; gradient parity (`774M` &amp; `1.0B`, impossible on a 16 GiB GPU due to FP32 OOM):* All three `ZipSR-AdamW` variants matched `fp32_adamw` at **`step1_loss_abs_diff = 0.0`** and **`step1_grad_norm_rel_diff = 0.0`**, with `zipsr_sr_nocautious` finishing within **`−0.000967` nats** (`774M`) and **`−0.000349` nats** (`1.0B`) on step-10 train loss.

<details class="receipt-details">
  <summary>Full B200 Kahan rows (<code>bf16_zipsr_kahan</code> / <code>nvfp4_zipsr_kahan</code>) &amp; 10-step <code>774M</code> / <code>1.0B</code> FP32 parity table</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Scale</th>
            <th class="num"><code>bf16_zipsr_kahan</code></th>
            <th class="num"><code>nvfp4_zipsr_kahan</code></th>
            <th>0-Bit Parity (nodes)</th>
          </tr>
        </thead>
        <tbody>
    <tr><td class="nowrap"><strong>124M</strong></td><td class="num">18.856 ms <span class="cmp-note">868,879 tok/s &middot; 7.56G</span></td><td class="num">20.711 ms <span class="cmp-note">791,091 tok/s &middot; 7.68G</span></td><td class="cell-yes">PASS (0.0) <span class="cmp-note">534 / 894 nodes</span></td></tr>
    <tr><td class="nowrap"><strong>355M</strong></td><td class="num">48.183 ms <span class="cmp-note">340,035 tok/s &middot; 17.43G</span></td><td class="num">51.356 ms <span class="cmp-note">319,030 tok/s &middot; 17.78G</span></td><td class="cell-yes">PASS (0.0) <span class="cmp-note">966 / 1926 nodes</span></td></tr>
    <tr><td class="nowrap"><strong>774M</strong></td><td class="num">56.260 ms <span class="cmp-note">145,609 tok/s &middot; 19.88G</span></td><td class="num">56.441 ms <span class="cmp-note">145,142 tok/s &middot; 20.60G</span></td><td class="cell-yes">PASS (0.0) <span class="cmp-note">1428 / 2932 nodes</span></td></tr>
    <tr><td class="nowrap"><strong>1.0B</strong></td><td class="num">62.500 ms <span class="cmp-note">131,072 tok/s &middot; 22.38G</span></td><td class="num">61.083 ms <span class="cmp-note">134,112 tok/s &middot; 23.29G</span></td><td class="cell-yes">PASS (0.0) <span class="cmp-note">1272 / 2588 nodes</span></td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>10-Step B200 Parity Arm<br><span class="th-unit"><code>mxfp8_hybrid</code> &middot; <code>BS=8</code></span></th>
            <th class="num">Step 1 Loss</th>
            <th class="num">Step 10 Loss</th>
            <th class="num">s1 Loss / GN Diff</th>
            <th class="num">&Delta; Train (s10)</th>
            <th class="num">&Delta; Val (s10)</th>
          </tr>
        </thead>
        <tbody>
    <tr><td class="nowrap"><strong>774M</strong> &middot; FP32 AdamW <span class="cmp-note"><code>fp32_adamw</code> &middot; 8.651 GiB</span></td><td class="num">11.085264</td><td class="num">11.076008</td><td class="num">0.0</td><td class="num">ref</td><td class="num">ref</td></tr>
    <tr><td class="nowrap">774M &middot; ZipSR SR (No Cautious) <span class="cmp-note"><code>zipsr_sr_nocautious</code> &middot; 1.439 GiB</span></td><td class="num">11.085264</td><td class="num">11.075041</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.000967</td><td class="num">-0.001895</td></tr>
    <tr><td class="nowrap">774M &middot; ZipSR SR + Cautious-2D <span class="cmp-note"><code>zipsr_sr_cautious2d</code> &middot; 1.439 GiB</span></td><td class="num">11.085264</td><td class="num">11.052306</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.023702</td><td class="num">-0.023234</td></tr>
    <tr><td class="nowrap">774M &middot; ZipSR Kahan + Cautious-2D <span class="cmp-note"><code>zipsr_kahan_cautious2d</code> &middot; 2.098 GiB</span></td><td class="num">11.085264</td><td class="num">11.052908</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.023100</td><td class="num">-0.017756</td></tr>
    <tr><td class="nowrap"><strong>1.0B</strong> &middot; FP32 AdamW <span class="cmp-note"><code>fp32_adamw</code> &middot; 11.013 GiB</span></td><td class="num">11.133001</td><td class="num">11.106544</td><td class="num">0.0</td><td class="num">ref</td><td class="num">ref</td></tr>
    <tr><td class="nowrap">1.0B &middot; ZipSR SR (No Cautious) <span class="cmp-note"><code>zipsr_sr_nocautious</code> &middot; 1.782 GiB</span></td><td class="num">11.133001</td><td class="num">11.106195</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.000349</td><td class="num">+0.001753</td></tr>
    <tr><td class="nowrap">1.0B &middot; ZipSR SR + Cautious-2D <span class="cmp-note"><code>zipsr_sr_cautious2d</code> &middot; 1.782 GiB</span></td><td class="num">11.133001</td><td class="num">11.095608</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.010936</td><td class="num">+0.002444</td></tr>
    <tr><td class="nowrap">1.0B &middot; ZipSR Kahan + Cautious-2D <span class="cmp-note"><code>zipsr_kahan_cautious2d</code> &middot; 2.626 GiB</span></td><td class="num">11.133001</td><td class="num">11.094782</td><td class="num cell-yes">0.0 / 0.0</td><td class="num cell-good-1">-0.011762</td><td class="num">+0.002201</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 5. Reproducibility, Raw JSON Receipts & Remaining Horizon {#reproducibility}

All code, pure-CPU tests, and live Sleek `v0.2.3` JSON receipts live openly in [`ologan/sleek-experiments/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw) (zero PyTorch, public `sleek.*` APIs only):

- **Raw Sleek `v0.2.3` JSON receipts:** [`results_r121_scaling_deep.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json) (local RTX 5070 Ti 4-scale curves, `355M` 4-arm ablation, Tail-Switch &amp; live `774M`/`1.0B` FP32 OOM probes), [`results_r121_pending_local.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_pending_local.json) (`355M` `bf16` vs. `mxfp8_hybrid` parity &amp; `124M` 2-seed variance), [`results_r121_b200_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_b200_v023.json) (live B200 28-config sweep + 10-step `774M`/`1.0B` FP32 parity).
- **Optimiser, host SWA &amp; harnesses:** [`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py), [`zipsr_v4_ext_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_v4_ext_ptx.py), [`host_polyak_ema.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/host_polyak_ema.py), [`run_r121_scaling_deep.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_r121_scaling_deep.py), [`run_r121_pending_local.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_r121_pending_local.py), [`test_r121_scaling_deep_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_r121_scaling_deep_cpu.py).

```bash
cd zipsr-adamw

# 1. Pure-CPU tests: WSD 5/80/15, plan_memory, SWA, Tail-Switch, & zero-torch hygiene
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest -q test_r121_scaling_deep_cpu.py

# 2. Local RTX 5070 Ti: 4-scale curves, 355M 4-arm ablation, Tail-Switch & live FP32 OOM probes
SLEEK_DSL_BLOCK=torch python3 run_r121_scaling_deep.py   --mode train --scales 124m 355m 774m 1b --probe-fp32-oom --run-tail-switch --resume   --out results_r121_scaling_deep.json

# 3. Local RTX 5070 Ti: 355M bf16 vs. mxfp8_hybrid parity & 124M 2-seed variance
SLEEK_DSL_BLOCK=torch python3 run_r121_pending_local.py --out results_r121_pending_local.json

# 4. NVIDIA B200 (sm_100a): 28-config throughput/0-bit parity + 10-step 774M/1.0B FP32 parity
SLEEK_DSL_BLOCK=torch python3 run_r121_scaling_deep.py   --mode b200_verify --scales 124m 355m 774m 1b --out results_r121_b200_v023.json
```

<div class="callout" role="note" aria-label="Remaining datacentre horizon">
  <p><strong>Remaining Datacentre Horizon (Future B200/B300 Phase):</strong> All practical single-16 GiB checks from our initial review draft are now complete. Deferred solely to multi-hour datacentre budgets: Chinchilla-scale <code>1B+</code>-token pretraining runs for <code>355M / 774M / 1.0B</code>, 3+-seed confidence intervals at <code>D &ge; 1024</code>, and downstream <strong>LAMBADA</strong> perplexity evaluation.</p>
</div>
