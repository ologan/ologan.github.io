---
title: "Scaling ZipSR-AdamW Beyond 124M (355M / 774M / 1.0B) on NVIDIA Blackwell"
slug: "zipsr-adamw-scaling-355m-1b-blackwell"
date: 2026-12-26T01:45:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Preliminary zero-PyTorch NVIDIA Blackwell scaling study of 4-bit ZipSR-AdamW from 124M to 1.0B across RTX 5070 Ti (16 GiB) and air-gapped Modal B200 ($0.18): monotonic 2.65× → 6.18× optimiser compression, 774M and 1.0B training on a single 16 GiB GPU where FP32 AdamW OOMs, 355M FineWeb-10B head-to-head with Tail-50% linear SWA, and live sm_100a vs. sm_120a BF16 / MXFP8-Hybrid crossover."
displayTags: ["blackwell", "optimisers", "quantisation", "ptx", "modal"]
---
<div class="callout callout-warn" role="note" aria-label="Preliminary draft notice">
  <p><span class="badge badge-draft">Preliminary Draft &middot; Early Review</span> This unlisted technical study extends our 124M Blackwell validation of 4-bit <code>ZipSR-AdamW</code> to <strong>355M</strong>, <strong>774M</strong>, and <strong>1.0B</strong> parameters and is shared early for review and feedback from <strong>A2O Labs</strong>. All numbers reported in &sect;1&ndash;&sect;4 are verified directly against live persisted GPU JSON receipts; follow-up deep-scaling controls and multi-seed downstream evaluations are explicitly tagged <span class="badge badge-draft">Pending</span> in <a href="#pending-work">&sect;5</a>.</p>
</div>

**Does 4-bit `ZipSR-AdamW` get *more* compelling as transformer models scale past 124M? Live zero-PyTorch NVIDIA Blackwell measurements across consumer RTX 5070 Ti (`15.53 GiB`, `sm_120a`) and air-gapped Modal NVIDIA B200 (`178.36 GiB` HBM3e, `sm_100a`, `$0.1793`) answer with a decisive yes: because fixed `Emb32/LN32` protection dilutes from `31.8%` of parameters at 124M down to `8.1%` at 1.0B, full-model optimiser compression climbs monotonically from `2.65×` → `4.46×` → `6.01×` → `6.18×` (`4.53` → `1.94 B/param`), saving `9.23 GiB` of HBM3e at 1.0B whilst running faster than FP32 AdamW at every scale (`1.013×` → `1.026×` cold-L2 with hardware `cvt.rs.bf16x2.f32`). On a single 16 GiB RTX 5070 Ti, `ZipSR-AdamW` trains both `774M` (`11.48 GiB` peak) and `1.0B` (`14.16 GiB` peak) cleanly on FineWeb-10B with `0-bit` `CUDAGraph` parity where FP32-master AdamW hits live `CUDA_ERROR_OUT_OF_MEMORY` (`17.69` / `22.41 GiB`), beats FP32 AdamW across a 600-step `355M` head-to-head (`−0.155` / `−0.165` nats with Cautious-2D; `−0.0101` nats apples-to-apples for INT8 Kahan over SR), and reveals the exact live B200 `BF16` vs. `MXFP8-Hybrid` crossover (`0.981×` at `D=768` → `+9.2%` at `D=1024` → `+14.3%` at `D=1536`).**

This study extends our earlier clean-room Blackwell work on [nine-cent three-GPU reproduction](/blog/zipsr-adamw-blackwell-reproduction/) and [2.10B-token GPT-2 124M B200 pretraining](/blog/zipsr-adamw-gpt2-124m-2b-b200/) up to one billion parameters. Like those studies, it builds independently on two foundational open research efforts — credited clearly and separately:

- **A2O Labs' `ZipSR-AdamW`** (**Lngel Kyo / A2O Labs**, [arXiv:2612.32866](https://arxiv.org/abs/2612.32866), [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)), which synthesises masterless BF16 stochastic rounding, `Emb32/LN32` FP32 protection, zero-division preconditioner-space rounding, and single-pass fused kernels into a practical `≈ 3 B/param` optimiser; and
- **ZIP-SR / ZE-EDEN** (**Hanyang Li et al. / Nubank**, *Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization*, [arXiv:2610.12444](https://arxiv.org/abs/2610.12444), [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)), which established the theoretical and algorithmic foundation for unbiased 4-bit second-moment quantisation in preconditioner space.

Every experiment below runs through [Sleek](https://github.com/ologan/sleek) (`ologan-sleek == 0.2.1`) with **zero PyTorch** (`SLEEK_DSL_BLOCK=torch`), **zero Triton**, single-`CUDAGraph` replay, static-slab activation packing ([how Sleek eliminates caching allocators](/blog/memory-without-a-caching-allocator/)), and offline air-gapped B200 deployment ([how we run remote B200 sweeps for pennies](/blog/remote-b200-for-pennies/)).

<div class="bench-panel bench-panel-wide" aria-label="ZipSR-AdamW 124M to 1.0B executive scorecard covering monotonic optimiser compression, 355M FineWeb-10B convergence, single-16 GiB RTX 5070 Ti fit versus live FP32 OOM, and air-gapped Modal B200 scaling">
  <div class="bench-legend" aria-label="Scorecard colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>ZipSR-AdamW 4-bit 2D state / fit / B200 win</span></span>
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
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 12.00 bytes per stored parameter across all model scales: 4 bytes FP32 master plus 8 bytes FP32 moments">
        <span class="seg seg-waste" style="width: 33.33%;"><span>4.00B FP32 master</span></span>
        <span class="seg seg-keep-slate" style="width: 66.67%;"><span>8.00B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 124M</strong> <span class="bar-sub">(68.2% 4-bit 2D &middot; 0.526 GiB total)</span></span>
        <span class="bar-val">4.53 B/p <span class="bar-mult">2.65&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW (SR) at 124M uses 3.81 bytes per parameter for Emb32 and LN32 protection plus 0.73 bytes for 4-bit 2D state, totalling 4.53 bytes per parameter or 2.65 times compression">
        <span class="seg seg-keep-slate" style="width: 31.73%;"><span>3.81B Emb32/LN32</span></span>
        <span class="seg bar-fill-ok" style="width: 6.04%; min-width: 44px;"><span>0.73B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 355M</strong> <span class="bar-sub">(85.1% 4-bit 2D &middot; 0.889 GiB total)</span></span>
        <span class="bar-val bar-val-ok">2.69 B/p <span class="bar-mult bar-mult-ok">4.46&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW (SR) at 355M uses 1.79 bytes per parameter for Emb32 and LN32 plus 0.90 bytes for 4-bit 2D state, totalling 2.69 bytes per parameter or 4.46 times compression">
        <span class="seg seg-keep-slate" style="width: 14.88%;"><span>1.79B Emb32</span></span>
        <span class="seg bar-fill-ok" style="width: 7.53%; min-width: 48px;"><span>0.90B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 774M</strong> <span class="bar-sub">(91.4% 4-bit 2D &middot; 1.439 GiB total)</span></span>
        <span class="bar-val bar-val-ok">2.00 B/p <span class="bar-mult bar-mult-ok">6.01&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW (SR) at 774M uses 1.03 bytes per parameter for Emb32 and LN32 plus 0.97 bytes for 4-bit 2D state, totalling 2.00 bytes per parameter or 6.01 times compression">
        <span class="seg seg-keep-slate" style="width: 8.54%; min-width: 48px;"><span>1.03B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.09%; min-width: 48px;"><span>0.97B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 1.0B</strong> <span class="bar-sub">(91.9% 4-bit 2D &middot; 1.782 GiB vs. 11.013 GiB FP32)</span></span>
        <span class="bar-val bar-val-ok">1.94 B/p <span class="bar-mult bar-mult-ok">6.18&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW (SR) at 1.0B uses 0.97 bytes per parameter for Emb32 and LN32 plus 0.98 bytes for 4-bit 2D state, totalling 1.94 bytes per parameter or 6.18 times compression">
        <span class="seg seg-keep-slate" style="width: 8.04%; min-width: 46px;"><span>0.97B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.14%; min-width: 48px;"><span>0.98B</span></span>
      </div>
    </div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">1. 355M FineWeb-10B</div>
        <div class="gpu-card-meta">39.32M tok &middot; exact FP32 eval</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">FineWeb val raw (&darr;)</span><span class="mini-pair-gain">&minus;0.165 vs A0</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">A0 5.7651</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 97.3%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">A1 5.6102</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 97.1%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">A2 5.6001</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">A2 vs A1 (apples-to-apples)</span><span class="mini-pair-gain">&minus;0.0101 nat</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 76.0%;"></span></div><span class="mini-bar-tag">SR 0.89G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">Kahan 1.17G</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Tail-50% linear SWA &Delta;</span><span class="mini-pair-gain">&approx;50% tighter</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">124M +8.7 mnat</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 49.9%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">355M +4.4 mnat</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">2. Single-16 GiB Fit Proof</div>
        <div class="gpu-card-meta">RTX 5070 Ti (15.53 GiB) &middot; 0 B plan err</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">355M driver peak</span><span class="mini-pair-gain">&minus;3.10 GiB</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 43.0%;"></span></div><span class="mini-bar-tag">FP32 9.63G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 29.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 6.54G</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">774M on 16 GiB GPU</span><span class="mini-pair-gain">FITS 11.48G</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 78.9%;"></span></div><span class="mini-bar-tag bar-val-bad">17.69G OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 51.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">11.48G FIT</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B on 16 GiB GPU</span><span class="mini-pair-gain">FITS 14.16G</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">22.41G OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 63.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">14.16G FIT</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">3. Air-Gapped Modal B200</div>
        <div class="gpu-card-meta">sm_100a &middot; $0.1793 &middot; 0 ptxas calls</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Cold-L2 opt vs FP32</span><span class="mini-pair-gain">1.026&times; @ 1B</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 5.95 ms</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 97.5%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 5.80 ms</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1.0B HBM3e opt state</span><span class="mini-pair-gain">&minus;9.23 GiB</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 11.01G</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 16.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 1.78G</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">B200 MXFP8 / BF16</span><span class="mini-pair-gain">crosses D&ge;1024</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 85.8%;"></span></div><span class="mini-bar-tag">124M 0.981&times;</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">1.0B 1.143&times;</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Why scaling amplifies 4-bit optimiser wins:</strong> With <code>emb_state_fp32=True</code> protecting a fixed <code>50,304</code>-vocabulary embedding table while 2D transformer weights grow quadratically as <code>12 &middot; L &middot; D&sup2;</code>, whole-model optimiser state drops from <code>4.53 B/p</code> (<code>124M</code>) to <code>1.94 B/p</code> (<code>1.0B</code>). On a single 16 GiB workstation GPU, that cuts <code>9.23 GiB</code> of state at <code>1.0B</code> &mdash; turning a live <code>CUDA_ERROR_OUT_OF_MEMORY</code> into a verified <code>14.16 GiB</code> training run.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">6.18&times;</div>
    <div class="metric-label">1.0B optimiser compression<br><code>1.94 B/p</code> vs. <code>12.00 B/p</code> &middot; <code>&minus;9.23 GiB</code> HBM3e</div>
  </div>
  <div class="metric">
    <div class="metric-val">14.16 GiB</div>
    <div class="metric-label">Live 1.0B peak on 16 GiB GPU<br>FP32 AdamW hits <code>22.41 GiB</code> CUDA OOM</div>
  </div>
  <div class="metric">
    <div class="metric-val">&minus;0.0101 nat</div>
    <div class="metric-label">355M Kahan vs. SR val lead<br>apples-to-apples &middot; <code>&minus;0.165</code> vs. A0</div>
  </div>
  <div class="metric">
    <div class="metric-val">+14.3%</div>
    <div class="metric-label">B200 MXFP8 vs. BF16 at 1.0B<br>crosses from <code>0.981&times;</code> at 124M &middot; <code>$0.18</code></div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; preliminary Blackwell scaling study from 124M through 1.0B across consumer <code>sm_120a</code> and datacentre <code>sm_100a</code>, plus open pending items for review:</p>
  <ol>
    <li><a href="#compression-and-16gb-fit">Monotonic compression scaling (<code>124M &rarr; 1.0B</code>) &amp; single-16 GiB fit vs. live FP32 OOM proof</a></li>
    <li><a href="#gpt2-355m-head-to-head">GPT-2 Medium (<code>355M</code>) head-to-head on FineWeb-10B, Cautious-2D attribution &amp; Tail-50% linear SWA</a></li>
    <li><a href="#b200-scaling-and-mxfp8-crossover">Live air-gapped Modal B200 (<code>sm_100a</code>) scaling &amp; the <code>BF16</code> vs. <code>MXFP8-Hybrid</code> crossover</a></li>
    <li><a href="#reproducibility">Reproducibility, provenance &amp; exact zero-PyTorch commands</a></li>
    <li><a href="#pending-work">Pending work (in progress &mdash; A2O Labs review &amp; feedback welcome)</a></li>
  </ol>
</nav>

---

## 1. Monotonic Compression Scaling (`124M → 1.0B`) & Single-16 GiB Fit Proof {#compression-and-16gb-fit}

A subtle question haunts every 124M optimiser paper: *why does an `11.29×` dense 4-bit state reduction (`12.00 → 1.0625 B/param`) only translate into `2.65×` full-model optimiser compression at GPT-2 124M?*

The answer is purely geometric. Keeping `emb_state_fp32=True` (A2O Labs' `Emb32/LN32` protection rule) leaves the `50,304 × D` tied token-embedding table (`wte`) and positional embeddings (`wpe`) in full FP32 state (`12 B/param`), whilst every 2D transformer projection (`12 · L · D²` parameters) drops to `1.0625 B/param` (`zipsr_sr`) or `2.0625 B/param` (`zipsr_kahan`). At `124M`, embeddings account for **`31.8%`** of all stored parameters — meaning `3.81 B/p` out of `4.53 B/p` is spent solely on `Emb32/LN32`. As models widen and deepen to `355M`, `774M`, and `1.0B`, the `12 · L · D²` 2D trunk grows quadratically whilst vocabulary size stays fixed, pushing the 4-bit 2D share from **`68.2%` → `85.1%` → `91.4%` → `91.9%`** and driving whole-model compression monotonically from **`2.647×` → `4.463×` → `6.011×` → `6.179×`** (`zipsr_sr`) and **`2.301×` → `3.390×` → `4.123×` → `4.194×`** (`zipsr_kahan`).

On a single consumer `16 GiB` GPU (**NVIDIA GeForce RTX 5070 Ti**, `15.526 GiB` driver-reported VRAM), that scaling crossover moves both **GPT-2 Large (`774M`)** and **GPT-2 `1.0B` (`985.4M`)** across the hard OOM cliff:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel scaling chart: left panel shows monotonic optimiser compression from 2.65 times at 124M to 6.18 times at 1.0B for ZipSR-AdamW (SR) and 2.30 times to 4.19 times for ZipSR-AdamW (Kahan) as the 4-bit 2D trunk share grows from 68.2 percent to 91.9 percent; right panel shows single-16 GiB RTX 5070 Ti memory usage where FP32 AdamW hits live CUDA out-of-memory at 774M (17.69 GiB) and 1.0B (22.41 GiB) whilst ZipSR-AdamW (SR) fits cleanly at 11.48 GiB and 14.16 GiB live driver peak">
      <svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Monotonic Optimiser Compression (124M → 1.0B)</text>
        <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">EMB32 SHARE DROPS 31.8% → 8.1% · PURE-2D ASYMPTOTE 11.29×</text>
        <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Single-16 GiB RTX 5070 Ti: Fit vs. Live FP32 OOM</text>
        <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">PLAN_MEMORY (0 B ERROR) + LIVE DRIVER PEAK · CEILING 15.53 GiB</text>
        <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <text x="50.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">0×</text>
        <line x1="58.0" y1="196.7" x2="434.0" y2="196.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="199.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">2×</text>
        <line x1="58.0" y1="143.3" x2="434.0" y2="143.3" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="146.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4×</text>
        <line x1="58.0" y1="90.0" x2="434.0" y2="90.0" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="93.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6×</text>
        <line x1="58.0" y1="223.3" x2="434.0" y2="223.3" stroke="var(--color-bar-3)" stroke-width="1.1" stroke-dasharray="4 3"/>
        <text x="50.0" y="226.3" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">1×</text>
        <rect x="66" y="66" width="154" height="30" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.85"/>
        <text x="143" y="78" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">68.2% → 91.9% 4-BIT 2D TRUNK</text>
        <text x="143" y="90" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">Dashed 1× = FP32 AdamW (12 B/p)</text>
        <rect x="76.0" y="179.4" width="26.0" height="70.6" fill="var(--color-ok)"/>
        <text x="89.0" y="174.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">2.65×</text>
        <rect x="108.0" y="188.6" width="26.0" height="61.4" fill="var(--color-ink-slate)"/>
        <text x="121.0" y="183.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">2.30×</text>
        <text x="105.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">124M</text>
        <text x="105.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">68.2% 2D</text>
        <text x="105.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">4.53 B/p</text>
        <rect x="170.0" y="131.0" width="26.0" height="119.0" fill="var(--color-ok)"/>
        <text x="183.0" y="126.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">4.46×</text>
        <rect x="202.0" y="159.6" width="26.0" height="90.4" fill="var(--color-ink-slate)"/>
        <text x="215.0" y="154.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">3.39×</text>
        <text x="199.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">355M</text>
        <text x="199.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">85.1% 2D</text>
        <text x="199.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">2.69 B/p</text>
        <rect x="264.0" y="89.7" width="26.0" height="160.3" fill="var(--color-ok)"/>
        <text x="277.0" y="84.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">6.01×</text>
        <rect x="296.0" y="140.1" width="26.0" height="109.9" fill="var(--color-ink-slate)"/>
        <text x="309.0" y="135.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">4.12×</text>
        <text x="293.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">774M</text>
        <text x="293.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">91.4% 2D</text>
        <text x="293.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">2.00 B/p</text>
        <rect x="358.0" y="85.2" width="26.0" height="164.8" fill="var(--color-ok)"/>
        <text x="371.0" y="80.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">6.18×</text>
        <rect x="390.0" y="138.2" width="26.0" height="111.8" fill="var(--color-ink-slate)"/>
        <text x="403.0" y="133.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">4.19×</text>
        <text x="387.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">1.0B</text>
        <text x="387.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">91.9% 2D</text>
        <text x="387.0" y="287" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">1.94 B/p</text>
        <text x="246" y="302" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Scale · 4-bit 2D trunk share · ZipSR-AdamW (SR) state (B/param)</text>
        <rect x="506.0" y="58.0" width="386.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <rect x="506.5" y="58.5" width="385.0" height="74.6" fill="var(--color-fail-tint)"/>
        <text x="498.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">0</text>
        <line x1="506.0" y1="204.8" x2="892.0" y2="204.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="208.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6</text>
        <line x1="506.0" y1="159.6" x2="892.0" y2="159.6" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="162.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">12</text>
        <line x1="506.0" y1="114.5" x2="892.0" y2="114.5" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="117.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">18</text>
        <line x1="506.0" y1="69.3" x2="892.0" y2="69.3" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="72.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">24</text>
        <line x1="506.0" y1="133.1" x2="892.0" y2="133.1" stroke="var(--color-fail)" stroke-width="1.4" stroke-dasharray="5 3"/>
        <text x="514.0" y="73.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.0" font-weight="600">OOM zone (&gt;15.53 GiB)</text>
        <text x="514.0" y="128.1" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.9" font-weight="600">15.53 GiB limit</text>
        <rect x="529.3" y="185.0" width="36.0" height="65.0" fill="var(--color-bar-3)"/>
        <rect x="529.3" y="177.5" width="36.0" height="7.5" fill="var(--color-surface-strong)" stroke="var(--color-bar-2)" stroke-width="1"/>
        <text x="547.3" y="173.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">9.63</text>
        <rect x="575.3" y="208.2" width="36.0" height="41.8" fill="var(--color-ok)"/>
        <rect x="575.3" y="200.8" width="36.0" height="7.4" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
        <text x="593.3" y="196.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">6.54</text>
        <text x="593.3" y="221.2" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">−3.1G</text>
        <text x="570.3" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">355M</text>
        <text x="570.3" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">BS 8×8 · 65.5k</text>
        <text x="570.3" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">acct 5.56 GiB</text>
        <rect x="658.0" y="116.8" width="36.0" height="133.2" fill="var(--color-fail)"/>
        <text x="676.0" y="112.3" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">17.69</text>
        <text x="676.0" y="129.8" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">OOM</text>
        <rect x="704.0" y="171.1" width="36.0" height="78.9" fill="var(--color-ok)"/>
        <rect x="704.0" y="163.6" width="36.0" height="7.5" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
        <text x="722.0" y="159.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">11.48</text>
        <text x="722.0" y="184.1" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">FIT</text>
        <text x="699.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">774M</text>
        <text x="699.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">BS 4×8 · 32.8k</text>
        <text x="699.0" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">acct 10.48 GiB</text>
        <rect x="786.7" y="81.3" width="36.0" height="168.7" fill="var(--color-fail)"/>
        <text x="804.7" y="76.8" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="middle">22.41</text>
        <text x="804.7" y="94.3" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">OOM</text>
        <rect x="832.7" y="150.8" width="36.0" height="99.2" fill="var(--color-ok)"/>
        <rect x="832.7" y="143.4" width="36.0" height="7.4" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
        <text x="850.7" y="141.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">14.16</text>
        <text x="850.7" y="163.8" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">FIT</text>
        <text x="827.7" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">1.0B</text>
        <text x="827.7" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">BS 4×4 · 16.4k</text>
        <text x="827.7" y="287" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">acct 13.18 GiB</text>
        <text x="699" y="302" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Model scale (mxfp8_hybrid + layer checkpointing · GiB)</text>
        <line x1="58" y1="314" x2="892" y2="314" stroke="var(--color-border)" stroke-width="0.8"/>
        <rect x="58" y="324" width="11" height="8" fill="var(--color-ok)"/>
        <text x="74" y="331" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2">ZipSR-AdamW (SR · fits 16 GiB)</text>
        <rect x="258" y="324" width="11" height="8" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1"/>
        <text x="274" y="331" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2">Driver cap (≈1 GiB)</text>
        <rect x="396" y="324" width="11" height="8" fill="var(--color-ink-slate)"/>
        <text x="412" y="331" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2">ZipSR-AdamW (Kahan)</text>
        <rect x="546" y="324" width="11" height="8" fill="var(--color-bar-3)"/>
        <text x="562" y="331" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">FP32 AdamW (fits)</text>
        <rect x="684" y="324" width="11" height="8" fill="var(--color-fail)"/>
        <text x="700" y="331" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.2">FP32 live CUDA OOM</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Left: monotonic whole-model optimiser compression computed directly from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_modal_b200.json"><code>results_r116_scale_modal_b200.json</code></a> as fixed <code>Emb32/LN32</code> protection dilutes from <code>31.8%</code> (<code>124M</code>) to <code>8.1%</code> (<code>1.0B</code>). Right: pure-CPU <code>ag.Trainer.plan_memory()</code> (matching live GPU accounted memory to <code>0 B</code> error) plus live CUDA driver peaks on an RTX 5070 Ti (<code>15.526 GiB</code>) from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_355m_1b.json"><code>results_r116_scale_355m_1b.json</code></a>: FP32 AdamW bursts into the OOM zone at both <code>774M</code> and <code>1.0B</code>, whilst <code>ZipSR-AdamW</code> (<code>bf16_sr_noeco</code>) trains cleanly underneath the ceiling.</figcaption>
</figure>

To verify that this is not merely a paper memory estimate, we ran **two independent checks** on the RTX 5070 Ti (`mxfp8_hybrid`, `checkpoint_layers=True`, `recompute_logits=True`, `seq_len=1024`, `enable_pdl=True`):

1. **Byte-exact offline planning (`0 B` error) + static-slab activation packing:** Pure-CPU `ag.Trainer.plan_memory(..., device="rtx5070ti")` matched live GPU `trainer.summary()["total_accounted_bytes"]` **to the single byte** across all three scales (`5,965,964,708 B` at `355M`, `11,248,953,572 B` at `774M`, and `14,147,484,452 B` at `1.0B`), whilst [static-slab activation packing](/blog/memory-without-a-caching-allocator/) reduced activation memory by **`95.8%` / `94.2%` / `93.4%`** (`slab_peak = 1.362 / 1.827 / 2.214 GiB`). Even `zipsr_kahan` fits inside 16 GiB at both larger scales (`11.136 GiB` accounted / `+4.364 GiB` headroom at `774M`; `14.020 GiB` accounted / `+1.480 GiB` headroom at `1.0B`).
2. **Isolated live FP32 OOM probes + live FineWeb-10B training proofs:** In isolated subprocesses at identical batch geometry, FP32-master AdamW threw `OutOfMemoryError: ('cuMemAllocAsync: CUDA_ERROR_OUT_OF_MEMORY (2)', 'CUDA_ERROR_OUT_OF_MEMORY', 2)` at both `774M` (`17.688 GiB` required) and `1.0B` (`22.407 GiB` required). By contrast, `ZipSR-AdamW v4` (`bf16_sr_noeco`) trained both models cleanly on real FineWeb-10B shards with **`0-bit` `CUDAGraph` parity** (`max_abs_diff = 0.0` across `2,310` and `2,050` parity nodes), `0` non-finite steps, `wte_pad_max_abs = 0.0`, and monotone validation loss drops:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model Scale<br><span class="th-unit">Arch &middot; active params</span></th>
      <th>Batch &times; Micro<br><span class="th-unit">tok/step (chunk)</span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">plan GiB / probe</span></th>
      <th class="num">ZipSR-AdamW (SR)<br><span class="th-unit">plan GiB (opt comp)</span></th>
      <th class="num">Live ZipSR Peak<br><span class="th-unit">drv GiB (/ 15.53)</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">s0 &rarr; final (&Delta;)</span></th>
      <th class="num">Speed<br><span class="th-unit">tok/s (ms/st)</span></th>
      <th>0-Bit Parity<br><span class="th-unit">step nodes / PDL</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong><br><span class="cmp-note">24L/16H/1024D &middot; 354.8M</span></td>
      <td class="nowrap"><code>8 &times; 8</code><br><span class="cmp-note">65,536 (4096)</span></td>
      <td class="num">8.634<span class="cmp-note">FIT &middot; 9.631 peak</span></td>
      <td class="num cell-good-2">5.556<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:64.3%;"></span></div><span class="cmp-note">4.463&times; opt</span></td>
      <td class="num cell-good-2"><strong>6.535</strong><span class="cmp-note">&minus;3.096 GiB vs A0</span></td>
      <td class="num cell-good-2">5.6102<span class="cmp-note">600 st &middot; exact FP32</span></td>
      <td class="num">29,616<span class="cmp-note">2,212.8 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,541 / 1,412</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong><br><span class="cmp-note">36L/20H/1280D &middot; 774.0M</span></td>
      <td class="nowrap"><code>4 &times; 8</code><br><span class="cmp-note">32,768 (2048)</span></td>
      <td class="num cell-bad-2"><strong>17.688</strong><span class="cmp-note">CUDA OOM (2)</span></td>
      <td class="num cell-good-3">10.476<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:59.2%;"></span></div><span class="cmp-note">6.011&times; opt</span></td>
      <td class="num cell-good-3"><strong>11.477</strong><span class="cmp-note">+5.02 GiB plan room</span></td>
      <td class="num cell-good-2">11.11 &rarr; 7.53<span class="cmp-note">&minus;3.577 (60 st)</span></td>
      <td class="num">18,483<span class="cmp-note">1,772.9 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">2,321 / 2,132</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong><br><span class="cmp-note">32L/24H/1536D &middot; 985.4M</span></td>
      <td class="nowrap"><code>4 &times; 4</code><br><span class="cmp-note">16,384 (2048)</span></td>
      <td class="num cell-bad-2"><strong>22.407</strong><span class="cmp-note">CUDA OOM (2)</span></td>
      <td class="num cell-good-3">13.176<div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:58.8%;"></span></div><span class="cmp-note">6.179&times; opt</span></td>
      <td class="num cell-good-3"><strong>14.164</strong><span class="cmp-note">+2.32 GiB plan room</span></td>
      <td class="num cell-good-2">11.07 &rarr; 7.82<span class="cmp-note">&minus;3.248 (40 st)</span></td>
      <td class="num">14,784<span class="cmp-note">1,108.3 ms</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">2,061 / 1,892</span></td>
    </tr>
  </tbody>
</table>
</div>

*Live `774M` (`60` steps = `1.97M` tokens, `lr = 2.5e-4`, `10`-step warmup, `173.43 s` wall) and `1.0B` (`40` steps = `655.4K` tokens, `lr = 2.0e-4`, `8`-step warmup, `116.35 s` wall) runs validate real-data FineWeb-10B fit and numerical stability on a single 16 GiB GPU (`trainer.eval_step` over `65,536` held-out tokens with `0 B` extra VRAM); deeper multi-billion-token `774M`/`1.0B` convergence runs are queued in [§5.2](#pending-work).*

---

## 2. GPT-2 Medium (`355M`) Head-to-Head on FineWeb-10B & Tail-50% Linear SWA {#gpt2-355m-head-to-head}

At `355M` (`24L / 16H / 1024D`, `354,823,168` active / `354,871,296` stored parameters), FP32-master AdamW still fits inside 16 GiB (`9.631 GiB` driver peak), allowing a controlled three-arm FineWeb-10B head-to-head on identical silicon, data stream, and `seed = 42`:

- **Matched configuration:** `precision_mode = "mxfp8_hybrid"` (`20/24` middle blocks `2..21` in MXFP8; blocks `0..1`, `22..23`, embeddings, LayerNorms, FA4 attention, and tied LM head in BF16/FP32), `checkpoint_layers = True`, `recompute_logits = True`, `chunk_size = 4096`, `seq_len = 1024`, `BS = 8 × micro_steps = 8` (`65,536 tok/step`), `600` steps = **`39,321,600` tokens/arm**, WSD `1-sqrt → 0.0` (`40` warmup, `480` stable end at `lr = 3.0e-4`, `120` decay `481..600`), `betas = (0.9, 0.95)`, `wd = 0.1` (2D only), `grad_clip = 1.0`, `enable_pdl = True`. Exact validation evaluated over `262,144` tokens from `fineweb_val_000000.bin` via `GPT2ExactFP32Engine` (IEEE-754 FP32).
- **Three arms:** `A0` (vanilla FP32-master AdamW, `use_cautious=False`), `A1` (`ZipSR-AdamW v4`, `bf16_sr_noeco`, `use_cautious=True, cautious_2d_only=True`), and `A2` (`ZipSR-AdamW v4`, `bf16_int8_kahan`, `use_cautious=True, cautious_2d_only=True`).

{{< primer tone="ochre" label="Honest Attribution · Separating Cautious-2D from INT8 Kahan vs. SR" >}}
Matching the upstream `a2o-labs/zipsr-adamw` GPT-2 benchmark convention, `A1` and `A2` enable ZipSR's default per-tensor Cautious masking on 2D non-embedding matrices (`use_cautious=True, cautious_2d_only=True`), whilst `A0` runs vanilla FP32-master AdamW (`use_cautious=False`). Consequently, the **`−0.155` to `−0.165` nat** FineWeb validation lead of `A1`/`A2` over `A0` measures the combined **ZipSR + Cautious-2D** recipe against vanilla FP32 AdamW — **not** 4-bit state quantisation in isolation.

By contrast, **`A2` vs. `A1`** (`−0.010114` nats raw / `−0.010379` nats SWA) is a strictly apples-to-apples isolation of **deterministic ULP-relative INT8 Kahan residual compensation (`bf16_int8_kahan`)** against **stochastic rounding (`bf16_sr_noeco`)** under bit-identical initialisation, Cautious-2D masking, batch stream, and `seed = 42`. A clean `use_cautious=False` fourth control arm at `355M` is scheduled in <a href="#pending-work">§5.1</a>.
{{< /primer >}}

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel GPT-2 355M FineWeb-10B convergence figure: left panel shows all three arms across steps 50 to 600 with shaded WSD 1-sqrt cooldown from step 480 to 600 where A1 and A2 finish 0.155 and 0.165 nats below A0 on exact FP32 validation; right panel isolates apples-to-apples A2 minus A1 in milli-nats from step 1 to 600, showing SR leading slightly at step 50 (+11.3 milli-nats) before deterministic INT8 Kahan pulls decisively ahead during the sub-ULP WSD cooldown to -9.1 milli-nats train at step 550 and -10.1 milli-nats exact FP32 FineWeb validation">
      <svg viewBox="0 0 920 346" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">GPT-2 355M FineWeb-10B Training (39.3M Tokens)</text>
        <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">3 ARMS · MXFP8-HYBRID · WSD 1-SQRT COOLDOWN (480→600) · SEED 42</text>
        <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Apples-to-Apples A2 − A1 (Kahan vs. SR)</text>
        <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">IDENTICAL CAUTIOUS-2D · MILLI-NATS (NEGATIVE = INT8 KAHAN LEADS)</text>
        <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <rect x="352.0" y="58.5" width="81.5" height="191.0" fill="var(--color-warn-tint)"/>
        <line x1="352.0" y1="58.0" x2="352.0" y2="250.0" stroke="var(--color-warn)" stroke-width="1" stroke-dasharray="3 3"/>
        <text x="393.0" y="71.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">WSD decay</text>
        <line x1="58.0" y1="234.8" x2="434.0" y2="234.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">5.6</text>
        <line x1="58.0" y1="194.4" x2="434.0" y2="194.4" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="197.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.0</text>
        <line x1="58.0" y1="154.0" x2="434.0" y2="154.0" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="157.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.4</text>
        <line x1="58.0" y1="113.6" x2="434.0" y2="113.6" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="116.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">6.8</text>
        <line x1="58.0" y1="73.2" x2="434.0" y2="73.2" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="76.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">7.2</text>
        <line x1="58.0" y1="250.0" x2="58.0" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="58.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">50</text>
        <line x1="126.4" y1="250.0" x2="126.4" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="126.4" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">150</text>
        <line x1="194.7" y1="250.0" x2="194.7" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="194.7" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">250</text>
        <line x1="263.1" y1="250.0" x2="263.1" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="263.1" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">350</text>
        <line x1="352.0" y1="250.0" x2="352.0" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="352.0" y="264" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">480</text>
        <line x1="434.0" y1="250.0" x2="434.0" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="434.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">600</text>
        <text x="246" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Training step (65,536 tok/step · step 1 bit-exact 11.0954)</text>
        <polyline points="58.0,70.7 92.2,116.9 126.4,124.1 160.5,132.1 194.7,182.7 228.9,186.6 263.1,172.8 297.3,197.7 331.5,211.7 365.6,213.2 399.8,210.3 434.0,216.3" stroke="var(--color-bar-2)" stroke-width="2.0" stroke-dasharray="4 3" stroke-linejoin="round"/>
        <polyline points="58.0,80.9 92.2,124.9 126.4,129.1 160.5,138.4 194.7,191.0 228.9,193.9 263.1,183.5 297.3,207.4 331.5,221.1 365.6,224.2 399.8,222.2 434.0,227.4" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round"/>
        <polyline points="58.0,79.8 92.2,124.4 126.4,128.7 160.5,138.7 194.7,191.8 228.9,194.5 263.1,183.6 297.3,207.3 331.5,221.3 365.6,224.9 399.8,223.2 434.0,228.2" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2" stroke-linejoin="round"/>
        <circle cx="434.0" cy="216.3" r="3.0" fill="var(--color-bar-2)"/>
        <circle cx="434.0" cy="227.4" r="3.2" fill="var(--color-ok)"/>
        <circle cx="434.0" cy="228.2" r="3.0" fill="var(--color-ink-slate)"/>
        <rect x="148" y="66" width="198" height="58" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
        <text x="247" y="79" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">EXACT FP32 FINEWEB VAL (355M)</text>
        <text x="247" y="92" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">A0 FP32 AdamW: 5.7651</text>
        <text x="247" y="104" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">A1 ZipSR-AdamW (SR): 5.6102 (−0.155)</text>
        <text x="247" y="116" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">A2 ZipSR-AdamW (Kahan): 5.6001 (−0.165)</text>
        <text x="428.0" y="208.3" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.9" text-anchor="end">A0 5.783</text>
        <text x="428.0" y="242.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">A2 5.666</text>
        <rect x="506.0" y="58.0" width="386.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <rect x="807.3" y="58.5" width="84.2" height="191.0" fill="var(--color-warn-tint)"/>
        <rect x="807.3" y="154.0" width="84.2" height="95.5" fill="var(--color-ok-tint)"/>
        <line x1="807.3" y1="58.0" x2="807.3" y2="250.0" stroke="var(--color-warn)" stroke-width="1" stroke-dasharray="3 3"/>
        <text x="849.6" y="71.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">WSD decay</text>
        <line x1="506.0" y1="71.7" x2="892.0" y2="71.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="74.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">+12</text>
        <line x1="506.0" y1="112.9" x2="892.0" y2="112.9" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="116.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">+6</text>
        <line x1="506.0" y1="154.0" x2="892.0" y2="154.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="498.0" y="157.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0</text>
        <line x1="506.0" y1="195.1" x2="892.0" y2="195.1" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="198.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">-6</text>
        <line x1="506.0" y1="236.3" x2="892.0" y2="236.3" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="239.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">-12</text>
        <line x1="506.6" y1="250.0" x2="506.6" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="506.6" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">1</text>
        <line x1="600.1" y1="250.0" x2="600.1" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="600.1" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">150</text>
        <line x1="694.3" y1="250.0" x2="694.3" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="694.3" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">300</text>
        <line x1="807.3" y1="250.0" x2="807.3" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="807.3" y="264" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">480</text>
        <line x1="882.6" y1="250.0" x2="882.6" y2="254.0" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="882.6" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">600</text>
        <text x="699" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Training step (milli-nats = 10⁻³ nats · exact val diamond at 600)</text>
        <text x="886.0" y="147.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.7" text-anchor="end">SR leads (&gt;0)</text>
        <text x="516.0" y="242.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">INT8 Kahan leads (&lt;0 · sub-ULP)</text>
        <polyline points="506.6,154.0 537.4,76.5 568.8,119.6 600.1,123.4 631.5,173.4 662.9,204.9 694.3,200.7 725.7,160.1 757.1,144.3 788.4,166.8 819.8,198.2 851.2,216.7 882.6,208.5" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-linejoin="round"/>
        <circle cx="506.6" cy="154.0" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="537.4" cy="76.5" r="2.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="568.8" cy="119.6" r="2.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="600.1" cy="123.4" r="2.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="631.5" cy="173.4" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="662.9" cy="204.9" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="694.3" cy="200.7" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="725.7" cy="160.1" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="757.1" cy="144.3" r="2.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="788.4" cy="166.8" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="819.8" cy="198.2" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="851.2" cy="216.7" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <circle cx="882.6" cy="208.5" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
        <polygon points="882.6,218.4 887.6,223.4 882.6,228.4 877.6,223.4" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="544.4" y="79.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600">+11.3 (s50)</text>
        <line x1="851.2" y1="186.0" x2="851.2" y2="212.7" stroke="var(--color-ink-slate)" stroke-width="0.9" stroke-dasharray="2 2"/>
        <text x="851.2" y="182.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">−9.1 (s550)</text>
        <text x="886.0" y="239.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">−10.1 val</text>
        <rect x="612" y="65" width="186" height="46" fill="var(--color-surface-elevated)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="705" y="77" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">TAIL-50% LINEAR SWA + BF16 CAST</text>
        <text x="705" y="89" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">Val delta: +4.35 mnat (−50% vs 124M)</text>
        <text x="705" y="101" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">2D→BF16 cast: −0.12 mnat (0 loss)</text>
        <line x1="58" y1="296" x2="892" y2="296" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="58" y1="312" x2="80" y2="312" stroke="var(--color-bar-2)" stroke-width="2.0" stroke-dasharray="4 3"/>
        <text x="86" y="315" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">A0 FP32 AdamW (vanilla)</text>
        <line x1="230" y1="312" x2="252" y2="312" stroke="var(--color-ok)" stroke-width="2.3"/>
        <text x="258" y="315" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2">A1 ZipSR-AdamW (SR, +Cautious-2D)</text>
        <line x1="454" y1="312" x2="476" y2="312" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-dasharray="5 2"/>
        <text x="482" y="315" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2">A2 ZipSR-AdamW (Kahan, +Cautious-2D)</text>
        <polygon points="712,307 717,312 712,317 707,312" fill="var(--color-accent)"/>
        <text x="723" y="315" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.2">Exact FP32 val A2−A1</text>
        <text x="58" y="334" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0">Note: A1 &amp; A2 share identical Cautious-2D settings (A2 − A1 isolates Kahan vs. SR cleanly); clean use_cautious=False control is pending in §5.1.</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Exact <code>355M</code> FineWeb-10B trajectories plotted directly from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_355m_1b.json"><code>results_r116_scale_355m_1b.json</code></a>. Left: all three arms begin bit-identically at step 1 (<code>11.095449</code>, <code>grad_norm = 28.206703</code>) before <code>A1</code>/<code>A2</code> separate cleanly below <code>A0</code>. Right: strictly apples-to-apples <code>A2 &minus; A1</code> delta (identical Cautious-2D settings) — stochastic rounding slightly leads at peak learning rate (<code>+11.3</code> mnat at step 50), then deterministic INT8 Kahan takes over as updates shrink into the sub-ULP regime during WSD <code>1-sqrt &rarr; 0</code> decay, finishing <code>&minus;10.1</code> mnat (<code>&minus;0.010114</code> nats) ahead on exact FP32 validation.</figcaption>
</figure>

### 2.1 `355M` Scorecard: Convergence, Tail-50% Linear SWA, Zero-Degradation BF16-2D Cast & VRAM

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Metric<br><span class="th-unit">355M &middot; 39.32M tok &middot; RTX 5070 Ti</span></th>
      <th class="num"><code>A0</code> FP32 AdamW<br><span class="th-unit">vanilla &middot; <code>fp32_master</code></span></th>
      <th class="num"><code>A1</code> ZipSR-AdamW (SR)<br><span class="th-unit"><code>bf16_sr_noeco</code> + Cautious-2D</span></th>
      <th class="num"><code>A2</code> ZipSR-AdamW (Kahan)<br><span class="th-unit"><code>bf16_int8_kahan</code> + Cautious-2D</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap">Optimiser State<br><span class="cmp-note">GiB (B/stored param)</span></td>
      <td class="num">3.966<div class="cmp-mini-bar" style="margin-left:auto;max-width:86px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">12.000 B/p &middot; 1.000&times;</span></td>
      <td class="num cell-good-3"><strong>0.889</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:86px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:22.4%;"></span></div><span class="cmp-note">2.689 B/p &middot; <strong>4.463&times;</strong></span></td>
      <td class="num cell-good-2">1.170<div class="cmp-mini-bar" style="margin-left:auto;max-width:86px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:29.5%;"></span></div><span class="cmp-note">3.540 B/p &middot; 3.390&times;</span></td>
    </tr>
    <tr>
      <td class="nowrap">Accounted / Driver Peak VRAM<br><span class="cmp-note">0 B plan_memory error</span></td>
      <td class="num">8.634 / 9.631<span class="cmp-note">GiB (slab 1.362 GiB)</span></td>
      <td class="num cell-good-3"><strong>5.556 / 6.535</strong><span class="cmp-note"><strong>&minus;3.096 GiB</strong> driver peak</span></td>
      <td class="num cell-good-2">5.837 / 6.818<span class="cmp-note">&minus;2.813 GiB driver peak</span></td>
    </tr>
    <tr>
      <td class="nowrap">Steady Step / End-to-End Wall<br><span class="cmp-note">600 steps + exact eval</span></td>
      <td class="num">2,208.6 ms<span class="cmp-note">29,673 tok/s &middot; 1,414.7 s</span></td>
      <td class="num cell-good-2"><strong>2,212.8 ms</strong><span class="cmp-note">29,616 tok/s &middot; <strong>1,404.5 s (&minus;10.2 s)</strong></span></td>
      <td class="num cell-good-1">2,234.3 ms<span class="cmp-note">29,332 tok/s &middot; 1,409.5 s (&minus;5.2 s)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>FineWeb Val Raw (Exact FP32)</strong><br><span class="cmp-note">262,144 held-out tokens</span></td>
      <td class="num">5.765074<span class="cmp-note">ref</span></td>
      <td class="num cell-good-2"><strong>5.610231</strong><span class="cmp-note">&minus;0.154843 vs A0</span></td>
      <td class="num cell-good-3"><strong>5.600117</strong><span class="cmp-note"><strong>&minus;0.164957</strong> vs A0 (&minus;0.0101 vs A1)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>FineWeb Val Tail-50% Linear SWA</strong><br><span class="cmp-note">30 snaps &middot; steps 542..600 &middot; 0 B VRAM</span></td>
      <td class="num">5.767985<span class="cmp-note">+0.002911 vs raw</span></td>
      <td class="num cell-good-2">5.614848<span class="cmp-note">+0.004617 vs raw</span></td>
      <td class="num cell-good-3"><strong>5.604469</strong><span class="cmp-note">+0.004351 vs raw (&minus;0.0104 vs A1)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>SWA <code>2D &rarr; BF16</code> Cast (Exact FP32)</strong><br><span class="cmp-note">delta vs FP32 SWA weights</span></td>
      <td class="num cell-good-1">5.767975<span class="cmp-note">&minus;0.000010 (0 loss)</span></td>
      <td class="num cell-good-1">5.614824<span class="cmp-note">&minus;0.000023 (0 loss)</span></td>
      <td class="num cell-good-3"><strong>5.604352</strong><span class="cmp-note"><strong>&minus;0.000116</strong> (0 loss)</span></td>
    </tr>
    <tr>
      <td class="nowrap">Fast BF16 Val (Raw / SWA)<br><span class="cmp-note"><code>FineWebValEvaluator</code></span></td>
      <td class="num">5.7651 / 5.7681</td>
      <td class="num">5.6103 / 5.6149</td>
      <td class="num cell-good-2"><strong>5.6002 / 5.6045</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><code>CUDAGraph</code> 0-Bit Parity &amp; Safety<br><span class="cmp-note">nodes / PDL / nonfinite / wte_pad</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,539 / 1,412 &middot; 0 NaN</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,541 / 1,412 &middot; 0 NaN</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,541 / 1,412 &middot; 0 NaN</span></td>
    </tr>
  </tbody>
</table>
</div>

### 2.2 Tail-50% `O(1)`-RAM Linear `weighted_swa` & Zero-Degradation BF16-2D Cast

In our [2.10B-token GPT-2 124M B200 study](/blog/zipsr-adamw-gpt2-124m-2b-b200/), uniform 300-snapshot `HostPolyakEMA` (`polyak_window`) delivered our strongest downstream LAMBADA perplexity (`115.10`, edging past FP32 AdamW `115.23`), at the cost of a `+0.008711` nat in-distribution FineWeb validation trade-off. Here we tested a refined online recipe in [`HostPolyakEMA`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/host_polyak_ema.py) (`mode="weighted_swa"`, `swa_weight_scheme="linear"`, `restore_row_rms=True`):

- **Strictly `O(1)` host RAM and `0 B` extra GPU VRAM:** Accumulating `30` linearly weighted snapshots (`weight_sum = 465.0`) across the final `50%` of the 120-step WSD decay (`steps 542..600`, `update_every = 2`) requires no snapshot ring buffer — `2.841 GiB` host RAM on ZipSR arms (`3.966 GiB` on FP32 AdamW) and `0 B` GPU VRAM.
- **Halves the FineWeb validation trade-off:** The exact FP32 FineWeb delta vs. raw final weights drops to **`+0.004617` nats** (`A1`), **`+0.004351` nats** (`A2`), and **`+0.002911` nats** (`A0`) — roughly **`47%–50%` smaller** than the `+0.008711` nat trade-off under 300-snapshot uniform `polyak_window` at 124M.
- **Zero-degradation `2D → BF16` deployment cast:** Casting the averaged FP32 SWA 2D trunk weights back to BF16 (preserving FP32 embeddings and LayerNorms) introduces literally **zero degradation** on all three arms (**`−0.000010`**, **`−0.000023`**, and **`−0.000116` nats**), confirming that host-side linear SWA checkpoints can be deployed straight back into BF16 inference without keeping an FP32 copy.

### 2.3 Exact `355M` WSD Training Milestones (`A2 − A1` Cooldown Separation)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th class="num">Step<br><span class="th-unit">65.5k tok/st</span></th>
      <th class="num">LR<br><span class="th-unit">WSD 1-sqrt</span></th>
      <th class="num"><code>A0</code> FP32<br><span class="th-unit">train loss</span></th>
      <th class="num"><code>A1</code> ZipSR-AdamW (SR)<br><span class="th-unit">train loss</span></th>
      <th class="num"><code>A2</code> Kahan<br><span class="th-unit">train loss</span></th>
      <th class="num"><code>A2 &minus; A0</code><br><span class="th-unit">nat</span></th>
      <th class="num"><code>A2 &minus; A1</code><br><span class="th-unit">apples-to-apples</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="num">1</td>
      <td class="num"><code>7.50e-6</code></td>
      <td class="num">11.095449</td>
      <td class="num">11.095449</td>
      <td class="num">11.095449</td>
      <td class="num">0.000000</td>
      <td class="num">0.000000</td>
    </tr>
    <tr>
      <td class="num">50</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">7.223994</td>
      <td class="num">7.123034</td>
      <td class="num">7.134343</td>
      <td class="num cell-good-1">&minus;0.089651</td>
      <td class="num cell-warn-1">+0.011309</td>
    </tr>
    <tr>
      <td class="num">100</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">6.766804</td>
      <td class="num">6.688069</td>
      <td class="num">6.693088</td>
      <td class="num cell-good-1">&minus;0.073716</td>
      <td class="num">+0.005019</td>
    </tr>
    <tr>
      <td class="num">200</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">6.616620</td>
      <td class="num">6.553909</td>
      <td class="num">6.551085</td>
      <td class="num cell-good-1">&minus;0.065535</td>
      <td class="num cell-good-1">&minus;0.002824</td>
    </tr>
    <tr>
      <td class="num">300</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">6.077744</td>
      <td class="num">6.005571</td>
      <td class="num">5.998766</td>
      <td class="num cell-good-1">&minus;0.078978</td>
      <td class="num cell-good-1">&minus;0.006805</td>
    </tr>
    <tr>
      <td class="num">400</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">5.967652</td>
      <td class="num">5.871305</td>
      <td class="num">5.872720</td>
      <td class="num cell-good-2">&minus;0.094932</td>
      <td class="num">+0.001415</td>
    </tr>
    <tr>
      <td class="num">450</td>
      <td class="num"><code>3.00e-4</code></td>
      <td class="num">5.829094</td>
      <td class="num">5.735735</td>
      <td class="num">5.733875</td>
      <td class="num cell-good-2">&minus;0.095219</td>
      <td class="num cell-good-1">&minus;0.001860</td>
    </tr>
    <tr>
      <td class="num"><strong>500</strong></td>
      <td class="num"><code>1.78e-4</code></td>
      <td class="num">5.814661</td>
      <td class="num">5.705137</td>
      <td class="num">5.698689</td>
      <td class="num cell-good-2">&minus;0.115972</td>
      <td class="num cell-good-2">&minus;0.006448</td>
    </tr>
    <tr>
      <td class="num"><strong>550</strong></td>
      <td class="num"><code>7.09e-5</code></td>
      <td class="num">5.843166</td>
      <td class="num">5.724743</td>
      <td class="num">5.715600</td>
      <td class="num cell-good-3">&minus;0.127566</td>
      <td class="num cell-good-3">&minus;0.009143</td>
    </tr>
    <tr>
      <td class="num"><strong>600</strong></td>
      <td class="num"><code>0.00e+0</code></td>
      <td class="num">5.783417</td>
      <td class="num">5.673754</td>
      <td class="num"><strong>5.665802</strong></td>
      <td class="num cell-good-3"><strong>&minus;0.117615</strong></td>
      <td class="num cell-good-3"><strong>&minus;0.007952</strong></td>
    </tr>
  </tbody>
</table>
</div>

The cooldown dynamics match theory cleanly: at peak learning rate (`steps 50–150`), BF16 updates exceed a BF16 ULP frequently and stochastic rounding (`A1`) slightly leads; once the WSD `1-sqrt → 0.0` decay drives updates into the sub-ULP regime (`steps 500–600`), deterministic INT8 Kahan residual accumulation (`A2`) preserves sub-ULP progress without stochastic-rounding variance — opening a clean **`−0.008` nat train / `−0.0101` nat exact FP32 val** lead for only `+0.281 GiB` VRAM and `+1.0%` step latency.

---

### 2.4 `v0.2.3` `355M` Controlled Ablation: Cautious-2D & 85% Tail-Switch (`100M` tok)

Running on **Sleek `v0.2.3`** with uncheckpointed `BS = 4 × 16` (`65,536 tok/step`, `single_graph_micro_steps=True`, `17,846`–`17,848` graph nodes / `16,276` PDL edges), throughput on the local RTX 5070 Ti jumped **`+50.2%`** (`29,616 → 44,575 tok/s`). On the matched **5/80/15 WSD `1-sqrt → 0.0`** schedule (`1,526` steps = `100.0M` tokens, `warm = 76`, `stable_end = 1,297`, `decay = 229`, `lr = 3.0e-4`, `seed = 42`), we ran both `zipsr_sr_nocautious` (`use_cautious=False`) and `zipsr_sr_cautious2d` (`use_cautious=True, cautious_2d_only=True`), each with an **85% Tail-Switch** branch from step `1,297` swapping to `INT8 Kahan` strictly for the final 229 cooldown steps (zeroing `c_q` while leaving `m_q`, `v_q`, `s_m`, and `s_v` untouched):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th><code>355M</code> Arm (<code>1,526</code> st &middot; <code>100M</code> tok)<br><span class="th-unit">Sleek <code>v0.2.3</code> &middot; uncheckpointed <code>4&times;16</code></span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (drv peak)</span></th>
      <th class="num">Step Time<br><span class="th-unit">ms (tok/s)</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">raw (ppl)</span></th>
      <th class="num">Tail-50% SWA<br><span class="th-unit">fw (&Delta; vs raw)</span></th>
      <th class="num">WikiText-103<br><span class="th-unit">raw / SWA ppl</span></th>
      <th>0-Bit Parity<br><span class="th-unit">nonfinite / pad</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>zipsr_sr_nocautious</code></strong><br><span class="cmp-note"><code>use_cautious=False</code></span></td>
      <td class="num cell-good-2"><strong>0.889</strong><span class="cmp-note">9.901 GiB drv</span></td>
      <td class="num">1,472.9<span class="cmp-note">44,493 tok/s</span></td>
      <td class="num">4.658157<span class="cmp-note">ppl 105.44</span></td>
      <td class="num">4.662372<span class="cmp-note">+0.004215</span></td>
      <td class="num">255.22 / 258.93<span class="cmp-note">5.5421 / 5.5566</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>&nbsp;&nbsp;&rdsh; Tail-Switch (Kahan)</code><br><span class="cmp-note">s1,297 &rarr; 1,526 (noC)</span></td>
      <td class="num">1.170<span class="cmp-note">10.576 GiB drv</span></td>
      <td class="num">1,490.2<span class="cmp-note">+1.2% step time</span></td>
      <td class="num">4.657998<span class="cmp-note">&minus;0.000159 vs SR</span></td>
      <td class="num">4.662224<span class="cmp-note">&minus;0.000148 vs SR</span></td>
      <td class="num">255.73 / 259.42<span class="cmp-note">+0.001984 raw</span></td>
      <td class="cell-yes">PASS<span class="cmp-note">wte_pad 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>zipsr_sr_cautious2d</code></strong><br><span class="cmp-note"><code>use_cautious=True</code></span></td>
      <td class="num cell-good-3"><strong>0.889</strong><span class="cmp-note">10.113 GiB drv</span></td>
      <td class="num cell-good-2"><strong>1,470.2</strong><span class="cmp-note">44,575 tok/s</span></td>
      <td class="num cell-good-3"><strong>4.578848</strong><span class="cmp-note">ppl 97.40 (<strong>&minus;0.0793</strong>)</span></td>
      <td class="num cell-good-2">4.582698<span class="cmp-note">+0.003850</span></td>
      <td class="num cell-good-3"><strong>218.09</strong> / 221.12<span class="cmp-note"><strong>&minus;37.13 PPL</strong> vs noC</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">0 / 0.0</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>&nbsp;&nbsp;&rdsh; Tail-Switch (Kahan)</code><br><span class="cmp-note">s1,297 &rarr; 1,526 (C2D)</span></td>
      <td class="num">1.170<span class="cmp-note">+0.281 GiB state</span></td>
      <td class="num">1,489.8<span class="cmp-note">+1.3% step time</span></td>
      <td class="num">4.579187<span class="cmp-note">+0.000339 vs SR</span></td>
      <td class="num">4.583083<span class="cmp-note">neutral</span></td>
      <td class="num">218.69<span class="cmp-note">+0.002711 raw</span></td>
      <td class="cell-yes">PASS<span class="cmp-note">wte_pad 0.0</span></td>
    </tr>
  </tbody>
</table>
</div>

*Takeaway:* Turning on **Cautious-2D** at matched `100M` tokens delivers a massive **`−0.079309` nat** FineWeb improvement (`ppl 105.44 → 97.40`) and **`−0.157202` nat** WikiText-103 gain (**`−37.13` PPL**, `255.22 → 218.09`) at **zero extra VRAM and zero latency overhead**. Meanwhile, **85% Tail-Switch (`SR → INT8 Kahan`)** is statistically neutral on *both* arms at `100M` tokens (`−0.000159` noC, `+0.000339` C2D), confirming that pure 4-bit `zipsr_sr` retains virtually all quality without needing the extra Kahan buffer during cooldown.

### 2.5 Four-Scale Quality & Loss Curves (`124M → 355M → 774M → 1.0B`) on a Single 16 GiB GPU

To move beyond short `40`–`60`-step fit proofs, we ran full **5/80/15 WSD `1-sqrt → 0.0`** training curves across all four scales (`zipsr_sr_cautious2d`, `mxfp8_hybrid`, `seed = 42`, `0` cloud spend) on a single **16 GiB RTX 5070 Ti** — logging periodic **FineWeb-10B val loss** and **WikiText-103 PPL** throughout:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel four-scale training curve chart on a single 16 GiB RTX 5070 Ti: left panel plots FineWeb-10B validation loss against tokens seen from 0 to 100M across 124M, 355M (Cautious-2D and no-Cautious), 774M (65M tokens), and 1.0B (50M tokens); right panel plots held-out WikiText-103 perplexity on a log scale across the same five runs">
<svg viewBox="0 0 920 340" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">FineWeb-10B Val Loss vs. Tokens (16 GiB RTX 5070 Ti)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">SLEEK v0.2.3 · 5/80/15 WSD · 0-BIT PARITY · 0 NaNs</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">WikiText-103 PPL vs. Tokens (Log Scale)</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">HELD-OUT 247K TOK · EXACT ZERO-TORCH EVAL</text>
  <rect x="58" y="56" width="376" height="200" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="506" y="56" width="386" height="200" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="58" y1="234.6" x2="434" y2="234.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="237.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">4.5</text>
  <line x1="58" y1="198.9" x2="434" y2="198.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="201.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">5.0</text>
  <line x1="58" y1="163.1" x2="434" y2="163.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="166.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">5.5</text>
  <line x1="58" y1="127.4" x2="434" y2="127.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="130.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">6.0</text>
  <line x1="58" y1="91.7" x2="434" y2="91.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="51" y="94.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">6.5</text>
  <line x1="58.0" y1="56" x2="58.0" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="58.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0M</text>
  <line x1="147.5" y1="56" x2="147.5" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="147.5" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">25M</text>
  <line x1="237.0" y1="56" x2="237.0" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="237.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">50M</text>
  <line x1="326.6" y1="56" x2="326.6" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="326.6" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">75M</text>
  <line x1="416.1" y1="56" x2="416.1" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="416.1" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">100M</text>
  <line x1="506" y1="247.1" x2="892" y2="247.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="250.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">150</text>
  <line x1="506" y1="215.2" x2="892" y2="215.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="218.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">250</text>
  <line x1="506" y1="171.9" x2="892" y2="171.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="174.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">500</text>
  <line x1="506" y1="128.6" x2="892" y2="128.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="131.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">1000</text>
  <line x1="506" y1="85.3" x2="892" y2="85.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="499" y="88.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">2000</text>
  <line x1="506.0" y1="56" x2="506.0" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="506.0" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0M</text>
  <line x1="597.9" y1="56" x2="597.9" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="597.9" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">25M</text>
  <line x1="689.8" y1="56" x2="689.8" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="689.8" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">50M</text>
  <line x1="781.7" y1="56" x2="781.7" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="781.7" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">75M</text>
  <line x1="873.6" y1="56" x2="873.6" y2="256" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="873.6" y="270" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">100M</text>
  <polyline points="87.3,100.1 116.7,129.6 146.0,155.7 175.3,172.8 204.7,187.0 234.0,201.1 263.3,212.1 292.7,219.3 322.0,223.7 351.4,227.7 380.7,237.0 410.0,243.8 416.1,244.2" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="416.1" cy="244.2" r="3.1" fill="var(--color-ok)"/>
  <polyline points="536.1,86.9 566.2,108.2 596.3,130.5 626.5,146.4 656.6,159.6 686.7,191.8 716.8,201.8 746.9,210.3 777.0,216.2 807.2,218.4 837.3,231.6 867.4,243.9 873.6,244.2" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="873.6" cy="244.2" r="3.1" fill="var(--color-ok)"/>
  <polyline points="93.2,84.8 128.4,111.9 163.6,136.2 198.8,156.6 234.0,171.5 269.2,184.0 304.4,194.5 339.6,207.5 374.8,220.7 410.0,228.5 416.1,228.9" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="416.1" cy="228.9" r="3.1" fill="var(--color-ink-slate)"/>
  <polyline points="542.1,73.3 578.3,92.5 614.4,111.0 650.6,127.1 686.7,145.2 722.8,157.3 759.0,170.8 795.1,196.9 831.2,209.9 867.4,223.6 873.6,223.7" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="873.6" cy="223.7" r="3.1" fill="var(--color-ink-slate)"/>
  <polyline points="93.2,80.3 128.4,106.5 163.6,131.2 198.8,150.1 234.0,164.7 269.2,178.2 304.4,187.8 339.6,200.0 374.8,214.0 410.0,222.8 416.1,223.3" stroke="var(--color-bar-3)" stroke-width="1.7" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="416.1" cy="223.3" r="3.1" fill="var(--color-bar-3)"/>
  <polyline points="542.1,71.0 578.3,88.6 614.4,106.8 650.6,122.0 686.7,137.6 722.8,149.7 759.0,157.9 795.1,184.7 831.2,199.8 867.4,213.1 873.6,213.9" stroke="var(--color-bar-3)" stroke-width="1.7" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="873.6" cy="213.9" r="3.1" fill="var(--color-bar-3)"/>
  <polyline points="81.5,83.7 104.9,109.3 128.4,132.6 151.9,152.0 175.3,166.9 198.8,179.8 222.3,189.7 245.7,196.4 269.2,214.4 290.8,221.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="290.8" cy="221.0" r="3.1" fill="var(--color-accent)"/>
  <polyline points="530.1,72.0 554.2,89.3 578.3,107.7 602.4,127.0 626.5,138.6 650.6,149.5 674.6,166.8 698.7,180.1 722.8,202.7 745.0,211.6" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="745.0" cy="211.6" r="3.1" fill="var(--color-accent)"/>
  <polyline points="72.7,75.3 87.3,98.8 102.0,116.9 116.7,134.0 131.3,148.3 146.0,159.3 160.7,168.9 175.3,177.3 190.0,184.0 204.7,192.0 219.3,204.4 234.0,211.5 237.1,212.1" stroke="var(--color-warn)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="237.1" cy="212.1" r="3.1" fill="var(--color-warn)"/>
  <polyline points="521.1,65.1 536.1,86.7 551.2,92.0 566.2,105.2 581.3,117.9 596.3,129.3 611.4,142.1 626.5,151.3 641.5,164.0 656.6,175.4 671.6,193.7 686.7,202.9 689.8,203.2" stroke="var(--color-warn)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="689.8" cy="203.2" r="3.1" fill="var(--color-warn)"/>
  <line x1="58" y1="292" x2="892" y2="292" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="58" y1="312" x2="76" y2="312" stroke="var(--color-ok)" stroke-width="2.4"/>
  <text x="81" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">124M: 4.365 / 157</text>
  <line x1="226" y1="312" x2="244" y2="312" stroke="var(--color-ink-slate)" stroke-width="2.4"/>
  <text x="249" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">355M (C2D): 4.579 / 218</text>
  <line x1="394" y1="312" x2="412" y2="312" stroke="var(--color-bar-3)" stroke-width="2.4" stroke-dasharray="4 3"/>
  <text x="417" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">355M (noC): 4.658 / 255</text>
  <line x1="562" y1="312" x2="580" y2="312" stroke="var(--color-accent)" stroke-width="2.4"/>
  <text x="585" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">774M: 4.690 / 265</text>
  <line x1="730" y1="312" x2="748" y2="312" stroke="var(--color-warn)" stroke-width="2.4"/>
  <text x="753" y="315" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">1.0B: 4.815 / 303</text>
  <text x="475" y="332" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">Legend shows final FineWeb val loss / WikiText-103 PPL (note: 774M ran 65M tok; 1.0B ran 50M tok; 124M &amp; 355M ran 100M tok).</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 4.</strong> Live zero-PyTorch FineWeb-10B validation loss (left) and WikiText-103 perplexity (right, log scale) across all four GPT-2 scales on a single <code>15.53 GiB</code> RTX 5070 Ti (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json"><code>results_r121_scaling_deep.json</code></a>). Every run passed strict <code>0-bit</code> <code>CUDAGraph</code> parity with <code>0</code> non-finite steps and <code>wte_pad_max_abs = 0.0</code>.</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit"><code>zipsr_sr_cautious2d</code></span></th>
      <th class="num">Horizon<br><span class="th-unit">steps (M tok &middot; tok/p)</span></th>
      <th class="num">Throughput<br><span class="th-unit">tok/s (ms/st)</span></th>
      <th class="num">VRAM<br><span class="th-unit">opt / drv peak GiB</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">raw (SWA &Delta;)</span></th>
      <th class="num">WikiText-103<br><span class="th-unit">raw / SWA PPL</span></th>
      <th>Parity<br><span class="th-unit">0-bit / NaN</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong> <span class="cmp-note">unckpt &middot; <code>8&times;4</code></span></td>
      <td class="num">3,052 <span class="cmp-note">(100.0M &middot; 0.80)</span></td>
      <td class="num cell-good-3"><strong>94,843</strong> <span class="cmp-note">(345.5 ms)</span></td>
      <td class="num">0.526 / 6.73</td>
      <td class="num cell-good-3"><strong>4.3646</strong> <span class="cmp-note">(+0.0023)</span></td>
      <td class="num cell-good-3"><strong>157.11</strong> / 158.91</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong> <span class="cmp-note">unckpt &middot; <code>4&times;16</code></span></td>
      <td class="num">1,526 <span class="cmp-note">(100.0M &middot; 0.28)</span></td>
      <td class="num cell-good-2">44,575 <span class="cmp-note">(1,470.2 ms)</span></td>
      <td class="num">0.889 / 10.11</td>
      <td class="num cell-good-2">4.5788 <span class="cmp-note">(+0.0039)</span></td>
      <td class="num cell-good-2">218.09 / 221.12</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong> <span class="cmp-note">ckpt &middot; <code>4&times;8</code></span></td>
      <td class="num">1,984 <span class="cmp-note">(65.0M &middot; 0.084)</span></td>
      <td class="num">19,264 <span class="cmp-note">(1,701.0 ms)</span></td>
      <td class="num cell-good-2">1.439 / <strong>12.49</strong></td>
      <td class="num">4.6903 <span class="cmp-note">(+0.0040)</span></td>
      <td class="num">264.90 / 268.09</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong> <span class="cmp-note">ckpt+recomp &middot; <code>4&times;4</code></span></td>
      <td class="num">3,052 <span class="cmp-note">(50.0M &middot; 0.051)</span></td>
      <td class="num">14,756 <span class="cmp-note">(1,110.4 ms)</span></td>
      <td class="num cell-good-3">1.782 / <strong>15.09</strong></td>
      <td class="num">4.8153 <span class="cmp-note">(+0.0047)</span></td>
      <td class="num">303.04 / 306.99</td>
      <td class="cell-yes">PASS / 0</td>
    </tr>
  </tbody>
</table>
</div>

*Reading the curve honestly:* At `50M–100M` tokens (`0.05–0.80 tok/param`, far below Chinchilla-optimal `~20 tok/param`), larger models see far fewer updates per parameter under conservative peak LRs (`6e-4 → 3e-4 → 2.5e-4 → 2.0e-4`). What this table proves decisively is **end-to-end numerical stability, monotonic convergence, and exact `16 GiB` feasibility** across a full `8×` parameter span — including `774M` (`12.49 GiB` driver peak vs. `17.88 GiB` FP32 OOM) and `1.0B` (`15.09 GiB` driver peak vs. `22.41 GiB` FP32 OOM) — with Tail-50% linear SWA staying tightly bounded (`+0.0023` to `+0.0047` nats) at every scale.

---

## 3. Live Air-Gapped Modal B200 (`sm_100a`) Scaling & the `BF16` vs. `MXFP8-Hybrid` Crossover {#b200-scaling-and-mxfp8-crossover}

To characterise datacentre Blackwell behaviour across all four scales (`124M / 355M / 774M / 1.0B`) without paying idle cloud compile tax, we precompiled `43` cubins + `25` AOT `.so` artefacts strictly offline (`model_target = sm_100f`, `zipsr_target = sm_100a` for native hardware `cvt.rs.bf16x2.f32`, `max_stack_bytes = 0`, `0.56 MiB` cache tar) and executed the entire sweep inside one air-gapped bare `nvidia/cuda:13.5.1-base-ubuntu24.04` container on Modal (**NVIDIA B200**, `178.36 GiB` HBM3e, CUDA `13.5`, `air_gapped_ptxas_calls = 0`, `torch_loaded = false`, `59.74 s` GPU worker / `86.17 s` wall, **`$0.1793`** total).

Three sharp findings emerge from the live B200 receipt:

1. **Standalone `zipsr_sr` beats FP32-master AdamW at every scale on B200 (`1.013× → 1.026×`):** Under strict cold-L2 (`128 MiB` flush before every iteration) hardware `cuEventRecord` timing, hardware `cvt.rs.bf16x2.f32` `zipsr_sr` runs faster than Sleek's fused FP32-master AdamW across all four sizes — **`0.778` vs. `0.789 ms` (`124M`)**, **`2.135` vs. `2.188 ms` (`355M`)**, **`4.594` vs. `4.714 ms` (`774M`)**, and **`5.802` vs. `5.953 ms` (`1.0B`)** — whilst saving **`0.865` → `3.077` → `7.212` → `9.231 GiB`** of HBM3e (`9.250 GiB` driver peak at `1.0B`).
2. **Exact live B200 `BF16` vs. `MXFP8-Hybrid` crossover between `D = 768` and `D = 1024`:** On B200 (`sm_100a`), pure BF16 with FP32 accumulation runs at full datacentre Tensor Core rate (`2:1` FP8:BF16 peak ratio). At `124M` (`D = 768`, `8/12` MXFP8 blocks), dynamic block-32 MXFP8 quantisation, E8M0 scale generation, and extra transpose/cast nodes (`+80` graph nodes, `+0.218 GiB` slab peak) slightly outweigh the FP8 GEMM speedup (**`0.981×`**, `−1.9%`, BF16 wins). Once hidden width reaches **`D ≥ 1024`** and middle-block coverage rises to `83.3%–88.9%`, `tcgen05` block-scaled FP8 GEMMs decisively amortise quantisation overhead — flipping to **`1.092×` (`+9.2%`)** at `355M`, **`1.141×` (`+14.1%`)** at `774M`, and **`1.143×` (`+14.3%`)** at `1.0B`.
3. **Sharp architectural contrast with consumer GeForce Blackwell (`sm_120a`):** On RTX 5070 Ti (`sm_120a`), NVIDIA caps BF16 Tensor Core throughput with FP32 accumulation at **50% rate**, effectively doubling the MXFP8-to-BF16 compute ratio to `≈ 4:1`. Consequently, `mxfp8_hybrid` already beats pure `bf16` by **`1.224×` (`+22.4%`)** full-step (warm **`1.216×` / `+21.6%`**) even at `124M` (`D = 768`), making `mxfp8_hybrid` the clear default at every scale on GeForce Blackwell whilst B200 crosses over cleanly at `D ≥ 1024`.

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel Modal B200 versus RTX 5070 Ti chart: left panel plots the MXFP8-Hybrid over BF16 step speedup showing B200 sm_100a crossing from 0.981 times at 124M D=768 up to 1.092 times at 355M, 1.141 times at 774M, and 1.143 times at 1.0B, contrasted with RTX 5070 Ti sm_120a already reaching 1.224 times at D=768 due to the 50 percent GeForce BF16 cap; right panel stacks standalone cold-L2 B200 optimiser speedup (ZipSR-AdamW SR 1.013 to 1.026 times with hardware cvt.rs versus ZipSR-AdamW Kahan 0.921 to 0.895 times) above HBM3e saved growing from 0.87 GiB at 124M to 9.23 GiB at 1.0B">
      <svg viewBox="0 0 920 348" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">BF16 vs. MXFP8-Hybrid Crossover (sm_100a vs. sm_120a)</text>
        <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">SINGLE-CUDAGRAPH STEP SPEEDUP (MXFP8 / BF16 · &gt;1.00× = MXFP8 WINS)</text>
        <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">B200 Cold-L2 Optimiser Speed &amp; HBM3e Saved</text>
        <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">128 MiB L2 FLUSH · HW CVT.RS.BF16X2.F32 · $0.1793 AIR-GAPPED</text>
        <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <rect x="58.5" y="206.1" width="375.0" height="43.4" fill="var(--color-fail-tint)"/>
        <line x1="58.0" y1="233.5" x2="434.0" y2="233.5" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="236.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0.95×</text>
        <line x1="58.0" y1="206.1" x2="434.0" y2="206.1" stroke="var(--color-text-muted-accessible)" stroke-width="1.3" stroke-dasharray="5 3"/>
        <text x="50.0" y="209.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">1.00×</text>
        <line x1="58.0" y1="178.7" x2="434.0" y2="178.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="58.0" y1="151.3" x2="434.0" y2="151.3" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="154.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">1.10×</text>
        <line x1="58.0" y1="123.8" x2="434.0" y2="123.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="58.0" y1="96.4" x2="434.0" y2="96.4" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="99.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">1.20×</text>
        <line x1="58.0" y1="69.0" x2="434.0" y2="69.0" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="50.0" y="72.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">1.25×</text>
        <text x="428.0" y="219.1" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">BF16 wins (&lt;1.00×)</text>
        <text x="428.0" y="200.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">MXFP8-Hybrid wins (&gt;1.00×)</text>
        <polyline points="105.0,216.5 199.0,155.6 293.0,128.8 387.0,127.7" stroke="var(--color-ok)" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="105.0" cy="216.5" r="4.6" fill="var(--color-fail)" stroke="var(--color-bg)" stroke-width="1.3"/>
        <text x="113.0" y="230.5" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">0.981× (−1.9%)</text>
        <text x="105.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">124M</text>
        <text x="105.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">D=768</text>
        <circle cx="199.0" cy="155.6" r="4.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.3"/>
        <text x="205.0" y="170.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">1.092× (+9.2%)</text>
        <text x="199.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">355M</text>
        <text x="199.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">D=1024</text>
        <circle cx="293.0" cy="128.8" r="4.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.3"/>
        <text x="299.0" y="145.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">1.141× (+14.1%)</text>
        <text x="293.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">774M</text>
        <text x="293.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">D=1280</text>
        <circle cx="387.0" cy="127.7" r="4.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.3"/>
        <text x="391.0" y="117.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">1.143× (+14.3%)</text>
        <text x="387.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">1.0B</text>
        <text x="387.0" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">D=1536</text>
        <polygon points="105.0,77.8 110.5,83.3 105.0,88.8 99.5,83.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.2"/>
        <rect x="130" y="66" width="212" height="41" fill="var(--color-accent-tint)" stroke="var(--color-accent)" stroke-width="0.9"/>
        <line x1="112.0" y1="83.3" x2="130" y2="83.3" stroke="var(--color-accent)" stroke-width="1.1"/>
        <text x="236" y="79" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">RTX 5070 Ti (sm_120a): 1.224× (+22.4%)</text>
        <text x="236" y="92" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">50% GeForce BF16 cap → MXFP8 wins at D=768</text>
        <text x="236" y="102" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">B200 (sm_100a) full-rate BF16 crosses at D≥1024</text>
        <text x="246" y="295" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Model scale &amp; hidden width D (ZipSR-AdamW single-CUDAGraph)</text>
        <rect x="506.0" y="58.0" width="386.0" height="80.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="506.0" y1="114.7" x2="892.0" y2="114.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="117.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0.90×</text>
        <line x1="506.0" y1="81.3" x2="892.0" y2="81.3" stroke="var(--color-text-muted-accessible)" stroke-width="1.1" stroke-dasharray="4 3"/>
        <text x="498.0" y="84.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.00×</text>
        <line x1="506.0" y1="64.7" x2="892.0" y2="64.7" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="67.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.05×</text>
        <polyline points="554.2,77.0 650.8,73.0 747.2,72.7 843.8,72.7" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round"/>
        <polyline points="554.2,107.7 650.8,112.7 747.2,115.7 843.8,116.3" stroke="var(--color-ink-slate)" stroke-width="1.8" stroke-dasharray="4 2" stroke-linejoin="round"/>
        <circle cx="554.2" cy="77.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="554.2" y="70.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">1.013×</text>
        <circle cx="554.2" cy="107.7" r="3.2" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="554.2" y="119.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">0.921×</text>
        <circle cx="650.8" cy="73.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="650.8" y="66.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">1.025×</text>
        <circle cx="650.8" cy="112.7" r="3.2" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="650.8" y="124.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">0.906×</text>
        <circle cx="747.2" cy="72.7" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="747.2" y="66.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">1.026×</text>
        <circle cx="747.2" cy="115.7" r="3.2" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="747.2" y="127.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">0.897×</text>
        <circle cx="843.8" cy="72.7" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="843.8" y="66.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">1.026×</text>
        <circle cx="843.8" cy="116.3" r="3.2" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1"/>
        <text x="843.8" y="127.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">0.895×</text>
        <text x="506" y="152" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">HBM3e SAVED VS. FP32 ADAMW (GiB) · TOP BAND: COLD-L2 OPT SPEEDUP</text>
        <rect x="506.0" y="160.0" width="386.0" height="90.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <text x="498.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0G</text>
        <line x1="506.0" y1="209.8" x2="892.0" y2="209.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="213.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">5G</text>
        <line x1="506.0" y1="169.6" x2="892.0" y2="169.6" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="498.0" y="172.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">10G</text>
        <rect x="527.8" y="243.0" width="24.0" height="7.0" fill="var(--color-ok)"/>
        <text x="539.8" y="239.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">0.87</text>
        <rect x="556.8" y="243.7" width="24.0" height="6.3" fill="var(--color-ink-slate)"/>
        <text x="568.8" y="239.7" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">0.79</text>
        <text x="554.2" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">124M</text>
        <text x="554.2" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">0.78 ms</text>
        <rect x="624.2" y="225.3" width="24.0" height="24.7" fill="var(--color-ok)"/>
        <text x="636.2" y="221.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">3.08</text>
        <rect x="653.2" y="227.5" width="24.0" height="22.5" fill="var(--color-ink-slate)"/>
        <text x="665.2" y="223.5" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">2.80</text>
        <text x="650.8" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">355M</text>
        <text x="650.8" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">2.14 ms</text>
        <rect x="720.8" y="192.0" width="24.0" height="58.0" fill="var(--color-ok)"/>
        <text x="732.8" y="188.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">7.21</text>
        <rect x="749.8" y="197.3" width="24.0" height="52.7" fill="var(--color-ink-slate)"/>
        <text x="761.8" y="193.3" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">6.55</text>
        <text x="747.2" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">774M</text>
        <text x="747.2" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">4.59 ms</text>
        <rect x="817.2" y="175.8" width="24.0" height="74.2" fill="var(--color-ok)"/>
        <text x="829.2" y="171.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="middle">9.23</text>
        <rect x="846.2" y="182.6" width="24.0" height="67.4" fill="var(--color-ink-slate)"/>
        <text x="858.2" y="178.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">8.39</text>
        <text x="843.8" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">1.0B</text>
        <text x="843.8" y="276" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">5.80 ms</text>
        <text x="699" y="295" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Model scale · B200 standalone ZipSR-AdamW (SR) median (ms)</text>
        <line x1="58" y1="314" x2="892" y2="314" stroke="var(--color-border)" stroke-width="0.8"/>
        <rect x="58" y="325" width="11" height="8" fill="var(--color-ok)"/>
        <text x="74" y="332" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">B200 sm_100a / ZipSR-AdamW (SR, cvt.rs)</text>
        <rect x="308" y="325" width="11" height="8" fill="var(--color-ink-slate)"/>
        <text x="324" y="332" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1">ZipSR-AdamW (Kahan, INT8)</text>
        <polygon points="502,324 507,329 502,334 497,329" fill="var(--color-accent)"/>
        <text x="513" y="332" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.1">RTX 5070 Ti sm_120a (D=768)</text>
        <circle cx="702" cy="329" r="4" fill="var(--color-fail)"/>
        <text x="712" y="332" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.1">BF16 faster (&lt;1.00×)</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 3.</strong> Left: live single-<code>CUDAGraph</code> <code>MXFP8-Hybrid / BF16</code> speedup on Modal B200 (<code>sm_100a</code>, <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_modal_b200.json"><code>results_r116_scale_modal_b200.json</code></a>) contrasted against RTX 5070 Ti (<code>sm_120a</code>, R110 v2 receipts <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_gpt2_124m_r110_v2_bf16_bench.json"><code>bf16</code></a> vs. <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_gpt2_124m_r110_v2_mxfp8_bench.json"><code>mxfp8_hybrid</code></a>). Right: two stacked B200 views &mdash; top band shows standalone cold-L2 (<code>128 MiB</code> flush) optimiser speedup vs. FP32 AdamW (<code>zipsr_sr</code> with HW <code>cvt.rs</code> stays above <code>1.00&times;</code> across all four scales); bottom band shows accounted HBM3e saved growing monotonically from <code>0.87 GiB</code> to <code>9.23 GiB</code>.</figcaption>
</figure>

### 3.1 Standalone Cold-L2 B200 Optimiser Scaling (`124M → 1.0B`)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit">4-bit 2D trunk share</span></th>
      <th>Optimiser<br><span class="th-unit">HW <code>cvt.rs</code> flag</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (B/stored p)</span></th>
      <th class="num">Compression<br><span class="th-unit">vs. FP32</span></th>
      <th class="num">HBM3e Saved<br><span class="th-unit">GiB</span></th>
      <th class="num">Cold-L2 Median<br><span class="th-unit">ms (min / p95)</span></th>
      <th class="num">Speedup<br><span class="th-unit">vs. FP32</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong><br><span class="cmp-note">68.2% 4-bit 2D</span></td>
      <td><code>fp32_adamw</code> <span class="cmp-note">HW SR: no</span></td>
      <td class="num">1.391<span class="cmp-note">12.000 B/p</span></td>
      <td class="num">1.000&times;</td>
      <td class="num">0.000</td>
      <td class="num">0.7885<span class="cmp-note">0.7864 / 0.8025</span></td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><span class="cmp-note">124.4M active</span></td>
      <td><strong><code>zipsr_sr</code></strong> <span class="cmp-note">HW <code>cvt.rs</code>: yes</span></td>
      <td class="num cell-good-2"><strong>0.526</strong><span class="cmp-note">4.533 B/p</span></td>
      <td class="num cell-good-2"><strong>2.647&times;</strong></td>
      <td class="num cell-good-1">0.865</td>
      <td class="num cell-good-2"><strong>0.7783</strong><span class="cmp-note">0.7762 / 0.7803</span></td>
      <td class="num cell-good-2"><strong>1.013&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"></td>
      <td><code>zipsr_kahan</code> <span class="cmp-note">INT8 Kahan</span></td>
      <td class="num cell-good-1">0.605<span class="cmp-note">5.215 B/p</span></td>
      <td class="num cell-good-1">2.301&times;</td>
      <td class="num">0.786</td>
      <td class="num">0.8562<span class="cmp-note">0.8540 / 0.8582</span></td>
      <td class="num">0.921&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong><br><span class="cmp-note">85.1% 4-bit 2D</span></td>
      <td><code>fp32_adamw</code> <span class="cmp-note">HW SR: no</span></td>
      <td class="num">3.966<span class="cmp-note">12.000 B/p</span></td>
      <td class="num">1.000&times;</td>
      <td class="num">0.000</td>
      <td class="num">2.1883<span class="cmp-note">2.1842 / 2.1965</span></td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><span class="cmp-note">354.8M active</span></td>
      <td><strong><code>zipsr_sr</code></strong> <span class="cmp-note">HW <code>cvt.rs</code>: yes</span></td>
      <td class="num cell-good-2"><strong>0.889</strong><span class="cmp-note">2.689 B/p</span></td>
      <td class="num cell-good-2"><strong>4.463&times;</strong></td>
      <td class="num cell-good-2">3.077</td>
      <td class="num cell-good-2"><strong>2.1351</strong><span class="cmp-note">2.1331 / 2.1371</span></td>
      <td class="num cell-good-2"><strong>1.025&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"></td>
      <td><code>zipsr_kahan</code> <span class="cmp-note">INT8 Kahan</span></td>
      <td class="num cell-good-1">1.170<span class="cmp-note">3.540 B/p</span></td>
      <td class="num cell-good-1">3.390&times;</td>
      <td class="num">2.796</td>
      <td class="num">2.4162<span class="cmp-note">2.4138 / 2.4197</span></td>
      <td class="num">0.906&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong><br><span class="cmp-note">91.4% 4-bit 2D</span></td>
      <td><code>fp32_adamw</code> <span class="cmp-note">HW SR: no</span></td>
      <td class="num">8.651<span class="cmp-note">12.000 B/p</span></td>
      <td class="num">1.000&times;</td>
      <td class="num">0.000</td>
      <td class="num">4.7140<span class="cmp-note">4.7105 / 4.7248</span></td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><span class="cmp-note">774.0M active</span></td>
      <td><strong><code>zipsr_sr</code></strong> <span class="cmp-note">HW <code>cvt.rs</code>: yes</span></td>
      <td class="num cell-good-3"><strong>1.439</strong><span class="cmp-note">1.996 B/p</span></td>
      <td class="num cell-good-3"><strong>6.011&times;</strong></td>
      <td class="num cell-good-3">7.212</td>
      <td class="num cell-good-2"><strong>4.5943</strong><span class="cmp-note">4.5927 / 4.5978</span></td>
      <td class="num cell-good-2"><strong>1.026&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"></td>
      <td><code>zipsr_kahan</code> <span class="cmp-note">INT8 Kahan</span></td>
      <td class="num cell-good-2">2.098<span class="cmp-note">2.911 B/p</span></td>
      <td class="num cell-good-2">4.123&times;</td>
      <td class="num cell-good-2">6.553</td>
      <td class="num">5.2560<span class="cmp-note">5.2532 / 5.2583</span></td>
      <td class="num">0.897&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong><br><span class="cmp-note">91.9% 4-bit 2D</span></td>
      <td><code>fp32_adamw</code> <span class="cmp-note">HW SR: no</span></td>
      <td class="num">11.013<span class="cmp-note">12.000 B/p</span></td>
      <td class="num">1.000&times;</td>
      <td class="num">0.000</td>
      <td class="num">5.9531<span class="cmp-note">5.9474 / 5.9618</span></td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><span class="cmp-note">985.4M active</span></td>
      <td><strong><code>zipsr_sr</code></strong> <span class="cmp-note">HW <code>cvt.rs</code>: yes</span></td>
      <td class="num cell-good-3"><strong>1.782</strong><span class="cmp-note">1.942 B/p</span></td>
      <td class="num cell-good-3"><strong>6.179&times;</strong></td>
      <td class="num cell-good-3"><strong>9.231</strong></td>
      <td class="num cell-good-3"><strong>5.8020</strong><span class="cmp-note">5.7979 / 5.8103</span></td>
      <td class="num cell-good-3"><strong>1.026&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"></td>
      <td><code>zipsr_kahan</code> <span class="cmp-note">INT8 Kahan</span></td>
      <td class="num cell-good-2">2.626<span class="cmp-note">2.861 B/p</span></td>
      <td class="num cell-good-2">4.194&times;</td>
      <td class="num cell-good-2">8.387</td>
      <td class="num">6.6529<span class="cmp-note">6.6489 / 6.6571</span></td>
      <td class="num">0.895&times;</td>
    </tr>
  </tbody>
</table>
</div>

*All standalone optimiser graphs use `5` nodes / `4` PDL edges (`fp32_adamw`) and `7` nodes / `4` PDL edges (`zipsr_sr` / `zipsr_kahan`); `grad_norm` matched bit-identically across all three optimisers at every scale (`11.16309`, `18.823336`, `27.803804`, `31.373831`).*

### 3.2 End-to-End Single-`CUDAGraph` B200 `BF16` vs. `MXFP8-Hybrid` Crossover & `sm_120a` Contrast

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>GPU / Target<br><span class="th-unit"><code>ZipSR-AdamW (SR)</code></span></th>
      <th>Scale &amp; Geometry<br><span class="th-unit"><code>L</code>, <code>D</code>, <code>BS</code> &middot; MXFP8 blocks</span></th>
      <th class="num"><code>BF16</code> Step<br><span class="th-unit">ms (tok/s)</span></th>
      <th class="num"><code>MXFP8-Hybrid</code><br><span class="th-unit">ms (tok/s)</span></th>
      <th class="num">MXFP8 / BF16<br><span class="th-unit">speedup</span></th>
      <th class="num">B200 VRAM<br><span class="th-unit">BF16 / MXFP8 GiB</span></th>
      <th>0-Bit Parity<br><span class="th-unit">MXFP8 nodes / PDL</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>B200 (<code>sm_100a</code>)</strong><br><span class="cmp-note">2:1 FP8:BF16 peak</span></td>
      <td class="nowrap"><code>124M</code> (12L, D=768, BS=16)<br><span class="cmp-note">8/12 blocks (66.7%)</span></td>
      <td class="num cell-good-1"><strong>19.057</strong><span class="cmp-note">859,743 tok/s</span></td>
      <td class="num">19.417<span class="cmp-note">843,794 tok/s</span></td>
      <td class="num cell-warn-1">0.981&times;<span class="cmp-note">&minus;1.9% (BF16 wins)</span></td>
      <td class="num">7.62 / 7.84<span class="cmp-note">driver peak</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">614 / 609</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 (<code>sm_100a</code>)</strong><br><span class="cmp-note">crosses at D&ge;1024</span></td>
      <td class="nowrap"><code>355M</code> (24L, D=1024, BS=16)<br><span class="cmp-note">20/24 blocks (83.3%)</span></td>
      <td class="num">50.176<span class="cmp-note">326,530 tok/s</span></td>
      <td class="num cell-good-2"><strong>45.937</strong><span class="cmp-note">356,660 tok/s</span></td>
      <td class="num cell-good-2"><strong>1.092&times;</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:75.8%;"></span></div><span class="cmp-note">+9.2% MXFP8</span></td>
      <td class="num">17.28 / 17.90<span class="cmp-note">&minus;3.06 GiB vs FP32</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,226 / 1,221</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 (<code>sm_100a</code>)</strong><br><span class="cmp-note">tcgen05 block-FP8</span></td>
      <td class="nowrap"><code>774M</code> (36L, D=1280, BS=8)<br><span class="cmp-note">32/36 blocks (88.9%)</span></td>
      <td class="num">58.366<span class="cmp-note">140,357 tok/s</span></td>
      <td class="num cell-good-3"><strong>51.165</strong><span class="cmp-note">160,109 tok/s</span></td>
      <td class="num cell-good-3"><strong>1.141&times;</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:98.6%;"></span></div><span class="cmp-note">+14.1% MXFP8</span></td>
      <td class="num">19.34 / 20.62<span class="cmp-note">&minus;7.22 GiB vs FP32</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,812 / 1,807</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 (<code>sm_100a</code>)</strong><br><span class="cmp-note">largest width</span></td>
      <td class="nowrap"><code>1.0B</code> (32L, D=1536, BS=8)<br><span class="cmp-note">28/32 blocks (87.5%)</span></td>
      <td class="num">64.778<span class="cmp-note">126,463 tok/s</span></td>
      <td class="num cell-good-3"><strong>56.655</strong><span class="cmp-note">144,595 tok/s</span></td>
      <td class="num cell-good-3"><strong>1.143&times;</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:74px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:100%;"></span></div><span class="cmp-note"><strong>+14.3%</strong> MXFP8</span></td>
      <td class="num">21.65 / 23.31<span class="cmp-note">&minus;9.25 GiB vs FP32</span></td>
      <td class="cell-yes">PASS (0.0)<span class="cmp-note">1,608 / 1,603</span></td>
    </tr>
    <tr>
      <td class="nowrap"><em>Contrast:</em> <strong>RTX 5070 Ti</strong><br><span class="cmp-note"><code>sm_120a</code> &middot; 50% BF16 cap</span></td>
      <td class="nowrap"><code>124M</code> (12L, D=768, BS=8&times;4)<br><span class="cmp-note">8/12 blocks (66.7%)</span></td>
      <td class="num">428.948<span class="cmp-note">76,392 tok/s</span></td>
      <td class="num cell-good-3"><strong>350.473</strong><span class="cmp-note">93,497 tok/s</span></td>
      <td class="num cell-good-3"><strong>1.224&times;</strong><span class="cmp-note">+22.4% (warm +21.6%)</span></td>
      <td class="num"><span class="cmp-note">R110 v2 receipt</span></td>
      <td class="cell-yes">Verified<span class="cmp-note">2,320 / 2,096</span></td>
    </tr>
  </tbody>
</table>
</div>

*On B200 pure-BF16 end-to-end steps (`checkpoint_layers=False`, `recompute_logits=True`, `micro_steps=1`, `seq_len=1024`), `bf16_zipsr_sr` closely tracks or slightly beats `bf16_fp32_adamw` (`19.06` vs. `19.23 ms` at `124M`, `50.18` vs. `49.35 ms` at `355M`, `58.37` vs. `58.59 ms` at `774M`, and `64.78` vs. `64.36 ms` at `1.0B`) whilst cutting accounted HBM3e by `0.87 / 3.08 / 7.21 / 9.23 GiB`. Every `bf16_zipsr_sr` and `mxfp8_zipsr_sr` graph passed strict `0-bit` `CUDAGraph` parity (`max_abs_diff = 0.0`).*

### 3.3 Sleek `v0.2.3` B200 (`sm_100a`) Speed & Parity Refresh

Re-benchmarking all **28 configurations** (`124M / 355M / 774M / 1.0B` × `7` precision/optimiser arms) on **`NVIDIA B200`** (`178.351 GiB`, `sm_100a`) under **Sleek `v0.2.3`** (`results_r121_b200_v023.json`) confirms **`28/28` strict `0-bit` `CUDAGraph` parity** (`loss_bit_exact=True`, `max_abs_diff=0.0`) and **`12/12` live hardware `cvt.rs.bf16x2.f32`** execution across all SR arms — and shifts the `MXFP8-Hybrid` crossover so it now **beats pure `BF16` at all four scales**, including `124M` (`D = 768`):

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel summary: left panel plots the 355M 100M-token pure Cautious-2D delta curve (cautious2d minus nocautious) finishing at -0.0793 nats FineWeb and -37.1 WikiText-103 PPL; right panel shows Sleek v0.2.3 B200 MXFP8-Hybrid over BF16 speedup exceeding 1.00x across all four scales (1.035x at 124M, 1.075x at 355M, 1.107x at 774M, and 1.125x at 1.0B)">
<svg viewBox="0 0 920 310" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">355M Pure Cautious-2D Gain (C2D − noC, nats)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">IDENTICAL 100M TOK · SEED=42 · 0 B VRAM · 0 ms COST</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">Sleek v0.2.3 B200: MXFP8-Hybrid / BF16 Speedup</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">sm_100a · 28/28 0-BIT PARITY · FASTER AT ALL 4 SCALES</text>
  <rect x="58" y="56" width="376" height="190" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="506" y="56" width="386" height="190" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="58" y1="224.1" x2="434" y2="224.1" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="51" y="227.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">-0.10</text>
  <line x1="58" y1="194.8" x2="434" y2="194.8" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="51" y="197.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">-0.08</text>
  <line x1="58" y1="165.6" x2="434" y2="165.6" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="51" y="168.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">-0.06</text>
  <line x1="58" y1="136.4" x2="434" y2="136.4" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="51" y="139.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">-0.04</text>
  <line x1="58" y1="107.2" x2="434" y2="107.2" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="51" y="110.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">-0.02</text>
  <line x1="58" y1="77.9" x2="434" y2="77.9" stroke="var(--color-text-muted-accessible)" stroke-width="0.9" stroke-dasharray="4 3"/>
  <text x="51" y="80.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">+0.00</text>
  <text x="58.0" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">0M</text>
  <text x="147.5" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">25M</text>
  <text x="237.0" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">50M</text>
  <text x="326.6" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">75M</text>
  <text x="416.1" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">100M</text>
  <polyline points="93.2,168.6 128.4,187.6 163.6,181.3 198.8,212.4 234.0,216.6 269.2,195.4 304.4,215.6 339.6,231.2 374.8,213.8 410.0,195.1 416.1,193.8" stroke="var(--color-ok)" stroke-width="2.4" stroke-linejoin="round"/>
  <circle cx="93.2" cy="168.6" r="2.8" fill="var(--color-ok)"/>
  <circle cx="128.4" cy="187.6" r="2.8" fill="var(--color-ok)"/>
  <circle cx="163.6" cy="181.3" r="2.8" fill="var(--color-ok)"/>
  <circle cx="198.8" cy="212.4" r="2.8" fill="var(--color-ok)"/>
  <circle cx="234.0" cy="216.6" r="2.8" fill="var(--color-ok)"/>
  <circle cx="269.2" cy="195.4" r="2.8" fill="var(--color-ok)"/>
  <circle cx="304.4" cy="215.6" r="2.8" fill="var(--color-ok)"/>
  <circle cx="339.6" cy="231.2" r="2.8" fill="var(--color-ok)"/>
  <circle cx="374.8" cy="213.8" r="2.8" fill="var(--color-ok)"/>
  <circle cx="410.0" cy="195.1" r="2.8" fill="var(--color-ok)"/>
  <circle cx="416.1" cy="193.8" r="2.8" fill="var(--color-ok)"/>
  <text x="410.1" y="207.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="end">−0.0793 nat (−37.1 WT PPL)</text>
  <line x1="506" y1="200.8" x2="892" y2="200.8" stroke="var(--color-text-muted-accessible)" stroke-width="0.9" stroke-dasharray="4 3"/>
  <text x="499" y="203.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">1.00×</text>
  <line x1="506" y1="155.5" x2="892" y2="155.5" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="499" y="158.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">1.05×</text>
  <line x1="506" y1="110.3" x2="892" y2="110.3" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="499" y="113.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">1.10×</text>
  <line x1="506" y1="65.0" x2="892" y2="65.0" stroke="var(--color-border)" stroke-width="0.9"/>
  <text x="499" y="68.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="end">1.15×</text>
  <rect x="534" y="169.5" width="44" height="76.5" fill="var(--color-ok)"/>
  <text x="556" y="164.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">1.035×</text>
  <text x="556" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">124M</text>
  <text x="556" y="273" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">893k tok/s</text>
  <rect x="630" y="132.5" width="44" height="113.5" fill="var(--color-ok)"/>
  <text x="652" y="127.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">1.075×</text>
  <text x="652" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">355M</text>
  <text x="652" y="273" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">369k tok/s</text>
  <rect x="726" y="104.0" width="44" height="142.0" fill="var(--color-ok)"/>
  <text x="748" y="99.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">1.107×</text>
  <text x="748" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">774M</text>
  <text x="748" y="273" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">164k tok/s</text>
  <rect x="822" y="87.8" width="44" height="158.2" fill="var(--color-ok)"/>
  <text x="844" y="82.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">1.125×</text>
  <text x="844" y="261" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">1.0B</text>
  <text x="844" y="273" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">150k tok/s</text>
  <text x="246" y="286" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">Tokens seen · lower is better for Cautious-2D</text>
  <text x="699" y="286" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">Model scale · MXFP8-Hybrid ZipSR (SR) throughput</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 5.</strong> Left: pure apples-to-apples <code>355M</code> Cautious-2D advantage (<code>zipsr_sr_cautious2d &minus; zipsr_sr_nocautious</code>, <code>100M</code> tok, <code>seed=42</code>). Right: Sleek <code>v0.2.3</code> B200 (<code>sm_100a</code>) <code>MXFP8-Hybrid / BF16</code> speedup from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_b200_v023.json"><code>results_r121_b200_v023.json</code></a> — now faster than pure <code>BF16</code> at all four scales including <code>124M</code> (<code>D=768</code>).</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit">BS &times; 1,024 &middot; tok/st</span></th>
      <th class="num"><code>bf16_fp32_adamw</code><br><span class="th-unit">ms (tok/s) &middot; drv GiB</span></th>
      <th class="num"><code>bf16_zipsr_sr</code><br><span class="th-unit">ms (tok/s) &middot; drv GiB</span></th>
      <th class="num"><code>mxfp8_zipsr_sr</code><br><span class="th-unit">ms (tok/s) &middot; vs BF16</span></th>
      <th class="num"><code>mxfp8_zipsr_kahan</code><br><span class="th-unit">ms (tok/s)</span></th>
      <th class="num"><code>nvfp4_zipsr_sr</code><br><span class="th-unit">ms (tok/s)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong><br><span class="cmp-note">16,384 tok/st</span></td>
      <td class="num">18.904<span class="cmp-note">866,674 &middot; 8.34G</span></td>
      <td class="num">18.991<span class="cmp-note">862,714 &middot; 7.49G</span></td>
      <td class="num cell-good-2"><strong>18.357</strong><span class="cmp-note">892,501 (+3.5%)</span></td>
      <td class="num cell-good-3"><strong>18.202</strong><span class="cmp-note">900,127 tok/s</span></td>
      <td class="num">20.656<span class="cmp-note">793,200 tok/s</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong><br><span class="cmp-note">16,384 tok/st</span></td>
      <td class="num">47.631<span class="cmp-note">343,976 &middot; 20.21G</span></td>
      <td class="num">47.750<span class="cmp-note">343,123 &middot; 17.15G</span></td>
      <td class="num cell-good-2"><strong>44.401</strong><span class="cmp-note">369,005 (+7.5%)</span></td>
      <td class="num cell-good-1">44.699<span class="cmp-note">366,542 tok/s</span></td>
      <td class="num">50.875<span class="cmp-note">322,047 tok/s</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong><br><span class="cmp-note">8,192 tok/st</span></td>
      <td class="num">55.651<span class="cmp-note">147,204 &middot; 26.44G</span></td>
      <td class="num cell-good-1">55.341<span class="cmp-note">148,029 &middot; 19.22G</span></td>
      <td class="num cell-good-3"><strong>49.992</strong><span class="cmp-note">163,867 (+10.7%)</span></td>
      <td class="num cell-good-2">50.354<span class="cmp-note">162,690 tok/s</span></td>
      <td class="num">55.772<span class="cmp-note">146,885 tok/s</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong><br><span class="cmp-note">8,192 tok/st</span></td>
      <td class="num">61.826<span class="cmp-note">132,501 &middot; 30.79G</span></td>
      <td class="num cell-good-1">61.254<span class="cmp-note">133,737 &middot; 21.54G</span></td>
      <td class="num cell-good-3"><strong>54.454</strong><span class="cmp-note">150,439 (+12.5%)</span></td>
      <td class="num cell-good-2">55.181<span class="cmp-note">148,456 tok/s</span></td>
      <td class="num cell-good-1"><strong>60.046</strong><span class="cmp-note">136,428 (+2.0% vs BF16)</span></td>
    </tr>
  </tbody>
</table>
</div>

*On `774M` and `1.0B`, live 10-step `mxfp8_hybrid` parity checks against `fp32_adamw` matched **`step1_loss_abs_diff = 0.0`** and **`step1_grad_norm_rel_diff = 0.0`**, finishing within **`−0.000967` nats** (`774M`) and **`−0.000349` nats** (`1.0B`) on final train loss for `zipsr_sr_nocautious`.*

---

## 4. Reproducibility, Provenance & Exact Zero-PyTorch Commands {#reproducibility}

All code, CPU verification tests, offline B200 bundle scripts, and raw live JSON receipts live openly in [`ologan/sleek-experiments/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw), completely outside core [Sleek](https://github.com/ologan/sleek) (`pip install ologan-sleek`, `0.2.1`):

- **Engineering report & raw JSON receipts:** [`REPORT_SCALING_R116.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/REPORT_SCALING_R116.md), [`results_r116_scale_355m_1b.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_355m_1b.json) (local RTX 5070 Ti), [`results_r116_scale_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r116_scale_modal_b200.json) (air-gapped Modal B200, `$0.1793`).
- **Optimiser, host SWA & harnesses:** [`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py), [`zipsr_v4_ext_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_v4_ext_ptx.py), [`host_polyak_ema.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/host_polyak_ema.py), [`run_r116_scale_355m_1b.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_r116_scale_355m_1b.py), [`run_modal_b200_r116_scale.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_modal_b200_r116_scale.py), [`test_r116_scaling_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_r116_scaling_cpu.py), [`test_r116_scale_runner_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_r116_scale_runner_cpu.py).
- **Hardware & environment:** Local `NVIDIA GeForce RTX 5070 Ti` (`sm_120`, `15.526 GiB`, CUDA `13.5`, Python `3.14.11`); remote `NVIDIA B200` (`sm_100`, `178.36 GiB` HBM3e, CUDA `13.5`, `nvidia/cuda:13.5.1-base-ubuntu24.04`, `$0.002081/s`). Strictly zero PyTorch (`SLEEK_DSL_BLOCK=torch`) and strictly public `sleek.*` APIs.

```bash
cd zipsr-adamw

# 1. Pure-CPU unit, AST, plan_memory, SWA & runner tests (zero GPU, zero torch):
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch \
  pytest -q test_r116_scaling_cpu.py test_r116_scale_runner_cpu.py

# 2. Pure-CPU end-to-end smoke & B200 memory plan ($0.00):
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch \
  python3 run_r116_scale_355m_1b.py --phase all --cpu-smoke --out /tmp/r116_cpu_smoke.json
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch \
  python3 run_modal_b200_r116_scale.py --plan-only

# 3. Local RTX 5070 Ti: 774M & 1.0B 16 GiB fit + isolated FP32 OOM probes + 355M 3-arm FineWeb H2H:
SLEEK_DSL_BLOCK=torch \
  python3 run_r116_scale_355m_1b.py --phase all --probe-fp32-oom --resume \
  --out results_r116_scale_355m_1b.json

# 4. Modal B200: Offline precompile sm_100f/sm_100a -> local dry-run -> live B200 sweep ($0.1793):
SLEEK_DSL_BLOCK=torch python3 run_modal_b200_r116_scale.py --build-only --bundle .modal_bundle_r116_scale
SLEEK_DSL_BLOCK=torch python3 run_modal_b200_r116_scale.py --verify-bundle --bundle .modal_bundle_r116_scale
SLEEK_DSL_BLOCK=torch python3 run_modal_b200_r116_scale.py --local-dry-run
python3 run_modal_b200_r116_scale.py --run --max-usd 0.25 \
  --bundle .modal_bundle_r116_scale --out-json results_r116_scale_modal_b200.json
```

---

## 5. Pending Work (In Progress — Review & Feedback Welcome) {#pending-work}

Because we are sharing this scaling draft early for feedback from **A2O Labs**, we want every limitation and unfinished control arm flagged transparently up front. Three concrete follow-up tracks are currently in progress before we promote this study to a published report:

### 5.1 Clean `use_cautious=False` Control Arm at `355M` <span class="badge badge-pass">Done (`100M` tok)</span>

Completed in [§2.4](#gpt2-355m-head-to-head) on **Sleek `v0.2.3`** (`1,526` steps = `100.0M` tokens, 5/80/15 WSD, uncheckpointed `44,493 tok/s`, **WikiText-103 PPL `255.22`**, plus **85% Tail-Switch** `Kahan` cooldown branch). To complete the apples-to-apples 5/80/15 Cautious-2D ablation at `1,526` steps, a matched `zipsr_sr_cautious2d` run on the same schedule can be queued next.

### 5.2 Deeper `774M` & `1.0B` FineWeb-10B Training + Downstream WikiText-103 / LAMBADA Evals <span class="badge badge-pass">Curves Done (50–65M tok)</span>

Our local RTX 5070 Ti runs prove exact 16 GiB fit, live FP32 OOM contrast, `0-bit` `CUDAGraph` parity, zero NaNs, and clean real-data loss drops over `60` steps (`774M`, `1.97M` tokens) and `40` steps (`1.0B`, `655.4K` tokens), whilst our `355M` head-to-head spans `39.32M` tokens (`600` steps) without downstream perplexity benchmarks. Next, we are extending `355M`, `774M`, and `1.0B` to significantly longer FineWeb-10B token horizons on B200/B300 and running exact FP32 **WikiText-103** and **LAMBADA** perplexity evaluations — directly testing whether our `O(1)`-RAM Tail-50% linear `weighted_swa` (`+0.0044` nat FineWeb delta, `0` degradation on `2D → BF16` cast) reproduces or improves on the LAMBADA gain observed in our [2.10B-token 124M study](/blog/zipsr-adamw-gpt2-124m-2b-b200/).

### 5.3 Multi-Seed Confidence Intervals & B200 `MXFP8-Hybrid` Convergence Parity at `D ≥ 1024` <span class="badge badge-draft">Pending</span>

All convergence runs in §1–§2 used a single deterministic seed (`seed = 42`), and the `$0.1793` B200 scaling sweep used synthetic batches to isolate cold-L2 kernel latency, HBM3e savings, hardware `cvt.rs.bf16x2.f32`, and the `BF16` vs. `MXFP8-Hybrid` crossover inside 60 seconds of B200 time. We are adding multi-seed confidence intervals alongside a direct real-data FineWeb-10B convergence parity check between pure `bf16` and `mxfp8_hybrid` at `D ≥ 1024` — confirming that the `+9.2%` to `+14.3%` B200 throughput gain from `mxfp8_hybrid` carries zero quality tax at `355M`, `774M`, and `1.0B`.

<div class="callout" role="note" aria-label="Specific feedback requested from A2O Labs">
  <p><strong>Feedback welcome from A2O Labs before we lock the deep-scaling runs:</strong></p>
  <ol>
    <li><strong>Tail-50% linear <code>weighted_swa</code> trade-off:</strong> Moving from 300-snapshot uniform <code>polyak_window</code> (<code>+0.0087</code> nats FineWeb delta at 124M) to 30-snapshot Tail-50% linear <code>weighted_swa</code> with <code>restore_row_rms=True</code> halved the in-distribution trade-off to <code>+0.0044</code> nats with zero loss on <code>2D &rarr; BF16</code> casting. Does this match the weight-averaging regime you want tested against WikiText-103 and LAMBADA at <code>355M / 774M / 1.0B</code>?</li>
    <li><strong>Learning-rate &amp; schedule scaling across <code>355M / 774M / 1.0B</code>:</strong> Our preliminary runs used peak LRs of <code>3.0e-4</code> (<code>355M</code>), <code>2.5e-4</code> (<code>774M</code>), and <code>2.0e-4</code> (<code>1.0B</code>) under WSD <code>1-sqrt &rarr; 0.0</code>. Would you prefer a specific LR scaling rule or cooldown length so cross-stack comparisons with <code>a2o-labs/zipsr-adamw</code> align directly?</li>
    <li><strong>Preferred <code>355M</code> Cautious-2D control (&sect;5.1):</strong> Should the fourth control arm turn off Cautious masking on ZipSR (<code>use_cautious=False</code>), enable Cautious-2D on the FP32 AdamW baseline, or run both?</li>
  </ol>
</div>
