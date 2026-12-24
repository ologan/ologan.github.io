---
title: "2.1 Billion Tokens in 40 Minutes for $5.05 on Modal B200: Independent Pretraining Validation of ZipSR-AdamW Without PyTorch"
slug: "zipsr-adamw-gpt2-124m-2b-b200"
date: 2026-12-24T16:45:00+01:00
draft: false
description: "End-to-end validation of 4-bit ZipSR-AdamW vs. FP32 AdamW on vanilla GPT-2 124M across 2.10B FineWeb-10B tokens on a single Modal NVIDIA B200 with zero PyTorch, zero Triton, and zero Philox — cutting optimiser state 11.29×, running 1.38×–1.53× faster per B200 step, sustaining 941k tok/s (1.00M peak), beating FP32 LAMBADA (115.10 vs. 115.23) via 0-B GPU HostPolyakEMA, and costing $5.05 all-in."
ogImage: "/images/zipsr-adamw-b200-pretraining-og.jpg"
tags: ["blackwell", "optimisers", "quantisation", "pretraining", "ptx", "modal", "sleek-experiments"]
---
<figure class="figure-plate" style="margin-top: -0.75rem;">
  <div class="figure-plate-frame" style="border-top: 0; padding: 0 0 0.75rem;">
    <img class="figure-plate-img" src="/images/zipsr-adamw-b200-pretraining.webp" width="1440" height="810" alt="Archival isometric technical plate comparing two identical NVIDIA B200 silicon platforms: on the left, FP32 AdamW buries the single GPU beneath heavy terracotta and slate memory blocks overflowing its vertical capacity frame; on the right, a brass stochastic-rounding compressor collapses ZipSR-AdamW optimiser state into a wafer-thin forest-green ribbon, freeing vast headroom for a high-velocity compute stream" style="border: 0;">
  </div>
  <figcaption class="figure-caption">Same single NVIDIA B200 silicon, completely different economics. Standard FP32-master AdamW buries a GPU under <code>12.00 B/param</code> of optimiser state before a single activation is stored; 4-bit ZipSR-AdamW compresses dense state <code>11.29&times;</code> to <code>1.0625 B/param</code> — freeing massive single-GPU HBM3e capacity, running faster per update, and matching FP32 convergence across 2.10 billion tokens.</figcaption>
</figure>

**Can a 4-bit optimiser survive a full 2.1-billion-token GPT-2 124M pretraining run when you rip out every single line of PyTorch, Triton, and Philox and run it from scratch on bare-metal Blackwell PTX? Yes — in 40 minutes on a single Modal NVIDIA B200 for `$5.05` (`33–39%` cheaper than Modal A100-80GB), sustaining `941k tok/s` (`4.55×` A100; `1.00M tok/s` peak), recording zero non-finite steps, and reaching `115.10` LAMBADA perplexity with zero-VRAM `HostPolyakEMA` — edging past the cross-stack A100 FP32 AdamW baseline (`115.23`).**

This study is the direct end-to-end pretraining follow-up to our [nine-cent three-GPU Blackwell reproduction](/blog/zipsr-adamw-blackwell-reproduction/), building independently on the **ZipSR-AdamW** paper and open Triton optimiser by **Lngel Kyo / A2O Labs** (*ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels*, [arXiv:2612.32866](https://arxiv.org/abs/2612.32866), [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)) and the foundational **ZIP-SR / ZE-EDEN** paper by **Hanyang Li et al. / Nubank** (*Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization*, [arXiv:2610.12444](https://arxiv.org/abs/2610.12444), [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)). After proving clean-room Blackwell PTX kernels at micro-benchmark scale, we put the full `4,000`-step FineWeb-10B WSD pretraining protocol through an independent zero-PyTorch compiler, PRNG, hardware stochastic-rounding unit, and autograd runtime — letting real pretraining sharpen [Sleek](https://github.com/ologan/sleek) (`ologan-sleek`) along the way.

<div class="bench-panel bench-panel-wide" aria-label="B200 ZipSR-AdamW versus FP32 AdamW scorecard across memory, single-GPU capacity, kernel speed, pretraining throughput, cost, and convergence">
  <div class="bench-legend" aria-label="Scorecard colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>ZipSR-AdamW 4-bit (Sleek B200)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master weight / OOM limit</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>FP32 moments <code>m + v</code></span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>BF16 weights / FP32 baseline</span></span>
  </div>
  <div class="visual-block" style="margin-bottom: 1.15rem;">
    <div class="visual-block-head">
      <div class="bench-block-title">Why ZipSR-AdamW Matters: 2D Parameter &amp; Optimiser Footprint</div>
      <span class="visual-scale-note">Linear scale &middot; max 14.0 B/param</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(12.00 B/p state &middot; 28.0 B/p HBM3e step traffic)</span></span>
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
        <span class="bar-name"><strong>ZipSR-AdamW (4-bit)</strong> <span class="bar-sub">(1.0625 B/p state &middot; 8.125 B/p traffic &middot; 3.45&times; less HBM3e I/O)</span></span>
        <span class="bar-val bar-val-ok">3.0625 B/p <span class="bar-mult bar-mult-ok">11.29&times; less state</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW: 2 bytes BF16 weights plus 1.0625 bytes 4-bit moments and scales, totalling 3.0625 bytes per parameter, 11.29 times smaller optimiser state">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg bar-fill-ok" style="width: 7.59%; min-width: 54px;"><span>1.0625B</span></span>
      </div>
    </div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title">1. Single-B200 Capacity</div>
        <div class="gpu-card-meta">178 GiB HBM3e &middot; 124M to 14B</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">GPT-2 124M opt state</span><span class="mini-pair-gain">2.30&times; less</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 1.39 GiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 43.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 0.60 GiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">8B model (w+g+opt)</span><span class="mini-pair-gain">+81 GiB free</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 57.1%;"></span></div><span class="mini-bar-tag">FP32 119 GiB</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 18.1%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 38 GiB</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">14B on 1 B200 (178 GiB)</span><span class="mini-pair-gain">3.16&times; fit</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill bar-fill-bad" style="width: 100%;"></span></div><span class="mini-bar-tag bar-val-bad">209 GiB OOM</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 31.6%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">66 GiB FIT</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">2. B200 Speed &amp; Cost</div>
        <div class="gpu-card-meta">67.11M step &middot; 2.10B tok run</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">B200 67M step (lower &darr;)</span><span class="mini-pair-gain">1.53&times; Torch</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">FP32 309.3 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 90.7%;"></span></div><span class="mini-bar-tag">Slk32 280.6 &mu;s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 65.5%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 202.7 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">2.10B throughput (up &uarr;)</span><span class="mini-pair-gain">4.72&times; A100</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 19.8%;"></span></div><span class="mini-bar-tag">FP32 199k/s</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 93.7%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">B200 941k/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Modal 2.10B cost (low &darr;)</span><span class="mini-pair-gain">&minus;36% all-in</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="mini-bar-tag">A100 $7.86</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 64.2%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">B200 $5.05</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head">
        <div class="gpu-card-title">3. Zero Quality Tax</div>
        <div class="gpu-card-meta">4,000 steps &middot; exact FP32 eval</div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">LAMBADA PPL (lower &darr;)</span><span class="mini-pair-gain">beats FP32</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 96.0%;"></span></div><span class="mini-bar-tag">FP32 115.23</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 95.9%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 115.10</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">FineWeb val nat (low &darr;)</span><span class="mini-pair-gain">parity</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 88.1%;"></span></div><span class="mini-bar-tag">FP32 3.5221</span></div>
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 88.1%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">ZipSR 3.5253</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Stability &amp; EMA GPU cost</span><span class="mini-pair-gain">0 NaN &middot; 0 B</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="mini-bar-tag mini-bar-tag-ok">4,000 / 4,000</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Why this matters for single-GPU B200 training:</strong> Every billion parameters saved by ZipSR-AdamW frees <code>10.94 GiB</code> of HBM3e — keeping <code>8B–14B+</code> models on one <code>178 GiB</code> B200 with zero FSDP/ZeRO sharding overhead, while same-B200 <code>67.11M</code> L2-flushed updates run <code>1.38&times;</code> faster than Sleek FP32 (<code>202.7</code> vs. <code>280.6 &mu;s</code>) and <code>1.53&times;</code> faster than PyTorch Fused FP32 (<code>309.3 &mu;s</code>, even beating PyTorch BF16-RTN at <code>208.9 &mu;s</code>; <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_modal_b200.json"><code>results_vs_official_027_modal_b200.json</code></a>). GPT-2 124M retains full FP32 <code>Emb32/LN32</code> protection (<code>619.1 MiB</code> total opt state vs. <code>1.39 GiB</code> FP32); FP32 pretraining reference is <code>a2o-labs</code>'s cross-stack Colab A100 PyTorch run (<code>115.23</code> PPL, <code>199.4k tok/s</code>, <code>$7.86</code> Modal A100 train-only vs. B200 <code>$4.64</code> train / <code>$5.05</code> all-in).</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">941k tok/s</div>
    <div class="metric-label">Sustained single-B200<br><code>4.55&times;</code> A100 &middot; <code>1.00M</code> peak</div>
  </div>
  <div class="metric">
    <div class="metric-val">115.10 PPL</div>
    <div class="metric-label">LAMBADA (<code>HostPolyakEMA</code>)<br>beats FP32 <code>115.23</code> &middot; <code>0 B</code> GPU</div>
  </div>
  <div class="metric">
    <div class="metric-val">0 NaN / Inf</div>
    <div class="metric-label">Across <code>2.10B</code> tokens (<code>4k</code> steps)<br><code>cvt.rs</code> + <code>lowbias32</code> &middot; <code>0</code> Torch</div>
  </div>
  <div class="metric">
    <div class="metric-val">$5.05</div>
    <div class="metric-label">Full Modal B200 run (<code>40.4 min</code>)<br><code>&minus;33%</code> all-in &middot; <code>&minus;39%</code> train vs. A100</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; matched GPT-2 124M protocol, full parity results &amp; annealing trajectory, Sleek's low-cost R&amp;D workflow, and the core Blackwell kernel upgrades born from this run:</p>
  <ol>
    <li><a href="#protocol-and-independent-stack">What we tested &amp; why an independent stack matters</a></li>
    <li><a href="#parity-and-annealing">Why ZipSR-AdamW works so well: full parity results &amp; annealing trajectory</a></li>
    <li><a href="#sleek-research-velocity">Why Sleek is built for fast, low-cost architecture &amp; optimiser research</a></li>
    <li><a href="#sleek-blackwell-improvements">Showcase: core Sleek Blackwell stack improvements born from this run</a></li>
    <li><a href="#source-code-and-reproduce">Source code, raw JSON receipts &amp; reproducing this run</a></li>
  </ol>
</nav>

---

## 1. What We Tested & Why an Independent Stack Matters {#protocol-and-independent-stack}

Reproducing an optimiser inside the same framework, kernel compiler, and random-number generator mostly confirms that a script runs twice. A far stronger scientific test is to keep the **model, data stream, schedule, and evaluation maths locked down to the exact bit**, whilst swapping out the entire execution stack underneath.

We matched the `a2o-labs/zipsr-adamw` maintainer's **vanilla GPT-2 124M WSD (`1-sqrt → 0.0`)** Colab A100-80GB reference protocol across every modelling and evaluation detail:

- **Architecture & initialisation:** Vanilla GPT-2 124M (`12` layers, `12` heads, `D = 768`, `d_head = 64`, `MLP = 3072`, `seq_len = 1024`, `148` parameter tensors), tied `lm_head = wte`, learned positional embeddings `wpe`, full linear biases, Pre-LN `LayerNorm` (`eps = 1e-5`), `GeLU(approximate="tanh")`, `seed = 42`, `std = 0.02` (`0.02 / sqrt(24)` on residual `c_proj.weight`), and `vocab_size = 50,257` stored in `128`-aligned `vocab_padded = 50,304` (`393 × 128`).
- **Strict padding & FP32-embedding invariants:** `ag.linear_cross_entropy(..., valid_vocab=50257, chunk_size=32768)` masks out rows `50257..50303` inside the kernel so `d_wte[50257:] == 0.0` identically on every step; we explicitly verified `wte_live_bf16_pad_max_abs = 0.0` and `wte_fp32_master_pad_max_abs = 0.0` at step `3,400`, step `4,000`, and final checkpoint export. With `emb_state_fp32 = True`, shallow FP32 master views of `wte.weight` and `wpe.weight` (`0 B` extra VRAM) route directly into both `raw` evaluation and `HostPolyakEMA` / `EDM2 Power EMA`, matching `Emb32` semantics without rounding embeddings down to BF16.
- **Optimiser & WSD schedule:** `524,288 tok/step` for `4,000` steps (`2,097,152,000` tokens = `2.10B`), `lr = 6e-4`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `wd = 0.1` (`ndim ≥ 2`), `grad_clip = 1.0`, `cautious_2d_only = True`, and exact WSD `1-sqrt → 0.0` (`200` linear warmup / `3,200` stable plateau `s = 201..3400` / `600` decay `s = 3401..4000`).
- **Exact data & evaluation parity:** `kjj0/fineweb10B-gpt2` training shards `000001..000021` (single epoch, ending cleanly inside shard `20` at token offset `97,152,000`), validation shard `000000` (`640 × 16 × 1024 = 10,485,760` tokens for full evaluations at `s = 3400` and `s = 4000`), and an independent pure-PTX **exact IEEE-754 FP32 MATH SDPA** evaluator (zero TF32) scoring all **`5,153`** `EleutherAI/lambada_openai` examples (`lambada_max_batched_diff ≤ 9.5e-7`, `0` non-finite logits) plus **`wikitext-103-raw-v1`** validation (`249,749` tokens; `248,832` scored in `243` non-overlapping `1,024`-token blocks).

Beneath that identical protocol, **nothing in the runtime is shared**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Stack Layer</th>
      <th>A100 Reference<br><span class="th-unit"><code>a2o-labs/zipsr-adamw</code></span></th>
      <th>Independent B200 Run<br><span class="th-unit">Sleek <code>0.2.1</code> &middot; <code>torch_loaded=false</code></span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>Hardware</strong></td>
      <td>NVIDIA A100-80GB (Colab)</td>
      <td>Modal NVIDIA B200 (<code>sm_100</code>, <code>178.36 GiB</code>, CUDA <code>13.5</code>)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Compiler</strong></td>
      <td>PyTorch + Triton + Inductor</td>
      <td><strong>Zero PyTorch, zero Triton</strong> &middot; Sleek <code>@kernel</code> + pure PTX (<code>sm_100f</code>/<code>sm_100a</code>)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Attention</strong></td>
      <td>PyTorch SDPA + cuBLAS</td>
      <td>Blackwell <code>tcgen05</code> FA4 (<code>d=64</code>) + 2-CTA Split-K BF16 GEMMs</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>SR &amp; PRNG</strong></td>
      <td>Triton SW SR + <code>Philox-7</code></td>
      <td>Hardware <code>cvt.rs</code> + per-lane <code>lowbias32</code> &amp; PCG-LCG</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Cautious</strong></td>
      <td>Per-block-128 (<code>128 / act_c</code> per block)</td>
      <td>2-pass per-tensor (<code>cautious_mode=&quot;per_tensor&quot;</code>)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Batching</strong></td>
      <td><code>BS=64 &times; 8</code> micro-steps (<code>524,288</code> tok)</td>
      <td><code>BS=128 &times; 4</code> micro-steps in <strong>1 CUDAGraph</strong> (<code>2,156</code> nodes, <code>99.4%</code> PDL)</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Averaging</strong></td>
      <td><code>HostPolyakEMA</code> (<code>300</code>-step window)</td>
      <td>Async Copy-Engine <code>HostPolyakEMA</code> (<code>300</code> snaps, <code>every=2</code>) + <code>EDM2</code> (<code>&sigma;=0.10</code>)</td>
    </tr>
  </tbody>
</table>
</div>

When an algorithm reproduces its convergence signature across two completely disjoint software stacks — different PRNG bijections, hardware versus software stochastic rounding, per-tensor versus per-block Cautious scaling, different micro-batch accumulation trees, and a zero-PyTorch autograd engine — you know the effect belongs to the **maths**, not to a lucky kernel artifact.

---

## 2. Why ZipSR-AdamW Works So Well: Full Parity Results & Annealing Trajectory {#parity-and-annealing}

The headline result is an unambiguous endorsement of **ZipSR-AdamW**: across `4,000` steps and **`2.10 billion` tokens** on a completely independent Blackwell stack, 4-bit preconditioner-space stochastic rounding trained with **zero divergence, zero NaN/Inf logits, and `619.1 MiB` total optimiser state** across the entire 124M model (including full FP32 `wte`/`wpe` master weights and FP32 moments for embeddings alongside `1.0625 B/param` 4-bit moments for every 2D matrix).

Better still, the exact mechanism reported by the `a2o-labs` team on A100 — raw ZipSR matching their cross-stack Colab A100 PyTorch FP32 AdamW baseline on language-modelling loss with a slight LAMBADA perplexity gap, followed by `HostPolyakEMA` (at **`0 B` extra GPU VRAM**) closing that gap **past** FP32 AdamW and surviving a BF16-2D cast with exact zero degradation — reproduced cleanly on B200:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Run &amp; Checkpoint<br><span class="th-unit">Step <code>4,000</code> &middot; <code>2.10B</code> tok</span></th>
      <th class="num">FineWeb<br><span class="th-unit">val nat</span></th>
      <th class="num">LAMBADA<br><span class="th-unit">PPL &darr; (hits)</span></th>
      <th class="num">WT-103<br><span class="th-unit">PPL &darr;</span></th>
      <th class="num">Speed<br><span class="th-unit">k tok/s</span></th>
      <th class="num">Modal Cost<sup>&ddagger;</sup><br><span class="th-unit">USD &darr; (2.10B tok)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>A100 FP32 AdamW</strong><br><span class="cmp-note">cross-stack PyTorch ref &middot; <code>29.33 GiB</code></span></td>
      <td class="num">3.5221</td>
      <td class="num">115.23<br><span class="cmp-note">1,213 hits (23.54%)</span></td>
      <td class="num">51.28</td>
      <td class="num">199.4<br><span class="cmp-note">2.92 hr</span></td>
      <td class="num cell-warn-1">$7.86<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">train only</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>A100 ZipSR <code>raw</code></strong><br><span class="cmp-note">Triton+Philox &middot; <code>25.73 GiB</code></span></td>
      <td class="num cell-good-3">3.5157<br><span class="cmp-note">&minus;0.0064</span></td>
      <td class="num cell-warn-1">116.69<br><span class="cmp-note">1,186 hits (23.02%)</span></td>
      <td class="num cell-good-3">50.22<br><span class="cmp-note">&minus;1.06</span></td>
      <td class="num">206.7<br><span class="cmp-note">2.82 hr</span></td>
      <td class="num cell-warn-1">$7.58<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:96.4%;"></span></div><span class="cmp-note">train only</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>A100 ZipSR + Polyak</strong><br><span class="cmp-note">FP32 eval &middot; <code>300</code>-step win</span></td>
      <td class="num">3.5241<br><span class="cmp-note">+0.0084</span></td>
      <td class="num cell-good-3"><strong>113.94</strong><br><span class="cmp-note">1,229 hits (23.85%)</span></td>
      <td class="num cell-good-2">51.05<br><span class="cmp-note">&minus;0.23</span></td>
      <td class="num">206.7 / 177.0<sup>&sect;</sup><br><span class="cmp-note">trunk / decay</span></td>
      <td class="num cell-warn-1">$7.58+<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:96.4%;"></span></div><span class="cmp-note">+ evals</span></td>
    </tr>
    <tr>
      <td class="nowrap">A100 ZipSR + Polyak<br><span class="cmp-note">2D weights cast BF16</span></td>
      <td class="num">3.5241<br><span class="cmp-note">0.0000 &Delta;</span></td>
      <td class="num cell-good-3">114.09<br><span class="cmp-note">1,228 hits (23.83%)</span></td>
      <td class="num cell-good-2">51.05<br><span class="cmp-note">51.0508</span></td>
      <td class="num">206.7 / 177.0<sup>&sect;</sup></td>
      <td class="num"><span class="cmp-note">same run</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 Sleek ZipSR <code>raw</code></strong><br><span class="cmp-note">HW <code>cvt.rs</code> + <code>lowbias32</code></span></td>
      <td class="num cell-good-1">3.5253</td>
      <td class="num">116.11<br><span class="cmp-note">1,180 hits (22.90%)</span></td>
      <td class="num">52.52</td>
      <td class="num cell-good-3"><strong>941.2</strong><br><span class="cmp-note">4.55&times;</span></td>
      <td class="num cell-good-3"><strong>$4.64</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:59.0%;"></span></div><span class="cmp-note">&minus;39% train</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 Sleek + Polyak</strong><br><span class="cmp-note">FP32 eval &middot; <code>0 B</code> GPU VRAM</span></td>
      <td class="num">3.5340<br><span class="cmp-note">+0.0087</span></td>
      <td class="num cell-good-2"><strong>115.20</strong><br><span class="cmp-note">1,211 hits (+31)</span></td>
      <td class="num">53.30</td>
      <td class="num cell-good-3">934.2<br><span class="cmp-note">40.4 min</span></td>
      <td class="num cell-good-3"><strong>$5.05</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:64.2%;"></span></div><span class="cmp-note">&minus;33% all-in</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>B200 Sleek + Polyak</strong><br><span class="cmp-note">2D weights cast BF16</span></td>
      <td class="num">3.5340<br><span class="cmp-note">0.0000 &Delta;</span></td>
      <td class="num cell-good-3"><strong>115.10</strong><br><span class="cmp-note">1,210 hits (23.48%)</span></td>
      <td class="num">53.30</td>
      <td class="num cell-good-3">934.2</td>
      <td class="num"><span class="cmp-note">same run</span></td>
    </tr>
    <tr>
      <td class="nowrap">B200 Sleek + EDM2<br><span class="cmp-note"><code>&sigma;=0.10</code> &middot; FP32 / BF16-2D</span></td>
      <td class="num cell-good-1">3.5256<br><span class="cmp-note">+0.0003</span></td>
      <td class="num cell-warn-1">116.43 / 116.50<br><span class="cmp-note">1,189 / 1,187 hits</span></td>
      <td class="num">52.56</td>
      <td class="num cell-good-3">934.2</td>
      <td class="num"><span class="cmp-note">same run</span></td>
    </tr>
  </tbody>
</table>
</div>

*<sup>&ddagger;</sup>Fair Modal cost normalisation:* Using Modal's published per-second serverless rates (**A100-80GB `$0.000747/s` ≈ `$2.69/hr`**; **B200 `$0.002081/s` ≈ `$7.49/hr`**), the A100 reference column reflects **pure training compute only** at trunk speed (`2,097,152,000 tok / tok_s` = `10,517 s` for FP32 AdamW → `$7.86`; `10,146 s` for ZipSR → `$7.58`, *before* eval passes, checkpoints, or container warm-up — noting the FP32 and A100 ZipSR rows are `a2o-labs`'s cross-stack Colab A100-80GB PyTorch runs rather than Modal). On the exact same basis, Sleek on Modal B200 spent `2,231 s` (`37.2 min`) in pure training compute (**`$4.64`**, **`38.8%` cheaper** than Modal A100 ZipSR and **`41.0%` cheaper** than Modal A100 FP32), and **`$5.05` all-in** (`2,427 s` = `40.4 min` billed wall time *including* all `17` exact evals, `5` atomic checkpoints, and container startup — still **`33.4%` cheaper** than A100's training-only floor). Mini-bars in the Modal Cost column are strictly linear (`$7.86 = 100%`; shorter is cheaper). On A100-80GB, `bf16_sr_noeco` saved `3.62 GiB` over FP32 AdamW (`25.73` vs. `29.33 GiB` at `BS = 64×8`); on B200, Sleek used `52.96 GiB` total accounted memory at `BS = 128×4` (and `27.37 GiB` at `BS = 64×8` in our calibration pass, still sustaining `888k–904k tok/s`).

*<sup>&sect;</sup>A100 Polyak decay throughput:* On `zipsr-adamw v0.2.8.1`, the `3,400`-step A100 trunk ran at `206.7k tok/s`, whilst the `600`-step Polyak decay arm ran at `177.0k tok/s` because `v0.2.8.1`'s `polyak_window` re-summed all `300` snapshots on CPU (`$7.77` blended train-only on Modal A100; conservatively kept at best-case `$7.58+` above since `a2o-labs` has since upgraded `main` to `O(N)` incremental averaging + weighted SWA).

### 2.1 Four Concrete Confirmations

1. **Raw ZipSR-AdamW is rock-solid at 2.1B tokens on hardware `cvt.rs` + `lowbias32`:** Our independent B200 raw checkpoint landed at **`116.11`** LAMBADA PPL — edging the A100 Triton + Philox raw run (`116.69`, `1,186` hits) by `-0.58` PPL — with `0` non-finite steps or logits across the entire 4,000-step trajectory.
2. **`HostPolyakEMA` reproduces the exact LAMBADA-vs-FineWeb signature at `0 B` GPU VRAM:** Averaging `300` snapshots across the 600-step cooldown (`update_every = 2`, transferred asynchronously via `sleek.cuda.memcpy_batch` on a non-blocking Copy Engine stream while the next step executes) dropped LAMBADA PPL from `116.11` to **`115.20`** (FP32) and **`115.10`** (BF16-2D), adding **`+31` exact LAMBADA hits** (`1,180 → 1,211`) and overtaking the cross-stack A100 FP32 AdamW baseline (`115.23`). Remarkably, the FineWeb validation loss trade was almost identical across stacks: **`+0.0087` nat** on B200 (`3.5253 → 3.5340`) versus **`+0.0084` nat** on A100 (`3.5157 → 3.5241`).
3. **BF16-2D deployment cast holds with exact zero-degradation symmetry:** Casting the averaged 2D weight matrices back to BF16 (keeping embeddings and norms in FP32) preserved FineWeb val loss to four decimal places (`3.5340` vs. `3.5340` on B200; **`3.5241` vs. `3.5241`** on A100), preserved WT-103 (`53.30` on B200; **`51.05` / `51.0508`** on A100), and actually ticked B200 LAMBADA slightly lower (`115.10` vs. `115.20`, `1,210` hits), mirroring A100's `114.09` vs. `113.94` (`1,228` vs. `1,229` hits).
4. **Why `HostPolyakEMA` beats `EDM2 Power EMA` on LAMBADA:** `EDM2 Power EMA` (`sigma_rel = 0.10`, heavy recency weighting) tracked the final raw iterate almost verbatim on both stacks — preserving FineWeb (`3.5256`, `+0.0003` nat) and WT-103 (`52.56`), yet leaving LAMBADA unimproved at `116.43`. Equal-weight arithmetic Polyak averaging over the full 600-step decay tail suppresses late-stage BF16-SR jitter far more aggressively, which shows up directly in the step-by-step cooldown curve below.

### 2.2 Cooldown Trajectory (`s = 3,400 → 4,000`)

Evaluating every `100` steps across the `1-sqrt → 0.0` decay phase reveals *why* `HostPolyakEMA` pairs so well with stochastic rounding. Whereas the raw weights bounce on LAMBADA (`153.39 → 127.98 → 134.33 → 133.66 → 115.20 → 116.11`) as individual BF16-SR draws perturb tail-token probabilities, `HostPolyakEMA` descends **monotonically at every single checkpoint** and crosses cleanly beneath the A100 FP32 AdamW reference (`115.23`):

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel cooldown trajectory from step 3,400 to 4,000 on Modal B200: left panel shows noisy raw BF16-SR LAMBADA perplexity bouncing while HostPolyakEMA descends monotonically from 139.13 down to 115.20 and 115.10 BF16-2D, crossing below the cross-stack FP32 AdamW reference at 115.23; right panel shows FineWeb validation loss converging tightly with the +0.0087 nat Polyak trade-off">
      <svg viewBox="0 0 920 316" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
        <text x="62" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">LAMBADA Perplexity Across WSD Cooldown</text>
        <text x="62" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">5,153 EXACT FP32 ITEMS · RAW BOUNCES · POLYAK MONOTONIC</text>
        <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">FineWeb Validation Loss Across Cooldown</text>
        <text x="516" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">1-SQRT DECAY TO 0.0 · +0.0087 NAT LATE POLYAK TRADE-OFF</text>
        <rect x="62" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="62" y1="102" x2="422" y2="102" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="150" x2="422" y2="150" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="62" y1="198" x2="422" y2="198" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="54" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">170</text>
        <text x="54" y="105" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">155</text>
        <text x="54" y="153" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">140</text>
        <text x="54" y="201" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">125</text>
        <text x="54" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">110</text>
        <text x="62" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,400</text>
        <text x="122" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,500</text>
        <text x="182" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,600</text>
        <text x="242" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,700</text>
        <text x="302" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,800</text>
        <text x="362" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,900</text>
        <text x="422" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">4,000</text>
        <text x="242" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">WSD cooldown step</text>
        <line x1="62" y1="229.3" x2="422" y2="229.3" stroke="var(--color-ink-slate)" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="68" y="224" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6">A100 FP32 ref (115.23)</text>
        <polyline points="62.0,73.5 122.0,107.1 182.0,188.5 242.0,168.2 302.0,170.3 362.0,229.3 422.0,226.5" stroke="var(--color-warn)" stroke-width="1.9" stroke-dasharray="5 3" stroke-linejoin="round"/>
        <circle cx="62.0" cy="73.5" r="2.8" fill="var(--color-warn)"/>
        <circle cx="122.0" cy="107.1" r="2.8" fill="var(--color-warn)"/>
        <circle cx="182.0" cy="188.5" r="2.8" fill="var(--color-warn)"/>
        <circle cx="242.0" cy="168.2" r="2.8" fill="var(--color-warn)"/>
        <circle cx="302.0" cy="170.3" r="2.8" fill="var(--color-warn)"/>
        <circle cx="362.0" cy="229.3" r="2.8" fill="var(--color-warn)"/>
        <circle cx="422.0" cy="226.5" r="2.8" fill="var(--color-warn)"/>
        <polyline points="122.0,152.8 182.0,199.2 242.0,216.0 302.0,220.5 362.0,226.0 422.0,229.4" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round"/>
        <circle cx="122.0" cy="152.8" r="3.1" fill="var(--color-ok)"/>
        <circle cx="182.0" cy="199.2" r="3.1" fill="var(--color-ok)"/>
        <circle cx="242.0" cy="216.0" r="3.1" fill="var(--color-ok)"/>
        <circle cx="302.0" cy="220.5" r="3.1" fill="var(--color-ok)"/>
        <circle cx="362.0" cy="226.0" r="3.1" fill="var(--color-ok)"/>
        <circle cx="422.0" cy="229.7" r="3.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
        <rect x="148" y="62" width="142" height="32" fill="var(--color-warn-tint)" stroke="var(--color-warn)" stroke-width="0.9"/>
        <text x="219" y="75" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">RAW SR JITTER</text>
        <text x="219" y="87" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">127.98 &rarr; 134.33 bounce</text>
        <line x1="226" y1="94" x2="241" y2="162" stroke="var(--color-warn)" stroke-width="0.9" stroke-dasharray="2 2"/>
        <rect x="246" y="108" width="170" height="32" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
        <text x="331" y="121" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">POLYAK BF16-2D: 115.10</text>
        <text x="331" y="133" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0 B GPU VRAM &middot; beats FP32</text>
        <line x1="404" y1="140" x2="421" y2="224" stroke="var(--color-ok)" stroke-width="0.9" stroke-dasharray="2 2"/>
        <rect x="516" y="54" width="360" height="192" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
        <line x1="516" y1="92.4" x2="876" y2="92.4" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="130.8" x2="876" y2="130.8" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="169.2" x2="876" y2="169.2" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="516" y1="207.6" x2="876" y2="207.6" stroke="var(--color-border)" stroke-width="0.8"/>
        <text x="508" y="58" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.66</text>
        <text x="508" y="95" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.63</text>
        <text x="508" y="134" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.60</text>
        <text x="508" y="172" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.57</text>
        <text x="508" y="211" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.54</text>
        <text x="508" y="249" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">3.51</text>
        <text x="516" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,400</text>
        <text x="576" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,500</text>
        <text x="636" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,600</text>
        <text x="696" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,700</text>
        <text x="756" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,800</text>
        <text x="816" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">3,900</text>
        <text x="876" y="261" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">4,000</text>
        <text x="696" y="276" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">WSD cooldown step</text>
        <line x1="516" y1="230.5" x2="876" y2="230.5" stroke="var(--color-ink-slate)" stroke-width="1.2" stroke-dasharray="4 3"/>
        <text x="522" y="241" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6">A100 FP32 ref (3.5221)</text>
        <polyline points="516.0,65.2 576.0,110.2 636.0,140.7 696.0,165.9 756.0,184.9 816.0,200.9 876.0,226.4" stroke="var(--color-warn)" stroke-width="1.9" stroke-dasharray="5 3" stroke-linejoin="round"/>
        <circle cx="516.0" cy="65.2" r="2.8" fill="var(--color-warn)"/>
        <circle cx="576.0" cy="110.2" r="2.8" fill="var(--color-warn)"/>
        <circle cx="636.0" cy="140.7" r="2.8" fill="var(--color-warn)"/>
        <circle cx="696.0" cy="165.9" r="2.8" fill="var(--color-warn)"/>
        <circle cx="756.0" cy="184.9" r="2.8" fill="var(--color-warn)"/>
        <circle cx="816.0" cy="200.9" r="2.8" fill="var(--color-warn)"/>
        <circle cx="876.0" cy="226.4" r="2.8" fill="var(--color-warn)"/>
        <polyline points="576.0,142.6 636.0,164.2 696.0,177.1 756.0,186.3 816.0,193.1 876.0,215.3" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round"/>
        <circle cx="576.0" cy="142.6" r="3.1" fill="var(--color-ok)"/>
        <circle cx="636.0" cy="164.2" r="3.1" fill="var(--color-ok)"/>
        <circle cx="696.0" cy="177.1" r="3.1" fill="var(--color-ok)"/>
        <circle cx="756.0" cy="186.3" r="3.1" fill="var(--color-ok)"/>
        <circle cx="816.0" cy="193.1" r="3.1" fill="var(--color-ok)"/>
        <circle cx="876.0" cy="215.3" r="3.4" fill="var(--color-ok)"/>
        <rect x="674" y="72" width="190" height="34" fill="var(--color-surface-elevated)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
        <text x="769" y="86" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">SAME TRADE-OFF ON BOTH STACKS</text>
        <text x="769" y="99" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">B200 +0.0087 vs. A100 +0.0084 nat</text>
        <line x1="62" y1="290" x2="876" y2="290" stroke="var(--color-border)" stroke-width="0.8"/>
        <line x1="66" y1="304" x2="90" y2="304" stroke="var(--color-warn)" stroke-width="2" stroke-dasharray="5 3"/>
        <text x="96" y="307" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9">B200 Sleek ZipSR raw (BF16-SR)</text>
        <line x1="306" y1="304" x2="330" y2="304" stroke="var(--color-ok)" stroke-width="2.3"/>
        <text x="336" y="307" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9">B200 HostPolyakEMA (300-snap, 0 B GPU)</text>
        <line x1="594" y1="304" x2="618" y2="304" stroke="var(--color-ink-slate)" stroke-width="1.4" stroke-dasharray="4 3"/>
        <text x="624" y="307" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9">Cross-stack A100 FP32 AdamW ref</text>
      </svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Exact B200 cooldown trajectories plotted from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_modal_gpt2_124m_wsd_4k_b200.json"><code>results_modal_gpt2_124m_wsd_4k_b200.json</code></a>. Left: equal-weight <code>HostPolyakEMA</code> eliminates raw BF16-SR's late-stage LAMBADA jitter, descending monotonically beneath the cross-stack A100 FP32 baseline (<code>115.23</code>). Right: FineWeb val loss shows the same <code>+0.0087</code> nat full-window Polyak trade-off seen on A100 (<code>+0.0084</code> nat).</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Step<br><span class="th-unit">WSD decay</span></th>
      <th class="num">Raw FineWeb<br><span class="th-unit">nat</span></th>
      <th class="num">Polyak FineWeb<br><span class="th-unit">nat (FP32)</span></th>
      <th class="num">Raw LAMBADA<br><span class="th-unit">PPL (hits)</span></th>
      <th class="num">Polyak LAMBADA<br><span class="th-unit">PPL (hits)</span></th>
      <th class="num">EDM2 LAMBADA<br><span class="th-unit">PPL (hits)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>3,400</strong><sup>&dagger;</sup><br><span class="cmp-note">plateau end</span></td>
      <td class="num">3.6513</td>
      <td class="num">&mdash;</td>
      <td class="num">163.91<span class="cmp-note">(1,061)</span></td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">3,500</td>
      <td class="num">3.6161</td>
      <td class="num cell-good-1">3.5908</td>
      <td class="num">153.39<span class="cmp-note">(1,083)</span></td>
      <td class="num cell-good-2">139.13<span class="cmp-note">(1,121)</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">3,600</td>
      <td class="num">3.5922</td>
      <td class="num cell-good-1">3.5739</td>
      <td class="num">127.98<span class="cmp-note">(1,190)</span></td>
      <td class="num cell-good-2">124.62<span class="cmp-note">(1,176)</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">3,700</td>
      <td class="num">3.5726</td>
      <td class="num cell-good-1">3.5638</td>
      <td class="num cell-warn-1">134.33<span class="cmp-note">(1,156)</span></td>
      <td class="num cell-good-2">119.37<span class="cmp-note">(1,204)</span></td>
      <td class="num">123.76<span class="cmp-note">(1,203)</span></td>
    </tr>
    <tr>
      <td class="nowrap">3,800</td>
      <td class="num">3.5578</td>
      <td class="num">3.5567</td>
      <td class="num cell-warn-1">133.66<span class="cmp-note">(1,132)</span></td>
      <td class="num cell-good-2">117.97<span class="cmp-note">(1,203)</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">3,900</td>
      <td class="num">3.5453</td>
      <td class="num">3.5513</td>
      <td class="num cell-good-2">115.20<span class="cmp-note">(1,189)</span></td>
      <td class="num cell-good-2">116.24<span class="cmp-note">(1,206)</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>4,000</strong><sup>&dagger;</sup><br><span class="cmp-note">FP32 / BF16-2D</span></td>
      <td class="num cell-good-1">3.5253</td>
      <td class="num">3.5340<span class="cmp-note">BF16-2D: 3.5340</span></td>
      <td class="num">116.11<span class="cmp-note">(1,180)</span></td>
      <td class="num cell-good-3">115.20 (1,211)<span class="cmp-note">BF16-2D: <strong>115.10</strong> (1,210)</span></td>
      <td class="num">116.43 (1,189)<span class="cmp-note">BF16-2D: 116.50 (1,187)</span></td>
    </tr>
  </tbody>
</table>
</div>

*<sup>†</sup>Steps `3,400` and `4,000` evaluate the full `640 × 16 × 1024` (`10.49M`-token) FineWeb validation set plus WikiText-103; intermediate steps `3,500..3,900` evaluate `128 × 16 × 1024` (`2.10M` tokens) plus full `5,153`-item LAMBADA.*

### 2.3 Honest Scientific Notes & A Credit-Saving Tip From `a2o-labs`

Good empirical work reports the small offsets alongside the wins:

- **Cross-stack baseline & single-seed offset (`+0.0096` nat FineWeb, `+2.30` WT-103):** Note explicitly that the FP32 AdamW reference (`3.5221` FineWeb, `115.23` LAMBADA, `51.28` WT-103) is `a2o-labs`'s Colab A100 PyTorch run (cross-stack), rather than a same-stack B200 Sleek FP32 run. At `s = 4000`, all four of our B200 ZipSR endpoints sit at a nearly constant `+0.0096` nat FineWeb (`3.5253` vs. `3.5157`) and `+2.30` WikiText-103 (`52.52` vs. `50.22`) offset above the A100 ZipSR runs, whilst edging A100 on raw LAMBADA (`116.11` vs. `116.69`). Across two completely disjoint stacks, four concrete implementation differences naturally span a ~`0.01` nat single-seed envelope: (1) **2-pass per-tensor Cautious** (`cautious_mode="per_tensor"`) in our Sleek run versus `a2o-labs`'s **per-block-128 Cautious** (`128 / act_c` inside each 128-element block), (2) **`lowbias32` vs. `Philox-7`** PRNG streams and hardware `cvt.rs` vs. Triton software SR over `4,000` steps, (3) **`BS = 128×4` vs. `BS = 64×8`** micro-batch reduction trees, and (4) subtle numerical differences across our custom B200 `tcgen05` FA4 `d=64`, `gelu_tanh`, and `add_layernorm_bwd` kernels.
- **Skipping tail-only Kahan saved ~16% of Modal spend — and what's next for the `+0.0085` FineWeb trade-off:** Before launching our B200 run, the `a2o-labs` maintainer shared their A100 tail-only Kahan result: hot-swapping to `bf16_int8_kahan` for the final `600` decay steps achieved their best raw FineWeb (`3.5151`) and WT-103 (`50.14`), yet barely budged LAMBADA (`116.64` vs. `116.69` raw; `114.02` vs. `113.94` with Polyak). Acting on that finding let us skip the redundant 600-step Kahan branch cleanly — saving roughly `16%` (`~$0.85`) of our B200 budget. Meanwhile, seeing the exact same `+0.0084`/`+0.0087` nat FineWeb trade-off from full-window `HostPolyakEMA` across both stacks motivated `a2o-labs` to land `O(N)` incremental `polyak_window` + weighted SWA on `main` (restricting averaging to the lower-LR back half of decay); thanks to our persisted step-`3,400` plateau checkpoint on Modal Volume, testing Tail-50% low-LR SWA on B200 is a single `$0.85` fork away.

---

## 3. Why Sleek Is Built for Fast, Low-Cost Architecture & Optimiser Research {#sleek-research-velocity}

Validating a `2.10B`-token pretraining recipe used to mean booking a multi-GPU node or waiting nearly three hours on a single A100-80GB (`2.82 hours` of pure training compute at `206.7k tok/s`, or **`$7.58`** on Modal A100-80GB at `$2.69/hr` *before* evals and checkpoints; **`$7.86`** for FP32 AdamW). Even though a Modal B200 costs **`2.79×` more per second** than a Modal A100-80GB (`$7.49/hr` vs. `$2.69/hr`), Sleek sustains **`4.55×` higher throughput** (`941.2k` vs. `206.7k tok/s`). That flips the economics decisively: **`$4.64`** for pure training compute (**`38.8%` cheaper** than Modal A100 ZipSR, **`41.0%` cheaper** than Modal A100 FP32), and **`$5.05` all-in** across `40.4 minutes` of Modal wall time including all `17` exact evaluation passes, `5` atomic checkpoints, and container startup (**`33.4%` cheaper** than A100's training-only floor) — bringing the entire end-to-end research loop (calibration, kernel profiling, four-arm Blackwell ablation, and full `2.10B`-token pretraining) to **`$5.75` total**.

<div class="bench-panel bench-panel-wide" aria-label="Linear-scale GPT-2 124M pretraining throughput and Modal serverless cost per 2.10B-token run across A100-80GB and B200">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>Sleek Modal B200 v2</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>Sleek B200 v1 / R&amp;D ledger</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-warn"></span><span>A100-80GB ZipSR ref</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>A100-80GB FP32 baseline</span></span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">GPT-2 124M Throughput</div>
        <span class="visual-scale-note">524k tok/step &middot; higher is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">A100 FP32 AdamW <span class="bar-sub">(fused)</span></span><span class="bar-val">199.4k tok/s</span></div>
        <div class="bar-track" role="img" aria-label="A100 FP32 AdamW: 199.4 thousand tokens per second"><span class="bar-fill bar-fill-muted" style="width: 19.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">A100 ZipSR <span class="bar-sub">(Triton + Philox)</span></span><span class="bar-val bar-val-warn">206.7k tok/s</span></div>
        <div class="bar-track" role="img" aria-label="A100 ZipSR Triton: 206.7 thousand tokens per second"><span class="bar-fill bar-fill-warn" style="width: 20.6%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">B200 Sleek <code>v1</code> <span class="bar-sub">(BF16, pre-opt)</span></span><span class="bar-val">925.8k tok/s <span class="bar-mult bar-mult-ok">4.48&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 Sleek v1 BF16: 925.8 thousand tokens per second"><span class="bar-fill bar-fill-mid" style="width: 92.1%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>B200 Sleek <code>v2</code> Steady</strong> <span class="bar-sub">(40-min trunk)</span></span><span class="bar-val bar-val-ok">941.2k tok/s <span class="bar-mult bar-mult-ok">4.55&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 Sleek v2 steady 40-minute trunk: 941.2 thousand tokens per second, 4.55 times A100 ZipSR"><span class="bar-fill bar-fill-ok" style="width: 93.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>B200 Sleek <code>v2</code> Peak</strong> <span class="bar-sub">(<code>pers1</code> / <code>pers0</code>)</span></span><span class="bar-val bar-val-ok">1,004.8k tok/s <span class="bar-mult bar-mult-ok">4.86&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 Sleek v2 peak: 1004.8 thousand tokens per second, 4.86 times A100 ZipSR"><span class="bar-fill bar-fill-ok" style="width: 100%;"></span></div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Modal Cost</div>
        <span class="visual-scale-note">2.10B tok &middot; lower is cheaper</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">Modal A100-80GB FP32 <span class="bar-sub">(train only)</span></span><span class="bar-val">$7.86</span></div>
        <div class="bar-track" role="img" aria-label="Modal A100-80GB FP32 AdamW training compute: 7.86 dollars"><span class="bar-fill bar-fill-muted" style="width: 100%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">Modal A100-80GB ZipSR <span class="bar-sub">(train only)</span></span><span class="bar-val bar-val-warn">$7.58</span></div>
        <div class="bar-track" role="img" aria-label="Modal A100-80GB ZipSR training compute: 7.58 dollars"><span class="bar-fill bar-fill-warn" style="width: 96.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">Modal B200 Sleek <span class="bar-sub">(5-run R&amp;D + 4k)</span></span><span class="bar-val">$5.75 <span class="bar-mult bar-mult-ok">&minus;24%</span></span></div>
        <div class="bar-track" role="img" aria-label="Modal B200 Sleek entire 5-run R&D ledger plus full 4000-step pretraining: 5.75 dollars, 24 percent cheaper than A100 train-only"><span class="bar-fill bar-fill-mid" style="width: 73.2%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>Modal B200 Sleek <code>v2</code></strong> <span class="bar-sub">(all-in, 17 evals)</span></span><span class="bar-val bar-val-ok">$5.05 <span class="bar-mult bar-mult-ok">&minus;33%</span></span></div>
        <div class="bar-track" role="img" aria-label="Modal B200 Sleek v2 all-in billed: 5.05 dollars, 33 percent cheaper than A100 train-only"><span class="bar-fill bar-fill-ok" style="width: 64.2%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>Modal B200 Sleek <code>v2</code></strong> <span class="bar-sub">(train compute)</span></span><span class="bar-val bar-val-ok">$4.64 <span class="bar-mult bar-mult-ok">&minus;39%</span></span></div>
        <div class="bar-track" role="img" aria-label="Modal B200 Sleek v2 pure training compute: 4.64 dollars, 39 percent cheaper than A100 train-only"><span class="bar-fill bar-fill-ok" style="width: 59.0%;"></span></div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Exact linear scales.</strong> Left: throughput across A100 and B200 (peak B200 from isolated <code>v2</code> CUDA-Graph profile <code>521.76–523.17 ms/step</code>; 40-min trunk averaged <code>557.03 ms/step</code> / <code>941.2k tok/s</code> under sustained thermal clocks). Right: Modal serverless cost per <code>2.10B</code>-token run at <code>$0.000747/s</code> (A100-80GB) vs. <code>$0.002081/s</code> (B200); A100 bars exclude evals and checkpoints, whilst B200 shows both pure training compute (<code>$4.64</code>) and full billed wall time (<code>$5.05</code>).</p>
</div>

Five architectural choices in Sleek turn cloud B200 time into pure training throughput instead of compiler warm-up and boilerplate overhead:

- **Air-gapped CPU precompilation (`0` cloud `ptxas` calls):** Every CUBIN (`35` files) and AOT host shim (`13` `.so` files) — including all `10` `sm_100a` ZipSR kernels (`max_stack_bytes = 0`) and all `7` exact FP32 evaluation kernels (`0 B` spills) — compiles locally on CPU in **`38.65 s`** into a **`0.33 MiB`** cache tarball. The Modal B200 container starts air-gapped with `air_gapped_ptxas_calls = 0` and `air_gapped_version_probes = 0`, never burning B200 seconds on JIT compilation.
- **Single-CUDAGraph `micro_steps = 4` (`99.4%` PDL):** All four forward/backward micro-steps, fused gradient accumulation, multi-tensor gradient clipping, ZipSR-AdamW step, and accumulator zeroing capture into **one single `CUDAGraph`** of **`2,156` nodes** (`2,150` kernel + `6` memset) with **`2,144` hardware PDL edges (`99.4%`)** and **`0 B`** of graph private pool memory.
- **Static-slab activation packing (`56.7%` VRAM saved):** Lifetime-aware arena packing compresses peak activation storage from **`118.33 GiB`** naive down to **`51.19 GiB`** (`52.96 GiB` total accounted footprint including weights, gradients, accumulators, and `619.1 MiB` of ZipSR state). At `BS = 64×8`, total accounted VRAM drops to **`27.37 GiB`** whilst still running at `888k–904k tok/s` — leaving generous headroom on B200 or fitting inside a single 32 GB consumer Blackwell card.
- **Nine-second exact evaluation suite:** Each full validation checkpoint — `10.49M` FineWeb tokens (`3.61 s`, `160` CUDA-Graph launches), `5,153` exact FP32 MATH SDPA LAMBADA items (`2.91–2.92 s`), and `248,832` exact FP32 WikiText-103 tokens (`1.81 s`) — finishes in **`8.99–9.06 s`** end to end, so dense cooldown tracking costs pennies.
- **Atomic Modal Volume checkpoints:** Persisting the step-`3,400` plateau checkpoint (`sleek-gpt2-124m-wsd-out:/r110_b200_bf16_4k`) means any follow-up cooldown experiment (alternative LR schedules, weighted/tail SWA, or Kahan tails) replays only the final `600` steps for **`~$0.85`**.

### 3.1 Transparent Modal B200 R&D Cost Ledger

Every single B200 second spent calibrating, profiling (including one failed `nsys` container attempt), optimising, and pretraining GPT-2 124M is accounted for in our local budget ledger and tracked JSON receipts under [`zipsr-adamw/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw) ([`results_modal_gpt2_124m_wsd_4k_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_modal_gpt2_124m_wsd_4k_b200.json), [`results_b200_calibration_r110.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_calibration_r110.json), [`results_b200_kernel_profile_r110.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_kernel_profile_r110.json), [`results_b200_kernel_profile_r110_v2.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_kernel_profile_r110_v2.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Modal B200 Run<br><span class="th-unit"><code>$0.002081/s</code> (&approx; <code>$7.49/hr</code>)</span></th>
      <th>Status</th>
      <th class="num">Worker<br><span class="th-unit">s</span></th>
      <th class="num">Modal Wall<br><span class="th-unit">s</span></th>
      <th class="num">Est. Cost<br><span class="th-unit">USD</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>gpt2_124m_b200_calibrate</code><br><span class="cmp-note"><code>bf16</code> + <code>mxfp8</code> &times; 3 shapes + eval</span></td>
      <td class="cell-good-2">ok</td>
      <td class="num">115.4</td>
      <td class="num">154.7</td>
      <td class="num">$0.3219</td>
    </tr>
    <tr>
      <td class="nowrap"><code>gpt2_124m_b200_nsys_profile</code><br><span class="cmp-note">failed <code>nsys</code> container setup</span></td>
      <td class="cell-bad-1">failed</td>
      <td class="num">0.0</td>
      <td class="num">87.8</td>
      <td class="num">$0.1828</td>
    </tr>
    <tr>
      <td class="nowrap"><code>gpt2_124m_b200_kernel_profile</code> (<code>v1</code>)<br><span class="cmp-note">per-kernel profile: <code>bf16</code> &amp; <code>mxfp8</code></span></td>
      <td class="cell-good-2">ok</td>
      <td class="num">19.7</td>
      <td class="num">35.8</td>
      <td class="num">$0.0746</td>
    </tr>
    <tr>
      <td class="nowrap"><code>gpt2_124m_b200_kernel_profile</code> (<code>v2</code>)<br><span class="cmp-note">4-arm ablation: <code>pers</code> &times; <code>nd</code> &times; <code>cg2</code></span></td>
      <td class="cell-good-2">ok</td>
      <td class="num">35.9</td>
      <td class="num">57.6</td>
      <td class="num">$0.1199</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>gpt2_124m_wsd_4k</code></strong><br><span class="cmp-note"><code>4,000</code> steps (<code>2.10B</code> tok) + 17 evals</span></td>
      <td class="cell-good-3">ok</td>
      <td class="num">2,407.4</td>
      <td class="num">2,426.7</td>
      <td class="num cell-good-2">$5.0501</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Total GPT-2 124M R&amp;D + Pretraining</strong><br><span class="cmp-note">5 B200 invocations &middot; <code>46.0 min</code> billed</span></td>
      <td class="cell-good-3"><strong>4/5 ok</strong></td>
      <td class="num"><strong>2,578.4</strong></td>
      <td class="num"><strong>2,762.7</strong></td>
      <td class="num cell-good-3"><strong>$5.7493</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## 4. Showcase: Core Sleek Blackwell Stack Improvements Born From This Run {#sleek-blackwell-improvements}

Nothing sharpens a compiler and kernel library faster than profiling a real end-to-end training step on live silicon. Our `$0.07` `v1` per-kernel B200 profile immediately exposed where `566.29 ms/step` (`925.8k tok/s`) was actually going — and drove four core Blackwell upgrades in Sleek that cut **`-43.1 to -44.5 ms/step`** and pushed single-B200 GPT-2 124M past **one million tokens per second (`1,002.1k–1,004.8k tok/s`)**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Kernel / Bucket<br><span class="th-unit"><code>128&times;4</code> B200 &middot; 4 micro-steps</span></th>
      <th class="num">Baseline<br><span class="th-unit">v1 BF16 &middot; ms/step</span></th>
      <th class="num">Deterministic<br><span class="th-unit">v2 pers1 &middot; ms/step</span></th>
      <th class="num">TMA Atomic<br><span class="th-unit">v2 nd1 &middot; ms/step</span></th>
      <th class="num">Gain vs. Base<br><span class="th-unit">ms &middot; speedup</span></th>
      <th class="num">Measured B200<br>Efficiency</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>add_layernorm_bwd</code></strong><br><span class="cmp-note">96 calls &middot; <code>g128v4 &rarr; g96v4</code></span></td>
      <td class="num cell-warn-2">44.35</td>
      <td class="num cell-good-3">19.08<br><span class="cmp-note">18.92 (<code>pers0</code>)</span></td>
      <td class="num cell-good-3">19.04</td>
      <td class="num cell-good-3">&minus;25.3 / &minus;25.4 ms<br><span class="cmp-note"><strong>2.32&ndash;2.34&times;</strong></span></td>
      <td class="num cell-good-3">5.11 TB/s<br><span class="cmp-note">up from 2.18</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>FA4 <code>d=64</code> <code>bwd_main</code></strong><br><span class="cmp-note">48 calls &middot; <code>persistent=True</code></span></td>
      <td class="num cell-warn-1">77.40</td>
      <td class="num cell-good-2">67.57<br><span class="cmp-note">100% det.</span></td>
      <td class="num cell-good-3">64.30<br><span class="cmp-note">TMA atomic <code>dQ</code></span></td>
      <td class="num cell-good-2">&minus;9.83 / &minus;13.10 ms<br><span class="cmp-note">1.15&ndash;1.20&times;</span></td>
      <td class="num cell-good-2">O(1) divmod<br><span class="cmp-note">+ 99.4% PDL</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Core BF16 GEMMs</strong><br><span class="cmp-note">592 calls &middot; 2-CTA Split-K <code>dW</code></span></td>
      <td class="num">230.35</td>
      <td class="num cell-good-2">217.67</td>
      <td class="num cell-good-2">216.68</td>
      <td class="num cell-good-2">&minus;12.67 ms<br><span class="cmp-note">1.06&times;</span></td>
      <td class="num cell-good-2">1,441&ndash;1,516 TF/s<br><span class="cmp-note">64&ndash;67% MFU</span></td>
    </tr>
    <tr>
      <td class="nowrap">Linear Cross-Entropy<br><span class="cmp-note"><code>V=50,304</code> &middot; <code>chunk_xent_bwd_ip</code></span></td>
      <td class="num">83.09</td>
      <td class="num">82.74</td>
      <td class="num">83.61</td>
      <td class="num">&minus;0.34 ms</td>
      <td class="num cell-good-2">6.46 TB/s<br><span class="cmp-note"><code>LDG/STG.256</code></span></td>
    </tr>
    <tr>
      <td class="nowrap">GeLU-tanh (fwd + bwd)<br><span class="cmp-note">96 calls &middot; <code>FFMA2</code>/<code>FMUL2</code></span></td>
      <td class="num">28.38</td>
      <td class="num">28.33</td>
      <td class="num">28.25</td>
      <td class="num">&minus;0.05 ms</td>
      <td class="num cell-good-1">99.91% exact<br><span class="cmp-note">0 spurious NaN</span></td>
    </tr>
    <tr>
      <td class="nowrap">QKV / O Transpose<br><span class="cmp-note">192 calls &middot; 256-bit <code>v8</code></span></td>
      <td class="num">23.71</td>
      <td class="num">23.96</td>
      <td class="num">23.94</td>
      <td class="num">+0.24 ms</td>
      <td class="num cell-good-3">6.61 TB/s<br><span class="cmp-note">83% HBM3e</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>dBias</code> <code>colsum_part</code><br><span class="cmp-note">192 calls &middot; <code>L2::256B</code></span></td>
      <td class="num">18.23</td>
      <td class="num">18.32</td>
      <td class="num">18.32</td>
      <td class="num">+0.08 ms</td>
      <td class="num cell-good-1">4.91 TB/s<br><span class="cmp-note">at <code>N=3072</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Full CUDAGraph Step</strong><br><span class="cmp-note"><code>2,156</code> nodes &middot; <code>2,144</code> PDL</span></td>
      <td class="num"><strong>566.29</strong><br><span class="cmp-note">925.8k tok/s</span></td>
      <td class="num cell-good-3"><strong>523.17</strong><br><span class="cmp-note"><strong>1,002.1k tok/s</strong></span></td>
      <td class="num cell-good-3"><strong>521.88</strong><br><span class="cmp-note"><strong>1,004.6k tok/s</strong></span></td>
      <td class="num cell-good-3"><strong>&minus;43.1 / &minus;44.4 ms</strong><br><span class="cmp-note"><strong>+8.2&ndash;8.5%</strong></span></td>
      <td class="num cell-good-3"><strong>&gt; 1.00M tok/s</strong><br><span class="cmp-note">peak <code>521.76 ms</code></span></td>
    </tr>
  </tbody>
</table>
</div>

### 4.1 `add_layernorm_bwd` (`g96v4`): `2.34×` Faster (`2.18 → 5.11 TB/s`)

In `v1`, fused `add_layernorm_bwd` (`g128v4`, `256` threads/CTA) was our #2 single kernel at **`44.35 ms/step`** (`462.0 µs/call`, `2.18 TB/s`). At `D = 768`, assigning `128` lanes per row left `25%` of every row idle (`6` active warps/CTA, `12` active warps/SM across 2 CTAs/SM), falling below B200's ~`35 KB/SM` Little's Law in-flight memory floor whilst stalling on CTA-wide barriers.

Our new **`g96v4`** mode maps `96` lanes × `8` elements = **`768`** exactly (`0%` idle lanes), scales to **`576` threads/CTA** (`6` rows/CTA = **`3.0×` active warps/SM**, `36` warps/SM), hoists `dh_in` loads ahead of the reduction to clear the Little's Law latency floor, and synchronises each 96-thread row group independently with hardware named barriers (`BAR.SYNC.DEFER_BLOCKING`) — all inside **`.maxnreg 56` / `0 B` stack spills**. Per-call latency collapsed from `462.0 µs` to **`197.0 µs`** (**`2.34×` faster**, **`5.11 TB/s`**, saving **`-25.4 ms/step`**).

### 4.2 FA4 `d=64` BWD (`persistent=True`), Native PDL & the 2-CTA `SW64` Fix

Enabling persistent work-stealing in our `tcgen05` FA4 `d = 64` backward kernel with O(1) Granlund–Montgomery integer division (zero `MUFU.RCP` tile indexing) and native PDL (`2,144 / 2,156` = `99.4%` graph edges) cut `bwd_main` from `77.40 ms` (`v1`) / `76.88 ms` (`v2 non-persistent`) to **`67.57 ms`** (100% deterministic, used in our 4k run) and **`64.30 ms`** with hardware TMA atomic `dQ` (`nondet_dq = True`).

Whilst building the four-arm ablation, we also caught and fixed a silent `IS_2CTA d = 64` V-descriptor stride bug in our `tcgen05` ring emitter (`v_k_desc_stride = 2 * min(BD // CTA_GROUP, 64)` — `64` for `SW64` atoms vs. hardcoded `128` for `SW128`). Once verified exact (`loss_s1 = 10.978409` matching 1-CTA bit-for-bit on step 1), live B200 measurement settled the architecture trade-off cleanly: at `T = 1024` causal, 2-CTA FA4 forward regressed from `30.48 ms` to **`38.84 ms`** (`+4.52 ms/step` slower overall, `526.40 ms` vs. `521.88 ms`) because doubling Q-tile height to `256` rows forces roughly `+20%` more masked diagonal triangle work on short sequences. Letting live silicon arbitrate saved us from shipping a theoretical "optimisation" that actually hurt `T = 1024`.

### 4.3 Wave-Optimal 2-CTA Split-K `dW` & 256-Bit Blackwell PTX Across 19 Kernels

Across our Blackwell training stack, two lower-level passes lifted baseline utilisation close to hardware limits:

- **2-CTA Split-K BF16 `dW`:** Tailored split factors across GPT-2's rectangular `dW` shapes (`768×3072×131072` and `2304×768×131072`) sustained **`1,441–1,516 TFLOP/s`** (`64%–67%` of B200's `2,250 TFLOP/s` BF16 peak), pulling total Core BF16 GEMM time down from `230.35 ms` to **`217.67 ms/step`**.
- **256-bit `LDG.256`/`STG.256` + `.L2::256B` across 19 pure-PTX kernels:** Upgrading our datacentre `sm_100+` emitters to `v8.b32` 256-bit loads/stores pushed `chunk_xent_bwd_ip` to **`6.46 TB/s`**, `qkv_split_transpose` to **`6.61 TB/s`**, and `colsum_part` to **`4.91 TB/s`**. In parallel, rewriting `gelu_tanh` with paired `FFMA2`/`FMUL2` SIMD fixed a deferred `dy` load stall and verified **`99.91%` BF16 bit-exactness** across all `65,536` possible BF16 inputs with an explicit `0 × inf` guard (`0` spurious NaNs).

### 4.4 Exact `Trainer.plan_memory()` & Why BF16 Beats MXFP8 at `D = 768`

To size `BS = 128×4` without trial-and-error OOMs, we added `Trainer.plan_memory()` (`plan_step_gpu_slabs`), which simulates static lifetime packing purely on CPU before allocating a single GPU byte (`51.19 GiB` slab / `52.96 GiB` total accounted vs. `118.33 GiB` naive).

We also profiled an **`mxfp8_hybrid`** arm (middle 8 blocks `2..9` in MXFP8 with fused `add_layer_norm → MX8` and `gelu_tanh → MX8`, keeping embeddings, first/last 2 blocks, attention, and LM head in BF16) head-to-head against pure BF16 on the exact same B200. The `v1` kernel profile exposed a crisp architectural break-even:

- **Total step time:** `559.18 ms` (`mxfp8_hybrid`) vs. `566.29 ms` (`bf16`) — only a **`-7.11 ms` (`+1.3%`)** net delta.
- **Why:** Moving 8 blocks to `tcgen05` MXFP8 saved **`-43.20 ms/step`** in Tensor Core GEMMs (`230.35 → 187.15 ms`), yet narrow `K = 768` paid **`+42.37 ms/step`** across `104` `1c_mxfp8_quant` calls per micro-step — cancelling `98%` of the Tensor Core win!

That measurement explains quantitatively why **pure BF16 is the right choice at 124M (`D = 768`)** — zero extra quantisation noise and faster once `v2` lands — whereas MXFP8's `O(M·N·K)` compute gain pulls decisively ahead of `O(M·K)` quantisation traffic once hidden width reaches `D ≥ 2048`.

---

## 5. Source Code, Raw JSON Receipts & Reproducing This Run {#source-code-and-reproduce}

Every training script, pure-PTX evaluator, asynchronous host averager, profiler, and raw hardware receipt is public and zero-PyTorch:

- **Core Sleek compiler & Blackwell runtime:** [`github.com/ologan/sleek`](https://github.com/ologan/sleek) (`pip install ologan-sleek`)
- **ZipSR-AdamW experiment directory:** [`github.com/ologan/sleek-experiments/tree/main/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw)
- **Model, runner, exact FP32 eval & `HostPolyakEMA`:** [`gpt2_124m_sleek.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/gpt2_124m_sleek.py) &middot; [`run_modal_gpt2_124m_wsd_4k.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_modal_gpt2_124m_wsd_4k.py) &middot; [`eval_gpt2_124m_exact.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/eval_gpt2_124m_exact.py) &middot; [`host_polyak_ema.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/host_polyak_ema.py) &middot; [`profile_modal_b200_nsys.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/profile_modal_b200_nsys.py)
- **Raw verified B200 receipts:** [`results_modal_gpt2_124m_wsd_4k_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_modal_gpt2_124m_wsd_4k_b200.json) &middot; [`results_vs_official_027_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_modal_b200.json) &middot; [`results_b200_calibration_r110.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_calibration_r110.json) &middot; [`results_b200_kernel_profile_r110.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_kernel_profile_r110.json) &middot; [`results_b200_kernel_profile_r110_v2.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_b200_kernel_profile_r110_v2.json)
- **ZipSR-AdamW paper & reference implementation (Lngel Kyo / A2O Labs):** [arXiv:2612.32866](https://arxiv.org/abs/2612.32866) &middot; [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)
- **ZIP-SR / ZE-EDEN foundational paper (Li et al. / Nubank):** [arXiv:2610.12444](https://arxiv.org/abs/2610.12444) &middot; [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)

```bash
# 1. Precompile sm_100f/sm_100a CUBINs + FP32 eval on CPU ($0.00, 39 s):
SLEEK_DSL_BLOCK=torch python run_modal_gpt2_124m_wsd_4k.py \
  --build-only --arms bf16 --batch-size 128 --micro-steps 4 --attn-bwd-persistent

# 2. Run 4,000-step (2.10B-tok) WSD + exact evals on Modal B200 (~$5.05):
python run_modal_gpt2_124m_wsd_4k.py \
  --gpu B200 --arms bf16 --batch-size 128 --micro-steps 4 \
  --attn-bwd-persistent --no-kahan-branch --max-steps 4000 --max-usd 6.00
```
