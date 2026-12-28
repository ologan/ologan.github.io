---
title: "Looped H-Net Smol: 2-D Adaptive Byte-Level Compute on Blackwell (v3 Strictly Causal Draft)"
slug: "looped-hnet-smol-draft"
date: 2026-12-23T19:05:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Strictly causal v3 empirical study uniting H-Net Dynamic Chunking (spatial byte compression) with a weight-tied Looped SmolLM3 core (recurrent depth) on zero-PyTorch NVIDIA Blackwell — transparent v1/v2 causality erratum, 1.65x RTX 5070 Ti & 1.24x B200 kernel optimization ladder, 3-seed rtx_20m wins, full 5 MB enwik8, byte-matched OOD depth contrast, and 200M-byte 60M B200 scaling diagnosing H-Net's Residual-Bypass Trap."
displayTags: ["blackwell", "hnet", "looped-transformers", "byte-level", "cuda-graphs", "modal"]
---
**What happens when you nest a weight-tied Looped Transformer inside a tokeniser-free Hierarchical Network (H-Net) — and then enforce a bit-exact `0.000e+00` causality audit at 200M-byte B200 scale? Weight-tied looping delivers `2.4×–2.8×` parameter compression (`-1.0 GiB` VRAM, `0.00%` overflow) for free, beating `26.2M` `V=16,384` BPE at `28.7M` bytes (`1.9510` vs. `1.9715 BPB`), crushing character perturbations (`-0.721 BPB`), and winning byte-matched algorithmic OOD (`9.7%` vs. `6.4%` EM). Yet at `200M` bytes on NVIDIA B200, BOTH dense and looped H-Nets trail BPE (`1.62` vs. `1.28 BPB`) with flat `r_test = 1..12` — isolating H-Net's 4+4 outer Mamba-2 residual skip (`core/total = 1.4%–2.5%`) as the structural bottleneck limiting both core capacity and recurrent depth.**

This unlisted working draft is our **Round 109 v3 strictly causal consolidation** of **Looped H-Net Smol**, built cleanly in zero-PyTorch **Sleek** (`ologan-sleek`, `SLEEK_DSL_BLOCK=torch`) across desktop **RTX 5070 Ti** (`sm_120a`), cloud **NVIDIA B200** (`sm_100`), and cloud **NVIDIA B300** (`sm_103`). Every table below is generated programmatically from raw JSON receipts via [`render_tables.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/render_tables.py) (`--check` verified), and all code, kernels, tests, and receipts live publicly in [`ologan/sleek-experiments/looped-hnet-smol`](https://github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol) alongside [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/REPORT.md).

<div class="callout">
  <p><strong>Transparent Audit Erratum (Superseding our earlier v1/v2 <code>entropy_coupled</code> claims):</strong> During our pre-publication audit of Rounds 104–107, we caught a <strong>non-causal future-information leak</strong> inside <code>entropy_coupled</code> (v1) and <code>entropy_coupled_v2</code> (v2): both computed chunk length <code>chunk_ends[j] - chunk_starts[j]</code> (and sequence-wide <code>&mu;_b, &sigma;_b</code> in v2), leaking the exact distance to the <em>next</em> byte boundary <code>chunk_ends[j]</code> into positions <code>t &lt; chunk_ends[j]</code>. Because that leak inflated v2's headline numbers (<code>1.8009</code> B200, <code>1.8327</code> <code>enwik8</code>, <code>-0.192 BPB</code> <code>r=1&rarr;4</code>), we quarantined all legacy modes behind <code>allow_noncausal_legacy=True</code>, enforced a bit-exact prefix-perturbation causality gate (<code>max_prefix_diff == 0.000e+00</code>, cross-doc <code>== 0.000e+00</code>) on every run, expanded the corpus to <code>300 MB</code> with LR-matched <code>V=16,384</code> BPE and full <code>5.0 MB</code> <code>enwik8</code> splits, and re-ran the entire campaign below cleanly from scratch.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.65&times; / 1.24&times;</div>
    <div class="metric-label">Blackwell kernel speedup<br><code>22.13 ms</code> 5070 Ti &middot; <code>27.43 ms</code> B200 <code>BS=16</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">1.9510 BPB</div>
    <div class="metric-label">3-seed <code>rtx_20m</code> winner (<code>11.25M</code>)<br>Beats <code>26.2M</code> BPE (<code>1.9715</code>) &middot; ties <code>26.7M</code> H-Net</div>
  </div>
  <div class="metric">
    <div class="metric-val">2.78&times; Fewer</div>
    <div class="metric-label">200M-B B200 param compression<br><code>32.3M</code> ties <code>89.7M</code> H-Net (<code>1.629</code> vs <code>1.623</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">0.000e+00</div>
    <div class="metric-label">Prefix-leak &amp; 3-way parity<br><code>14/14</code> decode &middot; <code>ptxas=0</code> &middot; <code>torch=False</code></div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; kernel optimisation ladder, strictly causal depth shootout, 3-seed <code>rtx_20m</code> &amp; full <code>5.0 MB</code> <code>enwik8</code>, byte-matched algorithmic OOD depth contrast, 200M-byte B200 scaling, and 3-way Blackwell systems co-design:</p>
  <ol>
    <li><a href="#blackwell-opt-ladder">1. Pre-Modal Blackwell optimisation ladder (RTX 5070 Ti &amp; B200 Gate 1)</a></li>
    <li><a href="#causal-depth-shootout">2. Strictly causal depth shootout &amp; the Residual-Bypass Trap (<code>exp2_v3</code>)</a></li>
    <li><a href="#rtx-factorial-and-enwik8">3. 3-seed multi-domain factorial (<code>exp1a_v3</code>) &amp; full <code>5.0 MB</code> <code>enwik8</code> (<code>exp1b_v3</code>)</a></li>
    <li><a href="#algorithmic-ood-v3">4. Byte-matched algorithmic OOD: why skip-free looped BPE scales with <code>r</code> whilst H-Net stays flat</a></li>
    <li><a href="#b200-200m-crossover">5. 200M-byte B200 scaling (<code>b200_60m</code>): looping is free, but the outer byte skip bottlenecks both H-Nets</a></li>
    <li><a href="#systems-codesign">6. Flat depth-1 <code>IF + WHILE</code> 3-way bit-exact decode &amp; 3B VRAM collapse</a></li>
    <li><a href="#source-code-and-receipts">7. Source code, programmatic table verifier &amp; reproduction commands</a></li>
  </ol>
</nav>

---

## 1. Pre-Modal Blackwell Optimisation Ladder (RTX 5070 Ti & B200 Gate 1) {#blackwell-opt-ladder}

Before running any long cloud training, `nsys` and `ncu` profiling identified every major bottleneck in the byte-level Mamba-2 + Looped SmolLM3 graph. We fixed them as generic Blackwell primitives in core **Sleek** (`dev`) and vectorized PDL Mamba-2 v3 ops in `hnet-repro/`:

- **Coalesced Split-T fused `causal_conv1d`** (`7.92×–11.32×`, `700.9–750.7 GB/s`, clearing Round 107's `85.5%` L2-bound `dw` bottleneck)
- **Warp-per-row SM-scaled `rmsnorm` + PDL** (`3.64×–9.33×`, `822.5 GB/s`) and **2-launch fused PDL MT grad-clip** (`4.40×`, `751.3 GB/s`, down from `~285` launches)
- **Zero-copy `reshape` / `stop_gradient`** (`-201` to `-242` graph nodes), **`act_grad_dtype="bfloat16"`**, and safe native-PDL edges (`547–591` edges)
- **`m_cap_ratio = 1.25`** static chunk headroom (`t_pad = ceil(T/128)*128` attention backward scratch fix verified on `T=432` and `T=576`) and **`sm_100f` 2-CTA `tcgen05` MXFP8 byte projections** (`0`-bit graph parity).

<div class="bench-panel bench-panel-wide" aria-label="RTX 5070 Ti and Modal B200 BS=16 step-time optimization ladder">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Optimised Looped H-Net v3 (<code>bf16_actgrad</code> / <code>mxfp8</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>Intermediate optimisation steps</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Unoptimised baseline / BPE reference</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">RTX 5070 Ti <code>rtx_20m</code> Step Time (<code>BS=8</code>)</div>
        <span class="visual-scale-note">0&ndash;37 ms &middot; lower is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">R107 baseline <span class="bar-sub">(pre-conv1d/norm/v3)</span></span><span class="bar-val">36.52 ms</span></div>
        <div class="bar-track" role="img" aria-label="R107 baseline 36.52 ms"><span class="bar-fill bar-fill-muted" style="width: 98.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>v3_base</code> <span class="bar-sub">(fp32 act_grad)</span></span><span class="bar-val">30.12 ms</span></div>
        <div class="bar-track" role="img" aria-label="v3_base 30.12 ms"><span class="bar-fill bar-fill-muted-2" style="width: 81.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>+bf16_actgrad</code> <span class="bar-sub">(-53 MiB slab)</span></span><span class="bar-val">25.47 ms <span class="bar-mult bar-mult-ok">1.43&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="bf16_actgrad 25.47 ms"><span class="bar-fill bar-fill-mid" style="width: 68.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>+mcap125</code> <span class="bar-sub">(-108 MiB slab)</span></span><span class="bar-val">24.50 ms <span class="bar-mult bar-mult-ok">1.49&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="mcap125 24.50 ms"><span class="bar-fill bar-fill-mid" style="width: 66.2%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>+mxfp8_byte</code></strong> <span class="bar-sub">(0.370 MB/s)</span></span><span class="bar-val bar-val-ok">22.13 ms <span class="bar-mult bar-mult-ok">1.65&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="mxfp8_byte 22.13 ms, 1.65 times faster than R107"><span class="bar-fill bar-fill-ok" style="width: 59.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bpe_v16384_opt</code> <span class="bar-sub">(ref &middot; 0.655 MB/s)</span></span><span class="bar-val">12.82 ms</span></div>
        <div class="bar-track" role="img" aria-label="bpe_smol_v16384_opt 12.82 ms"><span class="bar-fill bar-fill-muted" style="width: 34.6%;"></span></div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Modal B200 <code>b200_60m</code> Step Time (<code>BS=16</code>)</div>
        <span class="visual-scale-note">0&ndash;35 ms &middot; lower is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>base</code> <span class="bar-sub">(5,038 MiB slab &middot; 0.96 MB/s)</span></span><span class="bar-val">34.11 ms</span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 base 34.11 ms"><span class="bar-fill bar-fill-muted-2" style="width: 97.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>+bf16_actgrad</code> <span class="bar-sub">(-216 MiB &middot; 1.12 MB/s)</span></span><span class="bar-val">29.29 ms <span class="bar-mult bar-mult-ok">-14.1%</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 bf16_actgrad 29.29 ms"><span class="bar-fill bar-fill-mid" style="width: 83.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>+l2_persist</code> <span class="bar-sub">(streaming regresses!)</span></span><span class="bar-val">29.54 ms</span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 l2_persist 29.54 ms"><span class="bar-fill bar-fill-muted" style="width: 84.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>+mcap125</code> <span class="bar-sub">(-638 MiB &middot; 1.16 MB/s)</span></span><span class="bar-val">28.33 ms <span class="bar-mult bar-mult-ok">-16.9%</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 mcap125 28.33 ms"><span class="bar-fill bar-fill-mid" style="width: 80.9%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>+mxfp8_byte</code></strong> <span class="bar-sub">(2-CTA tcgen05 &middot; 1.19 MB/s)</span></span><span class="bar-val bar-val-ok">27.43 ms <span class="bar-mult bar-mult-ok">1.24&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 mxfp8_byte_proj 27.43 ms"><span class="bar-fill bar-fill-ok" style="width: 78.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bpe_v16384</code> <span class="bar-sub">(ref &middot; 2.76 MB/s)</span></span><span class="bar-val">11.36 ms</span></div>
        <div class="bar-track" role="img" aria-label="B200 BS16 bpe_smol_v16384 11.36 ms"><span class="bar-fill bar-fill-muted" style="width: 32.5%;"></span></div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Exact zero-based linear scales.</strong> Left: exclusive RTX 5070 Ti (<code>exp5_v3_hw_profile_rtx5070ti.json</code>). Right: air-gapped Modal B200 Gate 1 (<code>modal_b200_r109_gate1_opt.json</code>, <code>$0.0824</code>, <code>14/14</code> <code>0</code>-bit graph parity, <code>ptxas=0</code>, <code>torch=False</code>). Note: <code>l2_persist_window(..., miss_prop="streaming")</code> regressed slightly on hybrid models (<code>+0.12 ms</code> at <code>BS=4</code>, <code>+0.25 ms</code> at <code>BS=16</code>) by evicting reused byte-stage activations, so it was turned off for training runs. Separately, Blackwell CLC GEMMs won <code>6/6</code> shapes at <code>BS=16</code> (<code>1.020&times;</code> aggregate, up to <code>1,519.2 TFLOPS</code>).</p>
</div>

---

## 2. Strictly Causal Depth Shootout & the Residual-Bypass Trap (`exp2_v3`) {#causal-depth-shootout}

With the future-`chunk_ends` leak removed and verified by our bit-exact prefix-perturbation guard (`max_prefix_diff == 0.0e+00` across all 8 arms), we compared four strictly causal depth families — `fixed`, `random_depth`, `ouro_deep_sup` (`two_step` and `full`), and `causal_pchunk_depth` — plus two direct attacks on the outer byte skip (`15%` skip dropout and `0.5×` static skip attenuation) over `2,500` steps (`11.25M` `looped_hnet1_smol`, `r_train = 4`; [`exp2_v3_causal_depth_shootout.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp2_v3_causal_depth_shootout.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Strictly Causal Arm<br><span class="th-unit"><code>11.25M</code> &middot; <code>2,500</code> steps &middot; <code>r_train=4</code></span></th>
      <th>Depth Mode</th>
      <th class="num"><code>mixed_val</code><br><span class="th-unit">BPB</span></th>
      <th class="num"><code>F_s0</code></th>
      <th class="num">Ovf<br><span class="th-unit">% full</span></th>
      <th class="num"><code>core/tot</code><br><span class="th-unit">s50 &rarr; end</span></th>
      <th class="num">Contraction<br><span class="th-unit">d4 / d1</span></th>
      <th class="num"><code>r=1 / r=4 / r=12</code><br><span class="th-unit">BPB</span></th>
      <th class="num">Prefix<br>Diff</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>random_depth_reslr025</code></strong><br><span class="cmp-note">v3 winner &middot; zero extra FLOPs</span></td>
      <td class="nowrap"><code>random_depth</code></td>
      <td class="num cell-good-3">2.0121</td>
      <td class="num cell-good-2">0.1659</td>
      <td class="num cell-good-2">0.88</td>
      <td class="num">13.3% &rarr; 1.36%</td>
      <td class="num cell-good-2">0.141</td>
      <td class="num">2.0122 / 2.0121 / 2.0126</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>ouro_ds_twostep_reslr025</code></td>
      <td class="nowrap"><code>ouro_ds (2-step)</code></td>
      <td class="num cell-good-2">2.0148</td>
      <td class="num cell-good-3">0.1670</td>
      <td class="num cell-good-3">0.00</td>
      <td class="num">22.4% &rarr; 1.90%</td>
      <td class="num">0.266</td>
      <td class="num">2.0148 / 2.0148 / 2.0148</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>fixed_r4_base</code></td>
      <td class="nowrap"><code>fixed</code></td>
      <td class="num cell-good-1">2.0161</td>
      <td class="num">0.1688</td>
      <td class="num cell-good-3">0.00</td>
      <td class="num">13.9% &rarr; 2.03%</td>
      <td class="num">0.648</td>
      <td class="num">2.0168 / 2.0161 / 2.0163</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>causal_pchunk_reslr025</code></td>
      <td class="nowrap"><code>causal_pchunk</code></td>
      <td class="num">2.0174</td>
      <td class="num">0.1679</td>
      <td class="num cell-good-2">0.10</td>
      <td class="num">13.4% &rarr; 1.52%</td>
      <td class="num">0.213</td>
      <td class="num">2.0180 / 2.0174 / 2.0174</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>ouro_ds_full_reslr025</code></td>
      <td class="nowrap"><code>ouro_ds (full)</code></td>
      <td class="num">2.0174</td>
      <td class="num">0.1685</td>
      <td class="num cell-good-2">0.10</td>
      <td class="num">15.5% &rarr; 2.08%</td>
      <td class="num">0.484</td>
      <td class="num">2.0174 / 2.0174 / 2.0174</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>random_depth_skipdrop15</code></td>
      <td class="nowrap"><code>random_depth</code></td>
      <td class="num cell-warn-1">2.0227</td>
      <td class="num">0.1653</td>
      <td class="num cell-good-2">0.10</td>
      <td class="num">13.0% &rarr; 3.51%</td>
      <td class="num">0.048</td>
      <td class="num">2.0233 / 2.0227 / 2.0245</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>ouro_ds_twostep_skipdrop15</code></td>
      <td class="nowrap"><code>ouro_ds (2-step)</code></td>
      <td class="num cell-warn-1">2.0289</td>
      <td class="num">0.1689</td>
      <td class="num">0.58</td>
      <td class="num">15.8% &rarr; 2.85%</td>
      <td class="num">0.047</td>
      <td class="num">2.0301 / 2.0289 / 2.0295</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
    <tr>
      <td class="nowrap"><code>causal_pchunk_skip050</code></td>
      <td class="nowrap"><code>causal_pchunk</code></td>
      <td class="num cell-bad-1">2.0355</td>
      <td class="num">0.1650</td>
      <td class="num cell-good-3">0.00</td>
      <td class="num">12.3% &rarr; 2.49%</td>
      <td class="num">0.391</td>
      <td class="num">2.0362 / 2.0355 / 2.0355</td>
      <td class="num cell-good-3">0.0</td>
    </tr>
  </tbody>
</table>
</div>

**Key diagnosis:** Every single strictly causal depth mechanism converges to near-exact target chunk rate (`F = 0.165–0.169`, `0.00%–0.88%` overflow) with `random_depth_reslr025` winning overall (`2.0121 BPB`, zero extra FLOPs). Yet **none** reproduces v2's artificial `-0.192 BPB` `r=1 → 4` drop: across all 8 strictly causal arms, `|BPB(r=4) - BPB(r=1)| <= 0.0014` as `core/total` gradient share decays from `13%–22%` down to `1.36%–3.51%`. Even directly dropping `15%` of byte-skip channels or halving skip gain only raises `core/total` to `2.5%–3.5%` whilst degrading final BPB (`+0.011` to `+0.018`).

---

## 3. 3-Seed Multi-Domain Factorial (`exp1a_v3`) & Full `5.0 MB` `enwik8` (`exp1b_v3`) {#rtx-factorial-and-enwik8}

Putting our strictly causal v3 winner (`random_depth` + `injection=none` + `core_lr_scale=2.0` + `residual_proj_lr_scale=0.25` + `ratio_loss_weight=0.50`, `split_dt_proj=True`, `reset_ssd_on_doc=True`, `act_grad_dtype="bfloat16"`) head-to-head against LR-matched **`V = 16,384` `bpe_smol`** (including `bpe_smol_lr2x`) across **3 seeds × 3,500 steps (`28.7M` bytes/run)** ([`exp1a_v3_factorial.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1a_v3_factorial.json)) and the **full canonical `5,000,000`-byte `enwik8` val/test splits** ([`exp1b_v3_enwik8.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1b_v3_enwik8.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Strictly Causal Variant<br><span class="th-unit"><code>rtx_20m</code> &middot; <code>3,500</code> steps</span></th>
      <th class="num">Unique<br>Params</th>
      <th class="num"><code>mixed_val</code><br>3-Seed<br><span class="th-unit">BPB (&plusmn;sd)</span></th>
      <th class="num">FineWeb<br><span class="th-unit">BPB</span></th>
      <th class="num">Code<br><span class="th-unit">BPB</span></th>
      <th class="num">SpongeBob /<br>UTF-8<br><span class="th-unit">&Delta; BPB</span></th>
      <th class="num">Full 5 MB<br><code>enwik8</code> Test<br><span class="th-unit">BPB</span></th>
      <th class="num"><code>enwik8</code><br>Step<br><span class="th-unit">ms (solo)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>bpe_smol</code><br><span class="cmp-note"><code>V=16,384</code> (mixed) / <code>4,096</code> (<code>enwik8</code>)</span></td>
      <td class="num">26.22M<br><span class="cmp-note">19.93M wiki</span></td>
      <td class="num">1.9715 &plusmn; 0.0075</td>
      <td class="num">2.1472</td>
      <td class="num cell-good-3">1.4878</td>
      <td class="num cell-bad-1">+3.977 / +1.836</td>
      <td class="num cell-good-2">1.8698</td>
      <td class="num cell-good-2">14.97</td>
    </tr>
    <tr>
      <td class="nowrap"><code>bpe_smol_lr2x</code><br><span class="cmp-note">2&times; LR control</span></td>
      <td class="num">26.22M<br><span class="cmp-note">19.93M wiki</span></td>
      <td class="num">1.9937 &plusmn; 0.0024</td>
      <td class="num">2.1665</td>
      <td class="num">1.5101</td>
      <td class="num cell-bad-1">+3.931 / +1.851</td>
      <td class="num">1.8867</td>
      <td class="num cell-good-2">14.91</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_bpe_smol</code><br><span class="cmp-note">0+4&times;2+0 &middot; full BPTT</span></td>
      <td class="num">17.31M<br><span class="cmp-note">11.02M wiki</span></td>
      <td class="num">1.9945 &plusmn; 0.0046</td>
      <td class="num">2.1629</td>
      <td class="num">1.5179</td>
      <td class="num cell-bad-1">+3.976 / +1.841</td>
      <td class="num cell-good-3">1.8410</td>
      <td class="num cell-good-3">14.82</td>
    </tr>
    <tr>
      <td class="nowrap"><code>hnet1_smol</code><br><span class="cmp-note">12L dense &middot; 0.29% / 0.12% ovf</span></td>
      <td class="num">26.73M</td>
      <td class="num cell-good-3">1.9506 &plusmn; 0.0033</td>
      <td class="num cell-good-2">2.1237</td>
      <td class="num">1.5003</td>
      <td class="num cell-good-2">+3.305 / +1.639</td>
      <td class="num">1.9328</td>
      <td class="num">22.66</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_smol_v3</code></strong><br><span class="cmp-note">0+4&times;3+0 &middot; <code>random_depth</code> &middot; 0.26% / 0.08% ovf</span></td>
      <td class="num cell-good-3">11.25M</td>
      <td class="num cell-good-3">1.9510 &plusmn; 0.0038</td>
      <td class="num cell-good-3">2.1236</td>
      <td class="num cell-good-1">1.4974</td>
      <td class="num cell-good-3">+3.256 / +1.598</td>
      <td class="num">1.9333</td>
      <td class="num">22.39</td>
    </tr>
  </tbody>
</table>
</div>

- **Multi-domain `rtx_20m` win (`28.7M` bytes):** Strictly causal **`11.25M` `looped_hnet1_smol_v3`** beats `26.22M` `V=16,384` `bpe_smol` by **`-0.0205 BPB` (`>5σ`)**, beats `bpe_smol_lr2x` by `-0.0427 BPB`, crushes SpongeBob casing (`-0.721 BPB`) and multilingual UTF-8 (`-0.238 BPB`), and **ties `2.38×`-larger `26.73M` dense `hnet1_smol`** (`1.9510` vs. `1.9506`) with `0.26%` overflow and `-266 MiB` less VRAM.
- **Honest full-`5.0 MB` `enwik8` reality check:** On single-domain Wikipedia XML scored over the full `4,999,372`-byte test split, `looped_hnet1_smol_v3` again ties `2.38×`-larger `hnet1_smol` (`1.9333` vs. `1.9328`, slightly faster at `22.39` vs. `22.66 ms/step`), whilst domain-fitted BPE (`1.8410` looped BPE / `1.8698` dense BPE) retains its clean single-domain markup advantage once the Round 107 `chunk_ends` leak is removed.

---

## 4. Byte-Matched Algorithmic OOD: Skip-Free Looped BPE Scales With `r` Whilst H-Net Stays Flat {#algorithmic-ood-v3}

Matching raw training bytes to within `0.6%` (`22.90M` bytes for byte models vs. `23.03M` bytes for BPE via `9,011` steps, with RoPE positional jitter enabled; [`exp1c_v3_algorithmic_ood.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1c_v3_algorithmic_ood.json)) produced our sharpest mechanistic contrast between H-Net and standalone looped Transformers:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Byte-Matched Arm<br><span class="th-unit"><code>~22.9M</code> raw bytes &middot; RoPE jitter</span></th>
      <th class="num">Unique<br>Params</th>
      <th class="num">ID All<br><span class="th-unit">BPB / EM</span></th>
      <th class="num"><code>char_count</code><br>ID / OOD<br><span class="th-unit">EM %</span></th>
      <th class="num"><code>var_bind</code><br>OOD<br><span class="th-unit">EM %</span></th>
      <th class="num">OOD All<br><span class="th-unit">BPB / EM</span></th>
      <th><code>r_test</code> OOD EM<br><span class="th-unit">r=1 &rarr; 4 &rarr; 12</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>hnet1_smol</code></td>
      <td class="num">19.78M</td>
      <td class="num cell-good-3">0.065 / 96.7%</td>
      <td class="num cell-good-3">92.2 / 38.0</td>
      <td class="num cell-good-3">12.5</td>
      <td class="num cell-good-3">7.036 / 12.5%</td>
      <td>&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_smol_v3</code></strong></td>
      <td class="num">19.90M</td>
      <td class="num cell-good-2">0.089 / 95.0%</td>
      <td class="num cell-good-2">84.4 / 28.7</td>
      <td class="num cell-good-1">9.4</td>
      <td class="num cell-good-2">6.581 / 9.7%</td>
      <td class="nowrap"><code>9.7% &rarr; 9.7% &rarr; 9.5%</code> <span class="cmp-note">(flat!)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_bpe_smol_v3</code></td>
      <td class="num">26.35M</td>
      <td class="num">0.509 / 86.9%</td>
      <td class="num cell-bad-1">56.2 / 23.3</td>
      <td class="num cell-good-2">11.7</td>
      <td class="num cell-good-1">5.900 / 8.9%</td>
      <td class="nowrap cell-good-3"><strong><code>7.6% &rarr; 8.9% &rarr; 10.3%</code></strong> <span class="cmp-note">(scales!)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>bpe_smol</code></td>
      <td class="num">26.22M</td>
      <td class="num">0.439 / 89.5%</td>
      <td class="num cell-bad-1">64.1 / 18.6</td>
      <td class="num cell-bad-1">7.8</td>
      <td class="num">6.076 / 6.4%</td>
      <td>&mdash;</td>
    </tr>
  </tbody>
</table>
</div>

Look at that clean controlled comparison: byte-level representations win overall (`96.7%`/`95.0%` ID and `12.5%`/`9.7%` OOD EM vs. BPE's `89.5%`/`6.4%`), **but** when sweeping test-time recurrent depth `r_test ∈ {1, 2, 4, 6, 8, 12}` on unseen lengths, **skip-free `looped_bpe_smol_v3` climbs monotonically from `7.6% → 8.9% → 10.3%` OOD EM** (dropping OOD BPB `5.862 → 5.581`), whereas **`looped_hnet1_smol_v3` remains flat (`9.7% → 9.7% → 9.5%`)**. Removing the outer byte skip restores genuine test-time depth extrapolation.

---

## 5. 200M-Byte B200 Scaling (`b200_60m`): Looping Is Free, But the Outer Skip Bottlenecks Both H-Nets {#b200-200m-crossover}

Scaling up to **`200M` training bytes per model** (`6,104` steps at `BS = 16, L = 2048` byte / `6,085` steps at `L = 576` `V=16,384` BPE, LR-matched at `1e-3`, `act_grad_dtype="bfloat16"`) inside a single air-gapped Modal B200 container (`$1.1716`, `515.7 s` worker wall, `ptxas_invocations = 0`, `torch_imported = False`, `0`-bit graph parity on all three arms; [`modal_b200_r109_v3_crossover.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b200_r109_v3_crossover.json)):

<div class="bench-panel bench-panel-wide" aria-label="NVIDIA B200 200M-byte scaling BPB and VRAM comparison">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><code>bpe_smol</code> <code>V=16,384</code> (<code>62.93M</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><code>looped_hnet1_smol_v3</code> (<code>32.29M</code>, <code>2.78&times;</code> smaller than dense H-Net)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><code>hnet1_smol</code> dense (<code>89.72M</code>)</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">B200 200M-Byte <code>mixed_val</code> BPB</div>
        <span class="visual-scale-note">0&ndash;1.70 BPB &middot; lower is better</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>bpe_smol</code></strong> <span class="bar-sub">(62.93M &middot; 13.75 ms)</span></span><span class="bar-val bar-val-ok">1.2837 BPB</span></div>
        <div class="bar-track" role="img" aria-label="bpe_smol 1.2837 BPB"><span class="bar-fill bar-fill-ok" style="width: 75.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>hnet1_smol</code> <span class="bar-sub">(89.72M &middot; 29.42 ms)</span></span><span class="bar-val">1.6226 BPB</span></div>
        <div class="bar-track" role="img" aria-label="hnet1_smol 1.6226 BPB"><span class="bar-fill bar-fill-muted-2" style="width: 95.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>looped_hnet1_v3</code></strong> <span class="bar-sub">(32.29M &middot; 0.00% ovf)</span></span><span class="bar-val">1.6287 BPB <span class="bar-mult bar-mult-ok">+0.006 vs 90M</span></span></div>
        <div class="bar-track" role="img" aria-label="looped_hnet1_smol_v3 1.6287 BPB"><span class="bar-fill bar-fill-mid" style="width: 95.8%;"></span></div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">B200 <code>BS=16</code> Static Training VRAM</div>
        <span class="visual-scale-note">0&ndash;6,500 MiB &middot; lower is better</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>hnet1_smol</code> <span class="bar-sub">(89.72M &middot; 12L dense)</span></span><span class="bar-val">6,351.3 MiB</span></div>
        <div class="bar-track" role="img" aria-label="hnet1_smol 6351.3 MiB"><span class="bar-fill bar-fill-muted-2" style="width: 97.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>looped_hnet1_v3</code></strong> <span class="bar-sub">(32.29M &middot; 4&times;3)</span></span><span class="bar-val bar-val-ok">5,365.6 MiB <span class="bar-mult bar-mult-ok">-1.00 GiB</span></span></div>
        <div class="bar-track" role="img" aria-label="looped_hnet1_smol_v3 5365.6 MiB"><span class="bar-fill bar-fill-mid" style="width: 82.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bpe_smol</code> <span class="bar-sub">(62.93M &middot; 8L dense)</span></span><span class="bar-val bar-val-ok">3,033.1 MiB</span></div>
        <div class="bar-track" role="img" aria-label="bpe_smol 3033.1 MiB"><span class="bar-fill bar-fill-ok" style="width: 46.7%;"></span></div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Exact zero-based linear scales.</strong> Air-gapped Modal B200 (<code>sm_100f</code>, <code>$1.1716</code>, <code>ptxas=0</code>, <code>torch=False</code>, <code>0</code>-bit graph parity across all 3 arms). <code>looped_hnet1_smol_v3</code> matches <code>2.78&times;</code>-larger dense <code>hnet1_smol</code> at <code>200M</code> bytes (<code>1.6287</code> vs. <code>1.6226</code>) and beats it at <code>100M</code> bytes (<code>1.8486</code> vs. <code>1.8512</code>), <code>Iso-Actual-GPU-FLOP</code> (<code>1.7647</code> vs. <code>1.7653</code>), and <code>Iso-Wall-Clock</code> (<code>1.8567</code> vs. <code>1.8580</code>), whilst both H-Nets trail <code>V=16,384</code> BPE (<code>1.2837</code>).</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>B200 <code>b200_60m</code> Variant<br><span class="th-unit"><code>BS=16</code> &middot; <code>200M</code> bytes &middot; <code>sm_100f</code></span></th>
      <th class="num">Unique<br>Params</th>
      <th class="num">Step<br><span class="th-unit">ms</span></th>
      <th class="num">Wall<br><span class="th-unit">s</span></th>
      <th class="num"><code>mixed_val</code><br><span class="th-unit">BPB</span></th>
      <th class="num">FineWeb<br><span class="th-unit">BPB</span></th>
      <th class="num">Code<br><span class="th-unit">BPB</span></th>
      <th class="num"><code>enwik8</code><br><span class="th-unit">BPB</span></th>
      <th class="num"><code>F_s0</code> / Ovf<br><span class="th-unit">full rows</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>bpe_smol</code></strong><br><span class="cmp-note"><code>V=16,384</code> &middot; <code>LR=1e-3</code> &middot; 0-bit</span></td>
      <td class="num">62.93M</td>
      <td class="num cell-good-3">13.75</td>
      <td class="num cell-good-3">83.7</td>
      <td class="num cell-good-3">1.2837</td>
      <td class="num cell-good-3">1.5645</td>
      <td class="num cell-good-3">0.7208</td>
      <td class="num cell-good-3">1.4438</td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>hnet1_smol</code><br><span class="cmp-note">12L dense &middot; 0-bit</span></td>
      <td class="num">89.72M</td>
      <td class="num">29.42</td>
      <td class="num">179.6</td>
      <td class="num">1.6226</td>
      <td class="num">1.8791</td>
      <td class="num">1.1027</td>
      <td class="num">1.7840</td>
      <td class="num">0.1730 / 0.59%</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_smol_v3</code></strong><br><span class="cmp-note"><code>4&times;3</code> <code>random_depth</code> &middot; <code>-1.0 GiB</code> &middot; 0-bit</span></td>
      <td class="num cell-good-3">32.29M</td>
      <td class="num">29.44</td>
      <td class="num">179.7</td>
      <td class="num">1.6287</td>
      <td class="num">1.8837</td>
      <td class="num">1.1237</td>
      <td class="num">1.7854</td>
      <td class="num cell-good-3">0.1672 / 0.00%</td>
    </tr>
  </tbody>
</table>
</div>

**Why `rtx_20m` (`28.7M` B) and `b200_60m` (`200M` B) tell one unified scientific story:**
1. **At `28.7M` bytes**, `V=16,384` BPE is still warming up its large `8.4M`-parameter vocabulary embedding table, so H-Net's dense `256`-byte Mamba-2 byte stages pull `-0.0205 BPB` ahead (`1.9510` vs. `1.9715`) whilst weight-tied looping compresses `26.73M → 11.25M` at zero quality loss.
2. **At `200M` bytes**, `V=16,384` BPE finishes vocabulary warmup (`>40 MB`) and directs `100%` of its gradient into its `d=768` Transformer backbone (`1.2837 BPB`, `0.7208` on clean code!). Meanwhile, H-Net's 4+4 `d=256` Mamba-2 byte residual skip traps `>97%` of gradient flow (`core/total = 1.4%–2.5%`), starving the `d=768` chunk Transformer (dense *or* looped) and keeping `r_test` flat (`r=1: 1.6286` → `r=12: 1.6293`).
3. **Clear architectural next step (v4):** Shrink the outer byte encoder/decoder (e.g., `m1 - Core(×r) - m1`) and/or add an auxiliary chunk-level loss directly on the Transformer core so `>50%` of gradient trains the looped chunk core instead of bypassing it.

---

## 6. Flat Depth-1 `IF + WHILE` 3-Way Bit-Exact Decode & 3B VRAM Collapse {#systems-codesign}

All hardware systems results from Rounds 104–109 remain 100% unaffected by the causality erratum:
- **Flat depth-1 `IF + WHILE` 2-D decode (`StagedConditionalGraphRunner`):** Captures both dynamic spatial chunk skipping (`IF`) and variable recurrent depth (`WHILE`, via pure-PTX `sleek_gated_while_step`) inside one host-free `CUDAGraph` (`max_conditional_depth == 1`, `0` `MEMCPY` nodes, `0 B` spills across all `153` `sm_100f` cubins). Executing the exact same `sm_100f` cubin bundle on B300 (`zero_recompilation_on_sm103 = True`) achieved **14 / 14 bit-exact SHA-256 decode parity across RTX 5070 Ti (`sm_120a`), B200 (`sm_100`), and B300 (`sm_103`)** (`summary_sha256 = a97ec73cffb18a0970769ed479dbd5f8082ff9e7d5aae2899d6683740cf1b132`), with `17.6×–29.3×` decode speedups on RTX 5070 Ti (`6.2×–10.1×` on B200/B300).
- **3B-scale static-slab VRAM collapse (`SmolLM3-3B`, 36 effective layers, `act_grad_dtype="bfloat16"`):** Eliminating BPE's 128K embedding table and tying the 4-layer core across `r = 9` cuts training VRAM from **`69.82 GB`** (dense BPE + FP32 AdamW, FP32 grads) down to **`10.18 GB` FP32-master AdamW** (`9.44 GB` with BF16 grads) — and down to **`6.18 GB` / `5.45 GB`** once paired with 4-bit ZipSR-AdamW in our [follow-up optimiser study](/blog/zipsr-looped-hnet-smol-draft/) — whilst collapsing inference KV cache per raw byte by **`324×–576×`**.

---

## 7. Source Code, Programmatic Table Verifier & Reproduction Commands {#source-code-and-receipts}

- **Experiment repository & full technical report:** [`github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol`](https://github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol) &middot; [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/REPORT.md) &middot; [`render_tables.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/render_tables.py)
- **Round 109 v3 verified JSON receipts:** [`exp5_v3_hw_profile_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp5_v3_hw_profile_rtx5070ti.json) &middot; [`modal_b200_r109_gate1_opt.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b200_r109_gate1_opt.json) &middot; [`exp2_v3_causal_depth_shootout.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp2_v3_causal_depth_shootout.json) &middot; [`exp1a_v3_factorial.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1a_v3_factorial.json) &middot; [`exp1b_v3_enwik8.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1b_v3_enwik8.json) &middot; [`exp1c_v3_algorithmic_ood.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1c_v3_algorithmic_ood.json) &middot; [`modal_b200_r109_v3_crossover.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b200_r109_v3_crossover.json)

```bash
# 1. Verify causality guards (0.000e+00 prefix diff) & render all v3 tables from JSON receipts:
SLEEK_DSL_BLOCK=torch pytest -q tests/test_causality_guard.py tests/test_r109_v3_features.py
python render_tables.py --check

# 2. Run strictly causal v3 sweeps locally on RTX 5070 Ti:
SLEEK_DSL_BLOCK=torch python run_experiments.py --exp 2v3,1av3,1cv3 --scale rtx_20m --workers 2
SLEEK_DSL_BLOCK=torch python run_experiments.py --exp 1bv3 --scale rtx_20m --v3-winner-mode random_depth

# 3. Air-gapped Modal B200 Gate 1 ($0.08) + 200M-byte LR-matched crossover ($1.17):
SLEEK_DSL_BLOCK=torch python run_modal.py --precompile-only --target sm_100f --mode v3_crossover --batch-size 16 --target-train-bytes 200000000
SLEEK_DSL_BLOCK=torch python run_modal.py --run --gpus b200 --target sm_100f --mode v3_crossover --batch-size 16 --target-train-bytes 200000000 --max-usd 1.80
```
