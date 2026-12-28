---
title: "ZipSR-AdamW on Looped H-Net Smol (v2): Per-Element ULP Kahan, Exact Per-Tensor Cautious & 82M-Byte B200 Results"
slug: "zipsr-looped-hnet-smol-draft"
date: 2026-12-23T22:10:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Audited v2 study testing clean-room Blackwell PTX 4-bit ZipSR-AdamW (per-element ULP-relative INT8 Kahan, exact 2-pass PDL per-tensor Cautious, 2-launch PDL grad-clip, 7/7 verify_backend_conformance) on strictly causal Looped H-Net Smol v3 across 72 3-seed RTX 5070 Ti runs and an 81.9M-byte Modal NVIDIA B200 run."
displayTags: ["blackwell", "optimisers", "hnet", "looped-transformers", "quantisation", "modal"]
---
**Dropping 4-bit `ZipSR-AdamW` (`1.14–2.13 B/param`) onto strictly causal `Looped H-Net Smol v3` and weight-tied `Looped BPE Smol` — evaluated across 72 three-seed RTX 5070 Ti runs and an `81.9M`-byte (`2,500`-step, `BS=16`) air-gapped Modal NVIDIA B200 campaign — delivers a `2.14×–2.42×` cold-L2 optimiser speedup, passes official `verify_backend_conformance` `7/7`, and beats even `2×`-LR FP32-master AdamW (`1.7838` vs. `1.7900` on 60M B200; `-0.091 BPB` `>10σ` on 3-seed weight-tied `looped_bpe_smol`).**

This unlisted v2 working draft supersedes our preliminary Round 108 note following our [Looped H-Net Smol v3 causality audit](/blog/looped-hnet-smol-draft/) and our [B200 ZipSR-AdamW head-to-head](/blog/zipsr-adamw-head-to-head-b200/). Every table below is rendered programmatically from raw JSON receipts via [`render_tables.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/render_tables.py) (`--check` verified), and all clean-room Blackwell PTX kernels, unit tests, plugin ABI conformance bindings, and receipts live publicly in [`ologan/sleek-experiments/zipsr-looped-hnet`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-looped-hnet) and [`ologan/sleek-experiments/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw) alongside [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/REPORT.md), with zero top-level `torch` imports (`SLEEK_DSL_BLOCK=torch`).

<div class="callout">
  <p><strong>Transparent v2 Audit Erratum (What Changed Since Round 108):</strong> Our Round 109 audit fixed five methodological gaps before re-running every experiment from scratch: (1) migrated <code>looped_hnet1_smol</code> off non-causal <code>entropy_coupled_v2</code> onto strictly causal <strong>v3 <code>random_depth</code></strong> (<code>max_prefix_diff == 0.000e+00</code>); (2) replaced blockwise <code>int8</code> Kahan (which stalled on outlier blocks) with <strong>per-element ULP-relative <code>int8</code> Kahan</strong> (<code>+1.00 B/p</code>, zero scale bytes) and replaced uncapped blockwise Cautious with <strong>exact 2-pass PDL per-tensor Cautious <code>phi</code></strong> (Liang et al., 2024; plus clamped <code>[0.25, 1.0]</code> blockwise A/B); (3) added explicit <strong><code>adamw_fp32_2x_lr</code></strong> matched effective-LR controls everywhere; (4) fixed <code>total_static_vram_mib</code> to sum actual <code>params + grads + opt + slab</code> bytes and added dual FP32/BF16-grad columns to the 3B table; and (5) expanded local sweeps to <strong>3 seeds (<code>ddof=1</code>, 72 runs)</strong> and Modal B200 from 400 steps to <strong>2,500 steps (<code>81.9M</code> bytes/arm)</strong>. Removing the non-causal leak also revised H1 honestly: <code>zipsr_cautious_router_on</code> no longer explodes to <code>26.9%</code> overflow (<code>0.2%–0.3%</code> final overflow), though router exemption still wins 3-seed looped BPB and cuts B200 flip jitter.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">2.42&times; / 2.14&times;</div>
    <div class="metric-label">Cold-L2 optimiser speedup<br><code>374.8 &mu;s</code> 5070 Ti &middot; <code>197.7 &mu;s</code> B200 (2 PDL)</div>
  </div>
  <div class="metric">
    <div class="metric-val">1.7838 BPB</div>
    <div class="metric-label">81.9M-B B200 60M winner<br>Beats <code>2&times;</code>-LR FP32 (<code>1.7900</code>) &amp; <code>1&times;</code> (<code>1.8016</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">-0.091 BPB</div>
    <div class="metric-label">3-seed <code>looped_bpe_smol</code> win<br><code>1.6817</code> vs. FP32 <code>1.7730</code> (&gt;10&sigma;) &middot; 7/7 ABI</div>
  </div>
  <div class="metric">
    <div class="metric-val">1.07 B/p</div>
    <div class="metric-label">3B H-Net removes Emb32 tax<br>2.87B fits 5090 even w/ FP32 grads (<code>32.7 GB</code>)</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; updated summary for the <code>a2o-labs/zipsr-adamw</code> maintainers, v2 PTX kernels &amp; hardware profile, 3-seed Exp A v2 &amp; Exp B v2, 81.9M-byte B200 results, dual-grad 3B VRAM matrix, and reproduction commands:</p>
  <ol>
    <li><a href="#maintainer-reply">1. Updated summary for the <code>a2o-labs/zipsr-adamw</code> maintainers</a></li>
    <li><a href="#kernels-and-profile">2. Per-element ULP Kahan, exact per-tensor Cautious &amp; cold-L2 profile (<code>exp0_v2</code>)</a></li>
    <li><a href="#exp-a-v2">3. Experiment A v2 (H1): 3-seed router precision &amp; exact vs. clamped Cautious</a></li>
    <li><a href="#exp-b-v2">4. Experiment B v2 (H2): 3-seed 5,000-step shared-weight diffusion floor</a></li>
    <li><a href="#modal-b200-v2">5. Air-gapped Modal B200 60M long-horizon campaign (<code>81.9M</code> bytes/arm, <code>$1.29</code>)</a></li>
    <li><a href="#vram-3b-and-archprofile">6. Dual-grad <code>SmolLM3-3B</code> VRAM matrix &amp; BF16 <code>ArchProfile</code> check</a></li>
    <li><a href="#source-and-reproduce">7. Source code, programmatic verifier &amp; reproduction commands</a></li>
  </ol>
</nav>

---

## 1. Updated Summary for the `a2o-labs/zipsr-adamw` Maintainers {#maintainer-reply}

After re-running the entire study on **strictly causal `Looped H-Net Smol v3`**, upgrading to **per-element ULP-relative `int8` Kahan** (`+1.00 B/p`, 0 scale bytes) and **exact 2-pass per-tensor Cautious `phi`** (Liang et al., 2024), adding `adamw_fp32_2x_lr` controls, and passing official **`verify_backend_conformance` `7/7`** (`n_steps=4` &amp; `20`) on [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py):

1. **Cautious + ULP Kahan + Router Exemption wins 60M B200 outright (`81.9M` bytes):** `zipsr_cautious_kahan_pt_router_exempt` (`2.13 B/p`, `276.5 µs` cold-L2 = `1.53×` faster than FP32 AdamW's `424.0 µs`, `3` PDL launches) finished at **`1.7838 BPB`** — ahead of BOTH **`adamw_fp32_2x_lr` (`1.7900`, `-0.0062 BPB`)** and **`adamw_fp32_master` (`1.8016`, `-0.0178 BPB`)**, leading clean code (`1.2930` vs. `1.3122` / `1.3261`) with `0` NaNs and `0` spikes.
2. **Exact per-tensor Cautious crushes weight-tied `looped_bpe_smol` (`-0.091 BPB`, `>10σ`) and eliminates our earlier blockwise plateau regression:** Across 3 seeds × 5,000 steps on `V=16,384` `looped_bpe_smol`, `zipsr_cautious_pt_router_exempt` (`1.6817 ± 0.0084`) and `zipsr_cautious_kahan_pt_router_exempt` (`1.6830 ± 0.0051`) beat both FP32 controls (`1.7730` / `1.7691`) by `-0.087` to `-0.091 BPB`. On `looped_hnet1_smol_v3`, both arms now beat FP32 AdamW cleanly (`1.8535` / `1.8538` vs. `1.8611` / `1.8597`) with zero plateau regression.
3. **Per-element ULP Kahan (`+1.00 B/p`, 0 scale bytes):** Hits **`220.2 µs`** cold-L2 on B200 (`1.93×` faster; `197.7 µs` / `2.14×` for SR HW `cvt.rs`), closes **`49.0%`** of BF16-SR's diffusion floor at `60M` B200 scale (`1.8069` vs. `1.8120`), and reduces cross-seed variance **`2×–4.4×`** across local sweeps.
4. **Honest update on H1 (Router Exemption):** Once our earlier non-causal `chunk_ends` leak was fixed, `zipsr_cautious_router_on` no longer suffered `26.9%` overflow (`0.3%` final overflow on 5070 Ti, `0.2%` final / `1.9%` mid-run spike on B200). Exempting the `0.66%`-share router (`s0_router_W_q/W_k`) still delivers the best 3-seed looped H-Net BPB (`1.9427` vs. `1.9474`) and lower B200 flip jitter (`0.0901` vs. `0.0994`) at zero overhead.

---

## 2. Per-Element ULP Kahan, Exact Per-Tensor Cautious & Cold-L2 Profile (`exp0_v2`) {#kernels-and-profile}

In [`zipsr_v4_ext_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_v4_ext_ptx.py) and [`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py) (`0 B` stack spills, `fence_lint=PASS`, `pdl_lint=PASS` across `sm_120a`, `sm_100f`, `sm_100a`, `sm_103a`), we upgraded three subsystems:
- **Per-element ULP-relative `int8` Kahan (`+1.00 B/p`, 0 scale bytes):** Quantises each weight's rounding remainder against its own `ulp(w_new) / 2` so large weights inside a block never drown out small-weight residuals.
- **Exact 2-pass PDL per-tensor Cautious `phi`:** Pass 1 accumulates exact per-tensor alignment counts `phi_t = aligned_t / numel_t` across CTAs; Pass 2 applies exact `1 / max(phi_t, 1/N)` scaling with zero block-level step spikes (`3` PDL launches total; clamped `[0.25, 1.0]` blockwise kept as a `2`-launch fast A/B).
- **2-launch fused PDL multi-tensor grad-clip:** Collapses `~285` individual clip ops down to `2` launches (`108.5 µs` on RTX 5070 Ti, `63.5 µs` on B200).

<div class="bench-panel bench-panel-wide" aria-label="Optimizer cold-L2 latency and SmolLM3-3B dual-grad training VRAM">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>ZipSR v2 wins (2&ndash;3 PDL launches / fits 32 GiB 5090)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>ZipSR ULP Kahan / Exact PT Cautious</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>FP32-master AdamW baseline (123 launches)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>OOM on 32 GiB RTX 5090 (FP32 grads)</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Optimiser Cold-L2 Latency (5070 Ti &amp; B200)</div>
        <span class="visual-scale-note">0&ndash;920 &mu;s &middot; lower is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">5070 Ti <code>adamw_fp32</code> <span class="bar-sub">(123 ops)</span></span><span class="bar-val">907.3 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="5070 Ti FP32 AdamW 907.3 us"><span class="bar-fill bar-fill-muted" style="width: 98.6%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">5070 Ti <code>cautious_kahan_pt</code> <span class="bar-sub">(3 PDL)</span></span><span class="bar-val bar-val-ok">536.6 &mu;s <span class="bar-mult bar-mult-ok">1.69&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="5070 Ti Cautious Kahan PT 536.6 us"><span class="bar-fill bar-fill-mid" style="width: 58.3%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">5070 Ti <code>ulp_kahan</code> <span class="bar-sub">(2 PDL &middot; 0 scale B)</span></span><span class="bar-val bar-val-ok">428.0 &mu;s <span class="bar-mult bar-mult-ok">2.12&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="5070 Ti ULP Kahan 428.0 us"><span class="bar-fill bar-fill-ok" style="width: 46.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>5070 Ti <code>zipsr_sr</code></strong> <span class="bar-sub">(2 PDL &middot; 1.18 B/p)</span></span><span class="bar-val bar-val-ok">374.8 &mu;s <span class="bar-mult bar-mult-ok">2.42&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="5070 Ti ZipSR SR 374.8 us"><span class="bar-fill bar-fill-ok" style="width: 40.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">B200 <code>adamw_fp32</code> <span class="bar-sub">(32.3M &middot; 123 ops)</span></span><span class="bar-val">424.0 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="B200 FP32 AdamW 424.0 us"><span class="bar-fill bar-fill-muted-2" style="width: 46.1%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">B200 <code>cautious_kahan_pt</code> <span class="bar-sub">(3 PDL)</span></span><span class="bar-val bar-val-ok">276.5 &mu;s <span class="bar-mult bar-mult-ok">1.53&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 Cautious Kahan PT 276.5 us"><span class="bar-fill bar-fill-mid" style="width: 30.1%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name">B200 <code>ulp_kahan</code> <span class="bar-sub">(2 PDL)</span></span><span class="bar-val bar-val-ok">220.2 &mu;s <span class="bar-mult bar-mult-ok">1.93&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 ULP Kahan 220.2 us"><span class="bar-fill bar-fill-ok" style="width: 23.9%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong>B200 <code>zipsr_sr</code></strong> <span class="bar-sub">(HW cvt.rs &middot; 2 PDL)</span></span><span class="bar-val bar-val-ok">197.7 &mu;s <span class="bar-mult bar-mult-ok">2.14&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="B200 ZipSR SR 197.7 us"><span class="bar-fill bar-fill-ok" style="width: 21.5%;"></span></div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title"><code>SmolLM3-3B</code> Total VRAM (FP32 Grads)</div>
        <span class="visual-scale-note">0&ndash;70.0 GB &middot; exact linear scale</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bpe_smol</code> + FP32 <span class="bar-sub">(3.08B &middot; 63.7 BF16g)</span></span><span class="bar-val bar-val-bad">69.82 GB</span></div>
        <div class="bar-track" role="img" aria-label="BPE Smol FP32 69.82 GB"><span class="bar-fill bar-fill-bad" style="width: 99.7%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>hnet1_smol</code> + FP32 <span class="bar-sub">(2.87B)</span></span><span class="bar-val">64.06 GB</span></div>
        <div class="bar-track" role="img" aria-label="H-Net 1 FP32 64.06 GB"><span class="bar-fill bar-fill-muted-2" style="width: 91.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bpe_smol</code> + ZipSR <span class="bar-sub">(2.00 B/p &middot; OOM FP32g)</span></span><span class="bar-val bar-val-bad">39.06 GB</span></div>
        <div class="bar-track" role="img" aria-label="BPE Smol ZipSR 39.06 GB FP32 grads"><span class="bar-fill bar-fill-bad" style="width: 55.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>hnet1_smol</code> + ZipSR</strong> <span class="bar-sub">(1.07 B/p &middot; FITS 5090!)</span></span><span class="bar-val bar-val-ok">32.73 GB <span class="bar-mult bar-mult-ok">5090 OK</span></span></div>
        <div class="bar-track" role="img" aria-label="H-Net 1 ZipSR 32.73 GB fits 32 GiB RTX 5090"><span class="bar-fill bar-fill-ok" style="width: 46.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>looped_hnet1</code> + FP32 <span class="bar-sub">(0.37B &middot; r=9)</span></span><span class="bar-val">10.18 GB</span></div>
        <div class="bar-track" role="img" aria-label="Looped H-Net 1 FP32 10.18 GB"><span class="bar-fill bar-fill-muted" style="width: 14.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>looped_hnet1</code> + Kahan</strong> <span class="bar-sub">(2.13 B/p &middot; 5.82 BF16g)</span></span><span class="bar-val bar-val-ok">6.55 GB <span class="bar-mult bar-mult-ok">10.7&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Looped H-Net 1 Kahan 6.55 GB"><span class="bar-fill bar-fill-mid" style="width: 9.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>looped_hnet1</code> + ZipSR</strong> <span class="bar-sub">(1.13 B/p &middot; 5.45 BF16g)</span></span><span class="bar-val bar-val-ok">6.18 GB <span class="bar-mult bar-mult-ok">11.3&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Looped H-Net 1 ZipSR 6.18 GB"><span class="bar-fill bar-fill-ok" style="width: 8.8%;"></span></div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Exact zero-based linear scales.</strong> Left: exclusive cold-L2 optimiser graphs (<code>64 MiB</code> flush on RTX 5070 Ti <code>19.9M</code>; <code>128 MiB</code> flush interleaved palindromic order on Modal B200 <code>32.3M</code>). Right: exact Sleek static-slab 3B planner (<code>act_grad_dtype="bfloat16"</code>, <code>32 GiB RTX 5090 = 34.36 GB</code>; with BF16 grads, <code>bpe_smol + ZipSR</code> drops to <code>32.91 GB</code> and <code>hnet1_smol + ZipSR</code> to <code>26.99 GB</code>).</p>
</div>

---

## 3. Experiment A v2 (H1): 3-Seed Router Precision & Exact vs. Clamped Cautious {#exp-a-v2}

Six optimiser arms &times; two strictly causal models (`19.90M` `looped_hnet1_smol_v3` `random_depth` and `19.78M` dense `hnet1_smol`) &times; **3 seeds** (`36` runs &times; `3,000` steps = `24.58M` raw bytes/run, WSD `1-sqrt` final `20%`; [`exp_a_v2_router_cautious.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_a_v2_router_cautious.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model &amp; Optimiser Arm<br><span class="th-unit"><code>3,000</code> steps &middot; <code>n=3</code> seeds (<code>ddof=1</code>)</span></th>
      <th class="num">Opt<br><span class="th-unit">B/p</span></th>
      <th class="num"><code>mixed_val</code><br><span class="th-unit">BPB (&plusmn;sd)</span></th>
      <th class="num">FineWeb<br><span class="th-unit">BPB</span></th>
      <th class="num">Code<br><span class="th-unit">BPB</span></th>
      <th class="num"><code>F_s0</code> / Ovf<br><span class="th-unit">full rows</span></th>
      <th class="num"><code>flip2h</code></th>
      <th class="num">&Delta; vs.<br>FP32</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>adamw_fp32_master</code></td>
      <td class="num">12.000</td>
      <td class="num">1.9612 &plusmn; 0.0037</td>
      <td class="num">2.2778</td>
      <td class="num">1.7097</td>
      <td class="num">0.1651 / 0.0%</td>
      <td class="num">0.0874</td>
      <td class="num">+0.0000</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>adamw_fp32_2x_lr</code></td>
      <td class="num">12.000</td>
      <td class="num">1.9574 &plusmn; 0.0020</td>
      <td class="num">2.2680</td>
      <td class="num">1.6893</td>
      <td class="num">0.1663 / 0.0%</td>
      <td class="num">0.0884</td>
      <td class="num">-0.0038</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>zipsr_bf16_sr_noeco</code></td>
      <td class="num cell-good-2">1.178</td>
      <td class="num">1.9686 &plusmn; 0.0040</td>
      <td class="num">2.2763</td>
      <td class="num">1.7158</td>
      <td class="num">0.1680 / 0.5%</td>
      <td class="num">0.0874</td>
      <td class="num">+0.0074</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>cautious_router_on</code></td>
      <td class="num cell-good-2">1.178</td>
      <td class="num cell-good-1">1.9474 &plusmn; 0.0067</td>
      <td class="num">2.2578</td>
      <td class="num">1.6853</td>
      <td class="num cell-good-2">0.1667 / 0.3%</td>
      <td class="num">0.0871</td>
      <td class="num cell-good-1">-0.0138</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>cautious_bc_exempt</code><br><span class="cmp-note">clamped blockwise <code>[0.25, 1.0]</code></span></td>
      <td class="num cell-good-2">1.178</td>
      <td class="num cell-good-2">1.9468 &plusmn; 0.0100</td>
      <td class="num">2.2605</td>
      <td class="num">1.6869</td>
      <td class="num">0.1696 / 0.8%</td>
      <td class="num">0.0894</td>
      <td class="num cell-good-2">-0.0144</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_v3</code> &middot; <code>cautious_pt_exempt</code></strong><br><span class="cmp-note">exact 2-pass per-tensor <code>phi</code> (winner)</span></td>
      <td class="num cell-good-3">1.178</td>
      <td class="num cell-good-3">1.9427 &plusmn; 0.0093</td>
      <td class="num cell-good-3">2.2525</td>
      <td class="num cell-good-3">1.6824</td>
      <td class="num">0.1700 / 0.8%</td>
      <td class="num">0.0881</td>
      <td class="num cell-good-3">-0.0185</td>
    </tr>
    <tr>
      <td class="nowrap"><code>hnet1_smol</code> &middot; <code>adamw_fp32_master</code></td>
      <td class="num">12.000</td>
      <td class="num">1.9640 &plusmn; 0.0049</td>
      <td class="num">2.2762</td>
      <td class="num">1.7059</td>
      <td class="num">0.1681 / 0.0%</td>
      <td class="num">0.0864</td>
      <td class="num">+0.0000</td>
    </tr>
    <tr>
      <td class="nowrap"><code>hnet1_smol</code> &middot; <code>adamw_fp32_2x_lr</code></td>
      <td class="num">12.000</td>
      <td class="num cell-warn-1">1.9753 &plusmn; 0.0075</td>
      <td class="num">2.2767</td>
      <td class="num">1.7162</td>
      <td class="num">0.1688 / 0.3%</td>
      <td class="num">0.0734</td>
      <td class="num cell-warn-1">+0.0113</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>hnet1_smol</code> &middot; <code>cautious_pt_exempt</code></strong><br><span class="cmp-note"><code>router_on</code> 1.9368 &middot; <code>bc_exempt</code> 1.9379</span></td>
      <td class="num cell-good-3">1.181</td>
      <td class="num cell-good-3">1.9384 &plusmn; 0.0064</td>
      <td class="num cell-good-3">2.2528</td>
      <td class="num cell-good-3">1.6767</td>
      <td class="num">0.1703 / 1.0%</td>
      <td class="num">0.0905</td>
      <td class="num cell-good-3">-0.0256</td>
    </tr>
  </tbody>
</table>
</div>

Cautious ZipSR beats **both** `1×` and `2×`-LR FP32-master AdamW across both architectures at **`10.2×` smaller optimiser state** — proving that Cautious sign-gating does genuine alignment filtering beyond an effective `2×` LR boost (notice naive `2×` LR actually *hurts* dense `hnet1_smol` by `+0.0113 BPB`, whilst Cautious improves it by `-0.0256` to `-0.0272 BPB`).

---

## 4. Experiment B v2 (H2): 3-Seed 5,000-Step Shared-Weight Diffusion Floor {#exp-b-v2}

Over `5,000` steps (`40.96M` bytes/run, WSD `1-sqrt` decay `4,000 → 5,000`, `3` seeds = `36` runs; [`exp_b_v2_diffusion_floor.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_b_v2_diffusion_floor.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model &amp; Optimiser<br><span class="th-unit"><code>5,000</code> steps &middot; <code>n=3</code> seeds &middot; WSD <code>4k&rarr;5k</code></span></th>
      <th class="num">Opt<br><span class="th-unit">B/p</span></th>
      <th class="num"><code>mixed_val</code><br><span class="th-unit">BPB (&plusmn;sd)</span></th>
      <th class="num">Code<br><span class="th-unit">BPB</span></th>
      <th class="num"><code>F_s0</code> / Ovf</th>
      <th class="num">Decay 4k&rarr;5k<br><span class="th-unit">(4750&rarr;5000)</span></th>
      <th class="num">&Delta; vs.<br>FP32</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>looped_bpe</code> &middot; <code>adamw_fp32_master</code></td>
      <td class="num">12.000</td>
      <td class="num">1.7730 &plusmn; 0.0046</td>
      <td class="num">1.4232</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.134 (-0.011)</td>
      <td class="num">+0.0000</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_bpe</code> &middot; <code>adamw_fp32_2x_lr</code></td>
      <td class="num">12.000</td>
      <td class="num">1.7691 &plusmn; 0.0278</td>
      <td class="num">1.4188</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.161 (-0.014)</td>
      <td class="num">-0.0039</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_bpe</code> &middot; <code>zipsr_bf16_sr_noeco</code></td>
      <td class="num">4.547</td>
      <td class="num">1.7672 &plusmn; 0.0251</td>
      <td class="num">1.4164</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.137 (-0.011)</td>
      <td class="num">-0.0058</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_bpe</code> &middot; <code>zipsr_ulp_kahan</code></strong><br><span class="cmp-note">4.4&times; lower seed variance vs. SR</span></td>
      <td class="num">5.228</td>
      <td class="num cell-good-1">1.7607 &plusmn; 0.0057</td>
      <td class="num">1.4064</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.134 (-0.011)</td>
      <td class="num cell-good-1">-0.0123</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_bpe</code> &middot; <code>cautious_pt_exempt</code></strong></td>
      <td class="num">4.547</td>
      <td class="num cell-good-3">1.6817 &plusmn; 0.0084</td>
      <td class="num cell-good-3">1.3059</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.129 (-0.012)</td>
      <td class="num cell-good-3">-0.0913</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_bpe</code> &middot; <code>cautious_kahan_pt</code></strong><br><span class="cmp-note">lowest Cautious seed std (&plusmn;0.0051)</span></td>
      <td class="num">5.228</td>
      <td class="num cell-good-3">1.6830 &plusmn; 0.0051</td>
      <td class="num cell-good-3">1.3089</td>
      <td class="num">&mdash;</td>
      <td class="num">-0.129 (-0.011)</td>
      <td class="num cell-good-3">-0.0900</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>adamw_fp32_master</code></td>
      <td class="num">12.000</td>
      <td class="num">1.8611 &plusmn; 0.0058</td>
      <td class="num">1.5787</td>
      <td class="num">0.169 / 0.8%</td>
      <td class="num">-0.149 (-0.014)</td>
      <td class="num">+0.0000</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>adamw_fp32_2x_lr</code></td>
      <td class="num">12.000</td>
      <td class="num">1.8597 &plusmn; 0.0043</td>
      <td class="num">1.5719</td>
      <td class="num cell-good-2">0.168 / 0.0%</td>
      <td class="num">-0.175 (-0.017)</td>
      <td class="num">-0.0014</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>zipsr_bf16_sr_noeco</code></td>
      <td class="num cell-good-2">1.178</td>
      <td class="num">1.8717 &plusmn; 0.0118</td>
      <td class="num">1.5903</td>
      <td class="num cell-good-2">0.171 / 0.0%</td>
      <td class="num">-0.151 (-0.014)</td>
      <td class="num">+0.0106</td>
    </tr>
    <tr>
      <td class="nowrap"><code>looped_hnet1_v3</code> &middot; <code>zipsr_ulp_kahan</code><br><span class="cmp-note">2.1&times; lower seed variance vs. SR</span></td>
      <td class="num cell-good-2">2.167</td>
      <td class="num">1.8727 &plusmn; 0.0057</td>
      <td class="num">1.5906</td>
      <td class="num">0.171 / 0.8%</td>
      <td class="num">-0.148 (-0.014)</td>
      <td class="num">+0.0116</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_v3</code> &middot; <code>cautious_pt_exempt</code></strong></td>
      <td class="num cell-good-3">1.178</td>
      <td class="num cell-good-3">1.8538 &plusmn; 0.0076</td>
      <td class="num cell-good-2">1.5720</td>
      <td class="num cell-good-3">0.170 / 0.0%</td>
      <td class="num">-0.154 (-0.015)</td>
      <td class="num cell-good-3">-0.0073</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>looped_hnet1_v3</code> &middot; <code>cautious_kahan_pt</code></strong><br><span class="cmp-note">zero plateau regression &middot; best 5k mean</span></td>
      <td class="num cell-good-2">2.167</td>
      <td class="num cell-good-3">1.8535 &plusmn; 0.0069</td>
      <td class="num cell-good-3">1.5715</td>
      <td class="num cell-good-2">0.171 / 0.3%</td>
      <td class="num">-0.149 (-0.016)</td>
      <td class="num cell-good-3">-0.0076</td>
    </tr>
  </tbody>
</table>
</div>

---

## 5. Air-Gapped Modal B200 60M Long-Horizon Campaign (`81.9M` Bytes/Arm, `$1.29`) {#modal-b200-v2}

Six `b200_60m` arms (`32.29M` strictly causal `looped_hnet1_smol_v3`, `BS = 16`, `L = 2048`, `2,500` steps = `81.92M` bytes for the five full arms + `1,200`-step `router_on` negative control, `sm_100f` model + `sm_100a` HW `cvt.rs.bf16x2.f32`) in one air-gapped Modal B200 container (`597.4 s` worker wall, `$1.2902`, `ptxas_invocations = 0`, `torch_imported = False`, `229` cubins + `34` AOT `.so`, `0 B` spills; [`modal_b200_r109_zipsr_v2.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/modal_b200_r109_zipsr_v2.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Modal B200 <code>b200_60m</code> Arm<br><span class="th-unit"><code>32.29M</code> &middot; <code>BS=16</code> &middot; <code>$1.2902</code></span></th>
      <th class="num">Steps<br><span class="th-unit">(MB)</span></th>
      <th class="num">Opt<br><span class="th-unit">B/p</span></th>
      <th class="num">Cold-L2<br>Opt<br><span class="th-unit">&mu;s (L)</span></th>
      <th class="num"><code>mixed_val</code><br><span class="th-unit">BPB</span></th>
      <th class="num">Code<br><span class="th-unit">BPB</span></th>
      <th class="num"><code>F_s0</code> / Ovf<br><span class="th-unit">full rows</span></th>
      <th class="num"><code>flip2h</code></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>adamw_fp32_master</code></td>
      <td class="num">2500 (81.9)</td>
      <td class="num">12.000</td>
      <td class="num">424.0 (123)</td>
      <td class="num">1.8016</td>
      <td class="num">1.3261</td>
      <td class="num">0.1701 / 0.6%</td>
      <td class="num">0.0842</td>
    </tr>
    <tr>
      <td class="nowrap"><code>adamw_fp32_2x_lr</code></td>
      <td class="num">2500 (81.9)</td>
      <td class="num">12.000</td>
      <td class="num">424.0 (123)</td>
      <td class="num cell-good-2">1.7900</td>
      <td class="num cell-good-2">1.3122</td>
      <td class="num cell-good-2">0.1630 / 0.0%</td>
      <td class="num">0.0852</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_bf16_sr_noeco</code><br><span class="cmp-note">HW <code>cvt.rs</code> &middot; 2.14&times; faster</span></td>
      <td class="num">2500 (81.9)</td>
      <td class="num cell-good-3">1.135</td>
      <td class="num cell-good-3">197.7 (2)</td>
      <td class="num">1.8120</td>
      <td class="num">1.3356</td>
      <td class="num cell-good-2">0.1649 / 0.0%</td>
      <td class="num">0.0923</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_bf16_int8_kahan</code><br><span class="cmp-note">closes 49.0% of SR floor &middot; lowest flip</span></td>
      <td class="num">2500 (81.9)</td>
      <td class="num cell-good-2">2.128</td>
      <td class="num cell-good-3">220.2 (2)</td>
      <td class="num cell-good-1">1.8069</td>
      <td class="num">1.3326</td>
      <td class="num cell-good-2">0.1625 / 0.2%</td>
      <td class="num cell-good-3">0.0809</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>zipsr_cautious_kahan_pt_exempt</code></strong><br><span class="cmp-note">B200 winner &middot; beats 2&times;-LR FP32!</span></td>
      <td class="num">2500 (81.9)</td>
      <td class="num cell-good-2">2.128</td>
      <td class="num cell-good-2">276.5 (3)</td>
      <td class="num cell-good-3">1.7838</td>
      <td class="num cell-good-3">1.2930</td>
      <td class="num cell-good-2">0.1634 / 0.2%</td>
      <td class="num">0.0901</td>
    </tr>
    <tr>
      <td class="nowrap"><code>zipsr_cautious_router_on</code><br><span class="cmp-note">1.2k neg. ctrl &middot; peak 1.9% ovf @ s960</span></td>
      <td class="num">1200 (39.3)</td>
      <td class="num cell-good-3">1.135</td>
      <td class="num cell-good-2">244.8 (3)</td>
      <td class="num">1.9646</td>
      <td class="num">1.4881</td>
      <td class="num">0.1693 / 0.2%</td>
      <td class="num cell-warn-1">0.0994</td>
    </tr>
  </tbody>
</table>
</div>

---

## 6. Dual-Grad `SmolLM3-3B` VRAM Matrix & BF16 `ArchProfile` Check {#vram-3b-and-archprofile}

With `act_grad_dtype="bfloat16"` ([`exp_c_v2_vram_and_archprofile.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_c_v2_vram_and_archprofile.json)), standard `3B` BPE pays a `+0.93 B/p` (`+3.06 GB`) `Emb32` penalty (`2.00 B/p` total): under FP32 parameter gradients, `bpe_smol + ZipSR` reaches `39.06 GB` (OOM on a 32 GiB RTX 5090), whereas byte-level **`hnet1_smol + ZipSR` (`1.07 B/p`) fits at `32.73 GB`**. Switching parameter gradients to BF16 brings `bpe_smol + ZipSR` down to `32.91 GB`, `hnet1_smol + ZipSR` to **`26.99 GB`** (and ULP Kahan to **`29.86 GB`** — fitting 5090!), and 3B-equivalent `looped_hnet1_smol` (`r = 9`, `368M` unique params) to **`5.45–5.82 GB`** (`6.18–6.55 GB` with FP32 grads).

In an isolated PyTorch subprocess against official `zipsr_adamw==0.2.7` using **BF16 weights** and `emb_state_fp32=True`, `split_zipsr_param_groups(model, lr=1e-3, profile=profile, emb_state_fp32=True)` verified `router_fp32_protected=True`, `embed_fp32_and_cautious_exempt=True`, and `core_4bit_cautious=True` (`build_zipsr_adamw_accepts_profile_kwarg=False`).

---

## 7. Source Code, Programmatic Verifier & Reproduction Commands {#source-and-reproduce}

- **Experiment directory &amp; full technical report:** [`github.com/ologan/sleek-experiments/tree/main/zipsr-looped-hnet`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-looped-hnet) &middot; [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/REPORT.md) &middot; [`render_tables.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/render_tables.py)
- **Clean-room Blackwell PTX &amp; plugin ABI (`7/7` conformance PASS):** [`zipsr_v4_ext_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_v4_ext_ptx.py) &middot; [`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py) &middot; [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py)
- **Raw v2 JSON receipts:** [`exp0_v2_hw_profile.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp0_v2_hw_profile.json) &middot; [`exp_a_v2_router_cautious.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_a_v2_router_cautious.json) &middot; [`exp_b_v2_diffusion_floor.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_b_v2_diffusion_floor.json) &middot; [`exp_c_v2_vram_and_archprofile.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/exp_c_v2_vram_and_archprofile.json) &middot; [`modal_b200_r109_zipsr_v2.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-looped-hnet/results/modal_b200_r109_zipsr_v2.json)

```bash
# 1. Verify all v2 tables directly from JSON receipts + run tests (zero PyTorch):
python render_tables.py --check
SLEEK_DSL_BLOCK=torch pytest -q ../zipsr-adamw/test_zipsr_adamw.py test_study.py

# 2. Local RTX 5070 Ti exclusive profile + 3-seed Exp A v2 & Exp B v2 + Exp C v2:
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp0_v2 --device cuda --depth-mode random_depth
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp_a_v2,exp_b_v2 --device cuda --workers 2 --seeds 0,1,2 --depth-mode random_depth --bpe-vocab 16384 --resume
SLEEK_DSL_BLOCK=torch python run_study.py --exp exp_c_v2 --device cpu

# 3. Air-gapped Modal B200 60M 81.9M-byte run ($1.29):
SLEEK_DSL_BLOCK=torch python run_modal.py --precompile-only --depth-mode random_depth --batch-size 16 --steps 2500 --neg-ctrl-steps 1200 --act-grad-dtype bfloat16
SLEEK_DSL_BLOCK=torch python run_modal.py --run --depth-mode random_depth --batch-size 16 --steps 2500 --neg-ctrl-steps 1200 --act-grad-dtype bfloat16 --max-usd 1.80
```
