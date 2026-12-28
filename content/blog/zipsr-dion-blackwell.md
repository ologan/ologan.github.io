---
title: "ZipSR-Dion on Blackwell: Fixing Coupled Block-Scale Inflation with Decoupled BF16 (P, R) + INT8-RTN M⊥"
slug: "zipsr-dion-blackwell"
date: 2026-12-28T03:50:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Unlisted technical draft extending our joint ZipSR-Muon work with A2O Labs into Dion: how coupled block-scale inflation blows up orthogonal-complement energy (ρ⊥ = 3.55), why decoupling BF16 (P, R) from INT8-RTN + UE8M0 M⊥ at zero damping drops ρ⊥ to 1.0025 (beating BF16 M_t at 1.0777), 80/80 0-spill pure-PTX Blackwell kernels, and live RTX 5070 Ti bit-exact parity at up to 893.4 GB/s."
displayTags: ["blackwell", "optimisers", "dion", "quantisation", "ptx"]
---
<div class="callout callout-warn" role="note" aria-label="Preliminary draft notice">
  <p><span class="badge badge-draft">Unlisted Draft &middot; Early Review</span> This unlisted technical study follows up on the coupled block-scale inflation clue from <a href="/blog/zipsr-muon-blackwell/">ZipSR-Muon on Blackwell (with A2O Labs)</a> and is shared early for review. All numbers in &sect;1&ndash;&sect;4 come directly from live oracle and RTX 5070 Ti GPU JSON receipts in <code>sleek-experiments/zipsr-dion/</code>; end-to-end FineWeb-10B training and <code>dequant_add_grad_b128</code> tuning are tagged <span class="badge badge-draft">Pending</span> in <a href="#pending-work">&sect;5</a>.</p>
</div>

**When you quantise Dion's full momentum buffer `M_t` directly to `INT8-RTN + UE8M0`, why does the orthogonal-complement energy `ρ⊥` blow up to `3.55×` in the well-gapped spiked regime (`1.50×` under heavy-tail stress) — even though deterministic `INT8-RTN` worked beautifully for Muon? Because of *coupled block-scale inflation*: the rank-`r` projection `μ·P·Rᵀ` is `11×–46×` larger than the orthogonal residual `M⊥`, so it hijacks every shared `UE8M0` block exponent and crushes `M⊥` down to just a few quantisation levels. Simply *decoupling* the two pieces — storing low-rank factors `(P, R)` in `BF16` and quantising only the residual `M⊥` in deterministic `INT8-RTN + UE8M0` at zero damping (`m_perp_decay = 1.0`) — drops `ρ⊥` from `3.5455` down to `1.0025` (`b64`) and `1.0030` (`b128`), beating full `BF16 M_t` (`1.0777`) by more than `25×` on excess energy error while cutting `1.0B` optimiser state `2.11×` vs. `FP32 Dion` (`5.45×` vs. `FP32 AdamW`).**

This note builds directly on our joint [ZipSR-Muon study with A2O Labs](/blog/zipsr-muon-blackwell/) (**Lngel Kyo / [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)**), where A2O Labs traced `well_gapped_spiked` `ρ⊥` inflation to the shared `UE8M0` exponent. Here we independently reproduce that diagnosis across both stress regimes, quantify exact GPT-2 `124M → 1.0B` memory footprints (including `split_qkv=True`), and ship **80/80 zero-spill pure-PTX Blackwell kernels** (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`) verified bit-exact on a live **NVIDIA GeForce RTX 5070 Ti** at up to **`893.4 GB/s`** (**`99.7%`** of GDDR7 peak).

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.0025</div>
    <div class="metric-label">Decoupled <code>ρ⊥</code> (<code>b64</code> spiked)<br>vs. <code>3.5455</code> coupled &middot; <code>1.0777</code> BF16</div>
  </div>
  <div class="metric">
    <div class="metric-val">0.00635</div>
    <div class="metric-label">Subspace drift <code>Δ_sub</code> (<code>b128</code>)<br><code>34.6×</code> tighter than coupled <code>0.2197</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">5.45&times;</div>
    <div class="metric-label">1.0B state vs. FP32 AdamW<br><code>2.020 GiB</code> (<code>2.11×</code> vs. FP32 Dion)</div>
  </div>
  <div class="metric">
    <div class="metric-val">893.4 GB/s</div>
    <div class="metric-label">Live RTX 5070 Ti <code>rq_b128</code><br><code>99.7%</code> GDDR7 peak &middot; <code>0 B</code> spills</div>
  </div>
</div>

---

## 1. Why Coupled `INT8 + UE8M0` Fails Dion {#coupled-scale-inflation}

In Dion, each step decomposes the momentum buffer into a large rank-`r` component `μ·P·Rᵀ` and its orthogonal residual `M⊥ = M_t − μ·P·Rᵀ`. In our 200-step oracle (`d = 256, r = 64, μ = 0.95, m_perp_decay = 1.0`, `seed = 20261228`), the ratio `‖μ·P·Rᵀ‖ / ‖M⊥‖` sits between **`11.0×` and `20.6×`** under heavy-tail stress (Student-`t` + spikes) and **`24.5×` to `45.9×`** in the well-gapped spiked regime.

When `M_t` is quantised as one coupled `INT8-RTN + UE8M0` tensor, the dominant rank-`r` term sets the power-of-two `UE8M0` block scale `s = 2^(e−127)`. Every residual entry in `M⊥` then loses `4–6` bits of effective mantissa precision, injecting massive undamped error back into the orthogonal complement (`ρ⊥ = 1.5005` heavy-tail, `3.5455`–`3.6471` well-gapped spiked). Decoupling keeps `(P, R)` in `BF16` and applies `INT8-RTN + UE8M0` (`127` zero sentinel, `NaN → +0.0f`, ties-to-even `cvt.rni.s32.f32`) **solely to `M⊥`**.

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Regime &amp; Scheme<br><span class="th-unit">200 steps &middot; <code>d=256, r=64, μ=0.95</code></span></th>
      <th class="num">2D State<br><span class="th-unit">B/param</span></th>
      <th class="num"><code>Δ_sub</code><br><span class="th-unit">(&le;0.05)</span></th>
      <th class="num"><code>ρ⊥</code> s200<br><span class="th-unit">[0.90, 1.15]</span></th>
      <th class="num">Max Ortho Err<br><span class="th-unit">(&le;1e-5)</span></th>
      <th>All Gates<br><span class="th-unit">oracle</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; <code>fp32_mt</code></strong></td>
      <td class="num">4.000</td>
      <td class="num">0.00000</td>
      <td class="num">1.0000</td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; <code>bf16_mt</code></strong></td>
      <td class="num">2.000</td>
      <td class="num">0.00527</td>
      <td class="num">1.0777</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; <code>coupled_int8_rtn_b128</code></td>
      <td class="num">1.008</td>
      <td class="num cell-bad-2">0.21969</td>
      <td class="num cell-bad-2">3.6471</td>
      <td class="num">1.57e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; <code>coupled_int8_sr_b64</code></td>
      <td class="num">1.016</td>
      <td class="num cell-bad-2">0.19737</td>
      <td class="num cell-bad-2">3.0135</td>
      <td class="num">1.55e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; <code>decoupled_bf16pr_int8_rtn_b64</code></strong></td>
      <td class="num cell-good-2">2.016</td>
      <td class="num cell-good-3"><strong>0.00640</strong></td>
      <td class="num cell-good-3"><strong>1.0025</strong></td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; <code>decoupled_bf16pr_int8_rtn_b128</code></strong></td>
      <td class="num cell-good-2">2.008</td>
      <td class="num cell-good-3"><strong>0.00635</strong></td>
      <td class="num cell-good-3"><strong>1.0030</strong></td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; <code>decoupled_bf16pr_int8_sr_b128</code></td>
      <td class="num">2.008</td>
      <td class="num">0.00681</td>
      <td class="num cell-good-2">1.0050</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Heavy-Tail &middot; <code>bf16_mt</code></td>
      <td class="num">2.000</td>
      <td class="num">0.01218</td>
      <td class="num">1.0157</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Heavy-Tail &middot; <code>coupled_int8_rtn_b64</code></td>
      <td class="num">1.016</td>
      <td class="num cell-bad-2">0.06957</td>
      <td class="num cell-bad-2">1.5005</td>
      <td class="num">1.55e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Heavy-Tail &middot; <code>decoupled_bf16pr_int8_rtn_b64</code></strong></td>
      <td class="num cell-good-2">2.016</td>
      <td class="num cell-good-2"><strong>0.01781</strong></td>
      <td class="num cell-good-3"><strong>1.0010</strong></td>
      <td class="num">1.54e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Heavy-Tail &middot; <code>decoupled_bf16pr_int8_rtn_b128</code></strong></td>
      <td class="num cell-good-2">2.008</td>
      <td class="num cell-good-3"><strong>0.01213</strong></td>
      <td class="num cell-good-3"><strong>1.0023</strong></td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
  </tbody>
</table>
</div>

*Note: In the oracle above, `r/d = 1/4` adds `1.00 B/2D-param` for `BF16 (P, R)` (total `2.008–2.016 B/2D-param`). At standard transformer rank ratios `r/d = 1/8` (table below), `BF16 (P, R)` drops to `0.333 B/2D-param` (`0.375` with `split_qkv=True`), bringing total decoupled 2D state down to **`1.341 B/2D-param`**.*

---

## 2. GPT-2 Memory Footprint (`124M → 1.0B`, `r/d = 1/8`, incl. `split_qkv`) {#memory-scaling}

Accounting for fixed `Emb32/LN32` protection on non-2D/embedding weights and comparing against full FP32-master AdamW (`12.00 B/p`), decoupled `BF16 (P, R) + INT8-RTN UE8M0 M⊥` at `r/d = 1/8` saves more than half the state of `FP32 Dion` at `1.0B` — with `split_qkv=True` adding only **`+0.035 GiB`** at `1.0B`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit">2D share &middot; rank <code>r</code></span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">GiB</span></th>
      <th class="num">FP32 Dion<br><span class="th-unit">GiB</span></th>
      <th class="num">BF16 Dion<br><span class="th-unit">GiB</span></th>
      <th class="num">Decoupled <code>b128</code><br><span class="th-unit">GiB (B/2D-p)</span></th>
      <th class="num">Decoupled <code>split_qkv</code><br><span class="th-unit">GiB</span></th>
      <th class="num">vs. AdamW<br><span class="th-unit">fused</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>124M</code></strong> <span class="cmp-note">68.2% &middot; <code>r=96</code></span></td>
      <td class="num">1.391</td>
      <td class="num">0.758</td>
      <td class="num">0.600</td>
      <td class="num cell-good-2"><strong>0.548</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">0.551</td>
      <td class="num">2.54&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong> <span class="cmp-note">85.1% &middot; <code>r=128</code></span></td>
      <td class="num">3.966</td>
      <td class="num">1.716</td>
      <td class="num">1.153</td>
      <td class="num cell-good-2"><strong>0.968</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">0.980</td>
      <td class="num">4.10&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong> <span class="cmp-note">91.4% &middot; <code>r=160</code></span></td>
      <td class="num">8.651</td>
      <td class="num">3.378</td>
      <td class="num">2.059</td>
      <td class="num cell-good-3"><strong>1.625</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">1.653</td>
      <td class="num">5.32&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong> <span class="cmp-note">91.9% &middot; <code>r=192</code></span></td>
      <td class="num">11.013</td>
      <td class="num">4.263</td>
      <td class="num">2.576</td>
      <td class="num cell-good-3"><strong>2.020</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">2.055</td>
      <td class="num cell-good-3"><strong>5.45&times;</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## 3. Zero-Spill Pure-PTX Blackwell Kernels & Live RTX 5070 Ti Results {#ptx-gpu-results}

[`zipsr_dion_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_ptx.py) emits **four fused pure-PTX kernels** (`quant`, `dequant`, `residual_quant`, `dequant_add_grad`) across both block sizes (`64`, `128`), `pdl = True/False`, and all five Blackwell targets (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`) — **80/80 cubins** compiling cleanly with **`19–32` registers**, **`0 B` spills**, **`0 B` shared memory**, and `100%` `fence=PASS` / `pdl=PASS`. Key implementation details caught across three adversarial review passes:

- **Single `m_perp_decay` site:** decay is applied exclusively inside `residual_quant`, never doubled inside `dequant_add_grad`.
- **Exact `NaN → +0.0f` parity:** `setp.nan.f32 → selp.f32 0.0f` prior to `absmax` reduction and quantisation matches NumPy bit-for-bit.
- **Overflow-free tile-uniform fast path:** 1D flattened grid (`4` warps/CTA), `u32` `div`/`rem` + `u64` byte offsets, and `sub.u32` + `setp.ge.u32` tile-uniform predicate guarding vectorised `v4.f32` / `v2.f32` loads and stores.

Live verification on **NVIDIA GeForce RTX 5070 Ti** (`sm_120a`, `Sleek v0.2.3`, `use_pdl=True`, `SLEEK_DSL_BLOCK=torch`) passed **100% bit-exact parity** on `quant`, `dequant`, and `residual_quant` (and `max_abs ≤ 4.77e-7` on FMA `dequant_add_grad`) across aligned `(16×256)` and non-multiple-of-128 tail shapes `(17×133, 5×65, 3×bs)` with edge-case rows (`-0.0`, `NaN`, `±Inf`, `FLT_MAX`, ties-to-even, all-zero `UE8M0=127` blocks):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Matrix Shape &amp; Block<br><span class="th-unit">RTX 5070 Ti &middot; <code>sm_120a</code></span></th>
      <th class="num"><code>residual_quant</code><br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th class="num"><code>dequant_add_grad</code><br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th>Residency<br><span class="th-unit">48 MiB L2 vs. GDDR7</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>4096 × 1024</code> &middot; <strong><code>b64</code></strong></td>
      <td class="num">0.0167 <span class="cmp-note">(2,265.0 GB/s)</span></td>
      <td class="num">0.0449 <span class="cmp-note">(1,216.9 GB/s)</span></td>
      <td>L2-resident</td>
    </tr>
    <tr>
      <td class="nowrap"><code>4096 × 1024</code> &middot; <strong><code>b128</code></strong></td>
      <td class="num cell-good-2">0.0162 <span class="cmp-note">(2,332.8 GB/s)</span></td>
      <td class="num">0.0470 <span class="cmp-note">(1,161.5 GB/s)</span></td>
      <td>L2-resident</td>
    </tr>
    <tr>
      <td class="nowrap"><code>6144 × 1536</code> &middot; <strong><code>b64</code></strong></td>
      <td class="num cell-good-2">0.0970 <span class="cmp-note">(876.7 GB/s &middot; 98%)</span></td>
      <td class="num cell-good-2"><strong>0.1516</strong> <span class="cmp-note">(810.1 GB/s &middot; 90%)</span></td>
      <td>HBM-resident</td>
    </tr>
    <tr>
      <td class="nowrap"><code>6144 × 1536</code> &middot; <strong><code>b128</code></strong></td>
      <td class="num cell-good-3"><strong>0.0951</strong> <span class="cmp-note">(893.4 GB/s &middot; 99.7%)</span></td>
      <td class="num cell-warn-1">0.2347 <span class="cmp-note">(523.0 GB/s)</span></td>
      <td>HBM-resident</td>
    </tr>
  </tbody>
</table>
</div>

*Honest hardware catch:* On `6144×1536` HBM-resident tensors, `residual_quant_b128` saturates GDDR7 at **`893.4 GB/s` (`99.7%` of peak)**, whilst `dequant_add_grad_b128` drops to **`523.0 GB/s`** vs. **`810.1 GB/s`** on `b64` (`1.55×` slower). That points to higher per-lane working-set / wave pressure inside the `4`-element `dequant_add_grad` path; tuning it (or defaulting to `b64` for `dequant_add_grad`) is queued in [§5](#pending-work).

---

## 4. Reproducibility & Files {#reproducibility}

All code, oracle results, CPU/PTX tests, and live RTX 5070 Ti receipts live in [`ologan/sleek-experiments/zipsr-dion`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-dion) (strictly zero PyTorch, `SLEEK_DSL_BLOCK=torch`):

- **Oracle & memory breakdown:** [`zipsr_dion_oracle.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_oracle.py), [`results_zipsr_dion_oracle.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_oracle.json).
- **Pure-PTX kernels & tests:** [`zipsr_dion_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_ptx.py), [`test_zipsr_dion_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/test_zipsr_dion_cpu.py) (`7 passed`), [`test_zipsr_dion_gpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/test_zipsr_dion_gpu.py), [`results_zipsr_dion_gpu_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_gpu_rtx5070ti.json).

---

## 5. Pending Work {#pending-work}

1. **Tune `dequant_add_grad_b128`:** <span class="badge badge-draft">Pending</span> Close the `523.0 → 810+ GB/s` gap vs. `b64` on `6144×1536` HBM-resident tensors (inspect with `ncu` on local RTX 5070 Ti).
2. **End-to-end GPT-2 FineWeb-10B integration:** <span class="badge badge-draft">Pending</span> Wire the decoupled `(P, R) + M⊥` kernels into a full single-`CUDAGraph` training loop and run controlled `124M / 355M` convergence ablations vs. `FP32 Dion` and `ZipSR-Muon`.
