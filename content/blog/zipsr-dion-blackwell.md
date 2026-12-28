---
title: "ZipSR-Dion on Blackwell: Fixing Coupled Block-Scale Inflation with Decoupled BF16 (P, R) + INT8-RTN M⊥"
slug: "zipsr-dion-blackwell"
date: 2026-12-28T11:40:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Part 3 of our Blackwell Optimiser Compression Trilogy with A2O Labs: how coupled block-scale inflation crushes Dion's orthogonal residual M⊥, why decoupling BF16 (P, R) + INT8-RTN UE8M0 M⊥ drops ρ⊥ from 3.55 to 1.0025 (beating BF16 M_t), 120/120 zero-spill pure-PTX Blackwell kernels (FP32 & BF16 I/O), 5/5 A2O SHA-256 golden parity, and 1.77×–1.89× faster cold-L2 BF16-I/O on RTX 5070 Ti."
displayTags: ["blackwell", "optimisers", "dion", "quantisation", "ptx"]
---
<div class="callout callout-warn" role="note" aria-label="Unlisted review draft notice">
  <p><span class="badge badge-draft">Unlisted Draft &middot; A2O Labs Review</span> Part 3 of our Blackwell Optimiser Compression Trilogy follows up directly on the coupled block-scale inflation lead from <a href="/blog/zipsr-muon-blackwell/">ZipSR-Muon on Blackwell (with A2O Labs)</a>. All oracle, golden-hash, and live RTX 5070 Ti cold-L2 <code>CUDAGraph</code> receipts live in <a href="https://github.com/ologan/sleek-experiments/tree/main/zipsr-dion"><code>sleek-experiments/zipsr-dion/</code></a> (Sleek <code>v0.2.3</code>, zero PyTorch).</p>
</div>

Try weighing a **bowling ball and a feather on the same bathroom scale** and you will lose every digit of the feather's weight. That is exactly what happens when you quantise **Dion**'s full momentum buffer `M_t = μ·P·Rᵀ + M⊥` with one shared `UE8M0` exponent: the `11×–46×` larger rank-`r` projection `μ·P·Rᵀ` hijacks every block scale, crushing the orthogonal error-feedback residual `M⊥` down to two or three noisy bits. **Decouple the two pieces** — keep low-rank `(P, R)` in `BF16` and give `M⊥` its own deterministic `INT8-RTN + UE8M0` scale — and the orthogonal energy blow-up collapses straight from **`3.55×` down to `1.0025`**, beating full `BF16 M_t` (`1.0777`) by over `25×` on excess error.

**TL;DR (all measurements live on Sleek `v0.2.3`, zero PyTorch):**

- **Decoupling beats full `BF16 M_t` at zero damping (`m_perp_decay = 1.0`):** Drops spiked `ρ⊥` from **`3.5455 / 3.6471` (FAIL)** down to **`1.0025` (`b64`) / `1.0030` (`b128`)** — tighter than `BF16 M_t` (`1.0777`) — and cuts subspace drift `Δ_sub` **`34.6×`** (`0.2197 → 0.00635`).
- **`5.45×` smaller `1.0B` optimiser state vs. FP32 AdamW (`2.11×` vs. FP32 Dion):** At standard transformer rank `r/d = 1/8`, decoupled 2D state takes **`1.341 B/2D-param`** (`2.020 GiB` full `1.0B` model incl. `Emb32/LN32`; `split_qkv=True` adds only `+0.035 GiB`).
- **`120/120` zero-spill pure-PTX Blackwell kernels (`6` kernels × `b64/b128` × `5` targets × PDL `0/1`):** Verified at **`0.0` bit-exact live GPU parity** across all 6/6 kernels (FP32-I/O + BF16-I/O) and **`5/5` A2O Labs SHA-256 golden-block parity** on RTX 5070 Ti (`sm_120a`).
- **`ncu` solved the `b128` mystery + BF16-I/O cuts latency `1.77×–1.89×`:** `ncu` proved `dequant_add_grad_b128` already runs at **`93.79%` DRAM speed-of-light (`827.5 GB/s`)** (the earlier `523 GB/s` reading was an eager Python loop artefact). Cold-L2 `CUDAGraph` BF16-I/O (`5 / 7 B/el` vs. `9 / 13 B/el`) cuts `6144×1536` latency from `0.111 / 0.156 ms` down to **`0.061 / 0.084 ms`** (`769–797 GB/s`).

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.0025</div>
    <div class="metric-label">Decoupled <code>ρ⊥</code> (<code>b64</code> spiked)<br>vs. <code>3.5455</code> coupled &middot; <code>1.0777</code> BF16</div>
  </div>
  <div class="metric">
    <div class="metric-val">5.45&times;</div>
    <div class="metric-label">1.0B state vs. FP32 AdamW<br><code>2.020 GiB</code> (<code>2.11&times;</code> vs. FP32 Dion)</div>
  </div>
  <div class="metric">
    <div class="metric-val">1.89&times;</div>
    <div class="metric-label">Faster BF16-I/O pure-PTX<br><code>0.037 / 0.084 ms</code> cold-L2 &middot; <code>93.8%</code> SOL</div>
  </div>
  <div class="metric">
    <div class="metric-val">5/5 &amp; 6/6</div>
    <div class="metric-label">Live RTX 5070 Ti exact parity<br>A2O SHA-256 golden &middot; <code>0.0</code> max abs</div>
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
    <a class="trilogy-card" href="/blog/zipsr-muon-blackwell/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2 · Muon</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon (INT8-RTN + UE8M0)</div>
      <div class="trilogy-card-metric">3.008 B/2D-p · +0.0023 nat · 5/5 SHA-256</div>
      <p class="trilogy-card-takeaway">Why 4-bit Muon hits an orthogonalisation wall, how shared INT8-RTN + UE8M0 + Polar Express shatters it, and live 1.0B 16 GiB fit.</p>
      <span class="trilogy-card-cta">Read draft &rarr;</span>
    </a>
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 3 · Dion</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Dion (Decoupled M⊥)</div>
      <div class="trilogy-card-metric">ρ⊥ 1.0025 · 1.341 B/2D-p · 1.89× BF16-I/O</div>
      <p class="trilogy-card-takeaway">Fixing coupled block-scale inflation with decoupled BF16 (P, R) + INT8-RTN M⊥ and 120/120 zero-spill pure-PTX Blackwell kernels.</p>
    </div>
  </div>
</nav>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; solving coupled block-scale inflation in Dion and shipping zero-spill Blackwell FP32-I/O &amp; BF16-I/O pure-PTX kernels:</p>
  <ol>
    <li><a href="#coupled-scale-inflation">Why coupled <code>INT8 + UE8M0</code> fails Dion (and how decoupling fixes it)</a></li>
    <li><a href="#memory-scaling">GPT-2 memory footprint (<code>124M &rarr; 1.0B</code>, <code>r/d = 1/8</code>, incl. <code>split_qkv</code>)</a></li>
    <li><a href="#ptx-gpu-results"><code>120/120</code> zero-spill pure-PTX kernels, <code>ncu</code> SOL proof &amp; cold-L2 BF16-I/O results</a></li>
    <li><a href="#reproducibility">Reproducibility, raw JSON receipts &amp; next step</a></li>
  </ol>
</nav>

---

## 1. Why Coupled `INT8 + UE8M0` Fails Dion (and How Decoupling Fixes It) {#coupled-scale-inflation}

In Dion, each step splits the momentum buffer into a large rank-`r` component `μ·P·Rᵀ` and an undamped orthogonal error-feedback residual `M⊥ = M_t − μ·P·Rᵀ`. In our 200-step clean-room stress oracle (`d = 256, r = 64, μ = 0.95, m_perp_decay = 1.0`, `seed = 20261228`), the norm ratio `‖μ·P·Rᵀ‖ / ‖M⊥‖` sits between **`11.0×` and `20.6×`** under heavy-tail stress (Student-`t` + spikes) and **`24.5×` to `45.9×`** in the well-gapped spiked regime.

When `M_t` is quantised as a single coupled `INT8-RTN + UE8M0` tensor, the dominant rank-`r` term dictates the power-of-two `UE8M0` block scale `s = 2^(e−127)`, stripping `4–6` bits of mantissa from `M⊥` and feeding undamped quantisation error straight back into the orthogonal complement (`ρ⊥ = 3.55–3.65×` spiked, `1.50×` heavy-tail). Keeping `(P, R)` in `BF16` and applying deterministic `INT8-RTN + UE8M0` (`cvt.rni.s32.f32`, `UE8M0 = 127` zero sentinel, `NaN → +0.0f`) **solely to `M⊥`** hands the residual its own exponent and restores full 7-bit precision:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel ZipSR-Dion figure: left panel illustrates coupled versus decoupled UE8M0 block scaling showing how rank-r mu P R transpose hijacks a shared exponent while decoupling gives M_perp full 7-bit precision; right panel plots 200-step well-gapped spiked rho_perp trajectories where coupled INT8 blows up to 3.55-3.65 while decoupled INT8-RTN sits flat at 1.0025-1.0030, tighter than BF16 M_t at 1.0777">
<svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="20" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600"><tspan fill="var(--color-fail)" text-decoration="underline">Coupled</tspan> vs. <tspan fill="var(--color-ok)" text-decoration="underline">Decoupled</tspan> UE8M0 Scaling</text>
  <text x="20" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3">THE BOWLING BALL &amp; FEATHER PROBLEM · 11×–46× SCALE RATIO</text>
  <text x="516" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">Orthogonal Energy <tspan fill="var(--color-ok)" text-decoration="underline">ρ⊥</tspan> (Well-Gapped Spiked)</text>
  <text x="516" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3">200 STEPS · ZERO DAMPING (m_perp_decay = 1.0) · GATE [0.90, 1.15]</text>
  <rect x="20" y="58" width="424" height="90" fill="var(--color-fail-tint)" stroke="var(--color-fail)" stroke-width="1"/>
  <text x="32" y="75" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.6" font-weight="600">COUPLED M_t = μ·P·Rᵀ + M⊥  (ONE SHARED UE8M0 SCALE)</text>
  <rect x="32" y="84" width="320" height="24" fill="var(--color-fail)"/>
  <text x="192" y="99" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="middle">μ·P·Rᵀ (25×–46× larger · sets block UE8M0 scale!)</text>
  <rect x="356" y="84" width="76" height="24" fill="var(--color-surface-elevated)" stroke="var(--color-fail)" stroke-width="1" stroke-dasharray="3 2"/>
  <text x="394" y="99" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.7" font-weight="600" text-anchor="middle">M⊥ (2–3b!)</text>
  <text x="32" y="125" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8">Shared exponent crushes M⊥ to ~4 quantisation levels → undamped</text>
  <text x="32" y="138" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="7.9" font-weight="600">error feedback inflates ρ⊥ to 3.55–3.65× and Δ_sub to 0.220 (FAIL)</text>
  <line x1="232" y1="148" x2="232" y2="160" stroke="var(--color-ok)" stroke-width="1.6"/>
  <polygon points="227,157 237,157 232,164" fill="var(--color-ok)"/>
  <rect x="20" y="164" width="424" height="98" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1"/>
  <text x="32" y="181" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600">DECOUPLED: BF16 (P, R) + INT8-RTN UE8M0 M⊥  (OWN SCALE)</text>
  <rect x="32" y="191" width="164" height="26" fill="var(--color-ink-slate)"/>
  <text x="114" y="207" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">BF16 (P, R) · 0.33 B/2D-p</text>
  <text x="209" y="208" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="11.0" font-weight="600" text-anchor="middle">+</text>
  <rect x="222" y="191" width="210" height="26" fill="var(--color-ok)"/>
  <text x="327" y="207" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">INT8-RTN M⊥ · full [−127,+127]</text>
  <text x="32" y="234" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8">M⊥ gets its own UE8M0 exponent → full 7-bit mantissa precision!</text>
  <text x="32" y="247" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600">ρ⊥ drops to 1.0025 (beats BF16 M_t 1.0777) · Δ_sub 0.00635 (PASS)</text>
  <text x="232" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">Total decoupled 2D state at r/d = 1/8: 1.341 B/2D-param</text>
  <rect x="516.0" y="58.0" width="370.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="516.5" y="230.8" width="369.0" height="16.0" fill="var(--color-ok-tint)"/>
  <line x1="516.0" y1="230.8" x2="886.0" y2="230.8" stroke="var(--color-ok)" stroke-width="0.9" stroke-dasharray="4 3"/>
  <line x1="516.0" y1="240.4" x2="886.0" y2="240.4" stroke="var(--color-ok)" stroke-width="0.8"/>
  <text x="508.0" y="243.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.0</text>
  <line x1="516.0" y1="208.4" x2="886.0" y2="208.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="508.0" y="211.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">1.5</text>
  <line x1="516.0" y1="176.4" x2="886.0" y2="176.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="508.0" y="179.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2.0</text>
  <line x1="516.0" y1="144.4" x2="886.0" y2="144.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="508.0" y="147.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2.5</text>
  <line x1="516.0" y1="112.4" x2="886.0" y2="112.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="508.0" y="115.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3.0</text>
  <line x1="516.0" y1="80.4" x2="886.0" y2="80.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="508.0" y="83.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3.5</text>
  <text x="516.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0</text>
  <line x1="608.5" y1="58.0" x2="608.5" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="608.5" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">50</text>
  <line x1="701.0" y1="58.0" x2="701.0" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="701.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">100</text>
  <line x1="793.5" y1="58.0" x2="793.5" y2="250.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="793.5" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">150</text>
  <text x="886.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">200</text>
  <polyline points="516.0,240.4 608.5,114.5 701.0,92.1 886.0,71.0" stroke="var(--color-fail)" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="608.5" cy="114.5" r="2.8" fill="var(--color-fail)"/>
  <circle cx="701.0" cy="92.1" r="2.8" fill="var(--color-fail)"/>
  <circle cx="886.0" cy="71.0" r="2.8" fill="var(--color-fail)"/>
  <text x="880.0" y="65.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">Coupled RTN b128: 3.65 (FAIL)</text>
  <polyline points="516.0,240.4 608.5,130.7 701.0,101.4 886.0,77.5" stroke="var(--color-fail)" stroke-width="1.7" stroke-dasharray="4 2" stroke-linejoin="round"/>
  <circle cx="608.5" cy="130.7" r="2.8" fill="var(--color-fail)"/>
  <circle cx="701.0" cy="101.4" r="2.8" fill="var(--color-fail)"/>
  <circle cx="886.0" cy="77.5" r="2.8" fill="var(--color-fail)"/>
  <polyline points="516.0,240.4 608.5,146.3 701.0,126.8 886.0,111.5" stroke="var(--color-warn)" stroke-width="1.8" stroke-dasharray="3 2" stroke-linejoin="round"/>
  <circle cx="608.5" cy="146.3" r="2.8" fill="var(--color-warn)"/>
  <circle cx="701.0" cy="126.8" r="2.8" fill="var(--color-warn)"/>
  <circle cx="886.0" cy="111.5" r="2.8" fill="var(--color-warn)"/>
  <text x="880.0" y="133.5" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">Coupled SR b64: 3.01 (FAIL)</text>
  <polyline points="516.0,240.4 608.5,237.7 701.0,236.1 886.0,235.4" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <circle cx="608.5" cy="237.7" r="2.8" fill="var(--color-ink-slate)"/>
  <circle cx="701.0" cy="236.1" r="2.8" fill="var(--color-ink-slate)"/>
  <circle cx="886.0" cy="235.4" r="2.8" fill="var(--color-ink-slate)"/>
  <text x="880.0" y="225.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">BF16 M_t: 1.078</text>
  <polyline points="516.0,240.4 608.5,240.4 701.0,240.3 886.0,240.2" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="608.5" cy="240.4" r="2.8" fill="var(--color-ok)"/>
  <circle cx="701.0" cy="240.3" r="2.8" fill="var(--color-ok)"/>
  <circle cx="886.0" cy="240.2" r="2.8" fill="var(--color-ok)"/>
  <text x="880.0" y="252.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">Decoupled INT8-RTN: 1.003</text>
  <text x="701" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">Dion oracle step (d=256, r=64, μ=0.95 · green band = [0.90, 1.15])</text>
  <line x1="20" y1="298" x2="886" y2="298" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="24" y1="313" x2="44" y2="313" stroke="var(--color-ok)" stroke-width="2.6"/>
  <text x="50" y="316" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1">Decoupled BF16 (P,R) + INT8-RTN M⊥ (1.0025 / 1.0030)</text>
  <line x1="398" y1="313" x2="418" y2="313" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="5 2"/>
  <text x="424" y="316" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1">BF16 M_t (1.078)</text>
  <line x1="550" y1="313" x2="570" y2="313" stroke="var(--color-fail)" stroke-width="2.2"/>
  <text x="576" y="316" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.1">Coupled INT8-RTN (3.55–3.65 FAIL)</text>
  <text x="24" y="334" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.8">Note: Both our stress oracle (25–46× ratio → 3.55–3.65) and A2O Labs’ oracle (~20× ratio → 1.28–1.31) collapse to identical decoupled ρ⊥ = 1.0025.</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1.</strong> Left: the &ldquo;bowling ball and feather&rdquo; mechanism behind coupled block-scale inflation vs. decoupled <code>BF16 (P, R) + INT8-RTN UE8M0 M&perp;</code>. Right: 200-step well-gapped spiked <code>&rho;&perp;</code> trajectories from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_oracle.json"><code>results_zipsr_dion_oracle.json</code></a> — decoupling collapses <code>&rho;&perp;</code> from <code>3.65</code> straight to <code>1.0030</code>, hugging the ideal <code>1.00</code> line inside the <code>[0.90, 1.15]</code> gate.</figcaption>
</figure>

*Reconciling across both oracles:* In [Part 2 §6.2](/blog/zipsr-muon-blackwell/#cross-stack-and-dion), A2O Labs' oracle (`~20×` signal/residual ratio) reported coupled `ρ⊥ = 1.280 / 1.308` (`BF16 M_t = 1.020`, decoupled `Δ_sub = 0.0048`), whereas our steeper clean-room stress oracle (`24.5×–45.9×` ratio) drives coupled `ρ⊥` higher to `3.5455 / 3.6471` (`BF16 M_t = 1.0777`, decoupled `Δ_sub = 0.00635`); under **both** oracles, decoupling collapses `ρ⊥` to the exact same **`1.0025`**.

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Regime &amp; Compression Scheme<br><span class="th-unit">200 steps &middot; <code>d=256, r=64, μ=0.95, decay=1.0</code></span></th>
      <th class="num">2D State<br><span class="th-unit">B/param</span></th>
      <th class="num"><code>Δ_sub</code><br><span class="th-unit">(&le;0.05)</span></th>
      <th class="num"><code>ρ⊥</code> s200<br><span class="th-unit">[0.90, 1.15]</span></th>
      <th class="num">Max Ortho<br><span class="th-unit">(&le;1e-5)</span></th>
      <th>Oracle<br><span class="th-unit">3 gates</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap">Spiked &middot; FP32 Reference <span class="cmp-note"><code>fp32_mt</code></span></td>
      <td class="num">4.000</td>
      <td class="num">0.00000</td>
      <td class="num">1.0000</td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; Full BF16 Momentum <span class="cmp-note"><code>bf16_mt</code></span></td>
      <td class="num">2.000</td>
      <td class="num">0.00527</td>
      <td class="num">1.0777</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; Coupled INT8-RTN (b128) <span class="cmp-note"><code>coupled_int8_rtn_b128</code></span></td>
      <td class="num">1.008</td>
      <td class="num cell-bad-2">0.21969</td>
      <td class="num cell-bad-2">3.6471</td>
      <td class="num">1.57e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; Coupled INT8-SR (b64) <span class="cmp-note"><code>coupled_int8_sr_b64</code></span></td>
      <td class="num">1.016</td>
      <td class="num cell-bad-2">0.19737</td>
      <td class="num cell-bad-2">3.0135</td>
      <td class="num">1.55e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; Decoupled BF16 + INT8-RTN (b64)</strong> <span class="cmp-note"><code>decoupled_bf16pr_int8_rtn_b64</code></span></td>
      <td class="num cell-good-2">2.016</td>
      <td class="num cell-good-3"><strong>0.00640</strong></td>
      <td class="num cell-good-3"><strong>1.0025</strong></td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Spiked &middot; Decoupled BF16 + INT8-RTN (b128)</strong> <span class="cmp-note"><code>decoupled_bf16pr_int8_rtn_b128</code></span></td>
      <td class="num cell-good-2">2.008</td>
      <td class="num cell-good-3"><strong>0.00635</strong></td>
      <td class="num cell-good-3"><strong>1.0030</strong></td>
      <td class="num">1.56e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Spiked &middot; Decoupled BF16 + INT8-SR (b128) <span class="cmp-note"><code>decoupled_bf16pr_int8_sr_b128</code></span></td>
      <td class="num">2.008</td>
      <td class="num">0.00681</td>
      <td class="num cell-good-2">1.0050</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Heavy-Tail &middot; Full BF16 Momentum <span class="cmp-note"><code>bf16_mt</code></span></td>
      <td class="num">2.000</td>
      <td class="num">0.01218</td>
      <td class="num">1.0157</td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap">Heavy-Tail &middot; Coupled INT8-RTN (b64) <span class="cmp-note"><code>coupled_int8_rtn_b64</code></span></td>
      <td class="num">1.016</td>
      <td class="num cell-bad-2">0.06957</td>
      <td class="num cell-bad-2">1.5005</td>
      <td class="num">1.55e-7</td>
      <td class="cell-no">FAIL</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Heavy-Tail &middot; Decoupled BF16 + INT8-RTN (b64)</strong> <span class="cmp-note"><code>decoupled_bf16pr_int8_rtn_b64</code></span></td>
      <td class="num cell-good-2">2.016</td>
      <td class="num cell-good-2"><strong>0.01781</strong></td>
      <td class="num cell-good-3"><strong>1.0010</strong></td>
      <td class="num">1.54e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Heavy-Tail &middot; Decoupled BF16 + INT8-RTN (b128)</strong> <span class="cmp-note"><code>decoupled_bf16pr_int8_rtn_b128</code></span></td>
      <td class="num cell-good-2">2.008</td>
      <td class="num cell-good-3"><strong>0.01213</strong></td>
      <td class="num cell-good-3"><strong>1.0023</strong></td>
      <td class="num">1.55e-7</td>
      <td class="cell-yes">PASS</td>
    </tr>
  </tbody>
</table>
</div>

*In the square oracle (`r/d = 1/4`), `BF16 (P, R)` adds `1.00 B/2D-param`. At standard transformer rank ratios `r/d = 1/8` below, `BF16 (P, R)` drops to `0.333 B/2D-param` (`0.375` with `split_qkv=True`), bringing total decoupled 2D state down to **`1.341 B/2D-param`**.*

---

## 2. GPT-2 Memory Footprint (`124M → 1.0B`, `r/d = 1/8`, incl. `split_qkv`) {#memory-scaling}

Including full `Emb32/LN32` FP32 protection on embeddings and 1D parameters, decoupled `BF16 (P, R) + INT8-RTN UE8M0 M⊥` cuts `1.0B` optimiser state **`5.45×`** vs. FP32 AdamW (**`2.11×`** vs. FP32 Dion) — with `split_qkv=True` adding only **`+0.035 GiB`** at `1.0B`:

<figure class="figure-plate figure-plate-wide">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel ZipSR-Dion scaling and RTX 5070 Ti performance figure: left panel compares GPT-2 optimiser state from 124M to 1.0B showing decoupled b128 shrinking 1.0B state from 11.01 GiB FP32 AdamW and 4.26 GiB FP32 Dion down to 2.02 GiB; right panel plots live cold-L2 CUDAGraph latencies on RTX 5070 Ti 6144x1536 showing BF16-I/O pure-PTX kernels running 1.80 to 1.85 times faster than FP32-I/O at 769 to 789 GB/s">
<svg viewBox="0 0 920 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="58" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">GPT-2 <tspan fill="var(--color-ok)" text-decoration="underline">Optimiser State</tspan> (124M → 1.0B, r/d = 1/8)</text>
  <text x="58" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3">FULL MODEL INCL. EMB32/LN32 · 5.45× LESS THAN ADAMW AT 1.0B</text>
  <text x="506" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">RTX 5070 Ti Cold-L2: <tspan fill="var(--color-ok)" text-decoration="underline">BF16-I/O</tspan> vs. FP32-I/O</text>
  <text x="506" y="40" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3">6144×1536 CUDAGRAPH (64 MiB FLUSH) · 93.8% NCU DRAM SOL · 0.0 PARITY</text>
  <rect x="58.0" y="58.0" width="376.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="50.0" y="253.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0G</text>
  <line x1="58.0" y1="202.8" x2="434.0" y2="202.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="206.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3G</text>
  <line x1="58.0" y1="155.6" x2="434.0" y2="155.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="158.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">6G</text>
  <line x1="58.0" y1="108.4" x2="434.0" y2="108.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="111.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">9G</text>
  <line x1="58.0" y1="61.1" x2="434.0" y2="61.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="50.0" y="64.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">12G</text>
  <rect x="71.0" y="228.1" width="16.0" height="21.9" fill="var(--color-bar-3)"/>
  <rect x="89.0" y="238.1" width="16.0" height="11.9" fill="var(--color-ink-slate)"/>
  <rect x="107.0" y="240.6" width="16.0" height="9.4" fill="var(--color-warn)"/>
  <rect x="125.0" y="241.4" width="16.0" height="8.6" fill="var(--color-ok)"/>
  <text x="79.0" y="224.1" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">1.4</text>
  <text x="133.0" y="237.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">0.55</text>
  <text x="105.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">124M</text>
  <text x="105.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">2.54× vs AdamW</text>
  <rect x="165.0" y="187.6" width="16.0" height="62.4" fill="var(--color-bar-3)"/>
  <rect x="183.0" y="223.0" width="16.0" height="27.0" fill="var(--color-ink-slate)"/>
  <rect x="201.0" y="231.8" width="16.0" height="18.2" fill="var(--color-warn)"/>
  <rect x="219.0" y="234.8" width="16.0" height="15.2" fill="var(--color-ok)"/>
  <text x="173.0" y="183.6" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">4.0</text>
  <text x="227.0" y="230.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">0.97</text>
  <text x="199.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">355M</text>
  <text x="199.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">4.10× vs AdamW</text>
  <rect x="259.0" y="113.9" width="16.0" height="136.1" fill="var(--color-bar-3)"/>
  <rect x="277.0" y="196.8" width="16.0" height="53.2" fill="var(--color-ink-slate)"/>
  <rect x="295.0" y="217.6" width="16.0" height="32.4" fill="var(--color-warn)"/>
  <rect x="313.0" y="224.4" width="16.0" height="25.6" fill="var(--color-ok)"/>
  <text x="267.0" y="109.9" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">8.7</text>
  <text x="321.0" y="220.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">1.62</text>
  <text x="293.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">774M</text>
  <text x="293.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">5.32× vs AdamW</text>
  <rect x="353.0" y="76.7" width="16.0" height="173.3" fill="var(--color-bar-3)"/>
  <rect x="371.0" y="182.9" width="16.0" height="67.1" fill="var(--color-ink-slate)"/>
  <rect x="389.0" y="209.5" width="16.0" height="40.5" fill="var(--color-warn)"/>
  <rect x="407.0" y="218.2" width="16.0" height="31.8" fill="var(--color-ok)"/>
  <text x="361.0" y="72.7" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">11.0</text>
  <text x="415.0" y="214.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">2.02</text>
  <text x="387.0" y="264" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="387.0" y="276" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">5.45× vs AdamW</text>
  <rect x="66" y="65" width="184" height="31" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.85"/>
  <text x="158" y="77" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">1.0B: 2.02 GiB (1.341 B/2D-p)</text>
  <text x="158" y="89" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">2.11× vs FP32 Dion · split_qkv +35 MiB</text>
  <text x="246" y="294" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" text-anchor="middle">Model scale · state GiB (bars: AdamW / FP32 Dion / BF16 Dion / Decoupled)</text>
  <rect x="610.0" y="58.0" width="276.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="610.0" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0.00 ms</text>
  <line x1="684.6" y1="58.0" x2="684.6" y2="250.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="684.6" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0.05 ms</text>
  <line x1="759.2" y1="58.0" x2="759.2" y2="250.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="759.2" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0.10 ms</text>
  <line x1="833.8" y1="58.0" x2="833.8" y2="250.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="833.8" y="264" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">0.15 ms</text>
  <text x="604.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">rq FP32 b128 (9 B/el)</text>
  <rect x="610.0" y="67.5" width="165.0" height="17.0" fill="var(--color-ink-slate)"/>
  <text x="780.0" y="79.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="start">0.111 ms · 769 GB/s</text>
  <text x="604.0" y="110.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">rq BF16 b128 (5 B/el)</text>
  <rect x="610.0" y="98.5" width="91.7" height="17.0" fill="var(--color-ok)"/>
  <text x="706.7" y="110.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="start">0.061 ms · 1.80× faster</text>
  <text x="604.0" y="141.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">da FP32 b64 (13 B/el)</text>
  <rect x="610.0" y="129.5" width="232.2" height="17.0" fill="var(--color-bar-3)"/>
  <text x="837.2" y="141.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="end">0.156 ms · 789 GB/s</text>
  <text x="604.0" y="172.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">da FP32 b128 (13 B/el)</text>
  <rect x="610.0" y="160.5" width="232.2" height="17.0" fill="var(--color-ink-slate)"/>
  <text x="837.2" y="172.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="end">0.156 ms · 789 GB/s</text>
  <text x="604.0" y="203.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">da BF16 b64 (7 B/el)</text>
  <rect x="610.0" y="191.5" width="125.3" height="17.0" fill="var(--color-ok)"/>
  <text x="740.3" y="203.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="start">0.084 ms · 1.85× faster</text>
  <text x="604.0" y="234.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">da BF16 b128 (7 B/el)</text>
  <rect x="610.0" y="222.5" width="128.3" height="17.0" fill="var(--color-ok)"/>
  <text x="743.3" y="234.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="start">0.086 ms · 1.81× faster</text>
  <text x="748" y="280" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">Cold-L2 median latency (ms · lower is better · peak GDDR7 = 896 GB/s)</text>
  <line x1="58" y1="310" x2="886" y2="310" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="58" y="321" width="11" height="8" fill="var(--color-bar-3)"/>
  <text x="74" y="328" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0">FP32 AdamW / FP32 b64</text>
  <rect x="218" y="321" width="11" height="8" fill="var(--color-ink-slate)"/>
  <text x="234" y="328" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.0">FP32 Dion / FP32 b128</text>
  <rect x="378" y="321" width="11" height="8" fill="var(--color-warn)"/>
  <text x="394" y="328" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.0">BF16 Dion</text>
  <rect x="478" y="321" width="11" height="8" fill="var(--color-ok)"/>
  <text x="494" y="328" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0">Decoupled b128 / BF16-I/O PTX (1.80×–1.85× faster)</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Left: full-model GPT-2 optimiser state scaling at <code>r/d = 1/8</code> (incl. <code>Emb32/LN32</code>) from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_oracle.json"><code>results_zipsr_dion_oracle.json</code></a>. Right: live cold-L2 <code>CUDAGraph</code> latency on RTX 5070 Ti (<code>6144&times;1536</code>, <code>64 MiB</code> flush) from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_gpu_rtx5070ti.json"><code>results_zipsr_dion_gpu_rtx5070ti.json</code></a> — switching from FP32-I/O to BF16-I/O cuts latency <code>1.80&times;&ndash;1.85&times;</code> while sustaining <code>769&ndash;789 GB/s</code> (<code>93.8%</code> <code>ncu</code> DRAM SOL).</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale<br><span class="th-unit">2D share &middot; rank <code>r</code></span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">GiB</span></th>
      <th class="num">FP32 Dion<br><span class="th-unit">GiB</span></th>
      <th class="num">BF16 Dion<br><span class="th-unit">GiB</span></th>
      <th class="num">Decoupled <code>b128</code><br><span class="th-unit">GiB (B/2D-p)</span></th>
      <th class="num">With <code>split_qkv</code><br><span class="th-unit">GiB</span></th>
      <th class="num">vs. AdamW<br><span class="th-unit">vs. FP32 Dion</span></th>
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
      <td class="num">2.54&times; <span class="cmp-note">(1.38&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code></strong> <span class="cmp-note">85.1% &middot; <code>r=128</code></span></td>
      <td class="num">3.966</td>
      <td class="num">1.716</td>
      <td class="num">1.153</td>
      <td class="num cell-good-2"><strong>0.968</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">0.980</td>
      <td class="num">4.10&times; <span class="cmp-note">(1.77&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>774M</code></strong> <span class="cmp-note">91.4% &middot; <code>r=160</code></span></td>
      <td class="num">8.651</td>
      <td class="num">3.378</td>
      <td class="num">2.059</td>
      <td class="num cell-good-3"><strong>1.625</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">1.653</td>
      <td class="num">5.32&times; <span class="cmp-note">(2.08&times;)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>1.0B</code></strong> <span class="cmp-note">91.9% &middot; <code>r=192</code></span></td>
      <td class="num">11.013</td>
      <td class="num">4.263</td>
      <td class="num">2.576</td>
      <td class="num cell-good-3"><strong>2.020</strong> <span class="cmp-note">(1.341)</span></td>
      <td class="num">2.055</td>
      <td class="num cell-good-3"><strong>5.45&times;</strong> <span class="cmp-note">(<strong>2.11&times;</strong>)</span></td>
    </tr>
  </tbody>
</table>
</div>

---

## 3. `120/120` Zero-Spill Pure-PTX Kernels, `ncu` Proof & Cold-L2 BF16-I/O Speedup {#ptx-gpu-results}

[`zipsr_dion_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_ptx.py) emits **six fused pure-PTX 8.8 kernels** (`quant`, `dequant`, `residual_quant`, `dequant_add_grad`, plus **BF16-I/O** `residual_quant_bf16` and `dequant_add_grad_bf16`) across `b64`/`b128`, `pdl = True/False`, and all **five** Blackwell targets (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`) — **`120/120` cubins** compiling cleanly with **`16–32` registers**, **`0 B` stack spills**, **`0 B` shared memory**, `ld.global.nc` read-once streaming hints, fused `F2FP.BF16.F32.PACK_AB` SASS (`nvdisasm`-verified), and `100%` `fence_lint = PASS` / `pdl_lint = PASS`.

**Solving our earlier `dequant_add_grad_b128` mystery with `ncu`:** In our initial draft, an eager Python `time.perf_counter()` loop reported `523 GB/s` on `dequant_add_grad_b128` (whilst inflating `4096×1024` to L2-resident `2,333 GB/s`). Profiling directly with NVIDIA Nsight Compute (`ncu`) on RTX 5070 Ti (`6144×1536`) revealed the real hardware truth immediately: `dequant_add_grad_b128` already runs at **`93.79%` DRAM speed-of-light (`827.52 GB/s`)**, matching `b64` (`94.02%` / `829.54 GB/s`) — the old `523 GB/s` figure was purely a Python host launch/sync artefact.

Replacing the eager loop with clean **cold-L2 `CUDAGraph`** timing (`sleek.cuda.time_graph(..., warmup=10, reps=50, flush_l2_mb=64)`) and adding **BF16-I/O pure-PTX variants** (`5 B/el` &amp; `7 B/el` instead of `9 B/el` &amp; `13 B/el`, matching C99-exact Boldo-Melquiond dual-FMA to **`0.0` bit-exact** across all 6/6 kernels + **`5/5` A2O Labs SHA-256 golden parity** on live `sm_120a`) delivers **`1.77×–1.89×` lower kernel latency**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Shape &amp; Block<br><span class="th-unit">RTX 5070 Ti &middot; <code>64 MiB</code> L2 flush</span></th>
      <th class="num"><code>rq</code> FP32 (9 B/el)<br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th class="num"><code>da</code> FP32 (13 B/el)<br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th class="num"><code>rq_bf16</code> (5 B/el)<br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th class="num"><code>da_bf16</code> (7 B/el)<br><span class="th-unit">ms (eff. GB/s)</span></th>
      <th class="num">BF16 Speedup<br><span class="th-unit"><code>rq</code> / <code>da</code></span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>4096 &times; 1024</code> &middot; <strong><code>b64</code></strong></td>
      <td class="num">0.0532 <span class="cmp-note">(710.2)</span></td>
      <td class="num">0.0696 <span class="cmp-note">(784.0)</span></td>
      <td class="num cell-good-2"><strong>0.0287</strong> <span class="cmp-note">(733.7)</span></td>
      <td class="num cell-good-2"><strong>0.0389</strong> <span class="cmp-note">(756.2)</span></td>
      <td class="num cell-good-2">1.86&times; / 1.79&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>4096 &times; 1024</code> &middot; <strong><code>b128</code></strong></td>
      <td class="num">0.0532 <span class="cmp-note">(709.5)</span></td>
      <td class="num">0.0696 <span class="cmp-note">(783.5)</span></td>
      <td class="num cell-good-2"><strong>0.0287</strong> <span class="cmp-note">(732.6)</span></td>
      <td class="num cell-good-3"><strong>0.0369</strong> <span class="cmp-note">(797.3)</span></td>
      <td class="num cell-good-3">1.86&times; / <strong>1.89&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><code>6144 &times; 1536</code> &middot; <strong><code>b64</code></strong></td>
      <td class="num">0.1126 <span class="cmp-note">(755.3)</span></td>
      <td class="num">0.1557 <span class="cmp-note">(789.2)</span></td>
      <td class="num cell-good-2"><strong>0.0635</strong> <span class="cmp-note">(745.5)</span></td>
      <td class="num cell-good-3"><strong>0.0840</strong> <span class="cmp-note">(788.5)</span></td>
      <td class="num cell-good-2">1.77&times; / 1.85&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>6144 &times; 1536</code> &middot; <strong><code>b128</code></strong></td>
      <td class="num">0.1106 <span class="cmp-note">(768.7)</span></td>
      <td class="num">0.1557 <span class="cmp-note">(788.7)</span></td>
      <td class="num cell-good-3"><strong>0.0614</strong> <span class="cmp-note">(769.2)</span></td>
      <td class="num cell-good-3"><strong>0.0860</strong> <span class="cmp-note">(768.9)</span></td>
      <td class="num cell-good-3"><strong>1.80&times;</strong> / 1.81&times;</td>
    </tr>
  </tbody>
</table>
</div>

<details class="receipt-details">
  <summary>Live 5/5 A2O SHA-256 golden-block parity &amp; <code>120/120</code> 5-target register budget (<code>use_pdl=True</code>, <code>0 B</code> spills)</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>A2O Golden Block (<code>b128</code>)</th>
            <th class="num"><code>UE8M0</code></th>
            <th><code>q_int8</code> SHA-256</th>
            <th><code>decoded_fp32</code> SHA-256</th>
            <th>Live <code>sm_120a</code></th>
          </tr>
        </thead>
        <tbody>
          <tr><td><code>block_0_normal_pos_neg</code></td><td class="num">121</td><td><code>990b55a3ac43ff5c</code></td><td><code>46075c29ab39c4ea</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td><code>block_1_exact_half_integers</code></td><td class="num">127</td><td><code>bf7f2818490a5921</code></td><td><code>69f5140cf2a02bc5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td><code>block_2_tiny_subnormal_underflow</code></td><td class="num">0</td><td><code>a5fcc28f828fb755</code></td><td><code>bcb81711860ec8e5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td><code>block_3_full_scale_127</code></td><td class="num">129</td><td><code>6755f394a5eff879</code></td><td><code>b31678a439df9475</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td><code>block_4_all_zero_sentinel</code></td><td class="num">127</td><td><code>38723a2e5e8a17aa</code></td><td><code>076a27c79e5ace2a</code></td><td class="cell-yes">EXACT</td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Pure-PTX Kernel (<code>use_pdl=True</code>)</th>
            <th class="num"><code>sm_120a</code></th>
            <th class="num"><code>sm_100f/a</code></th>
            <th class="num"><code>sm_103f/a</code></th>
            <th class="num">Stack Spills</th>
          </tr>
        </thead>
        <tbody>
          <tr><td><code>quant</code> / <code>dequant</code> / <code>residual_quant</code> (<code>b64</code>)</td><td class="num">19&ndash;20 regs</td><td class="num">18 regs</td><td class="num">18 regs</td><td class="num cell-yes">0 B</td></tr>
          <tr><td><code>dequant_add_grad</code> (<code>b64</code> / <code>b128</code>)</td><td class="num">26 / 32 regs</td><td class="num">26 / 32 regs</td><td class="num">26 / 32 regs</td><td class="num cell-yes">0 B</td></tr>
          <tr><td><code>residual_quant_bf16</code> (<code>b64</code> / <code>b128</code>)</td><td class="num">20 / 21 regs</td><td class="num">18 / 20 regs</td><td class="num">18 / 20 regs</td><td class="num cell-yes">0 B</td></tr>
          <tr><td><code>dequant_add_grad_bf16</code> (<code>b64</code> / <code>b128</code>)</td><td class="num">25 / 28 regs</td><td class="num">25 / 25 regs</td><td class="num">25 / 25 regs</td><td class="num cell-yes">0 B</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 4. Reproducibility, Receipts & Next Step {#reproducibility}

All code, oracle results, CPU/PTX tests, documentation, and live RTX 5070 Ti receipts live in [`ologan/sleek-experiments/zipsr-dion`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-dion) (strictly zero PyTorch, `SLEEK_DSL_BLOCK=torch`):

- **Documentation & oracle:** [`README.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/README.md), [`zipsr_dion_oracle.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_oracle.py), [`results_zipsr_dion_oracle.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_oracle.json).
- **Pure-PTX kernels & live GPU bench:** [`zipsr_dion_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_ptx.py), [`test_zipsr_dion_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/test_zipsr_dion_cpu.py) (`10 passed`), [`test_zipsr_dion_gpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/test_zipsr_dion_gpu.py), [`results_zipsr_dion_gpu_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_gpu_rtx5070ti.json).

```bash
# 1. Pure-CPU verification: oracle, 5/5 A2O SHA-256 golden, BF16-I/O & 120/120 5-target PTX
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest -q zipsr-dion/test_zipsr_dion_cpu.py

# 2. Live Blackwell GPU: 6/6 kernel bit-exact parity, 5/5 golden & cold-L2 CUDAGraph bench
SLEEK_DSL_BLOCK=torch python3 zipsr-dion/test_zipsr_dion_gpu.py
```

<div class="callout" role="note" aria-label="Status and remaining follow-up">
  <p><strong>Status &amp; Next Step:</strong></p>
  <ul>
    <li><span class="badge badge-pass">Done</span> <strong><code>dequant_add_grad_b128</code> &amp; BF16-I/O PTX kernels:</strong> <code>ncu</code> confirmed <code>93.8%</code> DRAM SOL on <code>b128</code>, cold-L2 <code>CUDAGraph</code> eliminated eager-loop timing noise, and BF16-I/O cut kernel latency <code>1.77&times;&ndash;1.89&times;</code> with <code>0.0</code> bit-exact parity and <code>5/5</code> A2O SHA-256 golden parity.</li>
    <li><span class="badge badge-draft">Pending</span> <strong>End-to-end GPT-2 FineWeb-10B integration:</strong> Wire the decoupled <code>(P, R) + M&perp;</code> BF16-I/O kernels into a full single-<code>CUDAGraph</code> training loop for controlled <code>124M / 355M</code> convergence comparisons against <code>FP32 Dion</code> and <a href="/blog/zipsr-muon-blackwell/"><code>ZipSR-Muon</code></a>.</li>
  </ul>
</div>
