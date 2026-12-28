---
title: "Does ZipSR Work with Dion? Yes — Once You Split Its State (Part 3/3)"
slug: "zipsr-part-3-dion"
date: 2026-12-28T11:40:00+01:00
draft: false
description: "Naive 8-bit compression breaks Dion, but splitting low-rank (P, R) from M⊥ beats BF16 accuracy, cuts 1.0B state 5.45× vs. AdamW, and runs 1.89× faster."
headerNote: "In collaboration with Lngel Kyo of [A2O Labs](https://a2o-labs.github.io/zipsr-adamw/)."
tags: ["blackwell", "optimisers", "dion", "quantisation", "ptx"]
---
<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Four-panel ZipSR-Dion executive plate: top-left shows the Yes/No 200-step spiked rho_perp stability verdict where naive coupled INT8 fails at 3.65x whilst decoupled ZipSR-Dion hugs 1.003 inside the [0.90, 1.15] gate, beating full BF16 M_t at 1.078; top-right compares full-trilogy state compression vs FP32 AdamW on a linear parameter axis across 124M to 1.0B (ZipSR-Muon 6.34x, ZipSR-AdamW 6.18x, ZipSR-Dion 5.45x, FP32 Dion 2.58x); bottom-left shows 1.0B state shrinking from 11.01 GiB FP32 AdamW and 4.26 GiB FP32 Dion down to 2.02 GiB; bottom-right plots live RTX 5070 Ti cold-L2 CUDAGraph speedups where BF16-I/O pure-PTX kernels run 1.80x to 1.85x faster on 6144x1536 (up to 1.89x on 4096x1024)">
<svg viewBox="0 0 720 586" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">A. Yes/No Verdict: <tspan fill="var(--color-ok)" text-decoration="underline">Decoupled Beats BF16</tspan></text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SPIKED ρ⊥ · 200 STEPS · ZERO DAMPING · GATE [0.9, 1.15]</text>
  <rect x="36.0" y="50.0" width="308.0" height="174.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="36.5" y="200.6" width="307.0" height="13.6" fill="var(--color-ok-tint)"/>
  <line x1="36.0" y1="200.6" x2="344.0" y2="200.6" stroke="var(--color-ok)" stroke-width="1.0" stroke-dasharray="4 3"/>
  <line x1="36.0" y1="208.8" x2="344.0" y2="208.8" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="212.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.4" text-anchor="end">1.0</text>
  <line x1="36.0" y1="181.6" x2="344.0" y2="181.6" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="36.0" y1="154.4" x2="344.0" y2="154.4" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="157.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.4" text-anchor="end">2.0</text>
  <line x1="36.0" y1="127.2" x2="344.0" y2="127.2" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="36.0" y1="100.0" x2="344.0" y2="100.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="103.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.4" text-anchor="end">3.0</text>
  <line x1="36.0" y1="72.8" x2="344.0" y2="72.8" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="76.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.4" text-anchor="end">3.5</text>
  <text x="36.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0</text>
  <line x1="111.1" y1="50.0" x2="111.1" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="111.1" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">50</text>
  <line x1="186.2" y1="50.0" x2="186.2" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="186.2" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100</text>
  <line x1="261.4" y1="50.0" x2="261.4" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="261.4" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">150</text>
  <line x1="336.5" y1="50.0" x2="336.5" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="336.5" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">200</text>
  <text x="190.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Dion oracle step (d=256, r=64, μ=0.95)</text>
  <polyline points="36.0,208.8 111.1,101.8 186.2,82.8 336.5,64.8" stroke="var(--color-fail)" stroke-width="2.3" stroke-linejoin="round"/>
  <polyline points="36.0,208.8 111.1,128.9 186.2,112.2 336.5,99.3" stroke="var(--color-warn)" stroke-width="1.9" stroke-dasharray="3 2" stroke-linejoin="round"/>
  <polyline points="36.0,208.8 111.1,206.5 186.2,205.1 336.5,204.6" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <polyline points="36.0,208.8 111.1,208.7 186.2,208.7 336.5,208.6" stroke="var(--color-ok)" stroke-width="2.7" stroke-linejoin="round"/>
  <circle cx="336.5" cy="64.8" r="3.4" fill="var(--color-fail)"/>
  <circle cx="336.5" cy="99.3" r="3.4" fill="var(--color-warn)"/>
  <circle cx="336.5" cy="204.6" r="3.4" fill="var(--color-ink-slate)"/>
  <circle cx="336.5" cy="208.6" r="3.4" fill="var(--color-ok)"/>
  <line x1="193.8" y1="117.4" x2="193.8" y2="191.4" stroke="var(--color-ok)" stroke-width="1.6" stroke-dasharray="3 2"/>
  <polygon points="193.8,196.8 189.8,189.2 197.8,189.2" fill="var(--color-ok)"/>
  <text x="200.8" y="151.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" font-weight="600">↓ 35× less Δ_sub</text>
  <text x="339.0" y="58.8" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">Naive Coupled: 3.65 (NO)</text>
  <text x="339.0" y="120.3" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">Coupled SR: 3.01 (NO)</text>
  <text x="339.0" y="195.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">BF16 M_t: 1.078</text>
  <text x="339.0" y="220.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">Decoupled: 1.003 (YES!)</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">B. <tspan fill="var(--color-ok)" text-decoration="underline">Full Trilogy Scaling</tspan> (Linear)</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">STATE COMPRESSION VS. FP32 ADAMW (0 → 1.0B)</text>
  <rect x="396.0" y="50.0" width="316.0" height="174.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="390.0" y="227.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0×</text>
  <line x1="396.0" y1="175.7" x2="712.0" y2="175.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="179.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">2×</text>
  <line x1="396.0" y1="127.3" x2="712.0" y2="127.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="130.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4×</text>
  <line x1="396.0" y1="79.0" x2="712.0" y2="79.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="82.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6×</text>
  <line x1="396.0" y1="199.8" x2="712.0" y2="199.8" stroke="var(--color-bar-3)" stroke-width="1.1" stroke-dasharray="4 3"/>
  <text x="396.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0</text>
  <line x1="470.5" y1="50.0" x2="470.5" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="470.5" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">250M</text>
  <line x1="545.1" y1="50.0" x2="545.1" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="545.1" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">500M</text>
  <line x1="619.6" y1="50.0" x2="619.6" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="619.6" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">750M</text>
  <line x1="694.1" y1="50.0" x2="694.1" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="694.1" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">1.0B</text>
  <text x="554.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Model parameters (linear · Dion r/d = 1/8)</text>
  <polygon points="433.1,162.6 501.8,124.9 626.8,95.4 689.8,92.3 689.8,199.8 433.1,199.8" fill="var(--color-ok-tint)"/>
  <polyline points="433.1,159.5 501.8,114.3 626.8,74.9 689.8,70.8" stroke="var(--color-ink-slate)" stroke-width="1.8" stroke-dasharray="2 2" stroke-linejoin="round"/>
  <polyline points="433.1,160.0 501.8,116.2 626.8,78.8 689.8,74.7" stroke="var(--color-bar-2)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <polyline points="433.1,179.7 501.8,168.1 626.8,162.1 689.8,161.6" stroke="var(--color-warn)" stroke-width="1.9" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <polyline points="433.1,162.6 501.8,124.9 626.8,95.4 689.8,92.3" stroke="var(--color-ok)" stroke-width="2.7" stroke-linejoin="round"/>
  <circle cx="433.1" cy="162.6" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="429.1" y="152.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="end">2.54×</text>
  <circle cx="501.8" cy="124.9" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="505.8" y="139.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="start">4.10×</text>
  <circle cx="626.8" cy="95.4" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="626.8" y="110.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="middle">5.32×</text>
  <circle cx="689.8" cy="92.3" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="685.8" y="107.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600" text-anchor="end">5.45×</text>
  <text x="707.0" y="63.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Muon 6.34× · AdamW 6.18×</text>
  <text x="685.8" y="174.6" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">FP32 Dion 2.58×</text>
  <rect x="402.0" y="56.0" width="146" height="31" fill="var(--color-surface-elevated)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="475.0" y="69.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">↗ ZipSR-Dion: 5.45×</text>
  <text x="475.0" y="81.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">2.11× vs FP32 Dion</text>
  <text x="10" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">C. 1.0B State Footprint (<tspan fill="var(--color-ok)" text-decoration="underline">r/d = 1/8</tspan>)</text>
  <text x="10" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">FULL MODEL INCL. EMB32/LN32 · LOWER IS BETTER</text>
  <rect x="102.0" y="326.0" width="242.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="102.0" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">0G</text>
  <line x1="159.6" y1="326.0" x2="159.6" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="159.6" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">3G</text>
  <line x1="217.2" y1="326.0" x2="217.2" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="217.2" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">6G</text>
  <line x1="274.9" y1="326.0" x2="274.9" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="274.9" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">9G</text>
  <line x1="332.5" y1="326.0" x2="332.5" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="332.5" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">12G</text>
  <text x="223.0" y="520.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">1.0B optimiser state (GiB · split_qkv +36 MiB)</text>
  <text x="96.0" y="356.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.3" text-anchor="end">FP32 AdamW</text>
  <rect x="102.0" y="342.0" width="211.5" height="20.0" fill="var(--color-bar-3)"/>
  <text x="307.5" y="356.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="end">11.01 GiB</text>
  <text x="96.0" y="393.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.3" text-anchor="end">FP32 Dion</text>
  <rect x="102.0" y="379.0" width="81.9" height="20.0" fill="var(--color-ink-slate)"/>
  <text x="189.9" y="393.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0">4.26 GiB</text>
  <text x="96.0" y="430.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.3" text-anchor="end">BF16 Dion</text>
  <rect x="102.0" y="416.0" width="49.5" height="20.0" fill="var(--color-warn)"/>
  <text x="157.5" y="430.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.0">2.58 GiB</text>
  <text x="96.0" y="467.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3" font-weight="600" text-anchor="end">ZipSR-Dion</text>
  <rect x="102.0" y="453.0" width="38.8" height="20.0" fill="var(--color-ok)"/>
  <text x="146.8" y="467.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">2.02 GiB (5.45× vs AdamW)</text>
  <text x="372" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">D. Blackwell PTX: <tspan fill="var(--color-ok)" text-decoration="underline">BF16-I/O Speedup</tspan></text>
  <text x="372" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">6144×1536 COLD-L2 CUDAGRAPH · 93.8% NCU SOL</text>
  <rect x="482.0" y="326.0" width="230.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="482.0" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">0.00</text>
  <line x1="547.7" y1="326.0" x2="547.7" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="547.7" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">0.05</text>
  <line x1="613.4" y1="326.0" x2="613.4" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="613.4" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">0.10</text>
  <line x1="679.1" y1="326.0" x2="679.1" y2="490.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="679.1" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">0.15</text>
  <text x="593.0" y="520.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">Cold-L2 ms (↓ · peak 1.89× @ 4096×1024)</text>
  <text x="476.0" y="347.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.9" text-anchor="end">rq FP32 b128</text>
  <rect x="482.0" y="335.0" width="145.3" height="15.5" fill="var(--color-ink-slate)"/>
  <text x="622.3" y="346.5" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.7" font-weight="600" text-anchor="end">0.111 ms</text>
  <text x="476.0" y="372.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">rq BF16 b128</text>
  <rect x="482.0" y="360.5" width="80.7" height="15.5" fill="var(--color-ok)"/>
  <text x="567.7" y="372.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" font-weight="600">0.061 (1.80×)</text>
  <text x="476.0" y="398.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.9" text-anchor="end">da FP32 b64</text>
  <rect x="482.0" y="386.0" width="204.6" height="15.5" fill="var(--color-bar-3)"/>
  <text x="681.6" y="397.5" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.7" font-weight="600" text-anchor="end">0.156 ms</text>
  <text x="476.0" y="423.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">da BF16 b64</text>
  <rect x="482.0" y="411.5" width="110.4" height="15.5" fill="var(--color-ok)"/>
  <text x="597.4" y="423.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" font-weight="600">0.084 (1.85×)</text>
  <text x="476.0" y="449.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.9" text-anchor="end">da FP32 b128</text>
  <rect x="482.0" y="437.0" width="204.6" height="15.5" fill="var(--color-ink-slate)"/>
  <text x="681.6" y="448.5" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.7" font-weight="600" text-anchor="end">0.156 ms</text>
  <text x="476.0" y="474.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">da BF16 b128</text>
  <rect x="482.0" y="462.5" width="113.1" height="15.5" fill="var(--color-ok)"/>
  <text x="600.1" y="474.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" font-weight="600">0.086 (1.81×)</text>
  <line x1="10" y1="538" x2="712" y2="538" stroke="var(--color-border)" stroke-width="0.9"/>
  <rect x="10" y="550" width="11" height="9" fill="var(--color-ok)"/>
  <text x="26" y="558" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">Decoupled ZipSR-Dion<tspan x="26" dy="12.5" font-weight="400">(ρ⊥ 1.003 · BF16-I/O)</tspan></text>
  <rect x="182" y="550" width="11" height="9" fill="var(--color-ink-slate)"/>
  <text x="198" y="558" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">FP32 Dion / BF16 M_t<tspan x="198" dy="12.5" font-weight="400">/ ZipSR-Muon (B)</tspan></text>
  <rect x="356" y="550" width="11" height="9" fill="var(--color-warn)"/>
  <text x="372" y="558" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">BF16 Dion / FP32 Dion (B)<tspan x="372" dy="12.5" font-weight="400">/ Coupled SR (A)</tspan></text>
  <rect x="548" y="550" width="11" height="9" fill="var(--color-fail)"/>
  <text x="564" y="558" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">Naive Coupled INT8<tspan x="564" dy="12.5" font-weight="400">(3.65× blow-up · FAIL)</tspan></text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1 — Does ZipSR work with Dion? Yes, once you split its state.</strong> <strong>A:</strong> 200-step well-gapped spiked <code>&rho;&perp;</code> verdict (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_oracle.json"><code>results_zipsr_dion_oracle.json</code></a>) — naive coupled <code>INT8</code> fails at <code>3.65&times;</code>, whilst decoupled <code>ZipSR-Dion</code> collapses to <code>1.003</code> (tighter than full <code>BF16</code> at <code>1.078</code>). <strong>B:</strong> full-trilogy state compression vs. FP32 AdamW on a linear parameter axis (<code>124M &rarr; 1.0B</code>). <strong>C–D:</strong> <code>1.0B</code> state footprint at <code>r/d = 1/8</code> and live cold-L2 RTX 5070 Ti <code>BF16-I/O</code> PTX latency (<code>rq</code> = <code>residual_quant</code>, <code>da</code> = <code>dequant_add_grad</code>; <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/results_zipsr_dion_gpu_rtx5070ti.json"><code>results_zipsr_dion_gpu_rtx5070ti.json</code></a>).</figcaption>
</figure>

After seeing `ZipSR` unlock `1.0B` single-GPU training on both [AdamW (Part 1)](/blog/zipsr-part-1-adamw-scaling/) and [Muon (Part 2)](/blog/zipsr-part-2-muon/), the natural final test is **Dion** — the low-rank orthonormalised momentum optimiser designed for distributed training where full-rank Muon becomes costly to communicate. **Does `ZipSR` work with Dion?**

- **Naively (compressing Dion's momentum `M_t` as one 8-bit tensor): No.** Error-feedback energy blows up **`3.55×–3.65×`** and fails every stability gate.
- **Once you split its state (keep the small low-rank factors `(P, R)` in `BF16` and apply `ZipSR` `INT8-RTN + UE8M0` solely to the residual `M⊥`): Yes — decisively.** Orthogonal energy collapses to **`ρ⊥ = 1.0025`** (`b64`, `Δ_sub = 0.00640`) / **`1.0030`** (`b128`, `Δ_sub = 0.00635`) — *tighter* than full `BF16` momentum (`1.0777`) — whilst shrinking `1.0B` optimiser state **`5.45×`** vs. FP32 AdamW (**`2.11×`** vs. FP32 Dion, `2.020 GiB`) and running **`1.77×–1.89×` faster** in live `BF16-I/O` pure-PTX Blackwell kernels. *(Scope note: Part 3 validates the 200-step error-feedback stress oracle, exact `124M–1.0B` GPT-2 memory budgets, and live Blackwell PTX kernels; full end-to-end GPT-2 FineWeb-10B pretraining loop integration is the next milestone. Raw receipts in [`sleek-experiments/zipsr-dion/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-dion).)*

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">1.0025</div>
    <div class="metric-label">Decoupled <code>ρ⊥</code> (<code>b64</code>, <code>r/d=1/4</code>)<br>vs. <code>3.55</code> coupled &middot; beats <code>1.078</code> BF16</div>
  </div>
  <div class="metric">
    <div class="metric-val">5.45&times; / 2.11&times;</div>
    <div class="metric-label">1.0B state vs. AdamW / FP32 Dion<br><code>2.020 GiB</code> (<code>1.341 B/2D-p</code> at <code>r/d=1/8</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">1.77&times;&ndash;1.89&times;</div>
    <div class="metric-label">Faster cold-L2 BF16-I/O PTX<br><code>733&ndash;797 GB/s</code> &middot; <code>93.8%</code> <code>ncu</code> DRAM SOL</div>
  </div>
  <div class="metric">
    <div class="metric-val">5/5 &amp; 6/6</div>
    <div class="metric-label">Live RTX 5070 Ti exact parity<br>A2O SHA-256 golden &middot; <code>0.0</code> max abs</div>
  </div>
</div>

<nav class="trilogy-nav" aria-label="Blackwell Optimiser Compression Trilogy">
  <div class="trilogy-nav-head">
    <span class="trilogy-nav-label">Blackwell Optimiser Compression Trilogy (3 Parts)</span>
    <span class="trilogy-nav-sub">Ologan (Sleek v0.2.3; Muon pretraining 0.2.1) &times; A2O Labs &middot; Zero PyTorch</span>
  </div>
  <div class="trilogy-grid">
    <a class="trilogy-card" href="/blog/zipsr-part-1-adamw-scaling/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 1/3 · AdamW</span>
      </div>
      <div class="trilogy-card-title">ZipSR-AdamW Scaling (124M → 1.0B)</div>
      <div class="trilogy-card-metric">6.18× less state · 1.94 B/p · 16 GiB fit</div>
      <p class="trilogy-card-takeaway">4-bit AdamW scales monotonically from 124M to 1.0B, matches FP32 quality, unlocks 1.0B on one 16 GiB GPU, and speeds up B200 MXFP8.</p>
      <span class="trilogy-card-cta">Read Part 1/3 &rarr;</span>
    </a>
    <a class="trilogy-card" href="/blog/zipsr-part-2-muon/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2/3 · Muon</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon Matches AdamW’s 1B Fit</div>
      <div class="trilogy-card-metric">6.34× vs AdamW · 1.74 GiB · −0.29 nat</div>
      <p class="trilogy-card-takeaway">8-bit ZipSR-Muon uses less persistent 1.0B state than 4-bit ZipSR-AdamW, fits 16 GiB live, and keeps Muon’s full −0.29 nat lead.</p>
      <span class="trilogy-card-cta">Read Part 2/3 &rarr;</span>
    </a>
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 3/3 · Dion</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Dion Works Once Split</div>
      <div class="trilogy-card-metric">ρ⊥ 1.0025 · 5.45× vs AdamW · ≤1.89× PTX</div>
      <p class="trilogy-card-takeaway">Splitting BF16 (P, R) from INT8-RTN M⊥ beats BF16 accuracy, cuts 1.0B state 5.45× vs. AdamW, and runs 1.77×–1.89× faster in pure PTX.</p>
    </div>
  </div>
</nav>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; answering whether <code>ZipSR</code> works with Dion, comparing all three optimisers across the trilogy, then diving into why naive compression fails and how our Blackwell PTX stack ships:</p>
  <ol>
    <li><a href="#trilogy-and-memory">The answer &amp; trilogy comparison: <code>ZipSR-Dion</code> vs. <code>AdamW</code> and <code>Muon</code> (<code>124M &rarr; 1.0B</code>)</a></li>
    <li><a href="#why-coupled-fails">Why naive <code>ZipSR</code> breaks Dion (and how splitting <code>(P, R)</code> from <code>M&perp;</code> fixes it)</a></li>
    <li><a href="#ptx-gpu-results">How we built it on Blackwell: <code>120/120</code> zero-spill PTX kernels, <code>ncu</code> proof &amp; <code>BF16-I/O</code> speedups</a></li>
    <li><a href="#reproducibility">Reproducibility, raw JSON receipts &amp; next step</a></li>
  </ol>
</nav>

---

## 1. The Answer & Trilogy Comparison: `ZipSR-Dion` Across `124M → 1.0B` {#trilogy-and-memory}

Why does Dion exist alongside AdamW and Muon? In distributed training, communicating full-rank orthogonalised Muon updates across GPUs can bottleneck bandwidth. **Dion** splits each layer's momentum into a small **rank-`r` update `μ·P·Rᵀ`** (cheap to synchronise) plus an undamped **orthogonal error-feedback residual `M⊥ = M_t − μ·P·Rᵀ`** that preserves the remaining directions for future steps.

Once you keep `(P, R)` in `BF16` and compress `M⊥` using the exact same deterministic `INT8-RTN + UE8M0` format locked with A2O Labs in [Part 2](/blog/zipsr-part-2-muon/), **`ZipSR` works cleanly across all three modern optimiser families** — bringing every single one down to roughly **`1.7–2.0 GiB`** of full-model optimiser state at `1.0B` parameters:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Trilogy Part<br><span class="th-unit">Optimiser family</span></th>
      <th>Does ZipSR work?<br><span class="th-unit">Verdict</span></th>
      <th>2D State Format<br><span class="th-unit">B/2D-param</span></th>
      <th class="num">1.0B Full State<br><span class="th-unit">GiB (vs. FP32 AdamW)</span></th>
      <th class="num">vs. Own FP32<br><span class="th-unit">compression</span></th>
      <th>Verification Scope<br><span class="th-unit">Sleek &times; Blackwell</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><a href="/blog/zipsr-part-1-adamw-scaling/"><strong>Part 1/3 &middot; AdamW</strong></a></td>
      <td class="cell-yes"><strong>Yes</strong> &mdash; 4-bit scales</td>
      <td>4-bit <code>m, v</code> (<code>1.063</code>)</td>
      <td class="num cell-good-3"><strong>1.782</strong> <span class="cmp-note">(6.18&times;)</span></td>
      <td class="num cell-good-3"><strong>6.18&times;</strong></td>
      <td>Live <code>124M&ndash;1.0B</code> FineWeb + B200</td>
    </tr>
    <tr>
      <td class="nowrap"><a href="/blog/zipsr-part-2-muon/"><strong>Part 2/3 &middot; Muon</strong></a></td>
      <td class="cell-yes"><strong>Yes</strong> &mdash; at 8-bit <code>B</code></td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</td>
      <td class="num cell-good-3"><strong>1.736</strong> <span class="cmp-note">(6.34&times;)</span></td>
      <td class="num cell-good-2"><strong>4.40&times;</strong></td>
      <td>Live <code>124M/355M</code> FineWeb + <code>1.0B</code> 16G fit + B200</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Part 3/3 &middot; Dion</strong></td>
      <td class="cell-yes"><strong>Yes</strong> &mdash; once split</td>
      <td><code>BF16 (P,R)</code> + <code>INT8 M&perp;</code> (<code>1.341</code>*)</td>
      <td class="num cell-good-2"><strong>2.020</strong> <span class="cmp-note">(5.45&times;)</span></td>
      <td class="num cell-good-1"><strong>2.11&times;</strong></td>
      <td>200-st oracle + <code>124M&ndash;1.0B</code> mem + live PTX <em>(E2E next)</em></td>
    </tr>
  </tbody>
</table>
</div>

*(Note: at standard transformer rank ratio `r/d = 1/8`, `1.008 B/2D-p` for `INT8-RTN M⊥` + `0.333 B/2D-p` for `BF16 (P, R)` = `1.341 B/2D-p`; at `r/d = 1/4`, `1.0B` decoupled `b128` is `2.301 GiB`.)*

Including full `Emb32/LN32` FP32 protection on embeddings and 1D parameters, decoupled `ZipSR-Dion` scales cleanly from `124M` to `1.0B` — with `split_qkv=True` adding only **`+0.035 GiB` (`+36.0 MiB`)** at `1.0B`:

<div class="bench-panel" aria-label="1.0B Dion optimiser state breakdown compared to FP32 AdamW and FP32 Dion">
  <div class="bench-legend" aria-label="1.0B state colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>FP32 baseline state</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span><code>BF16</code> factors / <code>Emb32</code> protected</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>Decoupled <code>INT8-RTN M⊥</code> state</span></span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">1.0B Full-Model Optimiser State (<code>r/d = 1/8</code>, incl. <code>Emb32/LN32</code>)</div>
      <span class="visual-scale-note" style="white-space:nowrap;">Linear &middot; max 11.01 GiB</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(12.00 B/p across all params)</span></span>
        <span class="bar-val">11.013 GiB</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 11.013 GiB at 1.0B">
        <span class="seg seg-keep" style="width: 100%;"><span>11.013 GiB</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32 Dion</strong> <span class="bar-sub">(4.00 B/2D-p FP32 M_t + Emb32)</span></span>
        <span class="bar-val">4.263 GiB <span class="bar-mult">2.58&times; vs AdamW</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32 Dion uses 4.263 GiB at 1.0B">
        <span class="seg seg-keep-slate" style="width: 38.71%;"><span>4.263 GiB</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>BF16 Dion</strong> <span class="bar-sub">(2.00 B/2D-p BF16 M_t + Emb32)</span></span>
        <span class="bar-val">2.576 GiB <span class="bar-mult">4.28&times; vs AdamW</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="BF16 Dion uses 2.576 GiB at 1.0B">
        <span class="seg seg-warn" style="width: 23.39%;"><span>2.576 GiB</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Decoupled ZipSR-Dion (<code>b128</code>)</strong> <span class="bar-sub">(1.341 B/2D-p &middot; +36 MiB w/ split_qkv)</span></span>
        <span class="bar-val bar-val-ok">2.020 GiB <span class="bar-mult bar-mult-ok">5.45&times; vs AdamW &middot; 2.11&times; vs Dion</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Decoupled ZipSR-Dion uses 2.020 GiB at 1.0B, 5.45 times smaller than FP32 AdamW">
        <span class="seg seg-keep-slate" style="width: 10.63%; min-width: 68px;"><span>Emb32+PR</span></span>
        <span class="seg bar-fill-ok" style="width: 7.72%; min-width: 66px;"><span>M&perp; 0.85G</span></span>
      </div>
    </div>
  </div>
</div>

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
      <td class="num">1.652</td>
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

## 2. Why Naive `ZipSR` Breaks Dion — and How Splitting `(P, R)` from `M⊥` Fixes It {#why-coupled-fails}

Try weighing a **bowling ball and a feather on the same bathroom scale** and you lose every digit of the feather's weight. That is the exact bug inside naive 8-bit Dion.

In our 200-step clean-room stress oracle *(setup: `d = 256, r = 64, μ = 0.95, m_perp_decay = 1.0`, `seed = 20261228`)*, the norm ratio `‖μ·P·Rᵀ‖ / ‖M⊥‖` sits between **`11.0×` and `20.6×`** under heavy-tail stress (Student-`t` + spikes) and **`24.5×` to `45.9×`** in the well-gapped spiked regime. When the combined buffer `M_t = μ·P·Rᵀ + M⊥` is quantised under a single shared `UE8M0` block exponent `s = 2^(e−127)`, the dominant rank-`r` term strips `4–6` bits of mantissa from `M⊥` and feeds undamped quantisation noise straight back into the orthogonal complement (`ρ⊥ = 3.55–3.65×` spiked, `1.50×` heavy-tail). Keeping `(P, R)` in `BF16` and applying deterministic `INT8-RTN + UE8M0` (`cvt.rni.s32.f32`, `UE8M0 = 127` zero sentinel, `NaN → +0.0f`) **solely to `M⊥`** hands the residual its own exponent and restores full 7-bit precision:

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Architecture schematic of coupled versus decoupled UE8M0 block scaling in Dion: top red box shows how 25x to 46x larger rank-r mu P R transpose hijacks the shared UE8M0 exponent and crushes M_perp to 2 to 3 bits (inflating rho_perp to 3.55 to 3.65x and Delta_sub to 0.220); bottom green box shows decoupled BF16 (P, R) plus INT8-RTN UE8M0 M_perp giving M_perp full 7-bit precision and collapsing rho_perp to 1.0025 (b64, Delta_sub 0.00640) and 1.0030 (b128, Delta_sub 0.00635)">
<svg viewBox="0 0 720 330" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.0" font-weight="600">Why Naive ZipSR Fails Dion: <tspan fill="var(--color-fail)" text-decoration="underline">Coupled</tspan> vs. <tspan fill="var(--color-ok)" text-decoration="underline">Decoupled</tspan> UE8M0 Scaling</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">THE BOWLING-BALL-AND-FEATHER PROBLEM · ‖μ·P·Rᵀ‖ / ‖M⊥‖ = 11×–46×</text>
  <rect x="10" y="54" width="700" height="106" fill="var(--color-fail-tint)" stroke="var(--color-fail)" stroke-width="1.2"/>
  <text x="24" y="75" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="10.2" font-weight="600">1. NAIVE COUPLED M_t = μ·P·Rᵀ + M⊥  (ONE SHARED UE8M0 EXPONENT — FAILS)</text>
  <rect x="24" y="86" width="530" height="30" fill="var(--color-fail)"/>
  <text x="289" y="105" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="10.0" font-weight="600" text-anchor="middle">Rank-r update μ·P·Rᵀ (25×–46× larger · hijacks block UE8M0 scale!)</text>
  <rect x="560" y="86" width="136" height="30" fill="var(--color-surface-elevated)" stroke="var(--color-fail)" stroke-width="1.2" stroke-dasharray="4 2"/>
  <text x="628" y="105" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.8" font-weight="600" text-anchor="middle">M⊥ (2–3 bits!)</text>
  <text x="24" y="135" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5">Shared power-of-two scale crushes M⊥ to ~4 quantisation levels → undamped error feedback</text>
  <text x="24" y="150" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Result: ρ⊥ inflates to 3.55–3.65× (spiked) / 1.50× (heavy-tail) · Δ_sub = 0.220 (FAIL)</text>
  <line x1="360" y1="160" x2="360" y2="180" stroke="var(--color-ok)" stroke-width="2.0"/>
  <polygon points="354,176 366,176 360,186" fill="var(--color-ok)"/>
  <text x="374" y="177" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.4" font-weight="600">Split the state — give each piece its own scale</text>
  <rect x="10" y="188" width="700" height="112" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.2"/>
  <text x="24" y="209" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="10.2" font-weight="600">2. DECOUPLED ZIPSR-DION: BF16 (P, R) + INT8-RTN UE8M0 M⊥  (PASSES ALL GATES)</text>
  <rect x="24" y="220" width="262" height="32" fill="var(--color-ink-slate)"/>
  <text x="155" y="240" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="10.0" font-weight="600" text-anchor="middle">BF16 (P, R) · 0.333 B/2D-p (r/d=1/8)</text>
  <text x="303" y="242" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="15.0" font-weight="600" text-anchor="middle">+</text>
  <rect x="320" y="220" width="376" height="32" fill="var(--color-ok)"/>
  <text x="508" y="240" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="10.0" font-weight="600" text-anchor="middle">INT8-RTN UE8M0 M⊥ · full [−127, +127] · 1.008 B/2D-p</text>
  <text x="24" y="272" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5">M⊥ gets its own row-wise UE8M0 exponent → restores all 7 mantissa bits (zero damping)</text>
  <text x="24" y="288" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600">Result: b64 ρ⊥ = 1.0025 (Δ_sub 0.00640) · b128 ρ⊥ = 1.0030 (Δ_sub 0.00635) — beats BF16 (1.078)</text>
  <text x="360" y="320" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">Total decoupled 2D state at r/d = 1/8: 1.341 B/2D-param (2.020 GiB full 1.0B model incl. Emb32/LN32)</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2 — The bowling-ball-and-feather mechanism.</strong> Splitting <code>BF16 (P, R)</code> from <code>INT8-RTN UE8M0 M&perp;</code> prevents the dominant rank-<code>r</code> signal from hijacking the block exponent, cutting spiked subspace drift <code>&Delta;_sub</code> by <code>34.6&times;</code> (<code>0.2197 &rarr; 0.00635</code> on <code>b128</code>) and beating full <code>BF16 M_t</code> on <code>&rho;&perp;</code> (<code>1.0025 / 1.0030</code> vs. <code>1.0777</code>).</figcaption>
</figure>

*Reconciling across both oracles:* In [Part 2 §5](/blog/zipsr-part-2-muon/#cross-stack-and-dion), A2O Labs' oracle (`~20×` signal/residual ratio) reported coupled `ρ⊥ = 1.280 / 1.308` (`BF16 M_t = 1.020`, decoupled `Δ_sub = 0.0048`), whereas our steeper clean-room stress oracle (`24.5×–45.9×` ratio) drives coupled `ρ⊥` higher to `3.5455 / 3.6471` (`BF16 M_t = 1.0777`, decoupled `b64 Δ_sub = 0.00640`, `b128 Δ_sub = 0.00635`); under **both** oracles, decoupling collapses `ρ⊥` to **`1.0025`** (`b64`) / **`1.0029–1.0030`** (`b128`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Regime &amp; Compression Scheme<br><span class="th-unit">200 steps &middot; <code>d=256, r=64, μ=0.95, decay=1.0</code></span></th>
      <th class="num">2D State<br><span class="th-unit">B/param</span></th>
      <th class="num"><code>Δ_sub</code><br><span class="th-unit">(&le;0.05)</span></th>
      <th class="num"><code>ρ⊥</code><br><span class="th-unit">step 200 &middot; [0.90, 1.15]</span></th>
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

*In the square oracle (`r/d = 1/4`), `BF16 (P, R)` adds `1.00 B/2D-param`. At standard transformer rank ratios `r/d = 1/8` in §1, `BF16 (P, R)` drops to `0.333 B/2D-param` (`0.375` with `split_qkv=True`), bringing total decoupled 2D state down to **`1.341 B/2D-param`**.*

---

## 3. How We Built It on Blackwell: `120/120` Zero-Spill PTX & Cold-L2 Speedups {#ptx-gpu-results}

[`zipsr_dion_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-dion/zipsr_dion_ptx.py) emits **six fused pure-PTX 8.8 kernels** (`quant`, `dequant`, `residual_quant`, `dequant_add_grad`, plus **BF16-I/O** `residual_quant_bf16` and `dequant_add_grad_bf16`) across `b64`/`b128`, `pdl = True/False`, and all **five** Blackwell targets (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`) — **`120/120` cubins** compiling cleanly with **`16–32` registers**, **`0 B` stack spills**, **`0 B` shared memory**, `ld.global.nc` read-once streaming hints, fused `F2FP.BF16.F32.PACK_AB` SASS (`nvdisasm`-verified), and `100%` `fence_lint = PASS` / `pdl_lint = PASS`.

**Solving our earlier `dequant_add_grad_b128` mystery with `ncu`:** In our initial draft, an eager Python `time.perf_counter()` loop reported `523 GB/s` on `dequant_add_grad_b128` (whilst inflating `4096×1024` to L2-resident `2,333 GB/s`). Profiling directly with NVIDIA Nsight Compute (`ncu`) on RTX 5070 Ti (`6144×1536`) revealed the real hardware truth immediately: `dequant_add_grad_b128` already runs at **`93.79%` DRAM speed-of-light (`827.52 GB/s`)**, matching `b64` (`94.02%` / `829.54 GB/s`) — the old `523 GB/s` figure was purely a Python host launch/sync artefact. *(Provenance note: those `ncu` DRAM SOL readings and the superseded eager-loop `523 / 2,333 GB/s` figures come from a separate interactive `ncu` profiling session on the same RTX 5070 Ti rather than inside `results_zipsr_dion_gpu_rtx5070ti.json`, which persists the clean cold-L2 `CUDAGraph` suite below.)*

Replacing the eager loop with clean **cold-L2 `CUDAGraph`** timing (`sleek.cuda.time_graph(..., warmup=10, reps=50, flush_l2_mb=64)`) and adding **BF16-I/O pure-PTX variants** (`5 B/el` &amp; `7 B/el` instead of `9 B/el` &amp; `13 B/el`, matching C99-exact Boldo-Melquiond dual-FMA to **`0.0` bit-exact** across all 6/6 kernels + **`5/5` A2O Labs SHA-256 golden parity** on live `sm_120a`) delivers **`1.77×–1.89×` lower kernel latency**:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Shape &amp; Block<br><span class="th-unit">RTX 5070 Ti &middot; <code>64 MiB</code> L2 flush</span></th>
      <th class="num"><code>residual_quant</code> FP32<br><span class="th-unit">9 B/el &middot; ms (GB/s)</span></th>
      <th class="num"><code>dequant_add_grad</code> FP32<br><span class="th-unit">13 B/el &middot; ms (GB/s)</span></th>
      <th class="num"><code>rq_bf16</code><br><span class="th-unit">5 B/el &middot; ms (eff. GB/s)</span></th>
      <th class="num"><code>da_bf16</code><br><span class="th-unit">7 B/el &middot; ms (eff. GB/s)</span></th>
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
    <li><span class="badge badge-draft">Pending</span> <strong>End-to-end GPT-2 FineWeb-10B integration:</strong> Wire the decoupled <code>(P, R) + M&perp;</code> BF16-I/O kernels into a full single-<code>CUDAGraph</code> training loop for controlled <code>124M / 355M</code> convergence comparisons against <code>FP32 Dion</code> and <a href="/blog/zipsr-part-2-muon/"><code>ZipSR-Muon</code></a>.</li>
  </ul>
</div>

<nav class="docs-pager" aria-label="Trilogy navigation">
  <div><a href="/blog/zipsr-part-2-muon/">&larr; Prev: Part 2/3 &mdash; ZipSR Works on Muon Too</a></div>
  <div><a href="/blog/zipsr-part-1-adamw-scaling/">Start of series: Part 1/3 &mdash; ZipSR-AdamW &rarr;</a></div>
</nav>
