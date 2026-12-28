---
title: "ZipSR-AdamW Gets More Compelling as Models Scale (Part 1/3)"
slug: "zipsr-part-1-adamw-scaling"
date: 2026-12-28T11:30:00+01:00
draft: false
description: "4-bit AdamW saves 2.65× optimiser-state memory at 124M — and 6.18× at 1.0B. Enough to train a 1B transformer on one 16 GiB GPU where FP32 AdamW OOMs."
headerNote: "In collaboration with Lngel Kyo of [A2O Labs](https://a2o-labs.github.io/zipsr-adamw/)."
tags: ["blackwell", "optimisers", "quantisation", "ptx", "modal"]
---
<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Four-panel Sleek v0.2.3 ZipSR-AdamW scaling plate: top-left plots monotonic optimiser compression on a linear parameter axis from 124M (2.65x) to 1.0B (6.18x SR, 4.19x Kahan); top-right shows 355M 100M-token FineWeb validation curves where pure 4-bit ZipSR SR without Cautious tracks FP32 AdamW closely (+0.0084) whilst SR plus Cautious-2D beats FP32 by -0.0710 nats; bottom-left compares per-scale compression bars with 2D trunk share; bottom-right shows live 16 GiB RTX 5070 Ti memory where FP32 AdamW hits CUDA OOM at 774M (17.88 GiB) and 1.0B (22.41 GiB) whilst ZipSR-AdamW trains cleanly at 12.49 and 15.09 GiB">
<svg viewBox="0 0 720 592" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">A. <tspan fill="var(--color-ok)" text-decoration="underline">Monotonic Compression</tspan> (Linear Scale)</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">TRUE PARAM AXIS · EMB32 DILUTES 31.8% → 8.1%</text>
  <rect x="36.0" y="50.0" width="308.0" height="174.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="30.0" y="227.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0×</text>
  <line x1="36.0" y1="174.3" x2="344.0" y2="174.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="177.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">2×</text>
  <line x1="36.0" y1="124.6" x2="344.0" y2="124.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="128.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4×</text>
  <line x1="36.0" y1="74.9" x2="344.0" y2="74.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="78.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6×</text>
  <line x1="36.0" y1="199.1" x2="344.0" y2="199.1" stroke="var(--color-bar-3)" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="339.0" y="195.1" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">1× FP32 AdamW (12 B/p)</text>
  <text x="36.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0</text>
  <line x1="108.6" y1="50.0" x2="108.6" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="108.6" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">250M</text>
  <line x1="181.3" y1="50.0" x2="181.3" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="181.3" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">500M</text>
  <line x1="253.9" y1="50.0" x2="253.9" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="253.9" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">750M</text>
  <line x1="326.6" y1="50.0" x2="326.6" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="326.6" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">1.0B</text>
  <text x="190.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">Model parameters (linear scale)</text>
  <polygon points="72.2,158.1 139.1,113.1 260.9,74.6 322.3,70.4 322.3,199.1 72.2,199.1" fill="var(--color-ok-tint)"/>
  <polyline points="72.2,166.8 139.1,139.7 260.9,121.6 322.3,119.8" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="5 3" stroke-linejoin="round"/>
  <polyline points="72.2,158.1 139.1,113.1 260.9,74.6 322.3,70.4" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <rect x="44.0" y="57.0" width="150" height="31" fill="var(--color-surface-elevated)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="119.0" y="70.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">↗ 2.65× → 6.18× (+3.53×)</text>
  <text x="119.0" y="82.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Pure-2D asymptote: 11.29×</text>
  <circle cx="72.2" cy="158.1" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="71.2" y="147.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="middle">2.65×</text>
  <circle cx="139.1" cy="113.1" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="135.1" y="103.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">4.46×</text>
  <circle cx="260.9" cy="74.6" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="255.9" y="64.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">6.01×</text>
  <circle cx="322.3" cy="70.4" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.2"/>
  <text x="320.3" y="60.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">6.18×</text>
  <circle cx="72.2" cy="166.8" r="3.4" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1.0"/>
  <text x="78.2" y="180.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0" text-anchor="start">2.30×</text>
  <circle cx="139.1" cy="139.7" r="3.4" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1.0"/>
  <text x="143.1" y="154.7" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0" text-anchor="start">3.39×</text>
  <circle cx="260.9" cy="121.6" r="3.4" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1.0"/>
  <text x="258.9" y="136.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">4.12×</text>
  <circle cx="322.3" cy="119.8" r="3.4" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="1.0"/>
  <text x="318.3" y="134.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4.19×</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">B. 355M Quality: <tspan fill="var(--color-warn)" text-decoration="underline">Pure 4-Bit</tspan> ≈ FP32</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">100M TOK FINEWEB VAL · LOWER IS BETTER (↓)</text>
  <rect x="396.0" y="50.0" width="316.0" height="174.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="396.0" y1="216.8" x2="712.0" y2="216.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="220.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4.5</text>
  <line x1="396.0" y1="180.5" x2="712.0" y2="180.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="184.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.0</text>
  <line x1="396.0" y1="144.2" x2="712.0" y2="144.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="147.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.5</text>
  <line x1="396.0" y1="108.0" x2="712.0" y2="108.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="111.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.0</text>
  <line x1="396.0" y1="71.8" x2="712.0" y2="71.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="75.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.5</text>
  <text x="396.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0M</text>
  <line x1="472.0" y1="50.0" x2="472.0" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="472.0" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">25M</text>
  <line x1="547.9" y1="50.0" x2="547.9" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="547.9" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">50M</text>
  <line x1="623.9" y1="50.0" x2="623.9" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="623.9" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">75M</text>
  <line x1="699.8" y1="50.0" x2="699.8" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="699.8" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100M</text>
  <text x="554.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">FineWeb-10B tokens (355M · seed 42)</text>
  <polyline points="425.9,60.1 455.7,86.1 485.6,110.0 515.5,130.1 545.3,145.3 575.2,159.2 605.1,169.6 635.0,182.3 664.8,196.7 694.7,205.4 699.9,205.9" stroke="var(--color-bar-2)" stroke-width="2.4" stroke-dasharray="5 3" stroke-linejoin="round"/>
  <polyline points="425.9,60.2 455.7,86.8 485.6,111.8 515.5,131.0 545.3,145.9 575.2,159.6 605.1,169.3 635.0,181.7 664.8,195.9 694.7,204.8 699.9,205.3" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="2 2" stroke-linejoin="round"/>
  <polyline points="425.9,64.7 455.7,92.2 485.6,117.0 515.5,137.7 545.3,152.7 575.2,165.4 605.1,176.1 635.0,189.3 664.8,202.7 694.7,210.6 699.9,211.0" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="699.9" cy="205.9" r="3.2" fill="var(--color-bar-2)"/>
  <circle cx="699.9" cy="205.3" r="3.2" fill="var(--color-warn)"/>
  <circle cx="699.9" cy="211.0" r="3.6" fill="var(--color-ok)"/>
  <rect x="500.0" y="57.0" width="204" height="63" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="602.0" y="71.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">FINAL 100M-TOK FINEWEB VAL</text>
  <text x="602.0" y="85.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">FP32 AdamW: 4.6498 (13.94G)</text>
  <text x="602.0" y="98.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">Pure 4-bit noC: 4.6582 (+0.0084)</text>
  <text x="602.0" y="111.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">SR + Cautious-2D: 4.5788 (−0.071)</text>
  <text x="526.0" y="204.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">noC hugs FP32 (−4.04G)</text>
  <text x="10" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">C. Optimiser Savings by Scale (<tspan fill="var(--color-ok)" text-decoration="underline">124M → 1.0B</tspan>)</text>
  <text x="10" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">4-BIT 2D SHARE 68.2% → 91.9% · B/STORED PARAM</text>
  <rect x="36.0" y="326.0" width="308.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="30.0" y="493.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0×</text>
  <line x1="36.0" y1="446.8" x2="344.0" y2="446.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="450.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">2×</text>
  <line x1="36.0" y1="403.7" x2="344.0" y2="403.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="407.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4×</text>
  <line x1="36.0" y1="360.5" x2="344.0" y2="360.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="364.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6×</text>
  <line x1="36.0" y1="468.4" x2="344.0" y2="468.4" stroke="var(--color-bar-3)" stroke-width="1.1" stroke-dasharray="4 3"/>
  <rect x="54.0" y="432.8" width="24.0" height="57.2" fill="var(--color-ok)"/>
  <text x="66.0" y="428.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">2.65×</text>
  <rect x="82.0" y="440.4" width="24.0" height="49.6" fill="var(--color-ink-slate)"/>
  <text x="94.0" y="436.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">2.30×</text>
  <text x="80.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" text-anchor="middle">124M</text>
  <text x="80.0" y="516.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">68.2% 2D</text>
  <text x="80.0" y="528.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">4.53 B/p</text>
  <rect x="128.0" y="393.8" width="24.0" height="96.2" fill="var(--color-ok)"/>
  <text x="140.0" y="389.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">4.46×</text>
  <rect x="156.0" y="416.8" width="24.0" height="73.2" fill="var(--color-ink-slate)"/>
  <text x="168.0" y="412.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">3.39×</text>
  <text x="154.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" text-anchor="middle">355M</text>
  <text x="154.0" y="516.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">85.1% 2D</text>
  <text x="154.0" y="528.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">2.69 B/p</text>
  <rect x="202.0" y="360.3" width="24.0" height="129.7" fill="var(--color-ok)"/>
  <text x="214.0" y="356.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">6.01×</text>
  <rect x="230.0" y="401.1" width="24.0" height="88.9" fill="var(--color-ink-slate)"/>
  <text x="242.0" y="397.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">4.12×</text>
  <text x="228.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" text-anchor="middle">774M</text>
  <text x="228.0" y="516.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">91.4% 2D</text>
  <text x="228.0" y="528.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">2.00 B/p</text>
  <rect x="276.0" y="356.6" width="24.0" height="133.4" fill="var(--color-ok)"/>
  <text x="288.0" y="352.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">6.18×</text>
  <rect x="304.0" y="399.6" width="24.0" height="90.4" fill="var(--color-ink-slate)"/>
  <text x="316.0" y="395.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">4.19×</text>
  <text x="302.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="302.0" y="516.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">91.9% 2D</text>
  <text x="302.0" y="528.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">1.94 B/p</text>
  <polyline points="66.0,414.8 140.0,375.8 214.0,342.3 288.0,338.6" stroke="var(--color-ok)" stroke-width="1.3" stroke-dasharray="3 2" opacity="0.75"/>
  <polygon points="292.0,338.6 285.0,335.1 285.0,342.1" fill="var(--color-ok)"/>
  <text x="372" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">D. 16 GiB GPU: <tspan fill="var(--color-ok)" text-decoration="underline">Live Fit</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">FP32 OOM</tspan></text>
  <text x="372" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">SLEEK v0.2.3 · 0 B PLAN ERR · CEILING 15.53 GiB</text>
  <rect x="396.0" y="326.0" width="316.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="396.5" y="326.5" width="315.0" height="65.6" fill="var(--color-fail-tint)"/>
  <text x="390.0" y="493.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0</text>
  <line x1="396.0" y1="452.2" x2="712.0" y2="452.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="455.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6</text>
  <line x1="396.0" y1="414.3" x2="712.0" y2="414.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="417.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">12</text>
  <line x1="396.0" y1="376.5" x2="712.0" y2="376.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="380.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">18</text>
  <line x1="396.0" y1="338.6" x2="712.0" y2="338.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="342.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">24</text>
  <line x1="396.0" y1="392.1" x2="712.0" y2="392.1" stroke="var(--color-fail)" stroke-width="1.5" stroke-dasharray="5 3"/>
  <text x="402.0" y="339.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.8" font-weight="600">OOM zone (&gt;15.53 GiB)</text>
  <rect x="418.0" y="418.1" width="34.0" height="71.9" fill="var(--color-bar-3)"/>
  <rect x="418.0" y="402.1" width="34.0" height="16.1" fill="var(--color-surface-strong)" stroke="var(--color-bar-2)" stroke-width="1"/>
  <rect x="419.0" y="388.1" width="32.0" height="11.5" fill="var(--color-bg)" rx="1.5"/>
  <text x="435.0" y="397.1" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">13.94</text>
  <rect x="458.0" y="437.5" width="34.0" height="52.5" fill="var(--color-ok)"/>
  <rect x="458.0" y="426.2" width="34.0" height="11.3" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="475.0" y="421.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">10.11</text>
  <text x="475.0" y="451.5" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">−3.8G</text>
  <text x="455.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" text-anchor="middle">355M</text>
  <text x="455.0" y="516.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">unckpt 4×16</text>
  <text x="455.0" y="528.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">acct 8.32G</text>
  <rect x="518.0" y="377.2" width="34.0" height="112.8" fill="var(--color-fail)"/>
  <text x="535.0" y="372.2" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">17.88</text>
  <text x="535.0" y="391.2" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">OOM</text>
  <rect x="558.0" y="422.7" width="34.0" height="67.3" fill="var(--color-ok)"/>
  <rect x="558.0" y="411.2" width="34.0" height="11.5" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="575.0" y="406.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">12.49</text>
  <text x="575.0" y="436.7" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">FIT</text>
  <text x="555.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" text-anchor="middle">774M</text>
  <text x="555.0" y="516.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">ckpt 4×8</text>
  <text x="555.0" y="528.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">acct 10.67G</text>
  <rect x="618.0" y="348.7" width="34.0" height="141.3" fill="var(--color-fail)"/>
  <text x="635.0" y="343.7" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">22.41</text>
  <text x="635.0" y="362.7" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">OOM</text>
  <rect x="658.0" y="406.9" width="34.0" height="83.1" fill="var(--color-ok)"/>
  <rect x="658.0" y="394.8" width="34.0" height="12.0" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <rect x="659.0" y="380.8" width="32.0" height="11.5" fill="var(--color-bg)" rx="1.5"/>
  <text x="675.0" y="389.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">15.09</text>
  <text x="675.0" y="420.9" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">FIT</text>
  <text x="655.0" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.6" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="655.0" y="516.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">ckpt 4×4</text>
  <text x="655.0" y="528.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">acct 13.18G</text>
  <line x1="10" y1="544" x2="712" y2="544" stroke="var(--color-border)" stroke-width="0.9"/>
  <rect x="10" y="556" width="11" height="9" fill="var(--color-ok)"/>
  <text x="26" y="564" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR-AdamW<tspan x="26" dy="12.5" font-weight="400">(SR · fits 16 GiB)</tspan></text>
  <rect x="140" y="556" width="11" height="9" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1.1"/>
  <text x="156" y="564" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">Driver peak<tspan x="156" dy="12.5" font-weight="400">(overhead cap)</tspan></text>
  <rect x="252" y="556" width="11" height="9" fill="var(--color-ink-slate)"/>
  <text x="268" y="564" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR-AdamW<tspan x="268" dy="12.5" font-weight="400">(Kahan)</tspan></text>
  <line x1="366" y1="560.5" x2="378" y2="560.5" stroke="var(--color-warn)" stroke-width="2.3" stroke-dasharray="2 2"/>
  <text x="382" y="564" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR SR<tspan x="382" dy="12.5" font-weight="400">(no Cautious)</tspan></text>
  <rect x="482" y="556" width="11" height="9" fill="var(--color-bar-3)"/>
  <text x="498" y="564" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">FP32 AdamW<tspan x="498" dy="12.5" font-weight="400">(fits 16 GiB)</tspan></text>
  <rect x="594" y="556" width="11" height="9" fill="var(--color-fail)"/>
  <text x="610" y="564" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">Live v0.2.3<tspan x="610" dy="12.5" font-weight="400">FP32 CUDA OOM</tspan></text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1 — The scaling payoff at a glance.</strong> <strong>A:</strong> monotonic whole-model optimiser compression plotted on a true linear parameter scale as fixed <code>Emb32/LN32</code> protection dilutes from <code>31.8%</code> (<code>124M</code>) to <code>8.1%</code> (<code>1.0B</code>). <strong>B:</strong> unconfounded <code>355M</code> <code>100M</code>-token FineWeb validation curves proving pure 4-bit <code>ZipSR-AdamW</code> (no Cautious) matches <code>FP32 AdamW</code> (<code>+0.0084</code> nats, saving <code>4.04 GiB</code>) whilst adding Cautious-2D beats FP32 by <code>&minus;0.0710</code> nats. <strong>C–D:</strong> per-scale savings bars and live RTX 5070 Ti (<code>15.526 GiB</code>) fit proofs vs. live FP32 CUDA OOM (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_r121_scaling_deep.json"><code>results_r121_scaling_deep.json</code></a>).</figcaption>
</figure>

Does a 4-bit optimiser actually pay off once models grow past small toy runs? **Yes — decisively.** At `124M` parameters, protecting embeddings leaves only `2.65×` total optimiser savings. Scale the same recipe to **`1.0B`**, and compression climbs monotonically to **`6.18×`** — shrinking optimiser state from **`11.01 GiB` down to `1.78 GiB`** and letting a single `16 GiB` gaming GPU train models that crash standard FP32 AdamW with out-of-memory errors.

Better still, compression does not mean compromising quality or speed: in a controlled `355M` `100M`-token showdown, pure 4-bit `ZipSR-AdamW` (with Cautious-2D disabled) tracked vanilla FP32 AdamW right down the curve (**`+0.0084` nats**, saving `4.04 GiB` live VRAM), and enabling zero-VRAM Cautious-2D pulled it **`−0.0710` nats** (**`−30.1` WikiText-103 PPL**) *ahead* of FP32 AdamW. On NVIDIA B200, **`MXFP8`** beat `BF16` at **every single scale** (`1.035× → 1.125×`), and `bf16_zipsr_sr` edged past `bf16_fp32_adamw` at `774M` and `1.0B` (`61.25` vs. `61.83 ms`). *(Part 1/3 of our Blackwell Optimiser Compression Trilogy, unified on **Sleek `v0.2.3`**, zero PyTorch; raw receipts in [`sleek-experiments/zipsr-adamw/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw).)*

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
    <div class="metric-val">+0.008 / &minus;0.071</div>
    <div class="metric-label">355M 100M-tok vs. FP32 (nat)<br>pure 4-bit matches &middot; C2D beats by <code>&minus;30.1</code> PPL</div>
  </div>
  <div class="metric">
    <div class="metric-val">+12.5%</div>
    <div class="metric-label">B200 v0.2.3 MXFP8 vs. BF16 (1.0B)<br>faster at all 4 scales &middot; <code>28/28</code> 0-bit parity</div>
  </div>
</div>

<nav class="trilogy-nav" aria-label="Blackwell Optimiser Compression Trilogy">
  <div class="trilogy-nav-head">
    <span class="trilogy-nav-label">Blackwell Optimiser Compression Trilogy (3 Parts)</span>
    <span class="trilogy-nav-sub">Ologan (Sleek v0.2.3; Muon pretraining 0.2.1) &times; A2O Labs &middot; Zero PyTorch</span>
  </div>
  <div class="trilogy-grid">
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 1/3 · AdamW</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-AdamW Scaling (124M → 1.0B)</div>
      <div class="trilogy-card-metric">6.18× less state · 1.94 B/p · 16 GiB fit</div>
      <p class="trilogy-card-takeaway">4-bit AdamW scales monotonically from 124M to 1.0B, matches FP32 quality, unlocks 1.0B on one 16 GiB GPU, and speeds up B200 MXFP8.</p>
    </div>
    <a class="trilogy-card" href="/blog/zipsr-part-2-muon/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2/3 · Muon</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon Matches AdamW’s 1B Fit</div>
      <div class="trilogy-card-metric">6.34× vs AdamW · 1.74 GiB · −0.29 nat</div>
      <p class="trilogy-card-takeaway">8-bit ZipSR-Muon uses less persistent 1.0B state than 4-bit ZipSR-AdamW, fits 16 GiB live, and keeps Muon’s full −0.29 nat lead.</p>
      <span class="trilogy-card-cta">Read Part 2/3 &rarr;</span>
    </a>
    <a class="trilogy-card" href="/blog/zipsr-part-3-dion/">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 3/3 · Dion</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Dion Works Once Split</div>
      <div class="trilogy-card-metric">ρ⊥ 1.0025 · 5.45× vs AdamW · ≤1.89× PTX</div>
      <p class="trilogy-card-takeaway">Splitting BF16 (P, R) from INT8-RTN M⊥ beats BF16 accuracy, cuts 1.0B state 5.45× vs. AdamW, and runs 1.77×–1.89× faster in pure PTX.</p>
      <span class="trilogy-card-cta">Read Part 3/3 &rarr;</span>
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

Pure geometry. Keeping `emb_state_fp32=True` (A2O Labs' `Emb32/LN32` protection rule) leaves the `50,304 × D` tied token-embedding table (`wte`) and positional embeddings (`wpe`) in full FP32 state (`12 B/param`), whilst every 2D transformer projection (`12 · L · D²` parameters) drops to `1.0625 B/param` (`zipsr_sr`) or `2.0625 B/param` (`zipsr_kahan`). At `124M`, embeddings account for **`31.8%`** of all stored parameters — so `3.81 B/p` out of `4.53 B/p` goes solely to `Emb32/LN32`. As models widen and deepen to `355M`, `774M`, and `1.0B`, the `12 · L · D²` 2D trunk grows quadratically whilst vocabulary size stays fixed, pushing the 4-bit 2D share from **`68.2%` → `85.1%` → `91.4%` → `91.9%`** and driving whole-model compression monotonically from **`2.65×` → `4.46×` → `6.01×` → `6.18×`** (`zipsr_sr`) and **`2.30×` → `3.39×` → `4.12×` → `4.19×`** (`zipsr_kahan`):

<div class="bench-panel" aria-label="Full-model ZipSR-AdamW optimiser state breakdown from 124M to 1.0B">
  <div class="bench-legend" aria-label="State breakdown legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>4-bit 2D ZipSR state</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>FP32 <code>Emb32/LN32</code> protected state (or FP32 <code>m + v</code>)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master copy</span></span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">Full-Model Optimiser State: Fixed <code>Emb32/LN32</code> Dilutes 31.8% &rarr; 8.1%</div>
      <span class="visual-scale-note" style="white-space:nowrap;">Linear &middot; max 12 B/p</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(all scales &middot; 4B master + 8B m,v)</span></span>
        <span class="bar-val">12.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 12.00 bytes per stored parameter across all scales">
        <span class="seg seg-waste" style="width: 33.33%;"><span>4.00B master</span></span>
        <span class="seg seg-keep-slate" style="width: 66.67%;"><span>8.00B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 124M</strong> <span class="bar-sub">(68.2% 2D &middot; 0.526 GiB)</span></span>
        <span class="bar-val">4.53 B/p <span class="bar-mult">2.65&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 124M uses 4.53 bytes per parameter, 2.65 times compression">
        <span class="seg seg-keep-slate" style="width: 31.73%;"><span>3.81B Emb32/LN32</span></span>
        <span class="seg bar-fill-ok" style="width: 6.04%; min-width: 44px;"><span>0.73B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 355M</strong> <span class="bar-sub">(85.1% 2D &middot; 0.889 GiB)</span></span>
        <span class="bar-val bar-val-ok">2.69 B/p <span class="bar-mult bar-mult-ok">4.46&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 355M uses 2.69 bytes per parameter, 4.46 times compression">
        <span class="seg seg-keep-slate" style="width: 14.88%;"><span>1.79B Emb32</span></span>
        <span class="seg bar-fill-ok" style="width: 7.53%; min-width: 48px;"><span>0.90B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 774M</strong> <span class="bar-sub">(91.4% 2D &middot; 1.439 GiB)</span></span>
        <span class="bar-val bar-val-ok">2.00 B/p <span class="bar-mult bar-mult-ok">6.01&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 774M uses 2.00 bytes per parameter, 6.01 times compression">
        <span class="seg seg-keep-slate" style="width: 8.54%; min-width: 48px;"><span>1.03B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.09%; min-width: 48px;"><span>0.97B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>ZipSR-AdamW (SR) &middot; 1.0B</strong> <span class="bar-sub">(91.9% 2D &middot; 1.782 vs. 11.013 GiB)</span></span>
        <span class="bar-val bar-val-ok">1.94 B/p <span class="bar-mult bar-mult-ok">6.18&times; less</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-AdamW SR at 1.0B uses 1.94 bytes per parameter, 6.18 times compression">
        <span class="seg seg-keep-slate" style="width: 8.04%; min-width: 46px;"><span>0.97B</span></span>
        <span class="seg bar-fill-ok" style="width: 8.14%; min-width: 48px;"><span>0.98B</span></span>
      </div>
    </div>
  </div>
  <p class="bench-footnote">Bar segments account for 1D LayerNorm/bias tensors at <code>8 B/p</code> (no FP32 master copy); segment totals differ by <code>0.01 B/p</code> due to rounding.</p>
</div>

On a single consumer `16 GiB` GPU (**NVIDIA GeForce RTX 5070 Ti**, `15.526 GiB` driver-reported VRAM), that crossover pulls both **GPT-2 Large (`774M`)** and **GPT-2 `1.0B` (`985.4M`)** cleanly underneath the OOM cliff. Two independent Sleek `v0.2.3` checks prove this live on silicon (`mxfp8_hybrid`, `seq_len=1024`, `enable_pdl=True`, `SLEEK_DSL_BLOCK=torch`):

1. **Byte-exact offline planning (`0 B` error):** Pure-CPU `ag.Trainer.plan_memory(..., device="rtx5070ti")` matched live GPU `trainer.summary()["total_accounted_bytes"]` to **`0 B` error** at all four scales (the JSON stores exact `plan_memory_rtx5070ti.total_accounted_bytes` alongside 3-dp `accounted_vram_gib`: `5.049`, `8.320`, `10.668`, and `13.176 GiB`). Even `zipsr_kahan` fits inside `16 GiB` at both larger scales (`11.327 GiB` accounted at `774M`; `14.020 GiB` accounted at `1.0B`).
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

*Parameter count note: Part 1 tables report **active** (tied, unpadded `50,257`-vocab) parameters (`124.4M / 354.8M / 774.0M / 985.4M`); Parts 2 and 3 report **stored** (tied, padded `50,304`-vocab) parameters (`124.5M / 354.9M / 774.1M / 985.5M`, i.e., `active + 47 × D`).*

---

## 2. Unconfounded `355M` `100M`-Token Ablation: Pure 4-Bit vs. Cautious-2D vs. Kahan {#gpt2-355m-head-to-head}

Earlier `ZipSR-AdamW` benchmarks compared ZipSR with **Cautious-2D masking enabled** directly against vanilla FP32 AdamW — conflating two independent effects: **4-bit optimiser state quantisation** and **Cautious-2D update masking**. At `355M` (`24L/16H/1024D`, `354.8M` active params), FP32-master AdamW still fits inside `16 GiB`, letting us run a strictly **unconfounded four-arm head-to-head** on identical silicon, data stream, and `seed = 42` *(setup: `Sleek v0.2.3`, uncheckpointed `BS = 4 × 16 = 65,536 tok/step`, `single_graph_micro_steps=True`, `mxfp8_hybrid`, `1,526` steps = `100.01M` tokens/arm, 5/80/15 WSD `1-sqrt → 0.0`, `lr = 3.0e-4`, `wd = 0.1` 2D-only, `grad_clip = 1.0`)*.

In addition, we branched both SR arms at **85% cooldown start (`step 1,297`)** to test **85% Tail-Switch** (hot-swapping `SR → INT8 Kahan` strictly for the final 229 decay steps, zeroing `c_q` while keeping `m_q`, `v_q`, `s_m`, `s_v` intact) alongside a full-run `INT8 Kahan` arm:

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel GPT-2 355M 100M-token controlled ablation: left panel plots FineWeb validation loss across all four arms with shaded 15 percent WSD decay showing FP32 AdamW and ZipSR SR without Cautious overlapping tightly while ZipSR SR plus Cautious-2D and Kahan plus Cautious-2D pull decisively below both; right panel decomposes the exact milli-nat deltas isolating +8.4 mnat pure 4-bit quantisation, -79.3 mnat pure Cautious-2D gain, -71.0 mnat net win vs FP32, and neutral -0.2 / +0.3 mnat Tail-Switch">
<svg viewBox="0 0 720 348" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">GPT-2 355M <tspan fill="var(--color-ok)" text-decoration="underline">4-Arm FineWeb Val</tspan> (100M Tok)</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SLEEK v0.2.3 · UNCKPT 4×16 · 5/80/15 WSD · 0-BIT</text>
  <rect x="38.0" y="50.0" width="306.0" height="198.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="290.5" y="50.5" width="44.6" height="197.0" fill="var(--color-warn-tint)"/>
  <line x1="290.5" y1="50.0" x2="290.5" y2="248.0" stroke="var(--color-warn)" stroke-width="1" stroke-dasharray="3 3"/>
  <text x="312.8" y="64.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">WSD</text>
  <line x1="38.0" y1="243.9" x2="344.0" y2="243.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="247.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4.5</text>
  <line x1="38.0" y1="202.6" x2="344.0" y2="202.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="206.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.0</text>
  <line x1="38.0" y1="161.4" x2="344.0" y2="161.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="164.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.5</text>
  <line x1="38.0" y1="120.1" x2="344.0" y2="120.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="123.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.0</text>
  <line x1="38.0" y1="78.9" x2="344.0" y2="78.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="82.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.5</text>
  <text x="38.0" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0M</text>
  <line x1="112.3" y1="50.0" x2="112.3" y2="248.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="112.3" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">25M</text>
  <line x1="186.5" y1="50.0" x2="186.5" y2="248.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="186.5" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">50M</text>
  <line x1="260.8" y1="50.0" x2="260.8" y2="248.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="260.8" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">75M</text>
  <line x1="335.1" y1="50.0" x2="335.1" y2="248.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="335.1" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100M</text>
  <text x="191.0" y="277.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">Tokens seen (1,526 steps · step 0 = 11.09)</text>
  <polyline points="67.2,65.7 96.4,95.2 125.6,122.4 154.8,145.3 184.0,162.5 213.2,178.4 242.4,190.3 271.6,204.7 300.8,221.0 330.0,231.0 335.1,231.5" stroke="var(--color-bar-2)" stroke-width="2.2" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="335.1" cy="231.5" r="3.2" fill="var(--color-bar-2)"/>
  <polyline points="67.2,65.7 96.4,96.0 125.6,124.5 154.8,146.3 184.0,163.2 213.2,178.8 242.4,189.8 271.6,204.0 300.8,220.2 330.0,230.2 335.1,230.8" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="2 2" stroke-linejoin="round"/>
  <circle cx="335.1" cy="230.8" r="3.2" fill="var(--color-warn)"/>
  <polyline points="67.2,69.2 96.4,101.6 125.6,131.1 154.8,154.0 184.0,170.7 213.2,185.6 242.4,197.4 271.6,212.5 300.8,227.2 330.0,236.6 335.1,237.0" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <circle cx="335.1" cy="237.0" r="3.2" fill="var(--color-ink-slate)"/>
  <polyline points="67.2,70.8 96.4,102.1 125.6,130.3 154.8,153.9 184.0,171.0 213.2,185.4 242.4,197.6 271.6,212.6 300.8,227.8 330.0,236.8 335.1,237.4" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="335.1" cy="237.4" r="3.2" fill="var(--color-ok)"/>
  <rect x="122.0" y="58.0" width="168" height="68" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="206.0" y="71.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">100M-TOK FINEWEB VAL</text>
  <text x="206.0" y="84.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">FP32 AdamW: 4.6498</text>
  <text x="206.0" y="97.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">SR (noC): 4.6582 (+8.4m)</text>
  <text x="206.0" y="109.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">Kahan+C2D: 4.5831 (−66.7m)</text>
  <text x="206.0" y="121.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.7" font-weight="600" text-anchor="middle">SR+C2D: 4.5788 (−71.0m)</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600"><tspan fill="var(--color-ok)" text-decoration="underline">Clean Attribution</tspan>: Quant vs. C2D</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">VAL DELTA (MILLI-NATS · ← BETTER)</text>
  <rect x="504.0" y="50.0" width="208.0" height="198.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="523.8" y1="50.0" x2="523.8" y2="248.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="523.8" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">-80</text>
  <line x1="589.8" y1="50.0" x2="589.8" y2="248.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="589.8" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">-40</text>
  <line x1="655.9" y1="50.0" x2="655.9" y2="248.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.2" stroke-dasharray="3 2"/>
  <text x="655.9" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">0</text>
  <line x1="688.9" y1="50.0" x2="688.9" y2="248.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="688.9" y="262.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">+20</text>
  <text x="608.0" y="277.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">FineWeb val Δ (mnat · ← better)</text>
  <text x="498.0" y="74.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">Pure 4-bit (noC−FP32)</text>
  <rect x="655.9" y="62.0" width="13.8" height="17.0" fill="var(--color-warn)"/>
  <text x="674.7" y="74.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+8.4 m</text>
  <text x="498.0" y="105.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">Pure C2D (C2D−noC)</text>
  <rect x="524.9" y="93.0" width="130.9" height="17.0" fill="var(--color-ok)"/>
  <text x="530.9" y="105.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">−79.3 m</text>
  <text x="498.0" y="136.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">Net SR+C2D vs FP32</text>
  <rect x="538.7" y="124.0" width="117.1" height="17.0" fill="var(--color-ok)"/>
  <text x="544.7" y="136.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">−71.0 m</text>
  <text x="498.0" y="167.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">Full Kahan vs SR</text>
  <rect x="655.9" y="155.0" width="7.0" height="17.0" fill="var(--color-ink-slate)"/>
  <text x="667.9" y="167.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+4.3 m</text>
  <text x="498.0" y="198.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">85% Tail-Sw (noC)</text>
  <rect x="653.5" y="186.0" width="2.4" height="17.0" fill="var(--color-bar-2)"/>
  <text x="648.5" y="198.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="end">−0.2 m</text>
  <text x="498.0" y="229.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">85% Tail-Sw (C2D)</text>
  <rect x="655.9" y="217.0" width="2.4" height="17.0" fill="var(--color-bar-2)"/>
  <text x="663.3" y="229.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+0.3 m</text>
  <line x1="10" y1="292" x2="712" y2="292" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="10" y1="308" x2="28" y2="308" stroke="var(--color-bar-2)" stroke-width="2.4" stroke-dasharray="4 3"/>
  <text x="34" y="311" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">FP32 AdamW <tspan font-weight="400">(vanilla)</tspan></text>
  <line x1="170" y1="308" x2="188" y2="308" stroke="var(--color-warn)" stroke-width="2.4" stroke-dasharray="2 2"/>
  <text x="194" y="311" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR SR <tspan font-weight="400">(no Cautious)</tspan></text>
  <line x1="336" y1="308" x2="354" y2="308" stroke="var(--color-ok)" stroke-width="2.4"/>
  <text x="360" y="311" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR SR+C2D <tspan font-weight="400">(winner)</tspan></text>
  <line x1="518" y1="308" x2="536" y2="308" stroke="var(--color-ink-slate)" stroke-width="2.4" stroke-dasharray="5 2"/>
  <text x="542" y="311" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR Kahan <tspan font-weight="400">+ Cautious-2D</tspan></text>
  <text x="10" y="334" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.9">Seed noise floor at 124M is ±2.1 mnat — Cautious-2D (−79.3 mnat) is 38× above noise; 85% Tail-Switch is neutral.</text>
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

1. **Pure 4-bit compression matches FP32 whilst saving `4.04 GiB` and running faster:** Comparing `zipsr_sr_nocautious` directly against vanilla `fp32_adamw` isolates masterless BF16-SR + 4-bit preconditioner-space states with zero confounds — `4.46×` smaller optimiser state (`3.966 → 0.889 GiB`), **`−4.04 GiB`** live driver VRAM peak, **`+1.1%`** faster steps (`44,493` vs. `44,026 tok/s`), tracking slightly *below* FP32 through `59M` tokens and finishing within **`+0.00836` nats**.
2. **Cautious-2D delivers a huge free gain (`−0.07931` nats / `−37.13` WT-103 PPL):** Enabling 2D Cautious masking costs `0 B` VRAM and `0 ms` latency whilst pulling `ZipSR-AdamW` **`−0.07095` nats** (`−30.12` WikiText-103 PPL) ahead of vanilla FP32 AdamW.
3. **Pure 4-bit SR holds its own without Kahan at `100M` tokens:** Neither 85% Tail-Switch (`−0.00016` noC / `+0.00034` C2D) nor full-run `INT8 Kahan` (`+0.00427` nats vs. SR) beat pure 4-bit SR under the `15%` WSD cooldown at `100M` tokens — making `bf16_sr_noeco` (non-Kahan / no error-compensation) + Cautious-2D the cleanest default (`0.889 GiB`, `4.46×` compression). Meanwhile, `O(1)`-RAM Tail-50% linear SWA (`HostPolyakEMA`, `restore_row_rms=True`, `0 B` GPU VRAM) stays tightly bounded at `+0.00377` to `+0.00422` nats across all three ZipSR arms. *(Note: `fp32_adamw`'s raw evaluation and full 12-point curve are completely valid; its post-run SWA pass is omitted because our pre-fix `_make_eval_params_view` read `AdamW`'s arena `"master"` slot on `float32` LayerNorm/bias tensors, which remain at step-0 init — fixed in `run_r121_scaling_deep.py` with a `if dt_name == "float32": continue` guard and regression test.)*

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

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel four-scale training curve chart on a single 16 GiB RTX 5070 Ti: left panel plots FineWeb-10B validation loss against tokens seen across 124M, 355M ZipSR Cautious-2D, 355M FP32 AdamW, 774M (65M tokens), and 1.0B (50M tokens); right panel plots held-out WikiText-103 perplexity on a log scale across the same five runs">
<svg viewBox="0 0 720 344" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600"><tspan fill="var(--color-ok)" text-decoration="underline">Four-Scale FineWeb Val</tspan> (16 GiB GPU)</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SLEEK v0.2.3 · 5/80/15 WSD · 124M → 1.0B · 0 NaNs</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">Held-Out <tspan fill="var(--color-accent)" text-decoration="underline">WikiText-103 PPL</tspan> (Log)</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">247K HELD-OUT TOKENS · ZERO-PYTORCH EXACT EVAL</text>
  <rect x="38.0" y="50.0" width="306.0" height="196.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="400.0" y="50.0" width="312.0" height="196.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="38.0" y1="225.0" x2="344.0" y2="225.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="228.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4.5</text>
  <line x1="38.0" y1="190.0" x2="344.0" y2="190.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="193.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.0</text>
  <line x1="38.0" y1="155.0" x2="344.0" y2="155.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="158.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.5</text>
  <line x1="38.0" y1="120.0" x2="344.0" y2="120.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="123.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.0</text>
  <line x1="38.0" y1="85.0" x2="344.0" y2="85.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="32.0" y="88.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.5</text>
  <line x1="400.0" y1="241.7" x2="712.0" y2="241.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="394.0" y="245.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">150</text>
  <line x1="400.0" y1="209.7" x2="712.0" y2="209.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="394.0" y="213.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">250</text>
  <line x1="400.0" y1="166.3" x2="712.0" y2="166.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="394.0" y="169.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">500</text>
  <line x1="400.0" y1="122.9" x2="712.0" y2="122.9" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="394.0" y="126.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">1000</text>
  <line x1="400.0" y1="79.4" x2="712.0" y2="79.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="394.0" y="82.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">2000</text>
  <text x="38.0" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0M</text>
  <text x="400.0" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">0M</text>
  <line x1="110.9" y1="50.0" x2="110.9" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <line x1="474.3" y1="50.0" x2="474.3" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="110.9" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">25M</text>
  <text x="474.3" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">25M</text>
  <line x1="183.7" y1="50.0" x2="183.7" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <line x1="548.6" y1="50.0" x2="548.6" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="183.7" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">50M</text>
  <text x="548.6" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">50M</text>
  <line x1="256.6" y1="50.0" x2="256.6" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <line x1="622.9" y1="50.0" x2="622.9" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="256.6" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">75M</text>
  <text x="622.9" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">75M</text>
  <line x1="329.4" y1="50.0" x2="329.4" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <line x1="697.1" y1="50.0" x2="697.1" y2="246.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="329.4" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100M</text>
  <text x="697.1" y="260.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100M</text>
  <text x="191.0" y="275.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Tokens seen · lower is better</text>
  <text x="556.0" y="275.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Tokens seen · WikiText-103 perplexity</text>
  <polyline points="61.9,93.3 85.7,122.1 109.6,147.7 133.5,164.5 157.4,178.4 181.2,192.2 205.1,202.9 229.0,210.0 252.9,214.4 276.7,218.2 300.6,227.4 324.5,234.0 329.5,234.5" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="329.5" cy="234.5" r="3.2" fill="var(--color-ok)"/>
  <polyline points="424.3,81.0 448.7,102.4 473.0,124.7 497.4,140.7 521.7,154.0 546.1,186.2 570.4,196.3 594.7,204.8 619.1,210.7 643.4,212.9 667.8,226.1 692.1,238.5 697.2,238.8" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="697.2" cy="238.8" r="3.2" fill="var(--color-ok)"/>
  <polyline points="66.6,78.2 95.3,104.7 123.9,128.6 152.6,148.6 181.2,163.2 209.9,175.4 238.5,185.7 267.2,198.5 295.8,211.4 324.5,219.0 329.5,219.5" stroke="var(--color-ink-slate)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="329.5" cy="219.5" r="3.2" fill="var(--color-ink-slate)"/>
  <polyline points="429.2,67.3 458.4,86.6 487.6,105.2 516.8,121.4 546.1,139.5 575.3,151.6 604.5,165.2 633.7,191.3 662.9,204.4 692.1,218.1 697.2,218.2" stroke="var(--color-ink-slate)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="697.2" cy="218.2" r="3.2" fill="var(--color-ink-slate)"/>
  <polyline points="66.6,73.8 95.3,98.8 123.9,122.0 152.6,141.3 181.2,156.0 209.9,169.4 238.5,179.5 267.2,191.8 295.8,205.6 324.5,214.1 329.5,214.5" stroke="var(--color-bar-3)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="329.5" cy="214.5" r="3.2" fill="var(--color-bar-3)"/>
  <polyline points="429.2,63.7 458.4,81.8 487.6,99.6 516.8,113.0 546.1,128.6 575.3,144.3 604.5,154.2 633.7,179.6 662.9,196.1 692.1,209.6 697.2,210.1" stroke="var(--color-bar-3)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <circle cx="697.2" cy="210.1" r="3.2" fill="var(--color-bar-3)"/>
  <polyline points="57.1,77.2 76.2,102.2 95.3,125.0 114.4,144.0 133.5,158.6 152.6,171.3 171.7,181.0 190.8,187.6 209.9,205.3 227.5,211.7" stroke="var(--color-accent)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="227.5" cy="211.7" r="3.2" fill="var(--color-accent)"/>
  <polyline points="419.5,66.0 438.9,83.5 458.4,101.9 477.9,121.2 497.4,132.9 516.8,143.8 536.3,161.1 555.8,174.5 575.3,197.1 593.2,206.1" stroke="var(--color-accent)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="593.2" cy="206.1" r="3.2" fill="var(--color-accent)"/>
  <polyline points="49.9,68.9 61.9,92.0 73.8,109.7 85.7,126.4 97.7,140.4 109.6,151.2 121.6,160.6 133.5,168.9 145.4,175.5 157.4,183.2 169.3,195.5 181.2,202.4 183.7,202.9" stroke="var(--color-warn)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="183.7" cy="202.9" r="3.2" fill="var(--color-warn)"/>
  <polyline points="412.2,59.1 424.3,80.8 436.5,86.1 448.7,99.4 460.9,112.1 473.0,123.6 485.2,136.4 497.4,145.6 509.5,158.3 521.7,169.8 533.9,188.1 546.1,197.4 548.6,197.6" stroke="var(--color-warn)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="548.6" cy="197.6" r="3.2" fill="var(--color-warn)"/>
  <line x1="10" y1="292" x2="712" y2="292" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="10" y1="309" x2="26" y2="309" stroke="var(--color-ok)" stroke-width="2.4"/>
  <text x="31" y="312" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">124M (100M): 4.365 / 157 PPL</text>
  <line x1="246" y1="309" x2="262" y2="309" stroke="var(--color-ink-slate)" stroke-width="2.4"/>
  <text x="267" y="312" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">355M ZipSR C2D: 4.579 / 218 PPL</text>
  <line x1="500" y1="309" x2="516" y2="309" stroke="var(--color-bar-3)" stroke-width="2.4" stroke-dasharray="4 3"/>
  <text x="521" y="312" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">355M FP32: 4.650 / 248 PPL</text>
  <line x1="10" y1="329" x2="26" y2="329" stroke="var(--color-accent)" stroke-width="2.4"/>
  <text x="31" y="332" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">774M ZipSR C2D (65M · fits 12.5G): 4.690 / 265 PPL</text>
  <line x1="366" y1="329" x2="382" y2="329" stroke="var(--color-warn)" stroke-width="2.4"/>
  <text x="387" y="332" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">1.0B ZipSR C2D (50M · fits 15.1G): 4.815 / 303 PPL</text>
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

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel Sleek v0.2.3 NVIDIA B200 scaling figure: left panel plots MXFP8-Hybrid and NVFP4 speedup over BF16 ZipSR SR on a linear parameter axis showing MXFP8 beating BF16 at all four scales from 1.035x to 1.125x and NVFP4 crossing above BF16 to 1.020x at 1.0B; right panel plots live B200 driver peak HBM3e saved growing from 0.84 GiB at 124M to 9.25 GiB at 1.0B">
<svg viewBox="0 0 720 330" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">B200 <tspan fill="var(--color-ok)" text-decoration="underline">MXFP8</tspan> &amp; <tspan fill="var(--color-accent)" text-decoration="underline">NVFP4</tspan> vs. BF16</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">sm_100a · 28/28 0-BIT · 12/12 HW CVT.RS · LINEAR</text>
  <rect x="44.0" y="50.0" width="300.0" height="190.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="44.5" y="164.0" width="299.0" height="75.5" fill="var(--color-fail-tint)"/>
  <line x1="44.0" y1="227.3" x2="344.0" y2="227.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="38.0" y="230.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">0.90×</text>
  <line x1="44.0" y1="195.7" x2="344.0" y2="195.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="38.0" y="199.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">0.95×</text>
  <line x1="44.0" y1="164.0" x2="344.0" y2="164.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.2" stroke-dasharray="5 3"/>
  <text x="38.0" y="167.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">1.00×</text>
  <line x1="44.0" y1="132.3" x2="344.0" y2="132.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="38.0" y="135.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">1.05×</text>
  <line x1="44.0" y1="100.7" x2="344.0" y2="100.7" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="38.0" y="104.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">1.10×</text>
  <line x1="44.0" y1="69.0" x2="344.0" y2="69.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="38.0" y="72.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">1.15×</text>
  <text x="44.0" y="254.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">0</text>
  <line x1="114.8" y1="50.0" x2="114.8" y2="240.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="114.8" y="254.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">250M</text>
  <line x1="185.5" y1="50.0" x2="185.5" y2="240.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="185.5" y="254.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">500M</text>
  <line x1="256.3" y1="50.0" x2="256.3" y2="240.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="256.3" y="254.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">750M</text>
  <line x1="327.0" y1="50.0" x2="327.0" y2="240.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="327.0" y="254.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">1.0B</text>
  <text x="194.0" y="269.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Model params (linear) · speedup vs BF16 SR</text>
  <polygon points="79.2,142.1 144.4,116.2 263.1,96.2 322.9,84.9 322.9,164.0 79.2,164.0" fill="var(--color-ok-tint)"/>
  <polyline points="79.2,142.1 144.4,116.2 263.1,96.2 322.9,84.9" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <polyline points="79.2,215.1 144.4,202.9 263.1,168.9 322.9,151.3" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <circle cx="79.2" cy="142.1" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="78.2" y="131.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">1.035×</text>
  <circle cx="144.4" cy="116.2" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="144.4" y="106.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="middle">1.075×</text>
  <circle cx="263.1" cy="96.2" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="259.1" y="86.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">1.107×</text>
  <circle cx="322.9" cy="84.9" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="320.9" y="74.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">1.125×</text>
  <polygon points="79.2,211.1 83.2,215.1 79.2,219.1 75.2,215.1" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1"/>
  <text x="83.2" y="230.1" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="start">0.919×</text>
  <polygon points="144.4,198.9 148.4,202.9 144.4,206.9 140.4,202.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1"/>
  <text x="144.4" y="217.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">0.939×</text>
  <polygon points="263.1,164.9 267.1,168.9 263.1,172.9 259.1,168.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1"/>
  <text x="259.1" y="183.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">0.992×</text>
  <polygon points="322.9,147.3 326.9,151.3 322.9,155.3 318.9,151.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1"/>
  <text x="319.9" y="141.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">1.020×</text>
  <rect x="50.0" y="56.0" width="166" height="29" fill="var(--color-surface-elevated)" stroke="var(--color-ok)" stroke-width="0.85"/>
  <text x="133.0" y="68.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="middle">MXFP8 wins all 4 (↗ 1.125×)</text>
  <text x="133.0" y="80.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">NVFP4 crosses 1× at 1.0B</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">B200 <tspan fill="var(--color-ok)" text-decoration="underline">Live HBM3e Saved</tspan> vs. FP32</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">DRIVER PEAK REDUCTION (GiB) · SAME OR FASTER</text>
  <rect x="396.0" y="50.0" width="316.0" height="190.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="390.0" y="243.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">0G</text>
  <line x1="396.0" y1="204.8" x2="712.0" y2="204.8" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="208.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">2G</text>
  <line x1="396.0" y1="169.6" x2="712.0" y2="169.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="173.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">4G</text>
  <line x1="396.0" y1="134.4" x2="712.0" y2="134.4" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="137.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">6G</text>
  <line x1="396.0" y1="99.3" x2="712.0" y2="99.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="102.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">8G</text>
  <line x1="396.0" y1="64.1" x2="712.0" y2="64.1" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="390.0" y="67.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">10G</text>
  <rect x="414.0" y="225.2" width="24.0" height="14.8" fill="var(--color-ok)"/>
  <text x="426.0" y="220.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">0.84G</text>
  <rect x="442.0" y="226.3" width="24.0" height="13.7" fill="var(--color-ink-slate)"/>
  <text x="454.0" y="221.3" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">0.78G</text>
  <text x="440.0" y="254.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.4" text-anchor="middle">124M</text>
  <text x="440.0" y="266.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">893k tok/s</text>
  <rect x="488.0" y="186.1" width="24.0" height="53.9" fill="var(--color-ok)"/>
  <text x="500.0" y="181.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">3.06G</text>
  <rect x="516.0" y="191.1" width="24.0" height="48.9" fill="var(--color-ink-slate)"/>
  <text x="528.0" y="186.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">2.78G</text>
  <text x="514.0" y="254.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.4" text-anchor="middle">355M</text>
  <text x="514.0" y="266.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">369k tok/s</text>
  <rect x="562.0" y="113.0" width="24.0" height="127.0" fill="var(--color-ok)"/>
  <text x="574.0" y="108.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">7.22G</text>
  <rect x="590.0" y="124.6" width="24.0" height="115.4" fill="var(--color-ink-slate)"/>
  <text x="602.0" y="119.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">6.56G</text>
  <text x="588.0" y="254.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.4" text-anchor="middle">774M</text>
  <text x="588.0" y="266.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">164k tok/s</text>
  <rect x="636.0" y="77.3" width="24.0" height="162.7" fill="var(--color-ok)"/>
  <text x="648.0" y="72.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="middle">9.25G</text>
  <rect x="664.0" y="92.1" width="24.0" height="147.9" fill="var(--color-ink-slate)"/>
  <text x="676.0" y="87.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">8.41G</text>
  <text x="662.0" y="254.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.4" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="662.0" y="266.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">150k tok/s</text>
  <rect x="404.0" y="56.0" width="176" height="31" fill="var(--color-surface-elevated)" stroke="var(--color-border-strong)" stroke-width="0.85"/>
  <text x="492.0" y="69.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" font-weight="600" text-anchor="middle">1.0B BF16 SR: 21.5 vs 30.8G</text>
  <text x="492.0" y="81.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">−9.25 GiB · 61.25 vs 61.83 ms</text>
  <line x1="10" y1="286" x2="712" y2="286" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="10" y="298" width="11" height="9" fill="var(--color-ok)"/>
  <text x="26" y="306" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">MXFP8-Hybrid / ZipSR SR<tspan x="26" dy="12.5" font-weight="400">(HW cvt.rs · 1.125× at 1.0B)</tspan></text>
  <polygon points="246,298 251,303 246,308 241,303" fill="var(--color-accent)"/>
  <text x="258" y="306" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">NVFP4 ZipSR SR<tspan x="258" dy="12.5" font-weight="400">(crosses above BF16: 1.020×)</tspan></text>
  <rect x="478" y="298" width="11" height="9" fill="var(--color-ink-slate)"/>
  <text x="494" y="306" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR (INT8 Kahan)<tspan x="494" dy="12.5" font-weight="400">(HBM3e saved: up to 8.41 GiB)</tspan></text>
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
            <th>0-Bit Parity (total graph nodes)</th>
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
SLEEK_DSL_BLOCK=torch python3 run_r121_scaling_deep.py --mode train --scales 124m 355m 774m 1b --probe-fp32-oom --run-tail-switch --resume --out results_r121_scaling_deep.json

# 3. Local RTX 5070 Ti: 355M bf16 vs. mxfp8_hybrid parity & 124M 2-seed variance
SLEEK_DSL_BLOCK=torch python3 run_r121_pending_local.py --out results_r121_pending_local.json

# 4. NVIDIA B200 (sm_100a): 28-config throughput/0-bit parity + 10-step 774M/1.0B FP32 parity
SLEEK_DSL_BLOCK=torch python3 run_r121_scaling_deep.py --mode b200_verify --scales 124m 355m 774m 1b --out results_r121_b200_v023.json
```

<div class="callout" role="note" aria-label="Remaining datacentre horizon">
  <p><strong>Remaining Datacentre Horizon (Future B200/B300 Phase):</strong> All practical single-16 GiB checks from our initial review draft are now complete. Deferred solely to multi-hour datacentre budgets: Chinchilla-scale <code>1B+</code>-token pretraining runs for <code>355M / 774M / 1.0B</code>, 3+-seed confidence intervals at <code>D &ge; 1024</code>, and downstream <strong>LAMBADA</strong> perplexity evaluation.</p>
</div>

<nav class="docs-pager" aria-label="Trilogy navigation">
  <div><span>Part 1/3 &middot; AdamW</span></div>
  <div><a href="/blog/zipsr-part-2-muon/">Next: Part 2/3 &mdash; ZipSR Works on Muon Too &rarr;</a></div>
</nav>
