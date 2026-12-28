---
title: "ZipSR Works on Muon Too — Same 1B Fit as AdamW, Better Loss (Part 2/3)"
slug: "zipsr-part-2-muon"
date: 2026-12-28T11:35:00+01:00
draft: false
description: "Yes — ZipSR works on Muon just as well as AdamW. 8-bit ZipSR-Muon uses less 1.0B state than 4-bit ZipSR-AdamW, fits 16 GiB, and beats AdamW by 0.29 nat."
headerNote: "In collaboration with Lngel Kyo of [A2O Labs](https://a2o-labs.github.io/zipsr-adamw/)."
tags: ["blackwell", "optimisers", "muon", "quantisation", "ptx", "modal"]
---
<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Four-panel ZipSR-Muon executive plate: top-left plots 124M 100M-token FineWeb training curves where ZipSR-Muon INT8 overlays FP32 Muon (+0.0023 val) while beating FP32 AdamW by -0.290 nats; top-right plots whole-model persistent state compression on a linear parameter axis showing ZipSR-Muon reaching 6.34x vs FP32 AdamW (edging past 4-bit ZipSR-AdamW at 6.18x) and 4.40x vs FP32 Muon; bottom-left shows single-16 GiB RTX 5070 Ti memory where both FP32 AdamW (22.4 GiB) and FP32 Muon (19.1 GiB) hit live CUDA OOM at 1.0B whilst ZipSR-Muon trains cleanly at 13.22 GiB accounted / 14.98 GiB peak; bottom-right previews the one catch where 8-bit INT8-RTN beats 4-bit NF4 by 17.5x at 355M">
<svg viewBox="0 0 720 586" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">A. 124M Quality: <tspan fill="var(--color-ok)" text-decoration="underline">Keeps Full Muon Win</tspan></text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">100M TOK FINEWEB TRAIN CURVES · BOX = FINAL VAL</text>
  <rect x="36.0" y="50.0" width="308.0" height="174.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="36.0" y1="221.2" x2="344.0" y2="221.2" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="224.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4.0</text>
  <line x1="36.0" y1="193.1" x2="344.0" y2="193.1" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="36.0" y1="165.1" x2="344.0" y2="165.1" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="168.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.0</text>
  <line x1="36.0" y1="137.0" x2="344.0" y2="137.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="36.0" y1="108.9" x2="344.0" y2="108.9" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="112.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.0</text>
  <line x1="36.0" y1="80.9" x2="344.0" y2="80.9" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="36.0" y1="52.8" x2="344.0" y2="52.8" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="30.0" y="56.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">7.0</text>
  <text x="36.3" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">5M</text>
  <line x1="115.6" y1="50.0" x2="115.6" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="115.6" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">30M</text>
  <line x1="210.8" y1="50.0" x2="210.8" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="210.8" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">60M</text>
  <line x1="337.7" y1="50.0" x2="337.7" y2="224.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="337.7" y="238.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.3" text-anchor="middle">100M</text>
  <text x="190.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Training tokens (3,052 WSD steps)</text>
  <polyline points="36.3,72.8 52.1,82.6 67.9,96.2 83.7,126.4 99.5,130.4 115.3,128.1 131.0,144.4 146.8,143.8 162.6,172.2 178.4,157.8 194.2,172.8 210.0,171.0 225.8,185.9 241.6,180.7 257.4,179.0 273.2,195.1 289.0,193.5 304.8,187.5 320.6,201.5 336.4,194.8 337.7,201.3" stroke="var(--color-bar-3)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <polyline points="36.3,75.1 52.1,86.4 67.9,99.2 83.7,132.0 99.5,136.2 115.3,131.8 131.0,149.7 146.8,148.6 162.6,177.3 178.4,164.3 194.2,178.3 210.0,175.3 225.8,190.7 241.6,184.3 257.4,181.9 273.2,199.0 289.0,195.5 304.8,189.6 320.6,203.5 336.4,196.9 337.7,202.7" stroke="var(--color-warn)" stroke-width="1.8" stroke-linejoin="round"/>
  <polyline points="36.3,82.5 52.1,97.5 67.9,115.6 83.7,155.4 99.5,163.3 115.3,163.4 131.0,182.4 146.8,176.7 162.6,197.6 178.4,185.7 194.2,199.1 210.0,192.1 225.8,208.0 241.6,200.4 257.4,198.3 273.2,211.8 289.0,209.2 304.8,203.5 320.6,217.3 336.4,211.5 337.7,216.6" stroke="var(--color-ink-slate)" stroke-width="2.5" stroke-linejoin="round"/>
  <polyline points="36.3,82.4 52.1,97.3 67.9,115.4 83.7,155.0 99.5,162.8 115.3,163.3 131.0,182.6 146.8,176.6 162.6,197.6 178.4,185.1 194.2,198.7 210.0,192.4 225.8,208.3 241.6,200.2 257.4,198.0 273.2,211.9 289.0,208.9 304.8,203.0 320.6,217.0 336.4,211.5 337.7,216.5" stroke="var(--color-ok)" stroke-width="2.0" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <line x1="339" y1="202.3" x2="339" y2="211.5" stroke="var(--color-ok)" stroke-width="1.5"/>
  <polygon points="339,215.5 336,210.0 342,210.0" fill="var(--color-ok)"/>
  <rect x="140.0" y="56.0" width="196" height="58" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="238.0" y="70.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">FINAL VAL (−0.290 vs ADAMW)</text>
  <text x="238.0" y="83.0" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">FP32 AdamW 4.389 · ZipSR 4.357</text>
  <text x="238.0" y="96.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">FP32 Muon: 4.0965</text>
  <text x="238.0" y="109.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="middle">ZipSR-Muon: 4.0988 (+0.0023)</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">B. <tspan fill="var(--color-ok)" text-decoration="underline">Matches AdamW Savings</tspan> (Linear)</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">PERSISTENT STATE COMPRESSION (0 → 1.0B)</text>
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
  <text x="554.0" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Model parameters (linear scale)</text>
  <polygon points="433.1,159.5 501.8,114.3 626.8,74.9 689.8,70.8 689.8,199.8 433.1,199.8" fill="var(--color-ok-tint)"/>
  <polyline points="433.1,160.0 501.8,116.2 626.8,78.8 689.8,74.7" stroke="var(--color-ink-slate)" stroke-width="2.0" stroke-dasharray="4 3" stroke-linejoin="round"/>
  <polyline points="433.1,174.2 501.8,145.5 626.8,120.3 689.8,117.7" stroke="var(--color-warn)" stroke-width="2.0" stroke-dasharray="2 2" stroke-linejoin="round"/>
  <polyline points="433.1,159.5 501.8,114.3 626.8,74.9 689.8,70.8" stroke="var(--color-ok)" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="433.1" cy="159.5" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="432.1" y="148.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3" font-weight="600" text-anchor="middle">2.67×</text>
  <circle cx="501.8" cy="114.3" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="497.8" y="104.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3" font-weight="600" text-anchor="end">4.54×</text>
  <circle cx="626.8" cy="74.9" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="621.8" y="64.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3" font-weight="600" text-anchor="end">6.17×</text>
  <circle cx="689.8" cy="70.8" r="4.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="687.8" y="60.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3" font-weight="600" text-anchor="end">6.34×</text>
  <circle cx="433.1" cy="174.2" r="3.2" fill="var(--color-warn)"/>
  <text x="439.1" y="188.2" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8" text-anchor="start">2.06×</text>
  <circle cx="501.8" cy="145.5" r="3.2" fill="var(--color-warn)"/>
  <text x="505.8" y="160.5" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8" text-anchor="start">3.25×</text>
  <circle cx="626.8" cy="120.3" r="3.2" fill="var(--color-warn)"/>
  <text x="626.8" y="135.3" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">4.29×</text>
  <circle cx="689.8" cy="117.7" r="3.2" fill="var(--color-warn)"/>
  <text x="685.8" y="132.7" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.8" text-anchor="end">4.40×</text>
  <rect x="402.0" y="56.0" width="160" height="31" fill="var(--color-surface-elevated)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="482.0" y="69.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">↗ 6.34× vs AdamW (1.74G)</text>
  <text x="482.0" y="81.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Edges 4-bit AdamW (6.18×)</text>
  <text x="10" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">C. 16 GiB GPU: <tspan fill="var(--color-ok)" text-decoration="underline">1.0B Live Fit</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">OOM</tspan></text>
  <text x="10" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SLEEK v0.2.3 · 13.22G ACCT / 14.98G DRV PEAK</text>
  <rect x="36.0" y="326.0" width="308.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="36.5" y="326.5" width="307.0" height="65.6" fill="var(--color-fail-tint)"/>
  <text x="30.0" y="493.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0</text>
  <line x1="36.0" y1="452.2" x2="344.0" y2="452.2" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="455.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6</text>
  <line x1="36.0" y1="414.3" x2="344.0" y2="414.3" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="417.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">12</text>
  <line x1="36.0" y1="376.5" x2="344.0" y2="376.5" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="380.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">18</text>
  <line x1="36.0" y1="338.6" x2="344.0" y2="338.6" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="30.0" y="342.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">24</text>
  <line x1="36.0" y1="392.1" x2="344.0" y2="392.1" stroke="var(--color-fail)" stroke-width="1.4" stroke-dasharray="5 3"/>
  <text x="42.0" y="339.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.7" font-weight="600">15.53 GiB RTX 5070 Ti limit</text>
  <rect x="49.0" y="452.7" width="17.0" height="37.3" fill="var(--color-bar-3)"/>
  <rect x="69.0" y="454.2" width="17.0" height="35.8" fill="var(--color-ink-slate)"/>
  <rect x="89.0" y="457.6" width="17.0" height="32.4" fill="var(--color-ok)"/>
  <text x="77.5" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">124M</text>
  <rect x="123.0" y="418.2" width="17.0" height="71.8" fill="var(--color-bar-3)"/>
  <rect x="143.0" y="424.7" width="17.0" height="65.3" fill="var(--color-ink-slate)"/>
  <rect x="163.0" y="437.1" width="17.0" height="52.9" fill="var(--color-ok)"/>
  <text x="151.5" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">355M</text>
  <rect x="197.0" y="378.4" width="17.0" height="111.6" fill="var(--color-fail)"/>
  <rect x="217.0" y="394.3" width="17.0" height="95.7" fill="var(--color-ink-slate)"/>
  <rect x="237.0" y="423.4" width="17.0" height="66.6" fill="var(--color-ok)"/>
  <text x="225.5" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">774M</text>
  <rect x="271.0" y="348.6" width="17.0" height="141.4" fill="var(--color-fail)"/>
  <rect x="291.0" y="369.4" width="17.0" height="120.6" fill="var(--color-fail)"/>
  <rect x="311.0" y="406.6" width="17.0" height="83.4" fill="var(--color-ok)"/>
  <rect x="311.0" y="395.5" width="17.0" height="11.1" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="1"/>
  <text x="279.5" y="344.6" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">22.4</text>
  <text x="299.5" y="365.4" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">19.1</text>
  <rect x="307.5" y="382.5" width="24.0" height="10.5" fill="var(--color-bg)" rx="1.5"/>
  <text x="319.5" y="391.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="middle">15.0</text>
  <text x="299.5" y="504.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="middle">1.0B</text>
  <text x="190.0" y="520.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">AdamW / FP32 Muon / ZipSR-Muon INT8 (GiB)</text>
  <text x="372" y="298" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">D. The One Catch: <tspan fill="var(--color-ok)" text-decoration="underline">8-Bit</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">4-Bit</tspan></text>
  <text x="372" y="314" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">VAL GAP Δ VS. FP32 MUON · LOWER IS BETTER (↓)</text>
  <rect x="478.0" y="326.0" width="234.0" height="164.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="478.0" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">+0.00</text>
  <line x1="531.2" y1="326.0" x2="531.2" y2="490.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="531.2" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">+0.05</text>
  <line x1="584.4" y1="326.0" x2="584.4" y2="490.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="584.4" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">+0.10</text>
  <line x1="637.5" y1="326.0" x2="637.5" y2="490.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="637.5" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">+0.15</text>
  <line x1="690.7" y1="326.0" x2="690.7" y2="490.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="690.7" y="504.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.0" text-anchor="middle">+0.20</text>
  <text x="595.0" y="520.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">FineWeb val penalty (nats)</text>
  <text x="472.0" y="356.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">124M INT8 (PE)</text>
  <rect x="478.0" y="342.0" width="5.0" height="20.0" fill="var(--color-ok)"/>
  <text x="489.0" y="356.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+0.0038 (match)</text>
  <text x="472.0" y="393.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">124M 4-bit NF4</text>
  <rect x="478.0" y="379.0" width="179.9" height="20.0" fill="var(--color-fail)"/>
  <text x="651.9" y="393.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">+0.1691 (wall)</text>
  <text x="472.0" y="430.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">355M INT8 (PE)</text>
  <rect x="478.0" y="416.0" width="6.8" height="20.0" fill="var(--color-ok)"/>
  <text x="490.8" y="430.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+0.0064 (17.5× ↓)</text>
  <text x="472.0" y="467.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600" text-anchor="end">355M 4-bit NF4</text>
  <rect x="478.0" y="453.0" width="118.7" height="20.0" fill="var(--color-fail)"/>
  <text x="602.7" y="467.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.0" font-weight="600">+0.1116 (wall)</text>
  <line x1="10" y1="538" x2="712" y2="538" stroke="var(--color-border)" stroke-width="0.9"/>
  <rect x="10" y="550" width="11" height="9" fill="var(--color-ok)"/>
  <text x="26" y="558" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">ZipSR-Muon INT8<tspan x="26" dy="12.5" font-weight="400">(fits 16G · 6.34×)</tspan></text>
  <rect x="150" y="550" width="11" height="9" fill="var(--color-ink-slate)"/>
  <text x="166" y="558" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">FP32 Muon /<tspan x="166" dy="12.5" font-weight="400">ZipSR-AdamW (B)</tspan></text>
  <rect x="288" y="550" width="11" height="9" fill="var(--color-warn)"/>
  <text x="304" y="558" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">vs. FP32 Muon /<tspan x="304" dy="12.5" font-weight="400">ZipSR-AdamW (A)</tspan></text>
  <rect x="434" y="550" width="11" height="9" fill="var(--color-bar-3)"/>
  <text x="450" y="558" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">FP32 AdamW<tspan x="450" dy="12.5" font-weight="400">(baseline)</tspan></text>
  <rect x="566" y="550" width="11" height="9" fill="var(--color-fail)"/>
  <text x="582" y="558" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.2" font-weight="600">Live CUDA OOM /<tspan x="582" dy="12.5" font-weight="400">4-bit Muon wall</tspan></text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 1 — ZipSR-Muon vs. ZipSR-AdamW at a glance.</strong> <strong>A:</strong> <code>124M</code> <code>100M</code>-token FineWeb-10B train curves (callout lists final val; <code>INT8 Kahan</code> arm omitted as it overlaps <code>INT8 SR</code>) showing <code>ZipSR-Muon</code> matches <code>FP32 Muon</code> within <code>+0.0023</code> nats whilst beating <code>FP32 AdamW</code> by <code>&minus;0.290</code> nats. <strong>B:</strong> linear-scale persistent compression across <code>124M &rarr; 1.0B</code> — 8-bit <code>ZipSR-Muon</code> (<code>6.34&times;</code> vs. AdamW) edges past 4-bit <code>ZipSR-AdamW</code> (<code>6.18&times;</code>). <strong>C:</strong> live Sleek <code>v0.2.3</code> RTX 5070 Ti fit proof vs. double live FP32 OOM (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_fit1b_v023.json"><code>results_zipsr_muon_fit1b_v023.json</code></a>). <strong>D:</strong> the one architectural twist — Muon needs 8-bit momentum with Polar Express (<code>PE</code>) instead of 4-bit (<code>17.5&times;</code> tighter at <code>355M</code>).</figcaption>
</figure>

In [Part 1](/blog/zipsr-part-1-adamw-scaling/), 4-bit `ZipSR-AdamW` shrank `1.0B` optimiser state `6.18×` (`11.01 → 1.78 GiB`) and unlocked `1.0B` training on a single `16 GiB` GPU. **Does `ZipSR` deliver gains just as strong on Muon — or does Muon's matrix orthogonalisation break it? Yes — it pairs with Muon just as well, and the combined result beats both.**

Here is the surprise: even though Muon requires **8-bit** momentum rather than 4-bit, **8-bit `ZipSR-Muon` (`1.008 B/2D-param`) is actually slightly *smaller* than 4-bit `ZipSR-AdamW` (`1.0625 B/2D-param`)** — because Muon stores *one* momentum buffer instead of AdamW's two. At `1.0B` parameters, `ZipSR-Muon` shrinks persistent optimiser state to **`1.74 GiB` (`1.89 B/p`)** — **`6.34×` smaller than FP32 AdamW** (`4.40×` smaller than FP32 Muon) — trains a **`1.0B` model live on one `16 GiB` RTX 5070 Ti** (`14.98 GiB` peak vs. `19.12 GiB` FP32-Muon OOM), and preserves Muon's massive **`−0.290` nat** quality lead over AdamW (`+0.0023` nats vs. FP32 Muon at `124M`; `+0.0064` at `355M`). *(Part 2/3 of our Blackwell Optimiser Compression Trilogy, a joint study with **A2O Labs**; raw receipts in [`sleek-experiments/zipsr-muon/`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-muon).)*

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">6.34&times; / 4.40&times;</div>
    <div class="metric-label">1.0B state vs. AdamW / FP32 Muon<br><code>1.74 GiB</code> persistent (vs. <code>1.78 GiB</code> ZipSR-AdamW)</div>
  </div>
  <div class="metric">
    <div class="metric-val">14.98 GiB</div>
    <div class="metric-label">Live 1.0B RTX 5070 Ti peak<br><code>0 B</code> plan err &middot; FP32 Muon <code>19.12 GiB</code> OOM</div>
  </div>
  <div class="metric">
    <div class="metric-val">+0.0023 nat</div>
    <div class="metric-label">124M 100M-tok vs. FP32 Muon<br><code>+0.0011</code> w/ Kahan &middot; <code>&minus;0.290</code> vs. AdamW</div>
  </div>
  <div class="metric">
    <div class="metric-val">5 / 5</div>
    <div class="metric-label">SHA-256 A2O golden parity<br>live <code>sm_120a</code> PTX &middot; <code>19.51 ms</code> (<code>1.069&times;</code>)</div>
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
    <div class="trilogy-card trilogy-card-current" aria-current="page">
      <div class="trilogy-card-head">
        <span class="trilogy-card-part">Part 2/3 · Muon</span>
        <span class="trilogy-card-badge">You are here</span>
      </div>
      <div class="trilogy-card-title">ZipSR-Muon Matches AdamW’s 1B Fit</div>
      <div class="trilogy-card-metric">6.34× vs AdamW · 1.74 GiB · −0.29 nat</div>
      <p class="trilogy-card-takeaway">8-bit ZipSR-Muon uses less persistent 1.0B state than 4-bit ZipSR-AdamW, fits 16 GiB live, and keeps Muon’s full −0.29 nat lead.</p>
    </div>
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

This report is a **joint study with A2O Labs (Lngel Kyo, [`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**, building on **A2O Labs' ZipSR-AdamW** ([arXiv:2612.32866](https://arxiv.org/abs/2612.32866)) and **ZIP-SR / ZE-EDEN** ([Li et al., arXiv:2610.12444](https://arxiv.org/abs/2610.12444)). Working across two completely disjoint stacks — bare-metal Blackwell PTX in [Sleek](https://github.com/ologan/sleek) (zero PyTorch, zero Triton) and Triton/PyTorch `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`) paired with the `ZipSRKernelBackend` protocol (`scalar_abi="plugin_0d"`) in `a2o-labs/zipsr-adamw` (Sleek's internal mutable-seed CUDA-graph kernels use `scalar_abi="sleek"`) — we locked one **100% bit-portable `3.008 B/2D-param` checkpoint specification** backed by A2O Labs' `5/5` SHA-256 golden suite.

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; joint study with A2O Labs comparing <code>ZipSR-Muon</code> directly against <code>ZipSR-AdamW</code> and <code>FP32 Muon</code>, before unpacking why 8-bit wins and how it runs on Blackwell:</p>
  <ol>
    <li><a href="#memory-and-16gb-fit"><code>ZipSR-Muon</code> vs. <code>ZipSR-AdamW</code>: memory scaling (<code>124M &rarr; 1.0B</code>) &amp; live <code>v0.2.3</code> <code>1.0B</code> 16 GiB fit proof</a></li>
    <li><a href="#fineweb-pretraining">End-to-end FineWeb-10B quality: <code>124M</code> (<code>100M</code> tok) &amp; <code>355M</code> (<code>65.5M</code> tok)</a></li>
    <li><a href="#why-eight-bit">The one catch: why Muon stops at 8-bit momentum (not 4-bit) &amp; Polar Express <code>4.94&times;</code> win</a></li>
    <li><a href="#shared-recipe-blackwell">The shared <code>3.008 B/2D-p</code> recipe with A2O Labs, <code>v0.2.3</code> microbench &amp; B200 engineering</a></li>
    <li><a href="#cross-stack-and-dion">Cross-stack verification (<code>5/5</code> SHA-256, 2D PRNG gate) &amp; look-ahead to Part 3 Dion</a></li>
    <li><a href="#source-and-reproduce">Source code, raw JSON receipts &amp; reproducing every table</a></li>
  </ol>
</nav>

---

## 1. `ZipSR-Muon` vs. `ZipSR-AdamW`: Memory Gains & Live `1.0B` 16 GiB Fit {#memory-and-16gb-fit}

When people hear that Muon requires 8-bit momentum whilst AdamW compresses to 4-bit, they naturally assume Muon loses half the memory benefit. **The exact opposite happens.** Because AdamW maintains *two* moment states (`m` and `v`, costing `1.0625 B/2D-param` at 4-bit with scales) whilst Muon maintains only *one* momentum buffer `B` (`1.0078 B/2D-param` at `INT8-RTN + UE8M0`), `ZipSR-Muon` matches and slightly edges past `ZipSR-AdamW` on persistent state at **every single model scale**:

<div class="bench-panel" aria-label="2D trunk memory footprint comparison across AdamW and Muon">
  <div class="bench-legend" aria-label="2D memory colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span><span>BF16 weights (2 B/p)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span><span>FP32 master copy (4 B/p)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><span>FP32 state (<code>m+v</code> or <code>B</code>)</span></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span><span>Compressed 2D ZipSR state</span></span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">2D Trunk Footprint: BF16 Weights + Optimiser State</div>
      <span class="visual-scale-note" style="white-space:nowrap;">Linear &middot; max 14 B/p</span>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master AdamW</strong> <span class="bar-sub">(12.00 B/p state: 4B master + 8B m,v)</span></span>
        <span class="bar-val">14.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master AdamW uses 14.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B master</span></span>
        <span class="seg seg-keep-slate" style="width: 57.14%;"><span>8B FP32 m + v</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>FP32-Master Muon</strong> <span class="bar-sub">(8.00 B/p state: 4B master + 4B FP32 B)</span></span>
        <span class="bar-val">10.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="FP32-Master Muon uses 10.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-waste" style="width: 28.57%;"><span>4B master</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Masterless BF16-SR + FP32 B</strong> <span class="bar-sub">(4.00 B/p state &middot; &minus;0.0014 nats vs. FP32 Muon)</span></span>
        <span class="bar-val">6.00 B/p</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Masterless BF16-SR with FP32 momentum uses 6.00 bytes per 2D parameter">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg seg-keep-slate" style="width: 28.57%;"><span>4B FP32 B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>4-Bit ZipSR-AdamW (Part 1)</strong> <span class="bar-sub">(1.0625 B/p 2D state: 4-bit m,v + scales)</span></span>
        <span class="bar-val">3.063 B/p <span class="bar-mult">11.29&times; less 2D state</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="4-bit ZipSR-AdamW uses 3.063 bytes per 2D parameter including BF16 weights">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg bar-fill-ok" style="width: 7.59%; min-width: 58px;"><span>1.063B</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>8-Bit ZipSR-Muon INT8-RTN + UE8M0</strong> <span class="bar-sub">(1.0078 B/p 2D state: 1B int8 + 1/128B UE8M0)</span></span>
        <span class="bar-val bar-val-ok">3.008 B/p <span class="bar-mult bar-mult-ok">7.94&times; / 11.91&times; 2D state</span></span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="ZipSR-Muon INT8-RTN plus UE8M0 uses 3.008 bytes per 2D parameter including BF16 weights">
        <span class="seg seg-keep" style="width: 14.29%;"><span>2B w</span></span>
        <span class="seg bar-fill-ok" style="width: 7.20%; min-width: 58px;"><span>1.008B</span></span>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>State-only vs. weights + state:</strong> <code>7.94&times;</code> (vs. FP32 Muon <code>8.00 B/2D-p</code>) and <code>11.91&times;</code> (vs. FP32 AdamW <code>12.00 B/2D-p</code>) measure <strong>2D optimiser state only</strong> (<code>1.0078 B/2D-p</code>). Including <code>2 B</code> BF16 weights, total 2D footprint is <code>3.008</code> vs. <code>10.00 B/2D-p</code> (<code>3.325&times;</code> smaller than FP32 Muon, <code>4.655&times;</code> smaller than FP32 AdamW).</p>
</div>

Across whole models with full FP32 `Emb32/LN32` protection, the same scaling physics from Part 1 applies: at `124M`, embeddings take `31.8%` of parameters so driver peak drops a modest `−0.53 GiB` (`7.01 → 6.48 GiB`). Scale to `355M`, `774M`, and **`1.0B`** (where the 2D trunk climbs to `91.9%` whilst chunked Polar Express scratch stays pinned at `80–125 MiB`), and persistent state drops from `4.50 → 1.89 B/p` (`4.40×` smaller than FP32 Muon; `6.34×` smaller than FP32 AdamW):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model Scale<br><span class="th-unit"><code>L / H / D</code> &middot; stored params</span></th>
      <th class="num">2D Trunk<br><span class="th-unit">% of params</span></th>
      <th class="num">FP32 AdamW<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">FP32 Muon<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">ZipSR-Muon INT8<br><span class="th-unit">state GiB (B/p)</span></th>
      <th class="num">Compression<br><span class="th-unit">vs. FP32 Muon / AdamW</span></th>
      <th class="num">Single-GPU Plan<br><span class="th-unit">16 GiB &middot; FP32-M &rarr; INT8-M</span></th>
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
      <td class="num cell-bad-1">8.651<span class="cmp-note">17.69 GiB OOM*</span></td>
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
      <td class="num cell-good-3">Live OOM &rarr; <strong>13.22 GiB</strong></td>
    </tr>
  </tbody>
</table>
</div>

*(`774M` footnote: Table 1 uses `recompute_logits=True, chunk_size=2048` (with `single_graph_micro_steps=False`), giving `17.69 GiB` FP32 AdamW — vs. `17.88 GiB` in Part 1's `recompute_logits=False, chunk_size=4096` run. At `1.0B`, total-with-scratch compression is `4.23×` vs. FP32 Muon / `6.04×` vs. FP32 AdamW; persistent excl. scratch is `4.40×` / `6.34×`, edging past `ZipSR-AdamW`'s `1.782 GiB` / `6.18×`.)*

### 1.1 Live `v0.2.3` `1.0B` RTX 5070 Ti Verification (`results_zipsr_muon_fit1b_v023.json`)

To back the `1.0B` plan with live silicon rather than an estimate, we executed `--mode fit1b` on **Sleek `v0.2.3`** *(setup: `32L/24H/1536D`, `BS = 4 × 4 = 16,384 tok/step`, `mxfp8_hybrid`, `checkpoint_layers=True`, `recompute_logits=True`, `split_qkv=True`, `lr = 2.0e-4`, `muon_lr_mult = 1.5`, real FineWeb-10B shards)*:

- **Isolated FP32-Master Muon OOM confirmed live:** Before the parent process touched CUDA, an isolated subprocess attempting `1.0B` FP32-Master Muon (`19.117 GiB` planned) crashed with `OutOfMemoryError: ('cuMemAllocAsync: CUDA_ERROR_OUT_OF_MEMORY (2)', 'CUDA_ERROR_OUT_OF_MEMORY', 2)`.
- **Live `ZipSR-Muon INT8-RTN + UE8M0` trains cleanly at `0 B` plan error:** Accounted VRAM matched `plan_memory` to the exact byte (**`13.218 GiB` / `14,192,348,064 B`**, **`plan_error_bytes = 0`**), live driver peak stayed inside `15.526 GiB` at **`14.977 GiB`** (`1.824 GiB` total opt state = `1.8918 B/p` persistent + `90.04 MiB` scratch), FineWeb validation loss plunged from **`11.0701 → 7.5812` (`−3.489` nats)** in `20` steps at **`10,913 tok/s`** (`1,501.4 ms/step`), with **`0-bit` `CUDAGraph` parity PASS** (`max_abs_diff = 0.0` on the `2,050`-node parity check; full training step executes `3,882` graph nodes with `3,715` PDL edges), `0` non-finite steps, and `wte_pad_max_abs = 0.0`.

---

## 2. End-to-End FineWeb-10B Quality: `124M` (`100M` tok) & `355M` (`65.5M` tok) {#fineweb-pretraining}

Saving VRAM only matters if Muon keeps its huge convergence advantage over AdamW. Across two full FineWeb-10B studies on a single RTX 5070 Ti (**Sleek `0.2.1`** pretraining receipts; microbench and `1.0B` fit proof re-verified on **`v0.2.3`**) *(setup: `mxfp8_hybrid`, `split_qkv = True`, WSD `1-sqrt`, `max_lr = 6e-4`, `muon_lr_mult = 1.5`, `wd = 0.1`)*:

1. **GPT-2 `124M` (`100.01M` tokens, `3,052` steps):** `ZipSR-Muon INT8-SR` matches FP32 Muon within **`+0.00230` nats** (`4.09878` vs. `4.09648`) whilst beating FP32 AdamW by **`−0.29044` nats** and 4-bit `ZipSR-AdamW` by **`−0.25822` nats**. Adding `INT8 Kahan` closes `51.7%` of the remaining gap (`+0.00111`). All five arms pass strict `0-bit` `CUDAGraph` parity (`576` nodes, `max_abs_diff = 0.0`, `0` non-finite steps across `15,260` updates).
2. **GPT-2 `355M` (`65.54M` tokens, `1,000` steps, `BS = 4 × 16`):** `ZipSR-Muon INT8-SR` tracks FP32 Muon within **`+0.00637` nats** (`17.52×` tighter than 4-bit NF4's `+0.11158`), cuts total optimiser arena state **`3.07×`** (`2.918 → 0.951 GiB`, incl. chunk scratch; `3.25×` persistent), saves **`−1.066 GiB`** driver peak VRAM, and matches throughput (`44.85k` vs. `44.80k tok/s`):

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel FineWeb-10B quality verification: left panel plots 355M 65.5M-token training curves showing ZipSR-Muon INT8-SR overlaying FP32 Muon within +0.0064 val nats whilst 4-bit NF4 peels away to +0.1116; right panel compares final validation loss gaps relative to matching FP32 Muon across 124M and 355M, highlighting INT8-Kahan (+0.0011), INT8-SR (+0.0023 / +0.0064), 4-bit NF4 (+0.1116), ZipSR-AdamW (+0.2605), and FP32 AdamW (+0.2927)">
<svg viewBox="0 0 720 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">GPT-2 355M: <tspan fill="var(--color-ok)" text-decoration="underline">INT8 Overlays FP32</tspan></text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">65.5M TOK TRAIN CURVES · 3.25× LESS STATE</text>
  <rect x="38.0" y="50.0" width="318.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <line x1="38.0" y1="242.0" x2="356.0" y2="242.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="32.0" y="245.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">4.2</text>
  <line x1="38.0" y1="210.0" x2="356.0" y2="210.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="38.0" y1="178.0" x2="356.0" y2="178.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="32.0" y="181.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">5.2</text>
  <line x1="38.0" y1="146.0" x2="356.0" y2="146.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="38.0" y1="114.0" x2="356.0" y2="114.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="32.0" y="117.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">6.2</text>
  <line x1="38.0" y1="82.0" x2="356.0" y2="82.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <line x1="38.0" y1="50.0" x2="356.0" y2="50.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="32.0" y="53.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">7.2</text>
  <text x="38.0" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">3M</text>
  <line x1="122.5" y1="50.0" x2="122.5" y2="242.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="122.5" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">20M</text>
  <line x1="221.8" y1="50.0" x2="221.8" y2="242.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="221.8" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">40M</text>
  <line x1="348.5" y1="50.0" x2="348.5" y2="242.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="348.5" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">65.5M</text>
  <text x="197.0" y="271.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">Training tokens (1,000 steps · 65.5k tok/step)</text>
  <polyline points="39.4,64.2 55.7,96.4 71.9,105.6 88.2,113.4 104.5,148.4 120.8,150.2 137.1,154.0 153.3,168.3 169.6,179.1 185.9,179.3 202.2,184.9 218.5,188.8 234.8,202.3 251.0,205.1 267.3,215.8 283.6,219.2 299.9,228.5 316.2,217.7 332.4,225.9 348.7,227.6" stroke="var(--color-fail)" stroke-width="2.1" stroke-linejoin="round"/>
  <polyline points="39.4,69.4 55.7,99.0 71.9,107.5 88.2,115.9 104.5,152.9 120.8,156.2 137.1,162.3 153.3,176.4 169.6,188.1 185.9,187.7 202.2,200.0 218.5,200.3 234.8,212.3 251.0,213.6 267.3,223.4 283.6,227.1 299.9,235.0 316.2,224.4 332.4,232.5 348.7,234.3" stroke="var(--color-ink-slate)" stroke-width="2.6" stroke-linejoin="round"/>
  <polyline points="39.4,69.4 55.7,99.2 71.9,107.3 88.2,115.6 104.5,152.7 120.8,155.7 137.1,161.6 153.3,176.0 169.6,187.7 185.9,187.4 202.2,199.6 218.5,199.9 234.8,211.8 251.0,213.2 267.3,223.1 283.6,225.9 299.9,234.6 316.2,224.1 332.4,232.2 348.7,233.8" stroke="var(--color-ok)" stroke-width="2.0" stroke-dasharray="5 2" stroke-linejoin="round"/>
  <rect x="142.0" y="57.0" width="206" height="55" fill="var(--color-fail-tint)" stroke="var(--color-fail)" stroke-width="0.9"/>
  <text x="245.0" y="71.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">355M FINAL VAL (NF4 +0.1116)</text>
  <text x="245.0" y="85.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">FP32 Muon 4.2515 vs NF4 4.3630</text>
  <text x="245.0" y="99.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">INT8-SR 4.2578 (+0.0064 · 17.5× ↓)</text>
  <text x="382" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">Val Gap vs. <tspan fill="var(--color-ok)" text-decoration="underline">FP32 Muon</tspan> (124M &amp; 355M)</text>
  <text x="382" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">INT8 TRACKS FP32; KAHAN CLOSES 52% OF GAP</text>
  <rect x="486.0" y="50.0" width="226.0" height="192.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="486.0" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.00</text>
  <line x1="554.5" y1="50.0" x2="554.5" y2="242.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="554.5" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.10</text>
  <line x1="623.0" y1="50.0" x2="623.0" y2="242.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="623.0" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.20</text>
  <line x1="691.5" y1="50.0" x2="691.5" y2="242.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="2 3"/>
  <text x="691.5" y="256.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.30</text>
  <text x="599.0" y="271.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9" text-anchor="middle">FineWeb val Δ vs matching FP32 Muon</text>
  <text x="480.0" y="73.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">124M INT8-Kahan</text>
  <rect x="486.0" y="61.0" width="3.5" height="17.0" fill="var(--color-ok)"/>
  <text x="494.5" y="73.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600">+0.0011 (52% ↓)</text>
  <text x="480.0" y="103.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">124M INT8-SR</text>
  <rect x="486.0" y="91.0" width="3.5" height="17.0" fill="var(--color-ok)"/>
  <text x="494.5" y="103.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600">+0.0023</text>
  <text x="480.0" y="133.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">355M INT8-SR</text>
  <rect x="486.0" y="121.0" width="4.4" height="17.0" fill="var(--color-ok)"/>
  <text x="495.4" y="133.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600">+0.0064 (17.5× ↓)</text>
  <text x="480.0" y="163.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">355M 4-bit NF4</text>
  <rect x="486.0" y="151.0" width="76.4" height="17.0" fill="var(--color-fail)"/>
  <text x="567.4" y="163.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.9" font-weight="600">+0.1116</text>
  <text x="480.0" y="193.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">124M ZipSR-AdamW</text>
  <rect x="486.0" y="181.0" width="178.4" height="17.0" fill="var(--color-warn)"/>
  <text x="659.4" y="193.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">+0.2605</text>
  <text x="480.0" y="223.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">124M FP32 AdamW</text>
  <rect x="486.0" y="211.0" width="200.5" height="17.0" fill="var(--color-bar-3)"/>
  <text x="681.5" y="223.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="end">+0.2927</text>
  <line x1="10" y1="286" x2="712" y2="286" stroke="var(--color-border)" stroke-width="0.8"/>
  <line x1="10" y1="305" x2="28" y2="305" stroke="var(--color-ink-slate)" stroke-width="2.4"/>
  <text x="33" y="308" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">FP32 Muon</text>
  <line x1="134" y1="305" x2="152" y2="305" stroke="var(--color-ok)" stroke-width="2.4" stroke-dasharray="5 2"/>
  <text x="157" y="308" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">ZipSR-Muon INT8-RTN</text>
  <line x1="316" y1="305" x2="334" y2="305" stroke="var(--color-fail)" stroke-width="2.4"/>
  <text x="339" y="308" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">4-bit NF4 Muon</text>
  <line x1="466" y1="305" x2="484" y2="305" stroke="var(--color-warn)" stroke-width="2.4"/>
  <text x="489" y="308" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">ZipSR-AdamW</text>
  <line x1="596" y1="305" x2="614" y2="305" stroke="var(--color-bar-3)" stroke-width="2.4" stroke-dasharray="4 3"/>
  <text x="619" y="308" fill="var(--color-bar-3)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">FP32 AdamW</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Left: exact <code>355M</code> FineWeb-10B <strong>train-loss curves</strong> (callout box lists final <strong>validation</strong> losses; <code>355M</code> NF4 train gap <code>+0.1038</code>, val gap <code>+0.1116</code>) from <a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json"><code>results_zipsr_muon_train355m.json</code></a>. Right: summary of validation-loss gaps vs. matching FP32 Muon across both <code>124M</code> (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json"><code>results_zipsr_muon_train124m.json</code></a>) and <code>355M</code>.</figcaption>
</figure>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Scale &amp; Optimiser Arm<br><span class="th-unit">RTX 5070 Ti &middot; <code>mxfp8_hybrid</code> &middot; WSD <code>1-sqrt</code></span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">&Delta; vs. FP32 Muon<br><span class="th-unit">nat</span></th>
      <th class="num">Opt State<br><span class="th-unit">GiB (B/p)</span></th>
      <th class="num">Driver Peak<br><span class="th-unit">GiB</span></th>
      <th class="num">Speed<br><span class="th-unit">k tok/s (ms)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>124M</code> &middot; FP32 AdamW<br><span class="cmp-note"><code>T0_fp32_adamw</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-warn-1">4.38922</td>
      <td class="num cell-warn-1">+0.29274</td>
      <td class="num">1.391 <span class="cmp-note">(12.00)</span></td>
      <td class="num">7.334</td>
      <td class="num">103.9 <span class="cmp-note">(315.3)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>124M</code> &middot; 4-Bit ZipSR-AdamW (Kahan)<br><span class="cmp-note"><code>T1_zipsr_adamw_kahan</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-warn-1">4.35700</td>
      <td class="num cell-warn-1">+0.26052</td>
      <td class="num cell-good-2">0.605 <span class="cmp-note">(5.22)</span></td>
      <td class="num cell-good-2">6.476</td>
      <td class="num">104.6 <span class="cmp-note">(313.2)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; FP32-Master Muon</strong><br><span class="cmp-note"><code>T2_fp32_muon</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09648</strong></td>
      <td class="num">0.00000</td>
      <td class="num">1.162 <span class="cmp-note">(9.27)</span></td>
      <td class="num">7.007</td>
      <td class="num">99.0 <span class="cmp-note">(330.9)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; ZipSR-Muon INT8-SR</strong><br><span class="cmp-note"><code>T5_zipsr_muon_int8_sr</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09878</strong></td>
      <td class="num cell-good-3"><strong>+0.00230</strong><span class="cmp-note">&minus;0.290 vs AdamW</span></td>
      <td class="num cell-good-3"><strong>0.609</strong> <span class="cmp-note">(4.50 &middot; 1.91&times;)</span></td>
      <td class="num cell-good-2"><strong>6.478</strong><span class="cmp-note">&minus;0.53 GiB</span></td>
      <td class="num cell-good-1"><strong>99.4</strong> <span class="cmp-note">(329.6)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>124M</code> &middot; ZipSR-Muon INT8-Kahan</strong><br><span class="cmp-note"><code>T6_zipsr_muon_int8_kahan</code> &middot; 0-bit PASS</span></td>
      <td class="num cell-good-3"><strong>4.09759</strong></td>
      <td class="num cell-good-3"><strong>+0.00111</strong><span class="cmp-note">51.7% tighter</span></td>
      <td class="num cell-good-2">0.688 <span class="cmp-note">(5.18)</span></td>
      <td class="num cell-good-1">6.596</td>
      <td class="num cell-good-1">99.3 <span class="cmp-note">(329.9)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code> &middot; FP32-Master Muon</strong><br><span class="cmp-note"><code>S0_355m_fp32_muon</code> &middot; 65.5M tok</span></td>
      <td class="num cell-good-3"><strong>4.25146</strong></td>
      <td class="num">0.00000</td>
      <td class="num">2.918 <span class="cmp-note">(8.59)</span></td>
      <td class="num">11.752</td>
      <td class="num">44.80 <span class="cmp-note">(1,462.8)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>355M</code> &middot; 4-Bit NF4 Muon (wall)<br><span class="cmp-note"><code>S1_355m_zipsr_muon_sr</code> &middot; 65.5M tok</span></td>
      <td class="num cell-bad-1">4.36304</td>
      <td class="num cell-bad-1">+0.11158<span class="cmp-note">4-bit wall</span></td>
      <td class="num cell-good-2">0.817 <span class="cmp-note">(2.24)</span></td>
      <td class="num">11.131</td>
      <td class="num">44.90 <span class="cmp-note">(1,459.7)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>355M</code> &middot; ZipSR-Muon INT8-SR</strong><br><span class="cmp-note"><code>S3_355m_zipsr_muon_int8_sr</code> &middot; 65.5M tok</span></td>
      <td class="num cell-good-3"><strong>4.25783</strong></td>
      <td class="num cell-good-3"><strong>+0.00637</strong><span class="cmp-note"><strong>17.5&times; tighter</strong></span></td>
      <td class="num cell-good-3"><strong>0.951</strong> <span class="cmp-note">(2.64 &middot; <strong>3.07&times;</strong>)</span></td>
      <td class="num cell-good-3"><strong>10.686</strong><span class="cmp-note">&minus;1.07 GiB peak</span></td>
      <td class="num cell-good-2"><strong>44.85</strong> <span class="cmp-note">(1,461.1)</span></td>
    </tr>
  </tbody>
</table>
</div>

*(At `355M` `micro_steps = 16`, we opted into non-deterministic FP32 atomic `dQ` in FA4 backward for speed, keeping forward loss `0-bit` exact whilst backward grads showed expected atomic-order diffs: `max_abs_diff = 9.31e-10` on FP32 `S0`, `1.17e-3` on BF16 `S1`/`S3`, `loss_bit_exact=True` on all three; standalone optimiser graphs and the `1.0B` live proof in §1.1 pass strict `0-bit` parity everywhere.)*

---

## 3. The One Catch: Why Muon Stops at 8-Bit Momentum (Not 4-Bit) {#why-eight-bit}

If `ZipSR` drops FP32 master weights at zero cost on both AdamW and Muon (`−0.00137` nats on Muon: `4.90663` vs. `4.90800`), why could we not compress Muon's momentum `B` all the way to 4 bits like AdamW?

In AdamW, each coordinate updates elementwise, so independent blockwise 4-bit quantisation noise averages harmlessly across steps. **Muon is fundamentally different.** Before updating a 2D weight matrix, Muon passes `B` through a 5-step odd matrix polynomial (**Newton-Schulz** or **Polar Express**, [Amsel et al., arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) that approximates the matrix sign function `msign(B) = U Vᵀ`, mapping *every* non-zero singular value `σ_i(B)` towards `1`.

{{< primer tone="ochre" label="Mechanism · Why Orthogonalisation Amplifies 4-Bit Momentum Noise" >}}
Suppose a 2D momentum matrix `B` has condition number `κ = σ_max / σ_min ≈ 100–1000`, which is routine in transformer projections. Storing `B` in 4-bit (`NF4`, `FP4-E2M1`, or `INT4`, block-128) introduces an isotropic perturbation `E_q` whose singular values sit right on top of `B`'s small singular values (`σ_min(B) ≈ σ(E_q)`).

Inside `msign(B + E_q)`, Newton-Schulz / Polar Express cannot distinguish small-singular-value signal from 4-bit noise — it amplifies **both** towards unit singular value `1`. Worse still, **stochastic rounding (SR)** injects `≈ 1.4×` more Frobenius noise (`||E_q||_F`) than deterministic Round-to-Nearest-Even (**RTN**), making every orthogonalised step noisier.
{{< /primer >}}

A **pure-CPU spectral perturbation oracle** (`||msign(B + E_q) − msign(B)||_F` on `64 × 128` matrices at `κ ∈ {10, 100, 1000}`) followed by a **17-arm GPT-2 124M FineWeb-10B ablation** (`39.32M` tokens/arm, `mxfp8_hybrid`, RTX 5070 Ti) proved this mechanism 6-for-6 (`ρ = 1.000`):

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Dual-panel 124M FineWeb-10B ablation: left panel compares momentum quantisation loss gaps showing INT8-RTN + UE8M0 with Polar Express at +0.0038 nats versus +0.0190 for Vanilla NS-5 and +0.169 to +0.277 for 4-bit formats; right panel plots CPU spectral perturbation at kappa=100 against real 124M validation loss showing exact Spearman rank correlation rho=1.000 across all six formats">
<svg viewBox="0 0 720 330" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600"><tspan fill="var(--color-fail)" text-decoration="underline">4-Bit Momentum Wall</tspan> (124M, 39M)</text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">VAL GAP Δ VS. FP32-B BASELINE (LOWER ↓)</text>
  <line x1="114.0" y1="50.0" x2="114.0" y2="238.0" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="114.0" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">0.0</text>
  <line x1="188.2" y1="50.0" x2="188.2" y2="238.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
  <text x="188.2" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.1</text>
  <line x1="262.4" y1="50.0" x2="262.4" y2="238.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
  <text x="262.4" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.2</text>
  <line x1="336.6" y1="50.0" x2="336.6" y2="238.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
  <text x="336.6" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="middle">+0.3</text>
  <text x="229.0" y="267.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">FineWeb val penalty (nats)</text>
  <text x="108.0" y="68.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.0" font-weight="600" text-anchor="end">INT8-RTN (PE)</text>
  <rect x="114.0" y="56.0" width="4.0" height="16.0" fill="var(--color-ok)"/>
  <text x="123.0" y="68.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600">+0.0038</text>
  <text x="108.0" y="94.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">INT8-RTN (NS-5)</text>
  <rect x="114.0" y="82.0" width="14.1" height="16.0" fill="var(--color-warn)"/>
  <text x="133.1" y="94.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.9">+0.0190 (4.9×)</text>
  <text x="108.0" y="120.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4-bit NF4-RTN</text>
  <rect x="114.0" y="108.0" width="125.5" height="16.0" fill="var(--color-accent)"/>
  <text x="244.5" y="120.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.9">+0.1691</text>
  <text x="108.0" y="146.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4-bit E2M1-RTN</text>
  <rect x="114.0" y="134.0" width="149.7" height="16.0" fill="var(--color-accent)"/>
  <text x="258.7" y="146.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">+0.2017</text>
  <text x="108.0" y="172.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4-bit INT4-RTN</text>
  <rect x="114.0" y="160.0" width="160.4" height="16.0" fill="var(--color-accent)"/>
  <text x="269.4" y="172.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">+0.2162</text>
  <text x="108.0" y="198.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4-bit NF4-SR</text>
  <rect x="114.0" y="186.0" width="183.9" height="16.0" fill="var(--color-fail)"/>
  <text x="292.9" y="198.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">+0.2478</text>
  <text x="108.0" y="224.0" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">4-bit E2M1-SR</text>
  <rect x="114.0" y="212.0" width="205.2" height="16.0" fill="var(--color-fail)"/>
  <text x="314.2" y="224.0" fill="var(--color-on-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">+0.2766</text>
  <text x="372" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">CPU Spectral Oracle (<tspan fill="var(--color-ok)" text-decoration="underline">ρ = 1.000</tspan>)</text>
  <text x="372" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">6-FOR-6 EXACT RANK MATCH · POLAR EXPRESS · κ=100</text>
  <rect x="404.0" y="50.0" width="308.0" height="188.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <text x="398.0" y="241.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="end">4.88</text>
  <line x1="404.0" y1="191.0" x2="712.0" y2="191.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="398.0" y="194.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="end">4.96</text>
  <line x1="404.0" y1="144.0" x2="712.0" y2="144.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="398.0" y="147.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="end">5.04</text>
  <line x1="404.0" y1="97.0" x2="712.0" y2="97.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="398.0" y="100.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="end">5.12</text>
  <line x1="404.0" y1="50.0" x2="712.0" y2="50.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="398.0" y="53.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.1" text-anchor="end">5.20</text>
  <text x="404.0" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">0.0</text>
  <line x1="506.7" y1="50.0" x2="506.7" y2="238.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="506.7" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">2.0</text>
  <line x1="609.3" y1="50.0" x2="609.3" y2="238.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="609.3" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">4.0</text>
  <line x1="712.0" y1="50.0" x2="712.0" y2="238.0" stroke="var(--color-border)" stroke-width="0.7"/>
  <text x="712.0" y="252.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">6.0</text>
  <text x="558.0" y="267.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">CPU spectral error ||msign(B+Eq)−msign(B)||_F</text>
  <line x1="404.0" y1="221.5" x2="712.0" y2="221.5" stroke="var(--color-ink-slate)" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="707.0" y="233.5" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">FP32 Muon M0 (4.908)</text>
  <polyline points="440.6,220.1 625.1,123.0 647.2,103.8 649.4,95.3 663.9,76.8 681.7,59.9" stroke="var(--color-border-strong)" stroke-width="1.5" stroke-dasharray="3 2"/>
  <circle cx="440.6" cy="220.1" r="5.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <circle cx="625.1" cy="123.0" r="4.0" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="618.1" y="129.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">NF4-RTN</text>
  <circle cx="647.2" cy="103.8" r="4.0" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="640.2" y="107.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">E2M1-RTN</text>
  <circle cx="649.4" cy="95.3" r="4.0" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="642.4" y="92.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">INT4-RTN</text>
  <circle cx="663.9" cy="76.8" r="4.0" fill="var(--color-fail)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="656.9" y="79.8" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">NF4-SR</text>
  <circle cx="681.7" cy="59.9" r="4.0" fill="var(--color-fail)" stroke="var(--color-bg)" stroke-width="1.1"/>
  <text x="674.7" y="62.9" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">E2M1-SR</text>
  <rect x="456.0" y="178.0" width="152" height="34" fill="var(--color-ok-tint)" stroke="var(--color-ok)" stroke-width="0.9"/>
  <text x="532.0" y="192.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.9" font-weight="600" text-anchor="middle">INT8-RTN + UE8M0</text>
  <text x="532.0" y="205.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">pert 0.71 · val 4.9105</text>
  <line x1="10" y1="286" x2="712" y2="286" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="10" y="298" width="11" height="9" fill="var(--color-ok)"/>
  <text x="26" y="306" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">INT8-RTN + UE8M0<tspan x="26" dy="12.5" font-weight="400">(Polar Express)</tspan></text>
  <rect x="192" y="298" width="11" height="9" fill="var(--color-warn)"/>
  <text x="208" y="306" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">INT8-RTN<tspan x="208" dy="12.5" font-weight="400">(Vanilla NS-5)</tspan></text>
  <rect x="356" y="298" width="11" height="9" fill="var(--color-accent)"/>
  <text x="372" y="306" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">4-bit RTN<tspan x="372" dy="12.5" font-weight="400">(orthogonalisation wall)</tspan></text>
  <rect x="542" y="298" width="11" height="9" fill="var(--color-fail)"/>
  <text x="558" y="306" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.1" font-weight="600">4-bit SR<tspan x="558" dy="12.5" font-weight="400">(noisy + wall)</tspan></text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 3 — Diagnosing the 4-bit momentum wall.</strong> Left: exact momentum quantisation penalty (<code>&Delta;</code> vs. matching BF16-SR + FP32-<code>B</code> baseline) across the <code>124M</code> FineWeb-10B screen (<a href="https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json"><code>results_zipsr_muon_screen124m.json</code></a>). Right: our pure-CPU spectral perturbation oracle (<code>&kappa; = 100</code>) predicts the exact validation-loss ranking of all six Polar Express formats (<code>6-for-6</code>, Spearman <code>&rho; = 1.000</code>).</figcaption>
</figure>

- **Every 4-bit format hits the wall (`+0.168` to `+0.275` vs. `M0`; `+0.169` to `+0.277` vs. `M1`):** Across `NF4`, `FP4-E2M1`, and `INT4`, deterministic RTN beat SR on every format (`−0.075` to `−0.079` nats), and neither Kahan, NorMuon, CWD, nor `split_qkv` (`5.07359`) could rescue a 4-bit momentum buffer — because the corruption occurs *upstream*, inside the polar factor itself. *(`M2a_nf4_sr_pe` had `graph_parity.passed=false` from a `9.09e-13` rounding diff; all winning INT8 arms passed strict `0.0` parity.)*
- **5-step Polar Express beats Vanilla NS-5 by `4.94×` on INT8 fidelity:** In a clean `2 × 2` grid `{Vanilla NS-5, Polar Express} × {FP32 B, INT8-RTN + UE8M0}` (`39.3M` tokens), Polar Express starts ahead on FP32 `B` (`4.90663` vs. `4.92157`) and suffers a **`4.94×` smaller** INT8 quantisation gap (`+0.00384` vs. `+0.01896`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>2&times;2 Attribution Arm<br><span class="th-unit">124M &middot; 39.32M tok &middot; BF16-SR weights</span></th>
      <th>Orthogonaliser<br><span class="th-unit">5-step BF16 TC</span></th>
      <th>Momentum <code>B</code><br><span class="th-unit">2D state B/p</span></th>
      <th class="num">FineWeb Val<br><span class="th-unit">nat &darr;</span></th>
      <th class="num">INT8 Gap<br><span class="th-unit">&Delta; vs. FP32 B</span></th>
      <th class="num">CPU <code>&kappa;=100</code><br><span class="th-unit">SVD dist &darr;</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap">FP32-Master Muon<br><span class="cmp-note"><code>M0_fp32_muon</code> &middot; reference</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>8.000</code> incl. master)</td>
      <td class="num">4.90800</td>
      <td class="num"><span class="cmp-note">ref</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Masterless BF16-SR + FP32 B</strong><br><span class="cmp-note"><code>M1_bf16sr_fp32b_muon</code> &middot; &minus;0.00137 vs M0</span></td>
      <td>Polar Express</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num cell-good-3"><strong>4.90663</strong></td>
      <td class="num"><span class="cmp-note">PE baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>ZipSR-Muon INT8-RTN + UE8M0</strong><br><span class="cmp-note"><code>M6_zipsr_muon_int8_e8m0_sr</code> &middot; winner</span></td>
      <td><strong>Polar Express</strong></td>
      <td><strong><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</strong></td>
      <td class="num cell-good-3"><strong>4.91047</strong></td>
      <td class="num cell-good-3"><strong>+0.00384</strong><div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:20.3%;"></span></div><span class="cmp-note">4.94&times; tighter</span></td>
      <td class="num cell-good-3"><strong>0.6824</strong></td>
    </tr>
    <tr>
      <td class="nowrap">Masterless BF16-SR (Vanilla NS-5)<br><span class="cmp-note"><code>M1_van_bf16sr_fp32b_vanilla_ns</code></span></td>
      <td>Vanilla NS-5</td>
      <td>FP32 (<code>4.000</code>)</td>
      <td class="num">4.92157</td>
      <td class="num"><span class="cmp-note">NS-5 baseline</span></td>
      <td class="num">&mdash;</td>
    </tr>
    <tr>
      <td class="nowrap">INT8-RTN + UE8M0 (Vanilla NS-5)<br><span class="cmp-note"><code>M8_zipsr_muon_int8_e8m0_vanilla_ns</code></span></td>
      <td>Vanilla NS-5</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.008</code>)</td>
      <td class="num cell-warn-1">4.94053</td>
      <td class="num cell-warn-1">+0.01896<div class="cmp-mini-bar" style="margin-left:auto;max-width:88px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div><span class="cmp-note">4.94&times; wider</span></td>
      <td class="num cell-warn-1">1.6926</td>
    </tr>
    <tr>
      <td class="nowrap">INT8-RTN + NorMuon &amp; CWD (ablation)<br><span class="cmp-note"><code>M7_zipsr_muon_int8_e8m0_nm_cwd</code></span></td>
      <td>Polar Express</td>
      <td><code>INT8-RTN + UE8M0</code> (<code>1.010</code>)</td>
      <td class="num cell-warn-1">4.93525</td>
      <td class="num cell-warn-1">+0.02862</td>
      <td class="num">&mdash;</td>
    </tr>
  </tbody>
</table>
</div>

*Why `M7` (`+NorMuon +CWD`) was excluded:* Adding NorMuon row normalisation and CWD at the shared LR cost `+0.02478` nats relative to clean `M6` (`4.93525` vs. `4.91047`). Keeping the recipe minimal — pure `INT8-RTN + UE8M0` + Polar Express + `split_qkv` — delivered both the cleanest implementation and the tightest loss parity.

---

## 4. The Shared `3.008 B/2D-p` Recipe with A2O Labs & Blackwell Engineering {#shared-recipe-blackwell}

Once both teams independently diagnosed the `0`-cost BF16-SR masterless result and the 4-bit orthogonalisation wall, we collaborated with **Lngel Kyo / A2O Labs** to lock one **`3.008 B/2D-param`** specification — guaranteeing **100% bit-portable checkpoints** between Sleek's bare-metal Blackwell PTX (`ZipSRMuon`) and `a2o-labs/zipsr-adamw`'s Triton `MuonWithZipSRAux` (`muon_momentum_mode="int8_block128"`, `muon_scale_dtype="e8m0"`, with `scalar_abi="plugin_0d"` on the `ZipSRKernelBackend` protocol; Sleek's internal mutable-seed CUDA-graph ABI is `scalar_abi="sleek"`):

1. **Masterless BF16-SR weights (`2.00 B/2D-p`):** Drops the 4-byte FP32 master at zero quality cost (`−0.0014` nats), using hardware `cvt.rs.bf16x2.f32` on `sm_100a`/`sm_103a` and IEEE-safe software bit-add SR on `sm_120a`/`sm_100f`/`sm_103f`. Optional **ULP-relative signed `int8` Kahan** (`+1.0 B/2D-p`) can run permanently or hot-swap at cooldown with zero graph recapture.
2. **Deterministic row-wise block-128 `INT8-RTN + UE8M0` momentum (`1.0078 B/2D-p`):** Each 128-element row block stores `128` signed `int8` values (`[−127, +127]`) plus **one** unsigned `UE8M0` power-of-two exponent byte (`e8m0 = clamp(ceil(log2(max|B|/127)) + 127, 0, 254)`), rounded with IEEE-754 **ties-to-even** (`cvt.rni.s32.f32` / `np.rint`) and a locked zero-block sentinel (`amax == 0 ⇒ UE8M0 = 127, s = 1.0, q = 0`). On 2D **optimiser state only**, `1.0078 B/2D-p` is **`7.94×` smaller** than FP32 Muon (`8.00 B/2D-p`) and **`11.91×` smaller** than FP32 AdamW (`12.00 B/2D-p`); including `2 B` BF16 weights, total 2D footprint is **`3.008 B/2D-param`** (`3.325×` smaller than FP32 Muon's `10.00 B/2D-p`).
3. **Zero-quantisation fresh Nesterov in registers:** Inside the single-pass fused unpack kernel (`muon_int8_e8m0_ema_unpack_ptx`, `≤ 40` regs, `0 B` spills across all 5 Blackwell targets), `B_new = β·B_old + (1 − β)·g_clipped` and the Nesterov look-ahead `X_raw = (1 − β)·g_clipped + β·B_new` are formed in FP32 registers and written straight to BF16 chunk scratch *before* `B_new` is quantised back to `INT8-RTN + UE8M0`.
4. **Blackwell PTX, `v0.2.3` microbench, air-gapped B200 & zero-recapture tail-Kahan:** Ported to **Sleek `v0.2.3`**, `ZipSRMuon` compiles **`185` pure-PTX kernels** + **`3` batched Tensor Core BF16 NS `@kernel` programs** across all **five** Blackwell targets (`sm_120a`, `sm_100f`, `sm_100a`, `sm_103f`, `sm_103a`, with native `tcgen05 + CLC + PDL` on `sm_100a`/`sm_103a`, `0 B` spills, `fence_lint = PASS`, `pdl_lint = PASS`):
   - **Live `v0.2.3` RTX 5070 Ti 7-arm microbench (`64 MiB` L2 flush, `7/7` `0-bit` parity):** Winning `INT8-RTN + UE8M0` (`M6`) runs in **`19.51 ms`** (`1.069×` faster than FP32 Muon `20.86 ms` and within `+0.03 ms` / `+0.16%` of 4-bit `M2` `19.48 ms`).
   - **Air-gapped Modal B200 (`Sleek 0.2.1` receipt, `0` runtime `ptxas` calls):** All six `124M / 355M / 1.0B × {4-bit, INT8-RTN}` graphs ran live on **NVIDIA B200** (`178.36 GiB` HBM3e, `sm_100a`/`sm_100f`, hardware `cvt.rs.bf16x2.f32`) in `69.22 s` total wall time with **`6/6` `0-bit` parity** (`3.07 / 11.42 / 38.46 ms` for `INT8-RTN`, using only `6.44 GiB` at `1.0B`).
   - **Zero-recapture tail-Kahan (`ParameterizedGraph`):** Using [CUDA 13.5 Parameterized Graphs](/blog/parameterized-cuda-graphs-cuda-135/), `ZipSRMuon.build_parameterized_apply_graph()` puts `bf16_sr` and `bf16_int8_kahan` behind a `local_dispatch` switch — letting `opt.activate_tail_kahan()` flip weight updates into Kahan mode at WSD cooldown with **zero graph recapture**.

<details class="receipt-details">
  <summary>Full Sleek <code>v0.2.3</code> 7-arm RTX 5070 Ti microbench &amp; air-gapped Modal B200 step latency tables</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>RTX 5070 Ti Microbench Arm (<code>124M</code>)<br><span class="th-unit">Sleek <code>v0.2.3</code> &middot; <code>64 MiB</code> L2 flush</span></th>
            <th class="num">Median (min)</th>
            <th class="num">vs. FP32</th>
            <th class="num">Persistent</th>
            <th>0-Bit Parity</th>
          </tr>
        </thead>
        <tbody>
    <tr><td class="nowrap">FP32-Master Muon<br><span class="cmp-note"><code>M0_fp32_muon</code></span></td><td class="num">20.86 ms <span class="cmp-note">min 20.83</span></td><td class="num">1.000&times;</td><td class="num">9.27 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">Masterless BF16-SR + FP32 B<br><span class="cmp-note"><code>M1_bf16sr_fp32b</code></span></td><td class="num">20.11 ms <span class="cmp-note">min 20.09</span></td><td class="num">1.037&times;</td><td class="num">6.54 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + BF16-SR<br><span class="cmp-note"><code>M2_zipsr_muon_sr</code></span></td><td class="num">19.48 ms <span class="cmp-note">min 19.46</span></td><td class="num">1.071&times;</td><td class="num">4.17 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + INT8 Kahan<br><span class="cmp-note"><code>M3_zipsr_muon_kahan</code></span></td><td class="num">19.70 ms <span class="cmp-note">min 19.68</span></td><td class="num">1.059&times;</td><td class="num">4.85 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">4-Bit NF4 + Kahan + NorMuon/CWD<br><span class="cmp-note"><code>M4_zipsr_muon_kahan_nm_cwd</code></span></td><td class="num">19.94 ms <span class="cmp-note">min 19.93</span></td><td class="num">1.046&times;</td><td class="num">4.85 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">214 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap"><strong>INT8-RTN + UE8M0 + BF16-SR (winner)</strong><br><span class="cmp-note"><code>M6_zipsr_muon_int8_e8m0_sr</code></span></td><td class="num cell-good-3">19.51 ms <span class="cmp-note">min 19.49</span></td><td class="num cell-good-3">1.069&times;</td><td class="num">4.50 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">194 nodes &middot; PDL</span></td></tr>
    <tr><td class="nowrap">INT8-RTN + UE8M0 + NorMuon/CWD<br><span class="cmp-note"><code>M7_zipsr_muon_int8_e8m0_nm_cwd</code></span></td><td class="num">19.74 ms <span class="cmp-note">min 19.73</span></td><td class="num">1.056&times;</td><td class="num">4.50 B/p</td><td class="cell-yes">PASS (0.0) <span class="cmp-note">214 nodes &middot; PDL</span></td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Modal B200 Scale</th>
            <th>Variant</th>
            <th class="num">Persistent<br><span class="th-unit">B/p</span></th>
            <th class="num">Comp.<br><span class="th-unit">vs. M0 / AdamW</span></th>
            <th class="num">Median (min)</th>
            <th class="num">Nodes</th>
            <th class="num">VRAM</th>
            <th>0-Bit</th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><strong>124M</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">4.171</td><td class="num">2.22&times; / 2.88&times;</td><td class="num">2.785 ms <span class="cmp-note">(2.780)</span></td><td class="num">194</td><td class="num">1.812G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>124M</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-2"><strong>4.496</strong></td><td class="num">2.06&times; / 2.67&times;</td><td class="num cell-good-3"><strong>3.067 ms</strong> <span class="cmp-note">(3.051)</span></td><td class="num">194</td><td class="num">1.844G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>355M</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">2.237</td><td class="num">3.84&times; / 5.37&times;</td><td class="num">10.078 ms <span class="cmp-note">(10.070)</span></td><td class="num">688</td><td class="num">2.969G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>355M</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-2"><strong>2.642</strong></td><td class="num cell-good-2"><strong>3.25&times;</strong> / 4.54&times;</td><td class="num cell-good-3"><strong>11.415 ms</strong> <span class="cmp-note">(11.395)</span></td><td class="num">688</td><td class="num">3.094G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>1.0B</strong></td><td>4-bit (<code>zipsr_4bit</code>)</td><td class="num">1.454</td><td class="num">5.73&times; / 8.26&times;</td><td class="num">36.528 ms <span class="cmp-note">(34.214)</span></td><td class="num">1,828</td><td class="num">6.031G</td><td class="cell-yes">PASS</td></tr>
          <tr><td class="nowrap"><strong>1.0B</strong></td><td><strong>INT8-RTN (<code>zipsr_int8</code>)</strong></td><td class="num cell-good-3"><strong>1.892</strong></td><td class="num cell-good-3"><strong>4.40&times;</strong> / <strong>6.34&times;</strong></td><td class="num cell-good-3"><strong>38.462 ms</strong> <span class="cmp-note">(37.748)</span></td><td class="num">1,828</td><td class="num cell-good-3"><strong>6.437G</strong></td><td class="cell-yes">PASS</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 5. Cross-Stack Verification (`5/5` SHA-256, 2D PRNG Gate) & Look-Ahead to Dion {#cross-stack-and-dion}

To turn algorithmic alignment into a byte-exact cross-stack contract, **A2O Labs (Lngel Kyo)** contributed three standalone zero-torch verification harnesses — all verified directly against Sleek's NumPy reference and live Blackwell `sm_120a` PTX:

1. **`5/5` SHA-256 Golden-Block Parity (<span class="badge badge-pass">5 / 5 BIT-EXACT</span>):** Running A2O Labs' five 128-element edge-case blocks (normal `pos/neg`, exact half-integer ties-to-even catching `floor+0.5` drift, tiny subnormal `2^-127` underflow, full-scale `±127`, and all-zero `UE8M0 = 127` sentinel) through Sleek's live `sm_120a` PTX kernel matched every `q_int8` and `decoded_fp32` SHA-256 digest character-for-character, locking checkpoint portability with `MuonWithZipSRAux(muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0")` (`scalar_abi="plugin_0d"` on `ZipSRKernelBackend`).
2. **2D Marchenko-Pastur PRNG Gate (<span class="badge badge-pass">4 / 4 PASS</span>):** Auditing four BF16-SR PRNGs on `512 × 512` matrices (`σ_max / MP_edge ≤ 1.08`), Sleek's `lowbias32` (`0.9945–0.9994`, full `512/512` rank), A2O's `philox_4x32_7` (`0.9771–1.0006`), and `pcg32_xsh_rr` all pass `4/4` groups cleanly — whilst an unmixed `lcg32_bare` control collapses its lower-16-bit slice to **rank `128/512`** (`σ_max / MP = 1.5765`, `FAIL`).
3. **Dion `M_t` Error-Feedback Oracle (and the bridge to Part 3):** Looking ahead to distributed low-rank **Dion** (`d = 256, r = 64, 200` steps, undamped `m_perp_decay = 1.0`), deterministic `INT8-RTN` passes all gates under heavy-tail stress (`ρ⊥ = 1.066–1.072`) whilst `INT8-SR` blows up monotonically (`1.76–1.80`). In the well-gapped spiked regime, coupled `INT8-RTN` plateaus at `ρ⊥ = 1.280 / 1.308` (vs. `BF16 M_t = 1.020`). **A2O Labs traced this gap to coupled block-scale inflation** — the `~20×` larger rank-`r` projection `μ·P·Rᵀ` hijacking the shared `UE8M0` scale for `M⊥`. Splitting `BF16 (P, R)` from `INT8-RTN UE8M0 M⊥` at zero damping drops `ρ⊥` to **`1.0025 / 1.0029`** (beating `BF16 M_t`) and cuts `Δ_sub` `5–6×` to `0.0048` — the full subject of **[Part 3: Does ZipSR Work with Dion?](/blog/zipsr-part-3-dion/)**:

<figure class="figure-plate">
  <div class="figure-plate-frame">
    <div class="diagram-card" role="img" aria-label="Look-ahead chart of A2O Labs Dion M_t error-feedback oracle over 200 undamped well-gapped spiked steps: deterministic coupled INT8-RTN plateaus at 1.28 to 1.31 whilst coupled INT8-SR blows up monotonically to 1.76 to 1.80, compared against BF16 M_t at 1.020 inside the [0.90, 1.15] stability gate">
<svg viewBox="0 0 720 282" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
  <text x="10" y="22" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">Look-Ahead to Part 3 — A2O Dion M_t Oracle: <tspan fill="var(--color-ok)" text-decoration="underline">RTN Plateaus</tspan> vs. <tspan fill="var(--color-fail)" text-decoration="underline">SR Blow-Up</tspan></text>
  <text x="10" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">ORTHOGONAL-COMPLEMENT RATIO ρ⊥ · WELL-GAPPED SPIKED · 200 STEPS · ZERO DAMPING (m_perp_decay = 1.0)</text>
  <rect x="56.0" y="52.0" width="648.0" height="160.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
  <rect x="56.5" y="172.0" width="647.0" height="39.5" fill="var(--color-ok-tint)"/>
  <text x="49.0" y="215.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">0.90</text>
  <line x1="56.0" y1="172.0" x2="704.0" y2="172.0" stroke="var(--color-ok)" stroke-width="1.2" stroke-dasharray="5 3"/>
  <text x="49.0" y="175.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">1.15</text>
  <line x1="56.0" y1="132.0" x2="704.0" y2="132.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="49.0" y="135.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">1.40</text>
  <line x1="56.0" y1="92.0" x2="704.0" y2="92.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="49.0" y="95.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">1.65</text>
  <line x1="56.0" y1="52.0" x2="704.0" y2="52.0" stroke="var(--color-border)" stroke-width="0.8"/>
  <text x="49.0" y="55.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="end">1.90</text>
  <text x="56.0" y="227.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">1</text>
  <line x1="215.6" y1="52.0" x2="215.6" y2="212.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="215.6" y="227.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">50</text>
  <line x1="378.4" y1="52.0" x2="378.4" y2="212.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="378.4" y="227.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">100</text>
  <line x1="541.2" y1="52.0" x2="541.2" y2="212.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="541.2" y="227.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">150</text>
  <line x1="704.0" y1="52.0" x2="704.0" y2="212.0" stroke="var(--color-border)" stroke-width="0.6" stroke-dasharray="2 3"/>
  <text x="704.0" y="227.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">200</text>
  <text x="380.0" y="243.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2" text-anchor="middle">Dion oracle step (green band = [0.90, 1.15] stability gate)</text>
  <polyline points="56.0,196.0 215.6,194.1 378.4,193.3 704.0,192.8" stroke="var(--color-ink-slate)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="215.6" cy="194.1" r="3.2" fill="var(--color-ink-slate)"/>
  <circle cx="378.4" cy="193.3" r="3.2" fill="var(--color-ink-slate)"/>
  <circle cx="704.0" cy="192.8" r="3.2" fill="var(--color-ink-slate)"/>
  <polyline points="56.0,196.0 215.6,142.7 378.4,148.5 704.0,146.7" stroke="var(--color-warn)" stroke-width="1.8" stroke-dasharray="4 2" stroke-linejoin="round"/>
  <circle cx="215.6" cy="142.7" r="3.2" fill="var(--color-warn)"/>
  <circle cx="378.4" cy="148.5" r="3.2" fill="var(--color-warn)"/>
  <circle cx="704.0" cy="146.7" r="3.2" fill="var(--color-warn)"/>
  <polyline points="56.0,196.0 215.6,149.6 378.4,152.3 704.0,151.2" stroke="var(--color-ok)" stroke-width="2.5" stroke-linejoin="round"/>
  <circle cx="215.6" cy="149.6" r="3.2" fill="var(--color-ok)"/>
  <circle cx="378.4" cy="152.3" r="3.2" fill="var(--color-ok)"/>
  <circle cx="704.0" cy="151.2" r="3.2" fill="var(--color-ok)"/>
  <polyline points="56.0,196.0 215.6,102.1 378.4,79.4 704.0,68.5" stroke="var(--color-fail)" stroke-width="1.7" stroke-dasharray="3 2" stroke-linejoin="round"/>
  <circle cx="215.6" cy="102.1" r="3.2" fill="var(--color-fail)"/>
  <circle cx="378.4" cy="79.4" r="3.2" fill="var(--color-fail)"/>
  <circle cx="704.0" cy="68.5" r="3.2" fill="var(--color-fail)"/>
  <polyline points="56.0,196.0 215.6,111.5 378.4,87.2 704.0,74.9" stroke="var(--color-fail)" stroke-width="2.3" stroke-linejoin="round"/>
  <circle cx="215.6" cy="111.5" r="3.2" fill="var(--color-fail)"/>
  <circle cx="378.4" cy="87.2" r="3.2" fill="var(--color-fail)"/>
  <circle cx="704.0" cy="74.9" r="3.2" fill="var(--color-fail)"/>
  <text x="696.0" y="61.5" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">Coupled INT8-SR (b64/b128): 1.76 / 1.80 — monotonic blow-up</text>
  <text x="696.0" y="138.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">Coupled INT8-RTN (b64/b128): 1.28 / 1.31 — plateaus (decoupling in Part 3 → 1.0025)</text>
  <text x="696.0" y="185.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.3" text-anchor="end">BF16 M_t: 1.020 (inside [0.90, 1.15] gate)</text>
  <line x1="10" y1="254" x2="704" y2="254" stroke="var(--color-border)" stroke-width="0.8"/>
  <rect x="10" y="264" width="11" height="9" fill="var(--color-ink-slate)"/>
  <text x="26" y="272" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="9.3">BF16 M_t (1.02)</text>
  <rect x="164" y="264" width="11" height="9" fill="var(--color-ok)"/>
  <text x="180" y="272" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9.3">Coupled INT8-RTN b64 (plateaus at 1.28)</text>
  <rect x="448" y="264" width="11" height="9" fill="var(--color-fail)"/>
  <text x="464" y="272" fill="var(--color-fail)" font-family="var(--font-mono)" font-size="9.3">Coupled INT8-SR (blow-up 1.76–1.80)</text>
</svg>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 4.</strong> A2O Labs’ Dion <code>M_t</code> error-feedback oracle — deterministic <code>INT8-RTN</code> plateaus after step 50 whilst <code>INT8-SR</code> undergoes undamped blow-up (resolved to <code>&rho;&perp; = 1.0025</code> via state splitting in <a href="/blog/zipsr-part-3-dion/">Part 3</a>).</figcaption>
</figure>

<details class="receipt-details">
  <summary>Full 5/5 A2O SHA-256 golden-block digests &amp; 4-PRNG 2D Marchenko-Pastur verification tables</summary>
  <div class="receipt-details-body">
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Golden Edge-Case Block<br><span class="th-unit">128 elements &middot; <code>cvt.rni.s32.f32</code></span></th>
            <th class="num"><code>UE8M0</code></th>
            <th class="num">Scale</th>
            <th><code>q_int8</code> SHA-256</th>
            <th><code>decoded_fp32</code> SHA-256</th>
            <th>Live <code>sm_120a</code></th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><code>block_0_normal_pos_neg</code></td><td class="num">121</td><td class="num"><code>2^-6</code> (0.015625)</td><td><code>990b55a3ac43ff5c</code></td><td><code>46075c29ab39c4ea</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_1_exact_half_integers</code><br><span class="cmp-note">catches <code>floor+0.5</code> drift</span></td><td class="num">127</td><td class="num"><code>2^0</code> (1.0)</td><td><code>bf7f2818490a5921</code></td><td><code>69f5140cf2a02bc5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_2_tiny_subnormal_underflow</code></td><td class="num">0</td><td class="num"><code>2^-127</code> (5.88e-39)</td><td><code>a5fcc28f828fb755</code></td><td><code>bcb81711860ec8e5</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_3_full_scale_127</code></td><td class="num">129</td><td class="num"><code>2^2</code> (4.0)</td><td><code>6755f394a5eff879</code></td><td><code>b31678a439df9475</code></td><td class="cell-yes">EXACT</td></tr>
          <tr><td class="nowrap"><code>block_4_all_zero_sentinel</code></td><td class="num">127</td><td class="num"><code>2^0</code> (1.0)</td><td><code>38723a2e5e8a17aa</code></td><td><code>076a27c79e5ace2a</code></td><td class="cell-yes">EXACT</td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>PRNG (<code>512&times;512</code> 2D SR)</th>
            <th class="num"><code>raw_uniform</code></th>
            <th class="num"><code>raw_lo16</code> (rank)</th>
            <th class="num">SR <code>hi16</code></th>
            <th class="num">SR <code>lo16</code></th>
            <th class="num">Max <code>|z|</code></th>
            <th class="num">Lag-128</th>
            <th>Verdict</th>
          </tr>
        </thead>
        <tbody>
          <tr><td class="nowrap"><code>philox_4x32_7</code> <span class="cmp-note">A2O Triton</span></td><td class="num">0.9771</td><td class="num">1.0006 (512)</td><td class="num">0.9961</td><td class="num">0.9901</td><td class="num">4.23</td><td class="num">1.88</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><strong><code>lowbias32</code></strong> <span class="cmp-note">Sleek PTX</span></td><td class="num cell-good-2">0.9948</td><td class="num cell-good-2">0.9955 (512)</td><td class="num cell-good-2">0.9945</td><td class="num cell-good-2">0.9994</td><td class="num cell-good-2">3.60</td><td class="num cell-good-2">1.46</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><code>pcg32_xsh_rr</code></td><td class="num">0.9905</td><td class="num">0.9973 (512)</td><td class="num">0.9973</td><td class="num">0.9868</td><td class="num">3.41</td><td class="num">1.90</td><td class="cell-yes">4 / 4 PASS</td></tr>
          <tr><td class="nowrap"><code>lcg32_bare</code> <span class="cmp-note">control</span></td><td class="num">0.9884</td><td class="num cell-bad-2"><strong>1.5765 (128!)</strong></td><td class="num">1.0022</td><td class="num">0.9950</td><td class="num">3.80</td><td class="num">0.36</td><td class="cell-no">FAIL (lo16)</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</details>

---

## 6. Source Code, Raw JSON Receipts & Reproducing Every Table {#source-and-reproduce}

Every pure-PTX kernel, batched Tensor Core Polar Express program, CPU verification test, study harness, and raw JSON receipt lives openly in [`ologan/sleek-experiments/zipsr-muon`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-muon) (zero PyTorch, public `sleek.*` APIs only):

- **Engineering report & code:** [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/REPORT.md), [`zipsr_muon.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon.py), [`zipsr_muon_ptx.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/zipsr_muon_ptx.py), [`ns_kernels.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/ns_kernels.py), [`run_zipsr_muon_study.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/run_zipsr_muon_study.py), [`test_zipsr_muon_cpu.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/test_zipsr_muon_cpu.py).
- **Raw JSON receipts:** [`results_zipsr_muon_bench_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_bench_v023.json) (`v0.2.3` 7-arm bench), [`results_zipsr_muon_fit1b_v023.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_fit1b_v023.json) (`v0.2.3` live `1.0B` 16 GiB fit + OOM probe), [`results_zipsr_muon_screen124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_screen124m.json), [`results_zipsr_muon_train124m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train124m.json), [`results_zipsr_muon_train355m.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_train355m.json), [`results_zipsr_muon_b200_r121.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-muon/results_zipsr_muon_b200_r121.json) *(last four captured on Sleek `0.2.1`; `bench_v023` and `fit1b_v023` on `v0.2.3`)*.

```bash
# 1. Pure-CPU tests (30/30): spectral oracle, plan_memory (124M..1.0B), fit1b smoke & 5-target PTX
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest zipsr-muon/test_zipsr_muon_cpu.py -q

# 2. Sleek v0.2.3 RTX 5070 Ti 7-arm L2-flushed microbench & live 1.0B single-16 GiB fit + OOM probe
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode bench --out zipsr-muon/results_zipsr_muon_bench_v023.json
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode fit1b --out zipsr-muon/results_zipsr_muon_fit1b_v023.json

# 3. 124M 17-arm screen, 100M-token 124M & 65.5M-token 355M FineWeb-10B pretraining studies
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode screen124m --attn-nondet-dq
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode train124m --arms T0_fp32_adamw,T1_zipsr_adamw_kahan,T2_fp32_muon,T5_zipsr_muon_int8_sr,T6_zipsr_muon_int8_kahan --no-winner-normuon --no-winner-cwd --attn-nondet-dq
SLEEK_DSL_BLOCK=torch python3 zipsr-muon/run_zipsr_muon_study.py --mode train355m --attn-nondet-dq
```

This study is a joint collaboration between **Ologan (Sleek)** and **A2O Labs (Lngel Kyo / [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw))**.

<nav class="docs-pager" aria-label="Trilogy navigation">
  <div><a href="/blog/zipsr-part-1-adamw-scaling/">&larr; Prev: Part 1/3 &mdash; ZipSR-AdamW Scaling</a></div>
  <div><a href="/blog/zipsr-part-3-dion/">Next: Part 3/3 &mdash; Does ZipSR Work with Dion? &rarr;</a></div>
</nav>
