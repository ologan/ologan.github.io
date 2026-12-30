---
title: "NVIDIA Dory 2.0 4B on Blackwell GeForce with Sleek v0.2.3: Beating llama.cpp on RTX 5090"
slug: "dory2-4b-blackwell-sleek"
date: 2026-12-28T01:40:00+01:00
draft: false
unlisted: false
description: "NVIDIA Dory 2.0 4B thinks silently in loops (AIME25 74.8 → 94.6 in 3.26 GiB). Live-measured on Blackwell GeForce RTX 5090 (575 W) with Sleek v0.2.3: 250.5 tok/s k=3 decode (1.72×–2.19× llama.cpp PR #32766), 19,614 tok/s pp2048 prefill (3.30×–3.55×), 21,889 tok/s max-VRAM serving (B=512), RTX 5070 Ti (277.4 tok/s, 9,718 tok/s max-VRAM), 99.7% official NVIDIA vLLM parity, and 2.5× last_loop KV savings."
ogImage: "/images/dory2-4b-blackwell-elr-og.jpg"
displayTags: ["sleek", "blackwell", "dory2", "nvfp4", "elr", "rtx5090", "rtx5070ti"]
---
<div class="callout">
<p><strong>Follow-up (Sleek <code>v0.3.1</code>):</strong> Dory 2.0 now lives in its own BSD-3 repository (<a href="https://github.com/ologan/dory2-4b" class="nowrap">ologan/dory2-4b</a>) with 17×–25× faster segment-graphed prefill, continuous batching, and 96 GiB RTX PRO 6000 Blackwell benchmarks — <a href="/blog/dory2-4b-serving-rtx-pro-6000-sleek/">read the v0.3.1 follow-up →</a></p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Apples-to-apples Blackwell RTX 5090 Decode comparison at matched k=3 B=1 between live-measured Sleek v0.2.3 NVFP4 and SuperBolt Labs llama.cpp PR 32766">
  <div class="diagram-card" role="img" aria-label="Horizontal bar chart comparing matched native k=3, B=1 decode throughput on Blackwell RTX 5090: live-measured Sleek v0.2.3 NVFP4 at 250.5 tok/s (3.99 ms/tok, 1.72 to 2.19x) versus SuperBolt Labs published llama.cpp PR 32766 bars ranging from SB-IQ4_XS at 145.7 tok/s down to SB-Q8_0 at 114.4 tok/s">
    <svg viewBox="0 0 920 330" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="204.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell RTX 5090 <tspan fill="var(--color-ok)" text-decoration="underline">Decode</tspan>: Sleek v0.2.3 vs. <tspan fill="var(--color-accent)" text-decoration="underline">llama.cpp (k = 3, B = 1)</tspan></text>
      <text x="204.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SAME-GPU RTX 5090 (32 GiB · 1.79 TB/s) · MATCHED NATIVE k = 3, B = 1 · LIVE MEASURED SLEEK v0.2.3 VS. PR #32766</text>
      <rect x="204.0" y="56.5" width="12" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="221.0" y="64.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8">Sleek v0.2.3 NVFP4 (RTX 5090, live measured · 0 ptxas)</text>
      <rect x="548.0" y="56.5" width="12" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="565.0" y="64.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8">llama.cpp PR #32766 (SuperBolt Labs, published)</text>
      <rect x="204.0" y="82.0" width="688.0" height="198.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="204.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="290.0" y1="82.0" x2="290.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="290.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="376.0" y1="82.0" x2="376.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="376.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="462.0" y1="82.0" x2="462.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="462.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="548.0" y1="82.0" x2="548.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="548.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="634.0" y1="82.0" x2="634.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="634.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">250</text>
      <line x1="720.0" y1="82.0" x2="720.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="720.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="806.0" y1="82.0" x2="806.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="806.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">350</text>
      <line x1="454.6" y1="82.0" x2="454.6" y2="122.8" stroke="var(--color-ink-slate)" stroke-opacity="0.50" stroke-width="1.0" stroke-dasharray="3 2.5"/>
      <text x="196.0" y="102.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">Sleek v0.2.3 NVFP4 (3.26 GiB)</text>
      <rect x="204.0" y="89.8" width="430.9" height="17.5" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="640.9" y="101.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">250.5 tok/s (3.99 ms · 1.72–2.19×) 🚀</text>
      <line x1="204.0" y1="115.0" x2="892.0" y2="115.0" stroke="var(--color-border-strong)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="196.0" y="134.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-IQ4_XS (2.52 GiB)</text>
      <rect x="204.0" y="122.8" width="250.6" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="460.6" y="134.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">145.7 tok/s (6.86 ms)</text>
      <text x="196.0" y="167.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q4_K_XL (2.81 GiB)</text>
      <rect x="204.0" y="155.8" width="234.4" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="444.4" y="167.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">136.3 tok/s (7.34 ms)</text>
      <text x="196.0" y="200.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q5_K_XL (3.11 GiB)</text>
      <rect x="204.0" y="188.8" width="224.5" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="434.5" y="200.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">130.5 tok/s (7.66 ms)</text>
      <text x="196.0" y="233.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q6_K_XL (3.42 GiB)</text>
      <rect x="204.0" y="221.8" width="213.5" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="423.5" y="233.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">124.1 tok/s (8.06 ms)</text>
      <text x="196.0" y="266.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q8_0 (4.09 GiB)</text>
      <rect x="204.0" y="254.8" width="196.8" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="406.8" y="266.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">114.4 tok/s (8.74 ms)</text>
      <text x="884.0" y="272.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">Native decode only · Full live k=1..4 &amp; B=1..512 Sleek curves below</text>
      <text x="548.0" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Interactivity / Throughput at k = 3, B = 1 (tok/s · higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Matched RTX 5090 <code>k=3, B=1</code>:</strong> Live Sleek <code>v0.2.3</code> NVFP4 (<code>250.5 tok/s</code>, <code>3.99 ms</code>, <code>1.72&times;&ndash;2.19&times;</code>; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_opt_v023.json">receipt</a>) vs. published SuperBolt Labs <a href="https://github.com/ggml-org/llama.cpp/pull/32766"><code>llama.cpp</code> PR #32766</a> (<code>SB-IQ4_XS</code>&ndash;<code>SB-Q8_0</code>). Self-speculative decoding is in Section 3.4.</p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell RTX 5090 Decode Interactivity versus Aggregate Throughput curves across all Sleek v0.2.3 NVFP4 TC ELR loop counts k=1 to k=4">
  <div class="diagram-card" role="img" aria-label="Log-log interactivity versus aggregate decode throughput chart live-measured on Blackwell RTX 5090 showing all four Sleek v0.2.3 NVFP4 TC ELR curves across B=1 to B=512 (30.27 of 31.42 GiB VRAM): k=1 scales from 455 to 21.9k tok/s, k=2 from 315 to 14.9k tok/s, k=3 from 241 to 11.3k tok/s, and k=4 from 195 to 9.1k tok/s along dashed iso-batch diagonals B=1, 8, 64, and 512">
    <svg viewBox="0 0 920 467" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <clipPath id="clip-rtx5090-sleek-curves"><rect x="78.0" y="95.0" width="814.0" height="316.0"/></clipPath>
      </defs>
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell RTX 5090 <tspan fill="var(--color-ok)" text-decoration="underline">Decode</tspan>: Interactivity vs. Throughput (All Sleek v0.2.3 Curves)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">RTX 5090 (32 GiB · 1.79 TB/s · MEASURED) · LOG–LOG AXES · NVFP4 TC ELR DIAL (k = 1..4 · B = 1..512)</text>
      <line x1="78.0" y1="59.0" x2="98.0" y2="59.0" stroke="var(--color-ok)" stroke-width="2.3"/>
      <circle cx="88.0" cy="59.0" r="3.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="104.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 TC k=1 (52 eff. layers · 455 → 21.9k)</text>
      <line x1="490.0" y1="59.0" x2="510.0" y2="59.0" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5"/>
      <circle cx="500.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <text x="516.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 TC k=2 (76 eff. layers · 315 → 14.9k)</text>
      <line x1="78.0" y1="76.0" x2="98.0" y2="76.0" stroke="var(--color-accent)" stroke-width="2.5"/>
      <circle cx="88.0" cy="76.0" r="3.1" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="104.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 TC k=3 (100 eff. layers · 241 → 11.3k)</text>
      <line x1="490.0" y1="76.0" x2="510.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.8" stroke-dasharray="3 2.5"/>
      <circle cx="500.0" cy="76.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="516.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 TC k=4 (124 eff. layers · 195 → 9.1k)</text>
      <rect x="78.0" y="95.0" width="814.0" height="316.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <line x1="78.0" y1="380.9" x2="892.0" y2="380.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="384.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">200</text>
      <line x1="78.0" y1="330.9" x2="892.0" y2="330.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="334.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">500</text>
      <line x1="78.0" y1="293.2" x2="892.0" y2="293.2" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="296.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">1k</text>
      <line x1="78.0" y1="255.4" x2="892.0" y2="255.4" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="258.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">2k</text>
      <line x1="78.0" y1="205.5" x2="892.0" y2="205.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="208.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5k</text>
      <line x1="78.0" y1="167.7" x2="892.0" y2="167.7" stroke="var(--color-accent)" stroke-width="1.35" stroke-dasharray="6 3" stroke-opacity="0.78"/>
      <rect x="44.0" y="160.2" width="29.0" height="15.0" rx="2.5" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="0.9"/>
      <text x="58.5" y="170.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.2" font-weight="700" text-anchor="middle">10k</text>
      <text x="886.0" y="162.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">10,000 tok/s reference</text>
      <line x1="78.0" y1="130.0" x2="892.0" y2="130.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="133.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="107.9" x2="892.0" y2="107.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="111.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">30k</text>
      <line x1="123.0" y1="95.0" x2="123.0" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="123.0" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">15</text>
      <line x1="226.0" y1="95.0" x2="226.0" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="226.0" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">25</text>
      <line x1="365.7" y1="95.0" x2="365.7" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="365.7" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="505.5" y1="95.0" x2="505.5" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="505.5" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="587.3" y1="95.0" x2="587.3" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="587.3" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="645.3" y1="95.0" x2="645.3" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="645.3" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="727.0" y1="95.0" x2="727.0" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="727.0" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="830.0" y1="95.0" x2="830.0" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="830.0" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <g clip-path="url(#clip-rtx5090-sleek-curves)">
        <line x1="533.7" y1="411.0" x2="892.0" y2="314.2" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="114.4" y1="411.0" x2="892.0" y2="200.9" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="78.0" y1="307.6" x2="864.7" y2="95.0" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="78.0" y1="194.3" x2="445.4" y2="95.0" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
      </g>
      <text x="881.3" y="311.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=1</text>
      <text x="881.3" y="198.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=8</text>
      <text x="97.2" y="296.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="start">B=64</text>
      <text x="440.4" y="108.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=512</text>
      <rect x="500.0" y="102.0" width="384.0" height="20.0" rx="2" fill="var(--color-surface)" stroke="var(--color-border-strong)" stroke-width="0.8"/>
      <text x="692.0" y="115.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">Live RTX 5090 · Native OMMA.SF W4A4 + 1-Wave Split-K · 30.27 / 31.42 GiB</text>
      <polyline points="639.9,382.3 600.2,317.5 539.5,296.2 518.1,264.2 484.7,235.4 444.5,208.5 407.8,196.4 375.8,189.3 316.2,183.3 277.6,178.1 237.4,176.8 210.9,174.0 189.9,175.4 178.7,174.3 172.7,174.1 168.1,173.4 158.0,172.7" stroke="var(--color-text-muted-accessible)" stroke-width="1.8" stroke-dasharray="3 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="639.9" cy="382.3" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="600.2" cy="317.5" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="539.5" cy="296.2" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="518.1" cy="264.2" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="484.7" cy="235.4" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="444.5" cy="208.5" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="407.8" cy="196.4" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="375.8" cy="189.3" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="316.2" cy="183.3" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="277.6" cy="178.1" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="237.4" cy="176.8" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="210.9" cy="174.0" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="189.9" cy="175.4" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="178.7" cy="174.3" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="172.7" cy="174.1" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="168.1" cy="173.4" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="158.0" cy="172.7" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polyline points="737.2,356.0 698.1,291.1 638.0,269.5 615.9,237.7 582.8,208.9 544.4,181.5 507.8,169.3 476.0,162.3 415.6,156.5 377.2,151.2 336.4,150.1 309.9,147.3 288.6,148.7 277.7,147.6 271.6,147.3 267.1,146.7 257.2,145.9" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="737.2" cy="356.0" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="698.1" cy="291.1" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="638.0" cy="269.5" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="615.9" cy="237.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="582.8" cy="208.9" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="544.4" cy="181.5" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="507.8" cy="169.3" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="476.0" cy="162.3" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="415.6" cy="156.5" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="377.2" cy="151.2" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="336.4" cy="150.1" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="309.9" cy="147.3" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="288.6" cy="148.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="277.7" cy="147.6" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="271.6" cy="147.3" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="267.1" cy="146.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="257.2" cy="145.9" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <polyline points="811.1,336.0 773.2,270.8 714.0,249.0 691.2,217.4 658.7,188.4 622.4,160.4 586.2,148.2 554.3,141.1 493.0,135.6 454.8,130.2 413.3,129.3 387.0,126.5 365.3,127.9 354.6,126.8 348.6,126.5 344.1,125.9 334.2,125.0" stroke="var(--color-ok)" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="811.1" cy="336.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="773.2" cy="270.8" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="714.0" cy="249.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="691.2" cy="217.4" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="658.7" cy="188.4" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="622.4" cy="160.4" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="586.2" cy="148.2" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="554.3" cy="141.1" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="493.0" cy="135.6" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="454.8" cy="130.2" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="413.3" cy="129.3" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="387.0" cy="126.5" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="365.3" cy="127.9" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="354.6" cy="126.8" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="348.6" cy="126.5" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="344.1" cy="125.9" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="334.2" cy="125.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polyline points="682.6,370.8 643.2,305.9 582.9,284.4 561.1,252.5 527.8,223.8 488.5,196.6 451.6,184.5 419.8,177.4 359.8,171.6 321.4,166.3 281.0,165.0 254.4,162.3 233.2,163.6 222.2,162.6 216.2,162.3 211.5,161.7 201.5,160.9" stroke="var(--color-accent)" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="682.6" cy="370.8" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="643.2" cy="305.9" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="582.9" cy="284.4" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="561.1" cy="252.5" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="527.8" cy="223.8" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="488.5" cy="196.6" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="451.6" cy="184.5" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="419.8" cy="177.4" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="359.8" cy="171.6" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="321.4" cy="166.3" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="281.0" cy="165.0" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="254.4" cy="162.3" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="233.2" cy="163.6" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="222.2" cy="162.6" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="216.2" cy="162.3" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="211.5" cy="161.7" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="201.5" cy="160.9" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="340.2" y="118.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">k=1 B=512 (21.9k)</text>
      <text x="251.2" y="137.9" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">k=2 B=512 (14.9k)</text>
      <text x="195.5" y="153.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="end">k=3 B=512 (11.3k)</text>
      <text x="164.0" y="186.7" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="start">k=4 B=512 (9.1k)</text>
      <text x="561.3" y="135.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B=128 (16.3k)</text>
      <text x="629.4" y="156.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="start">B=64 (TC knee · 11.4k)</text>
      <line x1="814.1" y1="339.0" x2="819.1" y2="350.0" stroke="var(--color-ok)" stroke-width="0.9"/>
      <text x="822.1" y="353.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=1 B=1 (455)</text>
      <line x1="740.2" y1="359.0" x2="748.2" y2="370.0" stroke="var(--color-ink-slate)" stroke-width="0.9"/>
      <text x="751.2" y="373.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=2 B=1 (315)</text>
      <line x1="685.6" y1="373.8" x2="695.6" y2="384.8" stroke="var(--color-accent)" stroke-width="0.9"/>
      <text x="698.6" y="387.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=3 B=1 (241)</text>
      <line x1="642.9" y1="385.3" x2="652.9" y2="396.3" stroke="var(--color-text-muted-accessible)" stroke-width="0.9"/>
      <text x="655.9" y="399.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=4 B=1 (195)</text>
      <text x="485.0" y="454.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 253.0)">Aggregate Decode Throughput (tok/s total, log scale · higher ↑)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>All Sleek RTX 5090 decode curves (<code>k=1..4</code>, <code>B=1..512</code>):</strong> Log&ndash;log axes along dashed iso-batch lines (<code>Y = B &times; X</code>) from <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pareto_v023.json"><code>pareto receipt</code></a>; native <code>OMMA.SF</code> W4A4 Tensor Cores kick in at <code>B=64</code> (<code>30.27 / 31.42 GiB</code> VRAM). Batched graph plots <code>455.3 tok/s</code> at <code>B=1, k=1</code>; the dedicated fast path in Section 3.2 measures <code>472.6 tok/s</code>.</p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell RTX 5090 Prefill TTFT Interactivity versus Prompt Throughput curve comparing Sleek v0.2.3 NVFP4 TC and W4A16 against SuperBolt Labs llama.cpp PR 32766 pp2048">
  <div class="diagram-card" role="img" aria-label="Reversed-log TTFT interactivity versus linear prefill throughput chart live-measured on Blackwell RTX 5090 where top-right is strictly better: dashed iso-prompt-length curves trace pp128, pp512, pp1024, and pp2048. Published SuperBolt Labs llama.cpp PR 32766 k=3 points sit on pp2048 at 5,526 to 5,939 tok/s (345 to 371 ms TTFT). Live-measured Sleek v0.2.3 NVFP4 TC curves reach 38.9k tok/s (53 ms) at k=1, 19.6k tok/s (104 ms, 3.30 to 3.55x llama.cpp) at k=3, and 15.7k tok/s (130 ms) at k=4, alongside the hollow diamond for live Sleek NVFP4 W4A16 k=3 pp2048 at 9.76k tok/s (210 ms)">
    <svg viewBox="0 0 920 462" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <clipPath id="clip-rtx5090-prefill"><rect x="78.0" y="96.0" width="814.0" height="310.0"/></clipPath>
      </defs>
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="15.5" font-weight="600">Blackwell RTX 5090 <tspan fill="var(--color-ok)" text-decoration="underline">Prefill</tspan>: TTFT Interactivity vs. Throughput (Sleek v0.2.3 vs. <tspan fill="var(--color-accent)" text-decoration="underline">llama.cpp</tspan>)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">SAME-GPU RTX 5090 (32 GiB · 1.79 TB/s · LIVE MEASURED) · REVERSED LOG TTFT (FASTER →) · INCLUDES pp2048</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.4"/>
      <circle cx="89.0" cy="59.0" r="3.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek v0.2.3 NVFP4 TC k=3 (measured · T=128..2048)</text>
      <line x1="482.0" y1="59.0" x2="504.0" y2="59.0" stroke="var(--color-ok)" stroke-width="1.9"/>
      <circle cx="493.0" cy="59.0" r="3.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek v0.2.3 NVFP4 TC k=1 (measured · T=128..2048)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.9" stroke-dasharray="3 2.5"/>
      <circle cx="89.0" cy="76.0" r="3.3" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek NVFP4 TC k=4 &amp; W4A16 k=3 pp2048 (◇, measured)</text>
      <rect x="489.9" y="72.9" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">llama.cpp PR #32766 pp2048 k=3 (RTX 5090, published)</text>
      <rect x="78.0" y="96.0" width="814.0" height="310.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="409.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="335.5" x2="892.0" y2="335.5" stroke="var(--color-accent)" stroke-width="1.35" stroke-dasharray="6 3" stroke-opacity="0.78"/>
      <rect x="44.0" y="328.0" width="29.0" height="15.0" rx="2.5" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="0.9"/>
      <text x="58.5" y="338.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.2" font-weight="700" text-anchor="middle">10k</text>
      <text x="886.0" y="347.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">10,000 tok/s reference</text>
      <line x1="78.0" y1="265.1" x2="892.0" y2="265.1" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="268.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="194.6" x2="892.0" y2="194.6" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="197.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">30k</text>
      <line x1="78.0" y1="124.2" x2="892.0" y2="124.2" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="127.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">40k</text>
      <line x1="109.8" y1="96.0" x2="109.8" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="109.8" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">400 ms</text>
      <line x1="230.6" y1="96.0" x2="230.6" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="230.6" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200 ms</text>
      <line x1="351.4" y1="96.0" x2="351.4" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="351.4" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100 ms</text>
      <line x1="472.3" y1="96.0" x2="472.3" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="472.3" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50 ms</text>
      <line x1="632.0" y1="96.0" x2="632.0" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="632.0" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20 ms</text>
      <line x1="752.8" y1="96.0" x2="752.8" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="752.8" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10 ms</text>
      <line x1="873.6" y1="96.0" x2="873.6" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="873.6" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">5 ms</text>
      <g clip-path="url(#clip-rtx5090-prefill)">
        <polyline points="78.0,404.1 89.3,404.0 100.6,403.9 111.9,403.7 123.2,403.6 134.5,403.4 145.8,403.2 157.1,403.0 168.4,402.8 179.8,402.6 191.1,402.4 202.4,402.2 213.7,401.9 225.0,401.6 236.3,401.3 247.6,401.0 258.9,400.7 270.2,400.3 281.5,400.0 292.8,399.6 304.1,399.1 315.4,398.7 326.7,398.2 338.0,397.6 349.3,397.1 360.6,396.5 371.9,395.9 383.2,395.2 394.6,394.5 405.9,393.7 417.2,392.9 428.5,392.0 439.8,391.0 451.1,390.0 462.4,389.0 473.7,387.8 485.0,386.6 496.3,385.3 507.6,383.9 518.9,382.4 530.2,380.8 541.5,379.2 552.8,377.4 564.1,375.4 575.4,373.4 586.8,371.2 598.1,368.9 609.4,366.4 620.7,363.7 632.0,360.9 643.3,357.9 654.6,354.7 665.9,351.2 677.2,347.6 688.5,343.6 699.8,339.5 711.1,335.0 722.4,330.2 733.7,325.2 745.0,319.8 756.3,314.0 767.6,307.8 778.9,301.2 790.2,294.2 801.6,286.7 812.9,278.7 824.2,270.2 835.5,261.1 846.8,251.4 858.1,241.0 869.4,230.0 880.7,218.2 892.0,205.6" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,398.5 87.0,398.1 96.0,397.7 105.0,397.2 114.0,396.8 123.0,396.3 132.0,395.8 141.0,395.2 150.0,394.6 159.0,394.0 168.1,393.4 177.1,392.7 186.1,392.0 195.1,391.3 204.1,390.5 213.1,389.7 222.1,388.8 231.1,387.9 240.1,387.0 249.1,385.9 258.1,384.9 267.1,383.8 276.1,382.6 285.1,381.3 294.1,380.0 303.1,378.7 312.1,377.2 321.1,375.7 330.2,374.1 339.2,372.4 348.2,370.6 357.2,368.7 366.2,366.7 375.2,364.7 384.2,362.5 393.2,360.2 402.2,357.7 411.2,355.2 420.2,352.5 429.2,349.6 438.2,346.7 447.2,343.5 456.2,340.2 465.2,336.7 474.2,333.0 483.2,329.2 492.2,325.1 501.3,320.8 510.3,316.3 519.3,311.5 528.3,306.5 537.3,301.2 546.3,295.7 555.3,289.8 564.3,283.7 573.3,277.2 582.3,270.4 591.3,263.2 600.3,255.6 609.3,247.6 618.3,239.2 627.3,230.4 636.3,221.1 645.3,211.3 654.3,200.9 663.4,190.1 672.4,178.6 681.4,166.6 690.4,153.9 699.4,140.5 708.4,126.4 717.4,111.6 726.4,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,391.0 85.3,390.3 92.7,389.7 100.0,388.9 107.3,388.2 114.6,387.5 122.0,386.7 129.3,385.8 136.6,385.0 143.9,384.1 151.3,383.1 158.6,382.1 165.9,381.1 173.3,380.0 180.6,378.9 187.9,377.8 195.2,376.6 202.6,375.3 209.9,374.0 217.2,372.6 224.5,371.2 231.9,369.7 239.2,368.1 246.5,366.5 253.9,364.8 261.2,363.0 268.5,361.2 275.8,359.2 283.2,357.2 290.5,355.1 297.8,353.0 305.1,350.7 312.5,348.3 319.8,345.8 327.1,343.2 334.5,340.6 341.8,337.7 349.1,334.8 356.4,331.8 363.8,328.6 371.1,325.2 378.4,321.8 385.7,318.2 393.1,314.4 400.4,310.5 407.7,306.4 415.1,302.1 422.4,297.6 429.7,293.0 437.0,288.1 444.4,283.0 451.7,277.8 459.0,272.3 466.3,266.5 473.7,260.5 481.0,254.3 488.3,247.8 495.7,241.0 503.0,233.9 510.3,226.5 517.6,218.8 525.0,210.8 532.3,202.4 539.6,193.6 546.9,184.5 554.3,175.0 561.6,165.1 568.9,154.8 576.3,144.0 583.6,132.7 590.9,121.0 598.2,108.8 605.6,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,375.9 83.6,374.9 89.3,373.9 94.9,372.9 100.6,371.8 106.2,370.7 111.9,369.5 117.5,368.3 123.2,367.0 128.8,365.8 134.5,364.4 140.1,363.1 145.8,361.7 151.4,360.2 157.1,358.7 162.7,357.1 168.4,355.5 174.0,353.8 179.7,352.1 185.3,350.4 191.0,348.5 196.6,346.6 202.3,344.7 207.9,342.7 213.6,340.6 219.2,338.4 224.9,336.2 230.5,333.9 236.2,331.5 241.8,329.1 247.5,326.5 253.1,323.9 258.8,321.2 264.4,318.4 270.1,315.5 275.7,312.5 281.4,309.5 287.0,306.3 292.7,303.0 298.3,299.6 304.0,296.1 309.6,292.5 315.3,288.7 320.9,284.9 326.6,280.9 332.2,276.8 337.9,272.5 343.5,268.1 349.2,263.6 354.8,258.9 360.5,254.0 366.1,249.0 371.8,243.9 377.4,238.5 383.1,233.0 388.7,227.3 394.4,221.4 400.0,215.3 405.7,209.1 411.3,202.6 416.9,195.9 422.6,189.0 428.2,181.8 433.9,174.4 439.5,166.8 445.2,158.9 450.8,150.8 456.5,142.4 462.1,133.7 467.8,124.7 473.4,115.5 479.1,105.9 484.7,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
      </g>
      <text x="479.7" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp2048</text>
      <text x="600.6" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp1024</text>
      <text x="721.4" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp512</text>
      <text x="887.0" y="219.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp128</text>
      <rect x="88.0" y="106.0" width="222.0" height="44.0" rx="2" fill="var(--color-surface)" stroke="var(--color-border-strong)" stroke-width="0.8"/>
      <text x="96.0" y="120.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.6">Iso-curves: Y = T / (TTFT / 1000)</text>
      <text x="96.0" y="132.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.6">Live RTX 5090 · 48/48 exact CUDAGraphs</text>
      <text x="96.0" y="144.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.6" font-weight="600">k=3 pp2048: 19,614 tok/s (104.4 ms)</text>
      <polyline points="688.8,343.5 554.1,290.6 430.0,292.8 305.2,295.3" stroke="var(--color-text-muted-accessible)" stroke-width="1.8" stroke-dasharray="3 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="688.8" cy="343.5" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="554.1" cy="290.6" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="430.0" cy="292.8" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="305.2" cy="295.3" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polyline points="833.0,263.1 707.8,127.3 586.8,127.6 463.1,132.2" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="833.0" cy="263.1" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="707.8" cy="127.3" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="586.8" cy="127.6" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="463.1" cy="132.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polyline points="727.0,328.2 592.7,262.0 468.8,264.6 343.9,267.8" stroke="var(--color-accent)" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="727.0" cy="328.2" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="592.7" cy="262.0" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="468.8" cy="264.6" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="343.9" cy="267.8" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="132.6" y="361.1" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="130.3" y="361.6" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="124.9" y="362.9" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="124.2" y="363.1" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="120.0" y="364.0" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="222.2,332.1 227.4,337.2 222.2,342.4 217.1,337.2" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <line x1="226.2" y1="335.2" x2="240.2" y2="331.2" stroke="var(--color-accent)" stroke-width="0.85"/>
      <text x="243.2" y="333.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="start">Sleek W4A16 k=3 pp2048 (9.76k · 210 ms)</text>
      <text x="471.1" y="147.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">k=1 pp2048 (38.9k · 53 ms)</text>
      <text x="715.8" y="120.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">T=512 (12.9 ms)</text>
      <text x="827.0" y="277.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">k=1 T=128 (6.3 ms)</text>
      <text x="343.9" y="257.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">Sleek TC k=3 pp2048 (19.6k · 104 ms · 3.30–3.55×)</text>
      <text x="735.0" y="320.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">k=3 T=128 (11.6 ms)</text>
      <text x="305.2" y="285.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="middle">k=4 pp2048 (15.7k · 130 ms)</text>
      <text x="696.8" y="355.5" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.9" text-anchor="start">k=4 T=128 (14.4 ms)</text>
      <rect x="93.1" y="306.1" width="144.0" height="19.0" rx="2.5" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="1.0"/>
      <text x="165.1" y="318.6" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="middle">llama.cpp is down here ↓</text>
      <line x1="129.1" y1="326.1" x2="129.1" y2="358.1" stroke="var(--color-accent)" stroke-width="1.6"/>
      <polygon points="129.1,362.1 124.9,354.6 133.3,354.6" fill="var(--color-accent)"/>
      <line x1="134.1" y1="370.1" x2="157.1" y2="384.1" stroke="var(--color-ink-slate)" stroke-width="0.95"/>
      <text x="160.1" y="382.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">llama.cpp pp2048 (k=3, published): 5,526–5,939 tok/s</text>
      <text x="160.1" y="394.1" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="start">345–371 ms TTFT · SB-IQ4_XS (5,939) … SB-Q6_K_XL (5,526)</text>
      <text x="485.0" y="449.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Prompt Interactivity — Time-to-First-Token (TTFT, ms · reversed log scale · faster →)</text>
      <text x="19" y="251.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 251.0)">Prompt Processing / Prefill Throughput (tok/s · higher ↑)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>RTX 5090 prefill (<code>pp128..pp2048</code>):</strong> Reversed log TTFT keeps top-right better. Live Sleek <code>NVFP4 TC</code> reaches <strong><code>38.9k tok/s</code></strong> (<code>k=1</code>) and <strong><code>19.6k tok/s</code></strong> (<code>k=3, 104.4 ms</code>, <strong><code>3.30&times;&ndash;3.55&times;</code></strong> <code>llama.cpp</code>; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pp2048_v023.json">receipt</a>) vs. published <code>llama.cpp</code> PR #32766 (<code>5.5k&ndash;5.9k tok/s</code>, <code>345&ndash;371 ms</code>). Details in Section 3.1.</p>
</div>

**Imagine a `3.26 GiB` language model that thinks silently inside its own weights instead of burning ten thousand chain-of-thought tokens — or requiring a `35B` MoE.** NVIDIA Nemotron Labs' **Dory 2.0 4B** ([arXiv:2610.12582](https://arxiv.org/abs/2610.12582)) achieves exactly that via **Elastic Latent Recurrence (`k = 1..4`)**: orbiting its 24-layer recurrent core `1` to `4` times per token jumps **AIME25 from `74.8` to `94.6`** and **SWE-bench Verified from `47.1` to `65.5`**, whilst generating **`34%–44%` fewer output tokens** than a single pass.

**The catch is that looping `52 → 124` layers per token breaks conventional inference engines.** In SuperBolt Labs' published [`llama.cpp` PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766) benchmarks on **RTX 5090**, native `k = 3` decode stalls at **`114.4–145.7 tok/s`**, `pp2048` prefill sits at **`5,526–5,939 tok/s`**, and speculative decoding actually *slows down* by half (`55.5–74.1 tok/s`). Running on [Sleek `v0.2.3`](https://github.com/ologan/sleek) (`ologan-sleek`, unified CuTe DSL 4.9.0 AOT stack, zero PyTorch, zero hand-written PTX, `0` runtime `ptxas` calls), Dory 2.0 eliminates the launch wall with single-`CUDAGraph` execution, native `OMMA.SF` W4A4 Tensor Cores, and `O(1)` 2-slab rollback — measuring **`250.5 tok/s`** native `k = 3` decode on **RTX 5090 (`575 W`)** (**`1.72×–2.19×`** `llama.cpp`), **`19,614 tok/s`** at `k = 3, pp2048` (**`3.30×–3.55×`** `llama.cpp`), **`472.6 tok/s`** at `k = 1`, **`21,889 tok/s`** max-VRAM serving at `B = 512` (`30.27 / 31.42 GiB`), and flipping speculative decoding into a **`+10.3%` to `+31.7%` bit-exact single-weight speedup** (alongside **`277.4 tok/s`** single-user and **`9,718 tok/s`** max-VRAM at `B = 192` on `16 GiB` **RTX 5070 Ti**).

<div class="callout">
  <p><strong>100% Live-Measured Hardware Transparency (Sleek <code>v0.2.3</code>):</strong> Every <strong>RTX 5090</strong> (<code>32 GiB</code> GDDR7, <code>575 W</code>), <strong>RTX 5070 Ti</strong> (<code>16 GiB</code> GDDR7), <strong>NVIDIA B200</strong> (<code>178.4 GiB</code> HBM3e, <code>sm_100a</code>), <strong>NVIDIA B300 SXM6 AC</strong> (<code>267.7 GiB</code> HBM3e, <code>sm_103a</code>), and official <strong>NVIDIA vLLM</strong> parity result (<code>99.69%</code> BF16 / <code>99.77%</code> NVFP4 teacher-forced top-1) in this study is <strong>100% live-measured</strong> from committed JSON receipts in the standalone BSD-3-Clause <a href="https://github.com/ologan/dory2-4b"><code>ologan/dory2-4b</code></a> repo (<code>0</code> runtime <code>ptxas</code> calls, zero PyTorch, zero placeholders). Consumer Blackwell GeForce and server Blackwell Datacenter results are kept in strictly separate sections, charts, and tables.</p>
</div>

<nav class="callout" aria-label="Table of contents">
  <p><strong>Contents</strong></p>
  <ol>
    <li><a href="#why-dory2">Why Dory 2.0 is revolutionary &mdash; and the systems paradox it creates</a></li>
    <li><a href="#quality-proof">Parity proof: matching NVIDIA&rsquo;s official vLLM reference</a></li>
    <li><a href="#blackwell-geforce">Blackwell GeForce (Consumer): RTX 5090 vs. <code>llama.cpp</code> &amp; RTX 5070 Ti measured</a></li>
    <li><a href="#blackwell-datacenter">Blackwell Datacenter (Server): NVIDIA B200 &amp; NVIDIA B300 measured up to <code>68.8k tok/s</code></a></li>
    <li><a href="#under-the-hood">Under the hood: Dory 2.0 serving mechanics &amp; reproducing it yourself</a></li>
  </ol>
</nav>

---

## 1. Why Dory 2.0 Is Revolutionary — And the Systems Paradox It Creates {#why-dory2}

Instead of scaling parameter count or burning thousands of verbose chain-of-thought tokens, **Dory 2.0 4B** puts a **test-time compute dial** inside one fixed `3.26 GiB` NVFP4 checkpoint (`14I + 24R×k + 14O`): orbiting its shared `24`-layer recurrent core **`k ∈ {1, 2, 3, 4}` times** expands effective depth from `52` to `124` layers with zero extra weights. Across NVIDIA's official evals ([`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)), that silent latent refinement lets a `4B` model hold its own against much larger `9B`–`35B` open models on competition maths (`94.6` AIME25), coding (`65.5` SWE-bench Verified), and agentic reasoning — whilst emitting **`34%–44%` fewer output tokens** than a single pass. What a `4B` checkpoint primarily lacks relative to giant models is **raw parametric memory capacity**, a gap that can be bridged directly with **tool use and internet access**.

**The systems paradox** is that looping `52 → 124` layers per token breaks conventional inference engines: it multiplies micro-kernel dispatches by up to `2.4×` (stalling `llama.cpp` PR #32766 at `114.4–145.7 tok/s` on RTX 5090 at `k = 3`), breaks two-model speculative decoding (`−45%` to `−57%` slowdown on recurrent rollback), and inflates attention KV memory `2.5×` (`15` slots instead of `6`) unless the runtime natively supports single-`CUDAGraph` unrolling, single-weight `O(1)` rollback, and `last_loop` KV caching.

---

## 2. Parity Proof: Matching NVIDIA's Official vLLM Reference {#quality-proof}

NVIDIA has already published Dory 2.0's downstream reasoning benchmarks (AIME25, SWE-bench Verified, and GPQA). Our job here is simply to verify that Sleek's zero-PyTorch runtime (`SLEEK_DSL_BLOCK=torch`) reproduces **NVIDIA's official vLLM Dory 2.0 implementation** ([`fladhak/vllm@dory2-rebase-20261103`](https://github.com/fladhak/vllm/tree/dory2-rebase-20261103), PR [`vllm-project/vllm#69214`](https://github.com/vllm-project/vllm/pull/69214), commit `ff70447f`, `vllm 0.23.1rc1`, `torch 2.14.0+cu130`) identically — so all speed numbers below measure the exact same model.

On the same local RTX 5070 Ti (`sm_120a`), we ran five prompts (`math`, `code`, `prose`, and two competition-maths prompts up to `T = 244`) × `k ∈ {1, 2, 3, 4}` × `64` greedy tokens across **both** KV-cache modes (`per_loop` and `last_loop`, whose trajectories diverge strongly for `k ≥ 2`) plus sliding-window WikiText-103 perplexity (`2,044` tokens, `W = 512`), comparing Sleek directly against official NVIDIA vLLM on both official checkpoints ([`results_dory2_vllm_parity.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_vllm_parity.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Sleek vs. Official NVIDIA vLLM<br><span class="th-unit">RTX 5070 Ti &middot; <code>5</code> prompts &times; <code>k=1..4</code> &times; <code>64</code> tok</span></th>
      <th class="num">Teacher-Forced Top-1<br><span class="th-unit">exact next-token match</span></th>
      <th class="num">Free-Running Greedy<br><span class="th-unit">full <code>64/64</code> &middot; token %</span></th>
      <th class="num">Top-20 KL<br><span class="th-unit">nats &darr;</span></th>
      <th class="num">WikiText-103 PPL (<code>k=1 &rarr; 4</code>)<br><span class="th-unit">Sleek vs. vLLM (<code>|&Delta;|</code>)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>Sleek BF16 vs. vLLM BF16</strong><br><span class="cmp-note"><code>per_loop</code> + <code>last_loop</code> (<code>40</code> runs &middot; <code>2,560</code> tok)</span></td>
      <td class="num cell-good-3"><strong>99.69%</strong><br><span class="cmp-note"><code>2,552 / 2,560</code></span></td>
      <td class="num cell-good-3"><strong>32 / 40</strong><br><span class="cmp-note"><code>93.71%</code> (<code>59.6/64</code>)</span></td>
      <td class="num cell-good-3"><strong>0.000414</strong></td>
      <td class="num cell-good-3"><strong>9.839 &rarr; 9.180</strong><br><span class="cmp-note">vLLM <code>9.840 &rarr; 9.182</code> (<code>&le;0.017</code>)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Sleek NVFP4 W4A16 vs. vLLM NVFP4</strong><br><span class="cmp-note">Same ModelOpt checkpoint (<code>20</code> runs &middot; <code>1,280</code> tok)</span></td>
      <td class="num cell-good-3"><strong>99.77%</strong><br><span class="cmp-note"><code>1,277 / 1,280</code></span></td>
      <td class="num cell-good-3"><strong>17 / 20</strong><br><span class="cmp-note"><code>98.44%</code> (<code>60.7/64</code>)</span></td>
      <td class="num cell-good-3"><strong>0.000335</strong></td>
      <td class="num cell-good-3"><strong>9.839 &rarr; 9.164</strong><br><span class="cmp-note">vLLM <code>9.849 &rarr; 9.156</code> (<code>&le;0.010</code>)</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>Sleek NVFP4 TC vs. vLLM NVFP4</strong><br><span class="cmp-note">W4A4 TC prefill + W4A16 decode (<code>20</code> runs)</span></td>
      <td class="num cell-good-2"><strong>98.52%</strong><br><span class="cmp-note"><code>1,261 / 1,280</code></span></td>
      <td class="num cell-good-2">8 / 20<br><span class="cmp-note"><code>84.53%</code> (<code>49.4/64</code>)</span></td>
      <td class="num cell-good-2">0.003928</td>
      <td class="num cell-good-2">9.894 &rarr; 9.258<br><span class="cmp-note"><code>+0.04..+0.10</code> (W4A4 prefill)</span></td>
    </tr>
  </tbody>
</table>
</div>

- **Exact tie-level equivalence:** All `8` BF16 teacher-forced flips out of `2,560` steps — and all `3` NVFP4 W4A16 flips out of `1,280` steps — sit on exact BF16 ties (`0.000`) or `1`-ULP (`0.125`) margins, and Sleek tracks vLLM's distinct `per_loop` (`99.61%`) and `last_loop` (`99.77%`) trajectories independently.
- **Bit-exact graph capture & tokenisation:** Tokeniser and chat-template IDs match vLLM `100%` across every prompt and WikiText window, and every `v0.2.3` `(precision, k)` captured `CUDAGraph` across all four GPUs passes `logits_0bit_exact = true` against eager execution (including `100%` greedy-exact self-speculative decoding and exact variable-length batch parity).

---

## 3. Blackwell GeForce (Consumer): RTX 5090 vs. `llama.cpp` & RTX 5070 Ti Measured {#blackwell-geforce}

Consumer GDDR7 cards (`16–32 GiB`) and datacenter HBM3e accelerators (`178–268 GiB`) sit in completely different power, memory, and deployment classes, so we keep **Blackwell GeForce** strictly separate from **Blackwell Datacenter** in every chart and table.

### 3.1 Same-GPU RTX 5090 Head-to-Head: Sleek `v0.2.3` vs. SuperBolt `llama.cpp` PR #32766

To keep the external runtime comparison strictly **apples-to-apples on the exact same GPU (`RTX 5090`, `32 GiB`, `575 W`, `1.79 TB/s`)**, the table below pairs SuperBolt Labs' published [`llama.cpp` PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766) RTX 5090 benchmarks ([`superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF`](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF)) directly against our live-measured Sleek `v0.2.3` RTX 5090 receipts ([`opt`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_opt_v023.json) &amp; [`pp2048`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pp2048_v023.json)), summarising the exact `B = 1` decode and `pp2048` prefill operating points plotted at the top of this report:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>RTX 5090 Engine &amp; Format<br><span class="th-unit">Same-GPU <code>32 GiB</code> &middot; <code>575 W</code> &middot; <code>k=3</code></span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num">Decode <code>k=3</code> (Native)<br><span class="th-unit">tok/s &uarr;</span></th>
      <th class="num">Decode (Speculative)<br><span class="th-unit">tok/s &middot; vs. native</span></th>
      <th class="num">Prefill <code>pp2048</code><br><span class="th-unit">tok/s &uarr;</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>Sleek <code>v0.2.3</code> &middot; NVFP4 (Measured)</strong><br><span class="cmp-note">ModelOpt &middot; <code>0</code> ptxas &middot; <code>0</code> PyTorch</span></td>
      <td class="num cell-good-2">3.26</td>
      <td class="num cell-good-3"><strong>250.5</strong><br><span class="cmp-note"><code>1.72&times;&ndash;2.19&times;</code> (<code>+72%&ndash;119%</code>)</span></td>
      <td class="num cell-good-3"><strong>214.6</strong><br><span class="cmp-note"><code>k=1&rarr;3</code> E2E (<code>+10.3%</code> vs. pure &middot; exact)</span></td>
      <td class="num cell-good-3"><strong>19,614</strong> <span class="cmp-note">(TC &middot; <code>3.30&times;&ndash;3.55&times;</code>)</span><br><span class="cmp-note">W4A16: <strong>9,759</strong> &middot; BF16: <strong>8,811</strong></span></td>
    </tr>
    <tr>
      <td class="nowrap"><code>llama.cpp</code> &middot; <strong>SB-IQ4_XS</strong><br><span class="cmp-note">SuperBolt PR #32766 (RTX 5090)</span></td>
      <td class="num">2.52</td>
      <td class="num">145.7</td>
      <td class="num cell-warn-2">74.1<br><span class="cmp-note"><code>0.51&times;</code> (&minus;49%)</span></td>
      <td class="num">5,939</td>
    </tr>
    <tr>
      <td class="nowrap"><code>llama.cpp</code> &middot; <strong>SB-Q4_K_XL</strong><br><span class="cmp-note">SuperBolt PR #32766 (RTX 5090)</span></td>
      <td class="num">2.81</td>
      <td class="num">136.3</td>
      <td class="num cell-bad-1">60.1<br><span class="cmp-note"><code>0.44&times;</code> (&minus;56%)</span></td>
      <td class="num">5,661</td>
    </tr>
    <tr>
      <td class="nowrap"><code>llama.cpp</code> &middot; <strong>SB-Q5_K_XL</strong><br><span class="cmp-note">SuperBolt PR #32766 (RTX 5090)</span></td>
      <td class="num">3.11</td>
      <td class="num">130.5</td>
      <td class="num cell-bad-1">55.5<br><span class="cmp-note"><code>0.43&times;</code> (&minus;57%)</span></td>
      <td class="num">5,681</td>
    </tr>
    <tr>
      <td class="nowrap"><code>llama.cpp</code> &middot; <strong>SB-Q6_K_XL</strong><br><span class="cmp-note">SuperBolt PR #32766 (RTX 5090)</span></td>
      <td class="num">3.42</td>
      <td class="num">124.1</td>
      <td class="num cell-bad-1">56.8<br><span class="cmp-note"><code>0.46&times;</code> (&minus;54%)</span></td>
      <td class="num">5,526</td>
    </tr>
    <tr>
      <td class="nowrap"><code>llama.cpp</code> &middot; <strong>SB-Q8_0</strong><br><span class="cmp-note">SuperBolt PR #32766 (RTX 5090)</span></td>
      <td class="num">4.09</td>
      <td class="num">114.4</td>
      <td class="num cell-warn-2">62.9<br><span class="cmp-note"><code>0.55&times;</code> (&minus;45%)</span></td>
      <td class="num">5,863</td>
    </tr>
  </tbody>
</table>
</div>

Notice three structural contrasts live-measured on RTX 5090 (`575 W`):
1. **Launch-wall elimination in native `k = 3` decode:** Capturing all `636` kernels of `k = 3` (`100` effective layers) into a single PDL `CUDAGraph` with `60 MiB` L2 hot-slab pinning delivers **`250.5 tok/s`** (`3.99 ms/tok`) using NVIDIA's official `3.26 GiB` NVFP4+MXFP8 checkpoint — **`1.72×–2.19×` faster** (`+72%–119%`) than `llama.cpp` across `SB-IQ4_XS` through `SB-Q8_0`.
2. **Native Blackwell W4A4 Tensor Cores in `pp2048` prefill:** Dispatching `OMMA.SF` / `QMMA.SF` block-scaled Tensor Cores with M-adaptive projection thresholds pushes `k = 3, pp2048` prefill to **`19,614 tok/s`** (`104.4 ms` TTFT) — **`3.30×–3.55×` faster** than `llama.cpp` (`5,526–5,939 tok/s`, `345–371 ms`), whilst even weight-only `W4A16` (`9,759 tok/s`) and `BF16` (`8,811 tok/s`) stay `1.48×–1.77×` ahead.
3. **Speculative decoding flips sign:** Where two-model speculative decoding in `llama.cpp` PR #32766 loses `45%–57%` of native throughput on recurrent rollback (`55.5–74.1 tok/s`), Sleek's single-weight `O(1)` 2-slab self-speculative loop delivers net end-to-end speedups (`214.6 tok/s`, `+10.3%` at `k = 1 → 3`, **`2.90×–3.87×`** `llama.cpp` speculative; `+25.0%` at `k = 1 → 4` NVFP4; `+31.7%` BF16 on RTX 5090, and `+9.1%–34.3%` on RTX 5070 Ti) with 100% greedy-exact output.

### 3.2 Single-User Decode & Graphed Prefill on GeForce

Across consumer GDDR7, `B = 1` decode is strictly weight-bandwidth-bound, so compressing weights `2.35×` (`7.67 → 3.26 GiB`) delivers **`2.21×–2.28×`** higher single-user speed on RTX 5090 (`472.6 tok/s` at `k = 1`, `250.5 tok/s` at `k = 3`, `202.8 tok/s` at `k = 4`) and **`2.40×–2.51×`** on RTX 5070 Ti (`277.4`, `148.2`, `117.5 tok/s`), whilst capturing causal prefill into a zero-alloc `CUDAGraph` cuts short-prompt (`T = 6`) prefill latency **`11×–16×`** (`40.8 → 3.66 ms` on RTX 5090 `k = 1`; `86.9 → 5.63 ms` on RTX 5070 Ti `k = 1`) with `logits_0bit_exact = true`:

<div class="bench-panel bench-panel-wide" aria-label="Grouped bar chart for Dory 2.0 4B single-user decode throughput live-measured on Blackwell GeForce RTX 5070 Ti and RTX 5090">
  <div class="diagram-card" role="img" aria-label="Grouped bar chart comparing NVFP4 and BF16 single-user native decode throughput live-measured on Blackwell GeForce with Sleek v0.2.3: RTX 5070 Ti at k=1 (277.4 vs 110.3 tok/s, 2.51x), k=3 (148.2 vs 60.0 tok/s, 2.47x), and k=4 (117.5 vs 48.9 tok/s, 2.40x), alongside RTX 5090 at k=1 (472.6 vs 207.7 tok/s, 2.28x), k=3 (250.5 vs 113.0 tok/s, 2.22x), and k=4 (202.8 vs 92.0 tok/s, 2.21x)">
    <svg viewBox="0 0 920 400" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="134.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell GeForce (Consumer) Single-User Decode: RTX 5070 Ti &amp; RTX 5090</text>
      <text x="134.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.3">CONSUMER GDDR7 · BOTH RTX 5070 Ti (16 GiB) &amp; RTX 5090 (32 GiB) LIVE-MEASURED · SLEEK v0.2.3</text>
      <rect x="134.0" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="150.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">NVFP4 + MXFP8 (3.26 GiB)</text>
      <rect x="304.0" y="57.5" width="11" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="320.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">BF16 (7.67 GiB)</text>
      <rect x="134.0" y="82.0" width="744.0" height="272.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="134.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="258.0" y1="82.0" x2="258.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="258.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="382.0" y1="82.0" x2="382.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="382.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="506.0" y1="82.0" x2="506.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="506.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="630.0" y1="82.0" x2="630.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="630.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">400</text>
      <line x1="754.0" y1="82.0" x2="754.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="754.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <line x1="878.0" y1="82.0" x2="878.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="878.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">600</text>
      <text x="870.0" y="346.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Single-CUDAGraph PDL decode · 60 MiB L2 persist on RTX 5090 · 0 ptxas</text>
      <text x="126.0" y="107.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=1</text>
      <rect x="134.0" y="89.5" width="344.0" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="483.0" y="99.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">277.4 tok/s (2.51×)</text>
      <rect x="134.0" y="105.5" width="136.8" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="275.8" y="115.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">110.3 tok/s</text>
      <text x="126.0" y="152.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=3</text>
      <rect x="134.0" y="134.8" width="183.7" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="322.7" y="144.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">148.2 tok/s (2.47×)</text>
      <rect x="134.0" y="150.8" width="74.4" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="213.4" y="160.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">60.0 tok/s</text>
      <text x="126.0" y="198.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=4</text>
      <rect x="134.0" y="180.2" width="145.7" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="284.7" y="190.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">117.5 tok/s (2.40×)</text>
      <rect x="134.0" y="196.2" width="60.7" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="199.7" y="206.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">48.9 tok/s</text>
      <line x1="134.0" y1="218.0" x2="878.0" y2="218.0" stroke="var(--color-border-strong)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="126.0" y="243.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 k=1</text>
      <rect x="134.0" y="225.5" width="586.1" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="725.1" y="235.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">472.6 tok/s (2.28×)</text>
      <rect x="134.0" y="241.5" width="257.6" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="396.6" y="251.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">207.7 tok/s</text>
      <text x="126.0" y="288.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 k=3</text>
      <rect x="134.0" y="270.8" width="310.7" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="449.7" y="280.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">250.5 tok/s (2.22×)</text>
      <rect x="134.0" y="286.8" width="140.1" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="279.1" y="296.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">113.0 tok/s</text>
      <text x="126.0" y="334.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 k=4</text>
      <rect x="134.0" y="316.2" width="251.5" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="390.5" y="326.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">202.8 tok/s (2.21×)</text>
      <rect x="134.0" y="332.2" width="114.0" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="253.0" y="342.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">92.0 tok/s</text>
      <text x="506.0" y="387.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Throughput (tok/s, higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>GeForce roofline (both cards live-measured on Sleek <code>v0.2.3</code>):</strong> <strong>RTX 5070 Ti</strong> (<code>~896 GB/s</code> GDDR7, <code>16 GiB</code>; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5070ti_opt_v023.json"><code>5070 Ti opt receipt</code></a>) vs. <strong>RTX 5090</strong> (<code>1.79 TB/s</code> GDDR7, <code>32 GiB</code>, <code>575 W</code>, <code>60 MiB</code> persisting L2; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_opt_v023.json"><code>5090 opt receipt</code></a>). RTX 5090 scales <code>1.69&times;&ndash;1.73&times;</code> above RTX 5070 Ti in NVFP4 single-user decode and <code>1.88&times;</code> in BF16, tracking GDDR7 memory bandwidth cleanly.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>GeForce &amp; Precision<br><span class="th-unit">Consumer GDDR7 &middot; <code>v0.2.3</code></span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num"><code>k=1</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=3</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=4</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>T=6</code> Prefill<br><span class="th-unit"><code>k1</code>/<code>k4</code> ms</span></th>
      <th class="num"><code>pp2048</code> Prefill<br><span class="th-unit"><code>k1</code> / <code>k3</code> / <code>k4</code> tok/s</span></th>
      <th>Parity &amp; Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; NVFP4</strong><br><span class="cmp-note"><code>32 GiB</code> &middot; <code>575 W</code></span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-3"><strong>472.6</strong><br><span class="cmp-note">2.12 ms</span></td>
      <td class="num cell-good-3"><strong>250.5</strong><br><span class="cmp-note">3.99 ms</span></td>
      <td class="num cell-good-3"><strong>202.8</strong><br><span class="cmp-note">4.93 ms</span></td>
      <td class="num cell-good-3"><strong>3.7 / 8.7</strong></td>
      <td class="num cell-good-3"><strong>38.9k / 19.6k / 15.7k</strong><br><span class="cmp-note">NVFP4 TC (W4A16: 19.0k/9.8k/7.8k)</span></td>
      <td class="nowrap cell-good-3"><code>0-bit</code> graph exact<br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; BF16</strong><br><span class="cmp-note"><code>32 GiB</code> &middot; <code>575 W</code></span></td>
      <td class="num">7.67</td>
      <td class="num cell-good-1">207.7<br><span class="cmp-note">4.81 ms</span></td>
      <td class="num cell-good-1">113.0<br><span class="cmp-note">8.85 ms</span></td>
      <td class="num cell-good-1">92.0<br><span class="cmp-note">10.87 ms</span></td>
      <td class="num">6.3 / 14.5</td>
      <td class="num">17.3k / 8.8k / 7.1k<br><span class="cmp-note">119 / 232 / 289 ms</span></td>
      <td class="nowrap cell-good-2"><code>0-bit</code> graph exact<br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; NVFP4</strong><br><span class="cmp-note"><code>16 GiB</code> (measured)</span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-2"><strong>277.4</strong><br><span class="cmp-note">3.61 ms</span></td>
      <td class="num cell-good-2"><strong>148.2</strong><br><span class="cmp-note">6.75 ms</span></td>
      <td class="num cell-good-2"><strong>117.5</strong><br><span class="cmp-note">8.51 ms</span></td>
      <td class="num cell-good-2"><strong>5.6 / 13.2</strong></td>
      <td class="num cell-good-2"><strong>21.8k / 10.9k / 8.8k</strong><br><span class="cmp-note">NVFP4 TC (W4A16: 9.2k/4.8k/3.8k)</span></td>
      <td class="nowrap cell-good-2"><code>99.77%</code> vLLM<br><span class="cmp-note"><code>0-bit</code> graph exact</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; BF16</strong><br><span class="cmp-note"><code>16 GiB</code> (measured)</span></td>
      <td class="num">7.67</td>
      <td class="num">110.3<br><span class="cmp-note">9.07 ms</span></td>
      <td class="num">60.0<br><span class="cmp-note">16.67 ms</span></td>
      <td class="num">48.9<br><span class="cmp-note">20.43 ms</span></td>
      <td class="num">10.2 / 23.0</td>
      <td class="num">8.3k / 4.3k / 3.4k<br><span class="cmp-note">247 / 478 / 597 ms</span></td>
      <td class="nowrap cell-good-1"><code>99.69%</code> vLLM<br><span class="cmp-note"><code>0-bit</code> graph exact</span></td>
    </tr>
  </tbody>
</table>
</div>

### 3.3 GeForce Multi-Sequence Serving Pareto (RTX 5090 `B = 1..512` & RTX 5070 Ti `B = 1..192` Measured)

Sweeping lockstep multi-sequence `CUDAGraph` decode (`kv_cache_mode="last_loop"`, `gdp_state_mode="per_loop"`, `max_seq=256`, exact variable-length `B = 4` & `B = 16` token parity vs. `B = 1`) up to full GPU VRAM shows **ModelOpt NVFP4 strictly dominating BF16 across the entire GeForce frontier on both cards**. On **RTX 5090 (`31.42 GiB` usable)**, activating native `OMMA.SF` / `QMMA.SF` W4A4 Tensor Cores at `B ≥ 64` pushes `NVFP4 TC` to **`21,889 tok/s`** at `k = 1` (`42.8 u_tok/s`), **`11,334 tok/s`** at `k = 3`, and **`9,133 tok/s`** at `k = 4` (`B = 512`, `30.27 GiB = 96.3%` VRAM) — **`+71.2%`** faster than weight-only `NVFP4 W4A16` (`12,785 tok/s` at `B = 512`, peaking at `13,400 tok/s` at `B = 448`) and **`+75.1%`** faster than `BF16` at max VRAM (`12,503 tok/s` at `B = 416`), whilst fitting `1.23×` more concurrent sequences. On **RTX 5070 Ti (`15.53 GiB` usable)**, engaging the same native `OMMA.SF` W4A4 Tensor Cores in `v0.2.3` lifts max-VRAM serving to **`9,718 tok/s`** (`k = 1`), **`5,011 tok/s`** (`k = 3`), and **`4,043 tok/s`** (`k = 4`) at `B = 192` (`14.44 GiB = 93.0%` VRAM) — **`+76.6%`** over `W4A16` (`5,504 tok/s`) and **`2.04×`** over `BF16` max (`4,757 tok/s` at `B = 96`), whilst doubling maximum concurrency:

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell RTX 5090 interactivity versus aggregate throughput Pareto curve">
  <div class="diagram-card" role="img" aria-label="Interactivity versus aggregate throughput Pareto chart live-measured on Blackwell RTX 5090 with Sleek v0.2.3: NVFP4 TC k=1 scales from 455 tok/s/user at B=1 to 21,889 aggregate tok/s at B=512 (30.27 of 31.42 GiB VRAM), beating NVFP4 W4A16 (13,400 peak, 12,785 at B=512) and BF16 (max 12,503 tok/s at B=416) by 75 percent">
    <svg viewBox="0 0 920 430" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell GeForce Serving Pareto: RTX 5090 (Measured)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">DORY 2.0 4B · 32 GiB GDDR7 (31.42 GiB USABLE · 575 W) · B=1..512 NVFP4 TC · B=1..416 BF16 · SLEEK v0.2.3</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <polygon points="89.0,55.1 92.9,59.0 89.0,62.9 85.1,59.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 · NVFP4 TC k=4 (B=1..512, max 9,133 tok/s)</text>
      <line x1="476.0" y1="59.0" x2="498.0" y2="59.0" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <rect x="484.1" y="56.1" width="5.7" height="5.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 · BF16 k=1 (B=1..416, max 12,503 tok/s)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="4 3"/>
      <polygon points="89.0,72.1 92.9,79.3 85.1,79.3" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 · NVFP4 W4A16 k=1 (B=1..512, max 13,400 tok/s)</text>
      <line x1="476.0" y1="76.0" x2="498.0" y2="76.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <polygon points="487.0,72.1 490.9,76.0 487.0,79.9 483.1,76.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 · NVFP4 TC k=1 (B=1..512, max 21,889 tok/s)</text>
      <rect x="78.0" y="96.0" width="814.0" height="278.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="377.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="318.4" x2="892.0" y2="318.4" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="321.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5,000</text>
      <line x1="78.0" y1="262.8" x2="892.0" y2="262.8" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="266.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">10k</text>
      <line x1="78.0" y1="207.2" x2="892.0" y2="207.2" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="210.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">15k</text>
      <line x1="78.0" y1="151.6" x2="892.0" y2="151.6" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="154.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <text x="70.0" y="99.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">25k</text>
      <text x="78.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">15</text>
      <line x1="187.0" y1="96.0" x2="187.0" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="187.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">25</text>
      <line x1="335.0" y1="96.0" x2="335.0" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="335.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="482.9" y1="96.0" x2="482.9" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="482.9" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="569.4" y1="96.0" x2="569.4" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="569.4" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="630.8" y1="96.0" x2="630.8" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="630.8" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="717.4" y1="96.0" x2="717.4" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="717.4" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="826.4" y1="96.0" x2="826.4" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="826.4" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <text x="485.0" y="418.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="235.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 235.0)">Aggregate Throughput (tok/s total · higher ↑)</text>
      <text x="884.0" y="111.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">RTX 5090 · 30.27 / 31.42 GiB (96.3%) · Sleek v0.2.3</text>
      <polyline points="625.1,371.8 583.2,366.9 518.8,363.5 496.2,355.1 460.9,341.9 418.4,321.4 379.4,308.3 345.6,299.2 282.5,290.5 241.7,282.0 199.1,279.8 171.1,274.9 148.8,277.3 136.9,275.5 130.6,275.0 125.7,273.9 115.0,272.4" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="625.1,367.3 629.6,371.8 625.1,376.3 620.6,371.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="583.2,362.4 587.7,366.9 583.2,371.4 578.7,366.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="518.8,359.0 523.3,363.5 518.8,368.0 514.3,363.5" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="496.2,350.6 500.7,355.1 496.2,359.6 491.7,355.1" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="460.9,337.4 465.4,341.9 460.9,346.4 456.4,341.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="418.4,316.9 422.9,321.4 418.4,325.9 413.9,321.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="426.4" y="324.4" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">k=4 B=64</text>
      <polygon points="379.4,303.8 383.9,308.3 379.4,312.8 374.9,308.3" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="345.6,294.7 350.1,299.2 345.6,303.7 341.1,299.2" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="282.5,286.0 287.0,290.5 282.5,295.0 278.0,290.5" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="241.7,277.5 246.2,282.0 241.7,286.5 237.2,282.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="199.1,275.3 203.6,279.8 199.1,284.3 194.6,279.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="171.1,270.4 175.6,274.9 171.1,279.4 166.6,274.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="148.8,272.8 153.3,277.3 148.8,281.8 144.3,277.3" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="136.9,271.0 141.4,275.5 136.9,280.0 132.4,275.5" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="130.6,270.5 135.1,275.0 130.6,279.5 126.1,275.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="125.7,269.4 130.2,273.9 125.7,278.4 121.2,273.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="115.0,267.9 119.5,272.4 115.0,276.9 110.5,272.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="115.0" y="262.4" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">k=4 B=512 (9.1k)</text>
      <polyline points="635.6,371.7 622.5,365.4 598.2,358.7 571.2,347.1 549.7,325.3 515.5,291.1 469.7,273.6 438.8,258.3 368.5,249.1 310.1,247.3 280.7,236.0 238.9,237.9 226.4,235.0" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="632.2" y="368.4" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="645.6" y="361.7" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">BF16 B=1 (205)</text>
      <rect x="619.2" y="362.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="594.9" y="355.4" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="567.9" y="343.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="546.3" y="322.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="512.2" y="287.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="466.4" y="270.3" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="435.4" y="254.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="365.2" y="245.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="306.8" y="244.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="277.3" y="232.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="235.6" y="234.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="223.0" y="231.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="218.4" y="226.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">BF16 B=416 (12.5k)</text>
      <polyline points="806.4,368.9 763.8,357.4 709.1,348.3 680.0,329.2 645.7,297.7 564.5,269.7 472.6,272.3 448.9,252.7 380.1,242.1 319.1,241.9 288.7,230.8 246.1,233.2 233.0,230.6 225.3,225.0 195.7,239.6 192.7,236.9 186.8,231.8" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="4 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="806.4,364.4 810.9,372.8 801.9,372.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="763.8,352.9 768.3,361.2 759.3,361.2" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="709.1,343.8 713.6,352.2 704.6,352.2" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="680.0,324.7 684.5,333.0 675.5,333.0" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="645.7,293.2 650.2,301.5 641.2,301.5" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="564.5,265.2 569.0,273.5 560.0,273.5" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="472.6,267.8 477.1,276.1 468.1,276.1" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="448.9,248.2 453.4,256.5 444.4,256.5" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="380.1,237.6 384.6,245.9 375.6,245.9" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="319.1,237.4 323.6,245.7 314.6,245.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="288.7,226.3 293.2,234.6 284.2,234.6" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="246.1,228.7 250.6,237.0 241.6,237.0" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="233.0,226.1 237.5,234.4 228.5,234.4" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="225.3,220.5 229.8,228.8 220.8,228.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="195.7,235.1 200.2,243.5 191.2,243.5" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="192.7,232.4 197.2,240.7 188.2,240.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="186.8,227.3 191.3,235.7 182.3,235.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="178.8" y="243.8" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">W4A16 (13.4k)</text>
      <polyline points="806.4,368.9 766.3,357.2 703.6,349.0 679.5,329.3 645.0,297.9 606.7,246.9 568.3,214.7 534.5,192.7 469.7,173.3 429.2,152.6 385.3,148.7 357.5,136.8 334.5,143.2 323.2,138.3 316.8,137.1 312.0,134.3 301.5,130.6" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="806.4,364.4 810.9,368.9 806.4,373.4 801.9,368.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="806.4" y="354.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=1 (455)</text>
      <polygon points="766.3,352.7 770.8,357.2 766.3,361.7 761.8,357.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="703.6,344.5 708.1,349.0 703.6,353.5 699.1,349.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="679.5,324.8 684.0,329.3 679.5,333.8 675.0,329.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="645.0,293.4 649.5,297.9 645.0,302.4 640.5,297.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="654.0" y="294.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=32</text>
      <polygon points="606.7,242.4 611.2,246.9 606.7,251.4 602.2,246.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="615.7" y="240.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64 (TC 11.4k)</text>
      <polygon points="568.3,210.2 572.8,214.7 568.3,219.2 563.8,214.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="534.5,188.2 539.0,192.7 534.5,197.2 530.0,192.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="543.5" y="184.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=128 (16.3k)</text>
      <polygon points="469.7,168.8 474.2,173.3 469.7,177.8 465.2,173.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="429.2,148.1 433.7,152.6 429.2,157.1 424.7,152.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="438.2" y="144.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=256 (19.9k)</text>
      <polygon points="385.3,144.2 389.8,148.7 385.3,153.2 380.8,148.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="357.5,132.3 362.0,136.8 357.5,141.3 353.0,136.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="334.5,138.7 339.0,143.2 334.5,147.7 330.0,143.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="323.2,133.8 327.7,138.3 323.2,142.8 318.7,138.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="316.8,132.6 321.3,137.1 316.8,141.6 312.3,137.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="312.0,129.8 316.5,134.3 312.0,138.8 307.5,134.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="301.5,126.1 306.0,130.6 301.5,135.1 297.0,130.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="301.5" y="120.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=512 (21.9k)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>RTX 5090 serving Pareto (<code>32 GiB</code> GDDR7 &middot; <code>575 W</code>, <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pareto_v023.json"><code>results_dory2_rtx5090_pareto_v023.json</code></a>):</strong> Compressing weights from <code>7.67 &rarr; 3.26 GiB</code> expands max concurrency from <code>B=416</code> (<code>BF16</code>) to <code>B=512</code> (<code>30.27 / 31.42 GiB = 96.3%</code> VRAM). Activating native <code>OMMA.SF</code> W4A4 Tensor Cores at <code>B&ge;64</code> lifts <code>NVFP4 TC</code> to <strong><code>21,889 tok/s</code></strong> (<code>k=1</code>) and <strong><code>9,133 tok/s</code></strong> (<code>k=4</code>) &mdash; <code>+71.2%</code> over <code>W4A16</code> at <code>B=512</code> and <code>+75.1%</code> over <code>BF16</code> max.</p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell RTX 5070 Ti interactivity versus aggregate throughput Pareto curve">
  <div class="diagram-card" role="img" aria-label="Interactivity versus aggregate throughput Pareto chart live-measured on Blackwell RTX 5070 Ti with Sleek v0.2.3: NVFP4 TC k=1 scales from 262 tok/s/user at B=1 to 9,718 aggregate tok/s at B=192 (14.44 of 15.53 GiB VRAM), doubling BF16 concurrency (B=96, 4,757 tok/s) and throughput (2.04x)">
    <svg viewBox="0 0 920 430" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell GeForce Serving Pareto: RTX 5070 Ti (Measured)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">DORY 2.0 4B · 16 GiB GDDR7 (15.53 GiB USABLE) · B=1..192 NVFP4 TC · B=1..96 BF16 · SLEEK v0.2.3</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="89.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · NVFP4 TC k=4 (B=1..192, max 4,043 tok/s)</text>
      <line x1="476.0" y1="59.0" x2="498.0" y2="59.0" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <rect x="484.1" y="56.1" width="5.7" height="5.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · BF16 k=1 (B=1..96, max 4,757 tok/s)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="4 3"/>
      <polygon points="89.0,72.1 92.9,79.3 85.1,79.3" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · NVFP4 W4A16 k=1 (B=1..192, max 5,720 tok/s)</text>
      <line x1="476.0" y1="76.0" x2="498.0" y2="76.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <circle cx="487.0" cy="76.0" r="3.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · NVFP4 TC k=1 (B=1..192, max 9,718 tok/s)</text>
      <rect x="78.0" y="96.0" width="814.0" height="278.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="377.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="327.7" x2="892.0" y2="327.7" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="330.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">2,000</text>
      <line x1="78.0" y1="281.3" x2="892.0" y2="281.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="284.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">4,000</text>
      <line x1="78.0" y1="235.0" x2="892.0" y2="235.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="238.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">6,000</text>
      <line x1="78.0" y1="188.7" x2="892.0" y2="188.7" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="191.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">8,000</text>
      <line x1="78.0" y1="142.3" x2="892.0" y2="142.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="145.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">10k</text>
      <text x="70.0" y="99.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">12k</text>
      <text x="78.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10</text>
      <line x1="231.0" y1="96.0" x2="231.0" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="231.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20</text>
      <line x1="320.4" y1="96.0" x2="320.4" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="320.4" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">30</text>
      <line x1="433.1" y1="96.0" x2="433.1" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="433.1" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="586.1" y1="96.0" x2="586.1" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="586.1" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="675.6" y1="96.0" x2="675.6" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="675.6" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="739.0" y1="96.0" x2="739.0" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="739.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="828.5" y1="96.0" x2="828.5" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="828.5" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <text x="485.0" y="418.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="235.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 235.0)">Aggregate Throughput (tok/s total · higher ↑)</text>
      <text x="884.0" y="111.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">RTX 5070 Ti · 14.44 / 15.53 GiB (93.0%) · Sleek v0.2.3</text>
      <polyline points="627.0,371.2 564.1,365.6 513.3,360.7 503.5,348.5 451.3,333.7 409.5,307.4 357.5,295.1 320.5,285.0 242.3,280.3" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="627.0" cy="371.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="637.0" y="373.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">k=4 B=1 (120)</text>
      <circle cx="564.1" cy="365.6" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="513.3" cy="360.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="503.5" cy="348.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="451.3" cy="333.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="409.5" cy="307.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="417.5" y="301.4" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64</text>
      <circle cx="357.5" cy="295.1" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="320.5" cy="285.0" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="242.3" cy="280.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="234.3" y="271.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=192 (4.04k)</text>
      <polyline points="592.7,371.6 590.8,364.5 579.5,356.0 559.2,341.2 542.7,313.1 489.6,278.2 431.1,263.8" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="589.4" y="368.3" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="600.7" y="361.6" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">BF16 B=1 (103)</text>
      <rect x="587.5" y="361.2" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="576.2" y="352.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="555.8" y="337.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="539.3" y="309.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="486.3" y="274.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="427.8" y="260.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="423.1" y="275.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">BF16 B=96 (4.76k)</text>
      <polyline points="798.7,367.9 751.9,354.4 696.7,343.4 691.7,314.2 636.3,280.9 537.1,255.2 430.9,263.9 408.4,241.5 310.4,246.5" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="4 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="798.7,363.4 803.2,371.8 794.2,371.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="751.9,349.9 756.4,358.2 747.4,358.2" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="696.7,338.9 701.2,347.2 692.2,347.2" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="691.7,309.7 696.2,318.0 687.2,318.0" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="636.3,276.4 640.8,284.7 631.8,284.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="537.1,250.7 541.6,259.1 532.6,259.1" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="430.9,259.4 435.4,267.8 426.4,267.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="408.4,237.0 412.9,245.3 403.9,245.3" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="310.4,242.0 314.9,250.3 305.9,250.3" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="302.4" y="258.5" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">W4A16 (5.72k)</text>
      <polyline points="798.7,367.9 751.9,354.4 696.7,343.4 691.7,314.2 636.3,280.9 602.7,214.1 547.8,187.0 514.8,159.3 435.9,148.9" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="798.7" cy="367.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="798.7" y="354.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=1 (262)</text>
      <circle cx="751.9" cy="354.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="696.7" cy="343.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="691.7" cy="314.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="636.3" cy="280.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="602.7" cy="214.1" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="611.7" y="210.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64 (TC 6.90k)</text>
      <circle cx="547.8" cy="187.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="514.8" cy="159.3" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="522.8" y="151.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=128 (9.27k)</text>
      <circle cx="435.9" cy="148.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="435.9" y="138.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=192 (9.72k)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>RTX 5070 Ti serving Pareto (<code>16 GiB</code> GDDR7, <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5070ti_pareto_v023.json"><code>results_dory2_rtx5070ti_pareto_v023.json</code></a>):</strong> Plotted on its own dedicated linear scale (<code>0&ndash;12k tok/s</code>), <code>NVFP4 TC</code> doubles maximum concurrency from <code>B=96</code> (<code>BF16</code>, <code>4,757 tok/s</code>) to <code>B=192</code> (<code>14.44 / 15.53 GiB = 93.0%</code> VRAM) and reaches <strong><code>9,718 tok/s</code></strong> (<code>k=1</code>, <code>2.04&times;</code> BF16, <code>+76.6%</code> over <code>W4A16</code> at <code>5,504 tok/s</code>) and <strong><code>4,043 tok/s</code></strong> (<code>k=4</code>). (The multi-sequence batched graph plots <code>262.1 tok/s</code> at <code>B=1, k=1</code>; the dedicated single-user fast path in Section 3.2 measures <code>277.4 tok/s</code>.)</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>RTX 5090 Batch<br><span class="th-unit"><code>31.42 GiB</code> GDDR7 &middot; <code>575 W</code></span></th>
      <th class="num">NVFP4 TC <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 W4A16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 TC <code>k=3</code> / <code>k=4</code><br><span class="th-unit">agg tok/s</span></th>
      <th class="num">Driver VRAM<br><span class="th-unit">TC / BF16 GiB</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>B = 1</code></strong></td>
      <td class="num cell-good-3"><strong>455.3</strong> &middot; 455</td>
      <td class="num">455.3 &middot; 455</td>
      <td class="num">204.5 &middot; 205</td>
      <td class="num cell-good-3"><strong>241</strong> / <strong>195</strong></td>
      <td class="num">4.08 / 8.30</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 16</code></strong></td>
      <td class="num cell-good-2"><strong>251.2</strong> &middot; 4,019</td>
      <td class="num">251.8 &middot; 4,029</td>
      <td class="num">151.3 &middot; 2,420</td>
      <td class="num cell-good-2"><strong>2,108</strong> / <strong>1,703</strong></td>
      <td class="num">4.96 / 9.21</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 32</code></strong></td>
      <td class="num cell-good-2"><strong>213.8</strong> &middot; 6,840</td>
      <td class="num">214.4 &middot; 6,861</td>
      <td class="num">136.7 &middot; 4,376</td>
      <td class="num cell-good-2"><strong>3,575</strong> / <strong>2,887</strong></td>
      <td class="num">5.77 / 9.99</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 64</code></strong> <span class="cmp-note">TC knee</span></td>
      <td class="num cell-good-3"><strong>178.6</strong> &middot; <strong>11,431</strong></td>
      <td class="num">146.6 &middot; 9,379</td>
      <td class="num">116.5 &middot; 7,457</td>
      <td class="num cell-good-3"><strong>5,883</strong> / <strong>4,730</strong></td>
      <td class="num">7.39 / 11.61</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 128</code></strong></td>
      <td class="num cell-good-3"><strong>127.4</strong> &middot; <strong>16,303</strong></td>
      <td class="num">85.3 &middot; 10,913</td>
      <td class="num">81.3 &middot; 10,408</td>
      <td class="num cell-good-3"><strong>8,367</strong> / <strong>6,727</strong></td>
      <td class="num">10.68 / 14.89</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 256</code></strong></td>
      <td class="num cell-good-3"><strong>77.8</strong> &middot; <strong>19,906</strong></td>
      <td class="num">46.4 &middot; 11,882</td>
      <td class="num">44.5 &middot; 11,393</td>
      <td class="num cell-good-3"><strong>10,271</strong> / <strong>8,270</strong></td>
      <td class="num">17.21 / 21.43</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 384</code></strong></td>
      <td class="num cell-good-3"><strong>55.6</strong> &middot; <strong>21,334</strong></td>
      <td class="num">33.0 &middot; 12,666</td>
      <td class="num">31.9 &middot; 12,242</td>
      <td class="num cell-good-3"><strong>11,053</strong> / <strong>8,910</strong></td>
      <td class="num">23.74 / 27.99</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 416</code></strong> <span class="cmp-note">BF16 max</span></td>
      <td class="num cell-good-3"><strong>49.9</strong> &middot; <strong>20,756</strong></td>
      <td class="num">31.0 &middot; 12,899</td>
      <td class="num cell-good-1">30.1 &middot; <strong>12,503</strong></td>
      <td class="num cell-good-3"><strong>10,780</strong> / <strong>8,693</strong></td>
      <td class="num">25.39 / <strong>29.61</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 512</code></strong> <span class="cmp-note">NVFP4 max</span></td>
      <td class="num cell-good-3"><strong>42.8</strong> &middot; <strong>21,889</strong></td>
      <td class="num">25.0 &middot; 12,785</td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>11,334</strong> / <strong>9,133</strong></td>
      <td class="num"><strong>30.27</strong> / &mdash;</td>
    </tr>
  </tbody>
</table>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>RTX 5070 Ti Batch<br><span class="th-unit"><code>15.53 GiB</code> GDDR7 (measured)</span></th>
      <th class="num">NVFP4 TC <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 W4A16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 TC <code>k=3</code> / <code>k=4</code><br><span class="th-unit">agg tok/s</span></th>
      <th class="num">Driver VRAM<br><span class="th-unit">TC / BF16 GiB</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>B = 1</code></strong></td>
      <td class="num cell-good-3"><strong>262.1</strong> &middot; 262</td>
      <td class="num">262.1 &middot; 262</td>
      <td class="num">103.0 &middot; 103</td>
      <td class="num cell-good-3"><strong>148</strong> / <strong>120</strong></td>
      <td class="num">4.59 / 8.81</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 8</code></strong></td>
      <td class="num cell-good-2"><strong>165.1</strong> &middot; 1,320</td>
      <td class="num">165.1 &middot; 1,320</td>
      <td class="num">97.1 &middot; 777</td>
      <td class="num cell-good-2"><strong>681</strong> / <strong>575</strong></td>
      <td class="num">5.06 / 9.28</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 16</code></strong></td>
      <td class="num cell-good-2"><strong>161.4</strong> &middot; 2,582</td>
      <td class="num">161.4 &middot; 2,582</td>
      <td class="num">88.5 &middot; 1,416</td>
      <td class="num cell-good-2"><strong>1,345</strong> / <strong>1,100</strong></td>
      <td class="num">5.47 / 9.72</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 32</code></strong></td>
      <td class="num cell-good-2"><strong>125.6</strong> &middot; 4,018</td>
      <td class="num">125.6 &middot; 4,018</td>
      <td class="num">82.1 &middot; 2,628</td>
      <td class="num cell-good-2"><strong>2,150</strong> / <strong>1,738</strong></td>
      <td class="num">6.28 / 10.50</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 64</code></strong> <span class="cmp-note">TC knee</span></td>
      <td class="num cell-good-3"><strong>107.8</strong> &middot; <strong>6,901</strong></td>
      <td class="num">80.1 &middot; 5,126</td>
      <td class="num">64.6 &middot; 4,133</td>
      <td class="num cell-good-3"><strong>3,604</strong> / <strong>2,875</strong></td>
      <td class="num">7.91 / 12.13</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 96</code></strong> <span class="cmp-note">BF16 max</span></td>
      <td class="num cell-good-3"><strong>84.1</strong> &middot; <strong>8,072</strong></td>
      <td class="num">49.5 &middot; 4,751</td>
      <td class="num cell-good-1">49.5 &middot; <strong>4,757</strong></td>
      <td class="num cell-good-3"><strong>4,257</strong> / <strong>3,407</strong></td>
      <td class="num">9.53 / <strong>13.78</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 128</code></strong></td>
      <td class="num cell-good-3"><strong>72.4</strong> &middot; <strong>9,267</strong></td>
      <td class="num">44.7 &middot; 5,720</td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>4,762</strong> / <strong>3,841</strong></td>
      <td class="num">11.19 / &mdash;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 192</code></strong> <span class="cmp-note">NVFP4 max</span></td>
      <td class="num cell-good-3"><strong>50.6</strong> &middot; <strong>9,718</strong></td>
      <td class="num">28.7 &middot; 5,504</td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>5,011</strong> / <strong>4,043</strong></td>
      <td class="num"><strong>14.44</strong> / &mdash;</td>
    </tr>
  </tbody>
</table>
</div>

### 3.4 GeForce Exact Greedy Self-Speculative Decoding

On bandwidth-bound consumer GDDR7, drafting `γ = 3–4` tokens at `k = 1` and verifying all `M = γ + 1` tokens in a single batched pass at `k = 3` or `k = 4` reads each weight matrix **once** for the whole batch — turning speculative decoding into a **`1.10×–1.32×`** end-to-end speedup on RTX 5090 (`575 W`) and **`1.09×–1.34×`** on RTX 5070 Ti with **100% greedy-exact token parity** (zero extra draft model):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>GeForce Schedule<br><span class="th-unit"><code>64</code> new tok E2E &middot; <code>per_loop</code> KV</span></th>
      <th>Precision</th>
      <th class="num">Pure Target<br><span class="th-unit">tok/s (E2E)</span></th>
      <th class="num">Self-Spec<br><span class="th-unit">tok/s (E2E)</span></th>
      <th class="num">Speedup<br><span class="th-unit">E2E &uarr;</span></th>
      <th class="num">Accept Rate<br><span class="th-unit">%</span></th>
      <th>Parity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; <code>k=1&rarr;3, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">194.54</td>
      <td class="num cell-good-2"><strong>214.59</strong></td>
      <td class="num cell-good-2"><strong>1.103&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">155.21</td>
      <td class="num cell-good-3"><strong>193.97</strong></td>
      <td class="num cell-good-3"><strong>1.250&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">155.21</td>
      <td class="num cell-good-3"><strong>187.76</strong></td>
      <td class="num cell-good-3"><strong>1.210&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5090 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">81.10</td>
      <td class="num cell-good-3"><strong>106.80</strong></td>
      <td class="num cell-good-3"><strong>1.317&times;</strong></td>
      <td class="num cell-good-2">82.8%</td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;3, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">106.99</td>
      <td class="num cell-good-2"><strong>116.72</strong></td>
      <td class="num cell-good-2"><strong>1.091&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">85.96</td>
      <td class="num cell-good-3"><strong>107.15</strong></td>
      <td class="num cell-good-3"><strong>1.247&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">85.96</td>
      <td class="num cell-good-2"><strong>101.74</strong></td>
      <td class="num cell-good-2"><strong>1.184&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">41.60</td>
      <td class="num cell-good-3"><strong>55.86</strong></td>
      <td class="num cell-good-3"><strong>1.343&times;</strong></td>
      <td class="num cell-good-2">82.8%</td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## 4. Blackwell Datacenter (Server): NVIDIA B200 & NVIDIA B300 Measured {#blackwell-datacenter}

Moving to server HBM3e — both **NVIDIA B200** (`sm_100a`, `178.4 GiB` HBM3e, `8.0 TB/s`) and **NVIDIA B300 SXM6 AC** (`sm_103a`, `267.7 GiB` HBM3e, `8.0 TB/s`) — the entire full-matrix benchmark (`NVFP4 TC`, `NVFP4 W4A16`, and `BF16`, `k = 1..4`, graphed `pp128..pp2048` prefill, self-speculation, and max-VRAM serving up to `B = 3,328` on B200 and `B = 4,992` on B300) executes completely **air-gapped** from offline CPU-precompiled Sleek `v0.2.3` AOT bundles (`air_gapped_ptxas_calls = 0`, `torch_loaded = False`, `0 B` max stack: `554` AOT `.so` in `232.15 s` on B200; `562` AOT `.so` in `373.99 s` on B300).

Two structural findings jump straight off the live `v0.2.3` datacenter receipts:
1. **Native `sm_100a` / `sm_103a` `tcgen05` NVFP4 + MXFP8 flips NVFP4 decisively ahead of BF16 across the entire server stack:** Where weight-only `W4A16` capped out around `22.5k–23.0k tok/s` behind `2-CTA tcgen05` BF16, dispatching native block-scaled `tcgen05` Tensor Cores in `v0.2.3` catapults NVFP4 **`1.60×–1.63×` past BF16** at max-VRAM decode (**`68,229 tok/s`** B200 / **`68,753 tok/s`** B300 `k = 1`, and **`27,942`** / **`28,246 tok/s`** `k = 4`, **`~3.0×`** `W4A16`) and **`1.49×–1.53×` past BF16** on `pp2048` prefill (**`57,729 tok/s`** B200 / **`58,747 tok/s`** B300 `k = 1`).
2. **B300 vs. B200 — universal lead and `1.5×` concurrency, plus an honest bandwidth roofline check:** Pairing `268 GiB` HBM3e with native `sm_103a` Ultra FP4 (`K = 96`) and native `sm_103a` `tcgen05` FlashAttention-4 prefill, **B300 beats B200 on every single decode and prefill metric** (`+1.9%–2.1%` at `B = 1`, `+0.8%–1.1%` at peak batch, `+1.8%–1.9%` at `pp2048`) **and scales `1.50×` further in concurrency** (**`B = 4,992`** concurrent users in `258.7 GiB = 96.7%` VRAM vs. **`B = 3,328`** in `174.0 GiB` on B200). Why does B300 sit `~+2%` rather than `+50%` ahead of B200 in raw throughput on Dory 2.0 4B? Because once `tcgen05` NVFP4 retires the linear projections in microseconds, hybrid SSM/GDP state traffic at `d = 2048` dominates step time — and **both GPUs share an `8.0 TB/s` HBM3e bus**. On Dory 2.0 4B, B300's decisive advantage is packing **`1.5×` more concurrent sessions per GPU** at the same `68k+ tok/s` roofline.

### 4.1 Single-User Decode & Graphed Prefill (`pp128..pp2048`) on B200 & B300

On `8.0 TB/s` HBM3e, `7.67 GiB` BF16 weights stream swiftly across the memory bus, shifting single-user decode towards per-layer kernel latency across `52–124` effective layers. NVFP4 still maintains a clean **`1.05×–1.06×`** lead on B200 (`521.3` / `271.4` / `218.8 tok/s`) and **`1.08×`** on B300 (`531.1` / `276.8` / `223.3 tok/s`) whilst halving weight VRAM, and native `tcgen05` NVFP4+MXFP8 breaks wide open as soon as prompt length reaches `T ≥ 128`:

<div class="bench-panel bench-panel-wide" aria-label="Grouped bar chart for Dory 2.0 4B single-user decode throughput live-measured on Blackwell Datacenter NVIDIA B200 and NVIDIA B300 with Sleek v0.2.3">
  <div class="diagram-card" role="img" aria-label="Grouped bar chart comparing NVFP4 and BF16 single-user native decode throughput live-measured on Blackwell Datacenter with Sleek v0.2.3: NVIDIA B200 at k=1 (521.3 vs 492.2 tok/s, 1.06x), k=3 (271.4 vs 256.9 tok/s, 1.06x), and k=4 (218.8 vs 207.4 tok/s, 1.05x), alongside NVIDIA B300 at k=1 (531.1 vs 491.8 tok/s, 1.08x), k=3 (276.8 vs 257.1 tok/s, 1.08x), and k=4 (223.3 vs 207.6 tok/s, 1.08x)">
    <svg viewBox="0 0 920 400" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="134.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell Datacenter (Server) Single-User Decode: NVIDIA B200 &amp; B300</text>
      <text x="134.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.3">HBM3E · BOTH NVIDIA B200 (178 GiB) &amp; NVIDIA B300 (268 GiB) LIVE-MEASURED · SLEEK v0.2.3</text>
      <rect x="134.0" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="150.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">NVFP4 + MXFP8 (3.26 GiB)</text>
      <rect x="304.0" y="57.5" width="11" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="320.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">BF16 (7.67 GiB)</text>
      <rect x="134.0" y="82.0" width="744.0" height="272.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="134.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="240.3" y1="82.0" x2="240.3" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="240.3" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="346.6" y1="82.0" x2="346.6" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="346.6" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="452.9" y1="82.0" x2="452.9" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="452.9" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="559.1" y1="82.0" x2="559.1" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="559.1" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">400</text>
      <line x1="665.4" y1="82.0" x2="665.4" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="665.4" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <line x1="771.7" y1="82.0" x2="771.7" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="771.7" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">600</text>
      <line x1="878.0" y1="82.0" x2="878.0" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="878.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">700</text>
      <text x="870.0" y="346.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Single-CUDAGraph PDL decode · Auto L2 persist · 0 ptxas</text>
      <text x="126.0" y="107.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=1</text>
      <rect x="134.0" y="89.5" width="554.1" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="693.1" y="99.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">521.3 tok/s (1.06×)</text>
      <rect x="134.0" y="105.5" width="523.1" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="662.1" y="115.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">492.2 tok/s</text>
      <text x="126.0" y="152.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=3</text>
      <rect x="134.0" y="134.8" width="288.4" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="427.4" y="144.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">271.4 tok/s (1.06×)</text>
      <rect x="134.0" y="150.8" width="273.1" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="412.1" y="160.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">256.9 tok/s</text>
      <text x="126.0" y="198.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=4</text>
      <rect x="134.0" y="180.2" width="232.6" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="371.6" y="190.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">218.8 tok/s (1.05×)</text>
      <rect x="134.0" y="196.2" width="220.5" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="359.5" y="206.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">207.4 tok/s</text>
      <line x1="134.0" y1="218.0" x2="878.0" y2="218.0" stroke="var(--color-border-strong)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="126.0" y="243.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B300 k=1</text>
      <rect x="134.0" y="225.5" width="564.5" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="703.5" y="235.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">531.1 tok/s (1.08×)</text>
      <rect x="134.0" y="241.5" width="522.7" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="661.7" y="251.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">491.8 tok/s</text>
      <text x="126.0" y="288.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B300 k=3</text>
      <rect x="134.0" y="270.8" width="294.2" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="433.2" y="280.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">276.8 tok/s (1.08×)</text>
      <rect x="134.0" y="286.8" width="273.3" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="412.3" y="296.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">257.1 tok/s</text>
      <text x="126.0" y="334.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B300 k=4</text>
      <rect x="134.0" y="316.2" width="237.4" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="376.4" y="326.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">223.3 tok/s (1.08×)</text>
      <rect x="134.0" y="332.2" width="220.7" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="359.7" y="342.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">207.6 tok/s</text>
      <text x="506.0" y="387.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Throughput (tok/s, higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Datacenter single-user roofline (both cards live-measured, air-gapped):</strong> <strong>NVIDIA B200</strong> (<code>sm_100a</code>, <code>178.4 GiB</code> HBM3e; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b200_opt_v023.json"><code>b200 opt receipt</code></a>) vs. <strong>NVIDIA B300 SXM6 AC</strong> (<code>sm_103a</code>, <code>267.7 GiB</code> HBM3e; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b300_opt_v023.json"><code>b300 opt receipt</code></a>), both with <code>0</code> runtime <code>ptxas</code> calls and zero PyTorch. B300 edges B200 by <code>+1.9%&ndash;2.1%</code> across <code>k=1..4</code> NVFP4 decode.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Datacenter &amp; Precision<br><span class="th-unit">Server HBM3e &middot; Air-Gapped <code>v0.2.3</code></span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num"><code>k=1</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=3</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=4</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>T=6</code> Prefill<br><span class="th-unit"><code>k1</code>/<code>k4</code> ms</span></th>
      <th class="num"><code>pp2048</code> Prefill<br><span class="th-unit"><code>k1</code> / <code>k3</code> / <code>k4</code> tok/s</span></th>
      <th>Parity &amp; Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>NVIDIA B300 &middot; NVFP4</strong><br><span class="cmp-note"><code>sm_103a</code> &middot; <code>268 GiB</code> &middot; Ultra FP4</span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-3"><strong>531.1</strong><br><span class="cmp-note">1.88 ms</span></td>
      <td class="num cell-good-3"><strong>276.8</strong><br><span class="cmp-note">3.61 ms</span></td>
      <td class="num cell-good-3"><strong>223.3</strong><br><span class="cmp-note">4.48 ms</span></td>
      <td class="num cell-good-3"><strong>4.4 / 10.5</strong></td>
      <td class="num cell-good-3"><strong>58.7k / 29.7k / 23.8k</strong><br><span class="cmp-note">TC (W4A16: 23.0k/11.9k/9.6k)</span></td>
      <td class="nowrap cell-good-3"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B300 &middot; BF16</strong><br><span class="cmp-note"><code>sm_103a</code> &middot; <code>268 GiB</code> &middot; <code>0</code> ptxas</span></td>
      <td class="num">7.67</td>
      <td class="num cell-good-1">491.8<br><span class="cmp-note">2.03 ms</span></td>
      <td class="num cell-good-1">257.1<br><span class="cmp-note">3.89 ms</span></td>
      <td class="num cell-good-1">207.6<br><span class="cmp-note">4.82 ms</span></td>
      <td class="num">6.4 / 15.1</td>
      <td class="num">39.4k / 19.7k / 15.7k<br><span class="cmp-note">52 / 104 / 130 ms</span></td>
      <td class="nowrap cell-good-2"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; NVFP4</strong><br><span class="cmp-note"><code>sm_100a</code> &middot; <code>178 GiB</code> &middot; <code>tcgen05</code></span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-2"><strong>521.3</strong><br><span class="cmp-note">1.92 ms</span></td>
      <td class="num cell-good-2"><strong>271.4</strong><br><span class="cmp-note">3.68 ms</span></td>
      <td class="num cell-good-2"><strong>218.8</strong><br><span class="cmp-note">4.57 ms</span></td>
      <td class="num cell-good-2"><strong>4.5 / 10.8</strong></td>
      <td class="num cell-good-2"><strong>57.7k / 29.1k / 23.3k</strong><br><span class="cmp-note">TC (W4A16: 22.3k/11.5k/9.3k)</span></td>
      <td class="nowrap cell-good-3"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; BF16</strong><br><span class="cmp-note"><code>sm_100a</code> &middot; <code>178 GiB</code> &middot; <code>0</code> ptxas</span></td>
      <td class="num">7.67</td>
      <td class="num cell-good-1">492.2<br><span class="cmp-note">2.03 ms</span></td>
      <td class="num cell-good-1">256.9<br><span class="cmp-note">3.89 ms</span></td>
      <td class="num cell-good-1">207.5<br><span class="cmp-note">4.82 ms</span></td>
      <td class="num">6.6 / 15.4</td>
      <td class="num">38.2k / 19.1k / 15.3k<br><span class="cmp-note">54 / 107 / 134 ms</span></td>
      <td class="nowrap cell-good-2"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
  </tbody>
</table>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell Datacenter Prefill TTFT versus Prompt Throughput across pp128 to pp2048 on NVIDIA B300 and NVIDIA B200">
  <div class="diagram-card" role="img" aria-label="Reversed-log TTFT interactivity versus linear prefill throughput chart live-measured on NVIDIA B300 and NVIDIA B200 across pp128, pp512, pp1024, and pp2048 with Sleek v0.2.3: B300 NVFP4 TC reaches 58.7k tok/s (34.9 ms) at k=1 and 23.8k tok/s (86.1 ms) at k=4 versus B300 BF16 at 39.4k tok/s (52.0 ms), closely leading B200 NVFP4 TC at 57.7k tok/s (35.5 ms) k=1 and 23.3k tok/s (87.7 ms) k=4 versus B200 BF16 at 38.2k tok/s (53.6 ms)">
    <svg viewBox="0 0 920 459" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <clipPath id="clip-dc-prefill"><rect x="78.0" y="113.0" width="814.0" height="290.0"/></clipPath>
      </defs>
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell Datacenter Prefill Scaling (pp128–pp2048): NVIDIA B300 &amp; NVIDIA B200</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0">DORY 2.0 4B · 48/48 BIT-EXACT CUDAGRAPHS · REVERSED LOG TTFT (FASTER →) · SLEEK v0.2.3</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.2"/>
      <circle cx="89.0" cy="59.0" r="3.1" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B200 · NVFP4 TC k=1 (peak 57.7k tok/s)</text>
      <line x1="482.0" y1="59.0" x2="504.0" y2="59.0" stroke="var(--color-text-muted-accessible)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="493.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="510.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B200 · NVFP4 TC k=4 (peak 23.3k tok/s)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-ink-slate)" stroke-width="2.2" stroke-dasharray="4 2.5"/>
      <circle cx="89.0" cy="76.0" r="3.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B200 · BF16 k=1 (peak 38.2k tok/s)</text>
      <line x1="482.0" y1="76.0" x2="504.0" y2="76.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <polygon points="493.0,72.1 496.9,76.0 493.0,79.9 489.1,76.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B300 · NVFP4 TC k=1 (peak 58.7k tok/s)</text>
      <line x1="78.0" y1="93.0" x2="100.0" y2="93.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <polygon points="89.0,89.1 92.9,93.0 89.0,96.9 85.1,93.0" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="106.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B300 · NVFP4 TC k=4 (peak 23.8k tok/s)</text>
      <line x1="482.0" y1="93.0" x2="504.0" y2="93.0" stroke="var(--color-text-faint)" stroke-width="2.2" stroke-dasharray="4 2.5"/>
      <polygon points="493.0,89.1 496.9,93.0 493.0,96.9 489.1,93.0" fill="var(--color-text-faint)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">B300 · BF16 k=1 (peak 39.4k tok/s)</text>
      <rect x="78.0" y="113.0" width="814.0" height="290.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="406.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="330.5" x2="892.0" y2="330.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="333.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="258.0" x2="892.0" y2="258.0" stroke="var(--color-accent)" stroke-width="1.35" stroke-dasharray="6 3" stroke-opacity="0.78"/>
      <rect x="44.0" y="250.5" width="29.0" height="15.0" rx="2.5" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="0.9"/>
      <text x="58.5" y="261.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.2" font-weight="700" text-anchor="middle">40k</text>
      <text x="886.0" y="269.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">40,000 tok/s reference</text>
      <line x1="78.0" y1="185.5" x2="892.0" y2="185.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="188.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">60k</text>
      <text x="70.0" y="116.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">80k</text>
      <line x1="146.3" y1="113.0" x2="146.3" y2="403.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="146.3" y="418.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100 ms</text>
      <line x1="304.0" y1="113.0" x2="304.0" y2="403.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="304.0" y="418.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50 ms</text>
      <line x1="512.4" y1="113.0" x2="512.4" y2="403.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="512.4" y="418.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20 ms</text>
      <line x1="670.1" y1="113.0" x2="670.1" y2="403.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="670.1" y="418.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10 ms</text>
      <line x1="827.8" y1="113.0" x2="827.8" y2="403.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="827.8" y="418.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">5 ms</text>
      <g clip-path="url(#clip-dc-prefill)">
        <polyline points="78.0,399.6 90.7,399.4 103.4,399.2 116.2,398.9 128.9,398.7 141.6,398.5 154.3,398.2 167.0,397.9 179.8,397.6 192.5,397.3 205.2,397.0 217.9,396.6 230.6,396.3 243.3,395.9 256.1,395.5 268.8,395.0 281.5,394.6 294.2,394.1 306.9,393.6 319.7,393.1 332.4,392.5 345.1,391.9 357.8,391.2 370.5,390.6 383.2,389.9 396.0,389.1 408.7,388.3 421.4,387.4 434.1,386.6 446.8,385.6 459.6,384.6 472.3,383.6 485.0,382.4 497.7,381.3 510.4,380.0 523.2,378.7 535.9,377.3 548.6,375.8 561.3,374.2 574.0,372.6 586.8,370.8 599.5,369.0 612.2,367.0 624.9,365.0 637.6,362.8 650.3,360.5 663.1,358.0 675.8,355.4 688.5,352.7 701.2,349.8 713.9,346.7 726.7,343.5 739.4,340.1 752.1,336.5 764.8,332.6 777.5,328.6 790.2,324.3 803.0,319.8 815.7,315.0 828.4,310.0 841.1,304.6 853.8,298.9 866.6,293.0 879.3,286.6 892.0,279.9" stroke="var(--color-border-strong)" stroke-opacity="0.55" stroke-width="0.9" stroke-dasharray="3 4"/>
        <polyline points="78.0,389.3 88.8,388.6 99.7,387.9 110.5,387.1 121.4,386.4 132.2,385.6 143.0,384.7 153.9,383.8 164.7,382.9 175.5,381.9 186.4,380.9 197.2,379.8 208.1,378.6 218.9,377.5 229.7,376.2 240.6,374.9 251.4,373.5 262.2,372.1 273.1,370.6 283.9,369.0 294.8,367.4 305.6,365.6 316.4,363.8 327.3,361.9 338.1,359.9 349.0,357.8 359.8,355.6 370.6,353.2 381.5,350.8 392.3,348.3 403.1,345.6 414.0,342.8 424.8,339.9 435.7,336.8 446.5,333.5 457.3,330.2 468.2,326.6 479.0,322.9 489.8,319.0 500.7,314.9 511.5,310.6 522.4,306.1 533.2,301.3 544.0,296.4 554.9,291.2 565.7,285.7 576.6,280.0 587.4,274.0 598.2,267.7 609.1,261.1 619.9,254.2 630.7,246.9 641.6,239.3 652.4,231.3 663.3,222.9 674.1,214.1 684.9,204.9 695.8,195.2 706.6,185.1 717.4,174.5 728.3,163.3 739.1,151.6 750.0,139.4 760.8,126.5 771.6,113.0" stroke="var(--color-border-strong)" stroke-opacity="0.55" stroke-width="0.9" stroke-dasharray="3 4"/>
        <polyline points="78.0,375.5 86.4,374.5 94.7,373.4 103.1,372.3 111.5,371.1 119.9,369.9 128.2,368.7 136.6,367.4 145.0,366.1 153.4,364.7 161.7,363.3 170.1,361.8 178.5,360.2 186.9,358.6 195.2,357.0 203.6,355.2 212.0,353.4 220.4,351.6 228.7,349.7 237.1,347.7 245.5,345.6 253.9,343.4 262.2,341.2 270.6,338.9 279.0,336.5 287.4,334.0 295.7,331.4 304.1,328.7 312.5,325.9 320.9,323.0 329.2,320.0 337.6,316.9 346.0,313.7 354.3,310.4 362.7,306.9 371.1,303.3 379.5,299.5 387.8,295.7 396.2,291.6 404.6,287.5 413.0,283.1 421.3,278.6 429.7,274.0 438.1,269.1 446.5,264.1 454.8,258.9 463.2,253.5 471.6,247.9 480.0,242.1 488.3,236.0 496.7,229.8 505.1,223.3 513.5,216.6 521.8,209.6 530.2,202.3 538.6,194.8 547.0,187.0 555.3,178.9 563.7,170.5 572.1,161.8 580.5,152.7 588.8,143.3 597.2,133.6 605.6,123.5 613.9,113.0" stroke="var(--color-border-strong)" stroke-opacity="0.55" stroke-width="0.9" stroke-dasharray="3 4"/>
        <polyline points="78.0,348.0 83.9,346.6 89.8,345.1 95.7,343.5 101.6,342.0 107.6,340.4 113.5,338.7 119.4,337.0 125.3,335.3 131.2,333.5 137.1,331.7 143.0,329.8 148.9,327.9 154.8,325.9 160.7,323.9 166.7,321.8 172.6,319.7 178.5,317.5 184.4,315.2 190.3,312.9 196.2,310.5 202.1,308.1 208.0,305.6 213.9,303.0 219.8,300.4 225.8,297.7 231.7,294.9 237.6,292.1 243.5,289.2 249.4,286.2 255.3,283.1 261.2,280.0 267.1,276.7 273.0,273.4 278.9,270.0 284.9,266.5 290.8,262.9 296.7,259.2 302.6,255.4 308.5,251.5 314.4,247.5 320.3,243.5 326.2,239.3 332.1,234.9 338.1,230.5 344.0,226.0 349.9,221.3 355.8,216.5 361.7,211.6 367.6,206.6 373.5,201.4 379.4,196.1 385.3,190.7 391.2,185.1 397.2,179.3 403.1,173.5 409.0,167.4 414.9,161.2 420.8,154.9 426.7,148.3 432.6,141.6 438.5,134.7 444.4,127.7 450.3,120.4 456.3,113.0" stroke="var(--color-border-strong)" stroke-opacity="0.55" stroke-width="0.9" stroke-dasharray="3 4"/>
      </g>
      <text x="451.3" y="127.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">pp2048</text>
      <text x="608.9" y="127.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">pp1024</text>
      <text x="766.6" y="127.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">pp512</text>
      <text x="887.0" y="293.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">pp128</text>
      <polyline points="804.3,319.3 648.4,234.3 523.4,208.2 382.0,193.7" stroke="var(--color-accent)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="804.3" cy="319.3" r="3.5" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="648.4" cy="234.3" r="3.5" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="523.4" cy="208.2" r="3.5" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="382.0" cy="193.7" r="3.5" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="372.0" y="197.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">B200 TC k=1: 57.7k (35.5 ms)</text>
      <polyline points="600.1,368.9 442.8,334.7 317.7,324.1 176.1,318.4" stroke="var(--color-text-muted-accessible)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="600.1" cy="368.9" r="3.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="442.8" cy="334.7" r="3.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="317.7" cy="324.1" r="3.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="176.1" cy="318.4" r="3.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="182.1" y="335.9" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B200 TC k=4: 23.3k (87.7 ms)</text>
      <polyline points="731.7,342.2 564.3,286.4 437.2,269.6 288.1,264.5" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-dasharray="4 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="731.7" cy="342.2" r="3.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="564.3" cy="286.4" r="3.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="437.2" cy="269.6" r="3.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="288.1" cy="264.5" r="3.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="278.1" y="268.5" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">B200 BF16 k=1: 38.2k (53.6 ms)</text>
      <polyline points="798.6,321.4 647.3,235.1 525.4,206.5 386.0,190.0" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="798.6,317.0 803.0,321.4 798.6,325.8 794.2,321.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="647.3,230.8 651.6,235.1 647.3,239.5 642.9,235.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="525.4,202.1 529.8,206.5 525.4,210.8 521.1,206.5" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="386.0,185.7 390.4,190.0 386.0,194.4 381.6,190.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="396.0" y="180.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B300 TC k=1: 58.7k (34.9 ms) 🚀</text>
      <polyline points="595.3,369.6 442.3,334.8 320.1,323.3 180.4,316.8" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="595.3,365.2 599.7,369.6 595.3,374.0 590.9,369.6" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="442.3,330.4 446.7,334.8 442.3,339.2 438.0,334.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="320.1,318.9 324.5,323.3 320.1,327.7 315.8,323.3" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <polygon points="180.4,312.4 184.7,316.8 180.4,321.1 176.0,316.8" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="190.4" y="306.8" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B300 TC k=4: 23.8k (86.1 ms)</text>
      <polyline points="737.1,340.7 570.6,283.2 444.2,265.5 295.0,260.3" stroke="var(--color-text-faint)" stroke-width="2.1" stroke-dasharray="4 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="737.1,336.3 741.5,340.7 737.1,345.1 732.8,340.7" fill="var(--color-text-faint)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="570.6,278.8 575.0,283.2 570.6,287.5 566.2,283.2" fill="var(--color-text-faint)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="444.2,261.1 448.6,265.5 444.2,269.8 439.9,265.5" fill="var(--color-text-faint)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="295.0,255.9 299.4,260.3 295.0,264.6 290.6,260.3" fill="var(--color-text-faint)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="305.0" y="251.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B300 BF16 k=1: 39.4k (52.0 ms)</text>
      <text x="485.0" y="446.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Prompt Interactivity — Prefill Latency (ms · reversed log scale · faster →)</text>
      <text x="19" y="258.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 258.0)">Prompt Processing / Prefill Throughput (tok/s · higher ↑)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Datacenter prefill scaling (<code>pp128&ndash;pp2048</code>, <code>48/48</code> bit-exact <code>CUDAGraph</code>s on both GPUs):</strong> Source receipts <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b300_pp2048_v023.json"><code>results_dory2_b300_pp2048_v023.json</code></a> and <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b200_pp2048_v023.json"><code>results_dory2_b200_pp2048_v023.json</code></a>. Native <code>tcgen05</code> NVFP4+MXFP8 lifts <code>pp2048</code> prefill <strong><code>1.49&times;&ndash;1.53&times;</code></strong> ahead of BF16 (<code>58,747</code> vs. <code>39,373 tok/s</code> on B300; <code>57,729</code> vs. <code>38,194 tok/s</code> on B200 at <code>k=1</code>) and <strong><code>2.49&times;&ndash;2.59&times;</code></strong> ahead of weight-only <code>W4A16</code>. B300&rsquo;s native <code>sm_103a</code> Ultra FP4 (<code>K=96</code>) and <code>tcgen05</code> FlashAttention-4 pull <code>+1.8%&ndash;1.9%</code> ahead of B200 at <code>pp2048</code>.</p>
</div>

### 4.2 Max-VRAM Serving Pareto on NVIDIA B200 (`B = 1..3,328`) & NVIDIA B300 (`B = 1..4,992`)

Pushing lockstep `CUDAGraph` decode all the way to **`96.7%–97.5%` HBM3e capacity** (`173.95 / 178.35 GiB` at `B = 3,328` on B200; `258.73 / 267.68 GiB` at `B = 4,992` on B300, zero OOMs, exact variable-length `B = 4` & `B = 16` parity) maps three distinct server regimes:

1. **Low-batch interactive regime (`B = 1..8`):** NVFP4 leads on both cards (`531` B300 / `521` B200 vs. `492 tok/s` BF16 at `B = 1`; `1,913` / `1,856` vs. `1,270` / `1,242 tok/s` = **`1.50×–1.51×`** at `B = 8`).
2. **The `B = 16` BF16 knee & `B = 64` native `tcgen05` NVFP4 crossover:** At `B = 16`, BF16 briefly edges ahead as Tensor-Core GEMM engages (`4,469` vs. `4,071 tok/s` on B300); the moment batch size hits `B = 64`, native block-scaled `tcgen05` NVFP4+MXFP8 takes over (`13,573` vs. `11,853 tok/s` on B200; `12,938` vs. `12,116 tok/s` on B300) and never looks back.
3. **High-batch HBM3e roofline (`B = 1,024..4,992`):** Native `tcgen05` NVFP4 climbs to **`68,229 tok/s`** on B200 (`B = 3,072`, `k = 1`; **`27,942 tok/s`** at `k = 4`) and **`68,753 tok/s`** on B300 (`B = 4,608`, `k = 1`; **`28,246 tok/s`** at `k = 4`) — **`1.60×–1.63×`** over BF16 at matched max VRAM (`42.5k–43.7k tok/s` `k = 1`; `17.1k–17.6k tok/s` `k = 4`) and **`~3.0×`** over weight-only `W4A16` (`22.5k–23.0k tok/s`), whilst B300's `268 GiB` HBM3e extends concurrency **`1.50×`** beyond B200 (`4,992` vs. `3,328` users) along the shared `8.0 TB/s` memory plateau:

<div class="bench-panel bench-panel-wide" aria-label="Live-measured Blackwell Datacenter NVIDIA B300 and NVIDIA B200 interactivity versus aggregate throughput Pareto curve up to max HBM3e VRAM">
  <div class="diagram-card" role="img" aria-label="Interactivity versus aggregate throughput Pareto chart live-measured on Blackwell Datacenter with Sleek v0.2.3: NVIDIA B300 Ultra FP4 reaches 68,753 tok/s at k=1 and 28,246 tok/s at k=4 scaling up to B=4,992 (259 GiB), closely ahead of NVIDIA B200 NVFP4 TC at 68,229 tok/s k=1 and 27,942 tok/s k=4 up to B=3,328 (174 GiB), both sitting 1.60 to 1.63x above BF16 (43,689 tok/s on B300 and 42,574 tok/s on B200)">
    <svg viewBox="0 0 920 447" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell Datacenter Serving Pareto: NVIDIA B300 &amp; NVIDIA B200 (Measured)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">DORY 2.0 4B · B300 (268 GiB · sm_103a Ultra FP4 · B=1..4,992) &amp; B200 (178 GiB · sm_100a · B=1..3,328) · SLEEK v0.2.3</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-text-faint)" stroke-width="2.2" stroke-dasharray="3 3"/>
      <circle cx="89.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · NVFP4 TC k=4 (B=1..3,328, max 27,942 tok/s)</text>
      <line x1="476.0" y1="59.0" x2="498.0" y2="59.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="4 3"/>
      <rect x="484.1" y="56.1" width="5.7" height="5.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="504.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · BF16 k=1 (B=1..3,200, max 42,574 tok/s)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="89.0" cy="76.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · NVFP4 TC k=1 (B=1..3,328, max 68,229 tok/s · 174 GiB)</text>
      <line x1="476.0" y1="76.0" x2="498.0" y2="76.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <polygon points="487.0,72.1 490.9,76.0 487.0,79.9 483.1,76.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="504.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B300 · Ultra FP4 k=4 (B=1..4,992, max 28,246 tok/s)</text>
      <line x1="78.0" y1="93.0" x2="100.0" y2="93.0" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <rect x="86.1" y="90.1" width="5.7" height="5.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B300 · BF16 k=1 (B=1..4,992, max 43,689 tok/s · 263 GiB)</text>
      <line x1="476.0" y1="93.0" x2="498.0" y2="93.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <polygon points="487.0,89.1 490.9,93.0 487.0,96.9 483.1,93.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B300 · Ultra FP4 k=1 (B=1..4,992, max 68,753 tok/s · 259 GiB)</text>
      <rect x="78.0" y="113.0" width="814.0" height="278.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="394.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="321.5" x2="892.0" y2="321.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="324.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="252.0" x2="892.0" y2="252.0" stroke="var(--color-accent)" stroke-width="1.35" stroke-dasharray="6 3" stroke-opacity="0.78"/>
      <rect x="44.0" y="244.5" width="29.0" height="15.0" rx="2.5" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="0.9"/>
      <text x="58.5" y="255.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9.2" font-weight="700" text-anchor="middle">40k</text>
      <text x="886.0" y="263.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="end">40,000 tok/s reference</text>
      <line x1="78.0" y1="182.5" x2="892.0" y2="182.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="185.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">60k</text>
      <text x="70.0" y="116.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">80k</text>
      <text x="78.0" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">2</text>
      <line x1="202.0" y1="113.0" x2="202.0" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="202.0" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">5</text>
      <line x1="295.8" y1="113.0" x2="295.8" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="295.8" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10</text>
      <line x1="389.5" y1="113.0" x2="389.5" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="389.5" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20</text>
      <line x1="513.5" y1="113.0" x2="513.5" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="513.5" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="607.3" y1="113.0" x2="607.3" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="607.3" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="701.1" y1="113.0" x2="701.1" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="701.1" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="825.1" y1="113.0" x2="825.1" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="825.1" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <text x="485.0" y="435.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="252.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 252.0)">Aggregate Throughput (tok/s total · higher ↑)</text>
      <text x="884.0" y="128.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Both NVIDIA B300 (sm_103a) &amp; NVIDIA B200 (sm_100a) live-measured · Sleek v0.2.3</text>
      <polyline points="707.7,390.3 649.6,389.1 603.5,388.3 612.3,385.2 596.6,380.7 585.7,372.0 574.2,364.9 570.7,357.1 536.9,351.3 527.1,341.8 476.5,323.3 411.5,307.3 367.5,300.3 329.9,299.4 305.2,295.7 283.0,293.9 274.6,295.9 270.1,295.4" stroke="var(--color-text-faint)" stroke-width="2.1" stroke-dasharray="3 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="707.7" cy="390.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="649.6" cy="389.1" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="603.5" cy="388.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="612.3" cy="385.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="596.6" cy="380.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="585.7" cy="372.0" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="574.2" cy="364.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="570.7" cy="357.1" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="536.9" cy="351.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="527.1" cy="341.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="476.5" cy="323.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="411.5" cy="307.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="367.5" cy="300.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="329.9" cy="299.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="305.2" cy="295.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="283.0" cy="293.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="274.6" cy="295.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <circle cx="270.1" cy="295.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <text x="270.1" y="311.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B200 k=4 (27.9k)</text>
      <polyline points="818.1,389.4 732.8,387.5 666.8,386.7 745.5,375.6 711.6,367.0 690.7,349.8 655.4,343.4 643.8,332.7 604.7,325.6 604.2,304.1 546.8,277.3 476.4,255.8 430.2,246.8 388.6,249.7 361.8,246.1 339.9,243.1 330.0,247.7" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="4 3" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="814.7" y="386.0" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="729.5" y="384.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="663.5" y="383.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="742.2" y="372.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="708.2" y="363.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="687.4" y="346.5" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="652.1" y="340.1" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="640.5" y="329.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="601.4" y="322.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="600.9" y="300.7" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="543.4" y="273.9" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="473.0" y="252.5" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="426.9" y="243.5" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="385.3" y="246.3" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="358.5" y="242.8" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="336.6" y="239.7" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="326.7" y="244.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="338.0" y="261.7" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B200 BF16 (42.6k)</text>
      <polyline points="825.3,389.3 765.9,386.5 721.2,384.5 731.4,377.1 714.9,366.4 709.0,343.8 697.2,326.2 693.1,307.2 659.7,292.7 649.6,269.4 598.5,224.2 533.0,185.5 488.5,169.1 451.0,166.8 425.9,158.2 403.7,153.9 395.3,158.9 390.7,157.8" stroke="var(--color-text-muted-accessible)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="825.3" cy="389.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="882.3" y="379.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B200 B=1 (501)</text>
      <circle cx="765.9" cy="386.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="721.2" cy="384.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="731.4" cy="377.1" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="714.9" cy="366.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="709.0" cy="343.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="697.2" cy="326.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="693.1" cy="307.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="659.7" cy="292.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="649.6" cy="269.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="598.5" cy="224.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="533.0" cy="185.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="488.5" cy="169.1" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="451.0" cy="166.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="425.9" cy="158.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="403.7" cy="153.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="395.3" cy="158.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="390.7" cy="157.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="398.7" y="145.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B200 B=3,328 (68.2k)</text>
      <polyline points="710.2,390.3 653.1,389.0 607.3,388.2 614.5,385.1 598.9,380.5 580.0,372.8 568.6,365.9 565.6,358.3 531.3,353.0 522.2,343.6 474.0,324.6 410.6,307.9 367.4,300.4 330.2,299.2 305.5,295.3 283.6,293.5 275.4,295.4 270.7,294.9 261.3,294.4 244.8,293.4 229.5,292.8 220.7,293.9 217.1,294.0" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="710.2,385.8 714.7,390.3 710.2,394.8 705.7,390.3" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="653.1,384.5 657.6,389.0 653.1,393.5 648.6,389.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="607.3,383.7 611.8,388.2 607.3,392.7 602.8,388.2" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="614.5,380.6 619.0,385.1 614.5,389.6 610.0,385.1" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="598.9,376.0 603.4,380.5 598.9,385.0 594.4,380.5" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="580.0,368.3 584.5,372.8 580.0,377.3 575.5,372.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="568.6,361.4 573.1,365.9 568.6,370.4 564.1,365.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="565.6,353.8 570.1,358.3 565.6,362.8 561.1,358.3" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="531.3,348.5 535.8,353.0 531.3,357.5 526.8,353.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="522.2,339.1 526.7,343.6 522.2,348.1 517.7,343.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="474.0,320.1 478.5,324.6 474.0,329.1 469.5,324.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="410.6,303.4 415.1,307.9 410.6,312.4 406.1,307.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="367.4,295.9 371.9,300.4 367.4,304.9 362.9,300.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="330.2,294.7 334.7,299.2 330.2,303.7 325.7,299.2" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="305.5,290.8 310.0,295.3 305.5,299.8 301.0,295.3" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="283.6,289.0 288.1,293.5 283.6,298.0 279.1,293.5" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="275.4,290.9 279.9,295.4 275.4,299.9 270.9,295.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="270.7,290.4 275.2,294.9 270.7,299.4 266.2,294.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="261.3,289.9 265.8,294.4 261.3,298.9 256.8,294.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="244.8,288.9 249.3,293.4 244.8,297.9 240.3,293.4" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="229.5,288.3 234.0,292.8 229.5,297.3 225.0,292.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="220.7,289.4 225.2,293.9 220.7,298.4 216.2,293.9" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <polygon points="217.1,289.5 221.6,294.0 217.1,298.5 212.6,294.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="209.1" y="297.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B300 k=4 (28.2k)</text>
      <polyline points="817.7,389.4 735.1,387.4 669.8,386.6 746.3,375.5 714.4,366.5 693.7,348.9 658.8,342.2 646.9,331.4 608.0,323.9 607.0,302.2 549.5,274.9 479.4,252.7 433.0,243.8 391.4,246.7 364.9,242.7 343.4,239.2 333.4,244.1 329.4,242.8 320.0,242.1 303.3,240.5 287.8,240.1 277.1,243.8 273.9,243.4" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="814.4" y="386.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="731.7" y="384.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="666.5" y="383.3" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="743.0" y="372.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="711.0" y="363.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="690.3" y="345.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="655.5" y="338.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="643.6" y="328.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="604.7" y="320.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="603.7" y="298.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="546.2" y="271.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="476.1" y="249.4" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="429.7" y="240.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="388.1" y="243.3" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="361.6" y="239.4" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="340.1" y="235.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="330.1" y="240.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="326.0" y="239.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="316.6" y="238.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="299.9" y="237.2" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="284.5" y="236.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="273.7" y="240.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="270.6" y="240.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="265.9" y="235.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B300 BF16 (43.7k)</text>
      <polyline points="827.7,389.2 769.3,386.4 725.3,384.4 733.7,376.9 717.3,365.9 702.5,346.0 690.9,329.1 687.2,310.7 653.2,297.3 643.8,274.5 595.5,227.9 531.8,187.4 488.3,169.4 451.2,166.5 425.3,159.3 404.2,153.0 396.0,157.7 391.4,156.6 381.8,155.7 365.1,153.4 349.9,152.1 341.2,154.5 337.6,154.7" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="827.7,384.7 832.2,389.2 827.7,393.7 823.2,389.2" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="881.7" y="367.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B300 B=1 (510)</text>
      <polygon points="769.3,381.9 773.8,386.4 769.3,390.9 764.8,386.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="725.3,379.9 729.8,384.4 725.3,388.9 720.8,384.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="733.7,372.4 738.2,376.9 733.7,381.4 729.2,376.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="717.3,361.4 721.8,365.9 717.3,370.4 712.8,365.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="702.5,341.5 707.0,346.0 702.5,350.5 698.0,346.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="716.5" y="344.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64</text>
      <polygon points="690.9,324.6 695.4,329.1 690.9,333.6 686.4,329.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="687.2,306.2 691.7,310.7 687.2,315.2 682.7,310.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="653.2,292.8 657.7,297.3 653.2,301.8 648.7,297.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="643.8,270.0 648.3,274.5 643.8,279.0 639.3,274.5" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="595.5,223.4 600.0,227.9 595.5,232.4 591.0,227.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="607.5" y="221.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=512</text>
      <polygon points="531.8,182.9 536.3,187.4 531.8,191.9 527.3,187.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="488.3,164.9 492.8,169.4 488.3,173.9 483.8,169.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="451.2,162.0 455.7,166.5 451.2,171.0 446.7,166.5" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="425.3,154.8 429.8,159.3 425.3,163.8 420.8,159.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="404.2,148.5 408.7,153.0 404.2,157.5 399.7,153.0" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="396.0,153.2 400.5,157.7 396.0,162.2 391.5,157.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="391.4,152.1 395.9,156.6 391.4,161.1 386.9,156.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="381.8,151.2 386.3,155.7 381.8,160.2 377.3,155.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="365.1,148.9 369.6,153.4 365.1,157.9 360.6,153.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="349.9,147.6 354.4,152.1 349.9,156.6 345.4,152.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="341.2,150.0 345.7,154.5 341.2,159.0 336.7,154.5" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="337.6,150.2 342.1,154.7 337.6,159.2 333.1,154.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="329.6" y="144.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B300 B=4,992 (68.8k) 🚀</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Source receipts (<a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b300_opt_v023.json"><code>results_dory2_b300_opt_v023.json</code></a> &amp; <a href="https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b200_opt_v023.json"><code>results_dory2_b200_opt_v023.json</code></a>):</strong> Air-gapped NVIDIA B300 SXM6 AC (<code>sm_103a</code>, <code>267.7 GiB</code> HBM3e, <code>B=1..4,992</code>) and NVIDIA B200 (<code>sm_100a</code>, <code>178.4 GiB</code> HBM3e, <code>B=1..3,328</code>), both <code>0</code> runtime <code>ptxas</code> calls. Notice how B300 and B200 track the shared <code>8.0 TB/s</code> HBM3e throughput ceiling tightly (<code>68.8k</code> vs. <code>68.2k tok/s</code>) whilst B300 extends concurrent capacity <code>1.50&times;</code> further to the left (<code>B=4,992</code> vs. <code>B=3,328</code>).</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Server Batch<br><span class="th-unit">HBM3e &middot; <code>v0.2.3</code></span></th>
      <th class="num">B200 NVFP4 TC<br><span class="th-unit"><code>k=1</code> / <code>k=4</code> agg tok/s</span></th>
      <th class="num">B200 BF16<br><span class="th-unit"><code>k=1</code> / <code>k=4</code> agg tok/s</span></th>
      <th class="num">B300 Ultra FP4<br><span class="th-unit"><code>k=1</code> / <code>k=4</code> agg tok/s</span></th>
      <th class="num">B300 BF16<br><span class="th-unit"><code>k=1</code> / <code>k=4</code> agg tok/s</span></th>
      <th class="num">Driver VRAM<br><span class="th-unit">B200 / B300 TC GiB</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>B = 1</code></strong></td>
      <td class="num cell-good-2"><strong>501</strong> / <strong>210</strong></td>
      <td class="num">475 / 199</td>
      <td class="num cell-good-3"><strong>510</strong> / <strong>214</strong></td>
      <td class="num">474 / 199</td>
      <td class="num">4.29 / 4.29</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 8</code></strong></td>
      <td class="num cell-good-2"><strong>1,856</strong> / <strong>778</strong></td>
      <td class="num">1,242 / 528</td>
      <td class="num cell-good-3"><strong>1,913</strong> / <strong>800</strong></td>
      <td class="num">1,270 / 540</td>
      <td class="num">4.76 / 4.76</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 16</code></strong> <span class="cmp-note">BF16 knee</span></td>
      <td class="num">4,005 / 1,660</td>
      <td class="num cell-good-1"><strong>4,444</strong> / <strong>1,841</strong></td>
      <td class="num">4,071 / 1,687</td>
      <td class="num cell-good-1"><strong>4,469</strong> / <strong>1,849</strong></td>
      <td class="num">5.17 / 5.17</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 64</code></strong> <span class="cmp-note"><code>tcgen05</code> FP4</span></td>
      <td class="num cell-good-3"><strong>13,573</strong> / <strong>5,455</strong></td>
      <td class="num">11,853 / 4,882</td>
      <td class="num cell-good-2"><strong>12,938</strong> / <strong>5,231</strong></td>
      <td class="num">12,116 / 4,985</td>
      <td class="num">7.60 / 7.60</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 256</code></strong></td>
      <td class="num cell-good-3"><strong>34,986</strong> / <strong>14,148</strong></td>
      <td class="num">25,018 / 10,162</td>
      <td class="num cell-good-2"><strong>33,522</strong> / <strong>13,646</strong></td>
      <td class="num">25,541 / 10,376</td>
      <td class="num">17.42 / 17.42</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 512</code></strong></td>
      <td class="num cell-good-3"><strong>47,989</strong> / <strong>19,471</strong></td>
      <td class="num">32,728 / 13,248</td>
      <td class="num cell-good-2"><strong>46,921</strong> / <strong>19,120</strong></td>
      <td class="num">33,406 / 13,518</td>
      <td class="num">30.48 / 30.48</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 1,024</code></strong></td>
      <td class="num cell-good-3"><strong>59,134</strong> / <strong>24,086</strong></td>
      <td class="num">38,906 / 15,698</td>
      <td class="num cell-good-3"><strong>58,603</strong> / <strong>23,927</strong></td>
      <td class="num">39,785 / 16,037</td>
      <td class="num">56.57 / 56.57</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 2,048</code></strong></td>
      <td class="num cell-good-3"><strong>64,510</strong> / <strong>26,367</strong></td>
      <td class="num">40,669 / 16,426</td>
      <td class="num cell-good-3"><strong>64,603</strong> / <strong>26,423</strong></td>
      <td class="num">41,537 / 16,776</td>
      <td class="num">108.73 / 108.73</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 3,072</code></strong> <span class="cmp-note">B200 peak</span></td>
      <td class="num cell-good-3"><strong>68,229</strong> / <strong>27,942</strong></td>
      <td class="num cell-good-1">42,574 / 17,183</td>
      <td class="num cell-good-3"><strong>68,480</strong> / <strong>28,065</strong></td>
      <td class="num cell-good-1">43,689 / 17,620</td>
      <td class="num">160.92 / 160.92</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 3,328</code></strong> <span class="cmp-note">B200 max</span></td>
      <td class="num cell-good-3"><strong>67,118</strong> / <strong>27,510</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap (B=3,200)</span></td>
      <td class="num cell-good-3"><strong>67,443</strong> / <strong>27,658</strong></td>
      <td class="num">42,649 / 17,221</td>
      <td class="num"><strong>173.95</strong> / 173.95</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 4,608</code></strong> <span class="cmp-note">B300 peak</span></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>68,753</strong> / <strong>28,246</strong></td>
      <td class="num">43,433 / 17,472</td>
      <td class="num">&mdash; / 239.17</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 4,992</code></strong> <span class="cmp-note">B300 max</span></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>67,999</strong> / <strong>27,908</strong></td>
      <td class="num cell-good-1">42,483 / 17,102</td>
      <td class="num">&mdash; / <strong>258.73</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 4.3 Datacenter Exact Greedy Self-Speculative Decoding

On `8.0 TB/s` HBM3e, pure `k = 4` decode is already so fast (`219–223 tok/s` steady state) that NVFP4 `γ = 3` still delivers a consistent **`1.11×`** end-to-end speedup on both GPUs (**`180.6 tok/s`** B200 / **`177.9 tok/s`** B300, `92.0%` accept, greedy exact), whereas BF16's lower `82.8%` acceptance leaves pure `k = 4` slightly ahead (`0.93×`):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Datacenter Schedule<br><span class="th-unit"><code>64</code> new tok E2E &middot; <code>per_loop</code> KV</span></th>
      <th>Precision</th>
      <th class="num">Pure <code>k=4</code><br><span class="th-unit">tok/s (E2E)</span></th>
      <th class="num">Self-Spec<br><span class="th-unit">tok/s (E2E)</span></th>
      <th class="num">Speedup<br><span class="th-unit">E2E &uarr;</span></th>
      <th class="num">Accept Rate<br><span class="th-unit">%</span></th>
      <th>Parity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>NVIDIA B300 &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">160.83</td>
      <td class="num cell-good-2"><strong>177.92</strong></td>
      <td class="num cell-good-2"><strong>1.106&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B300 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">160.83</td>
      <td class="num cell-good-1"><strong>164.30</strong></td>
      <td class="num cell-good-1"><strong>1.022&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B300 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">150.58</td>
      <td class="num">139.45</td>
      <td class="num">0.926&times;</td>
      <td class="num">82.8%</td>
      <td class="cell-good-2">exact</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">162.74</td>
      <td class="num cell-good-2"><strong>180.58</strong></td>
      <td class="num cell-good-2"><strong>1.110&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">162.74</td>
      <td class="num cell-good-1"><strong>166.21</strong></td>
      <td class="num cell-good-1"><strong>1.021&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">151.78</td>
      <td class="num">140.40</td>
      <td class="num">0.925&times;</td>
      <td class="num">82.8%</td>
      <td class="cell-good-2">exact</td>
    </tr>
  </tbody>
</table>
</div>

---

## 5. Under the Hood: Dory 2.0 Serving Mechanics & Reproducing It Yourself {#under-the-hood}

Everything above runs on **Sleek `v0.2.3`**'s unified CuTe DSL 4.9.0 AOT stack (`ologan-sleek`, zero PyTorch, zero hand-written PTX, `0 B` spills) with Dory 2.0's model orchestration cleanly isolated inside [`ologan/dory2-4b` (`dory2/model.py`)](https://github.com/ologan/dory2-4b/blob/main/dory2/model.py). Three **Dory 2.0-specific serving mechanics** turn Elastic Latent Recurrence from a launch-bound prototype into a production Blackwell engine:

### 5.1 Single-`CUDAGraph` Loop Elimination & Hybrid Layer Anatomy

Dory 2.0 4B (`hidden_size = 3,072`, `intermediate_size = 12,288`, `vocab_size = 131,072`, `max_position_embeddings = 262,144`) pairs `52` unique layers (`23` Gated DeltaProduct `n_h = 3` sequence mixers + `6` NoPE GQA attention layers + `23` `relu2` MLPs) arranged as `14I + 24R×k + 14O`:

- **Loop conditioning without drift:** Every orbit `i ∈ {1..k}` injects sinusoidal loop embeddings `φ(i)` into per-layer AdaLN, rank-256 low-rank adapters, and an adaptive-delta `state_update` gate whilst keeping all `6` full-attention layers strictly **NoPE** (no rotary phase drift across loop indices).
- **Searched mixed-precision ModelOpt weights:** NVIDIA's official `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` checkpoint assigns **`208` NVFP4**, **`192` MXFP8**, and **`67` BF16** linear projections across its `467` matrices — collapsing weight memory **`2.352×`** (`7.667 → 3.259 GiB`) without hurting perplexity.
- **Zero-host-dispatch looping & Blackwell block-scaled dispatch:** Rather than launching `316–796` tiny kernels per token from Python across `k = 1..4` orbits, Sleek captures the entire unrolled decode step (and causal prefill) into a single static-arena **`CUDAGraph`** with hardware PDL edges (`g.upgrade_pdl_edges()` for `B ≤ 8`), auto-sized `l2_persist_window` hot-slab pinning (scaling cleanly up to `60 MiB` on RTX 5090's `96 MiB` L2), 1-wave SM120 Split-K reductions, and M-adaptive block-scaled Tensor-Core dispatch (`OMMA.SF` / `QMMA.SF` on `sm_120a`, native `tcgen05` NVFP4/MXFP8 on `sm_100a`, and Ultra FP4 `K = 96` + `tcgen05` FlashAttention-4 on `sm_103a`) — eliminating both the host launch wall and small-projection quantisation bottlenecks.

### 5.2 Memory Breakdown: `2.35×` Weight Compression & `2.5×` `last_loop` KV Savings {#memory}

Looped hybrids exhibit a sharp inference-state asymmetry across context lengths:

- **Gated DeltaProduct + Conv1d state is `O(1)` in context length `T`:** Even retaining independent `per_loop` slots across all `6 + 11×4 + 6 = 56` GDP layer-loop invocations costs only **`42.00 MiB`** for GDP matrices plus **`3.61 MiB`** for `K = 4` conv buffers — **`45.61 MiB` total**, whether context is `4K` or `256K` tokens.
- **NoPE GQA KV cache grows `O(T)` — and `last_loop` cuts it `2.50×`:** Default `per_loop` KV caching reserves `2 + 3×4 + 1 = 15` slots (`240.00 MiB` at `4K`, `15.00 GiB` at `256K`). **`last_loop` KV caching** retains only **`6` slots** (one per unique full-attention layer, committing only the terminal pass's keys and values), holding KV memory fixed at **`96.00 MiB` (`4K`) / `6.00 GiB` (`256K`)** regardless of `k ∈ {1..4}` — freeing `9.00 GiB` per `256K` request!

<div class="bench-panel bench-panel-wide" aria-label="Stacked bar charts showing full Dory 2.0 4B memory footprint in GiB and zoomed inference state breakdown in MiB">
  <div class="diagram-card" role="img" aria-label="Horizontal stacked bar chart comparing full model weights plus 4K-context inference state across BF16 per_loop (7.95 GiB), BF16 last_loop (7.81 GiB), NVFP4 per_loop (3.54 GiB), and NVFP4 last_loop (3.40 GiB)">
    <svg viewBox="0 0 920 275" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="120.5" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Full Memory Footprint: Weights + Inference State (4K Context, k_max = 4)</text>
      <text x="120.5" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5">EXACT MEASURED ARENA BYTES · 2.352× WEIGHT COMPRESSION (7.67 → 3.26 GiB) · FITS ON 16 GiB RTX 5070 Ti</text>
      <rect x="120.5" y="57.5" width="11" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="136.5" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">Model Weights (2.35× cut)</text>
      <rect x="291.8" y="57.5" width="11" height="9" fill="var(--color-accent)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="307.8" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">KV Cache (4K ctx)</text>
      <rect x="419.1" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="435.1" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">GDP State (56 slots)</text>
      <rect x="562.9" y="57.5" width="11" height="9" fill="var(--color-warn)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="578.9" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">Conv1d State</text>
      <rect x="120.5" y="80.0" width="743.5" height="147.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="120.5" y="241.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0.00 GiB</text>
      <line x1="282.1" y1="80.0" x2="282.1" y2="227.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="282.1" y="241.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">2.00 GiB</text>
      <line x1="443.8" y1="80.0" x2="443.8" y2="227.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="443.8" y="241.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">4.00 GiB</text>
      <line x1="605.4" y1="80.0" x2="605.4" y2="227.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="605.4" y="241.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">6.00 GiB</text>
      <line x1="767.0" y1="80.0" x2="767.0" y2="227.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="767.0" y="241.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">8.00 GiB</text>
      <text x="112.5" y="101.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">BF16 · per_loop</text>
      <rect x="120.5" y="87.7" width="619.6" height="21.3" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="740.1" y="87.7" width="18.9" height="21.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="759.1" y="87.7" width="3.3" height="21.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="762.4" y="87.7" width="1.0" height="21.3" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="768.7" y="101.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">7.95 GiB</text>
      <text x="112.5" y="138.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">BF16 · last_loop</text>
      <rect x="120.5" y="124.5" width="619.6" height="21.3" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="740.1" y="124.5" width="7.6" height="21.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="747.7" y="124.5" width="3.3" height="21.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="751.0" y="124.5" width="1.0" height="21.3" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="757.3" y="138.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">7.81 GiB</text>
      <text x="112.5" y="175.1" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">NVFP4 · per_loop</text>
      <rect x="120.5" y="161.2" width="263.4" height="21.3" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="383.9" y="161.2" width="18.9" height="21.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="402.8" y="161.2" width="3.3" height="21.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="406.2" y="161.2" width="1.0" height="21.3" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="412.4" y="175.1" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">3.54 GiB</text>
      <text x="112.5" y="211.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">NVFP4 · last_loop</text>
      <rect x="120.5" y="198.0" width="263.4" height="21.3" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="383.9" y="198.0" width="7.6" height="21.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="391.5" y="198.0" width="3.3" height="21.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="394.8" y="198.0" width="1.0" height="21.3" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="401.1" y="211.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">3.40 GiB</text>
      <text x="492.3" y="258.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Static Weight + State Footprint (GiB)</text>
    </svg>
  </div>
  <div class="diagram-card" style="margin-top: 1rem;" role="img" aria-label="Horizontal stacked bar chart zooming into 4K-context inference state: per_loop KV cache uses 240.0 MiB plus 42.0 MiB GDP and 3.6 MiB Conv1d (285.6 MiB total), whereas last_loop KV cache collapses to 96.0 MiB plus 42.0 MiB GDP and 3.6 MiB Conv1d (141.6 MiB total), a 2.50x KV reduction">
    <svg viewBox="0 0 920 210" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="149.5" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Inference State Zoom: per_loop vs. last_loop KV Cache (4K, k_max = 4)</text>
      <text x="149.5" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5">KV CACHE 240.0 → 96.0 MiB (2.50×) · TOTAL STATE 285.6 → 141.6 MiB (2.02×) · ZERO LOOP-DEPTH KV SCALING</text>
      <rect x="149.5" y="57.5" width="11" height="9" fill="var(--color-accent)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="165.5" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">NoPE GQA KV Cache (2.50× cut)</text>
      <rect x="342.7" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="358.7" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">GDP State (56 slots · O(1) in T)</text>
      <rect x="552.4" y="57.5" width="11" height="9" fill="var(--color-warn)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="568.4" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">Conv1d State (K=4 · O(1) in T)</text>
      <rect x="149.5" y="80.0" width="714.5" height="82.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="149.5" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0.0 MiB</text>
      <line x1="254.6" y1="80.0" x2="254.6" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="254.6" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50.0 MiB</text>
      <line x1="359.6" y1="80.0" x2="359.6" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="359.6" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100.0 MiB</text>
      <line x1="464.7" y1="80.0" x2="464.7" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="464.7" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150.0 MiB</text>
      <line x1="569.8" y1="80.0" x2="569.8" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="569.8" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200.0 MiB</text>
      <line x1="674.9" y1="80.0" x2="674.9" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="674.9" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">250.0 MiB</text>
      <line x1="779.9" y1="80.0" x2="779.9" y2="162.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="779.9" y="176.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300.0 MiB</text>
      <text x="141.5" y="103.7" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">per_loop KV (15 slots)</text>
      <rect x="149.5" y="88.6" width="504.4" height="23.8" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="653.9" y="88.6" width="88.3" height="23.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="742.1" y="88.6" width="7.6" height="23.8" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="755.7" y="103.7" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">285.6 MiB</text>
      <text x="141.5" y="144.7" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" text-anchor="end">last_loop KV (6 slots)</text>
      <rect x="149.5" y="129.6" width="201.7" height="23.8" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="351.2" y="129.6" width="88.3" height="23.8" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <rect x="439.5" y="129.6" width="7.6" height="23.8" fill="var(--color-warn)" stroke="var(--color-bg)" stroke-width="0.8"/>
      <text x="453.1" y="144.7" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="start">141.6 MiB</text>
      <text x="506.7" y="193.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Inference State Memory (MiB)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Exact arena byte receipts (<code>max_seq_len = 4,096</code>, <code>k_max = 4</code>):</strong> BF16 weights <code>8,232,408,576 B</code> (<code>7.667 GiB</code>) vs. NVFP4 <code>3,499,556,352 B</code> (<code>3.259 GiB</code>, <code>2.352&times;</code> compression). At long contexts where KV dominates, <code>last_loop</code> scales from <code>96.0 MiB</code> (<code>4K</code>) to <code>1.50 GiB</code> (<code>64K</code>, saving <code>2.25 GiB</code> vs. <code>per_loop</code>'s <code>3.75 GiB</code>) and <code>6.00 GiB</code> (<code>256K</code>, saving <code>9.00 GiB</code> vs. <code>15.00 GiB</code>), whilst GDP + Conv1d state stays flat at <code>45.61 MiB</code>.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Configuration<br><span class="th-unit"><code>k_max = 4</code></span></th>
      <th class="num">Weights<br><span class="th-unit">GiB</span></th>
      <th class="num">KV Cache (<code>4K</code>)<br><span class="th-unit">MiB (slots)</span></th>
      <th class="num">GDP + Conv<br><span class="th-unit">MiB (<code>O(1)</code>)</span></th>
      <th class="num">Total State (<code>4K</code>)<br><span class="th-unit">MiB</span></th>
      <th class="num">KV Cache (<code>64K</code>)<br><span class="th-unit">GiB (proj.)</span></th>
      <th class="num">KV Cache (<code>256K</code>)<br><span class="th-unit">GiB (proj.)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>BF16 &middot; <code>per_loop</code></strong></td>
      <td class="num">7.667</td>
      <td class="num">240.00 <span class="cmp-note">(15)</span></td>
      <td class="num">45.61 <span class="cmp-note">(56)</span></td>
      <td class="num">285.61</td>
      <td class="num">3.75</td>
      <td class="num cell-warn-1">15.00</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>BF16 &middot; <code>last_loop</code></strong></td>
      <td class="num">7.667</td>
      <td class="num cell-good-2"><strong>96.00</strong> <span class="cmp-note">(6)</span></td>
      <td class="num">45.61 <span class="cmp-note">(56)</span></td>
      <td class="num cell-good-2"><strong>141.61</strong></td>
      <td class="num cell-good-2"><strong>1.50</strong></td>
      <td class="num cell-good-2"><strong>6.00</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVFP4 &middot; <code>per_loop</code></strong></td>
      <td class="num cell-good-3"><strong>3.259</strong></td>
      <td class="num">240.00 <span class="cmp-note">(15)</span></td>
      <td class="num">45.61 <span class="cmp-note">(56)</span></td>
      <td class="num">285.61</td>
      <td class="num">3.75</td>
      <td class="num cell-warn-1">15.00</td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVFP4 &middot; <code>last_loop</code></strong></td>
      <td class="num cell-good-3"><strong>3.259</strong></td>
      <td class="num cell-good-3"><strong>96.00</strong> <span class="cmp-note">(6)</span></td>
      <td class="num">45.61 <span class="cmp-note">(56)</span></td>
      <td class="num cell-good-3"><strong>141.61</strong></td>
      <td class="num cell-good-3"><strong>1.50</strong></td>
      <td class="num cell-good-3"><strong>6.00</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 5.3 Single-Weight `O(1)` 2-Slab Self-Speculative Rollback {#self-speculative}

Why does Sleek's single-weight self-speculation beat `k = 4` by `1.25×–1.34×` on GeForce where two-model speculation in `llama.cpp` slows down by half? Four tight GPU-resident steps inside `Dory2ForCausalLM.generate_self_speculative(draft_loops=1, verify_loops=4, gamma=3..4)`:

1. **Isolated Draft Sync (`0` verify mutation):** One batched GPU copy (`sleek.cuda.memcpy_batch`) snapshots verify's terminal-loop GDP & `conv1d` states into isolated draft slabs.
2. **Back-to-Back Graphed `k = 1` Drafting:** Native `draft_graph.replay_n(gamma, stream)` executes `γ` cheap `k = 1` steps (`2.3×` faster than `k = 4`) with zero intermediate host synchronisations.
3. **Single-Sweep Batched `M = γ + 1` Verify Graph:** `spec_prepare_verify` stages the `γ` draft tokens on device and rewinds `pos_dev`; a captured PDL `verify_graph` then evaluates all `M = γ + 1` tokens at `k = 4` in one sweep (`b_tile = 8`, `split_k = 1` for provably `0-bit` exact verify parity — reading each weight matrix **once** for all tokens!) whilst snapshotting per-step GDP/conv states in GPU scratch slabs.
4. **Exact Greedy Acceptance & `O(1)` 2-Slab Rollback:** One tiny pinned `int32` readback finds the longest exact match prefix plus the corrected bonus token, and restores the exact post-accepted GDP & `conv1d` state with **two contiguous GPU D2D slab copies** — guaranteeing **`greedy_exact_match = true`** (100% bit-identical to pure `k = 4`).

### 5.4 Quick-Start API, Reproducible Commands & Raw Receipts {#reproduce}

Every primitive kernel ships in **`ologan-sleek`** (`pip install ologan-sleek`, originally benchmarked on `v0.2.3`; the standalone repo targets `ologan-sleek >= 0.3.0`), whilst the standalone BSD-3-Clause Dory 2.0 4B engine, showcase CLI, Modal runner, archival SVG chart generator, and raw JSON receipts live in [`ologan/dory2-4b`](https://github.com/ologan/dory2-4b) — 100% `SLEEK_DSL_BLOCK=torch` clean (zero PyTorch).

#### Minimal Python API (14 Lines, Zero PyTorch) {#quick-start-api}

```python
from dory2 import Dory2ForCausalLM  # from ologan/dory2-4b (BSD-3-Clause, ologan-sleek >= 0.3.0)

# Loads official ModelOpt NVFP4+MXFP8 checkpoint (3.26 GiB) directly into static Blackwell arenas
model = Dory2ForCausalLM.from_pretrained(
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4",
    kv_cache_mode="per_loop",   # use "last_loop" for 2.5× smaller KV cache (96 MiB at 4K)
    max_seq_len=4096,
)
prompt_ids = model.tokenizer.encode("A train travels 180 km in 2.5 hours. Average speed in km/h?\nAnswer:")

fast_ids = model.generate(prompt_ids, num_loops=1, max_new_tokens=64)  # 52 eff. layers (473 5090 / 277 5070 Ti / 521 B200 / 531 B300)
deep_ids = model.generate(prompt_ids, num_loops=4, max_new_tokens=64)  # 124 eff. layers (203 5090 / 117 5070 Ti / 219 B200 / 223 B300)
spec_ids, stats = model.generate_self_speculative(
    prompt_ids, draft_loops=1, verify_loops=4, gamma=3, max_new_tokens=64, return_stats=True,
)
print(model.tokenizer.decode(spec_ids), f"| accept={stats['acceptance_rate']:.1%}")
```

#### Reproducible Commands (Desktop RTX 50-Series or Datacenter B200/B300) {#repro-commands}

```bash
# 0. Clone standalone BSD-3-Clause repo & install (zero PyTorch; ologan-sleek >= 0.3.0)
git clone https://github.com/ologan/dory2-4b.git && cd dory2-4b
pip install -e .

# 1. Instant 5-second smoke test (synthetic 6-layer mini checkpoint — no 3.5 GB download!)
SLEEK_DSL_BLOCK=torch python3 showcase/run.py --mini --precision nvfp4 --loops 1,4

# 2. Full RTX 50-series local matrix (k=1..4, graphed prefill, self-spec, batch Pareto)
SLEEK_DSL_BLOCK=torch python3 scripts/run_modal_dory2_b200_opt.py \
    --mode full_matrix --local-dry-run --use-hf-cache \
    --out-json results/results_dory2_rtx5070ti_opt_v023.json

# 3. Air-gapped Modal B200 (sm_100a) & B300 (sm_103a) offline CPU bundle build + full max-VRAM matrix
SLEEK_DSL_BLOCK=torch python3 scripts/run_modal_dory2_b200_opt.py \
    --mode full_matrix --cpu-smoke --build-bundle --verify-bundle --target sm_100a --workers 32
SLEEK_DSL_BLOCK=torch python3 scripts/run_modal_dory2_b200_opt.py \
    --mode full_matrix --run-b200 --max-usd 0.85 --timeout 360 --bound-timeout \
    --out-json results/results_dory2_b200_opt_v023.json
SLEEK_DSL_BLOCK=torch python3 scripts/run_modal_dory2_b200_opt.py \
    --mode full_matrix --cpu-smoke --build-bundle --verify-bundle --target sm_103a --workers 32
SLEEK_DSL_BLOCK=torch python3 scripts/run_modal_dory2_b200_opt.py \
    --mode full_matrix --run-b300 --max-usd 1.25 --timeout 480 --bound-timeout \
    --out-json results/results_dory2_b300_opt_v023.json

# 4. Regenerate all 12 archival SVGs from raw v0.2.3 receipts (GeForce + Datacenter)
python3 scripts/plot_pareto_charts.py \
    --rtx5070ti-full results/results_dory2_rtx5070ti_opt_v023.json \
    --rtx5070ti-pareto results/results_dory2_rtx5070ti_pareto_v023.json \
    --rtx5070ti-pp2048 results/results_dory2_rtx5070ti_pp2048_v023.json \
    --rtx5090-full results/results_dory2_rtx5090_opt_v023.json \
    --rtx5090-pareto results/results_dory2_rtx5090_pareto_v023.json \
    --rtx5090-pp2048 results/results_dory2_rtx5090_pp2048_v023.json \
    --b200-full results/results_dory2_b200_opt_v023.json \
    --b200-pp2048 results/results_dory2_b200_pp2048_v023.json \
    --b300-full results/results_dory2_b300_opt_v023.json \
    --b300-pp2048 results/results_dory2_b300_pp2048_v023.json \
    --out-dir ./figures

# 5. Pure-CPU $0 unit suite
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest -q tests/test_dory2_cpu.py
```

#### Source Code, External Baselines & Raw Receipts {#receipts}

- **Dory 2.0 4B standalone BSD-3-Clause repo (engine, runners, docs &amp; archival chart generator):** [`ologan/dory2-4b`](https://github.com/ologan/dory2-4b) ([`dory2/model.py`](https://github.com/ologan/dory2-4b/blob/main/dory2/model.py), [`dory2/nvfp4_tcgen05.py`](https://github.com/ologan/dory2-4b/blob/main/dory2/nvfp4_tcgen05.py), [`showcase/run.py`](https://github.com/ologan/dory2-4b/blob/main/showcase/run.py), [`scripts/run_modal_dory2_b200_opt.py`](https://github.com/ologan/dory2-4b/blob/main/scripts/run_modal_dory2_b200_opt.py), [`scripts/plot_pareto_charts.py`](https://github.com/ologan/dory2-4b/blob/main/scripts/plot_pareto_charts.py), [`docs/REPORT.md`](https://github.com/ologan/dory2-4b/blob/main/docs/REPORT.md), [`docs/VLLM_PARITY.md`](https://github.com/ologan/dory2-4b/blob/main/docs/VLLM_PARITY.md)).
- **Official NVIDIA checkpoints & paper:** [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) (`3.52 GB`), [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) (`8.23 GB`), and [arXiv:2610.12582](https://arxiv.org/abs/2610.12582).
- **External `llama.cpp` RTX 5090 reference:** SuperBolt Labs [`superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF`](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) benchmarked on [`ggml-org/llama.cpp#32766`](https://github.com/ggml-org/llama.cpp/pull/32766).
- **Official NVIDIA vLLM parity reference:** [`fladhak/vllm@dory2-rebase-20261103`](https://github.com/fladhak/vllm/tree/dory2-rebase-20261103) (PR [`vllm-project/vllm#69214`](https://github.com/vllm-project/vllm/pull/69214), commit `ff70447f`), verified in [`results_dory2_vllm_parity.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_vllm_parity.json).
- **Sleek `v0.2.3` GeForce raw receipts:** [`results_dory2_rtx5090_opt_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_opt_v023.json) (RTX 5090 `575 W` `B=1`, prefill &amp; self-spec), [`results_dory2_rtx5090_pareto_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pareto_v023.json) (`B=1..512` `k=1..4` Pareto), [`results_dory2_rtx5090_pp2048_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_pp2048_v023.json) (`pp128..pp2048` exact prefill), [`results_dory2_rtx5090_tuning_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5090_tuning_v023.json) (L2 persist &amp; TC crossover), [`results_dory2_rtx5070ti_opt_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5070ti_opt_v023.json), [`results_dory2_rtx5070ti_pareto_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5070ti_pareto_v023.json) (`B=1..192` NVFP4 TC), and [`results_dory2_rtx5070ti_pp2048_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_rtx5070ti_pp2048_v023.json).
- **Sleek `v0.2.3` Datacenter raw receipts:** [`results_dory2_b200_opt_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b200_opt_v023.json) (air-gapped B200 `sm_100a`, `B=1..3,328`), [`results_dory2_b200_pp2048_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b200_pp2048_v023.json), [`results_dory2_b300_opt_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b300_opt_v023.json) (air-gapped B300 SXM6 AC `sm_103a`, `B=1..4,992`), and [`results_dory2_b300_pp2048_v023.json`](https://github.com/ologan/dory2-4b/blob/main/results/results_dory2_b300_pp2048_v023.json).
