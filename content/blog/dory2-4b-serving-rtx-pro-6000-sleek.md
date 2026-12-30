---
title: "Serving Dory 2.0 4B at Scale with Sleek v0.3.1: 25× Faster Prefill, 26× Batched Decode, and RTX PRO 6000 Blackwell"
slug: "dory2-4b-serving-rtx-pro-6000-sleek"
date: 2026-12-29T15:30:00+01:00
draft: false
unlisted: false
description: "Sleek v0.3.1 + BSD-3 ologan/dory2-4b break three Dory 2.0 serving walls on RTX 5070 Ti, 5090, and PRO 6000: 25× faster graphed prefill, 26× decode, **1,664 sessions** at **24.4k tok/s**."
ogImage: "/images/dory2-4b-blackwell-elr-og.jpg"
displayTags: ["sleek", "blackwell", "dory2", "nvfp4", "elr", "rtxpro6000", "rtx5090", "rtx5070ti"]
---
**Sleek `v0.3.1` and standalone BSD-3 [ologan/dory2-4b](https://github.com/ologan/dory2-4b) turn Dory 2.0 4B from a `B = 1` demo into a real server across all three Blackwell SKUs:** short and prefix-cached TTFT drops **17×–25×** (`7.65 ms` on RTX PRO 6000, `8.01 ms` on RTX 5090, `11.87 ms` on RTX 5070 Ti), continuous batching scales decode **25.3×–26.6×**, and a single 600 W / 96 GiB **NVIDIA RTX PRO 6000 Blackwell Workstation** holds **1,664 sessions** at **24,448 tok/s**.

<div class="bench-panel" aria-label="Hero two-panel chart comparing ungraphed eager versus Sleek v0.3.1 segment-graphed TTFT across RTX 5070 Ti, RTX 5090, and RTX PRO 6000 Blackwell, plus 96 GiB max-VRAM headroom">
  <div class="diagram-card" role="img" aria-label="Left panel: normalised prefill latency showing Sleek v0.3.1 cuts k=2 TTFT across all three Blackwell GPUs — 96-token prompts by 25.0x on RTX 5070 Ti (11.87 ms), 17.0x on RTX 5090 (8.01 ms), and 21.4x on PRO 6000 (7.65 ms); 2048+64 prefix-cached prompts by 21.3x, 17.7x, and 19.8x; and 3,200-token RAG prompts by 2.8x, 2.1x, and 3.0x. Right panel: RTX PRO 6000 WS unlocks 1,664 concurrent sessions (3.47x RTX 5090 v0.3.1 B=480 under the 96% VRAM guard; 3.25x v0.2.3 B=512) and 24.4k tok/s peak k=1 decode (+13.0% over RTX 5090 v0.3.1 21.6k).">
    <svg viewBox="0 0 860 390" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <!-- Left Panel: TTFT Collapse (All 3 GPUs on v0.3.1) -->
      <text x="16" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">TTFT Collapse: Eager vs. Segment-Graphed</text>
      <text x="16" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">NVFP4 · k = 2 · v0.3.1 · NORMALISED TO EAGER = 100% (SHORTER IS FASTER)</text>
      <rect x="16" y="51" width="11" height="8" fill="var(--color-ink-slate)" fill-opacity="0.45" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="31" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Eager baseline (ungraphed)</text>
      <rect x="176" y="51" width="11" height="8" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="191" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek v0.3.1 graphed</text>
      <rect x="152.0" y="68" width="244.0" height="276.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="152.0" y="356.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">0%</text>
      <line x1="213.0" y1="68" x2="213.0" y2="344.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="213.0" y="356.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">25%</text>
      <line x1="274.0" y1="68" x2="274.0" y2="344.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="274.0" y="356.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">50%</text>
      <line x1="335.0" y1="68" x2="335.0" y2="344.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="335.0" y="356.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">75%</text>
      <text x="396.0" y="356.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">100%</text>
      <text x="274.0" y="373" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8" text-anchor="middle">Relative Prefill Latency (% of Eager · lower is better)</text>
      <!-- Group 1: 96 tok -->
      <text x="145.0" y="88.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">96 tok · RTX 5070 Ti</text>
      <rect x="152.0" y="75.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="82.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">296.7 ms</text>
      <rect x="152.0" y="85.5" width="9.8" height="10" fill="var(--color-ok)"/>
      <text x="166.8" y="93.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">11.87 ms (25.0×)</text>
      <text x="145.0" y="116.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">96 tok · RTX 5090</text>
      <rect x="152.0" y="103.5" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="110.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">136.2 ms</text>
      <rect x="152.0" y="114.0" width="14.4" height="10" fill="var(--color-ok)"/>
      <text x="171.4" y="122.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">8.01 ms (17.0×)</text>
      <text x="145.0" y="145.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">96 tok · PRO 6000</text>
      <rect x="152.0" y="132.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="139.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">164.0 ms</text>
      <rect x="152.0" y="142.5" width="11.4" height="10" fill="var(--color-ok)"/>
      <text x="168.4" y="150.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">7.65 ms (21.4×)</text>
      <line x1="16" y1="159.5" x2="396.0" y2="159.5" stroke="var(--color-border-strong)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Group 2: 2048+64 -->
      <text x="145.0" y="179.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2048+64 · RTX 5070 Ti</text>
      <rect x="152.0" y="166.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="173.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">317.7 ms</text>
      <rect x="152.0" y="176.5" width="11.5" height="10" fill="var(--color-ok)"/>
      <text x="168.5" y="184.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">14.95 ms (21.3×)</text>
      <text x="145.0" y="207.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2048+64 · RTX 5090</text>
      <rect x="152.0" y="194.5" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="201.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">170.8 ms</text>
      <rect x="152.0" y="205.0" width="13.8" height="10" fill="var(--color-ok)"/>
      <text x="170.8" y="213.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">9.67 ms (17.7×)</text>
      <text x="145.0" y="236.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">2048+64 · PRO 6000</text>
      <rect x="152.0" y="223.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="230.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">179.3 ms</text>
      <rect x="152.0" y="233.5" width="12.3" height="10" fill="var(--color-ok)"/>
      <text x="169.3" y="241.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">9.05 ms (19.8×)</text>
      <line x1="16" y1="250.5" x2="396.0" y2="250.5" stroke="var(--color-border-strong)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Group 3: 3,200 RAG -->
      <text x="145.0" y="270.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3,200 RAG · RTX 5070 Ti</text>
      <rect x="152.0" y="257.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="264.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">635.2 ms</text>
      <rect x="152.0" y="267.5" width="87.1" height="10" fill="var(--color-ok)"/>
      <text x="244.1" y="275.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">226.8 ms (2.8×)</text>
      <text x="145.0" y="298.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3,200 RAG · RTX 5090</text>
      <rect x="152.0" y="285.5" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="292.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">279.5 ms</text>
      <rect x="152.0" y="296.0" width="114.2" height="10" fill="var(--color-ok)"/>
      <text x="271.2" y="304.1" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">130.8 ms (2.1×)</text>
      <text x="145.0" y="327.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">3,200 RAG · PRO 6000</text>
      <rect x="152.0" y="314.0" width="244.0" height="9" fill="var(--color-ink-slate)" fill-opacity="0.38"/>
      <text x="391.0" y="321.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="end">355.3 ms</text>
      <rect x="152.0" y="324.5" width="81.3" height="10" fill="var(--color-ok)"/>
      <text x="238.3" y="332.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">118.3 ms (3.0×)</text>
      <line x1="422" y1="16" x2="422" y2="374" stroke="var(--color-border)" stroke-width="0.9"/>
      <!-- Right Panel: 96 GiB Blackwell Headroom (All 3 GPUs on v0.3.1) -->
      <text x="442" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">What 96 GiB Unlocks on Blackwell</text>
      <text x="442" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6">MAX-VRAM SERVING · v0.3.1 (NVFP4 TC · seq = 256 · k = 1 PEAK)</text>
      <text x="442" y="64" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="9" font-weight="600">A. Max Concurrent Sessions (B)</text>
      <rect x="562.0" y="74" width="212.0" height="102" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="562.0" y="188" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0</text>
      <line x1="622.6" y1="74" x2="622.6" y2="176" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="622.6" y="188" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">500</text>
      <line x1="683.1" y1="74" x2="683.1" y2="176" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="683.1" y="188" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">1,000</text>
      <line x1="743.7" y1="74" x2="743.7" y2="176" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="743.7" y="188" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">1,500</text>
      <text x="555.0" y="97.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">RTX 5070 Ti (16 GiB)</text>
      <rect x="562.0" y="85.0" width="23.3" height="17" fill="var(--color-bar-3)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <text x="590.3" y="96.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6" font-weight="600">192</text>
      <text x="555.0" y="128.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">RTX 5090 (32 GiB)</text>
      <rect x="562.0" y="116.0" width="58.1" height="17" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <rect x="620.1" y="116.4" width="3.9" height="16.2" fill="none" stroke="var(--color-ink-slate)" stroke-width="0.8" stroke-dasharray="2 1.5"/>
      <text x="628.8" y="127.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600">480* <tspan fill="var(--color-text-muted-accessible)" font-weight="400" font-size="7.6">(512 v0.2.3)</tspan></text>
      <text x="555.0" y="159.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">PRO 6000 WS (96 GiB)</text>
      <rect x="562.0" y="147.0" width="201.6" height="17" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <text x="757.6" y="158.8" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="8.6" font-weight="600" text-anchor="end">1,664 (3.47×*)</text>
      <text x="442" y="216" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="9" font-weight="600">B. Peak k = 1 Aggregate Decode (tok/s)</text>
      <rect x="562.0" y="226" width="212.0" height="102" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="562.0" y="340" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">0</text>
      <line x1="643.5" y1="226" x2="643.5" y2="328" stroke="var(--color-accent)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="643.5" y="340" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.4" font-weight="700" text-anchor="middle">10k</text>
      <line x1="725.1" y1="226" x2="725.1" y2="328" stroke="var(--color-border)" stroke-width="0.9"/>
      <text x="725.1" y="340" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">20k</text>
      <text x="555.0" y="249.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">RTX 5070 Ti (v0.3.1)</text>
      <rect x="562.0" y="237.0" width="81.6" height="17" fill="var(--color-bar-3)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <text x="648.6" y="248.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600">10.0k</text>
      <text x="555.0" y="280.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">RTX 5090 (v0.3.1)</text>
      <rect x="562.0" y="268.0" width="176.4" height="17" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <text x="732.4" y="279.8" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">21.6k (B=480)</text>
      <text x="555.0" y="311.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="end">PRO 6000 WS (v0.3.1)</text>
      <rect x="562.0" y="299.0" width="199.3" height="17" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.5"/>
      <text x="755.3" y="310.8" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">24.4k (+13.0%)</text>
      <text x="648" y="359" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">*v0.3.1 96% VRAM guard caps RTX 5090 at B=480 (512 max-packed in v0.2.3 → 3.25×)</text>
      <text x="648" y="373" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">10k crossed by 5070 Ti (k=1), 5090 (k=1..3) &amp; ALL k=1..4 on PRO 6000</text>
      <rect x="780" y="145" width="66" height="22" rx="2" fill="var(--color-ok-tint)" stroke="var(--color-ok-border)" stroke-width="0.8"/>
      <text x="813" y="159" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="700" text-anchor="middle">89/95 GiB</text>
      <rect x="780" y="297" width="66" height="22" rx="2" fill="var(--color-ok-tint)" stroke="var(--color-ok-border)" stroke-width="0.8"/>
      <text x="813" y="311" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="700" text-anchor="middle">k=4: 10.3k</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Hardware (all live on Sleek <code>v0.3.1</code>):</strong> Stock 600 W NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GiB GDDR7 ECC, 188 SMs, 128 MiB L2, CUDA 13.5), stock 575 W RTX 5090 (32 GiB GDDR7, 170 SMs, 96 MiB L2, CUDA 13.4), and RTX 5070 Ti (300 W, 16 GiB GDDR7, 70 SMs, 48 MiB L2, CUDA 13.5). Eager baselines are ungraphed direct / 2-chunk prefill on the same GPU. Zero PyTorch (<code>SLEEK_DSL_BLOCK=torch</code>, <code>torch_loaded: false</code>).</p>
</div>

In [yesterday's post](/blog/dory2-4b-blackwell-sleek/), Sleek `v0.2.3` beat `llama.cpp` PR #32766 on single-user RTX 5090 decode and prefill. Turning that `B = 1` demo into a real inference server, however, ran straight into **three serving walls**: chunked prefill broke the Gated DeltaProduct (GDP) depthwise convolution state, arbitrary RAG and multi-turn prompt lengths fell back to eager Python dispatch, and 16–32 GiB GeForce VRAM capped concurrency at B = 192–512. Sleek `v0.3.1` and [github.com/ologan/dory2-4b](https://github.com/ologan/dory2-4b) knock down all three across the entire Blackwell ladder — clearing 10,000 tok/s across every loop count `k = 1..4` on a single 96 GiB workstation GPU.

## 1. RTX PRO 6000 Blackwell (600 W): Same `B = 1` Bandwidth, 3.47× More Sessions {#rtx-pro-6000}

The physics of the workstation SKU are refreshingly transparent. Measured on a stock **600 W NVIDIA RTX PRO 6000 Blackwell Workstation Edition** (not the 300 W Max-Q variant), its **1.79 TB/s GDDR7 ECC** bandwidth matches the stock **575 W RTX 5090** almost byte for byte — so bandwidth-bound `B = 1` decode on matched **Sleek `v0.3.1`** lands in the same bracket (246.0 vs. 251.9 tok/s opt at `k = 3`, and 462.3 vs. 475.8 tok/s opt — 444.4 vs. 458.2 Pareto — at `k = 1`). Where the PRO 6000 pulls cleanly ahead is everywhere compute, cache, and capacity matter: **188 SMs (+10.6% vs. RTX 5090's 170)**, **128 MiB L2 (+33.3% vs. 96 MiB)**, and **96 GiB (95.0 GiB usable) ECC VRAM**. That pushes `pp2048` **+8.8%–+8.9% faster** at matched `v0.3.1` (42,123 vs. 38,715 tok/s at `k = 1`, 28,190 vs. 25,891 at `k = 2`, 21,179 vs. 19,443 at `k = 3`, 16,958 vs. 15,566 at `k = 4`) and scales serving headroom from B = 480 under the `v0.3.1` 96% VRAM guard (B = 512 max-packed in `v0.2.3`) to **B = 1,664** (89.0 / 95.0 GiB allocated — **3.47×** vs. `v0.3.1` B = 480, **3.25×** vs. `v0.2.3` B = 512).

<div class="bench-panel" aria-label="RTX PRO 6000 Blackwell Workstation linear scaling curves from B=1 to B=1,664 and pp2048 prefill ladder">
  <div class="diagram-card" role="img" aria-label="Left panel: fixed linear x-axis decode throughput on RTX PRO 6000 WS across B=1 to B=1,664 for k=1 (24,448 tok/s), k=2 (16,741), k=3 (12,722), and k=4 (10,266), all clearing 10,000 tok/s with vertical dashed markers at RTX 5070 Ti max B=192 and RTX 5090 max B=480 (v0.3.1 96% guard; 512 in v0.2.3). Right panel: pp2048 prefill ladder comparing RTX PRO 6000 WS, RTX 5090, and RTX 5070 Ti all on Sleek v0.3.1.">
    <svg viewBox="0 0 860 388" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <!-- Left Panel: Fixed Linear X-Axis Scaling -->
      <text x="54" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">RTX PRO 6000 WS: Decode Scaling (Linear B)</text>
      <text x="54" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">600 W · 96 GiB GDDR7 ECC · 188 SMs · FIXED LINEAR X-AXIS (B = 1..1,664)</text>
      <line x1="54" y1="55" x2="72" y2="55" stroke="var(--color-ok)" stroke-width="2.2"/>
      <text x="77" y="58" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">k=1 (24,448 tok/s)</text>
      <line x1="256" y1="55" x2="274" y2="55" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5"/>
      <text x="279" y="58" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">k=2 (16,741 tok/s)</text>
      <line x1="54" y1="71" x2="72" y2="71" stroke="var(--color-accent)" stroke-width="2.2"/>
      <text x="77" y="74" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">k=3 (12,722 tok/s)</text>
      <line x1="256" y1="71" x2="274" y2="71" stroke="var(--color-bar-2)" stroke-width="1.9" stroke-dasharray="2.8 2.4"/>
      <text x="279" y="74" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">k=4 (10,266 tok/s)</text>
      <rect x="54.0" y="92.0" width="424.0" height="236.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="47.0" y="331.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0</text>
      <line x1="54.0" y1="283.5" x2="478.0" y2="283.5" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="286.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">5k</text>
      <line x1="54.0" y1="238.9" x2="478.0" y2="238.9" stroke="var(--color-accent)" stroke-width="1.25" stroke-dasharray="5 3" stroke-opacity="0.82"/>
      <rect x="20" y="231.4" width="29" height="15" rx="2" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="0.8"/>
      <text x="34.5" y="242.1" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="700" text-anchor="middle">10k</text>
      <text x="472.0" y="249.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.7" font-weight="600" text-anchor="end">10k ref — cleared by all k=1..4</text>
      <line x1="54.0" y1="194.4" x2="478.0" y2="194.4" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="197.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">15k</text>
      <line x1="54.0" y1="149.9" x2="478.0" y2="149.9" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="153.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">20k</text>
      <line x1="54.0" y1="105.4" x2="478.0" y2="105.4" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="108.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">25k</text>
      <text x="54.0" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">0</text>
      <line x1="180.2" y1="92.0" x2="180.2" y2="328.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="180.2" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">512</text>
      <line x1="306.4" y1="92.0" x2="306.4" y2="328.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="306.4" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">1,024</text>
      <line x1="432.6" y1="92.0" x2="432.6" y2="328.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="432.6" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">1,536</text>
      <line x1="101.3" y1="92.0" x2="101.3" y2="328.0" stroke="var(--color-ink-slate)" stroke-opacity="0.65" stroke-width="1.0" stroke-dasharray="3 2.5"/>
      <text x="105.3" y="105.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="start">5070 Ti max</text>
      <text x="105.3" y="114.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="start">(B=192)</text>
      <line x1="172.3" y1="92.0" x2="172.3" y2="328.0" stroke="var(--color-ink-slate)" stroke-opacity="0.65" stroke-width="1.0" stroke-dasharray="3 2.5"/>
      <text x="176.3" y="105.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="start">5090 max</text>
      <text x="176.3" y="114.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="start">(B=480/512)</text>
      <polyline points="54.2,324.0 55.0,314.7 56.0,305.6 57.9,289.8 61.9,261.5 69.8,216.1 77.7,188.2 85.6,170.9 101.3,156.8 117.1,140.7 132.9,139.4 148.7,130.1 156.5,137.7 164.4,133.7 168.4,132.1 172.3,130.6 180.2,129.7 184.2,132.6 188.1,130.9 192.0,129.4 196.0,127.8 211.8,121.5 243.3,118.6 274.9,114.5 306.4,122.5 369.5,116.1 401.1,114.1 432.6,112.5 464.2,110.3" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="54.2" cy="324.0" r="2.7" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="69.8" cy="216.1" r="2.7" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="101.3" cy="156.8" r="2.7" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="180.2" cy="129.7" r="2.7" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="306.4" cy="122.5" r="2.7" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="464.2" cy="110.3" r="2.7" fill="var(--color-ok)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <text x="462.2" y="103.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="end">24.4k</text>
      <polyline points="54.2,325.2 55.0,318.4 56.0,312.7 57.9,301.7 61.9,282.2 69.8,251.8 77.7,232.9 85.6,221.2 101.3,211.4 117.1,200.4 132.9,199.0 148.7,192.8 156.5,197.8 164.4,195.2 168.4,194.2 172.3,193.1 180.2,192.7 184.2,194.2 188.1,193.1 192.0,192.1 196.0,191.1 211.8,186.8 243.3,184.8 274.9,181.8 306.4,187.5 369.5,183.1 401.1,181.6 432.6,180.5 464.2,178.9" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="54.2" cy="325.2" r="2.7" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="69.8" cy="251.8" r="2.7" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="101.3" cy="211.4" r="2.7" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="180.2" cy="192.7" r="2.7" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="306.4" cy="187.5" r="2.7" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="464.2" cy="178.9" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <text x="462.2" y="172.9" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="end">16.7k</text>
      <polyline points="54.2,325.9 55.0,320.7 56.0,316.4 57.9,307.9 61.9,293.1 69.8,270.3 77.7,256.0 85.6,247.1 101.3,239.3 117.1,231.2 132.9,229.9 148.7,225.4 156.5,229.1 164.4,227.2 168.4,226.4 172.3,225.6 180.2,225.3 184.2,226.3 188.1,225.5 192.0,224.8 196.0,224.0 211.8,220.8 243.3,219.3 274.9,216.9 306.4,221.4 369.5,217.8 401.1,216.7 432.6,215.9 464.2,214.7" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="54.2" cy="325.9" r="2.7" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="69.8" cy="270.3" r="2.7" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="101.3" cy="239.3" r="2.7" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="180.2" cy="225.3" r="2.7" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="306.4" cy="221.4" r="2.7" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="464.2" cy="214.7" r="2.7" fill="var(--color-accent)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <text x="462.2" y="208.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="end">12.7k</text>
      <polyline points="54.2,326.3 55.0,322.1 56.0,318.7 57.9,311.7 61.9,299.8 69.8,281.6 77.7,270.1 85.6,262.9 101.3,256.5 117.1,250.1 132.9,248.9 148.7,245.3 156.5,248.2 164.4,246.7 168.4,246.1 172.3,245.5 180.2,245.2 184.2,246.0 188.1,245.3 192.0,244.7 196.0,244.1 211.8,241.6 243.3,240.3 274.9,238.4 306.4,242.0 369.5,239.2 401.1,238.3 432.6,237.6 464.2,236.6" stroke="var(--color-bar-2)" stroke-width="1.9" stroke-dasharray="2.8 2.4" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="54.2" cy="326.3" r="2.7" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="69.8" cy="281.6" r="2.7" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="101.3" cy="256.5" r="2.7" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="180.2" cy="245.2" r="2.7" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="306.4" cy="242.0" r="2.7" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="464.2" cy="236.6" r="2.7" fill="var(--color-bar-2)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <text x="462.2" y="230.6" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="end">10.3k</text>
      <text x="266.0" y="362" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">Concurrent Sessions (B · fixed linear scale · max = 1,664)</text>
      <line x1="504" y1="16" x2="504" y2="372" stroke="var(--color-border)" stroke-width="0.9"/>
      <!-- Right Panel: pp2048 Prefill Ladder -->
      <text x="524" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">pp2048 Prefill Ladder (k = 1..4)</text>
      <text x="524" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">T = 2,048 · NVFP4 TC · CUDA GRAPHED (tok/s)</text>
      <rect x="524" y="51" width="10" height="8" fill="var(--color-ok)"/>
      <text x="538" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">PRO 6000 (v0.3.1)</text>
      <rect x="650" y="51" width="10" height="8" fill="var(--color-ink-slate)"/>
      <text x="664" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">RTX 5090 (v0.3.1)</text>
      <rect x="524" y="67" width="10" height="8" fill="var(--color-bar-3)"/>
      <text x="538" y="74.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">RTX 5070 Ti (v0.3.1 · 300 W)</text>
      <rect x="564.0" y="92.0" width="276.0" height="236.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="564.0" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">0</text>
      <line x1="622.1" y1="92.0" x2="622.1" y2="328.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="622.1" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">10k</text>
      <line x1="680.2" y1="92.0" x2="680.2" y2="328.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="680.2" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">20k</text>
      <line x1="738.3" y1="92.0" x2="738.3" y2="328.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="738.3" y="342.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" font-weight="400" text-anchor="middle">30k</text>
      <line x1="796.4" y1="92.0" x2="796.4" y2="328.0" stroke="var(--color-accent)" stroke-width="0.8" stroke-dasharray="4 3"/>
      <text x="796.4" y="342.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.4" font-weight="700" text-anchor="middle">40k</text>
      <text x="557.0" y="124.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">k=1</text>
      <rect x="564.0" y="100.0" width="244.8" height="12" fill="var(--color-ok)"/>
      <text x="812.8" y="109.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">42.1k</text>
      <rect x="564.0" y="115.0" width="225.0" height="12" fill="var(--color-ink-slate)"/>
      <rect x="791.0" y="115.5" width="28.0" height="11" rx="1.5" fill="var(--color-bg)" fill-opacity="0.92"/>
      <text x="793.0" y="124.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">38.7k</text>
      <rect x="564.0" y="130.0" width="126.3" height="12" fill="var(--color-bar-3)"/>
      <text x="694.3" y="139.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">21.7k</text>
      <line x1="564.0" y1="151.0" x2="840.0" y2="151.0" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
      <text x="557.0" y="183.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">k=2</text>
      <rect x="564.0" y="159.0" width="163.8" height="12" fill="var(--color-ok)"/>
      <text x="731.8" y="168.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">28.2k</text>
      <rect x="564.0" y="174.0" width="150.4" height="12" fill="var(--color-ink-slate)"/>
      <text x="718.4" y="183.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">25.9k</text>
      <rect x="564.0" y="189.0" width="84.5" height="12" fill="var(--color-bar-3)"/>
      <text x="652.5" y="198.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">14.5k</text>
      <line x1="564.0" y1="210.0" x2="840.0" y2="210.0" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
      <text x="557.0" y="242.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">k=3</text>
      <rect x="564.0" y="218.0" width="123.1" height="12" fill="var(--color-ok)"/>
      <text x="691.1" y="227.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">21.2k (+8.9%)</text>
      <rect x="564.0" y="233.0" width="113.0" height="12" fill="var(--color-ink-slate)"/>
      <text x="681.0" y="242.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">19.4k</text>
      <rect x="564.0" y="248.0" width="63.5" height="12" fill="var(--color-bar-3)"/>
      <text x="631.5" y="257.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">10.9k</text>
      <line x1="564.0" y1="269.0" x2="840.0" y2="269.0" stroke="var(--color-border)" stroke-width="0.8" stroke-dasharray="3 3"/>
      <text x="557.0" y="301.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">k=4</text>
      <rect x="564.0" y="277.0" width="98.5" height="12" fill="var(--color-ok)"/>
      <text x="666.5" y="286.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.8" font-weight="600">17.0k</text>
      <rect x="564.0" y="292.0" width="90.4" height="12" fill="var(--color-ink-slate)"/>
      <text x="658.4" y="301.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">15.6k</text>
      <rect x="564.0" y="307.0" width="50.8" height="12" fill="var(--color-bar-3)"/>
      <text x="618.8" y="316.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.8" font-weight="400">8.7k</text>
      <text x="702.0" y="362" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.7" text-anchor="middle">Prefill Throughput at T = 2,048 (tok/s →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Fixed linear scaling:</strong> Over two-thirds of the PRO 6000's concurrency axis (B = 480 → 1,664 on <code>v0.3.1</code>; B = 512 max-packed on <code>v0.2.3</code>) lies past the RTX 5090's 32 GiB wall. All four ELR curves (<code>k = 1..4</code>) clear 10,000 tok/s at B = 1,664 (24.4k, 16.7k, 12.7k, 10.3k; +13.0%–+13.6% over RTX 5090 <code>v0.3.1</code> B = 480 peaks, +11.7%–+12.4% vs. <code>v0.2.3</code> B = 512).</p>
</div>

<div class="callout">
<p><strong>Key finding — architecture, not compiler noise:</strong> On identical silicon, upgrading RTX 5070 Ti and RTX 5090 from <code>v0.2.3</code> (CuTe DSL <code>4.9.0</code>) to <code>v0.3.1</code> (CuTe DSL <code>4.9.1</code>, <code>sm_120a</code>) leaves graphed <code>B = 1</code> and <code>pp2048</code> nearly flat — and makes ungraphed eager prefill on RTX 5070 Ti <strong>14%–18% slower</strong> (<code>0.84×–0.88×</code>) — <strong>proving the big 17×–25× prefill jump comes from our new Dory 2.0 serving architecture rather than compiler noise.</strong></p>
</div>

First, the same-GPU `v0.2.3 → v0.3.1` baseline across both RTX 5070 Ti and RTX 5090 confirms that existing graphed decode and fixed-length `pp2048` paths move only within a few percent:

<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>Metric (Same-GPU <code>v0.2.3</code> → <code>v0.3.1</code>)</th>
<th class="num"><code>v0.2.3</code><br><span class="th-unit">tok/s</span></th>
<th class="num"><code>v0.3.1</code><br><span class="th-unit">tok/s</span></th>
<th class="num">Delta<br><span class="th-unit">v0.2.3 → v0.3.1</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap">RTX 5070 Ti <code>B = 1</code> opt decode · <code>k = 1</code></td><td class="num">277.4</td><td class="num">277.1</td><td class="num">−0.1%</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>B = 1</code> opt decode · <code>k = 2</code></td><td class="num">182.1</td><td class="num cell-good-2">193.2</td><td class="num cell-good-2">+6.1%</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>B = 1</code> opt decode · <code>k = 4</code></td><td class="num">117.5</td><td class="num cell-good-1">120.3</td><td class="num cell-good-1">+2.4%</td></tr>
<tr><td class="nowrap">RTX 5070 Ti Max-VRAM <code>B = 192</code> · <code>k = 1</code></td><td class="num">9,718</td><td class="num cell-good-2">10,012</td><td class="num cell-good-2">+3.0% (crosses 10k)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti Max-VRAM <code>B = 192</code> · <code>k = 4</code></td><td class="num">4,043</td><td class="num cell-good-2">4,233</td><td class="num cell-good-2">+4.7%</td></tr>
<tr><td class="nowrap">RTX 5090 <code>B = 1</code> opt decode · <code>k = 1</code></td><td class="num">472.6</td><td class="num cell-good-1">475.8</td><td class="num cell-good-1">+0.7% (0-bit exact)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>B = 1</code> opt decode · <code>k = 2</code></td><td class="num">328.2</td><td class="num cell-good-1">329.7</td><td class="num cell-good-1">+0.5% (0-bit exact)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>B = 1</code> opt decode · <code>k = 3</code></td><td class="num">250.5</td><td class="num cell-good-1">251.9</td><td class="num cell-good-1">+0.5% (0-bit exact)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>B = 1</code> opt decode · <code>k = 4</code></td><td class="num">202.8</td><td class="num cell-good-1">203.8</td><td class="num cell-good-1">+0.5% (0-bit exact)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>pp2048</code> <code>T = 2,048</code> · <code>k = 1</code></td><td class="num">38,856</td><td class="num">38,715</td><td class="num">−0.4%</td></tr>
<tr><td class="nowrap">RTX 5090 <code>pp2048</code> <code>T = 2,048</code> · <code>k = 3</code></td><td class="num">19,614</td><td class="num">19,443</td><td class="num">−0.9%</td></tr>
<tr><td class="nowrap">RTX 5090 Max-VRAM <code>B = 480</code> · <code>k = 1</code></td><td class="num">21,553</td><td class="num cell-good-1">21,638</td><td class="num cell-good-1">+0.4% <span class="cmp-note">(96% guard; B512 v0.2.3: 21,889)</span></td></tr>
<tr><td class="nowrap">RTX 5090 Max-VRAM <code>B = 480</code> · <code>k = 4</code></td><td class="num">9,003</td><td class="num cell-good-1">9,035</td><td class="num cell-good-1">+0.3% <span class="cmp-note">(B512 v0.2.3: 9,133)</span></td></tr>
</tbody>
</table>
</div>

To separate every factor cleanly with zero cross-host drift, we ran a **back-to-back 5-rung causal ablation on the exact same RTX 5070 Ti** (`CUDA 13.5`, `300 W`, one exclusive session, `v0.2.3`/DSL `4.9.0` followed immediately by `v0.3.1`/DSL `4.9.1`, `SLEEK_DSL_BLOCK=torch`):

<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>Workload<br><span class="th-unit">5070 Ti · per_loop</span></th>
<th class="num">R1 <code>v0.2.3</code><br><span class="th-unit">eager (ms)</span></th>
<th class="num">R2 <code>v0.3.1</code><br><span class="th-unit">eager (ms)</span></th>
<th class="num">R3 Chk.<br><span class="th-unit">eager (ms)</span></th>
<th class="num">R4 Graph<br><span class="th-unit">no snap (ms)</span></th>
<th class="num">R5 +Snap<br><span class="th-unit">total (ms)</span></th>
<th>Causal Split<br><span class="th-unit">compiler → arch</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap"><code>96 · k2</code></td><td class="num">253.7</td><td class="num">296.0</td><td class="num">551.9</td><td class="num cell-good-2"><strong>11.88</strong></td><td class="num">—</td><td><code>0.86×</code> → <strong><code>24.9×</code> graph</strong><br><span class="cmp-note">21.4× vs. v0.2.3 · 0-bit exact</span></td></tr>
<tr><td class="nowrap"><code>96 · k3</code></td><td class="num">331.9</td><td class="num">392.8</td><td class="num">743.8</td><td class="num cell-good-2"><strong>16.05</strong></td><td class="num">—</td><td><code>0.84×</code> → <strong><code>24.5×</code> graph</strong><br><span class="cmp-note">20.7× vs. v0.2.3 · 0-bit exact</span></td></tr>
<tr><td class="nowrap"><code>2048+64 · k2</code></td><td class="num">275.6</td><td class="num">320.2</td><td class="num">687.4</td><td class="num cell-good-1">161.1<br><span class="cmp-note">(151.9*)</span></td><td class="num cell-good-3"><strong>16.33</strong></td><td><code>0.86×</code> → <code>1.99×</code> × <strong><code>9.87×</code> snap</strong><br><span class="cmp-note">= 19.6× (16.9× vs. v0.2.3)</span></td></tr>
<tr><td class="nowrap"><code>2048+64 · k3</code></td><td class="num">369.1</td><td class="num">426.3</td><td class="num">920.6</td><td class="num cell-good-1">214.4<br><span class="cmp-note">(202.2*)</span></td><td class="num cell-good-3"><strong>21.61</strong></td><td><code>0.87×</code> → <code>1.99×</code> × <strong><code>9.92×</code> snap</strong><br><span class="cmp-note">= 19.7× (17.1× vs. v0.2.3)</span></td></tr>
<tr><td class="nowrap"><code>3.2k RAG · k2</code></td><td class="num">553.8<br><span class="cmp-note">(2c)</span></td><td class="num">632.6<br><span class="cmp-note">(2c)</span></td><td class="num">1,258.9</td><td class="num cell-good-2"><strong>232.4</strong></td><td class="num">—</td><td><code>0.88×</code> → <strong><code>2.72×</code> graph</strong><br><span class="cmp-note">2.38× vs. v0.2.3 · 13.8k tok/s</span></td></tr>
<tr><td class="nowrap"><code>3.2k RAG · k3</code></td><td class="num">742.8<br><span class="cmp-note">(2c)</span></td><td class="num">850.7<br><span class="cmp-note">(2c)</span></td><td class="num">1,698.7</td><td class="num cell-good-2"><strong>302.7</strong></td><td class="num">—</td><td><code>0.87×</code> → <strong><code>2.81×</code> graph</strong><br><span class="cmp-note">2.45× vs. v0.2.3 · 10.6k tok/s</span></td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Reading the five rungs:</strong> (1) <strong>R1 → R2</strong> upgrades <code>v0.2.3</code> (DSL <code>4.9.0</code>) → <code>v0.3.1</code> (DSL <code>4.9.1</code>) runtime and stateful-prefill plumbing with graphs and snapshots off: paired graphed <code>pp2048</code> is flat (<code>1.00×–1.03×</code>; each leg 0-bit exact eager-vs-graph) and ungraphed eager prefill is 14%–18% <em>slower</em> (<code>0.84×–0.88×</code>; 0-bit exact on unchunked <code>96 tok</code> and <code>2048+64</code>, while <code>3,200 RAG</code> 2-chunk already turns on stateful <code>conv1d</code> carry vs. <code>v0.2.3</code>'s dropped tail). (2) <strong>R2 → R3</strong> adds stateful <code>causal_conv1d</code> chunking without CUDA graphs, roughly doubling Python dispatch latency (<code>0.46×–0.54×</code>) while cutting <code>2048+64</code> 2-chunk max logit error <strong>1.9×–3.6×</strong> vs. <code>v0.2.3</code>'s dropped conv1d tail (<code>k=2</code>: max |Δ| <code>6.22 → 3.22</code>, cos <code>0.940 → 0.975</code>; <code>k=3</code>: <code>6.17 → 1.73</code>, cos <code>0.960 → 0.997</code>). (3) <strong>R2 → R4</strong> enables <code>Dory2PrefillSegmentPlan</code> without prefix caching — delivering <strong>24.5×–24.9×</strong> on <code>96 tok</code> (R3 forces <code>[32, 32, 32]</code> chunks, whereas R4 captures an unchunked 96-tok plan, hence 0-bit exact vs. R2), <strong>1.99×</strong> (or <strong>2.11×</strong> via direct <code>[2048]+[64]</code> plan*) on <code>2048+64</code>, and <strong>2.72×–2.81×</strong> on <code>3,200 RAG</code> (matching R3's cos, max |Δ|, and greedy token). (4) <strong>R4 → R5</strong> enables <code>Dory2PrefixSnapshot</code> on top of segment graphing, adding another <strong>9.87×–9.92×</strong> (<code>9.30×–9.36×</code> vs. direct plan*; matching stateful <code>2048+64</code>'s cos, max |Δ|, and greedy token) to reach <strong>19.6×–19.7×</strong> vs. <code>v0.3.1</code> eager (<strong>16.9×–17.1×</strong> vs. <code>v0.2.3</code> eager). All five ablation rungs hold <code>kv_cache_mode="per_loop"</code> constant (<code>99.7 / 132.7 MiB</code> snapshots → <code>4.99 + 11.34 ms</code> / <code>6.64 + 14.96 ms</code>); the headline Stage 3 results use <code>last_loop</code> KV (<code>75.7 / 84.7 MiB</code> → <code>14.95 / 18.78 ms</code>, <code>21.3×–22.6×</code>).</p>

<details><summary>Full RTX PRO 6000 WS Pareto sweep (B = 1..1,664), <code>pp2048</code> ladder, <code>B = 1</code> &amp; self-speculation tables</summary>
<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>PRO 6000 Batch</th>
<th class="num"><code>k = 1</code><br><span class="th-unit">agg. tok/s</span></th>
<th class="num"><code>k = 1</code><br><span class="th-unit">per-user</span></th>
<th class="num"><code>k = 2</code><br><span class="th-unit">agg. tok/s</span></th>
<th class="num"><code>k = 3</code><br><span class="th-unit">agg. tok/s</span></th>
<th class="num"><code>k = 4</code><br><span class="th-unit">agg. tok/s</span></th>
<th class="num">VRAM<br><span class="th-unit">GiB used</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap"><code>B1</code></td><td class="num">444</td><td class="num">444.4</td><td class="num">310</td><td class="num">236</td><td class="num">191</td><td class="num">4.2</td></tr>
<tr><td class="nowrap"><code>B4</code></td><td class="num">1,494</td><td class="num">373.4</td><td class="num">1,074</td><td class="num">819</td><td class="num">661</td><td class="num">4.4</td></tr>
<tr><td class="nowrap"><code>B8</code></td><td class="num">2,515</td><td class="num">314.3</td><td class="num">1,717</td><td class="num">1,302</td><td class="num">1,046</td><td class="num">4.6</td></tr>
<tr><td class="nowrap"><code>B16</code></td><td class="num">4,287</td><td class="num">268.0</td><td class="num">2,958</td><td class="num">2,258</td><td class="num">1,826</td><td class="num">5.0</td></tr>
<tr><td class="nowrap"><code>B32</code></td><td class="num">7,471</td><td class="num">233.5</td><td class="num">5,138</td><td class="num">3,914</td><td class="num">3,163</td><td class="num">5.8</td></tr>
<tr><td class="nowrap"><code>B64</code></td><td class="num">12,565</td><td class="num">196.3</td><td class="num">8,555</td><td class="num">6,478</td><td class="num">5,215</td><td class="num">7.5</td></tr>
<tr><td class="nowrap"><code>B128</code></td><td class="num">17,646</td><td class="num">137.9</td><td class="num">11,996</td><td class="num">9,080</td><td class="num">7,309</td><td class="num">10.8</td></tr>
<tr><td class="nowrap"><code>B192</code></td><td class="num">19,222</td><td class="num">100.1</td><td class="num">13,095</td><td class="num">9,960</td><td class="num">8,030</td><td class="num">14.0</td></tr>
<tr><td class="nowrap"><code>B256</code></td><td class="num">21,033</td><td class="num">82.2</td><td class="num">14,326</td><td class="num">10,867</td><td class="num">8,745</td><td class="num">17.3</td></tr>
<tr><td class="nowrap"><code>B512</code></td><td class="num">22,270</td><td class="num">43.5</td><td class="num">15,196</td><td class="num">11,534</td><td class="num">9,293</td><td class="num">30.3</td></tr>
<tr><td class="nowrap"><code>B768</code></td><td class="num">23,510</td><td class="num">30.6</td><td class="num">16,074</td><td class="num">12,211</td><td class="num">9,844</td><td class="num">43.4</td></tr>
<tr><td class="nowrap"><code>B1024</code></td><td class="num">23,079</td><td class="num">22.5</td><td class="num">15,776</td><td class="num">11,975</td><td class="num">9,661</td><td class="num">56.4</td></tr>
<tr><td class="nowrap"><code>B1280</code></td><td class="num">23,793</td><td class="num">18.6</td><td class="num">16,272</td><td class="num">12,369</td><td class="num">9,975</td><td class="num">69.5</td></tr>
<tr><td class="nowrap"><code>B1536</code></td><td class="num">24,199</td><td class="num">15.8</td><td class="num">16,565</td><td class="num">12,591</td><td class="num">10,153</td><td class="num">82.5</td></tr>
<tr><td class="nowrap"><code>B1664</code></td><td class="num">24,448</td><td class="num">14.7</td><td class="num">16,741</td><td class="num">12,722</td><td class="num">10,266</td><td class="num">89.0</td></tr>
</tbody>
</table>
</div>
<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>Prefill Shape</th>
<th class="num">RTX 5070 Ti (<code>v0.3.1</code>)<br><span class="th-unit">tok/s (ms)</span></th>
<th class="num">RTX 5090 (<code>v0.3.1</code>)<br><span class="th-unit">tok/s (ms)</span></th>
<th class="num">RTX PRO 6000 (<code>v0.3.1</code>)<br><span class="th-unit">tok/s (ms)</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap"><code>k1 · T128</code></td><td class="num">14,761 <span class="cmp-note">(8.7 ms)</span></td><td class="num">21,680 <span class="cmp-note">(5.9 ms)</span></td><td class="num cell-good-1">22,884 <span class="cmp-note">(5.6 ms)</span></td></tr>
<tr><td class="nowrap"><code>k1 · T512</code></td><td class="num">22,410 <span class="cmp-note">(22.8 ms)</span></td><td class="num">40,509 <span class="cmp-note">(12.6 ms)</span></td><td class="num cell-good-1">43,771 <span class="cmp-note">(11.7 ms)</span></td></tr>
<tr><td class="nowrap"><code>k1 · T1024</code></td><td class="num">22,116 <span class="cmp-note">(46.3 ms)</span></td><td class="num">39,063 <span class="cmp-note">(26.2 ms)</span></td><td class="num cell-good-1">45,333 <span class="cmp-note">(22.6 ms)</span></td></tr>
<tr><td class="nowrap"><code>k1 · T2048</code></td><td class="num">21,733 <span class="cmp-note">(94.2 ms)</span></td><td class="num">38,715 <span class="cmp-note">(52.9 ms)</span></td><td class="num cell-good-1">42,123 <span class="cmp-note">(48.6 ms)</span></td></tr>
<tr><td class="nowrap"><code>k2 · T128</code></td><td class="num">10,049 <span class="cmp-note">(12.7 ms)</span></td><td class="num">14,721 <span class="cmp-note">(8.7 ms)</span></td><td class="num cell-good-1">15,498 <span class="cmp-note">(8.3 ms)</span></td></tr>
<tr><td class="nowrap"><code>k2 · T512</code></td><td class="num">15,051 <span class="cmp-note">(34.0 ms)</span></td><td class="num">27,093 <span class="cmp-note">(18.9 ms)</span></td><td class="num cell-good-1">29,340 <span class="cmp-note">(17.5 ms)</span></td></tr>
<tr><td class="nowrap"><code>k2 · T1024</code></td><td class="num">14,816 <span class="cmp-note">(69.1 ms)</span></td><td class="num">26,147 <span class="cmp-note">(39.2 ms)</span></td><td class="num cell-good-1">30,297 <span class="cmp-note">(33.8 ms)</span></td></tr>
<tr><td class="nowrap"><code>k2 · T2048</code></td><td class="num">14,547 <span class="cmp-note">(140.8 ms)</span></td><td class="num">25,891 <span class="cmp-note">(79.1 ms)</span></td><td class="num cell-good-1">28,190 <span class="cmp-note">(72.7 ms)</span></td></tr>
<tr><td class="nowrap"><code>k3 · T128</code></td><td class="num">7,604 <span class="cmp-note">(16.8 ms)</span></td><td class="num">11,139 <span class="cmp-note">(11.5 ms)</span></td><td class="num cell-good-1">11,742 <span class="cmp-note">(10.9 ms)</span></td></tr>
<tr><td class="nowrap"><code>k3 · T512</code></td><td class="num">11,323 <span class="cmp-note">(45.2 ms)</span></td><td class="num">20,332 <span class="cmp-note">(25.2 ms)</span></td><td class="num cell-good-1">22,036 <span class="cmp-note">(23.2 ms)</span></td></tr>
<tr><td class="nowrap"><code>k3 · T1024</code></td><td class="num">11,151 <span class="cmp-note">(91.8 ms)</span></td><td class="num">19,621 <span class="cmp-note">(52.2 ms)</span></td><td class="num cell-good-1">22,726 <span class="cmp-note">(45.1 ms)</span></td></tr>
<tr><td class="nowrap"><code>k3 · T2048</code></td><td class="num">10,920 <span class="cmp-note">(187.5 ms)</span></td><td class="num">19,443 <span class="cmp-note">(105.3 ms)</span></td><td class="num cell-good-1">21,179 <span class="cmp-note">(96.7 ms)</span></td></tr>
<tr><td class="nowrap"><code>k4 · T128</code></td><td class="num">6,115 <span class="cmp-note">(20.9 ms)</span></td><td class="num">8,956 <span class="cmp-note">(14.3 ms)</span></td><td class="num cell-good-1">9,430 <span class="cmp-note">(13.6 ms)</span></td></tr>
<tr><td class="nowrap"><code>k4 · T512</code></td><td class="num">9,075 <span class="cmp-note">(56.4 ms)</span></td><td class="num">16,254 <span class="cmp-note">(31.5 ms)</span></td><td class="num cell-good-1">17,646 <span class="cmp-note">(29.0 ms)</span></td></tr>
<tr><td class="nowrap"><code>k4 · T1024</code></td><td class="num">8,918 <span class="cmp-note">(114.8 ms)</span></td><td class="num">15,718 <span class="cmp-note">(65.1 ms)</span></td><td class="num cell-good-1">18,192 <span class="cmp-note">(56.3 ms)</span></td></tr>
<tr><td class="nowrap"><code>k4 · T2048</code></td><td class="num">8,750 <span class="cmp-note">(234.1 ms)</span></td><td class="num">15,566 <span class="cmp-note">(131.6 ms)</span></td><td class="num cell-good-1">16,958 <span class="cmp-note">(120.8 ms)</span></td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Exact greedy self-speculation (<code>k = 1 → 3</code>, <code>γ = 3</code>, 92.0% draft acceptance, 3.71 tok/verify):</strong> RTX 5070 Ti improves 96.8 → 112.1 tok/s (1.16×); RTX 5090 improves 169.8 → 195.0 tok/s (1.15×); RTX PRO 6000 WS improves 163.6 → 183.9 tok/s (1.12×). At <code>γ = 4</code> (94.2% acceptance), RTX 5070 Ti reaches 106.8 tok/s (1.10×), RTX 5090 reaches 188.9 tok/s (1.11×), and PRO 6000 reaches 180.9 tok/s (1.11×). All six runs match pure <code>k = 3</code> greedy tokens exactly.</p>
<p class="caption"><strong><code>B = 1</code> NVFP4 TC opt (<code>v0.3.1</code>):</strong> RTX PRO 6000 WS <code>k = 1..4</code> = 462.3 / 322.9 / 246.0 / 198.3 tok/s (2.16 / 3.10 / 4.07 / 5.04 ms); RTX 5090 = 475.8 / 329.7 / 251.9 / 203.8 tok/s (2.10 / 3.03 / 3.97 / 4.91 ms); RTX 5070 Ti = 277.1 / 193.2 / 148.2 / 120.3 tok/s (3.61 / 5.18 / 6.75 / 8.32 ms). PRO 6000 and RTX 5070 Ti match <code>nvfp4_w4a16</code> within 0.1% (≤0.41 tok/s; RTX 5090 ≤0.50 tok/s, ~0.15%) and all three verify <strong>0-bit exact eager-vs-graph parity</strong> across <code>k = 1..4</code>.</p>
</details>

## 2. How `v0.3.1` Eliminates Eager Prefill and Unlocks Continuous Batching {#serving-architecture}

In `v0.2.3`, only fixed power-of-2 prefill lengths ran inside a CUDA Graph. Real traffic — RAG chunks, multi-turn chat turns, and shared system prompts — hit eager Python loops and dropped depthwise convolution history across chunk boundaries. Sleek `v0.3.1` introduces three composable primitives that keep the entire prompt lifecycle on-device:

<div class="bench-panel" aria-label="Architecture diagram of Sleek v0.3.1 stateful conv1d carry, prefill_chunked chaining Dory2PrefillSegmentPlan graphs, and Dory2PrefixSnapshot GPU restore">
  <div class="diagram-card" role="img" aria-label="Three-lane architecture diagram: Wall 1 fixed by causal_conv1d with conv_state_in and causal_conv1d_extract_state carrying K-1=3 ring slots across arbitrary [31, 1, 2, 1, 65] chunks; Wall 2 fixed by prefill_chunked chaining cached Dory2PrefillSegmentPlan CUDA Graph plans [2048, 512, 512, 128] drawn from bucket pool (2048, 512, 128, 32, 8, 4) over persistent KV, GDP, and conv state; and Dory2PrefixSnapshot restoring a 75.7 MiB 2048-token prefix in 1.62 ms on PRO 6000 for 9.05 ms total TTFT.">
    <svg viewBox="0 0 860 392" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <marker id="arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 8 5 L 1 9 z" fill="var(--color-ok)"/></marker>
        <marker id="arr-cpu" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 8 5 L 1 9 z" fill="var(--color-zone-cpu)"/></marker>
        <marker id="arr-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 1 1 L 8 5 L 1 9 z" fill="var(--color-accent)"/></marker>
      </defs>
      <text x="18" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14.5" font-weight="600">How Sleek v0.3.1 Eliminates Eager Prefill (Three Serving Walls Fixed)</text>
      <text x="18" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">STATEFUL CONV1D CARRY  ·  POWER-OF-2 SEGMENT-GRAPH CHAINING  ·  GPU PREFIX SNAPSHOT RESTORE</text>
      <rect x="18" y="54" width="824" height="98" rx="3" fill="var(--color-zone-gpu-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <rect x="28" y="64" width="128" height="20" rx="2" fill="var(--color-zone-gpu-tint)" stroke="var(--color-zone-gpu-border)" stroke-width="0.7"/>
      <text x="92" y="77.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">WALL 1 · CONV STATE</text>
      <text x="168" y="77.5" fill="var(--color-text)" font-family="var(--font-body)" font-size="12" font-weight="600">Arbitrary chunk splits preserve depthwise conv1d tail across chunks (K−1 = 3 slots)</text>
      <rect x="30" y="96" width="54" height="40" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <text x="57" y="113" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">[31]</text>
      <text x="57" y="126" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">chunk 0</text>
      <line x1="84" y1="116" x2="104" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="108" y="96" width="44" height="40" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <text x="130" y="113" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">[1]</text>
      <text x="130" y="126" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">c1</text>
      <line x1="152" y1="116" x2="172" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="176" y="96" width="44" height="40" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <text x="198" y="113" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">[2]</text>
      <text x="198" y="126" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">c2</text>
      <line x1="220" y1="116" x2="240" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="244" y="96" width="44" height="40" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <text x="266" y="113" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">[1]</text>
      <text x="266" y="126" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">c3</text>
      <line x1="288" y1="116" x2="308" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="312" y="96" width="54" height="40" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-gpu-border)" stroke-width="1"/>
      <text x="339" y="113" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">[65]</text>
      <text x="339" y="126" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">chunk 4</text>
      <line x1="366" y1="116" x2="394" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="398" y="92" width="246" height="48" rx="2" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.2"/>
      <text x="521" y="111" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.4" font-weight="700" text-anchor="middle">causal_conv1d(conv_state_in=cst_b)</text>
      <text x="521" y="126" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">+ causal_conv1d_extract_state (K−1=3)</text>
      <line x1="644" y1="116" x2="668" y2="116" stroke="var(--color-ok)" stroke-width="1.4" marker-end="url(#arr-ok)"/>
      <rect x="672" y="92" width="156" height="48" rx="2" fill="var(--color-ok-tint)" stroke="var(--color-ok-border)" stroke-width="1"/>
      <text x="750" y="111" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.6" font-weight="700" text-anchor="middle">EXACT PARITY (100 tok)</text>
      <text x="750" y="126" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">8-tok cont. ✓ · cos 0.992</text>
      <rect x="18" y="166" width="824" height="102" rx="3" fill="var(--color-zone-cpu-bg)" stroke="var(--color-zone-cpu-border)" stroke-width="1"/>
      <rect x="28" y="176" width="128" height="20" rx="2" fill="var(--color-zone-cpu-tint)" stroke="var(--color-zone-cpu-border)" stroke-width="0.7"/>
      <text x="92" y="189.5" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">WALL 2 · GRAPH PLAN</text>
      <text x="168" y="189.5" fill="var(--color-text)" font-family="var(--font-body)" font-size="12" font-weight="600">prefill_chunked() chains Dory2PrefillSegmentPlan buckets (pool: 2048..4)</text>
      <rect x="30" y="208" width="112" height="44" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu-border)" stroke-width="1"/>
      <text x="86" y="227" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.2" font-weight="700" text-anchor="middle">3,200 tok RAG</text>
      <text x="86" y="241" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">pool: 2048,512,128..4</text>
      <line x1="142" y1="230" x2="170" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.4" marker-end="url(#arr-cpu)"/>
      <rect x="174.0" y="208" width="76.0" height="44" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu)" stroke-width="1.15"/>
      <text x="212.0" y="227" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">2048</text>
      <text x="212.0" y="241" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">CUDA graph</text>
      <line x1="250.0" y1="230" x2="272.0" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.35" marker-end="url(#arr-cpu)"/>
      <rect x="276.0" y="208" width="64.0" height="44" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu)" stroke-width="1.15"/>
      <text x="308.0" y="227" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">512</text>
      <text x="308.0" y="241" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">CUDA graph</text>
      <line x1="340.0" y1="230" x2="362.0" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.35" marker-end="url(#arr-cpu)"/>
      <rect x="366.0" y="208" width="64.0" height="44" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu)" stroke-width="1.15"/>
      <text x="398.0" y="227" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">512</text>
      <text x="398.0" y="241" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">CUDA graph</text>
      <line x1="430.0" y1="230" x2="452.0" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.35" marker-end="url(#arr-cpu)"/>
      <rect x="456.0" y="208" width="64.0" height="44" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu)" stroke-width="1.15"/>
      <text x="488.0" y="227" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="9.5" font-weight="700" text-anchor="middle">128</text>
      <text x="488.0" y="241" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.3" text-anchor="middle">CUDA graph</text>
      <line x1="520" y1="230" x2="554" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.4" marker-end="url(#arr-cpu)"/>
      <text x="346" y="262.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.2" text-anchor="middle">2048 + 512 + 512 + 128 = 3,200 tokens · leftover 1–3 tok handled by graphed decode tail</text>
      <rect x="558" y="204" width="110" height="52" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-cpu-border)" stroke-width="1"/>
      <text x="613" y="223" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="8.0" font-weight="700" text-anchor="middle">Persistent State</text>
      <text x="613" y="236" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">KV + GDP + conv</text>
      <text x="613" y="247" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.5" text-anchor="middle">0 eager backbone</text>
      <line x1="668" y1="230" x2="684" y2="230" stroke="var(--color-zone-cpu)" stroke-width="1.4" marker-end="url(#arr-cpu)"/>
      <rect x="688" y="204" width="140" height="52" rx="2" fill="var(--color-zone-cpu-tint)" stroke="var(--color-zone-cpu-border)" stroke-width="1"/>
      <text x="758" y="222" fill="var(--color-zone-cpu)" font-family="var(--font-mono)" font-size="8.3" font-weight="700" text-anchor="middle">PRO 6000 (k=2)</text>
      <text x="758" y="235" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">96 tok: 7.65 ms (21.4×)</text>
      <text x="758" y="247" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">3.2k: 118 ms (27.0k tok/s)</text>
      <rect x="18" y="282" width="824" height="96" rx="3" fill="var(--color-zone-remote-bg)" stroke="var(--color-zone-remote-border)" stroke-width="1"/>
      <rect x="28" y="292" width="128" height="20" rx="2" fill="var(--color-zone-remote-tint)" stroke="var(--color-zone-remote-border)" stroke-width="0.7"/>
      <text x="92" y="305.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">PREFIX REUSE · RAG</text>
      <text x="168" y="305.5" fill="var(--color-text)" font-family="var(--font-body)" font-size="12" font-weight="600">Dory2PrefixSnapshot caches shared 2K system prompt on GPU (replaces recompute)</text>
      <rect x="30" y="322" width="136" height="42" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-remote-border)" stroke-width="1"/>
      <text x="98" y="340" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" font-weight="700" text-anchor="middle">Shared Prefix [2,048]</text>
      <text x="98" y="353" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.6" text-anchor="middle">prefilled once (system/RAG)</text>
      <line x1="166" y1="343" x2="196" y2="343" stroke="var(--color-accent)" stroke-width="1.4" marker-end="url(#arr-acc)"/>
      <rect x="200" y="322" width="166" height="42" rx="2" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.2"/>
      <text x="283" y="340" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">save_prefix_snapshot</text>
      <text x="283" y="353" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">75.7 MiB (k=2) · 84.7 MiB (k=3)</text>
      <line x1="366" y1="343" x2="396" y2="343" stroke="var(--color-accent)" stroke-width="1.4" marker-end="url(#arr-acc)"/>
      <rect x="400" y="322" width="128" height="42" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-remote-border)" stroke-width="1"/>
      <text x="464" y="340" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">GPU Restore</text>
      <text x="464" y="353" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="middle">1.62 ms (PRO 6000)</text>
      <line x1="528" y1="343" x2="554" y2="343" stroke="var(--color-accent)" stroke-width="1.4" marker-end="url(#arr-acc)"/>
      <rect x="558" y="322" width="106" height="42" rx="2" fill="var(--color-bg)" stroke="var(--color-zone-remote-border)" stroke-width="1"/>
      <text x="611" y="340" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="700" text-anchor="middle">Suffix [64]</text>
      <text x="611" y="353" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="middle">7.44 ms graphed</text>
      <line x1="664" y1="343" x2="684" y2="343" stroke="var(--color-accent)" stroke-width="1.4" marker-end="url(#arr-acc)"/>
      <rect x="688" y="322" width="140" height="42" rx="2" fill="var(--color-accent-tint)" stroke="var(--color-accent-border)" stroke-width="1"/>
      <text x="758" y="340" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.8" font-weight="700" text-anchor="middle">9.05 ms TTFT</text>
      <text x="758" y="353" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">19.8× vs 179.3 ms eager</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Zero Python in the hot path:</strong> Every segment hop runs directly over persistent GPU KV, GDP, and <code>K − 1 = 3</code> conv state buffers — no reallocation, no recomputed prefix, and exact greedy token parity verified on all three GPUs.</p>
</div>

- **Stateful chunked `causal_conv1d` (Wall 1 fixed):** `sleek.ops.ssm.causal_conv1d(conv_state_in=…)` paired with `sleek.ops.ssm.causal_conv1d_extract_state` carries the exact K − 1 = 3 depthwise convolution tail across arbitrary chunk boundaries. Tested against an unchunked reference on an adversarial `[31, 1, 2, 1, 65]` schedule (100 tokens, `k = 2`), all three GPUs match greedy tokens and 8-token continuations identically (cos = 0.992 on PRO 6000, 0.989 on RTX 5070 Ti, 0.982 on RTX 5090).
- **Radix power-of-2 segment chaining (Wall 2 fixed):** `model.prefill_chunked()` decomposes any prompt length greedily over the `(2048, 512, 128, 32, 8, 4)` bucket pool, chaining cached `Dory2PrefillSegmentPlan` plans over persistent state (each plan replays `N + 1` CUDA Graph backbone segments interleaved with `N` `pos_offset`-parameterised hosted TC FlashAttention hops, with 1–3 leftover tokens routed through the graphed decode tail). A 96-token prompt executes in **11.87 ms (25.0× faster than 296.7 ms direct eager)** on RTX 5070 Ti, **8.01 ms (17.0× faster than 136.2 ms)** on RTX 5090, and **7.65 ms (21.4× faster than 164.0 ms)** on PRO 6000 — bit-exact (`max_abs = 0.0`, cos = 1.000) on all three GPUs. A 3,200-token RAG prompt executes as **`[2048, 512, 512, 128]`** and finishes in **118.3 ms (27.0k tok/s, 3.0× faster than 2-chunk eager, 5.9× vs. ungraphed chunked)** on PRO 6000 (130.8 ms / 24.5k tok/s on RTX 5090, 226.8 ms / 14.1k tok/s on RTX 5070 Ti).
- **GPU prefix caching (`Dory2PrefixSnapshot`):** Saving a 2,048-token shared system or RAG prefix takes **75.7 MiB at `k = 2`** (84.7 MiB at `k = 3`). Restoring it takes **1.62 ms** on PRO 6000 (1.80 ms on RTX 5090, 3.62 ms on RTX 5070 Ti), so appending a 64-token user turn finishes in **9.05 ms total TTFT (19.8× faster than 179.3 ms direct eager)** on PRO 6000 (9.67 ms / 17.7× on RTX 5090, 14.95 ms / 21.3× on RTX 5070 Ti).

With prefill off the eager path, **`Dory2BatchEngine`** handles continuous batching with bucketed `CUDAGraph` decode (`1, 4, 8, 16, 32, 64`) and zero-PyTorch slot compaction. On 64 variable-length prompts (32–96 tokens, 32 new tokens, `last_loop` KV, `per_loop` GDP), batched decode scales almost linearly across the entire B = 1..64 range on all three GPUs — hitting **8,442 tok/s (26.6×)** on PRO 6000 (`k = 2`), **8,328 tok/s (25.9×)** on RTX 5090, and **4,842 tok/s (25.4×)** on RTX 5070 Ti while spending only **3.60 GiB** on active state VRAM (57.6 MiB at B = 1 → 3,687.0 MiB at B = 64):

<div class="bench-panel" aria-label="Dory2BatchEngine continuous batching decode scaling from B=1 to B=64 across all three Blackwell GPUs on v0.3.1 and short-output wall-clock breakdown">
  <div class="diagram-card" role="img" aria-label="Left panel: fixed linear x-axis B=1 to B=64 decode throughput for Dory2BatchEngine on Sleek v0.3.1 showing PRO 6000 k=2 scaling from 318 to 8,442 tok/s (26.6x), RTX 5090 k=2 diamond markers from 321 to 8,328 (25.9x), PRO 6000 k=3 from 245 to 6,389 (26.1x), RTX 5090 k=3 diamond markers from 247 to 6,303 (25.6x), RTX 5070 Ti k=2 from 190 to 4,842 (25.4x), and RTX 5070 Ti k=3 from 145 to 3,670 (25.3x), with state VRAM growing from 58 MiB to 3.60 GiB. Right panel: stacked wall-clock breakdown for PRO 6000 k=2 serving 64 prompts x 32 new tokens showing why 1.51 s serial prefill makes B=64 end-to-end 3.88x even though decode is 26.6x.">
    <svg viewBox="0 0 860 350" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <!-- Left Panel: Continuous Batching Decode Scaling (All 3 GPUs on v0.3.1) -->
      <text x="54" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">Dory2BatchEngine: Decode Scaling (B = 1..64)</text>
      <text x="54" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3">64 PROMPTS (32–96 TOK) · 32 NEW TOK · v0.3.1 · LINEAR X · last_loop KV</text>
      <line x1="54" y1="55" x2="68" y2="55" stroke="var(--color-ok)" stroke-width="2.2"/>
      <text x="72" y="58" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">PRO 6k k=2 (8,442 · 26.6×)</text>
      <line x1="214" y1="55" x2="228" y2="55" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5"/>
      <text x="232" y="58" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">5070 Ti k=2 (4,842 · 25.4×)</text>
      <polygon points="384,51.2 387.8,55 384,58.8 380.2,55" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.3"/>
      <text x="392" y="58" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">5090 k=2 (8,328 · 25.9×)</text>
      <line x1="54" y1="71" x2="68" y2="71" stroke="var(--color-accent)" stroke-width="2.2"/>
      <text x="72" y="74" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">PRO 6k k=3 (6,389 · 26.1×)</text>
      <line x1="214" y1="71" x2="228" y2="71" stroke="var(--color-bar-2)" stroke-width="1.9" stroke-dasharray="2.8 2.4"/>
      <text x="232" y="74" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">5070 Ti k=3 (3,670 · 25.3×)</text>
      <polygon points="384,67.2 387.8,71 384,74.8 380.2,71" fill="var(--color-text)" stroke="var(--color-text)" stroke-width="1.0"/>
      <text x="392" y="74" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.7">5090 k=3 (6,303 · 25.6×)</text>
      <rect x="54.0" y="92.0" width="464.0" height="200.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="47.0" y="295.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">0</text>
      <line x1="54.0" y1="249.9" x2="518.0" y2="249.9" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="253.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">2k</text>
      <line x1="54.0" y1="207.8" x2="518.0" y2="207.8" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="210.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">4k</text>
      <line x1="54.0" y1="165.7" x2="518.0" y2="165.7" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="168.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">6k</text>
      <line x1="54.0" y1="123.6" x2="518.0" y2="123.6" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="47.0" y="126.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.6" text-anchor="end">8k</text>
      <text x="60.8" y="305.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">1</text>
      <text x="60.8" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">58 MiB</text>
      <line x1="81.3" y1="92.0" x2="81.3" y2="292.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <line x1="108.6" y1="92.0" x2="108.6" y2="292.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="108.6" y="305.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">8</text>
      <line x1="163.2" y1="92.0" x2="163.2" y2="292.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="163.2" y="305.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">16</text>
      <text x="163.2" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">922 MiB</text>
      <line x1="272.4" y1="92.0" x2="272.4" y2="292.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="272.4" y="305.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">32</text>
      <text x="272.4" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">1.80 GiB</text>
      <line x1="490.7" y1="92.0" x2="490.7" y2="292.0" stroke="var(--color-border)" stroke-width="0.6"/>
      <text x="490.7" y="305.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">64</text>
      <text x="490.7" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.4" text-anchor="middle">3.60 GiB</text>
      <text x="286.0" y="336" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.6" text-anchor="middle">Active Batch Bucket (B) · State VRAM underneath</text>
      <!-- PRO 6000 k=2 -->
      <polyline points="60.8,285.3 81.3,269.8 108.6,256.5 163.2,230.2 272.4,184.9 490.7,114.3" stroke="var(--color-ok)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="60.8" cy="285.3" r="2.8" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="81.3" cy="269.8" r="2.8" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="108.6" cy="256.5" r="2.8" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="163.2" cy="230.2" r="2.8" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="272.4" cy="184.9" r="2.8" fill="var(--color-bg)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <circle cx="490.7" cy="114.3" r="2.8" fill="var(--color-ok)" stroke="var(--color-ok)" stroke-width="1.5"/>
      <!-- RTX 5090 k=2 diamond markers -->
      <polygon points="60.8,281.8 64.2,285.2 60.8,288.6 57.4,285.2" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <polygon points="81.3,266.7 84.7,270.1 81.3,273.5 77.9,270.1" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <polygon points="108.6,255.4 112.0,258.8 108.6,262.2 105.2,258.8" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <polygon points="163.2,226.7 166.6,230.1 163.2,233.5 159.8,230.1" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <polygon points="272.4,184.4 275.8,187.8 272.4,191.2 269.0,187.8" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <polygon points="490.7,113.3 494.1,116.7 490.7,120.1 487.3,116.7" fill="var(--color-bg)" stroke="var(--color-text)" stroke-width="1.2"/>
      <text x="484.0" y="102.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.6" font-weight="700" text-anchor="end">8.44k (26.6×)</text>
      <text x="484.0" y="112.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.3" font-weight="600" text-anchor="end">◇ 5090: 8.33k (25.9×)</text>
      <!-- PRO 6000 k=3 -->
      <polyline points="60.8,286.8 81.3,275.1 108.6,265.2 163.2,244.9 272.4,210.4 490.7,157.5" stroke="var(--color-accent)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="60.8" cy="286.8" r="2.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="81.3" cy="275.1" r="2.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="108.6" cy="265.2" r="2.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="163.2" cy="244.9" r="2.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="272.4" cy="210.4" r="2.8" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <circle cx="490.7" cy="157.5" r="2.8" fill="var(--color-accent)" stroke="var(--color-accent)" stroke-width="1.5"/>
      <!-- RTX 5090 k=3 diamond markers -->
      <polygon points="60.8,283.7 63.9,286.8 60.8,289.9 57.7,286.8" fill="var(--color-text)"/>
      <polygon points="81.3,272.2 84.4,275.3 81.3,278.4 78.2,275.3" fill="var(--color-text)"/>
      <polygon points="108.6,263.7 111.7,266.8 108.6,269.9 105.5,266.8" fill="var(--color-text)"/>
      <polygon points="163.2,241.6 166.3,244.7 163.2,247.8 160.1,244.7" fill="var(--color-text)"/>
      <polygon points="272.4,209.5 275.5,212.6 272.4,215.7 269.3,212.6" fill="var(--color-text)"/>
      <polygon points="490.7,156.2 493.8,159.3 490.7,162.4 487.6,159.3" fill="var(--color-text)"/>
      <text x="481.0" y="144.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.6" font-weight="700" text-anchor="end">6.39k (26.1×)</text>
      <text x="481.0" y="153.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="7.3" font-weight="600" text-anchor="end">◆ 5090: 6.30k</text>
      <!-- RTX 5070 Ti k=2 -->
      <polyline points="60.8,288.0 81.3,279.2 108.6,272.8 163.2,253.4 272.4,231.2 490.7,190.1" stroke="var(--color-ink-slate)" stroke-width="1.9" stroke-dasharray="5 2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="60.8" cy="288.0" r="2.8" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="81.3" cy="279.2" r="2.8" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="108.6" cy="272.8" r="2.8" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="163.2" cy="253.4" r="2.8" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="272.4" cy="231.2" r="2.8" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <circle cx="490.7" cy="190.1" r="2.8" fill="var(--color-ink-slate)" stroke="var(--color-ink-slate)" stroke-width="1.5"/>
      <text x="485.0" y="184.5" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="7.6" font-weight="700" text-anchor="end">4.84k (25.4×)</text>
      <!-- RTX 5070 Ti k=3 -->
      <polyline points="60.8,288.9 81.3,282.2 108.6,277.5 163.2,262.5 272.4,245.5 490.7,214.7" stroke="var(--color-bar-2)" stroke-width="1.9" stroke-dasharray="2.8 2.4" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="60.8" cy="288.9" r="2.8" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="81.3" cy="282.2" r="2.8" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="108.6" cy="277.5" r="2.8" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="163.2" cy="262.5" r="2.8" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="272.4" cy="245.5" r="2.8" fill="var(--color-bg)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <circle cx="490.7" cy="214.7" r="2.8" fill="var(--color-bar-2)" stroke="var(--color-bar-2)" stroke-width="1.5"/>
      <text x="506.0" y="233.5" fill="var(--color-bar-2)" font-family="var(--font-mono)" font-size="7.6" font-weight="700" text-anchor="end">3.67k (25.3×)</text>
      <line x1="538" y1="16" x2="538" y2="338" stroke="var(--color-border)" stroke-width="0.9"/>
      <!-- Right Panel: Short-Output Wall-Clock Breakdown -->
      <text x="556" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="14" font-weight="600">Why 32-Tok E2E Is 3.9× (Not 26×)</text>
      <text x="556" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">PRO 6000 k=2 · WALL TIME FOR 64 PROMPTS × 32 TOK (s)</text>
      <rect x="556" y="51" width="10" height="8" fill="var(--color-accent)"/>
      <text x="570" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">Serial prefill</text>
      <rect x="656" y="51" width="10" height="8" fill="var(--color-ok)"/>
      <text x="670" y="58.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">Batched decode</text>
      <rect x="556" y="67" width="10" height="8" fill="var(--color-bar-3)"/>
      <text x="570" y="74.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">Slot copy / sched. overhead</text>
      <rect x="594.0" y="100.0" width="244.0" height="186.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="594.0" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0s</text>
      <line x1="652.1" y1="100.0" x2="652.1" y2="286.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="652.1" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">2s</text>
      <line x1="710.2" y1="100.0" x2="710.2" y2="286.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="710.2" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">4s</text>
      <line x1="768.3" y1="100.0" x2="768.3" y2="286.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="768.3" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">6s</text>
      <line x1="826.4" y1="100.0" x2="826.4" y2="286.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="826.4" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">8s</text>
      <text x="586.0" y="137.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">B1</text>
      <rect x="594.0" y="120.0" width="43.8" height="26" fill="var(--color-accent)"/>
      <rect x="637.8" y="120.0" width="181.3" height="26" fill="var(--color-ok)"/>
      <text x="615.9" y="136.2" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">1.51s</text>
      <text x="728.4" y="136.2" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="7.8" font-weight="600" text-anchor="middle">6.24s</text>
      <text x="819.4" y="115.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">7.76s total (1.00×)</text>
      <text x="586.0" y="191.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">B16</text>
      <rect x="594.0" y="174.0" width="43.8" height="26" fill="var(--color-accent)"/>
      <rect x="637.8" y="174.0" width="19.6" height="26" fill="var(--color-ok)"/>
      <rect x="657.5" y="174.0" width="7.3" height="26" fill="var(--color-bar-3)"/>
      <text x="615.9" y="190.2" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">1.51s</text>
      <text x="669.8" y="190.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">2.44s (3.18×)</text>
      <text x="586.0" y="245.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.5" font-weight="600" text-anchor="end">B64</text>
      <rect x="594.0" y="228.0" width="43.8" height="26" fill="var(--color-accent)"/>
      <rect x="637.8" y="228.0" width="6.8" height="26" fill="var(--color-ok)"/>
      <rect x="644.6" y="228.0" width="7.4" height="26" fill="var(--color-bar-3)"/>
      <text x="615.9" y="244.2" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="7.6" font-weight="600" text-anchor="middle">1.51s</text>
      <text x="657.1" y="244.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">2.00s (3.88×)</text>
      <text x="598.0" y="267.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.5" font-weight="600">75% serial prefill (23.6 ms/req) · dec 235 ms</text>
      <text x="716.0" y="336" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.5" text-anchor="middle">Longer outputs amortise prefill toward 26×</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Two panels, one story:</strong> Decode scales 25.3×–26.6× cleanly on all three GPUs (RTX 5090 diamonds track within 1.4% of PRO 6000 at B = 64); on short 32-token replies, fixed serial prefill (1.51 s total = 23.6 ms/prompt on PRO 6000; 1.55 s = 24.3 ms/prompt on RTX 5090) accounts for 75.4%–77.5% of wall-clock time at B = 64.</p>
</div>

<details><summary>Full radix prefill, prefix-cache &amp; <code>Dory2BatchEngine</code> benchmark tables (all three GPUs)</summary>
<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>Workload (GPU · <code>k</code>)</th>
<th class="num">Direct Eager<br><span class="th-unit">ms</span></th>
<th class="num">Sleek <code>v0.3.1</code><br><span class="th-unit">ms</span></th>
<th class="num">Speedup<br><span class="th-unit">vs. eager</span></th>
<th class="num">Greedy Parity<br><span class="th-unit">vs. ref</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap">RTX PRO 6000 WS <code>96 tok · k2</code></td><td class="num">164.0</td><td class="num cell-good-2">7.65</td><td class="num">21.4× <span class="cmp-note">(38.9× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>2048+64 · k2</code></td><td class="num">179.3</td><td class="num cell-good-2">9.05</td><td class="num">19.8× <span class="cmp-note">(restore 1.62 ms)</span></td><td class="num">exact (cos 0.992)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>3,200 RAG · k2</code></td><td class="num">355.3</td><td class="num cell-good-1">118.3</td><td class="num">3.00× <span class="cmp-note">(5.92× chunked)</span></td><td class="num">exact (cos 0.986)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>96 tok · k3</code></td><td class="num">217.8</td><td class="num cell-good-2">10.10</td><td class="num">21.6× <span class="cmp-note">(39.7× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>2048+64 · k3</code></td><td class="num">240.0</td><td class="num cell-good-2">11.60</td><td class="num">20.7× <span class="cmp-note">(restore 1.76 ms)</span></td><td class="num">exact (cos 0.980)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>3,200 RAG · k3</code></td><td class="num">484.2</td><td class="num cell-good-1">157.6</td><td class="num">3.07× <span class="cmp-note">(5.98× chunked)</span></td><td class="num">exact (cos 0.985)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>96 tok · k2</code></td><td class="num">136.2</td><td class="num cell-good-2">8.01</td><td class="num">17.0× <span class="cmp-note">(30.7× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>2048+64 · k2</code></td><td class="num">170.8</td><td class="num cell-good-2">9.67</td><td class="num">17.7× <span class="cmp-note">(restore 1.80 ms)</span></td><td class="num">exact (cos 0.992)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>3,200 RAG · k2</code></td><td class="num">279.5</td><td class="num cell-good-1">130.8</td><td class="num">2.14× <span class="cmp-note">(4.74× chunked)</span></td><td class="num">exact (cos 0.985)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>96 tok · k3</code></td><td class="num">175.2</td><td class="num cell-good-2">10.57</td><td class="num">16.6× <span class="cmp-note">(30.3× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>2048+64 · k3</code></td><td class="num">222.2</td><td class="num cell-good-2">13.83</td><td class="num">16.1× <span class="cmp-note">(restore 3.39 ms)</span></td><td class="num">exact (cos 0.980)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>3,200 RAG · k3</code></td><td class="num">485.3</td><td class="num cell-good-1">174.0</td><td class="num">2.79× <span class="cmp-note">(5.29× chunked)</span></td><td class="num">exact (cos 0.981)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>96 tok · k2</code></td><td class="num">296.7</td><td class="num cell-good-2">11.87</td><td class="num">25.0× <span class="cmp-note">(46.8× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>2048+64 · k2</code></td><td class="num">317.7</td><td class="num cell-good-2">14.95</td><td class="num">21.3× <span class="cmp-note">(restore 3.62 ms)</span></td><td class="num">exact (cos 0.989)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>3,200 RAG · k2</code></td><td class="num">635.2</td><td class="num cell-good-1">226.8</td><td class="num">2.80× <span class="cmp-note">(5.59× chunked)</span></td><td class="num">exact (cos 0.977)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>96 tok · k3</code></td><td class="num">395.0</td><td class="num cell-good-2">15.66</td><td class="num">25.2× <span class="cmp-note">(47.6× chunked)</span></td><td class="num">exact (max |Δ| 0.0)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>2048+64 · k3</code></td><td class="num">424.8</td><td class="num cell-good-2">18.78</td><td class="num">22.6× <span class="cmp-note">(restore 3.86 ms)</span></td><td class="num">exact (cos 0.985)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>3,200 RAG · k3</code></td><td class="num">848.0</td><td class="num cell-good-1">302.2</td><td class="num">2.81× <span class="cmp-note">(5.61× chunked)</span></td><td class="num">exact (cos 0.987)</td></tr>
</tbody>
</table>
</div>
<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>Engine Run (<code>n=64</code>, 32–96 → +32)</th>
<th class="num">Decode<br><span class="th-unit">tok/s</span></th>
<th class="num">Decode<br><span class="th-unit">vs. B=1</span></th>
<th class="num">E2E<br><span class="th-unit">tok/s</span></th>
<th class="num">E2E<br><span class="th-unit">vs. B=1</span></th>
<th class="num">Prefill / Dec / E2E<br><span class="th-unit">s</span></th>
<th class="num">State VRAM<br><span class="th-unit">GiB</span></th>
<th class="num">Seq Parity<br><span class="th-unit">vs. B=1</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B1</code></td><td class="num">318</td><td class="num">1.00×</td><td class="num">264</td><td class="num">1.00×</td><td class="num">1.51 / 6.24 / 7.76</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B4</code></td><td class="num">1,053</td><td class="num">3.31×</td><td class="num">563</td><td class="num">2.13×</td><td class="num">1.50 / 1.88 / 3.64</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B8</code></td><td class="num">1,685</td><td class="num">5.30×</td><td class="num">697</td><td class="num">2.64×</td><td class="num">1.51 / 1.18 / 2.94</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B16</code></td><td class="num">2,933</td><td class="num">9.23×</td><td class="num">840</td><td class="num">3.18×</td><td class="num">1.51 / 0.68 / 2.44</td><td class="num">0.90 GiB</td><td class="num">39/64 (78.9%)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B32</code></td><td class="num">5,087</td><td class="num">16.00×</td><td class="num">948</td><td class="num">3.59×</td><td class="num">1.51 / 0.39 / 2.16</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k2 · B64</code></td><td class="num">8,442</td><td class="num">26.55×</td><td class="num">1,024</td><td class="num">3.88×</td><td class="num">1.51 / 0.24 / 2.00</td><td class="num">3.60 GiB</td><td class="num">5/64 (35.0%)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B1</code></td><td class="num">245</td><td class="num">1.00×</td><td class="num">203</td><td class="num">1.00×</td><td class="num">1.99 / 8.10 / 10.10</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B4</code></td><td class="num">804</td><td class="num">3.28×</td><td class="num">435</td><td class="num">2.15×</td><td class="num">1.98 / 2.47 / 4.70</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B8</code></td><td class="num">1,274</td><td class="num">5.20×</td><td class="num">538</td><td class="num">2.66×</td><td class="num">1.99 / 1.56 / 3.80</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B16</code></td><td class="num">2,238</td><td class="num">9.13×</td><td class="num">655</td><td class="num">3.23×</td><td class="num">1.99 / 0.89 / 3.13</td><td class="num">0.90 GiB</td><td class="num">39/64 (79.4%)</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B32</code></td><td class="num">3,874</td><td class="num">15.81×</td><td class="num">742</td><td class="num">3.66×</td><td class="num">1.99 / 0.51 / 2.76</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS <code>k3 · B64</code></td><td class="num">6,389</td><td class="num">26.08×</td><td class="num">802</td><td class="num">3.96×</td><td class="num">1.99 / 0.31 / 2.55</td><td class="num">3.60 GiB</td><td class="num">4/64 (36.7%)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B1</code></td><td class="num">321</td><td class="num">1.00×</td><td class="num">263</td><td class="num">1.00×</td><td class="num">1.57 / 6.18 / 7.79</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B4</code></td><td class="num">1,040</td><td class="num">3.24×</td><td class="num">555</td><td class="num">2.11×</td><td class="num">1.55 / 1.91 / 3.69</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B8</code></td><td class="num">1,575</td><td class="num">4.91×</td><td class="num">674</td><td class="num">2.56×</td><td class="num">1.56 / 1.26 / 3.04</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B16</code></td><td class="num">2,941</td><td class="num">9.16×</td><td class="num">825</td><td class="num">3.14×</td><td class="num">1.57 / 0.67 / 2.48</td><td class="num">0.90 GiB</td><td class="num">39/64 (80.3%)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B32</code></td><td class="num">4,952</td><td class="num">15.42×</td><td class="num">945</td><td class="num">3.59×</td><td class="num">1.56 / 0.40 / 2.17</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k2 · B64</code></td><td class="num">8,328</td><td class="num">25.94×</td><td class="num">1,021</td><td class="num">3.88×</td><td class="num">1.55 / 0.24 / 2.01</td><td class="num">3.60 GiB</td><td class="num">6/64 (36.4%)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B1</code></td><td class="num">247</td><td class="num">1.00×</td><td class="num">202</td><td class="num">1.00×</td><td class="num">2.06 / 8.05 / 10.14</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B4</code></td><td class="num">794</td><td class="num">3.22×</td><td class="num">427</td><td class="num">2.11×</td><td class="num">2.06 / 2.50 / 4.80</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B8</code></td><td class="num">1,198</td><td class="num">4.86×</td><td class="num">518</td><td class="num">2.57×</td><td class="num">2.07 / 1.66 / 3.95</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B16</code></td><td class="num">2,245</td><td class="num">9.11×</td><td class="num">646</td><td class="num">3.20×</td><td class="num">2.07 / 0.88 / 3.17</td><td class="num">0.90 GiB</td><td class="num">42/64 (82.6%)</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B32</code></td><td class="num">3,772</td><td class="num">15.30×</td><td class="num">721</td><td class="num">3.57×</td><td class="num">2.07 / 0.53 / 2.84</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5090 <code>k3 · B64</code></td><td class="num">6,303</td><td class="num">25.57×</td><td class="num">796</td><td class="num">3.94×</td><td class="num">2.06 / 0.31 / 2.57</td><td class="num">3.60 GiB</td><td class="num">6/64 (38.1%)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B1</code></td><td class="num">190</td><td class="num">1.00×</td><td class="num">160</td><td class="num">1.00×</td><td class="num">2.38 / 10.42 / 12.83</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B4</code></td><td class="num">607</td><td class="num">3.19×</td><td class="num">331</td><td class="num">2.08×</td><td class="num">2.39 / 3.27 / 6.18</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B8</code></td><td class="num">914</td><td class="num">4.80×</td><td class="num">403</td><td class="num">2.53×</td><td class="num">2.39 / 2.17 / 5.08</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B16</code></td><td class="num">1,832</td><td class="num">9.62×</td><td class="num">515</td><td class="num">3.22×</td><td class="num">2.38 / 1.08 / 3.98</td><td class="num">0.90 GiB</td><td class="num">39/64 (84.2%)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B32</code></td><td class="num">2,890</td><td class="num">15.18×</td><td class="num">571</td><td class="num">3.58×</td><td class="num">2.38 / 0.69 / 3.59</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k2 · B64</code></td><td class="num">4,842</td><td class="num">25.43×</td><td class="num">619</td><td class="num">3.88×</td><td class="num">2.38 / 0.41 / 3.31</td><td class="num">3.60 GiB</td><td class="num">3/64 (41.0%)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B1</code></td><td class="num">145</td><td class="num">1.00×</td><td class="num">121</td><td class="num">1.00×</td><td class="num">3.18 / 13.68 / 16.88</td><td class="num">0.06 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B4</code></td><td class="num">464</td><td class="num">3.20×</td><td class="num">258</td><td class="num">2.12×</td><td class="num">3.15 / 4.28 / 7.95</td><td class="num">0.23 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B8</code></td><td class="num">689</td><td class="num">4.75×</td><td class="num">311</td><td class="num">2.57×</td><td class="num">3.18 / 2.88 / 6.58</td><td class="num">0.45 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B16</code></td><td class="num">1,399</td><td class="num">9.65×</td><td class="num">403</td><td class="num">3.32×</td><td class="num">3.15 / 1.42 / 5.08</td><td class="num">0.90 GiB</td><td class="num">36/64 (78.5%)</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B32</code></td><td class="num">2,210</td><td class="num">15.24×</td><td class="num">450</td><td class="num">3.71×</td><td class="num">3.14 / 0.90 / 4.55</td><td class="num">1.80 GiB</td><td class="num">—</td></tr>
<tr><td class="nowrap">RTX 5070 Ti <code>k3 · B64</code></td><td class="num">3,670</td><td class="num">25.30×</td><td class="num">484</td><td class="num">3.99×</td><td class="num">3.18 / 0.54 / 4.24</td><td class="num">3.60 GiB</td><td class="num">3/64 (32.3%)</td></tr>
</tbody>
</table>
</div>
</details>

## 3. Honest Serving Caveats: Where Numbers Diverge {#caveats}

Two details in the receipts above deserve plain-English explanation rather than fine print:

<div class="callout callout-warn">
<p><strong>1. Why 32-token E2E batching is 3.88×–3.99× while decode is 25.3×–26.6×:</strong> In this sweep, <code>Dory2BatchEngine</code> ran with its default serial per-prompt prefill (<code>batched_prefill_chunk = 0</code>, <code>prefill_chunk_size = 512</code>). Prefilling 64 prompts takes a fixed 1.51 s on PRO 6000 (23.6 ms/prompt at <code>k = 2</code>), 1.55 s on RTX 5090 (24.3 ms/prompt), and 2.38 s on RTX 5070 Ti (37.2 ms/prompt). When each reply is only 32 tokens long, decode shrinks to 235 ms at B = 64 on PRO 6000 (238 ms on RTX 5090) — leaving serial prefill at 75.4%–77.5% of wall time on PRO 6000 / RTX 5090 (71.9% on RTX 5070 Ti). Longer 512–2,048-token reasoning traces amortise that fixed cost straight toward the 26× decode ceiling, and turning on <code>batched_prefill_chunk &gt; 0</code> (for equal-length prompt cohorts) or prefix-caching shared system prompts eliminates it for short turns too.</p>
</div>

<div class="callout">
<p><strong>2. Short-rollout exactness vs. 32-step greedy trajectory drift at large <code>B</code>:</strong> Every <code>B = 1</code> eager-vs-graph check across <code>k = 1..4</code> on all three GPUs is <strong>0-bit exact</strong> (for both <code>nvfp4_tc</code> and <code>nvfp4_w4a16</code>), and Stage 5 8-token variable-length W4A16 parity (<code>k = 4</code>) matches <strong>100%</strong> at both B = 4 (4/4) and B = 16 (16/16) across all three GPUs. Over 32-step autoregressive rollouts inside <code>Dory2BatchEngine</code>, however, crossing the Split-K BF16 Tensor Core threshold (<code>M ≥ 8</code>) and block-scaled FP4 activation quantisation threshold (<code>tc_m_thresh = 64</code>) introduces tiny rounding shifts that flip occasional borderline argmax ties — so exact full-sequence match against B = 1 moves from 36–42/64 at B = 16 (78.5%–84.2% token match) to 3–6/64 at B = 64 (32.3%–41.0% token match). That is expected floating-point sensitivity over long greedy chains, not a state-corruption bug.</p>
</div>

### Quality & logit regression check (`v0.2.3` → `v0.3.1`) {#quality-parity}

To verify that none of the `v0.3.1` runtime, CuTe DSL `4.9.1`, or serving-architecture changes degraded output quality relative to [yesterday's `v0.2.3` release](/blog/dory2-4b-blackwell-sleek/), we ran a back-to-back logit, greedy-rollout, and WikiText-103 validation perplexity check on the same RTX 5070 Ti (`SLEEK_DSL_BLOCK=torch`, `torch_loaded: false`):

- **Bit-exact logits &amp; 64-step greedy rollouts (`v0.2.3` vs. `v0.3.1`):** Across `math`, `code`, and `prose` prompts × `k = 1..4` × three NVFP4 arms (`nvfp4_w4a16`, `nvfp4_tc` at `tc_m_thresh = 32` and `64`), **36/36 prefill logit tensors** (`[T, 131,072]`) are **0-bit exact** (`max |Δ| = 0.0`, cos = `1.000000`), **36/36 64-step free-running greedy rollouts** (`2,304` generated tokens) match **`64/64` tokens identically**, and **8/8 `pp2048` graphed logit vectors** (`k = 1..4`, `tc_m_thresh = 32` &amp; `64`) are **0-bit exact** (`max |Δ| = 0.0`).
- **Bit-exact segment-graphed serving (`Dory2PrefillSegmentPlan`):** On all four `512`-token WikiText-103 validation windows (`2,044` evaluated tokens, `k = 2, 3`, `tc_m_thresh = 32` &amp; `64`), full `[512, 131,072]` segment-graphed logits match direct `v0.3.1` **0-bit identically** (`max |Δ| = 0.0`, per-token NLL MAE = `0.0`; `96`-token chunked `use_segment_graphs = True` vs. `False` is likewise `4/4` 0-bit exact).

<div class="table-wrap">
<table class="data-table">
<thead>
<tr>
<th>WikiText-103<br><span class="th-unit">2,044 tok · w=512</span></th>
<th class="num">vLLM BF16<br><span class="th-unit">ref PPL</span></th>
<th class="num">vLLM NVFP4<br><span class="th-unit">ref PPL</span></th>
<th class="num"><code>v0.3.1</code> BF16<br><span class="th-unit">PPL (Δ vLLM)</span></th>
<th class="num"><code>v0.3.1</code> W4A16<br><span class="th-unit">vs. v0.2.3</span></th>
<th class="num"><code>v0.3.1</code> TC<br><span class="th-unit">vs. v0.2.3</span></th>
<th class="num">Seg. Graph<br><span class="th-unit">v0.3.1 TC</span></th>
</tr>
</thead>
<tbody>
<tr><td class="nowrap"><code>k = 1</code></td><td class="num">9.8403</td><td class="num">9.8492</td><td class="num cell-good-1">9.8391 <span class="cmp-note">(−0.0012)</span></td><td class="num cell-good-1">9.8388 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-1">9.9382 <span class="cmp-note">(0-bit)</span></td><td class="num">—</td></tr>
<tr><td class="nowrap"><code>k = 2</code></td><td class="num">9.4289</td><td class="num">9.3765</td><td class="num cell-good-1">9.4366 <span class="cmp-note">(+0.0077)</span></td><td class="num cell-good-1">9.3782 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-1">9.5027 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-2"><strong>9.5027</strong> <span class="cmp-note">(0-bit)</span></td></tr>
<tr><td class="nowrap"><code>k = 3</code></td><td class="num">9.2765</td><td class="num">9.2519</td><td class="num cell-good-1">9.2595 <span class="cmp-note">(−0.0170)</span></td><td class="num cell-good-1">9.2511 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-1">9.3504 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-2"><strong>9.3504</strong> <span class="cmp-note">(0-bit)</span></td></tr>
<tr><td class="nowrap"><code>k = 4</code></td><td class="num">9.1820</td><td class="num">9.1564</td><td class="num cell-good-1">9.1804 <span class="cmp-note">(−0.0016)</span></td><td class="num cell-good-1">9.1643 <span class="cmp-note">(0-bit)</span></td><td class="num cell-good-1">9.3011 <span class="cmp-note">(0-bit)</span></td><td class="num">—</td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Zero quality drift:</strong> <code>v0.3.1</code> BF16 and NVFP4 W4A16 reproduce the committed <code>results_dory2_vllm_parity.json</code> perplexities identically to 4 decimal places (0.0000 drift) and track official NVIDIA vLLM BF16/NVFP4 within 0.017 PPL. On NVFP4 TC, both live <code>v0.2.3</code> and <code>v0.3.1</code> execute the identical <code>sm_120a</code> W4A4/W8A8 block-scaled TC path (M-adaptive thresholds, 1-wave Split-K, and fused adapter dispatch) and match each other <strong>bit-exact</strong> on per-token NLL (<code>MAE = 0.0</code>, identical across <code>per_loop</code> and <code>last_loop</code> KV; the earlier <code>v0.2.2</code> parity JSON predated <code>v0.2.3</code>'s <code>sm_120a</code> block-scaled TC dispatch updates).</p>

## 4. Standalone BSD-3 Repository & 5-Line Quickstart {#quickstart}

Dory 2.0 inference now lives in its own clean **BSD-3-Clause** repository at **[github.com/ologan/dory2-4b](https://github.com/ologan/dory2-4b)**, decoupled from Sleek's core compiler. It requires **zero PyTorch** (`SLEEK_DSL_BLOCK=torch`; all five `v0.3.1` receipts record `torch_loaded: false`) and ships with default **Hugging Face `tokenizers` (0.x and 1.0+)** support.

```python
from dory2 import Dory2BatchEngine, Dory2ForCausalLM

model = Dory2ForCausalLM.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4", enable_blockscaled_tc=True)
engine = Dory2BatchEngine(model, max_batch=64, max_seq=512, num_loops=2, enable_blockscaled_tc=True)
rid = engine.admit(prompt_ids, max_new_tokens=128)
completed = engine.step(k_replay=8)
```

<details><summary>Reproduction receipts &amp; software versions</summary>
<p class="caption">All Sleek <code>v0.3.1</code> measurements above trace directly to the five JSON receipts recorded on 29 December 2026 under Python 3.14.11, target <code>sm_120a</code>, and <code>SLEEK_DSL_BLOCK=torch</code> (<code>torch_loaded: false</code>):</p>
<ul>
<li><code>results/results_dory2_rtxpro6000_v031.json</code> — Stock 600 W NVIDIA RTX PRO 6000 Blackwell Workstation Edition (95.029 GiB usable GDDR7 ECC, 188 SMs, 128 MiB L2, 80 MiB max persisting L2, CUDA 13.5).</li>
<li><code>results/results_dory2_rtx5090_v031.json</code> — Stock 575 W NVIDIA GeForce RTX 5090 (31.448 GiB usable GDDR7, 170 SMs, 96 MiB L2, 60 MiB max persisting L2, CUDA 13.4).</li>
<li><code>results/results_dory2_rtx5070ti_v031.json</code> — NVIDIA GeForce RTX 5070 Ti (300 W, 15.526 GiB usable GDDR7, 70 SMs, 48 MiB L2, 30 MiB max persisting L2, CUDA 13.5).</li>
<li><code>results/results_dory2_rtx5070ti_ablation_v031.json</code> (via <code>benchmarks/bench_v031_ablation.py</code>) — Same-session back-to-back 5-rung causal ablation on RTX 5070 Ti (<code>v0.2.3</code> / CuTe DSL <code>4.9.0</code> → <code>v0.3.1</code> / CuTe DSL <code>4.9.1</code>, <code>per_loop</code> KV/GDP, <code>SLEEK_DSL_BLOCK=torch</code>).</li>
<li><code>results/results_dory2_rtx5070ti_quality_v031.json</code> (via <code>benchmarks/bench_v031_quality_regression.py</code>) — Back-to-back <code>v0.2.3</code> vs. <code>v0.3.1</code> logit, 64-step greedy rollout, WikiText-103 perplexity, and segment-graph parity regression suite on RTX 5070 Ti (<code>SLEEK_DSL_BLOCK=torch</code>).</li>
<li>Prior <code>v0.2.2</code>/<code>v0.2.3</code> references from <a href="/blog/dory2-4b-blackwell-sleek/">yesterday's post</a>: <code>results/results_dory2_vllm_parity.json</code> (vLLM BF16/NVFP4 WikiText-103 parity), <code>results/results_dory2_rtx5090_opt_v023.json</code>, <code>results/results_dory2_rtx5090_pareto_v023.json</code>, <code>results/results_dory2_rtx5090_pp2048_v023.json</code>, <code>results/results_dory2_rtx5070ti_opt_v023.json</code>, and <code>results/results_dory2_rtx5070ti_pareto_v023.json</code>.</li>
</ul>
<p class="caption">Run the zero-PyTorch CPU unit test suite locally with <code>SLEEK_DSL_BLOCK=torch CUDA_VISIBLE_DEVICES="" pytest -q tests/</code> inside <a href="https://github.com/ologan/dory2-4b"><code>ologan/dory2-4b</code></a>.</p>
</details>
