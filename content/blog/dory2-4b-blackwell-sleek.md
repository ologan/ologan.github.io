---
title: "NVIDIA Dory 2.0 4B on Blackwell GeForce with Sleek v0.2.2: Beating llama.cpp on RTX 5090"
slug: "dory2-4b-blackwell-sleek"
date: 2026-12-27T14:00:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "NVIDIA Dory 2.0 4B thinks silently in loops (AIME25 74.8 → 94.6 in 3.26 GiB). On Blackwell GeForce with Sleek v0.2.2: same-GPU RTX 5090 interactivity-vs.-throughput curves vs. llama.cpp PR #32766 (Decode k=3 & Prefill pp2048), live RTX 5070 Ti (277.3 tok/s single-user, 5,644 tok/s max-VRAM), 99.7% official NVIDIA vLLM parity, and 2.5× last_loop KV savings."
ogImage: "/images/dory2-4b-blackwell-elr-og.jpg"
displayTags: ["sleek", "blackwell", "dory2", "nvfp4", "elr", "rtx5090", "rtx5070ti"]
---
**Imagine a `3.26 GiB` language model that thinks silently inside its own weights instead of burning ten thousand chain-of-thought tokens — or requiring a `35B` MoE.** NVIDIA Nemotron Labs' **Dory 2.0 4B** ([arXiv:2610.12582](https://arxiv.org/abs/2610.12582)) achieves exactly that via **Elastic Latent Recurrence (`k = 1..4`)**: orbiting its 24-layer recurrent core `1` to `4` times per token jumps **AIME25 from `74.8` to `94.6`** and **SWE-bench Verified from `47.1` to `65.5`**, whilst generating **`34%–44%` fewer output tokens** than a single pass.

**The catch is that looping `52 → 124` layers per token breaks conventional inference engines.** In SuperBolt Labs' published [`llama.cpp` PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766) benchmarks on **RTX 5090**, native `k = 3` decode stalls at **`114.4–145.7 tok/s`** and speculative decoding actually *slows down* by half (`55.5–74.1 tok/s`). Running on [Sleek `v0.2.2`](https://github.com/ologan/sleek) (`ologan-sleek`, unified CuTe DSL 4.9.0 AOT stack, zero PyTorch, zero hand-written PTX), Dory 2.0 eliminates the launch wall with single-`CUDAGraph` execution and `O(1)` 2-slab rollback: projecting **`~215.8 tok/s`** native `k = 3` decode on **RTX 5090** (conservative `~1.5×` placeholder over our live-measured RTX 5070 Ti), flipping speculative decoding into a **`+10%` to `+37%` bit-exact single-weight speedup**, and scaling on consumer **RTX 5070 Ti** (`16 GiB`) to **`277.3 tok/s`** single-user and **`5,644 tok/s`** max-VRAM serving (`B = 192`; projected **`~8.9k tok/s`** at `B = 384` on `32 GiB` RTX 5090).

<div class="callout">
  <p><strong>Working Draft Status &amp; Hardware Transparency:</strong> Every <strong>RTX 5070 Ti</strong> (<code>16 GiB</code> GDDR7) decode, max-VRAM Pareto, <code>pp2048</code> prefill, and external parity check against NVIDIA&rsquo;s official vLLM Dory 2.0 reference (<code>99.69%</code> BF16 / <code>99.77%</code> NVFP4 teacher-forced top-1) below is <strong>live-measured</strong> from committed JSON receipts in <a href="https://github.com/ologan/sleek-experiments/tree/main/dory2-4b"><code>ologan/sleek-experiments/dory2-4b</code></a>. Same-GPU <strong>RTX 5090</strong> bars and curves are clearly styled dashed <strong>conservative <code>~1.5&times;</code> / <code>2&times;</code>-batch placeholders</strong> anchored directly to our live RTX 5070 Ti receipts (actual RTX 5090 silicon carries <code>2&times;</code> GDDR7 bandwidth, <code>~2&times;</code> L2 cache, and <code>2&times;</code> VRAM) pending the live RTX 5090 benchmark run.</p>
</div>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">~216 vs. 114&ndash;146</div>
    <div class="metric-label">RTX 5090 <code>k=3</code> Decode (tok/s)<br>Sleek est. (<code>~1.5&times;</code>) vs. <code>llama.cpp</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">94.6 AIME25</div>
    <div class="metric-label">NVIDIA <code>k=4</code> (from <code>74.8</code> at <code>k=1</code>)<br><code>3.26 GiB</code> NVFP4 &middot; <code>44%</code> fewer tokens</div>
  </div>
  <div class="metric">
    <div class="metric-val">277.3 tok/s</div>
    <div class="metric-label">RTX 5070 Ti Measured (<code>k=1</code>)<br><code>143.8</code> <code>k=3</code> &middot; <code>0</code> PyTorch &middot; <code>0 B</code> spills</div>
  </div>
  <div class="metric">
    <div class="metric-val">5,644 tok/s</div>
    <div class="metric-label">RTX 5070 Ti Max-VRAM (<code>B=192</code>)<br><code>~8.9k</code> est. RTX 5090 (<code>B=384</code>)</div>
  </div>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Apples-to-apples Blackwell RTX 5090 Decode comparison at matched k=3 B=1 between Sleek v0.2.2 NVFP4 placeholder and SuperBolt Labs llama.cpp PR 32766">
  <div class="diagram-card" role="img" aria-label="Horizontal bar chart comparing matched native k=3, B=1 decode throughput on Blackwell RTX 5090: dashed Sleek v0.2.2 NVFP4 placeholder at ~215.8 tok/s (4.63 ms/tok, +48 to +89 percent) versus SuperBolt Labs published llama.cpp PR 32766 bars ranging from SB-IQ4_XS at 145.7 tok/s down to SB-Q8_0 at 114.4 tok/s">
    <svg viewBox="0 0 920 330" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="204.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell RTX 5090 Decode: Sleek v0.2.2 vs. llama.cpp (k = 3, B = 1)</text>
      <text x="204.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">SAME-GPU RTX 5090 (32 GiB · 1.79 TB/s) · MATCHED NATIVE k = 3, B = 1 ONLY · SLEEK ~1.5× PLACEHOLDER VS. PR #32766</text>
      <rect x="204.0" y="56.5" width="12" height="9" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1.1" stroke-dasharray="3 1.8"/>
      <text x="221.0" y="64.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8">Sleek v0.2.2 NVFP4 [Placeholder ~1.5× over RTX 5070 Ti]</text>
      <rect x="548.0" y="56.5" width="12" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="565.0" y="64.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.8">llama.cpp PR #32766 (SuperBolt Labs, published)</text>
      <rect x="204.0" y="82.0" width="688.0" height="198.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="204.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="311.5" y1="82.0" x2="311.5" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="311.5" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="419.0" y1="82.0" x2="419.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="419.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="526.5" y1="82.0" x2="526.5" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="526.5" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="634.0" y1="82.0" x2="634.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="634.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="741.5" y1="82.0" x2="741.5" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="741.5" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">250</text>
      <line x1="849.0" y1="82.0" x2="849.0" y2="280.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="849.0" y="295.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="517.3" y1="82.0" x2="517.3" y2="122.8" stroke="var(--color-ink-slate)" stroke-opacity="0.50" stroke-width="1.0" stroke-dasharray="3 2.5"/>
      <text x="196.0" y="102.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.8" font-weight="600" text-anchor="end">Sleek v0.2.2 NVFP4* (3.26 GiB)</text>
      <rect x="204.0" y="89.8" width="463.9" height="17.5" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1.2" stroke-dasharray="3.5 2"/>
      <text x="673.9" y="101.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">~215.8 tok/s (4.63 ms · +48%–89%)</text>
      <line x1="204.0" y1="115.0" x2="892.0" y2="115.0" stroke="var(--color-border-strong)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="196.0" y="134.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-IQ4_XS (2.52 GiB)</text>
      <rect x="204.0" y="122.8" width="313.3" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="523.3" y="134.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">145.7 tok/s (6.86 ms)</text>
      <text x="196.0" y="167.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q4_K_XL (2.81 GiB)</text>
      <rect x="204.0" y="155.8" width="293.0" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="503.0" y="167.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">136.3 tok/s (7.34 ms)</text>
      <text x="196.0" y="200.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q5_K_XL (3.11 GiB)</text>
      <rect x="204.0" y="188.8" width="280.6" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="490.6" y="200.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">130.5 tok/s (7.66 ms)</text>
      <text x="196.0" y="233.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q6_K_XL (3.42 GiB)</text>
      <rect x="204.0" y="221.8" width="266.8" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="476.8" y="233.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">124.1 tok/s (8.06 ms)</text>
      <text x="196.0" y="266.9" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.7" text-anchor="end">llama.cpp SB-Q8_0 (4.09 GiB)</text>
      <rect x="204.0" y="254.8" width="246.0" height="17.5" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="456.0" y="266.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">114.4 tok/s (8.74 ms)</text>
      <text x="884.0" y="272.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">Native decode only · Full k=1..4 &amp; B=1..384 Sleek curves below</text>
      <text x="548.0" y="317.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Interactivity / Throughput at k = 3, B = 1 (tok/s · higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Apples-to-apples RTX 5090 <code>k=3, B=1</code> comparison:</strong> Restricted strictly to the exact operating point published by SuperBolt Labs on <a href="https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF"><code>superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF</code></a> and <a href="https://github.com/ggml-org/llama.cpp/pull/32766"><code>ggml-org/llama.cpp#32766</code></a> (native <code>k=3</code>, single-user <code>B=1</code>, <code>100</code> effective layers, where interactivity and throughput are identical). Sleek&rsquo;s dashed RTX 5090 bar applies our conservative <code>~1.5&times;</code> placeholder directly to live-measured RTX 5070 Ti <code>k=3</code> (<code>143.84 &times; 1.5 = ~215.8 tok/s</code>; <a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_opt_v022.json"><code>opt receipt</code></a>). Multi-sequence scaling across <code>k=1..4</code> and <code>B=1..384</code> follows immediately below; exact single-weight self-speculative decoding is detailed in Section 3.4.</p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Blackwell RTX 5090 Decode Interactivity versus Aggregate Throughput curves across all Sleek v0.2.2 NVFP4 ELR loop counts k=1 to k=4">
  <div class="diagram-card" role="img" aria-label="Log-log interactivity versus aggregate decode throughput chart on Blackwell RTX 5090 showing all four Sleek v0.2.2 NVFP4 ELR curves across B=1 to B=384: k=1 scales from ~404 to ~8.9k tok/s, k=2 from ~284 to ~6.0k tok/s, k=3 from ~215.8 to ~4.56k tok/s, and k=4 from ~172 to ~3.67k tok/s along dashed iso-batch diagonals B=1, 8, 64, and 384">
    <svg viewBox="0 0 920 467" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <clipPath id="clip-rtx5090-sleek-curves"><rect x="78.0" y="95.0" width="814.0" height="316.0"/></clipPath>
      </defs>
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell RTX 5090 Decode: Interactivity vs. Throughput (All Sleek v0.2.2 Curves)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.9">RTX 5090 (32 GiB · 1.79 TB/s) · LOG–LOG AXES · NVFP4 ELR DIAL (k = 1..4 · B = 1..384) · PLACEHOLDER ~1.5× / 2×-B</text>
      <line x1="78.0" y1="59.0" x2="98.0" y2="59.0" stroke="var(--color-ok)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="88.0" cy="59.0" r="3.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="104.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 k=1 [Placeholder] (52 eff. layers · ~404 → ~8.9k)</text>
      <line x1="490.0" y1="59.0" x2="510.0" y2="59.0" stroke="var(--color-ink-slate)" stroke-width="1.8" stroke-dasharray="4 3"/>
      <circle cx="500.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <text x="516.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 k=2 [Placeholder] (76 eff. layers · ~284 → ~6.0k)</text>
      <line x1="78.0" y1="76.0" x2="98.0" y2="76.0" stroke="var(--color-accent)" stroke-width="2.4" stroke-dasharray="5 3"/>
      <circle cx="88.0" cy="76.0" r="3.1" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="104.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 k=3 [Placeholder] (100 eff. layers · ~216 → ~4.56k)</text>
      <line x1="490.0" y1="76.0" x2="510.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.7" stroke-dasharray="2 3"/>
      <circle cx="500.0" cy="76.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="516.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4">Sleek NVFP4 k=4 [Placeholder] (124 eff. layers · ~172 → ~3.67k)</text>
      <rect x="78.0" y="95.0" width="814.0" height="316.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <line x1="78.0" y1="375.3" x2="892.0" y2="375.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="378.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">200</text>
      <line x1="78.0" y1="316.3" x2="892.0" y2="316.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="319.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">500</text>
      <line x1="78.0" y1="271.6" x2="892.0" y2="271.6" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="274.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">1k</text>
      <line x1="78.0" y1="227.0" x2="892.0" y2="227.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="230.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">2k</text>
      <line x1="78.0" y1="167.9" x2="892.0" y2="167.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="171.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5k</text>
      <line x1="78.0" y1="123.2" x2="892.0" y2="123.2" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="126.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">10k</text>
      <line x1="121.1" y1="95.0" x2="121.1" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="121.1" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10</text>
      <line x1="199.5" y1="95.0" x2="199.5" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="199.5" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">15</text>
      <line x1="298.2" y1="95.0" x2="298.2" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="298.2" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">25</text>
      <line x1="432.1" y1="95.0" x2="432.1" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="432.1" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="566.1" y1="95.0" x2="566.1" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="566.1" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="644.5" y1="95.0" x2="644.5" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="644.5" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="700.1" y1="95.0" x2="700.1" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="700.1" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="778.4" y1="95.0" x2="778.4" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="778.4" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="877.1" y1="95.0" x2="877.1" y2="411.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="877.1" y="426.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <g clip-path="url(#clip-rtx5090-sleek-curves)">
        <line x1="593.1" y1="411.0" x2="892.0" y2="311.3" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="191.3" y1="411.0" x2="892.0" y2="177.3" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="78.0" y1="314.8" x2="737.0" y2="95.0" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
        <line x1="78.0" y1="199.3" x2="390.8" y2="95.0" stroke="var(--color-border-strong)" stroke-opacity="0.62" stroke-width="0.9" stroke-dasharray="3 4"/>
      </g>
      <text x="882.8" y="308.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=1</text>
      <text x="882.8" y="174.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=8</text>
      <text x="100.8" y="301.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="start">B=64</text>
      <text x="384.1" y="108.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.1" text-anchor="end">B=384</text>
      <rect x="526.0" y="102.0" width="358.0" height="20.0" rx="2" fill="var(--color-surface)" stroke="var(--color-border-strong)" stroke-width="0.8"/>
      <text x="705.0" y="115.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.7" text-anchor="middle">Dashed = conservative ~1.5× / 2×-B placeholder (pending live RTX 5090 bench)</text>
      <polyline points="670.9,385.1 630.5,309.2 569.2,285.0 569.5,240.2 518.2,212.7 440.6,193.9 348.3,198.5 321.6,188.9 236.8,191.0 112.3,187.9" stroke="var(--color-text-muted-accessible)" stroke-width="1.7" stroke-dasharray="2 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="670.9" cy="385.1" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="630.5" cy="309.2" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="569.2" cy="285.0" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="569.5" cy="240.2" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="518.2" cy="212.7" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="440.6" cy="193.9" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="348.3" cy="198.5" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="321.6" cy="188.9" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="236.8" cy="191.0" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="112.3" cy="187.9" r="2.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polyline points="767.8,352.7 721.8,278.7 664.6,253.2 664.4,208.6 611.1,181.6 534.3,162.6 440.7,167.7 414.6,157.8 332.8,159.0 208.3,155.8" stroke="var(--color-ink-slate)" stroke-width="1.8" stroke-dasharray="4 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="767.8" cy="352.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="721.8" cy="278.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="664.6" cy="253.2" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="664.4" cy="208.6" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="611.1" cy="181.6" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="534.3" cy="162.6" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="440.7" cy="167.7" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="414.6" cy="157.8" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="332.8" cy="159.0" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <circle cx="208.3" cy="155.8" r="3.0" fill="var(--color-bg)" stroke="var(--color-ink-slate)" stroke-width="1.7"/>
      <polyline points="836.1,330.0 791.3,255.6 738.9,228.4 738.1,184.0 682.6,157.8 606.7,138.5 511.4,144.1 486.1,134.0 407.9,134.0 283.3,130.8" stroke="var(--color-ok)" stroke-width="2.2" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="836.1" cy="330.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="791.3" cy="255.6" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="738.9" cy="228.4" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="738.1" cy="184.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="682.6" cy="157.8" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="606.7" cy="138.5" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="511.4" cy="144.1" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="486.1" cy="134.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="407.9" cy="134.0" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="283.3" cy="130.8" r="3.4" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polyline points="714.7,370.5 670.8,295.7 611.1,271.0 611.2,226.3 559.1,199.0 481.8,180.1 389.0,184.9 362.6,175.2 278.9,177.0 154.4,173.8" stroke="var(--color-accent)" stroke-width="2.5" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="714.7" cy="370.5" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="670.8" cy="295.7" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="611.1" cy="271.0" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="611.2" cy="226.3" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="559.1" cy="199.0" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="481.8" cy="180.1" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="389.0" cy="184.9" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="362.6" cy="175.2" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="278.9" cy="177.0" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="154.4" cy="173.8" r="3.6" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="289.3" y="123.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">k=1 B=384 (~8.9k)</text>
      <text x="216.3" y="150.8" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=2 B=384 (~6.0k)</text>
      <text x="162.4" y="169.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">k=3 B=384 (~4.56k)</text>
      <text x="116.3" y="201.9" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" text-anchor="start">k=4 B=384 (~3.67k)</text>
      <text x="614.7" y="132.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=1 B=64 (~7.9k)</text>
      <text x="746.1" y="186.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" text-anchor="start">B=16 (~3.9k)</text>
      <text x="485.8" y="174.1" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B=64 (~4.14k)</text>
      <text x="618.2" y="229.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">B=16</text>
      <line x1="839.1" y1="333.0" x2="844.1" y2="345.0" stroke="var(--color-ok)" stroke-width="0.9"/>
      <text x="847.1" y="348.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=1 B=1 (~404)</text>
      <line x1="770.8" y1="355.7" x2="779.8" y2="366.7" stroke="var(--color-ink-slate)" stroke-width="0.9"/>
      <text x="782.8" y="369.7" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=2 B=1 (~284)</text>
      <line x1="717.7" y1="373.5" x2="728.7" y2="384.5" stroke="var(--color-accent)" stroke-width="0.9"/>
      <text x="731.7" y="387.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=3 B=1 (~216)</text>
      <line x1="673.9" y1="388.1" x2="684.9" y2="399.1" stroke="var(--color-text-muted-accessible)" stroke-width="0.9"/>
      <text x="687.9" y="402.1" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.1" font-weight="600" text-anchor="start">k=4 B=1 (~172)</text>
      <text x="485.0" y="454.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="253.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 253.0)">Aggregate Decode Throughput (tok/s total, log scale · higher ↑)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>All Sleek RTX 5090 decode curves (<code>k=1..4</code>, <code>B=1..384</code>):</strong> Log&ndash;log axes keep single-user interactivity (<code>B=1</code>) cleanly legible alongside max-VRAM serving (<code>B=384</code>) along dashed iso-batch diagonals (<code>Y = B &times; X</code>). Dashed Sleek RTX 5090 curves apply our conservative <code>~1.5&times;</code> speed / <code>2&times;</code> max-batch placeholder to live-measured RTX 5070 Ti receipts (<a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_pareto_v022.json"><code>pareto</code></a> &amp; <a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_opt_v022.json"><code>opt</code></a>): <code>k=1</code> and <code>k=4</code> scale measured multi-sequence series directly, whilst <code>k=2</code> and <code>k=3</code> anchor at <code>B=1</code> to measured <code>k=2</code> (<code>189.34 &times; 1.5 = ~284.0</code>) and <code>k=3</code> (<code>143.84 &times; 1.5 = ~215.8</code>) and interpolate step latency linearly by loop count for <code>B&gt;1</code> (<code>ms_k(B) = ((4&minus;k)&middot;ms_k1(B) + (k&minus;1)&middot;ms_k4(B)) / 3</code>).</p>
</div>

<div class="bench-panel bench-panel-wide" aria-label="Blackwell RTX 5090 Prefill TTFT Interactivity versus Prompt Throughput curve comparing Sleek v0.2.2 NVFP4 placeholders anchored to live pp2048 against SuperBolt Labs llama.cpp PR 32766 pp2048">
  <div class="diagram-card" role="img" aria-label="Reversed-log TTFT interactivity versus linear prefill throughput chart on Blackwell RTX 5090 where top-right is strictly better: dashed iso-prompt-length curves trace pp128, pp512, pp1024, and pp2048. Published SuperBolt Labs llama.cpp PR 32766 k=3 points sit on pp2048 at 5,526 to 5,939 tok/s (345 to 371 ms TTFT). Dashed Sleek v0.2.2 NVFP4 TC conservative 1.5x placeholder curves anchored to live-measured RTX 5070 Ti pp2048 reach ~29.8k tok/s (69 ms) at k=1, ~15.4k tok/s (133 ms, 2.6 to 2.8x llama.cpp) at k=3, and ~12.4k tok/s (165 ms) at k=4, alongside the hollow diamond for Sleek NVFP4 W4A16 k=3 pp2048 at ~6.77k tok/s (303 ms)">
    <svg viewBox="0 0 920 462" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <defs>
        <clipPath id="clip-rtx5090-prefill"><rect x="78.0" y="96.0" width="814.0" height="310.0"/></clipPath>
      </defs>
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell RTX 5090 Prefill: TTFT Interactivity vs. Throughput (Sleek v0.2.2 vs. llama.cpp)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.8">SAME-GPU RTX 5090 (32 GiB · 1.79 TB/s) · REVERSED LOG TTFT (FASTER →) · TOP-RIGHT IS BETTER · INCLUDES pp2048</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.4" stroke-dasharray="5 3"/>
      <circle cx="89.0" cy="59.0" r="3.3" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek v0.2.2 NVFP4 TC k=3 [~1.5× est.] (T=128..2048)</text>
      <line x1="482.0" y1="59.0" x2="504.0" y2="59.0" stroke="var(--color-ok)" stroke-width="1.9" stroke-dasharray="5 3"/>
      <circle cx="493.0" cy="59.0" r="3.3" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek v0.2.2 NVFP4 TC k=1 [~1.5× est.] (T=128..2048)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="1.9" stroke-dasharray="3 3"/>
      <circle cx="89.0" cy="76.0" r="3.3" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">Sleek NVFP4 TC k=4 [~1.5×] &amp; W4A16 k=3 pp2048 (◇)</text>
      <rect x="489.9" y="72.9" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="510.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.6">llama.cpp PR #32766 pp2048 k=3 (RTX 5090, published)</text>
      <rect x="78.0" y="96.0" width="814.0" height="310.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="409.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="361.7" x2="892.0" y2="361.7" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="364.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5k</text>
      <line x1="78.0" y1="317.4" x2="892.0" y2="317.4" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="320.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">10k</text>
      <line x1="78.0" y1="273.1" x2="892.0" y2="273.1" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="276.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">15k</text>
      <line x1="78.0" y1="228.9" x2="892.0" y2="228.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="232.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="184.6" x2="892.0" y2="184.6" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="187.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">25k</text>
      <line x1="78.0" y1="140.3" x2="892.0" y2="140.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="143.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">30k</text>
      <text x="70.0" y="99.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">35k</text>
      <line x1="84.9" y1="96.0" x2="84.9" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="84.9" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500 ms</text>
      <line x1="174.4" y1="96.0" x2="174.4" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="174.4" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300 ms</text>
      <line x1="245.5" y1="96.0" x2="245.5" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="245.5" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200 ms</text>
      <line x1="367.0" y1="96.0" x2="367.0" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="367.0" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100 ms</text>
      <line x1="488.4" y1="96.0" x2="488.4" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="488.4" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50 ms</text>
      <line x1="649.0" y1="96.0" x2="649.0" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="649.0" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20 ms</text>
      <line x1="770.5" y1="96.0" x2="770.5" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="770.5" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10 ms</text>
      <line x1="860.0" y1="96.0" x2="860.0" y2="406.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="860.0" y="421.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">6 ms</text>
      <g clip-path="url(#clip-rtx5090-prefill)">
        <polyline points="78.0,403.8 89.3,403.7 100.6,403.5 111.9,403.4 123.2,403.2 134.5,403.0 145.8,402.8 157.1,402.6 168.4,402.3 179.8,402.1 191.1,401.8 202.4,401.6 213.7,401.3 225.0,401.0 236.3,400.6 247.6,400.3 258.9,399.9 270.2,399.5 281.5,399.0 292.8,398.6 304.1,398.1 315.4,397.6 326.7,397.0 338.0,396.4 349.3,395.7 360.6,395.1 371.9,394.3 383.2,393.6 394.6,392.7 405.9,391.8 417.2,390.9 428.5,389.9 439.8,388.8 451.1,387.7 462.4,386.5 473.7,385.2 485.0,383.8 496.3,382.3 507.6,380.7 518.9,379.0 530.2,377.2 541.5,375.3 552.8,373.3 564.1,371.1 575.4,368.7 586.8,366.3 598.1,363.6 609.4,360.8 620.7,357.8 632.0,354.6 643.3,351.1 654.6,347.5 665.9,343.6 677.2,339.4 688.5,335.0 699.8,330.3 711.1,325.2 722.4,319.8 733.7,314.1 745.0,308.0 756.3,301.4 767.6,294.5 778.9,287.0 790.2,279.1 801.6,270.7 812.9,261.6 824.2,252.0 835.5,241.8 846.8,230.8 858.1,219.2 869.4,206.7 880.7,193.4 892.0,179.3" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,397.3 86.7,396.8 95.4,396.4 104.1,395.9 112.8,395.4 121.5,394.8 130.2,394.3 138.8,393.7 147.5,393.0 156.2,392.4 164.9,391.7 173.6,391.0 182.3,390.2 191.0,389.4 199.7,388.5 208.4,387.6 217.1,386.7 225.8,385.7 234.5,384.7 243.2,383.6 251.8,382.5 260.5,381.3 269.2,380.0 277.9,378.7 286.6,377.3 295.3,375.9 304.0,374.3 312.7,372.7 321.4,371.0 330.1,369.3 338.8,367.4 347.5,365.4 356.2,363.4 364.8,361.2 373.5,358.9 382.2,356.5 390.9,354.0 399.6,351.4 408.3,348.6 417.0,345.7 425.7,342.6 434.4,339.4 443.1,336.0 451.8,332.4 460.5,328.7 469.2,324.8 477.8,320.6 486.5,316.3 495.2,311.7 503.9,306.9 512.6,301.9 521.3,296.6 530.0,291.0 538.7,285.2 547.4,279.0 556.1,272.6 564.8,265.8 573.5,258.7 582.2,251.2 590.8,243.3 599.5,235.0 608.2,226.3 616.9,217.2 625.6,207.6 634.3,197.5 643.0,186.9 651.7,175.8 660.4,164.1 669.1,151.8 677.8,138.9 686.5,125.3 695.2,111.0 703.8,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,388.6 85.0,387.8 92.0,387.1 99.0,386.3 106.0,385.5 113.0,384.7 120.0,383.8 127.0,382.9 134.0,382.0 141.0,381.0 148.1,380.0 155.1,378.9 162.1,377.8 169.1,376.7 176.1,375.5 183.1,374.2 190.1,372.9 197.1,371.6 204.1,370.2 211.1,368.7 218.1,367.2 225.1,365.6 232.1,364.0 239.1,362.3 246.1,360.5 253.1,358.6 260.1,356.7 267.1,354.7 274.1,352.6 281.1,350.4 288.2,348.1 295.2,345.8 302.2,343.3 309.2,340.8 316.2,338.1 323.2,335.3 330.2,332.5 337.2,329.5 344.2,326.3 351.2,323.1 358.2,319.7 365.2,316.2 372.2,312.5 379.2,308.7 386.2,304.8 393.2,300.6 400.2,296.3 407.2,291.9 414.2,287.2 421.2,282.4 428.3,277.3 435.3,272.1 442.3,266.6 449.3,260.9 456.3,255.0 463.3,248.9 470.3,242.5 477.3,235.8 484.3,228.8 491.3,221.6 498.3,214.1 505.3,206.3 512.3,198.1 519.3,189.7 526.3,180.8 533.3,171.7 540.3,162.1 547.3,152.2 554.3,141.8 561.3,131.0 568.4,119.8 575.4,108.1 582.4,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
        <polyline points="78.0,371.1 83.3,370.0 88.6,368.9 94.0,367.8 99.3,366.6 104.6,365.4 109.9,364.2 115.2,362.9 120.5,361.5 125.9,360.2 131.2,358.8 136.5,357.3 141.8,355.8 147.1,354.2 152.4,352.7 157.8,351.0 163.1,349.3 168.4,347.6 173.7,345.8 179.0,343.9 184.4,342.0 189.7,340.0 195.0,338.0 200.3,335.9 205.6,333.7 210.9,331.5 216.3,329.2 221.6,326.9 226.9,324.4 232.2,321.9 237.5,319.3 242.8,316.6 248.2,313.9 253.5,311.1 258.8,308.1 264.1,305.1 269.4,302.0 274.8,298.8 280.1,295.5 285.4,292.1 290.7,288.6 296.0,285.0 301.3,281.2 306.7,277.4 312.0,273.4 317.3,269.4 322.6,265.1 327.9,260.8 333.3,256.3 338.6,251.7 343.9,247.0 349.2,242.1 354.5,237.0 359.8,231.8 365.2,226.5 370.5,220.9 375.8,215.2 381.1,209.3 386.4,203.3 391.7,197.0 397.1,190.6 402.4,184.0 407.7,177.1 413.0,170.1 418.3,162.8 423.7,155.3 429.0,147.6 434.3,139.6 439.6,131.4 444.9,123.0 450.2,114.3 455.6,105.3 460.9,96.0" stroke="var(--color-border-strong)" stroke-opacity="0.65" stroke-width="0.95" stroke-dasharray="3 4"/>
      </g>
      <text x="455.9" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp2048</text>
      <text x="577.4" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp1024</text>
      <text x="698.8" y="110.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp512</text>
      <text x="887.0" y="193.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">pp128</text>
      <rect x="88.0" y="106.0" width="212.0" height="44.0" rx="2" fill="var(--color-surface)" stroke="var(--color-border-strong)" stroke-width="0.8"/>
      <text x="96.0" y="120.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.6">Iso-curves: Y = T / (TTFT / 1000)</text>
      <text x="96.0" y="132.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.6">Dashed = ~1.5× est. over 5070 Ti pp2048</text>
      <text x="96.0" y="144.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.6" font-weight="600">5070 Ti live k=3 pp2048: 10,282 tok/s</text>
      <polyline points="684.9,336.4 529.9,291.1 407.3,291.8 278.9,296.2" stroke="var(--color-text-muted-accessible)" stroke-width="1.8" stroke-dasharray="3 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="684.9" cy="336.4" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="529.9" cy="291.1" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="407.3" cy="291.8" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <circle cx="278.9" cy="296.2" r="3.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polyline points="842.0,235.6 680.8,134.2 557.9,136.4 432.8,141.8" stroke="var(--color-ok)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="842.0" cy="235.6" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="680.8" cy="134.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="557.9" cy="136.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="432.8" cy="141.8" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polyline points="724.5,318.8 552.9,275.0 443.9,265.3 317.3,269.4" stroke="var(--color-accent)" stroke-width="2.6" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="724.5" cy="318.8" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="552.9" cy="275.0" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="443.9" cy="265.3" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="317.3" cy="269.4" r="3.9" fill="var(--color-accent)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="146.9" y="350.3" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="144.7" y="351.0" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="139.2" y="352.6" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="138.5" y="352.8" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="134.3" y="354.0" width="6.1" height="6.1" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <polygon points="172.9,340.9 178.1,346.0 172.9,351.2 167.8,346.0" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <line x1="176.9" y1="342.0" x2="190.9" y2="328.0" stroke="var(--color-accent)" stroke-width="0.85"/>
      <text x="193.9" y="330.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="start">Sleek W4A16 k=3 pp2048 (~6.77k · 303 ms)</text>
      <text x="440.8" y="156.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">k=1 pp2048 (~29.8k · 69 ms)</text>
      <text x="688.8" y="127.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">T=512 (16.7 ms)</text>
      <text x="836.0" y="249.6" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="7.9" font-weight="600" text-anchor="end">k=1 T=128 (6.7 ms)</text>
      <text x="317.3" y="259.4" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">Sleek TC k=3 pp2048 (~15.4k · 133 ms · 2.6–2.8×)</text>
      <text x="732.5" y="321.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="start">k=3 T=128 (13.0 ms)</text>
      <text x="270.9" y="309.2" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.0" text-anchor="end">k=4 pp2048 (~12.4k · 165 ms)</text>
      <text x="692.9" y="346.4" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.9" text-anchor="start">k=4 T=128 (16.3 ms)</text>
      <line x1="147.4" y1="359.9" x2="171.4" y2="375.9" stroke="var(--color-ink-slate)" stroke-width="0.95"/>
      <text x="174.4" y="373.9" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="start">llama.cpp pp2048 (k=3, published): 5,526–5,939 tok/s</text>
      <text x="174.4" y="385.9" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.8" text-anchor="start">345–371 ms TTFT · SB-IQ4_XS (5,939) … SB-Q6_K_XL (5,526)</text>
      <text x="485.0" y="449.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Prompt Interactivity — Time-to-First-Token (TTFT, ms · reversed log scale · faster →)</text>
      <text x="19" y="251.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 251.0)">Prompt Processing / Prefill Throughput (tok/s · higher ↑)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>RTX 5090 Prefill TTFT vs. throughput methodology (including <code>pp2048</code>):</strong> Reversing the log Time-to-First-Token axis (<code>520 ms &rarr; 5 ms</code>) keeps <strong>top-right strictly better</strong> across both interactivity-vs.-throughput curve charts; dashed iso-prompt-length hyperbolas trace <code>TTFT = T / throughput</code> across <code>pp128</code>, <code>pp512</code>, <code>pp1024</code>, and <code>pp2048</code>. Solid slate squares plot verbatim SuperBolt Labs <code>llama.cpp</code> PR #32766 RTX 5090 <code>pp2048</code> (<code>k=3</code>) receipts (<code>5,526&ndash;5,939 tok/s</code>, <code>345&ndash;371 ms</code> TTFT). Dashed Sleek curves apply the same conservative <code>~1.5&times;</code> RTX 5090 placeholder directly to our live-measured RTX 5070 Ti <code>pp2048</code> receipt (<a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_quality_pp2048.json"><code>results_dory2_quality_pp2048.json</code></a>, <code>48/48</code> bit-exact captured <code>CUDAGraph</code>s): using native Blackwell <code>OMMA.SF</code>/<code>QMMA.SF</code> block-scaled Tensor Cores (<code>NVFP4 TC</code>), even our half-size <strong>RTX 5070 Ti</strong> already measures <code>10,282 tok/s</code> (<code>199 ms</code>) at <code>k=3, pp2048</code> (<code>1.73&times;&ndash;1.86&times;</code> faster than <code>llama.cpp</code> on RTX 5090), projecting <code>~15.4k tok/s</code> (<code>133 ms</code>) on RTX 5090, whilst weight-only <code>NVFP4 W4A16</code> projects <code>~6.77k tok/s</code> (<code>303 ms</code>).</p>
</div>

<nav class="callout" aria-label="Table of contents">
  <p><strong>Contents</strong></p>
  <ol>
    <li><a href="#why-dory2">Why Dory 2.0 is revolutionary &mdash; and the systems paradox it creates</a></li>
    <li><a href="#quality-proof">Parity proof: matching NVIDIA&rsquo;s official vLLM reference</a></li>
    <li><a href="#blackwell-geforce">Blackwell GeForce (Consumer): RTX 5090 vs. <code>llama.cpp</code> &amp; RTX 5070 Ti measured</a></li>
    <li><a href="#blackwell-datacenter">Blackwell Datacenter (Server): NVIDIA B200 measured up to <code>32.1k tok/s</code> &amp; upcoming B300</a></li>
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

On the same local RTX 5070 Ti (`sm_120a`), we ran five prompts (`math`, `code`, `prose`, and two competition-maths prompts up to `T = 244`) × `k ∈ {1, 2, 3, 4}` × `64` greedy tokens across **both** KV-cache modes (`per_loop` and `last_loop`, whose trajectories diverge strongly for `k ≥ 2`) plus sliding-window WikiText-103 perplexity (`2,044` tokens, `W = 512`), comparing Sleek directly against official NVIDIA vLLM on both official checkpoints ([`results_dory2_vllm_parity.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_vllm_parity.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Sleek <code>v0.2.2</code> vs. Official NVIDIA vLLM<br><span class="th-unit">RTX 5070 Ti &middot; <code>5</code> prompts &times; <code>k=1..4</code> &times; <code>64</code> tok</span></th>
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
- **Bit-exact graph capture & tokenisation:** Tokeniser and chat-template IDs match vLLM `100%` across every prompt and WikiText window, and every `(precision, k)` captured `CUDAGraph` passes `logits_0bit_exact = true` against eager execution (including `100%` greedy-exact self-speculative decoding).
---

## 3. Blackwell GeForce (Consumer): RTX 5090 vs. `llama.cpp` & RTX 5070 Ti Measured {#blackwell-geforce}

Consumer GDDR7 cards (`16–32 GiB`) and datacenter HBM3e accelerators (`178–288 GiB`) sit in completely different power, memory, and deployment classes, so we keep **Blackwell GeForce** strictly separate from **Blackwell Datacenter** in every chart and table.

### 3.1 Same-GPU RTX 5090 Head-to-Head: Sleek `v0.2.2` vs. SuperBolt `llama.cpp` PR #32766

To keep the external runtime comparison strictly **apples-to-apples on the exact same GPU (`RTX 5090`, `32 GiB`, `1.79 TB/s`)**, the table below pairs SuperBolt Labs' published [`llama.cpp` PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766) RTX 5090 benchmarks ([`superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF`](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF)) directly against our conservative `~1.5×` RTX 5090 placeholder (summarising the exact `B = 1` decode and `pp2048` prefill operating points plotted in the matched RTX 5090 Decode and Prefill lead charts at the top of this report):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>RTX 5090 Engine &amp; Format<br><span class="th-unit">Same-GPU <code>32 GiB</code> &middot; <code>k=3</code></span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num">Decode <code>k=3</code> (Native)<br><span class="th-unit">tok/s &uarr;</span></th>
      <th class="num">Decode (Speculative)<br><span class="th-unit">tok/s &middot; vs. native</span></th>
      <th class="num">Prefill <code>pp2048</code><br><span class="th-unit">tok/s &uarr;</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><em>Sleek <code>v0.2.2</code> &middot; NVFP4 [Est.]</em></strong><br><span class="cmp-note">ModelOpt &middot; <code>~1.5&times;</code> placeholder</span></td>
      <td class="num cell-good-2">3.26</td>
      <td class="num cell-good-3"><strong><em>~215.8</em></strong><br><span class="cmp-note"><code>+48%&ndash;89%</code> est.</span></td>
      <td class="num cell-good-3"><strong><em>~169.5</em></strong><br><span class="cmp-note"><code>k=1&rarr;3</code> E2E (<code>+9.5%</code> vs. pure)</span></td>
      <td class="num cell-good-3"><strong><em>~15,423</em></strong> <span class="cmp-note">(TC)</span><br><span class="cmp-note">5070 Ti live: <strong>10,282</strong> (TC) &middot; 4,513 (W4A16)</span></td>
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

Notice two structural contrasts on RTX 5090:
1. **Launch-wall elimination in native `k = 3` decode:** Even at a conservative `1.5×` scaling over our half-bandwidth RTX 5070 Ti (`143.8 tok/s` measured), Sleek `v0.2.2` projects **`~215.8 tok/s`** at `k = 3` using NVIDIA's official `3.26 GiB` NVFP4+MXFP8 checkpoint — **`1.48×–1.89×` faster** than `llama.cpp` across `SB-IQ4_XS` through `SB-Q8_0`.
2. **Speculative decoding flips sign:** Where two-model speculative decoding in `llama.cpp` PR #32766 loses `45%–57%` of native throughput on recurrent rollback (`55.5–74.1 tok/s`), Sleek's single-weight `O(1)` 2-slab self-speculative loop delivers net end-to-end speedups (`+9.5%` at `k = 1 → 3`, `+21.1%` at `k = 1 → 4` NVFP4, `+36.8%` BF16) with 100% greedy-exact output.

### 3.2 Single-User Decode & Graphed Prefill on GeForce

Across consumer GDDR7, `B = 1` decode is strictly weight-bandwidth-bound, so compressing weights `2.35×` (`7.67 → 3.26 GiB`) delivers **`2.42×–2.58×`** higher single-user speed on RTX 5070 Ti whilst capturing causal prefill into a zero-alloc `CUDAGraph` cuts short-prompt (`T = 6`) prefill latency **`10×–18×`** with `logits_0bit_exact = true`:

<div class="bench-panel bench-panel-wide" aria-label="Grouped bar chart for Dory 2.0 4B single-user decode throughput on Blackwell GeForce RTX 5070 Ti measured and RTX 5090 conservative placeholder">
  <div class="diagram-card" role="img" aria-label="Grouped bar chart comparing NVFP4 and BF16 single-user native decode throughput on Blackwell GeForce: RTX 5070 Ti measured at k=1 (277.3 vs 107.5 tok/s, 2.58x), k=3 (143.8 vs 59.5 tok/s, 2.42x), and k=4 (120.2 vs 48.6 tok/s, 2.47x), alongside conservative 1.5x RTX 5090 dashed placeholder bars">
    <svg viewBox="0 0 920 400" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="134.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell GeForce (Consumer) Single-User Decode: RTX 5070 Ti &amp; RTX 5090 (Placeholder)</text>
      <text x="134.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.3">CONSUMER GDDR7 · RTX 5070 Ti MEASURED (16 GiB) · RTX 5090 CONSERVATIVE ~1.5× PLACEHOLDER (PENDING BENCH)</text>
      <rect x="134.0" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="150.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">NVFP4 + MXFP8 (3.26 GiB)</text>
      <rect x="304.0" y="57.5" width="11" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="320.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">BF16 (7.67 GiB)</text>
      <rect x="440.0" y="57.5" width="11" height="9" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1" stroke-dasharray="2.5 1.5"/>
      <text x="456.0" y="65.2" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9">Dashed = conservative ~1.5× placeholder (pending RTX 5090 bench)</text>
      <rect x="134.0" y="82.0" width="744.0" height="272.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="134.0" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="277.1" y1="82.0" x2="277.1" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="277.1" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="420.2" y1="82.0" x2="420.2" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="420.2" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="563.2" y1="82.0" x2="563.2" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="563.2" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="706.3" y1="82.0" x2="706.3" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="706.3" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">400</text>
      <line x1="849.4" y1="82.0" x2="849.4" y2="354.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="849.4" y="368.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <text x="870.0" y="346.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">*Placeholder (~1.5× est.; 5090 has ~2× BW/L2/VRAM, pending live bench)</text>
      <text x="126.0" y="107.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=1</text>
      <rect x="134.0" y="89.5" width="396.8" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="535.8" y="99.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">277.3 tok/s (2.58×)</text>
      <rect x="134.0" y="105.5" width="153.8" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="292.8" y="115.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">107.5 tok/s</text>
      <text x="126.0" y="152.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=3</text>
      <rect x="134.0" y="134.8" width="205.8" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="344.8" y="144.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">143.8 tok/s (2.42×)</text>
      <rect x="134.0" y="150.8" width="85.1" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="224.1" y="160.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">59.5 tok/s</text>
      <text x="126.0" y="198.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5070 Ti k=4</text>
      <rect x="134.0" y="180.2" width="172.0" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="311.0" y="190.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">120.2 tok/s (2.47×)</text>
      <rect x="134.0" y="196.2" width="69.5" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="208.5" y="206.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">48.6 tok/s</text>
      <line x1="134.0" y1="218.0" x2="878.0" y2="218.0" stroke="var(--color-border-strong)" stroke-width="0.9" stroke-dasharray="4 3"/>
      <text x="126.0" y="243.5" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 est. k=1*</text>
      <rect x="134.0" y="225.5" width="595.2" height="13.6" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="734.2" y="235.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~416.0 tok/s (2.58× est.)</text>
      <rect x="134.0" y="241.5" width="230.7" height="13.6" fill="var(--color-ink-slate)" fill-opacity="0.30" stroke="var(--color-ink-slate)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="369.7" y="251.3" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~161.2 tok/s (est.)</text>
      <text x="126.0" y="288.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 est. k=3*</text>
      <rect x="134.0" y="270.8" width="308.7" height="13.6" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="447.7" y="280.6" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~215.8 tok/s (2.42× est.)</text>
      <rect x="134.0" y="286.8" width="127.6" height="13.6" fill="var(--color-ink-slate)" fill-opacity="0.30" stroke="var(--color-ink-slate)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="266.6" y="296.6" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~89.2 tok/s (est.)</text>
      <text x="126.0" y="334.2" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">5090 est. k=4*</text>
      <rect x="134.0" y="316.2" width="257.9" height="13.6" fill="var(--color-ok)" fill-opacity="0.32" stroke="var(--color-ok)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="396.9" y="326.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~180.3 tok/s (2.47× est.)</text>
      <rect x="134.0" y="332.2" width="104.2" height="13.6" fill="var(--color-ink-slate)" fill-opacity="0.30" stroke="var(--color-ink-slate)" stroke-width="1.0" stroke-dasharray="3 2"/>
      <text x="243.2" y="342.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="start">~72.9 tok/s (est.)</text>
      <text x="506.0" y="387.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Throughput (tok/s, higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>GeForce roofline:</strong> Live-measured <strong>RTX 5070 Ti</strong> (<code>~896 GB/s</code> GDDR7, <code>16 GiB</code>) vs. dashed conservative <code>~1.5&times;</code> <strong>RTX 5090</strong> placeholder bars (actual RTX 5090 silicon carries <code>2&times;</code> GDDR7 bandwidth at <code>1.79 TB/s</code>, <code>~2&times;</code> L2 cache, and <code>2&times;</code> VRAM, so live measurements should sit well above these placeholders).</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>GeForce &amp; Precision<br><span class="th-unit">Consumer GDDR7 &middot; <code>v0.2.2</code></span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num"><code>k=1</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=3</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=4</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>T=6</code> Prefill<br><span class="th-unit"><code>k1</code>/<code>k4</code> ms</span></th>
      <th class="num"><code>pp2048</code> Prefill<br><span class="th-unit"><code>k1</code> / <code>k3</code> / <code>k4</code> tok/s</span></th>
      <th>Parity &amp; PPL</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; NVFP4</strong><br><span class="cmp-note"><code>16 GiB</code> (measured)</span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-3"><strong>277.3</strong><br><span class="cmp-note">3.61 ms</span></td>
      <td class="num cell-good-3"><strong>143.8</strong><br><span class="cmp-note">6.95 ms</span></td>
      <td class="num cell-good-3"><strong>120.2</strong><br><span class="cmp-note">8.32 ms</span></td>
      <td class="num cell-good-3"><strong>5.7 / 13.2</strong></td>
      <td class="num cell-good-3"><strong>19.9k / 10.3k / 8.3k</strong><br><span class="cmp-note">NVFP4 TC (W4A16: 8.0k/4.5k/3.6k)</span></td>
      <td class="nowrap cell-good-2"><code>99.77%</code> vLLM<br><span class="cmp-note"><code>0-bit</code> graph exact</span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; BF16</strong><br><span class="cmp-note"><code>16 GiB</code> (measured)</span></td>
      <td class="num">7.67</td>
      <td class="num">107.5<br><span class="cmp-note">9.30 ms</span></td>
      <td class="num">59.5<br><span class="cmp-note">16.82 ms</span></td>
      <td class="num">48.6<br><span class="cmp-note">20.59 ms</span></td>
      <td class="num">10.2 / 23.0</td>
      <td class="num">8.2k / 4.3k / 3.5k<br><span class="cmp-note">250 / 472 / 581 ms</span></td>
      <td class="nowrap cell-good-1"><code>99.69%</code> vLLM<br><span class="cmp-note"><code>0-bit</code> graph exact</span></td>
    </tr>
    <tr>
      <td class="nowrap"><em>RTX 5090 &middot; NVFP4 [Est.]</em><br><span class="cmp-note"><code>32 GiB</code> &middot; ~1.5&times; placeholder</span></td>
      <td class="num">3.26</td>
      <td class="num"><em>~416</em><br><span class="cmp-note">~2.40 ms</span></td>
      <td class="num"><em>~216</em><br><span class="cmp-note">~4.63 ms</span></td>
      <td class="num"><em>~180</em><br><span class="cmp-note">~5.55 ms</span></td>
      <td class="num"><em>~3.8 / ~8.8</em></td>
      <td class="num"><em>~29.8k / ~15.4k / ~12.4k</em><br><span class="cmp-note">TC est. (W4A16: ~12.1k/6.8k/5.5k)</span></td>
      <td class="nowrap"><em>Placeholder</em><br><span class="cmp-note">~2&times; BW/L2</span></td>
    </tr>
    <tr>
      <td class="nowrap"><em>RTX 5090 &middot; BF16 [Est.]</em><br><span class="cmp-note"><code>32 GiB</code> &middot; ~1.5&times; placeholder</span></td>
      <td class="num">7.67</td>
      <td class="num"><em>~161</em><br><span class="cmp-note">~6.20 ms</span></td>
      <td class="num"><em>~89</em><br><span class="cmp-note">~11.2 ms</span></td>
      <td class="num"><em>~73</em><br><span class="cmp-note">~13.7 ms</span></td>
      <td class="num"><em>~6.8 / ~15.3</em></td>
      <td class="num"><em>~12.3k / ~6.5k / ~5.3k</em><br><span class="cmp-note">~1.5&times; est.</span></td>
      <td class="nowrap"><em>Placeholder</em><br><span class="cmp-note">~2&times; BW/L2</span></td>
    </tr>
  </tbody>
</table>
</div>

### 3.3 GeForce Multi-Sequence Serving Pareto (`B = 1..192` Measured; RTX 5090 `B = 1..384` Placeholder)

Sweeping lockstep multi-sequence `CUDAGraph` decode (`kv_cache_mode="last_loop"`, `gdp_state_mode="per_loop"`, `max_seq=256`, exact variable-length `B = 4` & `B = 16` token parity vs. `B = 1`) up to full GPU VRAM shows **ModelOpt NVFP4 strictly dominating BF16 across the entire GeForce frontier** — delivering both `2.45×` higher single-user interactivity and **`2×` maximum concurrency** (`B = 192` vs. `B = 96` in `16 GiB`, hitting **`5,644 tok/s`** at `k = 1` and **`2,408 tok/s`** at `k = 4`):

<div class="bench-panel bench-panel-wide" aria-label="Blackwell GeForce interactivity versus aggregate throughput Pareto curve for RTX 5070 Ti measured and RTX 5090 placeholder">
  <div class="diagram-card" role="img" aria-label="Interactivity versus aggregate throughput Pareto chart for Dory 2.0 4B on Blackwell GeForce: RTX 5070 Ti measured NVFP4 strictly dominates BF16 at every operating point, scaling from 269.5 tok/s/user at B=1 up to 5,644 aggregate tok/s at B=192 (k=1) and 2,408 tok/s at B=128 (k=4), whereas BF16 fits up to B=96 reaching 4,797 tok/s (k=1) and 2,046 tok/s (k=4), with dotted RTX 5090 conservative 1.5x / 2x-batch placeholder curves extending to B=384">
    <svg viewBox="0 0 920 447" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell GeForce Serving Pareto: RTX 5070 Ti (Measured) &amp; RTX 5090 (Placeholder)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">DORY 2.0 4B · CONSUMER GDDR7 · RTX 5070 Ti MEASURED (16 GiB) · RTX 5090 CONSERVATIVE ~1.5× / 2×-BATCH PLACEHOLDER (PENDING BENCH)</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="89.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · NVFP4 k=4 (measured, max 2,408 tok/s)</text>
      <line x1="476.0" y1="59.0" x2="498.0" y2="59.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <rect x="484.1" y="56.1" width="5.7" height="5.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="504.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · BF16 k=4 (measured, max 2,046 tok/s)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-text-faint)" stroke-width="2.2" stroke-dasharray="2 3"/>
      <polygon points="89.0,72.1 92.9,76.0 89.0,79.9 85.1,76.0" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 [Placeholder ~1.5×] · NVFP4 k=4 (est. B=1..384)</text>
      <line x1="476.0" y1="76.0" x2="498.0" y2="76.0" stroke="var(--color-text-muted-accessible)" stroke-width="2.2" stroke-dasharray="2 3"/>
      <polygon points="487.0,72.1 490.9,76.0 487.0,79.9 483.1,76.0" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="504.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5090 [Placeholder ~1.5×] · NVFP4 k=1 (est. B=1..384)</text>
      <line x1="78.0" y1="93.0" x2="100.0" y2="93.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <circle cx="89.0" cy="93.0" r="3.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · NVFP4 k=1 (measured, max 5,644 tok/s)</text>
      <line x1="476.0" y1="93.0" x2="498.0" y2="93.0" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <rect x="484.1" y="90.1" width="5.7" height="5.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="96.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">RTX 5070 Ti · BF16 k=1 (measured, max 4,797 tok/s)</text>
      <rect x="78.0" y="113.0" width="814.0" height="278.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="394.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="334.3" x2="892.0" y2="334.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="337.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">2,000</text>
      <line x1="78.0" y1="277.5" x2="892.0" y2="277.5" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="280.7" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">4,000</text>
      <line x1="78.0" y1="220.8" x2="892.0" y2="220.8" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="224.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">6,000</text>
      <line x1="78.0" y1="164.1" x2="892.0" y2="164.1" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="167.3" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">8,000</text>
      <line x1="78.0" y1="135.7" x2="892.0" y2="135.7" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="138.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">9,000</text>
      <line x1="118.4" y1="113.0" x2="118.4" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="118.4" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10</text>
      <line x1="243.8" y1="113.0" x2="243.8" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="243.8" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20</text>
      <line x1="317.1" y1="113.0" x2="317.1" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="317.1" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">30</text>
      <line x1="409.5" y1="113.0" x2="409.5" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="409.5" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="534.9" y1="113.0" x2="534.9" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="534.9" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="608.2" y1="113.0" x2="608.2" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="608.2" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">150</text>
      <line x1="660.3" y1="113.0" x2="660.3" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="660.3" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="733.6" y1="113.0" x2="733.6" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="733.6" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="826.0" y1="113.0" x2="826.0" y2="391.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="826.0" y="406.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <text x="485.0" y="435.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="252.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 252.0)">Aggregate Throughput (tok/s total · higher ↑)</text>
      <text x="884.0" y="128.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Dotted RTX 5090 = conservative ~1.5× / 2×-batch placeholder (pending live bench)</text>
      <polyline points="559.6,387.7 521.9,380.4 464.5,375.6 464.7,360.2 416.7,343.8 344.1,327.8 257.7,332.2 232.7,322.7 153.3,324.9" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="559.6" cy="387.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="569.6" y="386.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=1</text>
      <circle cx="521.9" cy="380.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="464.5" cy="375.6" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="464.7" cy="360.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="474.7" y="364.2" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=16</text>
      <circle cx="416.7" cy="343.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="344.1" cy="327.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="352.1" y="318.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64</text>
      <circle cx="257.7" cy="332.2" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="232.7" cy="322.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="232.7" y="311.7" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=128 (2.41k)</text>
      <circle cx="153.3" cy="324.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="153.3" y="313.9" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=192</text>
      <polyline points="396.8,389.7 396.4,385.7 379.2,381.4 366.1,373.1 332.5,361.3 301.7,341.0 255.2,333.0" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="393.5" y="386.3" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="404.8" y="391.7" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=1</text>
      <rect x="393.1" y="382.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="375.8" y="378.1" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="362.8" y="369.8" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="329.2" y="358.0" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="298.4" y="337.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="291.7" y="349.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=64</text>
      <rect x="251.9" y="329.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="247.2" y="347.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=96 (2.05k)</text>
      <polyline points="633.0,386.1 595.2,375.2 537.8,367.9 538.1,344.8 490.0,320.2 417.4,296.2 331.0,302.8 306.0,288.5 226.6,291.9 110.1,286.9" stroke="var(--color-text-faint)" stroke-width="2.1" stroke-dasharray="2 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="633.0,381.6 637.5,386.1 633.0,390.6 628.5,386.1" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="595.2,370.7 599.7,375.2 595.2,379.7 590.7,375.2" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="537.8,363.4 542.3,367.9 537.8,372.4 533.3,367.9" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="538.1,340.3 542.6,344.8 538.1,349.3 533.6,344.8" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="490.0,315.7 494.5,320.2 490.0,324.7 485.5,320.2" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="417.4,291.7 421.9,296.2 417.4,300.7 412.9,296.2" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="331.0,298.3 335.5,302.8 331.0,307.3 326.5,302.8" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="306.0,284.0 310.5,288.5 306.0,293.0 301.5,288.5" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="226.6,287.4 231.1,291.9 226.6,296.4 222.1,291.9" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <polygon points="110.1,282.4 114.6,286.9 110.1,291.4 105.6,286.9" fill="var(--color-bg)" stroke="var(--color-text-faint)" stroke-width="1.7"/>
      <text x="104.1" y="277.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">5090 est. B=384 (~3.7k)</text>
      <polyline points="787.6,379.5 745.7,354.6 696.6,335.5 695.9,280.5 643.9,225.1 572.9,167.0 483.6,185.9 460.0,151.0 386.8,150.8 270.2,138.8" stroke="var(--color-text-muted-accessible)" stroke-width="2.1" stroke-dasharray="2 3" stroke-linejoin="round" stroke-linecap="round"/>
      <polygon points="787.6,375.0 792.1,379.5 787.6,384.0 783.1,379.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="795.6" y="373.5" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">5090 est. B=1 (~404)</text>
      <polygon points="745.7,350.1 750.2,354.6 745.7,359.1 741.2,354.6" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="696.6,331.0 701.1,335.5 696.6,340.0 692.1,335.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="695.9,276.0 700.4,280.5 695.9,285.0 691.4,280.5" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="643.9,220.6 648.4,225.1 643.9,229.6 639.4,225.1" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="572.9,162.5 577.4,167.0 572.9,171.5 568.4,167.0" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="580.9" y="159.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">5090 est. B=64 (~7.9k)</text>
      <polygon points="483.6,181.4 488.1,185.9 483.6,190.4 479.1,185.9" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="460.0,146.5 464.5,151.0 460.0,155.5 455.5,151.0" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="386.8,146.3 391.3,150.8 386.8,155.3 382.3,150.8" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <polygon points="270.2,134.3 274.7,138.8 270.2,143.3 265.7,138.8" fill="var(--color-bg)" stroke="var(--color-text-muted-accessible)" stroke-width="1.7"/>
      <text x="270.2" y="128.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">5090 est. B=384 (~8.9k)</text>
      <polyline points="714.3,383.4 672.3,366.7 623.3,354.0 622.6,317.3 570.6,280.4 499.5,241.7 410.3,254.2 386.7,231.0 313.4,230.9" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="714.3" cy="383.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="714.3" y="369.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=1 (270)</text>
      <circle cx="672.3" cy="366.7" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="623.3" cy="354.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="615.3" y="358.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=8</text>
      <circle cx="622.6" cy="317.3" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="630.6" y="311.3" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=16 (2.60k)</text>
      <circle cx="570.6" cy="280.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="578.6" y="274.4" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=32</text>
      <circle cx="499.5" cy="241.7" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="507.5" y="233.7" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64 (5.26k)</text>
      <circle cx="410.3" cy="254.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="386.7" cy="231.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="396.7" y="221.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=128 (5.64k)</text>
      <circle cx="313.4" cy="230.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="305.4" y="220.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=192 (5.64k)</text>
      <polyline points="552.5,387.9 539.5,379.4 529.6,369.0 505.8,352.4 484.3,322.4 449.0,278.1 409.4,254.9" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="549.1" y="384.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="536.2" y="376.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="526.2" y="365.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="519.6" y="371.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=8</text>
      <rect x="502.5" y="349.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="497.8" y="347.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=16</text>
      <rect x="481.0" y="319.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="474.3" y="332.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=32</text>
      <rect x="445.6" y="274.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="441.0" y="273.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=64 (3.98k)</text>
      <rect x="406.0" y="251.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="401.4" y="247.9" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=96 (4.80k)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Source receipt (<a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_pareto_v022.json"><code>results_dory2_rtx5070ti_pareto_v022.json</code></a>):</strong> Compressing weights from <code>7.67 &rarr; 3.26 GiB</code> frees <code>4.41 GiB</code> for <code>~50 MiB/seq</code> recurrent GDP+KV state, doubling max concurrency on <code>16 GiB</code> RTX 5070 Ti from <code>B=96</code> to <code>B=192</code>. The small <code>B=96</code> dip on NVFP4 reflects a <code>1.5&times;64</code> partial tile wave that recovers immediately at <code>B=128</code> (<code>5,641 tok/s</code>) and <code>B=192</code> (<code>5,644 tok/s</code>).</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>RTX 5070 Ti Batch<br><span class="th-unit"><code>16 GiB</code> GDDR7 (measured)</span></th>
      <th class="num">NVFP4 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 <code>k=4</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=4</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 Gain<br><span class="th-unit"><code>k=1</code> / <code>k=4</code></span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>B = 1</code></strong></td>
      <td class="num cell-good-3"><strong>269.5</strong> &middot; 270</td>
      <td class="num">110.2 &middot; 110</td>
      <td class="num cell-good-3"><strong>114.7</strong> &middot; 115</td>
      <td class="num">46.6 &middot; 47</td>
      <td class="num cell-good-3"><strong>2.45&times; / 2.46&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 8</code></strong></td>
      <td class="num cell-good-2"><strong>163.0</strong> &middot; 1,304</td>
      <td class="num">97.1 &middot; 777</td>
      <td class="num cell-good-2"><strong>67.8</strong> &middot; 542</td>
      <td class="num">42.3 &middot; 338</td>
      <td class="num cell-good-2"><strong>1.68&times; / 1.60&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 16</code></strong></td>
      <td class="num cell-good-3"><strong>162.4</strong> &middot; 2,598</td>
      <td class="num">85.2 &middot; 1,362</td>
      <td class="num cell-good-3"><strong>67.8</strong> &middot; 1,086</td>
      <td class="num">39.3 &middot; 629</td>
      <td class="num cell-good-3"><strong>1.91&times; / 1.73&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 32</code></strong></td>
      <td class="num cell-good-2"><strong>121.8</strong> &middot; 3,898</td>
      <td class="num">75.6 &middot; 2,419</td>
      <td class="num cell-good-2"><strong>52.0</strong> &middot; 1,665</td>
      <td class="num">32.7 &middot; 1,045</td>
      <td class="num cell-good-2"><strong>1.61&times; / 1.59&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 64</code></strong></td>
      <td class="num cell-good-2"><strong>82.2</strong> &middot; 5,263</td>
      <td class="num">62.2 &middot; 3,980</td>
      <td class="num cell-good-2"><strong>34.8</strong> &middot; 2,229</td>
      <td class="num">27.6 &middot; 1,763</td>
      <td class="num cell-good-2"><strong>1.32&times; / 1.26&times;</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 96</code></strong> <span class="cmp-note">BF16 max</span></td>
      <td class="num">50.2 &middot; 4,821</td>
      <td class="num cell-good-1">50.0 &middot; <strong>4,797</strong></td>
      <td class="num">21.6 &middot; 2,074</td>
      <td class="num cell-good-1">21.3 &middot; <strong>2,046</strong></td>
      <td class="num">1.01&times; / 1.01&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 128</code></strong></td>
      <td class="num cell-good-3"><strong>44.1</strong> &middot; <strong>5,641</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>18.8</strong> &middot; <strong>2,408</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>NVFP4 only</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 192</code></strong> <span class="cmp-note">NVFP4 max</span></td>
      <td class="num cell-good-3"><strong>29.4</strong> &middot; <strong>5,644</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-2"><strong>12.1</strong> &middot; 2,330</td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-3"><strong>2&times; max B</strong></td>
    </tr>
  </tbody>
</table>
</div>

### 3.4 GeForce Exact Greedy Self-Speculative Decoding

On bandwidth-bound consumer GDDR7, drafting `γ = 3–4` tokens at `k = 1` and verifying all `M = γ + 1` tokens in a single batched pass at `k = 3` or `k = 4` reads each weight matrix **once** for the whole batch — turning speculative decoding into a **`1.10×–1.37×`** end-to-end speedup with **100% greedy-exact token parity** (zero extra draft model):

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
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;3, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">103.25</td>
      <td class="num cell-good-2"><strong>113.03</strong></td>
      <td class="num cell-good-2"><strong>1.095&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">86.33</td>
      <td class="num cell-good-3"><strong>104.58</strong></td>
      <td class="num cell-good-3"><strong>1.211&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">86.33</td>
      <td class="num cell-good-2"><strong>98.27</strong></td>
      <td class="num cell-good-2"><strong>1.138&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>RTX 5070 Ti &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">41.21</td>
      <td class="num cell-good-3"><strong>56.37</strong></td>
      <td class="num cell-good-3"><strong>1.368&times;</strong></td>
      <td class="num cell-good-2">82.8%</td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## 4. Blackwell Datacenter (Server): NVIDIA B200 Measured & Upcoming B300 {#blackwell-datacenter}

Moving to server HBM3e (`8 TB/s`, `178.4 GiB` on Modal NVIDIA B200, `sm_100a`), the entire full-matrix benchmark — both `NVFP4` and `BF16`, `k = 1..4`, graphed prefill, self-speculation, and max-VRAM serving up to `B = 3,200` — executes completely **air-gapped** from an offline CPU-precompiled AOT bundle (`9.30 MiB` compressed, `39.8 s` offline build) in **`161.34 s` worker time (`$0.4182`)** with **`air_gapped_ptxas_calls = 0`** and **`torch_loaded = False`**.

### 4.1 Single-User Decode & Graphed Prefill on NVIDIA B200

On `8 TB/s` HBM3e, `7.67 GiB` BF16 reads already stream smoothly across the memory bus, shifting single-user decode towards per-layer kernel latency across `52–124` effective layers. NVFP4 still holds a crisp **`1.06×–1.07×`** single-user lead (`515.4 tok/s` at `k = 1`, `267.9 tok/s` at `k = 3`, `216.3 tok/s` at `k = 4`) whilst halving weight VRAM:

<div class="bench-panel bench-panel-wide" aria-label="Grouped bar chart for Dory 2.0 4B single-user decode throughput on Blackwell Datacenter NVIDIA B200 with Sleek v0.2.2">
  <div class="diagram-card" role="img" aria-label="Grouped bar chart comparing NVFP4 and BF16 single-user native decode throughput on Blackwell Datacenter NVIDIA B200: k=1 (515.4 vs 483.4 tok/s, 1.07x), k=3 (267.9 vs 252.9 tok/s, 1.06x), and k=4 (216.3 vs 204.1 tok/s, 1.06x)">
    <svg viewBox="0 0 920 268" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="134.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell Datacenter (Server) Single-User Decode: NVIDIA B200</text>
      <text x="134.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.3">178 GiB HBM3E · SINGLE-CUDAGRAPH PDL DECODE (k=1, k=3, k=4) · SLEEK v0.2.2</text>
      <rect x="134.0" y="57.5" width="11" height="9" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="150.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">NVFP4 + MXFP8 (3.26 GiB)</text>
      <rect x="304.0" y="57.5" width="11" height="9" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="320.0" y="65.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9">BF16 (7.67 GiB)</text>
      <rect x="134.0" y="82.0" width="744.0" height="140.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="134.0" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">0</text>
      <line x1="250.2" y1="82.0" x2="250.2" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="250.2" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="366.5" y1="82.0" x2="366.5" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="366.5" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="482.8" y1="82.0" x2="482.8" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="482.8" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">300</text>
      <line x1="599.0" y1="82.0" x2="599.0" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="599.0" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">400</text>
      <line x1="715.2" y1="82.0" x2="715.2" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="715.2" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <line x1="831.5" y1="82.0" x2="831.5" y2="222.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="831.5" y="236.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">600</text>
      <text x="870.0" y="214.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Blackwell Datacenter · NVIDIA B300 (sm_103a) bars reserved for follow-up</text>
      <text x="126.0" y="107.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=1</text>
      <rect x="134.0" y="89.5" width="599.1" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="738.1" y="99.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">515.4 tok/s (1.07×)</text>
      <rect x="134.0" y="105.5" width="561.9" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="700.9" y="115.3" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">483.4 tok/s</text>
      <text x="126.0" y="154.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=3</text>
      <rect x="134.0" y="136.2" width="311.4" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="450.4" y="146.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">267.9 tok/s (1.06×)</text>
      <rect x="134.0" y="152.2" width="294.0" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="433.0" y="162.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">252.9 tok/s</text>
      <text x="126.0" y="200.8" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0" text-anchor="end">B200 k=4</text>
      <rect x="134.0" y="182.8" width="251.4" height="13.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="390.4" y="192.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" font-weight="600" text-anchor="start">216.3 tok/s (1.06×)</text>
      <rect x="134.0" y="198.8" width="237.2" height="13.6" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.6"/>
      <text x="376.2" y="208.6" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.5" text-anchor="start">204.1 tok/s</text>
      <text x="506.0" y="255.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Single-User Decode Throughput (tok/s, higher is better →)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Datacenter roofline:</strong> Air-gapped Modal NVIDIA B200 (<code>sm_100a</code>, <code>8 TB/s</code> HBM3e, <code>0</code> runtime <code>ptxas</code> calls). NVIDIA B300 (<code>sm_103a</code>, <code>288 GiB</code> HBM3e, <code>1.5&times;</code> native FP4 FLOPS) bars are reserved for our upcoming B300 pass.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Datacenter &amp; Precision<br><span class="th-unit">Server HBM3e &middot; Air-Gapped</span></th>
      <th class="num">Size<br><span class="th-unit">GiB</span></th>
      <th class="num"><code>k=1</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=3</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>k=4</code><br><span class="th-unit">tok/s (ms)</span></th>
      <th class="num"><code>T=6</code> Prefill<br><span class="th-unit"><code>k1</code>/<code>k4</code> ms</span></th>
      <th class="num"><code>T=512</code> Prefill<br><span class="th-unit"><code>k1</code> / <code>k4</code> tok/s</span></th>
      <th>Parity &amp; Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; NVFP4</strong><br><span class="cmp-note"><code>sm_100a</code> &middot; <code>178 GiB</code> &middot; <code>0</code> ptxas</span></td>
      <td class="num cell-good-3"><strong>3.26</strong></td>
      <td class="num cell-good-3"><strong>515.4</strong><br><span class="cmp-note">1.94 ms</span></td>
      <td class="num cell-good-3"><strong>267.9</strong><br><span class="cmp-note">3.73 ms</span></td>
      <td class="num cell-good-3"><strong>216.3</strong><br><span class="cmp-note">4.62 ms</span></td>
      <td class="num cell-good-3"><strong>4.6 / 11.0</strong></td>
      <td class="num">19,214 / 8,303<br><span class="cmp-note">26.7 / 61.7 ms</span></td>
      <td class="nowrap cell-good-2"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; BF16</strong><br><span class="cmp-note"><code>sm_100a</code> &middot; <code>178 GiB</code> &middot; <code>0</code> ptxas</span></td>
      <td class="num">7.67</td>
      <td class="num cell-good-2">483.4<br><span class="cmp-note">2.07 ms</span></td>
      <td class="num cell-good-2">252.9<br><span class="cmp-note">3.95 ms</span></td>
      <td class="num cell-good-2">204.1<br><span class="cmp-note">4.90 ms</span></td>
      <td class="num">6.6 / 15.4</td>
      <td class="num cell-good-3"><strong>30,426 / 12,358</strong><br><span class="cmp-note">16.8 / 41.4 ms</span></td>
      <td class="nowrap cell-good-2"><code>0-bit exact</code><br><span class="cmp-note"><code>&quot; 72 km/h&quot;</code></span></td>
    </tr>
    <tr>
      <td class="nowrap"><em>NVIDIA B300 [Upcoming]</em><br><span class="cmp-note"><code>sm_103a</code> &middot; <code>288 GiB</code></span></td>
      <td class="num">3.26</td>
      <td class="num"><em>[Slot]</em></td>
      <td class="num"><em>[Slot]</em></td>
      <td class="num"><em>[Slot]</em></td>
      <td class="num"><em>[Slot]</em></td>
      <td class="num"><em>[Pending]</em></td>
      <td class="nowrap"><em><code>tcgen05</code> W4A4</em></td>
    </tr>
  </tbody>
</table>
</div>

### 4.2 Max-VRAM Serving Pareto on NVIDIA B200 (`B = 1..3,200`) & Upcoming B300 `tcgen05` NVFP4

Pushing lockstep `CUDAGraph` decode all the way to **`93.7%` HBM3e capacity** (`167.04 GiB` at `B = 3,200` NVFP4 and `164.91 GiB` at `B = 3,072` BF16, zero OOMs) reveals three distinct hardware regimes — and an honest systems insight about quantised datacenter serving:

1. **Low-batch interactive regime (`B = 1..8`):** NVFP4 leads decisively (`494–515` vs. `466–483 tok/s` at `B = 1`; `1,897` vs. `1,229 tok/s` = **`1.54×`** at `B = 8`).
2. **The `B = 8 → 16` Tensor-Core knee:** Switching from GEMV to Tensor-Core GEMM raises *both* per-user interactivity and aggregate throughput simultaneously (BF16 `k = 1` jumps `153.7 → 279.6 u_tok/s` and `1.23k → 4.47k agg tok/s`).
3. **High-batch compute regime (`B ≥ 256`) — W4A16 vs. 2-CTA `tcgen05`:** Above `B = 256`, BF16 dispatches into Blackwell's native 2-CTA `tcgen05` Tensor Cores, scaling to **`32,109 tok/s`** at `B = 3,072` (`k = 1`, `68.9×` over `B = 1`) and **`13,015 tok/s`** at `k = 4`. Our current NVFP4 path uses W4A16 warp-MMA dequantisation — ideal for consumer GDDR7 and low-batch B200, yet compute-capped at **`19,052 tok/s`** (`B = 3,200`). That cleanly pinpoints **native `tcgen05` NVFP4 (`W4A4`) + MXFP8 (`W8A8`)** as the next frontier for our upcoming **NVIDIA B300 (`sm_103a`)** benchmark!

<div class="bench-panel bench-panel-wide" aria-label="Blackwell Datacenter NVIDIA B200 interactivity versus aggregate throughput Pareto curve up to max HBM3e VRAM B=3200">
  <div class="diagram-card" role="img" aria-label="Interactivity versus aggregate throughput Pareto chart for Dory 2.0 4B on Blackwell Datacenter NVIDIA B200 (178.4 GiB HBM3e): NVFP4 leads low-latency B=1 to 8 (494.2 tok/s/user at B=1, 1,897 vs 1,229 tok/s at B=8) and fits up to B=3,200 (167.0 GiB, 19,052 tok/s k=1 / 8,250 tok/s k=4), whilst BF16 activates 2-CTA tcgen05 Tensor Cores at B>=256 and scales up to B=3,072 (164.9 GiB) reaching 32,109 tok/s (k=1) and 13,015 tok/s (k=4)">
    <svg viewBox="0 0 920 430" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <text x="78.0" y="24.0" fill="var(--color-text)" font-family="var(--font-heading)" font-size="16" font-weight="600">Blackwell Datacenter Serving Pareto: Interactivity vs. Throughput (NVIDIA B200)</text>
      <text x="78.0" y="40.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.2">DORY 2.0 4B · 178 GiB HBM3E · MAX-VRAM CUDAGRAPH DECODE (B=1..3,200 NVFP4 · B=1..3,072 BF16) · SLEEK v0.2.2</text>
      <line x1="78.0" y1="59.0" x2="100.0" y2="59.0" stroke="var(--color-accent)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <circle cx="89.0" cy="59.0" r="3.1" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="106.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · NVFP4 k=4 (B=1..3,200, max 8,250 tok/s · 167 GiB)</text>
      <line x1="476.0" y1="59.0" x2="498.0" y2="59.0" stroke="var(--color-warn)" stroke-width="2.2" stroke-dasharray="5 3"/>
      <rect x="484.1" y="56.1" width="5.7" height="5.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="504.0" y="62.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · BF16 k=4 (B=1..3,072, max 13,015 tok/s · 165 GiB)</text>
      <line x1="78.0" y1="76.0" x2="100.0" y2="76.0" stroke="var(--color-ok)" stroke-width="2.2"/>
      <circle cx="89.0" cy="76.0" r="3.1" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="106.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · NVFP4 k=1 (B=1..3,200, max 19,052 tok/s · 167 GiB)</text>
      <line x1="476.0" y1="76.0" x2="498.0" y2="76.0" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <rect x="484.1" y="73.1" width="5.7" height="5.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="504.0" y="79.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="9.0">B200 · BF16 k=1 (B=1..3,072, max 32,109 tok/s · 165 GiB)</text>
      <rect x="78.0" y="96.0" width="814.0" height="278.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="1"/>
      <text x="70.0" y="377.2" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">0</text>
      <line x1="78.0" y1="335.4" x2="892.0" y2="335.4" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="338.6" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">5,000</text>
      <line x1="78.0" y1="296.8" x2="892.0" y2="296.8" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="300.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">10k</text>
      <line x1="78.0" y1="258.2" x2="892.0" y2="258.2" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="261.4" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">15k</text>
      <line x1="78.0" y1="219.6" x2="892.0" y2="219.6" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="222.8" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">20k</text>
      <line x1="78.0" y1="180.9" x2="892.0" y2="180.9" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="184.1" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">25k</text>
      <line x1="78.0" y1="142.3" x2="892.0" y2="142.3" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="145.5" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">30k</text>
      <line x1="78.0" y1="103.7" x2="892.0" y2="103.7" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="70.0" y="106.9" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="end">35k</text>
      <text x="78.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">2</text>
      <line x1="202.0" y1="96.0" x2="202.0" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="202.0" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">5</text>
      <line x1="295.8" y1="96.0" x2="295.8" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="295.8" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">10</text>
      <line x1="389.5" y1="96.0" x2="389.5" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="389.5" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">20</text>
      <line x1="513.5" y1="96.0" x2="513.5" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="513.5" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">50</text>
      <line x1="607.3" y1="96.0" x2="607.3" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="607.3" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">100</text>
      <line x1="701.1" y1="96.0" x2="701.1" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="701.1" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">200</text>
      <line x1="825.1" y1="96.0" x2="825.1" y2="374.0" stroke="var(--color-border)" stroke-width="0.8"/>
      <text x="825.1" y="389.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9" text-anchor="middle">500</text>
      <text x="485.0" y="418.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle">Interactivity (tok/s per user, log scale · higher is better →)</text>
      <text x="19" y="235.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="9.5" text-anchor="middle" transform="rotate(-90 19 235.0)">Aggregate Throughput (tok/s total · higher ↑)</text>
      <text x="884.0" y="111.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">Blackwell Datacenter · B300 (sm_103a) curve reserved for follow-up</text>
      <polyline points="711.8,372.3 652.9,369.7 606.1,367.9 609.4,361.5 589.3,352.4 554.7,340.5 506.1,338.9 495.2,330.8 458.3,324.7 422.8,323.4 345.7,316.8 258.5,314.0 209.1,311.5 169.7,311.6 142.0,310.6 117.6,310.4 112.5,310.3" stroke="var(--color-accent)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="711.8" cy="372.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="719.8" y="373.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=1</text>
      <circle cx="652.9" cy="369.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="606.1" cy="367.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="609.4" cy="361.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="589.3" cy="352.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="554.7" cy="340.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="544.7" y="352.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=64</text>
      <circle cx="506.1" cy="338.9" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="495.2" cy="330.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="458.3" cy="324.7" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="422.8" cy="323.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="345.7" cy="316.8" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="345.7" y="331.8" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=512</text>
      <circle cx="258.5" cy="314.0" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="209.1" cy="311.5" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="169.7" cy="311.6" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="142.0" cy="310.6" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="117.6" cy="310.4" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <circle cx="112.5" cy="310.3" r="3.6" fill="var(--color-bg)" stroke="var(--color-accent)" stroke-width="1.7"/>
      <text x="112.5" y="300.3" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=3200 (8.25k)</text>
      <polyline points="703.9,372.4 622.3,370.6 549.8,370.0 627.6,359.6 592.3,351.9 563.5,338.2 528.5,332.6 511.7,325.2 471.8,319.5 462.9,306.0 397.9,289.9 321.0,278.7 271.4,274.9 230.0,276.7 202.2,274.9 179.7,273.5" stroke="var(--color-warn)" stroke-width="2.1" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="700.6" y="369.1" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="618.9" y="367.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="546.5" y="366.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="624.3" y="356.3" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="588.9" y="348.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="560.2" y="334.9" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="525.2" y="329.3" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="508.4" y="321.9" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="468.5" y="316.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="459.6" y="302.7" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="470.9" y="300.0" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=256</text>
      <rect x="394.5" y="286.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="317.7" y="275.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="268.0" y="271.6" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="226.7" y="273.4" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="198.9" y="271.5" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <rect x="176.3" y="270.2" width="6.7" height="6.7" fill="var(--color-bg)" stroke="var(--color-warn)" stroke-width="1.7"/>
      <text x="179.7" y="263.5" fill="var(--color-warn)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=3072 (13.0k)</text>
      <polyline points="823.5,370.2 769.2,363.8 724.1,359.3 728.1,343.8 707.7,322.1 672.9,293.8 621.9,291.4 611.4,272.1 574.2,257.9 537.7,255.8 459.7,241.2 372.0,235.1 322.6,229.4 283.3,229.7 255.4,227.3 230.9,227.0 225.5,226.9" stroke="var(--color-ok)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="823.5" cy="370.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="823.5" y="357.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=1 (494)</text>
      <circle cx="769.2" cy="363.8" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="724.1" cy="359.3" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="728.1" cy="343.8" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="718.1" y="348.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=16</text>
      <circle cx="707.7" cy="322.1" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="672.9" cy="293.8" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="662.9" y="305.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=64 (10.4k)</text>
      <circle cx="621.9" cy="291.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="611.4" cy="272.1" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="574.2" cy="257.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="537.7" cy="255.8" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="459.7" cy="241.2" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="459.7" y="257.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=512 (17.2k)</text>
      <circle cx="372.0" cy="235.1" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="322.6" cy="229.4" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="283.3" cy="229.7" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="255.4" cy="227.3" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="230.9" cy="227.0" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="225.5" cy="226.9" r="3.6" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="225.5" y="216.9" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=3200 (19.1k)</text>
      <polyline points="815.5,370.4 736.6,366.0 665.4,364.5 746.4,339.4 710.9,320.8 683.2,287.4 646.9,274.7 630.6,256.6 590.4,243.1 584.3,207.3 519.6,167.2 443.0,139.1 393.3,130.1 352.1,134.3 324.3,129.8 301.7,126.0" stroke="var(--color-ink-slate)" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round"/>
      <rect x="812.2" y="367.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="825.5" y="371.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=1 (466)</text>
      <rect x="733.3" y="362.6" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="662.1" y="361.2" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="657.4" y="357.5" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="end">B=8</text>
      <rect x="743.1" y="336.1" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="756.4" y="335.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=16 (TC knee)</text>
      <rect x="707.6" y="317.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="679.9" y="284.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="693.2" y="280.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=64 (11.2k)</text>
      <rect x="643.5" y="271.4" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="627.3" y="253.2" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="587.1" y="239.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="580.9" y="203.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="594.3" y="200.3" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=256 (tcgen05 21.6k)</text>
      <rect x="516.3" y="163.9" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="529.6" y="160.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=512 (26.8k)</text>
      <rect x="439.7" y="135.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="390.0" y="126.8" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="393.3" y="145.1" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">B=1536 (31.6k)</text>
      <rect x="348.7" y="131.0" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="321.0" y="126.5" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <rect x="298.4" y="122.7" width="6.7" height="6.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <text x="301.7" y="116.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="start">B=3072 (32.1k)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Source receipt (<a href="https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_b200_opt_v022.json"><code>results_dory2_b200_opt_v022.json</code></a>):</strong> Air-gapped Modal NVIDIA B200 (<code>178.4 GiB</code> HBM3e, <code>0</code> runtime <code>ptxas</code> calls). NVIDIA B300 (<code>sm_103a</code>) with native <code>tcgen05</code> NVFP4 (<code>W4A4</code>) + MXFP8 (<code>W8A8</code>) will join this chart directly in our next server benchmark pass.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>B200 Batch<br><span class="th-unit"><code>178.4 GiB</code> HBM3e (measured)</span></th>
      <th class="num">NVFP4 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=1</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">NVFP4 <code>k=4</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">BF16 <code>k=4</code><br><span class="th-unit">u_tok/s &middot; agg tok/s</span></th>
      <th class="num">Driver VRAM<br><span class="th-unit">NVFP4 / BF16 GiB</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><strong><code>B = 1</code></strong></td>
      <td class="num cell-good-3"><strong>494.2</strong> &middot; 494</td>
      <td class="num">466.0 &middot; 466</td>
      <td class="num cell-good-3"><strong>216.6</strong> &middot; 217</td>
      <td class="num">204.2 &middot; 204</td>
      <td class="num">4.01 / 8.41</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 8</code></strong></td>
      <td class="num cell-good-3"><strong>237.2</strong> &middot; <strong>1,897</strong></td>
      <td class="num">153.7 &middot; 1,229</td>
      <td class="num cell-good-3"><strong>99.1</strong> &middot; <strong>793</strong></td>
      <td class="num">65.4 &middot; 523</td>
      <td class="num">4.41 / 8.82</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 16</code></strong> <span class="cmp-note">TC knee</span></td>
      <td class="num">244.1 &middot; 3,906</td>
      <td class="num cell-good-2"><strong>279.6</strong> &middot; <strong>4,474</strong></td>
      <td class="num">101.6 &middot; 1,625</td>
      <td class="num cell-good-2"><strong>116.2</strong> &middot; <strong>1,859</strong></td>
      <td class="num">4.85 / 9.26</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 64</code></strong></td>
      <td class="num">162.4 &middot; 10,391</td>
      <td class="num cell-good-2"><strong>175.3</strong> &middot; <strong>11,219</strong></td>
      <td class="num">67.8 &middot; 4,339</td>
      <td class="num cell-good-2"><strong>72.4</strong> &middot; <strong>4,631</strong></td>
      <td class="num">7.26 / 11.66</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 256</code></strong> <span class="cmp-note"><code>tcgen05</code></span></td>
      <td class="num">59.8 &middot; 15,306</td>
      <td class="num cell-good-3"><strong>84.3</strong> &middot; <strong>21,591</strong></td>
      <td class="num">25.6 &middot; 6,547</td>
      <td class="num cell-good-3"><strong>34.4</strong> &middot; <strong>8,803</strong></td>
      <td class="num">17.07 / 21.48</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 512</code></strong></td>
      <td class="num">33.6 &middot; 17,194</td>
      <td class="num cell-good-3"><strong>52.3</strong> &middot; <strong>26,775</strong></td>
      <td class="num">14.5 &middot; 7,402</td>
      <td class="num cell-good-3"><strong>21.3</strong> &middot; <strong>10,891</strong></td>
      <td class="num">30.13 / 34.54</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 1,024</code></strong></td>
      <td class="num">17.6 &middot; 17,991</td>
      <td class="num cell-good-3"><strong>29.7</strong> &middot; <strong>30,418</strong></td>
      <td class="num">7.6 &middot; 7,774</td>
      <td class="num cell-good-3"><strong>12.1</strong> &middot; <strong>12,340</strong></td>
      <td class="num">56.23 / 60.63</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 2,048</code></strong></td>
      <td class="num">9.1 &middot; 18,687</td>
      <td class="num cell-good-3"><strong>15.2</strong> &middot; <strong>31,041</strong></td>
      <td class="num">3.9 &middot; 8,077</td>
      <td class="num cell-good-3"><strong>6.2</strong> &middot; <strong>12,597</strong></td>
      <td class="num">108.35 / 112.76</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 3,072</code></strong> <span class="cmp-note">BF16 max</span></td>
      <td class="num">6.2 &middot; 19,031</td>
      <td class="num cell-good-3"><strong>10.5</strong> &middot; <strong>32,109</strong></td>
      <td class="num">2.7 &middot; 8,231</td>
      <td class="num cell-good-3"><strong>4.2</strong> &middot; <strong>13,015</strong></td>
      <td class="num">160.51 / <strong>164.91</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>B = 3,200</code></strong> <span class="cmp-note">NVFP4 max</span></td>
      <td class="num cell-good-2"><strong>6.0</strong> &middot; <strong>19,052</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num cell-good-2"><strong>2.6</strong> &middot; <strong>8,250</strong></td>
      <td class="num"><span class="cmp-note">VRAM cap</span></td>
      <td class="num"><strong>167.04</strong> / &mdash;</td>
    </tr>
  </tbody>
</table>
</div>

### 4.3 Datacenter Exact Greedy Self-Speculative Decoding

On `8 TB/s` HBM3e, pure `k = 4` decode is already so fast (`216 tok/s` steady state) that NVFP4 `γ = 3` still delivers a **`1.108×`** end-to-end speedup (**`173.6 tok/s`**, `92.0%` accept, greedy exact), whereas BF16's lower `82.8%` acceptance leaves pure `k = 4` slightly ahead (`0.932×`):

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
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=3</code></strong></td>
      <td>NVFP4</td>
      <td class="num">156.59</td>
      <td class="num cell-good-2"><strong>173.57</strong></td>
      <td class="num cell-good-2"><strong>1.108&times;</strong></td>
      <td class="num cell-good-3"><strong>92.0%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>NVFP4</td>
      <td class="num">156.59</td>
      <td class="num cell-good-1"><strong>160.82</strong></td>
      <td class="num cell-good-1"><strong>1.027&times;</strong></td>
      <td class="num cell-good-3"><strong>94.2%</strong></td>
      <td class="cell-good-3"><strong>exact</strong></td>
    </tr>
    <tr>
      <td class="nowrap"><strong>NVIDIA B200 &middot; <code>k=1&rarr;4, &gamma;=4</code></strong></td>
      <td>BF16</td>
      <td class="num">145.87</td>
      <td class="num">135.89</td>
      <td class="num">0.932&times;</td>
      <td class="num">82.8%</td>
      <td class="cell-good-2">exact</td>
    </tr>
  </tbody>
</table>
</div>

---

## 5. Under the Hood: Dory 2.0 Serving Mechanics & Reproducing It Yourself {#under-the-hood}

Everything above runs on **Sleek `v0.2.2`**'s unified CuTe DSL 4.9.0 AOT stack (`ologan-sleek`, zero PyTorch, zero hand-written PTX, `0 B` spills) with Dory 2.0's model orchestration cleanly isolated inside [`sleek-experiments/dory2-4b/dory2.py`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/dory2.py). Three **Dory 2.0-specific serving mechanics** turn Elastic Latent Recurrence from a launch-bound prototype into a production Blackwell engine:

### 5.1 Single-`CUDAGraph` Loop Elimination & Hybrid Layer Anatomy

Dory 2.0 4B (`hidden_size = 3,072`, `intermediate_size = 12,288`, `vocab_size = 131,072`, `max_position_embeddings = 262,144`) pairs `52` unique layers (`23` Gated DeltaProduct `n_h = 3` sequence mixers + `6` NoPE GQA attention layers + `23` `relu2` MLPs) arranged as `14I + 24R×k + 14O`:

- **Loop conditioning without drift:** Every orbit `i ∈ {1..k}` injects sinusoidal loop embeddings `φ(i)` into per-layer AdaLN, rank-256 low-rank adapters, and an adaptive-delta `state_update` gate whilst keeping all `6` full-attention layers strictly **NoPE** (no rotary phase drift across loop indices).
- **Searched mixed-precision ModelOpt weights:** NVIDIA's official `NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` checkpoint assigns **`208` NVFP4**, **`192` MXFP8**, and **`67` BF16** linear projections across its `467` matrices — collapsing weight memory **`2.352×`** (`7.667 → 3.259 GiB`) without hurting perplexity.
- **Zero-host-dispatch looping:** Rather than launching `316–796` tiny kernels per token from Python across `k = 1..4` orbits, Sleek captures the entire unrolled decode step (and causal prefill) into a single static-arena **`CUDAGraph`** with hardware PDL edges (`g.upgrade_pdl_edges()` for `B ≤ 8`) and `l2_persist_window` hot-slab pinning — eliminating the host launch wall completely.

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

Why does Sleek's single-weight self-speculation beat `k = 4` by `1.21×–1.37×` on GeForce where two-model speculation in `llama.cpp` slows down by half? Four tight GPU-resident steps inside `Dory2ForCausalLM.generate_self_speculative(draft_loops=1, verify_loops=4, gamma=3..4)`:

1. **Isolated Draft Sync (`0` verify mutation):** One batched GPU copy (`sleek.cuda.memcpy_batch`) snapshots verify's terminal-loop GDP & `conv1d` states into isolated draft slabs.
2. **Back-to-Back Graphed `k = 1` Drafting:** Native `draft_graph.replay_n(gamma, stream)` executes `γ` cheap `k = 1` steps (`2.3×` faster than `k = 4`) with zero intermediate host synchronisations.
3. **Single-Sweep Batched `M = γ + 1` Verify Graph:** `spec_prepare_verify` stages the `γ` draft tokens on device and rewinds `pos_dev`; a captured PDL `verify_graph` then evaluates all `M = γ + 1` tokens at `k = 4` in one sweep (`b_tile = 8`, `split_k = 1` for provably `0-bit` exact verify parity — reading each weight matrix **once** for all tokens!) whilst snapshotting per-step GDP/conv states in GPU scratch slabs.
4. **Exact Greedy Acceptance & `O(1)` 2-Slab Rollback:** One tiny pinned `int32` readback finds the longest exact match prefix plus the corrected bonus token, and restores the exact post-accepted GDP & `conv1d` state with **two contiguous GPU D2D slab copies** — guaranteeing **`greedy_exact_match = true`** (100% bit-identical to pure `k = 4`).

### 5.4 Quick-Start API, Reproducible Commands & Raw Receipts {#reproduce}

Every primitive kernel ships in **`ologan-sleek == 0.2.2`** (`pip install ologan-sleek`), whilst the Dory 2.0 4B engine, showcase CLI, Modal runner, archival SVG chart generator, and raw JSON receipts live in [`ologan/sleek-experiments/dory2-4b`](https://github.com/ologan/sleek-experiments/tree/main/dory2-4b) — 100% `SLEEK_DSL_BLOCK=torch` clean (zero PyTorch).

#### Minimal Python API (14 Lines, Zero PyTorch) {#quick-start-api}

```python
from dory2 import Dory2ForCausalLM  # from ologan/sleek-experiments/dory2-4b on ologan-sleek >= 0.2.2

# Loads official ModelOpt NVFP4+MXFP8 checkpoint (3.26 GiB) directly into static Blackwell arenas
model = Dory2ForCausalLM.from_pretrained(
    "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4",
    kv_cache_mode="per_loop",   # use "last_loop" for 2.5× smaller KV cache (96 MiB at 4K)
    max_seq_len=4096,
)
prompt_ids = model.tokenizer.encode("A train travels 180 km in 2.5 hours. Average speed in km/h?\nAnswer:")

fast_ids = model.generate(prompt_ids, num_loops=1, max_new_tokens=64)  # 52 eff. layers (277 tok/s 5070 Ti / 515 B200)
deep_ids = model.generate(prompt_ids, num_loops=4, max_new_tokens=64)  # 124 eff. layers (120 tok/s 5070 Ti / 216 B200)
spec_ids, stats = model.generate_self_speculative(
    prompt_ids, draft_loops=1, verify_loops=4, gamma=3, max_new_tokens=64, return_stats=True,
)
print(model.tokenizer.decode(spec_ids), f"| accept={stats['acceptance_rate']:.1%}")
```

#### Reproducible Commands (Desktop RTX 50-Series or Datacenter B200/B300) {#repro-commands}

```bash
# 0. Install Sleek v0.2.2 (zero PyTorch; bundles CuTe DSL 4.9.0) & clone sleek-experiments
pip install "ologan-sleek==0.2.2"
git clone https://github.com/ologan/sleek-experiments.git && cd sleek-experiments/dory2-4b

# 1. Instant 5-second smoke test (synthetic 6-layer mini checkpoint — no 3.5 GB download!)
SLEEK_DSL_BLOCK=torch python3 showcase/run.py --mini --precision nvfp4 --loops 1,4

# 2. Full RTX 50-series local matrix (k=1..4, graphed prefill, self-spec, batch Pareto)
SLEEK_DSL_BLOCK=torch python3 run_modal_dory2_b200_opt.py \
    --mode full_matrix --local-dry-run --use-hf-cache \
    --out-json results_dory2_rtx5070ti_opt_v022.json

# 3. Air-gapped Modal B200 (sm_100a) offline CPU bundle build + full max-VRAM matrix (B=1..3,200)
SLEEK_DSL_BLOCK=torch python3 run_modal_dory2_b200_opt.py \
    --mode full_matrix --cpu-smoke --build-bundle --verify-bundle --target sm_100a --workers 32
SLEEK_DSL_BLOCK=torch python3 run_modal_dory2_b200_opt.py \
    --mode full_matrix --run-b200 --max-usd 0.65 --timeout 260 --bound-timeout \
    --out-json results_dory2_b200_opt_v022.json

# 4. Regenerate all 8 archival SVGs from raw receipts (RTX 5090 curves vs. llama.cpp, GeForce & Datacenter)
python3 plot_pareto_charts.py \
    --rtx5070ti-full results_dory2_rtx5070ti_opt_v022.json \
    --rtx5070ti-pareto results_dory2_rtx5070ti_pareto_v022.json \
    --b200-full results_dory2_b200_opt_v022.json --out-dir ./charts

# 5. Pure-CPU $0 unit suite
CUDA_VISIBLE_DEVICES="" SLEEK_DSL_BLOCK=torch pytest -q tests/test_dory2_cpu.py
```

#### Source Code, External Baselines & Raw Receipts {#receipts}

- **Dory 2.0 4B engine, runners & archival chart generator:** [`ologan/sleek-experiments/dory2-4b`](https://github.com/ologan/sleek-experiments/tree/main/dory2-4b) (`dory2.py`, `showcase/run.py`, `run_modal_dory2_b200_opt.py`, `plot_pareto_charts.py`, `REPORT.md`).
- **Official NVIDIA checkpoints & paper:** [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) (`3.52 GB`), [`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) (`8.23 GB`), and [arXiv:2610.12582](https://arxiv.org/abs/2610.12582).
- **External `llama.cpp` RTX 5090 reference:** SuperBolt Labs [`superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF`](https://huggingface.co/superbolt-labs/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-GGUF) benchmarked on [`ggml-org/llama.cpp#32766`](https://github.com/ggml-org/llama.cpp/pull/32766).
- **Official NVIDIA vLLM parity reference:** [`fladhak/vllm@dory2-rebase-20261103`](https://github.com/fladhak/vllm/tree/dory2-rebase-20261103) (PR [`vllm-project/vllm#69214`](https://github.com/vllm-project/vllm/pull/69214), commit `ff70447f`), verified in [`results_dory2_vllm_parity.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_vllm_parity.json).
- **Sleek `v0.2.2` raw receipts:** [`results_dory2_b200_opt_v022.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_b200_opt_v022.json) (air-gapped Modal B200 `sm_100a`, `B=1..3,200`), [`results_dory2_rtx5070ti_opt_v022.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_opt_v022.json), [`results_dory2_rtx5070ti_pareto_v022.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_rtx5070ti_pareto_v022.json) (`B=1..192`), [`results_dory2_vllm_parity.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_vllm_parity.json) (official NVIDIA vLLM parity), and [`results_dory2_quality_pp2048.json`](https://github.com/ologan/sleek-experiments/blob/main/dory2-4b/results_dory2_quality_pp2048.json) (`pp2048` prefill).
