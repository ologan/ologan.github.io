---
title: "Dory 2.0 on Sleek"
slug: "dory2-4b"
project_key: "dory2-4b"
draft: false
date: 2026-12-31
lastmod: 2026-12-31
description: "Zero-PyTorch Blackwell inference and multi-tenant serving for NVIDIA Nemotron Labs Dory 2.0 4B (3.26 GiB NVFP4) built on Sleek — 64K paged FP8 KV from 8 GB RTX 5060 to 96 GiB RTX PRO 6000 WS."
ogImage: "/images/dory2-4b-blackwell-elr-og.jpg"
---
**NVIDIA Nemotron Labs Dory 2.0 4B** ([*Dory2.0 4B: A Looped Language Model That Teaches Itself*](https://arxiv.org/abs/2612.47240), Ladhak, Acharya, et al., NVIDIA Nemotron Labs, Dec 2026) is a looped-reasoning model that thinks silently inside shared middle layers (`14 + 24×k + 14` Elastic Latent Recurrence), lifting AIME25 accuracy from **74.8 → 94.6** while fitting its mixed `NVFP4`/`MXFP8`/`BF16` weights into **3.26 GiB**. At inference time, the loop count `k = 1..4` acts as a direct compute-vs-quality dial without reloading weights.

Built strictly on public **Sleek {{< fact "v_version" >}}** APIs with zero PyTorch (`SLEEK_DSL_BLOCK=torch`), **`ologan/dory2-4b`** turns that architecture into a portable Blackwell server spanning **8 GB RTX 5060** desktop cards through **96 GiB RTX PRO 6000 Workstation** cards — delivering **64K paged FP8 KV** even inside 8 GB VRAM, CPU `HostBlockPool` preemption, **100% native PDL graph coverage** at `B = 1, 4–8, 16`, `0-bit` deterministic split-K reductions, and default per-row NVFP4 batch isolation.

<div class="bench-panel" aria-label="Two-panel Blackwell performance envelope for Dory 2.0 4B across RTX PRO 6000 WS, RTX 5090, RTX 5070 Ti, and RTX 5060">
  <div class="diagram-card" role="img" aria-label="Left panel: B=1 decode throughput in tok/s for k=1 and k=2 on fixed linear scale 0 to 560 tok/s — PRO 6000 WS 454.1 and 319.5, RTX 5090 470.4 and 326.9, RTX 5070 Ti 274.9 and 191.6, and RTX 5060 8 GB 149.3 and 104.5. Right panel: k=2 prefill throughput in tok/s on fixed linear scale 0 to 40k tok/s — PRO 6000 WS 31.2k batched (B=8, 1.97x) vs 15.8k B=1, RTX 5090 28.9k batched (B=8, 1.90x) vs 15.2k B=1, RTX 5070 Ti 14.5k batched (B=4, 1.87x) vs 7.7k B=1, and RTX 5060 8 GB 6.5k pp2048 B=1 vs 0.8k T=128 eager.">
    <svg viewBox="0 0 860 326" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <title>Dory 2.0 4B Blackwell B=1 Decode and k=2 Prefill Performance Envelope</title>
      <!-- Left Panel: B=1 Decode (k=1, k=2) -->
      <text x="16" y="23" fill="var(--color-text)" font-family="var(--font-heading)" font-size="13.8" font-weight="600">B=1 Decode Throughput (k = 1, k = 2)</text>
      <text x="16" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">PAGED FP8 / LAST-LOOP · LINEAR X-AXIS (tok/s · HIGHER ↑)</text>
      <rect x="16" y="50" width="11" height="8" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="31" y="57.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">k = 1 (52 eff. layers)</text>
      <rect x="158" y="50" width="11" height="8" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="173" y="57.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">k = 2 (76 eff. layers)</text>
      <!-- Left Plot Box: x=144..400 (w=256), y=74..268 (h=194), max=560 -->
      <rect x="144.0" y="74.0" width="256.0" height="194.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="144.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">0</text>
      <line x1="189.7" y1="74.0" x2="189.7" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="189.7" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">100</text>
      <line x1="235.4" y1="74.0" x2="235.4" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="235.4" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">200</text>
      <line x1="281.1" y1="74.0" x2="281.1" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="281.1" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">300</text>
      <line x1="326.9" y1="74.0" x2="326.9" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="326.9" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">400</text>
      <line x1="372.6" y1="74.0" x2="372.6" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="372.6" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">500</text>
      <!-- Row 1: PRO 6000 WS (454.09 / 319.53) -->
      <text x="137.0" y="96.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">PRO 6000 WS</text>
      <text x="137.0" y="107.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">96 GiB · 600 W</text>
      <rect x="144.0" y="85.0" width="207.6" height="13.0" fill="var(--color-ok)"/>
      <text x="356.6" y="94.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">454.1</text>
      <rect x="144.0" y="100.5" width="146.1" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="295.1" y="110.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1">319.5</text>
      <line x1="144.0" y1="122.0" x2="400.0" y2="122.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 2: RTX 5090 (470.36 / 326.94) -->
      <text x="137.0" y="144.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5090</text>
      <text x="137.0" y="155.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">32 GiB · 600 W</text>
      <rect x="144.0" y="133.0" width="215.0" height="13.0" fill="var(--color-ok)"/>
      <text x="364.0" y="142.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">470.4</text>
      <rect x="144.0" y="148.5" width="149.5" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="298.5" y="158.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1">326.9</text>
      <line x1="144.0" y1="170.0" x2="400.0" y2="170.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 3: RTX 5070 Ti (274.86 / 191.60) -->
      <text x="137.0" y="192.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5070 Ti</text>
      <text x="137.0" y="203.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">16 GiB · 300 W</text>
      <rect x="144.0" y="181.0" width="125.7" height="13.0" fill="var(--color-ok)"/>
      <text x="274.7" y="190.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">274.9</text>
      <rect x="144.0" y="196.5" width="87.6" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="236.6" y="206.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1">191.6</text>
      <line x1="144.0" y1="218.0" x2="400.0" y2="218.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 4: RTX 5060 (149.33 / 104.49) -->
      <text x="137.0" y="240.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5060</text>
      <text x="137.0" y="251.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">8 GiB · 145 W</text>
      <rect x="144.0" y="229.0" width="68.3" height="13.0" fill="var(--color-ok)"/>
      <text x="217.3" y="238.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.1" font-weight="600">149.3</text>
      <rect x="144.0" y="244.5" width="47.8" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="196.8" y="254.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.1">104.5</text>
      <text x="272.0" y="297.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">Single-User Decode (tok/s)</text>
      <!-- Vertical Divider -->
      <line x1="420" y1="16" x2="420" y2="298" stroke="var(--color-border)" stroke-width="0.9"/>
      <!-- Right Panel: Prefill k=2 (batched peak vs B=1) -->
      <text x="438" y="23" fill="var(--color-text)" font-family="var(--font-heading)" font-size="13.8" font-weight="600">Prefill Envelope (k = 2)</text>
      <text x="438" y="38" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">T=128 BATCHED PEAK VS. B=1 · LINEAR X-AXIS (tok/s)</text>
      <rect x="438" y="50" width="11" height="8" fill="var(--color-ok)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="453" y="57.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">T=128 batched peak</text>
      <rect x="576" y="50" width="11" height="8" fill="var(--color-bar-3)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="591" y="57.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">pp2048 B=1</text>
      <rect x="668" y="50" width="11" height="8" fill="var(--color-ink-slate)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="683" y="57.2" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">T=128 B=1</text>
      <!-- Right Plot Box: x=534..838 (w=304), y=74..268 (h=194), max=40000 -->
      <rect x="534.0" y="74.0" width="304.0" height="194.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <text x="534.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">0</text>
      <line x1="610.0" y1="74.0" x2="610.0" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="610.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">10k</text>
      <line x1="686.0" y1="74.0" x2="686.0" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="686.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">20k</text>
      <line x1="762.0" y1="74.0" x2="762.0" y2="268.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="762.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">30k</text>
      <text x="838.0" y="281.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">40k</text>
      <!-- Row 1: PRO 6000 WS (31183.85 batched B=8 / 15815.90 B=1) -->
      <text x="527.0" y="96.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">PRO 6000 WS</text>
      <text x="527.0" y="107.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">B=8 cohort</text>
      <rect x="534.0" y="85.0" width="237.0" height="13.0" fill="var(--color-ok)"/>
      <text x="765.0" y="94.5" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">31.2k (1.97×)</text>
      <rect x="534.0" y="100.5" width="120.2" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="659.2" y="110.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">15.8k</text>
      <line x1="534.0" y1="122.0" x2="838.0" y2="122.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 2: RTX 5090 (28869.43 batched B=8 / 15179.46 B=1) -->
      <text x="527.0" y="144.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5090</text>
      <text x="527.0" y="155.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">B=8 cohort</text>
      <rect x="534.0" y="133.0" width="219.4" height="13.0" fill="var(--color-ok)"/>
      <text x="747.4" y="142.5" fill="var(--color-bg)" font-family="var(--font-mono)" font-size="8.0" font-weight="600" text-anchor="end">28.9k (1.90×)</text>
      <rect x="534.0" y="148.5" width="115.4" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="654.4" y="158.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">15.2k</text>
      <line x1="534.0" y1="170.0" x2="838.0" y2="170.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 3: RTX 5070 Ti (14462.52 batched B=4 / 7725.36 B=1) -->
      <text x="527.0" y="192.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5070 Ti</text>
      <text x="527.0" y="203.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">B=4 cohort</text>
      <rect x="534.0" y="181.0" width="109.9" height="13.0" fill="var(--color-ok)"/>
      <text x="648.9" y="190.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.0" font-weight="600">14.5k (1.87×)</text>
      <rect x="534.0" y="196.5" width="58.7" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="597.7" y="206.0" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">7.7k</text>
      <line x1="534.0" y1="218.0" x2="838.0" y2="218.0" stroke="var(--color-border)" stroke-width="0.7" stroke-dasharray="3 3"/>
      <!-- Row 4: RTX 5060 (6492.72 pp2048 B=1 / 789.88 T=128 eager) -->
      <text x="527.0" y="240.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.4" font-weight="600" text-anchor="end">RTX 5060</text>
      <text x="527.0" y="251.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="7.5" text-anchor="end">B=1 receipt</text>
      <rect x="534.0" y="229.0" width="49.3" height="13.0" fill="var(--color-bar-3)"/>
      <text x="588.3" y="238.5" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.0">6.5k (pp2048)</text>
      <rect x="534.0" y="244.5" width="6.0" height="13.0" fill="var(--color-ink-slate)"/>
      <text x="545.0" y="254.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.9">0.8k (T=128 eager)</text>
      <text x="686.0" y="297.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.3" text-anchor="middle">Prefill Throughput at k = 2 (tok/s)</text>
      <!-- Bottom Summary Strip -->
      <rect x="16" y="305" width="822" height="16" rx="2" fill="var(--color-surface)" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="427" y="315.8" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="7.9" text-anchor="middle">Serving max (paged FP8 seq=512): PRO 6000 WS B=1,664 at 23.2k/15.9k · RTX 5090 B=480 at 21.2k/14.5k · RTX 5070 Ti B=128 at 9.3k/6.3k · 64K on RTX 5060: 103.5 tok/s</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Uniform <code>{{< fact "v_version" >}}</code> receipts (zero PyTorch, <code>SLEEK_DSL_BLOCK=torch</code>, <code>sm_120a</code>):</strong> all four SKUs — RTX PRO 6000 WS (600 W), RTX 5090 (600 W), RTX 5070 Ti (300 W), and RTX 5060 8 GB (145 W) — measured on Sleek <code>{{< fact "v_version" >}}</code> + <code>dory2-4b {{< fact "v_version" >}}</code> (see GPU Matrix below for exact precisions and long-context pools).</p>
</div>
