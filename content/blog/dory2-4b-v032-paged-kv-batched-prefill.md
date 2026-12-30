---
title: "Dory 2.0 v0.3.2 on RTX 5090 & PRO 6000: 2.0× Faster Prefill, 15.5× Smaller 32K KV Pools, 0.0 Poisoning"
slug: "dory2-4b-v032-paged-kv-batched-prefill"
date: 2026-12-30T17:30:00+01:00
draft: false
unlisted: false
description: "Sleek v0.3.2 + ologan/dory2-4b v0.3.2 double batched prefill (2.00×, 31.7k tok/s), shrink 32K FP8 KV pools 15.52×, and eliminate NVFP4 batch poisoning (1.75 → 0.0) with zero PyTorch."
ogImage: "/images/dory2-4b-blackwell-elr-og.jpg"
displayTags: ["sleek", "blackwell", "dory2", "nvfp4", "paged-kv", "rtxpro6000", "rtx5090"]
---
**`ologan/dory2-4b v0.3.2` and `Sleek v0.3.2` unlock three real serving gains on Blackwell with zero PyTorch:** graphed batched prefill pushes `T = 128, k = 2` throughput up **1.92× on RTX 5090** and **2.00× on RTX PRO 6000 Workstation Edition** (cutting `B = 64` p95 TTFT **`2.61×` / `2.43×`**), dynamic paged FP8 KV pools shrink **32K context allocation by 15.52×** (`1.94×` FP8 × `8×` pool sizing) at **97% of dense BF16 decode speed**, and default per-row NVFP4 scaling eliminates batch poisoning (**`1.750000 → 0.000000`** max logit diff) while running slightly faster.

<div class="bench-panel" aria-label="Hero two-panel chart comparing Sleek v0.3.2 graphed batched prefill versus v0.3.1-style sequential baseline on stock RTX 5090 and RTX PRO 6000 Blackwell Workstation Edition, alongside linear-B decode scaling from B=1 to B=1,664 for paged FP8 seq=512 versus dense BF16 seq=256">
  <div class="diagram-card" role="img" aria-label="Left panel: T=128 k=2 prefill throughput versus batch size B=1..64 on stock RTX 5090 (14.7k to 28.2k tok/s, 1.92x) and stock 600 W RTX PRO 6000 Blackwell Workstation Edition (15.9k to 31.7k tok/s, 2.00x), comparing v0.3.2 graphed batched prefill against v0.3.1-style sequential baselines. B=64 p95 TTFT drops to 309.9 ms on RTX 5090 (2.61x lower) and 292.0 ms on PRO 6000 WS (2.43x lower). Right panel: fixed linear x-axis decode throughput from B=1 to B=1,664 for k=1 and k=2, showing RTX 5090 reaching 22.0k dense / 21.4k paged FP8 at B=480 (32 GiB limit) and RTX PRO 6000 Workstation Edition scaling 3.47x further to B=1,664 at 24.5k dense / 23.8k paged FP8 (k=1) and 16.8k / 16.3k (k=2).">
    <svg viewBox="0 0 860 390" fill="none" xmlns="http://www.w3.org/2000/svg" class="diagram-svg">
      <!-- Left Panel: Prefill Throughput vs Batch Size (T=128, k=2) -->
      <text x="16" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="13.8" font-weight="600">Prefill Throughput: Batched vs. Seq.</text>
      <text x="16" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">T = 128 · k = 2 · NVFP4 · LINEAR X-AXIS (B = 1..64)</text>
      <!-- Left Legend -->
      <line x1="16" y1="53" x2="32" y2="53" stroke="var(--color-ink-slate)" stroke-width="2.2"/>
      <circle cx="24" cy="53" r="2.2" fill="var(--color-ink-slate)"/>
      <text x="37" y="56" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.3">RTX 5090 batched</text>
      <line x1="162" y1="53" x2="178" y2="53" stroke="var(--color-ok)" stroke-width="2.2"/>
      <circle cx="170" cy="53" r="2.2" fill="var(--color-ok)"/>
      <text x="183" y="56" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.3">PRO 6000 WS batched</text>
      <line x1="16" y1="68" x2="32" y2="68" stroke="var(--color-ink-slate)" stroke-width="1.5" stroke-dasharray="4 2.5"/>
      <line x1="34" y1="68" x2="46" y2="68" stroke="var(--color-ok)" stroke-width="1.5" stroke-dasharray="4 2.5"/>
      <text x="51" y="71" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">Dashed: v0.3.1-style seq. baseline (same GPU)</text>
      <!-- Left Plot Box -->
      <rect x="56.0" y="84.0" width="340.0" height="224.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <!-- Left Y Gridlines & Ticks -->
      <text x="50.0" y="311.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0</text>
      <line x1="56.0" y1="252.0" x2="396.0" y2="252.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="50.0" y="255.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">9k</text>
      <line x1="56.0" y1="196.0" x2="396.0" y2="196.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="50.0" y="199.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">18k</text>
      <line x1="56.0" y1="140.0" x2="396.0" y2="140.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="50.0" y="143.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">27k</text>
      <text x="50.0" y="87.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">36k</text>
      <!-- Left X Gridlines & Ticks -->
      <text x="56.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0</text>
      <line x1="141.0" y1="84.0" x2="141.0" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="141.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">16</text>
      <line x1="226.0" y1="84.0" x2="226.0" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="226.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">32</text>
      <line x1="311.0" y1="84.0" x2="311.0" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="311.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">48</text>
      <text x="396.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">64</text>
      <text x="226.0" y="335.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Batch Size (B) · Prefill tok/s</text>
      <!-- Left Curves: Sequential Baselines (dashed) -->
      <polyline points="61.3,216.8 66.6,216.8 77.2,216.7 98.5,216.8 141.0,216.8 226.0,216.9 396.0,216.9" stroke="var(--color-ink-slate)" stroke-width="1.4" stroke-dasharray="4 3" stroke-opacity="0.75"/>
      <polyline points="61.3,209.0 66.6,209.1 77.2,209.1 98.5,209.2 141.0,209.2 226.0,209.2 396.0,209.3" stroke="var(--color-ok)" stroke-width="1.4" stroke-dasharray="4 3" stroke-opacity="0.75"/>
      <!-- Left Curves: v0.3.2 Graphed Batched Prefill (solid) -->
      <polyline points="61.3,216.8 66.6,176.5 77.2,138.3 98.5,134.4 141.0,135.5 226.0,132.8 396.0,139.2" stroke="var(--color-ink-slate)" stroke-width="2.1"/>
      <polyline points="61.3,209.0 66.6,161.9 77.2,123.7 98.5,110.8 141.0,124.4 226.0,124.4 396.0,127.8" stroke="var(--color-ok)" stroke-width="2.1"/>
      <circle cx="61.3" cy="216.8" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="66.6" cy="176.5" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="77.2" cy="138.3" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="98.5" cy="134.4" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="141.0" cy="135.5" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="226.0" cy="132.8" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="396.0" cy="139.2" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="61.3" cy="209.0" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="66.6" cy="161.9" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="77.2" cy="123.7" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="98.5" cy="110.8" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="141.0" cy="124.4" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="226.0" cy="124.4" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="396.0" cy="127.8" r="2.7" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <!-- Left Annotations (programmatically placed, >=8.2 font, zero collisions) -->
      <rect x="88" y="87" width="142" height="16.5" rx="2" fill="var(--color-ok-tint)" stroke="var(--color-ok-border)" stroke-width="0.7"/>
      <text x="159" y="98.2" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">WS peak: 31.7k (2.00×)</text>
      <line x1="98.5" y1="103.5" x2="98.5" y2="107.9" stroke="var(--color-ok)" stroke-width="0.8"/>
      <rect x="245" y="102" width="145" height="16.5" rx="2" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.6"/>
      <text x="317.5" y="113.2" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.3" font-weight="600" text-anchor="middle">5090 peak: 28.2k (1.92×)</text>
      <line x1="252" y1="118.5" x2="227.8" y2="130.3" stroke="var(--color-ink-slate)" stroke-width="0.8"/>
      <text x="390" y="203.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" text-anchor="end">v0.3.1-style seq: 15.9k (WS)</text>
      <text x="390" y="229.4" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" text-anchor="end">v0.3.1-style seq: 14.6k (5090)</text>
      <text x="97" y="250" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">B=1: 15.9k WS / 14.7k 5090</text>
      <line x1="94" y1="247" x2="63.3" y2="219.0" stroke="var(--color-text-muted-accessible)" stroke-width="0.65"/>
      <!-- Left Bottom TTFT Callout Strip -->
      <rect x="16" y="344" width="380" height="33" rx="2" fill="var(--color-surface)" stroke="var(--color-border-strong)" stroke-width="0.7"/>
      <text x="206" y="357.5" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">B=64 p95 TTFT: 292.0 ms (WS, 2.43×↓) · 309.9 ms (5090, 2.61×↓)</text>
      <text x="206" y="370.5" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">CoW 2048+64 B=1: 16.4 ms (WS) · 18.5 ms (5090)</text>
      <!-- Vertical Panel Divider -->
      <line x1="418" y1="16" x2="418" y2="378" stroke="var(--color-border)" stroke-width="0.9"/>
      <!-- Right Panel: Decode Throughput vs Batch Size (B=1..1,664, linear X) -->
      <text x="436" y="24" fill="var(--color-text)" font-family="var(--font-heading)" font-size="13.8" font-weight="600">Decode Scaling: Paged FP8 vs. Dense BF16</text>
      <text x="436" y="39" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4">FIXED LINEAR X-AXIS (B = 1..1,664) · k = 1 &amp; k = 2 · v0.3.2</text>
      <!-- Right Legend -->
      <line x1="436" y1="53" x2="452" y2="53" stroke="var(--color-ok)" stroke-width="2.1"/>
      <text x="457" y="56" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">PRO 6000 WS paged FP8 (512)</text>
      <line x1="638" y1="53" x2="654" y2="53" stroke="var(--color-ok)" stroke-width="1.4" stroke-dasharray="4 2.5"/>
      <text x="659" y="56" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">dense BF16 (256)</text>
      <line x1="436" y1="68" x2="452" y2="68" stroke="var(--color-ink-slate)" stroke-width="2.1"/>
      <text x="457" y="71" fill="var(--color-text)" font-family="var(--font-mono)" font-size="8.2">RTX 5090 paged FP8 (512)</text>
      <line x1="638" y1="68" x2="654" y2="68" stroke="var(--color-ink-slate)" stroke-width="1.4" stroke-dasharray="4 2.5"/>
      <text x="659" y="71" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2">dense BF16 (256)</text>
      <!-- Right Plot Box -->
      <rect x="478.0" y="84.0" width="360.0" height="224.0" fill="var(--color-bg)" stroke="var(--color-border-strong)" stroke-width="0.9"/>
      <!-- Right Y Gridlines & Ticks -->
      <text x="472.0" y="311.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">0</text>
      <line x1="478.0" y1="252.0" x2="838.0" y2="252.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="472.0" y="255.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">7k</text>
      <line x1="478.0" y1="196.0" x2="838.0" y2="196.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="472.0" y="199.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">14k</text>
      <line x1="478.0" y1="140.0" x2="838.0" y2="140.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="472.0" y="143.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">21k</text>
      <text x="472.0" y="87.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="end">28k</text>
      <!-- Right X Gridlines & Ticks -->
      <text x="478.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">0</text>
      <line x1="582.7" y1="84.0" x2="582.7" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="582.7" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">500</text>
      <line x1="687.3" y1="84.0" x2="687.3" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="687.3" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">1,000</text>
      <line x1="792.0" y1="84.0" x2="792.0" y2="308.0" stroke="var(--color-border)" stroke-width="0.7"/>
      <text x="792.0" y="321.0" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">1,500</text>
      <text x="658.0" y="335.0" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.4" text-anchor="middle">Concurrent Sessions (B) · Aggregate Decode tok/s</text>
      <!-- Vertical RTX 5090 32 GiB Wall Marker at B=480 -->
      <line x1="578.5" y1="84.0" x2="578.5" y2="308.0" stroke="var(--color-accent)" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity="0.85"/>
      <text x="583.5" y="298.0" fill="var(--color-accent)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">RTX 5090 32 GiB wall (B=480)</text>
      <text x="583.5" y="285.0" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">3.47× more sessions → B=1,664</text>
      <!-- Right Curves: k=1 & k=2 -->
      <polyline points="478.2,304.3 484.7,240.8 504.8,163.3 578.5,128.6 585.2,127.4 692.3,122.6 826.3,111.8" stroke="var(--color-ok)" stroke-width="1.4" stroke-dasharray="4 2.5" stroke-opacity="0.72"/>
      <polyline points="478.2,304.3 478.8,295.5 479.7,288.2 481.3,270.2 484.7,241.7 491.4,206.7 504.8,167.1 531.6,141.9 558.4,132.3 578.5,132.8 585.2,131.6 638.7,123.1 692.3,127.4 745.9,122.0 799.5,119.0 826.3,117.3" stroke="var(--color-ok)" stroke-width="2.1"/>
      <polyline points="478.2,304.2 484.7,243.0 504.8,170.3 578.5,131.8" stroke="var(--color-ink-slate)" stroke-width="1.4" stroke-dasharray="4 2.5" stroke-opacity="0.72"/>
      <polyline points="478.2,304.2 478.8,295.8 479.7,289.5 481.3,269.9 484.7,244.0 491.4,210.6 504.8,174.3 531.6,148.8 558.4,138.6 578.5,136.9" stroke="var(--color-ink-slate)" stroke-width="2.1"/>
      <polyline points="478.2,305.4 484.7,261.8 504.8,209.8 578.5,185.5 585.2,184.8 692.3,181.3 826.3,173.7" stroke="var(--color-ok)" stroke-width="1.3" stroke-dasharray="4 2.5" stroke-opacity="0.68"/>
      <polyline points="478.2,305.4 478.8,299.4 479.7,294.5 481.3,281.8 484.7,262.4 491.4,239.2 504.8,212.3 531.6,194.9 558.4,188.1 578.5,188.4 585.2,187.7 638.7,181.7 692.3,184.6 745.9,180.8 799.5,178.7 826.3,177.5" stroke="var(--color-ok)" stroke-width="1.9"/>
      <polyline points="478.2,305.4 484.7,263.2 504.8,214.8 578.5,187.7" stroke="var(--color-ink-slate)" stroke-width="1.3" stroke-dasharray="4 2.5" stroke-opacity="0.68"/>
      <polyline points="478.2,305.4 478.8,299.6 479.7,295.3 481.3,281.7 484.7,263.8 491.4,241.9 504.8,217.4 531.6,199.6 558.4,192.5 578.5,191.2" stroke="var(--color-ink-slate)" stroke-width="1.9"/>
      <!-- Endpoint Markers -->
      <circle cx="578.5" cy="136.9" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="578.5" cy="191.2" r="2.7" fill="var(--color-ink-slate)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="826.3" cy="117.3" r="2.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <circle cx="826.3" cy="177.5" r="2.9" fill="var(--color-ok)" stroke="var(--color-bg)" stroke-width="0.9"/>
      <!-- Curve Labels (cleanly placed in open whitespace, >=8.2 font, zero curve collisions) -->
      <text x="826.3" y="99.8" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="end">k=1: 24.5k dense / 23.8k FP8</text>
      <text x="826.3" y="196.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="end">k=2: 16.8k dense / 16.3k FP8</text>
      <text x="573.5" y="109.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="end">5090 k=1: 22.0k/21.4k</text>
      <line x1="572.5" y1="112.0" x2="577.5" y2="134.4" stroke="var(--color-ink-slate)" stroke-width="0.7"/>
      <text x="584.5" y="220.0" fill="var(--color-ink-slate)" font-family="var(--font-mono)" font-size="8.2" font-weight="600">5090 k=2: 15.0k / 14.6k</text>
      <line x1="583.5" y1="213.0" x2="579.5" y2="193.7" stroke="var(--color-ink-slate)" stroke-width="0.7"/>
      <!-- Right Bottom Summary Strip -->
      <rect x="436" y="344" width="402" height="33" rx="2" fill="var(--color-ok-tint)" stroke="var(--color-ok-border)" stroke-width="0.7"/>
      <text x="637" y="357.5" fill="var(--color-ok)" font-family="var(--font-mono)" font-size="8.2" font-weight="600" text-anchor="middle">Paged FP8 (512) holds 97% of BF16 (256) · cos ≥ 0.999791</text>
      <text x="637" y="370.5" fill="var(--color-text-muted-accessible)" font-family="var(--font-mono)" font-size="8.2" text-anchor="middle">Peak k=3 / k=4 FP8: 11.1k / 8.9k (5090) · 12.4k / 10.0k (WS)</text>
    </svg>
  </div>
  <p class="bench-footnote"><strong>Hardware (<code>Sleek v0.3.2</code> + <code>dory2-4b v0.3.2</code>, <code>sm_120a</code>, zero PyTorch <code>SLEEK_DSL_BLOCK=torch</code>):</strong> stock 575 W RTX 5090 (<code>3,090 MHz</code>, 32 GiB GDDR7, 170 SMs, 96 MiB L2, CUDA 13.4) vs. stock 600 W RTX PRO 6000 Blackwell Workstation Edition (<code>3,090 MHz</code>, 96 GiB GDDR7 ECC, 188 SMs, 128 MiB L2, CUDA 13.2).</p>
</div>

In our [previous `v0.3.1` post](/blog/dory2-4b-serving-rtx-pro-6000-sleek/), we cleared the single-stream serving walls for NVIDIA's looped `Dory 2.0 4B` architecture across the Blackwell line-up. `v0.3.2` tackles what breaks once real multi-tenant traffic arrives: queueing delays during simultaneous prefill, quadratic-feeling BF16 KV growth at 4K–32K context, and cross-request numerical interference inside quantised tensor-core batches. Below are the matched `v0.3.2` receipts measured directly on **stock 575 W RTX 5090 (`3,090 MHz`)** and **stock 600 W RTX PRO 6000 Blackwell Workstation Edition (`3,090 MHz`)**.

## 1. Batched Prefill & TTFT Collapse {#batched-prefill}

Previously, `Dory2BatchEngine` prefilled queued prompts sequentially inside a loop. `v0.3.2` introduces graphed `batched_prefill_chunk` cohorts, saturating Blackwell tensor cores across concurrent prompt arrivals instead of paying per-request weight-read overhead one prompt at a time.

On fixed `T = 128` prompts at `k = 2`, throughput jumps immediately from `B = 1` (`14,651` tok/s on RTX 5090; `15,912` on PRO 6000 WS) to **`28,151` tok/s (`1.92×`) at `B = 32` on RTX 5090** and **`31,692` tok/s (`2.00×`) at `B = 8` on PRO 6000 WS**. At `k = 1`, `B = 64` hits **`40,591` tok/s** on RTX 5090 and **`43,235` tok/s** on PRO 6000 WS (peaking at **`43,994` tok/s** at `B = 16`).

Inside the full end-to-end engine (`n = 64` equal-length 128-token prompts, `max_new = 24`, `k = 2`):

- **RTX 5090 (`B = 64`):** p95 TTFT collapses from **`809.4 ms` → `309.9 ms` (`2.61×` lower)**, pushing end-to-end throughput **`2.10×`** higher (`1,487` → **`3,127` tok/s**), with **64/64 bit-exact** parity against `B = 1`.
- **RTX PRO 6000 WS (`B = 64`):** p95 TTFT drops from **`708.4 ms` → `292.0 ms` (`2.43×` lower)**, lifting end-to-end throughput **`1.97×`** (`1,671` → **`3,292` tok/s**), again **64/64 bit-exact**.

Copy-on-Write (CoW) paged prefix caching extends the same win to shared system prompts. With a `2048`-token shared prefix (`unique_prefix_block_sets = 1`, FP8 KV) and a fresh `64`-token suffix, `B = 1` TTFT lands at **`18.5 ms` on RTX 5090** (`114.4k` effective tok/s) and **`16.4 ms` on PRO 6000 WS** (`128.5k` effective tok/s). At `B = 64`, effective total-context prefill sustains **`108.3k` tok/s** (RTX 5090) and **`121.3k` tok/s** (PRO 6000 WS).

**Honest caveat — unshared ragged prompts & dense-only cohort graphs:** `batched_prefill_chunk > 0` currently requires `paged_kv=False` (dense BF16 KV; passing both raises `ValueError`). With `paged_kv=True`, `Dory2BatchEngine` automatically uses eager short-suffix ragged batched prefill on unshared queues (`64..160` tokens), which nearly halves KV memory (**`768` → `396 MiB`**) while eager short-suffix ragged prefill still trails graphed dense segment-plan on both cards (**`542.2` vs. `673.4` tok/s** on RTX 5090; **`605.8` vs. `722.5` tok/s** on PRO 6000 WS) until ragged prefill CUDA Graphs land.

## 2. Paged FP8 KV & Long-Context Scaling (4K–32K) {#paged-fp8-kv}

Switching decode from dense BF16 (`seq = 256`) to **paged `float8_e4m3fn` KV (`block_size = 32`) at twice the sequence ceiling (`seq = 512`)** keeps **`97.1%` of peak decode speed on RTX 5090** (`21,385` vs. `22,029` tok/s at `k = 1`; `14,599` vs. `15,043` at `k = 2`) and **`97.2%` on RTX PRO 6000 WS** (`23,842` vs. `24,523` at `k = 1`; `16,313` vs. `16,787` at `k = 2`). Logit fidelity stays tight (**cosine `≥ 0.999791`** vs. BF16 KV on both GPUs), and eager-versus-graph replay checks pass **0-bit exact** at `B = 1`, `4`, and `16`.

The real payoff appears when configuring `4K–32K` max-context budgets. Pure FP8 per-token compression is **`1.94×`** (`24,576 → 12,672 B/tok`). Combining that with **`4×` / `8×` dynamic paged block-pool sizing** — pre-sized shared pools of `2,048` blocks (`64K` token slots, `792 MiB`), `4,096` blocks (`128K` slots, `1,584 MiB`), and `8,192` blocks (`256K` slots, `3,168 MiB`) instead of worst-case contiguous BF16 pre-allocation (`B × max_seq`) — yields **`7.76×`** savings at `4K/8K` and **`15.52×`** at `32K`. Every row below decoded 14 steady steps at **`active_seq = 98–111` tokens** inside that `max_seq` pool budget (`cow_shared_prefix_verified`, `rpc64`, and full block reclamation verified on every config; full `4K–32K` filled-KV throughput will be lower):

<div class="table-wrap">
<table class="data-table">
<thead><tr><th>GPU</th><th>Max / Batch<br><span class="th-unit">k = 2 · act. 98–111</span></th><th class="num">Pool KV<br><span class="th-unit">FP8 MiB (slots)</span></th><th class="num">Dense KV<br><span class="th-unit">BF16 GiB</span></th><th class="num">Saving<br><span class="th-unit">vs. BF16</span></th><th class="num">VRAM<br><span class="th-unit">GiB used</span></th><th class="num">Decode<br><span class="th-unit">tok/s</span></th></tr></thead>
<tbody>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap">4K · <code>B=64</code></td><td class="num">792 <span class="cmp-note">(64K)</span></td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">8.30</td><td class="num">8,049</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap">8K · <code>B=32</code></td><td class="num">792 <span class="cmp-note">(64K)</span></td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">6.89</td><td class="num">5,390</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap">32K · <code>B=16</code></td><td class="num">792 <span class="cmp-note">(64K)</span></td><td class="num">12.0</td><td class="num cell-good-2">15.52×</td><td class="num">6.27</td><td class="num">3,204</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap">4K · <code>B=128</code></td><td class="num">1,584 <span class="cmp-note">(128K)</span></td><td class="num">12.0</td><td class="num cell-good-2">7.76×</td><td class="num">12.01</td><td class="num">11,554</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap">8K · <code>B=128</code></td><td class="num">3,168 <span class="cmp-note">(256K)</span></td><td class="num">24.0</td><td class="num cell-good-2">7.76×</td><td class="num">13.60</td><td class="num">11,571</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap">32K · <code>B=64</code></td><td class="num">3,168 <span class="cmp-note">(256K)</span></td><td class="num">48.0</td><td class="num cell-good-2">15.52×</td><td class="num">10.79</td><td class="num">8,162</td></tr>
</tbody>
</table>
</div>

On RTX PRO 6000 WS, holding a **`B = 64` / `32K` max-context pool** (`256K` shared token slots, active `98–111` tokens) takes **`10.79 GiB` total VRAM** (`3,168 MiB` paged FP8 KV) instead of **`48.0 GiB` for contiguous dense BF16 KV alone** — a **`15.52×`** pool-allocation reduction (`1.94×` FP8 × `8×` dynamic sizing).

## 3. Zero-Cost Per-Row NVFP4 Isolation & `dory2-4b v0.3.2` {#per-row-isolation}

Per-tensor activation quantisation inside batched NVFP4 tensor-core GEMMs carries a subtle multi-tenant bug: one extreme outlier row rescales the entire batch's shared activation tensor, silently perturbing every other user's logits. In a live `B = 12, k = 2` (`tc_m_thresh = 1`) poisoning test — injecting either a `150×` outlier token or a natural high-magnitude token (`48435`) into row `11` — switching from `per_tensor` to **`per_row` (now default in `v0.3.2`)** drops clean-vs-poisoned max absolute logit diff from **`1.750000` → `0.000000`** (with **`graph_diff = 0.000000`**) on **both** GPUs.

Crucially, isolation is free — in fact marginally faster. Measured head-to-head on `k = 2` dense BF16 decode, `per_row` outperforms `per_tensor` by **`+0.23%` (`B = 1`), `+1.36%` (`B = 64`), and `+0.52%` (`B = 480`)** on RTX 5090, and by **`+0.90%` (`B = 1`), `+1.41%` (`B = 64`), and `+0.26%` (`B = 1,664`)** on RTX PRO 6000 WS.

Alongside per-row NVFP4 and paged FP8 KV, `dory2-4b v0.3.2` ships four supporting runtime updates in lockstep with `ologan-sleek==0.3.2`:

- **`SparseColumnResidual`:** optional BF16 hot-column residuals protecting massive-activation channels inside NVFP4 GEMMs.
- **Selective BF16 / MXFP8 overrides:** load-time projection precision overrides via `override_bf16_path`, `override_modules`, and `override_fmt="bf16"|"mxfp8"` for quantisation-sensitive layers.
- **`ThinkForceCloseState`:** deterministic reasoning-token budgets enforced directly inside the CUDA Graph without host round-trips.
- **Pure-stdlib `dory2.chat`:** hardened Jinja-free chat-template formatting keeping the full inference stack free of PyTorch and heavy template dependencies.

## 4. Hardware Note: Stock RTX 5090 vs. PRO 6000 Workstation Edition {#hardware-note}

This comparison matches clocks apples-to-apples, just like our [`v0.3.1` post](/blog/dory2-4b-serving-rtx-pro-6000-sleek/): stock **575 W RTX 5090** (`3,090 MHz` max SM boost, `170` SMs, `96 MiB` L2, `32 GiB` GDDR7) versus stock **600 W RTX PRO 6000 Blackwell Workstation Edition** (`3,090 MHz` max SM boost, `188` SMs, `128 MiB` L2, `96 GiB` GDDR7 ECC). With equal `3,090 MHz` boost clocks, the Workstation Edition's extra `18` SMs and `32 MiB` L2 cache pull ahead cleanly across batched prefill (`31,692` vs. `28,151` tok/s at `T = 128, k = 2`), paged FP8 `k = 1` decode (**`+2.4%` to `+6.7%`** across `B = 4, 8, 32..480`), and high-batch capacity (**`3.47×` more concurrent sessions**, `B = 1,664` vs. `B = 480` under the 96% VRAM guard), sustaining **`11,571` tok/s** inside an `8K / B = 128` pool and **`8,162` tok/s** inside a `32K / B = 64` pool (`active_seq = 98–111`).

For cloud reference, the lower-clocked Modal `600 W` RTX PRO 6000 Blackwell Server Edition receipt (`2,430 MHz` max SM boost; `27.6k` tok/s `T = 128, k = 2` prefill, `22.9k` tok/s `k = 1` paged FP8 peak at `B = 1,664`) is also archived in `dory2-4b/results/`.

## Reproducibility & Full Raw Receipts {#raw-receipts}

<details><summary>Stage 1–4 full sweep tables (RTX 5090 &amp; RTX PRO 6000 Workstation, <code>Sleek v0.3.2</code>)</summary>
<p class="caption"><strong>Stage 1 — <code>T = 128, k = 2</code> batched prefill vs. sequential (<code>tok/s</code>)</strong></p>
<div class="table-wrap">
<table class="data-table">
<thead><tr><th>Batch</th><th class="num">5090 Batched</th><th class="num">5090 Seq.</th><th class="num">5090 ×</th><th class="num">PRO 6000 WS Batched</th><th class="num">PRO 6000 WS Seq.</th><th class="num">WS ×</th></tr></thead>
<tbody>
<tr><td class="nowrap"><code>B=1</code></td><td class="num">14,650.8</td><td class="num">14,650.8</td><td class="num cell-good-1">1.00×</td><td class="num">15,911.9</td><td class="num">15,911.9</td><td class="num cell-good-1">1.00×</td></tr>
<tr><td class="nowrap"><code>B=2</code></td><td class="num">21,139.0</td><td class="num">14,662.3</td><td class="num cell-good-1">1.44×</td><td class="num">23,487.9</td><td class="num">15,888.1</td><td class="num cell-good-1">1.48×</td></tr>
<tr><td class="nowrap"><code>B=4</code></td><td class="num">27,276.4</td><td class="num">14,665.5</td><td class="num cell-good-1">1.86×</td><td class="num">29,621.2</td><td class="num">15,891.6</td><td class="num cell-good-1">1.86×</td></tr>
<tr><td class="nowrap"><code>B=8</code></td><td class="num">27,905.7</td><td class="num">14,649.3</td><td class="num cell-good-1">1.91×</td><td class="num">31,691.8</td><td class="num">15,882.2</td><td class="num cell-good-1">2.00×</td></tr>
<tr><td class="nowrap"><code>B=16</code></td><td class="num">27,727.8</td><td class="num">14,651.0</td><td class="num cell-good-1">1.89×</td><td class="num">29,508.0</td><td class="num">15,883.6</td><td class="num cell-good-1">1.86×</td></tr>
<tr><td class="nowrap"><code>B=32</code></td><td class="num">28,150.6</td><td class="num">14,648.9</td><td class="num cell-good-1">1.92×</td><td class="num">29,505.9</td><td class="num">15,878.9</td><td class="num cell-good-1">1.86×</td></tr>
<tr><td class="nowrap"><code>B=64</code></td><td class="num">27,126.4</td><td class="num">14,648.8</td><td class="num cell-good-1">1.85×</td><td class="num">28,964.8</td><td class="num">15,858.5</td><td class="num cell-good-1">1.83×</td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Stage 2 — Paged FP8 (<code>seq = 512</code>) aggregate decode sweep (<code>tok/s</code>)</strong></p>
<div class="table-wrap">
<table class="data-table">
<thead><tr><th>Batch</th><th class="num">5090 <code>k=1</code></th><th class="num">5090 <code>k=2</code></th><th class="num">PRO 6000 WS <code>k=1</code></th><th class="num">PRO 6000 WS <code>k=2</code></th></tr></thead>
<tbody>
<tr><td class="nowrap"><code>B=1</code></td><td class="num">470.0</td><td class="num">325.9</td><td class="num">462.0</td><td class="num">322.1</td></tr>
<tr><td class="nowrap"><code>B=4</code></td><td class="num">1,519.4</td><td class="num">1,048.5</td><td class="num">1,559.5</td><td class="num">1,076.2</td></tr>
<tr><td class="nowrap"><code>B=8</code></td><td class="num">2,317.8</td><td class="num">1,590.1</td><td class="num">2,473.8</td><td class="num">1,684.4</td></tr>
<tr><td class="nowrap"><code>B=16</code></td><td class="num">4,757.1</td><td class="num">3,284.5</td><td class="num">4,731.1</td><td class="num">3,270.3</td></tr>
<tr><td class="nowrap"><code>B=32</code></td><td class="num">8,004.0</td><td class="num">5,519.7</td><td class="num">8,287.9</td><td class="num">5,701.4</td></tr>
<tr><td class="nowrap"><code>B=64</code></td><td class="num">12,173.8</td><td class="num">8,268.4</td><td class="num">12,661.3</td><td class="num">8,594.6</td></tr>
<tr><td class="nowrap"><code>B=128</code></td><td class="num">16,718.2</td><td class="num">11,319.2</td><td class="num">17,617.2</td><td class="num">11,956.4</td></tr>
<tr><td class="nowrap"><code>B=256</code></td><td class="num">19,904.2</td><td class="num">13,548.8</td><td class="num">20,762.5</td><td class="num">14,140.4</td></tr>
<tr><td class="nowrap"><code>B=384</code></td><td class="num">21,174.9</td><td class="num">14,436.6</td><td class="num">21,958.8</td><td class="num">14,985.0</td></tr>
<tr><td class="nowrap"><code>B=480</code></td><td class="num">21,385.5</td><td class="num">14,599.1</td><td class="num">21,894.7</td><td class="num">14,951.0</td></tr>
<tr><td class="nowrap"><code>B=512</code></td><td class="num">—</td><td class="num">—</td><td class="num">22,052.3</td><td class="num">15,037.5</td></tr>
<tr><td class="nowrap"><code>B=768</code></td><td class="num">—</td><td class="num">—</td><td class="num">23,107.4</td><td class="num">15,791.8</td></tr>
<tr><td class="nowrap"><code>B=1024</code></td><td class="num">—</td><td class="num">—</td><td class="num">22,572.4</td><td class="num">15,419.0</td></tr>
<tr><td class="nowrap"><code>B=1280</code></td><td class="num">—</td><td class="num">—</td><td class="num">23,249.3</td><td class="num">15,894.0</td></tr>
<tr><td class="nowrap"><code>B=1536</code></td><td class="num">—</td><td class="num">—</td><td class="num">23,620.7</td><td class="num">16,162.3</td></tr>
<tr><td class="nowrap"><code>B=1664</code></td><td class="num">—</td><td class="num">—</td><td class="num">23,841.9</td><td class="num">16,312.9</td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Stage 3 — End-to-end <code>Dory2BatchEngine</code> (<code>B = 64, n = 64, max_new = 24, k = 2</code>)</strong></p>
<div class="table-wrap">
<table class="data-table">
<thead><tr><th>GPU</th><th>Mode</th><th class="num">E2E<br><span class="th-unit">tok/s</span></th><th class="num">Prefill<br><span class="th-unit">tok/s</span></th><th class="num">Decode<br><span class="th-unit">tok/s</span></th><th class="num">p50<br><span class="th-unit">ms</span></th><th class="num">p95<br><span class="th-unit">ms</span></th><th class="num">KV<br><span class="th-unit">MiB</span></th><th>Parity</th></tr></thead>
<tbody>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap"><code>v031_dense_seq (ragged)</code></td><td class="num">673.4</td><td class="num">3,834.2</td><td class="num">8,107.8</td><td class="num">1,099.6</td><td class="num">2,017.8</td><td class="num">768</td><td class="nowrap">39/64</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap"><code>v032_paged_fp8 (ragged)</code></td><td class="num">542.2</td><td class="num">2,662.9</td><td class="num">8,046.6</td><td class="num">1,464.1</td><td class="num">2,649.1</td><td class="num">396</td><td class="nowrap">33/64</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap"><code>v031_dense_seq (eq=128)</code></td><td class="num">1,487.3</td><td class="num">14,418.9</td><td class="num">8,132.0</td><td class="num">432.5</td><td class="num">809.4</td><td class="num">768</td><td class="nowrap">64/64</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="nowrap"><code>v032_batched_cohort (eq=128)</code></td><td class="num">3,127.0</td><td class="num">26,982.2</td><td class="num">8,143.8</td><td class="num">309.9</td><td class="num">309.9</td><td class="num">768</td><td class="nowrap">64/64</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap"><code>v031_dense_seq (ragged)</code></td><td class="num">722.5</td><td class="num">4,012.9</td><td class="num">8,483.3</td><td class="num">1,022.6</td><td class="num">1,877.1</td><td class="num">768</td><td class="nowrap">36/64</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap"><code>v032_paged_fp8 (ragged)</code></td><td class="num">605.8</td><td class="num">2,988.1</td><td class="num">8,353.8</td><td class="num">1,324.7</td><td class="num">2,358.3</td><td class="num">396</td><td class="nowrap">30/64</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap"><code>v031_dense_seq (eq=128)</code></td><td class="num">1,671.2</td><td class="num">15,599.4</td><td class="num">8,477.4</td><td class="num">379.1</td><td class="num">708.4</td><td class="num">768</td><td class="nowrap">64/64</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="nowrap"><code>v032_batched_cohort (eq=128)</code></td><td class="num">3,291.8</td><td class="num">28,566.4</td><td class="num">8,451.0</td><td class="num">292.0</td><td class="num">292.0</td><td class="num">768</td><td class="nowrap">64/64</td></tr>
</tbody>
</table>
</div>
<p class="caption"><strong>Stage 4 — Long-context paged FP8 KV pools (all executed configs; 14 steady steps at <code>active_seq = 98–111</code> inside each <code>max_seq</code> pool)</strong></p>
<div class="table-wrap">
<table class="data-table">
<thead><tr><th>GPU</th><th class="num"><code>max_seq</code></th><th>Batch</th><th>Loops</th><th class="num">Blocks</th><th class="num">Paged<br><span class="th-unit">MiB</span></th><th class="num">BF16<br><span class="th-unit">GiB</span></th><th class="num">Saving</th><th class="num">VRAM<br><span class="th-unit">GiB</span></th><th class="num">Decode<br><span class="th-unit">tok/s</span></th></tr></thead>
<tbody>
<tr><td class="nowrap">RTX 5090</td><td class="num">4,096</td><td class="nowrap"><code>B=64</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">8.30</td><td class="num">8,049.4</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="num">8,192</td><td class="nowrap"><code>B=32</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">6.89</td><td class="num">5,389.9</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="num">32,768</td><td class="nowrap"><code>B=16</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">12.0</td><td class="num cell-good-2">15.52×</td><td class="num">6.27</td><td class="num">3,204.2</td></tr>
<tr><td class="nowrap">RTX 5090</td><td class="num">32,768</td><td class="nowrap"><code>B=16</code></td><td class="nowrap"><code>k=4</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">12.0</td><td class="num cell-good-2">15.52×</td><td class="num">6.27</td><td class="num">1,992.5</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">4,096</td><td class="nowrap"><code>B=64</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">8.35</td><td class="num">8,387.4</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">8,192</td><td class="nowrap"><code>B=32</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">6.0</td><td class="num cell-good-2">7.76×</td><td class="num">6.95</td><td class="num">5,584.5</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">32,768</td><td class="nowrap"><code>B=16</code></td><td class="nowrap"><code>k=2</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">12.0</td><td class="num cell-good-2">15.52×</td><td class="num">6.32</td><td class="num">3,201.2</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">32,768</td><td class="nowrap"><code>B=16</code></td><td class="nowrap"><code>k=4</code></td><td class="num">2,048</td><td class="num">792</td><td class="num">12.0</td><td class="num cell-good-2">15.52×</td><td class="num">6.32</td><td class="num">1,989.5</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">4,096</td><td class="nowrap"><code>B=128</code></td><td class="nowrap"><code>k=2</code></td><td class="num">4,096</td><td class="num">1,584</td><td class="num">12.0</td><td class="num cell-good-2">7.76×</td><td class="num">12.01</td><td class="num">11,554.2</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">8,192</td><td class="nowrap"><code>B=128</code></td><td class="nowrap"><code>k=2</code></td><td class="num">8,192</td><td class="num">3,168</td><td class="num">24.0</td><td class="num cell-good-2">7.76×</td><td class="num">13.60</td><td class="num">11,571.1</td></tr>
<tr><td class="nowrap">RTX PRO 6000 WS</td><td class="num">32,768</td><td class="nowrap"><code>B=64</code></td><td class="nowrap"><code>k=2</code></td><td class="num">8,192</td><td class="num">3,168</td><td class="num">48.0</td><td class="num cell-good-2">15.52×</td><td class="num">10.79</td><td class="num">8,161.6</td></tr>
</tbody>
</table>
</div>
</details>

<details><summary>Public packages &amp; reproduction commands</summary>
<pre><code>pip install ologan-sleek==0.3.2
git clone --branch v0.3.2 https://github.com/ologan/dory2-4b</code></pre>
<ul>
<li>Runtime &amp; kernels: <a href="https://github.com/ologan/sleek">github.com/ologan/sleek</a> (<code>ologan-sleek==0.3.2</code>, zero PyTorch with <code>SLEEK_DSL_BLOCK=torch</code>)</li>
<li>Model server &amp; benchmarks: <a href="https://github.com/ologan/dory2-4b">github.com/ologan/dory2-4b</a> (lockstep <code>v0.3.0</code> / <code>v0.3.1</code> / <code>v0.3.2</code> versioning, BSD-3-Clause)</li>
<li>Previous post: <a href="/blog/dory2-4b-serving-rtx-pro-6000-sleek/">Serving Dory 2.0 4B at Scale with Sleek v0.3.1</a></li>
</ul>
</details>
