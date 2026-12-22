---
title: "Waking Up Idle Blackwell SMs: 6.46× Faster Decode GEMMs with Split-K and 2-D Hardware TMA Reduce-Store"
slug: "blackwell-splitk-tma-reduce-store"
date: 2026-12-22T09:30:00+01:00
draft: false
wave: 6
description: "How Sleek's zero-PyTorch Layer-3 sleek.splitk engine wakes up idle Blackwell Streaming Multiprocessors during low-M LLM decode, accelerating all 10 BF16 and DeepSeek FP8 blockwise shapes by 2.42x to 6.46x on B200 and B300 (reaching 3,297 GB/s BF16 and 2,541 GB/s FP8) with 0-bit cross-card determinism, single-kernel 2-D hardware TMA reduce-store, and static SLK-FENCE-001 proxy-race verification for $0.114 on Modal."
tags: ["blackwell", "gemm", "split-k", "tma", "fp8", "bf16", "ptx", "sleek-ptx", "modal", "rubin"]
---
**Here is the classic LLM serving paradox: you rent a 148-SM NVIDIA B200 or B300 built for petascale arithmetic, ask it to decode 1 to 16 tokens through an `M × 4096 × 16384` or `8 × 1024 × 16384` projection matrix — and up to 90% of the GPU's Streaming Multiprocessors sit completely asleep.**

The culprit is simple tile geometry. A conventional matrix multiply assigns one thread block to each output `(M_tile, N_tile)` patch. When `M = 8` and `N = 1024`, a prefill-sized `128 × 128` tile produces only `8` blocks (`94.6%` of a 148-SM GPU idle); even a decode-tuned `16 × 64` tile produces only **`16` output blocks**, leaving **`132` of `148` SMs (`89.2%`) completely idle** whilst those 16 active SMs trudge sequentially down `K = 16384`.

Sleek's new zero-PyTorch Layer-3 engine, `sleek.splitk`, fixes decode starvation by slicing that huge inner `K` dimension across idle SMs using {{< term "split-k" >}} in two cleanly selectable modes: **0-bit deterministic mode** (strict ascending FP32 reduction, 3-way bit-exact across RTX 5070 Ti, B200, and B300) and **single-kernel 2-D hardware {{< term "tma-reduce" >}} mode** (direct shared-to-global atomic tile accumulation in the Blackwell {{< term "tma" >}} engine). Across all 10 L2-flushed BF16 and DeepSeek `1×128 × 128×128` FP8 blockwise decode shapes, `sleek.splitk` speeds up B200 and B300 by **`2.42×–6.46×`**, reaching **`3,297 GB/s`** BF16 and **`2,541 GB/s`** FP8 effective bandwidth on B300 — verified end-to-end on live cloud silicon for **`$0.114` total** on Modal:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">6.46&times;</div>
    <div class="metric-label">Peak decode speedup (<code>8&times;1024&times;16384</code> BF16)<br>B300 <code>119.0 &rarr; 18.4 &mu;s</code> &middot; B200 <code>6.03&times;</code> (<code>20.4 &mu;s</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">3,297 GB/s</div>
    <div class="metric-label">B300 effective HBM3e bandwidth (BF16)<br><code>2,541 GB/s</code> DeepSeek FP8 &middot; <code>0 B</code> spills (76 variants)</div>
  </div>
  <div class="metric">
    <div class="metric-val">0-bit</div>
    <div class="metric-label">3-way parity (<code>RTX 5070 Ti == B200 == B300</code>)<br><code>0.000000</code> TMA FP32 rel. L2 &middot; <code>0 B</code> graph allocs</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.114</div>
    <div class="metric-label">Total B200 + B300 Modal cloud spend<br>19 offline <code>sm_100f</code> cubins (<code>492.1 KiB</code>) &middot; 0 retries</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The five acts</strong> &mdash; why wide GPUs starve during decode, how hardware 2-D TMA reduce-store works, live B200 &amp; B300 benchmarks, static proxy-race verification, and honest trade-offs:</p>
  <ol>
    <li><a href="#act1-decode-starvation">Act 1 &middot; The decode starvation problem: why 16 tiles leave 89% of a Blackwell GPU asleep</a></li>
    <li><a href="#act2-two-recombination-modes">Act 2 &middot; Two ways to recombine splits: 0-bit deterministic vs. single-kernel 2-D hardware TMA reduce-store</a></li>
    <li><a href="#act3-live-b200-b300-benchmarks">Act 3 &middot; Live B200 &amp; B300 speedups across all 10 BF16 and DeepSeek FP8 decode shapes</a></li>
    <li><a href="#act4-static-fence-lint-and-torch">Act 4 &middot; Catching the silent proxy race statically: hardening <code>sleek-ptx</code> <code>SLK-FENCE-001</code> &amp; zero-sync <code>sleek.torch</code></a></li>
    <li><a href="#act5-tradeoffs-receipt-and-repro">Act 5 &middot; Honest trade-offs, exact <code>$0.1140</code> Modal receipt &amp; local <code>$0.00</code> reproduction</a></li>
  </ol>
</nav>

---

## Act 1: The Decode Starvation Problem {#act1-decode-starvation}

{{< primer tone="slate" label="Concept · Why tall-skinny decode matrices starve wide data-centre GPUs" >}}
During prompt **prefill**, an LLM processes thousands of tokens at once (`M = 2048+`), creating thousands of independent output tiles that keep every Streaming Multiprocessor on a 148-SM GPU busy. During autoregressive **decode**, you generate just `1` to `32` tokens per step (`M = 1..32`), multiplying a razor-thin activation strip `[M, K]` against a massive weight matrix `[N, K]` where `K` reaches `7,168` to `16,384`.

A standard output-stationary GEMM launches one thread block per `(M_tile, N_tile)` patch. On `8 × 1024 × 16384` with `16 × 64` tiles, that yields `1 × 16 = 16` thread blocks across `148` SMs — **89.2% of the silicon sits idle** while 16 SMs read `32 MiB` of weights one chunk at a time. **Split-K** slices the reduction dimension `K` into `split_k` contiguous chunks and launches a 3-D grid `(m_tiles, n_tiles, split_k)`. Setting `split_k = 16` turns `16` blocks into **`16 × 16 = 256` parallel blocks**, waking up every SM so the chip pulls weights in parallel and saturates HBM3e bandwidth.
{{< /primer >}}

The same starvation hits even wider projections. On a Llama-style `M × 4096 × 16384` down-projection with `M ∈ {1, 8, 16}`, `16 × 64` output tiling launches just `1 × 64 = 64` blocks — leaving `84` of `148` SMs (`56.8%`) completely dark on B200 and B300. On DeepSeek's `1 × 2048 × 7168` projection, `32` blocks leave `116` SMs (`78.4%`) idle.

To remove manual guesswork, `sleek.splitk` ships a deterministic SM-saturation heuristic, `choose_split_k(M, N, K, *, precision="bf16", target=None, max_split_k=16)`:

- **Target-aware occupancy:** Models `70` SMs on desktop GeForce Blackwell ({{< term "sm_120a" >}}) and `148` SMs on data-centre Blackwell and next-generation targets ({{< term "sm_100f" >}}, {{< term "sm_103f" >}}, {{< term "sm_107f" >}}, `sm_110*`).
- **Lightweight vs. medium tiles:** Selects `tile_m = 16` (`20 KiB` SMEM, targeting at least 4 waves) for `M ≤ 16`, and `tile_m = 64` (`32 KiB` SMEM, targeting at least 2 waves) for `M > 16`, both with `BN = 64`.
- **Aligned K-block granularity:** Guarantees every split processes at least `4` aligned K-blocks (`64` elements per block for BF16; `128` elements per block for DeepSeek FP8 blockwise) so reduction overhead never swamps tiny `K`, and prefers balanced power-of-2 splits once the chip is saturated.
- **Zero-overhead fallback:** When `M` and `N` already fill the GPU (prefill or large batches), `choose_split_k` returns `1` and dispatches the single-kernel direct epilogue with **`0 B` workspace**.

---

## Act 2: Two Ways to Recombine Splits — 0-Bit Deterministic vs. Single-Kernel 2-D Hardware TMA Reduce-Store {#act2-two-recombination-modes}

Once `split_k` parallel thread blocks each finish their slice of `K`, their FP32 partial sums must be added together into the final `[M, N]` output. Floating-point addition is not strictly associative (`(a + b) + c` can differ by 1 ULP from `(b + c) + a`), which creates an engineering fork in the road: do you want **guaranteed bit-identical reproducibility across runs and GPU generations**, or **single-kernel launch economy with zero FP32 workspace**?

{{< primer tone="sage" label="Concept · Deterministic two-kernel reduction vs. single-kernel 2-D hardware TMA reduce-store" >}}
1. **`mode="deterministic"` (default):** Every split `ks ∈ [0, split_k)` writes its FP32 partial tile into a pre-allocated `[split_k, M, N]` workspace (`SplitKWorkspace`). A tiny vectorised epilogue kernel (`splitk_reduce_ptx`) then sums `ks = 0, 1, …, split_k - 1` in **strict ascending order** and writes BF16 or FP32. Because the summation order never varies with SM scheduling, outputs are **0-bit deterministic** across repeated runs and across RTX 5070 Ti, B200, and B300.
2. **`mode="tma_reduce"`:** Every split stages its finished FP32 accumulator tile into 128-byte-aligned shared memory (reusing the main loop's `sB0` / `sB1` staging buffers at zero extra SMEM cost), executes an unpredicated `fence.proxy.async.shared::cta`, and fires Blackwell's hardware 2-D TMA reduce-store instruction — `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group` — through a cached `CUtensorMap` built by Layer-2 `sleek.ptx.encode_tma_2d_f32`. The TMA unit atomically adds each tile directly into global FP32 memory, clips out-of-bounds edges automatically in hardware, eliminates the `[split_k, M, N]` partial buffer completely for `float32` outputs (`0 B` workspace), and achieves **`0.000000` relative L2 error** against our independent `float64` NumPy oracle.
{{< /primer >}}

Both BF16 and DeepSeek `1×128 × 128×128` FP8 blockwise engines are emitted in clean-room {{< term "ptx" >}} `8.8` (and `9.5` for compile-only Vera Rubin {{< term "sm_107f" >}}), using 2-stage {{< term "cp.async" >}} software-pipelined, XOR-swizzled shared-memory Tensor Core loops with zero PyTorch dependencies:

- **BF16 Split-K (`splitk_bf16_gemm`):** Uses `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` ({{< term "mma.sync" >}}) with `tile_m ∈ {16, 64}`, `BN = 64`, `BK = 64`, supporting arbitrary `M ≥ 1`, `N % 16 == 0`, and `K % 64 == 0`.
- **DeepSeek FP8 Blockwise Split-K (`splitk_fp8_blockwise_gemm`):** Uses `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with `tile_m ∈ {16, 64}`, `BN = 64`, `BK = 128`, promoting every 128-element K-block in FP32 with exact `1×128` activation scales and `128×128` weight scales (`float8_e4m3fn` or raw `uint8`, arbitrary `M ≥ 1`, `N % 128 == 0`, `K % 128 == 0`). This directly complements the dense and grouped FP8 blockwise kernels in our [DeepSeek-V3 zero-PyTorch block write-up](/blog/deepseek-v3-block-zero-pytorch-blackwell/).
- **Hardware OOB clipping for odd decode batch sizes:** Because `CUtensorMap` carries the exact `(M, N)` tensor bounds, the TMA engine silently discards out-of-bounds lanes on partial bottom and right tiles while `selp.f32` zeroes padded SMEM lanes before issuing the 2-D reduction. For `tile_m = 64`, warps `0..1` stage rows `0..31` into `sB0` (`8 KiB`) and warps `2..3` stage rows `32..63` into `sB1` (`8 KiB`), with an explicit guard skipping the second `32 × 64` TMA store whenever `m_start + 32 ≥ M`. Every odd boundary — including `M ∈ {1, 7, 15, 33, 45, 65}` — is verified live against `float64`.
- **Zero register spills across four Blackwell and Rubin targets:** All **19 cubins** (`16` GEMM variants + `2` deterministic reducers + `1` FP32-to-BF16 converter) × `4` architectures (`sm_120a`, `sm_100f`, `sm_103f`, and compile-only Vera Rubin `sm_107f` — covered alongside our [Peled-POR schedule synthesis and Rubin ISA exploration](/blog/peled-por-schedule-synthesis-and-rubin-sm107f/)) — **76 PTX variants in total** — compile with **`0 B` local-memory stack spills**.

---

## Act 3: Live B200 & B300 Speedups Across All 10 Decode Shapes {#act3-live-b200-b300-benchmarks}

We precompiled the air-gapped portable `sm_100f` bundle locally on CPU at `$0.00` (**19 cubins**, **`492.1 KiB`** total, `0 B` spills) and dispatched it with `SLEEK_PTX_OFFLINE=1` and `SLEEK_DSL_BLOCK=torch` to bare NVIDIA B200 (`sm_100`, `178.36 GiB`) and NVIDIA B300 SXM6 AC (`sm_103`, `267.7 GiB`, running the exact same `sm_100f` cubins with zero recompilation). Every benchmark replay flushes `128 MiB` of L2 cache cold inside `cuda.time_graph` so weights always stream from HBM3e.

### BF16 Decode: Up to `6.46×` Faster and `3,297 GB/s` Effective Bandwidth

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">BF16 Decode Latency &middot; <code>split_k=1</code> vs. Deterministic Split-K vs. 2-D TMA Reduce-Store (FP32)</div>
    <div class="visual-scale-note">Cold 128 MiB L2-flushed median latency (microseconds, lower is better) &middot; portable sm_100f &middot; 0 B spills</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 148 SMs &middot; 128 MiB L2 flush</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;1024&times;16384</code> (sk=16)</span><span class="mini-pair-gain">6.03&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">122.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:16.7%"></div></div><span class="bar-val">20.5 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:16.6%"></div></div><span class="bar-val bar-val-ok">20.4 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>1&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.25&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">133.2 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:30.8%"></div></div><span class="bar-val">41.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:30.8%"></div></div><span class="bar-val bar-val-ok">41.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.25&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">133.2 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:31.3%"></div></div><span class="bar-val">41.7 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:30.8%"></div></div><span class="bar-val bar-val-ok">41.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>16&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.25&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">133.2 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:30.8%"></div></div><span class="bar-val bar-val-ok">41.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>32&times;4096&times;14336</code> (sk=4)</span><span class="mini-pair-gain">2.46&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">131.1 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:40.7%"></div></div><span class="bar-val bar-val-ok">53.3 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; 148 SMs &middot; 3,297 GB/s peak</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;1024&times;16384</code> (sk=16)</span><span class="mini-pair-gain">6.46&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">119.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:17.2%"></div></div><span class="bar-val">20.5 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:15.5%"></div></div><span class="bar-val bar-val-ok">18.4 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>1&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.20&times; &middot; 3,275 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">131.1 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:31.3%"></div></div><span class="bar-val">41.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:31.3%"></div></div><span class="bar-val bar-val-ok">41.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.17&times; &middot; 3,297 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">129.3 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:31.7%"></div></div><span class="bar-val">41.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:31.6%"></div></div><span class="bar-val bar-val-ok">40.8 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>16&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.20&times; &middot; 3,296 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">131.1 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:31.2%"></div></div><span class="bar-val bar-val-ok">41.0 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>32&times;4096&times;14336</code> (sk=4)</span><span class="mini-pair-gain">2.52&times; &middot; 2,321 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">129.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:39.7%"></div></div><span class="bar-val bar-val-ok">51.2 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

### DeepSeek `1×128 × 128×128` FP8 Blockwise Decode: Up to `5.28×` Faster and `2,541 GB/s`

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">DeepSeek FP8 Blockwise Decode Latency &middot; <code>split_k=1</code> vs. Deterministic Split-K vs. 2-D TMA Reduce-Store (FP32)</div>
    <div class="visual-scale-note">Cold 128 MiB L2-flushed median latency (microseconds, lower is better) &middot; m16n8k32 &middot; BK=128</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 1&times;128 &times; 128&times;128 FP8</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;1024&times;16384</code> (sk=16)</span><span class="mini-pair-gain">5.28&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">75.8 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:21.7%"></div></div><span class="bar-val">16.5 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:18.9%"></div></div><span class="bar-val bar-val-ok">14.4 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>16&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.07&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">82.0 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:35.0%"></div></div><span class="bar-val">28.7 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:32.6%"></div></div><span class="bar-val bar-val-ok">26.7 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.00&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">79.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:33.4%"></div></div><span class="bar-val bar-val-ok">26.7 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>1&times;2048&times;7168</code> (sk=14)</span><span class="mini-pair-gain">2.56&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">36.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:39.0%"></div></div><span class="bar-val bar-val-ok">14.4 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>32&times;4096&times;16384</code> (sk=4)</span><span class="mini-pair-gain">2.42&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">118.8 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:41.4%"></div></div><span class="bar-val bar-val-ok">49.2 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; 2,541 GB/s peak</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;1024&times;16384</code> (sk=16)</span><span class="mini-pair-gain">5.14&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">73.7 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:22.3%"></div></div><span class="bar-val">16.4 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:19.4%"></div></div><span class="bar-val bar-val-ok">14.3 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>1&times;2048&times;7168</code> (sk=14)</span><span class="mini-pair-gain">3.00&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">36.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:38.9%"></div></div><span class="bar-val">14.4 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:33.4%"></div></div><span class="bar-val bar-val-ok">12.3 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>16&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">3.00&times; &middot; 2,541 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">79.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Det BF16</span><div class="mini-bar-track"><div class="mini-bar-fill bar-fill-mid" style="width:35.1%"></div></div><span class="bar-val">28.1 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:33.3%"></div></div><span class="bar-val bar-val-ok">26.6 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>8&times;4096&times;16384</code> (sk=8)</span><span class="mini-pair-gain">2.92&times; &middot; 2,528 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">77.9 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:34.2%"></div></div><span class="bar-val bar-val-ok">26.7 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name"><code>32&times;4096&times;16384</code> (sk=4)</span><span class="mini-pair-gain">2.44&times; &middot; 1,448 GB/s</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">sk=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">114.7 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">TMA f32</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:41.1%"></div></div><span class="bar-val bar-val-ok">47.1 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

### 3-Way Bit-Exact Cross-Card Parity & Zero-Allocation `CUDAGraph` Replay

Before running a single timing loop, the worker verifies four adversarial odd-row shapes — BF16 `M=7, N=128, K=1024` (`sk=4`), BF16 `M=65, N=256, K=1024` (`sk=4`), DeepSeek FP8 `M=7, N=128, K=1024` (`sk=3`, uneven K-block split), and DeepSeek FP8 `M=65, N=256, K=1024` (`sk=4`) — against `splitk_*_reference_f64`. Every `float32` TMA reduce-store output records **`0.000000` relative L2 error** (`0.001648–0.001682` for BF16 rounding), every `CUDAGraph` capture executes mutated-input replays with **`0 B` replay allocations**, and all **4/4 deterministic SHA-256 digests** match identically across all three Blackwell cards (bound under Sleek's {{< term "schema-3" >}} verification discipline):

<div class="digest-compare">
  <div class="digest-row"><span class="digest-card">RTX 5070 Ti (<code>sm_120a</code>, local GDDR7)</span><code>cea149226faaa790...</code></div>
  <div class="digest-eq">== 4/4 deterministic SHA-256 digests bit-identical ==</div>
  <div class="digest-row"><span class="digest-card">NVIDIA B200 (<code>sm_100f</code>, cloud HBM3e)</span><code>cea149226faaa790...</code></div>
  <div class="digest-eq">== 0-bit cross-generation Blackwell parity ==</div>
  <div class="digest-row"><span class="digest-card">NVIDIA B300 (<code>sm_100f</code> portable on <code>sm_103</code>)</span><code>cea149226faaa790...</code></div>
</div>

*(Individual verified digests across all three GPUs: `bf16_m7_det = c35a438ad0ff4e47...`, `bf16_m65_det = fb2811505c4004c3...`, `fp8_m7_det = 829eaff5386b4471...`, `fp8_m65_det = 2333176a5a051710...`, combined `cea149226faaa79036e172488623c6ad064c836c787e39f27bf532542a7b6743`.)*

### Full 10-Shape Decode Reference Table

All 10 shapes are archived on the live [Benchmarks scoreboard](/benchmarks/) alongside Sleek's dense and attention suites:

| Decode Shape<br><span class="th-unit">128 MiB L2 flush</span> | `sk` | B200 `sk=1`<br><span class="th-unit">microseconds</span> | B200 Det BF16<br><span class="th-unit">median / gain</span> | B200 2-D TMA f32<br><span class="th-unit">median / gain</span> | B300 `sk=1`<br><span class="th-unit">microseconds</span> | B300 Det BF16<br><span class="th-unit">median / gain</span> | B300 2-D TMA f32<br><span class="th-unit">median / gain</span> | B300 Eff. BW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 `1×4096×16384` | `8` | `133.2` | `41.0` (**`3.25×`**) | `41.0` (**`3.25×`**) | `131.1` | `41.0` (**`3.20×`**) | `41.0` (**`3.20×`**) | **`3,275 GB/s`** |
| BF16 `8×1024×16384` | `16` | `122.9` | `20.5` (**`5.99×`**) | `20.4` (**`6.03×`**) | `119.0` | `20.5` (**`5.81×`**) | **`18.4`** (**`6.46×`**) | `1,836 GB/s` |
| BF16 `8×4096×16384` | `8` | `133.2` | `41.7` (**`3.19×`**) | `41.0` (**`3.25×`**) | `129.3` | `41.0` (**`3.15×`**) | `40.8` (**`3.17×`**) | **`3,297 GB/s`** |
| BF16 `16×4096×16384` | `8` | `133.2` | `41.0` (**`3.25×`**) | `41.0` (**`3.25×`**) | `131.1` | `41.0` (**`3.20×`**) | `41.0` (**`3.20×`**) | **`3,296 GB/s`** |
| BF16 `32×4096×14336` | `4` | `131.1` | `53.3` (**`2.46×`**) | `53.3` (**`2.46×`**) | `129.0` | `51.2` (**`2.52×`**) | `51.2` (**`2.52×`**) | `2,321 GB/s` |
| FP8 `1×2048×7168` | `14` | `36.9` | `14.4` (**`2.56×`**) | `14.4` (**`2.56×`**) | `36.9` | `14.4` (**`2.57×`**) | **`12.3`** (**`3.00×`**) | `1,193 GB/s` |
| FP8 `8×1024×16384` | `16` | `75.8` | `16.5` (**`4.61×`**) | **`14.4`** (**`5.28×`**) | `73.7` | `16.4` (**`4.49×`**) | **`14.3`** (**`5.14×`**) | `1,182 GB/s` |
| FP8 `8×4096×16384` | `8` | `79.9` | `26.7` (**`3.00×`**) | `26.7` (**`3.00×`**) | `77.9` | `26.7` (**`2.92×`**) | `26.7` (**`2.92×`**) | **`2,528 GB/s`** |
| FP8 `16×4096×16384` | `8` | `82.0` | `28.7` (**`2.86×`**) | `26.7` (**`3.07×`**) | `79.9` | `28.1` (**`2.85×`**) | **`26.6`** (**`3.00×`**) | **`2,541 GB/s`** |
| FP8 `32×4096×16384` | `4` | `118.8` | `49.2` (**`2.42×`**) | `49.2` (**`2.42×`**) | `114.7` | `47.1` (**`2.44×`**) | `47.1` (**`2.44×`**) | `1,448 GB/s` |

---

## Act 4: Catching the Silent Proxy Race Statically — `SLK-FENCE-001` & Zero-Sync `sleek.torch` {#act4-static-fence-lint-and-torch}

{{< primer tone="clay" label="Concept · The Blackwell async-proxy trap that passes quiet unit tests" >}}
In Blackwell's memory model, ordinary thread stores (`st.shared`, `stmatrix`, `red.shared`, `atom.shared`) write through the **generic proxy**, whereas the TMA hardware engine (`cp.reduce.async.bulk.tensor.2d...` and `cp.async.bulk...`) reads shared memory through the **async proxy**. A `bar.sync 0` orders threads within the generic proxy — it does **not** guarantee that generic stores are visible to the TMA engine!

If you omit `fence.proxy.async.shared::cta` between `st.shared.v2.f32` and `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`, the TMA engine can read stale bytes from the previous K-loop stage. Worse still, on a quiet desktop GPU under light memory pressure, an unfenced kernel often passes unit tests by sheer luck — only to corrupt outputs silently under heavy data-centre load.
{{< /primer >}}

Rather than trusting code review to catch missing proxy fences, we hardened `sleek-ptx` rule **`SLK-FENCE-001`** (documented in the [Blackwell PTX Rule Book](/docs/ptx-rules/)) in pure Python standard library (`_forms.py`, `_cfg.py`, `_rules.py`, and `fence_lint.py`):

- **Backward reachability from every bulk TMA store or reduce-store:** Traces every control-flow predecessor of `cp.async.bulk` and `cp.reduce.async.bulk` stores targeting `.global` or `.shared::cluster` from `.shared::cta` (including `.sem.scope` and `.shared::cluster.shared::cta` forms) back to any generic shared-memory write (`st.shared`, `stmatrix`, `red.shared`, `atom.shared`, while cleanly excluding async-proxy `st.async` and `red.async`).
- **Strict shared-space, unpredicated fence requirement:** Accepts only an **unpredicated** `fence.proxy.async` covering shared space (`fence.proxy.async`, `fence.proxy.async.shared::cta`, or `fence.proxy.async.shared::cluster`). A `.global`-only proxy fence or a `@%p`-predicated fence is explicitly rejected because a single unexecuted lane leaves the async proxy unordered.
- **Zero false positives, 100% negative-control catch rate:** During CPU preflight, `sleek-ptx` marks all `16` fenced Split-K GEMMs **`PASS`**, rejects all **4/4 unfenced TMA controls (`include_fence=False`) as `FAIL` with `SLK-FENCE-001`**, and produces **`0` false positives across the 43-kernel PTX corpus**.

```ptx
// Required Blackwell epilogue ordering verified statically by sleek-ptx (SLK-FENCE-001)
st.shared.v2.f32 [%r_sm], {%f_t0, %f_t1};
bar.sync 0;
fence.proxy.async.shared::cta;              // <-- omitting or predicating this fails SLK-FENCE-001
@%p_t0 cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group
       [%rd_tmap, {%r_n_start, %r_m_start}], [%r_base_b0];
@%p_t0 cp.async.bulk.commit_group;
@%p_t0 cp.async.bulk.wait_group.read 0;
bar.sync 0;
```

### Zero-Sync `sleek.torch` Integration Under `torch.compile` & `CUDAGraph`

For PyTorch users, Layer-6 exposes `sleek.torch.splitk_bf16_gemm`, `sleek.torch.splitk_fp8_blockwise_gemm`, `SplitKWorkspace`, and `choose_split_k` as registered custom ops (`sleek::splitk_bf16_gemm` and `sleek::splitk_fp8_blockwise_gemm`), verified with **`60` live GPU tests** under `torch.compile(fullgraph=True, dynamic=True)` and `torch.cuda.graph(...)`.

One subtle hazard our adversarial audit caught before cloud dispatch: wrapping a `sleek.Tensor`-backed `SplitKWorkspace` through `torch.from_dlpack` ({{< term "dlpack" >}}) injects an implicit stream-0 synchronisation event that breaks `torch.cuda.graph(...)` capture on non-default streams! By validating and passing `sleek.Tensor` workspaces directly to the Layer-3 runtime (see the [Runtime & Autograd guide](/docs/runtime/) and the same zero-sync workspace pattern used in our [pure-PTX Mamba-2 SSD kernels](/blog/mamba2-ssd-fwd-bwd-pure-ptx-blackwell/)) — and avoiding `SymInt` specialisation of `split_k` under `FakeTensorMode` — both `sleek.Tensor` and `torch.Tensor` workspaces capture cleanly with zero graph breaks and zero hidden syncs.

---

## Act 5: Honest Trade-Offs, Exact `$0.1140` Modal Receipt & Local `$0.00` Reproduction {#act5-tradeoffs-receipt-and-repro}

Every fast kernel has boundaries where a different choice wins. Here are the honest trade-offs we measured:

1. **Prefill vs. decode (`split_k = 1` still wins large `M`):** Once `M ≥ 320` on a `4096`-wide projection (two full waves of `64 × 64` tiles across `148` SMs), output tiles already saturate the chip. Splitting `K` there only adds extra HBM traffic for partial sums or atomic contention, which is why `choose_split_k` automatically returns `1` and drops down to a single direct-store kernel with `0 B` workspace.
2. **FP32 vs. BF16 output in `mode="tma_reduce"`:** Blackwell's hardware `cp.reduce.async.bulk.tensor.2d...add.tile` accumulates `float32` tiles in global memory. For `out_dtype="float32"`, `tma_reduce` needs **`0 B` workspace** and only `2` graph nodes (async `memset` zero + single TMA-reduce GEMM), beating `mode="deterministic"` by **`10%–17%`** on latency-sensitive small shapes (`18.4` vs. `20.5 µs` on `8×1024×16384` BF16; `12.3` vs. `14.4 µs` on `1×2048×7168` FP8; `14.3` vs. `16.4 µs` on `8×1024×16384` FP8). For `out_dtype="bfloat16"`, `tma_reduce` accumulates into `workspace.partials[0]` (`1×` slice instead of `split_k×` slices) and appends a tiny `f32_to_bf16` cast (`3` graph nodes), which trades away that 1-launch edge on very tiny matrices (`20.5 µs` vs. `20.5 µs` on B300 `8×1024×16384`) while still shrinking workspace VRAM by up to `16×`.
3. **When to pick `mode="deterministic"` vs. `mode="tma_reduce"`:** Pick **`mode="deterministic"`** (the default) whenever you need 0-bit reproducible regression hashes, exact cross-card parity (`RTX 5070 Ti == B200 == B300`), or BF16 output where the 2-kernel deterministic path matches or beats the 3-node TMA-plus-cast path. Pick **`mode="tma_reduce"`** when accumulating directly into `float32` (zero workspace, fastest small-shape decode) or when workspace VRAM is tight (`1` slice instead of `split_k`).

### Exact Cloud Verification Receipt (`LEDGER_SM100.md`)

All **19 portable `sm_100f` cubins (`492.1 KiB`)** were compiled and statically linted locally on CPU at `$0.00`, dry-run offline on RTX 5070 Ti (`98` pure-Sleek tests + `60` `sleek.torch` tests passed before dispatch), and verified on bare Modal containers on the first try with zero retries:

| Modal Run | Target Silicon | Wall Time | Worker Time | Rate | Est. Cost | Verified Outcome |
|---|---|---:|---:|---:|---:|---|
| `R100-b200:splitk-sm_100f` | `1× NVIDIA B200` (`sm_100f`, `178.36 GiB`) | `34.77 s` | `8.78 s` | `$0.0021/s` | **`$0.0730`** | 4/4 `float64` & `CUDAGraph` checks · `cea14922...` · 10 shapes (`2.42×–6.03×`) |
| `R100-b300:splitk-sm_100f` | `1× NVIDIA B300` (`sm_100f` on `sm_103`, `267.7 GiB`) | `16.42 s` | `8.61 s` | `$0.0025/s` | **`$0.0410`** | 4/4 checks · bit-exact `cea14922...` parity · 10 shapes (`2.44×–6.46×`, `3,297 GB/s`) |
| **Total Round 100 Spend** | **B200 + B300 (1st-try pass, 0 retries)** | **`51.19 s`** | **`17.39 s`** | — | **`$0.1140`** | **19 offline cubins (`492.1 KiB`) · `0` PyTorch imports · `0 B` spills** |

### Reproduce Locally (`$0.00`)

Run standalone zero-PyTorch `sleek.splitk` on any Blackwell GPU (RTX 50-series, B200, or B300):

```python
import numpy as np
import sleek
from sleek.splitk import (
    SplitKWorkspace,
    choose_split_k,
    splitk_bf16_gemm,
)

M, N, K = 8, 1024, 16384
rng = np.random.default_rng(0)
sk = choose_split_k(M, N, K, precision="bf16")  # 16 on RTX 5070 Ti, B200, and B300
ws = SplitKWorkspace.allocate(M, N, sk)

a = sleek.from_numpy(rng.standard_normal((M, K)).astype(np.float32)).to("cuda", dtype=sleek.bfloat16)
b = sleek.from_numpy(rng.standard_normal((N, K)).astype(np.float32)).to("cuda", dtype=sleek.bfloat16)

# 1. 0-bit deterministic BF16 decode (3-way bit-exact RTX 5070 Ti == B200 == B300)
y_det = splitk_bf16_gemm(a, b, split_k=sk, mode="deterministic", workspace=ws)

# 2. Single-kernel 2-D hardware TMA reduce-store into FP32 (0 B workspace)
y_tma = splitk_bf16_gemm(a, b, split_k=sk, mode="tma_reduce", out_dtype="float32")
```

Or drop straight into PyTorch with `torch.compile(fullgraph=True, dynamic=True)` and `torch.cuda.graph(...)`:

```python
import torch
import sleek.torch as st

a = torch.randn(8, 16384, dtype=torch.bfloat16, device="cuda")
b = torch.randn(1024, 16384, dtype=torch.bfloat16, device="cuda")
ws = st.SplitKWorkspace.allocate(8, 1024, st.choose_split_k(8, 1024, 16384), ref=a)

fn = torch.compile(
    lambda x, w: st.splitk_bf16_gemm(x, w, split_k="auto", mode="deterministic"),
    fullgraph=True,
    dynamic=True,
)
out_compiled = fn(a, b)
out_eager_zero_alloc = st.splitk_bf16_gemm(a, b, split_k="auto", mode="deterministic", workspace=ws)
```

And to verify the `SLK-FENCE-001` static gate and all 19 zero-spill cubins on CPU at `$0.00`:

```bash
# Precompile all 19 portable sm_100f cubins + verify 4/4 unfenced TMA controls fail SLK-FENCE-001
SLEEK_DSL_BLOCK=torch python scripts/modal_r100_splitk.py --build-only

# Run the offline sm_120a dry-run + 98-test zero-PyTorch Split-K suite on a local Blackwell GPU
SLEEK_DSL_BLOCK=torch python scripts/modal_r100_splitk.py --local-dry-run
SLEEK_DSL_BLOCK=torch pytest tests/test_splitk.py -q
```
