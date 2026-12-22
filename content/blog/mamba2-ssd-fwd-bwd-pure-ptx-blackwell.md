---
title: "4,980 GB/s Decode and Zero-Atomic Training: Mamba-2 SSD in Pure Blackwell PTX"
slug: "mamba2-ssd-fwd-bwd-pure-ptx-blackwell"
date: 2026-12-22T09:40:00+01:00
draft: false
wave: 6
description: "Fifteen clean-room, zero-spill pure-PTX Blackwell kernels for Mamba-2 Structured State Space Duality — 15.21 M tok/s chunked prefill, 4,980 GB/s single-token recurrent decode, zero-atomic 9-gradient analytic backward with 32/32 SHA-256 digests 3-way bit-exact across RTX 5070 Ti, B200, and B300, and differentiable sleek.torch integration — verified on Modal for $0.29 total."
tags: ["blackwell", "mamba2", "ssm", "ssd", "ptx", "autograd", "pytorch", "modal", "rubin"]
---
**Standard attention pays a steep memory tax at long context: every new token appends another slice to a KV cache that grows linearly (`O(T)`) in sequence length. State Space Models such as Mamba-2 and hybrid SSM–Transformer architectures like Nemotron-H flip that equation, compressing the entire prefix into a fixed-size `O(1)` recurrent state — yet training and serving them at Blackwell speed normally forces you to pull in gigabytes of PyTorch, Triton, or opaque CUDA extensions that break under `torch.compile` or drift non-deterministically across GPU generations.**

Sleek's new Layer-3 `sleek.ssm` package solves both halves of the stack in **15 clean-room, zero-spill pure-{{< term "ptx" >}} Blackwell kernels** — 6 forward and decode kernels plus 9 zero-atomic analytic backward kernels — with zero PyTorch imports anywhere in the core (`SLEEK_DSL_BLOCK=torch` clean) and drop-in differentiable `sleek.torch` custom ops on top. Every cubin compiles locally on CPU with **`0 B` local-memory stack spills** and passes `sleek-ptx fence_lint` across {{< term "sm_120a" >}}, {{< term "sm_100f" >}}, {{< term "sm_103f" >}}, and compile-only Vera Rubin {{< term "sm_107f" >}}.

Dispatched air-gapped (`SLEEK_PTX_OFFLINE=1`, zero remote compilation) across desktop **RTX 5070 Ti**, cloud **NVIDIA B200**, and cloud **NVIDIA B300**, the stack hits **`15.21 M tok/s`** chunked prefill, **`4,980 GB/s`** single-token recurrent decode (**`6.60×`** vs. RTX 5070 Ti), **`5.167 ms`** full 19-node `CUDAGraph` `fwd + bwd` training (**`3.17 M tok/s`**), and **32/32 SHA-256 digests 3-way bit-exact across all three cards** — verified in two first-try Modal passes (`0` retries) for **`$0.29`** combined:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">4,980 GB/s</div>
    <div class="metric-label">Recurrent decode BW (B300, <code>B=128</code>)<br><code>108.5 &mu;s</code> &middot; <code>6.60&times;</code> vs. RTX 5070 Ti (<code>755 GB/s</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">15.21 M/s</div>
    <div class="metric-label">Mamba-2 2.7B prefill on B300 (<code>1.077 ms</code>)<br>Full <code>fwd + bwd</code>: <code>5.167 ms</code> (<code>3.17 M tok/s</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">32 / 32</div>
    <div class="metric-label">SHA-256 digests 3-way bit-exact<br>RTX 5070 Ti == B200 == B300 &middot; <code>0</code> atomics</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.29</div>
    <div class="metric-label">Combined B200 + B300 cloud receipt<br><code>$0.1106</code> R99 + <code>$0.1786</code> R101 &middot; <code>0</code> retries</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The five acts</strong> &mdash; plain-English SSD mechanics, live three-card Blackwell numbers, zero-atomic backward verification, and a real PyTorch <code>CUDAGraph</code> bug caught in audit:</p>
  <ol>
    <li><a href="#act1-two-faces-of-ssd">Act 1 &middot; The two faces of Mamba-2 SSD: chunked Tensor Cores vs. <code>O(1)</code> recurrent decode</a></li>
    <li><a href="#act2-prefill-and-decode">Act 2 &middot; Prefill and <code>4,980 GB/s</code> recurrent decode across three Blackwell cards</a></li>
    <li><a href="#act3-zero-atomic-backward">Act 3 &middot; Nine exact gradients, zero atomics, and 27/27 three-way bit-exactness</a></li>
    <li><a href="#act4-pytorch-cudagraph-trap">Act 4 &middot; Drop-in differentiable <code>sleek.torch</code> and the hidden <code>CUDAGraph</code> stream-0 trap</a></li>
    <li><a href="#act5-tradeoffs-receipt-repro">Act 5 &middot; Honest trade-offs, the exact <code>$0.29</code> Modal receipt, and local <code>$0.00</code> reproduction</a></li>
  </ol>
</nav>

---

## Act 1: The Two Faces of Mamba-2 SSD — Chunked Tensor Cores vs. `O(1)` Recurrent Decode {#act1-two-faces-of-ssd}

{{< primer tone="slate" label="Concept · How Structured State Space Duality turns a recurrence into matrix multiplies" >}}
A selective State Space Model updates a compact hidden matrix `h_t` of shape `(H, P, N)` at every token: `h_t = exp(dt_t · A) · h_{t-1} + dt_t · x_t ⊗ B_t`, and reads out `y_t = h_t · C_t + D · x_t` (optionally gated by `SiLU(z_t)`). Running that recurrence step by step is ideal during **single-token decode**: the GPU simply streams the fixed `(H, P, N)` state through registers once per generated token, regardless of whether the prompt was 2,000 or 200,000 tokens long.

During **prefill and training**, however, stepping sequentially across `T = 4,096` tokens would leave Blackwell's Tensor Cores idle. {{< term "ssd" >}} (**Structured State Space Duality**) resolves the tension mathematically: chop the sequence into chunks of `Q = 32` or `Q = 64` tokens. Within each chunk, the causal recurrence is identical to a masked matrix product driven by Blackwell's `mma.sync.m16n8k16` Tensor Cores, whilst only one tiny state summary per chunk crosses chunk boundaries.
{{< /primer >}}

`sleek.ssm` exposes both faces through one mathematically unified, zero-PyTorch Layer-3 engine (importing only Layers 0–2 of the [Sleek Runtime](/docs/runtime/)):

1. **Chunked Prefill (`mamba2_ssd_chunk_scan`, 5 kernels in a 5-node `CUDAGraph`):**
   - **Stage 1 (`ssd_chunk_cumsum_ptx`):** Applies optional `dt_bias`, overflow-free `dt_softplus`, and `dt_limit` clamping, then computes the per-chunk cumulative log-decay `dA_cumsum` in FP32 with exact padding for arbitrary non-multiple sequence lengths `T ≥ 1`.
   - **Stage 2 (`ssd_chunk_state_ptx`):** Uses Blackwell {{< term "mma.sync" >}} (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) to contract decayed `B` and `x` tokens inside each chunk into local chunk-end states.
   - **Stage 3 (`ssd_state_passing_ptx`):** Chains chunk boundaries sequentially in FP32 with `v4.f32` software pipelining, producing every chunk's entering state plus optional `final_states` in one shape-polymorphic kernel.
   - **Stage 4a (`ssd_chunk_cb_ptx`):** Computes the shared-across-group (`H % G == 0`) causal Gram matrix `CB = C @ Bᵀ` via `mma.sync`, skipping upper-right causal tiles above the diagonal (`3` tiles for `Q = 64`, `1` tile for `Q = 32`).
   - **Stage 4b (`ssd_chunk_scan_output_ptx`):** Fuses the inter-chunk `C · h_prev` projection, intra-chunk causal `L ⊙ CB · x` Tensor Core contraction, optional skip parameter `D`, and optional `SiLU(z)` output gate into BF16 `out`.
2. **Single-Token Recurrent Decode (`mamba2_ssd_step`, 1 kernel, `0 B` shared memory):**
   - Collapses the entire recurrence into one zero-SMEM streaming kernel (`ssd_step_ptx`) that updates FP32 `state: [B, H, P, N]` in place and writes BF16 `out: [B, H, P]`. With pre-allocated `out`, capture and replay allocate `0 B`.

Pre-allocating `SSDWorkspace` (holding the four FP32 scratch buffers `dt_eff`, `dA_cumsum`, `chunk_states`, and `cb`) turns `mamba2_ssd_chunk_scan` into a strict **zero-allocation, zero-host-sync** 5-node `CUDAGraph`. Both entry points support `chunk_size ∈ {32, 64}`, head dimensions `P ∈ {32, 64, 128}`, state sizes `N ∈ {16, 32, 64, 128}`, arbitrary `T ≥ 1`, grouped-query SSM heads `H % G == 0`, FP32 or BF16 `dt`/`D`/`dt_bias`, and zero-copy interop for both `sleek.Tensor` and `torch.Tensor`.

---

## Act 2: Prefill and `4,980 GB/s` Recurrent Decode Across Three Blackwell Cards {#act2-prefill-and-decode}

Every forward and decode benchmark was timed with L2-flushed `sleek.cuda.time_graph` (`flush_l2_mb=128` on data-centre cards) using a single air-gapped portable `sm_100f` bundle of **48 cubins (`878.2 KiB`)** compiled locally on CPU at `$0.00` (`0 B` spills, `fence_lint` clean) and executed offline on both B200 and B300 with zero recompilation:

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">Mamba-2 SSD Prefill Throughput &amp; Recurrent Decode Bandwidth Across Three Blackwell GPUs</div>
    <div class="visual-scale-note">Higher is better &middot; L2-flushed CUDAGraph median &middot; 0 B spills &middot; zero PyTorch</div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head"><div class="gpu-card-title">RTX 5070 Ti</div><div class="gpu-card-meta">sm_120a &middot; 896 GB/s GDDR7</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Chunked Prefill (M tok/s)</span><span class="mini-pair-gain">1.00&times; base</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:28.9%"></div></div><span class="bar-val">4.41 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:27.4%"></div></div><span class="bar-val">4.19 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:26.8%"></div></div><span class="bar-val">4.09 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:28.3%"></div></div><span class="bar-val">4.32 M/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Recurrent Decode (GB/s)</span><span class="mini-pair-gain">84% GDDR7</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">Step B=16</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:14.7%"></div></div><span class="bar-val">733 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Step B=64</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:15.1%"></div></div><span class="bar-val">753 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Step B=128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:15.2%"></div></div><span class="bar-val">755 GB/s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 178 GiB HBM3e</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Chunked Prefill (M tok/s)</span><span class="mini-pair-gain">3.34&ndash;3.42&times;</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:96.5%"></div></div><span class="bar-val bar-val-ok">14.73 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:93.7%"></div></div><span class="bar-val bar-val-ok">14.31 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:89.8%"></div></div><span class="bar-val bar-val-ok">13.72 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:96.9%"></div></div><span class="bar-val bar-val-ok">14.79 M/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Recurrent Decode (GB/s)</span><span class="mini-pair-gain">up to 6.47&times;</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=16</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:60.2%"></div></div><span class="bar-val bar-val-ok">3,000 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=64</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:91.3%"></div></div><span class="bar-val bar-val-ok">4,549 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:98.1%"></div></div><span class="bar-val bar-val-ok">4,887 GB/s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f &middot; 268 GiB HBM3e</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Chunked Prefill (M tok/s)</span><span class="mini-pair-gain">3.43&ndash;3.53&times;</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:99.6%"></div></div><span class="bar-val bar-val-ok">15.21 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:96.7%"></div></div><span class="bar-val bar-val-ok">14.76 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:91.9%"></div></div><span class="bar-val bar-val-ok">14.04 M/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">15.27 M/s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Recurrent Decode (GB/s)</span><span class="mini-pair-gain">up to 6.60&times;</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=16</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:66.2%"></div></div><span class="bar-val bar-val-ok">3,299 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=64</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:91.4%"></div></div><span class="bar-val bar-val-ok">4,553 GB/s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Step B=128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">4,980 GB/s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

The full latency, throughput, and bandwidth table confirms how cleanly both faces scale from desktop GDDR7 to dual-die data-centre HBM3e (live records are also tracked on our [Benchmarks](/benchmarks/) scoreboard):

| Benchmark<br><span class="th-unit">L2-flushed `cuda.time_graph` · 0 B spills</span> | RTX 5070 Ti<br><span class="th-unit">`sm_120a`</span> | NVIDIA B200<br><span class="th-unit">`sm_100f`</span> | NVIDIA B300<br><span class="th-unit">`sm_100f` portable</span> | B300 Speedup |
|---|---:|---:|---:|---:|
| **Mamba-2 2.7B Prefill** (`4×4096×64×64, G=1, N=128`) | `3.719 ms` (`4.41 M tok/s`) | `1.112 ms` (`14.73 M tok/s`) | **`1.077 ms` (`15.21 M tok/s`)** | **`3.45×`** |
| **Nemotron-H Prefill** (`4×4096×64×64, G=8, N=128`) | `3.912 ms` (`4.19 M tok/s`) | `1.145 ms` (`14.31 M tok/s`) | **`1.110 ms` (`14.76 M tok/s`)** | **`3.52×`** |
| **Long-Context 8K Prefill** (`2×8192×64×64, G=8, N=128`) | `4.007 ms` (`4.09 M tok/s`) | `1.194 ms` (`13.72 M tok/s`) | **`1.167 ms` (`14.04 M tok/s`)** | **`3.43×`** |
| **Wide-Head `P=128` Prefill** (`4×4096×32×128, G=4, N=128`) | `3.793 ms` (`4.32 M tok/s`) | `1.108 ms` (`14.79 M tok/s`) | **`1.073 ms` (`15.27 M tok/s`)** | **`3.53×`** |
| **Recurrent Decode `B=16`** (`H=64, G=8, P=64, N=128`) | `92.2 µs` (`733 GB/s`) | `22.5 µs` (`3,000 GB/s`) | **`20.5 µs` (`3,299 GB/s`)** | **`4.50×`** |
| **Recurrent Decode `B=64`** (`H=64, G=8, P=64, N=128`) | `358.9 µs` (`753 GB/s`) | `59.4 µs` (`4,549 GB/s`) | **`59.4 µs` (`4,553 GB/s`)** | **`6.05×`** |
| **Recurrent Decode `B=128`** (`H=64, G=8, P=64, N=128`) | `716.0 µs` (`755 GB/s`) | `110.6 µs` (`4,887 GB/s`) | **`108.5 µs` (`4,980 GB/s`)** | **`6.60×`** |

At `B=1` (a single `4.22 MB` state read-modify-write), both B200 and B300 sit at the `10.24 µs` (`412.5 GB/s`) kernel-launch and cold-HBM latency floor. By `B=16` (`67.6 MB` traffic), B300 already hits `3,299 GB/s`; by `B=128` (`540.6 MB` state read-modify-write per token), `ssd_step_ptx` sustains **`4,980 GB/s`** (`4,887 GB/s` on B200) — `6.60×` the RTX 5070 Ti's `755 GB/s` GDDR7 ceiling — with `0 B` dynamic allocations inside a 1-node `CUDAGraph`.

**Forward and decode verification:** Across every test shape — including prime non-multiple lengths `T=197`, `T=193`, `T=71`, and `T=67` — `mamba2_ssd_chunk_scan` matches our independent unchunked pure-NumPy `float64` recurrence oracle (`mamba2_ssd_reference_f64`) to `out_rel_l2 = 0.0020–0.0023` and `final_state_rel_l2 = 0.0016–0.0018`, sequential `mamba2_ssd_step` matches `mamba2_ssd_chunk_scan` to `0.00219` (and matches the `float64` oracle state to `0.000000` rounded to six decimal places!), and **5/5 SHA-256 output and state digests are 3-way bit-exact** across RTX 5070 Ti, B200, and B300 (`combined_sha256 = a646136a2ed0c07b...`).

---

## Act 3: Nine Exact Gradients, Zero Atomics, and 27/27 Three-Way Bit-Exactness {#act3-zero-atomic-backward}

{{< primer tone="sage" label="Concept · Why zero global atomics matter for bit-exact training" >}}
Most GPU backward passes accumulate parameter gradients like `dA`, `dD`, `ddt_bias`, or grouped `dB`/`dC` by letting thousands of thread blocks fire `atomicAdd` into the same global memory address. Because thread-block completion order depends on SM count, clock jitter, and memory-controller scheduling, floating-point non-associativity turns those atomics into silent non-determinism: the exact same training step produces different bits on two consecutive runs, and certainly across different GPU models.

`sleek.ssm`'s 9-kernel backward pass eliminates **every single global float atomic**. Every reduction is factorised into disjoint per-tile or per-chunk partial buffers written by exactly one CTA, followed by a deterministic fixed-order reduction — guaranteeing 0-bit determinism both run-to-run and across RTX 5070 Ti, B200, and B300.
{{< /primer >}}

The backward engine (`python/sleek/ssm/_bwd.py`) computes all **9 exact analytic gradients** — `dx`, `ddt`, `dA`, `dB`, `dC`, `dD`, `dz`, `ddt_bias`, and `dinitial_states` (including downstream `dfinal_states` for sequence-chunked or truncated BPTT training) — in 9 pure-PTX kernels with zero atomics:

- **Stage B0 (`ssd_bwd_z_gate_ptx`):** Recomputes pre-gate `y_pre` when `z` is active and fuses `dy_pre = dout · SiLU(z)` and `dz = dout · y_pre · dSiLU(z)` in one coalesced BF16x2 pass.
- **Stage B1 (`ssd_bwd_dh_local_ptx`) & Stage B2 (`ssd_bwd_state_passing_ptx`):** Contracts local chunk state gradients via `mma.sync`, then sweeps backward across chunk boundaries in FP32 to emit `dstates`, optional `dinitial_states`, and disjoint per-block `ddA_sp_partials`.
- **Stage B3 (`ssd_bwd_dcb_ptx`) & Stage B4 (`ssd_bwd_dx_ptx`):** Computes group-summed `dCB` plus disjoint per-tile intra-chunk `ddA`/`ddt` partials, and fuses `dx` with deterministic per-tile `dD_partials`.
- **Stage B5a (`ssd_bwd_dc_ptx`) & Stage B5b (`ssd_bwd_db_ptx`):** Accumulates grouped `dC` and `dB` deterministically across each head group `H // G` in ascending head order whilst emitting disjoint `ddA_inter_partials` and `ddt_state_partials`.
- **Stage B6a (`ssd_bwd_ddt_dA_ptx`) & Stage B6b (`ssd_bwd_reduce_head_ptx`):** Performs the exact reverse suffix-sum over `dA_cumsum` gradients (handling arbitrary non-multiple tail lengths `T` cleanly), applies the PyTorch-exact `dt_limit` clamp subgradient and `softplus` derivative to write `ddt`, and finishes with a single deterministic per-head CTA reduction (`emit_cta_reduce_sum_256`) for `dA[H]`, `ddt_bias[H]`, and `dD[H]`.

*(If you want hardware atomic speed for non-deterministic Split-K inference GEMMs instead, see our companion post on [deterministic Split-K vs. 2-D TMA reduce-store](/blog/blackwell-splitk-tma-reduce-store/).)*

### Mathematical Proof, Static Compile Matrix & Three-Card Bit-Exactness

1. **Central finite-difference proof (`float64` oracle):** Our independent unchunked reverse-mode NumPy oracle (`mamba2_ssd_bwd_reference_f64`) matches central finite differences (`eps = 1e-6`) across all 9 gradients — with `dt_softplus=True`, active `dt_limit`, `D`, `z`, `initial_states`, and `dfinal_states` at non-multiple `T = 1, 17, 67` — to **`8.96e-11`–`4.87e-9`** relative L2 error.
2. **GPU accuracy vs. `float64` oracle:** Across all three verification shapes (`P=64/N=128/T=197` FP32 `dt`, `P=128/N=128/T=193` wide head, and `Q=32/P=32/N=16/T=71` BF16 `dt`/`D`/`dt_bias`), all 9 gradients stay within **`max rel_l2 = 0.0030–0.0046`** (`0.003045`, `0.004591`, `0.003653`), with zero NaNs and `0 B` replay allocations across 14-node backward `CUDAGraph` captures (verified on mutated-input second replays).
3. **27/27 individual gradient SHA-256 digests 3-way bit-exact:** Every one of the 9 gradients across all 3 test configurations hashes identically on RTX 5070 Ti (`sm_120a`), B200 (`sm_100f`), and B300 (`sm_100f`), giving `combined_sha256 = 3c82b28108d8af44...` (pairing with Round 99's `5/5` forward/decode digests `a646136a2ed0c07b...` for **32/32 three-way bit-exact digests** — the same content-keyed discipline behind our {{< term "schema-3" >}} verification records).
4. **`0 B` spills across four architectures:** All **38 backward kernel variants × 4 targets = 152 backward cubins** (plus the forward compile matrix and our 48-cubin R99 / 33-cubin `682.7 KiB` R101 portable `sm_100f` offline bundles) compile with **`0 B` stack spills** and clean `fence_lint` on `sm_120a`, `sm_100f`, `sm_103f`, and compile-only Vera Rubin `sm_107f` (PTX 9.5).

### Full 19-Node `CUDAGraph` Training (`fwd + bwd`) Across Three Blackwell Cards

<div class="bench-panel bench-panel-wide">
  <div class="visual-block-head">
    <div class="bench-block-title">Full Mamba-2 SSD Training Step (19-Node <code>fwd + bwd</code> CUDAGraph, Lower Is Better)</div>
    <div class="visual-scale-note">Milliseconds per step &middot; L2-flushed &middot; 0 B replay allocs &middot; zero atomics</div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head"><div class="gpu-card-title">RTX 5070 Ti</div><div class="gpu-card-meta">sm_120a &middot; 0.91&ndash;0.97 M tok/s</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Full fwd + bwd (ms)</span><span class="mini-pair-gain">1.00&times; base</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:93.6%"></div></div><span class="bar-val">16.94 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:97.7%"></div></div><span class="bar-val">17.68 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">18.10 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:94.6%"></div></div><span class="bar-val">17.12 ms</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 2.93&ndash;3.06 M tok/s</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Full fwd + bwd (ms)</span><span class="mini-pair-gain">3.17&ndash;3.25&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:29.5%"></div></div><span class="bar-val bar-val-ok">5.35 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:30.1%"></div></div><span class="bar-val bar-val-ok">5.45 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:30.9%"></div></div><span class="bar-val bar-val-ok">5.59 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:29.6%"></div></div><span class="bar-val bar-val-ok">5.36 ms</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; 3.04&ndash;3.17 M tok/s</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Full fwd + bwd (ms)</span><span class="mini-pair-gain">3.28&ndash;3.35&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">2.7B G=1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:28.5%"></div></div><span class="bar-val bar-val-ok">5.17 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NemH G=8</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:29.1%"></div></div><span class="bar-val bar-val-ok">5.27 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">8K ctx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:29.8%"></div></div><span class="bar-val bar-val-ok">5.40 ms</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Wide P128</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:28.6%"></div></div><span class="bar-val bar-val-ok">5.18 ms</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

| Training Shape<br><span class="th-unit">19-node `fwd + bwd` CUDAGraph · L2-flushed</span> | RTX 5070 Ti<br><span class="th-unit">`sm_120a`</span> | NVIDIA B200<br><span class="th-unit">`sm_100f`</span> | NVIDIA B300<br><span class="th-unit">`sm_100f` portable</span> | B300 `bwd/fwd` & Speedup |
|---|---:|---:|---:|---:|
| **Mamba-2 2.7B** (`4×4096×64×64, G=1, N=128`) | `16.94 ms` (`0.97 M tok/s`) | `5.348 ms` (`3.06 M tok/s`) | **`5.167 ms` (`3.17 M tok/s`)** | `3.55×` · **`3.28×`** |
| **Nemotron-H 8-grp** (`4×4096×64×64, G=8, N=128`) | `17.68 ms` (`0.93 M tok/s`) | `5.446 ms` (`3.01 M tok/s`) | **`5.271 ms` (`3.11 M tok/s`)** | `3.51×` · **`3.35×`** |
| **Long-Context 8K** (`2×8192×64×64, G=8, N=128`) | `18.10 ms` (`0.91 M tok/s`) | `5.587 ms` (`2.93 M tok/s`) | **`5.396 ms` (`3.04 M tok/s`)** | `3.47×` · **`3.35×`** |
| **Wide-Head `P=128`** (`4×4096×32×128, G=4, N=128`) | `17.12 ms` (`0.96 M tok/s`) | `5.355 ms` (`3.06 M tok/s`) | **`5.175 ms` (`3.17 M tok/s`)** | `3.51×` · **`3.31×`** |

Notice how flat the scaling stays as context doubles from `4K` to `8K` at constant token budget (`16,384` tokens/step): B300 moves only from `5.271 ms` to `5.396 ms` (`+2.4%`), because inter-chunk state passing is linear in chunk count rather than quadratic in sequence length — a sharp contrast to standard attention and a natural partner to our zero-PyTorch [DeepSeek-V3 block training stack](/blog/deepseek-v3-block-zero-pytorch-blackwell/) and [static-slab autograd guide](/docs/guides/autograd/).

---

## Act 4: Drop-In Differentiable `sleek.torch` and the Hidden `CUDAGraph` Stream-0 Trap {#act4-pytorch-cudagraph-trap}

If your training loop already lives in PyTorch, Layer-6 `sleek.torch` registers `@torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_bwd", mutates_args=())`, full `register_fake` meta inference, and real `register_autograd` on both `sleek::mamba2_ssd_chunk_scan` and `sleek::mamba2_ssd_chunk_scan_states`:

- Standard `loss.backward()` flows cleanly through all 9 inputs, including `final_states`-only losses where `dout` is `None` and automatic gradient casting for BF16 `D` and `dt_bias`.
- Both forward and backward trace cleanly through `torch.compile(fullgraph=True, dynamic=True)` with **`0` graph breaks** (requiring an explicit `if not torch.compiler.is_compiling():` guard inside `_validate_ssm_dt_limit` so symbolic `SymFloat` bounds never trigger eager `math.isnan` checks).
- In-place `sleek.torch.mamba2_ssd_step` keeps its pre-mutation `@torch.library.impl(..., "Autograd")` guard so calling it with `requires_grad=True` fails loudly *before* mutating `state`.

{{< primer tone="clay" label="Audit War Story · The hidden DLPack stream-0 trap inside torch.cuda.graph(...)" >}}
Before spending a single cent on cloud silicon, we ran independent adversarial audits across both `sleek.ssm` and `sleek.torch` — catching and fixing **33 issues** (`19/19` in Round 99 + `14/14` in Round 101) before dispatch. The sneakiest bug sat at the boundary between {{< term "dlpack" >}} and PyTorch CUDA Graph capture.

When a caller passed a `sleek.Tensor`-backed `SSDWorkspace` or `SSDBwdWorkspace` into `sleek.torch.mamba2_ssd_chunk_scan(_bwd)` inside `with torch.cuda.graph(g):`, our initial wrapper converted the workspace buffers via `torch.from_dlpack(buf)` to validate them. Under the DLPack specification, calling `torch.from_dlpack` without opting out of stream synchronisation emits a cross-stream event barrier against **legacy CUDA stream 0**. Inside a private capture stream, synchronising against stream 0 is illegal — causing `torch.cuda.graph(...)` capture to fail immediately!
{{< /primer >}}

The fix required two clean surgical changes in `python/sleek/torch/_primitives.py`:

1. **Validate `sleek.Tensor` workspaces directly without `torch.from_dlpack`:** `_validate_ssd_workspace` and `_validate_ssd_bwd_workspace` inspect `.device`, `.dtype`, `.shape`, `.is_contiguous()`, alignment, `_ro` writability, and pairwise byte-range overlap straight on the `sleek.Tensor` handles, then launch Sleek's pure-PTX kernels directly onto PyTorch's active capture stream (`_resolve_torch_stream(x)`).
2. **Return workspace-backed gradients via `_NoSyncDLPackProxy(stream=-1)`:** Because Sleek's backward kernels just wrote `bwd_workspace.dx`, `ddt`, `dA`, etc. onto PyTorch's *exact active CUDA stream*, no cross-stream barrier is needed. Wrapping each returned `sleek.Tensor` in a five-line `_NoSyncDLPackProxy` that forwards `__dlpack__(stream=-1)` hands PyTorch zero-copy `torch.Tensor` views with zero stream-0 synchronisation — unlocking `0 B` dynamic allocation and bit-exact mutated-input `torch.cuda.CUDAGraph` replay across all 9 gradients.

Several other subtle edge cases surfaced and were locked down with regression tests during the same audit rounds:

- **64-bit `b*T + t` addressing:** Replaced all 19 32-bit `mad.lo.u32` token-offset sites across `_fwd.py` and `_bwd.py` with 64-bit `mul.wide.u32` + `add.u64` + `mul.lo.u64` (plus `_MAX_SEQ_LEN = (1 << 31) - 64`), preventing silent 32-bit wrap-around on huge batch × context tensors.
- **`z = ±inf` `SiLU` and `dSiLU` safety:** Naive `z * sigmoid(z)` produces `-inf * 0 = NaN` at `z = -inf`, and naive `z * (1 - sigmoid(z))` produces `+inf * 0 = NaN` at `z = +inf`. Evaluating `exp(-|z|)` via `abs.f32`, selecting `0.0` at `z = -inf`, and clamping `z` in `dsilu` with `max.NaN`/`min.NaN` keeps `±inf` finite whilst propagating real `NaN`s untouched.
- **NaN-preserving `softplus`, `dt_limit`, and causal masking:** Using unordered `setp.gtu.f32` in `_emit_softplus_f32`, `max.NaN`/`min.NaN` in `dt_limit`, and a `selp` guard in `ssd_bwd_dcb_ptx` ensures `NaN`s are never silently swallowed into clamp bounds or leaked across the causal diagonal via `0.0 * NaN`.
- **2-byte alignment and spoofed-workspace guards:** Autograd backward automatically clones contiguous 2-byte-aligned BF16 `dout` slices before 4-byte-vectorised PTX loads, and `torch.compile` / `FakeTensorMode` validates actual underlying `.shape`, `.dtype`, and `_ro` flags rather than trusting mutable Python metadata attributes.

---

## Act 5: Honest Trade-Offs, Exact `$0.29` Modal Receipt, and Local `$0.00` Reproduction {#act5-tradeoffs-receipt-repro}

### Honest Trade-Offs

- **`mma.sync` portability today vs. 2-CTA `tcgen05` upside tomorrow:** All four chunked Tensor Core contractions (`chunk_state`, `chunk_cb`, `chunk_scan_output`, and their backward counterparts) currently emit warp-level `mma.sync.aligned.m16n8k16`. That buys single-binary `sm_100f` portability and 32/32 bit-exact parity from RTX 5070 Ti through B300 (`36–39` effective TFLOPS forward, `30–32` executed TFLOPS backward), whilst leaving significant headroom on B200 and B300 from migrating the `Q=64, N=128` GEMM stages to 2-CTA {{< term "tcgen05" >}} pipelines in a future pass.
- **Compile-only Vera Rubin (`sm_107f`) readiness:** Every forward and backward PTX emitter already switches automatically to PTX 9.5 for `sm_107f` and passes `ptxas 13.5` with `0 B` spills and clean `fence_lint` (covered alongside our formal concurrency synthesis work in [Peled-POR Schedule Synthesis and Rubin `sm_107f`](/blog/peled-por-schedule-synthesis-and-rubin-sm107f/)). Because live Rubin silicon is not yet in our cloud lab, `sm_107f` claims are strictly compile-time verification only.
- **First-order autograd only (no double-backward yet):** Calling `.backward()` on gradients computed with `create_graph=True` raises an explicit `NotImplementedError` rather than returning wrong or detached higher-order gradients, and in-place `mamba2_ssd_step` refuses autograd before modifying `state`.
- **Explicit workspace VRAM for `0 B` graph capture:** Pre-allocating `SSDWorkspace` (`524–552 MiB` at `4×4096×64×64, N=128`) and `SSDBwdWorkspace` (`1,071–1,155 MiB`) is what makes `CUDAGraph` replay allocate `0 B`; if VRAM is tighter than launch overhead, omit the workspaces in eager mode and let Sleek allocate per call.

### Exact Cloud Verification Receipt (`LEDGER_SM100.md`)

Every cubin was precompiled locally on CPU at `$0.00` (`0 B` spills verified before dispatch) and run inside bare `nvidia/cuda:13.5.1-base-ubuntu24.04` containers (`SLEEK_PTX_OFFLINE=1`, `SLEEK_DSL_BLOCK=torch`) with **zero retries**:

| Modal Run | Target Silicon | Wall Time | Rate | Est. Cost | What Was Verified |
|---|---|---:|---:|---:|---|
| `R99-b200:mamba2-ssd-sm100f` | `1× NVIDIA B200` (`sm_100f`) | `33.68 s` | `$0.0021/s` | **`$0.0707`** | `48` offline cubins (`878.2 KiB`), 5/5 digests, prefill & `4,887 GB/s` decode |
| `R99-b300:mamba2-ssd-sm100f` | `1× NVIDIA B300` (`sm_100f`) | `15.97 s` | `$0.0025/s` | **`$0.0399`** | Same `48` cubins (zero recompile), 3-way 5/5 parity, `15.21 M tok/s` & `4,980 GB/s` |
| *Round 99 Subtotal (Fwd + Decode)* | *B200 + B300* | *`49.65 s`* | *—* | ***`$0.1106`*** | *1st-try pass · 0 retries* |
| `R101-b200:ssm-bwd-sm_100f` | `1× NVIDIA B200` (`sm_100f`) | `50.61 s` | `$0.0021/s` | **`$0.1063`** | `33` offline cubins (`682.7 KiB`), 27/27 grad digests, `5.348 ms` `fwd + bwd` |
| `R101-b300:ssm-bwd-sm_100f` | `1× NVIDIA B300` (`sm_100f`) | `28.94 s` | `$0.0025/s` | **`$0.0723`** | Same `33` cubins (zero recompile), 3-way 27/27 parity, `5.167 ms` `fwd + bwd` |
| *Round 101 Subtotal (Analytic Bwd)* | *B200 + B300* | *`79.55 s`* | *—* | ***`$0.1786`*** | *1st-try pass · 0 retries* |
| **Combined Cloud Spend (R99 + R101)** | **B200 + B300** | **`129.20 s`** | **—** | **`$0.2892`** | **32/32 3-way bit-exact digests · 0 PyTorch imports · 0 remote compiles** |

### Reproduce Locally (`$0.00`)

#### 1. Zero-PyTorch `sleek.ssm` (prefill, zero-atomic backward, and recurrent decode)

```python
# Run with: SLEEK_DSL_BLOCK=torch python ssm_demo.py
import numpy as np
import sleek
from sleek.ssm import (
    SSDBwdWorkspace,
    SSDWorkspace,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_chunk_scan_bwd,
    mamba2_ssd_step,
)

B, T, H, G, P, N, Q = 2, 197, 8, 2, 64, 128, 64
rng = np.random.default_rng(0)

def bf16_cuda(shape):
    f32 = (rng.standard_normal(shape) * 0.3).astype(np.float32)
    u16 = (f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16)

x, B_ssm, C_ssm, z = bf16_cuda((B, T, H, P)), bf16_cuda((B, T, G, N)), bf16_cuda((B, T, G, N)), bf16_cuda((B, T, H, P))
dt = sleek.from_numpy(rng.uniform(-2.0, 1.5, (B, T, H)).astype(np.float32)).to("cuda")
A = sleek.from_numpy((-rng.uniform(0.1, 1.2, (H,))).astype(np.float32)).to("cuda")
D = sleek.from_numpy(rng.uniform(-0.5, 1.0, (H,)).astype(np.float32)).to("cuda")
dt_bias = sleek.from_numpy(rng.uniform(-0.5, 0.5, (H,)).astype(np.float32)).to("cuda")
init = sleek.zeros((B, H, P, N), dtype=sleek.float32, device="cuda")

# Pre-allocate static workspaces (0 dynamic allocations during CUDAGraph capture)
ws = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q)
bws = SSDBwdWorkspace.allocate(B, T, H, G, P, N, has_D=True, has_z=True, chunk_size=Q, dt_dtype="float32")

y, final_state = mamba2_ssd_chunk_scan(
    x, dt, A, B_ssm, C_ssm, chunk_size=Q, D=D, z=z, dt_bias=dt_bias,
    dt_softplus=True, initial_states=init, return_final_states=True, workspace=ws,
)
grads = mamba2_ssd_chunk_scan_bwd(
    bf16_cuda((B, T, H, P)), x, dt, A, B_ssm, C_ssm, chunk_size=Q,
    D=D, z=z, dt_bias=dt_bias, dt_softplus=True, initial_states=init,
    workspace=ws, bwd_workspace=bws,
)
# Switch seamlessly to O(1) in-place recurrent decode using final_state
y_next = mamba2_ssd_step(
    bf16_cuda((B, H, P)), sleek.full((B, H), 0.1, dtype=sleek.float32, device="cuda"),
    A, bf16_cuda((B, G, N)), bf16_cuda((B, G, N)), final_state,
    D=D, z=bf16_cuda((B, H, P)), dt_bias=dt_bias, dt_softplus=True,
)
sleek.cuda.synchronize()
print("prefill:", y.shape, "grads:", sorted(grads), "decode:", y_next.shape)
```

#### 2. Drop-In Differentiable PyTorch (`sleek.torch` + `loss.backward()` + `torch.compile`)

```python
import torch
import sleek.torch as st

B, T, H, G, P, N = 2, 197, 8, 2, 64, 128
x = torch.randn(B, T, H, P, device="cuda", dtype=torch.bfloat16, requires_grad=True)
dt = torch.randn(B, T, H, device="cuda", dtype=torch.float32, requires_grad=True)
A = (-torch.rand(H, device="cuda", dtype=torch.float32) - 0.1).detach().requires_grad_(True)
B_ssm = torch.randn(B, T, G, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
C_ssm = torch.randn(B, T, G, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
D = torch.randn(H, device="cuda", dtype=torch.float32, requires_grad=True)
z = torch.randn(B, T, H, P, device="cuda", dtype=torch.bfloat16, requires_grad=True)

@torch.compile(fullgraph=True, dynamic=True)
def ssd_layer(x, dt, A, B_ssm, C_ssm, D, z):
    return st.mamba2_ssd_chunk_scan(
        x, dt, A, B_ssm, C_ssm, chunk_size=64, D=D, z=z,
        dt_softplus=True, return_final_states=True,
    )

y, final_states = ssd_layer(x, dt, A, B_ssm, C_ssm, D, z)
(y.float().pow(2).mean() + 0.1 * final_states.pow(2).mean()).backward()
print("dx finite:", torch.isfinite(x.grad).all().item(), "dA:", A.grad.shape)
```

```bash
# Run the full zero-PyTorch CPU preflight (sm_120a/sm_100f/sm_103f/sm_107f) + RTX GPU suite
SLEEK_DSL_BLOCK=torch pytest tests/test_ssm.py tests/test_ssm_bwd.py
```
