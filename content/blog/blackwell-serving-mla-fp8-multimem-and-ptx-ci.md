---
title: "From One Card to Two B200s: Paged Serving, DeepSeek MLA & FP8, NVLink Multicast, and a Stdlib PTX CI Gate"
slug: "blackwell-serving-mla-fp8-multimem-and-ptx-ci"
date: 2026-12-21
draft: false
wave: 5
description: "Five foundational additions in Sleek — zero-PyTorch continuous-batching paged serving with dual-die isolation, DeepSeek-V3 MLA decode and FP8 blockwise GEMM, NVLink 5 hardware multimem vs dynamic dlopen(libnccl) on 2x B200, proof-carrying e-graph supercompilation plus empirical Rubin/Thor sm_107/sm_110 ISA probes, and a SARIF 2.1.0 sleek-ptx CI gate — verified across RTX 5070 Ti, B200, B300, and 2x B200 for $0.52 total."
tags: ["blackwell", "serving", "mla", "fp8", "nvlink", "multimem", "nccl", "sleek-ptx", "e-graphs", "rubin"]
---
**Most GPU stacks force an awkward split. One library handles single-GPU serving; a second ships custom DeepSeek attention and FP8 kernels; a third drags in gigabytes of NCCL and PyTorch just to reduce a 16 KB activation vector across two GPUs; and a fourth tries to catch synchronisation races after they corrupt production runs.**

Over one focused engineering push, we snapped all five layers cleanly into Sleek's `~3.7 MB` (`v0.1.4` wheel) zero-PyTorch stack — keeping every new kernel at **`0 B` local-memory stack spills**, keeping `sleek-ptx` 100% Python standard-library only, and keeping `ldd sleek/_native.abi3.so` completely free of static `libcuda` or `libnccl` links (`GLIBC ≤ 2.34`).

We then verified every piece live across four Blackwell configurations — a desktop **RTX 5070 Ti** ({{< term "sm_120a" >}}), cloud **NVIDIA B200** (`sm_100f`), cloud **NVIDIA B300** (`sm_103f`), and dual-GPU **`2× NVIDIA B200`** NVLink 5 — for **`$0.52` total cloud spend**, zero PyTorch imported anywhere:

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">4.9&times;</div>
    <div class="metric-label">Dual-die decode p95 isolation (<code>5.1&times;</code> p50)<br>B200 <code>272.8 &rarr; 55.4 &mu;s</code> &middot; B300 <code>263.7 &rarr; 54.7 &mu;s</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">18.3 &mu;s</div>
    <div class="metric-label"><code>2&times; B200</code> NVLink <code>multimem</code> 16 KB<br><code>1.08&times;</code> vs NCCL 2.32.7 &middot; <code>29.7 &mu;s</code> fused RMSNorm</div>
  </div>
  <div class="metric">
    <div class="metric-val">3.33 TB/s</div>
    <div class="metric-label">DeepSeek-V3 MLA decode eff. BW<br><code>281.9 TF/s</code> FP8 blockwise (B300, <code>0 B</code> spills)</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.52</div>
    <div class="metric-label">Total B200 + B300 + <code>2&times; B200</code> spend<br>84 offline cubins &middot; <code>0</code> remote compiles</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The five acts</strong> &mdash; plain-English concepts, live four-platform numbers, and honest silicon trade-offs:</p>
  <ol>
    <li><a href="#act1-paged-serving">Act 1 &middot; Continuous-batching paged serving, W4A16 decode &amp; dual-die isolation</a></li>
    <li><a href="#act2-deepseek-primitives">Act 2 &middot; DeepSeek-V3 MLA decode, FP8 blockwise GEMM &amp; hardware TMA reduce-store</a></li>
    <li><a href="#act3-nvlink-multimem">Act 3 &middot; Breaking the single-GPU ceiling: <code>sleek.dist</code> NVLink <code>multimem</code> vs. dynamic <code>dlopen(libnccl)</code> on <code>2&times; B200</code></a></li>
    <li><a href="#act4-egraph-and-rubin">Act 4 &middot; Proof-carrying e-graphs in &lt; 2 ms (&lt; 0.7 ms/saturation) &amp; empirical <code>ptxas 13.5</code> probes of Rubin (<code>sm_107</code>) and Thor (<code>sm_110</code>)</a></li>
    <li><a href="#act5-ptx-ci-and-receipt">Act 5 &middot; A ~50 KB stdlib SARIF 2.1.0 PTX CI gate, <code>sleek verify-port</code> &amp; the exact <code>$0.52</code> Modal receipt</a></li>
  </ol>
</nav>

---

## Act 1: Continuous-Batching Paged Serving &amp; Dual-Die Isolation {#act1-paged-serving}

{{< primer tone="slate" label="Concept · Why paged KV caches & dual-die Green Contexts belong together" >}}
In an LLM serving engine, **prefill** (chewing through a 2,000-token prompt) is compute-heavy and saturates every SM on the GPU, whilst **decode** (generating the next token for active users) is memory-bandwidth-bound and latency-sensitive. When both share one flat CUDA stream pool, a single prefill burst stalls decode tail latency by **5× or more**. Meanwhile, contiguous KV buffers waste memory whenever requests share a common system prompt.

Separating KV memory into fixed-size **paged blocks** with copy-on-write prefix hashing eliminates redundant prompt storage, and pinning prefill to **Die 0** (`GreenContext` Locality Domain 0) while decode runs on **Die 1** (Locality Domain 1) isolates decode latency in hardware.
{{< /primer >}}

Sleek already shipped `PagedKVCache`, `ParameterizedGraph`, `GreenContext`, and `sleek.models.CausalLM` separately. Now they compose into one cohesive zero-PyTorch serving core (`sleek.paged_kv`, `sleek.quant`, `sleek.models.serving`, and `showcases/11-paged-serving-blackwell/`):

- **Reference-counted SHA-256 prefix sharing (`BlockAllocator`):** Eight concurrent requests sharing a 128-token system prompt drop from `84` physical blocks to **`26` peak blocks** (**`-69.0%` KV VRAM**, `896` prompt tokens skipped).
- **Fused `rope_and_write_paged_kv` + chunked `paged_kv_prefill` + pure-PTX `GpuSampler`:** Rotates `Q` and `K` whilst scattering `K`/`V` directly into paged blocks in one launch, supports prefix-cache hits (`kv_len > q_len`), and samples greedy or top-k/top-p tokens directly on GPU via a 2-level radix histogram (eliminating `[B, V]` CPU logit transfers).
- **Zero-allocation `ContinuousBatchEngine`:** `8/8` concurrent requests × 16 generated tokens match single-request `ContinuousBatchEngine` **100% bit-for-bit** (plus free-running `CausalLM` parity with `> 0.9995` prefill/decode logit cosine similarity) using `1` `CUDAGraph` capture, `15` replays, and `0` dynamic loop allocations.

### Dual-Die Prefill vs. Decode Tail-Latency Isolation (Live Silicon)

Using `sleek.cuda.partition_by_locality(mode="uniform")` (`70 + 70` SMs on dual-die B200 and B300; `40 + 16` SM split on single-die RTX 5070 Ti), pinning paged decode away from concurrent prefill load cuts p95 latency cleanly across all three Blackwell cards:

<div class="visual-block">
  <div class="visual-block-head">
    <div class="bench-block-title">Paged-KV Decode p95 Latency Under Concurrent Prefill Load (lower is better)</div>
    <div class="visual-scale-note">Monolithic shared context vs. isolated <code>GreenContext</code>s · zero PyTorch</div>
  </div>
  <div class="bench-grid-3">
    <div class="gpu-card">
      <div class="gpu-card-head"><div class="gpu-card-title">RTX 5070 Ti</div><div class="gpu-card-meta">sm_120a · 40+16 SMs</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Decode p95</span><span class="mini-pair-gain">1.80&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">Shared</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">325.8 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">GreenCtx</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:55.5%"></div></div><span class="bar-val bar-val-ok">180.8 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f · Die 0 (70) / Die 1 (70)</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Decode p95 (p50: 5.08&times;)</span><span class="mini-pair-gain">4.92&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">Shared</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">272.8 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Die 1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:20.3%"></div></div><span class="bar-val bar-val-ok">55.4 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b300">
      <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_103f · Die 0 (70) / Die 1 (70)</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">Decode p95 (p50: 5.11&times;)</span><span class="mini-pair-gain">4.82&times; faster</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">Shared</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">263.7 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Die 1</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:20.7%"></div></div><span class="bar-val bar-val-ok">54.7 &mu;s</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

### Honest Trade-Off: W4A16 Weight-Only Decode on GDDR7 vs. B200 HBM3e

Our generic pure-PTX `sleek.quant.w4a16_linear` (`NVFP4` &amp; `NF4`, `group_size=64`, `0 B` spills) shrinks an `8192 × 4096` weight matrix by **`3.76×`** (`64.0 MiB → 17.0 MiB`). Its speedup tells an honest hardware story:

- **On desktop RTX 5070 Ti (`48 MiB` L2, `896 GB/s` GDDR7):** `64 MiB` BF16 spills to GDDR7 while `17 MiB` W4A16 fits comfortably in L2, delivering **`27.2 µs` (`2.98×` vs. `80.8 µs` BF16 `bf16_gemv`) at `B=1`** in Showcase 11 (`36.9 µs` / `2.61×` against our cold L2-flushed pure-PTX BF16 GEMV baseline) and up to **`6.59×` at `B=4`**.
- **On B200 / B300 (`8 TB/s` HBM3e, cold `flush_l2_mb=128`):** every replay explicitly flushes L2 cold, so BF16 reads the `64 MiB` weight matrix cold from B200's `8 TB/s` HBM3e in `24.6 µs` (`2,728 GB/s`), whereas scalar register-LUT dequantisation (`36.9 µs`) is ALU-bound rather than memory-bound (`0.67×` at `B=1`, `0.95×` at `B=4`). Use W4A16 for workstation VRAM compression and memory-bound single-card serving, and use Sleek's native `tcgen05` MXFP4/NVFP4 Tensor Core GEMMs (`3,339–5,300 TFLOPS`) for datacentre compute.

---

## Act 2: DeepSeek-V3 MLA Decode, FP8 Blockwise GEMM &amp; Hardware TMA Reduce-Store {#act2-deepseek-primitives}

{{< primer tone="sage" label="Concept · Why MLA and 1×128 / 128×128 FP8 blockwise scaling changed frontier models" >}}
**Multi-Head Latent Attention (MLA)** compresses every key and value across all 128 heads into a single shared 512-element latent vector (`c_KV`) plus a 64-element RoPE vector (`k_PE`), slashing KV-cache VRAM by up to `28×`. **FP8 blockwise GEMM** keeps `E4M3` activations scaled per `1×128` row tile and weights scaled per `128×128` block, promoting every `K=128` Tensor Core inner product in FP32 so training and inference stay numerically stable without per-tensor outlier collapse.
{{< /primer >}}

Sleek now ships three zero-spill, pure-PTX Layer-3 modules (`sleek.mla`, `sleek.blockwise_fp8`, `sleek.tma_reduce`) — all compiled with **`0 B` stack spills** across `sm_120a`, `sm_100f`, and `sm_103f`, zero PyTorch, and `CUDAGraph`-capturable:

| Workload<br><span class="th-unit">L2-flushed · 0 B spills</span> | RTX 5070 Ti<br><span class="th-unit">sm_120a</span> | NVIDIA B200<br><span class="th-unit">sm_100f</span> | NVIDIA B300<br><span class="th-unit">sm_103f</span> |
|---|---:|---:|---:|
| **MLA Decode**<br>`B=1, H=128, D=512+64, L=2048` | `147.5 µs`<br>(2,048 GB/s eff.) | `180.3 µs`<br>(1,675 GB/s eff.) | `172.0 µs`<br>(1,755 GB/s eff.) |
| **MLA Decode**<br>`B=8, H=32, D=512+64, L=4096` | `587.8 µs`<br>(2,056 GB/s eff.) | **`374.8 µs`**<br>(3,223 GB/s eff.) | **`362.5 µs`**<br>(3,332 GB/s eff.) |
| **FP8 Blockwise GEMM** (dense)<br>`4096³` · `1×128` × `128×128` | **`179.0 TFLOPS`**<br>(768 µs) | **`271.1 TFLOPS`**<br>(507 µs) | **`281.9 TFLOPS`**<br>(487 µs) |
| **FP8 Blockwise MoE** (grouped)<br>`E=4, M_tot=2048, N=K=2048` | `127.1 TFLOPS`<br>(135 µs) | **`204.5 TFLOPS`**<br>(84 µs) | **`215.1 TFLOPS`**<br>(80 µs) |
| **TMA Reduce-Store** (1-D Split-K)<br>`float32 [32, 64, 4096]` (32 MiB) | **`59.4 µs`**<br>(1.07–1.21× vs atomic) | `18.5 µs`<br>(0.89× vs 16.4 µs) | `18.4 µs`<br>(0.89× vs 16.4 µs) |

*Note on MLA `eff. BW` &amp; TMA Reduce-Store:* MLA `eff. BW` is head-shared effective bandwidth counting latent `c_KV` reuse across all `H` query heads (vs. `102.2 GB/s` on B200 and `105.7 GB/s` on B300 unique DRAM traffic at `B=8, H=32, L=4096`). Both 1-D (`cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f32`) and 2-D `CUtensorMap` (`cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`) pass `sleek-ptx fence_lint` (`PASS` / unfenced negative control `FAIL`) at `0 B` spills. On GDDR7 (`sm_120a`), 1-D TMA beats scalar `red.global.add.f32` by **`1.07×–1.21×`** across Split-K and dBias reductions; on B200/B300, the 126 MiB L2 atomic unit already handles isolated 32 MiB (`float32 [32, 64, 4096]`) reductions in `16.4 µs`, making TMA reduce most valuable when fused directly into a kernel's SMEM epilogue.

---

## Act 3: Breaking the Single-GPU Ceiling on `2× B200` NVLink 5 {#act3-nvlink-multimem}

{{< primer tone="clay" label="Concept · What is Blackwell NVSwitch multimem?" >}}
Traditional Tensor-Parallel `AllReduce` routes chunks around a GPU ring or tree in software. On NVLink 5 Blackwell systems (`2×–8× B200`), CUDA Virtual Memory Management (`cuMulticastCreate`, `cuMulticastBindMem`) maps physical memory across GPUs into a single **multicast virtual address**. A single PTX instruction — `multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2` — performs the cross-GPU sum **inside the NVSwitch fabric itself**, and `multimem.st` broadcasts the result back to all peers in one hop.
{{< /primer >}}

`sleek.dist` adds multi-GPU support to `crates/sleek-native` with **zero static link bloat**:
- `cuMulticast*` and peer/multi-device CUDA driver calls are resolved via `dlsym` on `libcuda.so.1`.
- `libnccl.so.2` is loaded dynamically via `dlopen` (`RTLD_NOW | RTLD_LOCAL`). Running `ldd sleek/_native.abi3.so` still lists **only** `libc.so.6` and `libgcc_s.so.1` (`GLIBC ≤ 2.34`).
- Pure-PTX 8.8 `multimem` kernels (`18` registers for `all_reduce`, `31` registers for 1-shot fused `all_reduce + residual + RMSNorm`, `0 B` spills) assemble straight into Blackwell `LDGMC.E.HPADD.BF16x8.RN.STRONG.SYS` SASS.

Measured live on **`2× NVIDIA B200`** (NVLink 5, `512 MiB` hardware multicast granularity, dynamic NCCL `2.32.7`, `$0.17` Modal run):

<div class="visual-block">
  <div class="visual-block-head">
    <div class="bench-block-title">2&times; NVIDIA B200 NVLink 5 &middot; Pure-PTX <code>multimem</code> vs. Dynamic <code>dlopen(libnccl 2.32.7)</code></div>
    <div class="visual-scale-note">BF16 AllReduce median latency (microseconds, lower is better) · 0 B spills · zero PyTorch</div>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head"><div class="gpu-card-title">Small-Message TP Decode (16&ndash;64 KB)</div><div class="gpu-card-meta">multimem beats or matches NCCL</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">16 KB BF16 AllReduce</span><span class="mini-pair-gain">1.08&times; vs NCCL</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">NCCL</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">19.84 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">multimem</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:92.3%"></div></div><span class="bar-val bar-val-ok">18.31 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">64 KB BF16 AllReduce</span><span class="mini-pair-gain">1.00&times; parity</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">NCCL</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">19.23 &mu;s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">multimem</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">19.24 &mu;s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card">
      <div class="gpu-card-head"><div class="gpu-card-title">Fused 1-Shot TP Layer &amp; Large Transfers</div><div class="gpu-card-meta">0.0 FP32 error · peer bit-exact</div></div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">1-Shot AllReduce + Res + RMSNorm (16&times;4096)</span><span class="mini-pair-gain">128 KB · 31 regs · 0 B</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Fused 1&times;</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">29.67 &mu;s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top"><span class="mini-pair-name">4 MB BF16 AllReduce (NCCL wins bulk BW)</span><span class="mini-pair-gain">use ProcessGroup</span></div>
        <div class="mini-pair-bars">
          <div class="mini-bar-row"><span class="mini-bar-tag">multimem</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">44.27 &mu;s (94.7 GB/s)</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NCCL</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:74.2%"></div></div><span class="bar-val bar-val-ok">32.85 &mu;s (127.7 GB/s)</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

Both planes live side by side in `sleek.dist`: use `MulticastArena` for latency-bound `16–64 KB` TP decode and 1-shot fused `AllReduce + Residual + RMSNorm` (`29.67 µs`), and `ProcessGroup` (`dlopen("libnccl.so.2")`) for bulk `≥ 256 KB` collectives (`all_reduce`, `broadcast`, `reduce_scatter`, `all_gather` all verified live).

---

## Act 4: Proof-Carrying E-Graphs (&lt; 2 ms) &amp; Empirical Rubin / Thor ISA Probes {#act4-egraph-and-rubin}

Two compiler-layer upgrades land in pure Python stdlib (zero Z3, zero `egglog`, zero wheel bloat):

1. **Tier-1 Proof-Carrying E-Graph (`sleek.dsl._core.egraph`):** Deterministic equality saturation with explicit `exact` vs. `fast_contract` rule tags and DAG-aware Blackwell cost extraction:
   - `ScoreExpr` &amp; `diff_score()` (`supercompile_score_pair`): reduces Gemma-2 softcap `50·tanh((s·scale)/50)` cost by **`-37.5%`**, backward `diff_score()` by **`-36.8%`**, and joint forward/backward DAG cost by **`-35.0%`** in **`< 0.7 ms` per saturation (`~1.3 ms` joint pair, `< 2 ms` total)**, sharing a single canonical `tanh(s·k)` CSE subtree across both passes.
   - `StepGraph` autograd (`egraph_optimize_step_ops`): isolates each `ag.checkpoint` / `ag.region` scope structurally and proves `add + rms_norm → add_rms_norm` (`-40.9%`), `silu(g) * u → swiglu` (`-45.0%`), `cross_entropy(linear(h, w), t) → linear_cross_entropy` (`-37.5%`), and multi-op `scale`/`neg` chain folding (`-66.7%`) in **`< 0.3 ms`**.
2. **Empirical `ptxas 13.5.79` (PTX 9.5) Next-Gen ISA Matrix:** Every boolean for compile-only **Vera Rubin (`sm_107a`/`sm_107f`)** and **Thor (`sm_110a`/`sm_110f`)** in `sleek.dsl.arch.capability_matrix(include_nextgen=True)` was assembled live through `ptxas --gpu-name=<target>` (never inferred from slides):

| Instruction / Hardware Feature | `sm_100a` / `f` (B200) | `sm_103a` / `f` (B300) | `sm_107a` / `f` (Rubin) | `sm_110a` / `f` (Thor) |
|---|:---:|:---:|:---:|:---:|
| TMEM columns (`TMEM_MAX_ALLOC_COLUMNS`) | `512` | `512` | **`576`** | `512` |
| `tcgen05.ld.red.max` (reducing TMEM load) | No / No | Yes / Yes | **Yes / Yes** | **Yes / Yes** |
| `tcgen05.mma.kind::i8` (INT8 MMA) | Yes / No | No / No | **No / No** | **Yes / No** |
| `cvt.rs.bf16x2.f32` (HW BF16 SR) | Yes / No | Yes / No | **Yes / No** | **No / No** |
| `redux.sync.max.f32` (FP32 warp redux) | Yes / Yes | Yes / Yes | **Yes / Yes** | **No / No** |
| `trace.mark <imm>` (PTX 9.5 hardware trace) | No / No | No / No | **Yes / Yes** | **No / No** |

---

## Act 5: A ~50 KB Stdlib SARIF 2.1.0 PTX CI Gate, `sleek verify-port` &amp; Exact `$0.52` Receipt {#act5-ptx-ci-and-receipt}

You do not need to rewrite a single kernel to benefit from Sleek's verifier. `sleek-ptx` now ships a **15-rule catalogue** (`SLK-FENCE-001..004`, `SLK-COUNT-001..002`, `SLK-TCGEN05-001..006`, `SLK-PDL-001..002`, `SLK-SPILL-001`) published in the live [Blackwell PTX Rule Book](/docs/ptx-rules/), with:
- **`error` vs. `advice` severities** (`severity_mode="ci"` + `--strict`) so external hand-written kernels get clean CI verdicts without false alarms;
- **OASIS SARIF 2.1.0** (`sleek-ptx check build/*.ptx --max-stack 0 --sarif`) for inline GitHub pull-request annotations;
- **`sleek verify-port`** for NaN-safe byte-exact SHA-256 and adversarial-probe equivalence auditing of external kernels (confirming bit-exact `sm_100f` probe digest `2d4618cf5fd1ef23...` across live B200 and B300).

### Exact Cloud Verification Receipt (`LEDGER_SM100.md`)

All 84 cubins plus 1 portable AOT `.so` were compiled locally on CPU at `$0.00` (`0 B` spills verified before dispatch) and run offline (`SLEEK_PTX_OFFLINE=1`) across three datacentre targets:

| Modal Run | Target Silicon | Wall Time | Rate | Est. Cost | What Was Verified |
|---|---|---:|---:|---:|---|
| `R93-b200:all5-batched` | `1× NVIDIA B200` (`sm_100f`) | `29.09 s` | `$0.0021/s` | **`$0.0611`** | Acts 1, 2, 4 &amp; 5 + standalone `cuequivariance` (`SH 14.4 µs`, `STP 41.0 µs`, `TriMul 415.7 µs`) |
| `R93-b300:all5-batched` | `1× NVIDIA B300` (`sm_103f`) | `16.50 s` | `$0.0025/s` | **`$0.0412`** | Acts 1, 2, 4 &amp; 5 + cross-card `sm_100f` bit-exact parity + standalone `cuequivariance` (`SH 14.3 µs`, `STP 38.9 µs`, `TriMul 417.1 µs`) |
| `R93-2xb200:dist-multimem-nccl` | `2× NVIDIA B200` (NVLink 5) | `39.39 s` | `$0.0042/s` | **`$0.1655`** | `cuMulticast*`, pure-PTX `multimem` AllReduce &amp; fused RMSNorm, dynamic `dlopen(libnccl 2.32.7)` |
| *(Two initial diagnostic runs)* | `B200` + `2× B200` | `80.91 s` | — | `$0.2485` | Caught bare-container AOT runtime staging &amp; `MulticastArena` disk-cache re-read (`1.2 ms → 18.3 µs`) |
| **Total Round 93 Cloud Spend** | **B200 + B300 + `2× B200`** | **165.9 s** | — | **`$0.5163`** | **0 PyTorch imports · 0 remote compiles · 0 B stack spills** |

### Reproduce Locally (`$0.00`)

```bash
# 1. Inspect all 15 static PTX rules and run the SARIF CI gate
sleek-ptx rules
sleek-ptx check packages/sleek-ptx/tests/data/bulk_ring.ptx --sarif

# 2. Run continuous-batching serving + W4A16 + GreenContext showcase
SLEEK_DSL_BLOCK=torch python showcases/11-paged-serving-blackwell/run.py

# 3. Inspect empirical Rubin (sm_107) and Thor (sm_110) capabilities
python -c "import sleek.dsl.arch as a; print(a.describe_target('sm_107f'))"
python -c "import sleek.dsl.arch as a; print(a.describe_target('sm_110f'))"
```
