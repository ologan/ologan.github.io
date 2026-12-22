---
title: "A Complete DeepSeek-V3 Block in One 27-Node CUDA Graph — Zero PyTorch, Three Blackwell Cards"
slug: "deepseek-v3-block-zero-pytorch-blackwell"
date: 2026-12-22T09:20:00+01:00
draft: false
wave: 6
description: "How we assembled a complete, standalone, zero-PyTorch DeepSeek-V3 and R1 Transformer block in sleek-experiments — combining Absorbed MLA (21.33x to 85.33x KV-cache compression), fine-grained 1x128 and 128x128 FP8 blockwise MoE routing plus a shared dense expert, and causal FP8 FA4 prefill — capturing the entire decode step in one 27-node CUDA graph with 0 B dynamic allocations and bit-identical SHA-256 outputs across RTX 5070 Ti, NVIDIA B200, and NVIDIA B300 for $0.14 on Modal."
tags: ["blackwell", "deepseek", "mla", "moe", "fp8", "cuda-graphs", "modal", "sleek-experiments"]
---
**Frontier models such as DeepSeek-V3 and DeepSeek-R1 look daunting to build from scratch because a single Transformer layer welds together three unforgiving GPU workloads.** First, **Multi-Head Latent Attention** ({{< term "mla" >}}) shrinks the KV cache by `21×–85×` by attending directly inside a compressed latent subspace. Second, a fine-grained **`1×128 / 128×128` FP8 blockwise Mixture-of-Experts (MoE)** layer routes every token to top-`k` sparse experts in parallel with a dense shared expert. Third, causal **FP8 FlashAttention-4 prefill** must stay numerically faithful whilst keeping future tokens isolated to the last bit. Most inference stacks drown that layer under gigabytes of PyTorch, Triton, and CPU-side routing synchronisations that shatter CUDA-graph capture on every token.

In [`sleek-experiments/deepseek-v3-block/`](https://github.com/ologan/sleek-experiments/tree/main/deepseek-v3-block), we assembled the entire **DeepSeek-V3/R1 Blackwell Transformer block** completely standalone with **zero PyTorch** (`SLEEK_DSL_BLOCK=torch` enforced end to end). The full absorbed decode step executes inside **one 27-node `sleek.cuda.CUDAGraph`** with **`0 B` dynamic allocations** and **zero host synchronisations**, replays bit-identically as `kv_lens` mutates in place across page boundaries, and produces **3-way bit-exact SHA-256 outputs across desktop RTX 5070 Ti ({{< term "sm_120a" >}}), NVIDIA B200 ({{< term "sm_100f" >}}), and NVIDIA B300** — verified live on Modal for **`$0.14`** total (`$0.1437` exact):

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">27 nodes</div>
    <div class="metric-label">One single <code>CUDAGraph</code> decode step<br><code>0 B</code> allocs &middot; <code>0</code> host syncs &middot; 5/5 <code>kv_lens</code> parity</div>
  </div>
  <div class="metric">
    <div class="metric-val">21.33&times;</div>
    <div class="metric-label">MLA KV collapse (<code>1,536 &rarr; 72.0 MiB</code>)<br><code>85.33&times;</code> at full DeepSeek-V3 <code>H=128</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">3 / 3 GPUs</div>
    <div class="metric-label">Bit-exact RTX 5070 Ti == B200 == B300<br>3/3 decode hashes &middot; 4/4 B200 == B300</div>
  </div>
  <div class="metric">
    <div class="metric-val">$0.14</div>
    <div class="metric-label">Total B200 + B300 Modal cloud spend<br>23 <code>sm_100f</code> cubins (547.3 KiB) &middot; 0 retries</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Five acts</strong> &mdash; plain-English architecture, zero-PyTorch hygiene, 3-card bit-exact proofs, and an honest small-batch discovery:</p>
  <ol>
    <li><a href="#act1-inside-deepseek-v3">Act 1 &middot; Inside a DeepSeek-V3/R1 layer: MLA KV collapse &amp; fine-grained FP8 MoE</a></li>
    <li><a href="#act2-architecture-hygiene">Act 2 &middot; Architecture hygiene: why this lives in <code>sleek-experiments</code>, not core <code>sleek</code></a></li>
    <li><a href="#act3-single-cuda-graph">Act 3 &middot; One 27-node CUDA graph, zero host syncs &amp; 3-way bit-exact parity</a></li>
    <li><a href="#act4-three-blackwell-cards">Act 4 &middot; Measured across three Blackwell cards &mdash; and an honest discovery at <code>B=1</code></a></li>
    <li><a href="#act5-receipt-and-reproduce">Act 5 &middot; Exact <code>$0.1437</code> Modal spend receipt &amp; <code>$0.00</code> local reproduction</a></li>
  </ol>
</nav>

---

## Act 1: Inside a DeepSeek-V3/R1 Layer — Why MLA + Fine-Grained FP8 MoE Stress Every GPU Stack {#act1-inside-deepseek-v3}

{{< primer tone="slate" label="Concept · What Absorbed MLA and 1×128 / 128×128 FP8 MoE actually do" >}}
In standard Multi-Head Attention (MHA), every generated token stores a full key vector and value vector for **every** head (`2 × H × D_qk` BF16 elements). At long context lengths, streaming that KV cache out of HBM dominates decode latency and limits concurrent batch size.

**Absorbed Multi-Head Latent Attention (MLA)** breaks that bottleneck. Instead of caching per-head keys and values, each token is projected into **one shared compressed latent vector** `c_KV` (`D_latent = 512`) plus a compact decoupled rotary position vector `k_PE` (`D_rope = 64`) — just `576` BF16 elements (`1,152 B`) per token, completely independent of head count. During decode, the up-projection matrices are algebraically absorbed into the query and output projections so attention scores directly against the paged `576`-element latent cache without ever materialising full-width K/V tensors.

Right behind attention sits DeepSeek-V3's **fine-grained FP8 blockwise MoE**: activations are quantised in `E4M3FN` with per-`1×128` row-tile FP32 scales, weights are quantised in `128×128` blocks, and each `K=128` Tensor Core inner product is promoted in FP32 before accumulation. Every token activates its top-`k` sparse experts via sigmoid routing whilst simultaneously passing through a dense shared expert, preserving FP32-grade stability without per-tensor outlier collapse.
{{< /primer >}}

To keep the benchmark realistic across both a 16 GB desktop Blackwell card and 178–268 GB data-centre Blackwell cards, [`DeepSeekV3BlockConfig.v3_layer()`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/deepseek_v3_block.py) preserves DeepSeek-V3's exact latent dimensions (`kv_lora_rank=512`, `qk_rope_head_dim=64`, `qk_nope_head_dim=128` → `D_qk=192`) with `hidden_size=2048`, `num_heads=32`, `num_experts=16`, `top_k=4`, `moe_intermediate_size=1024`, `shared_intermediate_size=1024`, and `block_size=16`. All 14 FP8 weight tensors, block scales, RMSNorm vectors, and FP32 router weights total **`171.42 MiB`** of VRAM.

The KV-cache collapse is immediate even at `H=32`, and grows four times steeper at full DeepSeek-V3 head count (`H=128`):

<div class="bench-panel">
  <div class="bench-legend" aria-label="KV cache compression colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Retained MLA latent + RoPE footprint</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>KV-cache VRAM eliminated by Absorbed MLA</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Sleek paged <code>MLACache</code> footprint</span>
  </div>
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">KV-Cache Footprint Collapse: Standard MHA vs. Absorbed MLA</div>
      <span class="visual-scale-note">Exact linear scale &middot; BF16 cache elements</span>
    </div>
    <div class="bar-subhead bar-subhead-first">v3_layer preset (B=32, L=2048, H=32, D_qk=192 &middot; 65,536 cached tokens)</div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Standard MHA KV cache</strong> <span class="bar-sub">(12,288 elems / 24,576 B per token)</span></span>
        <span class="bar-val">1,536.0 MiB</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Standard MHA KV cache: 1,536.0 MiB total (72.0 MiB retained latent payload plus 1,464.0 MiB eliminated by Absorbed MLA)">
        <span class="seg seg-keep" style="width: 4.69%;" title="Retained MLA latent data: 72.0 MiB"></span>
        <span class="seg seg-waste" style="width: 95.31%;" title="Eliminated by Absorbed MLA: 1,464.0 MiB"><span>&minus;1,464.0 MiB eliminated (&minus;95.3%)</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Sleek Absorbed MLA</strong> <span class="bar-sub">(576 elems / 1,152 B per token &middot; 72.56 MiB paged)</span></span>
        <span class="bar-val bar-val-ok">72.0 MiB <span class="bar-mult bar-mult-ok">21.33&times; smaller</span></span>
      </div>
      <div class="bar-track" role="img" aria-label="Sleek Absorbed MLA raw latent data: 72.0 MiB (72.56 MiB paged cache), 21.33x smaller than standard MHA">
        <span class="bar-fill bar-fill-ok" style="width: 4.69%;"></span>
      </div>
    </div>
    <div class="bar-subhead">Full DeepSeek-V3 / R1 head count (H=128, D_qk=192 &middot; per-token KV bytes)</div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Standard MHA KV cache</strong> <span class="bar-sub">(49,152 BF16 elements per token)</span></span>
        <span class="bar-val">98,304 B / tok</span>
      </div>
      <div class="bar-track bar-track-segmented" role="img" aria-label="Full DeepSeek-V3 standard MHA KV cache: 98,304 bytes per token (1,152 bytes retained plus 97,152 bytes eliminated by MLA)">
        <span class="seg seg-keep" style="width: 1.17%;" title="Retained MLA payload: 1,152 B/tok"></span>
        <span class="seg seg-waste" style="width: 98.83%;" title="Eliminated by Absorbed MLA: 97,152 B/tok"><span>&minus;97,152 B / tok eliminated (&minus;98.8%)</span></span>
      </div>
    </div>
    <div class="bar-group bar-group-compact">
      <div class="bar-label-row">
        <span class="bar-name"><strong>Absorbed MLA latent + RoPE</strong> <span class="bar-sub">(unchanged 512 + 64 elements per token)</span></span>
        <span class="bar-val bar-val-ok">1,152 B / tok <span class="bar-mult bar-mult-ok">85.33&times; smaller</span></span>
      </div>
      <div class="bar-track" role="img" aria-label="Full DeepSeek-V3 Absorbed MLA cache: 1,152 bytes per token, 85.33x smaller than standard MHA">
        <span class="bar-fill bar-fill-ok" style="width: 1.17%;"></span>
      </div>
    </div>
    <div class="zoom-callout">
      <span class="zoom-badge zoom-badge-ok">Exact accounting</span>
      <span>Even against narrower <code>D=128</code> MHA, Absorbed MLA compresses KV VRAM by <strong>14.22&times;</strong> on <code>v3_layer</code> and <strong>56.89&times;</strong> at full DeepSeek-V3 <code>H=128</code>. The extra <code>0.56 MiB</code> between <code>72.00 MiB</code> raw latent data and <code>72.56 MiB</code> paged cache is simply the 4 spare physical blocks reserved in the shuffled page table at <code>block_size=16</code>.</span>
    </div>
  </div>
</div>

---

## Act 2: Architecture Hygiene — Why This Lives in `sleek-experiments`, Not Core `sleek` {#act2-architecture-hygiene}

A common failure mode in GPU libraries is letting every headline model architecture bleed directly into the core package until a lean runtime swells into an unmaintainable framework. We drew a hard architectural boundary before writing a line of code — and **modified zero files in core `sleek`** during the entire build.

Core `sleek` (`v0.1.4`, introduced in our [previous Blackwell serving & primitives release](/blog/blackwell-serving-mla-fp8-multimem-and-ptx-ci/)) exports reusable, model-agnostic Layer-2 and Layer-3 primitives:
- `sleek.mla` (`MLACache`, `mla_paged_decode`)
- `sleek.blockwise_fp8` (`quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm`)
- `sleek.attention` (FP8 `E4M3` FlashAttention-4 prefill with `bf16_diagonal_band=True` and our [Peled-POR-verified `kv_stages=2` schedule](/blog/peled-por-schedule-synthesis-and-rubin-sm107f/))
- `sleek.ptx` (`compile_ptx_to_cubin`, `get_native_kernel`, offline cubin caching) and `sleek.cuda` (`CUDAGraph`, `graph_region`, streams)

Everything specific to DeepSeek-V3 lives cleanly in [`sleek-experiments/deepseek-v3-block/`](https://github.com/ologan/sleek-experiments/tree/main/deepseek-v3-block): [`deepseek_v3_block.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/deepseek_v3_block.py) wires those public APIs together with **zero private `sleek._*` imports** and **zero PyTorch** (`SLEEK_DSL_BLOCK=torch` enforced throughout [`test_deepseek_v3_block.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/test_deepseek_v3_block.py), [`bench_deepseek_v3_block.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/bench_deepseek_v3_block.py), and the Modal workers).

To close the small gaps between Sleek's core primitives without pulling in a framework, [`deepseek_v3_block.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/deepseek_v3_block.py) defines **six clean-room pure-{{< term "ptx" >}} 8.8 helper components** (seven kernel templates compiled into eight target variants, since `moe_topk_route_and_csr` pairs with `gather_rows_bf16` and `mla_append_kv` specialises for both `mini` and `v3_layer` latent widths). Every single helper compiles via `sleek.ptx.compile_ptx_to_cubin(..., allow_spill=False, lint=True)` with **`0 B` stack spills**, **`0` spill loads/stores**, and **`0` `fence_lint` diagnostics** across {{< term "sm_120a" >}}, {{< term "sm_100f" >}}, and {{< term "sm_103f" >}}:

| Pure-PTX 8.8 Helper Kernel | `sm_120a`<br><span class="th-unit">regs / stack</span> | `sm_100f`<br><span class="th-unit">regs / stack</span> | `sm_103f`<br><span class="th-unit">regs / stack</span> | Static SMEM | Role in Block |
|---|---:|---:|---:|---:|---|
| `rms_norm_bf16` | `20` / `0 B` | `20` / `0 B` | `20` / `0 B` | `32 B` | 8-warp deterministic CTA-reduced BF16 RMSNorm |
| `swiglu_bf16` | `17` / `0 B` | `16` / `0 B` | `16` / `0 B` | `0 B` | Elementwise `silu(gate) * up` for MoE & shared expert |
| `residual_add_bf16` | `14` / `0 B` | `14` / `0 B` | `14` / `0 B` | `0 B` | Post-attention BF16 residual addition |
| `mla_append_kv` (`dl128_dr32_bs16`) | `20` / `0 B` | `18` / `0 B` | `18` / `0 B` | `0 B` | Zero-host-sync paged `MLACache` append (`mini`) |
| `mla_append_kv` (`dl512_dr64_bs16`) | `24` / `0 B` | `24` / `0 B` | `24` / `0 B` | `0 B` | Zero-host-sync paged `MLACache` append (`v3_layer`) |
| `moe_topk_route_and_csr` | `32` / `0 B` | `32` / `0 B` | `32` / `0 B` | `12,288 B` | Single-CTA sigmoid Top-K + deterministic CSR sort |
| `gather_rows_bf16` | `16` / `0 B` | `16` / `0 B` | `16` / `0 B` | `0 B` | Coalesced BF16 token gather into expert order |
| `moe_scatter_combine_bf16` | `20` / `0 B` | `20` / `0 B` | `20` / `0 B` | `0 B` | Atomic-free weighted MoE + shared expert + residual |

Core Sleek's asynchronous {{< term "tcgen05" >}} kernels (`fp8_blockwise_tcgen05` at `ab_stages ∈ {4, 6}` and `fp8_attn_tcgen05` at `kv_stages=2`) pass `sleek_ptx.verdict == "pass"` at **`0 B` spills** as well — proving static memory-ordering safety on CPU before any GPU touches a single byte.

---

## Act 3: One 27-Node CUDA Graph, Zero Host Syncs, and 5-Step Mutated `kv_lens` Parity {#act3-single-cuda-graph}

{{< primer tone="sage" label="Concept · Why device-side CSR routing unlocks single-graph MoE decode" >}}
Mixture-of-Experts layers usually break CUDA graphs in two places. First, after computing router logits on the GPU, a conventional stack copies expert counts back to the host (`cudaStreamSynchronize`) so Python can loop over active experts and allocate variable-sized buffers — killing graph capture and stalling the CPU on every token. Second, scattering routed expert outputs back into the residual stream with floating-point `atomicAdd` introduces non-deterministic rounding order across runs and cards.

We eliminate both traps in PTX. `moe_topk_route_and_csr` runs entirely on the GPU in a single CTA: it computes FP32 router logits, selects deterministic strict-`>` Top-K on raw logits (preventing FP32 sigmoid saturation ties, breaking ties by lowest expert index), applies DeepSeek-V3 sigmoid normalisation (`sum = 1.0`), and performs a deterministic counting sort into pre-allocated CSR buffers (`expert_offsets[E+1]`, `sorted_token_idx`, `sorted_weights`, and the inverse map `tok_to_sorted`). `gather_rows_bf16` packs tokens contiguously by expert; `fp8_blockwise_grouped_gemm` consumes `expert_offsets` directly on device (cleanly skipping empty experts with zero tokens); and `moe_scatter_combine_bf16` reads each token's `top_k` outputs through `tok_to_sorted` in fixed order alongside the shared expert and pre-FFN residual — **zero float atomics, 0-bit deterministic**.
{{< /primer >}}

The same zero-sync rule governs the KV cache. Rather than passing a Python integer sequence length into the graph, `mla_append_kv` reads `kv_lens[b]` directly from device memory, writes `(c_kv[b], k_pe[b])` into logical slot `pos = kv_lens[b] - 1` of the paged `MLACache`, and hands straight off to `mla_paged_decode`. Pre-allocating all per-batch scratch buffers once via `prepare_decode_scratch(B)` lets `capture_decode_graph(...)` capture the entire Transformer block across seven `cuda.graph_region` stages — **27 kernel nodes in total** — into one `sleek.cuda.CUDAGraph` (see Sleek's [runtime & CUDA-graph architecture docs](/docs/runtime/)):

1. **`attn/norm_qkv_proj` (6 nodes):** `rms_norm_bf16` → `quantize_fp8_1x128` → four `fp8_blockwise_gemm` projections (`Q_nope`, `Q_pe`, `c_kv`, and zero-padded `k_pe_pad`, where zero-padding to `128` columns preserves exact `128×128` block scales).
2. **`attn/mla_cache_decode` (2 nodes):** `mla_append_kv` → absorbed `mla_paged_decode`.
3. **`attn/o_proj_residual` (4 nodes):** `quantize_fp8_1x128` → `w_o` `fp8_blockwise_gemm` → `residual_add_bf16` → pre-FFN `rms_norm_bf16`.
4. **`ffn/router_csr_gather` (2 nodes):** `moe_topk_route_and_csr` → `gather_rows_bf16`.
5. **`ffn/moe_grouped_fp8` (6 nodes):** `quantize_fp8_1x128` → grouped Gate & Up `fp8_blockwise_grouped_gemm` → `swiglu_bf16` → `quantize_fp8_1x128` → grouped Down `fp8_blockwise_grouped_gemm`.
6. **`ffn/shared_expert_fp8` (6 nodes):** `quantize_fp8_1x128` → dense Gate & Up `fp8_blockwise_gemm` → `swiglu_bf16` → `quantize_fp8_1x128` → dense Down `fp8_blockwise_gemm`.
7. **`ffn/scatter_combine` (1 node):** atomic-free `moe_scatter_combine_bf16`.

Because every dynamic shape index (`kv_lens`, `page_table`, `expert_offsets`) lives in device memory, mutating `kv_lens` in place across **five consecutive decode steps** — crossing a `block_size=16` page boundary from `32 → 37` — replays the **exact same 27-node CUDA graph** with **`0 B` dynamic allocations** and **5/5 `0`-bit parity** against eager execution.

### 3-Way Bit-Exact Verification & Independent Float64 Oracle

Following Sleek's {{< term "schema-3" >}} verification discipline, we validated the block against an independent pure-NumPy `float64` oracle (`deepseek_v3_block_reference_f64`) dequantising the stored `128×128` FP8 weights, and compared output SHA-256 digests across all three Blackwell cards ([`results_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/results_rtx5070ti.json), [`results_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/results_modal_b200.json), [`results_modal_b300.json`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/results_modal_b300.json)):

<div class="bench-panel">
  <div class="visual-block-head">
    <div class="bench-block-title">Cross-Card SHA-256 Parity (RTX 5070 Ti &middot; NVIDIA B200 &middot; NVIDIA B300)</div>
    <span class="visual-scale-note">CUDA 13.5 &middot; zero PyTorch &middot; 0 B graph allocations</span>
  </div>
  <div class="digest-compare">
    <div class="digest-row">
      <span class="digest-card"><strong><code>mini_b4_l64</code></strong> (<code>rel_l2 = 0.018371</code>, <code>max_abs = 0.06416</code> vs. <code>float64</code>)</span>
      <code>97cb51c4efe5938d...</code>
    </div>
    <div class="digest-eq">3-way bit-exact &middot; RTX 5070 Ti (sm_120a) == B200 (sm_100f) == B300 (sm_100f)</div>
    <div class="digest-row">
      <span class="digest-card"><strong><code>mini_b16_l64</code></strong> (<code>rel_l2 = 0.017974</code>, <code>max_abs = 0.05957</code> vs. <code>float64</code>)</span>
      <code>6ce243f6cd17d0e4...</code>
    </div>
    <div class="digest-eq">3-way bit-exact &middot; RTX 5070 Ti (sm_120a) == B200 (sm_100f) == B300 (sm_100f)</div>
    <div class="digest-row">
      <span class="digest-card"><strong>5-step in-place <code>kv_lens</code> graph replay</strong> (<code>32 &rarr; 37</code>, 5/5 0-bit eager parity)</span>
      <code>2f5fcf497a723f82...</code>
    </div>
    <div class="digest-eq">3-way bit-exact &middot; RTX 5070 Ti (sm_120a) == B200 (sm_100f) == B300 (sm_100f)</div>
    <div class="digest-row">
      <span class="digest-card"><strong>Combined portable <code>sm_100f</code> bundle</strong> (all 4 checks incl. FP8 FA4 prefill <code>a28c7c11...</code>)</span>
      <code>d5f713f0b2bb01ef...</code>
    </div>
    <div class="digest-eq">4 / 4 bit-exact &middot; B200 == B300 (zero remote recompile, SLEEK_PTX_OFFLINE=1)</div>
  </div>
  <p class="bench-footnote">The FP8 <code>E4M3</code> FA4 prefill causal-isolation test perturbs future tokens in <code>v_bf16</code>, <code>v_scale</code>, and <code>v_fp8</code> and confirms <strong>0-bit</strong> leakage into earlier queries. Its digest matches bit-for-bit across B200 and B300 (<code>kv_block=128</code>, <code>a28c7c11f3afe899...</code>) and differs only as expected from desktop <code>sm_120a</code>, which uses <code>kv_block=64</code>.</p>
</div>

### What an Independent Adversarial Audit Caught Before Cloud Dispatch

Before spending a cent on Modal, an independent read-only adversarial audit inspected every PTX kernel, host wrapper, and Modal runner script. It flagged **0 critical, 1 high, 5 medium, and 5 low** findings — all **11 fixed and locked behind regression tests** (`13/13` passing in [`test_deepseek_v3_block.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/test_deepseek_v3_block.py) under `SLEEK_DSL_BLOCK=torch`) prior to cloud execution:

- **Misaligned vector copy guard (`gather_rows_bf16`, High):** The fast 4-byte `.b32` vectorised copy originally assumed even row offsets. On an odd hidden width (`D ≥ 3`), odd row starts become 2-byte aligned and fault on `.b32` loads. We added an explicit 4-byte pointer-alignment check with a `.u16` scalar fallback and regression-tested `D=129`.
- **Degenerate `NaN` / `-inf` router tie-breaking (`moe_topk_route_and_csr`, Medium):** Using `-inf` as a "visited expert" sentinel meant a row containing `-inf` or `NaN` logits could re-select expert `0` multiple times, corrupting CSR counts. Replacing the sentinel with explicit shared-memory `smem_used` flags, strict `NaN` propagation, and a warp sync at the token loop boundary eliminated duplicate expert `0` indices across both PTX and the NumPy oracle.
- **Arbitrary stride & bounds hardening (`mla_append_kv` + verification harness, Medium):** Replaced fixed vectorised `k_pe` stores with safe coalesced `.u16` pairs supporting odd strides (tested at stride `65`), added 16-byte `c_kv` alignment and out-of-range block/length guards (`kv_lens ≤ 0`, `lblk ≥ max_blocks`, invalid physical block IDs), added `v_fp8` future-token perturbation to causal isolation, and enforced a hard `--max-usd` wall-clock timeout cap inside [`run_modal_b200_b300.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/run_modal_b200_b300.py).

---

## Act 4: Measured Across Three Blackwell Cards — And an Honest Discovery at `B=1` {#act4-three-blackwell-cards}

With every kernel verified at `0 B` spills and `13/13` local tests green, we benchmarked the `v3_layer` preset (`171.42 MiB` FP8 weights, cold L2 flushes: `64 MB` on RTX 5070 Ti, `128 MB` on B200/B300) and FP8 `E4M3` causal FA4 prefill (`4 × 32 × 4096 × 128`, `per_block` V-scale, `bf16_diagonal_band=True`) across all three Blackwell GPUs (compare against our live single-kernel baselines on [`/benchmarks/`](/benchmarks/)):

<div class="bench-panel bench-panel-wide">
  <div class="visual-block">
    <div class="visual-block-head">
      <div class="bench-block-title">DeepSeek-V3/R1 Block Across Three Blackwell GPUs (<code>v3_layer</code> &amp; FP8 FA4 Prefill)</div>
      <div class="visual-scale-note">Decode latencies in microseconds (lower is better) &middot; prefill in TF/s (higher is better) &middot; zero PyTorch</div>
    </div>
    <div class="bench-grid-3">
      <div class="gpu-card">
        <div class="gpu-card-head"><div class="gpu-card-title">RTX 5070 Ti</div><div class="gpu-card-meta">sm_120a &middot; 15.5 GiB &middot; GDDR7</div></div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">MLA Decode (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">1.00&times; base</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag">MLA</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">731.14 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">Full 27-Node Graph (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">16,711 tok/s</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag">Block</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:100%"></div></div><span class="bar-val">1,914.90 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">FP8 FA4 Prefill (<code>4&times;32&times;4096&times;128</code>)</span><span class="mini-pair-gain">1.00&times; base</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag">Prefill</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-base" style="width:45.6%"></div></div><span class="bar-val">75.41 TF/s</span></div>
          </div>
        </div>
      </div>
      <div class="gpu-card gpu-card-b200">
        <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B200</div><div class="gpu-card-meta">sm_100f &middot; 178.4 GiB &middot; HBM3e</div></div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">MLA Decode (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">1.72&times; faster</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">MLA</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:58.0%"></div></div><span class="bar-val bar-val-ok">424.03 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">Full 27-Node Graph (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">17,377 tok/s</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Block</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:96.2%"></div></div><span class="bar-val bar-val-ok">1,841.53 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">FP8 FA4 Prefill (<code>kv_stages=2</code>)</span><span class="mini-pair-gain">2.12&times; faster</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Prefill</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:96.8%"></div></div><span class="bar-val bar-val-ok">159.97 TF/s</span></div>
          </div>
        </div>
      </div>
      <div class="gpu-card gpu-card-b300">
        <div class="gpu-card-head"><div class="gpu-card-title">NVIDIA B300</div><div class="gpu-card-meta">sm_100f portable &middot; 267.7 GiB</div></div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">MLA Decode (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">1.78&times; faster</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">MLA</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:56.3%"></div></div><span class="bar-val bar-val-ok">411.65 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">Full 27-Node Graph (<code>B=32, L=2048</code>)</span><span class="mini-pair-gain">17,952 tok/s</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Block</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:93.1%"></div></div><span class="bar-val bar-val-ok">1,782.49 &mu;s</span></div>
          </div>
        </div>
        <div class="mini-pair">
          <div class="mini-pair-top"><span class="mini-pair-name">FP8 FA4 Prefill (<code>kv_stages=2</code>)</span><span class="mini-pair-gain">2.19&times; faster</span></div>
          <div class="mini-pair-bars">
            <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Prefill</span><div class="mini-bar-track"><div class="mini-bar-fill mini-bar-fill-ok" style="width:100%"></div></div><span class="bar-val bar-val-ok">165.29 TF/s</span></div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>

### Full Decode Sweep (`v3_layer`, 27-Node Single `CUDAGraph`)

| Batch (`B`) | Seq (`L`) | RTX 5070 Ti<br><span class="th-unit">Graph (vs. eager)</span> | NVIDIA B200<br><span class="th-unit">Graph wall</span> | NVIDIA B300<br><span class="th-unit">Graph wall</span> | B300<br><span class="th-unit">Tok/s</span> | MLA Decode<br><span class="th-unit">5070 Ti / B200 / B300</span> | MoE FP8 FFN<br><span class="th-unit">5070 Ti / B200 / B300</span> | MLA Cache<br><span class="th-unit">21.33× vs. MHA</span> |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `512` | `663.45 µs` (`1.66×`) | **`567.91 µs`** | `766.15 µs` | `1,305` | `40.96` / `55.30` / `53.25 µs` | `366.59` / `512.00` / `501.79 µs` | `0.58 MiB` |
| `1` | `2048` | `765.96 µs` (`1.43×`) | **`702.82 µs`** | `951.31 µs` | `1,051` | `145.41` / `190.46` / `184.32 µs` | `368.64` / `510.18` / `501.79 µs` | `2.27 MiB` |
| `8` | `512` | **`765.01 µs`** (`1.43×`) | `895.46 µs` | `863.45 µs` | `9,265` | `59.39` / `59.62` / `57.34 µs` | `454.66` / `549.09` / `536.61 µs` | `4.64 MiB` |
| `8` | `2048` | **`908.56 µs`** (`1.27×`) | `1,047.54 µs` | `1,010.40 µs` | `7,918` | `200.70` / `212.99` / `204.83 µs` | `454.66` / `550.78` / `536.61 µs` | `18.14 MiB` |
| `32` | `512` | **`1,355.86 µs`** (`1.19×`) | `1,525.07 µs` | `1,479.51 µs` | **`21,629`** | `186.37` / `116.61` / **`110.59 µs`** | `942.08` / `1,140.70` / `1,114.14 µs` | `18.56 MiB` |
| `32` | `2048` | `1,914.90 µs` (`1.13×`) | `1,841.53 µs` | **`1,782.49 µs`** | **`17,952`** | `731.14` / `424.03` / **`411.65 µs`** | `944.13` / `1,140.74` / `1,113.98 µs` | `72.56 MiB` |

### An Honest Hardware Discovery at `B=1` (And Why It Drove Our Next Kernel)

Look closely at the top row (`B=1, L=512`) and the `MoE FP8 FFN` column. On desktop RTX 5070 Ti, capturing the 27-node graph slashes eager wall latency from `1,102.63 µs` down to **`663.45 µs` (`1.66×` faster)** by erasing 27 sequential Python-to-CUDA launch gaps. Yet on the much larger data-centre cards, that same `B=1, L=512` block takes `567.91 µs` on B200 and **`766.15 µs` on B300** — slower than a desktop 5070 Ti!

Why does a `267.7 GiB` B300 lose to a desktop GeForce card at `B=1` whilst beating it by **`1.78×`** on absorbed MLA decode (`731.14 → 411.65 µs`) and **`2.19×`** on FP8 FA4 prefill (`75.41 → 165.29 TF/s`)?

The component timings tell the whole story without guesswork:
- At `B=1, L=512`, `moe_fp8_ffn` alone accounts for **`501.79 µs`** on B300 and **`512.00 µs`** on B200 (versus `366.59 µs` on RTX 5070 Ti). With `B=1` and `top_k=4` across `16` experts, **only one token hits four active experts** — an effective matrix height of **`M=1`** per expert! Even at `B=32`, each expert averages just `8` rows (`K=2048, N=1024`), where `moe_fp8_ffn` still consumes `1,113.98 µs` on B300.
- Our 2-CTA {{< term "tcgen05" >}} FP8 blockwise GEMM uses `256×256` output tiles designed for large compute-bound shapes. At `M=1..8` per expert, each expert spawns only a tiny handful of CTAs across a 148-SM dual-die B200/B300, leaving almost the entire chip idle whilst paying data-centre 2-CTA cluster setup and kernel-launch overhead.
- Confirming the diagnosis, sweeping `tcgen05` pipeline depth from `ab_stages=4` to `ab_stages=6` moved total block time by under `0.2%` (`1,785.73 µs` vs. `1,781.89 µs` at `B=32, L=2048`, and `2,199.58 µs` vs. `2,199.55 µs` at `B=64, L=512` on B300). No amount of mainloop pipelining fixes an under-occupied grid when `M` is tiny.

Reporting that bottleneck honestly paid off immediately: it directly motivated our very next engineering round on [Blackwell Split-K GEMMs with 2-D TMA Reduce-Store](/blog/blackwell-splitk-tma-reduce-store/), slicing the inner `K` dimension across idle SMs via {{< term "split-k" >}} and hardware {{< term "tma" >}} reduction so tall-skinny decode GEMMs saturate every SM on B200 and B300.

---

## Act 5: Exact `$0.1437` Modal Spend Receipt & `$0.00` Local Reproduction {#act5-receipt-and-reproduce}

We followed Sleek's strict three-stage air-gapped cloud workflow in [`run_modal_b200_b300.py`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/run_modal_b200_b300.py):

1. **Stage 1 — Local CPU Precompile (`$0.00`):** `--build-only` compiled all **23 portable `sm_100f` cubins** (the 8 helper variants plus Sleek's MLA, blockwise FP8, and FP8 FA4 kernels) into a **`547.3 KiB`** offline cache, enforcing `allow_spill=False` and `sleek-ptx` `fence_lint` on every binary.
2. **Stage 2 — Local Offline Dry-Run (`$0.00`):** `--local-dry-run` built the matching `sm_120a` bundle and executed the exact cloud worker on our desktop RTX 5070 Ti with `SLEEK_PTX_OFFLINE=1` and cleared caches, proving a 100% cache hit before booting any remote container.
3. **Stage 3 — Bare-Container Cloud Verification (`$0.1437`):** `--run --gpus B200 B300 --max-usd 0.35` shipped the `547.3 KiB` `sm_100f` bundle to bare `nvidia/cuda:13.5.1-base-ubuntu24.04` containers (`SLEEK_PTX_OFFLINE=1`, `SLEEK_DSL_BLOCK=torch`, zero remote compilation). Both GPUs passed on the **first try with zero retries**:

| Modal Run | Target Silicon | Modal Wall | GPU Worker | Rate | Est. Cost | What Was Verified |
|---|---|---:|---:|---:|---:|---|
| `B200` (`sm_100f` bundle) | `1× NVIDIA B200` (`178.4 GiB`, `sm_100`) | `48.27 s` | `13.85 s` | `$0.0021/s` | **`$0.1014`** | Float64 oracle (`B=4, 16`), 5-step `kv_lens` graph, `v3_layer` sweep, `ab_stages` 4 vs. 6, FP8 FA4 prefill |
| `B300` (`sm_100f` bundle) | `1× NVIDIA B300 SXM6 AC` (`267.7 GiB`, `sm_103`) | `16.93 s` | `9.39 s` | `$0.0025/s` | **`$0.0423`** | Same 23-cubin `sm_100f` bundle (0 recompiles), 4/4 bit-exact `B200 == B300` (`d5f713f0...`), full sweep |
| **Total Cloud Spend** | **B200 + B300 (1st-try pass, 0 retries)** | **`65.20 s`** | **`23.24 s`** | — | **`$0.1437`** | **Zero PyTorch · 0 remote compiles · 0 B spills** |

### Reproduce Locally (`$0.00`)

All source files, tests, benchmarks, and raw JSON receipts live in [`sleek-experiments/deepseek-v3-block/`](https://github.com/ologan/sleek-experiments/tree/main/deepseek-v3-block) ([`README.md`](https://github.com/ologan/sleek-experiments/blob/main/deepseek-v3-block/README.md)) and require only `ologan-sleek >= 0.1.4` and NumPy (zero PyTorch):

```bash
# 1. Pure-CPU 0 B-spill + fence_lint + float64 oracle tests ($0.00, no GPU required)
SLEEK_DSL_BLOCK=torch pytest -q test_deepseek_v3_block.py -m "not gpu"

# 2. Live local Blackwell GPU tests (13/13 total across CPU + GPU)
SLEEK_DSL_BLOCK=torch pytest -q test_deepseek_v3_block.py -m gpu

# 3. Full local benchmark & accuracy report -> results_rtx5070ti.json
SLEEK_DSL_BLOCK=torch python bench_deepseek_v3_block.py

# 4. Stage 1 & 2 offline bundle preflight ($0.00)
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --build-only
SLEEK_DSL_BLOCK=torch python run_modal_b200_b300.py --local-dry-run

# 5. Optional Stage 3 live Modal B200 & B300 verification (hard $0.35 budget cap)
python run_modal_b200_b300.py --run --gpus B200 B300 --max-usd 0.35
```
