---
title: "Benchmarks"
description: "Reproducible NVIDIA Blackwell benchmarks for Sleek (RTX 5070 Ti, RTX 5090, RTX PRO 6000, B200, B300) and head-to-head sleek.torch comparisons, auto-generated from versioned JSON."
wide: true
---

The primary release tables below (`{{< fact "v_version" >}}` footprint, local RTX 5070 Ti, and committed B200/B300 records) are rendered automatically from Sleek's versioned release benchmark artefact
(`results/benchmarks/v<version>.json` &rarr; `data/benchmarks.json`), while the RTX 5090 snapshot and multi-GPU deep-dive tables summarise committed release and study receipts. We publish both where Sleek
beats or matches hand-tuned libraries and where it currently lags, alongside the exact commands to reproduce every row
on your own workstation or a bare Modal B200/B300 container.

{{< benchmark-tables >}}

{{< benchmark-next-h2 "RTX 5090 (575 W) Reference Snapshot" >}}

Measured on a stock **`575 W` NVIDIA GeForce RTX 5090** (`sm_120a`, `170` SMs, `96 MiB` L2, `CUDA 13.4`, `sleek 0.3.1`, Python `3.14.11`, zero PyTorch loaded; cold subprocess startup `14.2 ms` `import sleek`, `47.7 ms` `sleek.cuda`, `65.1 ms` `sleek_ptx`, `108.9 ms` `sleek.Tensor` + NumPy). Every row comes directly from the committed release snapshots `results/benchmarks/v0.3.1_rtx5090.json` and `results/benchmarks/v0.3.1_embeddings_rtx5090.json`.

### Core kernels, parameterised graphs &amp; inference (`v0.3.1_rtx5090.json`) {#rtx5090-core-kernels}

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Workload</th>
      <th>Shape / Config</th>
      <th class="num">Median<br><span class="th-unit">(µs / ms)</span></th>
      <th class="num">Throughput / Speedup</th>
      <th>Audit</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>bf16_gemm</code></td>
      <td class="nowrap"><code>2048×2048×2048</code><br><span class="cmp-note"><code>4096×4096×4096</code></span></td>
      <td class="num"><strong>96.99 µs</strong><br><span class="cmp-note">654.08 µs</span></td>
      <td class="num cell-good-2"><strong>177.1 TF/s</strong><br><span class="cmp-note">210.1 TF/s</span></td>
      <td class="cell-good-1">BF16 · zero PyTorch</td>
    </tr>
    <tr>
      <td><code>sleek.attention</code><br><span class="cmp-note">Prefix-LM(256)+Softcap(30)</span></td>
      <td class="nowrap"><code>B=2, Hq=8, Hkv=2, T=2048, D=64</code><br><span class="cmp-note"><code>D=128</code></span></td>
      <td class="num"><strong>87.41 µs</strong><br><span class="cmp-note">156.93 µs</span></td>
      <td class="num cell-good-2"><strong>105.2 eff. TF/s</strong><br><span class="cmp-note">114.2 eff. TF/s</span></td>
      <td class="cell-good-1"><code>0 B</code> spill · <code>REG=192</code><br><span class="cmp-note"><code>0 B</code> spill · <code>REG=198</code></span></td>
    </tr>
    <tr>
      <td>Static-slab Autograd<br><span class="cmp-note">fwd+bwd+AdamW · <code>CUDAGraph</code></span></td>
      <td class="nowrap"><code>rms_norm</code> / <code>add_rms_norm</code> / <code>layer_norm</code> <code>[1024, 2048]</code><br><span class="cmp-note"><code>cross_entropy</code> saved-LSE <code>[256, 4096]</code></span></td>
      <td class="num"><strong>50.74</strong> / <strong>55.74</strong> / <strong>63.06 µs</strong><br><span class="cmp-note">55.09 µs</span></td>
      <td class="num cell-good-1">18,436.0 / 22,532.0 / 18,440.0 KiB<br><span class="cmp-note">6,145.2 KiB (0 allocs)</span></td>
      <td class="cell-good-1"><code>CUDAGraph</code> · BF16</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.ops.mamba2_ssd_chunk_scan</code></td>
      <td class="nowrap"><code>B=2, T=1024, H=32, P=64, N=64, C=64</code></td>
      <td class="num"><strong>36.13 µs</strong></td>
      <td class="num cell-good-2"><strong>56.68 M tok/s</strong></td>
      <td class="cell-good-1">BF16 fwd · CuTe AOT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.ops.splitk_bf16_gemm</code></td>
      <td class="nowrap"><code>M=8, N=1024, K=16384, split_k=16</code><br><span class="cmp-note">deterministic / <code>tma_reduce</code></span></td>
      <td class="num"><strong>9.32 µs</strong><br><span class="cmp-note">9.42 µs</span></td>
      <td class="num cell-good-3"><strong>3,630.1 GB/s</strong><br><span class="cmp-note">3,591.6 GB/s</span></td>
      <td class="cell-good-1">det / 2-D TMA reduce</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.ops.fp8_blockwise_gemm</code></td>
      <td class="nowrap"><code>2048×2048×2048</code><br><span class="cmp-note"><code>1×128 × 128×128</code> E4M3</span></td>
      <td class="num"><strong>54.43 µs</strong></td>
      <td class="num cell-good-2"><strong>315.6 TF/s</strong></td>
      <td class="cell-good-1">FP8 E4M3 · CuTe AOT</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.ops.splitk_fp8_blockwise_gemm</code></td>
      <td class="nowrap"><code>M=8, N=1024, K=16384, split_k=16</code></td>
      <td class="num"><strong>6.55 µs</strong></td>
      <td class="num cell-good-3"><strong>2,583.9 GB/s</strong></td>
      <td class="cell-good-1">deterministic · E4M3</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.ops.mla_paged_decode</code></td>
      <td class="nowrap"><code>B=8, H=32, L=1024, D_lat=512, D_rope=64</code></td>
      <td class="num"><strong>56.14 µs</strong></td>
      <td class="num cell-good-1"><strong>168.1 GB/s</strong></td>
      <td class="cell-good-1">BF16 absorbed</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek.quant.w4a16_linear</code></td>
      <td class="nowrap"><code>B=4, K=4096, N=4096</code><br><span class="cmp-note">NVFP4 <code>gs=64</code> decode</span></td>
      <td class="num"><strong>8.12 µs</strong></td>
      <td class="num cell-good-2"><strong>1,097.6 GB/s</strong></td>
      <td class="cell-good-1">W4A16 NVFP4</td>
    </tr>
    <tr>
      <td><code>ParameterizedGraph</code> SwiGLU<br><span class="cmp-note">rotating-pool BF16 TMA · 9 patches · L2 flush</span></td>
      <td class="nowrap"><code>M=512, K=1024, F=2048</code></td>
      <td class="num">288.4 → <strong>129.6 µs</strong></td>
      <td class="num cell-good-3"><strong>2.23×</strong></td>
      <td class="cell-good-1">0-bit diff</td>
    </tr>
    <tr>
      <td><strong><code>SmolLM2-135M</code></strong><br><span class="cmp-note"><code>llama</code> · <code>256.6 MiB</code> · <code>213</code> kernels/tok</span></td>
      <td class="nowrap">prefill 512<br><span class="cmp-note">decode 128 (<code>CUDAGraph</code>)</span></td>
      <td class="num"><strong>4.96 ms</strong><br><span class="cmp-note">0.737 ms/tok</span></td>
      <td class="num cell-good-2"><strong>103,226 tok/s</strong><br><span class="cmp-note">1,357.2 tok/s</span></td>
      <td class="cell-good-1">zero PyTorch</td>
    </tr>
  </tbody>
</table>
</div>

### Zero-PyTorch embeddings &amp; reranking (`v0.3.1_embeddings_rtx5090.json`) {#rtx5090-embeddings}

Measured on the same stock `575 W` RTX 5090 (`CUDA 13.4`, `sm_120a`, `SLEEK_DSL_BLOCK=torch`, `0` PyTorch loaded; CUDA-graph replay GPU timing plus end-to-end `score_pairs()` wall-clock timing for the reranker). See [Embeddings &amp; Reranking](/docs/guides/embeddings-and-reranking/) for full sweeps and CPU VRAM planning:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Model</th>
      <th class="num">Weights<br><span class="th-unit">(MiB)</span></th>
      <th><code>B=1</code> Latency<br><span class="th-unit">GPU replay</span></th>
      <th>Batched Throughput<br><span class="th-unit">GPU replay (+ E2E rerank)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>BAAI/bge-small-en-v1.5</code><br><span class="cmp-note"><code>bert</code> · <code>cls</code> · <code>H=384</code></span></td>
      <td class="num nowrap"><strong>63.4 MiB</strong><br><span class="cmp-note">331.0 MiB w/ WS</span></td>
      <td class="nowrap"><strong>0.842 ms</strong> · <code>L=128</code><br><span class="cmp-note">1,188 docs/s · 152.0k tok/s</span></td>
      <td class="cell-good-2 nowrap"><strong>2,669 docs/s</strong> · <code>B=64, L=128</code><br><span class="cmp-note">23.98 ms · 341.6k tok/s</span></td>
    </tr>
    <tr>
      <td><code>Qwen/Qwen3-Embedding-0.6B</code><br><span class="cmp-note"><code>qwen3</code> · <code>last_token</code> · <code>0 B</code> KV/logits</span></td>
      <td class="num nowrap"><strong>1,136.4 MiB</strong><br><span class="cmp-note">1.11 GiB (1,759.1 MiB w/ WS)</span></td>
      <td class="nowrap"><strong>1.626 ms</strong> · <code>L=128</code><br><span class="cmp-note">615 docs/s · 78.7k tok/s</span></td>
      <td class="cell-good-2 nowrap"><strong>1,466 docs/s</strong> · <code>B=32, L=128, dim=256</code><br><span class="cmp-note">21.83 ms · 187.6k tok/s</span></td>
    </tr>
    <tr>
      <td><code>Qwen/Qwen3-Reranker-0.6B</code><br><span class="cmp-note"><code>qwen3</code> · <code>4 KiB</code> 2-row head · <code>0 B</code> KV</span></td>
      <td class="num nowrap"><strong>1,136.4 MiB</strong><br><span class="cmp-note">1.11 GiB (1,759.3 MiB w/ WS)</span></td>
      <td class="nowrap"><strong>1.96 ms</strong> · <code>T=160</code><br><span class="cmp-note">510 pairs/s GPU · 381 E2E</span></td>
      <td class="cell-good-2 nowrap"><strong>1,158 pairs/s</strong> GPU · <code>B=64, T=160</code><br><span class="cmp-note">55.29 ms GPU · 1,083 pairs/s E2E</span></td>
    </tr>
  </tbody>
</table>
</div>

{{< benchmark-next-h2 "Deep-dive Blackwell studies & multi-GPU highlights" 1 >}}

Alongside the auto-generated `{{< fact "v_version" >}}` release tables above, our published Blackwell engineering studies (with full reproducible scripts in [`sleek-experiments`](https://github.com/ologan/sleek-experiments)) verify the following data-centre and multi-GPU workloads across **RTX 5070 Ti** (`sm_120a`), **RTX 5090** (`sm_120a`), **RTX PRO 6000 WS** (`sm_120a`), **NVIDIA B200** (`sm_100f`), **NVIDIA B300** (`sm_100f`), and **`2× NVIDIA B200`** NVLink 5 with `0 B` stack spills and zero PyTorch imported:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Workload</th>
      <th>Verified Silicon Result</th>
      <th>Cross-Card Parity</th>
      <th>Deep Dive</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>2-CTA <code>tcgen05</code> FP8 Blockwise GEMM &amp; MoE</strong></td>
      <td class="cell-good-3"><strong>1,484 TF/s</strong> dense (<code>5.0&times;</code> vs warp-MMA) &middot; <strong>1,388 TF/s</strong> MoE on B300 (<code>1,418</code> / <code>1,341 TF/s</code> B200)</td>
      <td class="cell-good-1">Bit-exact <code>B200 == B300</code></td>
      <td><a href="/blog/peled-por-schedule-synthesis-and-rubin-sm107f/">Peled-POR &amp; Rubin</a></td>
    </tr>
    <tr>
      <td><strong>Peled-POR Synthesised FP8 FA4 (<code>kv_stages=2</code>)</strong></td>
      <td class="cell-good-3"><strong>584 / 839 TF/s</strong> causal/bidir B300 (<code>556 / 798 TF/s</code> B200; <strong>1.56&times;&ndash;1.64&times;</strong> via 2 CTAs/SM)</td>
      <td class="cell-good-1">0-bit exact + <code>bf16_diag</code></td>
      <td><a href="/blog/peled-por-schedule-synthesis-and-rubin-sm107f/">Peled-POR &amp; Rubin</a></td>
    </tr>
    <tr>
      <td><strong>Deterministic <code>D=256</code> Attention Backward</strong></td>
      <td class="cell-good-2"><strong>302.2 TF/s</strong> B300 / <strong>285.7 TF/s</strong> B200 (100% parity with nondet; 5/5 variants)</td>
      <td class="cell-good-1">Bit-exact <code>B200 == B300</code></td>
      <td><a href="/blog/peled-por-schedule-synthesis-and-rubin-sm107f/">Peled-POR &amp; Rubin</a></td>
    </tr>
    <tr>
      <td><strong>Mamba-2 SSD Prefill, Decode &amp; 9-Grad Backward</strong></td>
      <td class="cell-good-3"><strong>15.21 M tok/s</strong> prefill &middot; <strong>4,980 GB/s</strong> decode (<code>6.60&times;</code>) &middot; <strong>5.167 ms</strong> fwd+bwd B300 (<code>3.28&times;</code>)</td>
      <td class="cell-good-1">32/32 digests 3-way exact</td>
      <td><a href="/blog/mamba2-ssd-fwd-bwd-pure-ptx-blackwell/">Mamba-2 SSD fwd+bwd</a></td>
    </tr>
    <tr>
      <td><strong>Split-K GEMMs + 2-D Hardware TMA Reduce-Store</strong></td>
      <td class="cell-good-3"><strong>2.42&times;&ndash;6.46&times;</strong> faster on all 10 decode shapes (up to <strong>3,297 GB/s</strong> BF16 &amp; <strong>2,541 GB/s</strong> FP8 B300)</td>
      <td class="cell-good-1">4/4 det 3-way exact &middot; <code>0.0</code> L2 TMA</td>
      <td><a href="/blog/blackwell-splitk-tma-reduce-store/">Split-K &amp; 2-D TMA</a></td>
    </tr>
    <tr>
      <td><strong><code>2&times; B200</code> NVLink 5 <code>TP=2</code> Serving &amp; Static-Slab DDP</strong></td>
      <td class="cell-good-2"><code>TP=2</code> <strong>64/64</strong> parity (<code>419.7</code> / <code>435.7 &mu;s</code>) &middot; DDP <strong>0.1522 ms/step</strong> &middot; IPC <code>multimem</code> <strong>30.0 &mu;s</strong></td>
      <td class="cell-good-1"><code>rank0 == rank1</code> &middot; 0 allocs</td>
      <td><a href="/blog/tp2-nvlink5-serving-ddp-and-sleek-serve/">TP=2, DDP &amp; sleek serve</a></td>
    </tr>
    <tr>
      <td><strong>DeepSeek-V3/R1 Block (<code>sleek-experiments</code>)</strong></td>
      <td class="cell-good-2">1 27-node <code>CUDAGraph</code> · <strong>21.33× / 85.33×</strong> KV compression · MLA <strong>1.78×</strong> &amp; FA4 <strong>2.19×</strong> B300</td>
      <td class="cell-good-1">3/3 decode 3-way exact</td>
      <td><a href="/blog/deepseek-v3-block-zero-pytorch-blackwell/">DeepSeek-V3/R1 Block</a></td>
    </tr>
    <tr>
      <td><strong>NVIDIA Dory 2.0 4B Serving (<code>{{< fact "v_version" >}}</code>)</strong></td>
      <td class="cell-good-3"><strong>250.5 tok/s</strong> <code>k=3</code> on RTX 5090 (600 W) · <strong>31.2k tok/s</strong> batched prefill (<code>k=2</code>) · <strong>1,664</strong> sessions / <strong>23.2k tok/s</strong> paged FP8 (<code>k=1</code>) on 96 GiB PRO 6000 WS · <strong>64K</strong> context on 8 GB RTX 5060 (<code>103.5 tok/s</code>)</td>
      <td class="cell-good-1">RTX 5060 / 5070 Ti / 5090 / PRO 6000 WS · PDL 100% (<code>B=1, 4–8, 16</code>) · <code>0-bit</code> det split-K</td>
      <td><a href="/projects/dory2-4b/">Dory 2.0 on Sleek</a></td>
    </tr>
  </tbody>
</table>
</div>

## Reproduce locally in one command

Run the torch-free Sleek release benchmark suite on any NVIDIA Blackwell GPU (`sm_120a`, `sm_100f`, or `sm_103f`).
Pass `--with-torch` in an environment with PyTorch to include the opt-in head-to-head `sleek.torch` comparison table:

```bash
pip install ologan-sleek
git clone https://github.com/ologan/sleek.git && cd sleek
python scripts/run_release_benchmarks.py --out results/benchmarks/local.json
```

To verify or benchmark any individual kernel on a cloud B200 or B300 container without installing PyTorch remotely
(typically `$0.02–$0.10` per run, guarded by `--max-usd`):

```bash
sleek inspect bf16_gemm --target sm_100f                                  # CPU static audit ($0.00)
sleek bench bf16_gemm --backend modal:B200 --max-usd 0.25                 # single bare container
sleek bench attn_prefill_tc_gqa_b128_d128 --backend modal:B300 --max-usd 0.25
```

## Methodology &amp; honest caveats

- **Zero silent drift:** Every Sleek kernel is checked on CPU for `0 B` local-memory stack spills and static
  `sleek-ptx` synchronisation lint before execution, and validated against an independent numerical oracle before
  timing.
- **Prior Snowflake FastKernels evaluation (`v0.1.3` / `v0.2.3`):** In our standalone L1/L2 FastKernels benchmark
  (not re-run in the `v{{< fact "version" >}}` snapshot), Sleek's single-pass `cta_rows` row-reduction emitter beat `torch.compile`
  across all `C = 4096` norms and softmaxes (`rms_norm_native` `1.52×`, `layer_norm` `1.53×`, `softmax` `1.53×`,
  `log_softmax` `1.52×`, overall {{< fact "fastkernels_total" >}}-task geomean **`{{< fact "fastkernels_geomean_eager" >}}×` vs. eager / `{{< fact "fastkernels_geomean_compile" >}}×` vs.
  `torch.compile`**, `0 B` spills). The lone task where Sleek trailed was `dense_attention_causal` (`0.82×` vs. eager /
  `0.90×` vs. `torch.compile`), comparing a 4-line open DSL kernel against NVIDIA's closed-source cuDNN 9.19
  FlashAttention on `sm_120a`; on custom `sleek.attention` (Prefix-LM + logit softcapping), Sleek runs `1.20×–1.43×`
  faster than `torch.compile(flex_attention)` on the same card. In that harness, Sleek kernels ran via pre-prepared
  launch handles on a 4-slot shifting pool and compared `(B, H, S, D)` bodies against `(B, S, H, D)` inputs.
- **Head-to-head `sleek.torch` fwd+bwd notes (`v{{< fact "version" >}}` table above):** On `sm_120a`, `sleek.torch.cross_entropy` runs
  **`2.84×`** faster than PyTorch eager (`15.33` vs. `43.53 µs`), `sleek.torch.add_rms_norm` runs **`1.22×`** faster
  (`36.52` vs. `44.65 µs`), `sleek.torch.swiglu` runs **`1.27×`** faster (`69.78` vs. `88.87 µs`),
  `sleek.torch.mamba2_ssd_chunk_scan` runs **`7.70×`** faster (`469.04` vs. `3,613.36 µs`), and blockwise FP8
  decode/dense GEMMs run **`42.75×`** / **`3.02×`** faster. Zero-copy Triangle Attention fwd+bwd (`B=64, H=4, T=256,
  D=64`) reaches **`0.87×`** (`781.17` vs. `683.24 µs`) while cutting peak VRAM by **`-12.0%`** (`511.5` vs.
  `581.1 MiB`), reaches **`0.98×`** (`1,338.62` vs. `1,312.81 µs`, **`-30.8%`** VRAM `563.1` vs. `814.2 MiB`) at
  `T=512` fwd, and completes the 16 GB OOM-boundary probe (`B=512, T=2048`) in `2,589.0 MiB` where PyTorch OOMs
  (scaling to `1.58×–1.85×` faster and `128–1,024 MiB` saved in our
  [Triangle Attention study](/blog/triangle-attention-on-sleek/)). Where Sleek trails on `sm_120a` — dense causal GQA
  backward (`0.72×`, `424.04` vs. `306.08 µs` vs. PyTorch's non-deterministic cuDNN Flash backward), chunked
  `Linear + Cross-Entropy` (`0.68×`, `-15.1%` peak VRAM `528.0` vs. `622.0 MiB`), and `B=8` absorbed MLA decode
  (`0.42×` on RTX 5070 Ti vs. `1.78×` on B300) — Sleek's open bit-deterministic kernels keep `0 B` spills, `0`-copy
  DLPack, and `torch.compile(fullgraph=True)` compatibility.
- **Data-centre B200/B300 rows:** Imported from Sleek's committed Modal verification ledger; every row includes the
  exact `sleek bench` command to re-measure on your own Modal account.
