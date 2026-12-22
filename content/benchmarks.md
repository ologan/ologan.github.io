---
title: "Benchmarks"
description: "Reproducible NVIDIA Blackwell benchmarks for Sleek (RTX 5070 Ti, B200, B300) and independent Snowflake FastKernels evaluation, auto-generated from versioned JSON."
wide: true
---

Every table on this page is rendered automatically from Sleek's versioned release benchmark artefact
(`results/benchmarks/v<version>.json` &rarr; `data/benchmarks.json`), never hand-copied. We publish both where Sleek
beats or matches hand-tuned libraries and where it currently lags, alongside the exact commands to reproduce every row
on your own workstation or a bare Modal B200/B300 container.

{{< benchmark-tables >}}

## 5. Latest verified `dev` Blackwell highlights (post-`{{< fact "version" >}}`, pre-release)

Alongside the tagged `{{< fact "v_version" >}}` release snapshot above, recent engineering rounds on `dev` (and the standalone [`sleek-experiments`](https://github.com/ologan/sleek-experiments) repo) have been verified live across **RTX 5070 Ti** (`sm_120a`), **NVIDIA B200** (`sm_100f`), **NVIDIA B300** (`sm_100f`), and **`2× NVIDIA B200`** NVLink 5 with `0 B` stack spills and zero PyTorch imported:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Capability (<code>dev</code>)</th>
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
      <td class="cell-good-2">1 27-node <code>CUDAGraph</code> &middot; <strong>21.33&times; / 85.33&times;</strong> KV compression &middot; MLA <strong>1.78&times;</strong> &amp; FA4 <strong>2.19&times;</strong> B300</td>
      <td class="cell-good-1">3/3 decode 3-way exact</td>
      <td><a href="/blog/deepseek-v3-block-zero-pytorch-blackwell/">DeepSeek-V3/R1 Block</a></td>
    </tr>
  </tbody>
</table>
</div>

These `dev` results will fold into the next versioned release snapshot JSON (`results/benchmarks/vX.Y.Z.json`) when the next release is tagged.

## Reproduce locally in one command

Run the torch-free Sleek release benchmark suite on any NVIDIA Blackwell GPU (`sm_120a`, `sm_100f`, or `sm_103f`).
Pass `--with-torch` in an environment with PyTorch to include the opt-in head-to-head `sleek.torch` comparison table:

```bash
pip install "ologan-sleek[compile]"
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
- **Where Sleek wins and where it lags in FastKernels:** With `v0.1.3`'s single-pass `cta_rows` row-reduction emitter,
  Sleek beats `torch.compile` across all `C = 4096` norms and softmaxes (`rms_norm_native` `1.52×`, `layer_norm`
  `1.53×`, `softmax` `1.53×`, `log_softmax` `1.52×`, overall {{< fact "fastkernels_total" >}}-task geomean **`{{< fact "fastkernels_geomean_eager" >}}×` vs. eager / `{{< fact "fastkernels_geomean_compile" >}}×` vs.
  `torch.compile`**, `0 B` spills). The lone task where Sleek trails is `dense_attention_causal` (`0.82×` vs. eager /
  `0.90×` vs. `torch.compile`), where Sleek's 4-line open DSL kernel is compared directly against NVIDIA's closed-source
  cuDNN 9.19 FlashAttention on `sm_120a`; on custom `sleek.attention` (Prefix-LM + logit softcapping), Sleek runs
  `1.20×–1.43×` faster than `torch.compile(flex_attention)` on the same card.
- **Layout &amp; dispatch notes:** In the `FastKernels` harness, Sleek kernels are invoked via pre-prepared `Launch`
  handles on the 4-slot shifting memory pool (matching Sleek's arena/CUDA-graph deployment model), and
  `dense_attention_causal` compares `(B, H, S, D)` Sleek kernel bodies against `(B, S, H, D)` FastKernels inputs
  (excluding the layout transpose). Full FastKernels L4 multi-model serving evaluations remain out of scope for now,
  even as `TP=2` continuous-batching serving and Static-Slab DDP landed on `dev` post-`{{< fact "version" >}}`.
- **Head-to-head `sleek.torch` fwd+bwd notes:** On `sm_120a`, `sleek.torch.cross_entropy` runs **`2.80×`** faster than
  PyTorch eager (`15.56` vs. `43.53 µs`), `sleek.torch.swiglu` runs **`1.29×`** faster (`68.06` vs. `87.80 µs`), and
  zero-copy Triangle Attention reaches `0.91×` (`748.43` vs. `681.42 µs`) while cutting peak VRAM by `-28.4%` (`175.5`
  vs. `245.1 MiB` even at `B=64, T=256`, scaling to `1.58×–1.85×` faster and `128–1,024 MiB` VRAM saved at larger
  protein lengths in our [Triangle Attention study](/blog/triangle-attention-on-sleek/)). On small-shape `Add+RMSNorm`
  (`0.92×`, `48.49` vs. `44.48 µs`) and dense causal GQA backward (`0.73×`, `414.02` vs. `300.28 µs` vs. PyTorch's
  non-deterministic cuDNN Flash backward), Sleek's open bit-deterministic `sm_120a` kernels sit close to PyTorch's
  closed-source cuDNN/CUDA kernels while keeping `0 B` spills, `0`-copy DLPack, and `torch.compile(fullgraph=True)`
  compatibility.
- **Data-centre B200/B300 rows:** Imported from Sleek's committed Modal verification ledger; every row includes the
  exact `sleek bench` command to re-measure on your own Modal account.
