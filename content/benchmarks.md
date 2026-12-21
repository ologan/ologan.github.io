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
  (excluding the layout transpose). Full FastKernels L4 multi-model serving evaluations remain out of scope until
  multi-GPU communication primitives land.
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
