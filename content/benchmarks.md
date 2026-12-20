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
*(Note: the snapshot above was captured on `dev` ahead of `v0.1.2` and includes `sleek.flex_attention`,
`ag.add_rms_norm`, `MobileLLM-R1-140M`, and `scripts/run_release_benchmarks.py`, which ship in `v0.1.2`.)*

```bash
pip install ologan-sleek nvidia-cutlass-dsl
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
- **Where Sleek currently lags in FastKernels:** At `C = 4096`, Sleek's streaming row-reduction kernels (`layer_norm`
  `0.80×`, `softmax` `0.75×`, `log_softmax` `0.78×` vs. `torch.compile`) re-read the row from L2/DRAM rather than
  keeping 4,096 elements in shared memory or fusing single-pass online reductions. On dense causal attention
  (`dense_attention_causal`, `0.82×`), Sleek's 4-line open DSL kernel is compared directly against NVIDIA's closed-source
  cuDNN 9.19 FlashAttention on `sm_120a`; on custom `FlexAttention` (Prefix-LM + logit softcapping), Sleek runs
  `1.20×–1.43×` faster than `torch.compile(flex_attention)` on the same card.
- **Layout &amp; dispatch notes:** In the `FastKernels` harness, Sleek kernels are invoked via pre-prepared `Launch`
  handles on the 4-slot shifting memory pool (matching Sleek's arena/CUDA-graph deployment model), and
  `dense_attention_causal` compares `(B, H, S, D)` Sleek kernel bodies against `(B, S, H, D)` FastKernels inputs
  (excluding the layout transpose). Full FastKernels L4 multi-model serving evaluations remain out of scope until
  multi-GPU communication primitives land.
- **Data-centre B200/B300 rows:** Imported from Sleek's committed Modal verification ledger; every row includes the
  exact `sleek bench` command to re-measure on your own Modal account.
