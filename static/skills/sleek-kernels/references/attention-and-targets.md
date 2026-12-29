# Blackwell Targets & 3-Tier Custom Attention Reference

## Blackwell Target Architecture Guide

| Target | Silicon | Execution / Instructions | Portability & Notes |
|---|---|---|---|
| `sm_120a` | GeForce Blackwell (RTX 50xx, RTX PRO 6000, Spark) | Warp MMA (`mma.sync`), no `tcgen05`/TMEM | Local workstation development, full attention forward **and** deterministic 3-kernel backward (`D=64/128/256`, arbitrary `T`, `0 B` stack, `fence_lint=pass`), & oracle verification (`$0.00`). |
| `sm_100f` | Datacenter Blackwell (B200 & B300) | 2-CTA `tcgen05` + 512-col TMEM + async TMA | **Portable default** for cloud: compiles once on CPU (`CUDA_VISIBLE_DEVICES=""`) and runs zero-recompile on both B200 (`sm_100a`) and B300 (`sm_103a`). |
| `sm_103f` | Native NVIDIA B300 | `tcgen05` + native `tcgen05.ld.red` max reductions | Compare against `sm_100f` in one B300 container via `--targets sm_100f,sm_103f`. For block-scaled FP4/MXFP8 (`nvfp4_gemm`, `mx8_gemm`, `grouped_mx8_gemm`), Sleek resolves `sm_103f -> sm_103a` under CUTLASS 4.9.1. |

## Tier 1: Declarative `AttentionVariant` (Forward + Symbolic Backward)

```python
import sleek
from sleek.dsl import make_plan
from sleek.dsl.attention import AttentionVariant, attention_shape, log2, tanh

variant = AttentionVariant(
    name="log_decay_attn",
    head_dim=128,
    causal=True,
    score_mod=lambda s, q, k, h, h_q: 15.0 * tanh(s / 15.0) - 0.1 * log2(1.0 + abs(q - k)),
)
dims, scalars = attention_shape(seq=2048, heads=8, kv_heads=2, head_dim=128)
prog_b200 = variant.program(target="sm_100f")
bwd_desk, _, _ = variant.backward_module(target="sm_120a")       # local sm_120a warp-MMA backward
bwd_src, bwd_spec, _ = variant.backward_module(target="sm_100f") # B200/B300 tcgen05 backward + simplified joint-CSE diff_score()
print(sleek.explain(variant))                                    # shows simplified expr & CSE-shared subexprs
print("plan:", make_plan(prog_b200).hash()[:12], "bwd tmem:", bwd_spec.tmem_cols)
```

Supported built-in features: causal/bidirectional, GQA/MHA, BF16 fwd + deterministic `D=64/128/256` bwd and FP8 `E4M3` forward (with `bf16_diagonal_band=True` causal V-scale isolation), Logit Softcap, ALiBi, Attention Sinks (virtual sink logit folded into online softmax), Sliding Window, `BlockMask` (`document_block_mask`, `prefix_lm_block_mask`, `sliding_window_block_mask`, `strided_block_mask`, plus zero-host-sync GPU dynamic CSR `allocate_document_block_mask_gpu` / `build_document_block_mask_gpu` with `doc_id < 0` padding), zero-copy 5-D `key_mask` (`uint8`/`bool`) and `score_bias` (+ fused FP32 L2 `score_bias_grad` `dBias`), `head_bias`, and arbitrary pure-Python `score_mod` / `mask_mod` (`tanh`, `log2`, `exp2`, `minimum`, `maximum`, `clamp`, `where`, arithmetic, comparisons). Call directly via `sleek.attention(q, k, v, ...)` (zero PyTorch), `sleek.torch.attention(q, k, v, ...)` (PyTorch autograd + `torch.compile`), or `sleek.autograd.attention(q, k, v, ...)` (static-slab autograd).

Backward & end-to-end verification CLI flags:
- `sleek verify my_attn.py --backward --backend modal:B200 --bench-dims T=2048 --max-usd 0.50`
- `sleek verify my_attn.py --fwd-bwd --backend modal:B300 --bench-dims T=2048 --max-usd 0.50` (4-stage `fwd -> bwd` with zero host round-trip, checks all 5 tensors `O, LSE, dQ, dK, dV`)
- `sleek tune my_attn.py --backward --backend modal:B200 --bench-dims T=2048 --max-usd 0.50`

## Tier 2: Hardware Budgets & Peled POR Schedule Verification (CPU, `$0.00`)

```python
from sleek.dsl.arch import describe_target, hardware_budget
from sleek.dsl.schedule import auto_attention_schedule, verify_schedule

b100 = hardware_budget("sm_100f")
b103 = hardware_budget("sm_103f")
spec = auto_attention_schedule("my_attn", target="sm_100f", head_dim=128, needs_online_rescale=True)
res = verify_schedule(spec)
assert res["ok"], res  # proves SMEM, 65,536-reg CTA pool, TMEM aliasing, mbarrier counts, Peled POR
```

Lower-level primitives in `sleek.dsl.schedule`: `Tcgen05Spec` (incl. `spec.emit_skeleton()`), `Tcgen05Role`, `TmemResident`, `Tcgen05Channel`, `RoleSchedule`, `verify_schedule`, `summarize_schedule`, plus offline 4-stage schedule synthesis via `sleek.dsl.synthesize` / `sleek synthesize`.

## Tier 3: Hand-Written CuTe DSL via `ExternalKernel.from_cute`

Wrap any `@cute.jit` builder with `ExternalKernel.from_cute(...)`. Sleek automatically derives `Contract`, compiles in an isolated CPU subprocess, checks `.h` argument order, runs CPU spill + `fence_lint` + GLIBC preflight, and executes the `.so` identically on `--backend local`, `--backend modal:B200`, and zero-recompile `--backend modal:B300`.

## Batched Python Session (`Executor.session()`)

```python
from sleek.remote import Executor

ex = Executor.from_spec("modal:B200", target="sm_100f", max_usd=0.50)
est = ex.estimate()  # $0.00 CPU cost check
with ex.session(job="my-sweep", input_mode="oracle") as sess:
    sess.add("rms_norm_bf16", dims={"R": 256, "C": 576})
    sess.add("residual_add_bf16", dims={"R": 256, "C": 576})
```
Swap `"modal:B200"` to `"local"` to run the exact same script locally.
