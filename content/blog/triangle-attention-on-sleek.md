---
title: "Zero-copy Triangle Attention on Blackwell in 25 lines of Sleek"
slug: "triangle-attention-on-sleek"
date: 2026-12-22
draft: false
wave: 5
description: "Zero-copy 5-D Triangle Attention in 25 lines of Sleek: **1.58x-1.85x faster** on a 16 GB RTX 5070 Ti (no OOM at S = 2048), fused `dBias`, verified on **B200 & B300 for 7 cents**."
tags: ["blackwell", "attention", "modal", "pytorch"]
---
**AlphaFold 2, AlphaFold 3, OpenFold, Boltz, and Chai-1 -- the deep learning models used to predict the
3D structures of proteins and biomolecular complexes -- spend most of their memory and time inside one
primitive: Triangle Attention. Standard PyTorch attention cannot combine a 5-D pair bias
`(B, 1, H, S, S)` with a per-row MSA mask `(B, N, 1, 1, S)` without materialising a giant
`(B*N, H, S, S)` copy in VRAM -- crashing a 16 GB GPU at `S = 2048`. In Sleek, the complete zero-copy
operation takes 25 lines, adds `0.0 MiB` of extra VRAM, runs `1.58x-1.85x` faster than PyTorch SDPA on
a desktop RTX 5070 Ti, and compiles offline on CPU to a zero-spill, deterministic forward + 3-kernel
`tcgen05` backward with fused `dBias` that qualifies live on both B200 and B300 for 7 cents.**

## The 5-D pair-bias and mask trap

In NVIDIA's `cuequivariance_torch.triangle_attention` API, the tensors are 5-D:

```text
q, k, v : (B, N, H, S, D)      # e.g. B=1, N=512 residues, H=4 heads, S=2048, D=64
bias    : (B, 1, H, S, S)      # FP32 pair bias shared across all N rows (64.0 MiB)
mask    : (B, N, 1, 1, S)      # per-row boolean key mask (1.0 MiB)
```

Notice the sizes: `bias` is only `4.0 MiB` at `S = 512` (`64.0 MiB` at `S = 2048`), and `mask` is at
most `1.0 MiB`.

If you fold `(B, N)` into the batch dimension and call `torch.nn.functional.scaled_dot_product_attention`,
PyTorch expects a 4-D `(B*N, H, S, S)` `attn_mask`. Because `bias` is shared across `N` while `mask`
varies per `N`, combining them (`bias.expand(...).masked_fill(~mask, -inf)`) unavoidably materialises a
full `(B*N, H, S, S)` tensor in HBM:

- At `N = 256, S = 512`: `4.0 MiB` expands into **`512 MiB` in BF16** (`1,024 MiB` in FP32).
- At `N = 512, S = 1024`: `16.0 MiB` expands into **`4,096 MiB` in BF16** (`8,192 MiB` in FP32).
- At `N = 512, S = 2048`: `64.0 MiB` expands into **`16,384 MiB` in BF16** (**`32,768 MiB` in FP32**)
  -- an immediate `OutOfMemoryError` on a 16 GB desktop GPU before a single forward pass finishes.

## One integer divisor, one 1-byte key mask, zero copies in VRAM

Sleek's attention compiler (`AttentionVariant(score_bias=True, key_mask=True, score_bias_grad=True)`)
takes both 5-D tensors natively with zero copies:

1. **`score_bias (B, 1, H, S_q, S_kv)`**: at launch Sleek passes one integer scalar, `sb_b_div = N`,
   and indexes `score_bias[b // sb_b_div, h, q, k]` on the fly inside the score epilogue (keeping full
   FP32 precision).
2. **`key_mask (B, N, 1, 1, S_kv)`**: folded zero-copy to `(B*N, S_kv)` `uint8` (`bool -> uint8` view
   in PyTorch, or direct `uint8` `sleek.Tensor`), loaded via a `Bc`-byte shared-memory tile (128 bytes
   at `D = 64`) on `sm_120a`, a single base pointer on `sm_100f` forward, and a single outer-loop load
   on `sm_100f` backward. All fully masked rows are guaranteed to return exact `O = 0.0, LSE = -inf`
   with zero NaNs.
3. **Fused zero-copy `dBias` backward (`score_bias_grad=True`)**: inside the `sm_100f` / `sm_103f`
   3-kernel `tcgen05` backward, each thread already holds the exact FP32 score gradient `dS`. Issuing a
   fire-and-forget L2 `red.global.add.f32` accumulates `dL/d(bias)` straight into the unexpanded
   `(B, 1, H, S, S)` tensor -- zero extra kernel launches and `+0.0 MiB` extra VRAM.

The entire cuEquivariance-compatible wrapper is 25 lines of Python with zero PyTorch fallback:

```python
import math
import sleek
from sleek.dsl.attention import AttentionVariant

def triangle_attention(q, k, v, bias, mask=None, scale=None, return_aux=False, *, target=None):
    B, N, H, Sq, D = (int(x) for x in q.shape)
    Hkv, Skv = int(k.shape[2]), int(k.shape[3])
    var = AttentionVariant(
        name=f"sleek_triangle_attention_d{D}{'_km' if mask is not None else ''}",
        head_dim=D, causal=False, batched=True,
        score_bias=True, key_mask=(mask is not None),
    )
    fn = sleek.compile(var, target=target)
    eff_scale = (1.0 / math.sqrt(float(D))) if scale is None else float(scale)
    q4 = q.reshape((B * N, H, Sq, D))
    k4 = k.reshape((B * N, Hkv, Skv, D))
    v4 = v.reshape((B * N, Hkv, Skv, D))
    kw = {"score_bias": bias, "scale": eff_scale, "return_lse": return_aux}
    if mask is not None:
        kw["key_mask"] = mask
    res = fn(q4, k4, v4, **kw)
    if return_aux:
        o4, lse4 = res
        return o4.reshape((B, N, H, Sq, D)), lse4.reshape((B, N, H, Sq))
    return res.reshape((B, N, H, Sq, D))
```

No C++ extension, no `expand(...).masked_fill(...)`, and no PyTorch import inside Sleek itself (the
companion `--torch-free` script in
[`sleek-experiments/triangle-attention`](https://github.com/ologan/sleek-experiments/tree/main/triangle-attention)
verifies everything under `SLEEK_DSL_BLOCK=torch`) -- yet it accepts `torch.Tensor` inputs directly via
zero-copy CUDA pointer interop, and exposes `fn.backward(..., return_d_score_bias=True)` on `sm_100f` /
`sm_103f` for end-to-end training.

## What `sleek.explain()` prints before you rent a GPU

Before touching a data-centre GPU, `sleek.explain(var, target="sm_100f")` prints the exact forward,
backward, masking, and spill-free compilation contract on a CPU:

```text
FlexAttention: sleek_triangle_attention_d64  [target=sm_100f, layout=4-D (B,H,T,D)]
  schedule      : tcgen05 unified-ring (1-CTA, 512 threads, kv_stages=3)
  physical tiles: Br=256, Bc=128, D=64  (plan_hash=f9150fc00e7d)
  score pipeline: s = (Q @ K^T) * scale -> s = s + score_bias[b // sb_b_div, h, q, k]  (broadcast zero-copy)
  d(f)/d(score) : 1.0  (pure additive / identity derivative)
  masking       : bidirectional (all valid k_pos) ; key_mask (key_mask[b, k] != 0, zero-copy uint8)
  empty rows    : guaranteed finite O = 0.0, LSE = -inf, dQ = dK = dV = 0.0 (zero NaN)
  backward      : 3-kernel tcgen05 5-MMA (deterministic (SPT semaphore-ordered), symbolic diff_score())
  dBias grad    : fused zero-copy FP32 L2 red.global.add across sb_b_div (dQ/dK/dV bit-deterministic)
  preflight     : enforced 0 B local-memory stack + sleek-ptx fence_lint on compile()
```

Every promise on that screen is checked mechanically on CPU before launch: `0 B` local-memory stack
spills, `sleek-ptx` `fence_lint = pass`, and an exact `float64` `var.backward_oracle(...,
return_d_score_bias=True)` you can run on a laptop.

## Local RTX 5070 Ti (16 GB): 1.58x-1.85x faster, `+0.0 MiB` extra VRAM, no OOM at `S = 2048`

Measured on a consumer **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, BF16 `q/k/v`, FP32 5-D `bias`,
ragged boolean 5-D `mask`, verified against exact FP32 SDPA reference; `regs = 248`, `stack_bytes = 0`,
`fence_lint = pass`, plus explicit all-masked-row zero-NaN check):

| Shape `(B, N, H, S, D)` | Unexpanded `bias` | PyTorch SDPA Extra VRAM (BF16) | Sleek Extra VRAM | Sleek Total VRAM | Sleek Latency | PyTorch SDPA Latency | Speedup | `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `(1, 32, 4, 256, 64)` | `1.0 MiB` | `+20.0 MiB` | **`+0.0 MiB`** | `17.1 MiB` | `229.8 us` | `163.1 us` | `0.71x` | `2.36e-3` |
| `(1, 64, 4, 512, 64)` | `4.0 MiB` | `+144.0 MiB` | **`+0.0 MiB`** | `68.5 MiB` | `791.7 us` | `1,252.7 us` | **`1.58x`** | `2.32e-3` |
| `(1, 128, 4, 512, 64)` | `4.0 MiB` | `+288.0 MiB` | **`+0.0 MiB`** | `133.1 MiB` | `1,425.8 us` | `2,478.4 us` | **`1.74x`** | `2.41e-3` |
| `(1, 256, 4, 512, 64)` | `4.0 MiB` | `+576.0 MiB` | **`+0.0 MiB`** | `262.1 MiB` | `2,702.0 us` | `4,877.2 us` | **`1.81x`** | `2.42e-3` |
| `(1, 512, 4, 512, 64)` | `4.0 MiB` | `+1,152.0 MiB` | **`+0.0 MiB`** | `520.2 MiB` | `5,243.7 us` | `9,701.7 us` | **`1.85x`** | `2.36e-3` |
| `(1, 64, 4, 1024, 64)` | `16.0 MiB` | `+544.0 MiB` | **`+0.0 MiB`** | `145.1 MiB` | `2,562.5 us` | `4,428.3 us` | **`1.73x`** | `2.41e-3` |
| `(1, 256, 4, 1024, 64)` | `16.0 MiB` | `+2,176.0 MiB` | **`+0.0 MiB`** | `532.2 MiB` | `9,793.9 us` | `17,439.5 us` | **`1.78x`** | `2.37e-3` |
| `(1, 512, 4, 1024, 64)` | `16.0 MiB` | `+4,352.0 MiB` | **`+0.0 MiB`** | `1,048.5 MiB` | `19,443.2 us` | `34,987.9 us` | **`1.80x`** | `2.38e-3` |
| `(1, 256, 4, 2048, 64)` | `64.0 MiB` | `+8,448.0 MiB` | **`+0.0 MiB`** | `1,096.5 MiB` | `68,656.2 us` | `76,982.2 us` | **`1.12x`** | `2.37e-3` |
| `(1, 512, 4, 2048, 64)` | `64.0 MiB` | **OOM** (`16,384 MiB` BF16) | **`+0.0 MiB`** | **`2,129.0 MiB`** | **`137,930.6 us`** | **OOM** | -- | `2.36e-3` |

Three things stand out on this 16 GB card:

- **Faster *and* zero-copy.** Across realistic MSA/pair sizes (`N = 64..512`, `S = 512..1024`), Sleek
  is **`1.58x-1.85x` faster** than PyTorch SDPA's minimum-memory BF16 mask path (`expand + masked_fill +
  SDPA`) while keeping `bias` in full FP32 and adding **`+0.0 MiB`** of extra VRAM.
- **No OOM cliff at `S = 2048`.** At `(1, 512, 4, 2048, 64)`, PyTorch SDPA throws
  `torch.cuda.OutOfMemoryError` trying to allocate `16,384 MiB` for the BF16 mask alone (and would need
  `32,768 MiB` in FP32). Sleek completes the exact same workload in **`2,129 MiB` total VRAM** -- just
  `13.4%` of a 16 GB desktop GPU.
- **Visible hardware physics.** Through `S = 1024`, the unexpanded FP32 `bias` (`4-16 MiB`) fits inside
  RTX 5070 Ti's `48 MiB` L2 cache, sustaining `25-28 TF/s`. At `S = 2048`, `bias` grows to `64 MiB` and
  spills into GDDR7 (`16 TF/s`) -- whereas B200 and B300 carry `126.5 MiB` L2.

## Live B200 and B300: fused `dBias`, `key_mask`, and `D = 128` at `0 B` spills

Beyond forward-only pair bias, real structure-prediction training needs three harder pieces: fused
`dBias` gradient reduction, zero-copy per-`N` `key_mask`, and spill-free `D = 128`
`BlockMask + score_bias` backward. All three compile to `0 B` local-memory spills and are verified live
on both **NVIDIA B200** and **NVIDIA B300 SXM6 AC** using **one single `sm_100f` bundle** compiled
offline on CPU (`$0.00`) and executed unchanged on both cards:

| Pipeline (CUDA-graph timed) | GPU | Forward | 3-Kernel Backward | Combined Fwd + Bwd | `dBias` `rel_l2` | `STACK` (all 4 stages) |
|---|---|---:|---:|---:|---:|---:|
| `tri_attn_5d_km_dbias_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B200** | **`339.0 us`** (`50.7 TF/s`) | **`229.7 us`** (`+45.2 us` for `dBias`) | `560.4 us` | `1.87e-4` | **`0 B`** |
| `tri_attn_5d_km_dbias_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B300** | **`324.8 us`** (`52.9 TF/s`) | **`221.2 us`** (`+43.3 us` for `dBias`) | `537.5 us` | `1.87e-4` | **`0 B`** |
| `tri_attn_5d_km_nobgrad_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B200** | `339.7 us` | `184.5 us` (`232.8 TF/s`) | `515.3 us` | -- | **`0 B`** |
| `tri_attn_5d_km_nobgrad_d64` (`B=64, H=4, S=512, D=64`) | **NVIDIA B300** | `324.6 us` | `177.9 us` (`241.5 TF/s`) | `493.9 us` | -- | **`0 B`** |
| `flex_d128_bm_sb_dbias_2cta` (`B=2, Hq=8, Hkv=2, S=1024, D=128`) | **NVIDIA B200** | **`222.8 us`** | **`194.0 us`** | `409.6 us` | `6.65e-4` | **`0 B`** |
| `flex_d128_bm_sb_dbias_2cta` (`B=2, Hq=8, Hkv=2, S=1024, D=128`) | **NVIDIA B300** | **`217.0 us`** | **`186.4 us`** | `397.2 us` | `6.65e-4` | **`0 B`** |

Key takeaways from live silicon:

- **Fused `dBias` costs `+45.2 us` on B200 (`+43.3 us` on B300) and `+0.0 MiB` VRAM.** Exact A/B
  against the `nobgrad` pipeline shows fused FP32 L2 `red.global.add` adds just `~24%` to `main_bwd`
  while achieving `rel_l2 = 1.87e-4` (`max_abs = 1.2e-5`) against the `float64` oracle across
  `sb_b_div = 8`.
- **Hoisting the 5-D bias pointer and rebalancing the CTA register pool eliminated spills and doubled
  backward throughput.** Rebalancing the 65,536-register CTA budget when `score_bias` is active from
  `(136, 144, 144, 96)` to `(88, 184, 184, 56)` gave the compute warpgroups 40 extra registers,
  dropping `D = 128` `BlockMask + score_bias + dBias` from `120 B` of stack spill to **`0 B`** and
  delivering **`184.5 us` (`232.8 TF/s`)** on B200 `D = 64` backward (`229.7 us` with fused `dBias`).
- **Bit-identical cross-generation portability.** All 5 core outputs (`o, lse, dq, dk, dv`) matched
  bit-for-bit between B200 (CC 10.0) and B300 (CC 10.3) from the exact same `sm_100f` binary
  (`o: 3afd7a5c1fcccb64`, `dq: f3e379d8697d29a4`, `dk: 81d35786883153ef`, `dv: 61c7a307d1193595`) -- and
  all 6 outputs including `d_score_bias` (`59bb888589a0e6d8`) matched bit-for-bit on the `D = 128`
  2-CTA pipeline.

## Honest boundaries

Two practical caveats are worth keeping front and centre:

1. **Backward hardware target:** `sm_120a` (desktop Blackwell GeForce) runs native zero-copy forward
   today, while Sleek's 3-kernel `tcgen05` backward targets data-centre Blackwell (`sm_100f` /
   `sm_103f`). On a desk machine, you verify backward maths against Sleek's `float64`
   `backward_oracle(..., return_d_score_bias=True)` and verify `0 B` spills + `fence_lint = pass` on
   CPU before running on cloud B200/B300.
2. **`dBias` determinism when broadcast across `N > 1`:** `o`, `lse`, `dq`, `dk`, and `dv` are 100%
   bit-deterministic (semaphore-ordered). When `score_bias` is broadcast across `N > 1`, `dBias` uses
   FP32 L2 `red.global.add` (same design as cuEquivariance, avoiding a `512+ MiB` reduction buffer), so
   its lowest mantissa bits can vary by `~1 ULP` across runs (`rel_l2 = 1.87e-4` vs `float64` oracle).

## A desk GPU is enough to build on -- and data-centre Blackwell costs pennies to qualify

Most structural-biology labs, PhD students, and independent researchers do not sit next to an 8xB200
cluster. Renting a dedicated cloud B200 VM while iterating on attention variants burns `$7.56/hr` (or
`$60+/hr` for an 8-GPU node) largely while you edit Python, wait on container cold starts, and recompile
kernels.

Sleek flips that cost curve by splitting **development** from **data-centre qualification**:

| Stage | Where it runs | Measured time | Measured cost | What it proves |
|---|---|---:|---:|---|
| Algebraic contract + `float64` `fwd/bwd` oracle | Laptop / workstation CPU | `< 2 s` | **`$0.00`** | Exact `o, lse, dq, dk, dv, dBias` maths & zero-NaN empty rows |
| Offline `sm_100f` AOT compile + `0 B` spill + `fence_lint` | Laptop / workstation CPU | `~16 s` | **`$0.00`** | Zero local-memory spills & barrier soundness across all 4 kernels |
| Local `bias + key_mask` forward & OOM-boundary testing (`S` up to `2048`) | Desktop RTX 5070 Ti 16 GB (`~$750` one-time) | `0.79 ms` (`N=64, S=512`) to `137.9 ms` (`N=512, S=2048`) | **`$0.00`** incremental | Live GPU accuracy (`rel_l2 ~ 2.3e-3`), zero-copy VRAM fit (`2.1 GiB` vs PyTorch OOM) |
| Live B200 qualification (all 3 pipelines, 17 oracle checks + CUDA-graph timing) | Modal **NVIDIA B200** (`$0.0021/s` = `$7.56/hr`) | `16.05 s` billed (`2.22 s` GPU) | **`$0.0337`** | Live `sm_100f` silicon verification + B200 timing |
| Live B300 qualification (exact same `sm_100f` `.so`, zero recompile) | Modal **NVIDIA B300** (`$0.0025/s` = `$9.00/hr`) | `15.04 s` billed (`2.26 s` GPU) | **`$0.0376`** | Cross-generation B300 verification + bit-identical digests |

Look at how narrow the gap is between a desk GPU and a `$40,000` server card for everyday development:

- **Your desk card is plenty fast for prototyping.** On the exact same `(1, 64, 4, 512, 64)` `bias +
  key_mask` workload, RTX 5070 Ti runs forward in **`791.7 us`** vs **`339.0 us`** on B200 (**`2.34x`**)
  and **`324.8 us`** on B300 (**`2.44x`**). And because Sleek eliminates the `16 GiB` mask copy, a 16 GB
  desk card can run `S = 2048` forward passes (`2.1 GiB` total) that crash PyTorch SDPA outright.
- **Switching to B200 and B300 costs 7 cents, not a cluster allocation.** Because Sleek ships an
  offline-compiled `.so` bundle with zero PyTorch install and zero remote compilation, Modal bills only
  roughly 15-16 seconds per run (`2.2 s` of actual GPU execution plus container boot) -- **`$0.0337` on
  B200** and **`$0.0376` on B300**, or **`$0.0713` combined** to qualify on *both* server Blackwell
  generations. Even counting one diagnostic B200 run (`$0.0343`) that caught a real 64-bit
  uniform-register bug during development, the **entire cloud GPU bill for building, debugging, and
  qualifying this experiment was `$0.1056`**.
- **Grant-sized budgets go absurdly far.** A modest **`$50` lab cloud credit** buys roughly **700 full
  B200 + B300 verification runs** -- or about 6.6 hours of burst B200 execution -- with zero idle VM
  charges, and Sleek's `BudgetLedger(--max-usd 0.50)` refuses to start a container if the worst-case
  timeout cost would exceed your cap.

Every benchmark, oracle check, and Modal dispatch script behind this post lives in the standalone BSD-3
[`github.com/ologan/sleek-experiments`](https://github.com/ologan/sleek-experiments) repository (see
[`triangle-attention/`](https://github.com/ologan/sleek-experiments/tree/main/triangle-attention);
`key_mask` and `score_bias_grad` are on Sleek `dev` and ship in `ologan-sleek 0.1.2`):

```bash
pip install ologan-sleek
git clone https://github.com/ologan/sleek-experiments.git
cd sleek-experiments/triangle-attention
python sleek_triangle_attention.py --explain-only           # $0.00 on CPU
SLEEK_DSL_BLOCK=torch python sleek_triangle_attention.py --torch-free
python sleek_triangle_attention.py                          # local 16 GB OOM benchmark vs PyTorch SDPA
python run_modal_b200_b300.py --build-only                  # $0.00 offline sm_100f build + 0 B preflight
python run_modal_b200_b300.py --gpus B200 B300 --max-usd 0.50
```

## Acknowledgements

Thank you to [Javier Burroni](https://jburroni.github.io)
([@JavierBurroni](https://x.com/JavierBurroni)), who suggested this Triangle Attention experiment.
