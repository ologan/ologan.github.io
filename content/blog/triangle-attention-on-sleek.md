---
title: "Zero-copy Triangle Attention on Blackwell in 25 lines of Sleek"
slug: "triangle-attention-on-sleek"
date: 2026-12-20
draft: false
wave: 5
description: "Zero-copy 5-D Triangle Attention in 25 lines: **1.58×–1.85× faster** on a 16 GB RTX 5070 Ti (no OOM at S = 2048), fused `dBias`, verified on **B200 & B300 for 7 cents**."
tags: ["blackwell", "attention", "modal", "pytorch"]
---
**AlphaFold 2, AlphaFold 3, OpenFold, Boltz, and Chai-1 -- the deep learning models used to predict the
3D structures of proteins and biomolecular complexes -- spend most of their memory and time inside one
primitive: Triangle Attention. Standard PyTorch attention cannot combine a 5-D pair bias
`(B, 1, H, S, S)` with a per-row MSA mask `(B, N, 1, 1, S)` without materialising a giant
`(B*N, H, S, S)` copy in VRAM -- crashing a 16 GB GPU at `S = 2048`. In Sleek, the complete zero-copy
operation takes 25 lines, adds `0.0 MiB` of extra VRAM, runs `1.58×–1.85×` faster than PyTorch SDPA on
a desktop RTX 5070 Ti, and compiles offline on CPU to a zero-spill, deterministic forward + 3-kernel
`tcgen05` backward with fused `dBias` that qualifies live on both B200 and B300 for 7 cents.**

## On a 16 GB desktop GPU: 1.58×–1.85× faster, no OOM at `S = 2048`

Before diving into how it works, here is the full NVIDIA `cuequivariance_torch.triangle_attention`
workload (`q/k/v: (B, N, H, S, D)` BF16, shared 5-D FP32 pair `bias: (B, 1, H, S, S)`, and ragged
per-row boolean `mask: (B, N, 1, 1, S)`) measured on a consumer **NVIDIA GeForce RTX 5070 Ti 16 GB**
(`sm_120a`, `B = 1, H = 4, D = 64`; `regs = 248`, `stack_bytes = 0`, `fence_lint = pass`, plus explicit
all-masked-row zero-NaN check). Every shape below passes within `rel_l2 = 2.32e-3..2.42e-3` against
exact FP32 SDPA:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Shape<br><span class="th-unit">N &times; S</span></th>
      <th class="num">Unexpanded<br>bias <span class="th-unit">(MiB)</span></th>
      <th class="num">PyTorch SDPA<br>extra <span class="th-unit">(MiB)</span></th>
      <th class="num">Sleek<br>extra <span class="th-unit">(MiB)</span></th>
      <th class="num">Sleek<br>total <span class="th-unit">(MiB)</span></th>
      <th class="num">Sleek<br><span class="th-unit">(ms)</span></th>
      <th class="num">PyTorch SDPA<br><span class="th-unit">(ms)</span></th>
      <th class="num">Speedup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>32 &times; 256</code></td>
      <td class="num">1.0</td>
      <td class="num">+20</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">17.1</td>
      <td class="num">0.23</td>
      <td class="num">0.16</td>
      <td class="num cell-warn-2">0.71&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>64 &times; 512</code></td>
      <td class="num">4.0</td>
      <td class="num cell-warn-1">+144</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">68.5</td>
      <td class="num">0.79</td>
      <td class="num">1.25</td>
      <td class="num cell-good-2">1.58&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>128 &times; 512</code></td>
      <td class="num">4.0</td>
      <td class="num cell-warn-1">+288</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">133.1</td>
      <td class="num">1.43</td>
      <td class="num">2.48</td>
      <td class="num cell-good-2">1.74&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>256 &times; 512</code></td>
      <td class="num">4.0</td>
      <td class="num cell-warn-1">+576</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">262.1</td>
      <td class="num">2.70</td>
      <td class="num">4.88</td>
      <td class="num cell-good-3">1.81&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>512 &times; 512</code></td>
      <td class="num">4.0</td>
      <td class="num cell-warn-2">+1,152</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">520.2</td>
      <td class="num">5.24</td>
      <td class="num">9.70</td>
      <td class="num cell-good-3">1.85&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>64 &times; 1024</code></td>
      <td class="num">16.0</td>
      <td class="num cell-warn-1">+544</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">145.1</td>
      <td class="num">2.56</td>
      <td class="num">4.43</td>
      <td class="num cell-good-2">1.73&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>256 &times; 1024</code></td>
      <td class="num">16.0</td>
      <td class="num cell-warn-2">+2,176</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">532.2</td>
      <td class="num">9.79</td>
      <td class="num">17.44</td>
      <td class="num cell-good-3">1.78&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>512 &times; 1024</code></td>
      <td class="num">16.0</td>
      <td class="num cell-warn-2">+4,352</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">1,048.5</td>
      <td class="num">19.44</td>
      <td class="num">34.99</td>
      <td class="num cell-good-3">1.80&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>256 &times; 2048</code></td>
      <td class="num">64.0</td>
      <td class="num cell-bad-1">+8,448</td>
      <td class="num cell-good-1">{{< yes "+0.0" >}}</td>
      <td class="num">1,096.5</td>
      <td class="num">68.66</td>
      <td class="num">76.98</td>
      <td class="num cell-good-1">1.12&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>512 &times; 2048</code></td>
      <td class="num">64.0</td>
      <td class="num cell-bad-2">{{< no "OOM" "needs 16 GiB" >}}</td>
      <td class="num cell-good-2">{{< yes "+0.0" >}}</td>
      <td class="num cell-good-3"><strong>2,129.0</strong><br><span class="cmp-note">13.4% of 16 GB</span></td>
      <td class="num cell-good-2"><strong>137.93</strong></td>
      <td class="num cell-bad-2">{{< no "OOM" >}}</td>
      <td class="num cell-good-3">{{< yes "fits" >}}</td>
    </tr>
  </tbody>
</table>
</div>

Three things stand out on this 16 GB card:

- **Faster *and* zero-copy.** Across realistic MSA/pair sizes (`N = 64..512`, `S = 512..1024`), Sleek
  is **`1.58×–1.85×` faster** than PyTorch SDPA's minimum-memory BF16 mask path (`expand + masked_fill +
  SDPA`) while keeping `bias` in full FP32 and adding **`+0.0 MiB`** of extra VRAM.
- **No OOM cliff at `S = 2048`.** At `(1, 512, 4, 2048, 64)`, PyTorch SDPA throws
  `torch.cuda.OutOfMemoryError` trying to allocate `16,384 MiB` for the BF16 mask alone (and would need
  `32,768 MiB` in FP32). Sleek completes the exact same workload in **`2,129 MiB` total VRAM** -- just
  `13.4%` of a 16 GB desktop GPU.
- **Visible hardware physics.** Through `S = 1024`, the unexpanded FP32 `bias` (`4-16 MiB`) fits inside
  RTX 5070 Ti's `48 MiB` L2 cache, sustaining `25-28 TF/s`. At `S = 2048`, `bias` grows to `64 MiB` and
  spills into GDDR7 (`16 TF/s`) -- whereas B200 and B300 carry `126.5 MiB` L2.

## Why PyTorch OOMs -- and how Sleek avoids every copy in 25 lines

In Triangle Attention, the inputs are 5-D:

```text
q, k, v : (B, N, H, S, D)      # e.g. B=1, N=512 residues, H=4 heads, S=2048, D=64
bias    : (B, 1, H, S, S)      # FP32 pair bias shared across all N rows (64.0 MiB)
mask    : (B, N, 1, 1, S)      # per-row boolean key mask (1.0 MiB)
```

When you fold `(B, N)` into the batch axis for `torch.nn.functional.scaled_dot_product_attention`,
PyTorch expects a single 4-D `(B*N, H, S, S)` `attn_mask`. Because `bias` is shared across `N` while
`mask` varies per `N`, combining them (`bias.expand(...).masked_fill(~mask, -inf)`) forces a full
`(B*N, H, S, S)` copy in HBM -- turning a `64 MiB` bias and `1 MiB` mask into `16 GiB` in BF16 (or
`32 GiB` in FP32).

Sleek's attention compiler (`AttentionVariant(score_bias=True, key_mask=True, score_bias_grad=True)`)
reads both 5-D tensors natively with zero copies:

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
Attention: sleek_triangle_attention_d64  [target=sm_100f, layout=4-D (B,H,T,D)]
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

## Live B200 and B300: fused `dBias`, `key_mask`, and `D = 128` at `0 B` spills

Beyond forward-only pair bias, real structure-prediction training needs three harder pieces: fused
`dBias` gradient reduction, zero-copy per-`N` `key_mask`, and spill-free `D = 128`
`BlockMask + score_bias` backward. All three compile to **`0 B` local-memory spills across all four
stages** (`fwd`, `preprocess`, `main_bwd`, `dq_postprocess`) and are verified live on both **NVIDIA
B200** and **NVIDIA B300 SXM6 AC** using **one single `sm_100f` bundle** compiled offline on CPU
(`$0.00`) and executed unchanged on both cards:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Pipeline<br><span class="th-unit">CUDA-graph timed</span></th>
      <th>GPU</th>
      <th class="num">Forward<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">3-Kernel Bwd<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">Combined<br><span class="th-unit">(&mu;s)</span></th>
      <th class="num">dBias<br><span class="th-unit">rel_l2</span></th>
      <th class="num">Stack<br><span class="th-unit">4 stages</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>tri_attn_5d_km_dbias_d64</code><br><span class="cmp-note"><code>B=64, H=4, S=512, D=64</code></span></td>
      <td class="nowrap"><strong>B200</strong></td>
      <td class="num"><strong>339.0</strong><br><span class="cmp-note">50.7 TF/s</span></td>
      <td class="num cell-good-1"><strong>229.7</strong><br><span class="cmp-note">+45.2 for dBias</span></td>
      <td class="num">560.4</td>
      <td class="num cell-good-1">1.87e-4</td>
      <td class="num cell-good-2">{{< yes "0 B" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>tri_attn_5d_km_dbias_d64</code><br><span class="cmp-note"><code>B=64, H=4, S=512, D=64</code></span></td>
      <td class="nowrap"><strong>B300</strong></td>
      <td class="num"><strong>324.8</strong><br><span class="cmp-note">52.9 TF/s</span></td>
      <td class="num cell-good-2"><strong>221.2</strong><br><span class="cmp-note">+43.3 for dBias</span></td>
      <td class="num">537.5</td>
      <td class="num cell-good-1">1.87e-4</td>
      <td class="num cell-good-2">{{< yes "0 B" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>tri_attn_5d_km_nobgrad_d64</code><br><span class="cmp-note"><code>B=64, H=4, S=512, D=64</code></span></td>
      <td class="nowrap"><strong>B200</strong></td>
      <td class="num">339.7</td>
      <td class="num cell-good-2"><strong>184.5</strong><br><span class="cmp-note">232.8 TF/s</span></td>
      <td class="num">515.3</td>
      <td class="num">&mdash;</td>
      <td class="num cell-good-2">{{< yes "0 B" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>tri_attn_5d_km_nobgrad_d64</code><br><span class="cmp-note"><code>B=64, H=4, S=512, D=64</code></span></td>
      <td class="nowrap"><strong>B300</strong></td>
      <td class="num">324.6</td>
      <td class="num cell-good-3"><strong>177.9</strong><br><span class="cmp-note">241.5 TF/s</span></td>
      <td class="num">493.9</td>
      <td class="num">&mdash;</td>
      <td class="num cell-good-2">{{< yes "0 B" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>flex_d128_bm_sb_dbias_2cta</code><br><span class="cmp-note"><code>B=2, Hq=8, Hkv=2, S=1024, D=128</code></span></td>
      <td class="nowrap"><strong>B200</strong></td>
      <td class="num"><strong>222.8</strong></td>
      <td class="num cell-good-1"><strong>194.0</strong></td>
      <td class="num">409.6</td>
      <td class="num cell-good-1">6.65e-4</td>
      <td class="num cell-good-3">{{< yes "0 B" "was 120 B" >}}</td>
    </tr>
    <tr>
      <td class="nowrap"><code>flex_d128_bm_sb_dbias_2cta</code><br><span class="cmp-note"><code>B=2, Hq=8, Hkv=2, S=1024, D=128</code></span></td>
      <td class="nowrap"><strong>B300</strong></td>
      <td class="num"><strong>217.0</strong></td>
      <td class="num cell-good-2"><strong>186.4</strong></td>
      <td class="num">397.2</td>
      <td class="num cell-good-1">6.65e-4</td>
      <td class="num cell-good-3">{{< yes "0 B" "was 120 B" >}}</td>
    </tr>
  </tbody>
</table>
</div>

Key takeaways from live silicon:

- **Fused `dBias` costs `+45.2 µs` on B200 (`+43.3 µs` on B300) and `+0.0 MiB` VRAM.** Exact A/B
  against the `nobgrad` pipeline shows fused FP32 L2 `red.global.add` adds just `~24%` to `main_bwd`
  while achieving `rel_l2 = 1.87e-4` (`max_abs = 1.2e-5`) against the `float64` oracle across
  `sb_b_div = 8`.
- **Hoisting the 5-D bias pointer and rebalancing the CTA register pool eliminated spills and doubled
  backward throughput.** Rebalancing the 65,536-register CTA budget when `score_bias` is active from
  `(136, 144, 144, 96)` to `(88, 184, 184, 56)` gave the compute warpgroups 40 extra registers,
  dropping `D = 128` `BlockMask + score_bias + dBias` from `120 B` of stack spill to **`0 B`** and
  delivering **`184.5 µs` (`232.8 TF/s`)** on B200 `D = 64` backward (`229.7 µs` with fused `dBias`).
- **Bit-identical cross-generation portability.** All 5 core outputs (`o, lse, dq, dk, dv`) matched
  bit-for-bit between B200 (CC 10.0) and B300 (CC 10.3) from the exact same `sm_100f` binary
  (`o: 3afd7a5c1fcccb64`, `dq: f3e379d8697d29a4`, `dk: 81d35786883153ef`, `dv: 61c7a307d1193595`) -- and
  all 6 outputs including `d_score_bias` (`59bb888589a0e6d8`) matched bit-for-bit on the `D = 128`
  2-CTA pipeline.

## Honest boundaries

Two practical caveats are worth keeping front and centre:

1. **Backward hardware target (updated):** At initial publication, `sm_120a` (desktop Blackwell
   GeForce) ran native zero-copy forward while Sleek's 3-kernel `tcgen05` backward targeted
   data-centre Blackwell (`sm_100f` / `sm_103f`). Native `sm_120a` deterministic 3-kernel attention
   backward has since shipped (beating PyTorch `1.38×` on Triangle Attention backward on an RTX 5070
   Ti), alongside the companion [`sleek-experiments/cuequivariance`](https://github.com/ologan/sleek-experiments/tree/main/cuequivariance)
   suite (`triangle_multiplicative_update`, `attention_pair_bias`, `spherical_harmonics`, and
   `SegmentedTensorProduct` forward + backward, built strictly on public Sleek APIs). You can still
   verify backward maths against Sleek's
   `float64` `backward_oracle(..., return_d_score_bias=True)` and check `0 B` spills +
   `fence_lint = pass` on CPU before qualifying on cloud B200/B300 (see [Benchmarks](/benchmarks/)
   and the [Changelog](/changelog/)).
2. **`dBias` determinism when broadcast across `N > 1`:** `o`, `lse`, `dq`, `dk`, and `dv` are 100%
   bit-deterministic (semaphore-ordered). When `score_bias` is broadcast across `N > 1`, `dBias` uses
   FP32 L2 `red.global.add` (same design as cuEquivariance, avoiding a `512+ MiB` reduction buffer), so
   its lowest mantissa bits can vary by `~1 ULP` across runs (`rel_l2 = 1.87e-4` vs `float64` oracle).

## A desk GPU is enough to build on -- and data-centre Blackwell costs pennies to qualify

Most structural-biology labs, PhD students, and independent researchers do not sit next to an 8× B200
cluster. Renting a dedicated cloud B200 VM while iterating on attention variants burns `$7.56/hr` (or
`$60+/hr` for an 8-GPU node) largely while you edit Python, wait on container cold starts, and recompile
kernels.

Sleek flips that cost curve by splitting **development** from **data-centre qualification** (see
[B200 and B300 for pennies](/blog/remote-b200-for-pennies/) and the
[remote Modal guide](/docs/guides/remote-modal/)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Stage</th>
      <th>Hardware</th>
      <th class="num">Measured<br>time</th>
      <th class="num">Measured<br>cost</th>
      <th>What it proves</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Algebraic contract + <code>float64</code> <code>fwd/bwd</code> oracle</td>
      <td>Laptop / workstation CPU</td>
      <td class="num">&lt; 2 s</td>
      <td class="num cell-good-3">{{< yes "$0.00" >}}</td>
      <td>Exact <code>o, lse, dq, dk, dv, dBias</code> maths &amp; zero-NaN empty rows</td>
    </tr>
    <tr>
      <td>Offline <code>sm_100f</code> AOT compile + <code>0 B</code> spill + <code>fence_lint</code></td>
      <td>Laptop / workstation CPU</td>
      <td class="num">~16 s</td>
      <td class="num cell-good-3">{{< yes "$0.00" >}}</td>
      <td>Zero local-memory spills &amp; barrier soundness across all 4 kernels</td>
    </tr>
    <tr>
      <td>Local <code>bias + key_mask</code> forward &amp; OOM sweep (<code>S</code> up to 2048)</td>
      <td>Desktop RTX 5070 Ti 16 GB<br><span class="cmp-note">~$750 one-time</span></td>
      <td class="num">0.79&ndash;137.9 ms<br><span class="cmp-note">N=64..512, S=512..2048</span></td>
      <td class="num cell-good-3">{{< yes "$0.00" "incremental" >}}</td>
      <td>Live GPU accuracy (<code>rel_l2 ~ 2.3e-3</code>), zero-copy VRAM fit (2.1 GiB vs PyTorch OOM)</td>
    </tr>
    <tr>
      <td>Live B200 qualification (3 pipelines, 17 oracle checks + timing)</td>
      <td>Modal <strong>NVIDIA B200</strong><br><span class="cmp-note">$0.0021/s = $7.56/hr</span></td>
      <td class="num">16.05 s billed<br><span class="cmp-note">2.22 s GPU</span></td>
      <td class="num cell-good-2">{{< yes "$0.0337" >}}</td>
      <td>Live <code>sm_100f</code> silicon verification + B200 timing</td>
    </tr>
    <tr>
      <td>Live B300 qualification (same <code>sm_100f</code> <code>.so</code>, zero recompile)</td>
      <td>Modal <strong>NVIDIA B300</strong><br><span class="cmp-note">$0.0025/s = $9.00/hr</span></td>
      <td class="num">15.04 s billed<br><span class="cmp-note">2.26 s GPU</span></td>
      <td class="num cell-good-2">{{< yes "$0.0376" >}}</td>
      <td>Cross-generation B300 verification + bit-identical digests</td>
    </tr>
  </tbody>
</table>
</div>

Look at how narrow the gap is between a desk GPU and a `$40,000` server card for everyday development:

- **Your desk card is plenty fast for prototyping.** On the exact same `(1, 64, 4, 512, 64)` `bias +
  key_mask` workload, RTX 5070 Ti runs forward in **`791.7 µs`** vs **`339.0 µs`** on B200 (**`2.34×`**)
  and **`324.8 µs`** on B300 (**`2.44×`**). And because Sleek eliminates the `16 GiB` mask copy, a 16 GB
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
`key_mask` and `score_bias_grad` shipped in `ologan-sleek 0.1.2` — see [Benchmarks](/benchmarks/),
the [Changelog](/changelog/), and our
[ZipSR-AdamW Blackwell reproduction](/blog/zipsr-adamw-blackwell-reproduction/) for another end-to-end
Blackwell study built on the same local-to-B200/B300 workflow):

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
