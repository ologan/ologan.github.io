---
title: "Implementing FlashAttention-4 with Sleek for ~$4 on Modal (and what it found upstream)"
slug: "fa4-for-four-dollars"
date: 2026-12-20
draft: false
wave: 4
description: "Upstream FlashAttention-4 is already near-optimal on Blackwell. Using Sleek's CPU AOT + cheap `.so` Modal workflow, we built & verified FA4-class fwd+bwd on B200 and B300 for **~$4** and surfaced two clean upstream PRs."
tags: ["blackwell", "attention", "modal", "verification"]
---
**Upstream FlashAttention-4 (`flash_attn.cute`) is extraordinary Blackwell engineering -- it is already near-optimal
out of the box. When we implemented FlashAttention-4-class forward and backward kernels inside Sleek, two things
surprised us: how little rented GPU time the whole effort cost (~$4 on Modal across B200 and B300), and how
easily a structured generator with cheap A/B sweeps let us both learn from upstream FA4 and surface two clean
schedule improvements to contribute back.**

## Why we started, and why it cost ~$4

Building a warp-specialised Blackwell `tcgen05` attention kernel by hand usually assumes a dedicated B200 box. Our
workstation only has an RTX 5070 Ti (`sm_120a`), which does not even execute `tcgen05` instructions. Every B200 and
B300 measurement had to run on rented Modal GPUs at `$0.0021/s` (B200) and `$0.0025/s` (B300).

Here is the unedited Modal spend ledger for the entire FA4 effort (including B200 `ncu` profiling, B300 bring-up, and
every failed run or timeout retry):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Spend slice</th>
      <th>What it covers</th>
      <th class="num">Modal spend</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Strictly FA4 &amp; attention launches</strong></td>
      <td>fwd v2&ndash;v5.4, bwd v2.1&ndash;v2.6, B200 <code>ncu</code>, B300 zero-recompile &amp; native <code>sm_103f</code>, upstream PR A/B</td>
      <td class="num cell-good-2"><strong>$3.80</strong><br><span class="cmp-note"><code>$3.7964</code></span></td>
    </tr>
    <tr>
      <td><strong>All launches across the six FA4 engineering sprints</strong></td>
      <td>every FA4 run plus unrelated training/B300 smoke checks and three <code>$0.51</code>&ndash;<code>$0.61</code> timeout retries</td>
      <td class="num"><strong>$4.55</strong><br><span class="cmp-note"><code>$4.5455</code></span></td>
    </tr>
    <tr>
      <td><strong>Every Modal launch across the full ten-sprint Blackwell cycle</strong></td>
      <td>all FA4 work plus MoE v2, 11 CODA kernels, <code>0</code>-refusal catalogue stamps, and live B200 training</td>
      <td class="num"><strong>$5.97</strong><br><span class="cmp-note"><code>$5.9690</code></span></td>
    </tr>
  </tbody>
</table>
</div>

The reason the bill stayed around $4 is the same split we use everywhere in Sleek:

1. **All compilation and static checks run on a local CPU ($0.00).** Emitting CuTe DSL, compiling to PTX and a
   portable `.so`, running `sleek-ptx` fence lint (with an unfenced negative control), and running our uncapped
   Peled-POR `Tcgen05Spec` deadlock checker all finish before any cloud container boots.
2. **Only compact `.so` bundles travel to Modal.** No PyTorch and no remote JIT compilation run on the rented GPU.
   A typical B200 or B300 verification + interleaved benchmark container runs for 18 to 60 seconds (`$0.04` to
   `$0.15`).
3. **Every launch compares bit-exact defaults against explicit opt-in contracts.** Instead of hacking one file and
   hoping nothing drifts, Sleek keeps deterministic, bit-exact mode as the default and puts approximations behind
   explicit `OPT_CONTRACT(...)` flags so every ablation is apples-to-apples and verified against FP64 oracles.

## First, what upstream FlashAttention-4 taught us

When you benchmark carefully with B200 `ncu`, you quickly see how close to the hardware ceiling upstream
FlashAttention-4 already is:

- On `16k_mha_causal` forward, upstream `flash_attn.cute` achieved a **90.20 % L2 hit rate** (`331 GB/s` DRAM
  traffic), whereas our `v5.3` pure head-fastest grid sat at 78.42 % (`684 GB/s`, 2.07× the DRAM traffic). Adding an
  L2 head-group swizzle (`tcgen05.attn_l2_group=4`) closed that gap immediately (`+3.2 %` on B200; `+4.6 %` on B300
  to `1,455.2 TF/s`).
- On `T=8192` pure-FP32 backward, upstream FA4's `dQ_reduce_ncol=8, sdQaccum_stage=4` 4-stage shared-memory ring
  beat our 2-stage `ncol=16` ring by **+4.7 %** in the exact same 16 KiB of shared memory. Adopting `dq_chunk_cols=8`
  with 4 stages plus L2 head-band swizzling lifted Sleek `v2.6` pure-FP32 backward by **+4.6 % to +16.2 %** across
  both B200 and B300.

We also tested two ideas against upstream `main` (`dQ_reduce_ncol=16, stage=2` and forward `split_P_arrive=64/32`)
that regressed (`86.9 %` to `99.0 %` of `main`) and dropped them. Upstream's choices were there for a reason.

## What Sleek's structured sweeps surfaced for upstream FA4

Because Sleek represents grid ordering, `dQ` reduction precision, and fixed-shift rescaling as explicit plan fields,
running controlled, same-session interleaved A/B ablations on both B200 and B300 took pennies per sweep. Two
self-contained opportunities stood out clearly enough to backport cleanly onto unmodified `Dao-AILab/flash-attention`
(`b4a674a0`, `12/12` FP64 oracles PASS on both B200 and B300):

1. **Head-major grid ordering for causal non-deterministic backward (`head_major`, [PR #3402](https://github.com/Dao-AILab/flash-attention/pull/3402)):** launching heads fastest on
   `blockIdx.x` spreads concurrent CTAs across heads instead of piling KV tiles of one head onto the same L2 `dQ`
   atomic lines. On upstream FA4, that gave **+3.1 % to +21.4 %** across causal shapes (`+21.4 %` on B200 and
   `+21.2 %` on B300 at `B=4, T=2048`), with **99.9 % to 100.1 %** (zero regression) on dense backward.
2. **Opt-in prescaled FP16 TMA bulk `dQ` reduce-add (`cp.reduce.async.bulk...add.noftz.f16`, [PR #3403](https://github.com/Dao-AILab/flash-attention/pull/3403)):** prescaling the `dQ`
   fragment by a power of two before FP16 TMA atomic reduction and folding the inverse scale into `dq_postprocess`
   halves `dQ_accum` traffic. On upstream FA4, that added **+3.6 % to +6.9 %** across causal and dense shapes
   (`max rel_l2 = 0.00248` vs FP64).

Measured directly on upstream `flash_attn.cute` (`b4a674a0`) in same-session interleaved B200 and B300 runs:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Shape<br><span class="th-unit">B, T, Hq/Hkv, D</span></th>
      <th class="num">B200 <a href="https://github.com/Dao-AILab/flash-attention/pull/3402">PR #3402</a><br><span class="th-unit">head_major</span></th>
      <th class="num">B200 <a href="https://github.com/Dao-AILab/flash-attention/pull/3403">PR #3403</a><br><span class="th-unit">fp16 dQ</span></th>
      <th class="num">B200<br>combined</th>
      <th class="num">B300<br>combined</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>1, 4096, 32/8, 128</code> causal</td>
      <td class="num cell-good-1">+4.3 %</td>
      <td class="num cell-good-1">+4.1 %</td>
      <td class="num cell-good-2">+11.6 %</td>
      <td class="num cell-good-2">+11.9 %</td>
    </tr>
    <tr>
      <td class="nowrap"><code>1, 8192, 32/8, 128</code> causal</td>
      <td class="num cell-good-1">+4.5 %</td>
      <td class="num cell-good-1">+4.6 %</td>
      <td class="num cell-good-2">+10.6 %</td>
      <td class="num cell-good-2">+11.5 %</td>
    </tr>
    <tr>
      <td class="nowrap"><code>1, 8192, 16/16, 128</code> causal</td>
      <td class="num cell-good-1">+6.4 %</td>
      <td class="num cell-good-1">+4.8 %</td>
      <td class="num cell-good-2">+13.2 %</td>
      <td class="num cell-good-2">+12.4 %</td>
    </tr>
    <tr>
      <td class="nowrap"><code>1, 8192, 32/8, 64</code> causal</td>
      <td class="num cell-good-1">+7.4 %</td>
      <td class="num cell-good-1">+3.6 %</td>
      <td class="num cell-good-2">+12.3 %</td>
      <td class="num cell-good-2">+11.8 %</td>
    </tr>
    <tr>
      <td class="nowrap"><code>4, 2048, 32/8, 128</code> causal</td>
      <td class="num cell-good-3">+21.4 %</td>
      <td class="num cell-good-1">+5.0 %</td>
      <td class="num cell-good-3">+27.3 %</td>
      <td class="num cell-good-3">+28.8 %</td>
    </tr>
    <tr>
      <td class="nowrap"><code>1, 8192, 16/16, 128</code> dense</td>
      <td class="num">99.9 % <span class="cmp-note">(no-op)</span></td>
      <td class="num cell-good-1">+4.8 %</td>
      <td class="num cell-good-1">+4.8 %</td>
      <td class="num cell-good-1">+7.0 %</td>
    </tr>
  </tbody>
</table>
</div>

## Where Sleek's generated FA4 stands on B200 and B300

Inside Sleek (`showcases/04-fa4-on-sleek/`, clean-room `0` copied lines, explicit FlashAttention BSD-3-Clause
attribution in `docs/dsl/FLASH-ATTENTION-BSD-3-Clause.txt`), the generated kernels now span both B200 (`sm_100f`)
and B300 (`sm_100f` zero-recompile and native `sm_103f` `tcgen05.ld.red` + `KV_STAGES=6`):

- **Zero-recompile B200 -> B300 bit-exactness:** **44 of 44** byte-identical B200 `sm_100f` `.so`
  binaries ran directly on NVIDIA B300 (`sm_103a`, 148 SMs), with **32 of 32** deterministic output digests matching
  bit-for-bit across CC 10.0 and CC 10.3 (`0` diffs), `0 B` local memory, and `92/92` FP64 oracles passing across
  B200 and B300.
- **B200 throughput:** bit-exact causal forward reaches `1,138.7 TF/s` (`0` shortcuts, `0` bit diffs); opt-in
  `OPT_CONTRACT` forward reaches `1,320.8 TF/s` on `8k_gqa_causal` (`101.8 %` clock-normalised vs `fa4_shipped`)
  and `1,470.3` / `1,519.2 TF/s` on `8k`/`16k` dense (`101.4 %`-`105.4 %` with opt-in `attn_fixed_shift`); backward
  reaches `1,127.3 TF/s` pure-FP32 (`v2.6`) and `1,236.6 TF/s` with opt-in `dq_fp16` on `8k_mha`.
- **B300 throughput (and honest gaps):** native `sm_103f` `v5.4` reaches `1,455.2 TF/s` on `16k_mha_causal`
  (`101.4 %` vs native 148-SM `fa4_sm103f` at `1,435.4 TF/s`), and `v2.6` dense backward hits `1,500.1 TF/s`
  pure-FP32 (`97.4 %`) / `1,550.4 TF/s` `dq_fp16` (`100.6 %`). On B300 `8k_gqa_causal` (`1,468.0` vs `1,602.1
  TF/s`) and dense forward (`1,534.5`-`1,551.9` vs `1,778.1`-`1,783.5 TF/s`), upstream's native `sm_103f` kernel is
  still 8 % to 14 % ahead -- a clear reminder of how strong upstream FlashAttention-4 is.

## Try the CPU checks locally right now

With Sleek (`0.1.2`, originally verified on `0.1.0`), you can plan, Peled-POR verify, and audit Showcase 04 on any laptop with zero PyTorch and no
GPU:

```console
$ SLEEK_DSL_BLOCK=torch python3 showcases/04-fa4-on-sleek/run.py --cpu-only
```

For the underlying workflow -- CPU AOT `.so` caching, `$0.00` dry-run estimates, and hard-capped Modal runs -- see
[B200 and B300 for pennies](/blog/remote-b200-for-pennies/),
[Zero-copy Triangle Attention on Blackwell](/blog/triangle-attention-on-sleek/) (built on the same Blackwell attention
compiler), the [remote Modal guide](/docs/guides/remote-modal/),
[verification records](/docs/guides/verification-records/), [PTX checks](/docs/ptx/), [Benchmarks](/benchmarks/), and
the [Changelog](/changelog/).
