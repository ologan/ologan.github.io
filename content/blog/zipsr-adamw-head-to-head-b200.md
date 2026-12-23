---
title: "ZipSR-AdamW Head-to-Head on NVIDIA Blackwell: Breaking the B200 HBM3e ALU Wall"
slug: "zipsr-adamw-head-to-head-b200"
date: 2026-12-23T02:35:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Unlisted research note comparing official zipsr-adamw (PyPI 0.2.7 and main@bca3453) against Sleek's clean-room Blackwell PTX progression (v1 to v4 with .f32x2 SIMD, CREDUX, and PDL) on RTX 5070 Ti and Modal NVIDIA B200 — reaching 200.7 µs single-tensor, 217.1 µs multi-tensor, 7/7 plugin conformance, and 1.108× PDL chain overlap."
displayTags: ["blackwell", "optimisers", "quantisation", "ptx", "pdl", "modal"]
---
**On a 900 GB/s desktop RTX 5070 Ti, 4-bit ZipSR-AdamW immediately outruns FP32 AdamW by `3.2×–3.5×` because DRAM traffic collapses from `28 B/param` to `8.125 B/param`. Move to an `8 TB/s` NVIDIA B200, however, and HBM3e becomes so fast that naive 4-bit quantisation hits a hard ALU wall — running at `0.34×–0.63×` of FP32 AdamW. This study documents our same-GPU head-to-head against official `zipsr-adamw` (`0.2.7` and `main@bca3453`), how `ncu`/`nsys`/`cuobjdump`-guided Blackwell PTX (`v1 → v4`) shattered that ALU wall to beat even `torch_fused_adamw_bf16_rtn` on B200, and our `7/7`-passing `v0.2.8.0` plugin adapter.**

This unlisted technical note is a direct follow-up to our [first Blackwell reproduction of ZipSR-AdamW](/blog/zipsr-adamw-blackwell-reproduction/), written to share reproducible hardware numbers, profiler traces, and a concrete `ZipSRKernelBackend` integration path with **Lngel Kyo / A2O Labs** ([`github.com/a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw)) and the **ZIP-SR / ZE-EDEN** authors ([arXiv:2610.12444](https://arxiv.org/abs/2610.12444), [`github.com/nubank/adamw4bit`](https://github.com/nubank/adamw4bit)). Every kernel, test, plugin adapter, benchmark script, and raw JSON receipt lives publicly in [`ologan/sleek-experiments/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw), completely outside core [Sleek](https://github.com/ologan/sleek) (`ologan-sleek`, which remains 100% PyTorch-free).

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">200.7 &mu;s</div>
    <div class="metric-label">B200 <code>67.11M</code> single-tensor<br><code>1.54&times;</code> Torch FP32 &middot; beats RTN BF16 (<code>208.9 &mu;s</code>)</div>
  </div>
  <div class="metric">
    <div class="metric-val">217.1 &mu;s</div>
    <div class="metric-label">B200 <code>64&times;1024&sup2;</code> unified MT<br><code>2.57&times;</code> vs. <code>bca3453</code> &middot; <code>6.22&times;</code> vs. <code>0.2.7</code></div>
  </div>
  <div class="metric">
    <div class="metric-val">+72.4 &mu;s</div>
    <div class="metric-label">B200 PDL chain gain (<code>1.108&times;</code>)<br><code>63/63</code> hardware PDL graph edges</div>
  </div>
  <div class="metric">
    <div class="metric-val">7 / 7 PASS</div>
    <div class="metric-label">Official plugin conformance<br><code>lag-128 |z| &le; 0.82</code> &middot; <code>$0.52</code> total B200</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; maintainer reply summary, clean-room benchmark methodology, B200 head-to-head results, <code>bca3453</code> sweep, hardware profiler catches, and <code>v0.2.8.0</code> plugin integration:</p>
  <ol>
    <li><a href="#maintainer-reply">Direct reply to the <code>a2o-labs/zipsr-adamw</code> maintainers (<code>bca3453</code> B200, PRNG lag-128 &amp; <code>step_multi()</code>)</a></li>
    <li><a href="#methodology-and-alu-wall">Methodology, clean-room boundary &amp; why HBM3e flips 4-bit AdamW compute-bound</a></li>
    <li><a href="#single-tensor-progression">Single-tensor head-to-head: <code>v1 &rarr; v2 &rarr; v3 &rarr; v4</code> vs. <code>zipsr-adamw==0.2.7</code> (5070 Ti &amp; B200)</a></li>
    <li><a href="#multitensor-bca3453-and-pdl">Multi-tensor <code>64&times;1024&sup2;</code>, live B200 sweep of <code>main@bca3453</code>, and Blackwell PDL chain overlap</a></li>
    <li><a href="#profiler-guided-engineering">What <code>ncu</code>, <code>nsys</code>, <code>cuobjdump</code> &amp; B200 micro-ablation caught early</a></li>
    <li><a href="#prng-conformance-and-plugin"><code>v4</code> PRNG lag-128 check, 7/7 plugin conformance &amp; descriptor contract for <code>v0.2.8.0</code></a></li>
    <li><a href="#source-code-and-reproduce">Source code, raw JSON receipts &amp; reproduction costs</a></li>
  </ol>
</nav>

---

## 1. Direct Reply to the `a2o-labs/zipsr-adamw` Maintainers {#maintainer-reply}

Here is our direct three-point response covering the live Modal B200 pass on `main@bca3453`, `v4`'s PRNG lag-128 and conformance results, and the `step_multi()` plugin ABI we recommend for `v0.2.8.0`. All code, tests, plugin bindings, and raw JSON receipts are public in [`github.com/ologan/sleek-experiments/tree/main/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw).

### 1.1 Live B200 Pass on `main@bca3453` (`128 MiB` L2 Flush, `148` SMs)

Raw receipt: [`results_official_main_bca3453_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_official_main_bca3453_modal_b200.json).

- **Capturable multi-tensor (`64 × 1024 × 1024`):** Huge win — `mt_fused` landed at **`558.1 µs`** (`0.977 TB/s`) vs. `2,161.2 µs` (`640` launches) for `single_capturable_ref` (**`3.873×` faster** on B200).
- **`num_warps` × `philox_rounds` (`8192 × 8192`, CUDA Graph):** Interesting surprise — even though offline `ptxas` drops registers from `80r → 56r` at `nw=4`, live B200 strongly prefers **`nw=1`**:
  - `sr_nocaut`: `nw=1` **`452.6 µs`** (`pr=5`, `1.205 TB/s`) / `479.2 µs` (`pr=7`) vs. `nw=2` `544.8 µs` vs. `nw=4` `809.0 µs` (**`1.79×` slower**).
  - `sr_default`: `nw=1` **`469.0 µs`** (`pr=5`) / `497.6 µs` (`pr=7`) vs. `nw=2` `582.8 µs` vs. `nw=4` `883.5 µs`.
  - `kahan`: `nw=1` **`563.2 µs`** (`pr=5`) / `577.6 µs` (`pr=7`) vs. `nw=2` `718.7 µs` vs. `nw=4` `991.2 µs`.
  - Keeping **`nw=1` + `philox_rounds=5`** (`-26.6 µs` / `+5.9%` vs. `pr=7`) is the clear B200 Triton sweet spot.

### 1.2 Sleek `v4`, PRNG Lag-128 Check & `verify_backend_conformance`

- **Sleek `v4` ([`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py)):** Adding Blackwell PTX 8.8 `.f32x2` vector SIMD, 1-instruction `redux.sync.max.u32` (`CREDUX`), PDL (`griddepcontrol`), and unified `55r` multi-tensor dispatch reached **`200.7 µs` const / `206.9 µs` rand** (min `198.6 µs`, `2.72 TB/s`, **`1.54×` Torch FP32**, beating even `torch_fused_adamw_bf16_rtn` at `208.9 µs`!) on B200 single-tensor and **`217.1 µs`** on `64 × 1024 × 1024` MT (`+72.4 µs` / `1.108×` PDL chain overlap across `63/63` edges).
- **Lag-128 block autocorrelation (`5` seeds × `4.19M` elements / `32,768` blocks per seed; [`test_zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_zipsr_adamw.py)):** `v4`'s per-lane `lowbias32` + single-IMAD PCG-LCG scored **`w_lag128 z ∈ [-0.77, +0.34]`** and **`v_lag128 z ∈ [-0.82, -0.24]`** (binary `p=0.5` coin-flip `|z| ≤ 1.08`, within-lane cross-draw `|z| ≤ 2.45`).
- **`verify_backend_conformance` (`main@bca3453`):** Our single-launch adapter [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py) (`SleekZipSRBackend`, consuming `plugin_api`'s four `0-D` device scalars directly with `0` extra ATen ops and `0` host syncs) passed **`7/7` green** (`passed=True`, `signed_global_bias_z = 0.0865`, `bias_z_score = 2.1165`, `var_ratio = 1.1347`, `mean_abs_diff = 2.29e-4`), with `step_multi()` inside `torch.cuda.CUDAGraph` matching `step_single()` **bit-exact** across mixed shapes including non-128 tails.

### 1.3 Proposed `step_multi()` Signature for `v0.2.8.0`

Implemented and tested in [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py), mirroring `step_single()` 1-to-1 with `Sequence[Tensor]` per-tensor arguments, the same four `0-D` device scalars `(lr_t, inv_bc1_t, inv_bc2_t, step_t)`, and an optional opaque `plan` handle from `prepare_multi(...)` (keeping descriptor H2D transfers outside `CUDAGraph` capture, with automatic pointer-key caching inside the backend when `plan=None`):

```python
def prepare_multi(
    self,
    *,
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    m_qs: Sequence[torch.Tensor],
    v_qs: Sequence[torch.Tensor],
    m_scales: Sequence[torch.Tensor],
    v_scales: Sequence[torch.Tensor],
    param_ids: Sequence[int],
) -> Any: ...

def step_multi(
    self,
    *,
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    m_qs: Sequence[torch.Tensor],
    v_qs: Sequence[torch.Tensor],
    m_scales: Sequence[torch.Tensor],
    v_scales: Sequence[torch.Tensor],
    kahan_i8s: Sequence[torch.Tensor | None] | None = None,
    lr_t: torch.Tensor,
    inv_bc1_t: torch.Tensor,
    inv_bc2_t: torch.Tensor,
    wd: float,
    beta1: float,
    beta2: float,
    eps: float,
    seed_u64: int,
    step_t: torch.Tensor,
    param_ids: Sequence[int],
    weight_mode: int = 1,
    epilogue: int = 0,
    epilogue_buffers: Sequence[Any | None] | None = None,
    stream: Any | None = None,
    plan: Any | None = None,
) -> None: ...
```

Three small additions would make the `v0.2.8.0` hook even cleaner:

1. **Allow routing `N ≥ 1` through `step_multi()` on `sm_100`** — our unified `55r` multi-tensor kernel beat our separate `48r` single-tensor kernel by **`-81 µs`** on B200 (`205.2` vs. `286.1 µs`).
2. **Add optional `use_cautious: bool = False` (or per-tensor `cautious_flags`) and `m_nf4_sr: bool = False`** to `supports()` / `step_multi()` so Sleek can opt cleanly into default Cautious updates next while falling back safely today.
3. **Pin checkpoint layout metadata** (`block_size = 128`, `nibble_order = "lo_even_hi_odd"`, `v_scale_domain = "v"`) in `backend_conformance.py` for guaranteed Triton ↔ Sleek checkpoint portability.

Full tables, profiler counters, and reproduction commands follow below.

---

## 2. Methodology, Clean-Room Boundary & Why HBM3e Flips 4-Bit AdamW Compute-Bound {#methodology-and-alu-wall}

All head-to-head timings run on the **same GPU, same Python/CUDA/PyTorch/Triton stack** (`Python 3.14`, `PyTorch 2.13.0+cu130`, `Triton 3.7.1`, `CUDA 13.5`, `ologan-sleek 0.2.0`), with explicit L2 cache flushes (`64 MiB` on RTX 5070 Ti `sm_120a`, `128 MiB` on Modal NVIDIA B200 `sm_100`), pre-capture warmup so JIT compilation is never timed, and strict bit-level verification that parameters update on every step. All Sleek PTX kernels (`v1`–`v4`) are written clean-room from the published algorithms and verified solely against our own `ptxas`/`cuobjdump` SASS and hardware counters; third-party Triton kernels are executed strictly as unmodified black-box wheels (`zipsr-adamw==0.2.7` and `main@bca3453`) in isolated overlays.

The core architectural division of labour is complementary rather than competitive: **A2O Labs' Triton stack** provides portable cross-vendor execution (AMD ROCm + NVIDIA CUDA) plus full training ergonomics — `Emb32`/`LN32` grouping, Cautious updates, FSDP2/DTensor, Kahan/ECO modes, and AsyncDCP. **Sleek PTX** targets the opposite end of the trade-off: zero-spill, hardware-native Blackwell (`sm_100a`/`sm_100f`/`sm_120a`) micro-kernels. Wiring the two together via `v0.2.8.0`'s `ZipSRKernelBackend` plugin hook gives PyTorch users both portability and bare-metal B200 speed.

Why did 4-bit AdamW initially slow down on B200? Standard FP32 AdamW moves `28 B/param` and executes only `113.1M` warp instructions for `67.11M` parameters (`0.9%` ALU, `86.6%` DRAM peak on RTX 5070 Ti; `6.08–6.70 TB/s` on B200). By contrast, 4-bit ZipSR-AdamW drops DRAM traffic `3.45×` to `8.125 B/param` (`7.74–7.87 B/p` measured by `ncu`), but adds codebook dequantisation, warp-wide scale reductions, bracket search, division-free preconditioner-space SR, BF16-SR, and stateless PRNG. On RTX 5070 Ti (`896 GB/s`), DRAM still dominates; on B200 (`8 TB/s` HBM3e), `8.125 B/p` takes under `75 µs` of memory bandwidth, exposing every wasted ALU instruction immediately.

---

## 3. Single-Tensor Head-to-Head: `v1 → v2 → v3 → v4` vs. `zipsr-adamw==0.2.7` {#single-tensor-progression}

Every optimiser first passes the **sub-ULP BF16 stagnation gate** (`(128, 128)`, `50` steps @ `lr = 1e-3`, expected mean `0.9500`): both `sleek_bf16_rtn` and `torch_fused_bf16_rtn` freeze completely at `1.00000`, whilst every stochastic-rounding variant converges cleanly (`v1`/`nodiv`: `0.95021`, `v2`: `0.95013`, `v3`: `0.95027`, **`v4`: `0.95019`**, `official_027` `bf16_sr_noeco`: `0.95001`, `bf16_int8_kahan`: `0.94922`) with bit-identical results across RTX 5070 Ti and B200.

On `67.11M` (`8192 × 8192`, L2-flushed CUDA Graph, `const` / Gaussian `rand` initialisation; raw receipts in [`results_vs_official_027_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_rtx5070ti.json) and [`results_vs_official_027_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_modal_b200.json)):

<div class="bench-panel bench-panel-wide" aria-label="Linear-scale NVIDIA B200 CUDA Graph latency comparison for single-tensor 67.11M and multi-tensor 64x1024x1024 ZipSR-AdamW">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Beats FP32 AdamW on B200 (<code>v3</code> / <code>v4</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>FP32 / BF16 baselines</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>Sleek <code>v2</code> intermediate</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-warn"></span>Triton <code>0.2.7</code> / <code>bca3453</code></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-bad"></span>ALU wall / capturable bypass</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">B200 Single-Tensor <code>8192&times;8192</code> (67.11M)</div>
        <span class="visual-scale-note">CUDA Graph &middot; lower is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_zipsr_v1</code> <span class="bar-sub">(10 div.rn)</span></span><span class="bar-val bar-val-bad">817.2 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Sleek v1: 817.2 microseconds"><span class="bar-fill bar-fill-bad" style="width: 100%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>official_027</code> <span class="bar-sub">(cautious=False)</span></span><span class="bar-val bar-val-warn">489.5 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Official 0.2.7: 489.5 microseconds"><span class="bar-fill bar-fill-warn" style="width: 59.9%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>main@bca3453</code> <span class="bar-sub">(nw=1, pr=5)</span></span><span class="bar-val bar-val-warn">452.6 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Main bca3453 nw=1 pr=5: 452.6 microseconds"><span class="bar-fill bar-fill-warn" style="width: 55.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_zipsr_v2</code> <span class="bar-sub">(SHFL.IDX)</span></span><span class="bar-val">335.8 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Sleek v2: 335.8 microseconds"><span class="bar-fill bar-fill-mid" style="width: 41.1%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>torch_fused_fp32</code> <span class="bar-sub">(8 B/p)</span></span><span class="bar-val">309.3 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="PyTorch fused FP32: 309.3 microseconds"><span class="bar-fill bar-fill-muted" style="width: 37.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_fp32_master</code> <span class="bar-sub">(12 B/p)</span></span><span class="bar-val">280.6 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Sleek FP32 master: 280.6 microseconds"><span class="bar-fill bar-fill-muted" style="width: 34.3%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_zipsr_v3</code> <span class="bar-sub">(sm_100a)</span></span><span class="bar-val bar-val-ok">221.2 &mu;s <span class="bar-mult bar-mult-ok">1.40&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Sleek v3: 221.2 microseconds"><span class="bar-fill bar-fill-ok" style="width: 27.1%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>torch_bf16_rtn</code> <span class="bar-sub">(stalls)</span></span><span class="bar-val">208.9 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="PyTorch BF16 RTN: 208.9 microseconds"><span class="bar-fill bar-fill-muted-2" style="width: 25.6%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>sleek_torch_v4</code></strong> <span class="bar-sub">(1.0625 B/p)</span></span><span class="bar-val bar-val-ok">200.7 &mu;s <span class="bar-mult bar-mult-ok">1.54&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Sleek v4 PyTorch drop-in: 200.7 microseconds, 1.54 times faster than PyTorch FP32"><span class="bar-fill bar-fill-ok" style="width: 24.6%;"></span></div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">B200 Multi-Tensor <code>64&times;1024&sup2;</code> (67.11M)</div>
        <span class="visual-scale-note">CUDA Graph &middot; lower is faster</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bca3453_ref</code> <span class="bar-sub">(640 ops)</span></span><span class="bar-val bar-val-bad">2,161.2 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="bca3453 single capturable ref: 2161.2 microseconds"><span class="bar-fill bar-fill-bad" style="width: 100%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>official_027</code> <span class="bar-sub">(capturable)</span></span><span class="bar-val bar-val-bad">1,349.6 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Official 0.2.7 capturable: 1349.6 microseconds"><span class="bar-fill bar-fill-bad" style="width: 62.4%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>bca3453_mt_fused</code> <span class="bar-sub">(3.87&times; fix)</span></span><span class="bar-val bar-val-warn">558.1 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="bca3453 fused MT: 558.1 microseconds"><span class="bar-fill bar-fill-warn" style="width: 25.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_zipsr_v2</code> <span class="bar-sub">(64 launches)</span></span><span class="bar-val">503.8 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Sleek v2: 503.8 microseconds"><span class="bar-fill bar-fill-mid" style="width: 23.3%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_fp32_master</code></span><span class="bar-val">438.5 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="Sleek FP32 master: 438.5 microseconds"><span class="bar-fill bar-fill-muted" style="width: 20.3%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>torch_fused_fp32</code></span><span class="bar-val">313.3 &mu;s</span></div>
        <div class="bar-track" role="img" aria-label="PyTorch fused FP32: 313.3 microseconds"><span class="bar-fill bar-fill-muted" style="width: 14.5%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><code>sleek_torch_v3</code> <span class="bar-sub">(1 launch)</span></span><span class="bar-val bar-val-ok">256.1 &mu;s <span class="bar-mult bar-mult-ok">1.22&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Sleek v3 MT: 256.1 microseconds"><span class="bar-fill bar-fill-ok" style="width: 11.8%;"></span></div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row"><span class="bar-name"><strong><code>sleek_torch_v4</code></strong> <span class="bar-sub">(MT+PDL)</span></span><span class="bar-val bar-val-ok">217.1 &mu;s <span class="bar-mult bar-mult-ok">1.44&times;</span></span></div>
        <div class="bar-track" role="img" aria-label="Sleek v4 MT: 217.1 microseconds, 1.44 times faster than PyTorch FP32"><span class="bar-fill bar-fill-ok" style="width: 10.0%;"></span></div>
      </div>
    </div>
  </div>
  <p class="bench-footnote"><strong>Exact linear scale</strong> (shorter bar = lower step latency on NVIDIA B200 with <code>128 MiB</code> L2 flush). Green multiplier badges report speedup vs. <code>torch_fused_adamw_fp32</code>.</p>
</div>

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Optimiser<br>Variant</th>
      <th class="num">State<br><span class="th-unit">B/p</span></th>
      <th class="num"><code>ncu</code><br>Insts<br><span class="th-unit">M</span></th>
      <th class="num">5070 Ti<br><span class="th-unit">const / rand &middot; &mu;s</span></th>
      <th class="num">B200<br><span class="th-unit">const / rand &middot; &mu;s</span></th>
      <th class="num">vs. Sleek<br>FP32<br><span class="th-unit">B200</span></th>
      <th class="num">vs. Torch<br>FP32<br><span class="th-unit">B200</span></th>
      <th class="num">B200<br>Eff. BW<br><span class="th-unit">TB/s</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>sleek_adamw_fp32_master</code><br><span class="cmp-note"><code>sm_100f</code> AOT &middot; FP32 master</span></td>
      <td class="num">12.000</td>
      <td class="num">&mdash;</td>
      <td class="num">2,487.3 / 2,490.4</td>
      <td class="num">280.6 / 280.6<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:34.3%;"></span></div></td>
      <td class="num">1.00&times;</td>
      <td class="num cell-good-1">1.10&times;</td>
      <td class="num">6.70</td>
    </tr>
    <tr>
      <td class="nowrap"><code>torch_fused_adamw_fp32</code><br><span class="cmp-note">fused, capturable</span></td>
      <td class="num">8.000*</td>
      <td class="num">113.1</td>
      <td class="num">2,483.2 / 2,485.3</td>
      <td class="num">309.3 / 309.3<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:37.8%;"></span></div></td>
      <td class="num">0.91&times;</td>
      <td class="num">1.00&times;</td>
      <td class="num">6.08</td>
    </tr>
    <tr>
      <td class="nowrap"><code>torch_fused_adamw_bf16_rtn</code><br><span class="cmp-note">no SR &middot; stalls sub-ULP</span></td>
      <td class="num">4.000</td>
      <td class="num">&mdash;</td>
      <td class="num">1,257.5 / 1,257.5</td>
      <td class="num">208.9 / 208.9<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:25.6%;"></span></div></td>
      <td class="num cell-good-1">1.34&times;</td>
      <td class="num cell-good-1">1.48&times;</td>
      <td class="num">4.50</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_adamw_sr</code><br><span class="cmp-note"><code>hw</code> B200 / <code>sw</code> 5070 Ti</span></td>
      <td class="num">8.000</td>
      <td class="num">&mdash;</td>
      <td class="num">1,927.2 / 1,923.1</td>
      <td class="num cell-warn-1">419.8 / 419.8<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:51.4%;"></span></div></td>
      <td class="num cell-warn-1">0.67&times;</td>
      <td class="num cell-warn-1">0.74&times;</td>
      <td class="num">3.52</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_baseline</code><br><span class="cmp-note"><code>v1</code> &middot; 10 <code>div.rn</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num cell-bad-2">760.2</td>
      <td class="num">1,140.7 / 1,089.6</td>
      <td class="num cell-bad-2">817.2 / 776.2<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div></td>
      <td class="num cell-bad-2">0.34&ndash;0.36&times;</td>
      <td class="num cell-bad-2">0.38&ndash;0.40&times;</td>
      <td class="num cell-bad-2">0.67&ndash;0.70</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_nodiv_exp</code><br><span class="cmp-note">0 <code>div.rn</code> &middot; scalar <code>selp</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num cell-bad-1">501.7</td>
      <td class="num cell-good-2">729.1 / 735.3</td>
      <td class="num cell-bad-1">614.4 / 614.4<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:75.2%;"></span></div></td>
      <td class="num cell-bad-1">0.46&times;</td>
      <td class="num cell-bad-1">0.50&times;</td>
      <td class="num cell-bad-1">0.89</td>
    </tr>
    <tr>
      <td class="nowrap"><code>official_zipsr_027</code><br><span class="cmp-note"><code>cautious=False</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num cell-warn-1">401.9</td>
      <td class="num cell-good-1">778.2 / 780.3</td>
      <td class="num cell-warn-2">489.5 / 491.5<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:59.9%;"></span></div></td>
      <td class="num cell-warn-2">0.57&times;</td>
      <td class="num cell-warn-2">0.63&times;</td>
      <td class="num cell-warn-1">1.11</td>
    </tr>
    <tr>
      <td class="nowrap"><code>official_zipsr_027</code><br><span class="cmp-note"><code>cautious=True</code> (default)</span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num cell-warn-1">415.5</td>
      <td class="num cell-good-1">751.6 / 757.8</td>
      <td class="num cell-warn-2">497.7 / 497.7<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:60.9%;"></span></div></td>
      <td class="num cell-warn-2">0.56&times;</td>
      <td class="num cell-warn-2">0.62&times;</td>
      <td class="num cell-warn-1">1.10</td>
    </tr>
    <tr>
      <td class="nowrap"><code>official_zipsr_027_kahan</code><br><span class="cmp-note"><code>bf16_int8_kahan</code></span></td>
      <td class="num cell-good-1">2.0625</td>
      <td class="num">&mdash;</td>
      <td class="num">903.2 / 903.2</td>
      <td class="num cell-bad-1">591.9 / 591.8<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:72.4%;"></span></div></td>
      <td class="num cell-bad-1">0.47&times;</td>
      <td class="num cell-bad-1">0.52&times;</td>
      <td class="num cell-warn-1">1.15</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v2</code><br><span class="cmp-note">warp <code>SHFL.IDX</code> + <code>v2.u32</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num">283.6</td>
      <td class="num cell-good-3">704.5 / 702.5</td>
      <td class="num cell-warn-1">335.8 / 335.9<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:41.1%;"></span></div></td>
      <td class="num cell-warn-1">0.84&times;</td>
      <td class="num cell-warn-1">0.92&times;</td>
      <td class="num">1.62</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v3_sw</code><br><span class="cmp-note"><code>sm_100f</code> &middot; O(1) LDS + <code>.ftz</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num cell-good-1">199.2</td>
      <td class="num cell-good-2">716.8 / 716.8</td>
      <td class="num cell-good-1">233.4 / 233.5<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:28.6%;"></span></div></td>
      <td class="num cell-good-1">1.20&times;</td>
      <td class="num cell-good-1">1.33&times;</td>
      <td class="num cell-good-1">2.34</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v3_hw</code><br><span class="cmp-note"><code>sm_100a</code> &middot; HW <code>cvt.rs</code></span></td>
      <td class="num cell-good-2">1.0625</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num cell-good-2">221.2 / 221.2<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:27.1%;"></span></div></td>
      <td class="num cell-good-2">1.27&times;</td>
      <td class="num cell-good-2">1.40&times;</td>
      <td class="num cell-good-2">2.46</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v4_sw</code><br><span class="cmp-note"><code>sm_100f</code> &middot; <code>.f32x2</code> + <code>CREDUX</code> + PDL</span></td>
      <td class="num cell-good-3">1.0625</td>
      <td class="num cell-good-3">170.2</td>
      <td class="num cell-good-2">718.9 / 718.9</td>
      <td class="num cell-good-2">206.8 / 211.0<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:25.3%;"></span></div></td>
      <td class="num cell-good-2">1.33&ndash;1.36&times;</td>
      <td class="num cell-good-2">1.47&ndash;1.50&times;</td>
      <td class="num cell-good-2">2.58&ndash;2.64</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v4_hw</code><br><span class="cmp-note"><code>sm_100a</code> &middot; HW <code>cvt.rs</code> + PDL</span></td>
      <td class="num cell-good-3">1.0625</td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num cell-good-3">202.7 / 208.9<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:24.8%;"></span></div></td>
      <td class="num cell-good-3">1.34&ndash;1.38&times;</td>
      <td class="num cell-good-3">1.48&ndash;1.53&times;</td>
      <td class="num cell-good-3">2.61&ndash;2.69</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>sleek_torch_zipsr_v4</code></strong><br><span class="cmp-note">PyTorch drop-in &middot; unified MT+PDL</span></td>
      <td class="num cell-good-3">1.0625</td>
      <td class="num">&mdash;</td>
      <td class="num cell-good-2">718.9 / 718.9</td>
      <td class="num cell-good-3">200.7 / 206.9<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:24.6%;"></span></div></td>
      <td class="num cell-good-3">1.36&ndash;1.40&times;</td>
      <td class="num cell-good-3">1.50&ndash;1.54&times;</td>
      <td class="num cell-good-3">2.64&ndash;2.72</td>
    </tr>
  </tbody>
</table>
</div>

*Note:* `torch_fused_adamw_fp32` stores `8.000 B/p` FP32 moments alongside a `4 B/p` FP32 parameter (`12 B/p` FP32 total); `sleek_adamw_fp32_master` stores a `4 B/p` FP32 master copy plus `8 B/p` FP32 moments (`12.000 B/p` state) alongside a `2 B/p` BF16 live weight.

*Key highlights:*
- **4-bit ZipSR-AdamW now beats even `torch_fused_adamw_bf16_rtn` (`208.9 µs`) on B200** on both `const` (`200.7 µs`, min **`198.56 µs`**, `334.4 B params/s`) and Gaussian `rand` (`206.9 µs`, min `204.80 µs`) while preserving full 4-bit ZipSR + BF16-SR (`1.0625 B/p`, `11.29×` less state than FP32 master). At `16.78M` (`4096 × 4096`), `sleek_torch_zipsr_v4` hits **`61.44 µs`** (beating `torch_fused_adamw_bf16_rtn` `61.47 µs`, `1.40×` faster than Torch FP32 `86.02 µs`, `2.23×` faster than `0.2.7` `137.22 µs`).
- **Native Blackwell `cvt.rs.bf16x2.f32` (`sm_100a`) vs. portable SW bit-add SR (`sm_100f`):** Once `v3`/`v4` removed ALU/LUT bloat, hardware `cvt.rs` emerged cleanly at **`+5.6%` in `v3`** (`221.2` vs. `233.4 µs`) and **`+2.0%` in `v4`** (`202.7` vs. `206.8 µs`), whilst portable `sm_100f` `v4` still delivers **`1.47–1.50×` over Torch FP32** with zero architecture-specific instructions.

---

## 4. Multi-Tensor `64×1024²`, Live B200 Sweep of `main@bca3453`, and Blackwell PDL {#multitensor-bca3453-and-pdl}

### 4.1 Multi-Tensor `64 × (1024, 1024)` (`67.11M` Params, CUDA Graph vs. Eager)

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Optimiser<br>Variant</th>
      <th class="num">5070 Ti<br>Graph<br><span class="th-unit">&mu;s</span></th>
      <th class="num">5070 Ti<br>Eager<br><span class="th-unit">&mu;s</span></th>
      <th class="num">B200<br>Graph<br><span class="th-unit">&mu;s</span></th>
      <th class="num">B200<br>Eager<br><span class="th-unit">&mu;s</span></th>
      <th class="num">vs. Torch<br>FP32<br><span class="th-unit">B200 Graph</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>sleek_adamw_fp32_master</code><br><span class="cmp-note">64 launches &middot; 12 B/p</span></td>
      <td class="num">2,461.7</td>
      <td class="num">2,488.8</td>
      <td class="num">438.5<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:32.5%;"></span></div></td>
      <td class="num">509.5</td>
      <td class="num cell-warn-1">0.715&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>torch_fused_adamw_fp32</code><br><span class="cmp-note">fused MT &middot; 8 B/p</span></td>
      <td class="num">2,475.0</td>
      <td class="num">2,814.3</td>
      <td class="num">313.3<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:23.2%;"></span></div></td>
      <td class="num">393.4</td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>official_zipsr_027</code><br><span class="cmp-note"><code>cautious=False</code> &middot; <code>0.2.7</code></span></td>
      <td class="num">1,132.5</td>
      <td class="num">2,484.7<br><span class="cmp-note">840.6 GPU</span></td>
      <td class="num cell-bad-2">1,349.6<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div></td>
      <td class="num cell-bad-1">894.6</td>
      <td class="num cell-bad-2">0.232&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>official_main@bca3453</code><sup>&dagger;</sup><br><span class="cmp-note"><code>mt_fused</code> &middot; capturable fix</span></td>
      <td class="num">&mdash;</td>
      <td class="num">&mdash;</td>
      <td class="num cell-warn-1">558.1<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:41.4%;"></span></div></td>
      <td class="num cell-bad-1">1,420.8</td>
      <td class="num cell-warn-1">0.561&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v2</code><br><span class="cmp-note">64 launches</span></td>
      <td class="num cell-good-3">688.1</td>
      <td class="num">1,172.1</td>
      <td class="num cell-warn-1">503.8<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:37.3%;"></span></div></td>
      <td class="num">549.3</td>
      <td class="num cell-warn-1">0.622&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_zipsr_v3</code><br><span class="cmp-note">fused MT &middot; 1 launch</span></td>
      <td class="num cell-good-2">720.9</td>
      <td class="num cell-good-3">768.8</td>
      <td class="num cell-good-2">258.1<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:19.1%;"></span></div></td>
      <td class="num cell-good-2">266.4</td>
      <td class="num cell-good-2">1.214&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><code>sleek_torch_zipsr_v3</code><br><span class="cmp-note">PyTorch drop-in &middot; 1 launch</span></td>
      <td class="num cell-good-2">720.9</td>
      <td class="num cell-good-1">1,021.9</td>
      <td class="num cell-good-2">256.1<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:19.0%;"></span></div></td>
      <td class="num cell-good-1">313.9</td>
      <td class="num cell-good-2">1.223&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>sleek_zipsr_v4</code></strong><br><span class="cmp-note">unified MT+PDL &middot; 1 launch</span></td>
      <td class="num cell-good-2">718.9</td>
      <td class="num cell-good-3">769.6</td>
      <td class="num cell-good-3">219.1<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:16.2%;"></span></div></td>
      <td class="num cell-good-3">225.2</td>
      <td class="num cell-good-3">1.430&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>sleek_torch_zipsr_v4</code></strong><br><span class="cmp-note">PyTorch drop-in &middot; 1 launch</span></td>
      <td class="num cell-good-2">720.9</td>
      <td class="num cell-good-1">1,018.8</td>
      <td class="num cell-good-3">217.1<div class="cmp-mini-bar" style="margin-left:auto;max-width:110px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:16.1%;"></span></div></td>
      <td class="num cell-good-2">271.9</td>
      <td class="num cell-good-3">1.443&times;</td>
    </tr>
  </tbody>
</table>
</div>

*<sup>†</sup>Measured via `main@bca3453`'s standalone `bench_blackwell_mt_cudagraph.py` on the same Modal B200 with `128 MiB` L2 flush (`use_cautious=True`, `philox_rounds=7`); see §4.2.*

### 4.2 Live Modal B200 Sweep of `a2o-labs/zipsr-adamw` `main@bca3453` (`$0.0786`)

In `0.2.7`, `capturable=True` fell back from multi-tensor bucketing to `64` single-tensor launches plus per-tensor ATen scalar ops (`1,349.6 µs` on B200). On `main@bca3453`, the authors landed the capturable fused multi-tensor fix and asked us to run their standalone `benchmarks/bench_blackwell_mt_cudagraph.py --num-warps 1,2,4 --philox-rounds 5,7 --l2-flush --l2-flush-mb 128` live on B200 (`sm_100`, `148` SMs; raw receipt in [`results_official_main_bca3453_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_official_main_bca3453_modal_b200.json)):

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Config<br><span class="th-unit"><code>main@bca3453</code> &middot; B200 &middot; 128 MiB L2</span></th>
      <th class="num">Warps<br><span class="th-unit">nw</span></th>
      <th class="num">Philox<br><span class="th-unit">rounds</span></th>
      <th class="num">Eager<br><span class="th-unit">&mu;s</span></th>
      <th class="num">CUDA<br>Graph<br><span class="th-unit">&mu;s</span></th>
      <th class="num">Graph Est.<br>BW<br><span class="th-unit">TB/s</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>sr_nocaut</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=False</code></span></td>
      <td class="num cell-good-2">1</td>
      <td class="num cell-good-2">5</td>
      <td class="num">1,086.5</td>
      <td class="num cell-good-3">452.6</td>
      <td class="num cell-good-3">1.205<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:99.9%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_nocaut</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=False</code></span></td>
      <td class="num">1</td>
      <td class="num">7</td>
      <td class="num">1,115.6</td>
      <td class="num cell-good-1">479.2</td>
      <td class="num cell-good-1">1.138<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:94.4%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_nocaut</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=False</code></span></td>
      <td class="num cell-warn-1">2</td>
      <td class="num">5 / 7</td>
      <td class="num">1,186.9 / 1,179.6</td>
      <td class="num cell-warn-1">544.8 / 551.0</td>
      <td class="num cell-warn-1">1.001 / 0.990<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:83.0%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_nocaut</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=False</code></span></td>
      <td class="num cell-bad-2">4</td>
      <td class="num">5 / 7</td>
      <td class="num">1,437.5 / 1,464.7</td>
      <td class="num cell-bad-2">809.0 / 839.6</td>
      <td class="num cell-bad-2">0.674 / 0.649<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:55.9%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_default</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=True</code></span></td>
      <td class="num cell-good-2">1</td>
      <td class="num cell-good-2">5</td>
      <td class="num">1,102.5</td>
      <td class="num cell-good-2">469.0</td>
      <td class="num cell-good-2">1.163<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:96.4%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_default</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=True</code></span></td>
      <td class="num">1</td>
      <td class="num">7</td>
      <td class="num">1,129.7</td>
      <td class="num cell-good-1">497.6</td>
      <td class="num cell-good-1">1.096<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:90.9%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>sr_default</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>cautious=True</code></span></td>
      <td class="num cell-warn-1">2 / 4</td>
      <td class="num">7</td>
      <td class="num">1,228.8 / 1,577.3</td>
      <td class="num cell-bad-1">598.0 / 918.6</td>
      <td class="num cell-bad-1">0.912 / 0.594<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:49.3%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>kahan</code><br><span class="cmp-note"><code>8192&times;8192</code> &middot; <code>bf16_int8_kahan</code></span></td>
      <td class="num cell-good-1">1</td>
      <td class="num">5 / 7</td>
      <td class="num">1,183.2 / 1,202.7</td>
      <td class="num">563.2 / 577.6</td>
      <td class="num cell-good-2">1.206 / 1.176<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:100%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>mt_fused</code></strong><br><span class="cmp-note"><code>64&times;1024&sup2;</code> &middot; capturable MT fix</span></td>
      <td class="num cell-good-2">1</td>
      <td class="num">7</td>
      <td class="num">1,420.8</td>
      <td class="num cell-good-2">558.1</td>
      <td class="num cell-good-1">0.977<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:81.0%;"></span></div></td>
    </tr>
    <tr>
      <td class="nowrap"><code>single_capturable_ref</code><br><span class="cmp-note"><code>64&times;1024&sup2;</code> &middot; <code>mt_max_numel=0</code> (640 ops)</span></td>
      <td class="num">1</td>
      <td class="num">7</td>
      <td class="num cell-bad-2">40,237.7</td>
      <td class="num cell-bad-2">2,161.2</td>
      <td class="num cell-bad-2">0.252<div class="cmp-mini-bar" style="margin-left:auto;max-width:100px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:20.9%;"></span></div></td>
    </tr>
  </tbody>
</table>
</div>

Two crisp findings stand out on live B200 silicon:
1. **Huge win on capturable multi-tensor:** `bca3453`'s `mt_fused` delivers a **`3.873×` CUDA Graph speedup** (`2,161.2 → 558.1 µs`), eliminating the single-tensor capturable bypass completely.
2. **Offline register count misled on `num_warps`:** Although offline `ptxas` drops registers from `80r` (`nw=1`) to `56r` (`nw=4`), live B200 runs **`1.79×` slower at `nw=4`** (`452.6 → 544.8 → 809.0 µs` on `sr_nocaut`, with the exact same monotonic regression on `sr_default` and `kahan`). Splitting a 128-element block across 4 warps introduces cross-warp shared-memory reductions and collapses per-thread ILP. Keeping `nw=1` with `philox_rounds=5` (`452.6 µs`, `-26.6 µs` / `+5.9%` over `pr=7`) is the clear Triton B200 sweet spot.

### 4.3 Blackwell Programmatic Dependent Launch (PDL) Chain A/B (`64 × 1M`)

Whenever sequential kernels chain inside a `CUDAGraph` (heterogeneous parameter groups, `tick_u32 → update`, or backward epilogue → optimiser), Blackwell PDL (`griddepcontrol.wait` / `griddepcontrol.launch_dependents` + `CUDAGraph.upgrade_pdl_edges()`) lets the next kernel run its shared-memory O(1) LUT setup and `bar.sync 0` while the previous kernel's tail drains:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Sequential Chain<br><span class="th-unit">64 &times; 1M in <code>sleek.cuda.CUDAGraph</code></span></th>
      <th class="num">Nodes /<br>PDL Edges</th>
      <th class="num">RTX 5070 Ti<br><span class="th-unit">median (min) &middot; &mu;s</span></th>
      <th class="num">NVIDIA B200<br><span class="th-unit">median (min) &middot; &mu;s</span></th>
      <th class="num">B200 Gain<br><span class="th-unit">saved / speedup</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td class="nowrap"><code>v4_chain_pdl_off</code><br><span class="cmp-note">standard sequential edges</span></td>
      <td class="num">64 / 0</td>
      <td class="num">680.00<br><span class="cmp-note">min 677.95</span></td>
      <td class="num">743.74<br><span class="cmp-note">min 729.09</span><div class="cmp-mini-bar" style="margin-left:auto;max-width:120px;" aria-hidden="true"><span class="cmp-mini-fill" style="width:100%;"></span></div></td>
      <td class="num">1.000&times;</td>
    </tr>
    <tr>
      <td class="nowrap"><strong><code>v4_chain_pdl_on</code></strong><br><span class="cmp-note"><code>upgrade_pdl_edges()</code></span></td>
      <td class="num cell-good-2">64 / 63</td>
      <td class="num">685.02<br><span class="cmp-note">min 679.68 &middot; DRAM-sat.</span></td>
      <td class="num cell-good-3">671.36<br><span class="cmp-note">min 659.42</span><div class="cmp-mini-bar" style="margin-left:auto;max-width:120px;" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width:90.3%;"></span></div></td>
      <td class="num cell-good-3">+72.38 &mu;s<br><span class="cmp-note">1.108&times;</span></td>
    </tr>
  </tbody>
</table>
</div>

`nsys` timeline inspection verified **`0/63` overlapping pairs** (`med_gap = +0.192 µs`) with `pdl=False` vs. **`63/63` concurrent hardware launches** (`med_gap = -1.696 µs`) with `pdl=True`, yielding **`+72.38 µs` (`1.108×`)** end-to-end savings on B200's 148 SMs.

---

## 5. What `ncu`, `nsys`, `cuobjdump` & B200 Micro-Ablation Caught Early {#profiler-guided-engineering}

Every jump from `817.2 µs` (`v1`) → `335.8 µs` (`v2`) → `221.2 µs` (`v3`) → **`200.7 µs`** (`v4`) tracked `ncu` warp instruction count almost linearly (`760.2M → 283.6M → 199.2M → 170.2M`, with `v4` reaching `40r`, `91.3%` occupancy, and `15.6%` ALU on `sm_120a`), driven by:
- **O(1) exact direct-indexed CTA shared-memory quantisation (`v3`):** `32` linear NF4 bins + `28` IEEE-754 log-bit `sqrt(v)` buckets (zero collisions, 1 exact boundary check) via `LDS.64`/`LDS.128`, plus `.ftz` on `sqrt.approx.ftz` / `rcp.approx.ftz` (removing `36` `ptxas` subnormal-guard instructions).
- **Blackwell PTX 8.8 `.f32x2` + `redux.sync.max.u32` (`v4`):** `38` native 2-wide FP32 SIMD ops (`FFMA2`/`FMUL2`/`FADD2` on `sm_100*`, auto-lowering cleanly on `sm_120a`) plus 1-instruction `CREDUX.MAX` replacing 20 butterfly instructions (`10 SHFL.BFLY + 10 FMNMX`).
- **Four real regressions caught before shipping:**
  1. *`256×float2` shared-memory pair-LUT (`LDS.64` dequant):* Removed 16 static SASS insts, **but `ncu` caught it doubling shared-memory bank conflicts (`11.07M → 21.19M`) and jumping `stall_mio_throttle` `12×` (`1.56% → 18.76%`)** — rejected in favour of zero-bank-conflict `SHFL.IDX`.
  2. *`ptxas` `sm_100a` `PREEXIT` uniform-register demotion:* Placing `griddepcontrol.launch_dependents;` after a convergent `EXIT:` merge label caused `ptxas` to emit **`62 R2UR`** instructions and bloat `48r → 63r`. Moving it to a single active-path site immediately before `ret;` restored **`R2UR = 0`** and `48r`/`55r`.
  3. *`ptxas` `LDG.E.CONSTANT` hoisting above `ACQBULK`:* `ld.global.nc` on the 6 dynamic scalar buffers (`lr`, `step_u32`, etc.) let `ptxas` hoist all 6 loads *above* `griddepcontrol.wait`. Switching dynamic scalars to plain `ld.global` verified **`0` `LDG`s before `ACQBULK`** on `sm_120a`, `sm_100a`, and `sm_100f`.
  4. *B200 `48r` 10-CTA/SM lockstep contention vs. unified `55r` `v4_mt`:* Our 16-variant B200 micro-ablation caught the separate `48r` `v4_1T` (`10` CTAs/SM) stalling at `278–286 µs` (`t=256` regressed to `381.2 µs`), whereas unified `55r` `v4_mt` (`9` CTAs/SM) ran the exact same single tensor in **`205.2 µs` (`-81 µs`)**. Unifying `v4` dispatch at `min_mt = 1` locked in **`200.7–202.7 µs`** single-tensor AND **`217.1–219.1 µs`** multi-tensor with one kernel.

---

## 6. `v4` PRNG Lag-128 Check, 7/7 Plugin Conformance & Descriptor Contract {#prng-conformance-and-plugin}

### 6.1 Lag-128 Block Autocorrelation on `v4`'s `lowbias32` + PCG-LCG PRNG

Following the `a2o-labs/zipsr-adamw` team's finding that `philox_rounds=4` fails lag-128 block autocorrelation (`z = +8.15`), we tested `v4`'s per-lane `lowbias32(rng_base ^ (idx0 * 0xC2B2AE3D))` + single-IMAD PCG-LCG PRNG across **5 seeds × `4,194,304` elements (`32,768` blocks of 128 per seed)** (also codified as a CPU unit test in [`test_zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_zipsr_adamw.py)):

- **BF16-SR `u_w` lag-128:** `z ∈ [-0.77, +0.34]` (binary `p = 0.5` coin-flip `|z| ≤ 0.95`; block-mean lag-1 `|z| ≤ 2.31`).
- **ZIP-SR `v` `u_v` lag-128:** `z ∈ [-0.82, -0.24]` (binary `|z| ≤ 1.08`; block-mean lag-1 `|z| ≤ 2.37`).
- **Within-lane cross-draws (`w0..w3`, `v0..v3`) & inter-step (`t` vs. `t+1`):** `|z| ≤ 2.45` across `1,048,576` lanes and `|z| ≤ 1.81` across steps.

Because each 4-element lane is seeded independently by Chris Wellons' full-avalanche 32-bit bijection `lowbias32` before advancing via PCG-LCG, adjacent 128-element blocks are completely decorrelated.

### 6.2 Official `ZipSRKernelBackend` Conformance (`7/7 PASS`)

We implemented [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py) (`SleekZipSRBackend`, `name="sleek"`, `priority=100`) using a dedicated `scalar_abi="plugin_0d"` entry point on `v4` (`48r/55r`, `0 B` spills, `fence_lint` clean) that consumes `plugin_api`'s four 0-D `float32` device scalars (`lr_t`, `inv_bc1_t`, `inv_bc2_t = 1/sqrt(1-beta2^t)`, 0-based `step_t`) in **one single GPU kernel launch** with zero extra ATen ops and zero host syncs.

Against `main@bca3453`'s `zipsr_adamw.testing.backend_conformance.verify_backend_conformance`:

- **`passed: True` (`7/7` checks green, `0` failures):** `protocol`, `supports`, `statistical_unbiasedness`, `variance_parity`, `zero_host_sync`, `ieee754_edges`, and `non128_tail` all passed.
- **Metrics:** `signed_global_bias_z = 0.0865` (Triton ref: `0.0961`), `bias_z_score = 2.1165`, `var_ratio = 1.1347`, `mean_abs_diff = 2.29e-4`.
- **`step_multi()` inside `torch.cuda.CUDAGraph`:** Bit-exact match against `step_single()` across mixed shapes including non-128 tails `(131,)` and `(513,)`.

### 6.3 Multi-Tensor Descriptor & Capability Contract (`v0.2.8.0`)

The full `prepare_multi()` / `step_multi()` Python signature is summarised in the [maintainer reply above](#maintainer-reply) and implemented directly in [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py). Underneath the Python hook, `SleekZipSRBackend` packs each parameter bucket into a `64 B/tensor` little-endian descriptor (`<6Q4I`: six 64-bit pointers for `param`, `grad`, `m_q`, `v_q`, `m_scale`, `v_scale`, plus `blk_start`, `numel`, `param_id`, and reserved flags) paired with a prefix-sum `blk_ends` array (`int32`).

- **Zero-allocation `CUDAGraph` replay:** Calling `prepare_multi()` (or one warmup step with fixed buffers) uploads the descriptor table once outside graph capture; subsequent calls hit the pointer-tuple cache in `O(N)` Python with zero H2D copies and zero host synchronisation.
- **Clean capability negotiation:** `SleekZipSRBackend.supports()` claims only Blackwell (`cc >= (10, 0)`, CUDA non-HIP) `weight_mode = 1` (`bf16_sr_noeco`), `epilogue = 0`, `bfloat16`/`bfloat16`, `m_codebook = "nf4"`, `use_cautious = False`, and `m_nf4_sr = False`, automatically handing ROCm, `Emb32`/`LN32`, Kahan/ECO, epilogues, and pre-Blackwell GPUs back to the official Triton backend.
- **Checkpoint portability:** Pinning `block_size = 128`, `nibble_order = "lo_even_hi_odd"` (even element in bits `[3:0]`, odd in `[7:4]`), and `v_scale_domain = "v"` (`float32` `max(v)`) in `backend_conformance.py` ensures checkpoints trained with Sleek on B200 resume bit-cleanly on Triton (and vice versa).

---

## 7. Source Code, Raw JSON Receipts & Reproduction Costs {#source-code-and-reproduce}

- **Experiment directory & README:** [`github.com/ologan/sleek-experiments/tree/main/zipsr-adamw`](https://github.com/ologan/sleek-experiments/tree/main/zipsr-adamw) &middot; [`README.md`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/README.md)
- **Clean-room Blackwell PTX (`v1`–`v4` + `TorchZipSRAdamW`):** [`zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/zipsr_adamw.py)
- **`v0.2.8.0` `ZipSRKernelBackend` plugin adapter:** [`sleek_plugin.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/sleek_plugin.py)
- **Benchmarks, Modal runner & unit/PRNG tests:** [`bench_vs_official_027.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/bench_vs_official_027.py) &middot; [`run_modal_vs_official_027.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/run_modal_vs_official_027.py) &middot; [`test_zipsr_adamw.py`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/test_zipsr_adamw.py)
- **Raw verified hardware receipts:** [`results_vs_official_027_rtx5070ti.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_rtx5070ti.json) &middot; [`results_vs_official_027_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_vs_official_027_modal_b200.json) &middot; [`results_official_main_bca3453_modal_b200.json`](https://github.com/ologan/sleek-experiments/blob/main/zipsr-adamw/results_official_main_bca3453_modal_b200.json)
- **Cloud cost transparency:** The final full-suite head-to-head B200 run cost **`$0.0586`** (`27.91 s` GPU wall), the `main@bca3453` 18-config + multi-tensor B200 sweep cost **`$0.0786`** (`37.44 s`), and the entire `v1 → v2 → v3 → v4` + 16-variant B200 micro-ablation + `bca3453` study across 8 live B200 runs totalled **`$0.5210`**.

```bash
# Pure-CPU 0 B-spill cross-target audit & lag-128 PRNG tests ($0.00, no GPU required):
SLEEK_DSL_BLOCK=torch pytest -q test_zipsr_adamw.py -m "not gpu"

# Reproduce head-to-head locally on Blackwell (requires torch + triton + zipsr-adamw==0.2.7):
python run_modal_vs_official_027.py --local-dry-run

# Precompile sm_100a/sm_100f Sleek bundle on CPU ($0.00) & run live on Modal B200 (~$0.06):
SLEEK_DSL_BLOCK=torch python run_modal_vs_official_027.py --build-only
python run_modal_vs_official_027.py --gpu B200 --max-usd 0.40
```
