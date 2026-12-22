---
title: "Looped H-Net Smol: 2D Adaptive Byte-Level Compute on Blackwell (Working Draft)"
slug: "looped-hnet-smol-draft"
date: 2026-12-22T23:30:00+01:00
draft: false
unlisted: true
build:
  list: never
  render: always
description: "Early empirical study uniting H-Net Dynamic Chunking (spatial byte compression) with a weight-tied Looped SmolLM3 core (recurrent depth) on zero-PyTorch NVIDIA Blackwell — 80+ runs, three sharp failure modes, three optimisation reversals, and 14/14 bit-exact three-card decode parity across RTX 5070 Ti, B200, and B300."
displayTags: ["blackwell", "hnet", "looped-transformers", "byte-level", "cuda-graphs", "modal"]
---
**What happens when you put a weight-tied Looped Transformer inside a tokeniser-free Hierarchical Network (H-Net)? You get a 2-D adaptive compute plane over raw UTF-8 bytes — spatial dynamic chunking along the sequence axis, and recurrent deliberation along the depth axis. Putting the idea through 80+ controlled runs on real prose, code, Wikipedia, perturbations, and algorithmic tasks exposed both genuine wins and three sharp mechanistic failure modes that we did not expect.**

This working draft summarises our first full experimental pass on **Looped H-Net Smol**, built cleanly in zero-PyTorch **Sleek** (`ologan-sleek`, BF16 compute/weights + FP32 master weights/SSM states/router scalars) and verified across a desktop **RTX 5070 Ti** (`sm_120a`), cloud **NVIDIA B200** (`sm_100`), and cloud **NVIDIA B300** (`sm_103`) for **`$0.78`** total Modal spend. Every experiment script, kernel, test, and raw JSON receipt is public in [`ologan/sleek-experiments/looped-hnet-smol`](https://github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol) alongside the full paper-style technical report ([`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/REPORT.md)).

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">-0.063 BPB</div>
    <div class="metric-label">Iso-FLOP gain over <code>looped_bpe</code><br><code>11.25M</code> params ties <code>20M</code> dense BPE</div>
  </div>
  <div class="metric">
    <div class="metric-val">10&times; fewer</div>
    <div class="metric-label">Loss spikes <code>&gt; 0.5</code> vs. BPE<br><code>28&ndash;34</code> vs. <code>281&ndash;387</code> &middot; <code>0</code> divergences</div>
  </div>
  <div class="metric">
    <div class="metric-val">-0.113 BPB</div>
    <div class="metric-label"><code>entropy_coupled</code> gain <code>r=1 &rarr; 4</code><br>Shatters 1-step fixed-point collapse</div>
  </div>
  <div class="metric">
    <div class="metric-val">14 / 14</div>
    <div class="metric-label">3-way bit-exact 2-D byte decode<br>RTX 5070 Ti == B200 == B300 &middot; <code>$0.78</code> cloud</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>Contents</strong> &mdash; architecture, controlled results, honest negative findings, and Blackwell hardware co-design:</p>
  <ol>
    <li><a href="#why-2d-adaptive-compute">1. Why 2-D adaptive byte compute (and the Spatial-to-Depth subsidy)</a></li>
    <li><a href="#main-results">2. Main factorial results: Iso-Param, Iso-FLOP, Iso-Wall-Clock, perturbations &amp; B200 60M</a></li>
    <li><a href="#negative-results-and-traps">3. Three mechanistic traps we discovered (and one confounder we caught ourselves)</a></li>
    <li><a href="#three-optimisation-reversals">4. Three architecture &amp; optimisation reversals inside a byte wrapper</a></li>
    <li><a href="#blackwell-systems-codesign">5. Flat depth-1 <code>IF + WHILE</code> decode, 3-way bit-exactness &amp; 3B VRAM collapse</a></li>
    <li><a href="#reproduce-and-next">6. Source code, receipts &amp; what we plan to improve next</a></li>
  </ol>
</nav>

---

## 1. Why 2-D Adaptive Byte Compute (and the Spatial-to-Depth Subsidy) {#why-2d-adaptive-compute}

Tokeniser-free byte models (such as Cartesia's **H-Net**) remove vocabulary brittleness — typo fragmentation, casing blowups, whitespace sensitivity, and non-ASCII UTF-8 bloat — by letting a Mamba-2 byte encoder and differentiable cosine-similarity boundary router compress predictable byte spans into coarser chunks before attention. Meanwhile, weight-tied **Looped Transformers** (Ouro, Huginn, LoopFormer) decouple effective reasoning depth from unique parameter count and KV-cache size.

Nesting a weight-tied **SmolLM3 `3:1 RoPE:NoPE` GQA** core (`L_core = 4` layers iterated `r` times) inside 1-stage (`m4 - Core(×r) - m4`) or 2-stage (`m4 - [m1 - Core(×r) - m1] - m4`) H-Net byte stages creates a direct computational trade: because 1-stage H-Net compresses raw UTF-8 by roughly `6×` (`2×` coarser than BPE's `2.84–3.18` bytes/token) and 2-stage H-Net by roughly `9×`, the spatial compression **subsidises 50%–100% deeper effective recurrent layers** at matched theoretical FLOPs/byte while using **38%–64% fewer unique parameters**.

Every language modelling run trains and evaluates strictly on **328 MB of leak-free, document-disjoint real-world UTF-8 corpora** (`0` SHA-256 overlaps across splits; zero synthetic LM text): **FineWeb-10B** prose (`60M / 6.1M` B), **Nemotron Code v2** across 8 languages (`60M / 6.0M` B), canonical Mahoney/Hutter **`enwik8`** (`90M / 5M / 5M` B), a balanced `40/40/20` multi-domain `mixed` corpus (`100M / 10M` B), Cartesia Part 2 real-validation perturbations (`1.19×–1.86×` BPE fragmentation), and four programmatic ID/OOD byte-level algorithmic tasks (`carry_add`, `bracket_depth`, `var_bind`, `char_count`). All BPE losses are converted to exact byte-normalised **Bits Per Byte (BPB)**.

---

## 2. Main Factorial Results: Iso-Param, Iso-FLOP, Iso-Wall-Clock & B200 60M {#main-results}

### 2.1 Multi-Domain 2×2 Factorial on RTX 5070 Ti (`2,000` Steps, 2 Seeds)

Every run executes inside a single captured BF16 `CUDAGraph` with `doc_id` intra-document causal packing (`16.38M` raw bytes/run for byte/H-Net; `18.27M` raw bytes/run for BPE; raw receipts in [`exp1a_factorial.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1a_factorial.json)):

<div class="table-wrap">
<table>
<thead>
<tr><th>Budget</th><th>Variant</th><th>Params</th><th>Eff. L</th><th>MFLOP/B</th><th>ms/step</th><th>Spikes (&gt;0.5)</th><th><code>mixed_val</code> BPB</th><th>FineWeb</th><th>Code</th><th>enwik8</th><th>Casing BPB</th></tr>
</thead>
<tbody>
<tr><td><strong>Iso-Param</strong></td><td><code>bpe_smol</code></td><td>19.93M</td><td>8</td><td>45.40</td><td>16.14</td><td>363 / 340</td><td>2.0686 &plusmn; 0.0212</td><td>2.4525</td><td><strong>1.7870</strong></td><td>2.2037</td><td>5.8862</td></tr>
<tr><td><strong>Iso-Param</strong></td><td><code>looped_bpe_smol</code></td><td>20.06M</td><td>24</td><td>123.18</td><td>36.93</td><td>387 / 39*</td><td>2.6223 &plusmn; 0.7298*</td><td>2.9112</td><td>2.5787</td><td>2.7910</td><td>6.0677</td></tr>
<tr><td><strong>Iso-Param</strong></td><td><code>hnet1_smol</code></td><td>19.78M</td><td>8</td><td>39.59</td><td>27.85</td><td>32 / 30</td><td>2.0691 &plusmn; 0.0012</td><td>2.3826</td><td>1.8338</td><td>2.1733</td><td>5.3990</td></tr>
<tr><td><strong>Iso-Param</strong></td><td><code>hnet2_smol</code></td><td>20.00M</td><td>8</td><td>35.41</td><td>28.78</td><td>32 / 34</td><td><strong>2.0612 &plusmn; 0.0060</strong></td><td>2.3805</td><td>1.8222</td><td><strong>2.1690</strong></td><td><strong>5.3113</strong></td></tr>
<tr><td><strong>Iso-Param</strong></td><td><code>looped_hnet1_smol</code></td><td>19.90M</td><td>24</td><td>72.84</td><td>40.12</td><td>29 / 32</td><td>2.0876 &plusmn; 0.0056</td><td>2.3970</td><td>1.8538</td><td>2.1928</td><td>5.3583</td></tr>
<tr><td><strong>Iso-Param</strong></td><td><code>looped_hnet2_smol</code></td><td>19.73M</td><td>24</td><td>65.96</td><td>41.01</td><td>31 / 32</td><td>2.0649 &plusmn; 0.0001</td><td><strong>2.3777</strong></td><td>1.8318</td><td>2.1710</td><td>5.3297</td></tr>
<tr><td><strong>Iso-FLOP</strong></td><td><code>looped_bpe_smol</code></td><td>11.02M</td><td>8</td><td>45.40</td><td>18.88</td><td>325 / 281</td><td>2.1349 &plusmn; 0.0295</td><td>2.5142</td><td>1.8782</td><td>2.2748</td><td>5.9463</td></tr>
<tr><td><strong>Iso-FLOP</strong></td><td><code>hnet1_smol</code></td><td>26.73M</td><td>12</td><td>46.89</td><td>33.12</td><td>30 / 33</td><td><strong>2.0592 &plusmn; 0.0065</strong></td><td><strong>2.3714</strong></td><td>1.8284</td><td><strong>2.1640</strong></td><td>5.3948</td></tr>
<tr><td><strong>Iso-FLOP</strong></td><td><code>hnet2_smol</code></td><td>35.48M</td><td>16</td><td>46.03</td><td>37.45</td><td>31 / 31</td><td>2.0619 &plusmn; 0.0028</td><td>2.3758</td><td>1.8262</td><td>2.1660</td><td>5.4064</td></tr>
<tr><td><strong>Iso-FLOP</strong></td><td><code>looped_hnet1_smol</code></td><td>11.25M</td><td>12</td><td>46.89</td><td>34.22</td><td>29 / 28</td><td>2.0724 &plusmn; 0.0149</td><td>2.3860</td><td>1.8425</td><td>2.1717</td><td>5.4671</td></tr>
<tr><td><strong>Iso-FLOP</strong></td><td><code>looped_hnet2_smol</code></td><td>12.26M</td><td>16</td><td>46.03</td><td>37.63</td><td>29 / 31</td><td>2.0817 &plusmn; 0.0102</td><td>2.3946</td><td>1.8462</td><td>2.1830</td><td>5.4087</td></tr>
</tbody>
</table>
</div>

*\*`looped_bpe_smol` Iso-Param showed severe seed instability: seed 0 reached `1.8925` BPB (at `2.7×` higher FLOP/B than `bpe_smol`), whilst seed 1 diverged to `3.3521` BPB. All 16 H-Net and Looped H-Net runs converged cleanly with `28–34` spikes (`10×` fewer than BPE) and `0` divergences.*

- **What worked cleanly:** At matched `approx. 46 MFLOP/B`, `11.25M` `looped_hnet1_smol` beats `11.02M` `looped_bpe_smol` by **`-0.0625 BPB`**, essentially ties `20M` dense `bpe_smol` with **43.5% fewer parameters**, and beats `20M` BPE outright on FineWeb prose (`-0.0665 BPB`), `enwik8` (`-0.0320 BPB`), SpongeBob casing (`-0.419 BPB`), whitespace (`-0.039 BPB`), and multilingual UTF-8 (`-0.097 BPB`). On in-distribution algorithmic tasks (`Exp 1c`), `looped_hnet1_smol` reaches **`100.0%` EM** on `bracket_depth`, **`98.4%` EM / `0.018` BPB** (`4.9×` lower than BPE) on `carry_add` (LoopFormer), and **`76.6%` EM** on `char_count` (`+24.7 pp` over BPE's `51.9%`, where looping BPE alone only reaches `52.7%`).
- **Two honest caveats:**
  1. **Iso-Wall-Clock gap:** Sequential Mamba-2 byte stages (`D = 256, L = 1024`) execute at lower hardware arithmetic intensity than dense BPE GEMMs, costing `2.1×` more wall time per step on RTX 5070 Ti (`34.22 ms` vs. `16.14 ms`). At matched `34 s` wall clock (`1,000` steps), `looped_hnet1_smol` sits at `2.4120` BPB while `bpe_smol` has finished `2,000` steps (`2.0474` BPB, seed 0).
  2. **Clean code, canonical `enwik8`, and OOD algorithms:** On clean unperturbed `nemotron_code_val` and single-domain `enwik8` (`Exp 1b`, `2,500` steps: `bpe_smol` `2.0202`, `looped_bpe_smol` `2.0134` vs. `looped_hnet1_smol` `2.0338`), a corpus-fitted BPE merge table keeps a small edge. On unseen OOD lengths (`Exp 1c`), all five architectures scored `0.0%` EM on `carry_add` and `bracket_depth`; on OOD `var_bind`, dense `hnet1_smol` (`25.0%`) beat fixed-`r` `looped_hnet1_smol` (`14.8%`; both well above BPE's `3.1%`).

### 2.2 Scaled-Up `b200_60m` Iso-FLOP Verification on Modal B200 & B300 (`sm_100f`, `250` Steps)

All six `b200_60m` variants (`113.25–114.25 MFLOP/B`, `0.88%` spread, canonical SmolLM3 `head_dim = 128` GQA `6Q/2KV`) ran inside a single air-gapped B200 container (`78.4 s` worker time, `$0.1964`, `torch_imported = False`, `ptxas_invocations = 0`; [`modal_b200_r104.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b200_r104.json)):

<div class="table-wrap">
<table>
<thead>
<tr><th>B200 <code>b200_60m</code> Variant</th><th>Unique Params</th><th>Eff. L</th><th>ms/step</th><th>VRAM (MiB)</th><th>Slab Savings</th><th>Graph Nodes</th><th>Parity</th><th><code>mixed_val</code> BPB</th><th>Code BPB</th></tr>
</thead>
<tbody>
<tr><td><code>bpe_smol</code></td><td>56.64M</td><td>8</td><td>9.47</td><td>1,541.0</td><td>81.2%</td><td>1,086</td><td>0-bit</td><td>2.6859</td><td>2.4675</td></tr>
<tr><td><code>looped_bpe_smol</code></td><td>31.47M</td><td>8</td><td>13.76</td><td>1,116.5</td><td>82.0%</td><td>1,001</td><td>0-bit</td><td>3.1424</td><td>3.1263</td></tr>
<tr><td><code>hnet1_smol</code></td><td>89.72M</td><td>12</td><td>21.13</td><td>2,695.3</td><td>85.4%</td><td>2,531</td><td>0-bit</td><td>2.9937</td><td>2.7948</td></tr>
<tr><td><code>looped_hnet1_smol</code></td><td>32.30M</td><td>12</td><td>24.66</td><td>1,718.6</td><td>85.9%</td><td>2,346</td><td>0-bit</td><td>3.0061</td><td>2.7984</td></tr>
<tr><td><code>looped_hnet1_smol_ec</code></td><td>32.30M</td><td>12</td><td>24.77</td><td>1,727.7</td><td>85.9%</td><td>2,367</td><td>0-bit</td><td>3.0269</td><td>2.8343</td></tr>
<tr><td><code>looped_hnet2_smol</code></td><td>36.91M</td><td>16</td><td>28.22</td><td>1,925.5</td><td>86.5%</td><td>3,072</td><td>0-bit</td><td><strong>2.9009</strong></td><td><strong>2.6857</strong></td></tr>
</tbody>
</table>
</div>

At `32–37M` parameters, `looped_hnet2_smol` (`2.9009`) beats `looped_bpe_smol` (`3.1424`) by **`-0.242 BPB`** and beats `89.72M` dense `hnet1_smol` (`2.9937`) by **`-0.093 BPB`** with **58.9% fewer parameters**. At only `250` steps (`2.05M` bytes), dense `bpe_smol` still leads (`2.6859`) because its static merge table is pre-built whilst H-Net routers are still warming up (`F = 0.022–0.041`, `0%` overflow) — matching the early-step trajectory seen before `1,500` steps on RTX 5070 Ti.

---

## 3. Three Mechanistic Traps We Discovered (and One Confounder We Caught) {#negative-results-and-traps}

This is where the study became genuinely interesting. Instrumenting per-stage gradient norms, per-step recurrent contraction `||h_k - h_{k-1}||_2`, and fixed-weight test-time sweeps across `r_test ∈ {1, 2, 3, 4, 6, 8, 12}` uncovered **three interacting pathologies**:

1. **Trap 1 — The Residual-Bypass Fixed-Point Trap (`Exp 2, 3e, 4`):** Inside H-Net, the outer Mamba-2 byte skip `W_res x_enc` carries roughly `98%` of gradient norm (`core/total = 1.78%`, `s0_enc/total = 45.4%`). Paired with Huginn `h_pre` input injection, standard fixed-depth looped cores collapse into a **1-step trivial fixed point** (`||h_k - h_{k-1}||_2`: `19,583 → 2,538 → 35.4 → 2.84`). In `Exp 4`, sweeping `r_test` from `1` to `12` leaves validation BPB completely flat: `2.2108 → 2.2108` for Huginn, `2.2180 → 2.2180` for LoopFormer, and `2.1736 → 2.1737` even after WSD `r=2 → 4` elastic training!
2. **Trap 2 — The Double-Halting Dilemma (`Exp 2`):** Co-training H-Net's spatial router with a learned Ouro depth gate exhibits **bidirectional collapse**:
   - Weak/zero KL regularisation (`mor_w ∈ {0.0, 0.01}`) collapses 100% to maximum depth **`E[r] = 4.00`**.
   - Intuitive staged warmup (`500` steps at `r=1`, then enable Ouro) collapses 100% in the **opposite direction** to **`E[r] = 1.00`** (`p_1 = 1.0`, `p_2 = 2.2 × 10^-21`), because the byte decoder is already calibrated to step-1 outputs and starves deeper steps.
   - Only strong KL regularisation (`mor_w = 0.05`) avoids both attractors (`E[r] = 2.52 / 4`, saving `37%` core compute whilst beating `fixed_r4` at `2.1450` vs. `2.1478`) — and **spontaneously** develops negative spatial-depth correlation (`Spearman(chunk_len, E[r]) = -0.210`) with zero explicit cross-router wiring.
3. **Breakthrough Fix + Trap 3 (*Spatial-Depth Feedback Drift*, `Exp 2, 4, 5`):** Coupling H-Net's spatial routing signal directly to depth weighting with **0 extra parameters (`entropy_coupled`)** shatters the 1-step fixed-point trap:
   - On fixed weights and **identical spatial chunks** (`Exp 4`), test-time BPB drops monotonically by **`-0.1131 BPB`** from `r=1` (`2.2354`) → `r=2` (`2.2247`) → `r=3` (`2.1887`) → `r=4` (**`2.1223`**), winning every domain (`FineWeb 2.4001`, `Code 1.8986`, `enwik8 2.2322`) and producing crisp 2-D compute maps (verbatim from [`exp5_mechanistic.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp5_mechanistic.json)):
   ```text
   C++ (Spearman = -0.952):
   #|[r=3.6]include|[r=1.6] |[r=3.6]<io|[r=3.1]st|[r=3.0]re|[r=3.4]a|[r=3.2]m>\n#include|[r=1.8] |[r=3.6]<vec|[r=2.8]to|[r=3.4]r>

   Carry Addition (Spearman = -0.947):
   955969+949798|[r=1.8]=|[r=3.6]1|[r=3.5]905767|[r=2.0]\n8|[r=3.4]1|[r=3.6]26+6060|[r=1.6]=|[r=3.6]1|[r=3.6]4186|[r=2.2]
   ```
   - **Honest confounder we caught in our own diagnostics:** Because `entropy_coupled` differentiates through the spatial router probability `P_j`, LM gradients pull the spatial router upward from `target_ratio = 6.0` (`F = 0.167`) to **`F = 0.2989`** (`91.9%` `M_cap` overflow) — gaming extra main-core chunks alongside deeper recurrence. Furthermore, rescaling `k/(r-1)` at `r_test > r_train` (`r = 6, 8, 12`) shifts readout calibration off `r = 4` (`2.1223 → 2.2165`). Both issues have clean surgical fixes for the next round: **`stop_gradient(P_j)`** into the coupling schedule, and anchoring depth weights to absolute step index `k` rather than normalised `k/(r-1)`.

---

## 4. Three Architecture & Optimisation Reversals Inside a Byte Wrapper {#three-optimisation-reversals}

Across all 18 runs of `Exp 3a–3f` (`1,200` steps, `11.25M` `looped_hnet1_smol`; [`exp3_ablations.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp3_ablations.json)), three standard dense/looped Transformer heuristics **reversed** because the Mamba-2 byte skip dominates early gradient flow (`core/total = 1.78%`):

<div class="table-wrap">
<table>
<thead>
<tr><th>Ablation</th><th>Winner</th><th>Baseline / Loser</th><th><code>mixed_val</code> BPB</th><th>Mechanistic Root Cause</th></tr>
</thead>
<tbody>
<tr><td><strong>3a. Prelude / Coda</strong></td><td><code>0 + 4&times;3 + 0</code> (11.25M, 809 MiB)</td><td><code>1 + 4&times;3 + 1</code> (15.12M, 864 MiB)</td><td><strong>2.1984</strong> vs. 2.2020</td><td>Mamba-2 byte stages already act as natural Prelude/Coda layers.</td></tr>
<tr><td><strong>3b. TBPTT</strong></td><td><code>tbptt_k1 (detach_pre=True)</code> (586 MiB, 28.0 ms)</td><td><code>full_bptt_k4</code> (921 MiB, 39.1 ms)</td><td><strong>2.1939</strong> vs. 2.2108</td><td><code>-36.3%</code> slab, <code>1.40&times;</code> faster; <code>s0_enc</code> grad stays <code>96.6%</code> and <code>s0_router</code> grad rises <code>+37%</code>!</td></tr>
<tr><td><strong>3c. Pos Encoding</strong></td><td><code>chunk_index_3_1</code> (3:1 RoPE:NoPE)</td><td><code>byte_offset_3_1</code> / <code>all_rope</code> / <code>pure_nope</code></td><td><strong>2.1984</strong> vs. 2.2158 / 2.2186 / 2.2227</td><td>Moving <code>chunk_starts</code> injects positional jitter into RoPE phases.</td></tr>
<tr><td><strong>3d. Core LR</strong></td><td><code>core_lr_scale = 2.0</code></td><td><code>1.0</code> / <code>0.5</code> / <code>0.25</code></td><td><strong>2.2014</strong> vs. 2.2108 / 2.2253 / 2.2570</td><td>Damping starves an already tiny core gradient (<code>1.78%</code> of total).</td></tr>
<tr><td><strong>3e. Injection</strong></td><td><code>none</code></td><td><code>huginn</code> / <code>loopformer</code></td><td><strong>2.1885</strong> vs. 2.2108 / 2.2181</td><td>Avoids 1-step Huginn/LoopFormer fixed-point collapse.</td></tr>
<tr><td><strong>3f. <code>M_cap</code></strong></td><td><code>mcap = 0.25</code> (<code>256</code>, <code>ovf = 0%</code>)</td><td><code>0.50</code> / <code>0.16</code> (<code>ovf = 70.6%</code>)</td><td><strong>2.1984</strong> vs. 2.2112 / 2.2454</td><td><code>0.16</code> hits a truncation cliff; <code>0.25</code> matches <code>1.5&times;</code> expected chunks cleanly.</td></tr>
</tbody>
</table>
</div>

---

## 5. Flat Depth-1 `IF + WHILE` Decode, 3-Way Bit-Exactness & 3B VRAM Collapse {#blackwell-systems-codesign}

To execute **both** spatial chunk skipping (`IF`) and variable recurrent depth (`WHILE`) without CPU synchronisation, we extended `sleek.graph.conditional` to flat depth-1 mixed `child` + `IF` + gated `WHILE` stages (`max_conditional_depth == 1`, `0` `MEMCPY` nodes, `0 B` register spills across all 153 precompiled `sm_100f` cubins; [`decode_2d.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/decode_2d.py)).

Running the **exact same `sm_100f` cubin bundle** offline across B200 (`sm_100`) and B300 (`sm_103`, `zero_recompilation_on_sm103 = True`, `$0.0826`; [`modal_b300_r104.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b300_r104.json)) alongside RTX 5070 Ti (`sm_120a`) achieved **14 / 14 bit-exact SHA-256 decode parity across all three Blackwell generations** (`summary_sha256 = a97ec73cffb18a0970769ed479dbd5f8082ff9e7d5aae2899d6683740cf1b132`):

<div class="table-wrap">
<table>
<thead>
<tr><th>2-D Decode Config (<code>seq=64</code>)</th><th>Skip %</th><th>Iters/Chunk</th><th>RTX 5070 Ti <code>&mu;s/B</code> (vs. Eager)</th><th>B200 <code>&mu;s/B</code> (vs. Eager)</th><th>B300 <code>&mu;s/B</code> (vs. Eager)</th><th>3-Way Parity</th></tr>
</thead>
<tbody>
<tr><td><code>s1_r1_fixed_l2on</code></td><td>51.6%</td><td>1.00</td><td>147.8 (29.2&times;)</td><td>218.5 (9.3&times;)</td><td>214.7 (9.6&times;)</td><td><strong>0-bit</strong></td></tr>
<tr><td><code>s1_r4_fixed_l2on</code></td><td>51.6%</td><td>4.00</td><td>310.4 (21.1&times;)</td><td>454.9 (6.9&times;)</td><td>435.2 (7.2&times;)</td><td><strong>0-bit</strong></td></tr>
<tr><td><code>s1_r7_fixed_l2on</code></td><td>51.6%</td><td>7.00</td><td>499.1 (17.6&times;)</td><td>691.3 (6.3&times;)</td><td>655.6 (6.3&times;)</td><td><strong>0-bit</strong></td></tr>
<tr><td><code>s1_r7_ouro_l2on</code></td><td>51.6%</td><td>3.65</td><td>290.2 (21.5&times;)</td><td>424.0 (7.3&times;)</td><td>407.7 (7.2&times;)</td><td><strong>0-bit</strong></td></tr>
<tr><td><code>s2_r7_fixed_l2on</code></td><td>76.6%</td><td>7.00</td><td>316.0 (20.6&times;)</td><td>451.5 (7.2&times;)</td><td>452.8 (7.0&times;)</td><td><strong>0-bit</strong></td></tr>
<tr><td><code>s2_r7_ouro_l2on</code></td><td>76.6%</td><td>4.13</td><td>235.8 (23.4&times;)</td><td>337.5 (8.2&times;)</td><td>349.6 (7.6&times;)</td><td><strong>0-bit</strong></td></tr>
</tbody>
</table>
</div>

At `3B` scale (`SmolLM3-3B` static-slab planner, 36 effective layers, `L = 16,384` raw bytes vs. `4,096` BPE tokens), collapsing the `262.7M` BPE embedding table (`1,000×` smaller) and tying the `4`-layer core across `r = 9` loops cuts total single-card training VRAM by **`6.8×`** — from **`70.11 GB`** (dense BPE) down to **`10.33 GB` AdamW / `8.86 GB` AdamW+SR**, fitting a 36-effective-layer byte-level 3B model on a single 16 GB RTX 5070 Ti while collapsing inference KV cache per raw byte by **`324×–576×`**.

---

## 6. Source Code, Receipts & Planned Next Iteration {#reproduce-and-next}

- **Code & full paper-style report:** [`github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol`](https://github.com/ologan/sleek-experiments/tree/main/looped-hnet-smol) &middot; [`REPORT.md`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/REPORT.md)
- **Core modules:** [`config.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/config.py) &middot; [`model.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/model.py) &middot; [`diagnostics.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/diagnostics.py) &middot; [`decode_2d.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/decode_2d.py) &middot; [`run_experiments.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/run_experiments.py) &middot; [`run_modal.py`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/run_modal.py)
- **Raw JSON receipts:** [`exp1a_factorial.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp1a_factorial.json) &middot; [`exp2_router_coupling.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp2_router_coupling.json) &middot; [`exp3_ablations.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp3_ablations.json) &middot; [`exp4_test_time_scaling.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/exp4_test_time_scaling.json) &middot; [`modal_b200_r104.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b200_r104.json) &middot; [`modal_b300_r104.json`](https://github.com/ologan/sleek-experiments/blob/main/looped-hnet-smol/results/modal_b300_r104.json)

**What we want to tighten before a public write-up or preprint:**
1. **Unconfounded `entropy_coupled` (`stop_gradient(P_j)` + absolute step clamping):** Separate true depth-routing gain from *Spatial-Depth Feedback Drift* (`F = 0.299`) and preserve `r_test > r_train` extrapolation (`r = 6, 8, 12`).
2. **Combined "Best Recipe" head-to-head (`0+4×3+0` + `tbptt_k1` + `core_lr_scale=2.0` + `injection=none` + detached `entropy_coupled`):** Our main `Exp 1a` baseline used the pre-ablation defaults (`full_bptt`, `core_lr=1.0`, `huginn`); re-running `Exp 1a` + `Exp 1b` + `Exp 1c` + B200 60M (`2,000+` steps) with our discovered recipe should meaningfully widen the gap over dense BPE and close a chunk of the wall-clock tax (`1.40×` faster from `tbptt_k1` alone!).
3. **Longer B200 horizon & MXFP8/NVFP4 byte-stage acceleration:** Run `b200_60m` past the router crossover (`1,500–2,000` steps) and evaluate low-precision byte stages to close the remaining wall-clock intensity gap.
