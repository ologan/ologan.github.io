---
title: "Arithmetic Tensor Geometry Lab"
description: "An interactive browser sandbox for building intuitions about arithmetic tensor geometry — spatial wire costs, SwiGLU as a restricted unit 3-tensor, and Euclidean + 2^k two-error rigidities."
wide: true
---

<aside class="atg-tweet-box" aria-label="Inspiration post on X by Simon V">
  <div class="atg-tweet-head">
    <span>Inspiration &middot; Holiday open-learning project</span>
    <a class="atg-tweet-author" href="https://x.com/Simon_Vt/status/2135011734863925424" target="_blank" rel="noopener noreferrer">Simon V (@Simon_Vt) on X &nearr;</a>
  </div>
  <blockquote class="atg-tweet-quote">
    <p>&ldquo;as a small fun project over the holidays maybe learning some intuitions about arithmetic tensor geometry. it seems to be a useful framework and maybe we can derive some useful facts about neural networks using it in the open.&rdquo;</p>
    <p>&ldquo;sure will write some short blog post(s) on it if i have time and it turns out to be fun to share insights&rdquo;</p>
  </blockquote>
  <p class="atg-tweet-foot">This browser sandbox and its companion Python lessons are a small, open-source assist for anyone exploring that idea over the holidays.</p>
</aside>

<details class="atg-newcomer">
  <summary>New to Arithmetic Tensor Geometry? What is this lab about?</summary>
  <div class="atg-newcomer-body">
    <p>
      Start with an everyday picture: a 1D list of numbers is a vector, a 2D spreadsheet is a matrix, and a
      {{< term "tensor" >}} is the same idea extended to 3 or more directions (&ldquo;legs&rdquo;).
      <strong>Arithmetic Tensor Geometry (ATG)</strong> puts each leg of a tensor at a dot on a flat page and asks a
      concrete engineering question: <em>how much &ldquo;wire&rdquo; (shared information capacity) is strictly required
      to connect those dots</em> &mdash; even if you allow two sneaky kinds of approximation error at once: a tiny
      smooth nudge (measured in ordinary {{< term "euclidean-norm" "Euclidean distance" >}}) and a huge wrap-around jump
      divisible by 2<sup>k</sup> ({{< term "modular-arithmetic" >}})?
    </p>
    <p>
      Why might that tell us something useful about <strong>neural networks</strong>? Modern Transformers are built out
      of multi-way tensor operations &mdash; most visibly {{< term "swiglu" >}} feed-forward gates and multi-head
      attention &mdash; whose weights live on binary {{< term "dyadic-rational" "dyadic" >}} precision grids
      (<code>BF16</code>, <code>FP8</code>, <code>MXFP4</code>). Wire-cost geometry gives an intuitive lens for where
      compression, pruning, or low-bit quantisation hits a hard structural floor.
    </p>
    <ul>
      <li><strong>Tab 1 &mdash; Wire Geometry:</strong> Drag dots around on a 2D plane and watch three wiring models
        move live: direct point-to-point wires ({{< term "mst" >}}), adding an extra junction
        ({{< term "fermat-point" "Fermat–Torricelli Steiner tree" >}}), and ATG&rsquo;s
        {{< term "convex-hull" >}} half-perimeter floor (where algebraic cancellation drops a unit triangle from
        <code>2.000</code> to <code>1.732</code> to <code>1.500</code>).</li>
      <li><strong>Tab 2 &mdash; SwiGLU 3-Tensor:</strong> See a Transformer {{< term "swiglu" >}} gate as three
        {{< term "local-linear-map" "local linear maps" >}} around an
        {{< term "hadamard-product" >}} unit 3-tensor, and compare shrinking each matrix independently
        ({{< term "svd" >}}) against pruning the 3-way hidden wires directly.</li>
      <li><strong>Tab 3 &mdash; Two-Error Playground:</strong> Mix smooth {{< term "euclidean-norm" "Euclidean" >}}
        noise (&epsilon;) with integer jumps divisible by 2<sup>k</sup> and watch how continuous
        {{< term "singular-value" "singular values" >}} explode whilst exact {{< term "f2-field" >}} rank and
        {{< term "smith-normal-form" >}} factors remain completely invariant.</li>
    </ul>
    <p class="atg-tip-hint">Tip: hover (or keyboard-focus) any dotted-underlined term for a plain-English explanation; click it to open its Wikipedia page.</p>
  </div>
</details>

> **Epistemic scope:** The late-2026 Arithmetic Tensor Geometry preprints are active, unrefereed research. Everything in
> this sandbox sticks to verifiable finite-dimensional geometry and algebra ({{< term "convex-hull" >}} half-perimeter /
> {{< term "mean-width" >}}, {{< term "fermat-point" "Fermat–Torricelli Steiner trees" >}}, exact
> {{< term "khatri-rao" >}} 3-tensor spectra, and integer {{< term "smith-normal-form" >}}
> {{< term "modular-arithmetic" "modulo 2^k" >}}) and treats neural-network interpretations as open questions to
> investigate.

{{< atg-explorer >}}

## Run the full Python lessons locally (CPU-only, ~5 seconds)

This interactive page runs entirely client-side in plain JavaScript and HTML5 Canvas (zero WebAssembly downloads, zero
external scripts, zero cookies). For larger dimensions, exact `safetensors` inspection of pretrained Transformer
{{< term "swiglu" >}} layers, and {{< term "dyadic-rational" "dyadic" >}} precision grids (`BF16`, unbiased stochastic
rounding, `MXFP4`, `NF4`), clone the companion
[`atg-lab/`](https://github.com/ologan/sleek-experiments/tree/main/atg-lab) folder &mdash; it runs on any laptop with
just Python and NumPy (with optional Blackwell GPU acceleration via `--backend sleek`):

```bash
git clone https://github.com/ologan/sleek-experiments.git
cd sleek-experiments/atg-lab
python3 01_wire_geometry.py         # MST vs Steiner vs half-perimeter (3/2), local restrictions, W & <2,2,2>
python3 02_swiglu_as_3tensor.py     # Exact Khatri-Rao spectra, 2-way SVD vs 3-way pruning (+ --weights model.safetensors)
python3 03_two_error_dyadic.py      # Euclidean + 2^k two-error playground & BF16/SR/MXFP4/NF4 dyadic grids
python3 04_attention_routing.py     # 4-site Attention (Q,K,V,O), GQA sharing ratios, and 3-site triangle routing
```

Browse the seven open research prompts in
[`OPEN_QUESTIONS.md`](https://github.com/ologan/sleek-experiments/blob/main/atg-lab/OPEN_QUESTIONS.md) or download the
standalone offline [`explorer.html`](https://github.com/ologan/sleek-experiments/blob/main/atg-lab/explorer.html) to
tinker without a server.
