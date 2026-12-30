---
title: "Sleek Documentation"
description: "Progressive guides and reference for Sleek: install in 60 seconds, audit PTX without a GPU, drop kernels into PyTorch, or train and serve on Blackwell completely without PyTorch."
---

**Sleek (`{{< fact "version" >}}`)** is a modular, verified GPU stack for NVIDIA Blackwell ({{< term "sm_120a" >}}, {{< term "sm_100f" >}}, and {{< term "sm_103f" >}}) built on {{< term "cute-dsl" >}}. You do not need to learn the whole stack up front &mdash; pick the goal closest to yours below, or browse the complete grouped index further down.

## Where do you want to start?

<div class="path-grid">
  <article class="path-card path-card-cpu">
    <div class="path-card-meta">
      <span>No GPU needed</span>
      <span class="badge">{{< fact "ptx_wheel_kb_str" >}} stdlib</span>
    </div>
    <h3>Audit PTX &amp; Python kernels in CI</h3>
    <p>
      Catch Blackwell proxy-fence races, <code>tcgen05</code> TMEM hazards, and stack spills on any CPU &mdash; or
      paste <a href="/skill.md"><code>/skill.md</code></a> into a coding agent for a guided 60-second start.
    </p>
    <div class="path-card-links">
      <a href="/docs/install/">Install &rarr;</a>
      <a href="/docs/ptx/">PTX &amp; Lint</a>
      <a href="/docs/skills/">Agent Skills</a>
    </div>
  </article>
  <article class="path-card path-card-gpu">
    <div class="path-card-meta">
      <span>PyTorch users</span>
      <span class="badge">Zero-Copy DLPack</span>
    </div>
    <h3>Use Sleek kernels inside PyTorch</h3>
    <p>
      Keep your PyTorch loop and swap in <code>sleek.torch</code> Blackwell custom ops, <code>AdamW</code>, and
      zero-copy DLPack tensors with full <code>torch.compile</code> and <code>CUDAGraph</code> compatibility.
    </p>
    <div class="path-card-links">
      <a href="/docs/guides/pytorch-interop/">PyTorch Interop &rarr;</a>
      <a href="/docs/guides/ops-and-kernels/">Ops &amp; Kernels</a>
    </div>
  </article>
  <article class="path-card">
    <div class="path-card-meta">
      <span>Kernel authors</span>
      <span class="badge">CPU AOT + Forensics</span>
    </div>
    <h3>Write, benchmark &amp; debug kernels</h3>
    <p>
      Define typed <code>@kernel</code> specs, inspect plans on CPU, manage AOT / CAS caches, run interleaved roofline
      benchmarks, probe tensors in-graph, and bisect bit-level divergence.
    </p>
    <div class="path-card-links">
      <a href="/docs/guides/first-kernel/">First Kernel &rarr;</a>
      <a href="/docs/guides/forensics-and-bench/">Forensics &amp; Bench</a>
      <a href="/docs/guides/aot-and-caching/">AOT &amp; Caching</a>
    </div>
  </article>
  <article class="path-card path-card-remote">
    <div class="path-card-meta">
      <span>Full Blackwell stack</span>
      <span class="badge">Zero PyTorch</span>
    </div>
    <h3>Train, serve &amp; run on B200 / B300</h3>
    <p>
      Run static-slab single-graph autograd, parameterised CUDA 13.5 graphs, pure-stdlib OpenAI SSE serving, native
      embeddings &amp; reranking (<code>dev</code> / <code>v0.3.1</code>), NVLink 5 multi-GPU collectives, and
      budget-capped remote runs on Modal, Vast.ai, or Verda.
    </p>
    <div class="path-card-links">
      <a href="/docs/guides/autograd/">Static Autograd &rarr;</a>
      <a href="/docs/guides/serving-and-dist/">Serving &amp; Dist</a>
      <a href="/docs/guides/embeddings-and-reranking/">Embeddings &amp; Reranking</a>
      <a href="/docs/guides/remote-modal/">Remote B200</a>
    </div>
  </article>
</div>
