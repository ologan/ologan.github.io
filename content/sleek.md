---
title: "Sleek"
description: "Verified GPU kernels, static PTX & DSL linting, and a lightweight Blackwell runtime — adopt one piece in 10 seconds or run completely without PyTorch."
wide: true
---

<section class="sleek-hero-panel" aria-label="Sleek overview and quick install">
  <div class="sleek-hero-kicker">NVIDIA Blackwell &middot; BSD-3-Clause &middot; Release {{< fact "v_version" >}}</div>
  <p class="sleek-hero-lead">
    <strong>Sleek tells you what a Blackwell GPU kernel computes &mdash; bit for bit &mdash; and keeps telling you after the kernel, the compiler, or the card changes.</strong>
    Adopt a single standalone PTX checker in ten seconds, drop verified kernels straight into PyTorch over zero-copy {{< term "dlpack" >}}, or run training, serving, and remote B200/B300 verification completely without PyTorch.
  </p>
  <div class="sleek-install-pair">
    <div class="sleek-install-opt">
      <span class="sleek-install-opt-label">Full runtime, CuTe DSL compiler, ops &amp; CLI ({{< fact "wheel_mb_str" >}})</span>
      {{< install-bar id="sleek-install-full" cmd="pip install ologan-sleek" >}}
    </div>
    <div class="sleek-install-opt">
      <span class="sleek-install-opt-label">Standalone static PTX verifier &amp; MCP server ({{< fact "ptx_wheel_kb_str" >}}, zero GPU)</span>
      {{< install-bar id="sleek-install-ptx" cmd="pip install sleek-ptx" >}}
    </div>
  </div>
  <div class="sleek-hero-actions">
    <a class="btn btn-primary" href="/docs/install/">60-Second Start &rarr;</a>
    <a class="btn" href="/docs/">Browse Docs</a>
    <a class="btn" href="/benchmarks/">Benchmarks</a>
    <a href="/docs/skills/">Agent Skills (7)</a>
    <a href="/changelog/">Changelog</a>
  </div>
</section>

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">{{< fact "ptx_wheel_kb_str" >}}</div>
    <div class="metric-label"><code>sleek-ptx</code><br>wheel, stdlib only</div>
  </div>
  <div class="metric">
    <div class="metric-val">{{< fact "wheel_mb_str" >}}</div>
    <div class="metric-label"><code>ologan-sleek</code><br>wheel (runtime + compiler + CLI)</div>
  </div>
  <div class="metric">
    <div class="metric-val">{{< fact "import_sleek_ms_str" >}}</div>
    <div class="metric-label"><code>import sleek</code> subprocess<br>({{< fact "import_sleek_tensor_ms_str" >}} w/ <code>Tensor</code> + NumPy)</div>
  </div>
  <div class="metric">
    <div class="metric-val">{{< fact "bundled_dsl_records" >}}</div>
    <div class="metric-label">Bundled verification<br>records &amp; locks in wheel</div>
  </div>
</div>

## Pick your starting point

Every layer of Sleek works on its own &mdash; start with the exact problem you have today and expand only when you want more.

<div class="path-grid">
  <article class="path-card path-card-cpu">
    <div class="path-card-meta">
      <span>1 &middot; Audit PTX in 10s</span>
      <span class="badge">Local CPU &middot; No GPU</span>
    </div>
    <h3>Catch Blackwell sync &amp; spill bugs before a GPU boots</h3>
    <p>
      Run 27 static PTX rules (proxy fences, <code>mbarrier</code> counts, <code>tcgen05</code> TMEM, loop barriers, PDL, zero spills)
      on any CUDA C++, Triton, TorchInductor, or CuTe DSL binary, emit GitHub SARIF, or connect <code>sleek-ptx mcp</code>.
    </p>
    <code class="path-card-cmd">sleek-ptx check build/*.ptx --max-stack 0 --sarif</code>
    <div class="path-card-links">
      <a href="/docs/ptx/">PTX &amp; Lint Guide &rarr;</a>
      <a href="/docs/ptx-rules/">27-Rule Book</a>
    </div>
  </article>
  <article class="path-card path-card-gpu">
    <div class="path-card-meta">
      <span>2 &middot; Keep PyTorch</span>
      <span class="badge">Zero-Copy DLPack</span>
    </div>
    <h3>Drop verified Blackwell kernels into PyTorch</h3>
    <p>
      Keep your existing PyTorch training loop and models. Swap in <code>sleek.torch</code> custom ops
      (attention, Mamba-2 SSD, FP8 blockwise, Split-K, MLA, fused norms, BF16-SR <code>AdamW</code>) with
      <code>torch.compile(fullgraph=True)</code> and <code>CUDAGraph</code> safety.
    </p>
    <code class="path-card-cmd">import sleek.torch as st; out = st.attention(q, k, v, causal=True)</code>
    <div class="path-card-links">
      <a href="/docs/guides/pytorch-interop/">PyTorch Interop Guide &rarr;</a>
      <a href="/docs/guides/ops-and-kernels/">Ops &amp; Kernels</a>
    </div>
  </article>
  <article class="path-card">
    <div class="path-card-meta">
      <span>3 &middot; Author &amp; Debug</span>
      <span class="badge">CPU AOT + Forensics</span>
    </div>
    <h3>Write, verify &amp; debug Blackwell kernels</h3>
    <p>
      Write 5-line typed <code>@kernel</code> specs with explicit roundings, inspect every plan decision on CPU,
      benchmark A/B with 95% CIs, run ULP/bitwise parity checks, probe tensors inside graphs, and bisect the first
      divergent node.
    </p>
    <code class="path-card-cmd">sleek explain bf16_gemm --target sm_100f &amp;&amp; sleek lint src/</code>
    <div class="path-card-links">
      <a href="/docs/guides/first-kernel/">First Kernel &rarr;</a>
      <a href="/docs/guides/forensics-and-bench/">Forensics &amp; Bench &rarr;</a>
    </div>
  </article>
  <article class="path-card path-card-remote">
    <div class="path-card-meta">
      <span>4 &middot; Zero PyTorch</span>
      <span class="badge">Local GPU or B200 / B300</span>
    </div>
    <h3>Train, serve &amp; run remote B200 without PyTorch</h3>
    <p>
      Pack static-slab autograd into one allocation-free <code>CUDAGraph</code>, serve Hugging Face checkpoints over
      pure-stdlib OpenAI SSE, scale across NVLink 5, or forecast and run air-gapped bundles on Modal, Vast.ai, or Verda.
    </p>
    <code class="path-card-cmd">sleek forecast --to B200 --model-params 135000000 --steps 500</code>
    <div class="path-card-links">
      <a href="/docs/guides/autograd/">Static Autograd &rarr;</a>
      <a href="/docs/guides/serving-and-dist/">Serving &amp; Dist</a>
      <a href="/docs/guides/remote-modal/">Remote B200</a>
    </div>
  </article>
</div>

## Architecture

Each part is usable without the others. Compile and lint offline on CPU ({{< term "sm_120a" >}}, {{< term "sm_100f" >}}, {{< term "sm_103f" >}}, compile-only {{< term "sm_107f" >}}), then execute bit-exact binaries locally or remotely.

{{< visual name="architecture" num="1" caption="Modular Sleek stack: `sleek-ptx`, typed CuTe DSL generator, content-keyed launch gate, and bit-exact execution across Blackwell GeForce and data-centre GPUs." >}}

## What&rsquo;s in Sleek `{{< fact "version" >}}`

A focused, layered architecture &mdash; `import sleek` stays stdlib-only (`{{< fact "import_sleek_ms_str" >}}`) with 57 curated top-level exports, and every heavy capability lives in an explicit, opt-in module:

<div class="feature-grid">
  <article class="feature-card">
    <span class="feature-card-kicker">Static Verification</span>
    <h3>PTX Verifier &amp; Unified Linter</h3>
    <p>
      27 stdlib <code>sleek-ptx</code> rules (<code>F1 = 1.0000</code> corpus audit, SARIF 2.1.0, TorchInductor cache scan,
      stdio MCP server) plus unified <code>sleek lint</code> across Python, DSL, PTX, and AOT manifests with safe <code>--fix</code>.
    </p>
    <div class="feature-card-links">
      <a href="/docs/ptx/">PTX &amp; Lint</a>
      <a href="/docs/ptx-rules/">Rule Book</a>
    </div>
  </article>
  <article class="feature-card">
    <span class="feature-card-kicker">Kernels &amp; Ops</span>
    <h3><code>sleek.kernel</code>, Attention &amp; <code>sleek.ops</code></h3>
    <p>
      Unified <code>sleek.kernel(...)</code> launch gate, BF16 &amp; FP8 FA4 attention (fwd + deterministic bwd),
      Split-K &amp; Stream-K GEMMs, 2-CTA FP8 blockwise, MoE <code>online_tma_desc</code>/<code>clc</code>, Mamba-2 SSD/GDN/GDP, MLA, and explicit device ops.
    </p>
    <div class="feature-card-links">
      <a href="/docs/guides/ops-and-kernels/">Ops &amp; Kernels</a>
      <a href="/docs/guides/verification-records/">Schema-3 Records</a>
    </div>
  </article>
  <article class="feature-card">
    <span class="feature-card-kicker">Runtime &amp; Memory</span>
    <h3>Explicit Tensors, <code>sleek.memory</code> &amp; AOT CAS</h3>
    <p>
      Stream-ordered CUDA memory, <code>sleek.memory</code> arenas &amp; CPU plans (<code>sleek mem show</code>),
      <code>sleek.target</code> / typed <code>sleek.ptx</code>, <code>sleek.aot</code>, two-level early-cutoff CAS, and the <code>sleekd</code> compile daemon.
    </p>
    <div class="feature-card-links">
      <a href="/docs/runtime/">Runtime</a>
      <a href="/docs/guides/aot-and-caching/">AOT &amp; Caching</a>
    </div>
  </article>
  <article class="feature-card">
    <span class="feature-card-kicker">Training &amp; Graphs</span>
    <h3>Static-Slab Autograd &amp; CUDA 13.5 Graphs</h3>
    <p>
      Grouped <code>ag.Trainer</code> with liveness-packed VRAM slabs, activation checkpointing, and single-graph
      <code>AdamW</code>/<code>AdamWSR</code>, alongside <code>ParameterizedGraph</code> and declarative <code>capture</code>/<code>while_</code>/<code>if_</code>.
    </p>
    <div class="feature-card-links">
      <a href="/docs/guides/autograd/">Static Autograd</a>
      <a href="/docs/guides/parameterized-graphs/">CUDA 13.5 Graphs</a>
    </div>
  </article>
  <article class="feature-card">
    <span class="feature-card-kicker">Forensics &amp; Bench</span>
    <h3>Honest Timing, Parity, Probes &amp; Bisect</h3>
    <p>
      Interleaved A/B roofline benchmarks (<code>sleek.bench</code>), torch-free ULP/bitwise checks (<code>sleek.check</code>),
      in-graph <code>0 B</code>-spill numerics probes (<code>sleek.probe</code>), DAG SHA-256 bisect (<code>sleek.bisect</code>), and <code>SleekError</code> codes.
    </p>
    <div class="feature-card-links">
      <a href="/docs/guides/forensics-and-bench/">Forensics &amp; Bench</a>
      <a href="/docs/reference/cli/">CLI Reference</a>
    </div>
  </article>
  <article class="feature-card">
    <span class="feature-card-kicker">Scale &amp; Cloud</span>
    <h3>Serving, NVLink 5 &amp; Multi-Cloud Remote</h3>
    <p>
      Pure-stdlib OpenAI SSE server (<code>sleek serve</code>), <code>TP=2</code> &amp; Static-Slab DDP via NVLink 5
      <code>multimem</code> or dynamic NCCL, CPU-only <code>sleek forecast</code>, and capped air-gapped runs on Modal, Vast.ai, and Verda.
    </p>
    <div class="feature-card-links">
      <a href="/docs/guides/serving-and-dist/">Serving &amp; Dist</a>
      <a href="/docs/guides/remote-modal/">Remote B200</a>
    </div>
  </article>
</div>

## Capabilities &amp; end-to-end walkthrough

{{< visual name="capabilities" num="2" caption="Interactive overview of Sleek dataflow, explainable plans, measured Blackwell speed, CUB-class algorithms, fusion, and runtime guarantees." >}}

{{< visual name="real-example" num="3" caption="End-to-end artefacts for `up_projection`: 5-line source, PTX lint hashes, Schema-3 verification record, and RTX 5070 Ti / B200 performance." >}}

## Zero-copy DLPack with PyTorch

Sleek implements the {{< term "dlpack" >}} protocol both ways (`__dlpack__` and `sleek.from_dlpack`), without importing `torch`. Keep
your training loop, dataloader, and optimiser in PyTorch, hand tensors into a Sleek-hosted kernel at zero copy, and
hand them straight back &mdash; or use `sleek.torch` drop-in custom ops directly (see the
[PyTorch Interop Guide](/docs/guides/pytorch-interop/)):

{{< visual name="dlpack-bridge" num="4" caption="Zero-copy DLPack bridge sharing the same GPU memory buffer between PyTorch and Sleek without importing `torch`." >}}

```python
import torch
import sleek

t = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
s = sleek.from_dlpack(t)       # zero-copy view over the same GPU buffer (for requires_grad tensors, use t.detach() + readonly=True)
# ... launch a verified kernel on sleek.cuda.current_stream() ...
back = torch.from_dlpack(s)    # zero-copy back to PyTorch
```

## Beside PyTorch, not against it

PyTorch has autograd, distributed training, thousands of operators, a compiler, and the ML ecosystem. Sleek does not try
to replace it; it is a minimalistic alternative where PyTorch's breadth is weight rather than value.

<div class="table-wrap">
<table class="cmp-table">
  <thead>
    <tr>
      <th>Capability</th>
      <th>PyTorch</th>
      <th>Sleek</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Has everything</strong><br>(dynamic autograd, 2,000+ ops, distributed, ecosystem)</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "focused Blackwell stack" >}}</td>
    </tr>
    <tr>
      <td>Minimal runtime wheel &amp; dependency tree</td>
      <td>
        <div class="cmp-metric">
          <div class="cmp-num-row">
            <span class="cmp-num">{{< fact "pytorch_stack_mb_str" >}}</span>
          </div>
          <div class="cmp-mini-bar" aria-hidden="true"><span class="cmp-mini-fill" style="width: 100%;"></span></div>
          <span class="cmp-sub"><code>torch</code> + CUDA libs + <code>triton</code></span>
        </div>
      </td>
      <td class="cell-win">
        <div class="cmp-metric">
          <div class="cmp-num-row">
            <span class="cmp-num cmp-num-win">{{< fact "wheel_mb_str" >}}</span>
            <span class="bar-mult">{{< fact "wheel_ratio_x" >}}&times; smaller</span>
          </div>
          <div class="cmp-mini-bar" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width: {{< fact "unpacked_bar_pct" >}};"></span></div>
          <span class="cmp-sub"><code>{{< fact "version" >}}</code> wheel &middot; {{< fact "unpacked_numpy_mb_str" >}} unpacked w/ <code>numpy</code> ({{< fact "unpacked_ratio_x" >}}&times; smaller)<br>{{< fact "unpacked_cutlass_mb_str" >}} with CuTe DSL compiler ({{< fact "cutlass_ratio_x" >}}&times; smaller)</span>
        </div>
      </td>
    </tr>
    <tr>
      <td>Cold CPU process startup<br>(<code>python -c</code>, median of 7, same Linux box)</td>
      <td>
        <div class="cmp-metric">
          <div class="cmp-num-row">
            <span class="cmp-num">{{< fact "import_torch_ms_str" >}}</span>
          </div>
          <div class="cmp-mini-bar" aria-hidden="true"><span class="cmp-mini-fill" style="width: 100%;"></span></div>
          <span class="cmp-sub"><code>import torch</code> ({{< fact "torch_version" >}})</span>
        </div>
      </td>
      <td class="cell-win">
        <div class="cmp-metric">
          <div class="cmp-num-row">
            <span class="cmp-num cmp-num-win">{{< fact "import_sleek_ms_str" >}}</span>
            <span class="bar-mult">{{< fact "startup_ratio_x" >}}&times; faster</span>
          </div>
          <div class="cmp-mini-bar" aria-hidden="true"><span class="cmp-mini-fill cmp-mini-fill-win" style="width: {{< fact "startup_bar_pct" >}};"></span></div>
          <span class="cmp-sub"><code>import sleek</code> &middot; {{< fact "import_sleek_tensor_ms_str" >}} w/ <code>Tensor</code> + NumPy ({{< fact "startup_tensor_ratio_x" >}}&times; faster)<br>{{< fact "import_sleek_cuda_ms_str" >}} (<code>sleek.cuda</code>) &middot; {{< fact "import_sleek_ptx_ms_str" >}} (<code>sleek_ptx</code>) &middot; <code>cutlass.cute</code> only on compile miss</span>
        </div>
      </td>
    </tr>
    <tr>
      <td>Runs on Hopper, AMD, CPU training, mobile</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "NVIDIA Blackwell only, for now" >}}</td>
    </tr>
    <tr>
      <td>Static-slab autograd with exact CPU VRAM plan<br>&amp; 0 loop allocations</td>
      <td class="cell-no">{{< no "no" "dynamic tape + caching allocator" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`ag.Trainer` + `ag.checkpoint`<br>(-60% to -80% slab VRAM; [compare](/docs/guides/autograd/))" >}}</td>
    </tr>
    <tr>
      <td>Refuses silent slow fallbacks<br>&amp; hidden graph allocations</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`NoKernelError`, `CaptureError`" >}}</td>
    </tr>
    <tr>
      <td>Exact memory peak computed on CPU<br>before allocating a byte</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`sleek.memory`" >}}</td>
    </tr>
    <tr>
      <td>Explicit roundings in kernel source<br>+ independent NumPy oracle</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td>Static PTX synchronisation lint<br>+ content-keyed launch gate</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`sleek-ptx` + `sleek lint` + `sleek.kernel`" >}}</td>
    </tr>
    <tr>
      <td>Same output bytes<br>across RTX 50 and B200/B300</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "{fact:baseline_sm100f_exact_sm120a} `sm_100f` vs `sm_120a` records" >}}</td>
    </tr>
    <tr>
      <td>Zero-copy tensor exchange with the other</td>
      <td class="cell-yes">{{< yes "yes" "DLPack" >}}</td>
      <td class="cell-yes">{{< yes "yes" "DLPack, without importing `torch`" >}}</td>
    </tr>
  </tbody>
</table>
</div>

## Built on CuTe DSL, beside hand-written kernels

CuTe DSL gives you the entire Blackwell machine in Python, and libraries written directly on it (such as QuACK) push
individual kernels to hardware limits. Sleek is built on CuTe DSL too &mdash; trading full manual control for
repeatability, provenance, and verification across dozens of variants.

<div class="table-wrap">
<table class="cmp-table">
  <thead>
    <tr>
      <th>Capability</th>
      <th>CuTe DSL / QuACK</th>
      <th>Sleek</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Full manual control</strong><br>(custom schedules, inline PTX, bleeding-edge tricks)</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" >}}</td>
    </tr>
    <tr>
      <td>Fastest hand-tuned attention<br>and broadest op library today</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-no">{{< no "no" "narrower op library;<br>FA4-class fwd/bwd up to 1.55 PF/s" >}}</td>
    </tr>
    <tr>
      <td>Short typed program with explicit roundings<br>(5 lines vs 748 emitted)</td>
      <td class="cell-no">{{< no "no" "CuTe DSL / epilogue front end in QuACK" >}}</td>
      <td class="cell-yes">{{< yes "yes" "5 lines &rarr; 748 lines CuTe DSL" >}}</td>
    </tr>
    <tr>
      <td>Every tuning choice printed with provenance<br>(<code>derived</code> / <code>measured</code> / <code>synthesised</code> / <code>arbitrary</code> / <code>pinned</code>)</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`explain()` + `sleek synthesize`" >}}</td>
    </tr>
    <tr>
      <td>Propagate one fence or schedule fix<br>across 75+ kernels automatically</td>
      <td class="cell-no">{{< no "no" "manual per kernel" >}}</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td>Independent NumPy interpreter<br>+ content-keyed launch records</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td>Emits readable CuTe DSL modules<br>you can inspect, diff, and lint</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
      <td class="cell-yes">{{< yes "yes" "built on CuTe DSL" >}}</td>
    </tr>
  </tbody>
</table>
</div>

## Remote B200 / B300 iteration for pennies

Forecast step time and VRAM on CPU (`sleek forecast`), compile kernels once locally into cached `.so` bundles, and run
them air-gapped on Modal, Vast.ai, or Verda without PyTorch or remote JIT compilation:

{{< visual name="modal-workflow" num="5" caption="Offline CPU `.so` bundle compilation to bare Modal B200 / B300 containers with real spend ledger excerpts." >}}

## Cross-card port qualification (`sm_120a` &harr; `sm_100f`, Rubin next)

Moving kernels from Blackwell GeForce ({{< term "mma.sync" >}}, {{< term "sm_120a" >}}) to data-centre Blackwell ({{< term "tcgen05" >}}, {{< term "sm_100f" >}}) and
upcoming Rubin architectures requires rewriting synchronisation and tensor-memory schedules. Quiet-card unit tests
regularly miss proxy-fence races that fail under load, and loose tolerance checks (`allclose`) hide silent numerical
drift.

Sleek checks both sides of a port:

1. **Static PTX contract:** `sleek-ptx` and `sleek lint` inspect emitted PTX for missing proxy fences, unbalanced {{< term "tcgen05" >}} tensor
   memory lifecycles, {{< term "cp.async" >}} wait ordering, and provably wrong {{< term "mbarrier" >}} counts &mdash; and explicitly document
   what the checker does not see.
2. **Byte-level cross-card comparison and records:** Seeded and edge-case probes (signed zeros, subnormals, wide
   scales, non-finite values) run through the same host on each card, comparing output bytes and binding each verified
   {{< term "schema-3" >}} artefact to its PTX fingerprint, target architecture, and toolchain version.

<div class="callout">
  <p>
    <strong>Porting kernels to Blackwell or Rubin?</strong> Write to
    <a href="mailto:hello@ologan.com">hello@ologan.com</a> to test cross-card qualification on a kernel, inspect our
    reproducible <a href="/benchmarks/">Benchmarks</a>, browse the <a href="/changelog/">Changelog</a>, or start with
    the <a href="/docs/">Documentation Hub</a>. See <a href="/acknowledgements/">Acknowledgements</a> for
    the open-source projects, standards, and research Sleek builds on.
  </p>
</div>
