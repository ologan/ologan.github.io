---
title: "Sleek"
description: "An independent verification stack, static PTX synchronisation checker, minimal GPU runtime, and kernel generator for NVIDIA Blackwell."
wide: true
---

**Sleek tells you what a Blackwell GPU kernel computes &mdash; bit for bit &mdash; and keeps telling you after the
kernel, the compiler, or the card changes.** It is built natively on NVIDIA CUDA, {{< term "ptx" >}}, and {{< term "cute-dsl" >}} for Blackwell
GeForce GPUs ({{< term "sm_120a" >}}) and B200 / B300 data-centre GPUs ({{< term "sm_100f" >}} / {{< term "sm_103f" >}}), Rubin next. BSD-3-Clause.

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

## Architecture

Each part is usable without the others. Start with the static PTX checker on any kernel you already build &mdash; no
code changes and no GPU required.

{{< visual name="architecture" num="1" caption="Modular Sleek stack: `sleek-ptx`, typed CuTe DSL generator, content-keyed launch gate, and bit-exact execution across Blackwell GeForce and data-centre GPUs." >}}

## Three separable parts

<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Part</th>
      <th>You give it</th>
      <th>You get</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>PTX checks</strong> (<code>sleek-ptx</code>)</td>
      <td>The PTX of any kernel</td>
      <td>A static check of synchronisation order (proxy fences, <code>cp.async</code>, <code>mbarrier</code> counts, <code>tcgen05</code> tensor-memory lifecycle) and a register-erased fingerprint that says whether two builds are the same kernel.</td>
    </tr>
    <tr>
      <td><strong>Runtime</strong> (<code>sleek</code>)</td>
      <td>Compiled kernels and host/GPU buffers</td>
      <td>Minimal tensors, streams, CUDA graphs, arenas, CPU memory plans, interleaved timing, checked safetensors I/O, and zero-copy DLPack interop.</td>
    </tr>
    <tr>
      <td><strong>Records &amp; generator</strong></td>
      <td>A kernel, a NumPy reference, and a probe &mdash; or a short typed program</td>
      <td>A content-keyed verification record that gates kernel launch, cross-card byte comparison, and readable CuTe DSL modules with full decision provenance.</td>
    </tr>
  </tbody>
</table>
</div>

## Current status

Early development. Parts land in the public tree one at a time, each with tests and documentation; until a 1.0 release,
interfaces may change.

<div class="table-wrap">
<table>
  <thead>
    <tr>
      <th>Part</th>
      <th>State</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>sleek</code> runtime &amp; records</td>
      <td><span class="badge badge-ok">in place ({{< fact "version" >}})</span> Tensors, DLPack (with automatic <code>requires_grad</code> read-only protection), streams, events, CUDA 13.5 <code>GreenContext</code> &amp; locality domains, static &amp; <a href="/docs/guides/parameterized-graphs/">parameterised CUDA 13.5 graphs</a> (<code>WHILE</code>, <code>MEMCPY_BATCH</code>, PDL, <code>liveness_arena</code>, Perfetto traces), flat tensor files, arenas, memory plans, timing, Schema-3 records, plus <code>dev</code> multi-GPU NVLink 5 <code>sleek.dist</code> (<code>TP=2</code> &amp; Static-Slab DDP) &mdash; see <a href="/docs/runtime/">Runtime docs</a> and <a href="/docs/guides/verification-records/">Verification records</a>.</td>
    </tr>
    <tr>
      <td><code>sleek-ptx</code> checks</td>
      <td><span class="badge badge-ok">in place ({{< fact "version" >}})</span> <code>sleek-ptx check</code> (OASIS SARIF 2.1.0 CI gate + reusable GitHub Action, 15/15 rule corpus audit <code>F1 = 1.0000</code>), <code>rules</code>, <code>lint</code> (incl. bulk TMA store/reduction fencing &amp; <code>--pdl-entry-wait</code>), <code>fingerprint</code>, <code>diff</code>, <code>sass</code>, and <code>symbols</code> &mdash; see <a href="/docs/ptx/">PTX checks docs</a> and <a href="/docs/ptx-rules/">Rule Book</a>.</td>
    </tr>
    <tr>
      <td>Generator, CLI &amp; Blackwell stack</td>
      <td><span class="badge badge-ok">in place ({{< fact "version" >}})</span> Typed CuTe DSL generator across <code>sm_120a</code>, <code>sm_100f</code> &amp; native <code>sm_103f</code> (compile-only Rubin <code>sm_107f</code> on <code>dev</code>), Tier-2 Peled-POR schedule synthesis (<code>sleek synthesize</code>, <code>[synthesised]</code> provenance), unified <code>sleek.attention</code> (BF16 &amp; FP8 FA4 fwd + deterministic <code>D=64/128/256</code> bwd + <code>PagedKVCache</code>), <code>sleek.ssm</code> (trainable Mamba-2 SSD), <code>sleek.splitk</code> (BF16/FP8 2-D TMA reduce-store), <code>sleek.mla</code> &amp; 2-CTA <code>tcgen05</code> <code>sleek.blockwise_fp8</code>, static-slab autograd + DDP, pure-stdlib <code>sleek serve</code>, differentiable <code>sleek.torch</code>, bundled Agent Skills (<code>sleek skills</code>), and cached <code>.so</code> local/Modal executor &mdash; see <a href="/docs/guides/first-kernel/">First kernel</a>, <a href="/docs/guides/remote-modal/">Remote Modal</a>, and <a href="/docs/reference/cli/">CLI reference</a>.</td>
    </tr>
  </tbody>
</table>
</div>

## Capabilities &amp; end-to-end walkthrough

{{< visual name="capabilities" num="2" caption="Interactive overview of Sleek dataflow, explainable plans, measured Blackwell speed, CUB-class algorithms, fusion, and runtime guarantees." >}}

{{< visual name="real-example" num="3" caption="End-to-end artefacts for `up_projection`: 5-line source, PTX lint hashes, Schema-3 verification record, and RTX 5070 Ti / B200 performance." >}}

## Zero-copy DLPack with PyTorch

Sleek implements the {{< term "dlpack" >}} protocol both ways (`__dlpack__` and `sleek.from_dlpack`), without importing `torch`. Keep
your training loop, dataloader, and optimiser in PyTorch, hand tensors into a Sleek-hosted kernel at zero copy, and
hand them straight back:

{{< visual name="dlpack-bridge" num="4" caption="Zero-copy DLPack bridge sharing the same GPU memory buffer between PyTorch and Sleek without importing `torch`." >}}

```python
import torch
import sleek

t = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
s = sleek.from_dlpack(t)       # zero-copy view over the same GPU buffer (auto read-only if t.requires_grad)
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
      <td class="cell-yes">{{< yes "yes" "`sleek.memory_plan`" >}}</td>
    </tr>
    <tr>
      <td>Explicit roundings in kernel source<br>+ independent NumPy oracle</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" >}}</td>
    </tr>
    <tr>
      <td>Static PTX synchronisation lint<br>+ content-keyed launch gate</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "`sleek-ptx` + `sleek.hosted`" >}}</td>
    </tr>
    <tr>
      <td>Same output bytes<br>across RTX 50 and B200/B300</td>
      <td class="cell-no">{{< no "no" >}}</td>
      <td class="cell-yes">{{< yes "yes" "207 of 239 production records" >}}</td>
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

Compile kernels once locally on CPU into cached `.so` bundles and run them on Modal B200 or B300 containers without
PyTorch or remote JIT compilation:

{{< visual name="modal-workflow" num="5" caption="Offline CPU `.so` bundle compilation to bare Modal B200 / B300 containers with real spend ledger excerpts." >}}

## Cross-card port qualification (`sm_120a` &harr; `sm_100f`, Rubin next)

Moving kernels from Blackwell GeForce ({{< term "mma.sync" >}}, {{< term "sm_120a" >}}) to data-centre Blackwell ({{< term "tcgen05" >}}, {{< term "sm_100f" >}}) and
upcoming Rubin architectures requires rewriting synchronisation and tensor-memory schedules. Quiet-card unit tests
regularly miss proxy-fence races that fail under load, and loose tolerance checks (`allclose`) hide silent numerical
drift.

Sleek checks both sides of a port:

1. **Static PTX contract:** `sleek-ptx` inspects emitted PTX for missing proxy fences, unbalanced {{< term "tcgen05" >}} tensor
   memory lifecycles, {{< term "cp.async" >}} wait ordering, and provably wrong {{< term "mbarrier" >}} counts &mdash; and explicitly documents
   what the checker does not see.
2. **Byte-level cross-card comparison and records:** Seeded and edge-case probes (signed zeros, subnormals, wide
   scales, non-finite values) run through the same host on each card, comparing output bytes and binding each verified
   {{< term "schema-3" >}} artefact to its PTX fingerprint, target architecture, and toolchain version.

<div class="callout">
  <p>
    <strong>Porting kernels to Blackwell or Rubin?</strong> Write to
    <a href="mailto:hello@ologan.com">hello@ologan.com</a> to test cross-card qualification on a kernel, inspect our
    reproducible <a href="/benchmarks/">Benchmarks</a>, browse the <a href="/changelog/">Changelog</a>, or start with
    the <a href="/docs/ptx/">PTX checks documentation</a>. See <a href="/acknowledgements/">Acknowledgements</a> for
    the open-source projects, standards, and research Sleek builds on.
  </p>
</div>
