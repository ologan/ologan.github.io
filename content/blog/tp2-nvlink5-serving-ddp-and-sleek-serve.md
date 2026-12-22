---
title: "Two B200s, One Graph, Zero PyTorch: Tensor-Parallel Serving, Static-Slab DDP, and sleek serve"
slug: "tp2-nvlink5-serving-ddp-and-sleek-serve"
date: 2026-12-22T09:00:00+01:00
draft: false
wave: 6
description: "How Sleek scales zero-PyTorch Blackwell serving and training across two NVIDIA B200s inside one CUDA graph — 64/64 token-exact TP=2 continuous batching, 0.1522 ms/step bit-exact static-slab DDP, a pure-stdlib OpenAI SSE sleek serve CLI, 34/34 fullgraph sleek.torch ops, and an F1 = 1.0000 PTX CI action verified for $0.1546 on live 2x B200."
tags: ["blackwell", "serving", "nvlink", "multimem", "nccl", "ddp", "cuda-graphs", "openai-api", "sleek-ptx"]
---
**Getting a language model to run fast on one GPU is a kernel problem. Moving that exact same engine across two GPUs — and putting an OpenAI-compatible streaming API in front of it — is usually where clean engineering collapses under gigabytes of framework glue.**

In most AI stacks, the moment you cross from one card to two, your runtime balloons overnight: gigabytes of PyTorch and static NCCL binaries, dynamic gradient-bucketing hooks that fight CUDA graph capture, teardown hangs when communicators outlive captured graphs, plus FastAPI, uvicorn, Pydantic, and half a dozen ASGI workers just to stream tokens over HTTP.

We took the opposite route in Sleek. Keeping Layers 0–5 strictly PyTorch-free (`SLEEK_DSL_BLOCK=torch`) and `ldd sleek/_native.abi3.so` free of static `libcuda` or `libnccl` links, we wired cross-process **{{< term "nvlink" >}} {{< term "multimem" >}}** and dynamic `dlopen("libnccl.so.2")` directly into both `ContinuousBatchEngine` (`TP=2`) and `ag.Trainer` (static-slab DDP) inside a single per-rank `CUDAGraph`. Then we wrapped the serving core in a pure-stdlib `sleek serve` OpenAI SSE server, exposed every new Blackwell primitive as a `torch.compile(fullgraph=True)` drop-in in optional `sleek.torch`, and published a reusable `sleek-ptx` GitHub Action backed by a 15-rule empirical corpus audit.

Here is what ran live across **`2× NVIDIA B200`** ({{< term "nvlink" >}}, `$0.1546` green receipt, offline air-gapped cubins) and a desktop **RTX 5070 Ti** ({{< term "sm_120a" >}}, `$0.00` cloud spend):

<div class="metrics-strip">
  <div class="metric">
    <div class="metric-val">64/64 exact</div>
    <div class="metric-label"><code>2&times; B200</code> <code>TP=2</code> serving parity<br><code>419.7 &mu;s</code> NCCL &middot; <code>435.7 &mu;s</code> fused <code>multimem</code> &middot; <code>0</code> allocs</div>
  </div>
  <div class="metric">
    <div class="metric-val">0.1522 ms</div>
    <div class="metric-label"><code>2&times; B200</code> static-slab DDP step<br><code>rank 0 == rank 1</code> bit-exact &middot; <code>36&ndash;38</code> nodes &middot; <code>0</code> allocs</div>
  </div>
  <div class="metric">
    <div class="metric-val">3.765&times;</div>
    <div class="metric-label"><code>sleek serve</code> <code>nvfp4</code> compression<br>Pure-stdlib OpenAI SSE &middot; <code>0.100 s</code> TTFT &middot; <code>0</code> PyTorch</div>
  </div>
  <div class="metric">
    <div class="metric-val">F1 = 1.0000</div>
    <div class="metric-label"><code>sleek-ptx</code> 15-rule CI corpus<br><code>TN=44, FP=0, TP=25, FN=0</code> &middot; <code>25.8</code> kernels/s &middot; <code>$0.00</code> GPU</div>
  </div>
</div>

<nav class="callout" aria-label="Article table of contents">
  <p><strong>The five acts</strong> &mdash; plain-English concepts first, live <code>2&times; B200</code> and RTX 5070 Ti numbers next, and honest silicon trade-offs throughout:</p>
  <ol>
    <li><a href="#act1-multi-gpu-wall">Act 1 &middot; The multi-GPU wall: cross-process <code>MulticastRank</code>, <code>30.04 &mu;s</code> graph replays &amp; curing NCCL teardown deadlocks</a></li>
    <li><a href="#act2-tp2-serving">Act 2 &middot; Live <code>2&times; B200</code> tensor-parallel continuous batching (<code>64/64</code> token parity, <code>0</code> allocs)</a></li>
    <li><a href="#act3-static-slab-ddp">Act 3 &middot; Static-slab DDP inside one CUDA graph (<code>0.1522 ms/step</code>, bit-exact across ranks)</a></li>
    <li><a href="#act4-production-surface">Act 4 &middot; Production surface: <code>sleek serve</code>, <code>34/34</code> <code>sleek.torch</code> custom ops &amp; the <code>F1 = 1.0000</code> PTX CI action</a></li>
    <li><a href="#act5-tradeoffs-and-receipt">Act 5 &middot; Honest trade-offs, exact Modal spend receipt &amp; <code>$0.00</code> local reproduction</a></li>
  </ol>
</nav>

---

## Act 1: The Multi-GPU Wall & How Two GPUs Actually Share Memory {#act1-multi-gpu-wall}

In our [previous Blackwell engineering post](/blog/blackwell-serving-mla-fp8-multimem-and-ptx-ci/), we proved that low-level {{< term "nvlink" >}} {{< term "multimem" >}} and dynamic `dlopen("libnccl.so.2")` collectives work side by side in a roughly 3.7 MB wheel with zero static links. Turning a raw collective micro-benchmark into real multi-process serving and training, however, runs head-first into three classic systems hazards: **per-process device binding**, **cross-process virtual memory sharing**, and **graph teardown deadlocks**.

{{< primer tone="slate" label="Concept · Tensor Parallelism vs. Data Parallelism — and how two GPUs share memory" >}}
When one GPU is no longer enough, AI engines split work in one of two ways:

- **Tensor Parallelism (TP)** slices every weight matrix across both GPUs so they collaborate on the *same* batch and token. Each GPU computes half of attention and half of the feed-forward block, then both cards sum their partial vectors twice per layer so the next normalisation sees the exact full activation.
- **Data Parallelism (DDP)** keeps a complete copy of the model on every GPU, feeds each GPU a distinct slice of the training batch, and averages all parameter gradients once per optimiser step so both weight copies stay identical.

To sum those vectors across two Blackwell cards, Sleek offers two interchangeable planes in [sleek.dist](/docs/runtime/): **hardware NVLink 5 `multimem`** (mapping physical VRAM on both GPUs into one shared virtual address so the NVSwitch fabric performs the reduction in one hop) and **dynamic `dlopen("libnccl.so.2")`** (resolving NVIDIA's NCCL communicator at runtime with zero static link bloat).
{{< /primer >}}

### Cross-Process `SCM_RIGHTS` Multicast & `30.04 µs` Graph Replays

A real multi-GPU deployment runs one OS process per GPU, not two threads fighting over one Python GIL. We added primary-ordinal `SLEEK_CUDA_DEVICE` binding across both the Rust driver layer (`crates/sleek-native`: `driver/context.rs`, `dist.rs`, `ffi.rs`, `centry.rs`) and Python (`cuda.py`, `_dtype.py`, `_tensor.py`, `_hosted_launch.py`), then built cross-process NVLink VMM multicast (`MulticastRank` / `init_multicast_rank_ipc`):

- **POSIX-FD handle exchange (`SCM_RIGHTS`):** Rank 0 creates the CUDA Virtual Memory Management multicast object and exports its file descriptor over a local `AF_UNIX` socket with `FD_CLOEXEC` and `MSG_CMSG_CLOEXEC` flags, enforcing the 107-byte `sun_path` limit, non-socket unlink guards, and explicit `device == current_device()` checks before binding via `Storage::foreign_with_meta(..., on_device=True)`.
- **Graph-safe per-CTA epoch barriers (`graph_barrier=True`):** Host-side barriers break `CUDAGraph` replay. Our pure-{{< term "ptx" >}} `0 B`-spill multicast kernels coordinate peers on-device using a monotonic `_epoch_tensor` synchronised across streams, allowing the entire cross-process collective to be captured once and replayed cleanly.

Verified live on **`2× NVIDIA B200`** (NVLink 5, CUDA 13.5, air-gapped offline cubins, `SLEEK_DSL_BLOCK=torch`): `50×` `CUDAGraph` replays of our 1-shot fused `[16, 4096]` BF16 `AllReduce + Residual + RMSNorm` kernel across two independent worker processes ran at **`30.04 µs/replay`** with **`peer_bit_exact = True`** (`rank 0 == rank 1` bit-for-bit), `err_out = 0.025465` and `err_res = 0.009766` versus FP64, and **zero deadlocks**.

### Curing the NCCL `>= 2.26` `CUDAGraph` Teardown Deadlock

Every multi-GPU team eventually discovers an unpleasant interaction on modern NCCL (`>= 2.26`, including the `2.32.7` we ran live on B200): if a captured `CUDAGraph` (`CUgraphExec`) is still alive when Python garbage-collects or closes an NCCL communicator, calling `ncclCommDestroy()` while the graph executable still holds internal communicator references can deadlock process exit indefinitely. The same lifecycle hazard applies to unmapping CUDA VMM multicast memory before releasing graphs that reference its virtual address.

Rather than asking users to memorise fragile teardown orders, we fixed the ownership graph at the runtime boundary:

1. Added explicit `Graph::reset` in Rust (`CUDAGraph.reset()` / `.close()` in Python), guaranteeing that `CUgraphExec` and `CUgraph` are destroyed **before** the graph's `keep` tensor references are released.
2. Wired **weakref-based live captured-graph tracking** inside both `ProcessGroup` and `MulticastRank`. Calling `.close()` automatically resets every live captured graph referencing that communicator or multicast arena *before* calling `ncclCommDestroy()` or unmapping VMM regions.

In our live `2× B200` run, all four multi-process workloads — `MulticastRank` IPC replay, `TP=2` serving (`multimem` and `nccl`), and `2×` DDP training (`nccl` and `multimem`) — ran back-to-back in one `11.82 s` worker pass and tore down cleanly with zero hangs.

---

## Act 2: Live `2× B200` Tensor-Parallel Continuous Batching {#act2-tp2-serving}

{{< primer tone="clay" label="Concept · How Megatron-LM sharding keeps communication to two collectives per layer" >}}
If you sliced every linear layer naively, two GPUs would have to synchronise after every single matrix multiply. **Megatron-LM sharding** pairs a *column-parallel* projection (`QKV` or `Gate+Up`, where each GPU owns half the output heads or intermediate channels) directly with a *row-parallel* projection (`O` or `Down`, where each GPU computes a partial sum over its local half). Attention and SwiGLU run completely locally on each card with zero traffic; only the final output of `O` and `Down` needs one cross-GPU sum — which Sleek can fuse directly into the following residual addition and RMSNorm via `multimem`.
{{< /primer >}}

With cross-process device binding, `MulticastRank`, and deadlock-free teardown in place, wiring Tensor Parallelism into `ContinuousBatchEngine` stayed remarkably compact. We split the serving engine cleanly into modular `< 1,000`-LOC packages (`models/_serving/`, `paged_kv/`, `dist/`) and added Megatron-LM sharding primitives:

- `TransformerConfig.sharded_for_tp(tp_world_size)` validates head and MLP divisibility.
- `Weights.from_safetensors(..., tp_rank, tp_world_size)` loads only the local rank's column-parallel (`QKV`, `Gate+Up`) and row-parallel (`O`, `Down`) slices straight into a static `sleek.arena.Arena`, preserving raw `uint8` tied-embedding alias checks and a metadata fast-path (`Weights.shard_from` shards in-memory weights for tests and local runs).
- `sleek.models.tp.TPGroup` wraps either `MulticastRank` (enabling 1-shot fused `multimem_all_reduce_rms_norm`) or `ProcessGroup` (dynamic `dlopen("libnccl.so.2")`), plus `SimulatedTPTeam` for single-machine parity testing.
- `ContinuousBatchEngine(..., tp_group=..., use_graph=True)` captures the full batched paged-KV decode step — including all cross-GPU collectives and rank-0 sampled token broadcast — into **one `CUDAGraph` per rank** (`capture_error_mode="thread_local"`, **`0` loop allocations**).

We verified a complete `4`-layer GQA Transformer (`h=1024, inter=2048, Hq=16, Hkv=4, D=64`) serving **`4` concurrent prompts × `16` generated tokens (`64` tokens total)** live on **`2× NVIDIA B200`**:

<div class="bench-panel bench-panel-wide" aria-label="2x NVIDIA B200 tensor-parallel continuous batching latency and cross-process multicast verification">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Single-GPU baseline &amp; fused IPC collective</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span><code>TP=2</code> dynamic <code>dlopen(libnccl 2.32.7)</code></span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-warn"></span><code>TP=2</code> fused NVSwitch <code>multimem</code> (small <code>h=1024</code>)</span>
  </div>
  <div class="bench-grid-2">
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Batched Decode Step (4L, h=1024, 4&times;16 tok)</div>
        <span class="visual-scale-note">2&times; B200 &middot; microseconds per step (lower is better) &middot; 0 allocs</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>TP=1 Baseline</strong> <span class="bar-sub">(1&times; B200 &middot; 1 capture, 15 replays)</span></span>
          <span class="bar-val bar-val-ok">348.77 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="TP=1 single B200 baseline: 348.77 microseconds per decode step">
          <span class="bar-fill bar-fill-ok" style="width: 80.04%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>TP=2 Dynamic NCCL</strong> <span class="bar-sub">(64/64 exact &middot; 32 AllReduce calls)</span></span>
          <span class="bar-val">419.66 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="TP=2 dynamic dlopen libnccl on 2x B200: 419.66 microseconds per decode step, 64 of 64 exact tokens">
          <span class="bar-fill bar-fill-mid" style="width: 96.31%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>TP=2 Fused <code>multimem</code></strong> <span class="bar-sub">(64/64 exact &middot; 32 fused RMSNorm calls)</span></span>
          <span class="bar-val bar-val-warn">435.72 &mu;s</span>
        </div>
        <div class="bar-track" role="img" aria-label="TP=2 fused NVSwitch multimem on 2x B200: 435.72 microseconds per decode step, 64 of 64 exact tokens">
          <span class="bar-fill bar-fill-warn" style="width: 100%;"></span>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">Cross-Process Parity &amp; IPC Collective</div>
        <span class="gpu-card-meta">2&times; NVIDIA B200 &middot; NVLink 5 &middot; CUDA 13.5 &middot; 0 PyTorch</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name"><code>MulticastRank</code> IPC Graph (<code>[16, 4096]</code> BF16)</span>
          <span class="mini-pair-gain">30.04 &mu;s/replay</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="Cross-process MulticastRank 50x CUDA graph replays: 30.04 microseconds per replay, peer bit-exact">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">50&times; fused</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">peer_bit_exact=True</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Generated Token Parity vs. <code>TP=1</code></span>
          <span class="mini-pair-gain">100% exact</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="64 of 64 tokens match TP=1 baseline on both multimem and NCCL backends">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">multimem</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">64/64 &middot; 0 allocs</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">NCCL</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">64/64 &middot; 0 allocs</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Collective Slab (<code>multimem</code> TP)</span>
          <span class="mini-pair-gain">256 KiB static</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="262,144 byte static collective slab for 128 max tokens at hidden size 1024">
          <div class="mini-bar-row"><span class="mini-bar-tag">arena</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">262,144 B (0 deadlocks)</span></div>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>Why <code>TP=2</code> sits above <code>TP=1</code> at <code>h=1024</code>:</strong> A single B200 finishes a tiny 4-layer <code>h=1024</code> step in <code>348.77 &mu;s</code>, so halving weight reads saves less time than eight cross-GPU collectives per step cost in NVLink round trips (<code>+70.9 &mu;s</code> NCCL; <code>+87.0 &mu;s</code> fused <code>multimem</code> with per-CTA epoch barriers). The purpose of this 4-layer receipt is exact end-to-end correctness (<code>64/64</code> identical tokens, <code>1</code> capture, <code>15</code> replays, <code>0</code> allocs) while the <code>30.04 &mu;s</code> <code>[16, 4096]</code> IPC plate confirms the collective plane scales cleanly to real <code>h=4096&ndash;8192</code> models where single-card HBM bandwidth dominates.
  </p>
</div>

Notice how honest that trade-off is: at `h=1024` (a compact `4`-layer validation model chosen so the entire `2× B200` test suite runs in `11.82 s` for `$0.1546`), `TP=2` does not beat `TP=1` because eight tiny collectives per decode step outweigh halving a few megabytes of linear weights. What the live `2× B200` receipt *does* prove is harder to fake: **both** `multimem` (`435.72 µs`, `32` fused calls, `262,144 B` static multicast slab) and dynamic `libnccl` (`419.66 µs`, `32` `AllReduce` calls) produce **`64/64` exact tokens** matching both peers and the `TP=1` baseline inside a single `CUDAGraph` with **`0` dynamic loop allocations**.

---

## Act 3: Static-Slab DDP Inside One CUDA Graph {#act3-static-slab-ddp}

Now flip from serving to training. In [Sleek's autograd runtime](/docs/guides/autograd/), a single-GPU training step already compiles into one static-lifetime `Arena` and one `CUDAGraph` with `0 B` of private CUDA graph pools. Extending `ag.Trainer` to multi-GPU Data Parallelism meant preserving every single one of those invariants — no dynamic gradient buckets, no background allocator churn, and no host syncs in the training loop.

{{< primer tone="sage" label="Concept · Why DDP usually fragments VRAM — and what a static slab fixes" >}}
Conventional DDP attaches asynchronous backward hooks to parameter tensors, copies finished gradients into dynamically sized temporary buckets, fires overlapping NCCL streams, and relies on PyTorch's caching allocator to recycle buffers across steps. That design works well for eager multi-node training, but it clashes with whole-step `CUDAGraph` capture — forcing frameworks either to capture only subgraphs or to carve out gigabytes of locked private graph pools.

Sleek's `StaticDDPBucket` turns gradient reduction into a compile-time memory layout: every trainable parameter's gradient maps to a fixed `16`-element (`64`-byte FP32) aligned slice inside **one** `address_pinned=True` FP32 slab — bound straight inside `MulticastRank.local_tensor(...)` on NVSwitch `multimem` or a pinned `Arena` on dynamic NCCL. Because the address never moves, the entire step — forward, backward, pack, collective, unpack+average, and AdamW — captures into **one single `CUDAGraph`**.
{{< /primer >}}

Under the hood (`python/sleek/autograd/_ddp.py`, `GpuAutogradRunner`, and `Trainer`):

- **Pure-{{< term "ptx" >}} 8.8 `0 B`-spill pack and unpack+scale kernels:** `pack_grad_to_f32` and `unpack_f32_scale_to_grad` handle arbitrary tensor shapes and both FP32 and BF16 gradients with zero register spills across {{< term "sm_120a" >}}, {{< term "sm_100f" >}}, and {{< term "sm_103f" >}}.
- **One persistent non-blocking `_ddp_stream`:** Captured via `capture_error_mode="thread_local"` alongside `try/finally` `opt.step_count` restoration and `.close()` cleanup. When `micro_steps > 1`, gradients accumulate locally and communicate **once** per optimiser step inside `apply_graph` with combined `1 / (micro_steps * world_size)` scaling.
- **Exact `$0.00` CPU memory planning & weight synchronisation:** `Trainer.plan_memory(..., world_size=W)` predicts the exact `ddp_bucket_bytes` and `ddp_vmm_aligned_bytes` before touching a GPU, while `broadcast_init=True` broadcasts rank 0's initial weights across both GPU and CPU runs (paired with a BF16 `uint16` CPU accumulation fix and a `weakref.ref(self)` cycle fix).

We ran `10` steps of `ag.Trainer` on **`2× NVIDIA B200`** (`mb=64/rank`, global batch `128`) against a `1× B200` double-batch (`mb=128`) reference — testing **both** dynamic `dlopen("libnccl.so.2")` and hardware NVSwitch `multimem` (`graph_barrier=True`):

<div class="bench-panel bench-panel-wide" aria-label="2x NVIDIA B200 static-slab DDP Trainer performance, graph node count, and VRAM slab breakdown">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>NVSwitch <code>multimem</code> (<code>36</code> graph nodes)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-mid"></span>Dynamic <code>dlopen(libnccl)</code> (<code>38</code> graph nodes)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Static model &amp; optimiser slab</span>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title">2&times; B200 Single-Graph Step (10 steps, global B=128)</div>
        <span class="gpu-card-meta">fwd_bwd &rarr; ddp_pack &rarr; ddp_all_reduce &rarr; ddp_unpack_avg &rarr; adamw_step</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Step Latency (<code>mb=64/rank</code>)</span>
          <span class="mini-pair-gain">0.1522 ms/step</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="Both NCCL and multimem static-slab DDP run at 0.1522 milliseconds per step on 2x B200">
          <div class="mini-bar-row"><span class="mini-bar-tag">NCCL</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">0.1522 ms &middot; 0 allocs</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">multimem</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">0.1522 ms &middot; 0 allocs</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Captured <code>CUDAGraph</code> Nodes</span>
          <span class="mini-pair-gain">&minus;2 nodes on multimem</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="NCCL graph uses 38 nodes while multimem with graph_barrier=True uses 36 nodes">
          <div class="mini-bar-row"><span class="mini-bar-tag">NCCL</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">38 nodes</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">multimem</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 94.74%;"></span></div><span class="bar-val bar-val-ok">36 nodes</span></div>
        </div>
      </div>
    </div>
    <div class="visual-block">
      <div class="visual-block-head">
        <div class="bench-block-title">Static Slab Accounting &amp; Bit-Exact Parity</div>
        <span class="visual-scale-note">2,019,460 B total accounted VRAM &middot; 0 B private graph pool</span>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong>Model, Activations &amp; Optimiser</strong> <span class="bar-sub">(static lifetime arena)</span></span>
          <span class="bar-val">1,691,268 B (83.8%)</span>
        </div>
        <div class="bar-track" role="img" aria-label="Model, activations, and optimiser static arena: 1,691,268 bytes or 83.75 percent">
          <span class="bar-fill bar-fill-muted" style="width: 83.75%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong><code>StaticDDPBucket</code></strong> <span class="bar-sub">(64-byte aligned FP32 pinned slab)</span></span>
          <span class="bar-val bar-val-ok">328,192 B (16.2%)</span>
        </div>
        <div class="bar-track" role="img" aria-label="StaticDDPBucket FP32 pinned gradient bucket: 328,192 bytes or 16.25 percent">
          <span class="bar-fill bar-fill-ok" style="width: 16.25%;"></span>
        </div>
      </div>
      <div class="bar-group bar-group-compact">
        <div class="bar-label-row">
          <span class="bar-name"><strong><code>CUDAGraph</code> Private Pool</strong> <span class="bar-sub">(<code>0</code> loop allocations)</span></span>
          <span class="bar-val bar-val-ok">0 B (0.0%)</span>
        </div>
        <div class="bar-track" role="img" aria-label="Zero bytes of CUDA graph private pool">
          <span class="bar-fill bar-fill-ok" style="width: 0%;"></span>
        </div>
      </div>
    </div>
  </div>
  <p class="bench-footnote">
    <strong>Numerical &amp; cross-rank parity:</strong> <code>1&times; B200</code> (<code>mb=128</code>) reference loss moves <code>5.108008 &rarr; 5.082122</code>. Both <code>2&times; B200</code> backends (<code>nccl</code> and <code>multimem</code>) converge <code>5.108008 &rarr; 5.082125</code> with <strong>bit-exact <code>rank 0 == rank 1</code></strong> weights and <code>max_param_diff = 9.77e-4</code> versus the single-GPU double-batch reference (pure BF16 reduction rounding). On a local RTX 5070 Ti, Showcase 12 <code>--mode local</code> verifies simulated 2-rank parity and single-GPU <code>NoOpDDPGroup</code> capture at <code>0.121 ms/step</code> with <code>0</code> allocs.
  </p>
</div>

Look at those two numbers side by side: **`0.1522 ms/step`** on both dynamic NCCL (`38` nodes) and hardware NVSwitch `multimem` (`36` nodes), **`5.108008 → 5.082125`** loss matching single-GPU double-batch **`5.108008 → 5.082122`**, **bit-exact `rank 0 == rank 1`** weights on every step, and **`0` dynamic allocations** inside a `2,019,460 B` statically accounted slab.

---

## Act 4: From Kernel Engine to Production Surface {#act4-production-surface}

A fast multi-GPU engine only wins adoption when teams can plug it into real workflows without rewriting their stack. Right after landing `TP=2` and static-slab DDP, we shipped three production-facing surfaces — all verified locally on CPU and RTX 5070 Ti at **`$0.00` cloud spend**, and hardened after an independent read-only adversarial audit uncovered **23 findings** (2 critical, 9 high, 8 medium, 4 low), every single one fixed and regression-tested.

### 4.1 Zero-PyTorch OpenAI SSE Server (`sleek serve`)

Most LLM servers pull in PyTorch, FastAPI, uvicorn, Starlette, Pydantic, and tokeniser libraries before handling their first `GET /health`. Sleek's `sleek.models.server` (`python -m sleek serve <model>`, see the [CLI reference](/docs/reference/cli/)) runs purely on Python's standard library on top of `ContinuousBatchEngine`:

- **Dedicated GPU scheduler thread:** Accepts concurrent HTTP requests over thread-safe per-request token queues and feeds them into `ContinuousBatchEngine` (continuous batching, CoW prefix sharing, single-`CUDAGraph` batched decode, W4A16 `nvfp4`/`nf4` weights, and optional `--dual-die` `GreenContext` isolation).
- **Full OpenAI-compatible surface:** `GET /health`, `GET /v1/models`, `GET /metrics` (Prometheus text exposition plus `?format=json`), `POST /v1/completions` (JSON and Server-Sent Events streaming, string or `list[int]` prompts, `echo`, stop-sequence holdback that never leaks partial stop strings, and UTF-8 multi-byte holdback so split emojis never corrupt a chunk), and `POST /v1/chat/completions` (ChatML/Llama3/Jinja templates + `chat.completion.chunk` SSE).
- **Zero-dependency tokeniser (`SimpleJsonTokenizer`):** Parses Hugging Face `tokenizer.json` directly in pure stdlib (ByteLevel and Metaspace BPE, `individual_digits`, merge-less longest-piece matching, `add_special_tokens`, `apply_chat_template`).
- **Hardened HTTP & auth edge:** `Connection: close` on every unread-body error (closing Keep-Alive request-smuggling vectors), bounded `socket_timeout_s = 30.0`, strict ASCII `Content-Length` plus RFC-bounded `Transfer-Encoding: chunked` decoding, case-insensitive constant-time `hmac.compare_digest` Bearer `--api-key` checking, `top_k <= 0xFFFFFFFF`, lone-surrogate / 5,000-digit / out-of-bounds token rejection, and clean scheduler `finally:` failure draining.

```bash
# Serve SmolLM2-135M with NVFP4 W4A16 compression & dual-die SM isolation (zero PyTorch)
SLEEK_DSL_BLOCK=torch python -m sleek serve HuggingFaceTB/SmolLM2-135M \
  --weights-dtype nvfp4 --dual-die --port 8000
```

Verified live on a desktop **RTX 5070 Ti** (`tests/test_serve_openai.py`, `HuggingFaceTB/SmolLM2-135M`, `0` PyTorch):

- **`bf16`:** `warm_start = 3.628 s` (**`0.204 s` warm CUDA**), **`ttft = 0.188 s`**, `decode_graph_replays = 15`, `0` leaked KV blocks, coherent streaming SSE matching non-streaming output character-for-character.
- **`nvfp4` W4A16:** **`3.765×` linear weight compression**, **`ttft = 0.100 s`** (`1.88×` faster TTFT than `bf16`), `decode_graph_replays = 15`, `0` leaked KV blocks.
- **`--dual-die`:** Graceful `single_die_sm_split` on single-die RTX 5070 Ti (`prefill = 32 SMs, decode = 32 SMs`), bit-exact output.

<div class="bench-panel bench-panel-wide" aria-label="sleek serve RTX 5070 Ti SmolLM2-135M metrics and sleek-ptx 15-rule corpus audit results">
  <div class="bench-legend" aria-label="Bar colour legend">
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-ok"></span>Optimised / verified clean (<code>nvfp4</code> &amp; <code>F1 = 1.0000</code>)</span>
    <span class="bench-legend-item"><span class="bench-swatch bench-swatch-muted"></span>Uncompressed <code>bf16</code> baseline</span>
  </div>
  <div class="bench-grid-2">
    <div class="gpu-card">
      <div class="gpu-card-head">
        <div class="gpu-card-title"><code>sleek serve</code> &middot; SmolLM2-135M</div>
        <span class="gpu-card-meta">RTX 5070 Ti (sm_120a) &middot; stdlib HTTP/SSE &middot; $0.00</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Time to First Token (TTFT)</span>
          <span class="mini-pair-gain">1.88&times; faster</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="SmolLM2-135M time to first token: 0.188 seconds in bf16 reduced to 0.100 seconds in nvfp4 W4A16">
          <div class="mini-bar-row"><span class="mini-bar-tag">bf16</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">0.188 s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">nvfp4</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 53.19%;"></span></div><span class="bar-val bar-val-ok">0.100 s</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Linear Weight Footprint</span>
          <span class="mini-pair-gain">3.765&times; smaller</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="SmolLM2-135M linear weight footprint shrunk 3.765x by nvfp4 W4A16">
          <div class="mini-bar-row"><span class="mini-bar-tag">bf16</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">100.0%</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">nvfp4</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 26.56%;"></span></div><span class="bar-val bar-val-ok">26.6%</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Warm Start vs. Warm CUDA Init</span>
          <span class="mini-pair-gain">32+32 SMs &middot; 0 leaked KV</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="Total warm start 3.628 seconds versus 0.204 second warm CUDA init, 32 plus 32 SM split under dual-die flag">
          <div class="mini-bar-row"><span class="mini-bar-tag">Full load</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-base" style="width: 100%;"></span></div><span class="bar-val">3.628 s</span></div>
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">CUDA init</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 5.62%;"></span></div><span class="bar-val bar-val-ok">0.204 s</span></div>
        </div>
      </div>
    </div>
    <div class="gpu-card gpu-card-b200">
      <div class="gpu-card-head">
        <div class="gpu-card-title"><code>sleek-ptx</code> 15-Rule Corpus Audit</div>
        <span class="gpu-card-meta">CPU-only stdlib &middot; 25.8 kernels/s (1.39 MB/s) &middot; $0.00</span>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Clean Corpus (43 PTX + 1 cubin)</span>
          <span class="mini-pair-gain">TN = 44 &middot; FP = 0</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="44 of 44 clean kernels pass with zero false positives">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Specificity</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">100.0% (44/44)</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">Fault Corpus (8 real racy + 17 planted)</span>
          <span class="mini-pair-gain">TP = 25 &middot; FN = 0</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="25 of 25 faulty kernels detected with zero false negatives">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">Recall</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">100.0% (25/25)</span></div>
        </div>
      </div>
      <div class="mini-pair">
        <div class="mini-pair-top">
          <span class="mini-pair-name">OASIS SARIF 2.1.0 &amp; Rule Coverage</span>
          <span class="mini-pair-gain">15/15 rules</span>
        </div>
        <div class="mini-pair-bars" role="img" aria-label="15 of 15 rules covered, 1,153 valid SARIF results, median 11.8 ms per kernel">
          <div class="mini-bar-row"><span class="mini-bar-tag mini-bar-tag-ok">SARIF</span><div class="mini-bar-track"><span class="mini-bar-fill mini-bar-fill-ok" style="width: 100%;"></span></div><span class="bar-val bar-val-ok">1,153 results &middot; 11.8 ms</span></div>
        </div>
      </div>
    </div>
  </div>
</div>

### 4.2 `sleek.torch`: `34/34` `torch.compile(fullgraph=True)` Blackwell Drop-Ins

Teams already running PyTorch training or inference loops do not have to abandon them to use Sleek's Blackwell kernels. While core Layers 0–5 never import `torch`, our strictly opt-in Layer-6 bridge (`python/sleek/torch/`) now wraps every Round 93–95 primitive via `@torch.library.custom_op`, `register_fake`, `_resolve_torch_stream`, and zero-copy {{< term "dlpack" >}}:

- **DeepSeek-V3 & quantised primitives:** `mla_paged_decode` (+ `MLACache` for {{< term "mla" >}}, see our [DeepSeek-V3 block post](/blog/deepseek-v3-block-zero-pytorch-blackwell/)), `quantize_fp8_1x128`, `quantize_fp8_128x128` (2-D and 3-D), `fp8_blockwise_gemm`, `fp8_blockwise_grouped_gemm`, `pack_w4_groupwise`, `w4a16_linear` (`nvfp4` / `nf4`), `tma_reduce_add_rows` (`mutates_args=("dst",)`, see our [TMA reduce-store study](/blog/blackwell-splitk-tma-reduce-store/)), and FP8 (`E4M3`) `sleek.torch.attention` (carrying our `E-ATTN-CAUSAL-SCALE-LEAK` guard and `bf16_diagonal_band=True`).
- **Loud, safe autograd boundaries:** `tma_reduce_add_rows` refuses autograd explicitly across the Python wrapper, `register_fake`, and the `Autograd` dispatch kernel so it can never silently drop gradients or mutate a leaf tensor. All nine forward-only ops install actionable `register_autograd` error hooks and enforce strict `precision="bf16"`, mixed-dtype, positive-dimension, same-CUDA-device, and 0-D scale-leak validation.
- **Live RTX 5070 Ti verification (`tests/test_torch_primitives_r97.py`):** **34/34 passed** across numerical parity, **`torch.compile(fullgraph=True)`** (zero graph breaks), and **`torch.cuda.CUDAGraph`** replay.

### 4.3 Reusable `.github/actions/sleek-ptx-check` & the `F1 = 1.0000` Corpus Audit

{{< primer tone="clay" label="Concept · Why static PTX verification needs a confusion matrix, not just unit tests" >}}
A linter that catches contrived bugs on ten-line synthetic snippets is easy to write — and infuriating in CI if it floods real {{< term "tcgen05" >}} and {{< term "tma" >}} kernels with false alarms. The only honest way to judge a static GPU verifier is an empirical **confusion matrix** across real production kernels (measuring false positives on clean code) paired with real racy kernels and planted rule violations (measuring false negatives), plus explicit separation between hard `error` findings and `--strict` `advice` diagnostics.
{{< /primer >}}

We packaged `sleek-ptx` into a drop-in composite GitHub Action (`.github/actions/sleek-ptx-check/action.yml`) that runs `sleek-ptx check --sarif`, uploads OASIS SARIF 2.1.0 annotations to GitHub Code Scanning on `(success() || failure())`, normalises URIs relative to `$GITHUB_WORKSPACE`, hardens `::error::` command escaping, and writes clean Markdown tables to `$GITHUB_STEP_SUMMARY`:

```yaml
- name: Verify Blackwell PTX & zero stack spills
  uses: ologan/sleek/.github/actions/sleek-ptx-check@main
  with:
    files: "build/**/*.ptx build/**/*.cubin"
    max-stack: "0"
    upload-sarif: "true"
```

To prove the verifier holds up outside synthetic unit tests, we added a reproducible zero-GPU, zero-PyTorch benchmark (`scripts/run_ptx_corpus_audit.py` → `results/benchmarks/ptx_corpus_audit.json`, `sleek-ptx 0.1.4`, `ptxas 13.5` + `cuobjdump 13.5`) covering all 15 rules in the [Blackwell PTX Rule Book](/docs/ptx-rules/):

| Corpus Audit Metric (`results/benchmarks/ptx_corpus_audit.json`) | Verified Result | Details |
|---|---:|---|
| **Rule Coverage** | **`15 / 15`** | `SLK-FENCE-001..004`, `SLK-COUNT-001..002`, `SLK-TCGEN05-001..006`, `SLK-PDL-001..002`, `SLK-SPILL-001` (`spill_binary_verified = True`) |
| **Clean Corpus (`TN` / `FP`)** | **`44` / `0`** | `43/43` unique PTX bodies (`2.31 MiB`: `23` async-checked, `20` sync-vacuous, `2` active PDL controls) + `1` zero-stack cubin |
| **Fault Corpus (`TP` / `FN`)** | **`25` / `0`** | `8` real racy kernels + `17` planted faults spanning all 15 rules |
| **Precision / Recall / F1** | **`1.0000`** | `Precision = 1.0000`, `Recall = 1.0000`, `F1 = 1.0000`; `ci` vs. `--strict` advice separation **PASS** (`4/4`) |
| **SARIF 2.1.0 & CPU Throughput** | **`25.8 kernels/s`** | Valid OASIS SARIF 2.1.0 (`1,153` results, all `15` rules); **`1.39 MB/s`**, `11.8 ms` median/kernel, `$0.00` GPU |

---

## Act 5: Honest Trade-Offs, Exact Modal Spend Receipt & `$0.00` Reproduction {#act5-tradeoffs-and-receipt}

Shipping a clean stack means being explicit about where each boundary sits today:

1. **Where `TP=2` wins (and where it does not):** On a small `4`-layer `h=1024` model, `TP=2` (`419.66–435.72 µs`) sits slightly above `TP=1` (`348.77 µs`) because eight cross-GPU collectives per step cost more than halving tiny projections. Tensor parallelism pays back once model weights saturate single-card VRAM or HBM bandwidth (`7B–70B+`), and for bulk `≥ 256 KB` collectives dynamic `dlopen("libnccl.so.2")` continues to beat `multimem` on sustained bandwidth.
2. **Static-slab DDP vs. dynamic hook overlap:** `StaticDDPBucket` deliberately trades per-layer asynchronous backward-hook overlap for **one single `CUDAGraph`**, `0 B` private graph pools, and deterministic static VRAM accounting. With `micro_steps > 1`, communication runs once per optimiser step inside `apply_graph` with combined `1 / (micro_steps * world_size)` scaling.
3. **`sleek serve` scope:** Python's stdlib `http.server` makes `sleek serve` trivial to embed on workstations, CI runners, and single-node Blackwell boxes with zero ASGI or PyTorch dependencies. For public internet TLS termination and multi-replica routing, place nginx or Envoy in front of it.
4. **Static PTX checks vs. silicon truth:** `sleek-ptx` eliminates an entire class of Blackwell race conditions and register spills on CPU in `11.8 ms/kernel`, but static verification complements — rather than replaces — numerical hardware checks and {{< term "schema-3" >}} receipts (published on [/benchmarks/](/benchmarks/)).

### Exact Cloud Spend Receipt (`LEDGER_SM100.md`)

Every B200 cubin was precompiled locally on CPU (`$0.00`, `0 B` spills verified) and dispatched offline (`SLEEK_PTX_OFFLINE=1`, `SLEEK_DSL_BLOCK=torch`) to Modal:

| Run / Verification Scope | Target Hardware | Wall Time | Rate | Est. Cost | What Was Verified |
|---|---|---:|---:|---:|---|
| `R94-2xb200:tp-serving-and-ddp` (green) | `2× NVIDIA B200` (NVLink 5) | `36.82 s` (`11.82 s` worker) | `$0.0042/s` | **`$0.1546`** | `MulticastRank` IPC (`30.04 µs`), `TP=2` serving (`64/64` parity), static-slab DDP (`0.1522 ms/step`, bit-exact) |
| `R94-2xb200:tp-serving-and-ddp` (diagnostic) | `2× NVIDIA B200` (NVLink 5) | `47.34 s` | `$0.0042/s` | `$0.1988` | Preceding overnight diagnostic run before the green receipt |
| **Overnight `2× B200` Subtotal** | **`2× NVIDIA B200`** | **`84.16 s`** | — | **`$0.3534`** | **Air-gapped offline cubins · `0` PyTorch imports · `0` deadlocks** |
| **Production Surface (`sleek serve`, `sleek.torch`, CI audit)** | **Local CPU + RTX 5070 Ti** | — | `$0.0000/s` | **`$0.00`** | `872` CPU pytest, `34/34` `sleek.torch`, `2/2` `SmolLM2-135M`, `43/43` Rust tests, `F1 = 1.0000` corpus audit |

### Reproduce Locally (`$0.00`)

Every workflow in this post runs locally on a single Blackwell card (or pure CPU for the PTX corpus audit) with PyTorch explicitly blocked:

```bash
# 1. Multi-GPU Blackwell showcase (local 1-GPU/CPU parity + CUDAGraph mode)
SLEEK_DSL_BLOCK=torch python showcases/12-multi-gpu-blackwell/run.py --mode local

# Or on a >= 2 Blackwell GPU node (spawns one process per GPU):
SLEEK_DSL_BLOCK=torch python showcases/12-multi-gpu-blackwell/run.py --mode multi-gpu --world-size 2 --steps 10

# 2. Launch the pure-stdlib OpenAI SSE server on RTX 5070 Ti (SmolLM2-135M in NVFP4)
SLEEK_DSL_BLOCK=torch python -m sleek serve HuggingFaceTB/SmolLM2-135M --weights-dtype nvfp4 --dual-die --port 8000

# 3. Run the zero-GPU 15-rule sleek-ptx corpus audit (TN=44, FP=0, TP=25, FN=0, F1=1.0000)
SLEEK_DSL_BLOCK=torch python scripts/run_ptx_corpus_audit.py --check
```
