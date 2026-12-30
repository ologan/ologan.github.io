---
title: "Embeddings, Reranking & Encoders"
navTitle: "Embeddings & Reranking"
description: "Zero-PyTorch Blackwell text embeddings (TextEmbeddingModel), cross-encoder reranking (CrossEncoderReranker), bidirectional BERT/RoBERTa/XLM-RoBERTa encoders, last-token-only prefill, and exact CPU VRAM planning."
url: "/docs/guides/embeddings-and-reranking/"
group: "systems"
weight: 31
---

<div class="zone-row">{{< zone "cpu" "CPU VRAM planning ($0.00)" >}} {{< zone "gpu" "Local RTX 50 (sm_120a)" >}} {{< zone "remote" "B200 / B300 (sm_100f / sm_103f)" >}}</div>

Run dense text embeddings, yes/no cross-encoder reranking, and ultra-compact bidirectional `bert`, `roberta`, and
`xlm-roberta` encoders directly on
NVIDIA Blackwell GPUs with **zero PyTorch**, **zero `transformers`**, **zero `KVCache`**, and **zero full-vocabulary
logits allocation**. Both causal backbones and bidirectional encoders share one high-level entry point
(**`TextEmbeddingModel`**) alongside **`CrossEncoderReranker`**, pre-allocated static workspaces, and exact offline
CPU VRAM planning.

## 1. Verified Blackwell footprints &amp; latencies

Measured live on an NVIDIA GeForce RTX 5070 Ti (`sm_120a`, `BF16`, `SLEEK_DSL_BLOCK=torch`). Static CPU
`sleek.memory.planning` matches live `sleek.cuda.memory_allocated()` to **`0.00 MiB`**, and all 10 embedding/encoder
kernels compile with **`0 B` stack spills** (`27–42` registers, `sleek-ptx` `0` errors / `0` warnings) across
`sm_120a`, `sm_100f`, and `sm_103f`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Checkpoint &amp; Backbone</th>
      <th class="num">Live VRAM<br><span class="th-unit">RTX 5070 Ti</span></th>
      <th class="num"><code>B=1</code> Graph<br><span class="th-unit">median</span></th>
      <th class="num">HF Parity<br><span class="th-unit">vs. transformers</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>Qwen/Qwen3-Embedding-0.6B</code><br><span class="cmp-note">qwen3 · 28L · H=1024, D=128 · last_token · bare "" prefix · no lm_head</span></td>
      <td class="num nowrap"><strong>1,225.90 MiB</strong><br><span class="cmp-note">2,048 tok · 0 B KV/logits</span></td>
      <td class="num nowrap"><strong>1.80–1.84 ms</strong><br><span class="cmp-note">short query</span></td>
      <td class="num nowrap"><strong>cos 0.9998</strong><br><span class="cmp-note">B=1, varlen, MRL 256/512/1024</span></td>
    </tr>
    <tr>
      <td><code>Qwen/Qwen3-Reranker-0.6B</code><br><span class="cmp-note">qwen3 · 28L · H=1024 · "model." prefix · 4 KiB 2-row head</span></td>
      <td class="num nowrap"><strong>1,225.91 MiB</strong><br><span class="cmp-note">2,048 tok · 0 B KV<br>4 KiB head</span></td>
      <td class="num nowrap"><strong>2.625 ms</strong><br><span class="cmp-note">T=85, bucket 128</span></td>
      <td class="num nowrap"><strong>logit corr 0.999997</strong><br><span class="cmp-note">max|Δp| = 0.0013 varlen</span></td>
    </tr>
    <tr>
      <td><code>BAAI/bge-small-en-v1.5</code><br><span class="cmp-note">bert · 12L · H=384, D=32 · cls · bare "" prefix · F32 → BF16</span></td>
      <td class="num nowrap"><strong>83.02 MiB</strong><br><span class="cmp-note">2,048 tok<br>70.52–70.62 MiB @ 512</span></td>
      <td class="num nowrap"><strong>0.46–0.58 ms</strong><br><span class="cmp-note">T=7..19</span></td>
      <td class="num nowrap"><strong>cos 0.999953</strong><br><span class="cmp-note">varlen == graph (1.000000)</span></td>
    </tr>
  </tbody>
</table>
</div>

### Measured `{{< fact "v_version" >}}` throughput on RTX 5090 (`575 W`) {#rtx5090-throughput}

Measured on a stock **`575 W` NVIDIA GeForce RTX 5090** (`sm_120a`, `170` SMs, `96 MiB` L2, `CUDA 13.4`, `sleek {{< fact "version" >}}`,
`SLEEK_DSL_BLOCK=torch`, `0` PyTorch loaded; `results/benchmarks/v{{< fact "version" >}}_embeddings_rtx5090.json`). GPU latencies use
`cuda_graph_replay` with CUDA events; `Qwen3-Reranker-0.6B` also reports end-to-end `score_pairs()` wall-clock
throughput (tokenisation, ChatML templating, and H2D/D2H). Short-query `B=1` end-to-end wall latency is **`0.353 ms`**
for `bge-small-en-v1.5` and **`1.186 ms`** for `Qwen3-Embedding-0.6B`:

<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Checkpoint &amp; Weights</th>
      <th class="num">Batch · Len<br><span class="th-unit">(dim)</span></th>
      <th class="num">GPU Replay<br><span class="th-unit">(ms median)</span></th>
      <th class="num">Throughput<br><span class="th-unit">(docs or pairs/s)</span></th>
      <th class="num">E2E / Token Rate<br><span class="th-unit">(wall or tok/s)</span></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>BAAI/bge-small-en-v1.5</code><br><span class="cmp-note">63.4 MiB weights · 330.99 MiB alloc (32,768 tok WS)</span></td>
      <td class="num nowrap"><code>B=1 · L=128</code><br><span class="cmp-note"><code>B=8 / B=32 / B=64</code></span></td>
      <td class="num nowrap"><strong>0.842</strong><br><span class="cmp-note">3.25 / 12.01 / 23.98</span></td>
      <td class="num cell-good-2 nowrap"><strong>1,188</strong><br><span class="cmp-note">2,464 / 2,664 / <strong>2,669</strong> docs/s</span></td>
      <td class="num nowrap">152.0k tok/s<br><span class="cmp-note">315.4k / 340.9k / <strong>341.6k</strong></span></td>
    </tr>
    <tr>
      <td><code>Qwen/Qwen3-Embedding-0.6B</code><br><span class="cmp-note">1,136.4 MiB (1.11 GiB) · 1,759.11 MiB alloc · 0 B KV</span></td>
      <td class="num nowrap"><code>B=1 · L=128</code><br><span class="cmp-note"><code>B=8 / B=32 (dim=256)</code></span></td>
      <td class="num nowrap"><strong>1.626</strong><br><span class="cmp-note">6.70 / 21.83</span></td>
      <td class="num cell-good-2 nowrap"><strong>615</strong><br><span class="cmp-note">1,195 / <strong>1,466</strong> docs/s</span></td>
      <td class="num nowrap">78.7k tok/s<br><span class="cmp-note">152.9k / <strong>187.6k</strong></span></td>
    </tr>
    <tr>
      <td><code>Qwen/Qwen3-Reranker-0.6B</code><br><span class="cmp-note">1,136.4 MiB (1.11 GiB) · 1,759.30 MiB alloc · 4 KiB head</span></td>
      <td class="num nowrap"><code>B=1 · T=160</code><br><span class="cmp-note"><code>B=16 / B=64</code></span></td>
      <td class="num nowrap"><strong>1.96</strong><br><span class="cmp-note">13.80 / 55.29</span></td>
      <td class="num cell-good-2 nowrap"><strong>510</strong><br><span class="cmp-note"><strong>1,160</strong> / <strong>1,158</strong> pairs/s</span></td>
      <td class="num nowrap">2.63 ms · <strong>381</strong> E2E<br><span class="cmp-note">19.78 ms (809) / 59.12 ms (<strong>1,083</strong>)</span></td>
    </tr>
  </tbody>
</table>
</div>

<details>
<summary>Full RTX 5090 (575 W) sweep: <code>L=512</code>, <code>dim=1024</code> &amp; sanity checks</summary>
<div class="table-wrap">
<table class="data-table">
  <thead>
    <tr>
      <th>Checkpoint</th>
      <th class="num">Config</th>
      <th class="num">GPU Replay<br><span class="th-unit">(ms)</span></th>
      <th class="num">Docs / s</th>
      <th class="num">Tok / s</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>bge-small-en-v1.5</code></td>
      <td class="num nowrap"><code>B=1 / 8 / 32 / 64 · L=512</code></td>
      <td class="num nowrap">4.02 / 25.15 / 98.63 / 209.19</td>
      <td class="num nowrap">248.7 / 318.1 / 324.5 / 305.9</td>
      <td class="num nowrap">127.3k / 162.9k / 166.1k / 156.6k</td>
    </tr>
    <tr>
      <td><code>Qwen3-Embedding-0.6B</code></td>
      <td class="num nowrap"><code>B=1 / 8 / 32 · L=128 · dim=1024</code></td>
      <td class="num nowrap">1.626 / 6.70 / 22.01</td>
      <td class="num nowrap">615.2 / 1,194.1 / 1,453.8</td>
      <td class="num nowrap">78.7k / 152.8k / 186.1k</td>
    </tr>
    <tr>
      <td><code>Qwen3-Embedding-0.6B</code></td>
      <td class="num nowrap"><code>B=1 / 8 / 32 · L=512 · dim=1024</code></td>
      <td class="num nowrap">3.99 / 23.49 / 93.65</td>
      <td class="num nowrap">250.5 / 340.5 / 341.7</td>
      <td class="num nowrap">128.3k / 174.3k / 174.9k</td>
    </tr>
    <tr>
      <td><code>Qwen3-Embedding-0.6B</code></td>
      <td class="num nowrap"><code>B=1 / 8 / 32 · L=512 · dim=256</code></td>
      <td class="num nowrap">3.97 / 23.32 / 94.15</td>
      <td class="num nowrap">251.9 / 343.0 / 339.9</td>
      <td class="num nowrap">129.0k / 175.6k / 174.0k</td>
    </tr>
    <tr>
      <td><code>Qwen3-Reranker-0.6B</code></td>
      <td class="num nowrap"><code>B=1 / 16 / 64 · T=160</code> (token rate)</td>
      <td class="num nowrap">1.96 / 13.80 / 55.29</td>
      <td class="num nowrap">510.3 / 1,159.5 / 1,157.6 pairs/s</td>
      <td class="num nowrap">81.6k / 185.5k / 185.2k</td>
    </tr>
  </tbody>
</table>
</div>
<p class="cmp-note">Sanity checks on RTX 5090: <code>bge-small-en-v1.5</code> <code>b1_graph_vs_varlen_min_cos = 1.0</code>; <code>Qwen3-Embedding-0.6B</code> <code>0.999848</code> (<code>mrl_256 = 1.0</code>); <code>Qwen3-Reranker-0.6B</code> <code>rel_prob = 0.9971</code> vs. <code>irrel_prob = 0.0</code>. All outputs finite; embedding outputs have unit L2 norm (<code>1.0</code>).</p>
</details>

## 2. Unified `TextEmbeddingModel` (Causal &amp; Bidirectional Encoders)

<div class="zone-row">{{< zone "gpu" "Local GPU · Zero PyTorch" >}}</div>

`TextEmbeddingModel.from_pretrained(...)` inspects `config.json`, `safetensors` headers, and `1_Pooling/config.json`
automatically:

- **Automatic backbone &amp; prefix detection:** Dispatches causal decoder backbones (`qwen3`, `qwen2`, `llama`,
  `mistral`, `smollm3`, `llama4_text`) onto a 9-op fused causal loop with `include_lm_head=False`, and bidirectional
  encoders (`bert`, `roberta`, `xlm-roberta`) onto `BidirectionalEncoder`. Auto-detects `"model."`, `"bert."`,
  `"roberta."`, or bare `""` safetensors weight prefixes and selects default pooling (`"last_token"`, `"mean"`, or
  `"cls"`) from `1_Pooling/config.json`.
- **Two zero-waste execution paths:** Online `B=1` queries replay through bucketed uploaded `CUDAGraph`s
  (`graph_buckets=(8, 16, 32, 64, 128, 256)`, `0 B` extra VRAM); `B>1` corpus batches pack into variable-length
  FlashAttention (with zero pad leakage) automatically.
- **Zero-copy GPU retrieval handoff:** Pass `return_device=True` and `dtype="bfloat16"` (or `"float32"`), plus an
  optional caller-owned `out=`, to feed embeddings straight into `linear_bf16` and `sleek.ops.algorithms.batched_topk`
  without a host round-trip.

```python
import sleek
from sleek import ops
from sleek.models import TextEmbeddingModel
from sleek.models.layers import linear_bf16

# Works identically for causal (Qwen3-Embedding-0.6B) or BERT (bge-small-en-v1.5)
emb = TextEmbeddingModel.from_pretrained(
    "Qwen/Qwen3-Embedding-0.6B",       # or "BAAI/bge-small-en-v1.5"
    device="cuda",
    local_files_only=True,
    max_tokens=2048,                   # raise to 8192 for >2K single docs
    use_graph=True,                    # B=1 bucketed uploaded CUDAGraph
)

# 1. Online B=1 query: instruction + Matryoshka [:512] + zero-copy GPU BF16
q_gpu = emb.encode(
    "What did we decide about the database schema?",
    instruction="Given a retrieval query, retrieve relevant engineering notes",
    dim=512,                           # truncated BEFORE FP32 L2-norm
    return_device=True,                # fresh GPU sleek.Tensor [1, 512]
    dtype="bfloat16",                  # "float32" (default) or "bfloat16"
)

# 2. Offline B>1 batch: packed variable-length FlashAttention (zero pad tokens)
docs_gpu = emb.encode(
    [
        "Migrated primary ledger to Postgres 17.",
        "RTX 5070 Ti shared test budget is 15 GiB.",
    ],
    dim=512,
    return_device=True,
    dtype="bfloat16",
)

# 3. Zero-copy GPU cosine Top-K retrieval (zero host round-trip)
scores = ops.cast(linear_bf16(q_gpu, docs_gpu), sleek.float32)  # [1, N] FP32
top_vals, top_idx = ops.algorithms.batched_topk(scores, k=1, indices=True)
```

- **Uniform 2-D shapes &amp; Matryoshka ordering:** Single strings always return `[1, D]` (and empty `[]` returns
  `(0, D)`) so downstream 2-D GEMM and `batched_topk` need no shape branching. When `dim=` is set, `[:dim]` slicing
  runs **before** FP32 L2 normalisation (`eps=1e-12`). Note that the Python API uses `dim=`, whereas the OpenAI-compatible
  HTTP JSON endpoint [`POST /v1/embeddings`](/docs/guides/serving-and-dist/#openai-compatible-embeddings) uses
  `dimensions`.
- **Instructions, EOS &amp; `[SEP]` preservation:** Causal backbones format `instruction=` as
  `Instruct: {instruction}\nQuery:{text}` and preserve/append `eos_token_id` under `pooling="last_token"` on
  raw-string truncation (so EOS is never clipped); pre-tokenised `Sequence[Sequence[int]]` inputs are never mutated
  unless `add_eos=True`. Bidirectional encoders (`bert`, `roberta`, `xlm-roberta`) prepend `instruction` and preserve
  trailing `[SEP]` / `</s>` on truncation.
- **Buffer lifetime &amp; `out=`:** `return_device=True` with `out=None` allocates a fresh contiguous GPU tensor so
  repeated `encode()` calls never overwrite prior outputs. Passing caller-owned `out=` writes in place after
  verifying zero overlap with every workspace buffer and model weight arena.

## 3. `CrossEncoderReranker` &amp; `CausalLM.prefill(..., last_token_only=True)`

<div class="zone-row">{{< zone "gpu" "Cross-encoder scoring · 4 KiB head" >}}</div>

`CrossEncoderReranker` pairs a backbone-only `TextEmbeddingModel` (`0 B` `KVCache`, `0 B` full logits) with
`load_lm_head_rows(...)`, extracting **only** the two `[no_token_id, yes_token_id]` classification rows (`4 KiB` BF16
at `H=1024`). It applies the official `Qwen3-Reranker` ChatML/`<think>` template and truncates only the middle body so
both prefix and suffix remain intact:

```python
from sleek.models import CrossEncoderReranker

reranker = CrossEncoderReranker.from_pretrained(
    "Qwen/Qwen3-Reranker-0.6B",
    device="cuda",
    local_files_only=True,
    max_tokens=2048,
)

query = "What is the capital of France?"
docs = [
    "Gravity accelerates objects at 9.8 m/s^2.",
    "Paris is the capital of France.",
]
probs = reranker.score(query, docs)                  # float32[2] probabilities
pair_probs = reranker.score_pairs([(query, d) for d in docs])
ranked = reranker.rerank(query, docs, top_k=1)       # [(1, 0.997...)]
```

### Last-token-only prefill for full `CausalLM`

When running custom causal scoring or generation prefill through full `CausalLM`, pass `last_token_only=True` to
`InferenceWorkspace.allocate(...)` and `lm.prefill(...)`. Instead of materialising `BF16[max_prefill, vocab_size]`
logits, Sleek allocates `BF16[1, vocab_size]` and projects only `h[T - 1]` through `lm_head` &mdash; saving
**`2.31 GiB`** at `8192 × 151,669`:

```python
import sleek
from sleek.models import (
    CausalLM,
    InferenceWorkspace,
    TransformerConfig,
    Weights,
    resolve_hf_model,
)

model_dir = resolve_hf_model("Qwen/Qwen3-Reranker-0.6B", local_files_only=True)
cfg = TransformerConfig.from_hf_json(model_dir)

# CPU budget check: BF16[1, vocab_size] instead of [8192, vocab_size] (-2.31 GiB)
with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan:
    ws_plan = InferenceWorkspace.allocate(
        cfg, max_seq=8192, max_prefill=8192, last_token_only=True
    )
assert tuple(ws_plan.logits.shape) == (1, cfg.vocab_size)

# Live GPU prefill projecting only the final prompt token
weights = Weights.from_safetensors(cfg, model_dir, device="cuda")
ws = InferenceWorkspace.allocate(
    cfg, max_seq=256, max_prefill=256, last_token_only=True, device="cuda"
)
lm = CausalLM(cfg, weights)
logits = lm.prefill([151644, 872, 198, 9707], ws, last_token_only=True)  # [1, V]
```

## 4. Static CPU VRAM planning (`sleek.memory.planning`) {#static-cpu-vram-planning}

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 (no GPU required)" >}}</div>

Both `EmbeddingWorkspace` and `EncoderWorkspace` implement the L1 `sleek.memory.Workspace` protocol (`spec()`, `bind()`,
`vram_bytes`, `explain()`). Combine `Weights.allocate_empty(..., include_lm_head=False)` and
`EncoderWeights.allocate_empty(...)` inside `sleek.memory.planning(...)` to verify exact co-resident VRAM budgets on
any CPU before touching a GPU (`0.00 MiB` delta vs. live RTX 5070 Ti `sleek.cuda.memory_allocated()`):

```python
import sleek
from sleek.models import (
    EmbeddingWorkspace,
    EncoderConfig,
    EncoderWeights,
    EncoderWorkspace,
    TransformerConfig,
    Weights,
)

# 100% offline on CPU (zero CUDA initialisation)
with sleek.memory.planning(sleek.memory.preset("rtx5070ti")) as plan:
    # cached HF repo ID or local config.json
    qcfg = TransformerConfig.from_hf_json("Qwen/Qwen3-Embedding-0.6B")
    qw = Weights.allocate_empty(qcfg, include_lm_head=False, device="cuda")
    qws = EmbeddingWorkspace.allocate(
        qcfg, max_tokens=2048, max_seq=2048, max_batch=64, device="cuda"
    )

    # cached HF repo ID or local config.json
    bcfg = EncoderConfig.from_json("BAAI/bge-small-en-v1.5")
    bw = EncoderWeights.allocate_empty(bcfg, device="cuda")
    bws = EncoderWorkspace.allocate(
        bcfg, max_tokens=512, max_batch=32, device="cuda"
    )

info = plan.summary()
assert info["fits"] and not sleek.cuda.is_initialized()
print(f"Combined peak VRAM: {plan.peak_bytes / (1024 ** 2):.2f} MiB")  # 1296.45
```

## 5. Hygiene, offline AOT, capture safety &amp; tokenisers

- **Zero-PyTorch &amp; offline AOT verified:** Every model, workspace, and kernel runs cleanly under
  `SLEEK_DSL_BLOCK=torch` and `SLEEK_AOT_OFFLINE=1` with `0 B` local-memory stack spills across `sm_120a`, `sm_100f`,
  and `sm_103f`.
- **Cross-stream &amp; external `CUDAGraph` safety:** Cross-stream asynchronous `encode()` calls synchronise
  automatically via workspace completion events. To capture `encode()` inside an external `with sleek.cuda.graph(...)`
  block, warm up the exact single-chunk call eagerly first (`use_graph=False`), pass `return_device=True` and an
  explicit `out=` buffer, and keep all calls on the capture stream; otherwise Sleek fails closed with
  `sleek.CaptureError` (and emits zero `cuEventQuery` calls during capture).
- **Optional Rust `tokenizers` &amp; zero-dependency fallback:** Install `pip install "ologan-sleek[tokenizer]"`
  (`tokenizers>=0.20,<2`) for Hugging Face's Rust `tokenizers` backend, supported transparently across both `0.x` and
  `1.0+` (`CompiledTokenizer`, including tuple pair encoding). When absent, Sleek falls back automatically to
  pure-stdlib `SimpleJsonTokenizer` (BPE, WordPiece, `TemplateProcessing`, `BertProcessing`, and `RobertaProcessing`
  with pair encoding, verified to `0` token-ID differences against Rust `tokenizers` across `Qwen3-Embedding-0.6B`,
  `Qwen3-Reranker-0.6B`, and `BAAI/bge-small-en-v1.5`).

<details>
<summary>Supported backbones, kernels &amp; direct <code>BidirectionalEncoder</code> details</summary>

- **Causal backbones (`TransformerConfig`):** `qwen3` (learned QK RMSNorm &amp; explicit `head_dim`), `qwen2` (QKV
  biases), `llama`, `mistral` (sliding window), `smollm3` (NoPE layers), and `llama4_text` (interleaved RoPE &amp;
  parameter-free QK L2 norm).
- **Bidirectional encoders (`EncoderConfig` &amp; `BidirectionalEncoder`):** Supports `bert`, `roberta`, and
  `xlm-roberta` encoders with absolute position embeddings (automatically applying Hugging Face's `pad_token_id + 1`
  `position_id_offset` for `roberta` and `xlm-roberta`, and `0` for `bert`, exposing the usable capacity via
  `EncoderConfig.max_sequence_length`), token-type embeddings, post-norm `LayerNorm` (including legacy
  `.gamma`/`.beta` checkpoint keys), and `GELU` FFNs. `EncoderWeights` auto-detects `"bert."`, `"roberta."`, or bare
  `""` prefixes and packs `query`/`key`/`value` weights and biases into contiguous `qkv_proj [3*H, H]` and
  `qkv_bias [3*H]` inside a single `BF16` `Arena` (casting `F32` safetensors checkpoints cleanly on load and ignoring
  `position_ids` / `pooler.*` / `cls.*` / `lm_head.*`). Call `BidirectionalEncoder(cfg, weights, workspace)` directly
  if you want lower-level `encode_token_ids(...)` control without `TextEmbeddingModel`.
- **Zero-spill kernel suite:** 10 Blackwell CuTe DSL and declarative `@kernel` primitives &mdash;
  `qkv_qknorm_rope_varlen`, `swiglu_packed`, `pool_slice_l2norm` (`float32` and `bfloat16`), `varlen_gqa_attn`,
  `encoder_embed_layernorm`, plus residual/bias `LayerNorm` and `GELU` kernels &mdash; all verified at `0 B` spills
  across `sm_120a`, `sm_100f`, and `sm_103f`.

</details>

See [Serving &amp; Multi-GPU](/docs/guides/serving-and-dist/) for `sleek serve` and NVLink 5 `TP=2` / DDP, or
[The runtime](/docs/runtime/#memory-plans) for arenas, streams, and `sleek.memory` plans.
