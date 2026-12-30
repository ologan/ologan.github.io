---
title: "Serving & Multi-GPU"
navTitle: "Serving & Multi-GPU"
description: "Pure-stdlib OpenAI HTTP/SSE serving (sleek serve / sleek.models.serve) with PagedKVCache and continuous batching, plus NVLink 5 sleek.dist for TP=2 serving and Static-Slab DDP."
url: "/docs/guides/serving-and-dist/"
group: "systems"
weight: 30
---

<div class="zone-row">{{< zone "gpu" "Single GPU: sleek serve" >}} {{< zone "remote" "2× B200 NVLink 5: TP=2 & DDP" >}}</div>

Sleek serves Hugging Face models and scales across NVLink 5 Blackwell GPUs without PyTorch, FastAPI, or static `libnccl` link bloat. Serving lives in **`sleek.models.serve`** (and the `sleek serve` CLI), whilst multi-GPU collectives and hardware NVSwitch multicast live in **`sleek.dist`**.

## 1. OpenAI HTTP/SSE server (`sleek serve`)

Start a local OpenAI-compatible server directly from a Hugging Face checkpoint with continuous batching, copy-on-write SHA-256 `PagedKVCache` prefix sharing, single-`CUDAGraph` decode, and optional W4A16 (`nvfp4`/`nf4`) weight compression or dual-die `GreenContext` prefill/decode isolation:

```bash
# Serve SmolLM2-135M with NVFP4 weight compression (3.76x smaller weights, zero PyTorch / zero FastAPI)
sleek serve HuggingFaceTB/SmolLM2-135M --weights-dtype nvfp4 --host 127.0.0.1 --port 8000

# Optional dual-die CUDA 13.5 GreenContext isolation + Bearer authentication
sleek serve HuggingFaceTB/SmolLM2-135M --dual-die --api-key "$MY_SECRET"
```

Endpoints exposed out of the box: `GET /health`, `GET /v1/models`, `GET /metrics` (Prometheus or `?format=json`), `POST /v1/completions`, `POST /v1/chat/completions` (UTF-8 and non-leaking stop-sequence SSE streaming), and `POST /v1/embeddings` (when an `embedding_model` is configured).

From Python, configure and embed the engine directly via `sleek.models.serve`:

```python
from sleek.models.serve import create_server_from_pretrained

server, info = create_server_from_pretrained(
    "HuggingFaceTB/SmolLM2-135M",
    host="127.0.0.1",
    port=8000,
    weights_dtype="nvfp4",
)
```

<div class="callout">
  <p><strong>Last-token prefill &amp; native embeddings / reranking:</strong> When calling <code>CausalLM.prefill(..., last_token_only=True)</code> with <code>InferenceWorkspace.allocate(..., last_token_only=True)</code>, Sleek allocates only <code>BF16[1, vocab_size]</code> logits (saving <strong>2.31 GiB</strong> at <code>8192 × 151,669</code>). For dedicated zero-<code>KVCache</code> text embeddings (<code>TextEmbeddingModel</code>), cross-encoder reranking (<code>CrossEncoderReranker</code>), and bidirectional <code>bert</code>, <code>roberta</code>, and <code>xlm-roberta</code> encoders, see <a href="/docs/guides/embeddings-and-reranking/">Embeddings, Reranking &amp; Encoders</a>.</p>
</div>

### OpenAI-compatible embeddings (`POST /v1/embeddings`) {#openai-compatible-embeddings}

Serve embeddings standalone (embeddings-only, `engine=None`) via `SleekServingServer.from_embedding_model(...)` or co-served alongside a continuous-batching `engine` by passing `embedding_model=` (and optional `embedding_model_id=`) to `SleekServingServer(...)`:

```python
from sleek.models import TextEmbeddingModel
from sleek.models.serve import ServerConfig, SleekServingServer

emb = TextEmbeddingModel.from_pretrained("BAAI/bge-small-en-v1.5", device="cuda")
cfg = ServerConfig(host="127.0.0.1", port=8000, model_id="bge-small", max_embedding_batch=2048)
server = SleekServingServer.from_embedding_model(emb, config=cfg)
```

- **Request fields:** `input` accepts a non-empty string, a list of strings, a single list of integer token IDs, or a list of token-ID lists (mixed types are rejected with HTTP `400`). Optional Matryoshka `dimensions` (positive integer `<= hidden_size`; maps to `dim=` on `TextEmbeddingModel.encode(...)`) and `encoding_format` (`"float"` default, or `"base64"` little-endian IEEE 754 `float32`).
- **Batch limit:** Bounded by `ServerConfig.max_embedding_batch` (default `2048`).
- **Thread safety:** Embedding requests are serialised onto the dedicated `sleek-gpu-scheduler` thread alongside continuous batching, avoiding concurrent CUDA context/stream access from HTTP worker threads.

## 2. NVLink 5 `multimem` &amp; dynamic NCCL (`sleek.dist`)

`sleek.dist` inspects node topology without static `libcuda` or `libnccl` linkage (`ProcessGroup` loads `libnccl.so.2` via `dlopen` with `RTLD_LOCAL`) and provides both NCCL collectives and hardware NVSwitch `multimem` reductions that replay inside `CUDAGraph`:

```python
import sleek

topo = sleek.dist.topology_info()
print("GPUs:", topo.device_count, "NCCL:", sleek.dist.nccl_available(), "Multicast:", sleek.dist.multicast_supported())
```

- **Cross-process NVSwitch multicast (`MulticastRank`):** `sleek.dist.init_multicast_rank_ipc(...)` shares CUDA VMM multicast handles across worker processes via POSIX `SCM_RIGHTS` file descriptors and coordinates replays with device-side per-CTA epoch barriers (`graph_barrier=True`, `30.04 µs/replay` on `2× B200`).
- **One-shot fused collectives:** hardware `multimem` AllReduce (`18.31 µs` at 16 KB, `1.08×` faster than NCCL on `2× B200`) and 1-shot fused `AllReduce + Residual + RMSNorm` (`29.67 µs`).
- **Deadlock-free graph teardown:** `ProcessGroup` and `MulticastRank` track captured `CUDAGraph`s via weakrefs and automatically reset every `CUgraphExec` before communicator destruction (eliminating NCCL `>= 2.26` teardown deadlocks and VMM use-after-unmap hazards).

## 3. `TP=2` Tensor-Parallel serving &amp; Static-Slab DDP

- **`TP=2` continuous-batching serving:** Shard `safetensors` directly per rank (`TransformerConfig.sharded_for_tp`, `Weights.from_safetensors(..., tp_rank, tp_world_size)`), bind `SLEEK_CUDA_DEVICE=<rank>`, and pass a `TPGroup` (or local `SimulatedTPTeam` for single-GPU testing) to `ContinuousBatchEngine` &mdash; verified `100%` (`64/64`) token-exact vs. `TP=1` on `2× B200` with `0` loop allocations (`419.7 µs/step` NCCL, `435.7 µs/step` fused `multimem`).
- **Static-Slab DDP training:** Pass a `sleek.dist` communicator to `ag.Trainer(..., dist_group=pg, broadcast_init=True)` to pack gradients into one contiguous `StaticDDPBucket` inside the same single training `CUDAGraph` (`0.1522 ms/step`, bit-exact `rank0 == rank1`, `0` loop allocations on `2× B200`). Predict total per-rank VRAM including `ddp_vmm_aligned_bytes` on CPU before launch via `ag.Trainer.plan_memory(..., world_size=2)`.

<details>
<summary>Deep dive &amp; runnable multi-GPU showcases</summary>

- **Engineering write-up:** [Scaling Beyond One GPU: TP=2 NVLink 5 Serving, Static-Slab DDP &amp; `sleek serve`](/blog/tp2-nvlink5-serving-ddp-and-sleek-serve/)
- **Continuous-batching &amp; dual-die showcase:** `python showcases/11-paged-serving-blackwell/run.py`
- **Multi-GPU `TP=2` &amp; DDP showcase:** `python showcases/12-multi-gpu-blackwell/run.py --mode local` (or `--mode multi-gpu`)

</details>

See [Static-Slab Autograd vs. PyTorch](/docs/guides/autograd/) for single-graph training details and [Remote B200 / B300 with `.so` Bundles, Forecast &amp; Modal](/docs/guides/remote-modal/) for multi-cloud deployment.
