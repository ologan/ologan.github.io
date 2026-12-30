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

### Quantised Paged KV caches, Split-KV decode &amp; host-RAM offload (`sleek.paged_kv`)

`sleek.paged_kv` adds low-precision KV storage, Split-KV decoding, copy-on-write namespace isolation, and async pinned host-RAM tiering (`sleek.ops` re-exports `PagedKVCache`, `gather_paged_kv`, `paged_kv_decode`, `paged_kv_decode_scratch_shapes`, `paged_kv_prefill`, `resolve_paged_kv_splits`, `rope_and_write_paged_kv`, and `write_and_decode_paged_kv`):

| Capability | Public API (`sleek.paged_kv`) | Notes |
|---|---|---|
| **FP8 E4M3 / INT8 / asymmetric KV** | `PagedKVCache(..., k_dtype=..., v_dtype=..., scale_mode="per_token_head"\|"per_head", scale_dtype="float32"\|"float8_e8m0fnu", kv_layer_map=...)`, `plan_kv_layer_vram(...)`, `resolve_kv_layer(...)` | Supports independent K/V dtypes (`bfloat16`, `float8_e4m3fn`, `int8`), scale bytes accounted directly in CPU `plan_kv_layer_vram`, and logical-to-physical layer indirection. |
| **Prefix CoW caching &amp; namespaces** | `BlockAllocator(num_blocks, block_size)` (`acquire_prefix`, `acquire_prefix_with_tier`, `cache_prefix_blocks`, `release`, `free`, `stats`, `explain`) | Optional `namespace=b"..."` isolates shared SHA-256 prefix blocks across tenants/models; tracks in-flight offloads safely via `begin_offload` / `complete_offload` / `evict_host_slot` / `invalidate_prefix_cache`. |
| **Split-KV, fused write+decode &amp; gather** | `resolve_paged_kv_splits`, `paged_kv_decode_scratch_shapes`, `paged_kv_decode(..., n_splits=...)`, `write_and_decode_paged_kv(...)`, `gather_paged_kv(...)` | Splits long KV sequences across SMs with deterministic reduction, fuses new K/V scatter with attention decode, and dequant-gathers paged blocks contiguously. |
| **Async host-RAM offload / reload** | `HostBlockPool`, `OffloadHandle` (`is_done`, `wait`, `wait_on`), `offload_blocks`, `reload_blocks` | Pinned host-RAM pools with async D2H/H2D DMA and on-the-fly INT8/FP8 pack/unpack CuTe AOT kernels (`quantize="int8"\|"float8_e4m3fn"` pairs with a **BF16** GPU `PagedKVCache` on CUDA for bounce buffers; leave `quantize=None` to copy already-quantised FP8/INT8 caches directly). Use `wait_on(stream)` for stream-ordered dependencies inside `CUDAGraph` capture. |

```python
from sleek.paged_kv import BlockAllocator, HostBlockPool, offload_blocks, plan_kv_layer_vram, reload_blocks

vram = plan_kv_layer_vram(
    num_layers=32, num_blocks=256, block_size=16, num_kv_heads=8, head_dim=128,
    dtype="float8_e4m3fn", scale_mode="per_token_head", scale_dtype="float32",
)
alloc = BlockAllocator(num_blocks=256, block_size=16)
# On a CUDA host: quantize="int8" compresses a BF16 GPU cache on the fly
# (for an FP8 GPU cache, pass dtype="float8_e4m3fn", quantize=None instead):
host_pool = HostBlockPool(
    num_blocks=512, block_size=16, num_kv_heads=8, head_dim=128, quantize="int8", bounce_blocks=8
)
# h = offload_blocks(kv_cache, host_pool, block_ids, host_slots, dma_stream=dma_s, allocator=alloc)
# h.wait_on(compute_s)   # stream-ordered reload/reuse; call reload_blocks(...) to bring blocks back
```

### Graph-capturable GPU sampling state (`sleek.models.serve.GpuSamplingState`)

For zero-sync, `CUDAGraph`-capturable temperature / top-k / top-p sampling inside custom decode loops, `sleek.models.serve` exposes `GpuSamplingState` and `GpuSamplingConfig` (backed by the Layer-2 CuTe AOT 2-level 256-bin BF16 descending radix histogram kernel — zero `O(V log V)` sort, zero global scratch, and slot-independent `lowbias32` counter RNG for bit-exact parity across slot compaction and batch sizes):

```python
from sleek.models.serve import GpuSamplingConfig, GpuSamplingState, derive_request_seed

cfg = GpuSamplingConfig(temperature=0.8, top_p=0.95, top_k=40, seed=derive_request_seed("req-1"))
state = GpuSamplingState(max_batch=8, device="cuda")
state.ensure_compiled()  # offline-safe; honours SLEEK_AOT_OFFLINE=1
state.init_slot(0, temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed)
```

Companion helpers in `sleek.models.serve`: `validate_sampling_params`, `compute_inv_temperature_f32`, `lowbias32_u32`, `sample_top_k_p_step_cpu` (CPU reference oracle), plus `move_slot`, `zero_range`, `zero_state`, `snapshot_state` / `restore_state`, and `resample_cohort_token0` / `resample_single_token0` on `GpuSamplingState`.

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
