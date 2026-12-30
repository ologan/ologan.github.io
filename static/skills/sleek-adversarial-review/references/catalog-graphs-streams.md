# External Bug Catalog: CUDA Graphs, Streams, PyTorch Interop & Autograd

Load this catalog alongside `sleek-adversarial-review/SKILL.md` when auditing CUDA Graph capture paths, stream routing, zero-copy PyTorch (`torch.Tensor`) interop, custom launchers, or `sleek.autograd` training/eval helpers.

---

## 1. CUDA Graph Capture Safety (`CaptureError` & Lifetime Retention)

1. **Dangling tensor & kernel handle lifetime:**
   - Custom AOT launchers (`CuteAotLauncher`, `QuantAotLauncher`, `ScalarAotLauncher`, or custom wrappers) do **not** inherit `NativeKernel`'s automatic graph retention unless explicitly wired.
   - Audit **every** `.launch(...)` / `.call(...)` site: must pin the kernel handle AND **100% of live CUDA tensors** (inputs, outputs, scales, bias, epilogue vectors, descriptor tables, Split-K partials, workspaces, barrier slots) for the lifetime of the captured graph.
2. **Cold-miss, auto-allocation & driver-query `CaptureError`:**
   - Resolve **all** kernel stages (primary, Stage-2 reductions, fallback kernels) **before** launching Stage 1 so a Stage-2 cache miss cannot abort mid-capture after mutating state.
   - Implicit allocations (`out is None`, `lse is None`, `workspace is None`, Split-K partials) and host/driver queries (e.g., querying device attributes or SM counts) MUST raise `CaptureError` before allocating or querying during capture. Keep dispatch heuristics pure integer functions.
   - Trace every downstream reference when an optional workspace buffer can be `None` so an eager-only optimization never bypasses `CaptureError` or dereferences `None.data_ptr()`.
3. **Graph-cache key completeness:**
   - When toggling dispatch modes, thresholds, or precisions on a shared workspace, encode **every** active dispatch knob into **every** graph cache key (`_decode`, `_prefill`, `_verify`, `_while`), and clear caches on mode switches so stale graphs are never replayed silently.
4. **PDL & L2 persistence capture laws:**
   - **Mixed-graph PDL race:** NEVER call `CUDAGraph.upgrade_pdl_edges()` on graphs containing kernels without `griddepcontrol.wait` (CuTe GEMMs, FA4, DSL elementwise) — on 148-SM B200 this causes read-before-write races (`loss=nan`). Use `upgrade_pdl_edges()` only on homogeneous pure-PTX graphs where 100% of consumers pass `sleek-ptx` `pdl_lint` (`entry_wait_ok=True`).
   - **L2 persistence binding:** Call `sleek.cuda.set_persisting_l2_cache_size(...)` **before** capture and enter `sleek.cuda.l2_persist_window(...)` **during capture** (`during_capture` binding). Wrapping only `graph.replay()` is a proven no-op on captured graph nodes.
5. **`cuEventQuery` / `Event.query()` inside global CUDA Graph capture (`cudaStreamCaptureModeGlobal`):**
   - **Failure signature:** Calling `cuEventQuery` (`Event.query()`) or `cuStreamWaitEvent` on an external event during global stream capture raises `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (`900`) / capture-isolation failure — **even when the event is unrelated to the capturing stream**.
   - **Fix:** Check `sleek.cuda.is_capturing()` before any host event polling or cross-stream `wait_event`. Track the workspace's prior stream handle explicitly; during capture, fail closed with `CaptureError` if prior async work ran on a different stream instead of calling `Event.query()` or `stream.wait_event(ext_event)`.
   - **Verification check:** Capture under default `capture_error_mode="global"` while a live external `Event` exists on another stream: confirm zero `Event.query()` / `cuEventQuery` calls execute inside capture, same-stream warmup captures cleanly, and un-synchronized cross-stream reuse raises `CaptureError`.
6. **Pinned-host staging UAF & capture-session bounce serialization:**
   - **Failure signature:** Dropping an async pinned-host staging buffer handle after `.wait_on(stream)` (or across an external `torch.cuda.graph` capture) frees/reuses host memory while the DMA or replay is still in flight (silent corruption / UAF); unsynchronized capture-scoped shared staging buffers race across `dma_stream` and `compute_stream`; stale eager staging events linger across `.wait()`/`reclaim`; calling `torch.cuda.is_current_stream_capturing()` on an uninitialized/non-CUDA PyTorch context errors or triggers unwanted init.
   - **Fix:** Retain async pinned-host staging buffers in an in-flight / captured pool across `.wait_on(stream)` handle drops and external `torch.cuda.graph` captures. Key capture-scoped shared staging serialization on driver `capture_id` / monotonic `_capture_gen`, check **both** `dma_stream` and `compute_stream` plus post-fork capture status, clear completed eager staging events on `.wait()` / `reclaim`, and guard `torch.cuda.is_current_stream_capturing()` with `torch.cuda.is_initialized() and torch.cuda.is_available()`.
   - **Verification check:** Stress-test async H2D/D2H staging by dropping handles immediately after `.wait_on(stream)` and replaying under external `torch.cuda.graph` capture across distinct `dma_stream`/`compute_stream` pairs (plus post-fork capture status); assert zero staging-buffer reuse before completion, events cleared after `.wait()`/`reclaim`, and clean behavior when `torch.cuda.is_initialized()` is `False`.

---

## 2. Stream Semantics & Foreign PyTorch (`torch.Tensor`) Interop

Audit **every** launcher and helper across all **6 stream scenarios**:

| Scenario | State (`sleek_cur`, `torch_cur`, `capturing`) | Passed `stream=` | Required Execution & Alloc Stream |
|---|---|---|---|
| **S1a** | `sleek=0`, `torch=ts`, `cap=0` | `0` or `default_stream()` | **`0`** (explicit default) |
| **S1b/c** | `sleek=s`, `torch=0` or `ts`, `cap=0` | `0` or `default_stream()` | **`0`** (NOT `s`) |
| **S2a** | `sleek=s`, `torch=0`, `cap=0` | `None` | **`s`** (Sleek side stream) |
| **S2b** | `sleek=s`, `torch=ts`, `cap=0` | `None` | **`s`** (Sleek wins over torch) |
| **S3** | `sleek=s`, `torch=0` or `ts`, `cap=1` | `None` | **`s`** (capture stream) |
| **S4** | any | `s2` (explicit) | **`s2`** |
| **S5** | `sleek=0`, `torch=ts`, `cap=0` | `None` | **`ts`** for `torch.Tensor`, **`0`** for Sleek/CuPy |

### Recurring Stream Bugs to Hunt

1. **Explicit `stream=0` collapse:**
   - `stream=0` / `torch.cuda.default_stream()` MUST stay distinct from `stream=None` (ambient Sleek stream). Never write `stream or 0`, `if not stream:`, or `0 if stream is None`.
2. **Double stream resolution:**
   - Never resolve `eff_stream` once and then pass `stream=None` into a nested helper, Stage-2 kernel, or `NativeKernel.launch`.
3. **Sleek-first precedence:**
   - Only consult `torch.cuda.current_stream()` when NOT capturing, Sleek's active stream handle is `0`, AND a live tensor argument is a CUDA `torch.Tensor`.
4. **Foreign host tensor ops & stream recording:**
   - Every host-side tensor op (`.zero_()`, `.fill_()`, `.copy_()`, `.contiguous()`, `alloc_like()`) and every kernel launch touching foreign tensors MUST run inside the resolved allocation-stream context and record the active foreign stream on **all** live foreign inputs AND outputs (including pre-allocated outputs!).
   - Pick `stream_ref` over **all** live tensors (inputs + pre-allocated outputs + scratch), preferring CUDA `torch.Tensor`.
5. **Non-torch foreign CUDA arrays (CuPy) & `.dtype.name`:**
   - Gate `torch.cuda.*` calls on actual PyTorch CUDA tensors + `torch.cuda.is_available()`.
   - Never access `t.dtype.name` directly on foreign tensors (`torch.dtype` has no `.name`) — always use `sleek.ptx.dtype_name(t)`.
6. **Thread-safety of cached launchers:**
   - Cached launchers shared across threads must store mutable `(stream, ret, arg_arr)` buffers in `threading.local()` and reset `ret.value = 0` before every call.
7. **Mixed Sleek + PyTorch `_allocation_stream(stream_ref, ...)` vs `alloc_like(other_tensor, ...)` cross-stream UAF:**
   - **Failure signature:** Picking one tensor (`stream_ref`) for `_allocation_stream(stream_ref, ...)` while passing a different tensor (`other_tensor`) to `alloc_like(other_tensor, ...)` assigns PyTorch caching-allocator stream ownership to the wrong stream; under concurrent side streams, the allocator recycles the output buffer before the launch stream finishes (cross-stream UAF / silent corruption).
   - **Fix:** Pass the exact same `stream_ref` to both `_allocation_stream(stream_ref, ...)` and `alloc_like(stream_ref, ...)` so PyTorch caching-allocator ownership always matches the resolved launch stream.
   - **Verification check:** With mixed Sleek + CUDA `torch.Tensor` arguments across side streams, verify every `_allocation_stream(ref, ...)` call pairs with `alloc_like(ref, ...)` using the identical `stream_ref` and record the active stream on all live foreign inputs and outputs.
8. **Passing `stream_h or None` for stream `0` to async memcpy (`Option<u64>`):**
   - **Failure signature:** Passing `stream_h or None` into an async memcpy binding expecting `Option<u64>` collapses explicit stream `0` to `None`, which silently maps to ambient `current_handle()` (potentially a non-blocking side stream) instead of executing on stream `0`.
   - **Fix:** Never write `stream_h or None`; pass `int(0)` verbatim when targeting stream `0` so `Option<u64>` preserves `Some(0)` distinctly from `None`.
   - **Verification check:** With a non-blocking side stream set as Sleek's ambient stream, issue an async memcpy targeting explicit stream `0` and assert the driver receives handle `0` (not the ambient side-stream handle).

---

## 3. Autograd, Optimizer Arena & Numerical Oracle Traps

1. **Optimizer arena `"master"` slot trap (`dt_p == "float32"`):**
   - In `sleek.autograd.AdamW` (`master_weights=True`), an arena `"master"` view is allocated for every parameter at init, but step updates only write `"master"` when `dtype_name(param) != "float32"`.
   - Any SWA / EMA / checkpoint / eval helper that reads `arena.view("master", name)` without gating on `dtype_name(param) != "float32"` silently reads **step-0 frozen initial weights** for FP32 LayerNorms and biases!
2. **Non-deterministic `custom_vjp` inside recompute regions:**
   - Any `custom_vjp` using RNG or stateful ops inside `ag.region(..., recompute=True)` must mark `deterministic=False` (or pass explicit stateless `ag.rng_key` counters) and guard Python side effects with `ag.is_recomputing()`.
3. **Float64 FMA double-rounding in NumPy oracles:**
   - When emulating single-precision `fma.rn.f32(a, b, c)` in NumPy, naive `float64(a) * float64(b) + float64(c)` double-rounds on BF16/FP32 midpoint traps — use Boldo-Melquiond round-to-odd (TwoSum + LSB-odd nudge in `float64`) for bit-exact reference checks.
4. **Launcher-API argument-order drift (`stream_handle` positional vs `stream=` kwarg):**
   - Keep `ScalarAotLauncher.launch(stream_handle, *values, keep_tensors=())` distinct from `NativeKernel`'s `stream=` keyword API; pass resolved integer handles positionally and guard `exec_handle is None or exec_handle == 0` so `None` is never passed into `ExternalStream(int(None))`.
5. **Process-global kernel caches omitting device ordinal:**
   - Key any process-global `CUfunction` / native kernel cache by active device ordinal (and `allow_spill`) so kernels compiled on GPU 0 are never replayed on GPU 1.
6. **Strided byte-span vs `numel * elem_size` overlap checks:**
   - For transposed or non-contiguous views, compute the true `[lo, hi)` strided byte span (including negative strides) rather than `numel * elem_size` when validating in-place / output aliasing.
7. **Non-reentrant entry-lock self-deadlock on cache-hit healing:**
   - When a cache-hit metadata-healing helper is invoked from a caller already holding a non-reentrant per-entry lock, pass lock ownership explicitly (or call an `_unlocked` helper) and test under a timeout guard.
8. **Cold kernel compilation after state mutation mid-capture:**
   - Resolve Stage-1 and Stage-2 kernel runners and reject uncached driver queries *before* calling `_async_zero_*` or launching Stage 1, so a cold miss raises `CaptureError` before mutating buffers.
