# External Bug Catalog: Blackwell PTX, CuTe DSL & Kernel Concurrency

Load this catalog alongside `sleek-adversarial-review/SKILL.md` when auditing Blackwell PTX, CuTe DSL (`@cute.jit` / `@cute.kernel`), `@sleek.dsl.kernel`, or pure-PTX device code and host launchers.

---

## 1. Blackwell `tcgen05`, `mbarrier` & Warp/CTA Concurrency

1. **`tcgen05` / `mbarrier` arrival-count & phase mismatches:**
   - Verify every `mbarrier.init` arrival count in generated PTX matches the exact number of arriving threads or async commits (e.g., `consumer_group=2` vs single-commit `tcgen05.commit...arrive::one` deadlocks 100% on B200/B300 — catchable on CPU PTX inspection before touching a GPU).
   - Trace WAR/RAW lifetimes across `c_idx == 0` vs `c_idx > 0`, `K_iters == 1` vs `2`, odd `k_tiles`, and `split_k` `k_len == 0`.
   - Verify `mbarrier.try_wait.parity` phase toggling, exact `expect_tx` byte counts, and `fence.proxy.async.shared::cta` / `fence.proxy.tensormap::generic` around TMA and CLC loads (`sleek-ptx check --max-stack 0 --strict`).

2. **Divergent warp collectives (`shfl.sync` / `redux.sync` / `bar.sync`):**
   - Never wrap `shfl.sync.*(..., membermask=0xFFFFFFFF)`, `redux.sync`, or `sync_threads()` inside an **intra-warp divergent** predicate (e.g., sub-warp `n = n_base + (tid >> log2_sw)` crossing tail `N`).
   - Inspect generated `.ptx` directly: verify no `@%p bra` jumps around `shfl.sync` or `bar.sync`. Keep collectives warp-/CTA-uniform and guard only SMEM/global writes.

3. **Cross-CTA monotonic ticket barriers (`atom.acq_rel.gpu` + `ld.acquire.gpu`):**
   - **Co-residency cap:** Enforce `G <= min_resident_ctas` accounting for `GreenContext` `stream.sm_count`, register granularity, and SMEM budget. Never query device attributes during `CUDAGraph` capture; key SM caches by device index.
   - **Power-of-2 wraparound:** For `uint32` tickets (`((old // G) + 1) * G`), require power-of-2 `G` (or `uint64` tickets) so 32-bit wraparound never splits a wave and deadlocks.
   - **Ambient stream leak:** Never fall back to the current stream's `sm_count` when given an **explicit** primary-context `stream`, or `G` silently mutates on a live `bar_slot` and hangs the GPU.
   - **Slot isolation:** Zero-init each fixed call site's `bar_slot` **once** at workspace init; never reset `bar_slot` in `reset_state()`; never share one `bar_slot` across different grid sizes `G`.

4. **PDL (`griddepcontrol`) & CLC (`clusterlaunchcontrol`) hazards:**
   - Gate `pdl` with `sleek.target.supports_pdl(target)` in **both** runtime launchers and AOT precompile builders (respecting explicit `enable_pdl=False`).
   - Emit `griddepcontrol.launch_dependents` only after the final phase of a multi-phase kernel.
   - Gate `use_clc` by `supports_clc(target)` and verify `0 B` spills plus offline AOT coverage for every runtime `(use_clc, v8_256b)` combination (e.g., unaligned `K` or 16B-only pointers forcing `v8_256b=False`).

---

## 2. Inline PTX, NVVM & Register/Cache Policy Traps

1. **`has_side_effects=False` on stateful PTX:**
   - Set `has_side_effects=False` **only** on pure ALU, conversion, or dequant instructions — **never** on `ld.global`, `st.global`, `bar.sync`, `shfl.sync`, volatile `tid` reads, atomics, `mbarrier`, `tcgen05`, or CLC.
2. **NVVM dead-argument elimination:**
   - Conditionally unused `.entry` pointer or scalar parameters can be stripped by NVVM, shifting the C/ctypes launch ABI. Keep unused parameters alive or avoid dead `.entry` args.
3. **Early-clobber outputs (`=f` vs `=&f`):**
   - Never write an output operand `$w0` before finishing all reads of input operands `$r*` inside one inline PTX block (copy shared inputs to local `.reg` temporaries at the top of the block, or use `=&` early-clobber constraints).
4. **Fail-closed stack spills across all Blackwell targets:**
   - Enforce `stack_bytes is not None and not isinstance(stack_bytes, bool) and stack_bytes == 0` (plus `spill_stores == 0 and spill_loads == 0`) across `sm_120a`, `sm_100a`, `sm_100f`, `sm_103a`, `sm_103f`, and `sm_107f` — including tighter-register variants (`fp16`, `has_doc_id=True`, fused epilogues).
5. **Activation vs. weight cache policies (`L1::no_allocate` & `.L2::256B`):**
   - Confirm `ld.global.nc.L1::no_allocate` targets streaming weights `W`, never reused activations `x` (which should remain L1-cached via `ld.global.v4` / `cp.async.ca`).
   - Gate `ld.global.v8.b32` strictly on `sleek.target.supports_v8_256b(target)` (SM10x only); gate `.L2::256B` cache hints via `sleek.target.supports_l2_256b_hint(target)` (Blackwell `sm_10x`/`sm_12x` when silicon-verified profitable; never conflate `.L2::256B` with `v8.b32`).

---

## 3. Integer Overflow, Shift UB, NaN/Inf & Memory Safety

1. **Signed `Int32` & CUDA grid-dimension overflow:**
   - Audit every loop counter, tail computation, stride multiply, and grid-size ceiling across device code and host launchers:
     - Rewrite `t + step <= limit` as `t <= limit - step` to prevent signed `Int32` wraparound.
     - Audit `tail_i = (n_vec << 2) + tid`, `idx += stride`, `b_idx * nh`, `m * n_blocks + bx`, `n_blocks << 11`.
     - Enforce CUDA hardware launch limits on host before allocation/launch: `grid_x <= 0x7FFFFFFF`, `grid_y <= 65535`, `grid_z <= 65535`.
     - Verify host ctypes `_ARG_*` signatures match `@cute.jit` parameter widths 1:1.
2. **MLIR / PTX shift-by-bitwidth UB:**
   - Scan every `<<` / `>>` in device code: e.g., `0xFFFFFFFF << sh` is UB when `sh == 32`. Guard with `select_(sh < 32, 0xFFFFFFFF << (sh & 31), 0)` or compile-time constants `< 32`.
3. **NaN, `±inf`, subnormal & degenerate-shape traps:**
   - PTX `min.f32` / `max.f32` (`minNum`/`maxNum`) silently swallow `NaN` — use NaN-propagating `min.NaN.f32` / `max.NaN.f32` whenever `NaN` must propagate.
   - Top-k / argmax total ordering on `NaN` and all-`-Inf` rows.
   - `SiLU(-inf)` -> `0.0` (avoid `(-inf) * 0.0 = NaN` or `exp(+inf)`).
   - `inv_temp` FP32 underflow (`temp >= 3.4e38` -> `inv_temp == 0.0` -> `(-inf) * 0.0 = NaN` on masked logits).
   - Quantization scale subnormal underflow (`g_amax = 1e-43` -> `scale = 0.0` -> `0/0` NaN FP8/FP4 codes).
   - Degenerate inputs: `numel == 0`, `B == 0`, `M == 0`, `T == 0`, `V == 0` (never launch `grid=(0, 1, 1)`!), `temperature <= 0`, `softcap < 0`, `valid_vocab` out of `[1, vocab_size]`, `top_k >= 2^32` (never truncate `& 0xFFFFFFFF`), `bool` passed where `int` is expected.
4. **Vector pointer alignment, aliasing & buffer validation:**
   - Match every device vector instruction's alignment requirement 1:1 with host pointer checks on sliced views (`v8` 32B with 16B `v4` fallback; `v4`/TMA/`cp.async` 16B; `v2` 8B; `b32` 4B; `u16` scales 2B).
   - Check memory-range aliasing across **all** outputs vs **all** inputs **and pairwise among multiple write outputs** (outputs, scratch, workspaces, barrier slots).
   - Validate `is_cuda`, writability, same/primary CUDA device, exact buffer dtypes via `sleek.ptx.dtype_name(t)`, and version-counter bumps on mutated outputs.
5. **Epilogue ordering on biased nonlinear projections:**
   - Adding `bias` *after* nonlinear/gating epilogues (`relu2`, `row_mul`, `silu`) instead of before silently produces wrong math; reject `bias is not None` when not fused pre-epilogue.
6. **Launch-time `fallback_cluster` paired with compile-time multicast constants:**
   - Do not enable `fallback_cluster_shape_mn != cluster_shape_mn` when multicast masks, `CLUSTER_CTAS`, `MCAST_M/N`, or tile coordinates are baked as compile-time constants; reject the mismatch or branch dynamically on runtime cluster dimensions.
7. **Non-persistent `bidx` indexing of `[max_ctas, 16]` TMA descriptor scratch buffers:**
   - Under `tile_schedule='clc'` (`grid=[max_tiles]`) or `cta_group=2` (`grid=[2*n_ctas]`), `blockIdx.x` exceeds `max_ctas` and writes TMA descriptors out of bounds; reject `online_tma_desc=True` on non-persistent launches or index by `%smid` / size workspace to the actual grid.
8. **Partial-entry PTX lint pass on mixed active/inactive PDL modules:**
   - Static PDL verification must inspect every `.entry` function in a module (failing closed on any inactive `.entry` or `SLK-PDL-003` drain violation) and emit error-severity findings whenever `pdl_verdict == "fail"` so `ok`/`verdict`/SARIF never pass vacuously.
   - Track `launched` across basic blocks via forward may-dataflow so cross-block `griddepcontrol.launch_dependents; bra L1; L1: griddepcontrol.wait;` cannot bypass `SLK-PDL-002`.
9. **Odd-offset / misaligned `u8[offset:].view(bf16/f16/f32)` tensor pointers crossing kernel launch boundaries:**
   - **Failure signature:** Slicing a contiguous `uint8` buffer at an unaligned byte offset (e.g., `raw[1:].view(bfloat16)` or `raw[2:].view(float32)`) produces a contiguous `sleek.Tensor` with `data_ptr() % element_size() != 0`; passing it into a CuTe/PTX kernel triggers misaligned vector/scalar loads or `CUDA_ERROR_ILLEGAL_ADDRESS`.
   - **Fix:** Validate `data_ptr() % elem_bytes == 0` (plus stricter 4B/8B/16B/32B alignment for `int32`/`float32` metadata like `pos_dev`/partials and vectorized loads) at **every** kernel entry point **before** C-ABI dispatch across all inputs, outputs, and optional state buffers. Allow empty (`numel == 0`) early returns before launching any kernel without failing on empty sliced pointers.
   - **Verification check:** Test every kernel launcher with `raw[1 : 1 + n*2].view(bfloat16)` (1B offset) and `raw[2 : 2 + n*4].view(float32)` / `int32` (2B offset) on **every** tensor argument, asserting `ValueError` matching `"aligned"` before dispatch — plus a `numel == 0` odd-offset slice confirming clean early return.
10. **Silent `NaN` laundering via `max.f32` (`maxNum`) and `if l > 0.0:` (`setp.leu.f32`):**
    - **Failure signature:** In softmax, attention, and state-compression reductions, emitting PTX `max.f32` (`maxNum`) swallows `NaN` when paired with a finite operand, and lowering `if l > 0.0:` to `setp.leu.f32` treats `NaN` denominators identically to `0.0` (branching into the zero-denominator fallback and silently emitting `0.0` instead of propagating `NaN`).
    - **Fix:** Use `max.NaN.f32` (`ao.max_nan_f32`) for running-max reductions and rewrite `if l > 0.0:` guards as `~(l == 0.0)` (`setp.eq.f32` / `setp.neu.f32`) so `NaN` always flows through.
    - **Verification check:** Inspect compiled PTX for zero standalone `max.f32` (only `max.NaN.f32`) and zero `setp.leu.f32` on reduction/denominator guards, and inject a single `NaN` element into inputs/denominators confirming `NaN` propagates to outputs.
11. **FP32 `127.0 / max_abs` `+inf` overflow on decayed normal/subnormal states (`max_abs < 3.73e-37`):**
    - **Failure signature:** Computing an INT8 quantization scale directly as `127.0 / max_abs` in FP32 overflows to `+inf` whenever decayed recurrent states fall below `3.73e-37` (`127.0 / FLT_MAX`), turning subsequent `x * scale` / inverse-scale math into `+inf` or `0 * inf = NaN`.
    - **Fix:** Prescale values by `2^24` before computing the reciprocal scale and rescale outputs by the compensating factor so decayed normal/subnormal states never overflow `127.0 / max_abs` to `+inf` / `NaN`.
    - **Verification check:** Feed synthetic decayed states with `max_abs` in `[1e-44, 3.73e-37]` (including subnormals) through the kernel and assert finite, `NaN`-free scales and outputs matching the prescaled reference.
12. **CuTe `.launch(...)` omitting `use_pdl=use_pdl` (or `get_cached_aot_launcher` omitting `pdl=use_pdl`) silently disabling hardware PDL:**
    - **Failure signature:** A `@cute.jit` wrapper emits device-side `griddepcontrol.wait` / `griddepcontrol.launch_dependents` in PTX and passes static `sleek-ptx` `pdl_lint`, yet omitting `use_pdl=use_pdl` on `.launch(...)` bakes `programmaticStreamSerializationAllowed = 0` into the compiled host launch stub (and omitting `pdl=use_pdl` on `get_cached_aot_launcher(...)` leaves `runner.pdl` out of sync), silently disabling hardware Programmatic Dependent Launch overlap at runtime.
    - **Fix:** Thread `use_pdl=use_pdl` explicitly into every PDL-capable CuTe `.launch(...)` call and pass `pdl=use_pdl` to `get_cached_aot_launcher(...)`.
    - **Verification check:** Assert `runner_pdl.pdl is True` and `runner_nopdl.pdl is False` in unit/GPU tests, and inspect the compiled host launch wrapper with `objdump -d` to confirm the `pdl=True` vs `pdl=False` artifacts differ in the `programmaticStreamSerializationAllowed` launch-attribute bit (`1` vs `0`).
13. **Packed-SIMD `shr.u32` cross-lane `NaN` bit-bleed in fast 2×16-bit conversions (`cvt_e4m3x2_bf16x2`):**
    - **Failure signature:** Converting packed `e4m3x2 -> f16x2` and shifting both 16-bit lanes in one 32-bit `shr.u32 n, m, 3` without clearing the low 3 bits of the high lane (`and.b32 m, u, 0x7fff7fff`) bleeds bits `18:16` (`0b111` of hardware FP16 canonical qNaN `0x7fff`) into bits `15:13` of the low lane, silently corrupting all `(finite_nonzero, NaN)` pairs by `2^-64` when adding the exponent bias `0x38003800`.
    - **Fix:** Mask away the shift-boundary bits in each lane before shifting (e.g., `and.b32 m, u, 0x7ff87ff8;` for `shr.u32(..., 3)` where all 254 finite `e4m3fn` FP16 representations have low 7 bits equal to `0`), or unpack/shift lanes independently.
    - **Verification check:** Exhaustively test all 65,536 packed 2-byte pairs across canonical FP16 NaN bit patterns (`0x7c01`, `0x7e00`, `0x7fff`) and run live GPU bit-exact checks for `V[..., 2k:2k+2] = (finite_nonzero, 0x7f/0xff)` pairs confirming the finite even lane is completely uncorrupted.
