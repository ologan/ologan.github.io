---
name: sleek-kernels
description: >-
  Write, port, audit, verify, and benchmark NVIDIA Blackwell GPU kernels with
  Sleek (`ologan-sleek` / `sleek-ptx`): `@kernel` DSL authoring, implementing new
  attention architectures (3-tier reuse ladder: `AttentionVariant`, Peled-POR
  schedule synthesis, `ExternalKernel.from_cute`), CPU static preflight (`explain`,
  `inspect`, `lint`, `0 B` spills, `fence_lint`), portable `sm_120a` / `sm_100f` /
  `sm_103f` targeting, single-container Modal B200/B300 verification & autotuning,
  and zero-copy PyTorch interop.
---

# Developing & Verifying Blackwell Kernels with Sleek

Use this skill when writing a new GPU kernel, porting a PyTorch or CuTe DSL op to Sleek, implementing a custom attention architecture, auditing PTX/SASS, or verifying and benchmarking kernels on local Blackwell GPUs or Modal B200/B300.

## Core Design Laws (Read First)

1. **No hidden device math:** Core Sleek is 100% torch-free (`SLEEK_DSL_BLOCK=torch` clean); unbacked tensor ops raise `sleek.NoKernelError`.
2. **Explicit types & rounding:** Casts, accumulators, and dtypes (`BF16`, `FP16`, `FP32`, `FP8`, `MXFP8`, `NVFP4`) are explicit in the kernel specification.
3. **CPU preflight before spending GPU time:** Always run `sleek explain`, `sleek inspect`, and `sleek lint` (and `--dry-run` / `sleek forecast --to B200` before Modal) so spills (`STACK > 0`), missing proxy fences, or GLIBC mismatches fail on CPU for `$0.00`.
4. **Never launch single-kernel cloud sweeps:** Batch variants, shapes, or A/B comparisons into **one** Modal container via `sleek compare`, `sleek tune`, `sleek batch`, or `Executor.session()`.
5. **DSL-first & composable architecture:** Prefer `@sleek.dsl.kernel`, `sleek.fuse`, `sleek.attention`, `sleek.ops` (`cast`, `copy_strided`, `gather_rows`, `ssm`, `splitk`, `mla`, `blockwise_fp8`, `tma_reduce`, `paged_kv`, `algorithms`), `sleek.models.{layers,attention,serve}`, and `sleek.quant` before writing raw inline PTX. Only drop to hand-written CuTe DSL (`ExternalKernel.from_cute`) or `sleek.ptx` (`typed_ptx` / `NativeKernel`) when an instruction or schedule genuinely cannot yet be expressed cleanly in Sleek DSL.

---

## Choose Your Tier on the 3-Tier Reuse Ladder

| Need | Tier | Entry point |
|---|---|---|
| Standard GEMM + epilogue, norm, elementwise, SwiGLU, reduction | **Tier 1 (`@kernel`)** | `@sleek.dsl.kernel(target=...)` + `sleek.compile(...)` |
| Attention with custom logits/mask/softmax (Softcap, ALiBi, Sinks, Sliding Window, `BlockMask`, `doc_id`, zero-copy `score_bias` + fused `dBias`, `key_mask`, custom `score_mod`/`mask_mod`) | **Tier 1 (`sleek.attention` / `AttentionVariant`)** | `sleek.attention(q, k, v, ...)` or `sleek.dsl.attention.AttentionVariant` (inherits `sm_120a`/`sm_121a` warp-MMA and `sm_100f`/`sm_103f` `tcgen05` fwd+deterministic 3-kernel bwd, joint-CSE `diff_score()`, float64 oracle) |
| Structurally new attention/pipeline (Sigmoid Attention, Differential, MLA, custom TMEM/warp roles) | **Tier 2 (Budgets & POR)** | `sleek.dsl.arch.hardware_budget` + `sleek.dsl.schedule.auto_attention_schedule` / `verify_schedule` (Peled POR deadlock/race proof on CPU) |
| Completely hand-written CuTe DSL kernel | **Tier 3 (`ExternalKernel`)** | `ExternalKernel.from_cute(...)` (derives `Contract`, runs CPU preflight, runs identically on local/B200/B300) |

- For Blackwell target details (`sm_120a` vs `sm_100f` vs `sm_103f`), attention backward flags, and schedule synthesis snippets, see [references/attention-and-targets.md](https://ologan.com/skills/sleek-kernels/references/attention-and-targets.md).
- For specialized CuTe-AOT Blackwell modules (`sleek.ssm`, `sleek.quant`, `sleek.splitk`, `sleek.mla`, `sleek.blockwise_fp8`, `sleek.tma_reduce`) and zero-copy `sleek.torch` interop, see [references/specialized-modules.md](https://ologan.com/skills/sleek-kernels/references/specialized-modules.md).

---

## Standard Kernel Workflow (Zero-Cost CPU -> Local GPU -> Cloud)

### 1. Scaffold & Author

```bash
sleek doctor --no-gpu                    # sanity check environment without a GPU
sleek init attention my_attn.py          # Tier 1 custom attention starter
sleek init external my_kernel.py         # Tier 3 custom CuTe DSL starter
```

Minimal `@kernel` example:
```python
import sleek
from sleek.dsl import BF16, dims, kernel, stdlib

M, N, K = dims(M=None, N=None, K=None)

@kernel(target="sm_120a")
def linear_silu(a: BF16[M, K], b: BF16[N, K]):
    return {"c": BF16(stdlib.silu(a @ b.T))}

fn = sleek.compile(linear_silu, use_tuned=True)    # optional TuneCache lookup
fn(a=a, b=b, c=c)                                  # accepts sleek.Tensor or zero-copy CUDA torch.Tensor
print(sleek.explain(linear_silu))                  # polymorphic across Program, AttentionVariant, ExternalKernel, ...
```

### 2. Explain & Static CPU Preflight (`$0.00`)

```bash
sleek explain my_attn.py --target sm_100f
sleek inspect my_attn.py --target sm_100f          # REG, STACK == 0, sleek-ptx fence_lint, GLIBC <= 2.39, SASS mix
sleek lint path/to/kernel.ptx --target sm_100f     # lint any .ptx/.cubin/.o/.so/.py
sleek-ptx check kernel.cubin --max-stack 0 --strict --sarif
sleek verify-port --ref ref.ptx --port port.ptx --live --shape 1024 --dtype bfloat16 --record-out port_record.json
```

*(See `sleek-ptx` for all 27 `SLK-*` rules, TorchInductor cache scanning, and `sleek-ptx mcp` stdio setup.)*

### 3. Verify & Benchmark Locally (`$0.00`)

```bash
sleek verify my_attn.py --backend local --write-record
sleek bench my_attn.py --backend local --reps 40
```

- Confirm torch-free behavior with `SLEEK_DSL_BLOCK=torch` when developing core kernels.
- Warm cold CuTe AOT and PTX caches in parallel on CPU (`sleek aot warm` / `sleek.aot.warm(...)` / `sleek.ptx.compile_ptx_batch(...)`) and manage the 2-level CAS via `sleek cache {status,gc,export,import}` before sequential GPU tests so GPU runs hit a 100% warm cache.
- Use `sleek verify`, `sleek.check` (torch-free ULP/bitwise/rel-L2 parity + edge-shape probes), `sleek.bench` / `sleek bench MOD.py::FN` (interleaved A/B + 95% CI + roofline + SVG), `sleek.probe` / `sleek.bisect` (in-graph numerics telescope & bit-exact DAG bisect), and `sleek.cuda.time_graph(fn, flush_l2_mb=64)` for controlled local checks and timings.
- Load `sleek-perf-profiling` before v2 optimization (`nsys --cuda-graph-trace=node`, `ncu` with `SLEEK_LINEINFO=1`, PDL/CLC/L2 persistence rules, and `sleek.numa` PCIe locality).

### 4. Verify, Compare & Autotune on Modal B200 / B300 (Pennies, Batched)

Always preview cost first (`--dry-run` or `sleek forecast --to B200`) and pass a hard `--max-usd` cap (load `sleek-modal-preflight` before paid or multi-minute runs):

```bash
sleek forecast --to B200 my_attn.py
sleek verify my_attn.py --backend modal:B200 --dry-run
sleek verify my_attn.py --fwd-bwd --backend modal:B300 --bench-dims T=2048 --max-usd 0.50
sleek compare my_attn.py --targets sm_100f,sm_103f --backend modal:B300 --max-usd 0.50
sleek tune my_attn.py --backend modal:B200 --max-usd 0.50
sleek run train.py --gpu B200 --max-usd 0.50 --dry-run
```

- `sleek tune` compiles candidate schedules in parallel on CPU, prunes spills and duplicate PTX for `$0.00`, and packs every survivor into **one** Modal container with interleaved `A/B/C/C/B/A` CUDA-graph timing and 95% CIs.
- `VerdictCache` skips redundant remote launches when `.so`, PTX, inputs, and oracle are unchanged (`--fresh` to override). Check cumulative spend anytime with `sleek spend`.

### Key Sequence, Prefill & Workspace Primitives (`v0.3.1`)

- **Chunked-prefill `causal_conv1d` state continuity (`sleek.ssm`, also via `sleek.ops.ssm`):** `causal_conv1d(..., conv_state_in=..., conv_state_out=...)` carries history zero-copy in-place across chunks (exact same-buffer aliasing allowed when shape and dtype match; not supported with `doc_id`). `causal_conv1d_extract_state(..., conv_state_in=...)` performs race-free `T < K - 1` left-shift + append (and `T == 0` copy) even when `conv_state` aliases `conv_state_in`.
- **Batched 4D causal GQA prefill (`sleek.models.attention.prefill`):** Supports 4D `B >= 1` `"bhsd"`/`"bshd"` KV caches with 3D/4D `q` (`[B, T, H_q*D]` / `[B, T, H_q, D]`) and device-resident `pos_dev` (`pos_dev[1]` lockstep or per-sequence `pos_dev[B]`, with `q_offset=0` and `window=0`) for 100% `CUDAGraph`-capturable continuous-batch chunked prefill.
- **Zero-copy `GDPWorkspace.slice_for`, batched Top-K & bounded gather:** `GDPWorkspace.slice_for(batch_size, seq_len)` returns a zero-allocation `CUDAGraph`-safe view whenever `batch_size * nchunks_need <= self.batch_size * self.nchunks`. `sleek.algorithms.batched_topk` provides segmented top-k (values, paired values, or `int32`/`int64` indices), and `sleek.algorithms.gather_rows_bounded(..., out=...)` / `scatter_rows_bounded(dst, src, indices, ...)` run zero-host-sync ragged row gathers/scatters over `Bounded(data, count)` indices (pre-allocate `out=` for `gather_rows_bounded` when capturing; `scatter_rows_bounded` writes into `dst` in-place).

---

## Further Reading

- Online docs: `https://ologan.com/docs/`
- Repository guides: `docs/guides/first-kernel.md`, `docs/guides/architecture.md`, `docs/guides/custom-attention.md`, `docs/guides/remote-modal.md`, `docs/reference/cli.md`
- Runnable showcases: `showcases/05-custom-attention-research/`, `showcases/06-autotune-blackwell/`, `showcases/07-flex-attention-blackwell/`
