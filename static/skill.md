---
name: sleek-quickstart
description: >-
  Interactive, safe onboarding guide for trying Sleek (`ologan-sleek` /
  `sleek-ptx`) with an AI agent: probes OS, Python, and NVIDIA GPU
  architecture first, asks before creating a virtual environment or installing
  packages, runs a tailored 60-second demo (CPU-only PTX audit, local Blackwell
  GPU kernel/PyTorch/autograd demo, or dry-run Modal B200/B300 preview), and
  installs the full 7-skill Blackwell toolkit.
---

# Try Sleek in 2 Minutes (Interactive Agent Quickstart)

Use this skill when a user pastes this URL or asks you to install and try **Sleek** (`ologan-sleek` / `sleek-ptx`), NVIDIA Blackwell GPU infrastructure built on CUDA 13.5, CUTLASS, and NVIDIA CuTe DSL 4.9.1.

- Website & docs: `https://ologan.com/` (`https://ologan.com/docs/skills/`)
- Source repository: `https://github.com/ologan/sleek` (BSD-3-Clause)
- Canonical quickstart URL: `https://ologan.com/skill.md`

## Core Guardrails (Read First)

1. **Inspect before installing:** Never modify global Python, run `curl | bash`, or install packages without first probing the environment and confirming the plan with the user.
2. **Isolate cleanly:** Prefer an isolated virtual environment (`uv venv` or `python3 -m venv .venv-sleek`) inside the working directory or a user-chosen path.
3. **Zero surprise cloud spend:** Default to `$0.00` local CPU or local GPU demos. Never run a paid Modal B200/B300 job without previewing cost (`--dry-run`), passing a hard `--max-usd` cap, and receiving explicit user approval.
4. **Adapt to the user's hardware:** Sleek's execution kernels target NVIDIA Blackwell (`sm_120a`/`sm_121a` GeForce/DGX Spark, `sm_100*` B200, `sm_103*` B300), **but** `sleek-ptx` (94 KB stdlib static PTX verifier + MCP server) and Sleek's CPU AOT planning/inspection work on **any** machine with zero GPU.

---

## Step 1 — Read-Only Environment Probe (Run First, Zero Side Effects)

Run a single non-destructive probe to detect OS, CPU arch, Python version, package manager, GPU compute capability, and Modal availability:

```bash
python3 - <<'PY'
import platform, shutil, subprocess

print("os:", platform.system(), platform.machine(), platform.release())
print("python:", platform.python_version())
print("uv:", shutil.which("uv") or "not found")
print("pip:", shutil.which("pip") or shutil.which("pip3") or "not found")
print("modal:", shutil.which("modal") or "not found")

smi = shutil.which("nvidia-smi")
if smi:
    r = subprocess.run(
        [smi, "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    print("gpu:", r.stdout.strip() or r.stderr.strip())
else:
    print("gpu: none detected")
PY
```

Classify the machine from the probe output:

| Detected Environment | Recommended Package | Best 60-Second Demo |
|---|---|---|
| **macOS, Windows, non-Blackwell GPU, or CPU-only** | `sleek-ptx` (94 KB, pure stdlib, any OS) — or `ologan-sleek` on Linux `x86_64`/`aarch64` for CPU-only `explain` / `lint` | **Path 1:** Static PTX/cubin/TorchInductor audit + `sleek-ptx mcp` setup |
| **Linux + Local Blackwell GPU** (`compute_cap` `12.0`, `12.1`, `10.0`, or `10.3`) | `ologan-sleek` (~5.7 MB wheel, bundles `sleek-ptx` + CuTe DSL 4.9.1 AOT stack; requires Python `>= 3.11`) | **Path 2:** Live `@kernel` compile + `sleek verify` + `time_graph` (or `sleek.torch` / `ag.Trainer`) |
| **Linux without local Blackwell GPU, has Modal** | `ologan-sleek[remote]` (adds `modal>=1.0,<2`) | **Path 3:** CPU AOT preflight (`0 B` spills) + `--dry-run` B200/B300 preview |

---

## Step 2 — Confirm Plan & Install into an Isolated Virtual Environment

Summarize what you detected in 2–3 lines, recommend the matching package and demo track, and **ask the user for confirmation** before creating a virtual environment and installing.

Once approved, create an isolated environment (prefer `uv` if installed, else `python3 -m venv`):

```bash
# Option 1 (uv)
uv venv .venv-sleek --python 3.12
# Option 2 (stdlib venv, requires Python >= 3.11)
python3 -m venv .venv-sleek
```

Install the confirmed package inside `.venv-sleek`:

```bash
# Path 1 (any OS, zero GPU, pure-stdlib PTX verifier & MCP server — 94 KB)
.venv-sleek/bin/pip install sleek-ptx

# Path 2 (Linux x86_64/aarch64: full Sleek runtime, @kernel DSL, CuTe DSL 4.9.1, sleek-ptx)
.venv-sleek/bin/pip install ologan-sleek

# Path 3 (adds Modal SDK for penny-scale remote B200/B300 .so runs)
.venv-sleek/bin/pip install "ologan-sleek[remote]"
```

Verify the install immediately (works with or without a GPU):

```bash
.venv-sleek/bin/sleek-ptx --version
# If ologan-sleek was installed:
.venv-sleek/bin/sleek --version
.venv-sleek/bin/sleek doctor --no-gpu
```

---

## Step 3 — Run the Tailored 60-Second "Aha" Demo (`$0.00`)

### Path 1 — Any OS / CPU-Only (`sleek-ptx` & CPU Preflight)

1. List the 27 static Blackwell PTX rules and audit a live PTX snippet (or any `.ptx` / `.cubin` / TorchInductor cache directory the user already has):
   ```bash
   .venv-sleek/bin/sleek-ptx rules
   ```
2. If the user has `.ptx`, `.cubin`, `.so`, or `/tmp/torchinductor_$USER` artifacts locally, offer to run:
   ```bash
   .venv-sleek/bin/sleek-ptx check path/to/kernel.ptx --max-stack 0
   # or scan TorchInductor / Helion caches:
   .venv-sleek/bin/sleek-ptx check --inductor-cache /tmp/torchinductor_$USER
   ```
3. If `ologan-sleek` is installed on Linux, demonstrate zero-GPU kernel inspection & schedule planning:
   ```bash
   .venv-sleek/bin/sleek explain bf16_gemm --target sm_100f
   ```
4. Offer to show the 5-line JSON snippet to wire **`sleek-ptx mcp`** (pure-stdlib stdio MCP server with `ptx_check`, `ptx_lint`, `ptx_rules`, `ptx_fingerprint`, `ptx_pdl_lint`) into Claude Code, Cursor, or Codex.

### Path 2 — Local Blackwell GPU (`sm_120a` / `sm_121a` / `sm_100a` / `sm_103a`)

1. Verify active GPU, driver API, and bundled Schema-3 verification records:
   ```bash
   .venv-sleek/bin/sleek doctor
   ```
2. Run a self-contained 10-line fused `@kernel` compile, NumPy parity check, and CUDA-Graphed timing:
   ```bash
   .venv-sleek/bin/python - <<'PY'
   import numpy as np
   import sleek
   from sleek.dsl import BF16, dims, kernel, stdlib

   M, N, K = dims(M=None, N=None, K=None)

   @kernel(target=sleek.target.resolve_target())
   def linear_silu(a: BF16[M, K], b: BF16[N, K]):
       return {"c": BF16(stdlib.silu(a @ b.T))}

   print(sleek.explain(linear_silu))
   fn = sleek.compile(linear_silu)

   rng = np.random.default_rng(0)
   a_np = rng.standard_normal((128, 256)).astype(np.float32)
   b_np = rng.standard_normal((256, 256)).astype(np.float32)
   a = sleek.from_numpy(a_np).to(dtype=sleek.bfloat16).to("cuda")
   b = sleek.from_numpy(b_np).to(dtype=sleek.bfloat16).to("cuda")
   c = sleek.empty((128, 256), dtype=sleek.bfloat16, device="cuda")

   fn(a=a, b=b, c=c)
   sleek.cuda.synchronize()
   mm = a_np @ b_np.T
   ref = mm / (1.0 + np.exp(-mm))
   got = c.to("cpu").to(dtype=sleek.float32).numpy()
   max_err = float(np.max(np.abs(got - ref)))
   rep = sleek.cuda.time_graph(lambda: fn(a=a, b=b, c=c), flush_l2_mb=64)
   print(f"max_abs_err={max_err:.4f}  median_us={rep.median_ms * 1000.0:.1f}")
   PY
   ```
3. Mention the next 1-line explorations depending on the user's workflow:
   - **PyTorch drop-in (zero copy):** `import sleek.torch as st` (`st.attention`, `st.mamba2_ssd_chunk_scan`, `st.linear_cross_entropy`, `st.fp8_blockwise_gemm`).
   - **Zero-PyTorch static-slab autograd & tooling:** `sleek init autograd my_train.py`, `sleek lint`, `sleek bench`, `sleek forecast --to B200`.
   - **Custom Blackwell attention:** `sleek init attention my_attn.py`.

### Path 3 — Remote Blackwell on Modal B200 / B300 (Preview First)

1. Scaffold and inspect a kernel **entirely on CPU (`$0.00`)**:
   ```bash
   .venv-sleek/bin/sleek init attention my_attn.py
   .venv-sleek/bin/sleek explain my_attn.py --target sm_100f
   .venv-sleek/bin/sleek inspect my_attn.py --target sm_100f
   ```
2. Preview the Modal B200 run without spending credits:
   ```bash
   .venv-sleek/bin/sleek verify my_attn.py --backend modal:B200 --dry-run
   ```
3. Only if the user explicitly approves spending a few cents on Modal, run with a hard budget cap (e.g., `--max-usd 0.25`) and load `sleek-modal-preflight` for multi-minute or custom Modal sweeps.

---

## Step 4 — Install the Full 7-Skill Blackwell Toolkit

Once the demo succeeds, offer to install all 7 bundled Sleek skills into the user's project or home directory so AI agents retain deep Blackwell expertise:

```bash
# From the installed ologan-sleek wheel (version-locked):
.venv-sleek/bin/sleek skills install --all          # installs to .agents/skills/ and .claude/skills/
# Or globally:
.venv-sleek/bin/sleek skills install --all --global

# Or via the open Skills CLI from GitHub (no Python install needed):
npx skills add ologan/sleek
```

### Complete Public Skill Directory

Every skill is also reachable directly as raw Markdown (for pasting to any AI agent):

| Skill | Best For | Short URL (`ologan.com`) |
|---|---|---|
| `sleek-quickstart` | Interactive install & 60-second demo | `https://ologan.com/skill.md` |
| `sleek-ptx` | Static PTX/SASS/TorchInductor CI gate & MCP server (any OS) | `https://ologan.com/skills/sleek-ptx.md` |
| `sleek-kernels` | `@kernel` DSL, custom attention, CPU preflight, `sleek.torch` | `https://ologan.com/skills/sleek-kernels.md` |
| `sleek-autograd-runtime` | Zero-PyTorch static-slab autograd, CUDA 13.5 graphs, serving, DDP | `https://ologan.com/skills/sleek-autograd-runtime.md` |
| `sleek-perf-profiling` | Blackwell `nsys`/`ncu`, multi-regime roofline, PDL, L2, CUDA 13.5 | `https://ologan.com/skills/sleek-perf-profiling.md` |
| `sleek-modal-preflight` | 8-gate Go/No-Go checklist for Modal B200/B300 runs | `https://ologan.com/skills/sleek-modal-preflight.md` |
| `sleek-adversarial-review` | Iterative adversarial code/plan audit for CuTe DSL, PTX & graphs | `https://ologan.com/skills/sleek-adversarial-review.md` |

GitHub raw mirror for any skill:
`https://raw.githubusercontent.com/ologan/sleek/main/.agents/skills/<skill-name>/SKILL.md`
