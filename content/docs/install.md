---
title: "Install"
navTitle: "Install"
description: "Install ologan-sleek and sleek-ptx from wheels or build from source on Linux x86_64 and aarch64."
group: "start"
weight: 10
---

Most users only install **`ologan-sleek`** (which includes `sleek-ptx` automatically). If you only want static PTX
linting with zero dependencies, you can install **`sleek-ptx`** on its own:

<div class="table-wrap">
<table class="pkg-table">
  <thead>
    <tr>
      <th>PyPI package</th>
      <th>Import / CLI</th>
      <th>Wheel size</th>
      <th>What it includes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>ologan-sleek</code><span class="pkg-ver">{{< fact "version" >}}</span></td>
      <td><code>sleek</code></td>
      <td>{{< fact "wheel_mb_str" >}}</td>
      <td>Rust/PyO3 runtime, CUDA 13.5 locality domains &amp; parameterised graphs, Schema-3 records, CuTe DSL generator, unified <code>sleek.kernel</code>, <code>sleek.attention</code>, <code>sleek.ops</code> (<code>PagedKVCache</code>, SSM, Split-K, Stream-K, MLA, FP8 blockwise, CUB algorithms), <code>sleek.memory</code>, <code>sleek.target</code>/<code>sleek.ptx</code>, <code>sleek.aot</code> + 2-level CAS, <code>sleek.lint</code>, <code>sleek.bench</code>/<code>check</code>/<code>probe</code>/<code>bisect</code>, static-slab autograd, differentiable <code>sleek.torch</code>, bundled Agent Skills, remote GPU runner, and CLI &mdash; <strong>includes <code>sleek-ptx</code></strong>.</td>
    </tr>
    <tr>
      <td><code>sleek-ptx</code><span class="pkg-ver">{{< fact "ptx_version" >}}</span></td>
      <td><code>sleek_ptx</code><br><code>sleek-ptx</code></td>
      <td>{{< fact "ptx_wheel_kb_str" >}}</td>
      <td>Standalone static PTX sync checker and fingerprinter (pure Python, stdlib only).</td>
    </tr>
  </tbody>
</table>
</div>

One `manylinux_2_28` {{< term "abi3" >}} wheel per architecture (`x86_64`, `aarch64`) works across Python 3.11 and later.
Install prebuilt wheels below, or build from source ([Building from source](#building-from-source)).

## What you need

| To... | You need |
|---|---|
| {{< zone "cpu" "Local CPU" >}}<br>Use CPU tools (PTX checks, host tensors, flat tensor files, memory plans) | Linux on `x86_64` or `aarch64` with glibc 2.28 or later.<br>CPython 3.11 or later. |
| {{< zone "gpu" "Local GPU" >}}<br>Place tensors on a GPU and launch kernels | An NVIDIA GPU and its driver (`libcuda.so.1`);<br>no CUDA toolkit. |
| {{< zone "cpu" "Local CPU (AOT)" >}}<br>Compile portable `.so` kernels | Included out of the box with `ologan-sleek` (bundles pinned CuTe DSL `{{< fact "cutlass_dsl_version" >}}`).<br>Compiles offline on CPU; running locally on a GPU requires a CUDA 13-capable driver. |
| {{< zone "remote" "Remote · Modal GPU" >}}<br>Run on rented B200 / B300 | The `[remote]` (or `[all]`) extra + `modal setup`. Ships only your local `.so` bundle with a hard USD cap. |

The kernels target NVIDIA Blackwell: Blackwell GeForce cards ({{< term "sm_120a" >}}), B200 ({{< term "sm_100f" >}} / {{< term "sm_100a" >}}), and B300
({{< term "sm_100f" >}} zero-recompile or native {{< term "sm_103f" >}}). The {{< term "ptx" >}} checks read PTX from any architecture.

## From prebuilt wheels (fastest)

Install from PyPI on any Linux `x86_64` or `aarch64` machine (Python 3.11+):

{{< install-bar id="install-cmd-docs" >}}

```bash
# Full stack: runtime + CuTe DSL AOT compiler + sleek-ptx + CLI (no GPU or PyTorch required)
pip install ologan-sleek

# Add Modal SDK for penny-scale remote B200 / B300 .so runs
pip install "ologan-sleek[remote]"

# Optional Rust Hugging Face tokenizers (tokenizers>=0.20,<2; works with both 0.x and 1.0+ CompiledTokenizer)
pip install "ologan-sleek[tokenizer]"

# Or install the standalone stdlib static PTX verifier & MCP server on any OS
pip install sleek-ptx
```

Verify from the command line without touching a GPU:

```bash
sleek --version
sleek doctor --no-gpu
sleek explain bf16_gemm --target sm_100f
sleek lint path/to/kernel.ptx --target sm_100f
```

## Agent Skills (Try Sleek with a Coding Agent)

Paste [`https://ologan.com/skill.md`](/skill.md) into Claude Code, Codex, Cursor, or Antigravity to let your agent
detect your OS and GPU, ask before installing into an isolated virtual environment, and run a tailored 60-second
demonstration:

{{< install-bar id="install-agent-cmd" cmd="npx skills add ologan/sleek" >}}

`ologan-sleek` also bundles all **7 Agent Skills** (`sleek-quickstart`, `sleek-ptx`, `sleek-kernels`,
`sleek-autograd-runtime`, `sleek-perf-profiling`, `sleek-modal-preflight`, and `sleek-adversarial-review`)
version-locked inside the wheel:

```bash
sleek skills install             # installs into .agents/skills/ (default)
sleek skills install --claude    # installs into .claude/skills/
sleek skills install --all       # installs into both .agents/skills/ and .claude/skills/
sleek skills install --global    # installs into user home (~/.agents/skills/ or ~/.claude/skills/)
```

Browse all seven raw URLs and companion references on the [Agent Skills directory](/docs/skills/).

Or build wheels locally (see [Building wheels](/docs/building-wheels/)) and install from `dist/`:

```bash
pip install --no-index --find-links dist ologan-sleek sleek-ptx
```

## Check the installation

This runs anywhere, with or without a GPU:

```python
import sleek
import sleek_ptx  # noqa: F401  (the PTX checks; the command line is `sleek-ptx`)

print("sleek", sleek.__version__)
print("GPU available:", sleek.cuda.is_available())
```

`is_available()` asks the driver how many devices it sees. Without a driver, or with `CUDA_VISIBLE_DEVICES` empty, it
prints `False`, and everything that stays on the host still works.

**Lazy imports (when `cutlass.cute` loads):** `import sleek` (and `import sleek.dsl`) loads only the Python standard
library; the Rust CUDA runtime loads on first `sleek.cuda` access, and NumPy loads on first `sleek.Tensor` use.
`cutlass.cute` (`nvidia-cutlass-dsl`) is imported **only on a compile cache miss** (compiling a new kernel or a new
toolchain stamp) &mdash; never when loading cached or AOT-compiled `.so` kernels.

## Building from source

For development, or to try the tree as it is:

```bash
git clone https://github.com/ologan/sleek.git && cd sleek
make sync     # uv builds both packages, editable, with the development tools
make test     # the CPU tests: no compiler, no GPU
```

`make sync` needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain; `rust-toolchain.toml` names the version and
`rustup` picks it up. `CONTRIBUTING.md`, at the root of the repository, describes the layout and what a change needs.
