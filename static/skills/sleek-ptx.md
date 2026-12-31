---
name: sleek-ptx
description: >-
  Audit NVIDIA Blackwell and CUDA PTX, cubin, fatbin, `.so`, or TorchInductor /
  Helion caches with `sleek-ptx` (94 KB pure-Python stdlib static verifier,
  zero GPU required): 27-rule `SLK-*` sync/TMA/tcgen05/PDL/spill checks, OASIS
  SARIF 2.1.0 CI gating, register-erased PTX fingerprinting, cross-card
  `sleek verify-port`, and the `sleek-ptx mcp` stdio server.
---

# Static Blackwell PTX Verification, CI Gating & MCP (`sleek-ptx`)

Use this skill when auditing `.ptx`, `.cubin`, `.o`, `.so`, `.fatbin`, or TorchInductor/Helion kernel caches, setting up CI regression gates, checking cross-card kernel ports, or connecting the `sleek-ptx` MCP server to an AI agent.

- **Zero dependencies, zero GPU required:** `sleek-ptx` is an ~94 KB pure-Python (`py3-none-any`) standard-library package that runs on Linux, macOS, and Windows (Python `>= 3.11`).
- **Rule catalog:** `https://ologan.com/docs/ptx-rules/`

## 1. Install

```bash
pip install sleek-ptx
sleek-ptx --version
```

*(If `ologan-sleek` is already installed, `sleek-ptx` is included automatically.)*

## 2. Core CLI Workflows (`$0.00` CPU)

### Audit PTX, Cubins, Shared Libraries & TorchInductor / Helion Caches
```bash
# List all 27 stable SLK-* rules (24 errors + 3 advisory remarks)
sleek-ptx rules

# Gate PTX / cubin / .so files with 0-byte register spill budget
sleek-ptx check build/*.ptx --max-stack 0

# Escalate advisory rules (SLK-FENCE-002, SLK-TCGEN05-005, SLK-TCGEN05-007) to errors
sleek-ptx check build/*.cubin --max-stack 0 --strict

# Emit OASIS SARIF 2.1.0 for GitHub Code Scanning
sleek-ptx check build/*.ptx --max-stack 0 --sarif > sleek-ptx.sarif

# Scan PyTorch TorchInductor / Helion cache directories (add --anti-hack for agent integrity checks)
sleek-ptx check --inductor-cache /tmp/torchinductor_$USER
sleek-ptx check --inductor-cache /tmp/torchinductor_$USER --anti-hack

# Filter specific rule IDs
sleek-ptx check kernel.ptx --rules SLK-FENCE-001,SLK-TCGEN05-008
```

Exit codes: `0` = all passed, `1` = one or more rule/spill failures, `2` = usage/I/O/missing CUDA tool error.

### Register-Erased Fingerprinting, Diffing & SASS Inspection
```bash
# Stable register-erased PTX fingerprint (ignores arbitrary register renumbering)
sleek-ptx fingerprint kernel.ptx

# Diff two PTX builds structurally
sleek-ptx diff old.ptx new.ptx

# Inspect SASS instruction mix, register pressure, and local/stack spill bytes (uses nvdisasm/cuobjdump if available)
sleek-ptx sass kernel.cubin
sleek-ptx symbols libkernels.so
```

### What the 27 `SLK-*` Rules Catch
- **Async proxy & TMA fences (`SLK-FENCE-*`):** Missing `fence.proxy.async.shared::cta` / `fence.proxy.tensormap::generic` around TMA, WGMMA, and `tcgen05` loads/stores; `bar.warp.sync` advisory (`SLK-FENCE-002`).
- **`mbarrier` lifecycle (`SLK-MBAR-*`):** Un-elected `elect.sync` arrivals, missing `expect_tx`, arrival-count/phase mismatches, and `mbarrier.init` / `try_wait.parity` hazards.
- **Blackwell `tcgen05` TMEM lifecycle (`SLK-TCGEN05-*`):** Missing `tcgen05.alloc`/`dealloc`, missing `tcgen05.wait::st` before tensor-memory reuse, TMEM SF/accumulator WAR hazards (`SLK-TCGEN05-008`), and advisory `tcgen05.wait::ld` padding checks (`SLK-TCGEN05-005`, `SLK-TCGEN05-007`).
- **Named barriers & divergence (`SLK-BAR-*`):** Mismatched named barrier thread counts, divergent barrier traps, and loop back-edge shared-memory WAR races (`SLK-BAR-002`).
- **PDL ordering (`SLK-PDL-*`):** Missing `griddepcontrol.wait` before global reads or premature `griddepcontrol.launch_dependents` in Programmatic Dependent Launch kernels.
- **Spills, ISA hygiene & anti-reward-hacking (`SLK-SPILL-*`, `SLK-ISA-*`, `SLK-AGENT-*`):** Register spills (`--max-stack 0`), mismatched arch targets, and `--anti-hack` detection (`SLK-AGENT-001`/`002`) of no-op/stubbed or timer-gated kernels in agent evaluation harnesses.

## 3. GitHub Actions CI Gate

Drop Sleek's reusable action directly into `.github/workflows/ptx-audit.yml`:

```yaml
- uses: ologan/sleek/.github/actions/sleek-ptx-check@main
  with:
    files: "build/**/*.ptx"
    max-stack: "0"
    upload-sarif: "true"
```

## 4. MCP Server for AI Agents (`sleek-ptx mcp`)

`sleek-ptx mcp` runs a zero-dependency JSON-RPC 2.0 stdio MCP server exposing 5 tools:
- `ptx_check` — full rule + spill audit (supports file paths, raw PTX text, `--strict`, `--anti-hack`, `--max-stack`)
- `ptx_lint` — detailed fence/mbarrier/tcgen05 diagnostics
- `ptx_rules` — list/describe all 27 `SLK-*` rules
- `ptx_fingerprint` — register-erased canonical PTX fingerprint
- `ptx_pdl_lint` — PDL `griddepcontrol` ordering & `entry_wait_ok` verification

Configure in Claude Code, Cursor, or Codex MCP settings:

```json
{
  "mcpServers": {
    "sleek-ptx": {
      "command": "sleek-ptx",
      "args": ["mcp"]
    }
  }
}
```

*(If installed inside a virtual environment, point `"command"` to `/path/to/.venv/bin/sleek-ptx`.)*

## 5. Unified Repo Linting & Cross-Card Port Verification (with `ologan-sleek`)

When `ologan-sleek` is installed, run `sleek lint` (71 rules uniting all 27 `sleek-ptx` checks with Python/DSL/AOT rules, `--fix`, and SARIF) or pair static PTX checks with adversarial numerical port verification:

```bash
sleek verify-port \
  --ref ref.ptx --port port.ptx \
  --live --shape 1024 --dtype bfloat16 \
  --record-out port_record.json
```

`sleek verify-port` diffs PTX fingerprints, runs adversarial inputs (normals, signed zeros, subnormals, wide-range values, optional non-finite) with NaN-safe byte-exact SHA-256 digests and ULP bounds, and emits Markdown reports and Schema-3 port records (`same_bytes_as_ref` / `within_bound_of_ref`). Pass `--ref-backend` / `--port-backend` (`local`, `modal:B200`, `modal:B300`), `--modal-max-usd`, `--dry-run-plan`, or `--spec PATH` for cross-card manifests.
