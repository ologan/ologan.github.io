#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast (<1s) stdlib-only AST linter for mechanical Sleek GPU/DSL hygiene hazards.

Catches recurring mechanical show-stoppers deterministically before spending
review cycles:
  - E001 [HIGH]: `from __future__ import annotations` in a CuTe kernel module
  - E002 [HIGH]: `inline_ptx(..., has_side_effects=False)` on stateful/memory/sync PTX
  - E003 [HIGH]: Top-level `torch` or `cutlass` import in core `python/sleek/`
  - E004 [HIGH]: Private `sleek.*._*` or `sleek_ptx.*._*` import (`--experiments`)
  - E005 [HIGH]: Stream-zero collapse (`stream or 0`, `0 if stream is None`)
  - W001 [MED]:  Unwrapped `.copy_()` / `.zero_()` / `.fill_()` / `.contiguous()` inside a
                 `stream=` function outside `with ...stream(...):` / `_allocation_stream(...)`
  - W002 [MED]:  Direct `.dtype.name` attribute access (breaks on `torch.Tensor` — use `dtype_name()`)
  - W003 [MED]:  Dynamic shift (`<<` / `>>`) inside `@cute.jit` / `@cute.kernel` (check bitwidth UB)
  - W004 [MED]:  `.launch(...)` / `.call(...)` on a custom AOT launcher without `keep_tensors=`
                 when file uses/defines `CuteAotLauncher` / `QuantAotLauncher` / `ScalarAotLauncher`
  - W005 [MED]:  `== 0` comparison on `stack_bytes` / `local_bytes` without nearby `bool` guard

Usage:
  python3 lint_gpu_hygiene.py path/to/file.py path/to/dir/
  python3 lint_gpu_hygiene.py --repo . --diff HEAD
  python3 lint_gpu_hygiene.py --repo . --diff HEAD --experiments
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import subprocess
from dataclasses import dataclass

STATEFUL_PTX_RE = re.compile(
    r"\b("
    r"ld\.|st\.|bar\.|barrier\.|shfl\.|redux\.|atom\.|red\.|mbarrier\.|"
    r"cp\.async|griddepcontrol\.|clusterlaunchcontrol\.|fence\.|membar\.|"
    r"tcgen05\.|wgmma\.|elect\.sync|vote\.|nanosleep|trap|brkpt|exit"
    r")\b"
)

STREAM_CTX_NAMES = {
    "stream",
    "_allocation_stream",
    "scoped_stream",
    "use_stream",
}

HOST_MUTATING_TENSOR_METHODS = {"copy_", "zero_", "fill_", "contiguous"}

AOT_LAUNCHER_HINTS = (
    "CuteAotLauncher",
    "QuantAotLauncher",
    "ScalarAotLauncher",
    "get_cached_aot_launcher",
)


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str  # HIGH | MEDIUM
    path: str
    line: int
    message: str


def _is_safe_shift_rhs(node: ast.expr) -> bool:
    """Return True if a shift RHS is a compile-time constant or explicitly bit-masked."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and 0 <= node.value < 64:
        return True
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        fn = node.func
        fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fname in {"Int32", "Uint32", "Int64", "Uint64", "Int16", "Uint16", "Int8", "Uint8", "int"}:
            return _is_safe_shift_rhs(node.args[0])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        for side in (node.left, node.right):
            if _is_small_mask(side):
                return True
    return False


def _is_small_mask(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and 0 < node.value <= 63:
        return True
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        return _is_small_mask(node.args[0])
    return False


def _is_cute_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    if isinstance(dec, ast.Attribute) and dec.attr in {"jit", "kernel"}:
        return True
    if isinstance(dec, ast.Name) and dec.id in {"jit", "kernel"}:
        return True
    return False


def _is_stream_with_item(item: ast.withitem) -> bool:
    ctx = item.context_expr
    if isinstance(ctx, ast.Call):
        fn = ctx.func
        if isinstance(fn, ast.Name) and fn.id in STREAM_CTX_NAMES:
            return True
        if isinstance(fn, ast.Attribute) and fn.attr in STREAM_CTX_NAMES:
            return True
    return False


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [
            v.value
            for v in node.values
            if isinstance(v, ast.Constant) and isinstance(v.value, str)
        ]
        return " ".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left)
        right = _const_str(node.right)
        if left is not None or right is not None:
            return f"{left or ''} {right or ''}"
    return None


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _has_stream_param(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    all_args = (
        list(fn.args.posonlyargs)
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
    )
    return any(a.arg in {"stream", "eff_stream", "stream_handle"} for a in all_args)


def _is_core_sleek_path(path: pathlib.Path) -> bool:
    parts = path.parts
    for i in range(len(parts) - 1):
        if parts[i] == "python" and parts[i + 1] == "sleek":
            return True
    return False


def lint_file(
    path: pathlib.Path,
    *,
    experiments: bool = False,
    changed_lines: set[int] | None = None,
) -> list[Finding]:
    try:
        src = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return []

    findings: list[Finding] = []
    spath = str(path)
    is_core = _is_core_sleek_path(path)
    has_cute_fn = False
    future_ann_lines: list[int] = []
    uses_aot_launcher = any(tok in src for tok in AOT_LAUNCHER_HINTS)

    def _emit(code: str, severity: str, line: int, msg: str) -> None:
        if changed_lines is not None and line not in changed_lines:
            return
        findings.append(Finding(code, severity, spath, line, msg))

    # Pass 1: top-level imports (E001, E003, E004)
    for node in tree.body:
        if isinstance(node, ast.If) and _is_type_checking_if(node):
            continue
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "__future__" and any(a.name == "annotations" for a in node.names):
                future_ann_lines.append(node.lineno)
            if is_core and (
                mod == "torch"
                or mod.startswith("torch.")
                or mod == "cutlass"
                or mod.startswith("cutlass.")
            ):
                _emit(
                    "E003",
                    "HIGH",
                    node.lineno,
                    f"Top-level import from `{mod}` in core `python/sleek/` (must be lazy).",
                )
            if experiments and (
                mod.startswith("sleek.") or mod == "sleek" or mod.startswith("sleek_ptx")
            ):
                if any(seg.startswith("_") for seg in mod.split(".")):
                    _emit(
                        "E004",
                        "HIGH",
                        node.lineno,
                        f"Private Sleek module import `from {mod} import ...` in experiments.",
                    )
                for alias in node.names:
                    if alias.name.startswith("_"):
                        _emit(
                            "E004",
                            "HIGH",
                            node.lineno,
                            f"Private Sleek symbol import `from {mod} import {alias.name}` in experiments.",
                        )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if is_core and (
                    name == "torch"
                    or name.startswith("torch.")
                    or name == "cutlass"
                    or name.startswith("cutlass.")
                ):
                    _emit(
                        "E003",
                        "HIGH",
                        node.lineno,
                        f"Top-level `import {name}` in core `python/sleek/` (must be lazy).",
                    )
                if experiments and (name.startswith("sleek.") or name.startswith("sleek_ptx.")):
                    if any(seg.startswith("_") for seg in name.split(".")):
                        _emit(
                            "E004",
                            "HIGH",
                            node.lineno,
                            f"Private Sleek module `import {name}` in experiments.",
                        )

    if experiments:
        for node in ast.walk(tree):
            if node in tree.body:
                continue
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("sleek.") or mod == "sleek" or mod.startswith("sleek_ptx"):
                    if any(seg.startswith("_") for seg in mod.split(".")):
                        _emit(
                            "E004",
                            "HIGH",
                            node.lineno,
                            f"Private Sleek module import `from {mod} import ...` in experiments.",
                        )
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            _emit(
                                "E004",
                                "HIGH",
                                node.lineno,
                                f"Private Sleek symbol import `from {mod} import {alias.name}` in experiments.",
                            )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if (name.startswith("sleek.") or name.startswith("sleek_ptx.")) and any(
                        seg.startswith("_") for seg in name.split(".")
                    ):
                        _emit(
                            "E004",
                            "HIGH",
                            node.lineno,
                            f"Private Sleek module `import {name}` in experiments.",
                        )

    # Pass 2: Recursive context-aware AST walk
    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.in_cute_fn = 0
            self.in_stream_fn = 0
            self.in_stream_with = 0

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            nonlocal has_cute_fn
            is_cute = any(_is_cute_decorator(d) for d in node.decorator_list)
            if is_cute:
                has_cute_fn = True
            is_stream = _has_stream_param(node) and not is_cute
            self.in_cute_fn += int(is_cute)
            prev_with = self.in_stream_with
            if is_stream:
                self.in_stream_fn += 1
                self.in_stream_with = 0
            self.generic_visit(node)
            if is_stream:
                self.in_stream_fn -= 1
                self.in_stream_with = prev_with
            self.in_cute_fn -= int(is_cute)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_fn(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_fn(node)

        def visit_With(self, node: ast.With) -> None:
            enters_stream = any(_is_stream_with_item(i) for i in node.items)
            for i in node.items:
                self.visit(i)
            self.in_stream_with += int(enters_stream)
            for stmt in node.body:
                self.visit(stmt)
            self.in_stream_with -= int(enters_stream)

        def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
            enters_stream = any(_is_stream_with_item(i) for i in node.items)
            for i in node.items:
                self.visit(i)
            self.in_stream_with += int(enters_stream)
            for stmt in node.body:
                self.visit(stmt)
            self.in_stream_with -= int(enters_stream)

        def visit_Call(self, node: ast.Call) -> None:
            fn_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if fn_name in {"inline_ptx", "inline_asm"}:
                has_se_false = False
                for kw in node.keywords:
                    if (
                        kw.arg == "has_side_effects"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                    ):
                        has_se_false = True
                if has_se_false and node.args:
                    ptx_text = _const_str(node.args[0])
                    if ptx_text and STATEFUL_PTX_RE.search(ptx_text):
                        _emit(
                            "E002",
                            "HIGH",
                            node.lineno,
                            "Stateful/memory/sync PTX inside `inline_ptx(..., has_side_effects=False)`.",
                        )

            if (
                self.in_stream_fn > 0
                and self.in_stream_with == 0
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in HOST_MUTATING_TENSOR_METHODS
            ):
                _emit(
                    "W001",
                    "MEDIUM",
                    node.lineno,
                    f"`.{node.func.attr}()` inside a `stream=` function outside `with ...stream(...):`.",
                )

            if (
                uses_aot_launcher
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"call", "launch"}
                and self.in_cute_fn == 0
            ):
                recv = ast.unparse(node.func.value) if hasattr(ast, "unparse") else ""
                if any(k in recv.lower() for k in ("launcher", "aot", "kernel", "_k")):
                    kw_names = {kw.arg for kw in node.keywords}
                    if "keep_tensors" not in kw_names and "keep" not in kw_names:
                        if len(node.args) + len(node.keywords) >= 2:
                            _emit(
                                "W004",
                                "MEDIUM",
                                node.lineno,
                                f"`{recv}.{node.func.attr}(...)` missing explicit `keep_tensors=` (verify CUDAGraph capture retention).",
                            )

            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if (
                node.attr == "name"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "dtype"
            ):
                _emit(
                    "W002",
                    "MEDIUM",
                    node.lineno,
                    "Direct `.dtype.name` access (fails on `torch.Tensor`; prefer `sleek.ptx.dtype_name(t)`).",
                )
            self.generic_visit(node)

        def visit_BinOp(self, node: ast.BinOp) -> None:
            if (
                self.in_cute_fn > 0
                and isinstance(node.op, (ast.LShift, ast.RShift))
                and not _is_safe_shift_rhs(node.right)
            ):
                _emit(
                    "W003",
                    "MEDIUM",
                    node.lineno,
                    "Dynamic bit-shift inside `@cute.jit`/`@cute.kernel` (verify shift amount < bitwidth to avoid UB).",
                )
            self.generic_visit(node)

        def visit_BoolOp(self, node: ast.BoolOp) -> None:
            if self.in_stream_fn > 0 and isinstance(node.op, ast.Or) and len(node.values) == 2:
                lhs, rhs = node.values
                if (
                    isinstance(lhs, ast.Name)
                    and lhs.id in {"stream", "eff_stream", "stream_handle"}
                    and isinstance(rhs, ast.Constant)
                    and rhs.value == 0
                ):
                    _emit(
                        "E005",
                        "HIGH",
                        node.lineno,
                        f"`{lhs.id} or 0` collapses ambient `None` to stream `0` instead of current Sleek stream.",
                    )
            self.generic_visit(node)

        def visit_IfExp(self, node: ast.IfExp) -> None:
            if self.in_stream_fn > 0:
                if (
                    isinstance(node.body, ast.Constant)
                    and node.body.value == 0
                    and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name)
                    and node.test.left.id in {"stream", "eff_stream", "stream_handle"}
                    and len(node.test.ops) == 1
                    and isinstance(node.test.ops[0], ast.Is)
                    and isinstance(node.test.comparators[0], ast.Constant)
                    and node.test.comparators[0].value is None
                ):
                    _emit(
                        "E005",
                        "HIGH",
                        node.lineno,
                        f"`0 if {node.test.left.id} is None else ...` silently drops ambient Sleek stream.",
                    )
            self.generic_visit(node)

        def visit_Compare(self, node: ast.Compare) -> None:
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
                lhs_s = ast.unparse(node.left) if hasattr(ast, "unparse") else ""
                rhs = node.comparators[0]
                if (
                    ("stack_bytes" in lhs_s or "local_bytes" in lhs_s)
                    and isinstance(rhs, ast.Constant)
                    and rhs.value == 0
                ):
                    line_txt = src.splitlines()[node.lineno - 1]
                    if "isinstance" not in line_txt and "type(" not in line_txt:
                        _emit(
                            "W005",
                            "MEDIUM",
                            node.lineno,
                            f"`{lhs_s} == 0` without `not isinstance(..., bool)` guard (`False == 0` in Python).",
                        )
            self.generic_visit(node)

    Visitor().visit(tree)

    if has_cute_fn and future_ann_lines:
        for ln in future_ann_lines:
            _emit(
                "E001",
                "HIGH",
                ln,
                "`from __future__ import annotations` in a file containing `@cute.jit`/`@cute.kernel` (breaks CuTe AST inspection).",
            )

    return findings


def _git_diff_changed_lines(repo: pathlib.Path, base: str) -> dict[pathlib.Path, set[int]]:
    """Return {abs_path: set_of_added_or_modified_line_numbers} for tracked + untracked .py files."""
    result: dict[pathlib.Path, set[int]] = {}
    diff = subprocess.run(
        ["git", "-C", str(repo), "diff", "--unified=0", base, "--", "*.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    cur_file: pathlib.Path | None = None
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in diff.stdout.splitlines():
        if line.startswith("+++ b/"):
            rel = line[6:]
            cur_file = (repo / rel).resolve()
            result.setdefault(cur_file, set())
        elif cur_file is not None and line.startswith("@@ "):
            m = hunk_re.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                if count > 0:
                    result[cur_file].update(range(start, start + count))

    untracked = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "*.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    for rel in untracked.stdout.splitlines():
        p = (repo / rel.strip()).resolve()
        if p.is_file():
            n_lines = len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
            result[p] = set(range(1, n_lines + 1))
    return result


def _collect_py_files(paths: list[str]) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for raw in paths:
        p = pathlib.Path(raw).resolve()
        if p.is_file() and p.suffix == ".py":
            out.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*.py")):
                if "__pycache__" not in child.parts:
                    out.append(child)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fast AST linter for Sleek GPU/DSL hygiene.")
    ap.add_argument("paths", nargs="*", help="Python files or directories to scan.")
    ap.add_argument("--repo", type=str, default=None, help="Git repository root for --diff mode.")
    ap.add_argument(
        "--diff",
        type=str,
        default=None,
        help="Git base ref (e.g. HEAD) — scan only added/modified lines + untracked .py files.",
    )
    ap.add_argument(
        "--experiments",
        action="store_true",
        help="Enable experiment-repo checks (forbid private `sleek.*._*` imports).",
    )
    ap.add_argument(
        "--high-only",
        action="store_true",
        help="Only print HIGH findings (suppress MEDIUM advisories).",
    )
    args = ap.parse_args(argv)

    findings: list[Finding] = []
    scanned = 0

    if args.diff:
        repo = pathlib.Path(args.repo or ".").resolve()
        changed = _git_diff_changed_lines(repo, args.diff)
        for p, lines in sorted(changed.items()):
            if not p.is_file() or not lines:
                continue
            scanned += 1
            findings.extend(lint_file(p, experiments=args.experiments, changed_lines=lines))
    else:
        if not args.paths:
            ap.error("Provide one or more file/directory paths or `--diff <ref>`.")
        for p in _collect_py_files(args.paths):
            scanned += 1
            findings.extend(lint_file(p, experiments=args.experiments))

    if args.high_only:
        findings = [f for f in findings if f.severity == "HIGH"]

    highs = [f for f in findings if f.severity == "HIGH"]
    meds = [f for f in findings if f.severity == "MEDIUM"]

    for f in findings:
        print(f"[{f.severity}] {f.code} {f.path}:{f.line} — {f.message}")

    print(
        f"\nlint_gpu_hygiene: scanned {scanned} file(s) -> "
        f"{len(highs)} HIGH, {len(meds)} MEDIUM"
    )
    return 1 if highs else 0


if __name__ == "__main__":
    raise SystemExit(main())
