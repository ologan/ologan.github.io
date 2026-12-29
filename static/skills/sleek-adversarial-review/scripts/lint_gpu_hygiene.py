#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Thin shim delegating to ``sleek.lint`` when installed (with minimal stdlib fallback).

Prefer ``sleek lint --diff HEAD`` (or ``sleek lint [paths...]``) directly.
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Thin wrapper around sleek.lint (GPU/DSL hygiene).")
    ap.add_argument("paths", nargs="*", help="Files or directories to scan.")
    ap.add_argument("--repo", type=str, default=None, help="Git repository root for --diff mode.")
    ap.add_argument("--diff", type=str, default=None, help="Git base ref (e.g. HEAD).")
    ap.add_argument("--experiments", action="store_true", help="Check user-profile public API boundary (SLK-PY-020).")
    ap.add_argument("--high-only", action="store_true", help="Escalate/filter to errors only.")
    args = ap.parse_args(argv)

    try:
        from sleek.lint import check, format_report
    except ImportError:
        print(
            "lint_gpu_hygiene: `ologan-sleek` is not installed; install it and run `sleek lint`.",
            file=sys.stderr,
        )
        return 2

    target_paths = args.paths or ([args.repo] if args.repo else ["."])
    profile = "user" if args.experiments else "internal"
    rep = check(target_paths, profile=profile, diff_ref=args.diff)
    if args.high_only:
        rep = dict(rep, findings=[f for f in rep["findings"] if f["severity"] == "error"])
    print(format_report(rep, fmt="concise", tool_version=rep["version"]))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
