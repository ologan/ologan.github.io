#!/usr/bin/env python3
"""Verify all external HTTP(S) links across generated Hugo output in docs/.

Stdlib-only, polite concurrency (per-host delay), HEAD with automatic streamed-GET fallback,
local 24h response cache (.cache/link_check_cache.json), and clean handling of bot-shielded
hosts configured in tools/link_check_config.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import html.parser
import json
import pathlib
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUB = ROOT / "docs"
CONFIG_PATH = ROOT / "tools" / "link_check_config.json"
CACHE_PATH = ROOT / ".cache" / "link_check_cache.json"

URL_RE = re.compile(r"https?://[^\s<>\"'()]+")


class _HTMLLinkExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        m = dict(attrs)
        for attr in ("href", "src", "content"):
            v = m.get(attr) or ""
            if v.startswith(("http://", "https://")):
                self.urls.add(v)


def _load_config() -> dict[str, Any]:
    if CONFIG_PATH.is_file():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        "bot_shield_hosts": ["x.com", "twitter.com"],
        "ignore_prefixes": ["https://ologan.com/"],
        "cache_ttl_hours": 24,
        "per_host_delay_s": 0.25,
        "timeout_s": 12.0,
        "user_agent": "OloganLinkChecker/1.0 (+https://ologan.com/)",
    }


def _collect_external_urls(pub_dir: pathlib.Path, ignore_prefixes: list[str]) -> dict[str, list[str]]:
    url_sources: dict[str, set[str]] = {}

    def _add(url: str, src: str, *, from_text: bool = False) -> None:
        # Strip trailing prose punctuation only for plain-text regex captures, preserving balanced parens (e.g. Wikipedia)
        u = url
        if from_text:
            u = u.rstrip(".,;:")
            while u.endswith(")") and u.count(")") > u.count("("):
                u = u[:-1]
        parsed = urllib.parse.urlsplit(u)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return
        clean = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))
        if any(clean.startswith(pref) for pref in ignore_prefixes) or clean == "https://ologan.com":
            return
        url_sources.setdefault(clean, set()).add(src)

    for hf in sorted(pub_dir.rglob("*.html")):
        rel = hf.relative_to(ROOT).as_posix()
        ext = _HTMLLinkExtractor()
        ext.feed(hf.read_text(encoding="utf-8"))
        for u in ext.urls:
            _add(u, rel, from_text=False)

    for rel_glob in ("*.xml", "blog/*.xml"):
        for f in sorted(pub_dir.glob(rel_glob)):
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT).as_posix()
            # Extract real href/loc/link URLs from XML, unescaping entities (e.g. &#34;) and ignoring xmlns="..."
            raw_xml = html.unescape(f.read_text(encoding="utf-8"))
            raw_xml = re.sub(r'\bxmlns(?::[A-Za-z0-9_-]+)?="[^"]*"', "", raw_xml)
            for m in URL_RE.finditer(raw_xml):
                _add(m.group(0), rel, from_text=True)

    for rel_name in ("robots.txt", "llms.txt"):
        f = pub_dir / rel_name
        if not f.is_file():
            continue
        rel = f.relative_to(ROOT).as_posix()
        for m in URL_RE.finditer(f.read_text(encoding="utf-8")):
            _add(m.group(0), rel, from_text=True)

    return {u: sorted(srcs) for u, srcs in sorted(url_sources.items())}


def _check_one(
    url: str,
    *,
    cfg: dict[str, Any],
    host_locks: dict[str, threading.Lock],
    host_last: dict[str, float],
    meta_lock: threading.Lock,
) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host in set(cfg.get("bot_shield_hosts", [])):
        return {"url": url, "status": "SKIP_BOT_SHIELD", "code": 0, "final_url": url, "error": ""}

    with meta_lock:
        lock = host_locks.setdefault(host, threading.Lock())

    delay = float(cfg.get("per_host_delay_s", 0.25))
    timeout = float(cfg.get("timeout_s", 12.0))
    headers = {
        "User-Agent": str(cfg.get("user_agent", "OloganLinkChecker/1.0")),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    ctx = ssl.create_default_context()

    def _do_req(method: str) -> tuple[int, str, str]:
        with lock:
            now = time.monotonic()
            last = host_last.get(host, 0.0)
            if now - last < delay:
                time.sleep(delay - (now - last))
            host_last[host] = time.monotonic()
        req = urllib.request.Request(url, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            if method == "GET":
                resp.read(16384)
            return int(resp.status), str(resp.geturl()), ""

    for method in ("HEAD", "GET"):
        try:
            code, final_url, err = _do_req(method)
            if 200 <= code < 400:
                status = "REDIRECT" if final_url.rstrip("/") != url.rstrip("/") and final_url != url else "OK"
                return {"url": url, "status": status, "code": code, "final_url": final_url, "error": err}
            if method == "HEAD" and code in (400, 403, 405, 406, 501):
                continue
            return {"url": url, "status": "FAIL", "code": code, "final_url": final_url, "error": f"HTTP {code}"}
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (400, 403, 405, 406, 501):
                continue
            return {"url": url, "status": "FAIL", "code": int(exc.code), "final_url": url, "error": f"HTTP {exc.code}"}
        except Exception as exc:
            if method == "HEAD":
                continue
            return {"url": url, "status": "FAIL", "code": 0, "final_url": url, "error": str(exc)}

    return {"url": url, "status": "FAIL", "code": 0, "final_url": url, "error": "Exhausted retries"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify external HTTP(S) links across generated Hugo docs/")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent HTTP workers (default: 6)")
    ap.add_argument("--no-cache", action="store_true", help="Ignore local link-check cache")
    ap.add_argument("--fail-on-redirect", action="store_true", help="Treat redirected URLs as failures")
    ap.add_argument("--strict-remote", action="store_true", help="Fail on 404 even if a local unpushed sleek-experiments file exists")
    ap.add_argument("--json-report", type=pathlib.Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if not PUB.is_dir():
        print(f"ERROR: {PUB} does not exist. Run `make build` first.", file=sys.stderr)
        return 1

    cfg = _load_config()
    url_sources = _collect_external_urls(PUB, list(cfg.get("ignore_prefixes", [])))
    if not url_sources:
        print("No external URLs found.")
        return 0

    cache: dict[str, dict[str, Any]] = {}
    ttl_s = float(cfg.get("cache_ttl_hours", 24)) * 3600.0
    now_wall = time.time()
    if not args.no_cache and CACHE_PATH.is_file():
        try:
            raw_cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            for u, entry in raw_cache.items():
                if now_wall - float(entry.get("checked_at", 0.0)) < ttl_s:
                    cache[u] = entry
        except Exception:
            cache = {}

    to_fetch = [u for u in url_sources if u not in cache]
    results: dict[str, dict[str, Any]] = {u: cache[u] for u in url_sources if u in cache}

    host_locks: dict[str, threading.Lock] = {}
    host_last: dict[str, float] = {}
    meta_lock = threading.Lock()

    if to_fetch:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(_check_one, u, cfg=cfg, host_locks=host_locks, host_last=host_last, meta_lock=meta_lock): u
                for u in to_fetch
            }
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                res["checked_at"] = now_wall
                results[res["url"]] = res

    # Persist successful / bot-shielded entries to cache
    if not args.no_cache:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        to_save = {u: r for u, r in results.items() if r.get("status") in ("OK", "REDIRECT", "SKIP_BOT_SHIELD")}
        CACHE_PATH.write_text(json.dumps(to_save, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    ok_cnt = 0
    redir_list: list[dict[str, Any]] = []
    skip_list: list[dict[str, Any]] = []
    pending_list: list[dict[str, Any]] = []
    fail_list: list[dict[str, Any]] = []
    exp_repo = ROOT.parent / "sleek-experiments"
    exp_pat = re.compile(r"^https://github\.com/ologan/sleek-experiments/(?:blob|tree)/main/([^#?]+)")

    for u in sorted(url_sources):
        r = results[u]
        st = r["status"]
        if st == "OK":
            ok_cnt += 1
        elif st == "REDIRECT":
            redir_list.append(r)
        elif st == "SKIP_BOT_SHIELD":
            skip_list.append(r)
        else:
            m_exp = exp_pat.match(u)
            if (
                not args.strict_remote
                and r.get("code") == 404
                and m_exp is not None
                and exp_repo.is_dir()
                and (exp_repo / urllib.parse.unquote(m_exp.group(1)).rstrip("/")).exists()
            ):
                pending_list.append(r)
            else:
                fail_list.append(r)

    if args.json_report is not None:
        report = {
            "total": len(url_sources),
            "ok": ok_cnt,
            "redirected": len(redir_list),
            "skipped_bot_shield": len(skip_list),
            "pending_push_local": len(pending_list),
            "failed": len(fail_list),
            "results": [{**results[u], "sources": url_sources[u]} for u in sorted(url_sources)],
        }
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for r in redir_list:
        print(f"WARN  [REDIRECT {r['code']}] {r['url']} -> {r['final_url']} (from {', '.join(url_sources[r['url']][:2])})")
    for r in skip_list:
        print(f"SKIP  [BOT_SHIELD]   {r['url']}")
    for r in pending_list:
        print(f"PEND  [UNPUSHED_EXP] {r['url']} (exists locally in sleek-experiments/; push experiments before deploy)")
    for r in fail_list:
        print(f"FAIL  [{r['error']}] {r['url']} (from {', '.join(url_sources[r['url']])})", file=sys.stderr)

    print(
        f"External link check: {len(url_sources)} unique URLs "
        f"({ok_cnt} OK, {len(redir_list)} redirected, {len(skip_list)} bot-shield skipped, "
        f"{len(pending_list)} unpushed local experiments, {len(fail_list)} failed; "
        f"{len(url_sources) - len(to_fetch)} cached)."
    )
    if fail_list or (args.fail_on_redirect and redir_list):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
