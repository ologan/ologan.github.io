#!/usr/bin/env python3
"""Verify generated Hugo output in docs/ and blog cadence rules before pushing."""

from __future__ import annotations

import html.parser
import pathlib
import re
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUB = ROOT / "docs"
BLOG_SRC = ROOT / "content" / "blog"
HUGO_TOML = ROOT / "hugo.toml"


class PageInspector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()
        self.metas: dict[str, str] = {}
        self.has_title = False
        self.in_title = False
        self.title_text = ""
        self.disallowed_scripts: list[str] = []
        self.tag_stack: list[str] = []
        self.del_count = 0
        self.stray_backticks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag not in ("meta", "link", "img", "br", "hr", "input", "source", "path", "rect", "circle", "line", "polygon", "polyline", "stop", "use"):
            self.tag_stack.append(tag)
        if tag == "del":
            self.del_count += 1
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag in ("a", "link") and attr_map.get("href"):
            self.links.append(attr_map["href"])  # type: ignore[arg-type]
        if tag in ("img", "source") and attr_map.get("src"):
            self.links.append(attr_map["src"])  # type: ignore[arg-type]
        if tag == "script":
            purpose = attr_map.get("data-purpose") or ""
            script_type = attr_map.get("type") or ""
            allowed = (not attr_map.get("src")) and (purpose == "copy-install" or script_type == "application/ld+json")
            if not allowed:
                self.disallowed_scripts.append(f"src={attr_map.get('src')!r} type={script_type!r} purpose={purpose!r}")
        if tag == "title":
            self.in_title = True
        if tag == "meta":
            key = attr_map.get("name") or attr_map.get("property")
            val = attr_map.get("content") or ""
            if key:
                self.metas[key] = val

    def handle_endtag(self, tag: str) -> None:
        if tag in self.tag_stack:
            while self.tag_stack:
                t = self.tag_stack.pop()
                if t == tag:
                    break
        if tag == "title":
            self.in_title = False
            if self.title_text.strip():
                self.has_title = True

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_text += data
        if "`" in data and not any(t in ("code", "pre", "script", "style") for t in self.tag_stack):
            self.stray_backticks.append(data.strip()[:80])


def resolve_internal(page_path: pathlib.Path, href: str) -> tuple[pathlib.Path | None, str]:
    parsed = urllib.parse.urlsplit(href)
    if parsed.scheme in ("http", "https", "mailto", "tel") or href.startswith("//"):
        return None, ""
    frag = parsed.fragment
    path_str = urllib.parse.unquote(parsed.path)
    if not path_str:
        return page_path, frag
    if path_str.startswith("/"):
        candidate = PUB / path_str.lstrip("/")
    else:
        candidate = (page_path.parent / path_str).resolve()
    if candidate.is_dir():
        candidate = candidate / "index.html"
    elif not candidate.exists() and (candidate.with_suffix(".html")).exists():
        candidate = candidate.with_suffix(".html")
    return candidate, frag


def check_blog_cadence() -> list[str]:
    errors: list[str] = []
    published_by_date: dict[str, list[str]] = {}
    for md in sorted(BLOG_SRC.glob("*.md")):
        if md.name == "_index.md":
            continue
        text = md.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not m:
            errors.append(f"{md.relative_to(ROOT)}: missing YAML front matter")
            continue
        fm = m.group(1)
        is_draft = bool(re.search(r"(?m)^draft:\s*true\s*$", fm))
        dm = re.search(r"(?m)^date:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", fm)
        if not dm:
            errors.append(f"{md.relative_to(ROOT)}: missing YYYY-MM-DD date")
            continue
        if not is_draft:
            day = dm.group(1)
            published_by_date.setdefault(day, []).append(md.name)
    for day, files in sorted(published_by_date.items()):
        if len(files) > 1:
            errors.append(
                f"Blog cadence violation: {len(files)} published posts on {day} ({', '.join(files)}); max 1 per day"
            )
    return errors


def main() -> int:
    errors: list[str] = []

    if not PUB.is_dir():
        print(f"ERROR: {PUB} does not exist. Run `make build` first.", file=sys.stderr)
        return 1

    # 1. Required GitHub Pages / SEO files
    required_files = [
        "CNAME",
        ".nojekyll",
        "index.html",
        "404.html",
        "robots.txt",
        "sitemap.xml",
        "favicon.svg",
        "favicon-32x32.png",
        "apple-touch-icon.png",
        "images/og-default.png",
        "fonts/eb-garamond-var-normal-latin.woff2",
        "fonts/newsreader-var-normal-latin.woff2",
        "fonts/ibm-plex-mono-400-normal-latin.woff2",
        "blog/index.xml",
        "sleek/index.html",
        "benchmarks/index.html",
        "docs/index.html",
        "policy/index.html",
        "company/index.html",
        "acknowledgements/index.html",
    ]
    for rel in required_files:
        if not (PUB / rel).exists():
            errors.append(f"Missing required generated file: docs/{rel}")

    cname_path = PUB / "CNAME"
    if cname_path.exists() and cname_path.read_text(encoding="utf-8").strip() != "ologan.com":
        errors.append(f"docs/CNAME must be 'ologan.com', got {cname_path.read_text(encoding='utf-8').strip()!r}")

    # Check whether legalName in hugo.toml has been flipped to Inc.
    hugo_cfg = HUGO_TOML.read_text(encoding="utf-8")
    inc_enabled = bool(re.search(r'(?m)^\s*legalName\s*=\s*"[^"]*Inc\.?[^"]*"', hugo_cfg))

    # 2. Parse all generated HTML pages
    html_files = sorted(PUB.rglob("*.html"))
    parsed_pages: dict[pathlib.Path, PageInspector] = {}
    for hf in html_files:
        raw = hf.read_text(encoding="utf-8")
        inspector = PageInspector()
        inspector.feed(raw)
        parsed_pages[hf] = inspector

        rel = hf.relative_to(ROOT)
        if not inspector.has_title:
            errors.append(f"{rel}: missing <title>")
        if inspector.disallowed_scripts:
            errors.append(
                f"{rel}: contains disallowed <script> tag(s) ({', '.join(inspector.disallowed_scripts)}); only inline copy-install or application/ld+json is permitted"
            )
        if inspector.del_count:
            errors.append(f"{rel}: contains {inspector.del_count} unexpected <del> tag(s) (check paired '~' in Markdown)")
        if inspector.stray_backticks:
            errors.append(f"{rel}: contains unrendered backtick(s) outside <code>: {inspector.stray_backticks[:2]}")

        if hf.name != "404.html":
            for meta_key in ("description", "og:title", "og:description", "og:image", "twitter:card"):
                if not inspector.metas.get(meta_key, "").strip():
                    errors.append(f"{rel}: missing meta '{meta_key}'")

        # Pre-incorporation guard
        if not inc_enabled and re.search(r"\bOlogan\s+Inc\.?\b", raw, re.I):
            errors.append(f"{rel}: contains 'Ologan Inc.' while legalName in hugo.toml is pre-incorporation")

        # Draft/placeholder leak guard
        for forbidden in ("Owner, before this is published", "Notes for the owner", "(LINK)", "coming soon"):
            if forbidden.lower() in raw.lower():
                errors.append(f"{rel}: contains forbidden placeholder/draft string {forbidden!r}")

    # 3. Internal link and fragment verification
    for hf, inspector in parsed_pages.items():
        rel = hf.relative_to(ROOT)
        for href in inspector.links:
            target, frag = resolve_internal(hf, href)
            if target is None:
                continue
            if not target.exists():
                errors.append(f"{rel}: broken internal link {href!r} -> {target.relative_to(ROOT)}")
            elif frag and target in parsed_pages:
                if frag not in parsed_pages[target].ids:
                    errors.append(f"{rel}: broken anchor {href!r} (no id={frag!r} in {target.relative_to(ROOT)})")

    # 4. Blog cadence rule (max 1 published post per day) & published source comment leak guard
    errors.extend(check_blog_cadence())
    for md in sorted((ROOT / "content").rglob("*.md")):
        raw_md = md.read_text(encoding="utf-8")
        if re.search(r"(?m)^draft:\s*true\s*$", raw_md):
            continue
        for marker in ("Source draft:", "Owner, before this is published", "sleek-studies/", "Rewrite in your own words"):
            if marker.lower() in raw_md.lower():
                errors.append(
                    f"{md.relative_to(ROOT)}: published Markdown contains internal editorial marker {marker!r} (would leak into public ologan.github.io)"
                )

    # 5. CSS custom property integrity (no undefined var(--...))
    css_dir = ROOT / "assets" / "css"
    defined_vars: set[str] = set()
    for cf in sorted(css_dir.glob("*.css")):
        defined_vars.update(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", cf.read_text(encoding="utf-8")))
    for src_file in sorted(
        list(css_dir.glob("*.css"))
        + list((ROOT / "layouts").rglob("*.html"))
        + list((ROOT / "content").rglob("*.md"))
    ):
        for lineno, line in enumerate(src_file.read_text(encoding="utf-8").splitlines(), 1):
            for vm in re.finditer(r"var\((--[a-zA-Z0-9_-]+)", line):
                if vm.group(1) not in defined_vars:
                    errors.append(f"{src_file.relative_to(ROOT)}:{lineno}: undefined CSS variable {vm.group(1)}")

    if errors:
        print(f"FAIL: {len(errors)} issue(s) found:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"PASS: verified {len(html_files)} HTML pages, all internal links, OG metadata, script policy, self-hosted fonts, and blog cadence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
