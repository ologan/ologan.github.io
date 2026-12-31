#!/usr/bin/env python3
"""Verify generated Hugo output in docs/, SEO files, invariants, and internal links.

Runs strictly offline (zero network calls) in both private `ologan-website` and public
`ologan.github.io` CI pipelines. For live external URL verification, run `tools/check_links.py`.
"""

from __future__ import annotations

import html.parser
import json
import pathlib
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUB = ROOT / "docs"
BLOG_SRC = ROOT / "content" / "blog"
HUGO_TOML = ROOT / "hugo.toml"
SITE_ORIGIN = "https://ologan.com"
SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2}))?$")
MAX_IMAGE_BYTES = 750 * 1024  # 750 KiB guard against accidental unoptimized images


class PageInspector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.external_assets: list[str] = []
        self.ids: set[str] = set()
        self.metas: dict[str, str] = {}
        self.canonical: str = ""
        self.has_title = False
        self.in_title = False
        self.title_text = ""
        self.disallowed_scripts: list[str] = []
        self.in_jsonld = False
        self.jsonld_buf = ""
        self.jsonld_blocks: list[str] = []
        self.tag_stack: list[str] = []
        self.del_count = 0
        self.stray_backticks: list[str] = []
        self.escaped_entities: list[str] = []
        self.in_pre_code = False
        self.pre_code_buf = ""
        self.goldmark_html_leaks: list[str] = []

    def _check_local_asset(self, tag: str, attr: str, val: str) -> None:
        if val.startswith(("http://", "https://", "//")):
            if not val.startswith(SITE_ORIGIN + "/"):
                self.external_assets.append(f"<{tag} {attr}={val!r}>")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        void_tags = (
            "meta", "link", "img", "br", "hr", "input", "source",
            "path", "rect", "circle", "line", "polygon", "polyline", "stop", "use", "image",
        )
        if tag not in void_tags:
            self.tag_stack.append(tag)
        if tag == "del":
            self.del_count += 1
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])

        if tag == "a" and attr_map.get("href"):
            self.links.append(attr_map["href"])  # type: ignore[arg-type]
        elif tag == "link" and attr_map.get("href"):
            href = attr_map["href"] or ""
            rel = (attr_map.get("rel") or "").lower()
            self.links.append(href)
            if "canonical" in rel:
                self.canonical = href
            if "stylesheet" in rel or "preload" in rel or "icon" in rel:
                self._check_local_asset(tag, "href", href)
        elif tag in ("img", "source") and attr_map.get("src"):
            src = attr_map["src"] or ""
            self.links.append(src)
            self._check_local_asset(tag, "src", src)
        elif tag == "image":
            href = attr_map.get("href") or attr_map.get("xlink:href") or ""
            if href:
                self.links.append(href)
                self._check_local_asset(tag, "href", href)

        if tag == "script":
            src = attr_map.get("src") or ""
            purpose = attr_map.get("data-purpose") or ""
            script_type = attr_map.get("type") or ""
            if src:
                self._check_local_asset(tag, "src", src)
            allowed = (not src) and (
                purpose in ("copy-install", "interactive-lab")
                or script_type == "application/ld+json"
            )
            if not allowed:
                self.disallowed_scripts.append(f"src={src!r} type={script_type!r} purpose={purpose!r}")
            if script_type == "application/ld+json":
                self.in_jsonld = True
                self.jsonld_buf = ""

        if tag == "title":
            self.in_title = True
        if tag == "meta":
            key = attr_map.get("name") or attr_map.get("property")
            val = attr_map.get("content") or ""
            if key:
                self.metas[key] = val
                if key in ("og:image", "twitter:image") and val:
                    self.links.append(val)
                    self._check_local_asset("meta", key, val)

        if tag == "code" and "pre" in self.tag_stack:
            self.in_pre_code = True
            self.pre_code_buf = ""

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self.in_jsonld:
            self.in_jsonld = False
            self.jsonld_blocks.append(self.jsonld_buf.strip())
        if tag == "code" and self.in_pre_code:
            self.in_pre_code = False
            snippet = self.pre_code_buf.lstrip()
            for marker in ('<div class="metric', '<div class="cmp-', '<div class="table-wrap', '<table class="cmp-table'):
                if snippet.startswith(marker):
                    self.goldmark_html_leaks.append(snippet[:90])
                    break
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
        if self.in_jsonld:
            self.jsonld_buf += data
        if self.in_pre_code:
            self.pre_code_buf += data
        if "`" in data and not any(t in ("code", "pre", "script", "style") for t in self.tag_stack):
            self.stray_backticks.append(data.strip()[:80])
        if not any(t in ("code", "pre", "script", "style") for t in self.tag_stack):
            m_ent = re.search(r"&(?:amp|lt|gt|mu|le|ge|rarr|larr|ndash|mdash|times|rsquo|lsquo|ldquo|rdquo|middot|deg|radic|epsilon|theta|alpha|odot|langle|rangle);", data)
            if m_ent:
                self.escaped_entities.append(data.strip()[:80])


def resolve_internal(page_path: pathlib.Path, href: str) -> tuple[pathlib.Path | None, str]:
    parsed = urllib.parse.urlsplit(href)
    if parsed.scheme in ("mailto", "tel", "data", "javascript"):
        return None, ""
    if parsed.scheme in ("http", "https"):
        origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
        if origin != SITE_ORIGIN:
            return None, ""
    elif href.startswith("//"):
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
    elif not candidate.exists() and candidate.with_suffix(".html").exists():
        candidate = candidate.with_suffix(".html")
    return candidate, frag


def check_blog_cadence() -> list[str]:
    """Validate blog post YAML front matter and YYYY-MM-DD dates (multiple posts per day permitted)."""
    errors: list[str] = []
    if not BLOG_SRC.is_dir():
        return errors
    for md in sorted(BLOG_SRC.glob("*.md")):
        if md.name == "_index.md":
            continue
        text = md.read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not m:
            errors.append(f"{md.relative_to(ROOT)}: missing YAML front matter")
            continue
        fm = m.group(1)
        dm = re.search(r"(?m)^date:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", fm)
        if not dm:
            errors.append(f"{md.relative_to(ROOT)}: missing YYYY-MM-DD date")
            continue
    return errors


def check_robots_and_sitemaps(
    html_files: list[pathlib.Path],
    parsed_pages: dict[pathlib.Path, PageInspector],
) -> list[str]:
    errors: list[str] = []
    robots_path = PUB / "robots.txt"
    if robots_path.is_file():
        rtxt = robots_path.read_text(encoding="utf-8")
        if "User-agent: *" not in rtxt or "Allow: /" not in rtxt:
            errors.append("docs/robots.txt: missing 'User-agent: *' or 'Allow: /'")
        if f"Sitemap: {SITE_ORIGIN}/sitemap_index.xml" not in rtxt:
            errors.append(f"docs/robots.txt: must reference 'Sitemap: {SITE_ORIGIN}/sitemap_index.xml'")

    # Parse sitemap_index.xml and sitemap.xml alias
    index_children: dict[str, list[str]] = {}
    for idx_name in ("sitemap_index.xml", "sitemap.xml"):
        p = PUB / idx_name
        if not p.is_file():
            continue
        try:
            root = ET.fromstring(p.read_text(encoding="utf-8"))
        except ET.ParseError as exc:
            errors.append(f"docs/{idx_name}: invalid XML ({exc})")
            continue
        if root.tag != f"{{{SITEMAP_NS}}}sitemapindex":
            errors.append(f"docs/{idx_name}: expected <sitemapindex>, got {root.tag}")
            continue
        locs: list[str] = []
        for sm in root.findall(f"{{{SITEMAP_NS}}}sitemap"):
            loc_el = sm.find(f"{{{SITEMAP_NS}}}loc")
            mod_el = sm.find(f"{{{SITEMAP_NS}}}lastmod")
            if loc_el is None or not (loc_el.text or "").strip():
                errors.append(f"docs/{idx_name}: <sitemap> missing <loc>")
                continue
            loc = loc_el.text.strip()
            locs.append(loc)
            if mod_el is None or not ISO_UTC_RE.match((mod_el.text or "").strip()):
                errors.append(f"docs/{idx_name}: invalid or missing <lastmod> for {loc}")
        if not locs:
            errors.append(f"docs/{idx_name}: contains zero child sitemaps")
        index_children[idx_name] = locs

    if "sitemap_index.xml" in index_children and "sitemap.xml" in index_children:
        if index_children["sitemap_index.xml"] != index_children["sitemap.xml"]:
            errors.append("docs/sitemap.xml child list diverges from docs/sitemap_index.xml")

    # Parse every child sitemap referenced by sitemap_index.xml
    seen_urls: dict[str, str] = {}
    for loc in index_children.get("sitemap_index.xml", []):
        if not loc.startswith(SITE_ORIGIN + "/"):
            errors.append(f"docs/sitemap_index.xml: non-canonical child loc {loc!r}")
            continue
        rel = loc[len(SITE_ORIGIN) + 1 :]
        child_path = PUB / rel
        if not child_path.is_file():
            errors.append(f"docs/sitemap_index.xml: missing child sitemap docs/{rel}")
            continue
        try:
            croot = ET.fromstring(child_path.read_text(encoding="utf-8"))
        except ET.ParseError as exc:
            errors.append(f"docs/{rel}: invalid XML ({exc})")
            continue
        if croot.tag != f"{{{SITEMAP_NS}}}urlset":
            errors.append(f"docs/{rel}: expected <urlset>, got {croot.tag}")
            continue
        urls = croot.findall(f"{{{SITEMAP_NS}}}url")
        if not urls:
            errors.append(f"docs/{rel}: contains zero <url> entries")
        for u in urls:
            loc_el = u.find(f"{{{SITEMAP_NS}}}loc")
            mod_el = u.find(f"{{{SITEMAP_NS}}}lastmod")
            if loc_el is None or not (loc_el.text or "").strip():
                errors.append(f"docs/{rel}: <url> missing <loc>")
                continue
            url = loc_el.text.strip()
            if not url.startswith(SITE_ORIGIN + "/"):
                errors.append(f"docs/{rel}: non-canonical URL {url!r}")
                continue
            if mod_el is None or not ISO_UTC_RE.match((mod_el.text or "").strip()):
                errors.append(f"docs/{rel}: invalid or missing <lastmod> for {url}")
            if "/tags/" in url or url.endswith("/404.html"):
                errors.append(f"docs/{rel}: thin/error URL should not be in sitemap: {url}")
            if url in seen_urls:
                errors.append(f"docs/{rel}: duplicate URL {url} (already in {seen_urls[url]})")
            seen_urls[url] = rel
            target, _ = resolve_internal(PUB / "index.html", url)
            if target is None or not target.exists():
                errors.append(f"docs/{rel}: sitemap URL does not resolve to built file: {url}")

    # Verify 100% coverage of indexable HTML pages (excluding 404.html, /tags/*, and noindex/unlisted pages)
    expected_urls: set[str] = set()
    unlisted_urls: set[str] = set()
    for hf in html_files:
        rel_str = hf.relative_to(PUB).as_posix()
        if rel_str == "404.html" or rel_str.startswith("tags/"):
            continue
        if rel_str == "index.html":
            page_url = f"{SITE_ORIGIN}/"
        elif rel_str.endswith("/index.html"):
            page_url = f"{SITE_ORIGIN}/{rel_str[:-len('index.html')]}"
        else:
            page_url = f"{SITE_ORIGIN}/{rel_str}"
        robots_meta = parsed_pages[hf].metas.get("robots", "").lower()
        if "noindex" in robots_meta:
            unlisted_urls.add(page_url)
            continue
        expected_urls.add(page_url)

    missing_from_sitemap = sorted(expected_urls - set(seen_urls))
    for u in missing_from_sitemap:
        errors.append(f"Indexable HTML page missing from sitemap_index.xml children: {u}")

    leaked_unlisted = sorted(unlisted_urls & set(seen_urls))
    for u in leaked_unlisted:
        errors.append(f"Noindex/unlisted page leaked into sitemap ({seen_urls[u]}): {u}")

    # Ensure noindex/unlisted pages also never appear in RSS, /blog/ index, homepage, or llms.txt
    if unlisted_urls:
        for surface in ("blog/index.html", "index.html", "llms.txt"):
            sp = PUB / surface
            if not sp.is_file():
                continue
            stxt = sp.read_text(encoding="utf-8")
            for u in sorted(unlisted_urls):
                rel_u = u[len(SITE_ORIGIN):]
                if u in stxt or rel_u in stxt:
                    errors.append(f"Noindex/unlisted page leaked into docs/{surface}: {rel_u}")

    # Validate RSS feed
    rss_path = PUB / "blog" / "index.xml"
    if rss_path.is_file():
        try:
            rroot = ET.fromstring(rss_path.read_text(encoding="utf-8"))
            items = rroot.findall("./channel/item")
            if not items:
                errors.append("docs/blog/index.xml: RSS feed contains zero items")
            for item in items:
                link_el = item.find("link")
                if link_el is None or not (link_el.text or "").strip():
                    errors.append("docs/blog/index.xml: RSS item missing <link>")
                    continue
                link_url = link_el.text.strip()
                if link_url in unlisted_urls:
                    errors.append(f"docs/blog/index.xml: noindex/unlisted page leaked into RSS: {link_url}")
                target, _ = resolve_internal(PUB / "index.html", link_url)
                if target is None or not target.exists():
                    errors.append(f"docs/blog/index.xml: RSS link does not resolve locally: {link_url}")
        except ET.ParseError as exc:
            errors.append(f"docs/blog/index.xml: invalid RSS XML ({exc})")

    return errors


def check_css_and_assets() -> list[str]:
    errors: list[str] = []
    css_dir = ROOT / "assets" / "css"
    defined_vars: set[str] = set()
    for cf in sorted(css_dir.glob("*.css")):
        raw = cf.read_text(encoding="utf-8")
        defined_vars.update(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", raw))
        # Enforce zero external URLs in CSS
        for um in re.finditer(r"url\(\s*['\"]?(https?:|//)", raw, re.I):
            errors.append(f"{cf.relative_to(ROOT)}: disallowed external CSS url({um.group(1)}...)")

    # Enforce zero hardcoded hex colors in main.css (must use tokens.css variables)
    main_css = css_dir / "main.css"
    if main_css.is_file():
        no_comments = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), main_css.read_text(encoding="utf-8"), flags=re.S)
        for lineno, line in enumerate(no_comments.splitlines(), 1):
            m_hex = re.search(r"#[0-9a-fA-F]{3,8}\b", line)
            if m_hex:
                errors.append(f"assets/css/main.css:{lineno}: hardcoded hex {m_hex.group(0)} (use tokens.css variable)")

    # Undefined var(--...) check across CSS, layouts, and content
    for src_file in sorted(
        list(css_dir.glob("*.css"))
        + list((ROOT / "layouts").rglob("*.html"))
        + list((ROOT / "content").rglob("*.md"))
    ):
        for lineno, line in enumerate(src_file.read_text(encoding="utf-8").splitlines(), 1):
            for vm in re.finditer(r"var\((--[a-zA-Z0-9_-]+)", line):
                if vm.group(1) not in defined_vars:
                    errors.append(f"{src_file.relative_to(ROOT)}:{lineno}: undefined CSS variable {vm.group(1)}")

    # Image size budget guard
    img_dir = ROOT / "static" / "images"
    if img_dir.is_dir():
        for img in sorted(img_dir.iterdir()):
            if img.is_file() and img.stat().st_size > MAX_IMAGE_BYTES:
                kb = img.stat().st_size // 1024
                errors.append(f"static/images/{img.name}: {kb} KiB exceeds {MAX_IMAGE_BYTES // 1024} KiB image budget")

    return errors


def check_data_version_parity() -> tuple[list[str], str]:
    errors: list[str] = []
    data_dir = ROOT / "data"
    versions: dict[str, str] = {}
    for fname, key in (
        ("sleek_facts.json", "sleek_version"),
        ("benchmarks.json", "sleek_version"),
        ("changelog.json", "latest_version"),
    ):
        p = data_dir / fname
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                versions[fname] = str(d.get(key, ""))
            except Exception as exc:
                errors.append(f"data/{fname}: invalid JSON ({exc})")
    unique = {v for v in versions.values() if v}
    if len(unique) > 1:
        errors.append(f"Version mismatch across data/*.json: {versions}")
    canonical_ver = versions.get("sleek_facts.json") or versions.get("benchmarks.json") or ""
    return errors, canonical_ver


def check_local_experiments_links(parsed_pages: dict[pathlib.Path, PageInspector]) -> list[str]:
    """When the sibling sleek-experiments repo is present locally, validate main-branch blob/tree paths."""
    exp_repo = ROOT.parent / "sleek-experiments"
    if not exp_repo.is_dir():
        return []
    errors: list[str] = []
    pat = re.compile(r"^https://github\.com/ologan/sleek-experiments/(blob|tree)/main/([^#?]+)")
    for hf, inspector in parsed_pages.items():
        rel = hf.relative_to(ROOT)
        for href in inspector.links:
            m = pat.match(href)
            if not m:
                continue
            subpath = urllib.parse.unquote(m.group(2)).rstrip("/")
            if not (exp_repo / subpath).exists():
                errors.append(f"{rel}: sleek-experiments link points to missing local path {subpath!r} ({href})")
    return errors


def main() -> int:
    errors: list[str] = []

    if not PUB.is_dir():
        print(f"ERROR: {PUB} does not exist. Run `make build` first.", file=sys.stderr)
        return 1

    # 1. Required GitHub Pages / SEO / agent-discovery files
    required_files = [
        "CNAME",
        ".nojekyll",
        "index.html",
        "404.html",
        "robots.txt",
        "sitemap_index.xml",
        "sitemap.xml",
        "sitemap-pages.xml",
        "sitemap-docs.xml",
        "sitemap-blog.xml",
        "llms.txt",
        "skill.md",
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
        "projects/index.html",
        "projects/dory2-4b/index.html",
        "changelog/index.html",
        "docs/index.html",
        "docs/skills/index.html",
        "policy/index.html",
        "company/index.html",
        "acknowledgements/index.html",
    ]
    for rel in required_files:
        if not (PUB / rel).exists():
            errors.append(f"Missing required generated file: docs/{rel}")

    skills_json = ROOT / "data" / "skills.json"
    if skills_json.is_file():
        sdoc = json.loads(skills_json.read_text(encoding="utf-8"))
        for sk in sdoc.get("skills", []):
            sname = sk.get("name", "")
            if sname and not (PUB / "skills" / f"{sname}.md").is_file():
                errors.append(f"Missing mirrored skill file: docs/skills/{sname}.md")
            for comp in sk.get("companions", []):
                crel = comp.get("rel", "")
                if sname and crel and not (PUB / "skills" / sname / crel).is_file():
                    errors.append(f"Missing mirrored skill companion: docs/skills/{sname}/{crel}")

    cname_path = PUB / "CNAME"
    if cname_path.exists() and cname_path.read_text(encoding="utf-8").strip() != "ologan.com":
        errors.append(f"docs/CNAME must be 'ologan.com', got {cname_path.read_text(encoding='utf-8').strip()!r}")

    data_errs, canonical_ver = check_data_version_parity()
    errors.extend(data_errs)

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
                f"{rel}: contains disallowed <script> tag(s) ({', '.join(inspector.disallowed_scripts)}); "
                "only inline copy-install, interactive-lab, or application/ld+json is permitted"
            )
        if inspector.external_assets:
            errors.append(f"{rel}: loads disallowed external asset(s): {', '.join(inspector.external_assets[:3])}")
        if inspector.del_count:
            errors.append(f"{rel}: contains {inspector.del_count} unexpected <del> tag(s) (check paired '~' in Markdown)")
        if inspector.stray_backticks:
            errors.append(f"{rel}: contains unrendered backtick(s) outside <code>: {inspector.stray_backticks[:2]}")
        if inspector.escaped_entities:
            errors.append(f"{rel}: contains double-escaped HTML entity in prose (use literal UTF-8 inside shortcodes): {inspector.escaped_entities[:2]}")
        if inspector.goldmark_html_leaks:
            errors.append(f"{rel}: raw HTML block leaked into <pre><code> (blank line inside <div>?): {inspector.goldmark_html_leaks[0]!r}")

        # Validate JSON-LD blocks
        for idx, blk in enumerate(inspector.jsonld_blocks):
            try:
                parsed_ld = json.loads(blk)
                if canonical_ver and isinstance(parsed_ld, dict):
                    for node in parsed_ld.get("@graph", []):
                        if isinstance(node, dict) and node.get("@type") == "SoftwareApplication":
                            sw_ver = str(node.get("softwareVersion", ""))
                            if sw_ver != canonical_ver:
                                errors.append(f"{rel}: JSON-LD softwareVersion={sw_ver!r} != data version {canonical_ver!r}")
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}: invalid JSON-LD block #{idx}: {exc}")

        if hf.name == "404.html":
            if "noindex" not in inspector.metas.get("robots", "").lower():
                errors.append(f"{rel}: 404.html must include <meta name='robots' content='noindex, follow'>")
        else:
            for meta_key in ("description", "og:title", "og:description", "og:image", "twitter:card"):
                if not inspector.metas.get(meta_key, "").strip():
                    errors.append(f"{rel}: missing meta '{meta_key}'")
            if not inspector.canonical.startswith(SITE_ORIGIN + "/"):
                errors.append(f"{rel}: missing or non-canonical <link rel='canonical'> ({inspector.canonical!r})")

        if not inc_enabled and re.search(r"\bOlogan\s+Inc\.?\b", raw, re.I):
            errors.append(f"{rel}: contains 'Ologan Inc.' while legalName in hugo.toml is pre-incorporation")

        for forbidden in ("Owner, before this is published", "Notes for the owner", "(LINK)", "coming soon"):
            if forbidden.lower() in raw.lower():
                errors.append(f"{rel}: contains forbidden placeholder/draft string {forbidden!r}")

    # 3. Internal link, OG image, SVG image, canonical & fragment verification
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

    # 4. Robots.txt, sitemap_index.xml, child sitemaps, and RSS verification
    errors.extend(check_robots_and_sitemaps(html_files, parsed_pages))

    # 5. Blog front matter validation & published editorial comment leak guard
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

    # 6. CSS tokens, zero external assets, and image budget checks
    errors.extend(check_css_and_assets())

    # 7. Cross-repo sleek-experiments link check (local checkout only)
    errors.extend(check_local_experiments_links(parsed_pages))

    if errors:
        print(f"FAIL: {len(errors)} issue(s) found:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASS: verified {len(html_files)} HTML pages, robots.txt, sitemap_index.xml + child sitemaps, "
        "llms.txt, RSS, JSON-LD, all internal/asset/OG links, CSS tokens, script policy, and blog cadence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
