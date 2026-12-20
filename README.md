# ologan.com (`ologan/ologan.github.io`)

Static website for **Ologan** (`https://ologan.com/`), built with **Hugo** (`v0.172.2`) and deployed to GitHub Pages via GitHub Actions (`.github/workflows/pages.yml`).

- Zero cookies, zero trackers, self-hosted fonts.
- Automated build and link/metadata verification (`tools/check_site.py`) on every push to `main`.

## Local development

```bash
make serve   # live preview at http://localhost:1313
make all     # build docs/ with Hugo (--gc --minify) and run tools/check_site.py
make clean   # remove generated docs/
```

Generated output (`docs/`) is gitignored and built fresh in GitHub Actions on each deployment.

## Deployment

GitHub Pages is configured in **Settings -> Pages** with:

- **Source:** GitHub Actions (`.github/workflows/pages.yml`)
- **Custom domain:** `ologan.com` (also matched by `static/CNAME`)
- **Enforce HTTPS:** enabled

## License

Website prose, design, diagrams, and brand assets are `Copyright (c) 2026 Ologan Inc. All rights reserved.` Standalone code examples follow the BSD-3-Clause licence, and self-hosted fonts in `static/fonts/` are licensed under the SIL Open Font License 1.1. See [LICENSE](LICENSE) for details.
