---
title: "Changelog"
description: "Release history for Sleek (ologan-sleek) and sleek-ptx, imported automatically from CHANGELOG.md with GitHub release tags and PyPI links."
wide: true
---

Every release note below is imported automatically from Sleek's canonical
[`CHANGELOG.md`](https://github.com/ologan/sleek/blob/main/CHANGELOG.md) following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Only tagged, published releases appear here; in-flight
post-`{{< fact "version" >}}` additions on `dev` (multi-GPU `TP=2` &amp; Static-Slab DDP, `sleek serve`, 2-CTA `tcgen05`
FP8 blockwise GEMM, Tier-2 Peled-POR schedule synthesis &amp; Rubin `sm_107f`, trainable Mamba-2 SSD, and Split-K 2-D TMA
reduce-store) are tracked under `[Unreleased]` in `CHANGELOG.md` and detailed in our five latest
[engineering blog posts](/blog/).

{{< changelog-list >}}

<div class="callout">
  <p>
    <strong>Upgrading Sleek?</strong> Install the latest release with <code>pip install -U ologan-sleek</code>
    (or <code>pip install -U "ologan-sleek[compile]"</code> for local kernel compilation). See
    <a href="/benchmarks/">Benchmarks</a> for reproducible release timings and
    <a href="/docs/">Documentation</a> for migration and runtime guides.
  </p>
</div>
