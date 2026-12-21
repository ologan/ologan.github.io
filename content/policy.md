---
title: "Findings Policy & Privacy"
description: "How Ologan handles synchronisation or correctness findings on external kernels, and our zero-telemetry guarantee."
---

## Findings policy for external kernels

When we run `sleek-ptx` or cross-card qualification checks on kernels maintained by other teams, we follow six
standing rules:

1. **Private disclosure first.** The owner of a kernel sees any finding first, in private, along with the exact
   reproduction and any reason it may not matter on current hardware.
2. **Four-week window before publication.** Nothing about a named external kernel is published without its owner
   having had four weeks, or a merged fix, whichever comes first. Owners may request a reasonable delay; they may not
   alter the technical finding.
3. **Exact toolchain and commit.** Every published result states the rule name, the exact toolchain version, the exact
   commit of the kernel, and whether current hardware exhibits a runtime fault today.
4. **Remarks are not failures.** A finding that changes no generated machine code (for example, padding or harmless
   structure) is reported as a **remark**, never as a failure.
5. **Funding and provenance disclosed.** Whenever an analysis was requested or funded by a specific party, that fact is
   stated clearly beside the result.
6. **Corrections in place.** If we make a mistake or a false alarm slips into a published note, the correction is
   published in the same place as the original result.

False alarms in static analysis are bugs in our checker. If `sleek-ptx` flags valid PTX or misses a real
synchronisation defect, please report it via [GitHub](https://github.com/ologan/sleek) or by email at
[hello@ologan.com](mailto:hello@ologan.com).

## Zero telemetry &amp; offline tools

- **`sleek-ptx` and `sleek` never call out.** Both packages run completely offline. Neither opens network connections,
  collects usage metrics, or transmits PTX, kernels, or hardware identifiers anywhere.
- **This website serves zero cookies and zero third-party trackers.** `ologan.com` is static HTML and CSS (plus tiny
  offline inline scripts for the install copy-to-clipboard button and client-side interactive labs) with no analytics
  scripts, no external JavaScript, no embedded trackers, and no third-party font or asset requests.

## Copyright &amp; website licence

- **Website content &amp; brand assets:** &copy; 2026 Ologan Inc. All rights reserved. The prose, diagrams, page
  design, wordmark, emblem, and illustrations on `ologan.com` may not be republished or redistributed without prior
  written permission, except for brief attributed quotations or fair use.
- **Code examples &amp; scripts:** Standalone code snippets in the docs and blog (including
  [`repro_pin.py`](/blog/repro_pin.py)) may be copied, modified, and run under the **BSD-3-Clause** licence, matching
  the [Sleek software repository](https://github.com/ologan/sleek).
- **Self-hosted typefaces:** `EB Garamond`, `Newsreader`, and `IBM Plex Mono` are served locally under the
  [SIL Open Font License 1.1](https://openfontlicense.org/).

## Security &amp; disclosure contact

For private technical disclosures, findings coordination, or security reports, email
[hello@ologan.com](mailto:hello@ologan.com).
