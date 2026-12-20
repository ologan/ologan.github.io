---
title: "Company"
description: "Ologan Inc. builds first-principles verification and kernel infrastructure software for NVIDIA GPUs."
---

{{< wordmark >}}

**Ologan Inc.** is an AI and GPU-infrastructure software company building independent verification tooling, minimal runtime
infrastructure, and kernel generation software for NVIDIA GPUs. Our flagship product, **[Sleek](/sleek/)** (`pip install ologan-sleek`), gives
kernel authors and ML infrastructure teams a static PTX synchronisation checker (`sleek-ptx`), a lightweight zero-copy
runtime and [static-slab autograd](/docs/guides/autograd/) (`sleek`), and content-keyed cross-card verification records
for NVIDIA Blackwell (`sm_120a`, `sm_100f`, and `sm_103f`), preparing for Rubin.

## Technology focus

Modern GPU architectures introduce asynchronous memory pipelines, warp-group specialisation, block-scaled FP8/FP4
formats, and tensor memory (`tcgen05`) where subtle synchronisation bugs and numerical drift routinely pass
conventional unit tests. Ologan builds software products natively on NVIDIA CUDA, PTX, and CuTe DSL so teams can
adopt new NVIDIA architectures faster, with repeatable byte-level checks and zero framework bloat.

- **Open-source core:** `sleek-ptx` and the `sleek` runtime are released under the **BSD-3-Clause** licence with zero
  telemetry and zero external runtime bloat.
- **Verification &amp; qualification platform:** Content-keyed launch records and cross-card qualification tooling built
  for inference providers and AI teams migrating production workloads to Blackwell and Rubin.

## Engineering leadership

Ologan is founder-led and actively engineered directly on NVIDIA Blackwell hardware &mdash; from low-level PTX static
analysis and Rust/PyO3 CUDA driver bindings to CuTe DSL kernel generation and cross-card verification suites.

## Contact

- {{< fa "solid" "envelope" >}} **Email:** [hello@ologan.com](mailto:hello@ologan.com)
- {{< fa "brands" "x-twitter" >}} **X:** [@OloganAI](https://x.com/OloganAI)
- {{< fa "brands" "github" >}} **GitHub:** [github.com/ologan/sleek](https://github.com/ologan/sleek)
- {{< fa "solid" "shield-halved" >}} **Findings &amp; disclosure policy:** [ologan.com/policy/](/policy/)
- {{< fa "solid" "heart" >}} **Acknowledgements:** [ologan.com/acknowledgements/](/acknowledgements/)
