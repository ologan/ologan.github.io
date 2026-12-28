---
title: "Sleek Documentation"
description: "Installation, first verified kernel, runtime reference, parameterised CUDA 13.5 graphs, PTX synchronisation checks, Schema-3 records, Modal .so workflow, and CLI reference for Sleek."
---

**Sleek (`{{< fact "version" >}}`)** is a lightweight, verified GPU stack for NVIDIA Blackwell built on {{< term "cute-dsl" >}}. It
checks what a kernel computes &mdash; bit for bit &mdash; across compiler upgrades and GPU generations.

**Targets:** Blackwell GeForce ({{< term "sm_120a" >}}), B200 ({{< term "sm_100f" >}}), and B300
({{< term "sm_100f" >}} zero-recompile or native {{< term "sm_103f" >}}). Static {{< term "ptx" >}} checks inspect PTX
from any NVIDIA architecture.

The documentation covers four areas:

- **Start:** [Install](/docs/install/), [Agent Skills](/docs/skills/) (paste [`/skill.md`](/skill.md) into a coding agent), and [Your First Verified Kernel](/docs/guides/first-kernel/) (CPU-only exploration in 60 seconds).
- **Guides:** [The Runtime &amp; Memory Model](/docs/runtime/), [Static-Slab Autograd vs. PyTorch](/docs/guides/autograd/), [Parameterised Dynamic-Shape CUDA Graphs](/docs/guides/parameterized-graphs/), [PTX Checks](/docs/ptx/), [Blackwell PTX Rule Book](/docs/ptx-rules/), [Schema-3 Verification Records](/docs/guides/verification-records/), [Remote B200 / B300 with `.so` Bundles &amp; Modal](/docs/guides/remote-modal/), and [Building Wheels](/docs/building-wheels/).
- **Reference:** [CLI Reference](/docs/reference/cli/) (`sleek` and `sleek-ptx` commands and environment variables) and [Release Changelog](/changelog/).
- **Policy:** [Findings &amp; Disclosure Policy](/policy/).
