---
title: "Schema-3 Verification Records"
navTitle: "Schema-3 Records"
description: "How Sleek enforces verified-before-launch execution using content-keyed PTX fingerprints, static fence lint, and GPU oracle digests."
url: "/docs/guides/verification-records/"
group: "verify"
weight: 38
---

Sleek's unified kernel front door (`sleek.kernel(...)`, backed by `import sleek.hosted`) enforces a **verified-before-launch** contract: a
compiled kernel cannot launch through the guarded host unless a matching Schema-3 verification record exists for its
`(norm, bag, target, contracts, numeric_hash)` tuple.

## What a Record Proves

Each JSON record under `baselines/<target>/<program>.json` (and bundled inside the `ologan-sleek` `{{< fact "version" >}}` wheel under
`_dsl_data/`) captures:

| Field | Meaning |
|---|---|
| `schema` | Always `3`. |
| `program_hash` &amp; `plan_hash` | Canonical program &amp; plan hashes (plus target-independent `numeric_hash`). |
| `ptx.norm` &amp; `ptx.bag` | Structural PTX fingerprints computed by `sleek-ptx` &mdash; invariant to symbol renaming and register renumbering, sensitive to instruction changes. |
| `lint` | Static `sleek-ptx` fence-lint verdict on both the kernel (`pass` or `vacuous`) and its paired unfenced control (`fail`). |
| `class` | Verification strength: `exact` (bit-for-bit vs exact NumPy interpreter), `exact-on-product`, `bound` (within float64 error bound), `contract` (explicit opt-in fast-math contract with two-statement proof), or `attested`. |
| `verified` | Live GPU oracle result, output SHA-256 digest, card name, and timestamp. |

## Inspecting Bundled Records

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00" >}}</div>

Check which targets and verification classes are bundled in your installed wheel:

```bash
sleek doctor --no-gpu
sleek catalog --target sm_100f
```

## Stamping a New Record

<div class="zone-row">{{< zone "gpu" "Local GPU · $0.00" >}} {{< zone "remote" "Remote · Modal B200 / B300" >}}</div>

After writing or modifying a kernel, verify it on your target GPU (local or Modal) and stamp its Schema-3 record:

```bash
# Local GPU ($0.00)
sleek verify rms_norm_bf16 --backend local --write-record

# Remote B200 via cached .so bundle (zero remote compile)
sleek verify rms_norm_bf16 --backend modal:B200 --max-usd 0.50 --write-record

# Cross-target compile/lint/verify-port workflow backed by VerdictCache
sleek verify rms_norm_bf16 --local sm_120a --remote sm_100f
```

Because records are keyed by PTX fingerprint `(norm, bag)` rather than file timestamps, any rebuild that produces the
same machine instructions matches the existing record automatically; any change that alters PTX requires fresh
verification before launch. See also [PTX checks](/docs/ptx/#fingerprints-and-records) and
[Remote Modal `.so` execution](/docs/guides/remote-modal/).
