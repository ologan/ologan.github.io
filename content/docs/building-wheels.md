---
title: "Building wheels"
navTitle: "Building Wheels"
description: "Build and test manylinux_2_28 abi3 wheels for ologan-sleek and sleek-ptx on x86_64 and aarch64."
group: "reference"
weight: 42
---

The release wheels are built inside the `manylinux_2_28` container of the Python Packaging Authority, so that they
install on any Linux with glibc 2.28 or later. One build gives four files:

| File | What it is |
|---|---|
| `ologan_sleek-VERSION-cp311-abi3-manylinux_2_28_ARCH.whl` | The runtime and its native module (`import sleek`), for every CPython from 3.11 (the stable ABI) |
| `ologan_sleek-VERSION.tar.gz` | The `ologan-sleek` source distribution |
| `sleek_ptx-VERSION-py3-none-any.whl` | The PTX checks, pure Python |
| `sleek_ptx-VERSION.tar.gz` | The `sleek-ptx` source distribution |

The native module is Rust (PyO3, built with maturin). It loads the NVIDIA driver when it first needs it, so the build
needs neither a GPU nor a CUDA toolkit.

## On your machine

<div class="zone-row">{{< zone "cpu" "Local CPU · $0.00 (no GPU or CUDA toolkit)" >}}</div>

You need docker or podman. Then:

```bash
make wheels                      # x86_64, into dist/
ARCH=aarch64 make wheels         # 64-bit Arm, into dist/ as well
make test-wheels                 # install them in clean environments and run the CPU tests
```

`make wheels` runs `scripts/build-wheels.sh`. Inside the container it installs the Rust toolchain that
`rust-toolchain.toml` names and maturin, builds the `abi3` wheel against CPython 3.11, the source distributions, and
the pure-Python wheel, and lists `dist/`.

`make test-wheels` runs `scripts/test-wheels.sh`. For each of CPython 3.11, 3.12, 3.13, and 3.14 it makes an empty
environment in the same container, installs the two wheels from `dist/` (and nothing else from the tree), and runs the
CPU tests against the installed packages. Each Python prints one line of pytest's summary.

### Settings

Both scripts read these environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ARCH` | `x86_64` | `x86_64` or `aarch64` |
| `OUT` | `dist` | Where the wheels go (and where the tests look for them) |
| `CONTAINER` | First of `docker`, `podman` found | The container tool |
| `CONTAINER_OPTS` | Empty | Extra global options of that tool, for example another storage location |
| `PYTHONS` | `cp311-cp311 cp312-cp312 cp313-cp313 cp314-cp314` | The interpreters `test-wheels.sh` tries |

Three more, for `build-wheels.sh` only, save downloads on repeated builds:

| Variable | Meaning |
|---|---|
| `RUST_TOOLCHAIN` | A host toolchain directory (one with `bin/cargo`) to mount instead of installing one; must match the container's architecture |
| `MATURIN_BIN` | A static maturin executable to mount instead of installing maturin (same condition) |
| `CARGO_CACHE` | A host directory kept between builds for downloaded crates (default `target/cargo-home`) |

## Arm wheels on an x86_64 machine

`ARCH=aarch64` runs the Arm container. On an `x86_64` host that needs user-mode emulation: QEMU registered with the
kernel's `binfmt_misc` (on most distributions, the `qemu-user-static` package). Check with:

```bash
ls /proc/sys/fs/binfmt_misc/ | grep aarch64
```

Everything then works as on an Arm machine, only slower: the Rust compiler runs emulated. Build the two architectures
into separate folders if you want to test them separately (`ARCH=aarch64 OUT=dist/aarch64 make wheels`, then
`ARCH=aarch64 OUT=dist/aarch64 make test-wheels`), and leave `RUST_TOOLCHAIN` and `MATURIN_BIN` unset unless they are
Arm binaries.

The emulated tests check the wheel, its imports, and the host code. They cannot check a GPU: run the GPU tests
(`make test-gpu`) on an Arm machine with an NVIDIA GPU.

## Continuous integration

`.github/workflows/wheels.yml` runs on version tags (`v*`), pushes to `main` (rolling `dev` pre-release wheels), and
manual `workflow_dispatch`. It stages bundled `_dsl_data/`, builds the `abi3` wheel for each architecture on a native
runner (`ubuntu-latest` and `ubuntu-24.04-arm`), builds both source distributions and the `sleek-ptx` wheel, audits and
tests them in clean `manylinux_2_28` containers across CPython 3.11 and 3.14 (`verify-wheels`), and publishes the
verified assets plus `SHA256SUMS.txt` to GitHub Releases.
