# `tominer`

Clean-room, open-source **PearlHash (`PRL`) GPU miner** written in Rust with offline-compiled CUDA and HIP kernels (`0%` dev fee).

- **Algorithms & GPUs only:** PearlHash / NoisyGEMM (`rank=128`) on NVIDIA (`sm_75`+ Turing through Blackwell) and AMD (`gfx103x` RDNA2 `v_dot4_i32_i8`, `gfx11xx`/`gfx12xx` RDNA3/4 Wave32 INT8 `WMMA`).
- **Zero hidden behavior:** `0%` dev fee, zero call-homes, zero executable packers or anti-profilers, zero ring-0 drivers, and zero OpenCL/Mesa Rusticl dependencies (`dlopen` `libcuda.so.1`/`nvcuda.dll` and `libamdhip64.so`/`amdhip64*.dll`).
- **Correctness first:** Every backend runs a 3-tier startup self-test (GPU Merkle tree verification, deterministic dual-hit GEMM check, PTX/`gfx10-3-generic` qualification) before hashing, and every share candidate is verified by the Rayon CPU `pow_ref` gate before network submission.

---

## Architecture Overview

| Crate / Directory | Role |
| --- | --- |
| [`crates/tominer-daemon`](crates/tominer-daemon) | CLI (`clap`), OS supervisor (`PR_SET_PDEATHSIG` / Windows Job Objects), shared & `--isolate-gpus` `PRLI` IPC, runtime & `tune` |
| [`crates/tominer-core`](crates/tominer-core) | Unified `config.toml` + `config.overlay.json`, exit-code FSM (`0/1/2/70/72/73/74`), pause masks, wire protocol, rotating logs |
| [`crates/tominer-hal`](crates/tominer-hal) | Zero-link `dlopen` CUDA/HIP HAL, SHA-256-indexed `.prlkb` bundle verification, CUDA Graphs / L2 persistence, `vram_check` |
| [`crates/tominer-pearl`](crates/tominer-pearl) | PearlHash / NoisyGEMM kernels orchestration, `pow_ref` CPU verifier, zero-alloc `SliceExecutor`, nonce scheduler, `challenge` solver |
| [`crates/tominer-stratum`](crates/tominer-stratum) | Pearl Stratum `v2` state machine, `PlainProof` encoder, `share_writer`, `rustls` TLS, IP-literal DoH, all-traffic SOCKS5 |
| [`crates/tominer-hwmon`](crates/tominer-hwmon) | `null`-honest NVML / `amdgpu` sysfs / Windows ADL2 sensor sampler, closed-loop fan controller, schedule & OC manager |
| [`crates/tominer-api`](crates/tominer-api) | Localhost Axum telemetry & control API (`127.0.0.1:4068`, `/health`, `/readyz`, `/summary`, `/metrics`, `/stats`, `/config`, `/control/*`) |
| [`crates/tominer-oc-helper`](crates/tominer-oc-helper) | Opt-in least-privilege OC helper (`Unix` socket / Windows local Named Pipe) |
| [`kernels/`](kernels) & [`xtask/`](xtask) | CUDA/HIP NoisyGEMM + jobprep kernels, `.prlkb` bundle builder (`xtask build-kernels`), ELF/PE hardening checker (`xtask verify-release`) |
| [`deploy/`](deploy) | Hardened systemd units and rootless Podman/Docker container manifests |

Full design specifications live under [`architecture specification`](architecture specificationREADME.md).

---

## Platform & Hardware Support

| Capability | Linux | Windows |
| --- | --- | --- |
| NVIDIA Compute (`sm_75`..`sm_120`, CUDA Driver API `dlopen`) | Full (`--cuda` `.prlkb`) | Full (`--cuda` `.prlkb`) |
| AMD Compute (`gfx103x` RDNA2, `gfx11xx`/`gfx12xx` RDNA3/4 via HIP) | Full (`--amd` `.prlkb`) | Full (`--amd` `.prlkb`) |
| Shared & `--isolate-gpus` `PRLI` Supervision | Full (`AF_UNIX` `socketpair` + `PR_SET_PDEATHSIG`) | Full (256-bit loopback TCP + Job Objects) |
| Unprivileged Telemetry (`null` on missing sensors) | Full (NVML + `amdgpu` sysfs/`hwmon`) | Full (NVML + ADL2 `PMLog`/`OverdriveN`) |
| Opt-in OC / Power / Clocks / Fan Control | Full (`amdgpu` sysfs + NVML + `tominer-oc-helper`) | NVML power/clock locks supported; **AMD ADL2 OC writes & NVAPI voltage/P-state offsets are read-only / unimplemented** (emit explicit warnings) |

**Packaging Notes:**
- **Kernel bundles:** Pre-built Clang PTX bundles (`--clang-ptx`) compile forward-compatible PTX (`compute_75/80/89/90`) without requiring CUDA Toolkit on the build host, which triggers extended 4-geometry JIT self-test on CUDA startup. Building with official NVIDIA `nvcc` (`cargo xtask build-kernels --vendor cuda`) adds native SM CUBINs alongside PTX.
- **Unsigned Windows binaries:** Release Windows binaries cross-compiled with MinGW are **not** Authenticode-signed.
- **Public pool validation:** All automated Stratum `v2` tests run against isolated (`unshare -Urn`) localhost mock pools; run a burn-in against your target external Pearl pool before production deployment.

---

## Building from Source

**Requirements:**
- Rust `1.85+`
- AMD HIP kernel compilation: ROCm (`hipcc`, tested with ROCm `AMD clang 24`)
- NVIDIA CUDA kernel compilation: either LLVM/Clang (`clang++` with NVPTX target via `--clang-ptx`) or NVIDIA CUDA Toolkit (`nvcc`)

```bash
# 1. Build offline SHA-256 kernel bundles into target/prlkb/
cargo xtask build-kernels --vendor amd --all-amd --json
cargo xtask build-kernels --vendor cuda --clang-ptx --json   # or omit --clang-ptx if nvcc is installed

# 2. Build release binaries
cargo build --release -p tominer-daemon -p tominer-oc-helper

# 3. Verify ELF/PE hardening gates, bundle integrity, and zero forbidden domains/exit codes
cargo xtask verify-release --json
```

---

## Quick Start

```bash
# Discover GPUs without initializing OpenCL/Rusticl
./target/release/tominer --list-devices --json

# Run standalone GPU self-test (Merkle + dual-hit GEMM + 16 MiB VRAM check + challenge)
./target/release/tominer self-test --kernel-bundle target/prlkb/tominer-hip.prlkb --vram-check-mib 16 --challenge --json

# Generate a starter config.toml
./target/release/tominer init-config --output config.toml

# Start mining (shared multi-GPU worker; add --isolate-gpus for per-GPU fault isolation)
./target/release/tominer -o stratum+tcp://pool.example.com:3333 -u prl1qyouraddress.rig0

# Profile & tune efficiency offline on an isolated GPU
./target/release/tominer tune --loss 3%
```

When `--api-listen` is active (default `127.0.0.1:4068`), `/health`, `/readyz`, `/summary`, `/metrics`, and `/stats` provide live rig telemetry (`--api-key` is mandatory whenever `--api-control` is enabled).

---

## Verification & Observed Hardware Spot-Checks

```bash
# Isolated workspace unit + integration suite (zero public pool connections)
unshare -Urn sh -c 'ip link set lo up && cargo test --workspace --all-features'

# Strict lint across all targets
cargo clippy --workspace --all-targets --all-features -- -D warnings

# 6-shape pow_ref parity, 1024x2048x1024 throughput, and full 16384x65536x8192 mainnet GPU smoke
cargo test -p tominer-pearl --test kernel_bench_parity -- --nocapture
```

| Hardware (OS / Driver Path) | Verified Scope | Observed Results |
| --- | --- | --- |
| **AMD RX 6700 XT** (`gfx1031`, Linux ROCm HIP) | `self-test`, 6-shape `pow_ref` parity, `1024x2048x1024` bench, mainnet `16384x65536x8192` smoke | `self-test`: `17 ms` (`0` bad VRAM slabs); `1024x2048x1024` `8x16 n=16`: `3.80 M H/s` (`16x16 n=1`: `409.81 GMAC/s`); `16384x65536x8192`: `jobprep=345.1 ms`, `vram_delta=684 MiB`, `2.36 M H/s` (`887.10 ms/slice`) |
| **NVIDIA RTX 4060 Ti** (`sm_89`, Windows CUDA PTX) | `self-test` (4 geometries + 4 MiB L2 persist) & `live_cuda_smoke` (`256x512x256` mock pool) | `self-test`: `36 ms`; smoke `/summary`: `11.09 M H/s`, `28.58 W`, `460` `pow_ref` shares (`0` rejected) |
| **NVIDIA GTX 1660 SUPER** (`sm_75`, Windows CUDA `dp4a` PTX) | `self-test` (4 geometries) & `live_cuda_smoke` (`256x512x256` mock pool) | `self-test`: `52 ms`; smoke `/summary`: `4.68 M H/s`, `37.31 W`, `256` `pow_ref` shares (`0` rejected) |
| **AMD RX 7600** (`gfx1102`, Windows HIP + ADL2) | `--list-devices`, `self-test`, live ADL2 `PMLog` telemetry | `32` normalized CUs, `self-test`: `26 ms`, `0` bad VRAM slabs, live edge `38 °C` / hotspot `39 °C` / `3 W` idle |

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT License ([`LICENSE-MIT`](LICENSE-MIT))

at your option.
