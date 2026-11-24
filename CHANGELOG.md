# Changelog

All notable changes to **`tominer`** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-11-24

### Fixed
- **NVIDIA Blackwell (`sm_120`, RTX 50-series) `compact128` shared-memory alignment:** Align the logical `dyn_smem` base up to a 4 KiB (`0x1000`) boundary inside `prl_compact_gemm_jackpot` (bumping dynamic SMEM allocation from `90,240 B` to `94,336 B`, still well within the `99 KiB` opt-in limit) so peer-warp `A_stage` XOR addressing works when the Blackwell driver reserves `1 KiB` (`0x0400`) before `dyn_smem`. Preserves zero register spills (`local_bytes=0`) and native `ldmatrix.m16n16.x2.trans.b8` throughput.
- **Specialized-lane self-test resilience:** If an optional `compact128` lane fails startup self-test in either shared or `--isolate-gpus` worker mode, unload it and fall back cleanly to the verified standard lane instead of retiring the GPU with exit code `70`.

## [1.0.0] - 2026-11-24

Initial stable release of **`tominer`**, an open-source, 0% dev-fee PearlHash (`PRL`) GPU miner for NVIDIA CUDA and AMD HIP.

### Compute Kernels & GPU Backends
- **NVIDIA Ampere / Ada / Blackwell (`sm_86`, `sm_89`, `sm_120a`):**
  - Added the `compact128` 1×8-warp rank-128 basis-resident INT8 Tensor Core kernel (`128×384` CTA, `90 KiB` shared memory, strided `16×12`, `+63` SWAR base, zero register spills, L2-hot N-outer tile order, `0%` VRAM memory-bus load).
  - Added native Blackwell `sm_120a` (`compute_120a`) PTX support using `ldmatrix.m16n16.x2.trans.b8` with zero byte-permute instructions.
  - Added GPU BLAKE3 constant-fill Merkle leaf commitment (`prl_jobprep_const_leaf_cvs`) for `base_fill = +63` (`0x3F`).
  - Added Turing `sm_75` Tensor Core + non-Tensor `dp4a` routing, `sm_80` Ampere, and `sm_90a`/`sm_100a`/`sm_103a` `2×64` TMA-ready lanes, plus forward-compatible PTX fallback (`compute_75`/`80`/`89`/`90`/`120a`).
- **AMD RDNA2 (`gfx1030`/`1031`/`1032`/`gfx10-3-generic`):**
  - Added `prl_gemm_rdna2_dot4_basis_strided_8x16` (`128×256` macro-tile, `8×16 = 128` accumulators/thread, `56 KiB` LDS, rank-major `U_A` in LDS + Infinity-Cache-streamed `U_B`, `+63` SWAR expansion, `v_perm_b32` transpose, `83.7%` `v_dot4c_i32_i8` hot-loop density, zero spills).
- **AMD RDNA3 (`gfx1100`–`gfx1103`) & RDNA4 (`gfx1200`–`gfx1201`):**
  - Added RDNA3 Wave32 `128×256` direct-`B` `v_wmma_i32_16x16x16_iu8` strided `8×16` kernel (`20 KiB` A-only LDS, `0` B-LDS, `0` `ds_bpermute`, 2 WGs/CU occupancy).
  - Added RDNA4 Wave64 `256×256` `K=64` quad-step direct-`B` `v_wmma_i32_16x16x16_iu8` strided `8×16` kernel (`64 KiB` A-only LDS, GFX12 split barriers, `64.5%` `v_wmma` loop density, `0` `ds_bpermute`).
  - Added fused `prl_hip_gen_pack_a_*` and `prl_hip_gen_pack_b_*` K-panel generators with same-geometry in-place `b_packed` buffer reuse across block switches (`< 0.1 s` rebind latency, `~2.2 GiB` peak VRAM on `Main8192`).
- **Runtime Pipeline & Synchronization:**
  - Async 2-slot ping-pong CUDA/HIP Graph capture with overlapped shadow-stream nonce prep, `vram-guard` auto-geometry (`--vram-budget-mib`), Win32 `CreateWaitableTimerExW` high-resolution sync, chunked cancel-responsive predictive sleep, and device-VRAM `cancel_epoch` mirrors with dedicated high-priority cancel streams on AMD.

### Protocol, Networking & Correctness
- Pearl Stratum `v2` (`cert_version = 3`) with raw uncompressed `bincode` `PlainProof` default (negotiated `zstd`/`gzip`), same-socket v1 fallback (`-L`), bounded decompression & `bincode` decoding, `pearl.set_mining_params`, cancellable `pearl.challenge` solving, `--max-rejects`, `--max-difficulty`, `--diff-factor`, and strict `share_writer` no-replay guarantees.
- `rustls` TLS verification (DNS SNI & IP SAN), IP-literal DNS-over-HTTPS (`off`/`on`/`strict`) with bounded response bodies, and fail-closed all-traffic SOCKS5 proxy support.
- Mandatory 3-tier startup self-test and Rayon CPU `pow_ref` candidate verification gate before network submission.

### Supervision, Telemetry, Overclocking & Security
- Shared multi-GPU worker and opt-in `--isolate-gpus` per-GPU subprocess isolation (`AF_UNIX` `socketpair` + `PR_SET_PDEATHSIG` on Linux; authenticated loopback TCP + Job Objects on Windows), canonical exit codes (`0/1/2/70/72/73/74`), and 4-pass `vram_check` slab quarantine.
- Unprivileged `null`-honest telemetry (NVML, Linux `amdgpu` sysfs/`hwmon`, Windows ADL2), closed-loop fan control, thermal hysteresis, fixed-offset `--schedule`, offline `presets.toml`, isolated `tominer tune`, and full NVML/`amdgpu` transactional OC rollback with `O_EXCL` atomic `oc-baseline.json` persistence.
- Hardened `tominer-oc-helper` (`--socket-mode`, `--socket-group`, `--state-dir`, `SO_PEERCRED` on Linux, SDDL DACL + `FILE_FLAG_FIRST_PIPE_INSTANCE` + overlapped `CancelIoEx` on Windows).
- Hardened Axum API (`127.0.0.1:4068`, `64 KiB` body limit, SHA-256 constant-time API key auth, redacted `GET /config` including overlay passwords, serialized overlay mutations with cooldowns, `/summary`, `/metrics`, `/stats` with `--iter-profile` table).
- `xtask` offline `.prlkb` bundle builder/verifier, host-path-scrubbed release builds, and ELF64/PE32+ hardening & binary privacy audits.
