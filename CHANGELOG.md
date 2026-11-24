# Changelog

All notable changes to **`tominer`** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-11-24

### Performance & VRAM
- **NVIDIA `compact128` (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120a`) throughput & alignment:**
  - Extended `compact128` support to `sm_80` (Ampere datacenter) and `sm_90` (Hopper) alongside `sm_86`, `sm_89`, and `sm_120a`.
  - Disabled depth-2 slot overlap on CUDA `compact128` to eliminate L2 persisting-cache window collisions across concurrent chunks and restored active-stream D2H hit readback when idle, raising RTX 5070 live throughput to **`123.99 TH/s`** (`124.97 TH/s` peak, `656 GH/J` @ `189 W`, `0–1%` mem bus).
- **AMD RDNA2 (`gfx103x`) & RDNA3/4 (`gfx11xx`/`gfx12xx`) ultra-low-VRAM basis lanes:**
  - Added basis-resident rank-128 `hip-wmma-basis` kernels for RDNA3 (`gfx11xx`) and RDNA4 (`gfx12xx`), reducing total process VRAM to **`< 150 MiB`** while retaining packed-WMMA fallback for `rank > 128` (`rank <= 256`).
  - Fixed depth-2 `AdaptiveEventSync` EWMA doubling and blind predictive sleep across in-place job rebinds on AMD RDNA2 (`rebase_origin_now()`, `reset_warmup()`, and `<= 4 ms` early-exit `query_event()` probe), keeping RX 6700 XT steady at **`22.26–22.45 TH/s`** (`~170 MiB` VRAM, `96 MHz` mem) across live rebinds.

### Kernel & Correctness Fixes (Full Adversarial Audit)
- **CUDA `compact128` synchronization & alignment:** Fixed `prev_n_blk` write-after-read race across persistent CTA iterations, fixed `s_improved` write-after-read race in `schedule_b`/`schedule_joint`, added end-of-step compiler barrier in `k32_step_1x8_t`, raised `dyn_smem` alignment to `__align__(16)`, and marked `smem_ptr_to_u32` `asm volatile`.
- **AMD RDNA4 (`gfx12xx`) WMMA barriers & Wave64 reduction:** Inserted `s_wait_dscnt 0` before `s_barrier_signal -1` in GFX12 split-barrier signaling and fixed GFX12 Wave64 D-matrix lane reduction (`delta = 32`, `q`-indexed `kw`, `lane < 32` + `+(grp & 1u)` epilogue spill).
- **HAL, Pearl & Self-Test hardening:**
  - Excluded auxiliary Turing/TMA helper symbols from `primary_gemm_symbol()` resolution, rejected interior NUL bytes in PTX payloads, added TU116/TU117 Windows SKU-name fallback routing, enforced `hipGetDevicePropertiesR0600`, fixed `CudaEventOps` context binding (`Arc<PrimaryCtxGuard>`), destroyed `target_graph` on capture error, guarded `AdaptiveEventSync` EWMA updates against cancelled slices, fixed `ChallengeGuard` difficulty/LRU accounting and drop synchronization, and added `k % rank == 0` / `try_from_cert_version` validation in `pow_ref`.
  - Upgraded startup specialized-lane qualification (`qualify_specialized_lanes`) to exact 100% CPU-vs-GPU hit-set equality across RDNA2/3/4 basis + packed WMMA and CUDA `compact128` (exercising `m=257, n=1536, batch=2, compute_units=1` persistent CTA loops with non-null `cancel_epoch_dev`).
  - Attached the `vram_check` kernel bundle prior to post-fault VRAM quarantine runs in both shared and `--isolate-gpus` workers and failed closed with `Oom` if zero slabs can be allocated.

### Networking, Supervision, Telemetry, OC & Packaging Fixes
- **Stratum & Core:** Fixed `failover.rs` sustained-session failure reset, `ActiveChallenge.challenge_id` race, V1 `set_difficulty` + `explicit_target` handling, `last_job_at` update gating, O(n) `BoundedLineReader` + pre-decode base64 cap, clamped `share_writer` drain timeout, `IncrementalFrameReader` for partial `PRLI` IPC frames, Windows drop-before-rename log rotation, hook proxy-credential scrubbing + concurrent stdout/stderr draining, and full `[[gpu]]` TOML override validation.
- **Telemetry, OC, Daemon & API:**
  - Wired `[[gpu]]` TOML overrides, Tier-2 `<state_dir>/tuned/*.toml` loading, live `GpuHardwareInfo` (PCI vendor/device, UUID, fan count, power limits), `--gpu-reset-oc` baseline recovery, cross-platform Unix/Windows `OcHelperClient`, `4 s` OC helper keepalive heartbeats, and live `/control/oc` hardware callbacks in both shared worker and `--isolate-gpus` broker modes.
  - Forwarded `BrokerControlBridge` OC and overlay validation methods, isolated single-GPU OC rollback on fault/freeze (`exit 72`/`74`), quarantined broken `config.overlay.json` on `exit 73` reload failure, added `SetConsoleCtrlHandler` for graceful Windows Ctrl-C drain/rollback, eliminated Unix OC-helper socket `chmod` symlink TOCTOU, fixed `presets.toml` CMP 30HX/50HX IDs, and hardened `tominer tune` (`--state-dir`, `TOMINER_TUNE_LOSS`, hard trial deadline, `PR_SET_PDEATHSIG`/Job Objects, fail-fast on unprivileged OC skip).
  - Updated `xtask` (`build-release`, `verify-release`, `package-release`, `ci-all`, `nvcc`) with explicit Linux/MSVC hardening linker flags, `--target` + `CARGO_TARGET_DIR` + `.exe`/MinGW support, relative-path host-scrubbed CUDA/PTX builds, and checked integer arithmetic in `.prlkb`/ELF64 auditors.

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
