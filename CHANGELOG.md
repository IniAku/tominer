# Changelog

All notable changes to **`tominer`** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.2] - 2026-11-26

### Performance & VRAM
- **NVIDIA Turing (`sm_75`, RTX 20-series) basis-resident `compact128` (`16×8`) engine:**
  - Added a dedicated 7-kernel Turing `sm_75` `compact128` suite (`compact128_sm75_kernels.cu`, `1×8` warps, `128×256` CTA, planar zero-conflict `U_B` + `U_A` + ping-pong `A_stage` in `60 KiB` dynamic SMEM, `base_fill = +63`, strided `16×8`, register-resident rotated `jp0..jp15`, `236` regs / `0` spills CUBIN and `230` regs / `0` spills `.version 6.5` PTX) while keeping non-Tensor TU116/TU117 GPUs (GTX 16xx / MX450 / T400–T2000 / CMP 30HX) strictly on `dp4a`.
  - **Live RTX 2060 SUPER (`sm_75`) verification:** Sustained throughput jumped **4.23×** from `11.35 TH/s` to **`48.05 TH/s`** (**`48.59 TH/s`** peak, `26.47 TH/s/GHz` @ `1815 MHz`, `76%` of silicon INT8 IMMA peak) with **100% CPU `pow_ref` hit-set parity** (`7/7` and `18/18`), while live process VRAM dropped from **`~2.2 GiB`** to **`+127 MiB`** (`~17×` reduction).
- **NVIDIA Blackwell Datacenter (`sm_100`/`sm_103`) `compact128` routing:** Routed `sm_100`/`sm_103` to basis-resident `compact128` (`Gen16x12`) via `cuda-ptx-compute80-compact128-v1` while retaining dense TMA `2×64` fallback.
- **Expanded hybrid NVIDIA `.prlkb` bundle (`54` entries):** Added `cuda-sm75-compact128-v1` (`sm_75` CUBIN) and `cuda-ptx-compute75-compact128-v1` (portable `clang++` `.version 6.5` PTX) to `xtask build-kernels --vendor cuda`.

## [1.1.1] - 2026-11-25

### Performance
- **NVIDIA `compact128` (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120a`) 2× barrier-fused kernel:**
  - Cut inner-loop `BAR.SYNC` barriers in half (`2` per `r = 128` slice instead of `4`) using a 4-stage `A_stage` pipeline (`101,376 B` = exact `99 KiB` dynamic SMEM including `sm_120` 4 KiB alignment slack), zero-stall `slot 6` `my_a` prefetch, single-`LDG.64` lookahead schedule packing (`SCHED_JOINT_TAIL = 32`), 3× faster 1-round per-nonce `schedule_joint`, and unified 1-op `LOP3` folding across all architectures (`246` regs on `sm_86`/`sm_89`, `252` regs on `sm_120a`, `0` register spills everywhere).
  - Re-enabled depth-2 zero-bubble pre-launch on CUDA `compact128`, eliminated per-chunk `cuCtxSetLimit` L2 re-pinning overhead, and added graph-captured 4-byte pinned `hit_count_pinned` D2H readback (`d2h_ms` reduced from `~320 ms` to `< 0.002 ms`).
  - **Live throughput gains:** RTX 5070 (`sm_120a`) **`127.99 TH/s`** steady (**`130.68 TH/s`** peak, `+4.9%`–`+7.1%` over `v1.1.0`), RTX 4060 (`sm_89`) **`62.65 TH/s`** (`+4.0%` at `2775 MHz`), RTX 3060 (`sm_86`) **`49.77 TH/s`** (`51.46 TH/s` peak), RTX 3050 (`sm_86`) **`35.51 TH/s`**, and RTX 2060 SUPER (`sm_75`) **`11.35 TH/s`** on native Turing Tensor Core CUBIN.

### Fixes & Compatibility
- **Hybrid NVIDIA `.prlkb` bundles (`xtask` + HAL):** `xtask build-kernels --vendor cuda` now compiles SM-specialized CUBINs (`sm_75`–`sm_120a`) via `nvcc` alongside portable `clang++` PTX fallbacks (`.version 6.3`/`7.0`/`7.8`/`8.7`), and `CudaDevice` now falls back seamlessly from CUBIN to portable PTX across all roles (`gemm`, `compact128`, `jobprep`, `challenge`, `vram_check`).
- **CUDA 12.x driver safety guard:** Added `check_cubin_driver_abi_compat` to reject CUDA 13.0+ CUBINs (`EI_OSABI=0x41`, `EI_ABIVERSION >= 8`) before `cuModuleLoadDataEx` on CUDA 12.x drivers (`< 13.0`), preventing `0xC0000005` crashes in older `nvcuda.dll` builds (verified live on driver `551.86` / CUDA `12.4`) and routing cleanly to portable PTX.
- **Prevented `nvcc` SMEM LICM hoisting on `sm_86`/`sm_89`:** Marked `lds_u32x4_imm` and `ldmatrix_*_smem_imm` `asm volatile`, eliminating pre-loop hoisting of Stage 3's `a_my_base` prefetch and freeing 5 registers (`251 -> 246`) on Ampere/Ada.
- **Runtime & tuner reliability:** Fixed a latent in-place job-rebind race when `batch` grows under depth-2 (`ensure_slot_capacity` + `ensure_graph_pool` before `rebind_job`), tightened `compact128` SMEM metadata alignment-slack bounds (`(init_smem - raw_smem) >= 128`), guarded `AdaptiveBatchTuner` against oscillation across large non-standard divisor gaps, aligned `MockDevice::alloc_pinned_mapped` to `64 B`, and added a `Drop` leak warning on `GpuExecutionPipeline`.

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
