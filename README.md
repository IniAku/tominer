<p align="center">
  <img src="assets/tominer-logo.jpg" width="240" alt="tominer logo" />
</p>

<h1 align="center">tominer</h1>

<p align="center">
  <strong>High-performance, 0% dev-fee GPU miner for PearlHash (<code>PRL</code>) on NVIDIA &amp; AMD</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-1.1.1-brightgreen" alt="Version 1.1.1" />
  <img src="https://img.shields.io/badge/Rust-1.85%2B-orange" alt="Rust 1.85+" />
  <img src="https://img.shields.io/badge/Dev%20Fee-0%25-brightgreen" alt="0% Dev Fee" />
  <img src="https://img.shields.io/badge/Compute-NVIDIA%20CUDA%20%26%20AMD%20HIP-blue" alt="CUDA and HIP" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

**`tominer`** is an open-source, single-algorithm **PearlHash (`PRL`)** GPU miner written in Rust with offline-compiled CUDA and HIP compute kernels. It is built from first principles for near-peak silicon throughput, strict share correctness, hardware safety, and full operator sovereignty.

## Why `tominer`?

- **0% Dev Fee & Zero Call-Homes:** No hidden fee pools, no remote telemetry beacons, no cloud OC dependencies, and no external `wget`/`curl` shell-outs. Outbound connections are restricted strictly to your configured pool(s), optional IP-literal DoH resolvers, and optional SOCKS5 proxy.
- **Near-Peak GPU Kernels & Ultra-Low VRAM Across NVIDIA & AMD:**
  - **NVIDIA Turing (`sm_75`, Tensor Core RTX 20-series):** Dedicated rank-128 basis-resident `compact128` 1×8-warp Tensor Core engine (`128×256` CTA, `60 KiB` planar SMEM, strided `16×8`, `+63` SWAR base, `236` regs, zero spills, **`~127 MiB` VRAM delta**).
  - **NVIDIA Ampere / Ada / Hopper / Blackwell (`sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`/`103a`, `sm_120a`):** Rank-128 basis-resident `compact128` 1×8-warp Tensor Core engine (`128×384` CTA, `2×` barrier-fused 4-stage pipeline, `101,376 B` = `99 KiB` 4 KiB-aligned shared memory, `+63` SWAR base, zero register spills, depth-2 pinned graph pipeline, native `sm_120a` `ldmatrix.m16n16.x2.trans.b8`, **`< 200 MiB` total VRAM** and **`0–2%` memory-bus load**).
  - **AMD RDNA2 (`gfx103x`):** Rank-major `v_dot4c_i32_i8` strided `8×16` basis-gather (`+63` SWAR base, Infinity-Cache-resident `U_B`, `56 KiB` LDS, **`~170 MiB` total VRAM**, depth-2 overlapped execution with sub-ms in-place job switching and VRAM-backed cooperative cancellation).
  - **AMD RDNA3 / RDNA4 (`gfx11xx` / `gfx12xx`):** Basis-resident rank-128 `hip-wmma-basis` INT8 `v_wmma_i32_16x16x16_iu8` strided `8×16` engines (`< 150 MiB` total VRAM, `8–32 MiB` Infinity-Cache `U_B`; Wave32 `128×256` on RDNA3 and **Wave64** `256×256` `K=64` quad-step with GFX12 split barriers on RDNA4) with automatic packed-WMMA fallback for `rank > 128`.
- **Zero OpenCL / Mesa Rusticl Hangs:** Dynamically loads `libcuda.so.1` / `nvcuda.dll` and `libamdhip64.so` / `amdhip64.dll` (plus Linux `/dev/kfd`) via `dlopen`. Never touches `libOpenCL` or invokes runtime `comgr` source compilation.
- **Unpacked & Profiler-Friendly:** Zero executable packers, obfuscators, anti-profilers, or ring-0 drivers (`*.sys`). Release binaries are path-scrubbed and hardened (`PIE`, `Full RELRO`, `NX`, `CET/ASLR`) while running cleanly in rootless containers and under standard profilers (`ncu`, `rocprof`, `perf`, `gdb`).
- **Two-Stage Correctness Gate:** Every GPU must pass a mandatory 3-tier startup self-test (GPU BLAKE3 Merkle commitment, deterministic dual-hit GEMM parity, and PTX / generic-ISA qualification) before hashing, and every candidate share is verified on CPU (`pow_ref`) prior to network submission.
- **Fault Isolation & VRAM Quarantine:** Optional per-GPU subprocess isolation (`--isolate-gpus`) and automatic 4-pass post-fault `vram_check` slab quarantine on recoverable GPU faults (`exit 72`).
- **Always-On Unprivileged Sensors:** Reads NVML, Linux `amdgpu` sysfs/`hwmon`, and Windows ADL2 without root privileges, reporting unavailable metrics strictly as `null` rather than fabricating `0`.

---

## Supported Hardware & Platforms

### GPU Architectures

| Vendor | Supported Targets | Representative GPUs | Compute Backend & Primary Lane |
| --- | --- | --- | --- |
| **NVIDIA Turing (Tensor)** | `sm_75` | RTX 2060–2080 Ti, CMP 40HX/50HX | `compact128` 1×8-warp basis-resident INT8 Tensor Core (`16×8`, `60 KiB` SMEM, `236` regs, zero spills, `~127 MiB` VRAM delta) + `405/810 MHz` fallback |
| **NVIDIA Turing (non-Tensor)** | `sm_75` (`compute_75`) | GTX 1650–1660 Ti / SUPER, MX450, T400–T2000, CMP 30HX | CUDA Driver API (`dp4a` lane, auto-routed by PCI ID + Windows SKU-name fallback) |
| **NVIDIA Ampere** | `sm_80`, `sm_86` | A100, CMP 90HX/170HX (`sm_80`); RTX 3050–3090 Ti (`sm_86`) | `compact128` 1×8-warp basis-resident INT8 Tensor Core (`sm_80`/`sm_86`) + `mma.sync.m16n8k32.s8` + CUDA Graphs & L2 persistence |
| **NVIDIA Ada Lovelace** | `sm_89` | RTX 4060–4090, L40S | `compact128` 1×8-warp 2× barrier-fused basis-resident (`99 KiB` SMEM, `+63` SWAR, `246` regs, zero spills) + CUDA Graphs & Conditional Handles |
| **NVIDIA Hopper** | `sm_90a` | H100, H200 | `compact128` basis-resident (`sm_90`) + `mma.sync.aligned.m16n8k32.s8` + TMA `CUtensorMap` `2×64` lane |
| **NVIDIA Blackwell** | `sm_100a`, `sm_103a`, `sm_120a` | B200/B300 (`sm_100a`/`103a`), RTX 5050–5090 (`sm_120a`) | `compact128` basis-resident (`sm_100`/`103` via `compute_80` PTX; `sm_120a` native `ldmatrix.m16n16.x2.trans.b8`) + TMA `2×64` fallback |
| **NVIDIA Forward-Compat** | `compute_75`/`80`/`89`/`90`/`120a` PTX | Newer / unlisted CUDA GPUs | Verified PTX JIT (gated strictly on startup self-test & `pow_ref`) |
| **AMD RDNA2** | `gfx1030`, `gfx1031`, `gfx1032`, `gfx10-3-generic` | RX 6500 XT–6950 XT, RX 6700 XT, RX 6750 GRE, BC-250 | Offline HIP HSACO (`v_dot4c_i32_i8` Wave32 rank-major strided `8×16` basis-gather, `+63` SWAR, Infinity Cache `U_B`, depth-2 overlapped) |
| **AMD RDNA3** | `gfx1100`–`gfx1103` | RX 7600–7900 XTX | Offline HIP HSACO (`hip-wmma-basis` Wave32 `128×256` `< 150 MiB` VRAM + packed-WMMA fallback for `rank > 128`) |
| **AMD RDNA4** | `gfx1200`–`gfx1201` | RX 9060 / 9060 XT / 9070 / 9070 XT | Offline HIP HSACO (`hip-wmma-basis` **Wave64** `256×256` `K=64` quad-step `< 150 MiB` VRAM, GFX12 split barriers + packed-WMMA fallback) |

> **Unsupported Legacy GPUs:** Pre-Turing NVIDIA (`sm_61` Pascal, `sm_70` Volta), pre-RDNA2 AMD (Polaris/Vega `gfx8xx`/`gfx9xx`, RDNA1 `gfx101x` such as RX 5500 XT / RX 5700 XT), and Intel GPUs are outside the support floor and are cleanly rejected with an explicit `unsupported_arch` status rather than producing invalid shares.

### OS Feature Matrix

| Capability | Linux (`x86_64`) | Windows (`x86_64`) |
| --- | --- | --- |
| NVIDIA Compute (`dlopen` `libcuda.so.1` / `nvcuda.dll`) | Full | Full (with Win32 high-res waitable timer sync) |
| AMD Compute (`dlopen` `libamdhip64.so` / `amdhip64.dll`) | Full (via `/dev/kfd`, Rusticl-immune) | Full (Adrenalin HIP runtime) |
| Shared Worker & `--isolate-gpus` Supervision | Full (`socketpair` + `PR_SET_PDEATHSIG`) | Full (Authenticated loopback TCP + Job Objects) |
| Unprivileged Hardware Telemetry (`null` on missing) | Full (NVML + `amdgpu` sysfs/`hwmon`) | Full (NVML + ADL2 `PMLog`/`OverdriveN`) |
| Opt-in OC, Power, Clocks & Fan Control | Full (`amdgpu` sysfs + NVML + `tominer-oc-helper`) | NVML power/clock locks & rollback supported; **AMD ADL2 OC writes & NVAPI voltage/P-state offsets are read-only / unimplemented** (emit clear warnings) |

---

## Live Hardware Benchmarks (`v1.1.1`)

Measured live on mainnet Pearl Stratum `v2` (`cert_version = 3`, `100%` CPU `pow_ref` verification, `0%` dev fee, `0` rejected/stale shares):

| GPU / Arch | Platform | Active Lane & Mode | Sustained Hashrate | Board Power & Efficiency | Process VRAM Delta |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA RTX 5070** (`sm_120a`, 48 SMs) | Windows CUDA | `compact128` (`16×12`, 2× fused `LDSM.b8`) | **`127.99 TH/s`** *(130.68 pk)* | `213.3 W` (`600 GH/J`) | **`~191 MiB`** *(0–2% mem bus)* |
| **NVIDIA RTX 4060** (`sm_89`, 24 SMs) | Windows CUDA | `compact128` (`16×12`, 2× fused CUBIN) | **`62.65 TH/s`** *(62.68 pk)* | `2775 MHz` (`22.58 TH/s/GHz`) | **`~140 MiB`** *(0% mem bus)* |
| **NVIDIA RTX 3070** (`sm_86`, 46 SMs) | Windows CUDA | `compact128` (`16×12` strided) | **`75.98–80.57 TH/s`** | `176.2 W` (`431 GH/J`) | **`150 MiB`** *(0% mem bus)* |
| **NVIDIA RTX 3060** (`sm_86`, 28 SMs) | Windows CUDA 12.4 | `compact128` (`16×12`, portable PTX) | **`49.77 TH/s`** *(51.46 pk)* | `168.0 W` (`296 GH/J`) | **`~145 MiB`** *(0% mem bus)* |
| **NVIDIA RTX 3050** (`sm_86`, 20 SMs) | Windows CUDA | `compact128` (`16×12`, 2× fused CUBIN) | **`35.51 TH/s`** *(35.64 pk)* | `1897 MHz` (`18.72 TH/s/GHz`) | **`~140 MiB`** *(0% mem bus)* |
| **NVIDIA RTX 2060 SUPER** (`sm_75`, 34 SMs) | Windows CUDA | `compact128` (`16×8`, Turing CUBIN) | **`48.05 TH/s`** *(48.59 pk)* | `207.8 W` (`231 GH/J`) | **`~127 MiB`** |
| **AMD RX 6700 XT** (`gfx1031`, 40 CUs) | Linux HIP | `rdna2-basis` (`8×16` strided, depth-2) | **`22.26–22.45 TH/s`** | `195–205 W` (`114 GH/J`) | **`~170 MiB`** *(96 MHz mem)* |
| **AMD RX 7600** (`gfx1102`, 32 CUs) | Windows HIP + ADL2 | `hip-wmma-basis` (`8×16` strided) | **`18.82 TH/s`** | `181 W` (`104 GH/J`) | **`< 150 MiB`** |
| **AMD RX 6500 XT** (`gfx1034`, 4 GiB) | Windows HIP | `rdna2-basis` (`8×16` strided) | **`9.17 TH/s`** | `91 W` (`101 GH/J`) | **`~170 MiB`** *(4 GiB-safe)* |

*Note: Because `compact128`, `rdna2-basis`, and `hip-wmma-basis` keep the rank-128 factorized basis resident on-chip instead of materializing full multi-GiB `A`/`B` matrices in VRAM, `tominer` uses **3.6× to 53× less VRAM** than dense miners—enabling full-speed mining on 4 GiB GPUs (e.g. RX 6500 XT) and dual-workload desktops while running memory clocks at idle (`96–405 MHz`).*

---

## Protocol & Execution Highlights

- **Pearl Stratum `v2` (`cert_version = 3`):** Supports named-object `mining.authorize` (`type: "v2"`, raw uncompressed `bincode` `PlainProof` default up to `4 MiB` with negotiated `zstd`/`gzip` compression) and automatic same-socket v1 array fallback (`-L`/`--legacy-auth`), strict `76 B` hex header validation, `pearl.set_mining_params`, deduplicated/cancellable `pearl.challenge` solving, bounded no-replay `share_writer`, and fail-closed `cert_version > 3` guard.
- **GPU Merkle Commitment Offload:** Builds both `base_fill = 0` and `base_fill = +63` (`0x3F`) constant-matrix BLAKE3 Merkle trees on GPU (`prl_jobprep_zero_leaf_cvs` / `prl_jobprep_const_leaf_cvs`) with compact spine caching on host.
- **`vram-guard` Auto-Geometry:** Automatically selects the highest-throughput qualified `(M, N, K, tile)` geometry fitting each GPU's free VRAM minus `512 MiB` headroom (or an explicit `--vram-budget-mib` cap) when the pool does not mandate fixed dimensions.
- **Async 2-Slot Ping-Pong Graphs & Low-Latency Cancellation:** Pre-captures CUDA/HIP Graphs across ping-pong slots, overlaps next-nonce prep on a shadow stream, and uses device-VRAM `cancel_epoch` mirrors + chunked high-res event polling for `< 20 ms` cooperative job cancellation without PCIe coherent stalls.

---

## Quick Start

### 1. Discover GPUs

Verify hardware detection cleanly without touching OpenCL:

```bash
./tominer --list-devices
./tominer --list-devices --json
```

### 2. Run Hardware Self-Test

Validate your kernel bundle, run the 3-tier startup self-test, stress free VRAM (`vram_check`), and verify `blake3` challenge solving:

```bash
./tominer self-test --kernel-bundle target/prlkb/tominer-hip.prlkb --vram-check-mib 16 --challenge --json
```

*(Pass `--kernel-bundle target/prlkb/tominer-cuda.prlkb` on NVIDIA rigs, or omit `--kernel-bundle` to auto-discover alongside the binary.)*

### 3. Start Mining

Direct CLI launch:

```bash
./tominer \
  -o stratum+ssl://prl.kryptex.network:8048 \
  -u YOUR_PRL_WALLET \
  -w rig0
```

Multi-GPU fault isolation + failover pool + localhost monitoring:

```bash
./tominer \
  -o stratum+ssl://primary.example.com:8048 \
  -o stratum+tcp://backup.example.com:3333 \
  -u YOUR_PRL_WALLET \
  -w rig0 \
  --isolate-gpus \
  --enable-workers-ramp-up \
  --api-stats
```

Test hashing and CPU `pow_ref` share verification without submitting shares to a pool using `--dry-run`:

```bash
./tominer -o stratum+tcp://pool.example.com:3333 -u YOUR_PRL_WALLET --dry-run
```

### 4. Generate a `config.toml`

Create a schema-validated configuration file non-interactively (written with `0600` permissions on Unix):

```bash
./tominer init-config \
  --output config.toml \
  --url stratum+ssl://prl.kryptex.network:8048 \
  --user YOUR_PRL_WALLET \
  --worker rig0
```

Launch with config discovery (`./config.toml`, `/etc/tominer/config.toml` on Linux, `%ProgramData%\tominer\config.toml` on Windows) or pass `-c`:

```bash
./tominer -c config.toml
```

Configuration precedence (highest to lowest):
**`CLI flags` > `config.overlay.json` (API runtime mutations) > `config.toml` > `TOMINER_*` environment variables > built-in defaults**.

<details>
<summary>Example <code>config.toml</code> with failover, privacy, VRAM guard, thermal safety, and per-GPU overrides</summary>

```toml
schema_version = 1

[pool]
urls = [
  "stratum+ssl://primary.example.com:8048",
  "stratum+tcp://backup.example.com:3333",
]
user = "prl1qyourwalletaddress"
worker = "rig0"
password = "x"
legacy_auth = false
job_timeout_secs = 180
keepalive = false
send_stales = false
give_up_limit = 3
retry_time = "5s"
main_pool_reconnect = "10m"
report_stats = false
max_rejects = 5
# max_difficulty = 16.0
# diff_factor = 1.0

[network]
dns_over_https = "on"
doh_urls = [
  "https://1.1.1.1/dns-query",
  "https://8.8.8.8/resolve",
]
proxy = ""
proxy_dns = "remote"

[api]
bind = "127.0.0.1:4068"
key = "replace-with-strong-secret"
control = ["pause", "pool"]
state_dir = "."
stats_html = true

[tuning]
devices = "all"
# devices_pci = ["0000:01:00.0", "0000:09:00.0"]
# vram_budget_mib = 6144
isolate_gpus = true
enable_workers_ramp_up = true
status_interval_secs = 60
timezone = "0"
oc_profile = "balanced"
oc_config = "presets.toml"
gpu_reset_oc = true
no_reset_on_exit = false
force_mclock_810 = false
iter_profile = false
strict_thermals = true
shutdown_temperature_c = 90

[tuning.logging]
level = "info"
format = "plain"
max_size_mb = 50
max_files = 5
rotation = "size"

[[gpu]]
pci_bus_id = "0000:01:00.0"
lcore_mhz = 2100
lmem_mhz = 405
power_limit = "75%"
fan_target_c = 64
temp_stop_c = 82
temp_start_c = 70
schedule = "08:00-23:00"
```

</details>

---

## CLI Reference

### Subcommands

| Subcommand | Purpose |
| --- | --- |
| `tominer init-config` | Write a commented starter `config.toml` (`0600` on Unix) without prompts (`--output`, `--url`, `--user`, `--worker`, `--force`). |
| `tominer self-test` | Run GPU discovery, 3-tier self-test, bounded `vram_check` (`--vram-check-mib N`), and `--challenge` self-check (`--kernel-bundle`, `--disable-gpu-amd`, `--disable-gpu-nvidia`, `--json`). |
| `tominer tune` | Run an isolated single-GPU stabilized clock/power sweep within a hashrate loss budget (`--device <ID\|PCI> --loss 3 --step-secs 30 --temp-limit 80 --state-dir <DIR> --output <FILE> --oc-helper-socket <SOCK> --allow-unmonitored --apply`). |

### Core Options & Environment Variables

| Category | Key CLI Flags | Related `TOMINER_*` Env Vars |
| --- | --- | --- |
| **Config & Bundles** | `-c/--config <PATH>`, `-n/--dry-run`, `--kernel-bundle <PATH>` | `TOMINER_CONFIG`, `TOMINER_KERNEL_BUNDLE` |
| **Pool & Protocol** | `-o/--url`, `-u/--user` *(verbatim)*, `-w/--worker`, `-p/--password`, `-L/--legacy-auth`, `-j/--job-timeout` *(180s)*, `--keepalive`, `--send-stales`, `--give-up-limit`, `--retry-time` *(5s)*, `--main-pool-reconnect` *(10m, min 2m)*, `--report-stats`, `--max-rejects` *(5, 0 disables)*, `--max-difficulty`, `--diff-factor` | `TOMINER_POOL`, `TOMINER_WALLET`, `TOMINER_WORKER`, `TOMINER_PASSWORD`, `TOMINER_JOB_TIMEOUT`, `TOMINER_MAIN_POOL_RECONNECT`, `TOMINER_MAX_REJECTS`, `TOMINER_MAX_DIFFICULTY`, `TOMINER_DIFF_FACTOR` |
| **Network Privacy** | `--dns-over-https <off\|on\|strict>`, `--doh-url <URL>`, `--proxy <socks5://[u:p@]h:p>`, `--proxy-user`, `--proxy-pass`, `--proxy-dns <remote\|local>` | `TOMINER_DNS_OVER_HTTPS`, `TOMINER_DOH_URL`, `TOMINER_PROXY`, `TOMINER_PROXY_DNS` |
| **Devices & Recovery** | `-d/--devices <all\|0,1\|09:00.0>`, `--devices-pci <PCI_LIST>`, `--list-devices [--json]`, `--vram-budget-mib` *(alias `--vram-budget`)*, `--disable-gpu-amd`, `--disable-gpu-nvidia`, `--isolate-gpus`, `--enable-workers-ramp-up`, `--ramp-up-delay` *(2s)*, `--max-gpu-restarts` *(5)*, `--watchdog-timeout` *(120s, 0 disables)*, `--watchdog-script`, `--startup-script`, `--reboot-script`, `--strict-hooks` | `TOMINER_DEVICES`, `TOMINER_DEVICES_PCI`, `TOMINER_VRAM_BUDGET_MIB`, `TOMINER_ISOLATE_GPUS`, `TOMINER_RAMP_UP`, `TOMINER_DISABLE_GPU_AMD`, `TOMINER_DISABLE_GPU_NVIDIA`, `TOMINER_WATCHDOG_SCRIPT`, `TOMINER_STARTUP_SCRIPT`, `TOMINER_REBOOT_SCRIPT` |
| **Thermals & Schedule** | `--gpu-fan`, `--gpu-fan-target`, `--gpu-fan-min` *(30%)*, `--gpu-fan-max` *(100%)*, `--gpu-temp-stop`, `--gpu-temp-start` *(default `stop - 10`)*, `--gpu-sensors-disable`, `--strict-thermals`, `--shutdown-temperature`, `--schedule <HH:MM-HH:MM>`, `--timezone <[+-]HH:MM>` | `TOMINER_TIMEZONE` |
| **Overclocking & Perf** *(Opt-in)* | `--oc-profile <eco\|balanced\|max>`, `--oc-config <presets.toml>`, `--gpu-core`, `--gpu-core-delay`, `--gpu-lcore`, `--gpu-mem`, `--gpu-lmem`, `--gpu-power <W\|%>`, `--gpu-vddc-offset <-500..0>`, `--gpu-reset-oc`, `--no-reset-on-exit`, `--force-mclock-810`, `--oc-dry-run`, `--oc-helper-socket`, `--no-internal-nvml`, `--iter-profile` | `TOMINER_OC_PROFILE`, `TOMINER_OC_CONFIG`, `TOMINER_NO_RESET_ON_EXIT`, `TOMINER_FORCE_MCLOCK_810`, `TOMINER_ITER_PROFILE`, `TOMINER_KEEP_CUDA_ENV`, `TOMINER_NONCE_SEED` |
| **API & Logging** | `-a/--api-port` *(`127.0.0.1:4068`, `0` disables)*, `--api-key`, `--api-control <pause,pool,config,oc\|all>`, `--api-stats`, `--state-dir`, `-l/--log-level`, `--log-format <plain\|json>`, `-f/--log-file`, `--log-append`, `--log-max-size`, `--log-max-files`, `--log-rotation`, `-i/--status-interval` *(60s)*, `--no-tips`, `--no-color` | `TOMINER_API_PORT`, `TOMINER_API_KEY`, `TOMINER_API_CONTROL`, `TOMINER_API_STATS_HTML`, `TOMINER_STATE_DIR`, `TOMINER_LOG_LEVEL`, `TOMINER_LOG_FORMAT`, `NO_COLOR`, `FORCE_COLOR` |

> **Live Pool Hotkeys:** When running interactively in a TTY with more than one pool configured, press **`l`** to switch to the next pool or **`h`** to switch to the previous pool. In pipes, systemd, and containers, `stdin` is never altered.

---

## Localhost Telemetry & Control API (`:4068`)

By default `tominer` serves an HTTP API on **`127.0.0.1:4068`** (disable with `-a 0`; request bodies bounded to `64 KiB`):

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Liveness check (`200 OK`) |
| `GET /readyz` | Public | Readiness gate (`503` during init/self-test -> `200` once mining-ready) |
| `GET /summary` | API key *(if set)* / Control | Live JSON snapshot: `hashrate_{1m,15m,1h,6h}`, `efficiency_pct`, `last_share_at`, `eta_share_secs`, `effort_pct`, pool state, shares, per-GPU `nonces_per_sec`, `geometry`, honest `null` sensors, and optional `--iter-profile` timing breakdown |
| `GET /metrics` | API key *(if set)* / Control | Prometheus text metrics exposition (`prl_*` per-GPU/pool/miner series + `tominer_rig_hashrate_hs`) |
| `GET /stats` | API key *(if set)* + `--api-stats` | Minimal read-only static HTML dashboard (with optional `--iter-profile` breakdown table, strict CSP + HTML escaping) |
| `GET /config`, `PUT /config`, `DELETE /config/overlay` | Mandatory `--api-key` + `config` | Inspect effective config with source provenance (secrets & proxy credentials redacted) or atomically update `0600` `config.overlay.json` (`exit 73` reload, hourly capped at `12/hr`) |
| `GET /control/state`, `POST /control/pause`, `POST /control/resume`, `POST /control/pool` | Mandatory `--api-key` + `pause`/`pool` | Pause/resume GPUs (ORed with thermal & schedule pause mask; `10 s` cooldown) or switch active pool (`5 s` cooldown, `429 Retry-After`) |
| `GET/PUT/PATCH/DELETE /control/oc[/<gpu>]` | Mandatory `--api-key` + `oc` | Inspect, stage, update, or reset per-GPU OC settings (serialized against overlay mutations with cooldown protection) |

> `--api-control` **fails fast (`exit 1`)** if `--api-key` is omitted or empty. Pass credentials via `X-API-Key: <secret>` or `Authorization: Bearer <secret>` (verified in constant time over SHA-256 digests).

---

## Overclock Presets, Tuning & Privilege Boundary

- **Offline Presets (`presets.toml`):** Ships local `eco`, `balanced`, and `max` profiles for common NVIDIA & AMD GPUs (embedded fallback + auto-discovery of `./tominer-presets.toml` or explicit `--oc-config presets.toml`, previewable via `--oc-dry-run`).
- **Isolated Offline Tuner (`tominer tune`):** Profiles clock/power/undervolt steps in a single-GPU isolated subprocess (`--isolate-gpus`) without restarting sibling cards, saving a human-readable TOML profile under your state directory (`--state-dir`).
- **Least-Privilege OC Helper (`tominer-oc-helper`):** Keeps mining completely unprivileged (`video`/`render` groups only on Linux). When opting into clock/power/voltage control, run `tominer-oc-helper` under systemd ([`deploy/tominer-oc-helper.service`](deploy/tominer-oc-helper.service)) with `--socket-mode 0660 --socket-group tominer --state-dir /var/lib/tominer` (Linux `SO_PEERCRED` peer auth) or Windows DACL-restricted Named Pipe rather than running the miner itself as `root` / Administrator. Baselines are persisted atomically to `oc-baseline.json` and restored on exit, fault, or lease expiry.
- **Closed-Loop Thermal Protection:** Smoothly ramps fans (`±3%` every `10 s` within `[--gpu-fan-min, --gpu-fan-max]`), pauses individual cards at `--gpu-temp-stop` until cooling to `--gpu-temp-start`, honors fixed UTC-offset `--schedule` windows (dropping pool sockets when all GPUs are scheduled off), and enforces `--shutdown-temperature` limits.

---

## Deployment (systemd & Rootless Containers)

Deployment templates are provided in [`deploy/`](deploy):

- **Linux `systemd`:** [`deploy/tominer.service`](deploy/tominer.service) (with `RestartPreventExitStatus=70`) and [`deploy/tominer-oc-helper.service`](deploy/tominer-oc-helper.service) configure `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome=true`, and least-privilege OC isolation.
- **Rootless Containers (Podman / Docker):**
  - **AMD ROCm/HIP (`/dev/kfd` + `/dev/dri`):** [`deploy/Containerfile.amd`](deploy/Containerfile.amd) and [`deploy/run-rootless-amd.sh`](deploy/run-rootless-amd.sh)
  - **NVIDIA CDI (`--device nvidia.com/gpu=all`):** [`deploy/Containerfile.nvidia`](deploy/Containerfile.nvidia) and [`deploy/run-rootless-nvidia-cdi.sh`](deploy/run-rootless-nvidia-cdi.sh)

---

## Building from Source

### Requirements

- **Rust `1.85+`** (`cargo`, `rustc`)
- **AMD HIP kernels:** ROCm toolchain (`amdclang++` + `ld.lld`)
- **NVIDIA CUDA kernels:** NVIDIA CUDA Toolkit (`nvcc`) for native SM CUBINs + PTX, **or** `clang++` with NVPTX support via `--clang-ptx`

### Compile Kernel Bundles & Privacy-Hardened Release Binaries

```bash
# 1. Compile offline SHA-256-indexed kernel bundles into target/prlkb/
cargo xtask build-kernels --vendor amd --all-amd --json
cargo xtask build-kernels --vendor cuda --clang-ptx --json   # omit --clang-ptx when nvcc is installed

# 2. Verify a .prlkb bundle offline
cargo xtask bundle --verify target/prlkb/tominer-hip.prlkb --json

# 3. Build path-remapped, symbol-stripped release binaries and run leak/hardening checks
cargo xtask build-release --json

# 4. Verify ELF64/PE32+ hardening (PIE, Full RELRO, NX, CET) & bundle integrity
cargo xtask verify-release --json

# 5. Package release artifacts with SHA256SUMS (or run full CI gate via `cargo xtask ci-all`)
cargo xtask package-release --json
```

> **Packaging & Cross-Build Notes:**
> - **Host-Path Scrubbing:** Always use `cargo xtask build-release` for distributable binaries; it remaps workspace, `.cargo`, and `.rustup` paths, strips symbol tables, and verifies zero leaked local paths in compiled output.
> - **CUDA `--clang-ptx` vs. `nvcc`:** `--clang-ptx` builds forward-compatible PTX (`compute_75`/`80`/`89`/`90`/`120a`) without requiring CUDA Toolkit on the build host (triggering extended multi-geometry PTX JIT self-checks at runtime). Building with official NVIDIA `nvcc` adds native SM CUBINs alongside PTX.
> - **Windows Cross-Compilation:** Build Windows `.exe` binaries from Linux via `cargo xtask build-release --target x86_64-pc-windows-gnu --json`. Cross-compiled MinGW binaries are **not** Authenticode-signed.

### Running Tests Locally

All workspace tests run completely offline inside an isolated network namespace (zero public pool connections):

```bash
unshare -Urn sh -c 'ip link set lo up && cargo test --workspace --all-features'
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo xtask ci-all
```

---

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Clean shutdown (`SIGINT`/`SIGTERM`, `--help`, `--version`, `--list-devices`, `init-config`, `self-test`, `tune`) |
| `1` | Semantic / configuration / fatal hardware error (e.g., invalid `config.toml`, `--api-control` without `--api-key`, missing strict thermals) |
| `2` | Fail-fast CLI syntax, unknown flag, enum, URI, or numeric range error |
| `70` | Terminal: all GPUs retired (failed self-test, unsupported architecture, or restart budget exhausted; drains queued shares up to `30 s`) |
| `72` | Recoverable GPU fault: supervisor drains shares (`5 s`), restarts worker, and triggers `vram_check` slab quarantine |
| `73` | Live atomic API configuration reload (`PUT /config` / `DELETE /config/overlay`, capped at `12/hr`) |
| `74` | GPU freeze watchdog restart (counters reset after `1800 s` clean operation) |

*(Exit code `71` is never defined or emitted.)*

---

## Workspace Structure

| Crate / Directory | Role |
| --- | --- |
| [`crates/tominer-daemon`](crates/tominer-daemon) | CLI (`clap`), OS supervisor (`PR_SET_PDEATHSIG` / Win32 Job Objects), shared & `--isolate-gpus` IPC, async ping-pong GPU pipeline, `self-test`, `tune` |
| [`crates/tominer-core`](crates/tominer-core) | 5-layer config loader, `0600` `config.overlay.json`, exit-code FSM, pause masks, wire protocol, hook sandboxing, rotating logs |
| [`crates/tominer-hal`](crates/tominer-hal) | Zero-link `dlopen` CUDA/HIP HAL, SHA-256 `.prlkb` bundle verifier, CUDA/HIP Graphs, L2 persistence, calibrated event sync, `vram_check` |
| [`crates/tominer-pearl`](crates/tominer-pearl) | NoisyGEMM orchestration, CPU `pow_ref` verifier, GPU Merkle prep, `vram-guard` auto-geometry, nonce scheduler, `challenge` solver |
| [`crates/tominer-stratum`](crates/tominer-stratum) | Pearl Stratum `v2` FSM (`cert_version = 3`), `PlainProof` codec, `share_writer`, `rustls` TLS, IP-literal DoH, all-traffic SOCKS5 |
| [`crates/tominer-hwmon`](crates/tominer-hwmon) | `null`-honest NVML / `amdgpu` sysfs / Windows ADL2 sensor sampler, closed-loop fan controller, schedule & OC manager with transactional rollback |
| [`crates/tominer-api`](crates/tominer-api) | Localhost Axum telemetry & control API (`127.0.0.1:4068`) |
| [`crates/tominer-oc-helper`](crates/tominer-oc-helper) | Opt-in least-privilege OC helper (`AF_UNIX` `SO_PEERCRED` / Windows DACL Named Pipe) |
| [`kernels/`](kernels) & [`xtask/`](xtask) | CUDA/HIP NoisyGEMM + jobprep kernels, `.prlkb` packager, path-scrubbed release builder & hardening auditor |
| [`deploy/`](deploy) | Hardened `systemd` service units and rootless Podman/Docker manifests |

---

## Changelog

See [`CHANGELOG.md`](CHANGELOG.md) for full release notes.

## License

Licensed under the [MIT License](LICENSE).
