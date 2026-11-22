<p align="center">
  <img src="assets/tominer-logo.jpg" width="240" alt="tominer logo" />
</p>

<h1 align="center">tominer</h1>

<p align="center">
  <strong>Clean-room, 0% dev-fee GPU miner for PearlHash (<code>PRL</code>) on NVIDIA &amp; AMD</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.85%2B-orange" alt="Rust 1.85+" />
  <img src="https://img.shields.io/badge/Dev%20Fee-0%25-brightgreen" alt="0% Dev Fee" />
  <img src="https://img.shields.io/badge/Compute-NVIDIA%20CUDA%20%26%20AMD%20HIP-blue" alt="CUDA and HIP" />
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" />
</p>

---

**`tominer`** is an open-source, single-algorithm **PearlHash (`PRL`)** GPU miner written in Rust with offline-compiled CUDA and HIP kernels. It is engineered from first principles for predictable hashrate, hardware safety, strict share correctness, and operator sovereignty.

## Why `tominer`?

- **0% Dev Fee & Zero Call-Homes:** No hidden fee pools, no remote telemetry beacons, no cloud OC dependencies, and no external `wget`/`curl` shell-outs. Outbound connections are restricted strictly to your configured pool(s), optional IP-literal DoH resolvers, and optional SOCKS5 proxy.
- **Zero OpenCL / Mesa Rusticl Hangs:** Dynamically loads `libcuda.so.1` / `nvcuda.dll` and `libamdhip64.so` / `amdhip64.dll` (plus Linux `/dev/kfd`) via `dlopen`. Never touches `libOpenCL` or triggers runtime `comgr` source compilation failures.
- **Unpacked & Profiler-Friendly:** Zero executable packers, obfuscators, anti-profilers, or ring-0 drivers (`*.sys`). Ships with hardened binaries (`PIE`, `Full RELRO`, `NX`, `CET/ASLR`) that run cleanly in rootless containers and with standard profilers (`ncu`, `rocprof`, `perf`, `gdb`).
- **Two-Stage Correctness Gate:** Every GPU must pass a 3-tier startup self-test (GPU BLAKE3 Merkle prep, deterministic dual-hit GEMM check, and PTX / generic-ISA qualification) before hashing, and every candidate share is verified on CPU (`pow_ref`) prior to network submission.
- **Fault Isolation & VRAM Quarantine:** Optional per-GPU subprocess isolation (`--isolate-gpus`) and automatic 4-pass post-fault `vram_check` slab quarantine on recoverable GPU faults (`exit 72`).
- **Always-On Unprivileged Sensors:** Reads NVML, Linux `amdgpu` sysfs/`hwmon`, and Windows ADL2 without root privileges, reporting unavailable metrics strictly as `null` rather than fabricating `0`.

---

## Supported Hardware & Platforms

### GPU Architectures

| Vendor | Supported Targets | Representative GPUs | Compute Backend |
| --- | --- | --- | --- |
| **NVIDIA Turing** | `sm_75` | RTX 2060–2080 Ti, GTX 1660 / 1660 SUPER, CMP 40HX/50HX | CUDA Driver API (`mma.sync.m8n8k16.s8` + `405/810 MHz` low-BW lane) |
| **NVIDIA Ampere** | `sm_80`, `sm_86` | A100, CMP 90HX/170HX, RTX 3050–3090 Ti | CUDA Driver API (`mma.sync.m16n8k32.s8` + `mem405` lane) |
| **NVIDIA Ada Lovelace** | `sm_89` | RTX 4060 Ti–4090, L40S | CUDA Graphs + Conditional Handles + L2 persistence + `mem405` |
| **NVIDIA Hopper** | `sm_90a` | H100, H200 | CUDA `wgmma` INT8 + Graphs |
| **NVIDIA Blackwell** | `sm_100a`, `sm_103a`, `sm_120` | B200, B300, RTX 5050–5090 | CUDA Driver API + `mem405` lane |
| **NVIDIA Forward-Compat** | `compute_75`/`80`/`89`/`90` PTX | Newer / unlisted CUDA GPUs | Verified PTX JIT (gated strictly on startup self-test & `pow_ref`) |
| **AMD RDNA2** | `gfx1030`, `gfx1031`, `gfx1032`, `gfx10-3-generic` | RX 6600–6900 XT, RX 6700 XT, RX 6750 GRE, BC-250 | Offline HIP HSACO (`v_dot4_i32_i8` Wave32) |
| **AMD RDNA3 / RDNA4** | `gfx1100`–`gfx1103`, `gfx1200`–`gfx1201` | RX 7600–7900 XTX, RX 9070 / 9070 XT | Offline HIP HSACO (Wave32 INT8 `WMMA`) |

> **Unsupported Legacy GPUs:** Pre-Turing NVIDIA (`sm_61` Pascal, `sm_70` Volta), pre-RDNA2 AMD (Polaris/Vega `gfx8xx`/`gfx9xx`, RDNA1 `gfx101x` such as RX 5500 XT / RX 5700 XT), and Intel GPUs are intentionally outside the support floor and are cleanly rejected with an explicit `unsupported_arch` status rather than producing invalid shares.

### OS Feature Matrix

| Capability | Linux (`x86_64`) | Windows (`x86_64`) |
| --- | --- | --- |
| NVIDIA Compute (`dlopen` `libcuda.so.1` / `nvcuda.dll`) | Full | Full |
| AMD Compute (`dlopen` `libamdhip64.so` / `amdhip64.dll`) | Full (via `/dev/kfd`, Rusticl-immune) | Full (Adrenalin HIP runtime) |
| Shared Worker & `--isolate-gpus` Supervision | Full (`socketpair` + `PR_SET_PDEATHSIG`) | Full (Authenticated loopback TCP + Job Objects) |
| Unprivileged Hardware Telemetry (`null` on missing) | Full (NVML + `amdgpu` sysfs/`hwmon`) | Full (NVML + ADL2 `PMLog`/`OverdriveN`) |
| Opt-in OC, Power, Clocks & Fan Control | Full (`amdgpu` sysfs + NVML + `tominer-oc-helper`) | NVML power/clock locks supported; **AMD ADL2 OC writes & NVAPI voltage/P-state offsets are read-only / unimplemented** (emit clear warnings) |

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

Test hashing and CPU `pow_ref` share verification without connecting to a pool's share acceptance or transmitting submits using `--dry-run`:

```bash
./tominer -o stratum+tcp://pool.example.com:3333 -u YOUR_PRL_WALLET --dry-run
```

### 4. Generate a `config.toml`

Create a documented, schema-validated configuration file non-interactively:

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
<summary>Example <code>config.toml</code> with failover, privacy, thermal safety, and per-GPU overrides</summary>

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
isolate_gpus = true
enable_workers_ramp_up = true
status_interval_secs = 60
timezone = "0"
oc_profile = "balanced"
oc_config = "presets.toml"
gpu_reset_oc = true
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
| `tominer init-config` | Write a commented starter `config.toml` without interactive prompts (`--output`, `--url`, `--user`, `--worker`, `--force`). |
| `tominer self-test` | Run GPU discovery, 3-tier self-test, bounded `vram_check` (`--vram-check-mib N`), and `--challenge` self-check. |
| `tominer tune` | Run an isolated single-GPU stabilized clock/power sweep within a hashrate loss budget (`--device <ID\|PCI> --loss 3% --step-secs 30 --temp-limit 80 --apply`). |

### Core Options & Environment Variables

| Category | Key CLI Flags | Related `TOMINER_*` Env Vars |
| --- | --- | --- |
| **Pool & Protocol** | `-o/--url`, `-u/--user` *(verbatim)*, `-w/--worker`, `-p/--password`, `-L/--legacy-auth`, `-j/--job-timeout` *(180s)*, `--keepalive`, `--send-stales`, `--give-up-limit`, `--retry-time` *(5s)*, `--main-pool-reconnect` *(10m, min 2m)*, `--report-stats` | `TOMINER_POOL`, `TOMINER_WALLET`, `TOMINER_WORKER`, `TOMINER_PASSWORD`, `TOMINER_JOB_TIMEOUT`, `TOMINER_MAIN_POOL_RECONNECT` |
| **Network Privacy** | `--dns-over-https <off\|on\|strict>`, `--doh-url <URL>`, `--proxy <socks5://[u:p@]h:p>`, `--proxy-user`, `--proxy-pass`, `--proxy-dns <remote\|local>` | `TOMINER_DNS_OVER_HTTPS`, `TOMINER_DOH_URL`, `TOMINER_PROXY`, `TOMINER_PROXY_DNS` |
| **Devices & Recovery** | `-d/--devices <all\|0,1\|09:00.0>`, `--list-devices [--json]`, `--disable-gpu-amd`, `--disable-gpu-nvidia`, `--isolate-gpus`, `--enable-workers-ramp-up`, `--ramp-up-delay` *(2s)*, `--max-gpu-restarts` *(5)*, `--watchdog-timeout` *(120s, 0 disables)* | `TOMINER_DEVICES`, `TOMINER_ISOLATE_GPUS`, `TOMINER_DISABLE_GPU_AMD`, `TOMINER_DISABLE_GPU_NVIDIA` |
| **Thermals & Schedule** | `--gpu-fan`, `--gpu-fan-target`, `--gpu-fan-min` *(30%)*, `--gpu-fan-max` *(100%)*, `--gpu-temp-stop`, `--gpu-temp-start` *(default `stop - 10`)*, `--strict-thermals`, `--shutdown-temperature`, `--schedule <HH:MM-HH:MM>`, `--timezone <[+-]HH:MM>` | `TOMINER_TIMEZONE` |
| **Overclocking** *(Opt-in)* | `--oc-profile <eco\|balanced\|max>`, `--oc-config <presets.toml>`, `--gpu-core`, `--gpu-core-delay`, `--gpu-lcore`, `--gpu-mem`, `--gpu-lmem`, `--gpu-power <W\|%>`, `--gpu-vddc-offset <-500..0>`, `--gpu-reset-oc`, `--oc-dry-run`, `--oc-helper-socket`, `--no-internal-nvml` | `TOMINER_OC_PROFILE`, `TOMINER_OC_CONFIG` |
| **API & Logging** | `-a/--api-port` *(`127.0.0.1:4068`, `0` disables)*, `--api-key`, `--api-control <pause,pool,config,oc\|all>`, `--api-stats`, `--state-dir`, `-l/--log-level`, `--log-format <plain\|json>`, `-f/--log-file`, `-i/--status-interval` *(60s)*, `--no-tips`, `--no-color` | `TOMINER_API_PORT`, `TOMINER_API_KEY`, `TOMINER_API_CONTROL`, `TOMINER_LOG_LEVEL`, `TOMINER_LOG_FORMAT`, `NO_COLOR` |

> **Live Pool Hotkeys:** When running interactively in a TTY with more than one pool configured, press **`l`** to switch to the next pool or **`h`** to switch to the previous pool. In pipes, systemd, and containers, `stdin` is never altered.

---

## Localhost Telemetry & Control API (`:4068`)

By default `tominer` serves an HTTP API on **`127.0.0.1:4068`** (disable with `-a 0`):

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Liveness check (`200 OK`) |
| `GET /readyz` | Public | Readiness gate (`503` during init/self-test -> `200` once mining-ready) |
| `GET /summary` | API key *(if set)* / Control | Live JSON snapshot: pool state, shares, per-GPU stats & honest `null` sensors |
| `GET /metrics` | API key *(if set)* / Control | Prometheus text metrics exposition (`prl_*`) |
| `GET /stats` | API key *(if set)* + `--api-stats` | Minimal read-only static HTML dashboard |
| `GET /config`, `PUT /config`, `DELETE /config/overlay` | Mandatory `--api-key` + `config` | Inspect effective config with source provenance or atomically update `0600` `config.overlay.json` (`exit 73` reload, hourly capped at `12/hr`) |
| `GET /control/state`, `POST /control/pause`, `POST /control/resume`, `POST /control/pool` | Mandatory `--api-key` + `pause`/`pool` | Pause/resume GPUs (ORed with thermal & schedule pause mask; `10 s` cooldown) or switch active pool (`5 s` cooldown, `429 Retry-After`) |
| `GET/PUT/PATCH/DELETE /control/oc[/<gpu>]` | Mandatory `--api-key` + `oc` | Inspect, stage, update, or reset per-GPU OC settings |

> `--api-control` **fails fast (`exit 1`)** if `--api-key` is omitted or empty. Pass credentials via `X-API-Key: <secret>` or `Authorization: Bearer <secret>`.

---

## Overclock Presets, Tuning & Privilege Boundary

- **Offline Presets (`presets.toml`):** Ships local `eco`, `balanced`, and `max` profiles for common NVIDIA & AMD GPUs with `--oc-profile` and previewable via `--oc-dry-run`.
- **Isolated Offline Tuner (`tominer tune`):** Profiles clock/power/undervolt steps in a single-GPU isolated subprocess (`--isolate-gpus`) without restarting sibling cards, saving a human-readable TOML profile under your state directory (`--state-dir`).
- **Least-Privilege OC Helper (`tominer-oc-helper`):** Keeps mining completely unprivileged (`video`/`render` groups only on Linux). When you opt into clock/power/voltage control, run `tominer-oc-helper` under systemd (`deploy/tominer-oc-helper.service`) with `--oc-helper-socket /run/tominer/oc-helper.sock` rather than running the miner itself as `root`.
- **Closed-Loop Thermal Protection:** Smoothly ramps fans (`±3%` every `10 s` within `[--gpu-fan-min, --gpu-fan-max]`), pauses individual cards at `--gpu-temp-stop` until cooling to `--gpu-temp-start`, honors fixed UTC-offset `--schedule` windows (dropping pool sockets when all GPUs are scheduled off), and enforces `--shutdown-temperature` limits.

---

## Deployment (systemd & Rootless Containers)

Deployment templates are provided in [`deploy/`](deploy):

- **Linux `systemd`:** [`deploy/tominer.service`](deploy/tominer.service) and [`deploy/tominer-oc-helper.service`](deploy/tominer-oc-helper.service) configure `NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome=true`, and least-privilege OC isolation.
- **Rootless Containers (Podman / Docker):**
  - **AMD ROCm/HIP (`/dev/kfd` + `/dev/dri`):** [`deploy/Containerfile.amd`](deploy/Containerfile.amd) and [`deploy/run-rootless-amd.sh`](deploy/run-rootless-amd.sh)
  - **NVIDIA CDI (`--device nvidia.com/gpu=all`):** [`deploy/Containerfile.nvidia`](deploy/Containerfile.nvidia) and [`deploy/run-rootless-nvidia-cdi.sh`](deploy/run-rootless-nvidia-cdi.sh)

---

## Building from Source

### Requirements

- **Rust `1.85+`** (`cargo`, `rustc`)
- **AMD HIP kernels:** ROCm toolchain (`amdclang++`)
- **NVIDIA CUDA kernels:** NVIDIA CUDA Toolkit (`nvcc`) for native SM CUBINs + PTX, **or** `clang++` with NVPTX support via `--clang-ptx`

### Compile Kernel Bundles & Privacy-Hardened Release Binaries

```bash
# 1. Compile offline SHA-256-indexed kernel bundles into target/prlkb/
cargo xtask build-kernels --vendor amd --all-amd --json
cargo xtask build-kernels --vendor cuda --clang-ptx --json   # omit --clang-ptx when nvcc is installed

# 2. Build path-remapped, symbol-stripped release binaries and run leak/hardening checks
cargo xtask build-release --json

# 3. Verify ELF64 hardening (PIE, Full RELRO, NX, CET) & bundle integrity
cargo xtask verify-release --json
```

> **Packaging & Cross-Build Notes:**
> - **Host-Path Scrubbing:** Always use `cargo xtask build-release` for distributable binaries; it dynamically remaps workspace, `.cargo`, and `.rustup` paths, strips symbol tables, and verifies zero leaked local paths in compiled output.
> - **CUDA `--clang-ptx` vs. `nvcc`:** `--clang-ptx` builds forward-compatible PTX (`compute_75`/`80`/`89`/`90`) without requiring CUDA Toolkit on the build machine (which triggers extended 4-geometry PTX JIT self-checks at runtime). Building with official NVIDIA `nvcc` adds native SM CUBINs alongside PTX.
> - **Windows Cross-Compilation:** Build Windows `.exe` binaries from Linux via `cargo xtask build-release --target x86_64-pc-windows-gnu --json`. Cross-compiled MinGW binaries are **not** Authenticode-signed.

### Running Tests Locally

All workspace tests run completely offline inside an isolated network namespace (zero public pool connections):

```bash
unshare -Urn sh -c 'ip link set lo up && cargo test --workspace --all-features'
cargo clippy --workspace --all-targets --all-features -- -D warnings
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

## Observed Hardware Spot-Checks

| GPU / Platform | Verified Scope | Observed Results |
| --- | --- | --- |
| **AMD RX 6700 XT** (`gfx1031`, Linux HIP) | `self-test`, 6-shape `pow_ref` parity, `1024x2048x1024` bench, mainnet `16384x65536x8192` smoke | `self-test`: `16–17 ms` (`0` bad VRAM slabs); `1024x2048x1024` `8x16 n=16`: `3.80 M H/s`; mainnet `16384x65536x8192`: `jobprep=337–345 ms`, `vram_delta=680–684 MiB`, `2.35–2.36 M H/s` |
| **NVIDIA RTX 4060 Ti** (`sm_89`, Windows CUDA PTX) | `self-test` (4 geometries + L2 persist), shared & `--isolate-gpus` mock pool smoke | `self-test`: `36 ms`; `--isolate-gpus` smoke: `1978` accepted / `0` rejected, `7.93 M H/s`, `58.26 W` (`136.14 kH/W`) |
| **NVIDIA GTX 1660 SUPER** (`sm_75`, Windows CUDA `dp4a` PTX) | `self-test` (4 geometries) & mock pool smoke (`256x512x256`) | `self-test`: `52 ms`; smoke `/summary`: `4.68 M H/s`, `37.31 W`, `256` `pow_ref` shares (`0` rejected) |
| **AMD RX 7600** (`gfx1102`, Windows HIP + ADL2) | `--list-devices`, `self-test`, live ADL2 `PMLog` telemetry | `32` normalized CUs, `self-test`: `26 ms` (`0` bad VRAM slabs), live edge `38 °C` / hotspot `39–40 °C` / `3 W` idle |

---

## Workspace Structure

| Crate / Directory | Role |
| --- | --- |
| [`crates/tominer-daemon`](crates/tominer-daemon) | CLI (`clap`), OS supervisor (`PR_SET_PDEATHSIG` / Win32 Job Objects), shared & `--isolate-gpus` IPC, `self-test`, `tune` |
| [`crates/tominer-core`](crates/tominer-core) | 5-layer config loader, `0600` `config.overlay.json`, exit-code FSM, pause masks, wire protocol, rotating logs |
| [`crates/tominer-hal`](crates/tominer-hal) | Zero-link `dlopen` CUDA/HIP HAL, SHA-256 `.prlkb` bundle verifier, CUDA Graphs, L2 persistence, `vram_check` |
| [`crates/tominer-pearl`](crates/tominer-pearl) | NoisyGEMM orchestration, CPU `pow_ref` verifier, zero-alloc `SliceExecutor`, nonce scheduler, `challenge` solver |
| [`crates/tominer-stratum`](crates/tominer-stratum) | Pearl Stratum `v2` FSM, `PlainProof` encoder, `share_writer`, `rustls` TLS, IP-literal DoH, all-traffic SOCKS5 |
| [`crates/tominer-hwmon`](crates/tominer-hwmon) | `null`-honest NVML / `amdgpu` sysfs / Windows ADL2 sensor sampler, closed-loop fan controller, schedule & OC manager |
| [`crates/tominer-api`](crates/tominer-api) | Localhost Axum telemetry & control API (`127.0.0.1:4068`) |
| [`crates/tominer-oc-helper`](crates/tominer-oc-helper) | Opt-in least-privilege OC helper (`AF_UNIX` socket / Windows local Named Pipe) |
| [`kernels/`](kernels) & [`xtask/`](xtask) | CUDA/HIP NoisyGEMM + jobprep kernels, `.prlkb` packager, path-scrubbed release builder & hardening auditor |
| [`deploy/`](deploy) | Hardened `systemd` service units and rootless Podman/Docker manifests |

---

## License

Licensed under the [MIT License](LICENSE).
