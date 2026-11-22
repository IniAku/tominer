#!/usr/bin/env bash
# Phase A (RX 6700 XT gfx1031) & Phase B (RTX 4080 sm_89 / RDNA3/4) Benchmark & Profiler Helper (Doc 08 §4).
set -euo pipefail

TOMINER_BIN="${TOMINER_BIN:-./target/release/tominer}"
PHASE="${1:-phase-a}"
OUT_DIR="${BENCH_OUT_DIR:-./target/benchmarks/$(date -u +%Y%m%dT%H%M%SZ)}"
DURATION_SECS="${DURATION_SECS:-1800}"

mkdir -p "${OUT_DIR}"

usage() {
    cat <<EOF
Usage: $0 <phase-a|phase-b-nvidia|phase-b-amd|rocprof|ncu>

Environment variables:
  TOMINER_BIN     Path to tominer binary (default: ./target/release/tominer)
  BENCH_OUT_DIR   Output directory for logs and profiler traces
  DURATION_SECS   Steady-state window in seconds (default: 1800 = 30 min)
  BENCH_POOL      Stratum URL (default: stratum+tcp://127.0.0.1:18888)
  BENCH_WALLET    Wallet/worker string (default: prl1benchmark.rig0)
EOF
}

if [[ ! -x "${TOMINER_BIN}" ]]; then
    echo "error: TOMINER_BIN '${TOMINER_BIN}' not found or not executable" >&2
    exit 1
fi

POOL_URL="${BENCH_POOL:-stratum+tcp://127.0.0.1:18888}"
WALLET="${BENCH_WALLET:-prl1benchmark.rig0}"

case "${PHASE}" in
    phase-a)
        echo "[Phase A] RX 6700 XT (gfx1031) discovery, zero-comgr-JIT & hwmon check -> ${OUT_DIR}"
        "${TOMINER_BIN}" --list-devices --json | tee "${OUT_DIR}/devices.json"
        if [[ -d "${XDG_CACHE_HOME:-$HOME/.cache}/comgr" ]]; then
            find "${XDG_CACHE_HOME:-$HOME/.cache}/comgr" -name 'llvmcache-*' | tee "${OUT_DIR}/comgr_before.txt"
        fi
        timeout "${DURATION_SECS}" "${TOMINER_BIN}" \
            -o "${POOL_URL}" -u "${WALLET}" -w x \
            --api-port 4068 \
            --log-file "${OUT_DIR}/phase_a.log" || true
        ;;
    phase-b-nvidia)
        echo "[Phase B] NVIDIA RTX 4080 (sm_89) steady-state benchmark -> ${OUT_DIR}"
        CUDA_MODULE_LOADING=LAZY CUDA_DEVICE_ORDER=PCI_BUS_ID \
        timeout "${DURATION_SECS}" "${TOMINER_BIN}" \
            -o "${POOL_URL}" -u "${WALLET}" -w x \
            --api-port 4068 \
            --log-file "${OUT_DIR}/phase_b_nvidia.log" || true
        ;;
    phase-b-amd)
        echo "[Phase B] AMD RDNA3/4 (WMMA) steady-state benchmark -> ${OUT_DIR}"
        timeout "${DURATION_SECS}" "${TOMINER_BIN}" \
            -o "${POOL_URL}" -u "${WALLET}" -w x \
            --api-port 4068 \
            --log-file "${OUT_DIR}/phase_b_amd.log" || true
        ;;
    rocprof)
        echo "[Profiler] Running rocprofv3 / rocprof on tominer -> ${OUT_DIR}"
        PROF_BIN="$(command -v rocprofv3 || command -v rocprof || true)"
        if [[ -z "${PROF_BIN}" ]]; then
            echo "error: neither rocprofv3 nor rocprof found in PATH" >&2
            exit 1
        fi
        "${PROF_BIN}" -o "${OUT_DIR}/rocprof_trace.csv" -- \
            timeout 30 "${TOMINER_BIN}" --list-devices --json || true
        ;;
    ncu)
        echo "[Profiler] Running Nsight Compute (ncu) on tominer -> ${OUT_DIR}"
        if ! command -v ncu >/dev/null 2>&1; then
            echo "error: ncu not found in PATH" >&2
            exit 1
        fi
        CUDA_MODULE_LOADING=LAZY CUDA_DEVICE_ORDER=PCI_BUS_ID \
        ncu --set full --target-processes all -o "${OUT_DIR}/tominer_ncu" \
            timeout 30 "${TOMINER_BIN}" -o "${POOL_URL}" -u "${WALLET}" -w x || true
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "error: unknown phase '${PHASE}'" >&2
        usage
        exit 2
        ;;
esac
