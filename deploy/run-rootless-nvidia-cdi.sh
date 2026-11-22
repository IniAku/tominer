#!/usr/bin/env bash
# Rootless Podman/Docker NVIDIA CDI smoke launcher (Doc 08 §5.2).
set -euo pipefail

RUNTIME="${CONTAINER_RUNTIME:-podman}"
IMAGE="${TOMINER_NVIDIA_IMAGE:-localhost/tominer-nvidia:latest}"

if ! command -v "${RUNTIME}" >/dev/null 2>&1; then
    echo "error: container runtime '${RUNTIME}' not found (set CONTAINER_RUNTIME=docker|podman)" >&2
    exit 1
fi

EXTRA_ARGS=("$@")
if [[ ${#EXTRA_ARGS[@]} -eq 0 ]]; then
    EXTRA_ARGS=(--list-devices --json)
fi

exec "${RUNTIME}" run --rm \
    --security-opt=no-new-privileges \
    --cap-drop=ALL \
    --device nvidia.com/gpu=all \
    -e CUDA_MODULE_LOADING=LAZY \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    "${IMAGE}" "${EXTRA_ARGS[@]}"
