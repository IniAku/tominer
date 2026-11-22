#!/usr/bin/env bash
# Rootless Podman/Docker AMD `/dev/kfd` + `/dev/dri` smoke launcher (Doc 08 §5.2).
set -euo pipefail

RUNTIME="${CONTAINER_RUNTIME:-podman}"
IMAGE="${TOMINER_AMD_IMAGE:-localhost/tominer-amd:latest}"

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
    --device /dev/kfd \
    --device /dev/dri \
    --group-add keep-groups \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    "${IMAGE}" "${EXTRA_ARGS[@]}"
