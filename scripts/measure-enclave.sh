#!/usr/bin/env bash
# Print the PCR measurements of an enclave image, in the same JSON shape as
# measurements.txt (which run-enclave.sh writes from `nitro-cli
# describe-enclaves`).
#
#   scripts/measure-enclave.sh <docker-image> [eif-output-path]
#
# The image must already be in the local Docker daemon (`make measurements`
# loads it). nitro-cli runs in a pinned Amazon Linux container against the
# host's Docker socket, so this works on any machine with Docker, Nitro
# hardware or not, including CI.
#
# Every nitro-cli release from 1.3.4 to 1.5.3 ships the same enclave kernel
# and init, so the version pinned here gives the same PCR0/PCR1 as the hosts'
# own nitro-cli; it is pinned so the measurement itself cannot drift.
#
# Extra `docker run` arguments (e.g. proxy settings) can be passed in
# MEASURE_DOCKER_ARGS.
set -euo pipefail

image="${1:?usage: measure-enclave.sh <docker-image> [eif-output-path]}"
eif_out="${2:-}"

NITRO_CLI_VERSION="1.5.3"
NITRO_CLI_IMAGE="amazonlinux:2023@sha256:edd3297df7d444ab9a7896b763d5305d4bab57d2fb3943e831c1713b97d32d9d"

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT

# shellcheck disable=SC2086 # MEASURE_DOCKER_ARGS is a list of arguments
docker run --rm \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$workdir:/out" \
    -e NITRO_CLI_VERSION="$NITRO_CLI_VERSION" \
    -e IMAGE="$image" \
    ${MEASURE_DOCKER_ARGS:-} \
    "$NITRO_CLI_IMAGE" \
    bash -euo pipefail -c '
        if command -v update-ca-trust >/dev/null; then update-ca-trust; fi
        dnf -q install -y \
            "aws-nitro-enclaves-cli-${NITRO_CLI_VERSION}" \
            "aws-nitro-enclaves-cli-devel-${NITRO_CLI_VERSION}" >/dev/null
        mkdir -p /var/log/nitro_enclaves
        nitro-cli build-enclave --docker-uri "$IMAGE" \
            --output-file /out/enclave.eif > /out/build.json
        chmod a+r /out/enclave.eif /out/build.json
    ' >&2

# build-enclave labels the algorithm "Sha512_48 { .. }", describe-enclaves
# "Sha384 { ... }"; both are SHA-384. Use the label measurements.txt has
# always carried so the file reads the same whichever command wrote it.
jq '{Measurements: (.Measurements | .HashAlgorithm = "Sha384 { ... }")}' \
    "$workdir/build.json"

if [ -n "$eif_out" ]; then
    cp "$workdir/enclave.eif" "$eif_out"
fi
