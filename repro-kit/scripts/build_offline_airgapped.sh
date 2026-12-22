#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Reproducible Airgapped / Offline Source Builder for Independent DGX Spark Evaluators.
#
# Usage:
#   # Step 1 (on any internet-connected machine — zero project code executed, only source archival + cargo vendor):
#   bash repro-kit/scripts/build_offline_airgapped.sh prefetch [BUNDLE_DIR]
#
#   # Step 2 (airgapped / Ethernet unplugged / enforced `--network=none` + `unshare -rn`):
#   bash repro-kit/scripts/build_offline_airgapped.sh build-docker [BUNDLE_DIR]
#   # OR native host airgapped build inside an isolated Linux network namespace (`unshare -rn`):
#   bash repro-kit/scripts/build_offline_airgapped.sh build-host [BUNDLE_DIR]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
COMMIT_SHA="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
SHORT_SHA="${COMMIT_SHA:0:12}"
BUNDLE_DIR="${2:-/tmp/flux-offline-bundle-${SHORT_SHA}}"
MODE="${1:-all}"
TARGET_MODELS="${FLUX_TARGET_MODEL:-qwen4-35b-a3b,qwen3.8-flash-next,qwen3.8-27b}"
# Single source of truth: `[workspace.package] version` in Cargo.toml.
ENGINE_VERSION="${FLUX_ENGINE_VERSION:-$(sed -n '/^\[workspace\.package\]/,/^\[/{s/^version *= *"\([^"]*\)".*/\1/p}' "${REPO_ROOT}/Cargo.toml" | head -n1)}"
ENGINE_VERSION="${ENGINE_VERSION:-1.3.0}"
IMAGE_TAG="${FLUX_OFFLINE_IMAGE_TAG:-flux-engine:v${ENGINE_VERSION}-gb10-offline}"

CUDA_DEVEL_IMAGE="nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266"
CUDA_RUNTIME_IMAGE="nvidia/cuda:13.0.3-runtime-ubuntu24.04@sha256:76f46f3e649824ebd3685d3d86c42b0ea62af04f59242f419f56cd5804a72efb"
RUST_IMAGE="rust:1.93.1-bookworm@sha256:7c4ae649a84014c467d79319bbf17ce2632ae8b8be123ac2fb2ea5be46823f31"
NCCL_DEBS_DIR="${FLUX_OFFLINE_NCCL_DEBS_DIR:-${BUNDLE_DIR}.nccl-debs}"

prefetch_bundle() {
  echo "[1/4] Auditing pinned git commit ${COMMIT_SHA} for zero prebuilt kernels..."
  python3 "${REPO_ROOT}/repro-kit/scripts/audit_zero_prebuilt_kernels.py" --root "${REPO_ROOT}" --git-only

  echo "[2/4] Exporting clean git archive for commit ${COMMIT_SHA} -> ${BUNDLE_DIR}..."
  rm -rf "${BUNDLE_DIR}"
  mkdir -p "${BUNDLE_DIR}"
  git -C "${REPO_ROOT}" archive --format=tar "${COMMIT_SHA}" | tar -xf - -C "${BUNDLE_DIR}"
  printf "%s\n" "${COMMIT_SHA}" > "${BUNDLE_DIR}/PINNED_COMMIT_SHA.txt"

  echo "[3/4] Vendoring locked crates.io sources with SHA-256 checksums..."
  mkdir -p "${BUNDLE_DIR}/.cargo"
  (
    cd "${BUNDLE_DIR}"
    cargo vendor --locked vendor > .cargo/vendor-sources.toml
  )
  cat > "${BUNDLE_DIR}/.cargo/config.toml" <<'EOF'
[net]
offline = true

[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"
EOF
  # Strip any upstream crate example/test `.ptx`/`.cubin`/`.so` files (e.g. `cudarc/examples/sin.ptx`)
  # and prune them from `.cargo-checksum.json` so `find bundle/ -name '*.ptx'` is 100% empty.
  python3 - "${BUNDLE_DIR}/vendor" <<'PY'
import json, os, sys
from pathlib import Path
vendor = Path(sys.argv[1])
exts = {".ptx", ".cubin", ".fatbin", ".so"}
for crate_dir in sorted(vendor.iterdir()):
    if not crate_dir.is_dir():
        continue
    csum_path = crate_dir / ".cargo-checksum.json"
    removed = []
    for root, _, files in os.walk(crate_dir):
        for fn in files:
            fp = Path(root) / fn
            if fp.suffix.lower() in exts:
                rel = fp.relative_to(crate_dir).as_posix()
                fp.unlink()
                removed.append(rel)
    if removed and csum_path.is_file():
        data = json.loads(csum_path.read_text(encoding="utf-8"))
        for r in removed:
            data.get("files", {}).pop(r, None)
        csum_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"  stripped upstream non-source artifact(s) from {crate_dir.name}: {removed}")
PY

  # Ensure `.dockerignore` inside the exported bundle permits `vendor/` and `.cargo/` for `Dockerfile.offline`.
  printf "\n!vendor/\n!vendor/**\n!.cargo/\n!.cargo/**\n!OFFLINE_SOURCE_AUDIT.json\n" >> "${BUNDLE_DIR}/.dockerignore"

  echo "[4/4] Re-auditing sealed offline bundle (verifying zero GPU kernel blobs & supply-chain safety)..."
  python3 "${BUNDLE_DIR}/repro-kit/scripts/audit_zero_prebuilt_kernels.py" \
    --root "${BUNDLE_DIR}" \
    --json-out "${BUNDLE_DIR}/OFFLINE_SOURCE_AUDIT.json"
  python3 "${BUNDLE_DIR}/repro-kit/scripts/audit_supply_chain_and_backdoors.py" \
    --root "${BUNDLE_DIR}"

  if command -v docker >/dev/null 2>&1; then
    echo "[info] Ensuring digest-pinned upstream CUDA 13.0.3 & Rust 1.93.1 base layers are present locally..."
    docker pull --platform linux/arm64 "${CUDA_DEVEL_IMAGE}"
    docker pull --platform linux/arm64 "${CUDA_RUNTIME_IMAGE}"
    docker pull --platform linux/arm64 "${RUST_IMAGE}"

    echo "[info] Prefetching verified NVIDIA libnccl2 + libnccl-dev packages outside audited source tree -> ${NCCL_DEBS_DIR}..."
    rm -rf "${NCCL_DEBS_DIR}"
    mkdir -p "${NCCL_DEBS_DIR}"
    docker run --rm --platform linux/arm64 \
      -v "${NCCL_DEBS_DIR}:/out" \
      "${CUDA_DEVEL_IMAGE}" \
      bash -euo pipefail -c '
        apt-get -o Acquire::Retries=5 update -qq
        cd /out
        apt-get -o Acquire::Retries=5 download libnccl2 libnccl-dev
        NCCL_VER="$(dpkg-deb -f libnccl2_*.deb Version)"
        dpkg --compare-versions "${NCCL_VER}" ge "2.28" || {
          echo "ERROR: prefetched libnccl2 ${NCCL_VER} < 2.28" >&2
          exit 1
        }
        sha256sum *.deb > SHA256SUMS
      '
  fi

  echo "[READY] Sealed offline source bundle prepared at: ${BUNDLE_DIR}"
}

build_docker_offline() {
  if [[ ! -d "${BUNDLE_DIR}/vendor" ]]; then
    echo "ERROR: Offline bundle not found at ${BUNDLE_DIR}. Run 'prefetch' first." >&2
    exit 1
  fi
  local pinned_sha
  pinned_sha="$(cat "${BUNDLE_DIR}/PINNED_COMMIT_SHA.txt")"
  local -a nccl_ctx_args=()
  if [[ -d "${NCCL_DEBS_DIR}" ]]; then
    if [[ -f "${NCCL_DEBS_DIR}/SHA256SUMS" ]]; then
      (cd "${NCCL_DEBS_DIR}" && sha256sum -c SHA256SUMS)
    fi
    nccl_ctx_args=(--build-context "nccl-debs=${NCCL_DEBS_DIR}")
  else
    echo "ERROR: Offline libnccl package directory not found at ${NCCL_DEBS_DIR}. Run 'prefetch' first or set FLUX_OFFLINE_NCCL_DEBS_DIR." >&2
    exit 1
  fi
  echo "[AIRGAP-DOCKER] Building ${IMAGE_TAG} from ${BUNDLE_DIR} (commit ${pinned_sha}) with --network=none..."
  DOCKER_BUILDKIT=1 docker build \
    --network=none \
    --platform linux/arm64 \
    "${nccl_ctx_args[@]}" \
    --build-arg FLUX_ENGINE_VERSION="${ENGINE_VERSION}" \
    --build-arg FLUX_SOURCE_COMMIT="${pinned_sha}" \
    --build-arg FLUX_TARGET_MODEL="${TARGET_MODELS}" \
    -f "${BUNDLE_DIR}/docker/gb10/Dockerfile.offline" \
    -t "${IMAGE_TAG}" \
    "${BUNDLE_DIR}"

  echo "[VERIFY] Running airgapped container self-check (--network=none)..."
  docker run --rm --network=none "${IMAGE_TAG}" --version
  docker run --rm --network=none --entrypoint cat "${IMAGE_TAG}" /opt/flux/audit/spark.sha256
  echo "[PASS] Offline zero-prebuilt-kernel container built & verified: ${IMAGE_TAG}"
}

build_host_offline() {
  if [[ ! -d "${BUNDLE_DIR}/vendor" ]]; then
    echo "ERROR: Offline bundle not found at ${BUNDLE_DIR}. Run 'prefetch' first." >&2
    exit 1
  fi
  echo "[AIRGAP-HOST] Compiling spark-server inside kernel-isolated empty network namespace (unshare -rn)..."
  unshare -r -n bash -c "
    set -euo pipefail
    cd '${BUNDLE_DIR}'
    export CUDA_HOME=/usr/local/cuda
    export PATH=\"/usr/local/cuda/bin:\$PATH\"
    export CARGO_NET_OFFLINE=true
    export FLUX_TARGET_HW=gb10
    export ATLAS_TARGET_HW=gb10
    export FLUX_TARGET_MODEL='${TARGET_MODELS}'
    export ATLAS_TARGET_MODEL='${TARGET_MODELS}'
    python3 repro-kit/scripts/audit_zero_prebuilt_kernels.py --root .
    cargo build --release --offline --locked -p spark-server --bin spark
    sha256sum target/release/spark
    ./target/release/spark --version
  "
  echo "[PASS] Kernel-airgapped host build succeeded at ${BUNDLE_DIR}/target/release/spark"
}

case "${MODE}" in
  prefetch)
    prefetch_bundle
    ;;
  build-docker)
    build_docker_offline
    ;;
  build-host)
    build_host_offline
    ;;
  all)
    prefetch_bundle
    build_docker_offline
    ;;
  *)
    echo "Usage: $0 {prefetch|build-docker|build-host|all} [BUNDLE_DIR]" >&2
    exit 2
    ;;
esac
