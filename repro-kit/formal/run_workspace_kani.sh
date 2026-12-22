#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Execute workspace-native `#[cfg(kani)]` real-MIR AWS Kani proofs directly
# against the compiled production crates (`atlas-core`, `rest-store`, `xgrammar`),
# closing the standalone shadow-model TCB gap.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TARGET_DIR="${KANI_TARGET_DIR:-${TMPDIR:-/tmp}/flux-workspace-kani-target}"
CARGO_HOME="${CARGO_HOME:-${HOME}/.cargo}"

# Ensure CUDA toolchain (`nvcc`) and user-local SMT solvers (`z3`) are discoverable
# without hardcoding user-specific paths.
if [[ -d "${HOME}/.local/bin" ]]; then
    export PATH="${HOME}/.local/bin:${PATH}"
fi
if [[ -d /usr/local/cuda/bin ]]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
fi

# Dynamic Kani discovery:
# 1. Explicit KANI_HOME env var
# 2. Highest versioned installation under ${HOME}/.kani/kani-*
# 3. `cargo-kani` already present on PATH
discover_kani_home() {
    if [[ -n "${KANI_HOME:-}" && -x "${KANI_HOME}/bin/kani-driver" ]]; then
        printf '%s\n' "${KANI_HOME}"
        return 0
    fi
    local candidate=""
    for dir in "${HOME}"/.kani/kani-*; do
        if [[ -x "${dir}/bin/kani-driver" ]]; then
            candidate="${dir}"
        fi
    done
    if [[ -n "${candidate}" ]]; then
        printf '%s\n' "${candidate}"
        return 0
    fi
    return 1
}

USE_STAGED_DRIVER=0
STAGE_DIR=""
cleanup() {
    if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
        rm -rf "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

if KANI_DIR="$(discover_kani_home)"; then
    TOOLCHAIN="$(tr -d '[:space:]' < "${KANI_DIR}/rust-toolchain-version")"
    TOOLCHAIN_ROOT="$(rustup run "${TOOLCHAIN}" rustc --print sysroot)"
    export LD_LIBRARY_PATH="${TOOLCHAIN_ROOT}/lib:${LD_LIBRARY_PATH:-}"

    if [[ -x "${KANI_DIR}/toolchain/bin/cargo" ]]; then
        KANI_DRIVER="${KANI_DIR}/bin/kani-driver"
        export KANI_SYSROOT="${KANI_DIR}"
        export PATH="${KANI_DIR}/bin:${TOOLCHAIN_ROOT}/bin:${CARGO_HOME}/bin:${PATH}"
    else
        # Standalone Kani bundle without a `toolchain/` symlink inside KANI_HOME:
        # stage an ephemeral sysroot pointing `toolchain/` at the rustup sysroot
        # without mutating the user's Kani installation.
        STAGE_DIR="$(mktemp -d -t atlas-kani-sysroot-XXXXXX)"
        mkdir -p "${STAGE_DIR}/bin"
        for item in "${KANI_DIR}"/*; do
            base="$(basename "${item}")"
            if [[ "${base}" != "bin" ]]; then
                ln -s "${item}" "${STAGE_DIR}/${base}"
            fi
        done
        for bin_item in "${KANI_DIR}/bin"/*; do
            base="$(basename "${bin_item}")"
            if [[ "${base}" == "kani-driver" ]]; then
                cp "${bin_item}" "${STAGE_DIR}/bin/kani-driver"
            else
                ln -s "${bin_item}" "${STAGE_DIR}/bin/${base}"
            fi
        done
        ln -s "${TOOLCHAIN_ROOT}" "${STAGE_DIR}/toolchain"
        KANI_DRIVER="${STAGE_DIR}/bin/kani-driver"
        export KANI_SYSROOT="${STAGE_DIR}"
        export PATH="${STAGE_DIR}/bin:${TOOLCHAIN_ROOT}/bin:${CARGO_HOME}/bin:${PATH}"
    fi
    USE_STAGED_DRIVER=1
elif command -v cargo-kani >/dev/null 2>&1; then
    USE_STAGED_DRIVER=0
else
    echo "error: AWS Kani not found (checked KANI_HOME, \${HOME}/.kani/kani-*, and cargo-kani on PATH)" >&2
    exit 1
fi

run_cargo_kani() {
    if [[ "${USE_STAGED_DRIVER}" -eq 1 ]]; then
        (exec -a cargo-kani "${KANI_DRIVER}" "$@")
    else
        cargo kani "$@"
    fi
}

mkdir -p "${TARGET_DIR}"
cd "${WORKSPACE_ROOT}"

# Enable CUDA feature on `atlas-core` when nvcc is available so `kernel::try_launch_config`
# is verified on real MIR; fall back gracefully on CPU-only runners.
ATLAS_CORE_FEATURE_ARGS=()
if ! command -v nvcc >/dev/null 2>&1; then
    ATLAS_CORE_FEATURE_ARGS=(--no-default-features)
fi

EXTRA_ARGS=("$@")

echo "=== Workspace-Native Real-MIR Kani Verification ==="
echo "Workspace:  ${WORKSPACE_ROOT}"
echo "Target dir: ${TARGET_DIR}"
run_cargo_kani --version

# 1. `atlas-core` (dev opt-level=2 keeps CBMC MIR compact and < 10s per harness)
echo ""
echo ">>> Verifying production crate: atlas-core <<<"
if [[ ${#ATLAS_CORE_FEATURE_ARGS[@]} -gt 0 ]]; then
    CARGO_PROFILE_DEV_OPT_LEVEL=2 run_cargo_kani -p atlas-core --lib \
        "${ATLAS_CORE_FEATURE_ARGS[@]}" \
        --target-dir "${TARGET_DIR}/opt2" "${EXTRA_ARGS[@]}"
else
    CARGO_PROFILE_DEV_OPT_LEVEL=2 run_cargo_kani -p atlas-core --lib \
        --target-dir "${TARGET_DIR}/opt2" "${EXTRA_ARGS[@]}"
fi

# 2. `rest-store` (`-Z stubbing` + dev opt-level=1 keeps `Vec::insert` visible to the
#    sound bounded-shift stub used for `SuffixAutomaton` without touching production code)
echo ""
echo ">>> Verifying production crate: rest-store <<<"
CARGO_PROFILE_DEV_OPT_LEVEL=1 run_cargo_kani -Z stubbing -p rest-store --lib \
    --target-dir "${TARGET_DIR}/opt1" "${EXTRA_ARGS[@]}"

# 3. `xgrammar` (dev opt-level=2 keeps bitmask, UTF-8, int_set, char_range, and range_regex < 10s)
echo ""
echo ">>> Verifying production crate: xgrammar <<<"
CARGO_PROFILE_DEV_OPT_LEVEL=2 run_cargo_kani -p xgrammar --lib \
    --target-dir "${TARGET_DIR}/opt2" "${EXTRA_ARGS[@]}"

echo ""
echo "=== ALL WORKSPACE-NATIVE KANI PROOFS VERIFIED ==="
