# Independent DGX Spark / GB10 Evaluator Guide: Pinned-Commit, Zero-Prebuilt-Kernel, 100% Offline Build & Verification

> **Applies to:** Flux Engine **`v1.2.8`** (`Cargo.toml` `[workspace.package] version = "1.2.8"`, offline image tag `flux-engine:v1.2.8-gb10-offline`). `repro-kit/scripts/build_offline_airgapped.sh` derives the image tag and `FLUX_ENGINE_VERSION` build-arg from `Cargo.toml`, so the guide stays valid for any pinned commit.

This document provides a strict, auditable protocol for third-party security and performance teams evaluating **Flux Engine** on an isolated or airgapped **NVIDIA DGX Spark (Grace Blackwell GB10, `sm_121a`)** system.

---

## 1. Security & Source-Provenance Guarantees

1. **Pinned Immutable Source Commit:** Every build binds to a single 40-character Git commit SHA exported via `git archive <COMMIT_SHA>`.
2. **Zero Prebuilt Kernels or Binary Blobs:**
   - The repository contains **zero** `.cubin`, `.fatbin`, `.ptx`, `.o`, `.a`, `.so`, `.dylib`, `.dll`, or `.whl` files.
   - `repro-kit/scripts/audit_zero_prebuilt_kernels.py` scans every file by extension, ELF/PE/Mach-O/fatbin magic header, and `build.rs` AST/regex before compilation starts, failing closed on any binary blob or outbound network call.
   - `repro-kit/scripts/audit_supply_chain_and_backdoors.py` is the companion supply-chain / backdoor gate: Trojan-Source (CVE-2021-42574) bidi codepoints, reverse shells / cryptominers / obfuscated `eval`/`exec` payloads and pre-main constructor hooks, `Cargo.lock` provenance (every external crate from `crates.io-index` with a SHA-256 checksum, zero `git+` sources), Dockerfile `@sha256` digest pinning with zero `curl|sh`, and `build.rs` network safety. Run it alongside the kernel audit in Step A.
   - **100% of GPU kernels** (`kernels/gb10/**/*.cu`, `*.cuh`) are human-readable CUDA C++ compiled locally on your machine by NVIDIA's official `nvcc` (`CUDA 13.0`).
   - Optional compiler-command provenance (`ATLAS_NATIVE_TRACE_POLICY=flux.native-command/1`, documented in `repro-kit/NATIVE_COMMAND_DEPENDENCIES.md`) records every exact `nvcc` / `g++` invocation and header dependency graph.
3. **Kernel-Enforced Offline Compilation (`--network=none` / `unshare -rn`):**
   - `docker/gb10/Dockerfile.offline` executes with **`docker build --network=none`**:
     - **Zero `apt-get`**
     - **Zero `git fetch` / `curl` / `wget`** (no external FlashInfer or ExLlamaV3 clones)
     - **Zero `crates.io` access** (`cargo build --release --offline --locked` against SHA-256 checksummed `vendor/`)
     - Uses **only** three SHA-256-digest-pinned upstream base images:
       - `nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d`
       - `nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:95318efecfd68ab3d109da5277863257b06137c84f34a87f38de970d5cd035d3`
       - `rust:1.93.1-bookworm@sha256:7c4ae649a84014c467d79319bbf17ce2632ae8b8be123ac2fb2ea5be46823f31`
4. **100% Offline Airgapped Runtime:**
   - The compiled `/usr/local/bin/flux-server` binary links **only** glibc/libstdc++ and NVIDIA CUDA 13.0 (`libcudart.so.13`, `libcublasLt.so.13`, `libnccl.so.2`, `libcuda.so.1`).
   - Zero telemetry, zero phone-home, zero HuggingFace Hub requests (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `FLUX_PRIVACY_FIRST=1`, `DO_NOT_TRACK=1`). Can be run inside an isolated network namespace or `--network=none` container.

---

## 2. Step-by-Step Airgapped Reproduction on DGX Spark (`GB10`)

### Step A — Checkout Pinned Commit & Audit Source Tree (No Code Executed)
```bash
git clone https://github.com/TheApathy/flux-engine.git
cd flux-engine
git checkout <PINNED_40_CHAR_COMMIT_SHA>

# Verify zero prebuilt .cubin/.ptx/.a/.so/.o blobs and compute source Merkle SHA-256:
python3 repro-kit/scripts/audit_zero_prebuilt_kernels.py --git-only

# Supply-chain / backdoor gate (build scripts, obfuscated payloads, unexpected binaries):
python3 repro-kit/scripts/audit_supply_chain_and_backdoors.py
```

### Step B — Stage Sealed Offline Bundle (One-Time Source Prefetch)
On an internet-connected workstation (does **not** require a GPU and executes **zero** project build scripts):
```bash
bash repro-kit/scripts/build_offline_airgapped.sh prefetch /tmp/flux-airgap-bundle
```
Transfer `/tmp/flux-airgap-bundle` (plus the 3 digest-pinned `cuda`/`rust` OCI images via `docker save` if building in Docker) to the airgapped DGX Spark.

### Step C — Compile 100% Offline (`--network=none` or `unshare -rn`)
On the airgapped DGX Spark (with Ethernet unplugged or `--network=none`):

**Option 1 — Airgapped Docker Build (`--network=none`):**
```bash
FLUX_TARGET_MODEL=qwen4-35b-a3b \
  bash repro-kit/scripts/build_offline_airgapped.sh build-docker /tmp/flux-airgap-bundle
```

**Option 2 — Airgapped Bare-Metal Host Build (`unshare -rn` empty network namespace):**
```bash
FLUX_TARGET_MODEL=qwen4-35b-a3b \
  bash repro-kit/scripts/build_offline_airgapped.sh build-host /tmp/flux-airgap-bundle
```

### Step D — Run Offline Inference & Verify With `local-inference-lab` (`lil-bench`)
```bash
# Serve local Qwen4-35B-A3B-NVFP4 checkpoint bound strictly to 127.0.0.1 (zero external network):
docker run -d --rm --name flux-airgap-test \
  --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 127.0.0.1:8899:8899 \
  -v /path/to/Qwen4-35B-A3B-NVFP4:/models/Qwen4-35B-A3B-NVFP4:ro \
  -e ATLAS_QWEN4_PREFILL_WIDE=16384 \
  -e ATLAS_QWEN4_PREFILL_QSA=1 \
  -e ATLAS_QWEN4_PREFILL_QSA_FP8=qkpv \
  -e ATLAS_QWEN4_PREFILL_QSA_E4M3_2CTA=1 \
  -e ATLAS_QWEN4_PREFILL_GDN_FI=2 \
  -e ATLAS_QWEN4_PREFILL_MOE_COMPACT=1 \
  -e ATLAS_QWEN4_PREFILL_MOE_V28Q=2 \
  -e ATLAS_QWEN4_PREFILL_MOE_W4A4=1 \
  flux-engine:v1.2.8-gb10-offline \
  serve --model-from-path /models/Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port 8899 \
  --qwen4-qsa --speculative --num-drafts 6 --mtp-vocab 96000 --max-seq-len 147456

# Run standard open-source local-inference-lab benchmark (offline):
LLM_BENCH_NO_UPDATE_CHECK=1 python3 llm_decode_bench.py \
  --host 127.0.0.1 --port 8899 \
  --model Qwen4-35B-A3B-NVFP4 \
  --contexts 0,4k,8k,16k,32k,64k,128k \
  --prefill-contexts 4k,8k,16k,32k,64k,128k \
  --standalone-prefill --concurrency 1 --duration 12 --no-resume
```
