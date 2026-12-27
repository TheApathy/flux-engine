<!-- SPDX-License-Identifier: AGPL-3.0-only -->

<p align="left"><a href="../README.md"><b>← Flux Engine</b></a> · <a href="README.md"><b>Documentation (<code>docs/</code>)</b></a> · <b>Native Multi-Model Serving (<code>docs/MULTI_MODEL.md</code>)</b></p>

# Native Multi-Model Serving (`docs/MULTI_MODEL.md`)

Flux Engine natively hosts **two or more co-resident models behind a single HTTP port** (`flux-cli serve --models-config <TOML>` or `--co-model <SPEC>`), preserving each architecture's full `sm_121a` / `sm_120a` fast path, speculative drafter, and lossless KV cache on a single GPU or unified-memory host (such as a 128 GiB NVIDIA DGX Spark GB10).

---

## 1. Architecture Overview

Instead of sharing one CUDA process across incompatible model architectures (which risks global `OnceLock` env collisions, PTX dispatch conflicts, and incomplete memory reclamation on unload), Flux Engine uses a **0 GiB GPU control plane** supervising **process-isolated worker children**:

```text
                Clients (OpenAI / Anthropic / Ollama / flux-cli)
                                       │
                        http://127.0.0.1:8888 (ONE port)
                                       ▼
          ┌────────────────────────────────────────────────────────┐
          │   Flux Multi-Model Control Plane (0 GiB GPU / UMA)     │
          │  • Auth + WriteGate + Model-Routed hyper/1 SSE Proxy   │
          │  • Coordinated UMA Admission (Kraken Z3 Theorem K40)   │
          │  • Split Watchdogs: Floor (LIFO Shed) + Exit Monitor   │
          └──────────────┬─────────────────────────┬───────────────┘
                         │ loopback + per-boot     │ loopback + per-boot
                         │ Bearer secret (A6)      │ Bearer secret (A6)
                         ▼                         ▼
        ┌────────────────────────────┐  ┌─────────────────────────────┐
        │ Worker 0 (Primary/Default) │  │ Worker 1 (Co-Resident)      │
        │ flux-cli serve (isolated)  │  │ flux-cli serve (isolated)   │
        │ • Own ATLAS_* env table    │  │ • Own ATLAS_* env table     │
        │ • Own CUDA context & KV    │  │ • Own CUDA context & KV     │
        │ • Own drafter (DSpark16)   │  │ • Own drafter (DFlash-2)    │
        │ • PR_SET_PDEATHSIG(SIGTERM)│  │ • PR_SET_PDEATHSIG(SIGTERM) │
        └────────────────────────────┘  └─────────────────────────────┘
```

Key properties:
- **Full native fast paths for every model:** Each worker runs with its own sanitized `[models.env]` environment table and `--kernel-target`, so heterogeneous pairs (for example `Qwen4-35B-A3B + DSpark16` alongside `Muse-Glimmer-1.5-30B + Meta 1.5 DFlash-2`) never overwrite each other's kernel knobs.
- **Zero-buffering SSE streaming:** The control plane peeks only `"model"` (or Ollama `"name"`) from incoming request JSON and streams upstream `hyper 1` HTTP/1.1 responses (`TCP_NODELAY`) directly back to clients.
- **Process-level memory reclamation & fault isolation:** Unloading one model (`flux-cli offload --model <NAME>`) or losing a worker to a fault terminates only that worker process, returning its CUDA/UMA allocation to the OS while sibling models continue answering uninterrupted (measured live on GB10: `+41.78 GiB` reclaimed on Glimmer termination, `+49.70 GiB` on Qwen4 offload, `0.0 GiB` swap delta).
- **Zero orphan workers:** Workers are spawned from a dedicated long-lived spawner thread with `PR_SET_PDEATHSIG(SIGTERM)` + parent-PID check and RAII kill-on-drop guards if an in-flight load is canceled.

---

## 2. Quick Start: Serve Two Models on One Port

### Step 1: Build a Unified Multi-Target Binary

Compile every model architecture you plan to co-host into a single `flux-cli` binary by listing comma-separated targets in `ATLAS_TARGET_MODEL` (or `FLUX_TARGET_MODEL`):

```bash
export PATH=/usr/local/cuda/bin:$PATH

ATLAS_TARGET_MODEL=qwen4-35b-a3b,muse-glimmer-1.5-30b \
  cargo build --release -p spark-server --bin flux-cli
```

*(Alternatively, individual `[[models]]` entries in a TOML manifest may specify an explicit `binary = "/path/to/flux-cli-variant"` when mixing distinct builds.)*

### Step 2A: Launch via Declarative TOML Manifest (Recommended)

Copy [`recipes/multi-model-dual-uncensored-spark.toml`](../recipes/multi-model-dual-uncensored-spark.toml), replace the `/models/...` paths with your local checkpoint directories, and launch **one** server:

```bash
./target/release/flux-cli serve \
  --models-config recipes/multi-model-dual-uncensored-spark.toml \
  --bind 127.0.0.1 \
  --port 8888 \
  --oom-guard-mb 12288
```

### Step 2B: Quick CLI Shorthand (`--co-model`)

For quick two-model sessions without writing a TOML file, pass a primary checkpoint plus one or more `--co-model <PATH>` or `--co-model <NAME>=<PATH>` flags alongside an explicit `--kv-pool-tokens` bound (required so the primary worker leaves UMA headroom for co-resident models):

```bash
./target/release/flux-cli serve /path/to/Primary-Model \
  --model-name primary \
  --kv-pool-tokens 16384 \
  --kv-cache-dtype bf16 \
  --co-model secondary=/path/to/Secondary-Model \
  --bind 127.0.0.1 \
  --port 8888 \
  --oom-guard-mb 12288
```

> [!NOTE]
> **Fail-closed flag allowlist:** Both `--models-config` and `--co-model` validate every explicitly passed CLI or clap-env flag against a strict allowlist (`crates/spark-server/src/main_modules/multi_model/config.rs`). Unforwarded per-model flags (for example `--max-seq-len` with `--models-config`, or `--enable-prefix-caching` / `--default-max-tokens` / `--rank` with `--co-model`) fail fast at startup instead of being silently ignored. Declare per-model tuning in a `--models-config` TOML manifest for full control.

### Step 3: Query Either Model on the Same Port (`:8888`)

```bash
# Discover both resident models
curl -s http://127.0.0.1:8888/v1/models | jq '.data[].id'

# Query model 1 (OpenAI Chat Completions)
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-uncensored",
    "messages": [{"role": "user", "content": "Explain CUDA warp divergence in two sentences."}],
    "max_tokens": 128
  }' | jq '.choices[0].message.content'

# Query model 2 on the exact same port (streaming SSE supported concurrently)
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "muse-glimmer-30b-uncensored",
    "messages": [{"role": "user", "content": "Summarize how paged KV attention avoids fragmentation."}],
    "max_tokens": 128
  }' | jq '.choices[0].message.content'
```

Requests that omit `"model"` route to the slot marked `default = true` (or the first declared slot). Requests naming an unloaded model fail closed with `404 Not Found` (`code: "model_not_found"`) listing the currently resident model IDs.

---

## 3. Declarative Manifest Reference (`--models-config`)

### Top-Level Fields

| Key | Type | Default | Description |
|---|---|---:|---|
| `oom_guard_mb` | `u64` | `12288` | Host-wide minimum `MemAvailable` safety floor (MiB). Clamped to `>= 4096 MiB`. CLI `--oom-guard-mb` raises (never lowers) this floor. |
| `startup_warmup` | `bool` | `true` | Run a 4-token warmup completion on each worker right after `/health` so lazy FP8 weight caches and CUDA graphs materialize **before** admitting the next model. |
| `drop_shard_page_cache` | `bool` | `true` | Advise `posix_fadvise(POSIX_FADV_DONTNEED)` on checkpoint and drafter `.safetensors` shards before and after each load so clean page cache does not depress CUDA free-memory estimates. |
| `ready_timeout_secs` | `u64` | `300` | Maximum seconds to wait for each worker's `/health` + model identity check during startup or dynamic load. |
| `max_models` | `usize` | `8` | Hard upper bound on simultaneously resident workers. |

### Per-Model `[[models]]` Fields

| Key | Type | Required | Description |
|---|---|:---:|---|
| `name` | `string` | No | Public model ID served on `/v1/models` and matched against `"model"`. Defaults to `path` basename. |
| `path` | `string` | Yes | Local checkpoint directory path (or HF model ID when `estimated_footprint_mib` is provided). |
| `binary` | `path` | No | Alternate `flux-cli` binary path for this worker (manifest-only; forbidden over HTTP). |
| `kernel_target` | `string` | No | Explicit `--kernel-target` override (e.g. `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`). |
| `default` | `bool` | No | Marks the fallback model when `"model"` is omitted (at most one slot may set `default = true`). |
| `qwen4_qsa` | `bool` | No | Enables `--qwen4-qsa` sparse attention for Qwen4 contexts beyond `2048` tokens. |
| `max_seq_len` | `usize` | No | Per-worker `--max-seq-len`. |
| `max_prefill_tokens` | `usize` | No | Per-worker `--max-prefill-tokens` (match `ATLAS_QWEN4_PREFILL_WIDE` on Qwen4 slots). |
| `max_batch_size` / `max_num_seqs` | `usize` | No | Per-worker concurrency caps. |
| `kv_pool_tokens` | `usize` | No | Explicit shared KV cache token budget (`--kv-pool-tokens`). Strongly recommended on every co-resident slot. |
| `kv_cache_dtype` | `string` | No | One of `bf16`, `fp8`, `nvfp4`. |
| `gpu_memory_utilization` | `f64` | No | Fraction in `0.0..=1.0` passed to `--gpu-memory-utilization`. |
| `ssm_cache_slots` | `usize` | No | Marconi recurrent state snapshot slots (`0` saves UMA when co-hosting). |
| `dflash`, `draft_model`, `dflash_gamma`, `dflash_quantization`, `speculative_cuda_headroom_mb`, `mtp_vocab` | mixed | No | Per-worker DFlash / DSpark speculative decoding configuration (`dflash = true` requires `draft_model`). |
| `disable_thinking` | `bool` | No | Passes `--disable-thinking` to this worker. |
| `tool_call_parser` | `string` | No | Passes `--tool-call-parser <FORMAT>`. |
| `gpu_ordinal` | `usize` | No | Per-worker `--gpu-ordinal` override (defaults to outer `--gpu-ordinal`). |
| `estimated_footprint_mib` | `u64` | No | Operator-calibrated peak UMA footprint (MiB) for admission. When omitted, estimated from verified local `.safetensors` bytes (`1.25×` model + drafter). |
| `extra_args` | `string[]` | No | Extra `flux-cli serve` flags (manifest-only; cannot override reserved control-plane flags `--port`, `--bind`, `--models-config`, `--co-model`, `--require-auth`, `--auth-token`, `--auth-tokens-file`). |
| `[models.env]` | `table` | No | Isolated environment variables applied **only** to this worker (manifest-only; cannot override supervisor floor/auth/`LD_PRELOAD` keys). |

### Minimal Two-Model Example

```toml
oom_guard_mb = 12288
startup_warmup = true
drop_shard_page_cache = true
max_models = 4

[[models]]
name = "model-a"
path = "/models/Model-A-NVFP4"
kernel_target = "qwen4-35b-a3b"
default = true
max_seq_len = 16384
max_prefill_tokens = 4096
kv_pool_tokens = 16384
kv_cache_dtype = "bf16"
estimated_footprint_mib = 51500

[[models]]
name = "model-b"
path = "/models/Model-B-NVFP4"
kernel_target = "muse-glimmer-1.5-30b"
max_seq_len = 8192
max_prefill_tokens = 4096
kv_pool_tokens = 8192
kv_cache_dtype = "bf16"
gpu_memory_utilization = 0.95
estimated_footprint_mib = 42000
```

See [`recipes/multi-model-dual-uncensored-spark.toml`](../recipes/multi-model-dual-uncensored-spark.toml) for the full production GB10 dual-uncensored manifest with tuned `DSpark16` + `DFlash-2` environments.

---

## 4. Live Model Lifecycle (CLI & HTTP API)

### CLI Control Subcommands

```bash
# Inspect live co-resident models, ports, KV pools, drafters, and MemAvailable
flux-cli models --port 8888

# Dynamically co-load an additional model onto a running multi-model server
flux-cli load /models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4 \
  --port 8888 \
  --name muse-glimmer-30b-uncensored \
  --kernel-target muse-glimmer-1.5-30b \
  --max-seq-len 8192 \
  --kv-pool-tokens 8192 \
  --kv-cache-dtype bf16 \
  --dflash --draft-model /models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --estimated-footprint-mib 42000

# Selectively unload ONE model (siblings stay live; worker exits and releases its UMA footprint)
flux-cli offload --port 8888 --model muse-glimmer-30b-uncensored

# Unload ALL resident models to 0 GiB idle
flux-cli offload --port 8888
```

### Multi-Model HTTP Endpoints

| Endpoint | Auth Scope | Behavior |
|---|---|---|
| `GET /v1/models` · `GET /v1/models/{*id}` | `inference` | Lists all resident models (with `default`, `dflash`, `kv_cache_dtype`, `max_model_len`, `status`). |
| `GET /v1/models/catalog` | `inference` | Reports `mode: "multi-model"`, host `mem_available_mib`, and full `resident_models` array. |
| `GET /v1/memory` | `inference` | Live host `/proc/meminfo` snapshot, `mem_floor_mib`, and per-slot footprint + `measured_drop_mib`. |
| `POST /v1/models/load` | `admin` / `WriteGate` | Dynamically co-loads a validated `HttpLoadSlotRequest`. Returns `200 OK`, `400 Bad Request` (forbidden fields/invalid spec), `403 Forbidden` (outside model roots/auth), `409 Conflict` (duplicate name or `max_models`), or `507 Insufficient Storage` (UMA admission refusal, siblings untouched). |
| `POST /v1/models/unload` · `POST /v1/models/offload` | `admin` / `WriteGate` | With `{"model":"<name>"}` unloads only that model (`404` if absent). With `{}` or `{"all":true}` unloads all models to `0 GiB` idle. |
| `GET /health` · `GET /ready` · `GET /health/live` | Public | `/health` returns `200 ready` / `idle`, or `503 degraded` if the default slot (or all slots) is unhealthy, or `503 shutting_down`. `/ready` returns `503` when idle (`0` loaded models). |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/apply-template`, `/tokenize`, `/detokenize`, `/api/chat`, `/api/show` | `inference` | Routed by JSON `"model"` (or `"name"` on `/api/show`) to the matching resident worker via zero-buffering streaming proxy. |

---

## 5. Coordinated UMA Admission, Watchdogs & Formal Proof (`K40`)

Before spawning any worker (at startup or via `POST /v1/models/load`), the supervisor reads live host `/proc/meminfo` and enforces:

$$\text{MemAvailable} \ge \text{projected\_need} + \max(\text{oom\_guard\_mb},\; 4096) + 1024\;\text{MiB}$$

- **Formal verification (`K40`):** The pure admission and shedding functions in `crates/spark-server/src/main_modules/multi_model/admission.rs` (`effective_floor_mib`, `admit_co_resident_load`, `select_shed_victim`) are formally proved overflow-free and floor-preserving by Kraken Z3 theorem **`K40_MultiModelUmaAdmissionAndLifoShedding`** in [`repro-kit/formal/verify_kraken_build_invariants.py`](../repro-kit/formal/verify_kraken_build_invariants.py) and audited for non-vacuity, mutation sensitivity, and source coupling by `repro-kit/formal/verify_spec_soundness.py`.
- **Fail-closed footprint estimation:** When `estimated_footprint_mib` is omitted, the supervisor verifies every shard listed in `model.safetensors.index.json` exists on disk (rejecting half-downloaded checkpoints), includes the drafter checkpoint bytes when `draft_model` is set, and multiplies by `1.25×`. Unknown remote checkpoints without an explicit `estimated_footprint_mib` are refused fail-closed.
- **Split watchdogs (active from boot onward):**
  1. **Floor monitor:** Samples `/proc/meminfo` continuously. If `MemAvailable` breaches the floor during an active worker load or warmup, the spawning worker is killed immediately (`SIGKILL`) and the load fails without touching healthy siblings. During steady-state serving, 3 consecutive below-floor ticks (`1.5 s` debounce) trigger lock-free LIFO shedding of the most recently loaded **non-primary** worker, protecting the primary slot.
  2. **Exit & health monitor:** Detects crashed workers (`try_wait`) and periodic `/health` failures without blocking on in-flight loads, immediately evicting dead slots so requests fail fast with `404` instead of hanging.

### Boot-Order & Headroom Guidance on 1× DGX Spark (`128 GiB` UMA)

On GB10 unified memory, `factory/build.rs` reserves a `16.0 GiB` UMA KV safety floor plus per-model Step-6 workspace (`~1.2 GiB` for Qwen4 vs `~5.6 GiB` for Glimmer DFlash), and the fast weight loader checks a `1.3×` headroom preflight:
- **Boot the larger model first** (`qwen4-35b-uncensored` before `muse-glimmer-30b-uncensored`), so the first worker passes fast-load preflight cleanly while memory is abundant.
- **Bound the primary's prefill arena and FP8 weight cache** (`max_prefill_tokens = 4096`, `ATLAS_QWEN4_PREFILL_WIDE = "4096"`, `ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE_RESERVE_GB = "58"`), leaving `~56 GiB` free for the secondary model to boot with full `ATLAS_FFN_M16_TRANSPOSED=1` and lossless `bf16` KV cache.
- **Set explicit `kv_pool_tokens`** on every slot (`16384` on Qwen4, `8192` on Glimmer) and `ssm_cache_slots = 0` so neither worker claims the other's UMA budget.

---

## 6. Security Model

- **Worker loopback isolation:** Each worker receives a unique 256-bit random per-boot `FLUX_API_KEY` set last in its environment. The control plane strips incoming client auth headers (`Authorization`, `x-api-key`, `x-flux-admin-token`) and injects only that worker's internal Bearer token. Direct unauthenticated calls to a worker's loopback port fail with `401 Unauthorized`.
- **Restricted HTTP dynamic loading:** `POST /v1/models/load` deserializes strictly into `HttpLoadSlotRequest` (`#[serde(deny_unknown_fields)]`), disallowing `binary`, `env`, and `extra_args` over HTTP (`400 Bad Request`). Both `path` and `draft_model` must canonicalize inside the supervisor's allowed model roots (`FLUX_MODELS_ROOT`, manifest model parent directories, or `/models`; otherwise `403 Forbidden`).
- **Admin authorization:** When `--require-auth` / `--auth-tokens-file` / `FLUX_API_KEY` is configured, load/unload routes require `TokenScope::Admin`. In keyless loopback mode, `WriteGate` requires the local admin token file (`0600`).
- **Reserved safety keys & tenant isolation:** `[models.env]` rejects floor/auth/`LD_PRELOAD`/`LD_LIBRARY_PATH` overrides fail-closed. When multi-token authentication is configured (`>= 2` tokens), any slot setting `ATLAS_QWEN4_SEQSTATE_CACHE=1` is refused at startup to prevent cross-tenant recurrent state sharing.
- **Private worker logs:** Per-worker stderr/stdout logs live in a `0700` per-boot directory verified for ownership and mode bits.

---

## 7. Verified Live Reference (`1× NVIDIA DGX Spark GB10`)

Measured live on one `119.7 GiB` GB10 host directly from [`recipes/multi-model-dual-uncensored-spark.toml`](../recipes/multi-model-dual-uncensored-spark.toml) (only `/models/...` paths substituted, **one** `flux-cli serve` command, **one** port `:8888`, lossless `bf16` KV on both models, `0.0 GiB` swap delta, `min MemAvailable = 14.46 GiB >= 12.0 GiB` floor):

| Metric | `qwen4-35b-uncensored` (+ DSpark16 γ=15, `16K` BF16 KV) | `muse-glimmer-30b-uncensored` (+ Meta 1.5 DFlash-2, `8K` BF16 KV) |
|---|---|---|
| **Boot + warmup** | `50,891 MiB` measured drop (`51,500 MiB` budget) | `39,944 MiB` measured drop (`42,000 MiB` budget; **`19.04 s`** total dual boot) |
| **Short-prompt SSE first token** | **`98.7 ms`** (`33` chunks, `[DONE]`) | **`129.6 ms`** (`18` chunks, `[DONE]`) |
| **Cold prefill (~3K tok)** | **`8,510.8 tok/s`** (`2,949` tok / `346.5 ms`) | **`1,246.6 tok/s`** (`2,918` tok / `2,340.8 ms`) |
| **Cold prefill (~6K tok)** | **`8,482.8 tok/s`** (`5,910` tok / `696.7 ms`) | **`1,936.3 tok/s`** (`5,736` tok / `2,962.4 ms`) |
| **Sustained `C=1` decode (`256` tok)** | **`67.46` / `68.65 tok/s`** | **`43.18` / `37.36 tok/s`** |
| **Concurrent dual SSE (`:8888`)** | PASS (`49` chunks in `1.19 s`, `[DONE]`) | PASS (`30` chunks in `0.48 s`, `[DONE]`) |
| **Concurrent near-`max_seq_len` stress** | `15,162 + 32` tok (`5.98 s`, simultaneously) | `6,660 + 19` tok (`5.03 s`; **`min MemAvail = 14.48 GiB`**) |
| **Fault isolation (`SIGKILL` Glimmer mid-request)** | Completed `160` tok uninterrupted (`200 OK`) | Evicted cleanly (`404`), reclaimed **`+41.78 GiB`** |
| **Selective CLI offload** | Reclaimed **`+49.70 GiB`** (`flux-cli offload --model ...`) | `0` orphan workers after `SIGTERM` |

---

## 8. Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `507 Insufficient Storage` (`uma_admission_refused`) | `MemAvailable` is below `projected_need + floor + 1024 MiB`. Reduce `kv_pool_tokens`, cap `max_prefill_tokens` / `ATLAS_QWEN4_PREFILL_WIDE` to `4096`, set `ssm_cache_slots = 0`, or offload an unused model first. |
| Secondary worker fails with `budget holds 0 KV blocks` | Primary worker consumed too much UMA before secondary boot. Boot the larger model first, set `ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE_RESERVE_GB` high enough to protect the secondary's footprint (e.g. `58` on 128 GiB GB10), and set explicit `kv_pool_tokens` on both slots. |
| Worker rejects `--kernel-target <target>` | Binary was built for only one model target. Rebuild with comma-separated `ATLAS_TARGET_MODEL=target_a,target_b cargo build --release -p spark-server --bin flux-cli`, or set per-slot `binary = "..."` in the manifest. |
| Startup refuses `--co-model` or `--models-config` with `does not forward --<flag>` | That CLI flag is not forwarded in the selected multi-model mode. Move per-model flags into a `--models-config <TOML>` manifest (`[[models]]` fields or `extra_args`). |
| `POST /v1/models/load` returns `403 Forbidden` on a valid directory | Dynamic HTTP loading restricts paths to configured model roots. Export `FLUX_MODELS_ROOT=/path/to/models` (or place checkpoints under `/models` or the manifest's model parent directory). |
