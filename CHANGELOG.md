# Changelog — Flux Engine

> Flux Engine is an independently maintained Rust inference project developed from a fork of Atlas. We recognize the original Atlas authors and the wider open-source and research communities whose work contributed to its foundation. See [Credits](CREDITS.md), [Third-Party Notices](THIRD_PARTY_NOTICES.md), and [License](LICENSE) for project lineage, contributor recognition, and required notices.

---

## [Unreleased]

- **Added — `DeepSeek-V4.1-Flash-1214` straight from DeepSeek's published shards on one DGX Spark (`crates/spark-model/src/weight_loader/deepseek_v41/native_*.rs`, `kernels/gb10/deepseek-v4.1/cb3/native_fp4_moe.cu`):**
  - Serves all 384 routed experts per layer at released precision with no conversion step. Experts that fit stay page-locked in memory (`4,864` of `15,360` on a 128 GB Spark); the others are read from NVMe with direct I/O when routed to.
  - DeepSeek's DSpark drafter is on by default, and its draft length follows the measured cost of a step, so a step that must read more experts is not extended for drafts that rarely pay.
  - New built-in recipe `deepseek-v4.1-flash-1214-single-spark` and launcher recipe `flux-dsv41-1214-single-spark.env`; `spark serve` and `flux serve` pick them when the checkpoint has no converted pack. Existing `fq4-k384`, `fq15-k384` and `k154-cb3` packs load as before.
  - Transparent huge pages are turned off for the server process on this path only. With most memory page-locked, each huge-page allocation started memory compaction, which held long prompts for up to a minute.
  - Measured on 1× GB10 (one request, greedy, decode from the first token): `9.5–15.1 tok/s`; first token `2.4–4.0 s` for short prompts, `~47 s` at `34.5K`, `~74 s` at `59K`.
  - **Known limits:** speed follows the drive, so concurrency adds little (`~10.6 tok/s` total at `C=4`). In one of twelve `8.7K`-token prompts the first token took `31.6 s` instead of `16–19 s`, with GPU power and drive reads both low; the cause is not known. Image input has not been tested on this path.

---

## [v1.3.8] — 2026-12-24 (Bit-Equal GQA-12 NVFP4 QSA Kernel, NVFP4 Batched-Verify CUDA Graphs & SRPT-Aligned SLO Prefill Planning)

> **What changed from `v1.3.7`:**
> - **Faster concurrent and long-context `Qwen3.8-Flash-Next` serving with bit-identical accuracy:** Adds a bit-equal GQA-12 NVFP4 sparse-attention decode/verify kernel (`ATLAS_QWEN4_QSA_NVFP4_GQA12=1`), NVFP4 batched-verify CUDA graph capture (`ATLAS_QWEN4_BATCHED_VERIFY_GRAPH_NVFP4=1`), and SRPT-aligned SLO prefill planning (`ATLAS_PREFILL_SRPT_SLO_ALIGN=1`), and enables all three in the shipped `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` recipe (built-in YAML + both `.env` mirrors).
> - **Measured impact on our GB10 harness (`Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid`, strict `12,288 MiB` floor, 6-arm symmetric A/B):**
>   - **4×16K staggered concurrent prefill + decode (C4):** median wall across 8 rounds **`34.68 -> 29.45 s`** (`-5.23 s`; post-warmup 6-round median `34.52 -> 29.12 s`, `-5.40 s`), steady 4-stream decode step `123.78 -> 96.40 ms/step`, largest visible gap `1.61 -> 1.53 s`, `80/80` streams byte-identical text, `0` errors, `0` evictions.
>   - **Fidelity (`55,671` scored tokens):** bit-identical to the last printed digit (`short 1.424818`, `32K 0.622003`, `overall 0.971056`, `0` non-finite).
>   - **Multi-turn `>2K`-context agent decode (`go-transfer-ledger`, `300 s` cap, 6-arm alternating A/B):** `+10.7%..+13.0%` faster on matched `>2K`-context turns (`67.85 -> 75.14` to `77.51 -> 87.56 tok/s`), advancing `8–9 -> 11` steps and `0/3 -> 2/3` artefact passes within the deadline (all 6 runs reached the 300s conversation deadline without finishing).
> - **Strict `12,288 MiB` memory floor unchanged:** No memory-floor relaxation or override; minimum `MemAvailable` remained `>= 16,109 MiB` across all measured runs.

- **Added — Bit-Equal GQA-12 NVFP4 Sparse Attention Partial Kernel (`kernels/gb10/common/qwen4_qsa.cu`, `crates/spark-model/src/layers/qwen4_qsa.rs`):**
  - Adds opt-in `ATLAS_QWEN4_QSA_NVFP4_GQA12=1` (enabled in the `Qwen3.8-Flash-Next` NVFP4 recipe; default OFF elsewhere) selecting `qwen4_qsa_sparse_attention_nvfp4_partial_rows_gqa12` on unmasked `12:1` GQA (`24` query heads, `2` KV heads, `head_dim=256`) NVFP4 frames.
  - Decodes each selected K/V vector once per KV head for all 12 query heads while preserving exact `v2` warp token-walk and float accumulation order (`20.06 KiB` static SMEM, `0` register spills). Verified `memcmp` byte-identical to `v2` on GB10 at `1 / 5 / 20 / 40` rows (`0.114 -> 0.066 ms`, `0.54 -> 0.128 ms` [`4.22×`], `1.67 -> 0.39 ms` [`4.28×`], `3.11 -> 0.67 ms` [`4.64×`]).
- **Added — NVFP4 Batched-Verify CUDA Graphs & Flat Dense `rows > 32` (`crates/spark-model/src/model/trait_impl/verify_qwen4_batched.rs`, `crates/spark-model/src/layers/qwen3_attention/trait_impl/cross_seq_verify.rs`):**
  - Adds opt-in `ATLAS_QWEN4_BATCHED_VERIFY_GRAPH_NVFP4=1` (enabled in the `Qwen3.8-Flash-Next` NVFP4 recipe; default OFF elsewhere) lifting cross-sequence batched verify CUDA graphs to NVFP4 KV cache and routing dense `rows > 32` through flat `paged_decode_attn_nvfp4`, with `QWEN4_BATCHED_VERIFY_GRAPH_STATS` telemetry.
  - Measured `96.3–96.7%` pure graph replay hit rate (`0` UMA evictions), `24/24` byte-exact parity streams, isolated ABBA multi-stream concurrency gains (mean across paired arms: `C2 +6.6%`, `C4 +2.5%`, `C8 +3.3%`, with OFF `C8` itself spanning `203.7–211.3 tok/s`), and no measurable C4 wall gain on its own.
- **Added — SRPT-Aligned SLO Prefill Planning (`crates/spark-server/src/scheduler/{mod_helpers.rs,prefill_srpt.rs,phase_continue_prefills.rs,admission.rs}`):**
  - Adds opt-in `ATLAS_PREFILL_SRPT_SLO_ALIGN=1` (enabled in the `Qwen3.8-Flash-Next` NVFP4 recipe; default OFF elsewhere) aligning SLO prefill candidate peeking with SRPT/policy selection and fixing `admit_batch_cap = 0` clamping.
  - Eliminates 512-token fallback prefill ladders on 4×16K staggered arrivals (`first_chunks = [18090, 4096, 4096, 4096]`), reducing C4 median wall from `30.98 -> 29.45 s` (8 rounds) / `30.70 -> 29.12 s` (6 post-warmup rounds) on top of `GQA-12 + NVFP4 graphs`.
- **Added — Opt-In Prefill QSA Tight Mask Word Scan (`ATLAS_QWEN4_PREFILL_QSA_TIGHT_MASK_WORDS=1`, default OFF):**
  - Tightens 262K QSA prefill sparse mask word scans behind an opt-in flag (`crates/spark-model/src/layers/qwen4_qsa/prefill_fused_topk.rs`, `prefill_sparse.rs`); kept OFF by default and OFF in the shipped `Qwen3.8-Flash-Next` recipe.
- **Updated — `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` Built-In & `.env` Recipe (`qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local.yaml`, `recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env`, `repro-kit/recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env`):**
  - Enabled `ATLAS_PREFILL_SRPT_SLO_ALIGN=1`, `ATLAS_QWEN4_BATCHED_VERIFY_GRAPH_NVFP4=1`, and `ATLAS_QWEN4_QSA_NVFP4_GQA12=1` across the built-in YAML and both `.env` mirrors (`179` keys synced 1-to-1).
  - Fixed the incorrect model publisher comment on line 4 of `flux-qwen38-flash-next-mtp-nvfp4kv.env` (`local-inference-lab` -> `JMNI-Labs`).
- **Known Limitations:**
  - With the default speed settings (speculative population prior ON), repeating a question at temperature `0` can depend on earlier requests and produce different reasoning text.
  - Answers of overlapping requests can depend on when the other request arrives.
  - The shipped `Qwen3.8-Flash-Next` NVFP4 recipe keeps hyper-connection prefill in 4-bit (`ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1`); switching to BF16 (`PREP=0`) is tracked for a future release.
  - `flux-qwen38-flash-next-v133.env` and built-in `qwen3.8-flash-next-v133-local.yaml` still differ on the 8 keys noted under `v1.3.6`.

---

## [v1.3.7] — 2026-12-24 (Qwen4-35B QTIP Memory & Accuracy Fixes, Qwen3.8-Flash-Next Recipe, Memory Safety & Follow-Up Reasoning Fixes)

> **Who is affected / important behavior change from `v1.3.6`:**
> - **Qwen4-35B QTIP recipe memory bug (`v1.3.5` built-in YAML; `v1.3.6` built-in YAML + `.env`):** Fixed a memory bug in the Qwen4-35B QTIP recipe (`qwen4-35b-a3b-qtip-dspark16`; built-in YAML in `v1.3.5`, built-in YAML and `.env` in `v1.3.6`; `v1.3.4` as shipped is not affected). On prompts of 2,048 tokens or more, one GPU step wrote outside its own data, so the same prompt could be processed slightly differently each time. Workaround on older versions: `ATLAS_QWEN4_PREFILL_MOE_W4A4_SLOT_MXFP4=0`. The same-weights recipe is not affected.
> - **Qwen4-35B QTIP recipe prompt-reading accuracy (`v1.3.4`–`v1.3.6`):** The shipped Qwen4-35B QTIP recipe was less accurate than the setup we published, because it read prompts with 4-bit weights where the published run used higher precision. Accuracy test loss (lower is better): `1.389 -> 1.321` on short texts, `0.719 -> 0.620` at 32K. Since `v1.3.4`. Cold prefill speed cost: about `-2.5%` at 8K and `-2.1%` at 32K.
> - **Stricter startup memory floor on the `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` recipe:** The `v1.3.6` recipe used a `6,144 MiB` floor with `ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1`. `v1.3.7` enforces a strict `12,288 MiB` floor with no override. A machine that could start the `v1.3.6` recipe with little free memory may now be refused at startup; use the busy-machine setting below (`--max-seq-len 65536 --kv-pool-tokens 65536 --max-prefill-tokens 8192` + `ATLAS_QWEN4_PREFILL_WIDE=8192`).
> - **Multi-turn chat follow-up bug (`v1.0.3`–`v1.3.6`):** OpenAI chat responses return both `reasoning_content` and `reasoning` for client compatibility. When a client sent the previous assistant message back unchanged on a follow-up turn with both fields present, the server rejected the request as a duplicate field. Fixed in `v1.3.7`.
> - **Flash-Next `270,336`-context YaRN request-1 failure (`v1.3.6`):** Standalone Flash-Next `.env` and built-in YAML recipes recommending `--max-seq-len 270336` (`> 262,144` native context, enabling static YaRN) omitted `ATLAS_QWEN4_PREFILL_ATTN_PREP_FUSED=1`, failing on request 1 with HTTP 500 (`ATLAS_QWEN4_PREFILL_ATTN_CORE16 with YaRN scaling requires full-row fused attention prep`). Workaround in `v1.3.6`: set `ATLAS_QWEN4_PREFILL_ATTN_PREP_FUSED=1` or lower `--max-seq-len` to `262144`. Fixed in `v1.3.7`.

- **Fixed — Qwen4-35B QTIP Prefill Memory Bug (`kernels/gb10/qwen3.8-flash-next/nvfp4/detail/hc_combine/hc_gatepre.cuh`, `qwen4_fp8_proj.cu`):**
  - Fixed a memory bug in the Qwen4-35B QTIP recipe (`qwen4-35b-a3b-qtip-dspark16`; built-in YAML in `v1.3.5`, built-in YAML and `.env` in `v1.3.6`; `v1.3.4` as shipped is not affected). On prompts of 2,048 tokens or more, one GPU step wrote outside its own data, so the same prompt could be processed slightly differently each time. Workaround on older versions: `ATLAS_QWEN4_PREFILL_MOE_W4A4_SLOT_MXFP4=0`. The same-weights recipe is not affected.
  - Technical detail: Replaced hard-coded `2560`-wide pass and L2-discard bounds (`u < 5`, `dlane < 10`) in `combine_inject_saved_mxfp4_gatepre_impl` (both `plain` and `shfp8` variants) with `kHidden / 512` and `(kHidden / 2) / 128` plus compile-time `static_assert` checks (keeping compiled `Qwen3.8-Flash-Next` kernels byte-identical), and added a `QWEN4_MHC_35B` `__trap()` guard so the `2560`-only `qwen4_fp8_act_and_ba_gates_mma` kernel cannot execute on 35B builds. (A separate manual `ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8=1` + `ATLAS_QWEN4_PREFILL_MHC_GATEPRE=0` MXFP4-as-MXFP8 misread in `v1.3.4` was unreachable under shipped recipes and was already fixed before `v1.3.5`.)
- **Fixed — Qwen4-35B QTIP Prompt-Reading Accuracy (`qwen4-35b-a3b-qtip-dspark16-local.yaml`, `recipes/flux-qwen4-35b-qtip-dspark16.env`, `repro-kit/recipes/flux-qwen4-35b-qtip-dspark16.env`):**
  - The shipped Qwen4-35B QTIP recipe was less accurate than the setup we published, because it read prompts with 4-bit weights where the published run used higher precision. Accuracy test loss (lower is better): `1.389 -> 1.321` on short texts, `0.719 -> 0.620` at 32K. Since `v1.3.4`.
  - Sets `ATLAS_QWEN4_PREFILL_NATIVE=1` and `ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=0` across the built-in YAML and both `.env` mirrors, and adds recipe tests across all built-in YAMLs, `.env`, and `.toml` recipes rejecting `ATLAS_QWEN4_PREFILL_NATIVE=1` together with `ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1` outside an explicit named allow-list. Cold prefill speed cost: about `-2.5%` at 8K and `-2.1%` at 32K.
- **Fixed — Follow-Up Assistant Messages Carrying Both `reasoning_content` and `reasoning` (`crates/spark-server/src/openai/chat_message.rs`, `api/stored.rs`):**
  - Present since `v1.0.3`, fixed here. Accepts OpenAI follow-up assistant messages that echo both `reasoning_content` and `reasoning` (identical values or primary-with-fallback) across non-streaming and streaming chat roundtrips, plus stored-response replay.
- **Fixed — Flash-Next `270336`-Context YaRN `ATLAS_QWEN4_PREFILL_ATTN_PREP_FUSED=1` Omission & Fail-Fast Startup Check:**
  - Added `ATLAS_QWEN4_PREFILL_ATTN_PREP_FUSED=1` to all affected Flash-Next built-in YAMLs and `.env` recipe mirrors, added a shared fail-fast startup check (`YarnAttn16Prereqs` / `validate_attn16_yarn_prereqs`) before weight loading, and added recipe tests covering every built-in YAML and `.env` file with `CORE16=1` above `262,144` context.
- **Fixed — Flash-Next Compact SSM Pool Flags, Preflight Warning & Unified Step-6 / Preflight Memory Accounting:**
  - Added `ATLAS_QWEN4_K5_BATCH_SSM=1` and `ATLAS_QWEN4_K5_BATCH_GDN=1` to affected Flash-Next built-in YAMLs and `.env` recipe mirrors so `qwen4_compact_ssm_eligible()` stays active instead of silently allocating `+6,819 MiB` (`batch=8`) / `+3,807 MiB` (`batch=4`) of unused speculative `H` buffers, and added a startup `QWEN4_COMPACT_SSM_DISABLED` warning when required flags are unset. Note: enabling `ATLAS_QWEN4_K5_BATCH_SSM=1` + `ATLAS_QWEN4_K5_BATCH_GDN=1` selects the batched K5 SSM/GDN verify decode path, which is not bit-identical to the unbatched path (`47.5 -> 81.0 tok/s` code, `29.5 -> 49.9 tok/s` prose on `QTIP-3p4bpw-WF`).
  - Unified `estimate_step6_state_reserve_bytes` and `ReserveBreakdown::model_state_pools_bytes()` onto shared `ssm_pool_geometry` / `step6_reserve` helpers while keeping the `16 GiB` UMA KV floor and non-Qwen4 models unchanged.
  - Updated startup preflight memory estimation (`fast_weights/`, `weights/loader.rs`, `fit_estimate.rs`, `serve_phases/weights.rs`) to use the `Qwen3.8-Flash-Next` (`48×512`) eager routed-group packing multiplier and to credit released BF16 LM-head / unused weight buffers when `ATLAS_QWEN4_TARGET_LMHEAD_MODE=fp8` and release flags are enabled.
- **Updated — `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` Built-In & `.env` Recipe (`qwen3.8-flash-next-qad5500-mtp-nvfp4kv-local.yaml`, `recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env`, `repro-kit/recipes/flux-qwen38-flash-next-mtp-nvfp4kv.env`):**
  - Synced built-in YAML and both `.env` mirrors 1-to-1 (`176` keys, strict `12,288 MiB` UMA memory floor with no floor override — replacing the `v1.3.6` `6,144 MiB` floor + `ATLAS_MEMAVAILABLE_FLOOR_OVERRIDE=1` — FP8 weight cache off, FP8 target LM-head with 1-bit refine off, vision encoder resident, native MTP speculation, exact Marconi leaf replay). Prompt reading uses the checkpoint's FP8/BF16 weights, except the hyper-connection weights, which are read in 4-bit (`ATLAS_QWEN4_PREFILL_HC_FUSED_PREP=1`).
  - **Local benchmark note:** Measured `82.8–84.4` across two local runs on `Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` (`84.4` with the exact shipped `v1.3.7` `PREP=1` recipe keys on a release-candidate build; `82.8` on an earlier pre-release run with `PREP=1` and minor env-key differences; local runs only, not an official published benchmark score).
  - **Busy-machine fallback:** Full `270,336` context at `16,384`-wide prefill ran in two runs with `~109,300 MiB` free at start, lowest free `17,531 MiB`, and refused cleanly at Step-5 KV sizing at `105,252 MiB` free. On a busier 128 GB UMA host, use `--max-seq-len 65536 --kv-pool-tokens 65536 --max-prefill-tokens 8192` with `ATLAS_QWEN4_PREFILL_WIDE=8192` (tested once with `~104,100 MiB` free at start, `8` slots, lowest free `16,882 MiB`; cold prefill cost in that one run was `-2.2%` at `8K` and `-5.3%` at `32K`; with less free memory the server may refuse to start).
  - **Images:** Image requests are refused above `262,144` context (static YaRN at `270,336` is text-only). Images were tested at `65,536` context with the busy-machine setting above (`--max-seq-len 65536 --kv-pool-tokens 65536 --max-prefill-tokens 8192` + `ATLAS_QWEN4_PREFILL_WIDE=8192`) and were not tested between `65,536` and `262,144`.
- **Known Limitations:**
  - The Qwen4-35B QTIP 4bpw and 5bpw recipes read prompts with 4-bit weights and are less accurate at it: test loss `1.376` on short texts and `0.70` at 32K, against about `1.32` and `0.62` for the QTIP recipe fixed here.
  - With the default speed settings, repeating a question at temperature `0` can give different text. In our one test the reasoning text differed and the final answer was the same.
  - Answers of overlapping requests can depend on when the other request arrives.
  - `flux-qwen38-flash-next-v133.env` and built-in `qwen3.8-flash-next-v133-local.yaml` still differ on the 8 keys noted under `v1.3.6`.

---

## [v1.3.6] — 2026-12-23 (Qwen4/Qwen3.8 Correctness, Accuracy & Determinism Fixes)

> **Who is affected in `v1.3.5`:**
> - **Default `flux-autodetect` single-request `T > 0` INT8 LM-head bypass (Bug #7, `v1.3.5` checked; older versions not checked):** Affects normal `flux-autodetect` setups for `Qwen4-35B-A3B` NVFP4 and `Qwen3.8-Flash-Next` (plus `flux-gb10-ultra-prefill.env` and `flux-nextgen-max-prefill-decode.env`) when serving one request at a time (`C=1`) at temperature above `0` (`T=0` is unaffected). Effect: some answer tokens (`k >= 4` speculative verify steps) were picked with the 4-bit output layer instead of the 8.5-bit INT8 Block-32 output layer, and the same seed could give different answers when `ATLAS_HISTORY_DRAFTS=1` shifted draft width across `k = 3/4` (shown live on `Qwen4-35B-A3B` NVFP4 only, single user, `T=0.7`, 5 prompts; `Qwen3.8-Flash-Next` and the two `.env` recipes by code inspection only).
> - **Opt-in cold-start FP8 weight-cache race (`ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE=1`, off by default, `v0.9.12`–`v1.3.5`):** The first request after a cold server start can read an incompletely converted FP8 weight cache entry, shifting first-request scores/text and in one test collapsing an entire response to repeated `"!"` tokens (tested on a local build made from git tag `v1.3.5`, not a downloaded release artifact; older versions by code inspection only).
> - **Opt-in stale logits with 1-bit LM-head refinement (`ATLAS_QWEN4_LMHEAD_1BIT_REFINE=1`, off by default, `v1.3.4`–`v1.3.5`):** Observed only on requests with `logprobs=true`, where reading full logits after thinking closes can corrupt text and break OpenAI tool-call emission (`v1.3.5` reproduced on a local source build; `v1.3.4` by code inspection only).
> - **Workarounds until upgrading (`v1.3.5`):** For Bug #7, set `ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16` (tested on `Qwen4-35B-A3B` only; retains ~970 MiB BF16 LM-head weights; ~5% slower on the single prompt with identical text; no claim about answer quality). For the two opt-in switches, set `ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE=0` and/or `ATLAS_QWEN4_LMHEAD_1BIT_REFINE=0` (throughput cost on `v1.3.5` has not been measured).

- **Fixed — `C=1` `T>0` INT8 Block-32 LM-Head Bypass (Bug #7, `crates/spark-model/src/model/impl_a3.rs`, `verify_d.rs`):**
  - Includes `lm_head_int8_block32.is_some()` in `use_target_high_precision_lm_head()` so `C=1` `T>0` speculative verify steps (`k >= 4`) stay on the 8.5-bit INT8 Block-32 LM head without requiring `ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16` (preserving the ~970 MiB BF16 LM-head reclaim). Verified live on `Qwen4-35B-A3B` NVFP4 under shipped `flux-autodetect` settings without `bf16` mode (`5/5` prompts repeated `3/3` bit-identically across all `25` `k = 3/4` crossings, `coalesced_lm_head=false`, `lm_head_bf16_mib=970` reclaimed); `Qwen3.8-Flash-Next` verified by code inspection and unit test only.
- **Fixed — Cold FP8 Weight-Cache Synchronization (Bug #1, `crates/spark-model/src/layers/qwen4_fast_proj.rs`):**
  - Synchronizes the cold conversion stream before publishing a cached FP8 weight entry. Verified across `60/60` clean cold boots on `Qwen4-35B-A3B` (`40/40` `NVFP4-Hybrid` + `20/20` `5bpw-bf16dense`) vs `8/8` (`5bpw`) and `6/8` (`Hybrid`) cold-boot failures on the local `v1.3.5` source-tag build.
- **Fixed — 1-Bit & Fused-Argmax LM-Head Logits Safety (Bug #4 / #4B, `crates/spark-model/`, `crates/spark-server/`):**
  - Makes scheduler 1-bit/fused-argmax permission one-shot and fail-closed, and rejects reads from an unpopulated logits buffer (`buffers_logits_valid`). On `Qwen4-35B-A3B` with `logprobs=true` and tool calls, `1BIT_REFINE=1` and `1BIT_REFINE=0` now produce matching text/scores and emit all tool calls cleanly.
- **Fixed — Thinking-Budget Cutoff Consistency (Bug #5, `crates/spark-server/src/scheduler/`):**
  - Unifies thinking-budget closure and answer-runway enforcement across `emit_step` and all decode / speculative acceptance paths so plain and DFlash decoding agree on thinking-budget cutoff.
- **Fixed — Qwen4 Prefill Scratch & Auto-Profile Determinism (Bug #3 & `auto_profile`):**
  - Invalidates shared `expert_up_out` MXFP8/W4A4 scratch flags across all Qwen4 MoE prefill writers and stops auto-injecting non-deterministic `ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM=1`.
- **Fixed — `Qwen3.8-27B` `ATLAS_W4A4_DECODE_SK3` Load-Time Route Locking, Startup Refusal & Recipe Default (Bug #6):**
  - Resolves and preallocates each dense FFN layer's W4A4 split-K=3 decode route once at model load time with fail-closed scratch checks so single requests no longer flip between W4A16 and W4A4 after a concurrent batch.
  - Refuses `ATLAS_W4A4_DECODE_SK3=1` / `FLUX_W4A4_DECODE_SK3=1` before weight loading (and on `/switch`) when effective `max_batch_size > 1`, when single-verify width exceeds `16` rows (`gamma + 1 > 16`), or when `ATLAS_DETERMINISTIC_BATCH=1` (above `16` rows the W4A4 SK3 kernel cannot run and the engine would change precision mid-answer).
  - Defaults `ATLAS_W4A4_DECODE_SK3=0` in both active `flux-qwen38-27b-dflash2.env` copies (leaving historical `flux-qwen38-27b-dflash2-v133.env` untouched) to preserve W4A16 single-request text and speed (`37.4` vs `32.1 tok/s` on the 256-token probe).
- **Fixed — Launcher Modes (`qtip-dspark16`, `ultra-prefill`, Unknown Modes), Missing QTIP Sidecar Refusal & `.env` Recipe Sync:**
  - `--mode qtip-dspark16` now loads `flux-qwen4-35b-qtip-dspark16.env` key-by-key and pairs `DSpark16` without silently falling back to `DFlash2`; unknown or unloadable `--mode` / `FLUX_MODE` values now exit with a clear error listing valid modes.
  - `--mode ultra-prefill`: On DGX Spark (GB10) nothing changes. On other hardware `--mode ultra-prefill` now loads its documented recipe, with 4-bit prefill settings, instead of silently using `auto`; not started live.
  - Missing QTIP MoE sidecar files (`ATLAS_QWEN4_QTIP_MOE_DIR` / `FLUX_QWEN4_QTIP_MOE_DIR`) are refused with an actionable message before weight loading (including `/switch`).
  - Synced broken `.env` recipes and mirrors with a general precondition test across all `recipes/*.env` and `repro-kit/recipes/*.env` files (including the 8 cluster/hardware overlays layered on `flux-nextgen-max-prefill-decode.env`):
    - **Started live (`T=0` request on `Qwen4-35B-A3B-QTIP-5bpw`):** `flux-qwen4-35b-qtip-bf16dense.env` (synced `ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8=0` and `ATLAS_QWEN4_PREFILL_MHC_GATEPRE=0`).
    - **Checked by rules only (not started live):** `flux-qwen4-35b-qtip-dspark16.env` (synced to built-in YAML; missing-sidecar refusal verified live; 3.25-bpw sidecar not present on test host) and `flux-qwen38-flash-next-mtp-nvfp4kv.env` (synced to built-in YAML with `ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE_RESERVE_GB=6` retained).
  - Non-breaking precondition alignment (checked by rules only, not started live): `flux-qwen38-flash-next-v133.env` (not broken at startup) sets `ATLAS_QWEN4_PREFILL_MHC_GATEPRE=0` (no effect on output).
    - Note: `flux-qwen38-flash-next-v133.env` and the built-in `qwen3.8-flash-next-v133-local.yaml` remain different setups (8 keys differ: `ATLAS_QWEN4_PREFILL_MHC_GATEPRE`, `ATLAS_QWEN4_PREFILL_ATTN_FLASH`, `ATLAS_QWEN4_PREFILL_MOE_SLOT_BF16_FUSED`, `ATLAS_QWEN4_PREFILL_MOE_SLOT_MXFP8`, `ATLAS_QWEN4_PREFILL_MOE_W4A4`, `ATLAS_QWEN4_PREFILL_MOE_W4A4_DIRECT_ACCUM`, `ATLAS_QWEN4_PREFILL_MOE_W4A4_PROTECT_LAYERS`, `ATLAS_QWEN4_PREFILL_SHARED_W4A4`); unifying them requires an explicit future decision.
- **Added — `Qwen4-35B-A3B` Same-Weights Built-In & `.env` Recipe (`qwen4/qwen4-35b-a3b-same-weights-int8-dspark16-local`, `flux-qwen4-35b-same-weights-int8-dspark16.env`):**
  - Serves `Qwen4-35B-A3B-NVFP4-Hybrid` using the same weights on a single server for both prompt-logprob scoring and answers (BF16 dense spine, 8.50-bpw INT8 Block-32 LM head, exact W4A16 decode MoE, Q4-DSpark-16 drafter, scaled FP16 GDN state for overlapping requests `C >= 2`, strict `12,288 MiB` floor). Slower than the `v1.3.3` QTIP-split configuration in exchange for same-weights scoring and decode.
- **Wave 7 Hardening, Lossless tANS/Dyadic GEMV, Pre-Bug-1 Wave 8 Kernels & CUDA Test Serialization:**
  - Lands Wave 7 `dsv41` server/core/formal hardening, linked-shard and bounded `FLXP01` verification, TUI quit-test isolation, lossless `tANS-BF16`/dyadic GEMV kernels, `W8-1` interior NVFP4, `W8-2`/`W8-4` Voronoi LM-head refine + Kraken `K37–K39` / `PTX-EQ-7..14` contracts, QTIP `kwid*40` stage-1 parity, `ssm_deinterleaved` `pre_expert_norm` bounds guards, and serialized live-CUDA default-stream unit test guards (`CudaDefaultStreamTestGuard`).
- **Known Remaining Issues:**
  - Answers of overlapping requests can depend on when the other request arrives.
  - `flux-qwen38-flash-next-v133.env` and built-in `qwen3.8-flash-next-v133-local.yaml` differ on the 8 keys noted above.

---

## [v1.3.5] — 2026-12-13 (Frontier `sm_121a` Kernels, T-Slab Fast Boot, Auto-Profile, `spark doctor`/`bench`, `C>1` Vision, & Layer-Skip Self-Verify)

- Tagged release (`ac269b50a`; `Cargo.toml` remained at `1.3.4`): adds Blackwell `sm_121a` frontier kernels (grouped TC Bennett MoE, TMA L2 prefetch, DictMoE, QTIP 4/4.5/5-bpw MoE, DFloat4+CSF), zero-transpose NVFP4 T-slab fast-boot loader, zero-config auto-profile defaults, `spark doctor`/`bench` CLI, `C>1` serialized vision (#37), Marconi block-aligned fast continuation (#36), and live lossless layer-skip self-verify.

---

## [v1.3.4] — 2026-12-13 (Zero-Config Auto-Profile, `spark doctor`/`bench`, `C>1` Vision, Filtered Stochastic Verify, Frontier `sm_121a` Kernels, & Merged `#1` SparkModelBench Results)

- **Zero-Config Blackwell/`Qwen4` Auto-Profile (`ATLAS_AUTO_PROFILE`):**
  - Enabled `ATLAS_AUTO_PROFILE` by default for bare `spark serve <model>` launches on Blackwell hosts, automatically selecting tuned runtime defaults while never overriding explicit user or recipe environment variables (`ATLAS_AUTO_PROFILE=0` disables).
- **Native `spark doctor` & `spark bench` CLI Subcommands:**
  - Added `spark doctor` for pre-flight hardware, driver, memory, and checkpoint readiness diagnostics and `spark bench` for built-in throughput and latency benchmarking directly from the server binary.
- **Block-Aligned Marconi Fast Continuation (PR #36) & `C>1` Vision Serving (PR #37):**
  - Kept Marconi fast prefix continuation engaged on block-aligned snapshots (#36).
  - Added `C>1` multimodal drain-and-serialize request handling with configurable `ATLAS_VISION_MAX_SLOTS` (#37) so concurrent vision + text workloads share slots cleanly without starving decode.
- **Filtered Stochastic Speculative Verification:**
  - Extended lossless Leviathan speculative coupling to support filtered stochastic sampling (`top_k`, `top_p`, and `min_p` with `temperature > 0`).
- **Frontier Blackwell `sm_121a` Kernels, `QTIP-3p4bpw-WF`, & Cluster Planner:**
  - Added Tensor-Core Bennett-LUT `M<=16` dense (`6.99×`) and grouped MoE GEMM kernels, CUDA-graph-safe async side-stream TMA L2 expert prefetch, sub-2-bit `DictMoE` (`1.95 bpw`), and lossless layer-skip self-verify (`0.0000` KL).
  - Added the `Qwen3.8-Flash-Next-QTIP-3p4bpw-WF` (`3.396 bpw`, `55.98 GB`) water-filling quantization profile and a `TP`/`EP`/`PP` + Disaggregated Prefill/Decode (`PD`) cluster planner.
- **SparkModelBench `tp1-128gb` `#1` Results & Zero-Flag Recipes (`crates/spark-server/src/recipe/builtin/`, `recipes/`, `repro-kit/flux-autodetect`):**
  - Merged **`#1` on `Qwen4-35B-A3B`** (`qwen4-35b-a3b-theapathy-flux-v133`, score **`97.5`**, PR #73) and **`#1` on `Qwen3.8-27B`** (`qwen38-27b-theapathy-flux-v133`, score **`91.3`**, PR #77) on `1× NVIDIA DGX Spark (GB10)`.
  - Promoted zero-flag built-in serving recipes for `Qwen3.8-27B` ([`qwen3.8-27b-dflash2-v133-local.yaml`](crates/spark-server/src/recipe/builtin/qwen3.8-27b-dflash2-v133-local.yaml), [`flux-qwen38-27b-dflash2-v133.env`](recipes/flux-qwen38-27b-dflash2-v133.env)) and `Qwen3.8-Flash-Next` ([`qwen3.8-flash-next-v133-local.yaml`](crates/spark-server/src/recipe/builtin/qwen3.8-flash-next-v133-local.yaml), [`flux-qwen38-flash-next-v133.env`](recipes/flux-qwen38-flash-next-v133.env)) with `flux-autodetect` mode wiring and automated mirror-parity tests.
- **`Qwen3.8-27B` Logprobs-Only FP8 Calibration & Dense QTIP FFN Sidecar (`crates/spark-model/src/layers/dense_ffn/qtip_sidecar.rs`, `kernels/gb10/qwen3.8-27b/nvfp4/qwen38_27b_dense_qtip_ffn.cu`):**
  - Added **`ATLAS_TENSOR_FP8_LOGPROBS_ONLY=1`**, keeping BF16 precision on `echo` / logprob scoring passes while retaining full FP8 tensor throughput on generation prefill. Live GB10 validation on `Qwen3.8-27B` improved fidelity NLL from `1.37325 / 0.63891` (`0.95819` overall) to **`1.36119 / 0.62748` (`0.94649` overall)** with `0` non-finite outputs across `55,671` tokens and zero cold-prefill regression (`1,986 / 1,781 / 1,549 / 1,210 tok/s`).
  - Added `ATLAS_DENSE_FFN_QTIP_DIR` support with an `sm_121a` dense Hadamard-64 QTIP FFN kernel (`qwen38_27b_dense_qtip_ffn.cu`) and validated binary sidecar header/loader (`qtip_sidecar.rs`).
- **Full `Qwen3.8-Flash-Next` (`48L, H=2560, I=640, E=512, top_k=10`) Tiered 1-Bit/BF16 LM-Head & QTIP MoE Support:**
  - Added `H=2560` tiered 1-bit/BF16 LM-head CUDA kernel and runtime ([`qwen4_lm_head_1bit.cu`](kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_lm_head_1bit.cu), `qwen4_lm_head_1bit.rs`) with 64-layer skip-mask support (`QTIP_MAX_LAYERS = 64`).
  - Added `Qwen3.8-Flash-Next` QTIP MoE CUDA kernel ([`qwen4_qtip_moe.cu`](kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4_qtip_moe.cu), `sm_121a` AOT-verified) and generalized `QtipMoeGeometry`, `qtip_backend.rs`, and `qtip_moe.rs` to serve both 40-layer `Qwen4-35B-A3B` (2048-byte header) and 48-layer `Qwen3.8-Flash-Next` (2240-byte header) cleanly.
- **Unified Mixed-Bit Trellis & KL Bit-Budget Allocator (`crates/atlas-quant/src/{trellis.rs,bit_budget.rs}`):**
  - Implemented unified `k2` / `k3` / `k4` Hadamard-64 trellis quantization (`TrellisTileConfig`, `quantize_matrix_trellis`, `dequantize_matrix_trellis`) and a greedy marginal-KL-per-byte bit-budget allocator (`allocate_layer_bits`) for mixed-precision MoE/dense sidecars.
- **Host-RAM KV Spill Tier (`crates/spark-storage/src/host_ram.rs`, `ATLAS_KV_HOST_TIER_GB`):**
  - Added `HostRamSwapBackend` and `TieredSwapBackend` (hot pinned host RAM tier spilling cold KV blocks to NVMe) wired to `ATLAS_KV_HOST_TIER_GB` for high-concurrency and long-context prefix reuse.
- **FP8 TP All-Reduce Wire Transport (`ATLAS_TP_FP8_WIRE=1`, `kernels/gb10/common/fp8_wire_allreduce.cu`, `crates/spark-comm/src/fp8_wire.rs`):**
  - Added optional E4M3 FP8 activation compression (`fp8_wire_pack_bf16_to_e4m3`, `fp8_wire_unpack_e4m3_to_bf16`) on the NCCL tensor-parallel all-reduce path to halve inter-GPU activation wire traffic on multi-node PCIe / RoCE links.
- **Native `flux-bench card` & Automated CI Pin Sync (`repro-kit/flux-bench`, `repro-kit/scripts/sync_ci_pins.py`):**
  - Added `flux-bench card` rendering ANSI terminal summaries and shareable PNG benchmark cards directly from `lil-bench` and SparkModelBench v2 (`lanes`) JSON outputs.
  - Added `repro-kit/scripts/sync_ci_pins.py --check/--write` to verify and synchronize all 16 chained source-authority SHA-256 contract pins in one command.

---

## [v1.3.0] — 2026-12-06 (`Weaver` `M<=16` `DFlash2` Tree Speculation, `D4S4` `2.125 bpw` PLE Compression, CUDA VMM `SparseGpuBuffer` KV Pool, Typed Kernel Codegen + `Slang` / `Metal 4`, `BlockAttnRes`, & Zero-Decode `/v1/decisions` + `Pi` Extension)

- **`DFlash2` + `Weaver` Dynamic Multi-Branch Tree Speculation (`GDN_MAX_TREE_SIZE = 16`, `crates/spark-model/src/layers/dflash_head/weaver_tree.rs`):**
  - Added `WeaverTreeShape` & `WeaverTreeBuilder` expanding `[block_steps, top_k]` `DFlash2` candidates best-first into pruned `<= 16`-node token trees (`prune_sigma = 1.5`, DFS pre-order preserving flat-chain prefix, `u16` & `[N, N]` causal/transitive ancestor masks, `DDTree` payload bridge), with lossless `TargetVerification::{Greedy, GumbelMax}` (`logprob + T·Gumbel` keyed on `(seed, path_hash, token)`) and opt-in runtime gate `FLUX_DFLASH_WEAVER_TREE=1` (`ATLAS_DFLASH_TREE_BUDGET=1..16`).
- **`D4S4` (`2.125 bpw` 4D `D4` Checkerboard Lattice + `WHT64`) & `NVFP4` Resident PLE Compression (`repack_qwen4_ple_d4s4.py`, `qwen4_ple/d4s4.rs`, `qwen4_ple_d4s4.cu`):**
  - Compresses `Qwen4-35B-A3B`'s `19.1 GiB` FP8 PLE n-gram table by **`3.76×` (`7.53×` vs BF16) down to `5.07 GiB` resident** (`256` lowest-energy `D4` integer 4-vectors + per-64-column `E4M3` scale + per-tensor `F32` global + integer `WHT64`), with bit-exact golden SHA-256 decode parity across Python, Rust, and the `sm_121a` warp-butterfly `qwen4_ple_d4s4_gather_bf16` CUDA kernel (`flux repack-qwen4-ple`).
- **Virtual-Memory `SparseGpuBuffer` & CUDA Driver VMM On-Demand KV Pool (`spark-runtime/src/sparse_buffer.rs`, `cuda_backend/vmm_sparse.rs`, `factory/kv_pool.rs`):**
  - Reserves contiguous virtual GPU address space (`cuMemAddressReserve`) up front so CUDA-graph device pointers never move, while mapping physical `2 MiB`+ `CUmemGenericAllocationHandle` slabs on demand (`map_until` / `trim_to`, atomic OOM rollback, RAII `Drop`), wired via `FLUX_KV_VMM_SPARSE=1|<N>M` (`KV_VMM_SPARSE_PLAN`).
- **Compile-Time Typed Kernel Signatures, `Slang` (`Vulkan` SPIR-V & `WebGPU` WGSL) Targets, & `Metal 4` Sparse Residency (`crates/atlas-kernels/`, `kernels/slang/common/`, `metal_backend/sparse_residency.rs`):**
  - Extracts `731` CUDA, `30+` Metal, and `4` Slang kernel parameter lists into compile-time `KernelSignature` registries (`validate_launch_args` catching arity and pointer-vs-scalar mismatches), adds `slang-vulkan` (`spirv_1_6`) / `slang-webgpu` (`wgsl`) targets + `.slang` compute shaders (`rms_norm`, `rope_apply`, `swiglu`, `gemv_q8`), and adds `MetalSparsePageTracker`, `ResidencySetPlan`, and `ThermalThrottlePolicy` / `ThermalGuard`.
- **Moonshot / Uzu-Inspired Block Attention Residuals (`AttnRes`, `atlas-core/src/config/attn_res.rs`, `spark-model/src/layers/attn_res.rs`, `attn_res_gate.cu`):**
  - Implements `BlockAttnResConfig`, `AttnResHistory` (`ATTN_RES_MAX_SOURCES = 16`), depth-wise RMSNorm + `scaled_query` softmax residual read, and low-rank `MessageGates` (`SharedAcrossGates` / `PerGate`) with zero-spill `sm_121a` `atlas_attn_res_{read,message_gate}_{bf16,f32}` kernels (`< 2.2e-6` FP32 / `< 3.8e-3` BF16 error vs FP64 oracle).
- **Zero-Decode Single-Pass `/v1/decisions` (`/v1/systemone`) API & `@theapathy/flux-pi-extension` (`crates/spark-server/src/decisions/`, `clients/flux-pi-extension/`):**
  - Serves TypeSafe System One multi-question calibrated rubrics (`choice` `1..255`, `noul` binary probability, `score` `2..10` expected level + Shannon certainty + legend) in a single prefill forward pass (`output_tokens: 0`), plus a turnkey TypeScript `pi` / `ohmypi` provider plugin (`clients/flux-pi-extension/`).

---

## [v1.2.9] — 2026-12-05 (`Qwen4-35B-A3B-NVFP4-Hybrid` `85.35%` `GPQA-Diamond` Accuracy Recipe, Natural `TP=1..8` / `TP=6` KV Pool Scaling, & `6x/8x-spark` Cluster Profiles)

- **`GPQA-Diamond` Surges `78.28% → 85.35%` (`+7.07 pp`, `169 / 198`) via `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` + `FLUX_MODE=accuracy` (`GB10`, `BF16` KV, `C=32` `Native-MTP`, `0` errors / `0` truncations / `0` `hit_max_tokens`):**
  - **Domain Breakdown (`198` graduate science items, Wilson 95% CI `79.76%–89.60%`):** **`Physics` `95.35%`** (`82 / 86`, `+5.82 pp`), **`Chemistry` `79.57%`** (`74 / 93`, `+8.60 pp`), **`Biology` `68.42%`** (`13 / 19`, `+5.26 pp`).
  - **GSM8K (`1,319` items):** **`97.27%`** (`1,283 / 1,319` at `T=0`) and **`96.21%`** (`1,269 / 1,319` single-sample at `T=1.0, top_p=0.95, top_k=20`, `0` errors / `0` truncations), alongside **`MMLU-Pro` `81.40%`** (`814 / 1,000`) and **`Estonia 136.6K` `5/5 PASS`** (`100.0%`).
  - **Reproducible `FLUX_MODE=accuracy` & `flux-qwen4-35b-accuracy.env` Recipe:** Retains the exact 16-bit `BF16` target `lm_head` (`ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16`, `ATLAS_LM_HEAD_INT8_BLOCK32=0`) while drafters keep `NVFP4`, disables online 4-bit re-quantization of `MXFP8` GDN/QSA/router/indexer/mHC projections (`ATLAS_QWEN4_FAST_PROJ_NVFP4=0`, `ATLAS_QWEN4_PREFILL_ROUTER_W4A4=0`, `ATLAS_QWEN4_PREFILL_QSA_IQ_W4A4=0`, `ATLAS_QWEN4_PREFILL_MOE_W4A4=0`), enables `FLUX_THINK_NUDGE=on`, ranks `-Hybrid`/`-QAD` checkpoints first in `flux-autodetect`, and adds `lil-bench accuracy --accuracy-sampling` (`T=1.0, top_p=0.95, top_k=20`).
- **Natural Physics-Based KV Cache Pool Scaling Across `TP=1..8` & `PP=1..8` (Including `6x-spark` `TP=6` / `PP=6` and `8x-spark`):**
  - Added `calculate_uma_kv_budget()` + `_EXTENDED_KV_POOL_TIERS` (up to `64M` tokens) in `repro-kit/flux-autodetect`, modeling resident `PLE` (`19.1 GiB`) separately from sharded decoder/MoE weights so KV pools scale smoothly with `MemAvailable` and topology: `1×` Spark `Qwen4-35B` scales naturally to **`768K–2.10M` `BF16`** (`1.57M–4.19M` `NVFP4`), `6x-spark` (`PP=6` on 48-layer Qwen / `TP=6+EP=6` on 384-expert `DeepSeek-V4.1`) unlocks **`16.78M` `BF16` / `33.55M` `NVFP4`** (and `524K–1.57M` MLA KV), and `8x-spark` scales up to **`25.17M` `BF16` / `41.94M` `NVFP4`**.
  - Uncapped shared KV pool allocation past `C × max_seq_len` when `FLUX_KV_POOL_UNCAPPED=1` is active (with safe post-load budget auto-clamping above the `16 GiB` GB10 UMA floor in `build.rs`, `preflight.rs`, and `fit_estimate.rs`), and lifted `Qwen4` distributed concurrency/kernel topology gates from `1..=4` to **`1..=8` ranks** (`TP=1, 2, 4, 6, 8` and `PP=2..8`).

---

## [v1.2.8] — 2026-12-05 (`Qwen4-35B-A3B` Full-Split Accuracy & `Estonia 136.6K` Certification, `C=32` Speedrun Auto-Sizing, `FLUX_KV_ADMIT_WATERMARK` Bridge, & Refreshed Cards)

- **Live-Certified Full-Split Greedy `T=0` Accuracy & `Estonia 136.6K` Speedrun (`Qwen4-35B-A3B-NVFP4`, `GB10`, `BF16` KV, `2,522` evaluations, `2,678,787` tokens, `0` truncations / `0` errors / `0` panics):**
  - **GSM8K (`1,319` items, `C=32` `Native-MTP`):** **`97.27%`** (`1,283 / 1,319`, Wilson 95% CI `96.24%–98.02%`, `653.0 tok/s` wall-clock in `9m 02.4s`).
  - **MMLU-Pro (`1,000` stratified 10-option items, `C=32` `Native-MTP`):** **`81.40%`** (`814 / 1,000`, CI `78.87%–83.69%`; `math` **`93.8%`**, `biology` **`93.3%`**, `CS` **`91.2%`**, `physics` **`89.8%`**, `business` **`89.4%`**).
  - **GPQA-Diamond (`198` graduate science items, `C=32` `Native-MTP`, `FLUX_THINK_NUDGE=on`):** **`78.28%`** (`155 / 198`, CI `72.03%–83.46%`; `Physics` **`89.5%`** [`77/86`], `Chemistry` **`71.0%`**, `Biology` **`63.2%`**).
  - **Estonia `136.6K` (`5` runs, `136,554` prompt tokens, `Latvia` decoy, `C=1` `DFlash2`):** **`5/5 PASS (100.0%)`**, `0` decoys, **`12,165 tok/s`** cold prefill (`11.23 s` scout / `10.99 s` avg TTFT) and **`101.8 tok/s`** per-request decode (`100.4` agg, `36.2 s` avg E2E).
- **High-Concurrency Speedrun, Admission Watermark & Telemetry Fixes:**
  - Auto-sized `qwen4-35b-a3b` `NVFP4` at `C=17..32` (`FLUX_MAX_SEQ_LEN=65536`, `FLUX_KV_POOL_TOKENS=786432`, `ATLAS_KV_ADMIT_WATERMARK=12288`) instead of clamping `max_seq_len` to `8,192`.
  - Bridged `FLUX_KV_ADMIT_WATERMARK` into `ATLAS_KV_ADMIT_WATERMARK` in both `repro-kit/flux-autodetect` and `crates/spark-server/src/scheduler/admission.rs` (`parse_admit_watermark_values`).
  - Added `lil-bench accuracy --speedrun` (`run-lil-bench.sh speedrun`) with pool-aware `C=32` auto-probing, per-profile `8K/12K/32K` caps, queue-safe `--completion-stats-request-timeout 0`, and `lil-bench card` accuracy certification SVG/Markdown tables.
  - Deduplicated high-QPS `SAMPLER_DEVICE_TOPK` (`reason=greedy`) and identical `Thinking enabled, budget=` `INFO` logs (`device_topk_route.rs`, `prefill_{a,b}_step.rs`), cleared the `loop_adapter` `unused_imports` warning (`ops_structural.rs`), refreshed `assets/qwen4-35b-gb10-{hero.png,benchmarks.svg}`, and bumped workspace/container metadata to `1.2.8`.

---

## [v1.2.7] — 2026-12-05 (Coalesced `cuMemcpyBatchAsync_v2` Fast Boot, Pure 16-Bit `BF16` Speculative Verify, Batched `C=16` `DFlash2`, `LoopCD` `Qwen4-35B-A3B`)

- **Live-Certified `Qwen4-35B-A3B` on `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`, 128 GiB LPDDR5X @ 273 GB/s, `flux-engine:v1.2.7-gb10`, `lil-bench v0.7.9`):**
  - **Coalesced `cuMemcpyBatchAsync_v2` Fast Boot (`crates/spark-runtime/src/fast_weights/`):**
    - Collapsed ~61k–64k per-tensor `cuMemcpyHtoDAsync` calls into `coalesce_contiguous_copies` + batched `GpuBackend::copy_h2d_pinned_batch_async` (`cuMemcpyBatchAsync_v2` / constant-stride `cudaMemcpy2DAsync`), gated `AllocAheadPool` behind opt-in `ATLAS_FAST_LOAD_ALLOC_AHEAD=1` (eliminating GB10 UMA `mmap_lock` contention and fixing the `alloc_ahead_delivers_in_order_and_releases_unconsumed` CI thread-start race), and restored the 36-slot zero-copy ring (`ZERO_COPY_ROUTED_RING_SLOTS`).
    - All 7 `NVFP4` shards (`42.49 GB`, `124,417` tensors) load inside `fast_weights` in **`5.35 s`** (`Shards 1–3` with `124,288` tensors in **`2.20 s`**); total `spark` boot **`12.04–12.18 s`** (**`12.55 s`** E2E, `39.7 GiB` `MemAvailable`, warm **`12.29 s`**). `FP8` boot improved **`16.60 s → 15.71 s`** (`16.38 s` E2E).
  - **Pure 16-Bit `BF16` Speculative Verify Arms (`FLUX_PRECISION=bf16`, `C=1`, `TP=EP=PP=1`):**
    - Wired `GDN_BF16` (`qkvz` + `out_proj`), `ATTN_BF16` (`q, k, v, o`), `ROUTER_BF16`, and `SHARED_BF16` (where resident) for `K=5` `Native-MTP` and `K<=16` `DFlash2` target verification while keeping `mtp.*` draft layer #40 on `NVFP4`, and enabled `QWEN4_{GDN,ATTN,ROUTER}_BF16` + `TARGET_LMHEAD_MODE=bf16` in `repro-kit/flux-autodetect`.
    - **Cold Prefill (`4K → 64K`):** **`5,982`** (`4K`) · **`6,190`** (`8K`) · **`6,334`** (`16K`, `2.56 s` TTFT) · **`6,276`** (`32K`) · **`6,142 tok/s`** (`64K`).
    - **Sustained Decode (`0..64K`, `Native-MTP`) & `--coding-peak`:** **`53.8–63.4 tok/s`** sustained (`0..64K` mean **`60.1 tok/s`**, `loop_detected=False`) and **`70.5` mean / `70.6` median / `72.5` max tok/s** `--coding-peak` — cleanly ordered **`BF16 < FP8 < NVFP4`** across both tables (`1.89×–1.98×` to `FP8`, `2.00×–2.12×` to `NVFP4`). `16K` needle PASS (`6.47 s` E2E; `NVFP4` `3.11 s` E2E).
  - **Batched Multi-Concurrency `DFlash2` (`C=1..16`, `Qwen4-35B-A3B-NVFP4`, `gamma=7`):**
    - Extended `C>=2` `DFlash2` UMA guards (`QWEN4_FP8_WEIGHT_CACHE_FLOOR_MARGIN_MIB` + `SSM_DECODE_RING="0"`) to `qwen4-35b-a3b` in `repro-kit/flux-autodetect`:
      - `ctx=0`: `C=1` `61.4` · `C=2` **`151.3`** · `C=4` **`212.5`** · `C=8` **`325.4`** · **`C=16` `523.9 tok/s`** (`279.9 steps/s`).
      - `ctx=8192`: `C=1` `52.2` · `C=2` **`124.2`** · `C=4` **`197.0`** · `C=8` **`281.5`** · **`C=16` `421.3 tok/s`** (`197.6 steps/s`), alongside `C=32` `Native-MTP` **`756.5 tok/s`**.
  - **`LoopCD` / `--loop-adapter` Generalization (`40`-Layer `Qwen4-35B-A3B` & `48`-Layer `Qwen3.8-Flash-Next`):**
    - Generalized `flux-autodetect` `loop_layer_scale` to compute scale from `model_info["num_hidden_layers"]` and adapter `ckpt_final.json` (`core_end - core_start` / `num_passes`) with `40`-layer `Qwen4-35B-A3B` unit & launch-plan tests.
  - **Full-Split Accuracy & `Estonia 136.6K` Speedrun Certification (`Qwen4-35B-A3B-NVFP4`, `T=0`, `BF16` KV, `2,522` items, `0` truncations / `0` errors):**
    - **GSM8K (`1,319` items, `C=32` `Native-MTP`):** **`97.27%`** (`1,283 / 1,319`, Wilson 95% CI `96.24%–98.02%`, `653.0 tok/s` wall-clock in `9m 02s`).
    - **MMLU-Pro (`1,000` stratified items, `C=32` `Native-MTP`):** **`81.40%`** (`814 / 1,000`, CI `78.87%–83.69%`; `math` `93.8%`, `biology` `93.3%`, `CS` `91.2%`, `physics` `89.8%`, `business` `89.4%`).
    - **GPQA-Diamond (`198` items, `C=32` `Native-MTP`, `FLUX_THINK_NUDGE=on`):** **`78.28%`** (`155 / 198`, CI `72.03%–83.46%`; `Physics` **`89.5%`** [`77/86`], `Chemistry` `71.0%`, `Biology` `63.2%`).
    - **Estonia `136.6K` (`5` runs, `136,554` prompt tokens, `C=1` `DFlash2`):** **`5/5 PASS (100.0%)`**, `0` decoys, **`12,165 tok/s`** cold prefill (`11.23 s` scout / `10.99 s` avg TTFT) and **`101.8 tok/s`** per-request decode (`100.4` agg, `36.2 s` avg E2E).
    - **High-Concurrency Speedrun & Watermark Fixes:** Auto-sized `qwen4-35b-a3b` `NVFP4` at `C=17..32` (`max_seq_len=65536`, `kv_pool_tokens=786432`, `admit_watermark=12288`), bridged `FLUX_KV_ADMIT_WATERMARK` in `repro-kit/flux-autodetect` and `scheduler::admission::resolve_admit_watermark`, added `lil-bench accuracy --speedrun` (`run-lil-bench.sh speedrun`) + `lil-bench card` accuracy certification tables, and deduplicated per-request `SAMPLER_DEVICE_TOPK` / `Thinking enabled` `INFO` logs.
- **Ops, Release & Housekeeping:**
  - Workspace version bumped to `1.2.7` (`Cargo.toml`, `Cargo.lock`, `docker/gb10/Dockerfile{,.offline}`), integrated Dependabot PR #20 (`anthropics/claude-code-action` `v1.0.292`), and updated `repro-kit/README.md`, `repro-kit/docker-compose.spark.yml`, `repro-kit/INDEPENDENT_OFFLINE_AUDIT.md`, `docs/GETTING_STARTED.md`, `README.md`, and `assets/qwen4-35b-gb10-{hero.png,benchmarks.svg}`.

---

## [v1.2.6] — 2026-12-04 (Qwen4-35B-A3B Tri-Precision Upper-Bound Prefill, 30-Layer GDN Warp Spec, Steady 12.2 s Boot & Release Hardening)

- **Live-Certified `Qwen4-35B-A3B` on `1× NVIDIA DGX Spark` (`GB10`, `sm_121a`, 128 GiB LPDDR5X @ 273 GB/s, `flux-engine:v1.2.6-gb10`, `lil-bench v0.7.9`):**
  - **Cold Prefill (`4K → 128K`):**
    - `NVFP4 + DFlash2`: **`12,744`** (`4K`) · **`14,903`** (`8K`) · **`15,821 tok/s`** (`16K`, `1.02 s` TTFT, `+431 tok/s` / `+2.8%` over `v1.2.5`) · **`14,969`** (`32K`) · **`14,093`** (`64K`) · **`12,371 tok/s`** (`128K`).
    - `NVFP4 + Native-MTP` / peak without resident `DFlash2`: **`13,409`** (`4K`) · **`15,265`** (`8K`) · **`16,069–16,425 tok/s`** (`16K`, `0.99–1.01 s` TTFT) · **`15,239`** (`32K`) · **`14,292`** (`64K`) · **`12,530–13,056 tok/s`** (`128K`). `16K` needle exact match PASS (`1.78 s`).
    - `FP8 + DFlash2`: **`10,335`** (`4K`) · **`11,417`** (`8K`) · **`12,008 tok/s`** (`16K`, `1.35 s` TTFT) · **`11,561`** (`32K`) · **`11,090 tok/s`** (`64K`).
    - `BF16` (`FLUX_PRECISION=bf16`): **`7,210`** (`4K`) · **`7,515`** (`8K`) · **`7,654 tok/s`** (`16K`, `2.12 s` TTFT) · **`7,568`** (`32K`) · **`7,360 tok/s`** (`64K`).
  - **Linear Tri-Precision Scaling (`BF16 → FP8 → NVFP4`, with genuine `BF16` LM-head `INT8_BLOCK32=0`):**

    | Precision (`FLUX_PRECISION`) | 16K Cold Prefill (`tok/s`) | vs `BF16` | `lil-bench --coding-peak` (5× 2K, mean / peak `tok/s`) | Sustained `0..64K/128K` Mean |
    |---|---:|---:|---:|---:|
    | `BF16` (`bf16`) | `7,654` (`2.12 s`) | `1.00×` | `95.5 / 97.9` | `80.9` (`0..64K`, MTP) |
    | `FP8` + `DFlash2` | `12,008` (`1.35 s`) | `1.57×` | `133.5 / 137.1–143.6` | `72.6` (`0..64K`) |
    | `NVFP4` + `DFlash2` / `NVFP4` | `15,821 / 16,069–16,425` (`1.02 / 0.99 s`) | `2.07×–2.15×` | `140.9 / 147.5–153.5` (`203.8` DFlash2 peak) | `77.4` (`0..128K`) |

  - **Steady Cold/Warm Boot (`50 ms` `/v1/models` poll):** **`12.22–12.23 s`** `spark` boot (`12.64–12.69 s` E2E, `39.1–39.7 GiB` `MemAvailable`) on `NVFP4` (eliminating the `v1.2.5` `21.84–22.88 s` warm-boot spike; all 3 boots steady at `12.22–12.38 s`), **`16.60 s`** (`17.23 s` E2E) on `FP8`, and **`18.98 s`** (`19.61 s` E2E) on `BF16`.
- **30-Layer GDN Prefill, Adaptive `DFlash2`, Loader & `BF16` Precision Advances:**
  - **GDN Stage-3 warp specialization (`kernels/gb10/common/qwen4_gdn_chunk_tc.cu`):** Consolidated `(I + M)^{-1}` block-recursive inversion onto warps `0..3` (`bar.sync 1, 128`, cutting hardware barriers `16 → 2`) while warps `4..15` overlap Step-7 `Q @ S_w` Tensor-Core MMAs, plus async `cp.async.ca` `gate`/`beta` prefetch behind Step 8 — `128` regs, `0 B` spills on `sm_121a`, delivering `+431 tok/s` (`+2.8%`) on `16K` `NVFP4 + DFlash2` prefill.
  - **Adaptive `DFlash2` `GammaDownshift` (`ATLAS_DFLASH2_ADAPTIVE_GAMMA`, default ON):** Added per-sequence `GammaDownshift` (`crates/spark-server/src/scheduler/dflash_gamma_downshift.rs`) to step flat single-sequence `DFlash2` down to `7` (`K=8`) or `5` (`K=6`) on sustained low acceptance and snap back to full `gamma` on full-block hits / recovery, lifting sustained filler (`77.40` vs `76.81 tok/s`) while preserving `--coding-peak`.
  - **Fast slabbed cold/warm boot (`crates/spark-runtime/src/fast_weights/`):** Added bounded 2-worker `AllocAheadPool` (`128`-req / `2 GiB` lookahead), 4-slot seed `allocate_pinned_ring_seed` overlapping `O_DIRECT` reads with pinned-ring growth, pooled CUDA events/vectors in `ZeroCopySubmitter`, `<=64 KiB` gap coalescing, zero-alloc `RoutedBackingLoad` for the `40 × 256` (`Qwen435b40x256`, `360`-group eager) routed-expert geometry (`18,119,393,280`-byte payload), and pipelined `quantize_to_nvfp4_with_max_buf` + `LayerFp8Scratch` (`crates/spark-model/src/weight_map/{quant_helpers,loaders_fp8,ssm_qwen35}.rs`).
  - **`BF16` tier honesty (`repro-kit/flux-autodetect`):** Under `FLUX_PRECISION=bf16`, `flux-autodetect` now sets `ATLAS_QWEN4_TARGET_LMHEAD_MODE=bf16` and disables the recipe-wide `ATLAS_LM_HEAD_INT8_BLOCK32` head across all speculation modes (previously pre-empting `BF16` with `INT8` at `108.8 / 118.1`, now cleanly ordered `95.5 / 97.9 < 133.5 < 140.9`). Explicit user overrides are kept; fully 16-bit GDN / attention / router / shared-expert decode arms remain limited to `C=1` with speculation off.
- **Release & Container Hardening:**
  - Fixed the `v1.2.5` multi-arch container release: the `SM120` job hit `cannot allocate memory` compiling `atlas-kernels` on a 16 GB GitHub runner, and the `GB10` job failed on a transient NVIDIA apt mirror `Packages.gz` sync. `.github/workflows/container-release.yml` adds a `16 GiB` runner swapfile and passes `CARGO_BUILD_JOBS=2` / `ATLAS_NVCC_JOBS=2`, and `docker/{gb10,sm120}/Dockerfile` wire both build-args plus `apt-get -o Acquire::Retries=5`.
  - `docker/sm120/Dockerfile` now matches `docker/gb10/Dockerfile`: `FLUX_ENGINE_VERSION=1.2.6` (was a stale `1.1.0`), documented CUDA `13.0.0` (PTX ISA 9.0) pin for Driver `580.x`, `/opt/flux/cache` seed directory, and a `10 s` `HEALTHCHECK` cadence. Dependabot PR #10 (`cuda:13.5.0` base images) is deliberately **not** applied (`cuda:13.5` refuses startup on R580 hosts).
  - `repro-kit/scripts/build_offline_airgapped.sh` derives the image tag and `FLUX_ENGINE_VERSION` from `Cargo.toml` (`flux-engine:v1.2.6-gb10-offline`), and `repro-kit/INDEPENDENT_OFFLINE_AUDIT.md` now covers `v1.2.6`, three digest-pinned base images, and the `audit_supply_chain_and_backdoors.py` gate.
  - Workspace version bumped to `1.2.6` (`Cargo.toml`, `Cargo.lock` workspace members, `docker/gb10/Dockerfile{,.offline}`, `docker/sm120/Dockerfile`); folded in PR #19 workflow bumps (`ci.yml`, `docs.yml`, `release.yml`, `claude*.yml`) and updated `qwen4_ssm_prefill_gemm_model` + offline CI contract pins (`1,674` pytest passing).

---

## [v1.2.5] — 2026-12-04 (Qwen4-35B-A3B Bring-Up: 16K Prefill in Under 1 s, DFlash2 203.8 tok/s, C=32 Native-MTP, Looped-Qwen3.8 + LoopCD & Airgapped Provenance)

- **New Target: `Qwen4-35B-A3B` (`qwen4_moe_text`, 40 layers = 30 GDN linear-attention + 10 QSA full-attention, `H=2048`, 256 experts top-8; `NVFP4`, `FP8`, `BF16`):**
  - **Prefill campaign (`655 → 16,332 tok/s`, `24.9×`):** Wave-2 → Wave-4B clean-room `sm_121a` stack: wide 16K prefill, `NVFP4`/`FP8` fast projections, fused TC conv + GDN + gated-RMSNorm `FP8`, strip-mined GDN (`FI_STRIP_ROWS=512`), `SLOT_MXFP4` + `bm64` fused mHC MoE combine (`DIRECT_ACCUM=0`), `8,192`-row L2-resident `NVFP4` GEMM strips (`launch_nvfp4_gemm_l2_strips`, `ssm.proj_qkvz` `163.3 → 105.5 ms` at 16K), GQA=8 `FP8=qkpv` `KBC64` QSA with 2-CTA E4M3 scoring, and `V28Q` W4A8 / MXFP4 W4A4 compact MoE. Out-of-the-box (no `--extra-env`): **`16,331.8 tok/s`** peak at 16K (`991.8 ms` GPU layer span), **`16,020.7`** at 8K, **`14,751.7`** at 32K, and **`13,909.9`** at 64K; `100%` cold needles at every length.
  - **Auto-paired `DFlash2` decode (`Qwen4LayerAttnHc` + TC ring capture + Gumbel sampling):** **`154.5` ON / `155.2` OFF / `203.8 tok/s` peak**, ahead of SGLang's `136.7 / 136.9 / 183.7 tok/s` on the same host (`+13%` mean / `+11%` peak); thinking-math `\boxed{10}` and XML tool calls PASS.
  - **Native-MTP default & cross-sequence batched verify (`C=1..32`):** **`756.5 tok/s`** at `C=32` (`ctx=0`) and **`557.7 tok/s`** at `ctx=8k` (`8.72×` over `C=1`). Fixes along the way: `slot_layout_for_hidden` in batched-verify TC MoE (no more hard-coded `2560`-wide slot rows), `Qwen435bShape` shared pre-transcode scratch (`C=8` `rows=428` `CUDA 700`), `GDN_LAZYFINAL=0` for `rows <= 64` prompts, `(2048, 8192)` admission in the batched-verify gates, and `ATLAS_BOUNDED_HOST_COPY=1` for CUDA-graphed batched verify.
  - Linear `BF16` / `FP8` / `NVFP4` precision tiers, `Qwen4-35B-A3B` UI telemetry, and a `v1.2.5` GB10 cuBLASLt plan-cache seed.
- **Looped-Qwen3.8-Flash-Next v3 & `LoopCD` (Issue #18):**
  - `--loop-adapter <DIR|.safetensors>` loads `ckpt_final.json` **`version = 3`** (`arch = "qwen4_exp"`, `mode = "gated_workspace"`) latent-looping adapters: a core layer span `[core_start, core_end)` re-run for `--loop-passes T` (`1..=num_passes`, `2..=8`), per-pass conditioning, per-pass LoRA adapters (`lora_rank <= 32`, `lora_alpha`) plus optional coda LoRA layers, and optional DFlash bridge taps.
  - `--loop-cd-weight ω` enables `LoopCD` contrastive decoding: `ATLAS_LOOP_CD_MODE=hidden` (default; outlier-masked contrast on the `4·H` residual before the coda) or `logits` (`(1 + ω)·logits_T − ω·logits_ref`), referenced against the penultimate (`prev`) or first (`first`) pass per `ckpt_final.json`. Container launcher: `FLUX_LOOP_ADAPTER`, `FLUX_LOOP_PASSES`, `FLUX_LOOP_CD_WEIGHT`.
- **Security, Supply Chain & Airgapped Provenance:**
  - New `repro-kit/scripts/audit_zero_prebuilt_kernels.py` (zero `.cubin`/`.fatbin`/`.ptx`/`.o`/`.a`/`.so` blobs, by extension and magic header) and `repro-kit/scripts/audit_supply_chain_and_backdoors.py` (Trojan-Source bidi, reverse-shell/miner/obfuscated payloads, `Cargo.lock` crates.io + SHA-256 provenance, Dockerfile digest pinning, `build.rs` network safety).
  - `docker/gb10/Dockerfile.offline` + `repro-kit/scripts/build_offline_airgapped.sh`: `--network=none` / `unshare -rn` source builds against a vendored, checksummed crate bundle, with zero `apt-get`, zero `git fetch`, and an in-builder fail-closed blob scan.
  - Hardening: warn on group/world-readable auth token files, validated `FLUX_RECIPES_REPO` slugs, remote recipe fetch disabled under `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`, and loopback-only (`127.0.0.1`) port publishing in the Dockerfile examples.
- **Serving & Accuracy (`feat/prod-quality-v125`):** unconstrained `tool_choice=auto`, clean multi-turn `<think>` handling, L2 persistent NVMe hybrid prefix-snapshot cache (`--prefix-cache-dir`), Turbo2 paged decode + Turbo8 high-precision tier + WHT-INT4 swap compression, clean-room SphereIndex sparse decode with 128-token block-sparse prefill, W4A4 prefill min-rows accuracy floor, zero-VRAM 1-hop successor co-fetch for QSA/DSA, `INT8-B32` `lm_head`, and a `/version` endpoint.
- **Dependencies:** folded in Dependabot PRs #12–#17 (Rust minor/patch group, `toml 1.2.3`, `criterion 0.8.2`, `base64 0.23.1`, GitHub Actions bumps).

---

## [v1.2.4] — 2026-12-02 (Clean-Room GB10 9,111 tok/s 16K Cold Prefill — Waves 25–30)

- **Certified `9,111 tok/s` `lil-bench v0.7.9` 16K Cold Prefill on `1× NVIDIA GB10` (`sm_121a`, Zero External `.o`, `ATLAS_QWEN4_PREFILL_ATTN_FI=0`):**
  - **`Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` (`--standalone-prefill --max-seq-len 139264 --max-tokens 8192`):**
    - Cold Prefill (`C=1`, Client E2E `ISL / TTFT`): **`6,216 tok/s`** (`4K`, `0.68 s`) · **`7,358 tok/s`** (`6K`, `0.84 s`) · **`7,959 tok/s`** (`8K`, `1.03 s`) · **`9,111 tok/s`** (`16K`, `1.77 s`, `N=5`; **`9,151 tok/s`** in `4K–16K` sweep) · **`8,799 tok/s`** (`32K`, `3.65 s`) · **`8,732 tok/s`** (`64K`, `7.34 s`) · **`8,450 tok/s`** (`128K`, `15.15 s`).
    - Sustained `C=1` Native MTP (`K=4`) Decode (`12 s/cell`): **`51.2`** (`0`) · **`56.1`** (`4K`) · **`63.3`** (`6K`) · **`55.0`** (`8K`) · **`56.3`** (`16K`) · **`55.3`** (`32K`) · **`50.5`** (`64K`) · **`50.8 tok/s`** (`128K`), flat **`24.1–26.4 steps/s`**.
    - Live Exactness (`tools/flux_exactness_cert.py`): `13K / 26K / 53K / 117K / 130K` cold needles PASS, `code_rust` SHA-256 PASS, cold/warm replay PASS, and **`4/4` `B=1 vs B=3`** (`ATLAS_DETERMINISTIC_BATCH=1`) deterministic batch invariance PASS (`canary_leaks = 0`).
  - **Key Kernel, L2 Coherence & Host Pipeline Advances (Waves 25–30, `0` spills & `0` odd `desc[UR]` across `sm_121a` & `sm_120a`):**
    - Cached `sorted_token_ids[0..127]` in the unused `[OFF_S+3328..OFF_S+3840)` SMEM tail of `v32_gemm_impl.cuh` (`0` extra SMEM bytes), eliminating `38` redundant global loads/tile in `ssm.compact_gateup`.
    - Added NR1 reciprocal quantization under `--fmad=false`, 0-ULP fused `qwen4_router_w4a4_topk_512_k10` for `>64`-SM discrete Blackwell GPUs, GB10 `94.8 W` power-cap-aware `bn256` router tiering (`3072..=9216` rows), and `>=2048`-row `48`-CTA `sort_plan_v8`.
    - Fixed 4-CTA cluster rank-colliding `discard.global.L2` on `shared_out` in `hc_bm64_mxfp8.cuh` and bounded `core`/`qkv` L2 discards to the `<=24 MiB` dirty L2 tail (`-92.5M` wasted coherent UMA tag invalidations per `16K` prefill).
    - Added fused QSA top-k/tile/2-CTA E4M3 score-to-attn, fused GDN conv+TC chunking, 8-ring prewarmed PLE staging/plan pools, and 0-token-diff parallel BPE chunking on ASCII whitespace boundaries.
  - **Container `FLUX_MODE=auto` Recipe Preservation (`repro-kit/flux-autodetect`):**
    - Preserved non-zero recipe `ATLAS_QWEN4_PREFILL_QSA_FP8` values under zero-flag `FLUX_MODE=auto` container launches and updated `MODES_CATALOG` (`auto` / `ultra-prefill`) metadata to certified Waves 5–30 throughput.

---

## [v1.2.3] — 2026-11-30 (Restore SM120 Discrete Blackwell 30K Prefill Isolation)

- **Fixed `SM120` (`RTX PRO 6000` / Colab G4) prefill regression introduced in `v1.2.2`:**
  - Restored `recipes/flux-nextgen-max-prefill-decode.env` (and `repro-kit/recipes/` mirror) to the clean cross-architecture base so GB10 `sm_121a`-only Wave 5–15 selectors (`ATLAS_QWEN4_PREFILL_MOE_W4A4`, `ATLAS_QWEN4_PREFILL_MHC_BM64_MXFP8`, `ATLAS_QWEN4_FAST_PROJ_NVFP4`, `ATLAS_QWEN4_PREFILL_GDN_TC_FUSE_CONV`, `ATLAS_QWEN4_PREFILL_ATTN_FI=0`) never leak onto discrete `sm_120a` GPUs.
  - Scoped `flux-gb10-ultra-prefill.env` overlay in `repro-kit/flux-autodetect` exclusively to `gb10-sm121a` (`cc 12.1` / GB10) for `Qwen3.8-Flash-Next` (`auto` / `max-prefill` / `ultra-prefill`), preserving full **8,362 tok/s** GB10 HTTP prefill while restoring full **`~30K tok/s`** discrete `SM120` prefill.

---

## [v1.2.2] — 2026-11-30 (Clean-Room GB10 Ultra-Prefill Waves 5–15: 8,362 tok/s HTTP / 8,712 tok/s Kernel)

- **100% Clean-Room `AGPL-3.0-only` GB10 (`sm_121a`) Ultra-Prefill Stack (Zero External `.o`, `ATLAS_QWEN4_PREFILL_ATTN_FI=0`):**
  - **`Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid` (`1× NVIDIA GB10`, `273 GB/s` LPDDR5X, `4K–128K` `lil-bench v0.7.9` HTTP E2E + C=1 Native MTP K=4):**
    - Cold Prefill (Client E2E `ISL / TTFT`): **`5,928 tok/s`** (`4K`, `0.71 s`) · **`7,019 tok/s`** (`6K`, `0.88 s`) · **`7,515 tok/s`** (`8K`, `1.09 s`; **`8,006 tok/s`** kernel) · **`8,305 tok/s`** (`16K`, `1.95 s`; **`8,712 tok/s`** kernel) · **`8,362 tok/s`** (`32K`, `3.85 s`; **`8,597 tok/s`** kernel) · **`8,175 tok/s`** (`64K`, `7.84 s`) · **`7,919 tok/s`** (`128K`, `16.17 s`).
    - Sustained C=1 Decode (Native MTP K=4): **`53.8`** (`0`) · **`54.2`** (`4K`) · **`55.8`** (`6K`) · **`51.4`** (`8K`) · **`52.8`** (`16K`) · **`49.8`** (`32K`) · **`50.9`** (`64K`) · **`45.3 tok/s`** (`128K`), flat **`26.0–27.0 steps/s`** from `0` to `128K`.
    - Exactness Certification (`tools/flux_exactness_cert.py`): **`16/18 PASS`** (`100%` needle recall at `13K / 26K / 53K`, code, cold-vs-warm replay, `B=3 vs B=1`, `0` canary leaks).
  - **Key Kernel & L2 Breakthroughs (Waves 5–15, zero spills under `-O3 --fmad=false` on both `sm_121a` & `sm_120a`):**
    - Native SM121a **W4A4 (`v32`) MoE** with **MXFP4 expanded slot rows** (`535 MiB/layer` vs `1,039 MiB/layer`) + `24 MiB` L2 pinning (`V32_XQ_PIN_MAX_ROWS=8704`, tail-pinned slot tiles), sustaining `~91%` of GB10's `273 GB/s` bus.
    - Fused **BM=64 MXFP8 `mHC`** (`kBK=64` halving barriers `80 → 40`, static per-layer MXFP8 weight cache, 1-MUFU `tanh` sigmoid, 64-thread pair barriers, fused NVFP4 `128×4` dense & MoE activation pre-quantization across all 48 layers).
    - Direct macro-expanded **QSA FP8 QK/PV BF16 `kbc64_t4`** with per-layer FP8 KV shadow (`ATLAS_QWEN4_PREFILL_QSA_V8_SHARED=0`), eliminating `--fmad=false` spills and cutting `attn.core` up to `-22.5 ms`.
    - Clean-room **TC GDN chunk kernel** with fused causal depthwise `conv1d`, 2-row conv reuse, 1-MUFU `tanh` SiLU/gate, and zero spills (`128` regs).
    - Default `FLUX_MODE=auto` + opt-in `FLUX_MODE=ultra-prefill` updated in `recipes/` + `repro-kit/recipes/` + `flux-autodetect` (preserving short-prompt `W4A8 + SLOT_MXFP8` fallback selectors alongside `W4A4`).

---

## [v1.0.3] — 2026-11-26 (Open-Source Readiness, Discrete Blackwell `SM120` Certification & Supply-Chain Provenance)

- **Certified Discrete Blackwell (`SM120` — `1× RTX PRO 6000 Blackwell Workstation Edition`, `600 W`, `96 GB GDDR7`):**
  - **`Qwen3.8-Flash-Next-NVFP4` (`BF16` KV, `mmap` PLE, `DFlash2` `W=8`):** `C=1` decode up to **`661.1 tok/s`** arith / **`507.0 tok/s`** code-edit / **`370.1 tok/s`** code / **`330.9 tok/s`** reasoning at **`11.66 ms/round`** (default FP8 `lm_head`), or **`678.3 tok/s`** arith / **`550.5 tok/s`** code-edit at **`11.29–11.40 ms/round`** (opt-in NVFP4 `lm_head`); `16K`/`32K` cold prefill **`30,869` / `30,394 tok/s`** exact `W4A8` (**`34,308 tok/s`** opt-in `W4A4`, `5/5` needles); concurrency scaling to **`3,687.1 tok/s`** (`C=16` arith wall) and **`3,405.7 tok/s`** steady (`C=64`).
  - **`Qwen3.8-27B-NVFP4` (`BF16` KV):** `8K`/`16K` cold prefill **`16,248` / `15,012 tok/s`** server TTFT (`15,727` / `14,581` client; `3/3` needles); hoisted cross-sequence batched `DFlash2` **`497.1 tok/s`** (`C=1` arith, `312.3` edit, `300.0` code) / **`590.1`** (`C=2` wall) / **`600.1`** (`C=4` arith) / **`1,073.8`** (`C=8` arith wall, `1,118.9` steady); `C=64` plain **`1,974.8 tok/s`** steady (`1,479.8` wall at `454 W`).
  - **`1M` YaRN4 Context & `1×`–`8×` Pooled NVFP4 KV:** **`3/3` `1,011,019`-token passkey recall PASS** on `1× 96 GB` (`82.07–82.18 s` TTFT, `12,303–12,319 tok/s`); resident KV pool `1.46M` (`hp=auto`) to `2.30M` (`hp=0`; `2.00 Mi` in `13.50 GiB` raw KV / `16.72 GiB` incl. QSA indexer) on `1× 96 GB`, with planner-calculated `6.3M → 8.4M → 16.8M` pooled NVFP4 KV capacity across `2×/4×/8×` discrete GPUs via `flux-autodetect`.
  - Added hardened `docker/sm120/Dockerfile` and `docker/gb10/Dockerfile` (`FLUX_ENGINE_VERSION=1.0.3`, pinned FlashInfer FA2 `74fb3fb8...` + `3rdparty/cccl`, BuildKit `--mount=type=cache` Cargo/target mounts, universal/GLM-5.3 binary symlinks, pre-seeded GB10 cuBLASLt plan cache) and complete bring-up receipts in [`docs/SM120_SM103_BRINGUP.md`](docs/SM120_SM103_BRINGUP.md).
- **Independent Clean-Room Cloud Validation Fixes (Fresh Vast.ai `1× RTX PRO 6000 WS` & `1× GB10`):**
  - **Graceful `cfg(not(atlas_fi_gdn))` fallback (`crates/spark-model/src/layers/qwen3_ssm/qwen4_gdn_norm_fp8.rs` & `qwen4_gdn_fi.rs`):** Fixed a fatal HTTP 500 (`ATLAS_QWEN4_PREFILL_GDN_NORM_FP8 requires ATLAS_QWEN4_PREFILL_GDN_FI`) on pure-source builds without optional FlashInfer GDN AOT `.o` objects; now logs a 1-time `WARN` and falls back cleanly to the native CUDA GDN prefill path. Also verified local source-built `fi_gdn` AOT (`rebuild-aot.sh`) restores full prefill throughput (`16,009` @ 8K / `14,984` @ 16K on SM120 27B; `28,349+` @ 32K on SM120 Flash-Next).
  - **Discrete `Qwen3.8-27B` KV budgeting, `C=8` DFlash2 & warning hygiene (`repro-kit/flux-autodetect`):** Added exact `_qwen27b_kv_kib_per_tok()` + 27B discrete transpose/SSM/DFlash2 VRAM reserve (fixes `1× 96 GB` `--kv-pool-tokens 1572864` overshoot; verified live `C=8` `kv_pool_tokens=393216`), bumped 27B `max_concurrency_speculative` from `1` → `8` for hoisted batched DFlash2, defaulted discrete 27B `kv_high_precision_layers` to `auto` (`4/16` BF16 + `12/16` NVFP4 = `29.5 KiB/tok`) while preserving GB10 `hp=8`, and suppressed the spurious GB10 `libatlas_fi_fp4_sm121.so` warning when SM120 native `ATLAS_CUBLASLT_NVFP4=1` is active.
  - **Discrete `Flash-Next` `--ple-ram` FP8 cache & `C=16` KV pool calibration (`repro-kit/flux-autodetect`):** Preserved `ATLAS_QWEN4_PREFILL_FAST_PROJ_FP8_WEIGHT_CACHE=1` on discrete GPUs under `FLUX_PLE_RAM_STAGE=1` (since `/dev/shm` PLE uses host RAM, restoring **`30,599 tok/s`** 16K / **`30,031 tok/s`** 32K server TTFT on Vast SM120) and calibrated per-slot speculative reserve (`0.18/pp + 0.05/(tp*pp)`) so `C=16` BF16 + `FLUX_PLE_RAM_STAGE=1` sizes cleanly to `kv_pool_tokens=393216` (`2,006.3 tok/s` `16/16 ok`) and `1m-nvfp4` boots at `1,310,720` tokens on `1× 96 GB`.
  - **Canonical public checkpoints & PLE offload docs (`README.md`, `docs/GETTING_STARTED.md`):** Replaced mixed-FP8 `unsloth/Qwen3.8-27B-NVFP4` with verified public ModelOpt `nvidia/Qwen3.8-27B-NVFP4` + `z-lab/Qwen3.8-27B-DFlash2`, and documented the one-time `repack-ple --mode offload` step + `FLUX_PLE_RAM_STAGE=1` (`/dev/shm`) for `JMNI-Labs/Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid`.
  - **Faster CI/Docker rebuilds & multi-arch Trivy scanning (`crates/atlas-kernels/build.rs`, `docker/*/Dockerfile`, `.github/workflows/container-release.yml`):** Parallelized `nvcc` `.cu → .ptx` compilation across CPU threads (`std::thread::scope`, LPT-scheduled, overridable via `ATLAS_NVCC_JOBS`), added BuildKit cache mounts (`cargo/registry`, `cargo/git`, `/build/target`), moved pinned FlashInfer/ExLlamaV3 fetches ahead of workspace `COPY`, added optional `target_model` `workflow_dispatch` input (default `*`), and pinned `TRIVY_PLATFORM` (`linux/arm64` / `linux/amd64`) so remote OCI index CVE scans succeed for both architectures.
  - **Universal-binary clean-room concurrency & card updates (`repro-kit/flux-autodetect`, `assets/gb10-benchmarks.svg`, `assets/sm120-benchmarks.svg`):** Cleared `ATLAS_QWEN4_BATCHED_K5` when `FLUX_DISABLE_SPECULATION=1` (unlocking `Flash-Next` `C=64` plain concurrency, `64/64 ok`), auto-enabled `ATLAS_DFLASH_BATCHED_VERIFY=1` for `Qwen3.8-27B` `C=2..8` (`2.6×` faster `C=8` `942.9` wall / `1,118.9` steady), split `27B` per-slot VRAM reserve between speculative (`2.4 GiB/slot`) and plain target-only (`0.62 GiB/slot` incl. lazy `cuBLASLt` scale headroom for `C=64`), added matching `v1.0.3` GB10 benchmark card (`assets/gb10-benchmarks.svg`), and updated `Qwen3.8-27B` `C=1` DFlash2 to **`497.1 tok/s`** arith / **`312.3`** edit / **`300.0`** code (SM120) and **`1,636 tok/s`** 8K prefill / **`81.1`** arith (GB10).
- **Supply-Chain Provenance, Hardened CI & Open-Source Packaging:**
  - Upgraded release automation to **SLSA Build Level 3** (`slsa-github-generator`), **Sigstore Cosign keyless** Rekor signing, deterministic **SPDX 2.3 SBOM** (`scripts/generate_cargo_spdx_sbom.py`), GitHub Artifact Attestations, fail-closed `.github/allowed_signers` SSH signed-tag enforcement, signed multi-arch GHCR container releases (`container-release.yml` + Trivy SARIF), OpenSSF Scorecard, CodeQL SAST, GPU-less `nvcc` PTX/SASS zero-spill CI (`kernel-compile.yml`), and prompt-injection-hardened `claude.yml` / `claude-code-review.yml`.
  - Consolidated AGPL-3.0-only licensing, third-party notices, cryptographic signing docs (`SIGNING.md`), `CITATION.cff`, `TRADEMARKS.md`, public contributor `CLAUDE.md`, `llms.txt`, `docs/API.md`, and `docs/CLAUDE_CODE.md`, and aligned CLI/recipe defaults for safe loopback (`127.0.0.1`) binding.

---

## [v1.0.0] — 2026-11-23 (GA Production Release: v1.0.0 / v1.0 / 1.0.0 / 1.0 / gb10)

### Headline Results on NVIDIA DGX Spark (`1× GB10` / `sm_121a`, `ghcr.io/theapathy/flux-engine:v1.0.0`)
- **Out-of-the-Box Zero-Flag Container Parity & 33s Cold Start:**
  - AOT `sm_121f` CUBIN compilation + GPU-batched MoE weight transpose reduces cold container readiness to **`32.55s`** (base `C=1`), **`33.18s`** (`C=16` + DFlash2), and **`34.01s`** (`C=1` + DFlash2).
  - `FLUX_MODE=auto` routes directly to `flux-nextgen-max-prefill-decode.env` and auto-attaches a mounted companion `Qwen3.8-Flash-Next-DFlash2` drafter (`NVFP4` `W=8`, `noise_only=1`, `noise_graph=1`, `rejection` verify with `temp_scale=1.15`, `kv_pool_tokens=262144`) across `C=1..16` with standard Docker runtime flags and zero `--entrypoint` / `--env-file` / `-e ATLAS_*` overrides.
- **Zero-Flag `C=1..16` Throughput & `0-ULP` Exactness (`Qwen3.8-Flash-Next-NVFP4-QAD5500-Hybrid`):**
  - `C=1` Base-Only: **`77.96 tok/s`** (`greedy_code_256`, `EXACT_MATCH`), **`78.94 tok/s`** (`greedy_math_256`, `EXACT_MATCH`), **`6,380.8 tok/s`** (`6,469.9 tok/s` peak) `16K` cold prefill.
  - `C=1` Base + DFlash2: **`82.39 tok/s`** (`greedy_code_256`, `EXACT_MATCH`), **`81.03 tok/s`** (`greedy_math_256`, `EXACT_MATCH`), **`6,230.8 tok/s`** (`6,304.5 tok/s` peak) `16K` cold prefill, **`120/120`** FP8 projection weights cached (`complete=true`), **`0`** graph recaptures.
  - `C=1..16` Non-Greedy Prose (`T=1.0`, `top_p=0.95`, `top_k=20`, thinking ON, `256` tok/stream): **`66.9`** (`C=1`), **`104.3`** (`C=2`), **`140.6`** (`C=4`), **`213.1`** (`C=8`), and **`298.8 tok/s`** (`C=16`); Greedy `C=16` = **`298.7 tok/s`** (`0-ULP` bit-identical to `K=1`).
  - Long-context decode: **`52.0 tok/s`** at `128K C=1` (`50.0 tok/s` stock) and **`77.2 tok/s`** at `16K C=2`; Marconi warm prefix reuse **`5.93× / 7.34×`** speedup; HashMap `C=16` **`413.2 tok/s`**.
- **Correctness, Long-Context, Tool-Calling & Frontier Science Certification:**
  - **`0-ULP` Bit-Exactness:** `8/8` greedy SHA-256 `0-ULP` exact parity vs `K=1` (`QSA` verify graph `pack_key` bit-10 fix + exact `TV=0` prefix-only `s_w[0]` rejection verify + ring-wrapped `4K..262K` DFlash2 noise graph).
  - **`L3 Tool-Eval Hard Mode` (`92` scenarios):** **`92/92 (100.0% completion)`**, `0` HTTP `500` (tool-call reconcile fix), `0` HTTP `503`.
  - **`L4 Long-Context & Consistency`:** `Estonia 136.6K` **`5/5 (100%) @ 63.0 tok/s`**, `Needle-Checksum` **`64/64 (100%)`**, `Hotel-Lights` **`15/16 (93.8%)`**, `3/3` NIAH.
  - **`L5a GPQA-Diamond` (`198` graduate science Qs):** **`152/169 (89.94%)`** on non-KV-evicted items (`124/132 = 93.9%` normal, `28/37 = 75.7%` thinking-budget capped) and `160/198 (80.8%)` prior to the `v1.0.0` `ATLAS_KV_ADMIT_WATERMARK=122880` (`120K`) admission bound that prevents `262K` shared-pool `KV_POOL_EXHAUSTED` overcommit on `131K` reasoning chains while preserving full `C=16` throughput on `<=16K` workloads.
- **UMA Headroom Hardening & Clean Packaging:**
  - Bounded UMA-headroom-aware LRU eviction for `verify_kgamma_graphs` (`12`/tier, `3,072 MiB` pressure threshold) and `batch_decode_graphs` (`48` steady / `16` under pressure), plus `3,584 MiB` `C>=8` FP8 cache floor margin and `NOISE_GRAPH_REGISTRY` cleanup on `Drop`.
  - Three audited `sm_121a` binaries (`flux-server-real`, `flux-server-universal`, `flux-server-glm53`) packaged for `ghcr.io/theapathy/flux-engine:v1.0.0` (`:v1.0`, `:gb10`, `:latest`).

---

## [v0.9.16] — 2026-11-19 (Next-Gen Unified Release: v0.9.16 / 9.16.0 / gb10 / latest)

### Headline Results on NVIDIA DGX Spark (`1× GB10` / `sm_121a`, `ghcr.io/theapathy/flux-engine:v0.9.16`)
- **Lossless `0-ULP` Speculative Decode & Multi-Step Reasoning (`K=5` Native MTP + `K=7` Drafting, `100%` SHA-256 Greedy Match vs `K=1`):**
  - Single-stream (`C=1`, `T=0`): **`87.82 tok/s`** (`Short 256`) and **`81.01 tok/s`** (`Code 1024`) on `NVFP4-Offload`; **`74.79 tok/s`** (`Short 256`), **`73.76 tok/s`** (`Code 1024`), and **`65.17 tok/s`** (`Algo 1024`) on `QAD5500-Hybrid` (`+73.7%` to `+76.0%` over `41.85–43.06 tok/s` `K=1`, `0-ULP` identical SHA-256); **`61.23 tok/s`** unbiased stochastic `Gumbel-Max` (`T=0.7`).
  - Certified `3 / 3` multi-step `enable_thinking=true` reasoning chains (`aime_mod_arith` `2,572` tok @ **`65.00 tok/s`** -> `31` with `100%` SHA-256 token identity vs `K=1` across the `2,048` QSA sparse boundary; `aime_diophantine` `1,902` tok @ **`61.66 tok/s`** -> `45`; `long_qsa_boundary_reasoning` `1,774` tok @ **`58.36 tok/s`** -> `432`).
  - Shipped `1×1×1` `48`-CTA `0-ULP` fused GDN verify (`ATLAS_QWEN4_GDN_VERIFY_FUSED=1`), PLE segmented CUDA-graph suffix (`Qwen4NativeMtp`), fused QSA/paged sigmoid gating (`ATLAS_QWEN4_QSA_FUSED_GATE=1`), `rows <= 64` CUDA Programmatic Dependent Launch (`ATLAS_CUDA_PDL=1`), ARMv9.2 `WFET` stream synchronization (`ATLAS_CUDA_WFET_SYNC=1`), and M17 cross-barrier GEMV prefetch (`209 / 209` `sm_121a` modules with `0` stack bytes and `0` register spills).
- **Sustained `SM121a` Cold & Warm Prefill (`6,055–6,432 tok/s` Cold, `12,056 eff. tok/s` Marconi Warm):**
  - Cold `16K`: **`6,055.26 tok/s`** (`QAD5500-Hybrid`) and **`6,380.0 tok/s`** HTTP / **`6,432.4 tok/s`** TTFT (`NVFP4-Offload`); Cold `8K`: **`6,007.89 tok/s`** (`QAD5500-Hybrid`) / **`6,236.8 tok/s`** (`NVFP4-Offload`); unaligned `7,515`-token prompt: **`5,842.45 tok/s`** via per-output `128`-row FP8 TMA padding (`ATLAS_QWEN4_FP8_PAD128=1`); warm `8K` Marconi prefix hit: **`682.7 ms`** (`12,056 eff. tok/s`).
  - Added strip-mined L2-resident GDN-FI prefill (`ATLAS_QWEN4_PREFILL_GDN_FI=2`), W4A8 shared-expert pretranscode, `v28q=2` zero-spill compact MoE (`#pragma unroll 1` SASS I-cache fix), 9-attribute persistent cuBLASLt plan cache (`ATLAS_CUBLASLT_CACHE=1`), and batched Marconi suppressed continuation prefill.
- **`C=1..128` High-Concurrency Cycles, Display-Carveout (`0 MiB` UMA KV Cost) & `SLO`-Budgeted Interleave:**
  - Expanded `QWEN4_NATIVE_MAX_ROWS` from `32` to **`128`** with compact lazy-`H` SSM pool (`-42.7 GiB` UMA at `C=128`), `12:1` GQA `SK=32` Warp-0 ragged paged decode (`ATLAS_PAGED_DECODE_RAGGED_GQA=1`), `64`-seq batched MTP proposer, and `2`-frame balanced `K=2` speculative verify (`C=65..128`, up to `256` rows/cycle): **`91.50 agg tok/s`** (`Spec C=32`), **`108.49 agg tok/s`** (`Spec C=64`), **`107.12 agg tok/s`** (`Spec C=72`), and **`140.33 agg tok/s`** (`Native C=128`) on `display-carveout` (`4,090 MiB` framebuffer reclaim).
  - `--decode-gap-target-ms 150` (`WIDE=2048` prepared interleave) cuts max decode stall during concurrent `8K` prefill **`89×`** (`30,086 ms -> 337.6 ms` at **`36.28 tok/s`** active decode) while accelerating concurrent `8K` TTFT **`20.4×`** (`137.8s -> 6.74s`).
- **Single-Spark `1,048,576`-Token (`1M`) `4.0×` YaRN + `NVFP4`-KV + `QSA v3` & Multi-Spark (`TP=2`, `PP=3`, `1P+1D/2D`, disaggregated routing):**
  - Unlocked full `1,048,576`-token single-Spark context (`--mode 1m-nvfp4`, `~29 GiB` 4-bit `E2M1 + UE4M3` `NVFP4` KV pool vs `~103 GiB` BF16) with unit `attention_factor = 1.0` frequency-only `4.0×` YaRN synced across target/QSA/MTP heads and slabbed `32`-pass radix `QSA v3` (`>131K..1M` tokens).
  - Shipped `2×` Spark `(8, 24)` asymmetric GDN `TP=2` (`--mode 2x-spark`), `3×` Spark `20+20+20` `PP=3` pipeline ring & `1P+1D/2D` disaggregated prefill/decode (`--mode 3x-spark`), and `NonCausalSpan` prefix-cache isolation.

---

## [v0.9.15] — 2026-10-25 (Unified Release: v0.9.15 / 9.15 / gb10)

### Headline Results on NVIDIA DGX Spark (`1× GB10` / `sm_121a`, `ghcr.io/theapathy/flux-engine:v0.9.15`)
- **Single-Stream `C=1` Lossless Native-MTP `K=5` Speculative Decode (`8/8 id=OK`, `0` ULP greedy token-identical vs `K=1`):**
  - Short-context (`C=1`): **`91.26 tok/s`** (`91.47 tok/s` window) on `tf_streams_code_256`, **`87.72 tok/s`** (`87.94 tok/s` window) on `sparkdash_code_400`, **`86.86 tok/s`** on `rep0` (`+17.7%` vs `73.81` base), **`66.20 tok/s`** on `sparkdash_prose_400`, **`65.37 tok/s`** on `tf_streams_prose_256`, **`63.98 tok/s`** on `chat0` (`+13.5%` vs `56.39` base), **`62.59 tok/s`** on `code0` (`+18.8%` vs `52.67` base), and **`50.58 tok/s`** on `prose0` (`+12.0%` vs `45.16` base).
  - Long-context (`C=1`): **`55.27 tok/s`** (`66.17 tok/s` at `c=0.35`, `+66.8%` vs `33.14` base) at `8K` (`prose8k`), **`53.72 tok/s`** (`+19.1%` vs `45.11` base) at `32K` (`legal32k`), **`53.03 tok/s`** (`+28.2%` vs `41.36` base) at `64K` (`doc64k`), **`46.1 tok/s`** / **`43.79 tok/s`** (`mix128k`) at `128K`, and **`41.8 tok/s`** at `255K / 262K`.
- **Multi-Stream Concurrent Native-MTP `K=5` (`100%` `parity=True`, `0` serial fallbacks):**
  - Added cross-sequence batched `K=5` verify & 4-step MTP proposer (`ATLAS_QWEN4_BATCHED_K5=1`), `DEDUP_MAX_SLOTS = 255` unbounded concurrency, bounded-transpose MoE (`16 MiB` cap), and multi-row BF16/W4A16 verify kernels (`dense_gemv_bf16_batchn_tf`, `dense_gemv_ba_gates_batchn`, 8-warp `w4a16_gemv_batch_logits_exact_sw_m25_o1w4`, and 3-CTA/SM `pf_dual_m25`):
    - `C=2`: **`173.55 tok/s`** (`tf_streams_code_256`), **`121.94 tok/s`** (`tf_streams_prose_256`), **`105.22 tok/s`** (`sparkdash_code_400`), **`82.35 tok/s`** (`sparkdash_prose_400`)
    - `C=3`: **`258.22 tok/s`** (`tf_streams_code_256`), **`181.90 tok/s`** (`tf_streams_prose_256`), **`121.12 tok/s`** (`sparkdash_code_400`), **`95.52 tok/s`** (`sparkdash_prose_400`)
    - `C=4`: **`340.45 tok/s`** (`tf_streams_code_256`), **`241.71 tok/s`** (`tf_streams_prose_256`), **`128.66 tok/s`** (`sparkdash_code_400`), **`97.45 tok/s`** (`sparkdash_prose_400`)
    - `C=5`: **`420.28 tok/s`** (`tf_streams_code_256`), **`295.73 tok/s`** (`tf_streams_prose_256`), **`137.00 tok/s`** (`sparkdash_code_400`), **`103.46 tok/s`** (`sparkdash_prose_400`)
    - `C=8`: **`580.66 tok/s`** (`conc_harness.py`, `4.12x` scaling over `C=1`)
    - Plain `K=1` (`C=8` native batched QSA on GSM8K/MMLU-Pro): **`85.5 tok/s`** (vs `35.2 tok/s` at `C=1`).
- **Sustained Prefill (`20/20` bit-identical):**
  - **High-Prefill (`W16384`, `--mode max-prefill`):** **`6,028.5 tok/s`** median (`6,050.1 tok/s` peak) at `8K`, **`6,291.0 tok/s`** median (`6,299.3 tok/s` peak; `6,318.8 tok/s` stage run; `6,420.3 tok/s` chunk kernel peak) at `16K`, **`6,168.5 tok/s`** median (`6,169.0 tok/s` peak; `6,233.5 tok/s` stage run) at `32K`, **`6,006.5 tok/s`** median (`6,035.1 tok/s` peak) at `64K`, **`5,905.6 tok/s`** median (`5,925.5 tok/s` peak) at `128K`, and **`5,524.7 tok/s`** at `255K / 262K` (`MemAvailable >= 7,429 MiB`).
  - **Interactive (`W4096`, `--mode interactive-w4096`, `5/5 >= 5,000 tok/s`):** **`5,447.7 tok/s`** (`5,449.8 tok/s` peak) at `8K`, **`5,326.8 tok/s`** (`5,340.9 tok/s` peak) at `16K`, **`5,294.8 tok/s`** at `32K`, **`5,158.2 tok/s`** (`5,174.5 tok/s` peak) at `64K`, **`5,063.0 tok/s`** median (`5,068.6 tok/s` peak) at `128K`, and **`4,990.7 tok/s`** at `255K / 262K` (`MemAvailable >= 9,890 MiB`).
- **Native 262K Context (`262,144` tokens, `--mode 256k`):**
  - Full `262,144`-token KV allocation (`MemAvailable >= 11,452 MiB`), **`5/5` exact needle retrieval** from `1%` (`2,621`) to `99%` (`259,522`) depth, exact boundary enforcement (`262,144` accepted, `262,145` HTTP `400`), and post-cancellation slot recovery.
- **Greedy Bit-Exact Determinism & Full GSM8K Accuracy:**
  - Fixed `ssm_Slot0` recurrent state leak across requests (`3x256` bit-identical raw logits); scored **`1,319 / 1,319` = `97.27%` (`1,283` correct, `0` interventions)** on full GSM8K.
- **Fast Direct-IO Loading & Container Provenance:**
  - Cold-start container readiness in **`138.0s` median (`<= 150s`)**, `88/88` provenance/recipe/closure tests PASS, published as `ghcr.io/theapathy/flux-engine:v0.9.15` (`9.15`, `0.9.15`, `gb10`; rollback baseline `v0.9.12-6k-stable` preserved).

---

## [v0.9.12-6k-stable] — 2026-10-17

### Unified Production Container & Multi-Checkpoint Compatibility (`ghcr.io/theapathy/flux-engine:9.12` / `:v0.9.12-6k-stable`)
- **Dual-Mode PLE Repacker (`scripts/repack_qwen38_flash_next_ple_nvfp4.py`, `flux repack-ple`):**
  - Added **Mode A (Native NVFP4 PLE passthrough)**: auto-detects checkpoints that already store pre-quantized NVFP4 PLE weights (`qwen3_5_moe` / `qwen3_5_moe_text`, `embed_tokens_per_layer.{weight,weight_scale,weight_scale_2}`) and copies them byte-for-byte into `ple/*.ple.bin` (`0.0` quantization error) while stripping PLE tensors from GPU safetensors shards (`~56 GiB -> ~30.6 GiB`).
  - Preserved **Mode B (BF16/FP8 -> Group-16 NVFP4 quantization)** with PyTorch ModelOpt (`max_e4m3 = 448.0`) and standalone NumPy bit-exact fallback (`--self-test`).
  - Added automatic `CYBER-FROST` Jinja2 `chat_template` sanitizer (`enable_thinking is defined and enable_thinking is false`) during metadata copy.
- **QAD5500 Hybrid & Built-In Weight-Only NVFP4 MTP Support:**
  - Extended `flux-server-real` (`6a4616cf7-qad5500`) to recognize nested `quantization_config.quant_algo == "MIXED_PRECISION"` and auto-detect in-checkpoint weight-only NVFP4 MTP (`mtp.layers.0.mlp.experts.*.weight_scale` without `input_scale`, `NumberedNvfp4WeightOnly`) with `--mtp-vocab 0` reuse of `lm_head`.
  - Prioritized in-checkpoint `mtp.*` weights over external sibling drafter directories in `flux-autodetect`.
- **`Qwen3.8-27B-NVFP4` (64-Layer Dense Hybrid DeltaNet):**
  - Bundled fused residual + RMSNorm + quantization paths and `k32_v17q` GEMM kernels (`--gpu-memory-utilization 0.55` default on GB10 UMA).
- **Container Runtime & Orchestrator Hardening (`flux` / `flux-autodetect`):**
  - Stripped `/usr/local/cuda/compat` from `LD_LIBRARY_PATH` whenever a real host `libcuda.so.1` is mounted (`using_compat_stub: false`, `driver_ok: true`).
  - Added `list-recipes`, `4x-spark-cluster.env`, `FLUX_DRAFT_MODEL=none` (`--draft-model none`), `FLUX_GAMMA`, `FLUX_THINKING`, `FLUX_THINKING_BUDGET`, `FLUX_CPU_AFFINITY`, and enriched `flux diagnose` JSON schema (`cuda_runtime`, `memory`, `selected_model`, `readiness`).

---

## [v0.9.11-6k-stable] — 2026-10-17

### Headline Results on NVIDIA DGX Spark (`1× GB10` / `sm_121a`)
- **16K-Chunk Prefill (`--mode max-prefill`, `w16384`):** Reaches **`6,082.2 tok/s` peak** (`6,076.7 tok/s` median at `16K`), **`5,830.2 tok/s`** at `8K`, **`5,969.6 tok/s`** at `32K`, **`5,828.3 tok/s`** at `64K`, and **`5,694.4 tok/s` peak** (`5,684.0 tok/s` median) at `128K` with `20/20` bit-identical token hashes across repetitions and `7,072 – 8,450 MiB` free unified memory floor.
- **4K-Chunk Interactive Prefill (`--mode interactive-w4096`, `w4096`):** Reaches **`5,276.3 tok/s` peak** (`5,266.8 tok/s` median) at `8K` and sustains **`5,016.1 – 5,266.8 tok/s`** across `8K..64K` (`4,899.8 tok/s` at `128K`) while preserving **`11,907 – 12,695 MiB`** free unified memory.
- **Lossless `K=5` Inferact MTP Speculative Decode:** Reaches **`57.4 tok/s` peak** (`56.3 tok/s` median on coding workloads, mean accept length `3.02–3.15`) and matches `--no-speculative` greedy decode **10/10 (`2,560 / 2,560` tokens bit-for-bit identical)** across `0..64K` contexts.
- **136.5K Estonia Long-Context 6-Hop Reasoning (`--mode long-context-136k`):** Scores **`5/5` (`100.0% PASS`)** across two independent campaigns (`10/10` total) on the 136,576-token 6-hop chain past the planted `Latvia` decoy (`5,400.4 tok/s` prefill, `25.29 s` TTFT, `48.6 tok/s` server median decode, `8,412+ MiB` free memory floor).
- **Universal Local-Model Container Appliance (`ghcr.io/theapathy/flux-engine:gb10`):** Added `/usr/local/bin/flux` smart entrypoint and `flux-autodetect` to inspect any mounted local checkpoint (`/models/<model>`) and configure `--kernel-target`, operating recipe (`FLUX_MODE`), PLE DMA rings, and speculative decoding (`gamma`) automatically.

### `sm_121a` CUDA/PTX Kernels & Rust Runtime
- **Compact Transposed W4A8 MoE (`v28q` & `v17q`):**
  - Added zero-`sE` register-quad shuffle MXFP8 epilogues (`v28_mxfp8_reg_quad` & `v17_mxfp8_reg_quad`), 16-warp prologue and in-loop B-weight transcoding (`tid < 512`), and hoisted `sfa[2]` scales (`0` register spills).
  - Routed `down_proj` through dual-occupancy `qwen4_moe_compact_t_gemm_k32_v17q` (`256` threads = `2 CTAs/SM`, `122` regs, `0` spills).
  - Fused MoE gate activation quantization into `qwen4_mxfp8_quant_rows_v16q4_gate` and added chunk-aware router GEMM dispatch (`fp8_gemm_ex` with `ROUTER_WEIGHT_CACHE` at `w4096` = `8.6 ms/8K`, and single-pass `ops::fp8_gemm_n128` at `w16384`).
  - Redirected `SHARED_W4A8_PRETRANSCODE` scratch (`5.07 MiB`) into idle `ctx.buffers.ssm_deinterleaved()` (`0 bytes` persistent VRAM overhead, saving `+243.4 MiB`) and gated unused `helpers_c.rs` FP8 buffers (`+285.0 MiB` saved).
- **4-Stream Multi-Stream Hyper-Connections (`mHC`):**
  - Fixed `gemm_order_verified` in `prefill_inject_gemm_admit.rs` by clamping `query_m` to `PIN_M = 4096` for `ref_m >= 545`, unlocking fused `injgemm`, `combine`, and `postpre` at `M = 16,384` (`-228 ms/16K`).
  - Split `qwen4_hc_prep_up` immediately ahead of `qwen4_hc_upmix_roof_t128` for 100% L2 residency of `s.up`.
  - Implemented warp-per-row period-6 unrolled `qwen4_hc_combine_moe_gemm_mx_gatepre` (`128` regs, `0` spills, `0` `token_to_perm` D2D copies).
- **Query-Sparse Attention (`QSA`):**
  - Upgraded `qwen4_qsa_prefill_score` and `qwen4_qsa_prefill_score_gmax` in-place with `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`4×` fewer shared loads), shift/mask paging, and streaming score stores at **5 CTAs/SM (`96` regs, `0` spills)**.
  - Added bimodal block selection: `qwen4_qsa_prefill_topk_v2` for `<= 8,192` blocks and `qwen4_qsa_prefill_topk_fused_c3_v2` (`32 MiB` score scratch) for `> 8,192` blocks.
  - Added per-half (`16`-token) `do_h0 / do_h1` HMMA skipping in `qwen4_qsa_prefill_attn_fp8_qkpv_amax_pipe` while preserving 100% PTX identity on reference entry points.
  - Skipped `index_qk_proj` and `iq_norm_rope_fused` on the 2,048 dense-window rows of Chunk 0.
- **Gated DeltaNet (`GDN`):**
  - Added 64-row tile fused `qwen4_fp8_act_and_ba_gates_mma` (`72` regs, `0` spills) and `COMMIT=true` `qwen4_conv1d_l2norm_f16_prefill_v3_commit` (`TOKENS=64`, shared-memory filter staging).
  - Removed `710 MiB` of unused legacy `gdn_buf_qkv/gb/out/z` buffers in `impl_a1.rs`.
- **NVFP4 Per-Layer Embeddings (`PLE`):**
  - Implemented zero-thread pre-deinterleaved `Arc<PackedPleBlock>` RAM cache (`PLE_CHUNK_CACHE`) and chunk-adaptive `PleRowsPlan::Pipelined`, eliminating `munmap` TLB shootdowns and cutting pure PLE overhead to `14.3 ms/8K`.
- **Lossless `K=5` MTP Speculative Decode & Unaligned Tail Chunks:**
  - Fixed QSA verify pool endpoint calculation (`pool_endpoint = seq_len + rows - 1`, now in `crates/spark-model/src/layers/qwen4_qsa.rs` & `qwen4_qsa/device.rs`) and `qwen4_qsa_required` guard so long-context speculative decode (`>= 2,048` generated tokens) is crash-free and `0-ULP` bit-exact.
  - Added 0-ULP multi-row `partial_rows_v2`/`reduce_rows` QSA verification and `ATLAS_QWEN4_K5_BATCH_HYPER=1`.
  - Relaxed `.is_multiple_of(16)` prefill guards to `rows >= 2` across 9 files with sub-4-token `stage_prefill_raw` handling.
