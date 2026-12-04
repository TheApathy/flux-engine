// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen4-35B-A3B (`H=2048, Q=16, KV=2, D=256, GQA=8`) specialization of
// `qwen4_qsa_prefill_attn_fp8.cu` (`kGroup = 8`, `kMT4 = 32`, `kThreadsT4 = 128`),
// plus the runtime-parameterized `qsa_verify_rows` decode/verify kernels.
#define QWEN4_QSA_GROUP 8
#include "../../qwen3.8-flash-next/nvfp4/qwen4_qsa_prefill_attn_fp8.cu"
