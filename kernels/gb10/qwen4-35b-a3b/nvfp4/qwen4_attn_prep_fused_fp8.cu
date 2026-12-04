// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen4-35B-A3B (`H=2048, Q=16, KV=2, D=256, GQA=8`) specialization of
// `qwen4_attn_prep_fused_fp8.cu`. Q heads 0..7 map to KV head 0 (`s_q0`) and
// Q heads 8..15 map to KV head 1 (`s_q1`), writing contiguous `[rows, 4096]`
// E4M3 `q8` alongside paged BF16 + E4M3 K/V shadows.
#define QWEN4_ATTN_NQ 16
#include "../../qwen3.8-flash-next/nvfp4/qwen4_attn_prep_fused_fp8.cu"
