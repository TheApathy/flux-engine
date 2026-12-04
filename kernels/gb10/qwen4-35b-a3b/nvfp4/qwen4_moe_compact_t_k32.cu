// SPDX-License-Identifier: AGPL-3.0-only
#define OI640_HIDDEN 2048
#define OI640_INTER 512
#define OI640_EXPERTS 256
#define OI640_TOP_K 8
#define ATLAS_QWEN4_MOE_COMPACT_CONTRACT 1
#define OI640_STEP_K 32
#define OI640_TRANSPOSED 1
#define flash_next_orig_i640_prefill qwen4_35b_f32_transposed_compact_k32
#define moe_w4a16_orig_i640_compact_prefill_plan qwen4_moe_compact_t_plan_k32
#define moe_w4a16_orig_i640_compact_prefill_gemm qwen4_moe_compact_t_gemm_k32
#include "../../common/qwen4_compact_moe/qwen4_compact_contract.cuh"
namespace oi640 = qwen4_35b_f32_transposed_compact_k32;
#include "../../common/qwen4_compact_moe/qwen4_compact_base_plan.cuh"
#include "../../common/qwen4_compact_moe/qwen4_compact_base_gemm.cuh"
