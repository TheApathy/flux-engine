// SPDX-License-Identifier: AGPL-3.0-only
#define OI640_HIDDEN 2048
#define OI640_INTER 512
#define OI640_EXPERTS 256
#define OI640_TOP_K 8
#include "../../common/qwen4_compact_moe/shared_w4a8_2stage_impl.cuh"


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ __launch_bounds__(256, 2) void qwen4_shared_w4a8_gateup_k32_v28_2stage_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned char* __restrict__ bt_gateup, const unsigned char* __restrict__ sf_gateup,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q,
    unsigned char* __restrict__ out_s, const float* __restrict__ up_scale2_vals,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    shared_gateup_2stage_impl(aq, as, bt_gateup, sf_gateup, gate_scale2_vals, up_scale2_vals,
                              out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                              status, N, K);
}
