// SPDX-License-Identifier: AGPL-3.0-only
#define OI640_HIDDEN 2048
#define OI640_INTER 512
#define OI640_EXPERTS 256
#define OI640_TOP_K 8
#include "../../common/qwen4_compact_moe/v17_impl.cuh"


// Explicit Qwen4-35B-A3B (_e256_h2048_i512_k8) shape-suffixed aliases
extern "C" __global__ void qwen4_mxfp8_quant_rows_v17_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q, unsigned char* __restrict__ s,
    unsigned int rows, unsigned int cols
) {
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    for (unsigned long long b = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         b < blocks; b += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const uint4* x = reinterpret_cast<const uint4*>(src + b * 32);
        float v[32];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 w = x[c];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[8], ss;
        v10_mxfp8_block(v, qq, ss);
        uint4* out = reinterpret_cast<uint4*>(q + b * 32);
        out[0] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        out[1] = make_uint4(qq[4], qq[5], qq[6], qq[7]);
        s[b] = static_cast<unsigned char>(ss);
    }
}

extern "C" __global__ void qwen4_mxfp8_quant_rows_v17r2_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q,
    unsigned char* __restrict__ s, unsigned* __restrict__ r2,
    unsigned int rows, unsigned int cols
) {
    if (src == nullptr || q == nullptr || s == nullptr || r2 == nullptr || cols % 32 != 0 ||
        (reinterpret_cast<unsigned long long>(src) & 15ull) != 0 ||
        (reinterpret_cast<unsigned long long>(q) & 15ull) != 0 ||
        (reinterpret_cast<unsigned long long>(r2) & 3ull) != 0) __trap();
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    for (unsigned long long b = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         b < blocks; b += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const uint4* x = reinterpret_cast<const uint4*>(src + b * 32);
        float v[32];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 w = x[c];
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[8], ss, rr;
        v17_mxfp8_block_r2(v, qq, ss, rr);
        uint4* out = reinterpret_cast<uint4*>(q + b * 32);
        out[0] = make_uint4(qq[0], qq[1], qq[2], qq[3]);
        out[1] = make_uint4(qq[4], qq[5], qq[6], qq[7]);
        s[b] = static_cast<unsigned char>(ss);
        r2[b] = rr;
    }
}

extern "C" __global__ void qwen4_mxfp8_quant_rows_v18pair_e256_h2048_i512_k8(
    const __nv_bfloat16* __restrict__ src, unsigned char* __restrict__ q,
    unsigned char* __restrict__ s, unsigned* __restrict__ r2,
    unsigned int rows, unsigned int cols
) {
    if (src == nullptr || q == nullptr || s == nullptr || r2 == nullptr || cols % 32 != 0 ||
        blockDim.x % 32 != 0 || (reinterpret_cast<unsigned long long>(src) & 15ull) != 0 ||
        (reinterpret_cast<unsigned long long>(q) & 15ull) != 0 ||
        (reinterpret_cast<unsigned long long>(r2) & 3ull) != 0) __trap();
    const unsigned long long blocks = static_cast<unsigned long long>(rows) * (cols / 32);
    const unsigned lane = threadIdx.x & 31u, pair = lane >> 1, half = lane & 1;
    const unsigned long long warp =
        (blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x) >> 5;
    const unsigned long long warp_stride =
        (gridDim.x * static_cast<unsigned long long>(blockDim.x)) >> 5;
    for (unsigned long long base = warp * 16; base < blocks; base += warp_stride * 16) {
        const unsigned long long b = base + pair;
        const bool valid = b < blocks;
        float v[16];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 w = valid
                ? reinterpret_cast<const uint4*>(src + b * 32 + half * 16)[c]
                : make_uint4(0, 0, 0, 0);
            const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[8 * c + 2 * i] = __uint_as_float(u[i] << 16);
                v[8 * c + 2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
            }
        }
        unsigned qq[4], ss, rr;
        v18_mxfp8_half_r2(v, half, qq, ss, rr);
        if (valid) {
            *reinterpret_cast<uint4*>(q + b * 32 + half * 16) =
                make_uint4(qq[0], qq[1], qq[2], qq[3]);
            if (half == 0) {
                s[b] = static_cast<unsigned char>(ss);
                r2[b] = rr;
            }
        }
    }
}

extern "C" __global__ void qwen4_mxfp8_dequant_rows_v17r2_e256_h2048_i512_k8(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ s,
    const unsigned* __restrict__ r2, __nv_bfloat16* __restrict__ out,
    unsigned int rows, unsigned int cols
) {
    if (q == nullptr || s == nullptr || r2 == nullptr || out == nullptr || cols % 32 != 0 ||
        (reinterpret_cast<unsigned long long>(r2) & 3ull) != 0) __trap();
    const unsigned long long values = static_cast<unsigned long long>(rows) * cols;
    const unsigned int groups_per_row = cols / 32;
    for (unsigned long long i = blockIdx.x * static_cast<unsigned long long>(blockDim.x) + threadIdx.x;
         i < values; i += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
        const unsigned long long row = i / cols;
        const unsigned int col = static_cast<unsigned int>(i - row * cols);
        const unsigned long long group = row * groups_per_row + col / 32;
        const unsigned int lane = col & 31u;
        float normalized = v10_e4m3_to_float(q[i]);
        const unsigned packed = r2[group];
        const unsigned rec0 = packed & 0xffffu;
        const unsigned rec1 = packed >> 16;
        if ((rec0 & 31u) == lane && (((rec0 >> 5) & 0xffu) & 0x7fu) != 0)
            normalized = __fadd_rn(normalized, v10_e4m3_to_float((rec0 >> 5) & 0xffu));
        if ((rec1 & 31u) == lane && (((rec1 >> 5) & 0xffu) & 0x7fu) != 0)
            normalized = __fadd_rn(normalized, v10_e4m3_to_float((rec1 >> 5) & 0xffu));
        const float scale = __int_as_float(static_cast<int>(s[group]) << 23);
        out[i] = __float2bfloat16(normalized * scale);
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_gateup_k32_v17_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ gate_packed_ptrs, const unsigned long long* __restrict__ gate_scale_ptrs,
    const float* __restrict__ gate_scale2_vals, unsigned char* __restrict__ out_q, unsigned char* __restrict__ out_s,
    const unsigned long long* __restrict__ up_packed_ptrs, const unsigned long long* __restrict__ up_scale_ptrs,
    const float* __restrict__ up_scale2_vals, const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_ids, const oi640::Contract* __restrict__ contract,
    const oi640::Workspace* __restrict__ workspace, int* status, unsigned int N, unsigned int K
) {
    v14_impl<true>(aq, as, gate_packed_ptrs, gate_scale_ptrs, gate_scale2_vals, up_packed_ptrs, up_scale_ptrs,
                   up_scale2_vals, nullptr, out_q, out_s, expert_offsets, sorted_token_ids, contract, workspace,
                   status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v17_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, __nv_bfloat16* __restrict__ C,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K
) {
    v14_impl<false>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, C, nullptr, nullptr,
                    expert_offsets, sorted_token_ids, contract, workspace, status, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v17q_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K) {
    v14_impl<false, 3>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
                       nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K, nullptr, nullptr,
                       slot_q, slot_s);
}

extern "C" __global__ __launch_bounds__(512, 1) void qwen4_moe_compact_t_gemm_k32_v17qr2_e256_h2048_i512_k8(
    const unsigned char* __restrict__ aq, const unsigned char* __restrict__ as,
    const unsigned long long* __restrict__ packed_ptrs, const unsigned long long* __restrict__ scale_ptrs,
    const float* __restrict__ scale2_vals, unsigned char* __restrict__ slot_q, unsigned char* __restrict__ slot_s,
    unsigned* __restrict__ slot_r2,
    const int* __restrict__ expert_offsets, const int* __restrict__ sorted_token_ids,
    const oi640::Contract* __restrict__ contract, const oi640::Workspace* __restrict__ workspace,
    int* status, unsigned int N, unsigned int K) {
    v14_impl<false, 4>(aq, as, packed_ptrs, scale_ptrs, scale2_vals, nullptr, nullptr, nullptr, nullptr, nullptr,
                       nullptr, expert_offsets, sorted_token_ids, contract, workspace, status, N, K, nullptr, nullptr,
                       slot_q, slot_s, slot_r2);
}

extern "C" __global__ void moe_unpermute_reduce_mxfp8_e256_h2048_i512_k8(
    const unsigned char* __restrict__ slot_q, const unsigned char* __restrict__ slot_s,
    __nv_bfloat16* __restrict__ output, const int* __restrict__ token_to_perm, const float* __restrict__ topk_weights,
    unsigned int hidden_size, unsigned int num_tokens, unsigned int topk
) {
    const unsigned int token = blockIdx.x;
    if (token >= num_tokens) return;
    if (hidden_size == 2560u && blockDim.x == 256u &&
        (reinterpret_cast<unsigned long long>(slot_q) & 3ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(output) & 7ull) == 0ull) {
        const unsigned int tid = threadIdx.x;
        const unsigned int c0 = tid * 4u, g0 = tid >> 3;
        const unsigned int c1 = 1024u + tid * 4u, g1 = 32u + (tid >> 3);
        const unsigned int c2 = 2048u + tid * 2u, g2 = 64u + (tid >> 4);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[2] = {0.0f, 0.0f};
        for (unsigned int k = 0; k < topk; ++k) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row = static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const unsigned char* const q_row = slot_q + row * 2560ull;
            const unsigned char* const s_row = slot_s + row * 80ull;

            const unsigned q0 = *reinterpret_cast<const unsigned*>(q_row + c0);
            const float sc0 = __int_as_float(static_cast<int>(s_row[g0]) << 23);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = v10_e4m3_to_float((q0 >> (8 * j)) & 0xffu) * sc0;
                acc0[j] += w * val;
            }

            const unsigned q1 = *reinterpret_cast<const unsigned*>(q_row + c1);
            const float sc1 = __int_as_float(static_cast<int>(s_row[g1]) << 23);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = v10_e4m3_to_float((q1 >> (8 * j)) & 0xffu) * sc1;
                acc1[j] += w * val;
            }

            const unsigned q2 = static_cast<unsigned>(*reinterpret_cast<const unsigned short*>(q_row + c2));
            const float sc2 = __int_as_float(static_cast<int>(s_row[g2]) << 23);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float val = v10_e4m3_to_float((q2 >> (8 * j)) & 0xffu) * sc2;
                acc2[j] += w * val;
            }
        }
        __nv_bfloat16* const out_row = output + static_cast<unsigned long long>(token) * 2560ull;
        *reinterpret_cast<uint2*>(out_row + c0) = make_uint2(
            v17_pack_bf162(acc0[0], acc0[1]), v17_pack_bf162(acc0[2], acc0[3]));
        *reinterpret_cast<uint2*>(out_row + c1) = make_uint2(
            v17_pack_bf162(acc1[0], acc1[1]), v17_pack_bf162(acc1[2], acc1[3]));
        *reinterpret_cast<unsigned*>(out_row + c2) = v17_pack_bf162(acc2[0], acc2[1]);
        return;
    }
    if (hidden_size == 2048 && blockDim.x == 256 && gridDim.x == num_tokens &&
        (reinterpret_cast<unsigned long long>(slot_q) & 3ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(output) & 7ull) == 0ull) {
        const unsigned int tid = threadIdx.x;
        const unsigned int c0 = tid * 4u, g0 = tid >> 3;
        const unsigned int c1 = 1024u + tid * 4u, g1 = 32u + (tid >> 3);
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned int k = 0; k < topk; ++k) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row = static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const unsigned char* const q_row = slot_q + row * 2048ull;
            const unsigned char* const s_row = slot_s + row * 64ull;

            const unsigned q0 = *reinterpret_cast<const unsigned*>(q_row + c0);
            const float sc0 = __int_as_float(static_cast<int>(s_row[g0]) << 23);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = v10_e4m3_to_float((q0 >> (8 * j)) & 0xffu) * sc0;
                acc0[j] += w * val;
            }

            const unsigned q1 = *reinterpret_cast<const unsigned*>(q_row + c1);
            const float sc1 = __int_as_float(static_cast<int>(s_row[g1]) << 23);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = v10_e4m3_to_float((q1 >> (8 * j)) & 0xffu) * sc1;
                acc1[j] += w * val;
            }
        }
        __nv_bfloat16* const out_row = output + static_cast<unsigned long long>(token) * 2048ull;
        *reinterpret_cast<uint2*>(out_row + c0) = make_uint2(
            v17_pack_bf162(acc0[0], acc0[1]), v17_pack_bf162(acc0[2], acc0[3]));
        *reinterpret_cast<uint2*>(out_row + c1) = make_uint2(
            v17_pack_bf162(acc1[0], acc1[1]), v17_pack_bf162(acc1[2], acc1[3]));
        return;
    }
    for (unsigned int c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int k = 0; k < topk; k++) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row = static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const float scale = __int_as_float(static_cast<int>(slot_s[row * (hidden_size / 32) + c / 32]) << 23);
            const float val = v10_e4m3_to_float(slot_q[row * hidden_size + c]) * scale;
            acc += w * val;
        }
        output[token * hidden_size + c] = __float2bfloat16(acc);
    }
}

extern "C" __global__ void moe_unpermute_reduce_mxfp8_r2_e256_h2048_i512_k8(
    const unsigned char* __restrict__ slot_q, const unsigned char* __restrict__ slot_s,
    const unsigned* __restrict__ slot_r2, __nv_bfloat16* __restrict__ output,
    const int* __restrict__ token_to_perm, const float* __restrict__ topk_weights,
    unsigned int hidden_size, unsigned int num_tokens, unsigned int topk
) {
    if ((hidden_size != 2560 && hidden_size != 2048) || blockDim.x != 256 || gridDim.x != num_tokens ||
        slot_q == nullptr || slot_s == nullptr || slot_r2 == nullptr || output == nullptr ||
        token_to_perm == nullptr || topk_weights == nullptr ||
        (reinterpret_cast<unsigned long long>(slot_r2) & 3ull) != 0) __trap();
    const unsigned int token = blockIdx.x;
    if (token >= num_tokens) return;
    if (hidden_size == 2560 &&
        (reinterpret_cast<unsigned long long>(slot_q) & 3ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(output) & 7ull) == 0ull) {
        const unsigned int tid = threadIdx.x;
        const unsigned int c0 = tid * 4u, g0 = tid >> 3, l0 = (tid & 7u) * 4u;
        const unsigned int c1 = 1024u + tid * 4u, g1 = 32u + (tid >> 3);
        const unsigned int c2 = 2048u + tid * 2u, g2 = 64u + (tid >> 4), l2 = (tid & 15u) * 2u;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc2[2] = {0.0f, 0.0f};
        for (unsigned int k = 0; k < topk; ++k) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row = static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const unsigned char* const q_row = slot_q + row * 2560ull;
            const unsigned char* const s_row = slot_s + row * 80ull;
            const unsigned* const r2_row = slot_r2 + row * 80ull;

            {
                const unsigned q0 = *reinterpret_cast<const unsigned*>(q_row + c0);
                const float sc0 = __int_as_float(static_cast<int>(s_row[g0]) << 23);
                const unsigned packed = r2_row[g0];
                const unsigned rec0 = packed & 0xffffu, rec1 = packed >> 16;
                const unsigned r0_lane = rec0 & 31u, r0_code = (rec0 >> 5) & 0xffu;
                const unsigned r1_lane = rec1 & 31u, r1_code = (rec1 >> 5) & 0xffu;
                const float r0_val = (r0_code & 0x7fu) != 0u ? v10_e4m3_to_float(r0_code) : 0.0f;
                const float r1_val = (r1_code & 0x7fu) != 0u ? v10_e4m3_to_float(r1_code) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned int lane = l0 + static_cast<unsigned int>(j);
                    float normalized = v10_e4m3_to_float((q0 >> (8 * j)) & 0xffu);
                    if (r0_lane == lane && (r0_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r0_val);
                    if (r1_lane == lane && (r1_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r1_val);
                    acc0[j] += w * (normalized * sc0);
                }
            }
            {
                const unsigned q1 = *reinterpret_cast<const unsigned*>(q_row + c1);
                const float sc1 = __int_as_float(static_cast<int>(s_row[g1]) << 23);
                const unsigned packed = r2_row[g1];
                const unsigned rec0 = packed & 0xffffu, rec1 = packed >> 16;
                const unsigned r0_lane = rec0 & 31u, r0_code = (rec0 >> 5) & 0xffu;
                const unsigned r1_lane = rec1 & 31u, r1_code = (rec1 >> 5) & 0xffu;
                const float r0_val = (r0_code & 0x7fu) != 0u ? v10_e4m3_to_float(r0_code) : 0.0f;
                const float r1_val = (r1_code & 0x7fu) != 0u ? v10_e4m3_to_float(r1_code) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned int lane = l0 + static_cast<unsigned int>(j);
                    float normalized = v10_e4m3_to_float((q1 >> (8 * j)) & 0xffu);
                    if (r0_lane == lane && (r0_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r0_val);
                    if (r1_lane == lane && (r1_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r1_val);
                    acc1[j] += w * (normalized * sc1);
                }
            }
            {
                const unsigned q2 = static_cast<unsigned>(*reinterpret_cast<const unsigned short*>(q_row + c2));
                const float sc2 = __int_as_float(static_cast<int>(s_row[g2]) << 23);
                const unsigned packed = r2_row[g2];
                const unsigned rec0 = packed & 0xffffu, rec1 = packed >> 16;
                const unsigned r0_lane = rec0 & 31u, r0_code = (rec0 >> 5) & 0xffu;
                const unsigned r1_lane = rec1 & 31u, r1_code = (rec1 >> 5) & 0xffu;
                const float r0_val = (r0_code & 0x7fu) != 0u ? v10_e4m3_to_float(r0_code) : 0.0f;
                const float r1_val = (r1_code & 0x7fu) != 0u ? v10_e4m3_to_float(r1_code) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned int lane = l2 + static_cast<unsigned int>(j);
                    float normalized = v10_e4m3_to_float((q2 >> (8 * j)) & 0xffu);
                    if (r0_lane == lane && (r0_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r0_val);
                    if (r1_lane == lane && (r1_code & 0x7fu) != 0u)
                        normalized = __fadd_rn(normalized, r1_val);
                    acc2[j] += w * (normalized * sc2);
                }
            }
        }
        __nv_bfloat16* const out_row = output + static_cast<unsigned long long>(token) * 2560ull;
        *reinterpret_cast<uint2*>(out_row + c0) = make_uint2(
            v17_pack_bf162(acc0[0], acc0[1]), v17_pack_bf162(acc0[2], acc0[3]));
        *reinterpret_cast<uint2*>(out_row + c1) = make_uint2(
            v17_pack_bf162(acc1[0], acc1[1]), v17_pack_bf162(acc1[2], acc1[3]));
        *reinterpret_cast<unsigned*>(out_row + c2) = v17_pack_bf162(acc2[0], acc2[1]);
        return;
    }
    const unsigned int groups_per_row = hidden_size / 32;
    for (unsigned int c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        float acc = 0.0f;
        const unsigned int lane = c & 31u;
        for (unsigned int k = 0; k < topk; k++) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row = static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const unsigned long long group = row * groups_per_row + c / 32;
            const float scale = __int_as_float(static_cast<int>(slot_s[group]) << 23);
            float normalized = v10_e4m3_to_float(slot_q[row * hidden_size + c]);
            const unsigned packed = slot_r2[group];
            const unsigned rec0 = packed & 0xffffu;
            const unsigned rec1 = packed >> 16;
            if ((rec0 & 31u) == lane && (((rec0 >> 5) & 0xffu) & 0x7fu) != 0)
                normalized = __fadd_rn(normalized, v10_e4m3_to_float((rec0 >> 5) & 0xffu));
            if ((rec1 & 31u) == lane && (((rec1 >> 5) & 0xffu) & 0x7fu) != 0)
                normalized = __fadd_rn(normalized, v10_e4m3_to_float((rec1 >> 5) & 0xffu));
            acc += w * (normalized * scale);
        }
        output[token * hidden_size + c] = __float2bfloat16(acc);
    }
}

extern "C" __global__ void moe_status_accumulate_err_e256_h2048_i512_k8(
    const int* __restrict__ routed_status,
    const int* __restrict__ shared_status,
    unsigned int* __restrict__ sticky_err
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && sticky_err != nullptr) {
        unsigned int mask = 0u;
        if (routed_status != nullptr) {
            const int st = routed_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (shared_status != nullptr) {
            const int st = shared_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (mask != 0u) atomicOr(sticky_err, mask);
    }
}

extern "C" __global__ void moe_unpermute_reduce_blend_mxfp8_bf16_e256_h2048_i512_k8(
    const unsigned char* __restrict__ slot_q,
    const unsigned char* __restrict__ slot_s,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ ss_ptr,
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    unsigned int hidden_size,
    unsigned int num_tokens,
    unsigned int topk,
    const int* __restrict__ routed_status,
    const int* __restrict__ shared_status,
    unsigned int* __restrict__ sticky_err
) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && sticky_err != nullptr) {
        unsigned int mask = 0u;
        if (routed_status != nullptr) {
            const int st = routed_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (shared_status != nullptr) {
            const int st = shared_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (mask != 0u) atomicOr(sticky_err, mask);
    }

    const unsigned int token = blockIdx.x;
    if (token >= num_tokens) return;

    const float gate = (ss_ptr != nullptr) ? ss_ptr[token] : 1.0f;

    if (hidden_size == 2048u && topk == 8u && blockDim.x == 32u && gridDim.y == 8u &&
        (reinterpret_cast<unsigned long long>(slot_q) & 7ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(shared_out) & 15ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(output) & 15ull) == 0ull) {
        const unsigned int lane = threadIdx.x;
        const unsigned int seg = blockIdx.y;
        const unsigned int col = seg * 256u + lane * 8u;
        const unsigned int g = (seg << 3) + (lane >> 2);

        int my_perm = 0;
        float my_w = 0.0f;
        if (lane < 8u) {
            my_perm = token_to_perm[token * 8u + lane];
            my_w = topk_weights[token * 8u + lane];
        }

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            const float w = __shfl_sync(0xffffffffu, my_w, static_cast<int>(k));
            if (w == 0.0f) continue;
            const unsigned long long row =
                static_cast<unsigned long long>(__shfl_sync(0xffffffffu, my_perm, static_cast<int>(k)));
            const unsigned char* const q_row = slot_q + row * 2048ull;
            const unsigned char* const s_row = slot_s + row * 64ull;
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_row + col);
            const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);

            const float2 f0 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.x & 0xffffu));
            const float2 f1 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.x >> 16));
            const float2 f2 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.y & 0xffffu));
            const float2 f3 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.y >> 16));

            acc[0] += w * (f0.x * sc);
            acc[1] += w * (f0.y * sc);
            acc[2] += w * (f1.x * sc);
            acc[3] += w * (f1.y * sc);
            acc[4] += w * (f2.x * sc);
            acc[5] += w * (f2.y * sc);
            acc[6] += w * (f3.x * sc);
            acc[7] += w * (f3.y * sc);
        }

        const __nv_bfloat16* const shared_row =
            shared_out + static_cast<unsigned long long>(token) * 2048ull;
        __nv_bfloat16* const out_row =
            output + static_cast<unsigned long long>(token) * 2048ull;
        const uint4 sh_raw = *reinterpret_cast<const uint4*>(shared_row + col);
        const unsigned sh_u[4] = {sh_raw.x, sh_raw.y, sh_raw.z, sh_raw.w};
        unsigned out_u[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float s0 = __uint_as_float(sh_u[p] << 16);
            const float s1 = __uint_as_float(sh_u[p] & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc[2 * p + 0]));
            const float o1 = __bfloat162float(__float2bfloat16(acc[2 * p + 1]));
            out_u[p] = v17_pack_bf162(o0 + gate * s0, o1 + gate * s1);
        }
        *reinterpret_cast<uint4*>(out_row + col) =
            make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
        return;
    }

    if (hidden_size == 2560u && topk == 10u && blockDim.x == 32u && gridDim.y == 10u &&
        (reinterpret_cast<unsigned long long>(slot_q) & 7ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(shared_out) & 15ull) == 0ull &&
        (reinterpret_cast<unsigned long long>(output) & 15ull) == 0ull) {
        const unsigned int lane = threadIdx.x;
        const unsigned int seg = blockIdx.y;
        const unsigned int col = seg * 256u + lane * 8u;
        const unsigned int g = (seg << 3) + (lane >> 2);

        int my_perm = 0;
        float my_w = 0.0f;
        if (lane < 10u) {
            my_perm = token_to_perm[token * 10u + lane];
            my_w = topk_weights[token * 10u + lane];
        }

        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned int k = 0u; k < 10u; ++k) {
            const float w = __shfl_sync(0xffffffffu, my_w, static_cast<int>(k));
            if (w == 0.0f) continue;
            const unsigned long long row =
                static_cast<unsigned long long>(__shfl_sync(0xffffffffu, my_perm, static_cast<int>(k)));
            const unsigned char* const q_row = slot_q + row * 2560ull;
            const unsigned char* const s_row = slot_s + row * 80ull;
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_row + col);
            const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);

            const float2 f0 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.x & 0xffffu));
            const float2 f1 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.x >> 16));
            const float2 f2 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.y & 0xffffu));
            const float2 f3 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q8.y >> 16));

            acc[0] += w * (f0.x * sc);
            acc[1] += w * (f0.y * sc);
            acc[2] += w * (f1.x * sc);
            acc[3] += w * (f1.y * sc);
            acc[4] += w * (f2.x * sc);
            acc[5] += w * (f2.y * sc);
            acc[6] += w * (f3.x * sc);
            acc[7] += w * (f3.y * sc);
        }

        const __nv_bfloat16* const shared_row =
            shared_out + static_cast<unsigned long long>(token) * 2560ull;
        __nv_bfloat16* const out_row =
            output + static_cast<unsigned long long>(token) * 2560ull;
        const uint4 sh_raw = *reinterpret_cast<const uint4*>(shared_row + col);
        const unsigned sh_u[4] = {sh_raw.x, sh_raw.y, sh_raw.z, sh_raw.w};
        unsigned out_u[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float s0 = __uint_as_float(sh_u[p] << 16);
            const float s1 = __uint_as_float(sh_u[p] & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc[2 * p + 0]));
            const float o1 = __bfloat162float(__float2bfloat16(acc[2 * p + 1]));
            out_u[p] = v17_pack_bf162(o0 + gate * s0, o1 + gate * s1);
        }
        *reinterpret_cast<uint4*>(out_row + col) =
            make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
        return;
    }

    const unsigned int stride = gridDim.y * blockDim.x;
    const unsigned int start_c = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned int groups_per_row = hidden_size / 32u;
    for (unsigned int c = start_c; c < hidden_size; c += stride) {
        float acc = 0.0f;
        for (unsigned int k = 0u; k < topk; ++k) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row =
                static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const float scale =
                __int_as_float(static_cast<int>(slot_s[row * groups_per_row + c / 32u]) << 23);
            const float val = v10_e4m3_to_float(slot_q[row * hidden_size + c]) * scale;
            acc += w * val;
        }
        const float o = __bfloat162float(__float2bfloat16(acc));
        const float s = __bfloat162float(shared_out[static_cast<unsigned long long>(token) * hidden_size + c]);
        output[static_cast<unsigned long long>(token) * hidden_size + c] =
            __float2bfloat16(o + gate * s);
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void moe_unpermute_reduce_blend_mxfp8_bf16_w4_e256_h2048_i512_k8(
    const unsigned char* __restrict__ slot_q,
    const unsigned char* __restrict__ slot_s,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ ss_ptr,
    __nv_bfloat16* __restrict__ output,
    const int* __restrict__ token_to_perm,
    const float* __restrict__ topk_weights,
    unsigned int hidden_size,
    unsigned int num_tokens,
    unsigned int topk,
    const int* __restrict__ routed_status,
    const int* __restrict__ shared_status,
    unsigned int* __restrict__ sticky_err
) {
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && sticky_err != nullptr) {
        unsigned int mask = 0u;
        if (routed_status != nullptr) {
            const int st = routed_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (shared_status != nullptr) {
            const int st = shared_status[0];
            if (st != oi640::PLANNED) {
                mask |= (st > 0 && st < 31) ? (1u << static_cast<unsigned int>(st)) : (1u << 31);
            }
        }
        if (mask != 0u) atomicOr(sticky_err, mask);
    }

    const unsigned int token = blockIdx.x;
    if (token >= num_tokens) return;

    const unsigned int tid = threadIdx.x;

    if (hidden_size == 2048u && topk == 8u && blockDim.x == 128u &&
        (gridDim.y == 4u || gridDim.y == 8u || gridDim.y == 16u)) {
        __shared__ int s_perm[8];
        __shared__ float s_w[8];
        __shared__ float s_gate;

        if (tid < 8u) {
            s_perm[tid] = token_to_perm[token * 8u + tid];
            s_w[tid] = topk_weights[token * 8u + tid];
        }
        if (tid == 0u) {
            s_gate = (ss_ptr != nullptr) ? ss_ptr[token] : 1.0f;
        }
        __syncthreads();

        const float gate = s_gate;
        const unsigned int seg = blockIdx.y;
        const __nv_bfloat16* const shared_row =
            shared_out + static_cast<unsigned long long>(token) * 2048ull;
        __nv_bfloat16* const out_row =
            output + static_cast<unsigned long long>(token) * 2048ull;

        if (gridDim.y == 4u &&
            (reinterpret_cast<unsigned long long>(slot_q) & 3ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(shared_out) & 7ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(output) & 7ull) == 0ull) {
            const unsigned int col = seg * 512u + tid * 4u;
            const unsigned int g = (seg << 4) + (tid >> 3);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 8u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const unsigned char* const q_row = slot_q + row * 2048ull;
                const unsigned char* const s_row = slot_s + row * 64ull;
                const unsigned q4 = *reinterpret_cast<const unsigned*>(q_row + col);
                const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);
                const float2 f0 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q4 & 0xffffu));
                const float2 f1 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q4 >> 16));
                acc0 += w * (f0.x * sc);
                acc1 += w * (f0.y * sc);
                acc2 += w * (f1.x * sc);
                acc3 += w * (f1.y * sc);
            }
            const uint2 sh_raw = *reinterpret_cast<const uint2*>(shared_row + col);
            const float s0 = __uint_as_float(sh_raw.x << 16);
            const float s1 = __uint_as_float(sh_raw.x & 0xffff0000u);
            const float s2 = __uint_as_float(sh_raw.y << 16);
            const float s3 = __uint_as_float(sh_raw.y & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc0));
            const float o1 = __bfloat162float(__float2bfloat16(acc1));
            const float o2 = __bfloat162float(__float2bfloat16(acc2));
            const float o3 = __bfloat162float(__float2bfloat16(acc3));
            *reinterpret_cast<uint2*>(out_row + col) = make_uint2(
                v17_pack_bf162(o0 + gate * s0, o1 + gate * s1),
                v17_pack_bf162(o2 + gate * s2, o3 + gate * s3));
            return;
        }

        if (gridDim.y == 8u &&
            (reinterpret_cast<unsigned long long>(slot_q) & 1ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(shared_out) & 3ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(output) & 3ull) == 0ull) {
            const unsigned int col = seg * 256u + tid * 2u;
            const unsigned int g = (seg << 3) + (tid >> 4);
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 8u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const unsigned char* const q_row = slot_q + row * 2048ull;
                const unsigned char* const s_row = slot_s + row * 64ull;
                const unsigned short q2 = *reinterpret_cast<const unsigned short*>(q_row + col);
                const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);
                const float2 f0 = v17_e4m3x2_to_float2(q2);
                acc0 += w * (f0.x * sc);
                acc1 += w * (f0.y * sc);
            }
            const unsigned sh_u = *reinterpret_cast<const unsigned*>(shared_row + col);
            const float s0 = __uint_as_float(sh_u << 16);
            const float s1 = __uint_as_float(sh_u & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc0));
            const float o1 = __bfloat162float(__float2bfloat16(acc1));
            *reinterpret_cast<unsigned*>(out_row + col) =
                v17_pack_bf162(o0 + gate * s0, o1 + gate * s1);
            return;
        }

        if (gridDim.y == 16u) {
            const unsigned int col = seg * 128u + tid;
            const unsigned int g = (seg << 2) + (tid >> 5);
            float acc = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 8u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const float sc = __int_as_float(static_cast<int>(slot_s[row * 64ull + g]) << 23);
                const float val = v10_e4m3_to_float(slot_q[row * 2048ull + col]) * sc;
                acc += w * val;
            }
            const float o = __bfloat162float(__float2bfloat16(acc));
            const float s = __bfloat162float(shared_row[col]);
            out_row[col] = __float2bfloat16(o + gate * s);
            return;
        }
    }

    if (hidden_size == 2560u && topk == 10u && blockDim.x == 128u &&
        (gridDim.y == 5u || gridDim.y == 10u || gridDim.y == 20u)) {
        __shared__ int s_perm[10];
        __shared__ float s_w[10];
        __shared__ float s_gate;

        if (tid < 10u) {
            s_perm[tid] = token_to_perm[token * 10u + tid];
            s_w[tid] = topk_weights[token * 10u + tid];
        }
        if (tid == 0u) {
            s_gate = (ss_ptr != nullptr) ? ss_ptr[token] : 1.0f;
        }
        __syncthreads();

        const float gate = s_gate;
        const unsigned int seg = blockIdx.y;
        const __nv_bfloat16* const shared_row =
            shared_out + static_cast<unsigned long long>(token) * 2560ull;
        __nv_bfloat16* const out_row =
            output + static_cast<unsigned long long>(token) * 2560ull;

        if (gridDim.y == 5u &&
            (reinterpret_cast<unsigned long long>(slot_q) & 3ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(shared_out) & 7ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(output) & 7ull) == 0ull) {
            const unsigned int col = seg * 512u + tid * 4u;
            const unsigned int g = (seg << 4) + (tid >> 3);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 10u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const unsigned char* const q_row = slot_q + row * 2560ull;
                const unsigned char* const s_row = slot_s + row * 80ull;
                const unsigned q4 = *reinterpret_cast<const unsigned*>(q_row + col);
                const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);
                const float2 f0 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q4 & 0xffffu));
                const float2 f1 = v17_e4m3x2_to_float2(static_cast<unsigned short>(q4 >> 16));
                acc0 += w * (f0.x * sc);
                acc1 += w * (f0.y * sc);
                acc2 += w * (f1.x * sc);
                acc3 += w * (f1.y * sc);
            }
            const uint2 sh_raw = *reinterpret_cast<const uint2*>(shared_row + col);
            const float s0 = __uint_as_float(sh_raw.x << 16);
            const float s1 = __uint_as_float(sh_raw.x & 0xffff0000u);
            const float s2 = __uint_as_float(sh_raw.y << 16);
            const float s3 = __uint_as_float(sh_raw.y & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc0));
            const float o1 = __bfloat162float(__float2bfloat16(acc1));
            const float o2 = __bfloat162float(__float2bfloat16(acc2));
            const float o3 = __bfloat162float(__float2bfloat16(acc3));
            *reinterpret_cast<uint2*>(out_row + col) = make_uint2(
                v17_pack_bf162(o0 + gate * s0, o1 + gate * s1),
                v17_pack_bf162(o2 + gate * s2, o3 + gate * s3));
            return;
        }

        if (gridDim.y == 10u &&
            (reinterpret_cast<unsigned long long>(slot_q) & 1ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(shared_out) & 3ull) == 0ull &&
            (reinterpret_cast<unsigned long long>(output) & 3ull) == 0ull) {
            const unsigned int col = seg * 256u + tid * 2u;
            const unsigned int g = (seg << 3) + (tid >> 4);
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 10u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const unsigned char* const q_row = slot_q + row * 2560ull;
                const unsigned char* const s_row = slot_s + row * 80ull;
                const unsigned short q2 = *reinterpret_cast<const unsigned short*>(q_row + col);
                const float sc = __int_as_float(static_cast<int>(s_row[g]) << 23);
                const float2 f0 = v17_e4m3x2_to_float2(q2);
                acc0 += w * (f0.x * sc);
                acc1 += w * (f0.y * sc);
            }
            const unsigned sh_u = *reinterpret_cast<const unsigned*>(shared_row + col);
            const float s0 = __uint_as_float(sh_u << 16);
            const float s1 = __uint_as_float(sh_u & 0xffff0000u);
            const float o0 = __bfloat162float(__float2bfloat16(acc0));
            const float o1 = __bfloat162float(__float2bfloat16(acc1));
            *reinterpret_cast<unsigned*>(out_row + col) =
                v17_pack_bf162(o0 + gate * s0, o1 + gate * s1);
            return;
        }

        if (gridDim.y == 20u) {
            const unsigned int col = seg * 128u + tid;
            const unsigned int g = (seg << 2) + (tid >> 5);
            float acc = 0.0f;
            #pragma unroll
            for (unsigned int k = 0u; k < 10u; ++k) {
                const float w = s_w[k];
                if (w == 0.0f) continue;
                const unsigned long long row = static_cast<unsigned long long>(s_perm[k]);
                const float sc = __int_as_float(static_cast<int>(slot_s[row * 80ull + g]) << 23);
                const float val = v10_e4m3_to_float(slot_q[row * 2560ull + col]) * sc;
                acc += w * val;
            }
            const float o = __bfloat162float(__float2bfloat16(acc));
            const float s = __bfloat162float(shared_row[col]);
            out_row[col] = __float2bfloat16(o + gate * s);
            return;
        }
    }

    const float gate = (ss_ptr != nullptr) ? ss_ptr[token] : 1.0f;
    const unsigned int stride = gridDim.y * blockDim.x;
    const unsigned int start_c = blockIdx.y * blockDim.x + tid;
    const unsigned int groups_per_row = hidden_size / 32u;
    for (unsigned int c = start_c; c < hidden_size; c += stride) {
        float acc = 0.0f;
        for (unsigned int k = 0u; k < topk; ++k) {
            const float w = topk_weights[token * topk + k];
            if (w == 0.0f) continue;
            const unsigned long long row =
                static_cast<unsigned long long>(token_to_perm[token * topk + k]);
            const float scale =
                __int_as_float(static_cast<int>(slot_s[row * groups_per_row + c / 32u]) << 23);
            const float val = v10_e4m3_to_float(slot_q[row * hidden_size + c]) * scale;
            acc += w * val;
        }
        const float o = __bfloat162float(__float2bfloat16(acc));
        const float s = __bfloat162float(shared_out[static_cast<unsigned long long>(token) * hidden_size + c]);
        output[static_cast<unsigned long long>(token) * hidden_size + c] =
            __float2bfloat16(o + gate * s);
    }
}
