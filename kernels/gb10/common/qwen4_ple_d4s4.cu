// SPDX-License-Identifier: AGPL-3.0-only

// qwen4_ple_d4s4: gather + dequantize D4S4 (~2.125 bpw) Qwen4 PLE rows to BF16.
//
// Format (produced by repro-kit/scripts/repack_qwen4_ple_d4s4.py, mirrored by
// crates/spark-model/src/layers/qwen4_ple/d4s4.rs):
//   codes  [table_rows, padded_width / 4]   u8 index into the 256-entry D4 codebook
//   scales [table_rows, padded_width / 64]  E4M3FN group scale (one per 64 columns)
//   global_scale                            per-tensor f32
//
// Decode contract (bit-exact with the Python and Rust references):
//   s = f32(e4m3(scale)) * global_scale                       (RNE multiply)
//   hadamard == 0 : x[j] = f32(cb[code][j % 4]) * s
//   hadamard == 64: h = FWHT64 over the group's integer codebook coordinates
//                   x[j] = f32(h[j]) * (s * 0.125f)
//   out = bf16_rne(x)
// The FWHT runs on int32, so it is exact; all float ops use explicit _rn
// intrinsics so the compiler cannot contract them into FMAs.
//
// Codebook: integer 4-vectors with an even coordinate sum (D4 checkerboard
// lattice), sorted by (norm_sq, c0, c1, c2, c3), first 256 kept. The table
// below is checked against the generator by both the Python and Rust tests.
//
// Grid:  (n_rows, ceil(padded_width / 64 / D4S4_WARPS_PER_BLOCK), 1)
// Block: (32 * D4S4_WARPS_PER_BLOCK, 1, 1)
// One warp decodes one 64-column group; lane l owns columns 2l and 2l + 1.

#include <cuda_bf16.h>

#define D4S4_WARPS_PER_BLOCK 4
#define D4S4_GROUP 64
#define D4S4_CODES_PER_GROUP 16
#define D4S4_CODEBOOK_ENTRIES 256

// BEGIN D4_CODEBOOK
__constant__ char4 kD4Codebook[D4S4_CODEBOOK_ENTRIES] = {
    {0, 0, 0, 0}, {-1, -1, 0, 0}, {-1, 0, -1, 0}, {-1, 0, 0, -1},
    {-1, 0, 0, 1}, {-1, 0, 1, 0}, {-1, 1, 0, 0}, {0, -1, -1, 0},
    {0, -1, 0, -1}, {0, -1, 0, 1}, {0, -1, 1, 0}, {0, 0, -1, -1},
    {0, 0, -1, 1}, {0, 0, 1, -1}, {0, 0, 1, 1}, {0, 1, -1, 0},
    {0, 1, 0, -1}, {0, 1, 0, 1}, {0, 1, 1, 0}, {1, -1, 0, 0},
    {1, 0, -1, 0}, {1, 0, 0, -1}, {1, 0, 0, 1}, {1, 0, 1, 0},
    {1, 1, 0, 0}, {-2, 0, 0, 0}, {-1, -1, -1, -1}, {-1, -1, -1, 1},
    {-1, -1, 1, -1}, {-1, -1, 1, 1}, {-1, 1, -1, -1}, {-1, 1, -1, 1},
    {-1, 1, 1, -1}, {-1, 1, 1, 1}, {0, -2, 0, 0}, {0, 0, -2, 0},
    {0, 0, 0, -2}, {0, 0, 0, 2}, {0, 0, 2, 0}, {0, 2, 0, 0},
    {1, -1, -1, -1}, {1, -1, -1, 1}, {1, -1, 1, -1}, {1, -1, 1, 1},
    {1, 1, -1, -1}, {1, 1, -1, 1}, {1, 1, 1, -1}, {1, 1, 1, 1},
    {2, 0, 0, 0}, {-2, -1, -1, 0}, {-2, -1, 0, -1}, {-2, -1, 0, 1},
    {-2, -1, 1, 0}, {-2, 0, -1, -1}, {-2, 0, -1, 1}, {-2, 0, 1, -1},
    {-2, 0, 1, 1}, {-2, 1, -1, 0}, {-2, 1, 0, -1}, {-2, 1, 0, 1},
    {-2, 1, 1, 0}, {-1, -2, -1, 0}, {-1, -2, 0, -1}, {-1, -2, 0, 1},
    {-1, -2, 1, 0}, {-1, -1, -2, 0}, {-1, -1, 0, -2}, {-1, -1, 0, 2},
    {-1, -1, 2, 0}, {-1, 0, -2, -1}, {-1, 0, -2, 1}, {-1, 0, -1, -2},
    {-1, 0, -1, 2}, {-1, 0, 1, -2}, {-1, 0, 1, 2}, {-1, 0, 2, -1},
    {-1, 0, 2, 1}, {-1, 1, -2, 0}, {-1, 1, 0, -2}, {-1, 1, 0, 2},
    {-1, 1, 2, 0}, {-1, 2, -1, 0}, {-1, 2, 0, -1}, {-1, 2, 0, 1},
    {-1, 2, 1, 0}, {0, -2, -1, -1}, {0, -2, -1, 1}, {0, -2, 1, -1},
    {0, -2, 1, 1}, {0, -1, -2, -1}, {0, -1, -2, 1}, {0, -1, -1, -2},
    {0, -1, -1, 2}, {0, -1, 1, -2}, {0, -1, 1, 2}, {0, -1, 2, -1},
    {0, -1, 2, 1}, {0, 1, -2, -1}, {0, 1, -2, 1}, {0, 1, -1, -2},
    {0, 1, -1, 2}, {0, 1, 1, -2}, {0, 1, 1, 2}, {0, 1, 2, -1},
    {0, 1, 2, 1}, {0, 2, -1, -1}, {0, 2, -1, 1}, {0, 2, 1, -1},
    {0, 2, 1, 1}, {1, -2, -1, 0}, {1, -2, 0, -1}, {1, -2, 0, 1},
    {1, -2, 1, 0}, {1, -1, -2, 0}, {1, -1, 0, -2}, {1, -1, 0, 2},
    {1, -1, 2, 0}, {1, 0, -2, -1}, {1, 0, -2, 1}, {1, 0, -1, -2},
    {1, 0, -1, 2}, {1, 0, 1, -2}, {1, 0, 1, 2}, {1, 0, 2, -1},
    {1, 0, 2, 1}, {1, 1, -2, 0}, {1, 1, 0, -2}, {1, 1, 0, 2},
    {1, 1, 2, 0}, {1, 2, -1, 0}, {1, 2, 0, -1}, {1, 2, 0, 1},
    {1, 2, 1, 0}, {2, -1, -1, 0}, {2, -1, 0, -1}, {2, -1, 0, 1},
    {2, -1, 1, 0}, {2, 0, -1, -1}, {2, 0, -1, 1}, {2, 0, 1, -1},
    {2, 0, 1, 1}, {2, 1, -1, 0}, {2, 1, 0, -1}, {2, 1, 0, 1},
    {2, 1, 1, 0}, {-2, -2, 0, 0}, {-2, 0, -2, 0}, {-2, 0, 0, -2},
    {-2, 0, 0, 2}, {-2, 0, 2, 0}, {-2, 2, 0, 0}, {0, -2, -2, 0},
    {0, -2, 0, -2}, {0, -2, 0, 2}, {0, -2, 2, 0}, {0, 0, -2, -2},
    {0, 0, -2, 2}, {0, 0, 2, -2}, {0, 0, 2, 2}, {0, 2, -2, 0},
    {0, 2, 0, -2}, {0, 2, 0, 2}, {0, 2, 2, 0}, {2, -2, 0, 0},
    {2, 0, -2, 0}, {2, 0, 0, -2}, {2, 0, 0, 2}, {2, 0, 2, 0},
    {2, 2, 0, 0}, {-3, -1, 0, 0}, {-3, 0, -1, 0}, {-3, 0, 0, -1},
    {-3, 0, 0, 1}, {-3, 0, 1, 0}, {-3, 1, 0, 0}, {-2, -2, -1, -1},
    {-2, -2, -1, 1}, {-2, -2, 1, -1}, {-2, -2, 1, 1}, {-2, -1, -2, -1},
    {-2, -1, -2, 1}, {-2, -1, -1, -2}, {-2, -1, -1, 2}, {-2, -1, 1, -2},
    {-2, -1, 1, 2}, {-2, -1, 2, -1}, {-2, -1, 2, 1}, {-2, 1, -2, -1},
    {-2, 1, -2, 1}, {-2, 1, -1, -2}, {-2, 1, -1, 2}, {-2, 1, 1, -2},
    {-2, 1, 1, 2}, {-2, 1, 2, -1}, {-2, 1, 2, 1}, {-2, 2, -1, -1},
    {-2, 2, -1, 1}, {-2, 2, 1, -1}, {-2, 2, 1, 1}, {-1, -3, 0, 0},
    {-1, -2, -2, -1}, {-1, -2, -2, 1}, {-1, -2, -1, -2}, {-1, -2, -1, 2},
    {-1, -2, 1, -2}, {-1, -2, 1, 2}, {-1, -2, 2, -1}, {-1, -2, 2, 1},
    {-1, -1, -2, -2}, {-1, -1, -2, 2}, {-1, -1, 2, -2}, {-1, -1, 2, 2},
    {-1, 0, -3, 0}, {-1, 0, 0, -3}, {-1, 0, 0, 3}, {-1, 0, 3, 0},
    {-1, 1, -2, -2}, {-1, 1, -2, 2}, {-1, 1, 2, -2}, {-1, 1, 2, 2},
    {-1, 2, -2, -1}, {-1, 2, -2, 1}, {-1, 2, -1, -2}, {-1, 2, -1, 2},
    {-1, 2, 1, -2}, {-1, 2, 1, 2}, {-1, 2, 2, -1}, {-1, 2, 2, 1},
    {-1, 3, 0, 0}, {0, -3, -1, 0}, {0, -3, 0, -1}, {0, -3, 0, 1},
    {0, -3, 1, 0}, {0, -1, -3, 0}, {0, -1, 0, -3}, {0, -1, 0, 3},
    {0, -1, 3, 0}, {0, 0, -3, -1}, {0, 0, -3, 1}, {0, 0, -1, -3},
    {0, 0, -1, 3}, {0, 0, 1, -3}, {0, 0, 1, 3}, {0, 0, 3, -1},
    {0, 0, 3, 1}, {0, 1, -3, 0}, {0, 1, 0, -3}, {0, 1, 0, 3},
    {0, 1, 3, 0}, {0, 3, -1, 0}, {0, 3, 0, -1}, {0, 3, 0, 1},
    {0, 3, 1, 0}, {1, -3, 0, 0}, {1, -2, -2, -1}, {1, -2, -2, 1},
};
// END D4_CODEBOOK

// Exact E4M3FN byte -> f32 (0x7f / 0xff decode to NaN; the repacker never emits them).
__device__ __forceinline__ float d4s4_e4m3_to_f32(unsigned int b) {
    const unsigned int sign = (b & 0x80u) << 24;
    const unsigned int exp = (b >> 3) & 0x0Fu;
    const unsigned int mant = b & 0x07u;
    float mag;
    if (exp == 0u) {
        mag = __fmul_rn((float)mant, 0.001953125f);  // mant * 2^-9, exact
    } else if (exp == 15u && mant == 7u) {
        mag = __int_as_float(0x7fc00000);
    } else {
        mag = __int_as_float((int)(((exp + 120u) << 23) | (mant << 20)));
    }
    return __int_as_float(__float_as_int(mag) | (int)sign);
}

extern "C" __global__ void qwen4_ple_d4s4_gather_bf16(
    const unsigned int* __restrict__ row_ids,  // [n_rows] PLE table rows to gather
    const unsigned char* __restrict__ codes,   // [table_rows, padded_width / 4]
    const unsigned char* __restrict__ scales,  // [table_rows, padded_width / 64]
    __nv_bfloat16* __restrict__ out,           // [n_rows, out_stride]
    float global_scale,
    unsigned int table_rows,
    unsigned int width,         // logical columns written per row
    unsigned int padded_width,  // multiple of 64
    unsigned int out_stride,    // elements between output rows (>= width)
    unsigned int hadamard       // 0 or 64
) {
    __shared__ char4 codebook[D4S4_CODEBOOK_ENTRIES];
    for (unsigned int i = threadIdx.x; i < D4S4_CODEBOOK_ENTRIES; i += blockDim.x) {
        codebook[i] = kD4Codebook[i];
    }
    __syncthreads();

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int group = blockIdx.y * D4S4_WARPS_PER_BLOCK + (threadIdx.x >> 5);
    const unsigned int n_groups = padded_width / D4S4_GROUP;
    if (group >= n_groups) {
        return;  // whole warp exits together: no shuffle participates
    }
    const unsigned int out_row = blockIdx.x;
    const unsigned int row = row_ids[out_row];
    const unsigned int col = group * D4S4_GROUP + 2u * lane;

    float x0 = 0.0f;
    float x1 = 0.0f;
    if (row < table_rows) {
        const unsigned long long code_stride = padded_width / 4u;
        const unsigned char code =
            codes[(unsigned long long)row * code_stride + group * D4S4_CODES_PER_GROUP + (lane >> 1)];
        const char4 c = codebook[code];
        int e0 = (lane & 1u) ? (int)c.z : (int)c.x;
        int e1 = (lane & 1u) ? (int)c.w : (int)c.y;

        const float s = __fmul_rn(
            d4s4_e4m3_to_f32(scales[(unsigned long long)row * n_groups + group]), global_scale);
        float t = s;
        if (hadamard == 64u) {
            // Stride 1 lives inside the lane; strides 2..32 pair lane with lane ^ (stride / 2).
            const int lo = e0 + e1;
            const int hi = e0 - e1;
            e0 = lo;
            e1 = hi;
#pragma unroll
            for (unsigned int mask = 1u; mask < 32u; mask <<= 1) {
                const int o0 = __shfl_xor_sync(0xffffffffu, e0, (int)mask);
                const int o1 = __shfl_xor_sync(0xffffffffu, e1, (int)mask);
                const bool upper = (lane & mask) != 0u;
                e0 = upper ? (o0 - e0) : (e0 + o0);
                e1 = upper ? (o1 - e1) : (e1 + o1);
            }
            t = __fmul_rn(s, 0.125f);
        }
        x0 = __fmul_rn((float)e0, t);
        x1 = __fmul_rn((float)e1, t);
    }

    __nv_bfloat16* dst = out + (unsigned long long)out_row * out_stride;
    if (col < width) {
        dst[col] = __float2bfloat16_rn(x0);
    }
    if (col + 1u < width) {
        dst[col + 1u] = __float2bfloat16_rn(x1);
    }
}
