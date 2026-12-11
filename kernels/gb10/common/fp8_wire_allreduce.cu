// SPDX-License-Identifier: AGPL-3.0-only

// FP8 E4M3 block-scaled activation wire kernels for TP/EP AllReduce.
//
// Wire packet layout for `count` BF16 elements (`num_blocks = (count + 127) / 128`):
//   [0 .. payload_offset)              : float32 block scales (`num_blocks` entries, 16-byte aligned)
//   [payload_offset .. payload_offset + count) : uint8 FP8 E4M3 payload (NaN-scrubbed)
//
// Cuts wire traffic by ~1.94x over BF16 on RoCE/PCIe multi-GPU collectives.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

static constexpr int FP8_WIRE_BLOCK_ELEMS = 128;
static constexpr float FP8_WIRE_E4M3_MAX = 448.0f;

__device__ __forceinline__ uint8_t fp8_wire_encode_e4m3(float v) {
    float clamped = fminf(fmaxf(v, -FP8_WIRE_E4M3_MAX), FP8_WIRE_E4M3_MAX);
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(clamped);
    uint8_t bits = *reinterpret_cast<const uint8_t*>(&q);
    // Scrub E4M3 NaN encodings (0x7F / 0xFF) to max finite magnitude (0x7E / 0xFE).
    if ((bits & 0x7Fu) == 0x7Fu) {
        bits = static_cast<uint8_t>((bits & 0x80u) | 0x7Eu);
    }
    return bits;
}

__device__ __forceinline__ float fp8_wire_decode_e4m3(uint8_t bits) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = bits;
    return float(q);
}

// One 128-thread block quantizes 128 BF16 elements into 1 FP32 scale + 128 FP8 E4M3 bytes.
extern "C" __global__ void fp8_wire_quant_bf16_to_e4m3(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ packet,
    int count,
    int payload_offset
) {
    __shared__ float s_amax[4];
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int idx = blk * FP8_WIRE_BLOCK_ELEMS + tid;

    float val = (idx < count) ? __bfloat162float(src[idx]) : 0.0f;
    float a = fabsf(val);

    // Warp reduction for block amax across 4 warps (128 threads).
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, offset));
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_amax[warp] = a;
    }
    __syncthreads();

    float block_amax = 0.0f;
    if (tid < 4) {
        block_amax = s_amax[tid];
    }
    block_amax = fmaxf(block_amax, __shfl_xor_sync(0xffffffffu, block_amax, 2));
    block_amax = fmaxf(block_amax, __shfl_xor_sync(0xffffffffu, block_amax, 1));
    if (tid == 0) {
        s_amax[0] = block_amax;
    }
    __syncthreads();

    float amax = s_amax[0];
    float scale = (amax > 0.0f) ? (amax / FP8_WIRE_E4M3_MAX) : 1.0f;
    float inv_scale = (amax > 0.0f) ? (FP8_WIRE_E4M3_MAX / amax) : 0.0f;

    if (tid == 0) {
        float* scales = reinterpret_cast<float*>(packet);
        scales[blk] = scale;
    }
    if (idx < count) {
        packet[payload_offset + idx] = fp8_wire_encode_e4m3(val * inv_scale);
    }
}

// Dequantizes `num_packets` FP8 E4M3 wire packets (skipping `skip_packet_idx`, or -1 for none)
// and accumulates them in FP32 into BF16 `dst`.
extern "C" __global__ void fp8_wire_dequant_add_e4m3_to_bf16(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ packets,
    int count,
    int payload_offset,
    int packet_stride,
    int num_packets,
    int skip_packet_idx
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    int blk = idx / FP8_WIRE_BLOCK_ELEMS;
    float acc = __bfloat162float(dst[idx]);
    for (int p = 0; p < num_packets; ++p) {
        if (p == skip_packet_idx) {
            continue;
        }
        const uint8_t* pkt = packets + static_cast<size_t>(p) * static_cast<size_t>(packet_stride);
        const float* scales = reinterpret_cast<const float*>(pkt);
        float s = scales[blk];
        uint8_t q = pkt[payload_offset + idx];
        acc += fp8_wire_decode_e4m3(q) * s;
    }
    dst[idx] = __float2bfloat16(acc);
}
