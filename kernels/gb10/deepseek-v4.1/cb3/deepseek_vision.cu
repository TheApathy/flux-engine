// SPDX-License-Identifier: AGPL-3.0-only
// Architecture equations reimplemented from DeepSeek's MIT reference:
// DeepSeek-V4-Flash-Vision-Exp@6821d6ad3681a4b137b066b76094fa82ebd0a380.
#include <cuda_bf16.h>
#include <math.h>

extern "C" __global__ __launch_bounds__(256) void deepseek_vision_rms_norm(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, unsigned hidden, float eps) {
    if (hidden == 0 || blockDim.x != 256) return;
    __shared__ float reduction[256];
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    float sum = 0.0f;
    for (unsigned c = tid; c < hidden; c += 256) {
        float x = __bfloat162float(input[(unsigned long long)row * hidden + c]);
        sum += x * x;
    }
    reduction[tid] = sum;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (tid < step) reduction[tid] += reduction[tid + step];
        __syncthreads();
    }
    const float inv = rsqrtf(reduction[0] / hidden + eps);
    for (unsigned c = tid; c < hidden; c += 256) {
        float x = __bfloat162float(input[(unsigned long long)row * hidden + c]);
        output[(unsigned long long)row * hidden + c] =
            __float2bfloat16_rn((x * inv) * __bfloat162float(weight[c]));
    }
}

extern "C" __global__ void deepseek_vision_add(
    __nv_bfloat16* dst, const __nv_bfloat16* src, unsigned n) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

extern "C" __global__ void deepseek_vision_swiglu(
    const __nv_bfloat16* input, __nv_bfloat16* output, unsigned rows, unsigned width) {
    if (width == 0) return;
    unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    unsigned long long total = (unsigned long long)rows * width;
    if (i >= total) return;
    unsigned long long row = i / width, col = i % width;
    float gate = __bfloat162float(input[row * 2ULL * width + col]);
    float up = __bfloat162float(input[row * 2ULL * width + width + col]);
    // PyTorch's unfused F.silu(gate) * up materializes a BF16 SiLU result.
    float activated = __bfloat162float(__float2bfloat16_rn(gate / (1.0f + expf(-gate))));
    output[i] = __float2bfloat16_rn(activated * up);
}

extern "C" __global__ void deepseek_vision_gelu(__nv_bfloat16* input, unsigned n) {
    unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float x = __bfloat162float(input[i]);
        input[i] = __float2bfloat16_rn(0.5f * x * (1.0f + erff(x * 0.7071067811865475244f)));
    }
}

extern "C" __global__ void deepseek_vision_rope(
    const __nv_bfloat16* qkv, __nv_bfloat16* query, __nv_bfloat16* key,
    __nv_bfloat16* value, const float* angles, unsigned patches, unsigned heads, unsigned dim) {
    const unsigned half = dim / 2;
    if (half == 0 || heads == 0) return;
    const unsigned long long hidden = (unsigned long long)heads * dim;
    const unsigned long long total = (unsigned long long)patches * heads * half;
    unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= total) return;
    const unsigned long long col = i % half;
    const unsigned long long head = (i / half) % heads;
    const unsigned long long row = i / ((unsigned long long)half * heads);
    const unsigned long long src = row * 3ULL * hidden + head * dim + col;
    const unsigned long long dst = (head * patches + row) * dim + col;
    const float co = angles[row * dim + col];
    const float si = angles[row * dim + half + col];
    float q1 = __bfloat162float(qkv[src]), q2 = __bfloat162float(qkv[src + half]);
    float k1 = __bfloat162float(qkv[src + hidden]), k2 = __bfloat162float(qkv[src + hidden + half]);
    // Explicit products preserve the reference's FP32 multiply boundaries.
    query[dst] = __float2bfloat16_rn(__fmul_rn(q1, co) - __fmul_rn(q2, si));
    query[dst + half] = __float2bfloat16_rn(__fmul_rn(q2, co) + __fmul_rn(q1, si));
    key[dst] = __float2bfloat16_rn(__fmul_rn(k1, co) - __fmul_rn(k2, si));
    key[dst + half] = __float2bfloat16_rn(__fmul_rn(k2, co) + __fmul_rn(k1, si));
    const unsigned long long vdst = head * dim * patches + col * patches + row;
    value[vdst] = qkv[src + 2ULL * hidden];
    value[vdst + (unsigned long long)half * patches] = qkv[src + 2ULL * hidden + half];
}

extern "C" __global__ __launch_bounds__(256) void deepseek_vision_softmax(
    const float* scores, float* probs, unsigned columns, float scale) {
    if (columns == 0 || blockDim.x != 256) return;
    __shared__ float reduction[256];
    const unsigned tid = threadIdx.x;
    const unsigned long long row = (unsigned long long)blockIdx.x * columns;
    float maximum = -INFINITY;
    for (unsigned c = tid; c < columns; c += 256) maximum = fmaxf(maximum, scores[row + c] * scale);
    reduction[tid] = maximum;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (tid < s) reduction[tid] = fmaxf(reduction[tid], reduction[tid + s]);
        __syncthreads();
    }
    maximum = reduction[0];
    // All threads must read maximum before reusing the reduction buffer.
    __syncthreads();
    if (!isfinite(maximum)) {
        for (unsigned c = tid; c < columns; c += 256) probs[row + c] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (unsigned c = tid; c < columns; c += 256) sum += expf(scores[row + c] * scale - maximum);
    reduction[tid] = sum;
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (tid < s) reduction[tid] += reduction[tid + s];
        __syncthreads();
    }
    const float denom = reduction[0];
    if (!(denom > 0.0f) || !isfinite(denom)) {
        for (unsigned c = tid; c < columns; c += 256) probs[row + c] = 0.0f;
        return;
    }
    const float inv = 1.0f / denom;
    for (unsigned c = tid; c < columns; c += 256)
        probs[row + c] = expf(scores[row + c] * scale - maximum) * inv;
}

extern "C" __global__ void deepseek_vision_unfold(
    const __nv_bfloat16* input, __nv_bfloat16* output,
    unsigned gh, unsigned gw, unsigned hidden, unsigned ratio) {
    if (ratio == 0 || hidden == 0) return;
    unsigned long long i = (unsigned long long)blockIdx.x * 256 + threadIdx.x;
    const unsigned long long oh = ((unsigned long long)gh + ratio - 1) / ratio;
    const unsigned long long ow = ((unsigned long long)gw + ratio - 1) / ratio;
    const unsigned long long rr = (unsigned long long)ratio * ratio;
    const unsigned long long width = (unsigned long long)hidden * rr;
    const unsigned long long total = oh * ow * width;
    if (i >= total) return;
    const unsigned long long row = i / width;
    const unsigned long long rem_w = i % width;
    const unsigned long long c = rem_w / rr;
    const unsigned long long rem_r = rem_w % rr;
    const unsigned long long dy = rem_r / ratio, dx = rem_r % ratio;
    const unsigned long long y = (row / ow) * ratio + dy, x = (row % ow) * ratio + dx;
    output[i] = y < gh && x < gw
        ? input[(y * gw + x) * hidden + c] : __float2bfloat16(0.0f);
}
