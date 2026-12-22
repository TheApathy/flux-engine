// SPDX-License-Identifier: AGPL-3.0-only
// GLM-5.3 KDA strict-F32 gated RMSNorm output boundary.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define GLM53_KDA_HEADS 64U
#define GLM53_KDA_HEAD_DIM 128U
#define GLM53_KDA_QKV_DIM (GLM53_KDA_HEADS * GLM53_KDA_HEAD_DIM)
#define GLM53_ELEMENT_THREADS 256U

// One block owns one logit row. The tie comparison is explicit because the
// usual lane-first reduction does not preserve the CPU oracle's first-index
// rule when equal maxima fall in different 1024-stride lanes. The selected
// value is published with the index so the host can reject NaN/Inf-only rows
// after copying a bounded 64-byte receipt rather than all 2.48 MiB of logits.
extern "C" __global__ void __launch_bounds__(1024, 1)
atlas_glm53_argmax_bf16_rows(
        const __nv_bfloat16 * __restrict__ logits,
        unsigned int * __restrict__ out_indices,
        float * __restrict__ out_values,
        unsigned int rows, unsigned int columns) {
    if (rows == 0U || rows > 8U || columns != 154880U ||
        blockDim.x != 1024U || blockIdx.x >= rows) {
        return;
    }
    const unsigned int row = blockIdx.x;
    const unsigned long long base = (unsigned long long) row * columns;
    float best = -INFINITY;
    unsigned int best_index = 0U;
    for (unsigned int index = threadIdx.x; index < columns; index += blockDim.x) {
        const float candidate = __bfloat162float(logits[base + index]);
        if (candidate > best || (candidate == best && index < best_index)) {
            best = candidate;
            best_index = index;
        }
    }
    __shared__ float shared_values[1024];
    __shared__ unsigned int shared_indices[1024];
    shared_values[threadIdx.x] = best;
    shared_indices[threadIdx.x] = best_index;
    __syncthreads();
    for (unsigned int stride = 512U; stride != 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            const float candidate = shared_values[threadIdx.x + stride];
            const unsigned int candidate_index = shared_indices[threadIdx.x + stride];
            best = shared_values[threadIdx.x];
            best_index = shared_indices[threadIdx.x];
            if (candidate > best ||
                (candidate == best && candidate_index < best_index)) {
                shared_values[threadIdx.x] = candidate;
                shared_indices[threadIdx.x] = candidate_index;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        out_indices[row] = shared_indices[0];
        out_values[row] = shared_values[0];
    }
}

// EXL3's combined projection is row-major [tokens, 3, qkv_dim]. The conv and
// recurrence contracts use three dense [tokens, qkv_dim] planes, so split the
// row-major result explicitly for a multi-token verifier chunk.
extern "C" __global__ void __launch_bounds__(GLM53_ELEMENT_THREADS, 1)
atlas_glm53_kda_split_qkv(
        const __nv_bfloat16 * __restrict__ combined,
        __nv_bfloat16 * __restrict__ query,
        __nv_bfloat16 * __restrict__ key,
        __nv_bfloat16 * __restrict__ value,
        unsigned int tokens) {
    if (tokens == 0U || tokens > 8192U) return;
    const unsigned long long values =
        (unsigned long long) tokens * GLM53_KDA_QKV_DIM;
    unsigned long long index =
        (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long) gridDim.x * blockDim.x;
    for (; index < values; index += stride) {
        const unsigned long long token = index / GLM53_KDA_QKV_DIM;
        const unsigned long long column = index % GLM53_KDA_QKV_DIM;
        const unsigned long long base = token * 3ULL * GLM53_KDA_QKV_DIM + column;
        query[index] = combined[base];
        key[index] = combined[base + GLM53_KDA_QKV_DIM];
        value[index] = combined[base + 2ULL * GLM53_KDA_QKV_DIM];
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_ELEMENT_THREADS, 6)
atlas_glm53_kda_forget_gate(
        const __nv_bfloat16 * __restrict__ projected,
        const float * __restrict__ dt_bias,
        const float * __restrict__ a_log,
        float * __restrict__ output,
        unsigned int tokens, unsigned int heads,
        unsigned int head_dim, float lower_bound) {
    if (tokens == 0U || heads != GLM53_KDA_HEADS ||
        head_dim != GLM53_KDA_HEAD_DIM || lower_bound != -5.0f) {
        return;
    }
    const unsigned long long values =
        (unsigned long long) tokens * GLM53_KDA_QKV_DIM;
    unsigned long long index =
        (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long) gridDim.x * blockDim.x;
    for (; index < values; index += stride) {
        const unsigned int column = (unsigned int) (index & (GLM53_KDA_QKV_DIM - 1U));
        const unsigned int head = column >> 7U;
        const float g = __bfloat162float(projected[index]) + __ldg(&dt_bias[column]);
        // `ssm_a` holds -exp(A_log), folded at conversion time (the
        // kimi-linear/kimi-k3 convention the checkpoint follows), so
        // exp(A_log) == -ssm_a. Calling expf() here exponentiates a value that
        // was already exponentiated: with ssm_a averaging about -4.94 that is
        // exp(-4.94)=0.007 in place of 4.94, a ~700x error that pins every
        // sigmoid near 0.5 and flattens the output distribution.
        const float scaled = -__ldg(&a_log[head]) * g;
        const float sigmoid = 1.0f / (1.0f + expf(-scaled));
        output[index] = lower_bound * sigmoid;
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_ELEMENT_THREADS, 1)
atlas_glm53_kda_beta_sigmoid(
        const __nv_bfloat16 * __restrict__ projected,
        __nv_bfloat16 * __restrict__ output,
        unsigned int tokens, unsigned int heads) {
    if (tokens == 0U || heads != GLM53_KDA_HEADS) {
        return;
    }
    const unsigned long long values =
        (unsigned long long) tokens * GLM53_KDA_HEADS;
    unsigned long long index =
        (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long stride =
        (unsigned long long) gridDim.x * blockDim.x;
    for (; index < values; index += stride) {
        const float value = __bfloat162float(projected[index]);
        output[index] = __float2bfloat16_rn(
            1.0f / (1.0f + expf(-value)));
    }
}

extern "C" __global__ void __launch_bounds__(GLM53_KDA_HEAD_DIM, 1)
atlas_glm53_kda_decode(
        float * __restrict__ state,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int batch, unsigned int heads,
        unsigned int key_dim, unsigned int value_dim, float l2_epsilon) {
    if (batch == 0U || heads != GLM53_KDA_HEADS ||
        key_dim != GLM53_KDA_HEAD_DIM || value_dim != GLM53_KDA_HEAD_DIM ||
        l2_epsilon != 1.0e-6f) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= batch * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int column = threadIdx.x;
    const unsigned long long vector_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM;
    const unsigned long long state_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;

    __shared__ float q_values[GLM53_KDA_HEAD_DIM];
    __shared__ float k_values[GLM53_KDA_HEAD_DIM];
    __shared__ float decay[GLM53_KDA_HEAD_DIM];
    __shared__ float q_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float k_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float q_norm;
    __shared__ float k_norm;

    const float q = __bfloat162float(query[vector_base + column]);
    const float k = __bfloat162float(key[vector_base + column]);
    q_values[column] = q;
    k_values[column] = k;
    decay[column] = expf(log_decay[vector_base + column]);
    q_squares[column] = q * q;
    k_squares[column] = k * k;
    __syncthreads();
    for (unsigned int stride = GLM53_KDA_HEAD_DIM / 2U;
         stride > 0U; stride >>= 1U) {
        if (column < stride) {
            q_squares[column] += q_squares[column + stride];
            k_squares[column] += k_squares[column + stride];
        }
        __syncthreads();
    }
    if (column == 0U) {
        q_norm = sqrtf(q_squares[0] + l2_epsilon);
        k_norm = sqrtf(k_squares[0] + l2_epsilon);
    }
    __syncthreads();
    q_values[column] =
        (q_values[column] / q_norm) * (1.0f / sqrtf(128.0f));
    k_values[column] = k_values[column] / k_norm;
    __syncthreads();

    float memory = 0.0f;
    #pragma unroll 4
    for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
        #pragma unroll
        for (unsigned int inner = 0; inner < 4U; ++inner) {
            const unsigned int at = row + inner;
            const unsigned long long index =
                state_base + (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
            const float decayed = state[index] * decay[at];
            state[index] = decayed;
            memory += decayed * k_values[at];
        }
    }
    const float beta_value = __bfloat162float(beta[group]);
    const float delta =
        (__bfloat162float(value[vector_base + column]) - memory) * beta_value;
    float result = 0.0f;
    #pragma unroll 4
    for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
        #pragma unroll
        for (unsigned int inner = 0; inner < 4U; ++inner) {
            const unsigned int at = row + inner;
            const unsigned long long index =
                state_base + (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
            const float updated = state[index] + k_values[at] * delta;
            state[index] = updated;
            result += updated * q_values[at];
        }
    }
    output[vector_base + column] = __float2bfloat16_rn(result);
}

// Out-of-place twin of atlas_glm53_kda_decode (ATLAS_GLM53_KDA_OOP=1): the
// recurrence reads the committed state from `state_in` and writes the advanced
// state to `state_out`, so the caller no longer has to copy persistent ->
// staged before the launch. Every element is read and written by the same
// thread in the same order as the in-place kernel, and `state_in == state_out`
// is admitted (no __restrict__ on the state pointers), so the arithmetic and
// the results are identical to the in-place kernel.
extern "C" __global__ void __launch_bounds__(GLM53_KDA_HEAD_DIM, 1)
atlas_glm53_kda_decode_oop(
        const float * state_in,
        float * state_out,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int batch, unsigned int heads,
        unsigned int key_dim, unsigned int value_dim, float l2_epsilon) {
    if (batch == 0U || heads != GLM53_KDA_HEADS ||
        key_dim != GLM53_KDA_HEAD_DIM || value_dim != GLM53_KDA_HEAD_DIM ||
        l2_epsilon != 1.0e-6f) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= batch * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int column = threadIdx.x;
    const unsigned long long vector_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM;
    const unsigned long long state_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;

    __shared__ float q_values[GLM53_KDA_HEAD_DIM];
    __shared__ float k_values[GLM53_KDA_HEAD_DIM];
    __shared__ float decay[GLM53_KDA_HEAD_DIM];
    __shared__ float q_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float k_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float q_norm;
    __shared__ float k_norm;

    const float q = __bfloat162float(query[vector_base + column]);
    const float k = __bfloat162float(key[vector_base + column]);
    q_values[column] = q;
    k_values[column] = k;
    decay[column] = expf(log_decay[vector_base + column]);
    q_squares[column] = q * q;
    k_squares[column] = k * k;
    __syncthreads();
    for (unsigned int stride = GLM53_KDA_HEAD_DIM / 2U;
         stride > 0U; stride >>= 1U) {
        if (column < stride) {
            q_squares[column] += q_squares[column + stride];
            k_squares[column] += k_squares[column + stride];
        }
        __syncthreads();
    }
    if (column == 0U) {
        q_norm = sqrtf(q_squares[0] + l2_epsilon);
        k_norm = sqrtf(k_squares[0] + l2_epsilon);
    }
    __syncthreads();
    q_values[column] =
        (q_values[column] / q_norm) * (1.0f / sqrtf(128.0f));
    k_values[column] = k_values[column] / k_norm;
    __syncthreads();

    float memory = 0.0f;
    #pragma unroll 4
    for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
        #pragma unroll
        for (unsigned int inner = 0; inner < 4U; ++inner) {
            const unsigned int at = row + inner;
            const unsigned long long index =
                state_base + (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
            const float decayed = state_in[index] * decay[at];
            state_out[index] = decayed;
            memory += decayed * k_values[at];
        }
    }
    const float beta_value = __bfloat162float(beta[group]);
    const float delta =
        (__bfloat162float(value[vector_base + column]) - memory) * beta_value;
    float result = 0.0f;
    #pragma unroll 4
    for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
        #pragma unroll
        for (unsigned int inner = 0; inner < 4U; ++inner) {
            const unsigned int at = row + inner;
            const unsigned long long index =
                state_base + (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
            const float updated = state_out[index] + k_values[at] * delta;
            state_out[index] = updated;
            result += updated * q_values[at];
        }
    }
    output[vector_base + column] = __float2bfloat16_rn(result);
}

extern "C" __global__ void __launch_bounds__(GLM53_KDA_HEAD_DIM, 8)
atlas_glm53_kda_gated_rms_norm(
        const __nv_bfloat16 * __restrict__ input,
        const float * __restrict__ weight,
        const __nv_bfloat16 * __restrict__ gate,
        __nv_bfloat16 * __restrict__ output,
        unsigned int tokens, unsigned int heads,
        unsigned int head_dim, float epsilon) {
    if (tokens == 0U || heads != GLM53_KDA_HEADS ||
        head_dim != GLM53_KDA_HEAD_DIM || epsilon != 1.0e-5f) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= tokens * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int column = threadIdx.x;
    const unsigned int warp = column >> 5U;
    const unsigned int lane = column & 31U;
    const unsigned long long index =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM + column;
    const float value = __bfloat162float(input[index]);
    const float w_col = weight[column];
    const float gate_value = __bfloat162float(gate[index]);

    __shared__ float squares[GLM53_KDA_HEAD_DIM];
    __shared__ float inverse_rms;
    squares[column] = value * value;
    __syncthreads();
    if (warp == 0U) {
        // Bit-identical to the 128-thread tree reduction (strides 64, 32, 16..1).
        float sum = (squares[lane] + squares[lane + 64U]) +
                    (squares[lane + 32U] + squares[lane + 96U]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffU, sum, offset);
        }
        if (lane == 0U) {
            inverse_rms = rsqrtf(sum / (float) GLM53_KDA_HEAD_DIM + epsilon);
        }
    }
    __syncthreads();

    const float normalized = value * inverse_rms;
    const float weighted = w_col * normalized;
    const float sigmoid_gate = 1.0f / (1.0f + expf(-gate_value));
    output[index] = __float2bfloat16_rn(weighted * sigmoid_gate);
}

extern "C" __global__ void __launch_bounds__(GLM53_KDA_HEAD_DIM, 1)
atlas_glm53_kda_prefill(
        float * __restrict__ state,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int batch, unsigned int tokens, unsigned int heads,
        unsigned int key_dim, unsigned int value_dim, float l2_epsilon) {
    if (batch == 0U || tokens == 0U || heads != GLM53_KDA_HEADS ||
        key_dim != GLM53_KDA_HEAD_DIM || value_dim != GLM53_KDA_HEAD_DIM ||
        l2_epsilon != 1.0e-6f) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= batch * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int sequence = group / GLM53_KDA_HEADS;
    const unsigned int head = group % GLM53_KDA_HEADS;
    const unsigned int column = threadIdx.x;
    const unsigned long long state_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;

    __shared__ float q_values[GLM53_KDA_HEAD_DIM];
    __shared__ float k_values[GLM53_KDA_HEAD_DIM];
    __shared__ float decay[GLM53_KDA_HEAD_DIM];
    __shared__ float q_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float k_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float q_norm;
    __shared__ float k_norm;

    for (unsigned int token = 0U; token < tokens; ++token) {
        const unsigned long long token_group =
            ((unsigned long long) sequence * tokens + token) *
                GLM53_KDA_HEADS + head;
        const unsigned long long vector_base =
            token_group * GLM53_KDA_HEAD_DIM;
        const float q = __bfloat162float(query[vector_base + column]);
        const float k = __bfloat162float(key[vector_base + column]);
        q_values[column] = q;
        k_values[column] = k;
        decay[column] = expf(log_decay[vector_base + column]);
        q_squares[column] = q * q;
        k_squares[column] = k * k;
        __syncthreads();
        for (unsigned int stride = GLM53_KDA_HEAD_DIM / 2U;
             stride > 0U; stride >>= 1U) {
            if (column < stride) {
                q_squares[column] += q_squares[column + stride];
                k_squares[column] += k_squares[column + stride];
            }
            __syncthreads();
        }
        if (column == 0U) {
            q_norm = sqrtf(q_squares[0] + l2_epsilon);
            k_norm = sqrtf(k_squares[0] + l2_epsilon);
        }
        __syncthreads();
        q_values[column] =
            (q_values[column] / q_norm) * (1.0f / sqrtf(128.0f));
        k_values[column] = k_values[column] / k_norm;
        __syncthreads();

        float memory = 0.0f;
        #pragma unroll 4
        for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
            #pragma unroll
            for (unsigned int inner = 0; inner < 4U; ++inner) {
                const unsigned int at = row + inner;
                const unsigned long long index = state_base +
                    (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
                const float decayed = state[index] * decay[at];
                state[index] = decayed;
                memory += decayed * k_values[at];
            }
        }
        const float beta_value = __bfloat162float(beta[token_group]);
        const float delta =
            (__bfloat162float(value[vector_base + column]) - memory) * beta_value;
        float result = 0.0f;
        #pragma unroll 4
        for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
            #pragma unroll
            for (unsigned int inner = 0; inner < 4U; ++inner) {
                const unsigned int at = row + inner;
                const unsigned long long index = state_base +
                    (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
                const float updated = state[index] + k_values[at] * delta;
                state[index] = updated;
                result += updated * q_values[at];
            }
        }
        output[vector_base + column] = __float2bfloat16_rn(result);
        __syncthreads();
    }
}

// Out-of-place twin of atlas_glm53_kda_prefill (ATLAS_GLM53_KDA_OOP=1): token 0
// reads the committed state from `state_in`; every token writes `state_out`
// and later tokens read it back. Same thread, same element order and the same
// arithmetic as the in-place kernel; `state_in == state_out` is admitted.
extern "C" __global__ void __launch_bounds__(GLM53_KDA_HEAD_DIM, 1)
atlas_glm53_kda_prefill_oop(
        const float * state_in,
        float * state_out,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int batch, unsigned int tokens, unsigned int heads,
        unsigned int key_dim, unsigned int value_dim, float l2_epsilon) {
    if (batch == 0U || tokens == 0U || heads != GLM53_KDA_HEADS ||
        key_dim != GLM53_KDA_HEAD_DIM || value_dim != GLM53_KDA_HEAD_DIM ||
        l2_epsilon != 1.0e-6f) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= batch * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int sequence = group / GLM53_KDA_HEADS;
    const unsigned int head = group % GLM53_KDA_HEADS;
    const unsigned int column = threadIdx.x;
    const unsigned long long state_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;

    __shared__ float q_values[GLM53_KDA_HEAD_DIM];
    __shared__ float k_values[GLM53_KDA_HEAD_DIM];
    __shared__ float decay[GLM53_KDA_HEAD_DIM];
    __shared__ float q_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float k_squares[GLM53_KDA_HEAD_DIM];
    __shared__ float q_norm;
    __shared__ float k_norm;

    for (unsigned int token = 0U; token < tokens; ++token) {
        const float * source = (token == 0U) ? state_in : state_out;
        const unsigned long long token_group =
            ((unsigned long long) sequence * tokens + token) *
                GLM53_KDA_HEADS + head;
        const unsigned long long vector_base =
            token_group * GLM53_KDA_HEAD_DIM;
        const float q = __bfloat162float(query[vector_base + column]);
        const float k = __bfloat162float(key[vector_base + column]);
        q_values[column] = q;
        k_values[column] = k;
        decay[column] = expf(log_decay[vector_base + column]);
        q_squares[column] = q * q;
        k_squares[column] = k * k;
        __syncthreads();
        for (unsigned int stride = GLM53_KDA_HEAD_DIM / 2U;
             stride > 0U; stride >>= 1U) {
            if (column < stride) {
                q_squares[column] += q_squares[column + stride];
                k_squares[column] += k_squares[column + stride];
            }
            __syncthreads();
        }
        if (column == 0U) {
            q_norm = sqrtf(q_squares[0] + l2_epsilon);
            k_norm = sqrtf(k_squares[0] + l2_epsilon);
        }
        __syncthreads();
        q_values[column] =
            (q_values[column] / q_norm) * (1.0f / sqrtf(128.0f));
        k_values[column] = k_values[column] / k_norm;
        __syncthreads();

        float memory = 0.0f;
        #pragma unroll 4
        for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
            #pragma unroll
            for (unsigned int inner = 0; inner < 4U; ++inner) {
                const unsigned int at = row + inner;
                const unsigned long long index = state_base +
                    (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
                const float decayed = source[index] * decay[at];
                state_out[index] = decayed;
                memory += decayed * k_values[at];
            }
        }
        const float beta_value = __bfloat162float(beta[token_group]);
        const float delta =
            (__bfloat162float(value[vector_base + column]) - memory) * beta_value;
        float result = 0.0f;
        #pragma unroll 4
        for (unsigned int row = 0; row < GLM53_KDA_HEAD_DIM; row += 4U) {
            #pragma unroll
            for (unsigned int inner = 0; inner < 4U; ++inner) {
                const unsigned int at = row + inner;
                const unsigned long long index = state_base +
                    (unsigned long long) at * GLM53_KDA_HEAD_DIM + column;
                const float updated = state_out[index] + k_values[at] * delta;
                state_out[index] = updated;
                result += updated * q_values[at];
            }
        }
        output[vector_base + column] = __float2bfloat16_rn(result);
        __syncthreads();
    }
}

// Large-M register-resident recurrence. One warp owns one value column; each
// lane holds four key rows for that column across the complete token loop.
// This removes all per-token state traffic and block barriers while retaining
// vector-valued decay and the original q/k normalization tree. The memory and
// output dot products use a warp tree rather than the scalar row order, so this
// is admitted only by the explicit layer-major prompt path.
#define GLM53_KDA_RR_WARPS 4U
extern "C" __global__ void __launch_bounds__(128, 4)
atlas_glm53_kda_prefill_register_resident(
        float * __restrict__ state,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int batch, unsigned int tokens, unsigned int heads,
        unsigned int key_dim, unsigned int value_dim, float l2_epsilon) {
    if (batch == 0U || tokens <= 8U || heads != GLM53_KDA_HEADS ||
        key_dim != GLM53_KDA_HEAD_DIM || value_dim != GLM53_KDA_HEAD_DIM ||
        l2_epsilon != 1.0e-6f || blockDim.x != 128U) {
        return;
    }
    const unsigned int group = blockIdx.x;
    if (group >= batch * GLM53_KDA_HEADS) {
        return;
    }
    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int lane = threadIdx.x & 31U;
    const unsigned int column = blockIdx.y * GLM53_KDA_RR_WARPS + warp;
    if (column >= GLM53_KDA_HEAD_DIM) {
        return;
    }
    const unsigned int sequence = group / GLM53_KDA_HEADS;
    const unsigned int head = group % GLM53_KDA_HEADS;
    const unsigned int r0 = lane;
    const unsigned int r1 = lane + 32U;
    const unsigned int r2 = lane + 64U;
    const unsigned int r3 = lane + 96U;
    const unsigned long long state_base =
        (unsigned long long) group * GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;

    float s0 = state[state_base + r0 * GLM53_KDA_HEAD_DIM + column];
    float s1 = state[state_base + r1 * GLM53_KDA_HEAD_DIM + column];
    float s2 = state[state_base + r2 * GLM53_KDA_HEAD_DIM + column];
    float s3 = state[state_base + r3 * GLM53_KDA_HEAD_DIM + column];

    for (unsigned int token = 0U; token < tokens; ++token) {
        const unsigned long long token_group =
            ((unsigned long long) sequence * tokens + token) *
                GLM53_KDA_HEADS + head;
        const unsigned long long vector_base =
            token_group * GLM53_KDA_HEAD_DIM;

        float q0 = __bfloat162float(query[vector_base + r0]);
        float q1 = __bfloat162float(query[vector_base + r1]);
        float q2 = __bfloat162float(query[vector_base + r2]);
        float q3 = __bfloat162float(query[vector_base + r3]);
        float k0 = __bfloat162float(key[vector_base + r0]);
        float k1 = __bfloat162float(key[vector_base + r1]);
        float k2 = __bfloat162float(key[vector_base + r2]);
        float k3 = __bfloat162float(key[vector_base + r3]);

        // Match the original 128-thread tree: stride64 pairs r0/r2 and r1/r3,
        // stride32 joins those pairs, then the warp completes strides16..1.
        float q_squares = (q0 * q0 + q2 * q2) + (q1 * q1 + q3 * q3);
        float k_squares = (k0 * k0 + k2 * k2) + (k1 * k1 + k3 * k3);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            q_squares += __shfl_down_sync(0xffffffffU, q_squares, offset);
            k_squares += __shfl_down_sync(0xffffffffU, k_squares, offset);
        }
        const float q_norm = sqrtf(
            __shfl_sync(0xffffffffU, q_squares, 0) + l2_epsilon);
        const float k_norm = sqrtf(
            __shfl_sync(0xffffffffU, k_squares, 0) + l2_epsilon);
        const float q_scale = (1.0f / sqrtf(128.0f)) / q_norm;
        q0 *= q_scale;
        q1 *= q_scale;
        q2 *= q_scale;
        q3 *= q_scale;
        k0 /= k_norm;
        k1 /= k_norm;
        k2 /= k_norm;
        k3 /= k_norm;

        const float d0 = expf(log_decay[vector_base + r0]);
        const float d1 = expf(log_decay[vector_base + r1]);
        const float d2 = expf(log_decay[vector_base + r2]);
        const float d3 = expf(log_decay[vector_base + r3]);
        s0 *= d0;
        s1 *= d1;
        s2 *= d2;
        s3 *= d3;

        float memory = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            memory += __shfl_down_sync(0xffffffffU, memory, offset);
        }
        memory = __shfl_sync(0xffffffffU, memory, 0);
        const float beta_value = __bfloat162float(beta[token_group]);
        const float delta =
            (__bfloat162float(value[vector_base + column]) - memory) * beta_value;
        s0 += k0 * delta;
        s1 += k1 * delta;
        s2 += k2 * delta;
        s3 += k3 * delta;

        float result = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            result += __shfl_down_sync(0xffffffffU, result, offset);
        }
        if (lane == 0U) {
            output[vector_base + column] = __float2bfloat16_rn(result);
        }
    }

    state[state_base + r0 * GLM53_KDA_HEAD_DIM + column] = s0;
    state[state_base + r1 * GLM53_KDA_HEAD_DIM + column] = s1;
    state[state_base + r2 * GLM53_KDA_HEAD_DIM + column] = s2;
    state[state_base + r3 * GLM53_KDA_HEAD_DIM + column] = s3;
}

// Fused multi-row register-resident KDA recurrence for speculative verify prefix-commit.
// Grid: (64 heads, 4 column tiles, 1), block: 128 threads (4 warps).
// Each warp covers 32 contiguous value columns (100% coalesced state loads/stores) and
// holds 32 key rows in registers across all verify tokens, streaming intermediate prefix
// snapshots in BF16 and the final state in FP32 with evict-first cache hints and
// register-shuffle broadcasts (4 barriers/token instead of 13, 0 ULP vs reference).
extern "C" __global__ void __launch_bounds__(128, 6)
atlas_glm53_kda_prefix_commit_bf16(
        const float * __restrict__ state_in,
        float * __restrict__ state_out,
        __nv_bfloat16 * __restrict__ snapshots_bf16,
        const __nv_bfloat16 * __restrict__ query,
        const __nv_bfloat16 * __restrict__ key,
        const __nv_bfloat16 * __restrict__ value,
        const float * __restrict__ log_decay,
        const __nv_bfloat16 * __restrict__ beta,
        __nv_bfloat16 * __restrict__ output,
        unsigned int tokens,
        float l2_epsilon) {
    if (tokens < 2U || tokens > 8U || l2_epsilon != 1.0e-6f) {
        return;
    }
    const unsigned int head = blockIdx.x;
    const unsigned int col_tile = blockIdx.y;
    if (head >= GLM53_KDA_HEADS || col_tile >= 4U) {
        return;
    }
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int column = col_tile * 32U + lane;
    const unsigned int row_base = warp * 32U;
    const unsigned long long head_stride =
        (unsigned long long) GLM53_KDA_HEAD_DIM * GLM53_KDA_HEAD_DIM;
    const unsigned long long state_base = (unsigned long long) head * head_stride;
    const unsigned long long layer_elems = (unsigned long long) GLM53_KDA_HEADS * head_stride;
    const unsigned long long col_offset =
        state_base + (unsigned long long) row_base * GLM53_KDA_HEAD_DIM + column;

    const float * col_in = state_in + col_offset;
    float * col_out = state_out + col_offset;
    unsigned short * col_snap_base =
        reinterpret_cast<unsigned short *>(snapshots_bf16) + col_offset;

    __shared__ float q_sq[GLM53_KDA_HEAD_DIM];
    __shared__ float k_sq[GLM53_KDA_HEAD_DIM];
    __shared__ float q_norm_sh;
    __shared__ float k_norm_sh;
    __shared__ float mem_sh[4][32];
    __shared__ float res_sh[4][32];

    float s[32];
    #pragma unroll
    for (unsigned int i = 0U; i < 32U; ++i) {
        s[i] = __ldcs(col_in + i * GLM53_KDA_HEAD_DIM);
    }

    const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);

    for (unsigned int token = 0U; token < tokens; ++token) {
        const unsigned long long token_group =
            (unsigned long long) token * GLM53_KDA_HEADS + head;
        const unsigned long long vec_base = token_group * GLM53_KDA_HEAD_DIM;

        const float qv = __bfloat162float(query[vec_base + tid]);
        const float kv = __bfloat162float(key[vec_base + tid]);
        const float dv = expf(log_decay[vec_base + tid]);
        const float beta_val = __bfloat162float(beta[token_group]);
        const float val_col = __bfloat162float(value[vec_base + column]);
        q_sq[tid] = qv * qv;
        k_sq[tid] = kv * kv;
        __syncthreads();

        if (warp == 0U) {
            float qs = (q_sq[lane] + q_sq[lane + 64U]) +
                       (q_sq[lane + 32U] + q_sq[lane + 96U]);
            float ks = (k_sq[lane] + k_sq[lane + 64U]) +
                       (k_sq[lane + 32U] + k_sq[lane + 96U]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qs += __shfl_down_sync(0xffffffffU, qs, off);
                ks += __shfl_down_sync(0xffffffffU, ks, off);
            }
            if (lane == 0U) {
                q_norm_sh = sqrtf(qs + l2_epsilon);
                k_norm_sh = sqrtf(ks + l2_epsilon);
            }
        }
        __syncthreads();

        const float qv_norm = (qv / q_norm_sh) * inv_sqrt_128;
        const float kv_norm = kv / k_norm_sh;

        float mem_part = 0.0f;
        #pragma unroll
        for (unsigned int i = 0U; i < 32U; ++i) {
            const float d_r = __shfl_sync(0xffffffffU, dv, i);
            const float k_r = __shfl_sync(0xffffffffU, kv_norm, i);
            s[i] *= d_r;
            mem_part += s[i] * k_r;
        }
        mem_sh[warp][lane] = mem_part;
        __syncthreads();

        const float memory =
            (mem_sh[0][lane] + mem_sh[1][lane]) + (mem_sh[2][lane] + mem_sh[3][lane]);
        const float delta = (val_col - memory) * beta_val;

        float res_part = 0.0f;
        if (token + 1U < tokens) {
            unsigned short * col_snap = col_snap_base + (unsigned long long) token * layer_elems;
            #pragma unroll
            for (unsigned int i = 0U; i < 32U; ++i) {
                const float k_r = __shfl_sync(0xffffffffU, kv_norm, i);
                const float q_r = __shfl_sync(0xffffffffU, qv_norm, i);
                const float updated = s[i] + k_r * delta;
                s[i] = updated;
                __stcs(col_snap + i * GLM53_KDA_HEAD_DIM,
                       __bfloat16_as_ushort(__float2bfloat16_rn(updated)));
                res_part += updated * q_r;
            }
        } else {
            #pragma unroll
            for (unsigned int i = 0U; i < 32U; ++i) {
                const float k_r = __shfl_sync(0xffffffffU, kv_norm, i);
                const float q_r = __shfl_sync(0xffffffffU, qv_norm, i);
                const float updated = s[i] + k_r * delta;
                s[i] = updated;
                __stcs(col_out + i * GLM53_KDA_HEAD_DIM, updated);
                res_part += updated * q_r;
            }
        }
        res_sh[warp][lane] = res_part;
        __syncthreads();

        if (warp == 0U) {
            const float result =
                (res_sh[0][lane] + res_sh[1][lane]) + (res_sh[2][lane] + res_sh[3][lane]);
            output[vec_base + column] = __float2bfloat16_rn(result);
        }
    }
}

// Restores a BF16 KDA prefix-commit snapshot back into the persistent FP32 recurrent state.
extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_restore_bf16_to_f32(
        const __nv_bfloat16 * __restrict__ src_bf16,
        float * __restrict__ dst_f32,
        unsigned int num_elements) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = gridDim.x * blockDim.x;
    const bool aligned =
        ((((uintptr_t) src_bf16) & 3ULL) == 0ULL) &&
        ((((uintptr_t) dst_f32) & 7ULL) == 0ULL);
    if (aligned) {
        const unsigned int pair_count = num_elements >> 1U;
        const __nv_bfloat162 * src2 = reinterpret_cast<const __nv_bfloat162 *>(src_bf16);
        float2 * dst2 = reinterpret_cast<float2 *>(dst_f32);
        for (unsigned int i = idx; i < pair_count; i += stride) {
            dst2[i] = __bfloat1622float2(src2[i]);
        }
        if ((num_elements & 1U) != 0U && idx == 0U) {
            dst_f32[num_elements - 1U] = __bfloat162float(src_bf16[num_elements - 1U]);
        }
    } else {
        for (unsigned int i = idx; i < num_elements; i += stride) {
            dst_f32[i] = __bfloat162float(src_bf16[i]);
        }
    }
}

// Fused EXL3 KDA short-conv stage + optional raw prefix-commit plane save.
// Reads the combined [tokens, 3, 8192] QKV projection directly, runs the exact F32
// 4-tap depthwise conv + SiLU, updates staged_state, and (when q/k/v_save are non-null)
// writes the split raw BF16 planes into the prefix-commit save buffers in the same pass.
// Replaces split_qkv + 3x D2D copies + 2x memsets + conv_stage + conv_finalize with 1 launch.
// Grid: (32, 3, 1), block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_conv_fused_save(
        const __nv_bfloat16 * __restrict__ combined,
        const float * __restrict__ conv_weight,
        const float * __restrict__ persistent_state,
        float * __restrict__ staged_state,
        __nv_bfloat16 * __restrict__ q_output,
        __nv_bfloat16 * __restrict__ k_output,
        __nv_bfloat16 * __restrict__ v_output,
        __nv_bfloat16 * __restrict__ q_save,
        __nv_bfloat16 * __restrict__ k_save,
        __nv_bfloat16 * __restrict__ v_save,
        unsigned int query_count) {
    if (query_count == 0U || query_count > 8192U) {
        return;
    }
    const unsigned int stream_index = blockIdx.y;
    const unsigned int channel = blockIdx.x * 256U + threadIdx.x;
    if (stream_index >= 3U || channel >= GLM53_KDA_QKV_DIM) {
        return;
    }
    __nv_bfloat16 * output = stream_index == 0U ? q_output :
        (stream_index == 1U ? k_output : v_output);
    __nv_bfloat16 * save_out = stream_index == 0U ? q_save :
        (stream_index == 1U ? k_save : v_save);

    const unsigned long long vec_idx =
        (unsigned long long) stream_index * GLM53_KDA_QKV_DIM + channel;
    const unsigned long long elem_base = vec_idx * 4ULL;

    float s0, s1, s2, s3;
    if ((((uintptr_t) persistent_state) & 15ULL) == 0ULL) {
        const float4 st = reinterpret_cast<const float4 *>(persistent_state)[vec_idx];
        s0 = st.x;
        s1 = st.y;
        s2 = st.z;
        s3 = st.w;
    } else {
        s0 = persistent_state[elem_base + 0ULL];
        s1 = persistent_state[elem_base + 1ULL];
        s2 = persistent_state[elem_base + 2ULL];
        s3 = persistent_state[elem_base + 3ULL];
    }

    float w0, w1, w2, w3;
    if ((((uintptr_t) conv_weight) & 15ULL) == 0ULL) {
        const float4 wt = reinterpret_cast<const float4 *>(conv_weight)[vec_idx];
        w0 = wt.x;
        w1 = wt.y;
        w2 = wt.z;
        w3 = wt.w;
    } else {
        w0 = conv_weight[elem_base + 0ULL];
        w1 = conv_weight[elem_base + 1ULL];
        w2 = conv_weight[elem_base + 2ULL];
        w3 = conv_weight[elem_base + 3ULL];
    }

    for (unsigned int token = 0U; token < query_count; ++token) {
        const __nv_bfloat16 raw = combined[
            ((unsigned long long) token * 3ULL + stream_index) * GLM53_KDA_QKV_DIM + channel];
        if (save_out != nullptr) {
            save_out[(unsigned long long) token * GLM53_KDA_QKV_DIM + channel] = raw;
        }
        const float newest = (float) raw;
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = newest;
        const float correlation = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        const float activated = correlation / (1.0f + __expf(-correlation));
        output[(unsigned long long) token * GLM53_KDA_QKV_DIM + channel] =
            __float2bfloat16(activated);
    }

    if ((((uintptr_t) staged_state) & 15ULL) == 0ULL) {
        reinterpret_cast<float4 *>(staged_state)[vec_idx] = make_float4(s0, s1, s2, s3);
    } else {
        staged_state[elem_base + 0ULL] = s0;
        staged_state[elem_base + 1ULL] = s1;
        staged_state[elem_base + 2ULL] = s2;
        staged_state[elem_base + 3ULL] = s3;
    }
}

// Prefix-commit in-place conv shift-register advance.
// Advances persistent_state directly by `query_count` accepted tokens from the saved
// raw q/k/v BF16 planes without computing SiLU outputs, weights, memsets, or staged copies.
// Grid: (32, 3, 1), block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_conv_advance_state(
        const __nv_bfloat16 * __restrict__ q_saved,
        const __nv_bfloat16 * __restrict__ k_saved,
        const __nv_bfloat16 * __restrict__ v_saved,
        float * __restrict__ persistent_state,
        unsigned int query_count) {
    if (query_count == 0U || query_count > 8U) {
        return;
    }
    const unsigned int stream_index = blockIdx.y;
    const unsigned int channel = blockIdx.x * 256U + threadIdx.x;
    if (stream_index >= 3U || channel >= GLM53_KDA_QKV_DIM) {
        return;
    }
    const __nv_bfloat16 * saved = stream_index == 0U ? q_saved :
        (stream_index == 1U ? k_saved : v_saved);
    const unsigned long long vec_idx =
        (unsigned long long) stream_index * GLM53_KDA_QKV_DIM + channel;
    const unsigned long long elem_base = vec_idx * 4ULL;

    float s0, s1, s2, s3;
    if (query_count >= 4U) {
        const unsigned int t0 = query_count - 4U;
        s0 = (float) saved[(unsigned long long) (t0 + 0U) * GLM53_KDA_QKV_DIM + channel];
        s1 = (float) saved[(unsigned long long) (t0 + 1U) * GLM53_KDA_QKV_DIM + channel];
        s2 = (float) saved[(unsigned long long) (t0 + 2U) * GLM53_KDA_QKV_DIM + channel];
        s3 = (float) saved[(unsigned long long) (t0 + 3U) * GLM53_KDA_QKV_DIM + channel];
    } else {
        if ((((uintptr_t) persistent_state) & 15ULL) == 0ULL) {
            const float4 st = reinterpret_cast<const float4 *>(persistent_state)[vec_idx];
            s0 = st.x;
            s1 = st.y;
            s2 = st.z;
            s3 = st.w;
        } else {
            s0 = persistent_state[elem_base + 0ULL];
            s1 = persistent_state[elem_base + 1ULL];
            s2 = persistent_state[elem_base + 2ULL];
            s3 = persistent_state[elem_base + 3ULL];
        }
        for (unsigned int token = 0U; token < query_count; ++token) {
            const float newest =
                (float) saved[(unsigned long long) token * GLM53_KDA_QKV_DIM + channel];
            s0 = s1;
            s1 = s2;
            s2 = s3;
            s3 = newest;
        }
    }

    if ((((uintptr_t) persistent_state) & 15ULL) == 0ULL) {
        reinterpret_cast<float4 *>(persistent_state)[vec_idx] = make_float4(s0, s1, s2, s3);
    } else {
        persistent_state[elem_base + 0ULL] = s0;
        persistent_state[elem_base + 1ULL] = s1;
        persistent_state[elem_base + 2ULL] = s2;
        persistent_state[elem_base + 3ULL] = s3;
    }
}

namespace glm53_kda_fused {

// Fused small-M BF16 GEMV for KDA low-rank projections f_a [128, 4096], g_a [128, 4096],
// and beta + sigmoid [64, 4096] sharing one read of input [M, 4096].
// Eliminates 3 uncached cuBLASLt heuristic+matmul calls + atlas_glm53_kda_beta_sigmoid.
// Grid: (320, 1, 1), block: (128, 1, 1).
template <int MAX_M>
__device__ __forceinline__ void bf16_fagabeta_impl(
        const __nv_bfloat16 * __restrict__ input_bf16,
        const __nv_bfloat16 * __restrict__ w_fa_bf16,
        const __nv_bfloat16 * __restrict__ w_ga_bf16,
        const __nv_bfloat16 * __restrict__ w_beta_bf16,
        __nv_bfloat16 * __restrict__ out_fa_bf16,
        __nv_bfloat16 * __restrict__ out_ga_bf16,
        __nv_bfloat16 * __restrict__ out_beta_bf16,
        unsigned int M) {
    const unsigned int bid = blockIdx.x;
    if (bid >= 320U || M == 0U || M > (unsigned int) MAX_M) {
        return;
    }
    const __nv_bfloat16 * weight;
    __nv_bfloat16 * out_ptr;
    unsigned int row;
    unsigned int out_stride;
    bool apply_sigmoid;
    if (bid < 128U) {
        weight = w_fa_bf16;
        out_ptr = out_fa_bf16;
        row = bid;
        out_stride = 128U;
        apply_sigmoid = false;
    } else if (bid < 256U) {
        weight = w_ga_bf16;
        out_ptr = out_ga_bf16;
        row = bid - 128U;
        out_stride = 128U;
        apply_sigmoid = false;
    } else {
        weight = w_beta_bf16;
        out_ptr = out_beta_bf16;
        row = bid - 256U;
        out_stride = 64U;
        apply_sigmoid = true;
    }

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    // K = 4096 BF16 = 512 uint4 vectors (8 BF16 per uint4); 128 threads -> 4 iterations each.
    const uint4 * W_vec = reinterpret_cast<const uint4 *>(weight + (size_t) row * 4096U);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    #pragma unroll 1
    for (unsigned int iter = 0U; iter < 4U; ++iter) {
        const unsigned int kv = tid + iter * 128U;
        const uint4 wv = __ldg(W_vec + kv);
        const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f2 = __bfloat1622float2(wb[j]);
            wf[j * 2] = f2.x;
            wf[j * 2 + 1] = f2.y;
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < (int) M) {
                const uint4 * A_vec =
                    reinterpret_cast<const uint4 *>(input_bf16 + (size_t) m * 4096U);
                const uint4 av = __ldg(A_vec + kv);
                const __nv_bfloat162 * ab = reinterpret_cast<const __nv_bfloat162 *>(&av);
                float s = acc[m];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = __bfloat1622float2(ab[j]);
                    s = __fmaf_rn(af.x, wf[j * 2], s);
                    s = __fmaf_rn(af.y, wf[j * 2 + 1], s);
                }
                acc[m] = s;
            }
        }
    }

    __shared__ float warp_sh[4][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < (int) M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffU, v, off);
            }
            if (lane == 0U) {
                warp_sh[warp][m] = v;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const float sum =
            (warp_sh[0][tid] + warp_sh[1][tid]) + (warp_sh[2][tid] + warp_sh[3][tid]);
        const __nv_bfloat16 proj = __float2bfloat16_rn(sum);
        if (apply_sigmoid) {
            const float pv = __bfloat162float(proj);
            out_ptr[(size_t) tid * out_stride + row] =
                __float2bfloat16_rn(1.0f / (1.0f + expf(-pv)));
        } else {
            out_ptr[(size_t) tid * out_stride + row] = proj;
        }
    }
}

// Fused small-M BF16 GEMV f_b [8192, 128] + forget_gate (dt_bias, a_log) -> log_decay_f32.
// Grid: (1024, 1, 1), block: (256, 1, 1) (8 warps, 1 warp per output channel).
template <int MAX_M>
__device__ __forceinline__ void bf16_fb_forget_impl(
        const __nv_bfloat16 * __restrict__ fa_bf16,
        const __nv_bfloat16 * __restrict__ w_fb_bf16,
        const float * __restrict__ dt_bias_f32,
        const float * __restrict__ a_log_f32,
        float * __restrict__ log_decay_f32,
        unsigned int M) {
    if (M == 0U || M > (unsigned int) MAX_M) {
        return;
    }
    __shared__ float fa_sh[MAX_M][128];
    const unsigned int tid = threadIdx.x;
    const unsigned int total_fa = M * 128U;
    for (unsigned int idx = tid; idx < total_fa; idx += 256U) {
        fa_sh[idx >> 7U][idx & 127U] = __bfloat162float(fa_bf16[idx]);
    }
    __syncthreads();

    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int n = blockIdx.x * 8U + warp;
    if (n >= GLM53_KDA_QKV_DIM) {
        return;
    }

    // K = 128 BF16 = 32 uint2 (4 BF16 per lane -> 256B coalesced per warp).
    const uint2 wv =
        __ldg(reinterpret_cast<const uint2 *>(w_fb_bf16 + (size_t) n * 128U) + lane);
    const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    const unsigned int k0 = lane * 4U;

    const float dt_b = (lane == 0U) ? dt_bias_f32[n] : 0.0f;
    const float neg_a = (lane == 0U) ? (-a_log_f32[n >> 7U]) : 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < (int) M) {
            const float * a = &fa_sh[m][k0];
            float v = a[0] * w01.x;
            v = __fmaf_rn(a[1], w01.y, v);
            v = __fmaf_rn(a[2], w23.x, v);
            v = __fmaf_rn(a[3], w23.y, v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffU, v, off);
            }
            if (lane == 0U) {
                const float g = __bfloat162float(__float2bfloat16_rn(v)) + dt_b;
                const float scaled = neg_a * g;
                const float sigmoid = 1.0f / (1.0f + expf(-scaled));
                log_decay_f32[(size_t) m * GLM53_KDA_QKV_DIM + n] = -5.0f * sigmoid;
            }
        }
    }
}

// Fused small-M BF16 GEMV g_b [8192, 128] + strict-F32 gated RMSNorm.
// Grid: (64 heads, 4 column tiles, 1), block: (128, 1, 1) (4 warps).
template <int MAX_M>
__device__ __forceinline__ void bf16_gb_gated_norm_impl(
        const __nv_bfloat16 * __restrict__ ga_bf16,
        const __nv_bfloat16 * __restrict__ w_gb_bf16,
        const __nv_bfloat16 * __restrict__ recurrent_out_bf16,
        const float * __restrict__ norm_weight_f32,
        __nv_bfloat16 * __restrict__ gated_bf16,
        unsigned int M,
        float epsilon) {
    if (M == 0U || M > (unsigned int) MAX_M || epsilon != 1.0e-5f) {
        return;
    }
    const unsigned int head = blockIdx.x;
    const unsigned int sub = blockIdx.y;
    if (head >= GLM53_KDA_HEADS || sub >= 4U) {
        return;
    }
    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5U;
    const unsigned int lane = tid & 31U;
    const unsigned int sub_base = sub * 32U;

    __shared__ float ga_sh[MAX_M][128];
    __shared__ float sq_sh[MAX_M][128];
    __shared__ float sub_val_sh[MAX_M][32];
    __shared__ float inv_rms_sh[MAX_M];

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < (int) M) {
            ga_sh[m][tid] = __bfloat162float(ga_bf16[(size_t) m * 128U + tid]);
            const unsigned long long out_idx =
                ((unsigned long long) m * GLM53_KDA_HEADS + head) * GLM53_KDA_HEAD_DIM + tid;
            const float val = __bfloat162float(recurrent_out_bf16[out_idx]);
            sq_sh[m][tid] = val * val;
            if (tid >= sub_base && tid < sub_base + 32U) {
                sub_val_sh[m][tid - sub_base] = val;
            }
        }
    }
    __syncthreads();

    // 4 warps compute inv_rms across M tokens in parallel with bit-identical tree order.
    for (unsigned int m = warp; m < M; m += 4U) {
        float sum = (sq_sh[m][lane] + sq_sh[m][lane + 64U]) +
                    (sq_sh[m][lane + 32U] + sq_sh[m][lane + 96U]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffU, sum, off);
        }
        if (lane == 0U) {
            inv_rms_sh[m] = rsqrtf(sum / (float) GLM53_KDA_HEAD_DIM + epsilon);
        }
    }
    __syncthreads();

    const unsigned int k0 = lane * 4U;
    #pragma unroll
    for (unsigned int r = 0U; r < 8U; ++r) {
        const unsigned int local_col = r * 4U + warp;
        const unsigned int col = sub_base + local_col;
        const unsigned int n = head * GLM53_KDA_HEAD_DIM + col;

        const uint2 wv =
            __ldg(reinterpret_cast<const uint2 *>(w_gb_bf16 + (size_t) n * 128U) + lane);
        const __nv_bfloat162 * wb = reinterpret_cast<const __nv_bfloat162 *>(&wv);
        const float2 w01 = __bfloat1622float2(wb[0]);
        const float2 w23 = __bfloat1622float2(wb[1]);
        const float nw = (lane == 0U) ? norm_weight_f32[col] : 0.0f;

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < (int) M) {
                const float * a = &ga_sh[m][k0];
                float v = a[0] * w01.x;
                v = __fmaf_rn(a[1], w01.y, v);
                v = __fmaf_rn(a[2], w23.x, v);
                v = __fmaf_rn(a[3], w23.y, v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_down_sync(0xffffffffU, v, off);
                }
                if (lane == 0U) {
                    const float gate_value = __bfloat162float(__float2bfloat16_rn(v));
                    const float sigmoid_gate = 1.0f / (1.0f + expf(-gate_value));
                    const float normalized = sub_val_sh[m][local_col] * inv_rms_sh[m];
                    const float weighted = nw * normalized;
                    const unsigned long long out_idx =
                        ((unsigned long long) m * GLM53_KDA_HEADS + head) * GLM53_KDA_HEAD_DIM +
                        col;
                    gated_bf16[out_idx] = __float2bfloat16_rn(weighted * sigmoid_gate);
                }
            }
        }
    }
}

// Fused small-M OCP-MXFP8 shared_expert (gate + up + clamped SwiGLU_10) GEMV for SM121.
// Reads input A_bf16 once, accumulates gate and up with exact __fmaf_rn order matching
// spine_mxfp8_gemv_small_m_impl, and applies exact clamped SwiGLU_10 in registers.
// Grid: (ceil(N / 8), 1, 1), block: (256, 1, 1).
template <int MAX_M>
__device__ __forceinline__ void mxfp8_shared_gate_up_swiglu_impl(
        const __nv_bfloat16 * __restrict__ A_bf16,
        const uint8_t * __restrict__ W_gate_e4m3,
        const uint8_t * __restrict__ W_gate_scale_128x4,
        const uint8_t * __restrict__ W_up_e4m3,
        const uint8_t * __restrict__ W_up_scale_128x4,
        __nv_bfloat16 * __restrict__ C_swiglu_bf16,
        uint32_t M,
        uint32_t N,
        uint32_t K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 8u + warp_id;
    if (n >= N || M == 0u || M > static_cast<uint32_t>(MAX_M)) {
        return;
    }

    const uint32_t k_blocks = K >> 5;
    const size_t k_tiles = (static_cast<size_t>(k_blocks) + 3u) >> 2;
    const size_t tile_row = static_cast<size_t>(n) >> 7;
    const size_t r = static_cast<size_t>(n) & 127u;
    const size_t scale_off = (tile_row * k_tiles) * 512u + (r & 31u) * 16u + (r >> 5) * 4u;
    const uint8_t * Sg_base = W_gate_scale_128x4 + scale_off;
    const uint8_t * Su_base = W_up_scale_128x4 + scale_off;

    const uint4 * Wg_vec = reinterpret_cast<const uint4 *>(W_gate_e4m3 + static_cast<size_t>(n) * K);
    const uint4 * Wu_vec = reinterpret_cast<const uint4 *>(W_up_e4m3 + static_cast<size_t>(n) * K);
    const uint32_t K_vec = K >> 4; // 16 E4M3 weights per uint4

    float acc_g[MAX_M];
    float acc_u[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (uint32_t kv = lane_id; kv < K_vec; kv += 32u) {
        const uint32_t k_blk = kv >> 1;
        const size_t s_idx = (static_cast<size_t>(k_blk >> 2) << 9) + (k_blk & 3u);
        const uint8_t eg = Sg_base[s_idx];
        const uint8_t eu = Su_base[s_idx];
        const float scale_g = (eg == 255u)
            ? 0.0f
            : (eg == 0u ? __uint_as_float(1u << 22) : __uint_as_float(static_cast<uint32_t>(eg) << 23));
        const float scale_u = (eu == 255u)
            ? 0.0f
            : (eu == 0u ? __uint_as_float(1u << 22) : __uint_as_float(static_cast<uint32_t>(eu) << 23));

        const uint4 wbg = __ldg(Wg_vec + kv);
        const uint4 wbu = __ldg(Wu_vec + kv);
        const uint32_t bwg[4] = {wbg.x, wbg.y, wbg.z, wbg.w};
        const uint32_t bwu[4] = {wbu.x, wbu.y, wbu.z, wbu.w};

        // Process 16 elements in two 8-element halves so register footprint stays <= 60 regs/thread
        // while still loading and converting A_bf16 only ONCE for both gate and up.
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float wfg[8];
            float wfu[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = half * 4 + j;
                const unsigned short pg =
                    static_cast<unsigned short>((bwg[idx >> 1] >> ((idx & 1) * 16)) & 0xFFFFu);
                const unsigned short pu =
                    static_cast<unsigned short>((bwu[idx >> 1] >> ((idx & 1) * 16)) & 0xFFFFu);
                uint32_t hg2, hu2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hg2) : "h"(pg));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hu2) : "h"(pu));
                const float2 fg2 = __half22float2(*reinterpret_cast<const __half2 *>(&hg2));
                const float2 fu2 = __half22float2(*reinterpret_cast<const __half2 *>(&hu2));
                wfg[j * 2]     = fg2.x * scale_g;
                wfg[j * 2 + 1] = fg2.y * scale_g;
                wfu[j * 2]     = fu2.x * scale_u;
                wfu[j * 2 + 1] = fu2.y * scale_u;
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < static_cast<int>(M)) {
                    const uint4 * A_vec =
                        reinterpret_cast<const uint4 *>(A_bf16 + static_cast<size_t>(m) * K);
                    const uint4 av = __ldg(A_vec + kv * 2u + static_cast<uint32_t>(half));
                    const __nv_bfloat162 * ab = reinterpret_cast<const __nv_bfloat162 *>(&av);
                    float sg = acc_g[m];
                    float su = acc_u[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 af = __bfloat1622float2(ab[j]);
                        sg = __fmaf_rn(af.x, wfg[j * 2], sg);
                        sg = __fmaf_rn(af.y, wfg[j * 2 + 1], sg);
                        su = __fmaf_rn(af.x, wfu[j * 2], su);
                        su = __fmaf_rn(af.y, wfu[j * 2 + 1], su);
                    }
                    acc_g[m] = sg;
                    acc_u[m] = su;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < static_cast<int>(M)) {
            float vg = acc_g[m];
            float vu = acc_u[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vg += __shfl_down_sync(0xFFFFFFFFu, vg, off);
                vu += __shfl_down_sync(0xFFFFFFFFu, vu, off);
            }
            if (lane_id == 0u) {
                const float gate_bf = __bfloat162float(__float2bfloat16_rn(vg));
                const float up_bf = __bfloat162float(__float2bfloat16_rn(vu));
                const float gate_value = fminf(gate_bf, 10.0f);
                const float up_value = fminf(fmaxf(up_bf, -10.0f), 10.0f);
                const __nv_bfloat16 silu =
                    __float2bfloat16_rn(gate_value / (1.0f + expf(-gate_value)));
                const __nv_bfloat16 clamped_up = __float2bfloat16_rn(up_value);
                C_swiglu_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(
                    __bfloat162float(silu) * __bfloat162float(clamped_up));
            }
        }
    }
#else
    (void) A_bf16;
    (void) W_gate_e4m3;
    (void) W_gate_scale_128x4;
    (void) W_up_e4m3;
    (void) W_up_scale_128x4;
    (void) C_swiglu_bf16;
    (void) M;
    (void) N;
    (void) K;
#endif
}

} // namespace glm53_kda_fused

extern "C" __global__ void __launch_bounds__(128, 8)
atlas_glm53_kda_bf16_fagabeta_m1(
        const __nv_bfloat16 * __restrict__ input_bf16,
        const __nv_bfloat16 * __restrict__ w_fa_bf16,
        const __nv_bfloat16 * __restrict__ w_ga_bf16,
        const __nv_bfloat16 * __restrict__ w_beta_bf16,
        __nv_bfloat16 * __restrict__ out_fa_bf16,
        __nv_bfloat16 * __restrict__ out_ga_bf16,
        __nv_bfloat16 * __restrict__ out_beta_bf16,
        unsigned int M) {
    glm53_kda_fused::bf16_fagabeta_impl<1>(
        input_bf16, w_fa_bf16, w_ga_bf16, w_beta_bf16, out_fa_bf16, out_ga_bf16, out_beta_bf16, M);
}

extern "C" __global__ void __launch_bounds__(128, 8)
atlas_glm53_kda_bf16_fagabeta_m5(
        const __nv_bfloat16 * __restrict__ input_bf16,
        const __nv_bfloat16 * __restrict__ w_fa_bf16,
        const __nv_bfloat16 * __restrict__ w_ga_bf16,
        const __nv_bfloat16 * __restrict__ w_beta_bf16,
        __nv_bfloat16 * __restrict__ out_fa_bf16,
        __nv_bfloat16 * __restrict__ out_ga_bf16,
        __nv_bfloat16 * __restrict__ out_beta_bf16,
        unsigned int M) {
    glm53_kda_fused::bf16_fagabeta_impl<5>(
        input_bf16, w_fa_bf16, w_ga_bf16, w_beta_bf16, out_fa_bf16, out_ga_bf16, out_beta_bf16, M);
}

extern "C" __global__ void __launch_bounds__(128, 8)
atlas_glm53_kda_bf16_fagabeta_m8(
        const __nv_bfloat16 * __restrict__ input_bf16,
        const __nv_bfloat16 * __restrict__ w_fa_bf16,
        const __nv_bfloat16 * __restrict__ w_ga_bf16,
        const __nv_bfloat16 * __restrict__ w_beta_bf16,
        __nv_bfloat16 * __restrict__ out_fa_bf16,
        __nv_bfloat16 * __restrict__ out_ga_bf16,
        __nv_bfloat16 * __restrict__ out_beta_bf16,
        unsigned int M) {
    glm53_kda_fused::bf16_fagabeta_impl<8>(
        input_bf16, w_fa_bf16, w_ga_bf16, w_beta_bf16, out_fa_bf16, out_ga_bf16, out_beta_bf16, M);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_bf16_fb_forget_m1(
        const __nv_bfloat16 * __restrict__ fa_bf16,
        const __nv_bfloat16 * __restrict__ w_fb_bf16,
        const float * __restrict__ dt_bias_f32,
        const float * __restrict__ a_log_f32,
        float * __restrict__ log_decay_f32,
        unsigned int M) {
    glm53_kda_fused::bf16_fb_forget_impl<1>(
        fa_bf16, w_fb_bf16, dt_bias_f32, a_log_f32, log_decay_f32, M);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_bf16_fb_forget_m5(
        const __nv_bfloat16 * __restrict__ fa_bf16,
        const __nv_bfloat16 * __restrict__ w_fb_bf16,
        const float * __restrict__ dt_bias_f32,
        const float * __restrict__ a_log_f32,
        float * __restrict__ log_decay_f32,
        unsigned int M) {
    glm53_kda_fused::bf16_fb_forget_impl<5>(
        fa_bf16, w_fb_bf16, dt_bias_f32, a_log_f32, log_decay_f32, M);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_kda_bf16_fb_forget_m8(
        const __nv_bfloat16 * __restrict__ fa_bf16,
        const __nv_bfloat16 * __restrict__ w_fb_bf16,
        const float * __restrict__ dt_bias_f32,
        const float * __restrict__ a_log_f32,
        float * __restrict__ log_decay_f32,
        unsigned int M) {
    glm53_kda_fused::bf16_fb_forget_impl<8>(
        fa_bf16, w_fb_bf16, dt_bias_f32, a_log_f32, log_decay_f32, M);
}

extern "C" __global__ void __launch_bounds__(128, 6)
atlas_glm53_kda_bf16_gb_gated_norm_m1(
        const __nv_bfloat16 * __restrict__ ga_bf16,
        const __nv_bfloat16 * __restrict__ w_gb_bf16,
        const __nv_bfloat16 * __restrict__ recurrent_out_bf16,
        const float * __restrict__ norm_weight_f32,
        __nv_bfloat16 * __restrict__ gated_bf16,
        unsigned int M,
        float epsilon) {
    glm53_kda_fused::bf16_gb_gated_norm_impl<1>(
        ga_bf16, w_gb_bf16, recurrent_out_bf16, norm_weight_f32, gated_bf16, M, epsilon);
}

extern "C" __global__ void __launch_bounds__(128, 6)
atlas_glm53_kda_bf16_gb_gated_norm_m5(
        const __nv_bfloat16 * __restrict__ ga_bf16,
        const __nv_bfloat16 * __restrict__ w_gb_bf16,
        const __nv_bfloat16 * __restrict__ recurrent_out_bf16,
        const float * __restrict__ norm_weight_f32,
        __nv_bfloat16 * __restrict__ gated_bf16,
        unsigned int M,
        float epsilon) {
    glm53_kda_fused::bf16_gb_gated_norm_impl<5>(
        ga_bf16, w_gb_bf16, recurrent_out_bf16, norm_weight_f32, gated_bf16, M, epsilon);
}

extern "C" __global__ void __launch_bounds__(128, 6)
atlas_glm53_kda_bf16_gb_gated_norm_m8(
        const __nv_bfloat16 * __restrict__ ga_bf16,
        const __nv_bfloat16 * __restrict__ w_gb_bf16,
        const __nv_bfloat16 * __restrict__ recurrent_out_bf16,
        const float * __restrict__ norm_weight_f32,
        __nv_bfloat16 * __restrict__ gated_bf16,
        unsigned int M,
        float epsilon) {
    glm53_kda_fused::bf16_gb_gated_norm_impl<8>(
        ga_bf16, w_gb_bf16, recurrent_out_bf16, norm_weight_f32, gated_bf16, M, epsilon);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_mxfp8_shared_gate_up_swiglu_m1_sm121(
        const __nv_bfloat16 * __restrict__ A_bf16,
        const uint8_t * __restrict__ W_gate_e4m3,
        const uint8_t * __restrict__ W_gate_scale_128x4,
        const uint8_t * __restrict__ W_up_e4m3,
        const uint8_t * __restrict__ W_up_scale_128x4,
        __nv_bfloat16 * __restrict__ C_swiglu_bf16,
        uint32_t M,
        uint32_t N,
        uint32_t K) {
    glm53_kda_fused::mxfp8_shared_gate_up_swiglu_impl<1>(
        A_bf16, W_gate_e4m3, W_gate_scale_128x4, W_up_e4m3, W_up_scale_128x4, C_swiglu_bf16, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_mxfp8_shared_gate_up_swiglu_m5_sm121(
        const __nv_bfloat16 * __restrict__ A_bf16,
        const uint8_t * __restrict__ W_gate_e4m3,
        const uint8_t * __restrict__ W_gate_scale_128x4,
        const uint8_t * __restrict__ W_up_e4m3,
        const uint8_t * __restrict__ W_up_scale_128x4,
        __nv_bfloat16 * __restrict__ C_swiglu_bf16,
        uint32_t M,
        uint32_t N,
        uint32_t K) {
    glm53_kda_fused::mxfp8_shared_gate_up_swiglu_impl<5>(
        A_bf16, W_gate_e4m3, W_gate_scale_128x4, W_up_e4m3, W_up_scale_128x4, C_swiglu_bf16, M, N, K);
}

extern "C" __global__ void __launch_bounds__(256, 4)
atlas_glm53_mxfp8_shared_gate_up_swiglu_m8_sm121(
        const __nv_bfloat16 * __restrict__ A_bf16,
        const uint8_t * __restrict__ W_gate_e4m3,
        const uint8_t * __restrict__ W_gate_scale_128x4,
        const uint8_t * __restrict__ W_up_e4m3,
        const uint8_t * __restrict__ W_up_scale_128x4,
        __nv_bfloat16 * __restrict__ C_swiglu_bf16,
        uint32_t M,
        uint32_t N,
        uint32_t K) {
    glm53_kda_fused::mxfp8_shared_gate_up_swiglu_impl<8>(
        A_bf16, W_gate_e4m3, W_gate_scale_128x4, W_up_e4m3, W_up_scale_128x4, C_swiglu_bf16, M, N, K);
}
