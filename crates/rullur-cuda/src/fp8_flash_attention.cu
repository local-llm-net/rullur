/**
 * FP8 FlashAttention Kernel
 *
 * Q/K/V tensors in FP8 (E4M3), accumulation in FP32.
 * Target: Hopper (SM90+) with native FP8 tensor core support.
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <math.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 128
#define MAX_HEAD_DIM 128

// CUDA 12.x's cuda_fp8.h does not ship a `__nv_fp8_e4m3_to_float` symbol —
// E4M3→float is a two-step cast: __nv_fp8_e4m3 → __half (explicit ctor)
// → float (__half2float). Provide a __device__ inline helper with the
// name the kernels already use so we don't rewrite five call sites.
__device__ __forceinline__ float __nv_fp8_e4m3_to_float(__nv_fp8_e4m3 v) {
    return __half2float(__half(v));
}

template <int HEAD_DIM>
__global__ void fp8_flash_attention_kernel(
    const __nv_fp8_e4m3* __restrict__ Q,
    const __nv_fp8_e4m3* __restrict__ K,
    const __nv_fp8_e4m3* __restrict__ V,
    float* __restrict__ O,
    const int batch_size,
    const int q_seq_len,
    const int kv_seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool causal
) {
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    const int batch_idx = blockIdx.z;

    if (threadIdx.x != 0 || q_pos >= q_seq_len || q_head >= num_q_heads || batch_idx >= batch_size) {
        return;
    }

    const int heads_per_kv = num_q_heads / num_kv_heads;
    const int kv_head = q_head / heads_per_kv;
    const int q_hidden = num_q_heads * head_dim;
    const int kv_hidden = num_kv_heads * head_dim;
    const int q_row = batch_idx * q_seq_len + q_pos;
    const int q_base = q_row * q_hidden + q_head * head_dim;
    const int output_base = q_base;
    const float scale = rsqrtf((float)head_dim);
    const int causal_limit = causal ? (kv_seq_len - q_seq_len + q_pos) : (kv_seq_len - 1);

    // Dequantize Q to FP32 local register
    float q_fp32[HEAD_DIM];
    for (int d = 0; d < head_dim; d++) {
        q_fp32[d] = __nv_fp8_e4m3_to_float(Q[q_base + d]);
    }

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __nv_fp8_e4m3_to_float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    if (!isfinite(max_score)) {
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] = 0.0f;
        }
        return;
    }

    float denom = 0.0f;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;
        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __nv_fp8_e4m3_to_float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;
        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __nv_fp8_e4m3_to_float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            float v_val = __nv_fp8_e4m3_to_float(V[kv_base + d]);
            O[output_base + d] += weight * v_val;
        }
    }
}

extern "C" {

void launch_fp8_flash_attention(
    const void* Q,
    const void* K,
    const void* V,
    float* O,
    int batch_size,
    int q_seq_len,
    int kv_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    dim3 grid(q_seq_len, num_q_heads, batch_size);
    dim3 block(1);

    if (head_dim == 64) {
        fp8_flash_attention_kernel<64><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(Q),
            reinterpret_cast<const __nv_fp8_e4m3*>(K),
            reinterpret_cast<const __nv_fp8_e4m3*>(V),
            O,
            batch_size, q_seq_len, kv_seq_len,
            num_q_heads, num_kv_heads, head_dim,
            causal
        );
    } else if (head_dim == 128) {
        fp8_flash_attention_kernel<128><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_fp8_e4m3*>(Q),
            reinterpret_cast<const __nv_fp8_e4m3*>(K),
            reinterpret_cast<const __nv_fp8_e4m3*>(V),
            O,
            batch_size, q_seq_len, kv_seq_len,
            num_q_heads, num_kv_heads, head_dim,
            causal
        );
    } else {
        fprintf(stderr, "launch_fp8_flash_attention: unsupported head_dim=%d\n", head_dim);
    }
}

} // extern "C"
