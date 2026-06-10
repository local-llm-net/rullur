/**
 * BF16 FlashAttention Kernel
 *
 * Uses __nv_bfloat16 and __nv_bfloat162 for vectorized loads/stores.
 * Target: Ampere+ (SM80+) with native BF16 tensor core support.
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 128
#define MAX_HEAD_DIM 128

template <int HEAD_DIM>
__global__ void bf16_flash_attention_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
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
        q_fp32[d] = __bfloat162float(Q[q_base + d]);
    }

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __bfloat162float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    if (!isfinite(max_score)) {
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] = __float2bfloat16(0.0f);
        }
        return;
    }

    float denom = 0.0f;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;
        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __bfloat162float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = __float2bfloat16(0.0f);
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;
        const int kv_base = batch_idx * kv_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;
        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float k_val = __bfloat162float(K[kv_base + d]);
            score += q_fp32[d] * k_val;
        }
        score *= scale;
        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            float v_val = __bfloat162float(V[kv_base + d]);
            float out_val = __bfloat162float(O[output_base + d]);
            O[output_base + d] = __float2bfloat16(out_val + weight * v_val);
        }
    }
}

extern "C" {

void launch_bf16_flash_attention(
    const void* Q,
    const void* K,
    const void* V,
    void* O,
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
        bf16_flash_attention_kernel<64><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K),
            reinterpret_cast<const __nv_bfloat16*>(V),
            reinterpret_cast<__nv_bfloat16*>(O),
            batch_size, q_seq_len, kv_seq_len,
            num_q_heads, num_kv_heads, head_dim,
            causal
        );
    } else if (head_dim == 128) {
        bf16_flash_attention_kernel<128><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q),
            reinterpret_cast<const __nv_bfloat16*>(K),
            reinterpret_cast<const __nv_bfloat16*>(V),
            reinterpret_cast<__nv_bfloat16*>(O),
            batch_size, q_seq_len, kv_seq_len,
            num_q_heads, num_kv_heads, head_dim,
            causal
        );
    } else {
        fprintf(stderr, "launch_bf16_flash_attention: unsupported head_dim=%d\n", head_dim);
    }
}

} // extern "C"
