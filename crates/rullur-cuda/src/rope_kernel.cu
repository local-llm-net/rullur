/**
 * Rotary Position Embedding (RoPE) CUDA Kernel
 *
 * Implements efficient RoPE for transformer attention.
 * Used in LLaMA, GPT-NeoX, and other modern LLMs.
 *
 * RoPE applies a rotation to query and key embeddings based on position:
 * - Splits head_dim into pairs
 * - Applies rotation based on position index
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define WARP_SIZE 32

/**
 * RoPE Forward Kernel (FP32)
 *
 * Applies rotary position embedding to query or key tensors.
 *
 * Input:  [batch, seq_len, num_heads, head_dim]
 * Output: [batch, seq_len, num_heads, head_dim]
 *
 * For each position and head dimension pair (i, i+1):
 *   out[i] = in[i] * cos(θ) - in[i+1] * sin(θ)
 *   out[i+1] = in[i] * sin(θ) + in[i+1] * cos(θ)
 *
 * where θ = pos / (10000^(2i/head_dim))
 */
__global__ void rope_forward_fp32(
    const float* __restrict__ input,    // [batch, seq_len, num_heads, head_dim]
    float* __restrict__ output,         // [batch, seq_len, num_heads, head_dim]
    const float* __restrict__ cos_cache,  // [max_seq_len, rotary_dim/2]
    const float* __restrict__ sin_cache,  // [max_seq_len, rotary_dim/2]
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim,
    const int rotary_dim
) {
    // Each thread handles one head dimension pair
    const int batch_idx = blockIdx.z;
    const int seq_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int dim_pair = threadIdx.x;  // 0 to head_dim/2 - 1

    if (dim_pair >= head_dim / 2) return;

    // Calculate input/output indices
    const int base_idx = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim;
    const int idx0 = base_idx + dim_pair * 2;
    const int idx1 = idx0 + 1;

    // Load input values
    const float x0 = input[idx0];
    const float x1 = input[idx1];

    // Only rotate the first rotary_dim dimensions; pass through the rest
    if (dim_pair >= rotary_dim / 2) {
        output[idx0] = x0;
        output[idx1] = x1;
        return;
    }

    // Load cos/sin from cache
    const int cache_idx = seq_idx * (rotary_dim / 2) + dim_pair;
    const float cos_val = cos_cache[cache_idx];
    const float sin_val = sin_cache[cache_idx];

    // Apply rotation
    output[idx0] = x0 * cos_val - x1 * sin_val;
    output[idx1] = x0 * sin_val + x1 * cos_val;
}

/**
 * RoPE Forward Kernel (FP16)
 */
__global__ void rope_forward_fp16(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    const __half* __restrict__ cos_cache,
    const __half* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim,
    const int rotary_dim
) {
    const int batch_idx = blockIdx.z;
    const int seq_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int dim_pair = threadIdx.x;

    if (dim_pair >= head_dim / 2) return;

    const int base_idx = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim;
    const int idx0 = base_idx + dim_pair * 2;
    const int idx1 = idx0 + 1;

    const __half x0 = input[idx0];
    const __half x1 = input[idx1];

    // Only rotate the first rotary_dim dimensions; pass through the rest
    if (dim_pair >= rotary_dim / 2) {
        output[idx0] = x0;
        output[idx1] = x1;
        return;
    }

    const int cache_idx = seq_idx * (rotary_dim / 2) + dim_pair;
    const __half cos_val = cos_cache[cache_idx];
    const __half sin_val = sin_cache[cache_idx];

    // Using __hfma for fused multiply-add
    output[idx0] = __hsub(__hmul(x0, cos_val), __hmul(x1, sin_val));
    output[idx1] = __hadd(__hmul(x0, sin_val), __hmul(x1, cos_val));
}

/**
 * Precompute RoPE cos/sin cache
 *
 * Computes and caches cos(θ) and sin(θ) for all positions.
 * This only needs to be done once per model.
 */
__global__ void precompute_rope_cache_fp32(
    float* __restrict__ cos_cache,  // [max_seq_len, rotary_dim/2]
    float* __restrict__ sin_cache,  // [max_seq_len, rotary_dim/2]
    const int max_seq_len,
    const int rotary_dim,
    const float base  // Usually 10000.0
) {
    const int pos = blockIdx.x;
    const int dim_pair = threadIdx.x;

    if (pos >= max_seq_len || dim_pair >= rotary_dim / 2) return;

    // Calculate theta: pos / (base^(2*dim_pair / rotary_dim))
    const float exponent = (2.0f * dim_pair) / rotary_dim;
    const float inv_freq = 1.0f / powf(base, exponent);
    const float theta = pos * inv_freq;

    const int idx = pos * (rotary_dim / 2) + dim_pair;
    cos_cache[idx] = cosf(theta);
    sin_cache[idx] = sinf(theta);
}

__global__ void precompute_rope_cache_fp16(
    __half* __restrict__ cos_cache,
    __half* __restrict__ sin_cache,
    const int max_seq_len,
    const int rotary_dim,
    const float base
) {
    const int pos = blockIdx.x;
    const int dim_pair = threadIdx.x;

    if (pos >= max_seq_len || dim_pair >= rotary_dim / 2) return;

    const float exponent = (2.0f * dim_pair) / rotary_dim;
    const float inv_freq = 1.0f / powf(base, exponent);
    const float theta = pos * inv_freq;

    const int idx = pos * (rotary_dim / 2) + dim_pair;
    cos_cache[idx] = __float2half(cosf(theta));
    sin_cache[idx] = __float2half(sinf(theta));
}

__global__ void precompute_rope_cache_bf16(
    __nv_bfloat16* __restrict__ cos_cache,
    __nv_bfloat16* __restrict__ sin_cache,
    const int max_seq_len,
    const int rotary_dim,
    const float base
) {
    const int pos = blockIdx.x;
    const int dim_pair = threadIdx.x;

    if (pos >= max_seq_len || dim_pair >= rotary_dim / 2) return;

    const float exponent = (2.0f * dim_pair) / rotary_dim;
    const float inv_freq = 1.0f / powf(base, exponent);
    const float theta = pos * inv_freq;

    const int idx = pos * (rotary_dim / 2) + dim_pair;
    cos_cache[idx] = __float2bfloat16(cosf(theta));
    sin_cache[idx] = __float2bfloat16(sinf(theta));
}

/**
 * Multi-Query Attention optimized RoPE
 *
 * For MQA, keys are shared across heads, so we only need to
 * apply RoPE once per key instead of once per head.
 */
__global__ void rope_mqa_forward_fp32(
    const float* __restrict__ query,    // [batch, seq_len, num_heads, head_dim]
    const float* __restrict__ key,      // [batch, seq_len, head_dim] (shared)
    float* __restrict__ query_out,
    float* __restrict__ key_out,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim
) {
    // Apply RoPE to queries (per head)
    if (blockIdx.w == 0) {
        // Query processing
        const int batch_idx = blockIdx.z;
        const int seq_idx = blockIdx.y;
        const int head_idx = blockIdx.x;
        const int dim_pair = threadIdx.x;

        if (dim_pair >= head_dim / 2) return;

        const int base_idx = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim;
        const int idx0 = base_idx + dim_pair * 2;
        const int idx1 = idx0 + 1;

        const float x0 = query[idx0];
        const float x1 = query[idx1];

        const int cache_idx = seq_idx * (head_dim / 2) + dim_pair;
        const float cos_val = cos_cache[cache_idx];
        const float sin_val = sin_cache[cache_idx];

        query_out[idx0] = x0 * cos_val - x1 * sin_val;
        query_out[idx1] = x0 * sin_val + x1 * cos_val;
    } else {
        // Key processing (shared across heads)
        const int batch_idx = blockIdx.z;
        const int seq_idx = blockIdx.y;
        const int dim_pair = threadIdx.x;

        if (dim_pair >= head_dim / 2) return;

        const int base_idx = (batch_idx * seq_len + seq_idx) * head_dim;
        const int idx0 = base_idx + dim_pair * 2;
        const int idx1 = idx0 + 1;

        const float x0 = key[idx0];
        const float x1 = key[idx1];

        const int cache_idx = seq_idx * (head_dim / 2) + dim_pair;
        const float cos_val = cos_cache[cache_idx];
        const float sin_val = sin_cache[cache_idx];

        key_out[idx0] = x0 * cos_val - x1 * sin_val;
        key_out[idx1] = x0 * sin_val + x1 * cos_val;
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Precompute RoPE cache (FP32)
 */
void precompute_rope_cache_fp32_launch(
    float* cos_cache,
    float* sin_cache,
    int max_seq_len,
    int rotary_dim,
    float base,
    cudaStream_t stream
) {
    dim3 grid(max_seq_len);
    dim3 block(rotary_dim / 2);

    precompute_rope_cache_fp32<<<grid, block, 0, stream>>>(
        cos_cache, sin_cache, max_seq_len, rotary_dim, base
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Precompute RoPE cache (FP16)
 */
void precompute_rope_cache_fp16_launch(
    void* cos_cache,
    void* sin_cache,
    int max_seq_len,
    int rotary_dim,
    float base,
    cudaStream_t stream
) {
    dim3 grid(max_seq_len);
    dim3 block(rotary_dim / 2);

    precompute_rope_cache_fp16<<<grid, block, 0, stream>>>(
        reinterpret_cast<__half*>(cos_cache),
        reinterpret_cast<__half*>(sin_cache),
        max_seq_len, rotary_dim, base
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Precompute RoPE cache (BF16)
 */
void precompute_rope_cache_bf16_launch(
    void* cos_cache,
    void* sin_cache,
    int max_seq_len,
    int rotary_dim,
    float base,
    cudaStream_t stream
) {
    dim3 grid(max_seq_len);
    dim3 block(rotary_dim / 2);

    precompute_rope_cache_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(cos_cache),
        reinterpret_cast<__nv_bfloat16*>(sin_cache),
        max_seq_len, rotary_dim, base
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Apply RoPE (FP32)
 */
void launch_rope_fp32(
    const float* input,
    float* output,
    const float* cos_cache,
    const float* sin_cache,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    cudaStream_t stream
) {
    dim3 grid(num_heads, seq_len, batch_size);
    dim3 block(head_dim / 2);

    rope_forward_fp32<<<grid, block, 0, stream>>>(
        input, output, cos_cache, sin_cache,
        batch_size, seq_len, num_heads, head_dim, rotary_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Apply RoPE (FP16)
 */
void launch_rope_fp16(
    const void* input,
    void* output,
    const void* cos_cache,
    const void* sin_cache,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    cudaStream_t stream
) {
    dim3 grid(num_heads, seq_len, batch_size);
    dim3 block(head_dim / 2);

    rope_forward_fp16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(input),
        reinterpret_cast<__half*>(output),
        reinterpret_cast<const __half*>(cos_cache),
        reinterpret_cast<const __half*>(sin_cache),
        batch_size, seq_len, num_heads, head_dim, rotary_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
