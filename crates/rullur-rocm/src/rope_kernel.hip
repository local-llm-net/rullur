/**
 * RoPE (Rotary Position Embedding) for AMD ROCm/HIP
 *
 * Efficient implementation of rotary position embeddings.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define BLOCK_SIZE 256

// ============================================================================
// RoPE Forward Pass
// ============================================================================

/**
 * RoPE Forward (FP32)
 *
 * Applies rotary position embedding:
 *   For each position pair (2*d, 2*d+1):
 *     output[2*d] = input[2*d] * cos - input[2*d+1] * sin
 *     output[2*d+1] = input[2*d] * sin + input[2*d+1] * cos
 *
 * Arguments:
 *   input: [batch_size, seq_len, num_heads, head_dim]
 *   cos_cache: [max_seq_len, head_dim/2]
 *   sin_cache: [max_seq_len, head_dim/2]
 *   output: [batch_size, seq_len, num_heads, head_dim]
 */
__global__ void rope_forward_fp32(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * num_heads * head_dim;

    if (idx >= total) return;

    // Decode indices
    const int d = idx % head_dim;
    const int h = (idx / head_dim) % num_heads;
    const int pos = (idx / (head_dim * num_heads)) % seq_len;
    const int b = idx / (head_dim * num_heads * seq_len);

    // RoPE is applied in pairs
    const int pair_idx = d / 2;
    const int is_odd = d % 2;

    // Get cos/sin from cache
    const float cos_val = cos_cache[pos * (head_dim / 2) + pair_idx];
    const float sin_val = sin_cache[pos * (head_dim / 2) + pair_idx];

    // Get input values for the pair
    const int base_idx = ((b * seq_len + pos) * num_heads + h) * head_dim;
    const int idx0 = base_idx + pair_idx * 2;
    const int idx1 = base_idx + pair_idx * 2 + 1;

    const float x0 = input[idx0];
    const float x1 = input[idx1];

    // Apply rotation
    if (is_odd) {
        // Output for 2*d+1
        output[idx] = x0 * sin_val + x1 * cos_val;
    } else {
        // Output for 2*d
        output[idx] = x0 * cos_val - x1 * sin_val;
    }
}

/**
 * RoPE Forward (FP16)
 */
__global__ void rope_forward_fp16(
    const __half* __restrict__ input,
    __half* __restrict__ output,
    const __half* __restrict__ cos_cache,
    const __half* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * num_heads * head_dim;

    if (idx >= total) return;

    const int d = idx % head_dim;
    const int h = (idx / head_dim) % num_heads;
    const int pos = (idx / (head_dim * num_heads)) % seq_len;
    const int b = idx / (head_dim * num_heads * seq_len);

    const int pair_idx = d / 2;
    const int is_odd = d % 2;

    const __half cos_val = cos_cache[pos * (head_dim / 2) + pair_idx];
    const __half sin_val = sin_cache[pos * (head_dim / 2) + pair_idx];

    const int base_idx = ((b * seq_len + pos) * num_heads + h) * head_dim;
    const int idx0 = base_idx + pair_idx * 2;
    const int idx1 = base_idx + pair_idx * 2 + 1;

    const __half x0 = input[idx0];
    const __half x1 = input[idx1];

    if (is_odd) {
        output[idx] = __hadd(__hmul(x0, sin_val), __hmul(x1, cos_val));
    } else {
        output[idx] = __hsub(__hmul(x0, cos_val), __hmul(x1, sin_val));
    }
}

/**
 * RoPE with MQA/GQA (Multi-Query / Grouped-Query Attention)
 *
 * Optimized for MQA where key/value have fewer heads
 */
__global__ void rope_forward_mqa_fp32(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool is_query  // true for Q, false for K/V
) {
    const int num_heads = is_query ? num_q_heads : num_kv_heads;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * num_heads * head_dim;

    if (idx >= total) return;

    const int d = idx % head_dim;
    const int h = (idx / head_dim) % num_heads;
    const int pos = (idx / (head_dim * num_heads)) % seq_len;
    const int b = idx / (head_dim * num_heads * seq_len);

    const int pair_idx = d / 2;
    const int is_odd = d % 2;

    const float cos_val = cos_cache[pos * (head_dim / 2) + pair_idx];
    const float sin_val = sin_cache[pos * (head_dim / 2) + pair_idx];

    const int base_idx = ((b * seq_len + pos) * num_heads + h) * head_dim;
    const int idx0 = base_idx + pair_idx * 2;
    const int idx1 = base_idx + pair_idx * 2 + 1;

    const float x0 = input[idx0];
    const float x1 = input[idx1];

    if (is_odd) {
        output[idx] = x0 * sin_val + x1 * cos_val;
    } else {
        output[idx] = x0 * cos_val - x1 * sin_val;
    }
}

// ============================================================================
// Cache Building
// ============================================================================

/**
 * Build RoPE cache (cos/sin values)
 *
 * Computes:
 *   θ_d = base^(-2*d/head_dim)
 *   cos_cache[pos, d] = cos(pos * θ_d)
 *   sin_cache[pos, d] = sin(pos * θ_d)
 */
__global__ void build_rope_cache(
    float* __restrict__ cos_cache,
    float* __restrict__ sin_cache,
    const int max_seq_len,
    const int head_dim,
    const float base
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = max_seq_len * (head_dim / 2);

    if (idx >= total) return;

    const int d = idx % (head_dim / 2);
    const int pos = idx / (head_dim / 2);

    // Compute theta
    const float theta = powf(base, -2.0f * d / (float)head_dim);
    const float angle = pos * theta;

    cos_cache[idx] = cosf(angle);
    sin_cache[idx] = sinf(angle);
}

/**
 * Build RoPE cache (FP16)
 */
__global__ void build_rope_cache_fp16(
    __half* __restrict__ cos_cache,
    __half* __restrict__ sin_cache,
    const int max_seq_len,
    const int head_dim,
    const float base
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = max_seq_len * (head_dim / 2);

    if (idx >= total) return;

    const int d = idx % (head_dim / 2);
    const int pos = idx / (head_dim / 2);

    const float theta = powf(base, -2.0f * d / (float)head_dim);
    const float angle = pos * theta;

    cos_cache[idx] = __float2half(cosf(angle));
    sin_cache[idx] = __float2half(sinf(angle));
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Launch RoPE Forward (FP32)
 */
void launch_rope_forward_fp32(
    const float* input,
    float* output,
    const float* cos_cache,
    const float* sin_cache,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream
) {
    const int total = batch_size * seq_len * num_heads * head_dim;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        rope_forward_fp32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        input, output, cos_cache, sin_cache,
        batch_size, seq_len, num_heads, head_dim
    );
}

/**
 * Launch RoPE Forward (FP16)
 */
void launch_rope_forward_fp16(
    const void* input,
    void* output,
    const void* cos_cache,
    const void* sin_cache,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream
) {
    const int total = batch_size * seq_len * num_heads * head_dim;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        rope_forward_fp16,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        reinterpret_cast<const __half*>(input),
        reinterpret_cast<__half*>(output),
        reinterpret_cast<const __half*>(cos_cache),
        reinterpret_cast<const __half*>(sin_cache),
        batch_size, seq_len, num_heads, head_dim
    );
}

/**
 * Launch RoPE Forward MQA (FP32)
 */
void launch_rope_forward_mqa_fp32(
    const float* input,
    float* output,
    const float* cos_cache,
    const float* sin_cache,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool is_query,
    hipStream_t stream
) {
    const int num_heads = is_query ? num_q_heads : num_kv_heads;
    const int total = batch_size * seq_len * num_heads * head_dim;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        rope_forward_mqa_fp32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        input, output, cos_cache, sin_cache,
        batch_size, seq_len, num_q_heads, num_kv_heads, head_dim, is_query
    );
}

/**
 * Build RoPE Cache (FP32)
 */
void launch_build_rope_cache_fp32(
    float* cos_cache,
    float* sin_cache,
    int max_seq_len,
    int head_dim,
    float base,
    hipStream_t stream
) {
    const int total = max_seq_len * (head_dim / 2);
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        build_rope_cache,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        cos_cache, sin_cache, max_seq_len, head_dim, base
    );
}

/**
 * Build RoPE Cache (FP16)
 */
void launch_build_rope_cache_fp16(
    void* cos_cache,
    void* sin_cache,
    int max_seq_len,
    int head_dim,
    float base,
    hipStream_t stream
) {
    const int total = max_seq_len * (head_dim / 2);
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        build_rope_cache_fp16,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        reinterpret_cast<__half*>(cos_cache),
        reinterpret_cast<__half*>(sin_cache),
        max_seq_len, head_dim, base
    );
}

} // extern "C"
