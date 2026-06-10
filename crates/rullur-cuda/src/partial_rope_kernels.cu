/**
 * Partial RoPE and ALiBi CUDA Kernels
 *
 * PartialRoPE: GPT-NeoX style — only rotates first rotary_dim dimensions
 * ALiBi: Attention with Linear Biases — adds distance-based bias to attention scores
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <math.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define BLOCK_SIZE 256

// ============================================================================
// Partial RoPE (GPT-NeoX style)
// ============================================================================

/**
 * Partial RoPE Forward Kernel (FP32)
 *
 * Only applies rotation to the first `rotary_dim` dimensions.
 * The remaining (head_dim - rotary_dim) dimensions are copied unchanged.
 *
 * Input:  [batch, seq_len, num_heads, head_dim]
 * Output: [batch, seq_len, num_heads, head_dim]
 *
 * For each position and head dimension pair (i, i+1) where i < rotary_dim/2:
 *   out[i]   = in[i] * cos(θ) - in[i+1] * sin(θ)
 *   out[i+1] = in[i] * sin(θ) + in[i+1] * cos(θ)
 *
 * Dimensions >= rotary_dim are copied as-is.
 */
__global__ void partial_rope_forward_fp32(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ cos_cache,  // [max_seq_len, rotary_dim/2]
    const float* __restrict__ sin_cache,  // [max_seq_len, rotary_dim/2]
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

    if (batch_idx >= batch_size || seq_idx >= seq_len || head_idx >= num_heads) return;

    const int base_idx = ((batch_idx * seq_len + seq_idx) * num_heads + head_idx) * head_dim;

    if (dim_pair < rotary_dim / 2) {
        const int idx0 = base_idx + dim_pair * 2;
        const int idx1 = idx0 + 1;

        const float x0 = input[idx0];
        const float x1 = input[idx1];

        const int cache_idx = seq_idx * (rotary_dim / 2) + dim_pair;
        const float cos_val = cos_cache[cache_idx];
        const float sin_val = sin_cache[cache_idx];

        output[idx0] = x0 * cos_val - x1 * sin_val;
        output[idx1] = x0 * sin_val + x1 * cos_val;
    }
    // If dim_pair >= rotary_dim/2 and < head_dim/2, we still need to copy
    // the remaining dimensions. Each thread handles one pair.
    // For the non-rotated region, copy input to output.
    else if (dim_pair < head_dim / 2) {
        const int idx0 = base_idx + dim_pair * 2;
        const int idx1 = idx0 + 1;
        output[idx0] = input[idx0];
        output[idx1] = input[idx1];
    }
}

/**
 * Precompute Partial RoPE cache (FP32)
 *
 * Computes cos/sin for rotary_dim/2 pairs instead of head_dim/2.
 */
__global__ void precompute_partial_rope_cache_fp32(
    float* __restrict__ cos_cache,  // [max_seq_len, rotary_dim/2]
    float* __restrict__ sin_cache,  // [max_seq_len, rotary_dim/2]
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
    cos_cache[idx] = cosf(theta);
    sin_cache[idx] = sinf(theta);
}

// ============================================================================
// ALiBi (Attention with Linear Biases)
// ============================================================================

/**
 * ALiBi Bias Matrix Kernel (FP32)
 *
 * Computes: bias[head, q_pos, kv_pos] = -slope[head] * abs(q_pos - kv_pos)
 *
 * Output: [num_heads, seq_len, seq_len]
 *
 * This bias is added to attention scores before softmax.
 */
__global__ void alibi_bias_fp32(
    float* __restrict__ bias,
    const float* __restrict__ slopes,  // [num_heads]
    const int num_heads,
    const int seq_len
) {
    const int head_idx = blockIdx.z;
    const int q_pos = blockIdx.y;
    const int kv_pos = blockIdx.x * blockDim.x + threadIdx.x;

    if (head_idx >= num_heads || q_pos >= seq_len || kv_pos >= seq_len) return;

    const float slope = slopes[head_idx];
    const float distance = fabsf((float)(q_pos - kv_pos));

    const int idx = (head_idx * seq_len + q_pos) * seq_len + kv_pos;
    bias[idx] = -slope * distance;
}

/**
 * ALiBi slope precomputation
 *
 * Standard ALiBi slopes: slope[h] = 2^(-(8/h)) for h = 1..num_heads
 * Or from a predefined set for common head counts.
 */
__global__ void alibi_precompute_slopes_fp32(
    float* __restrict__ slopes,
    const int num_heads
) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= num_heads) return;

    // Standard ALiBi: slope = 2^(-(8 / (h+1)))
    // Using h+1 to avoid division by zero for the first head
    slopes[h] = powf(2.0f, -(8.0f / (float)(h + 1)));
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

void precompute_partial_rope_cache_fp32_launch(
    float* cos_cache,
    float* sin_cache,
    int max_seq_len,
    int rotary_dim,
    float base,
    cudaStream_t stream
) {
    dim3 grid(max_seq_len);
    dim3 block(rotary_dim / 2);

    precompute_partial_rope_cache_fp32<<<grid, block, 0, stream>>>(
        cos_cache, sin_cache, max_seq_len, rotary_dim, base
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_partial_rope_fp32(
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

    partial_rope_forward_fp32<<<grid, block, 0, stream>>>(
        input, output, cos_cache, sin_cache,
        batch_size, seq_len, num_heads, head_dim, rotary_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_alibi_bias_fp32(
    float* bias,
    const float* slopes,
    int num_heads,
    int seq_len,
    cudaStream_t stream
) {
    const int threads_per_block = 256;
    const int kv_blocks = (seq_len + threads_per_block - 1) / threads_per_block;

    dim3 grid(kv_blocks, seq_len, num_heads);
    dim3 block(threads_per_block);

    alibi_bias_fp32<<<grid, block, 0, stream>>>(
        bias, slopes, num_heads, seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_alibi_precompute_slopes_fp32(
    float* slopes,
    int num_heads,
    cudaStream_t stream
) {
    const int blocks = (num_heads + BLOCK_SIZE - 1) / BLOCK_SIZE;

    alibi_precompute_slopes_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        slopes, num_heads
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
