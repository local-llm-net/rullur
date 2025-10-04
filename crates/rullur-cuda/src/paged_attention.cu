//! PagedAttention CUDA Kernels
//!
//! Implements memory-efficient attention with block-based KV cache.
//! Based on vLLM: https://arxiv.org/abs/2309.06180

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <algorithm>

// Block size in tokens (must match Rust config)
#define BLOCK_SIZE 16

// Warp size
#define WARP_SIZE 32

// Thread block dimensions for attention
#define BLOCK_THREADS 256
#define NUM_WARPS (BLOCK_THREADS / WARP_SIZE)

/// Paged Attention Kernel (FP32)
///
/// Computes attention with KV cache stored in paged layout.
///
/// # Arguments
///
/// * `output` - Output tensor [batch_size, num_heads, head_dim]
/// * `query` - Query tensor [batch_size, num_heads, head_dim]
/// * `key_cache` - Key cache [num_layers, num_blocks, block_size, num_heads * head_dim]
/// * `value_cache` - Value cache [num_layers, num_blocks, block_size, num_heads * head_dim]
/// * `block_tables` - Block table [batch_size, max_num_blocks_per_seq]
/// * `seq_lens` - Sequence lengths [batch_size]
/// * `layer_idx` - Layer index
/// * `num_heads` - Number of attention heads
/// * `head_dim` - Dimension per head
/// * `scale` - Attention scale (1/sqrt(head_dim))
__global__ void paged_attention_fp32_kernel(
    float* __restrict__ output,
    const float* __restrict__ query,
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int layer_idx,
    const int num_heads,
    const int head_dim,
    const int num_blocks,
    const int max_num_blocks_per_seq,
    const float scale
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int seq_len = seq_lens[batch_idx];

    if (seq_len == 0) return;

    // Shared memory for reduction
    __shared__ float qk_max[NUM_WARPS];
    __shared__ float exp_sum[NUM_WARPS];
    __shared__ float out_shared[BLOCK_THREADS];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Load query for this head
    // Query: [batch_size, num_heads, head_dim]
    const int query_offset = (batch_idx * num_heads + head_idx) * head_dim;
    const float* q_ptr = query + query_offset;

    // Key/Value cache: [num_layers, num_blocks, BLOCK_SIZE, num_heads * head_dim]
    const int layer_offset = layer_idx * num_blocks * BLOCK_SIZE * num_heads * head_dim;

    // Compute attention scores (Q @ K^T)
    // Phase 1: Find max score for numerical stability
    float thread_max = -INFINITY;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        // Find physical block for this token
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;

        // Get physical block ID from block table
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        // Key cache offset: [layer][physical_block][block_offset][head * head_dim]
        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_heads * head_dim
            + block_offset * num_heads * head_dim
            + head_idx * head_dim;

        const float* k_ptr = key_cache + key_offset;

        // Compute dot product: Q @ K^T
        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += q_ptr[d] * k_ptr[d];
        }
        qk *= scale;

        thread_max = fmaxf(thread_max, qk);
    }

    // Warp-level reduction for max
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_max = fmaxf(thread_max, __shfl_down_sync(0xffffffff, thread_max, offset));
    }

    // First thread in warp writes to shared memory
    if (lane_id == 0) {
        qk_max[warp_id] = thread_max;
    }
    __syncthreads();

    // Final reduction across warps
    if (threadIdx.x < NUM_WARPS) {
        thread_max = qk_max[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_max = thread_max;
        for (int i = 1; i < NUM_WARPS; ++i) {
            global_max = fmaxf(global_max, qk_max[i]);
        }
        qk_max[0] = global_max;
    }
    __syncthreads();

    const float qk_max_val = qk_max[0];

    // Phase 2: Compute exp(qk - max) and sum
    float thread_sum = 0.0f;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_heads * head_dim
            + block_offset * num_heads * head_dim
            + head_idx * head_dim;

        const float* k_ptr = key_cache + key_offset;

        // Recompute QK
        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += q_ptr[d] * k_ptr[d];
        }
        qk *= scale;

        // Compute exp(qk - max)
        const float exp_qk = expf(qk - qk_max_val);
        thread_sum += exp_qk;

        // Store for later use
        out_shared[threadIdx.x] = exp_qk;
    }

    // Warp-level reduction for sum
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
    }

    if (lane_id == 0) {
        exp_sum[warp_id] = thread_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_sum = 0.0f;
        for (int i = 0; i < NUM_WARPS; ++i) {
            global_sum += exp_sum[i];
        }
        exp_sum[0] = global_sum;
    }
    __syncthreads();

    const float exp_sum_val = exp_sum[0];

    // Phase 3: Compute attention output (softmax @ V)
    for (int d = 0; d < head_dim; ++d) {
        float thread_out = 0.0f;

        for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
            const int block_idx = token_idx / BLOCK_SIZE;
            const int block_offset = token_idx % BLOCK_SIZE;
            const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

            // Get attention weight from phase 2
            const float attn_weight = out_shared[threadIdx.x] / exp_sum_val;

            // Value cache offset
            const int value_offset = layer_offset
                + physical_block * BLOCK_SIZE * num_heads * head_dim
                + block_offset * num_heads * head_dim
                + head_idx * head_dim;

            const float* v_ptr = value_cache + value_offset;

            // Accumulate: attn_weight * V[d]
            thread_out += attn_weight * v_ptr[d];
        }

        // Warp-level reduction
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            thread_out += __shfl_down_sync(0xffffffff, thread_out, offset);
        }

        // Write output
        if (threadIdx.x == 0) {
            const int out_offset = (batch_idx * num_heads + head_idx) * head_dim + d;
            output[out_offset] = thread_out;
        }
    }
}

/// Paged Attention Kernel (FP16)
///
/// FP16 version for better performance on modern GPUs.
__global__ void paged_attention_fp16_kernel(
    half* __restrict__ output,
    const half* __restrict__ query,
    const half* __restrict__ key_cache,
    const half* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int layer_idx,
    const int num_heads,
    const int head_dim,
    const int num_blocks,
    const int max_num_blocks_per_seq,
    const float scale
) {
    // Similar to FP32 version but using half precision
    // Implementation omitted for brevity - would be similar structure
}

// C interface for Rust FFI
extern "C" {

void launch_paged_attention_fp32(
    float* output,
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    cudaStream_t stream
) {
    // Grid: [batch_size, num_heads]
    dim3 grid(batch_size, num_heads);
    dim3 block(BLOCK_THREADS);

    paged_attention_fp32_kernel<<<grid, block, 0, stream>>>(
        output,
        query,
        key_cache,
        value_cache,
        block_tables,
        seq_lens,
        layer_idx,
        num_heads,
        head_dim,
        num_blocks,
        max_num_blocks_per_seq,
        scale
    );
}

} // extern "C"
