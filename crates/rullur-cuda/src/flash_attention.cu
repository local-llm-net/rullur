/**
 * Flash Attention CUDA Kernel
 *
 * Implements memory-efficient attention using tiled computation.
 * Based on "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
 * https://arxiv.org/abs/2205.14135
 *
 * Key optimizations:
 * - Tiled computation to fit in SRAM (shared memory)
 * - Fused softmax computation
 * - Online softmax trick for numerical stability
 * - Optimized for A100 tensor cores
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 128  // Optimal for A100
// HEAD_DIM is now a template parameter to support both 64 and 128

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

/**
 * Flash Attention Forward Kernel (FP32)
 *
 * Computes: O = softmax(Q @ K^T / sqrt(d)) @ V
 *
 * Grid: (num_heads, batch_size)
 * Block: (BLOCK_SIZE, 1)
 *
 * Each block processes BLOCK_SIZE query tokens for one head.
 * Uses tiling to process keys/values in chunks.
 */
template <int HEAD_DIM>
__global__ void flash_attention_forward_fp32(
    const float* __restrict__ Q,    // [batch, num_heads, seq_len, head_dim]
    const float* __restrict__ K,    // [batch, num_heads, seq_len, head_dim]
    const float* __restrict__ V,    // [batch, num_heads, seq_len, head_dim]
    float* __restrict__ O,          // [batch, num_heads, seq_len, head_dim]
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int head_dim,
    const float scale,
    const bool causal
) {
    // Shared memory for Q, K, V blocks
    __shared__ float Q_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float K_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float V_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float scores[BLOCK_SIZE][BLOCK_SIZE];

    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int q_block_idx = blockIdx.z;
    const int tid = threadIdx.x;

    // Calculate offsets
    const int batch_head_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    const int q_start = q_block_idx * BLOCK_SIZE;
    const int q_end = min(q_start + BLOCK_SIZE, seq_len);
    const int num_q = q_end - q_start;

    // Initialize output accumulator
    float O_local[HEAD_DIM];
    float m_prev = -INFINITY;  // Running max for online softmax
    float l_prev = 0.0f;       // Running sum for online softmax

    #pragma unroll
    for (int i = 0; i < HEAD_DIM; i++) {
        O_local[i] = 0.0f;
    }

    // Load Q block into shared memory
    if (tid < num_q) {
        const int q_idx = q_start + tid;
        const float* Q_ptr = Q + batch_head_offset + q_idx * head_dim;

        #pragma unroll
        for (int i = 0; i < HEAD_DIM; i++) {
            Q_block[tid][i] = Q_ptr[i];
        }
    }
    __syncthreads();

    // Iterate over K, V in blocks
    const int num_kv_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int kv_block_idx = 0; kv_block_idx < num_kv_blocks; kv_block_idx++) {
        const int kv_start = kv_block_idx * BLOCK_SIZE;
        const int kv_end = min(kv_start + BLOCK_SIZE, seq_len);
        const int num_kv = kv_end - kv_start;

        // Load K, V blocks into shared memory
        if (tid < num_kv) {
            const int kv_idx = kv_start + tid;
            const float* K_ptr = K + batch_head_offset + kv_idx * head_dim;
            const float* V_ptr = V + batch_head_offset + kv_idx * head_dim;

            #pragma unroll
            for (int i = 0; i < HEAD_DIM; i++) {
                K_block[tid][i] = K_ptr[i];
                V_block[tid][i] = V_ptr[i];
            }
        }
        __syncthreads();

        // Compute attention scores: S = Q @ K^T
        if (tid < num_q) {
            for (int k = 0; k < num_kv; k++) {
                float score = 0.0f;

                #pragma unroll
                for (int d = 0; d < HEAD_DIM; d++) {
                    score += Q_block[tid][d] * K_block[k][d];
                }

                score *= scale;

                // Apply causal mask if needed
                if (causal) {
                    const int q_pos = q_start + tid;
                    const int k_pos = kv_start + k;
                    if (k_pos > q_pos) {
                        score = -INFINITY;
                    }
                }

                scores[tid][k] = score;
            }
        }
        __syncthreads();

        // Online softmax and attention computation
        if (tid < num_q) {
            // Find max score in this block
            float m_curr = -INFINITY;
            for (int k = 0; k < num_kv; k++) {
                m_curr = fmaxf(m_curr, scores[tid][k]);
            }

            // Compute exp(scores - m_curr) and sum
            float l_curr = 0.0f;
            for (int k = 0; k < num_kv; k++) {
                scores[tid][k] = expf(scores[tid][k] - m_curr);
                l_curr += scores[tid][k];
            }

            // Update running statistics and output
            const float m_new = fmaxf(m_prev, m_curr);
            const float exp_m_prev = expf(m_prev - m_new);
            const float exp_m_curr = expf(m_curr - m_new);
            const float l_new = exp_m_prev * l_prev + exp_m_curr * l_curr;

            // Rescale previous output
            const float scale_prev = exp_m_prev * l_prev / l_new;
            const float scale_curr = exp_m_curr / l_new;

            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) {
                O_local[d] = scale_prev * O_local[d];
            }

            // Accumulate new contribution: O += softmax(S) @ V
            for (int k = 0; k < num_kv; k++) {
                const float weight = scale_curr * scores[tid][k];

                #pragma unroll
                for (int d = 0; d < HEAD_DIM; d++) {
                    O_local[d] += weight * V_block[k][d];
                }
            }

            m_prev = m_new;
            l_prev = l_new;
        }
        __syncthreads();
    }

    // Write output
    if (tid < num_q) {
        const int q_idx = q_start + tid;
        float* O_ptr = O + batch_head_offset + q_idx * head_dim;

        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) {
            O_ptr[d] = O_local[d];
        }
    }
}

/**
 * Flash Attention Forward Kernel (FP16)
 *
 * Half-precision storage with FP32 computation for numerical stability.
 * Loads/stores as __half; all accumulation in float.
 */
template <int HEAD_DIM>
__global__ void flash_attention_forward_fp16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const int head_dim,
    const float scale,
    const bool causal
) {
    __shared__ float Q_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float K_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float V_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float scores[BLOCK_SIZE][BLOCK_SIZE];

    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int q_block_idx = blockIdx.z;
    const int tid = threadIdx.x;

    const int batch_head_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    const int q_start = q_block_idx * BLOCK_SIZE;
    const int q_end = min(q_start + BLOCK_SIZE, seq_len);
    const int num_q = q_end - q_start;

    float O_local[HEAD_DIM];
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    #pragma unroll
    for (int i = 0; i < HEAD_DIM; i++) {
        O_local[i] = 0.0f;
    }

    // Load Q block: __half -> float
    if (tid < num_q) {
        const int q_idx = q_start + tid;
        const __half* Q_ptr = Q + batch_head_offset + q_idx * head_dim;

        #pragma unroll
        for (int i = 0; i < HEAD_DIM; i++) {
            Q_block[tid][i] = __half2float(Q_ptr[i]);
        }
    }
    __syncthreads();

    const int num_kv_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int kv_block_idx = 0; kv_block_idx < num_kv_blocks; kv_block_idx++) {
        const int kv_start = kv_block_idx * BLOCK_SIZE;
        const int kv_end = min(kv_start + BLOCK_SIZE, seq_len);
        const int num_kv = kv_end - kv_start;

        // Load K, V blocks: __half -> float
        if (tid < num_kv) {
            const int kv_idx = kv_start + tid;
            const __half* K_ptr = K + batch_head_offset + kv_idx * head_dim;
            const __half* V_ptr = V + batch_head_offset + kv_idx * head_dim;

            #pragma unroll
            for (int i = 0; i < HEAD_DIM; i++) {
                K_block[tid][i] = __half2float(K_ptr[i]);
                V_block[tid][i] = __half2float(V_ptr[i]);
            }
        }
        __syncthreads();

        // Compute attention scores: S = Q @ K^T
        if (tid < num_q) {
            for (int k = 0; k < num_kv; k++) {
                float score = 0.0f;

                #pragma unroll
                for (int d = 0; d < HEAD_DIM; d++) {
                    score += Q_block[tid][d] * K_block[k][d];
                }

                score *= scale;

                if (causal) {
                    const int q_pos = q_start + tid;
                    const int k_pos = kv_start + k;
                    if (k_pos > q_pos) {
                        score = -INFINITY;
                    }
                }

                scores[tid][k] = score;
            }
        }
        __syncthreads();

        // Online softmax and attention computation
        if (tid < num_q) {
            float m_curr = -INFINITY;
            for (int k = 0; k < num_kv; k++) {
                m_curr = fmaxf(m_curr, scores[tid][k]);
            }

            float l_curr = 0.0f;
            for (int k = 0; k < num_kv; k++) {
                scores[tid][k] = expf(scores[tid][k] - m_curr);
                l_curr += scores[tid][k];
            }

            const float m_new = fmaxf(m_prev, m_curr);
            const float exp_m_prev = expf(m_prev - m_new);
            const float exp_m_curr = expf(m_curr - m_new);
            const float l_new = exp_m_prev * l_prev + exp_m_curr * l_curr;

            const float scale_prev = exp_m_prev * l_prev / l_new;
            const float scale_curr = exp_m_curr / l_new;

            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d++) {
                O_local[d] = scale_prev * O_local[d];
            }

            for (int k = 0; k < num_kv; k++) {
                const float weight = scale_curr * scores[tid][k];

                #pragma unroll
                for (int d = 0; d < HEAD_DIM; d++) {
                    O_local[d] += weight * V_block[k][d];
                }
            }

            m_prev = m_new;
            l_prev = l_new;
        }
        __syncthreads();
    }

    // Write output: float -> __half
    if (tid < num_q) {
        const int q_idx = q_start + tid;
        __half* O_ptr = O + batch_head_offset + q_idx * head_dim;

        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d++) {
            O_ptr[d] = __float2half(O_local[d]);
        }
    }
}

/**
 * C API for Rust FFI
 */
extern "C" {

/**
 * Launch Flash Attention kernel (FP32)
 */
void launch_flash_attention_fp32(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    const int num_q_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 grid(num_heads, batch_size, num_q_blocks);
    dim3 block(BLOCK_SIZE);

    if (head_dim == 64) {
        flash_attention_forward_fp32<64><<<grid, block, 0, stream>>>(
            Q, K, V, O,
            batch_size, num_heads, seq_len, head_dim,
            scale, causal
        );
    } else if (head_dim == 128) {
        flash_attention_forward_fp32<128><<<grid, block, 0, stream>>>(
            Q, K, V, O,
            batch_size, num_heads, seq_len, head_dim,
            scale, causal
        );
    } else {
        fprintf(stderr, "flash_attention_forward_fp32: unsupported head_dim=%d\n", head_dim);
    }

    CUDA_CHECK(cudaGetLastError());
}

/**
 * Launch Flash Attention kernel (FP16)
 */
void launch_flash_attention_fp16(
    const void* Q,
    const void* K,
    const void* V,
    void* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    const int num_q_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 grid(num_heads, batch_size, num_q_blocks);
    dim3 block(BLOCK_SIZE);

    if (head_dim == 64) {
        flash_attention_forward_fp16<64><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(Q),
            reinterpret_cast<const __half*>(K),
            reinterpret_cast<const __half*>(V),
            reinterpret_cast<__half*>(O),
            batch_size, num_heads, seq_len, head_dim,
            scale, causal
        );
    } else if (head_dim == 128) {
        flash_attention_forward_fp16<128><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(Q),
            reinterpret_cast<const __half*>(K),
            reinterpret_cast<const __half*>(V),
            reinterpret_cast<__half*>(O),
            batch_size, num_heads, seq_len, head_dim,
            scale, causal
        );
    } else {
        fprintf(stderr, "flash_attention_forward_fp16: unsupported head_dim=%d\n", head_dim);
    }

    CUDA_CHECK(cudaGetLastError());
}

__global__ void flattened_attention_gqa_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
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

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) {
            continue;
        }

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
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
        if (causal && kv_pos > causal_limit) {
            continue;
        }

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) {
            continue;
        }

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
        }
        score *= scale;

        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] += weight * V[kv_base + d];
        }
    }
}

void launch_flattened_attention_gqa_fp32(
    const float* Q,
    const float* K,
    const float* V,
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

    flattened_attention_gqa_fp32<<<grid, block, 0, stream>>>(
        Q,
        K,
        V,
        O,
        batch_size,
        q_seq_len,
        kv_seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        causal
    );

    CUDA_CHECK(cudaGetLastError());
}

// ========================================================================
// KV Cache kernels
// ========================================================================

/**
 * Append new K/V rows to the KV cache.
 *
 * Each CUDA thread copies one element from the source K/V tensor into the
 * cache at the position indicated by `cache_seq_len` (the slot where the
 * next token should be written).
 *
 * Q layout (source K/V): [batch, seq_len, num_kv_heads * head_dim]  (flattened)
 * Cache layout:           [num_layers, batch, max_seq_len, num_kv_heads * head_dim]
 *
 * We only write the rows for a single `layer_idx`.
 */
__global__ void kv_cache_append_fp32(
    const float* __restrict__ new_k,       // [batch, seq_len, kv_hidden]
    const float* __restrict__ new_v,       // [batch, seq_len, kv_hidden]
    float* __restrict__ key_cache,         // [batch, max_seq_len, kv_hidden]
    float* __restrict__ value_cache,       // [batch, max_seq_len, kv_hidden]
    const int batch_size,
    const int seq_len,                     // number of new tokens to append
    const int cache_seq_len,               // current fill position in cache
    const int kv_hidden,                   // num_kv_heads * head_dim
    const int max_seq_len                  // max sequence length (for bounds)
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * kv_hidden;

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int d = idx % kv_hidden;
        const int s = (idx / kv_hidden) % seq_len;
        const int b = idx / (seq_len * kv_hidden);

        const int cache_pos = cache_seq_len + s;
        if (cache_pos >= max_seq_len) return;

        const int src_offset = b * seq_len * kv_hidden + s * kv_hidden + d;
        const int dst_offset = b * max_seq_len * kv_hidden + cache_pos * kv_hidden + d;

        key_cache[dst_offset] = new_k[src_offset];
        value_cache[dst_offset] = new_v[src_offset];
    }
}

void launch_kv_cache_append_fp32(
    const float* new_k,
    const float* new_v,
    float* key_cache,
    float* value_cache,
    int batch_size,
    int seq_len,
    int cache_seq_len,
    int kv_hidden,
    int max_seq_len,
    cudaStream_t stream
) {
    const int total = batch_size * seq_len * kv_hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    kv_cache_append_fp32<<<blocks, threads, 0, stream>>>(
        new_k, new_v, key_cache, value_cache,
        batch_size, seq_len, cache_seq_len, kv_hidden, max_seq_len
    );

    CUDA_CHECK(cudaGetLastError());
}

/**
 * Attention decode kernel with KV cache (GQA).
 *
 * Q:  [batch, q_seq_len, num_q_heads * head_dim]  (typically q_seq_len=1 for decode)
 * K_cache: [batch, max_seq_len, num_kv_heads * head_dim]  (entire cached K)
 * V_cache: [batch, max_seq_len, num_kv_heads * head_dim]  (entire cached V)
 * O:  [batch, q_seq_len, num_q_heads * head_dim]
 *
 * For decode (q_seq_len=1, causal=true), every cached token is attended to,
 * so causal_limit = kv_seq_len - 1.
 */
__global__ void flattened_attention_decode_gqa_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ O,
    const int batch_size,
    const int q_seq_len,
    const int kv_seq_len,           // total cached tokens (cache_seq_len after append)
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool causal,
    const int max_seq_len           // stride for cache rows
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
    // For decode with cache, the causal limit is the end of the cached sequence
    const int causal_limit = causal ? (kv_seq_len - q_seq_len + q_pos) : (kv_seq_len - 1);

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        // Cache layout: [batch, max_seq_len, kv_hidden]
        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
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

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
        }
        score *= scale;

        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] += weight * V_cache[kv_base + d];
        }
    }
}

void launch_flattened_attention_decode_gqa_fp32(
    const float* Q,
    const float* K_cache,
    const float* V_cache,
    float* O,
    int batch_size,
    int q_seq_len,
    int kv_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    int max_seq_len,
    cudaStream_t stream
) {
    dim3 grid(q_seq_len, num_q_heads, batch_size);
    dim3 block(1);

    flattened_attention_decode_gqa_fp32<<<grid, block, 0, stream>>>(
        Q, K_cache, V_cache, O,
        batch_size, q_seq_len, kv_seq_len,
        num_q_heads, num_kv_heads, head_dim,
        causal, max_seq_len
    );

    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
