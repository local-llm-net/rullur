/**
 * Fused RoPE + Flash Attention v2 CUDA Kernel (GQA + flat layout)
 *
 * Fuses Rotary Position Embedding (RoPE) application into the FlashAttention
 * forward pass. Q and K tiles are rotated in-place during shared-memory load,
 * eliminating separate RoPE kernel launches.
 *
 * Layout: flat [batch, seq, num_heads * head_dim] (matches rullur's QKV GEMM
 * output — no reshape needed). GQA-aware: K/V use num_kv_heads with
 * heads_per_kv = num_heads / num_kv_heads grouping.
 *
 * Uses HF "rotate_half" RoPE convention (pairs element j with j+head_dim/2),
 * matching rope_kernel.cu.
 *
 * Reference: https://arxiv.org/abs/2307.08691 (FA2)
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32
#define MAX_THREADS_PER_BLOCK 1024

#define BLOCK_M 64
#define BLOCK_N 32

__device__ inline void apply_rope_pair(
    float x1, float x2,
    float cos_val, float sin_val,
    float* out1, float* out2
) {
    *out1 = x1 * cos_val - x2 * sin_val;
    *out2 = x1 * sin_val + x2 * cos_val;
}

/**
 * Fused RoPE + Flash Attention 2 Forward Pass (FP32, GQA, flat layout)
 *
 * @param Q: Query [batch, seq_len, num_q_heads * head_dim] (pre-RoPE)
 * @param K: Key [batch, seq_len, num_kv_heads * head_dim] (pre-RoPE)
 * @param V: Value [batch, seq_len, num_kv_heads * head_dim]
 * @param cos_cache: [max_seq_len, head_dim/2]
 * @param sin_cache: [max_seq_len, head_dim/2]
 * @param O: Output [batch, seq_len, num_q_heads * head_dim]
 * @param l: Logsumexp [batch, seq_len, num_q_heads] (optional, may be NULL)
 * @param m: Max values [batch, seq_len, num_q_heads] (optional, may be NULL)
 */
template <int BLOCK_HEADDIM>
__global__ void fused_rope_flash_attention_v2_forward_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    float* __restrict__ O,
    float* __restrict__ l,
    float* __restrict__ m,
    const int batch_size,
    const int seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const int max_seq_len,
    const float scale,
    const bool causal
) {
    const int batch_idx = blockIdx.z;
    const int head_idx = blockIdx.y;
    const int q_block_idx = blockIdx.x;

    const int heads_per_kv = num_q_heads / num_kv_heads;
    const int kv_head = head_idx / heads_per_kv;
    const int q_hidden = num_q_heads * head_dim;
    const int kv_hidden = num_kv_heads * head_dim;
    const int half_dim = head_dim / 2;

    __shared__ float Q_smem[BLOCK_M * BLOCK_HEADDIM];
    __shared__ float K_smem[BLOCK_N * BLOCK_HEADDIM];
    __shared__ float V_smem[BLOCK_N * BLOCK_HEADDIM];
    __shared__ float S_smem[BLOCK_M * BLOCK_N];

    const int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;

    const int q_start = q_block_idx * BLOCK_M;
    const int q_end = min(q_start + BLOCK_M, seq_len);

    if (q_start >= seq_len) return;

    float O_acc[BLOCK_HEADDIM] = {0};
    float m_i = -INFINITY;
    float l_i = 0.0f;

    // Flat layout offsets: Q[batch, seq, q_hidden] -> q_row = batch*seq*hidden + pos*hidden + head*head_dim
    // K[batch, seq, kv_hidden] -> k_row = batch*seq*kv_hidden + pos*kv_hidden + kv_head*head_dim
    const int q_batch_offset = batch_idx * seq_len * q_hidden;
    const int kv_batch_offset = batch_idx * seq_len * kv_hidden;

    // Load Q tile with fused RoPE (rotate_half: pair j with j+half_dim)
    for (int i = thread_idx; i < BLOCK_M * half_dim; i += blockDim.x * blockDim.y) {
        int row = i / half_dim;
        int col = i % half_dim;
        int global_row = q_start + row;

        if (global_row < seq_len && col < half_dim) {
            int q_base = q_batch_offset + global_row * q_hidden + head_idx * head_dim;
            float x1 = Q[q_base + col];
            float x2 = Q[q_base + col + half_dim];
            float cos_val = cos_cache[global_row * half_dim + col];
            float sin_val = sin_cache[global_row * half_dim + col];
            apply_rope_pair(x1, x2, cos_val, sin_val,
                &Q_smem[row * BLOCK_HEADDIM + col],
                &Q_smem[row * BLOCK_HEADDIM + col + half_dim]);
        } else {
            Q_smem[row * BLOCK_HEADDIM + col] = 0.0f;
            Q_smem[row * BLOCK_HEADDIM + col + half_dim] = 0.0f;
        }
    }
    __syncthreads();

    const int num_k_blocks = (seq_len + BLOCK_N - 1) / BLOCK_N;

    for (int k_block_idx = 0; k_block_idx < num_k_blocks; k_block_idx++) {
        const int k_start = k_block_idx * BLOCK_N;
        const int k_end = min(k_start + BLOCK_N, seq_len);

        if (causal && k_start > q_end) break;

        // Load K tile with fused RoPE (rotate_half)
        for (int i = thread_idx; i < BLOCK_N * half_dim; i += blockDim.x * blockDim.y) {
            int row = i / half_dim;
            int col = i % half_dim;
            int global_row = k_start + row;

            if (global_row < seq_len && col < half_dim) {
                int k_base = kv_batch_offset + global_row * kv_hidden + kv_head * head_dim;
                float x1 = K[k_base + col];
                float x2 = K[k_base + col + half_dim];
                float cos_val = cos_cache[global_row * half_dim + col];
                float sin_val = sin_cache[global_row * half_dim + col];
                apply_rope_pair(x1, x2, cos_val, sin_val,
                    &K_smem[row * BLOCK_HEADDIM + col],
                    &K_smem[row * BLOCK_HEADDIM + col + half_dim]);
            } else {
                K_smem[row * BLOCK_HEADDIM + col] = 0.0f;
                K_smem[row * BLOCK_HEADDIM + col + half_dim] = 0.0f;
            }
        }

        // Load V tile (no RoPE for V)
        for (int i = thread_idx; i < BLOCK_N * BLOCK_HEADDIM; i += blockDim.x * blockDim.y) {
            int row = i / BLOCK_HEADDIM;
            int col = i % BLOCK_HEADDIM;
            int global_row = k_start + row;

            if (global_row < seq_len && col < head_dim) {
                int v_base = kv_batch_offset + global_row * kv_hidden + kv_head * head_dim;
                V_smem[row * BLOCK_HEADDIM + col] = V[v_base + col];
            } else {
                V_smem[row * BLOCK_HEADDIM + col] = 0.0f;
            }
        }
        __syncthreads();

        // Compute S = Q @ K^T (scaled attention scores)
        for (int i = thread_idx; i < BLOCK_M * BLOCK_N; i += blockDim.x * blockDim.y) {
            int row = i / BLOCK_N;
            int col = i % BLOCK_N;

            float score = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                score += Q_smem[row * BLOCK_HEADDIM + d] * K_smem[col * BLOCK_HEADDIM + d];
            }
            score *= scale;

            int global_row = q_start + row;
            int global_col = k_start + col;

            if (causal && global_col > global_row) {
                score = -INFINITY;
            }

            S_smem[row * BLOCK_N + col] = score;
        }
        __syncthreads();

        // Online softmax update
        if (threadIdx.x == 0 && threadIdx.y < BLOCK_M) {
            int row = threadIdx.y;
            int global_row = q_start + row;

            if (global_row < seq_len) {
                float m_ij = -INFINITY;
                for (int col = 0; col < BLOCK_N; col++) {
                    m_ij = fmaxf(m_ij, S_smem[row * BLOCK_N + col]);
                }

                float m_new = fmaxf(m_i, m_ij);

                float l_ij = 0.0f;
                for (int col = 0; col < BLOCK_N; col++) {
                    float p = expf(S_smem[row * BLOCK_N + col] - m_new);
                    S_smem[row * BLOCK_N + col] = p;
                    l_ij += p;
                }

                float scale_factor = expf(m_i - m_new);
                l_i = scale_factor * l_i + l_ij;
                m_i = m_new;

                for (int d = 0; d < head_dim; d++) {
                    O_acc[d] *= scale_factor;
                }
            }
        }
        __syncthreads();

        // Compute O += P @ V
        for (int row = threadIdx.y; row < BLOCK_M; row += blockDim.y) {
            int global_row = q_start + row;

            if (global_row < seq_len) {
                for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                    float sum = 0.0f;
                    for (int col = 0; col < BLOCK_N; col++) {
                        sum += S_smem[row * BLOCK_N + col] * V_smem[col * BLOCK_HEADDIM + d];
                    }
                    O_acc[d] += sum;
                }
            }
        }
        __syncthreads();
    }

    // Write final output
    for (int row = threadIdx.y; row < BLOCK_M; row += blockDim.y) {
        int global_row = q_start + row;

        if (global_row < seq_len) {
            int o_base = q_batch_offset + global_row * q_hidden + head_idx * head_dim;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                O[o_base + d] = O_acc[d] / l_i;
            }

            if (threadIdx.x == 0 && l && m) {
                int lm_idx = batch_idx * seq_len * num_q_heads + global_row * num_q_heads + head_idx;
                l[lm_idx] = logf(l_i) + m_i;
                m[lm_idx] = m_i;
            }
        }
    }
}

// External C interface
extern "C" {

void fused_rope_flash_attention_v2_forward(
    const float* Q,
    const float* K,
    const float* V,
    const float* cos_cache,
    const float* sin_cache,
    float* O,
    float* l,
    float* m,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    int max_seq_len,
    float scale,
    bool causal,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((seq_len + BLOCK_M - 1) / BLOCK_M, num_q_heads, batch_size);

    if (head_dim == 64) {
        fused_rope_flash_attention_v2_forward_kernel<64><<<grid, block, 0, stream>>>(
            Q, K, V, cos_cache, sin_cache, O, l, m,
            batch_size, seq_len, num_q_heads, num_kv_heads, head_dim, max_seq_len, scale, causal
        );
    } else if (head_dim == 128) {
        fused_rope_flash_attention_v2_forward_kernel<128><<<grid, block, 0, stream>>>(
            Q, K, V, cos_cache, sin_cache, O, l, m,
            batch_size, seq_len, num_q_heads, num_kv_heads, head_dim, max_seq_len, scale, causal
        );
    } else {
        fprintf(stderr, "fused_rope_flash_attention_v2_forward: unsupported head_dim=%d\n", head_dim);
    }
}

} // extern "C"