/**
 * Flash Attention for AMD ROCm/HIP
 *
 * HIP port of Flash Attention algorithm for AMD GPUs.
 * Supports FP32 and FP16 precision.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define WARP_SIZE 64  // AMD wavefront size
#define BLOCK_SIZE 128
#define HEAD_DIM 128

/**
 * Flash Attention Forward Pass (FP32)
 *
 * Implements tiled Flash Attention with O(n) memory complexity.
 *
 * Arguments:
 *   Q, K, V: [batch_size, num_heads, seq_len, head_dim]
 *   O: Output [batch_size, num_heads, seq_len, head_dim]
 *   scale: Attention scale (1 / sqrt(head_dim))
 *   causal: Whether to apply causal masking
 */
__global__ void flash_attention_forward_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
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

    const int batch_idx = blockIdx.z;
    const int head_idx = blockIdx.y;
    const int q_block_idx = blockIdx.x;

    const int tid = threadIdx.x;
    const int q_start = q_block_idx * BLOCK_SIZE;

    // Load Q block into shared memory
    for (int i = tid; i < BLOCK_SIZE && (q_start + i) < seq_len; i += blockDim.x) {
        for (int d = 0; d < head_dim; d++) {
            const int q_idx = ((batch_idx * num_heads + head_idx) * seq_len + q_start + i) * head_dim + d;
            Q_block[i][d] = Q[q_idx];
        }
    }

    // Initialize output accumulators
    float O_local[HEAD_DIM];
    float m_prev = -INFINITY;  // Running max
    float l_prev = 0.0f;       // Running sum of exp

    for (int d = 0; d < head_dim; d++) {
        O_local[d] = 0.0f;
    }

    // Iterate over K, V blocks
    for (int k_block_idx = 0; k_block_idx < (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE; k_block_idx++) {
        const int k_start = k_block_idx * BLOCK_SIZE;

        __syncthreads();

        // Load K block
        for (int i = tid; i < BLOCK_SIZE && (k_start + i) < seq_len; i += blockDim.x) {
            for (int d = 0; d < head_dim; d++) {
                const int k_idx = ((batch_idx * num_heads + head_idx) * seq_len + k_start + i) * head_dim + d;
                K_block[i][d] = K[k_idx];
            }
        }

        // Load V block
        for (int i = tid; i < BLOCK_SIZE && (k_start + i) < seq_len; i += blockDim.x) {
            for (int d = 0; d < head_dim; d++) {
                const int v_idx = ((batch_idx * num_heads + head_idx) * seq_len + k_start + i) * head_dim + d;
                V_block[i][d] = V[v_idx];
            }
        }

        __syncthreads();

        // Compute attention scores: Q @ K^T
        if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                float score = 0.0f;

                for (int d = 0; d < head_dim; d++) {
                    score += Q_block[tid][d] * K_block[j][d];
                }

                score *= scale;

                // Apply causal mask
                if (causal && (k_start + j) > (q_start + tid)) {
                    score = -INFINITY;
                }

                scores[tid][j] = score;
            }
        }

        __syncthreads();

        // Online softmax computation
        if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
            // Find max in this block
            float m_curr = -INFINITY;
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                m_curr = fmaxf(m_curr, scores[tid][j]);
            }

            // Update running max
            float m_new = fmaxf(m_prev, m_curr);

            // Compute exp and sum
            float l_curr = 0.0f;
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                l_curr += expf(scores[tid][j] - m_new);
            }

            // Update output
            float l_new = expf(m_prev - m_new) * l_prev + l_curr;

            for (int d = 0; d < head_dim; d++) {
                O_local[d] = expf(m_prev - m_new) * O_local[d];
            }

            // Add contribution from current block
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                float att = expf(scores[tid][j] - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O_local[d] += att * V_block[j][d];
                }
            }

            // Update running statistics
            m_prev = m_new;
            l_prev = l_new;
        }

        __syncthreads();
    }

    // Write output (normalize by sum)
    if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
        for (int d = 0; d < head_dim; d++) {
            const int o_idx = ((batch_idx * num_heads + head_idx) * seq_len + q_start + tid) * head_dim + d;
            O[o_idx] = O_local[d] / l_prev;
        }
    }
}

/**
 * Flash Attention Forward Pass (FP16)
 *
 * FP16 version using __half2 for 2x throughput
 */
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
    // Use FP32 accumulators for numerical stability
    __shared__ float Q_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float K_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float V_block[BLOCK_SIZE][HEAD_DIM];
    __shared__ float scores[BLOCK_SIZE][BLOCK_SIZE];

    const int batch_idx = blockIdx.z;
    const int head_idx = blockIdx.y;
    const int q_block_idx = blockIdx.x;

    const int tid = threadIdx.x;
    const int q_start = q_block_idx * BLOCK_SIZE;

    // Load Q block (convert FP16 -> FP32)
    for (int i = tid; i < BLOCK_SIZE && (q_start + i) < seq_len; i += blockDim.x) {
        for (int d = 0; d < head_dim; d++) {
            const int q_idx = ((batch_idx * num_heads + head_idx) * seq_len + q_start + i) * head_dim + d;
            Q_block[i][d] = __half2float(Q[q_idx]);
        }
    }

    float O_local[HEAD_DIM];
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (int d = 0; d < head_dim; d++) {
        O_local[d] = 0.0f;
    }

    for (int k_block_idx = 0; k_block_idx < (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE; k_block_idx++) {
        const int k_start = k_block_idx * BLOCK_SIZE;

        __syncthreads();

        // Load K block
        for (int i = tid; i < BLOCK_SIZE && (k_start + i) < seq_len; i += blockDim.x) {
            for (int d = 0; d < head_dim; d++) {
                const int k_idx = ((batch_idx * num_heads + head_idx) * seq_len + k_start + i) * head_dim + d;
                K_block[i][d] = __half2float(K[k_idx]);
            }
        }

        // Load V block
        for (int i = tid; i < BLOCK_SIZE && (k_start + i) < seq_len; i += blockDim.x) {
            for (int d = 0; d < head_dim; d++) {
                const int v_idx = ((batch_idx * num_heads + head_idx) * seq_len + k_start + i) * head_dim + d;
                V_block[i][d] = __half2float(V[v_idx]);
            }
        }

        __syncthreads();

        // Compute scores
        if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                float score = 0.0f;

                for (int d = 0; d < head_dim; d++) {
                    score += Q_block[tid][d] * K_block[j][d];
                }

                score *= scale;

                if (causal && (k_start + j) > (q_start + tid)) {
                    score = -INFINITY;
                }

                scores[tid][j] = score;
            }
        }

        __syncthreads();

        // Online softmax
        if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
            float m_curr = -INFINITY;
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                m_curr = fmaxf(m_curr, scores[tid][j]);
            }

            float m_new = fmaxf(m_prev, m_curr);

            float l_curr = 0.0f;
            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                l_curr += expf(scores[tid][j] - m_new);
            }

            float l_new = expf(m_prev - m_new) * l_prev + l_curr;

            for (int d = 0; d < head_dim; d++) {
                O_local[d] = expf(m_prev - m_new) * O_local[d];
            }

            for (int j = 0; j < BLOCK_SIZE && (k_start + j) < seq_len; j++) {
                float att = expf(scores[tid][j] - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O_local[d] += att * V_block[j][d];
                }
            }

            m_prev = m_new;
            l_prev = l_new;
        }

        __syncthreads();
    }

    // Write output (convert FP32 -> FP16)
    if (tid < BLOCK_SIZE && (q_start + tid) < seq_len) {
        for (int d = 0; d < head_dim; d++) {
            const int o_idx = ((batch_idx * num_heads + head_idx) * seq_len + q_start + tid) * head_dim + d;
            O[o_idx] = __float2half(O_local[d] / l_prev);
        }
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Launch Flash Attention (FP32)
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
    hipStream_t stream
) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE, num_heads, batch_size);

    hipLaunchKernelGGL(
        flash_attention_forward_fp32,
        grid, block, 0, stream,
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );
}

/**
 * Launch Flash Attention (FP16)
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
    hipStream_t stream
) {
    dim3 block(BLOCK_SIZE);
    dim3 grid((seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE, num_heads, batch_size);

    hipLaunchKernelGGL(
        flash_attention_forward_fp16,
        grid, block, 0, stream,
        reinterpret_cast<const __half*>(Q),
        reinterpret_cast<const __half*>(K),
        reinterpret_cast<const __half*>(V),
        reinterpret_cast<__half*>(O),
        batch_size, num_heads, seq_len, head_dim, scale, causal
    );
}

} // extern "C"
