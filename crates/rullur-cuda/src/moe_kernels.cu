/**
 * Mixture of Experts (MoE) CUDA Kernels
 *
 * Implements:
 * - MoE Routing (top-k gating with softmax normalization)
 * - MoE Combine (weighted sum of expert outputs)
 * - DeepSeek-style fine-grained MoE routing
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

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
#define MAX_TOP_K 8

// ============================================================================
// MoE Routing (Top-K Gating)
// ============================================================================

/**
 * Top-K selection with softmax normalization
 *
 * For each token, finds the top-k experts from gate_logits and
 * computes softmax weights over the selected experts.
 *
 * Input:  gate_logits [num_tokens, num_experts]
 * Output: expert_indices [num_tokens, top_k]
 * Output: expert_weights [num_tokens, top_k]
 *
 * Simple brute-force top-k for small num_experts (8-64).
 */
__global__ void moe_routing_fp32(
    const float* __restrict__ gate_logits,    // [num_tokens, num_experts]
    int* __restrict__ expert_indices,           // [num_tokens, top_k]
    float* __restrict__ expert_weights,         // [num_tokens, top_k]
    const int num_tokens,
    const int num_experts,
    const int top_k
) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    const int base_idx = token * num_experts;

    // Find top-k values and indices using simple selection sort
    // This is efficient for small num_experts (≤ 64)
    float local_vals[MAX_TOP_K];
    int local_indices[MAX_TOP_K];

    // Initialize with first top_k elements
    for (int k = 0; k < top_k; k++) {
        local_vals[k] = gate_logits[base_idx + k];
        local_indices[k] = k;
    }

    // Insertion-sort the initial window
    for (int i = 1; i < top_k; i++) {
        float key = local_vals[i];
        int key_idx = local_indices[i];
        int j = i - 1;
        while (j >= 0 && local_vals[j] < key) {
            local_vals[j + 1] = local_vals[j];
            local_indices[j + 1] = local_indices[j];
            j--;
        }
        local_vals[j + 1] = key;
        local_indices[j + 1] = key_idx;
    }

    // Scan remaining experts and maintain top-k
    for (int e = top_k; e < num_experts; e++) {
        float val = gate_logits[base_idx + e];
        if (val > local_vals[top_k - 1]) {
            // Insert into sorted array
            int j = top_k - 2;
            while (j >= 0 && local_vals[j] < val) {
                local_vals[j + 1] = local_vals[j];
                local_indices[j + 1] = local_indices[j];
                j--;
            }
            local_vals[j + 1] = val;
            local_indices[j + 1] = e;
        }
    }

    // Compute softmax over top-k logits
    float max_val = local_vals[0];
    for (int k = 1; k < top_k; k++) {
        if (local_vals[k] > max_val) max_val = local_vals[k];
    }

    float sum_exp = 0.0f;
    for (int k = 0; k < top_k; k++) {
        local_vals[k] = expf(local_vals[k] - max_val);
        sum_exp += local_vals[k];
    }

    const int out_base = token * top_k;
    for (int k = 0; k < top_k; k++) {
        expert_indices[out_base + k] = local_indices[k];
        expert_weights[out_base + k] = local_vals[k] / sum_exp;
    }
}

// ============================================================================
// MoE Combine
// ============================================================================

/**
 * Weighted sum of expert outputs
 *
 * Input:  expert_outputs [num_tokens, top_k, hidden_size]
 * Input:  expert_weights [num_tokens, top_k]
 * Output: combined [num_tokens, hidden_size]
 *
 * For each token: combined[token, h] = sum_k(weights[token, k] * outputs[token, k, h])
 */
__global__ void moe_combine_fp32(
    const float* __restrict__ expert_outputs,   // [num_tokens, top_k, hidden_size]
    const float* __restrict__ expert_weights,   // [num_tokens, top_k]
    float* __restrict__ combined,               // [num_tokens, hidden_size]
    const int num_tokens,
    const int top_k,
    const int hidden_size
) {
    const int token = blockIdx.x;
    const int h = blockIdx.y * blockDim.x + threadIdx.x;

    if (token >= num_tokens || h >= hidden_size) return;

    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        const float weight = expert_weights[token * top_k + k];
        const float val = expert_outputs[(token * top_k + k) * hidden_size + h];
        sum += weight * val;
    }

    combined[token * hidden_size + h] = sum;
}

// ============================================================================
// DeepSeek MoE Routing
// ============================================================================

/**
 * DeepSeek-style MoE Routing
 *
 * Routes tokens to a mix of shared experts (always active) and
 * top-k routed experts.
 *
 * Input:  gate_logits [num_tokens, num_routed_experts]
 * Output: routed_indices [num_tokens, top_k]
 * Output: routed_weights [num_tokens, top_k]
 *
 * Shared experts are handled separately; this kernel only does routing.
 */
__global__ void deepseek_moe_routing_fp32(
    const float* __restrict__ gate_logits,     // [num_tokens, num_routed_experts]
    int* __restrict__ routed_indices,          // [num_tokens, top_k]
    float* __restrict__ routed_weights,        // [num_tokens, top_k]
    const int num_tokens,
    const int num_routed_experts,
    const int top_k
) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= num_tokens) return;

    const int base_idx = token * num_routed_experts;

    float local_vals[MAX_TOP_K];
    int local_indices[MAX_TOP_K];

    for (int k = 0; k < top_k; k++) {
        local_vals[k] = gate_logits[base_idx + k];
        local_indices[k] = k;
    }

    for (int i = 1; i < top_k; i++) {
        float key = local_vals[i];
        int key_idx = local_indices[i];
        int j = i - 1;
        while (j >= 0 && local_vals[j] < key) {
            local_vals[j + 1] = local_vals[j];
            local_indices[j + 1] = local_indices[j];
            j--;
        }
        local_vals[j + 1] = key;
        local_indices[j + 1] = key_idx;
    }

    for (int e = top_k; e < num_routed_experts; e++) {
        float val = gate_logits[base_idx + e];
        if (val > local_vals[top_k - 1]) {
            int j = top_k - 2;
            while (j >= 0 && local_vals[j] < val) {
                local_vals[j + 1] = local_vals[j];
                local_indices[j + 1] = local_indices[j];
                j--;
            }
            local_vals[j + 1] = val;
            local_indices[j + 1] = e;
        }
    }

    float max_val = local_vals[0];
    for (int k = 1; k < top_k; k++) {
        if (local_vals[k] > max_val) max_val = local_vals[k];
    }

    float sum_exp = 0.0f;
    for (int k = 0; k < top_k; k++) {
        local_vals[k] = expf(local_vals[k] - max_val);
        sum_exp += local_vals[k];
    }

    const int out_base = token * top_k;
    for (int k = 0; k < top_k; k++) {
        routed_indices[out_base + k] = local_indices[k];
        routed_weights[out_base + k] = local_vals[k] / sum_exp;
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

void launch_moe_routing_fp32(
    const float* gate_logits,
    int* expert_indices,
    float* expert_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    cudaStream_t stream
) {
    const int blocks = (num_tokens + BLOCK_SIZE - 1) / BLOCK_SIZE;

    moe_routing_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        gate_logits, expert_indices, expert_weights,
        num_tokens, num_experts, top_k
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_moe_combine_fp32(
    const float* expert_outputs,
    const float* expert_weights,
    float* combined,
    int num_tokens,
    int top_k,
    int hidden_size,
    cudaStream_t stream
) {
    const int h_threads = 256;
    const int h_blocks = (hidden_size + h_threads - 1) / h_threads;

    dim3 grid(num_tokens, h_blocks);
    dim3 block(h_threads);

    moe_combine_fp32<<<grid, block, 0, stream>>>(
        expert_outputs, expert_weights, combined,
        num_tokens, top_k, hidden_size
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_deepseek_moe_routing_fp32(
    const float* gate_logits,
    int* routed_indices,
    float* routed_weights,
    int num_tokens,
    int num_routed_experts,
    int top_k,
    cudaStream_t stream
) {
    const int blocks = (num_tokens + BLOCK_SIZE - 1) / BLOCK_SIZE;

    deepseek_moe_routing_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        gate_logits, routed_indices, routed_weights,
        num_tokens, num_routed_experts, top_k
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
