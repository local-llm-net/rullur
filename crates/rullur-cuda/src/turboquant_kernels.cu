/**
 * TurboQuant Compressed KV Cache CUDA Kernels
 *
 * Implements online KV cache compression using per-dimension scalar
 * quantization with random rotation, matching the CPU TurboQuant algorithm.
 *
 * Operations:
 * - Quantize: normalize → rotate → scalar quantize to codebook levels
 * - Dequantize: lookup → inverse rotate → denormalize
 * - Fused attention QK: compute scores directly from compressed keys
 * - Fused attention V: compute output directly from compressed values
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

// ============================================================================
// TurboQuant Quantize
// ============================================================================

/**
 * Per-vector L2 normalization
 *
 * Computes norm and normalized vector in one pass.
 * output = input / ||input||_2
 */
__global__ void turboquant_normalize_fp32(
    const float* __restrict__ input,   // [num_vectors, dim]
    float* __restrict__ output,        // [num_vectors, dim]
    float* __restrict__ norms,         // [num_vectors]
    const int num_vectors,
    const int dim
) {
    const int v = blockIdx.x;
    if (v >= num_vectors) return;

    const int base = v * dim;

    // Compute L2 norm using shared memory reduction
    __shared__ float shared_norm;
    if (threadIdx.x == 0) shared_norm = 0.0f;
    __syncthreads();

    float local_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float val = input[base + d];
        local_sum += val * val;
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    if (threadIdx.x % 32 == 0) {
        atomicAdd(&shared_norm, local_sum);
    }
    __syncthreads();

    float norm = sqrtf(shared_norm);
    if (threadIdx.x == 0) {
        norms[v] = norm;
    }

    float inv_norm = (norm > 1e-10f) ? 1.0f / norm : 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        output[base + d] = input[base + d] * inv_norm;
    }
}

/**
 * Random rotation: Y = X @ R^T
 *
 * input: [num_vectors, dim]
 * rotation: [dim, dim] orthogonal matrix
 * output: [num_vectors, dim]
 */
__global__ void turboquant_rotate_fp32(
    const float* __restrict__ input,      // [num_vectors, dim]
    const float* __restrict__ rotation,   // [dim, dim]
    float* __restrict__ output,           // [num_vectors, dim]
    const int num_vectors,
    const int dim
) {
    const int v = blockIdx.x;
    const int d_out = threadIdx.x;
    if (v >= num_vectors || d_out >= dim) return;

    float sum = 0.0f;
    for (int d_in = 0; d_in < dim; d_in++) {
        sum += input[v * dim + d_in] * rotation[d_in * dim + d_out];
    }
    output[v * dim + d_out] = sum;
}

/**
 * Scalar quantization to codebook levels
 *
 * For each dimension, find the nearest codebook entry.
 * codebook: [codebook_size] sorted levels
 * output indices: [num_vectors, dim] packed as uint8
 */
__global__ void turboquant_quantize_fp32(
    const float* __restrict__ rotated,      // [num_vectors, dim]
    const float* __restrict__ codebook,     // [codebook_size]
    unsigned char* __restrict__ indices,    // [num_vectors, dim]
    const int num_vectors,
    const int dim,
    const int codebook_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_vectors * dim;
    if (idx >= total) return;

    const float val = rotated[idx];

    // Binary search in sorted codebook
    int left = 0;
    int right = codebook_size - 1;
    int best_idx = 0;
    float best_dist = fabsf(val - codebook[0]);

    // For small codebook_size (≤ 16), linear scan is faster
    if (codebook_size <= 16) {
        for (int i = 1; i < codebook_size; i++) {
            float dist = fabsf(val - codebook[i]);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = i;
            }
        }
    } else {
        // Binary search for approximate region, then linear scan neighbors
        while (left <= right) {
            int mid = (left + right) / 2;
            if (codebook[mid] < val) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        // Check neighborhood
        int start = max(0, left - 2);
        int end = min(codebook_size, left + 2);
        for (int i = start; i < end; i++) {
            float dist = fabsf(val - codebook[i]);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = i;
            }
        }
    }

    indices[idx] = (unsigned char)best_idx;
}

// ============================================================================
// TurboQuant Dequantize
// ============================================================================

/**
 * Lookup codebook values from indices
 */
__global__ void turboquant_lookup_fp32(
    const unsigned char* __restrict__ indices,   // [num_vectors, dim]
    const float* __restrict__ codebook,          // [codebook_size]
    float* __restrict__ output,                  // [num_vectors, dim]
    const int num_vectors,
    const int dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_vectors * dim;
    if (idx >= total) return;

    output[idx] = codebook[indices[idx]];
}

/**
 * Inverse rotation: Y = X @ R
 *
 * rotation: [dim, dim] (same matrix as forward, but transposed multiply)
 */
__global__ void turboquant_rotate_inverse_fp32(
    const float* __restrict__ input,       // [num_vectors, dim]
    const float* __restrict__ rotation,    // [dim, dim]
    float* __restrict__ output,            // [num_vectors, dim]
    const int num_vectors,
    const int dim
) {
    const int v = blockIdx.x;
    const int d_out = threadIdx.x;
    if (v >= num_vectors || d_out >= dim) return;

    float sum = 0.0f;
    for (int d_in = 0; d_in < dim; d_in++) {
        sum += input[v * dim + d_in] * rotation[d_out * dim + d_in];
    }
    output[v * dim + d_out] = sum;
}

/**
 * Denormalize: output = input * norm
 */
__global__ void turboquant_denormalize_fp32(
    const float* __restrict__ input,    // [num_vectors, dim]
    const float* __restrict__ norms,    // [num_vectors]
    float* __restrict__ output,         // [num_vectors, dim]
    const int num_vectors,
    const int dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_vectors * dim;
    if (idx >= total) return;

    const int v = idx / dim;
    output[idx] = input[idx] * norms[v];
}

// ============================================================================
// Fused TurboQuant Attention QK
// ============================================================================

/**
 * Fused attention Q·K^T from compressed keys
 *
 * Computes: scores[q, t] = sum_d(query[q, d] * lookup(k_indices[t, d]) * k_norms[t])
 *
 * query: [num_q, dim]
 * k_indices: [seq_len, dim]
 * k_norms: [seq_len]
 * codebook: [codebook_size]
 * scores: [num_q, seq_len]
 */
__global__ void turboquant_attention_qk_fp32(
    const float* __restrict__ query,          // [num_q, dim]
    const unsigned char* __restrict__ k_indices,  // [seq_len, dim]
    const float* __restrict__ k_norms,        // [seq_len]
    const float* __restrict__ codebook,       // [codebook_size]
    float* __restrict__ scores,               // [num_q, seq_len]
    const int num_q,
    const int seq_len,
    const int dim
) {
    const int q = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;

    if (q >= num_q || t >= seq_len) return;

    float sum = 0.0f;
    for (int d = 0; d < dim; d++) {
        unsigned char idx = k_indices[t * dim + d];
        float k_val = codebook[idx];
        sum += query[q * dim + d] * k_val;
    }

    scores[q * seq_len + t] = sum * k_norms[t];
}

// ============================================================================
// Fused TurboQuant Attention V
// ============================================================================

/**
 * Fused attention V retrieval from compressed values
 *
 * Computes: output[q, d] = sum_t(attn_weights[q, t] * lookup(v_indices[t, d]) * v_norms[t])
 *
 * attn_weights: [num_q, seq_len]
 * v_indices: [seq_len, dim]
 * v_norms: [seq_len]
 * codebook: [codebook_size]
 * output: [num_q, dim]
 */
__global__ void turboquant_attention_v_fp32(
    const float* __restrict__ attn_weights,    // [num_q, seq_len]
    const unsigned char* __restrict__ v_indices,   // [seq_len, dim]
    const float* __restrict__ v_norms,         // [seq_len]
    const float* __restrict__ codebook,        // [codebook_size]
    float* __restrict__ output,              // [num_q, dim]
    const int num_q,
    const int seq_len,
    const int dim
) {
    const int q = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (q >= num_q || d >= dim) return;

    float sum = 0.0f;
    for (int t = 0; t < seq_len; t++) {
        unsigned char idx = v_indices[t * dim + d];
        float v_val = codebook[idx];
        sum += attn_weights[q * seq_len + t] * v_val * v_norms[t];
    }

    output[q * dim + d] = sum;
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

void launch_turboquant_quantize_fp32(
    const float* input,
    const float* rotation,
    const float* codebook,
    unsigned char* indices,
    float* norms,
    int num_vectors,
    int dim,
    int codebook_size,
    cudaStream_t stream
) {
    // Allocate temp buffer for normalized + rotated vectors
    float* temp;
    cudaMalloc(&temp, num_vectors * dim * sizeof(float));

    // Step 1: Normalize
    dim3 norm_grid(num_vectors);
    dim3 norm_block(min(dim, BLOCK_SIZE));
    turboquant_normalize_fp32<<<norm_grid, norm_block, 0, stream>>>(
        input, temp, norms, num_vectors, dim
    );

    // Step 2: Rotate
    dim3 rot_grid(num_vectors);
    dim3 rot_block(min(dim, BLOCK_SIZE));
    turboquant_rotate_fp32<<<rot_grid, rot_block, 0, stream>>>(
        temp, rotation, temp, num_vectors, dim
    );

    // Step 3: Quantize
    int total = num_vectors * dim;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    turboquant_quantize_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        temp, codebook, indices, num_vectors, dim, codebook_size
    );

    cudaFree(temp);
    CUDA_CHECK(cudaGetLastError());
}

void launch_turboquant_dequantize_fp32(
    const unsigned char* indices,
    const float* rotation,
    const float* codebook,
    const float* norms,
    float* output,
    int num_vectors,
    int dim,
    int codebook_size,
    cudaStream_t stream
) {
    // Allocate temp buffer
    float* temp;
    cudaMalloc(&temp, num_vectors * dim * sizeof(float));

    // Step 1: Lookup
    int total = num_vectors * dim;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    turboquant_lookup_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        indices, codebook, temp, num_vectors, dim
    );

    // Step 2: Inverse rotate
    dim3 rot_grid(num_vectors);
    dim3 rot_block(min(dim, BLOCK_SIZE));
    turboquant_rotate_inverse_fp32<<<rot_grid, rot_block, 0, stream>>>(
        temp, rotation, temp, num_vectors, dim
    );

    // Step 3: Denormalize
    turboquant_denormalize_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(
        temp, norms, output, num_vectors, dim
    );

    cudaFree(temp);
    CUDA_CHECK(cudaGetLastError());
}

void launch_turboquant_attention_qk_fp32(
    const float* query,
    const unsigned char* k_indices,
    const float* k_norms,
    const float* codebook,
    float* scores,
    int num_q,
    int seq_len,
    int dim,
    cudaStream_t stream
) {
    dim3 grid((seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE, num_q);
    dim3 block(BLOCK_SIZE);

    turboquant_attention_qk_fp32<<<grid, block, 0, stream>>>(
        query, k_indices, k_norms, codebook, scores,
        num_q, seq_len, dim
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_turboquant_attention_v_fp32(
    const float* attn_weights,
    const unsigned char* v_indices,
    const float* v_norms,
    const float* codebook,
    float* output,
    int num_q,
    int seq_len,
    int dim,
    cudaStream_t stream
) {
    dim3 grid((dim + BLOCK_SIZE - 1) / BLOCK_SIZE, num_q);
    dim3 block(BLOCK_SIZE);

    turboquant_attention_v_fp32<<<grid, block, 0, stream>>>(
        attn_weights, v_indices, v_norms, codebook, output,
        num_q, seq_len, dim
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
