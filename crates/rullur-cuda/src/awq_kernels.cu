/**
 * AWQ (Activation-aware Weight Quantization) CUDA Kernels
 *
 * Implements optimized AWQ dequantization and fused GEMM kernels.
 * AWQ uses group-wise quantization with per-group scales and zero-points.
 */

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 256

/**
 * AWQ Dequantization Kernel (INT4 → FP32)
 *
 * Dequantizes INT4 weights to FP32 using group-wise scales and zeros.
 *
 * @param qweight: Packed INT4 weights [out_features * in_features / 2]
 * @param scales: Per-group scales [out_features, in_features / group_size]
 * @param zeros: Per-group zero points [out_features, in_features / group_size] (optional)
 * @param weight: Output FP32 weights [out_features, in_features]
 * @param out_features: Number of output features
 * @param in_features: Number of input features
 * @param group_size: Group size (typically 128)
 */
__global__ void awq_dequantize_int4_kernel(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ weight,
    const int out_features,
    const int in_features,
    const int group_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = out_features * in_features;

    if (idx >= total_elements) return;

    const int i = idx / in_features;  // Output feature index
    const int j = idx % in_features;  // Input feature index

    const int num_groups = (in_features + group_size - 1) / group_size;
    const int g = j / group_size;  // Group index

    // Get scale and zero for this group
    const float scale = scales[i * num_groups + g];
    const float zero = zeros ? zeros[i * num_groups + g] : 0.0f;

    // Unpack INT4 value
    const int byte_idx = idx / 2;
    const int shift = (idx % 2) * 4;
    const uint8_t qval = (qweight[byte_idx] >> shift) & 0xF;

    // Dequantize: w = (qval - zero) * scale
    weight[idx] = (static_cast<float>(qval) - zero) * scale;
}

/**
 * AWQ Dequantization Kernel (INT8 → FP32)
 */
__global__ void awq_dequantize_int8_kernel(
    const int8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ weight,
    const int out_features,
    const int in_features,
    const int group_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = out_features * in_features;

    if (idx >= total_elements) return;

    const int i = idx / in_features;
    const int j = idx % in_features;

    const int num_groups = (in_features + group_size - 1) / group_size;
    const int g = j / group_size;

    const float scale = scales[i * num_groups + g];
    const float zero = zeros ? zeros[i * num_groups + g] : 0.0f;

    const int8_t qval = qweight[idx];

    weight[idx] = (static_cast<float>(qval) - zero) * scale;
}

/**
 * Fused AWQ GEMM Kernel (INT4 dequant + GEMM)
 *
 * Computes: C = A @ W_dequantized
 *
 * This kernel dequantizes weights on-the-fly during GEMM, avoiding
 * the need to materialize the full FP32 weight matrix.
 *
 * @param input: Input activations [M, K]
 * @param qweight: Packed INT4 weights [N * K / 2]
 * @param scales: Per-group scales [N, K / group_size]
 * @param zeros: Per-group zero points [N, K / group_size] (optional)
 * @param output: Output [M, N]
 * @param M: Batch size
 * @param N: Output features
 * @param K: Input features
 * @param group_size: Group size
 */
__global__ void awq_gemm_int4_kernel(
    const float* __restrict__ input,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ output,
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    const int num_groups = (K + group_size - 1) / group_size;

    // Compute dot product with on-the-fly dequantization
    for (int k = 0; k < K; k++) {
        const int g = k / group_size;

        // Get scale and zero for this group
        const float scale = scales[n * num_groups + g];
        const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

        // Unpack INT4 weight
        const int w_idx = n * K + k;
        const int byte_idx = w_idx / 2;
        const int shift = (w_idx % 2) * 4;
        const uint8_t qval = (qweight[byte_idx] >> shift) & 0xF;

        // Dequantize and accumulate
        const float w = (static_cast<float>(qval) - zero) * scale;
        sum += input[m * K + k] * w;
    }

    output[m * N + n] = sum;
}

/**
 * Optimized AWQ GEMM with shared memory tiling
 *
 * Uses shared memory to reduce global memory accesses.
 */
#define TILE_SIZE 16

__global__ void awq_gemm_int4_tiled_kernel(
    const float* __restrict__ input,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ output,
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    __shared__ float s_input[TILE_SIZE][TILE_SIZE];
    __shared__ float s_weight[TILE_SIZE][TILE_SIZE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m = blockIdx.y * TILE_SIZE + ty;
    const int n = blockIdx.x * TILE_SIZE + tx;

    float sum = 0.0f;
    const int num_groups = (K + group_size - 1) / group_size;

    // Tile over K dimension
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        const int k = tile * TILE_SIZE + tx;

        // Load input tile
        if (m < M && k < K) {
            s_input[ty][tx] = input[m * K + k];
        } else {
            s_input[ty][tx] = 0.0f;
        }

        // Load and dequantize weight tile
        if (n < N && k < K) {
            const int g = k / group_size;
            const float scale = scales[n * num_groups + g];
            const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

            const int w_idx = n * K + k;
            const int byte_idx = w_idx / 2;
            const int shift = (w_idx % 2) * 4;
            const uint8_t qval = (qweight[byte_idx] >> shift) & 0xF;

            s_weight[ty][tx] = (static_cast<float>(qval) - zero) * scale;
        } else {
            s_weight[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute partial dot product
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += s_input[ty][i] * s_weight[i][tx];
        }

        __syncthreads();
    }

    if (m < M && n < N) {
        output[m * N + n] = sum;
    }
}

// External C interface
extern "C" {

void awq_dequantize_int4_cuda(
    const uint8_t* qweight,
    const float* scales,
    const float* zeros,
    float* weight,
    int out_features,
    int in_features,
    int group_size,
    cudaStream_t stream
) {
    const int total_elements = out_features * in_features;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    awq_dequantize_int4_kernel<<<grid_size, block_size, 0, stream>>>(
        qweight, scales, zeros, weight, out_features, in_features, group_size
    );
}

void awq_dequantize_int8_cuda(
    const int8_t* qweight,
    const float* scales,
    const float* zeros,
    float* weight,
    int out_features,
    int in_features,
    int group_size,
    cudaStream_t stream
) {
    const int total_elements = out_features * in_features;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    awq_dequantize_int8_kernel<<<grid_size, block_size, 0, stream>>>(
        qweight, scales, zeros, weight, out_features, in_features, group_size
    );
}

void awq_gemm_int4_cuda(
    const float* input,
    const uint8_t* qweight,
    const float* scales,
    const float* zeros,
    float* output,
    int M,
    int N,
    int K,
    int group_size,
    bool use_tiled,
    cudaStream_t stream
) {
    if (use_tiled) {
        dim3 block_size(TILE_SIZE, TILE_SIZE);
        dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);

        awq_gemm_int4_tiled_kernel<<<grid_size, block_size, 0, stream>>>(
            input, qweight, scales, zeros, output, M, N, K, group_size
        );
    } else {
        dim3 block_size(16, 16);
        dim3 grid_size((N + 15) / 16, (M + 15) / 16);

        awq_gemm_int4_kernel<<<grid_size, block_size, 0, stream>>>(
            input, qweight, scales, zeros, output, M, N, K, group_size
        );
    }
}

} // extern "C"
