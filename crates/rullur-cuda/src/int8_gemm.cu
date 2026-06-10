/**
 * INT8 GEMM Kernels
 *
 * Implements quantized matrix multiplication for INT8 weights.
 * Uses DP4A (dot product of 4 int8 values) instruction on compute capability 6.1+
 */

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#define WARP_SIZE 32
#define BLOCK_SIZE 256

/**
 * INT8 GEMM with per-group dequantization
 *
 * Computes: C = A @ W + bias
 *
 * where:
 *   A: FP16/FP32 activation [M, K]
 *   W: INT8 quantized weight [N, K] (transposed)
 *   C: FP16/FP32 output [M, N]
 *
 * Weights are quantized per group with scales:
 *   W_fp = (W_int8 - zero) * scale
 */
__global__ void int8_gemm_fp32_kernel(
    const float* __restrict__ A,        // [M, K] activations
    const int8_t* __restrict__ W,       // [N, K] quantized weights
    const float* __restrict__ scales,   // [N, K / group_size] scales
    const float* __restrict__ zeros,    // [N, K / group_size] zero points (optional)
    const float* __restrict__ bias,     // [N] bias (optional)
    float* __restrict__ C,              // [M, N] output
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) return;

    float sum = 0.0f;

    // Process in groups
    const int num_groups = (K + group_size - 1) / group_size;

    for (int g = 0; g < num_groups; g++) {
        const int k_start = g * group_size;
        const int k_end = min(k_start + group_size, K);

        // Get scale and zero for this group
        const float scale = scales[n * num_groups + g];
        const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

        // Accumulate dot product for this group
        for (int k = k_start; k < k_end; k++) {
            const float a_val = A[m * K + k];
            const int8_t w_int = W[n * K + k];
            const float w_val = (static_cast<float>(w_int) - zero) * scale;
            sum += a_val * w_val;
        }
    }

    // Add bias if present
    if (bias) {
        sum += bias[n];
    }

    C[m * N + n] = sum;
}

/**
 * INT8 GEMM using DP4A instruction (vectorized)
 *
 * DP4A computes dot product of 4 int8 values in a single instruction.
 * This is significantly faster on Volta+ GPUs.
 */
__global__ void int8_gemm_dp4a_kernel(
    const float* __restrict__ A,
    const int8_t* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) return;

    int32_t sum_int = 0;
    float sum_fp = 0.0f;

    const int num_groups = (K + group_size - 1) / group_size;

    for (int g = 0; g < num_groups; g++) {
        const int k_start = g * group_size;
        const int k_end = min(k_start + group_size, K);

        const float scale = scales[n * num_groups + g];
        const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

        sum_int = 0;

        // Process 4 elements at a time using DP4A
        int k = k_start;
        for (; k + 4 <= k_end; k += 4) {
            // Load 4 int8 values from A (quantize on the fly)
            int8_t a_int[4];
            for (int i = 0; i < 4; i++) {
                a_int[i] = static_cast<int8_t>(A[m * K + k + i]);
            }

            // Load 4 int8 values from W
            const int8_t* w_ptr = &W[n * K + k];

            // DP4A: dot product of 4 int8 pairs
            #if __CUDA_ARCH__ >= 610
            int32_t a_packed = *reinterpret_cast<int32_t*>(a_int);
            int32_t w_packed = *reinterpret_cast<const int32_t*>(w_ptr);
            sum_int = __dp4a(a_packed, w_packed, sum_int);
            #else
            // Fallback for older architectures
            for (int i = 0; i < 4; i++) {
                sum_int += static_cast<int32_t>(a_int[i]) * static_cast<int32_t>(w_ptr[i]);
            }
            #endif
        }

        // Handle remaining elements
        for (; k < k_end; k++) {
            const int8_t a_int = static_cast<int8_t>(A[m * K + k]);
            const int8_t w_int = W[n * K + k];
            sum_int += static_cast<int32_t>(a_int) * static_cast<int32_t>(w_int);
        }

        // Dequantize and accumulate
        sum_fp += (static_cast<float>(sum_int) - zero * (k_end - k_start)) * scale;
    }

    if (bias) {
        sum_fp += bias[n];
    }

    C[m * N + n] = sum_fp;
}

/**
 * INT8 GEMM with FP16 activations (mixed precision)
 */
__global__ void int8_gemm_fp16_kernel(
    const __half* __restrict__ A,
    const int8_t* __restrict__ W,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const __half* __restrict__ bias,
    __half* __restrict__ C,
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

    for (int g = 0; g < num_groups; g++) {
        const int k_start = g * group_size;
        const int k_end = min(k_start + group_size, K);

        const float scale = __half2float(scales[n * num_groups + g]);
        const float zero = zeros ? __half2float(zeros[n * num_groups + g]) : 0.0f;

        for (int k = k_start; k < k_end; k++) {
            const float a_val = __half2float(A[m * K + k]);
            const int8_t w_int = W[n * K + k];
            const float w_val = (static_cast<float>(w_int) - zero) * scale;
            sum += a_val * w_val;
        }
    }

    if (bias) {
        sum += __half2float(bias[n]);
    }

    C[m * N + n] = __float2half(sum);
}

/**
 * INT4 GEMM (weights packed 2 per byte)
 */
__global__ void int4_gemm_kernel(
    const float* __restrict__ A,
    const uint8_t* __restrict__ W_packed,  // INT4 weights, 2 per byte
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ C,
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

    for (int g = 0; g < num_groups; g++) {
        const int k_start = g * group_size;
        const int k_end = min(k_start + group_size, K);

        const float scale = scales[n * num_groups + g];
        const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

        for (int k = k_start; k < k_end; k++) {
            const float a_val = A[m * K + k];

            // Unpack INT4 (2 per byte)
            const int byte_idx = (n * K + k) / 2;
            const int shift = ((n * K + k) % 2) * 4;
            const uint8_t w_int4 = (W_packed[byte_idx] >> shift) & 0xF;

            // Convert to signed (-8 to 7 for symmetric)
            const int8_t w_int = static_cast<int8_t>(w_int4) - 8;

            const float w_val = (static_cast<float>(w_int) - zero) * scale;
            sum += a_val * w_val;
        }
    }

    if (bias) {
        sum += bias[n];
    }

    C[m * N + n] = sum;
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Launch INT8 GEMM (FP32 activations)
 */
void launch_int8_gemm_fp32(
    const float* A,
    const int8_t* W,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* C,
    int M, int N, int K,
    int group_size,
    bool use_dp4a,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    if (use_dp4a) {
        int8_gemm_dp4a_kernel<<<grid, block, 0, stream>>>(
            A, W, scales, zeros, bias, C, M, N, K, group_size
        );
    } else {
        int8_gemm_fp32_kernel<<<grid, block, 0, stream>>>(
            A, W, scales, zeros, bias, C, M, N, K, group_size
        );
    }
}

/**
 * Launch INT8 GEMM (FP16 activations)
 */
void launch_int8_gemm_fp16(
    const void* A,
    const int8_t* W,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* C,
    int M, int N, int K,
    int group_size,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    int8_gemm_fp16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(A),
        W,
        reinterpret_cast<const __half*>(scales),
        zeros ? reinterpret_cast<const __half*>(zeros) : nullptr,
        bias ? reinterpret_cast<const __half*>(bias) : nullptr,
        reinterpret_cast<__half*>(C),
        M, N, K, group_size
    );
}

/**
 * Launch INT4 GEMM
 */
void launch_int4_gemm(
    const float* A,
    const uint8_t* W_packed,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* C,
    int M, int N, int K,
    int group_size,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    int4_gemm_kernel<<<grid, block, 0, stream>>>(
        A, W_packed, scales, zeros, bias, C, M, N, K, group_size
    );
}

} // extern "C"
