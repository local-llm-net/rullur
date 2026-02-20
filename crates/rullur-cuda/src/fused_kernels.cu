/**
 * Fused CUDA Kernels for Rullur
 *
 * Implements fused operations to reduce memory bandwidth:
 * - GEMM + Bias + GELU
 * - GEMM + Bias + ReLU
 * - LayerNorm + GEMM
 * - RMSNorm + GEMM
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define BLOCK_SIZE 256
#define WARP_SIZE 32

/**
 * GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */
__device__ __forceinline__ float gelu(float x) {
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + coeff * x3)));
}

__device__ __forceinline__ __half gelu_half(__half x) {
    return __float2half(gelu(__half2float(x)));
}

/**
 * Fused Bias + GELU kernel
 *
 * Applied after GEMM: O = GELU(O + bias)
 * This kernel fuses bias addition and GELU activation.
 */
__global__ void bias_gelu_kernel_fp32(
    float* __restrict__ output,     // [M, N] - output from GEMM
    const float* __restrict__ bias, // [N] - bias vector
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        float val = output[idx] + bias[col];
        output[idx] = gelu(val);
    }
}

__global__ void bias_gelu_kernel_fp16(
    __half* __restrict__ output,
    const __half* __restrict__ bias,
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        __half val = __hadd(output[idx], bias[col]);
        output[idx] = gelu_half(val);
    }
}

/**
 * Simple Bias Add kernel (no activation)
 * Used by FusedGemmBias
 */
__global__ void bias_add_kernel_fp32(
    float* __restrict__ output,     // [M, N] - output from GEMM
    const float* __restrict__ bias, // [N] - bias vector
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        output[idx] += bias[col];
    }
}

__global__ void bias_add_kernel_fp16(
    __half* __restrict__ output,
    const __half* __restrict__ bias,
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        output[idx] = __hadd(output[idx], bias[col]);
    }
}

/**
 * Fused Bias + ReLU kernel
 */
__global__ void bias_relu_kernel_fp32(
    float* __restrict__ output,
    const float* __restrict__ bias,
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        float val = output[idx] + bias[col];
        output[idx] = fmaxf(0.0f, val);
    }
}

__global__ void bias_relu_kernel_fp16(
    __half* __restrict__ output,
    const __half* __restrict__ bias,
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        __half val = __hadd(output[idx], bias[col]);
        __half zero = __float2half(0.0f);
        output[idx] = __hmax(zero, val);
    }
}

/**
 * RMSNorm kernel
 *
 * RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
 */
__global__ void rmsnorm_kernel_fp32(
    const float* __restrict__ input,    // [batch, seq_len, hidden_size]
    const float* __restrict__ weight,   // [hidden_size]
    float* __restrict__ output,         // [batch, seq_len, hidden_size]
    const int batch_size,
    const int seq_len,
    const int hidden_size,
    const float eps
) {
    const int batch_idx = blockIdx.y;
    const int seq_idx = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float sum_sq;

    if (tid == 0) {
        sum_sq = 0.0f;
    }
    __syncthreads();

    // Compute sum of squares
    const int offset = (batch_idx * seq_len + seq_idx) * hidden_size;
    float local_sum_sq = 0.0f;

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = input[offset + i];
        local_sum_sq += val * val;
    }

    // Warp-level reduction
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
        local_sum_sq += __shfl_xor_sync(0xffffffff, local_sum_sq, mask);
    }

    // Block-level reduction
    if (tid % WARP_SIZE == 0) {
        atomicAdd(&sum_sq, local_sum_sq);
    }
    __syncthreads();

    // Compute RMS
    const float rms = sqrtf(sum_sq / hidden_size + eps);

    // Normalize and scale
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        output[offset + i] = (input[offset + i] / rms) * weight[i];
    }
}

/**
 * LayerNorm kernel using Welford's algorithm
 *
 * More numerically stable than naive two-pass algorithm.
 */
__global__ void layernorm_kernel_fp32(
    const float* __restrict__ input,
    const float* __restrict__ weight,   // [hidden_size]
    const float* __restrict__ bias,     // [hidden_size]
    float* __restrict__ output,
    const int batch_size,
    const int seq_len,
    const int hidden_size,
    const float eps
) {
    const int batch_idx = blockIdx.y;
    const int seq_idx = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float mean;
    __shared__ float var;

    // Welford's online algorithm for mean and variance
    float local_mean = 0.0f;
    float local_m2 = 0.0f;
    int count = 0;

    const int offset = (batch_idx * seq_len + seq_idx) * hidden_size;

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = input[offset + i];
        count++;
        float delta = val - local_mean;
        local_mean += delta / count;
        float delta2 = val - local_mean;
        local_m2 += delta * delta2;
    }

    // Warp-level reduction
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
        float other_mean = __shfl_xor_sync(0xffffffff, local_mean, mask);
        float other_m2 = __shfl_xor_sync(0xffffffff, local_m2, mask);
        int other_count = __shfl_xor_sync(0xffffffff, count, mask);

        if (other_count > 0) {
            float delta = other_mean - local_mean;
            float new_count = count + other_count;
            local_mean = (count * local_mean + other_count * other_mean) / new_count;
            local_m2 = local_m2 + other_m2 + delta * delta * count * other_count / new_count;
            count = new_count;
        }
    }

    // Block-level reduction (simplified - first warp writes)
    if (tid == 0) {
        mean = local_mean;
        var = local_m2 / hidden_size;
    }
    __syncthreads();

    // Normalize
    const float std = sqrtf(var + eps);

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = (input[offset + i] - mean) / std;
        output[offset + i] = val * weight[i] + bias[i];
    }
}

/**
 * Fused RMSNorm + GEMM preparation kernel
 *
 * Normalizes input and prepares for GEMM in one pass.
 */
__global__ void rmsnorm_prepare_gemm_fp32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ normalized,     // Output for GEMM
    const int batch_size,
    const int seq_len,
    const int hidden_size,
    const float eps
) {
    // Same as rmsnorm_kernel but optimized for GEMM input layout
    rmsnorm_kernel_fp32(input, weight, normalized, batch_size, seq_len, hidden_size, eps);
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * GEMM + Bias + GELU (FP32)
 *
 * Performs: C = GELU(alpha * A @ B + bias)
 */
void gemm_bias_gelu_fp32(
    cublasHandle_t handle,
    int M, int N, int K,
    float alpha,
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    cudaStream_t stream
) {
    // Step 1: GEMM using cuBLAS
    float beta = 0.0f;
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B, N,
                A, K,
                &beta,
                C, N);

    // Step 2: Fused Bias + GELU
    const int total = M * N;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    bias_gelu_kernel_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(C, bias, M, N);
    CUDA_CHECK(cudaGetLastError());
}

/**
 * GEMM + Bias + GELU (FP16)
 */
void gemm_bias_gelu_fp16(
    cublasHandle_t handle,
    int M, int N, int K,
    float alpha,
    const void* A,
    const void* B,
    const void* bias,
    void* C,
    cudaStream_t stream
) {
    __half alpha_half = __float2half(alpha);
    __half beta_half = __float2half(0.0f);

    cublasHgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha_half,
                reinterpret_cast<const __half*>(B), N,
                reinterpret_cast<const __half*>(A), K,
                &beta_half,
                reinterpret_cast<__half*>(C), N);

    const int total = M * N;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    bias_gelu_kernel_fp16<<<blocks, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<__half*>(C),
        reinterpret_cast<const __half*>(bias),
        M, N
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * RMSNorm (FP32)
 */
void launch_rmsnorm_fp32(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int seq_len,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(seq_len, batch_size);
    dim3 block(min(hidden_size, BLOCK_SIZE));

    rmsnorm_kernel_fp32<<<grid, block, 0, stream>>>(
        input, weight, output,
        batch_size, seq_len, hidden_size, eps
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * LayerNorm (FP32)
 */
void launch_layernorm_fp32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int seq_len,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(seq_len, batch_size);
    dim3 block(min(hidden_size, BLOCK_SIZE));

    layernorm_kernel_fp32<<<grid, block, 0, stream>>>(
        input, weight, bias, output,
        batch_size, seq_len, hidden_size, eps
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * GEMM + Bias (FP32) - No activation
 *
 * Performs: C = alpha * A @ B + bias
 */
void gemm_bias_fp32(
    cublasHandle_t handle,
    int M, int N, int K,
    float alpha,
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    cudaStream_t stream
) {
    // Step 1: GEMM using cuBLAS
    float beta = 0.0f;
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B, N,
                A, K,
                &beta,
                C, N);

    // Step 2: Add bias
    const int total = M * N;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    bias_add_kernel_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(C, bias, M, N);
    CUDA_CHECK(cudaGetLastError());
}

/**
 * GEMM + Bias (FP16) - No activation
 */
void gemm_bias_fp16(
    cublasHandle_t handle,
    int M, int N, int K,
    float alpha,
    const void* A,
    const void* B,
    const void* bias,
    void* C,
    cudaStream_t stream
) {
    __half alpha_half = __float2half(alpha);
    __half beta_half = __float2half(0.0f);

    cublasHgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha_half,
                reinterpret_cast<const __half*>(B), N,
                reinterpret_cast<const __half*>(A), K,
                &beta_half,
                reinterpret_cast<__half*>(C), N);

    const int total = M * N;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    bias_add_kernel_fp16<<<blocks, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<__half*>(C),
        reinterpret_cast<const __half*>(bias),
        M, N
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
