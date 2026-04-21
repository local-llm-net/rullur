/**
 * Fused Kernels for AMD ROCm/HIP
 *
 * Implements fused operations to reduce memory bandwidth:
 * - GEMM + Bias + GELU
 * - RMSNorm
 * - LayerNorm
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#define BLOCK_SIZE 256
#define WARP_SIZE 64

// ============================================================================
// GELU Activation
// ============================================================================

__device__ inline float gelu(float x) {
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
    const float c = sqrtf(2.0f / M_PI);
    const float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x3)));
}

__device__ inline __half gelu_fp16(__half x) {
    return __float2half(gelu(__half2float(x)));
}

// ============================================================================
// Fused Bias + GELU
// ============================================================================

/**
 * Fused Bias + GELU (FP32)
 *
 * Applies: output = GELU(input + bias)
 * in a single kernel pass
 */
__global__ void bias_gelu_kernel_fp32(
    float* __restrict__ data,        // [M, N] in-place
    const float* __restrict__ bias,  // [N]
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        const float val = data[idx] + bias[col];
        data[idx] = gelu(val);
    }
}

/**
 * Fused Bias + GELU (FP16)
 */
__global__ void bias_gelu_kernel_fp16(
    __half* __restrict__ data,
    const __half* __restrict__ bias,
    const int M,
    const int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * N;

    if (idx < total) {
        const int col = idx % N;
        const __half val = __hadd(data[idx], bias[col]);
        data[idx] = gelu_fp16(val);
    }
}

// ============================================================================
// RMSNorm (Root Mean Square Layer Normalization)
// ============================================================================

/**
 * RMSNorm (FP32)
 *
 * Normalizes each row: output = input * scale / sqrt(mean(input^2) + eps)
 */
__global__ void rmsnorm_kernel_fp32(
    const float* __restrict__ input,   // [M, N]
    const float* __restrict__ weight,  // [N]
    float* __restrict__ output,        // [M, N]
    const int M,
    const int N,
    const float eps
) {
    const int row = blockIdx.x;

    if (row >= M) return;

    __shared__ float shared_sum;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float val = input[row * N + i];
        sum_sq += val * val;
    }

    // Reduce across warp using shuffle
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_down(sum_sq, offset);
    }

    // First thread in warp writes to shared memory
    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(&shared_sum, sum_sq);
    }

    __syncthreads();

    // Compute RMS
    const float rms = sqrtf(shared_sum / N + eps);

    // Normalize and scale
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int idx = row * N + i;
        output[idx] = (input[idx] / rms) * weight[i];
    }
}

/**
 * RMSNorm (FP16 with FP32 accumulation)
 */
__global__ void rmsnorm_kernel_fp16(
    const __half* __restrict__ input,
    const __half* __restrict__ weight,
    __half* __restrict__ output,
    const int M,
    const int N,
    const float eps
) {
    const int row = blockIdx.x;

    if (row >= M) return;

    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = 0.0f;
    }

    __syncthreads();

    // Compute sum of squares (use FP32 for accumulation)
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float val = __half2float(input[row * N + i]);
        sum_sq += val * val;
    }

    // Reduce
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_down(sum_sq, offset);
    }

    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(&shared_sum, sum_sq);
    }

    __syncthreads();

    const float rms = sqrtf(shared_sum / N + eps);

    // Normalize
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int idx = row * N + i;
        const float normalized = __half2float(input[idx]) / rms;
        const float scaled = normalized * __half2float(weight[i]);
        output[idx] = __float2half(scaled);
    }
}

// ============================================================================
// LayerNorm (Traditional)
// ============================================================================

/**
 * LayerNorm (FP32)
 *
 * Normalizes: output = (input - mean) / sqrt(var + eps) * gamma + beta
 */
__global__ void layernorm_kernel_fp32(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    const int M,
    const int N,
    const float eps
) {
    const int row = blockIdx.x;

    if (row >= M) return;

    __shared__ float shared_mean;
    __shared__ float shared_var;

    if (threadIdx.x == 0) {
        shared_mean = 0.0f;
        shared_var = 0.0f;
    }

    __syncthreads();

    // Compute mean
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += input[row * N + i];
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum += __shfl_down(sum, offset);
    }

    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(&shared_mean, sum);
    }

    __syncthreads();

    const float mean = shared_mean / N;

    // Compute variance
    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float diff = input[row * N + i] - mean;
        var_sum += diff * diff;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        var_sum += __shfl_down(var_sum, offset);
    }

    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(&shared_var, var_sum);
    }

    __syncthreads();

    const float variance = shared_var / N;
    const float inv_std = 1.0f / sqrtf(variance + eps);

    // Normalize
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int idx = row * N + i;
        const float normalized = (input[idx] - mean) * inv_std;
        output[idx] = normalized * gamma[i] + beta[i];
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * GEMM + Bias + GELU (FP32)
 */
void gemm_bias_gelu_fp32(
    rocblas_handle handle,
    int M, int N, int K,
    float alpha,
    const float* A,
    const float* B,
    const float* bias,
    float* C,
    hipStream_t stream
) {
    // Step 1: GEMM using rocBLAS
    float beta = 0.0f;
    rocblas_set_stream(handle, stream);

    rocblas_sgemm(
        handle,
        rocblas_operation_none,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        B, N,
        A, K,
        &beta,
        C, N
    );

    // Step 2: Fused Bias + GELU
    int total = M * N;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        bias_gelu_kernel_fp32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        C, bias, M, N
    );
}

/**
 * GEMM + Bias + GELU (FP16)
 */
void gemm_bias_gelu_fp16(
    rocblas_handle handle,
    int M, int N, int K,
    float alpha,
    const void* A,
    const void* B,
    const void* bias,
    void* C,
    hipStream_t stream
) {
    rocblas_half alpha_half = rocblas_half(alpha);
    rocblas_half beta_half = rocblas_half(0.0f);

    rocblas_set_stream(handle, stream);

    rocblas_hgemm(
        handle,
        rocblas_operation_none,
        rocblas_operation_none,
        N, M, K,
        &alpha_half,
        reinterpret_cast<const rocblas_half*>(B), N,
        reinterpret_cast<const rocblas_half*>(A), K,
        &beta_half,
        reinterpret_cast<rocblas_half*>(C), N
    );

    int total = M * N;
    int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;

    hipLaunchKernelGGL(
        bias_gelu_kernel_fp16,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        reinterpret_cast<__half*>(C),
        reinterpret_cast<const __half*>(bias),
        M, N
    );
}

/**
 * RMSNorm (FP32)
 */
void launch_rmsnorm_fp32(
    const float* input,
    const float* weight,
    float* output,
    int M, int N,
    float eps,
    hipStream_t stream
) {
    hipLaunchKernelGGL(
        rmsnorm_kernel_fp32,
        dim3(M), dim3(BLOCK_SIZE), 0, stream,
        input, weight, output, M, N, eps
    );
}

/**
 * RMSNorm (FP16)
 */
void launch_rmsnorm_fp16(
    const void* input,
    const void* weight,
    void* output,
    int M, int N,
    float eps,
    hipStream_t stream
) {
    hipLaunchKernelGGL(
        rmsnorm_kernel_fp16,
        dim3(M), dim3(BLOCK_SIZE), 0, stream,
        reinterpret_cast<const __half*>(input),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<__half*>(output),
        M, N, eps
    );
}

/**
 * LayerNorm (FP32)
 */
void launch_layernorm_fp32(
    const float* input,
    const float* gamma,
    const float* beta,
    float* output,
    int M, int N,
    float eps,
    hipStream_t stream
) {
    hipLaunchKernelGGL(
        layernorm_kernel_fp32,
        dim3(M), dim3(BLOCK_SIZE), 0, stream,
        input, gamma, beta, output, M, N, eps
    );
}

// ============================================================================
// RMSNorm (Unweighted — gamma applied separately)
// ============================================================================

__global__ void rmsnorm_unweighted_kernel_fp32(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int M,
    const int N,
    const float eps
) {
    const int row = blockIdx.x;

    if (row >= M) return;

    __shared__ float shared_sum;
    if (threadIdx.x == 0) {
        shared_sum = 0.0f;
    }

    __syncthreads();

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float val = input[row * N + i];
        sum_sq += val * val;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        sum_sq += __shfl_down(sum_sq, offset);
    }

    if (threadIdx.x % WARP_SIZE == 0) {
        atomicAdd(&shared_sum, sum_sq);
    }

    __syncthreads();

    const float rms = sqrtf(shared_sum / N + eps);

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int idx = row * N + i;
        output[idx] = input[idx] / rms;
    }
}

// ============================================================================
// Embedding Lookup
// ============================================================================

__global__ void embedding_lookup_kernel_u32_f32(
    const uint32_t* __restrict__ token_ids,
    const float* __restrict__ embedding_table,
    float* __restrict__ output,
    const int num_tokens,
    const int vocab_size,
    const int hidden_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * hidden_size;

    if (idx < total) {
        const int token_idx = idx / hidden_size;
        const int dim_idx = idx % hidden_size;
        const uint32_t token_id = token_ids[token_idx];
        // Clamp out-of-bounds token IDs
        const int safe_id = (token_id < (uint32_t)vocab_size) ? (int)token_id : 0;
        output[idx] = embedding_table[safe_id * hidden_size + dim_idx];
    }
}

// ============================================================================
// Elementwise Binary (Add / Mul)
// ============================================================================

__device__ inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void elementwise_binary_kernel_fp32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ output,
    const int a_rows,
    const int b_rows,
    const int cols,
    const int op_type
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = (a_rows > b_rows ? a_rows : b_rows) * cols;

    if (idx < total) {
        const int row = idx / cols;
        const int col = idx % cols;
        const float av = a[(row % a_rows) * cols + col];
        const float bv = b[(row % b_rows) * cols + col];
        if (op_type == 0) {
            output[idx] = av + bv;
        } else {
            output[idx] = av * bv;
        }
    }
}

// ============================================================================
// SwiGLU
// ============================================================================

__global__ void swiglu_kernel_fp32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ output,
    const int rows,
    const int cols
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = rows * cols;

    if (idx < total) {
        const float g = gate[idx];
        const float u = up[idx];
        output[idx] = silu(g) * u;
    }
}

// ============================================================================
// C API wrappers for new kernels
// ============================================================================

void launch_rmsnorm_unweighted_fp32(
    const float* input,
    float* output,
    int M, int N,
    float eps,
    hipStream_t stream
) {
    hipLaunchKernelGGL(
        rmsnorm_unweighted_kernel_fp32,
        dim3(M), dim3(BLOCK_SIZE), 0, stream,
        input, output, M, N, eps
    );
}

void launch_embedding_lookup_u32_f32(
    const uint32_t* token_ids,
    const float* embedding_table,
    float* output,
    int num_tokens,
    int vocab_size,
    int hidden_size,
    hipStream_t stream
) {
    const int total = num_tokens * hidden_size;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipLaunchKernelGGL(
        embedding_lookup_kernel_u32_f32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        token_ids, embedding_table, output, num_tokens, vocab_size, hidden_size
    );
}

void launch_elementwise_binary_fp32(
    const float* a,
    const float* b,
    float* output,
    int a_rows,
    int b_rows,
    int cols,
    int op_type,
    hipStream_t stream
) {
    const int total = (a_rows > b_rows ? a_rows : b_rows) * cols;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipLaunchKernelGGL(
        elementwise_binary_kernel_fp32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        a, b, output, a_rows, b_rows, cols, op_type
    );
}

void launch_swiglu_fp32(
    const float* gate,
    const float* up,
    float* output,
    int rows,
    int cols,
    hipStream_t stream
) {
    const int total = rows * cols;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipLaunchKernelGGL(
        swiglu_kernel_fp32,
        dim3(blocks), dim3(BLOCK_SIZE), 0, stream,
        gate, up, output, rows, cols
    );
}

} // extern "C"

