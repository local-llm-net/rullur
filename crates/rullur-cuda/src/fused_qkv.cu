/**
 * Fused QKV Projection CUDA Kernels
 *
 * Optimizes the common pattern of computing Q, K, V projections in attention:
 *   Q = input @ Wq
 *   K = input @ Wk
 *   V = input @ Wv
 *
 * Optimization strategies:
 * 1. Concatenate weights: Wqkv = [Wq; Wk; Wv] -> single GEMM
 * 2. Split output into Q, K, V after GEMM
 *
 * This reduces memory bandwidth by reading input only once.
 *
 * Memory layout:
 * - Input: [M, hidden] where M = batch * seq
 * - Wqkv: [hidden, q_dim + k_dim + v_dim] concatenated
 * - QKV output: [M, q_dim + k_dim + v_dim]
 * - Q: [M, q_dim]
 * - K: [M, k_dim]
 * - V: [M, v_dim]
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
        } \
    } while(0)

#define BLOCK_SIZE 256

/**
 * Split QKV output into separate Q, K, V tensors (FP32)
 *
 * Input: qkv [M, q_dim + k_dim + v_dim]
 * Output: q [M, q_dim], k [M, k_dim], v [M, v_dim]
 */
__global__ void split_qkv_kernel_fp32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const int M,
    const int q_dim,
    const int k_dim,
    const int v_dim
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int qkv_dim = q_dim + k_dim + v_dim;

    const float* qkv_row = qkv + row * qkv_dim;
    float* q_row = q + row * q_dim;
    float* k_row = k + row * k_dim;
    float* v_row = v + row * v_dim;

    // Copy Q
    for (int i = tid; i < q_dim; i += blockDim.x) {
        q_row[i] = qkv_row[i];
    }

    // Copy K
    for (int i = tid; i < k_dim; i += blockDim.x) {
        k_row[i] = qkv_row[q_dim + i];
    }

    // Copy V
    for (int i = tid; i < v_dim; i += blockDim.x) {
        v_row[i] = qkv_row[q_dim + k_dim + i];
    }
}

/**
 * Split QKV output into separate Q, K, V tensors (FP16)
 */
__global__ void split_qkv_kernel_fp16(
    const __half* __restrict__ qkv,
    __half* __restrict__ q,
    __half* __restrict__ k,
    __half* __restrict__ v,
    const int M,
    const int q_dim,
    const int k_dim,
    const int v_dim
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int qkv_dim = q_dim + k_dim + v_dim;

    const __half* qkv_row = qkv + row * qkv_dim;
    __half* q_row = q + row * q_dim;
    __half* k_row = k + row * k_dim;
    __half* v_row = v + row * v_dim;

    for (int i = tid; i < q_dim; i += blockDim.x) {
        q_row[i] = qkv_row[i];
    }

    for (int i = tid; i < k_dim; i += blockDim.x) {
        k_row[i] = qkv_row[q_dim + i];
    }

    for (int i = tid; i < v_dim; i += blockDim.x) {
        v_row[i] = qkv_row[q_dim + k_dim + i];
    }
}

/**
 * Fused QKV with optional bias addition (FP32)
 *
 * Computes: QKV = input @ Wqkv + bias (optional)
 */
__global__ void qkv_bias_kernel_fp32(
    float* __restrict__ qkv,
    const float* __restrict__ bias,
    const int M,
    const int qkv_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * qkv_dim;

    if (idx < total) {
        const int col = idx % qkv_dim;
        qkv[idx] += bias[col];
    }
}

/**
 * Fused QKV with optional bias addition (FP16)
 */
__global__ void qkv_bias_kernel_fp16(
    __half* __restrict__ qkv,
    const __half* __restrict__ bias,
    const int M,
    const int qkv_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * qkv_dim;

    if (idx < total) {
        const int col = idx % qkv_dim;
        qkv[idx] = __hadd(qkv[idx], bias[col]);
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Fused QKV Projection (FP32)
 *
 * Computes: qkv = input @ wqkv
 * Where wqkv is the concatenated Q, K, V weight matrices.
 *
 * @param handle    cuBLAS handle
 * @param input     Input tensor [M, hidden]
 * @param wqkv      Concatenated QKV weights [hidden, qkv_dim]
 * @param qkv       Output tensor [M, qkv_dim]
 * @param M         Batch * sequence length
 * @param hidden    Hidden dimension (input features)
 * @param qkv_dim   Output dimension (q_dim + k_dim + v_dim)
 * @param stream    CUDA stream
 */
void fused_qkv_projection_fp32(
    cublasHandle_t handle,
    const float* input,
    const float* wqkv,
    float* qkv,
    int M,
    int hidden,
    int qkv_dim,
    cudaStream_t stream
) {
    cublasSetStream(handle, stream);

    float alpha = 1.0f;
    float beta = 0.0f;

    // GEMM: input [M, hidden] @ wqkv [hidden, qkv_dim] = qkv [M, qkv_dim]
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                qkv_dim, M, hidden,
                &alpha,
                wqkv, qkv_dim,
                input, hidden,
                &beta,
                qkv, qkv_dim);
}

/**
 * Fused QKV Projection (FP16)
 */
void fused_qkv_projection_fp16(
    cublasHandle_t handle,
    const void* input,
    const void* wqkv,
    void* qkv,
    int M,
    int hidden,
    int qkv_dim,
    cudaStream_t stream
) {
    cublasSetStream(handle, stream);

    __half alpha = __float2half(1.0f);
    __half beta = __float2half(0.0f);

    cublasHgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                qkv_dim, M, hidden,
                &alpha,
                reinterpret_cast<const __half*>(wqkv), qkv_dim,
                reinterpret_cast<const __half*>(input), hidden,
                &beta,
                reinterpret_cast<__half*>(qkv), qkv_dim);
}

/**
 * Fused QKV Projection with Bias (FP32)
 */
void fused_qkv_projection_bias_fp32(
    cublasHandle_t handle,
    const float* input,
    const float* wqkv,
    const float* bias,
    float* qkv,
    int M,
    int hidden,
    int qkv_dim,
    cudaStream_t stream
) {
    // Step 1: GEMM
    fused_qkv_projection_fp32(handle, input, wqkv, qkv, M, hidden, qkv_dim, stream);

    // Step 2: Add bias
    const int total = M * qkv_dim;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    qkv_bias_kernel_fp32<<<blocks, BLOCK_SIZE, 0, stream>>>(qkv, bias, M, qkv_dim);
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Fused QKV Projection with Bias (FP16)
 */
void fused_qkv_projection_bias_fp16(
    cublasHandle_t handle,
    const void* input,
    const void* wqkv,
    const void* bias,
    void* qkv,
    int M,
    int hidden,
    int qkv_dim,
    cudaStream_t stream
) {
    fused_qkv_projection_fp16(handle, input, wqkv, qkv, M, hidden, qkv_dim, stream);

    const int total = M * qkv_dim;
    const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    qkv_bias_kernel_fp16<<<blocks, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<__half*>(qkv),
        reinterpret_cast<const __half*>(bias),
        M, qkv_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Split QKV into separate Q, K, V tensors (FP32)
 *
 * @param qkv       Input concatenated QKV [M, qkv_dim]
 * @param q         Output Q tensor [M, q_dim]
 * @param k         Output K tensor [M, k_dim]
 * @param v         Output V tensor [M, v_dim]
 * @param M         Batch * sequence length
 * @param q_dim     Query dimension
 * @param k_dim     Key dimension
 * @param v_dim     Value dimension
 * @param stream    CUDA stream
 */
void launch_split_qkv_fp32(
    const float* qkv,
    float* q,
    float* k,
    float* v,
    int M,
    int q_dim,
    int k_dim,
    int v_dim,
    cudaStream_t stream
) {
    const int qkv_dim = q_dim + k_dim + v_dim;
    dim3 grid(M);
    dim3 block(min(qkv_dim, BLOCK_SIZE));

    split_qkv_kernel_fp32<<<grid, block, 0, stream>>>(
        qkv, q, k, v, M, q_dim, k_dim, v_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Split QKV into separate Q, K, V tensors (FP16)
 */
void launch_split_qkv_fp16(
    const void* qkv,
    void* q,
    void* k,
    void* v,
    int M,
    int q_dim,
    int k_dim,
    int v_dim,
    cudaStream_t stream
) {
    const int qkv_dim = q_dim + k_dim + v_dim;
    dim3 grid(M);
    dim3 block(min(qkv_dim, BLOCK_SIZE));

    split_qkv_kernel_fp16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(qkv),
        reinterpret_cast<__half*>(q),
        reinterpret_cast<__half*>(k),
        reinterpret_cast<__half*>(v),
        M, q_dim, k_dim, v_dim
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Full Fused QKV: Projection + Split (FP32)
 *
 * All-in-one function: input -> GEMM -> split -> Q, K, V
 */
void fused_qkv_full_fp32(
    cublasHandle_t handle,
    const float* input,
    const float* wqkv,
    float* qkv_temp,
    float* q,
    float* k,
    float* v,
    int M,
    int hidden,
    int q_dim,
    int k_dim,
    int v_dim,
    cudaStream_t stream
) {
    const int qkv_dim = q_dim + k_dim + v_dim;

    // Step 1: Fused QKV projection
    fused_qkv_projection_fp32(handle, input, wqkv, qkv_temp, M, hidden, qkv_dim, stream);

    // Step 2: Split into Q, K, V
    launch_split_qkv_fp32(qkv_temp, q, k, v, M, q_dim, k_dim, v_dim, stream);
}

/**
 * Full Fused QKV: Projection + Split (FP16)
 */
void fused_qkv_full_fp16(
    cublasHandle_t handle,
    const void* input,
    const void* wqkv,
    void* qkv_temp,
    void* q,
    void* k,
    void* v,
    int M,
    int hidden,
    int q_dim,
    int k_dim,
    int v_dim,
    cudaStream_t stream
) {
    const int qkv_dim = q_dim + k_dim + v_dim;

    fused_qkv_projection_fp16(handle, input, wqkv, qkv_temp, M, hidden, qkv_dim, stream);
    launch_split_qkv_fp16(qkv_temp, q, k, v, M, q_dim, k_dim, v_dim, stream);
}

} // extern "C"
