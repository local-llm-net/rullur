/**
 * FP8 GEMM via cuBLAS-Lt
 *
 * Wraps cublasLtMatmul for Hopper-optimized FP8 matrix multiplication.
 * Supports E4M3 and E5M2 input types with FP32 or FP16 accumulation.
 */

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <stdio.h>

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, status); \
        } \
    } while(0)

/**
 * FP8 GEMM using cuBLAS-Lt.
 *
 * C = alpha * op(A) @ op(B) + beta * C
 *
 * a_type / b_type: CUDA_R_8F_E4M3 (28) or CUDA_R_8F_E5M2 (29)
 * c_type: CUDA_R_32F (0) or CUDA_R_16F (2)
 */
extern "C" {

int fp8_gemm_cublaslt(
    cublasLtHandle_t handle,
    bool trans_a,
    bool trans_b,
    int m,
    int n,
    int k,
    float alpha,
    const void* a,
    int a_type,
    const void* b,
    int b_type,
    float beta,
    void* c,
    int c_type,
    cudaStream_t stream
) {
    if (handle == nullptr) {
        fprintf(stderr, "fp8_gemm_cublaslt: null handle\n");
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;

    // cuBLAS-Lt uses column-major; for row-major we swap A/B
    cublasOperation_t cublas_trans_a = op_b;
    cublasOperation_t cublas_trans_b = op_a;

    int lda = trans_b ? k : n;
    int ldb = trans_a ? m : k;
    int ldc = n;

    cublasLtMatmulDesc_t matmulDesc = nullptr;
    cublasLtMatrixLayout_t Adesc = nullptr;
    cublasLtMatrixLayout_t Bdesc = nullptr;
    cublasLtMatrixLayout_t Cdesc = nullptr;

    cublasDataType_t a_dtype = static_cast<cublasDataType_t>(a_type);
    cublasDataType_t b_dtype = static_cast<cublasDataType_t>(b_type);
    cublasDataType_t c_dtype = static_cast<cublasDataType_t>(c_type);
    // The matmul *compute* type is a different enum from the per-tensor data
    // type — cublasLtMatmulDescCreate expects cublasComputeType_t for arg 2.
    cublasComputeType_t compute_dtype = CUBLAS_COMPUTE_32F;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, compute_dtype, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &cublas_trans_a, sizeof(cublas_trans_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &cublas_trans_b, sizeof(cublas_trans_b)));

    // Scale A and B attributes for FP8 (optional, set to 1.0)
    float scale_a = 1.0f;
    float scale_b = 1.0f;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a, sizeof(scale_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b, sizeof(scale_b)));

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Adesc, a_dtype, n, k, lda));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Bdesc, b_dtype, k, m, ldb));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&Cdesc, c_dtype, n, m, ldc));

    // cublasLtMatmul signature: ..., algo, workspace, workspaceSizeInBytes, stream
    // (16 args total). The previous call had 15 and was passing `stream`
    // where `workspaceSizeInBytes` (size_t) was expected.
    cublasStatus_t status = cublasLtMatmul(
        handle,
        matmulDesc,
        &alpha,
        b, Adesc,
        a, Bdesc,
        &beta,
        c, Cdesc,
        c, Cdesc,
        nullptr,        // algo
        nullptr,        // workspace
        0,              // workspaceSizeInBytes
        stream          // stream
    );

    cublasLtMatrixLayoutDestroy(Adesc);
    cublasLtMatrixLayoutDestroy(Bdesc);
    cublasLtMatrixLayoutDestroy(Cdesc);
    cublasLtMatmulDescDestroy(matmulDesc);

    return status;
}

} // extern "C"
