/**
 * NVIDIA Tensor Core Kernels
 *
 * Uses WMMA (Warp Matrix Multiply-Accumulate) API for mixed-precision GEMM.
 * Requires compute capability 7.0+ (Volta, Turing, Ampere, Hopper).
 *
 * Performance: 8-16x faster than regular CUDA cores for matrix operations.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// WMMA tile sizes
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// Block tile sizes (multiple of WMMA tiles)
#define BM 128  // 8 WMMA tiles
#define BN 128  // 8 WMMA tiles
#define BK 32   // 2 WMMA tiles

/**
 * Tensor Core GEMM: C = alpha * A @ B + beta * C
 *
 * Uses FP16 accumulation with FP32 output for numerical stability.
 *
 * @param A: [M, K] in row-major
 * @param B: [K, N] in row-major
 * @param C: [M, N] in row-major (input/output)
 */
__global__ void tensor_core_gemm_fp16_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const float alpha,
    const float beta
) {
    // Warp and lane indices
    const int warp_row = (blockIdx.y * blockDim.y + threadIdx.y);
    const int warp_col = (blockIdx.x * blockDim.x + threadIdx.x);

    // Declare WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize accumulator to zero
    wmma::fill_fragment(c_frag, 0.0f);

    // Compute tile coordinates
    const int tile_row = warp_row * WMMA_M;
    const int tile_col = warp_col * WMMA_N;

    // Bounds check
    if (tile_row >= M || tile_col >= N) return;

    // Accumulate over K dimension
    for (int k_tile = 0; k_tile < K; k_tile += WMMA_K) {
        // Bounds check for K dimension
        if (k_tile + WMMA_K <= K) {
            // Load A and B fragments
            wmma::load_matrix_sync(a_frag, A + tile_row * K + k_tile, K);
            wmma::load_matrix_sync(b_frag, B + k_tile * N + tile_col, N);

            // Perform matrix multiply-accumulate
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    // Scale and add beta * C
    if (beta != 0.0f) {
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_old;
        wmma::load_matrix_sync(c_old, C + tile_row * N + tile_col, N, wmma::mem_row_major);

        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * c_frag.x[i] + beta * c_old.x[i];
        }
    } else {
        for (int i = 0; i < c_frag.num_elements; i++) {
            c_frag.x[i] = alpha * c_frag.x[i];
        }
    }

    // Store result
    wmma::store_matrix_sync(C + tile_row * N + tile_col, c_frag, N, wmma::mem_row_major);
}

/**
 * Optimized Tensor Core GEMM with shared memory tiling
 *
 * Uses shared memory to reduce global memory accesses.
 */
__global__ void tensor_core_gemm_fp16_tiled_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const float alpha,
    const float beta
) {
    // Shared memory tiles
    __shared__ half As[BM * BK];
    __shared__ half Bs[BK * BN];

    // Thread and block indices
    const int thread_idx = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = thread_idx / 32;
    const int lane_id = thread_idx % 32;

    // Warp tile coordinates
    const int warp_row = (warp_id / (BN / WMMA_N)) * WMMA_M;
    const int warp_col = (warp_id % (BN / WMMA_N)) * WMMA_N;

    // Global tile coordinates
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    // Declare WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    // Initialize accumulator
    wmma::fill_fragment(c_frag, 0.0f);

    // Tile over K dimension
    for (int k_tile = 0; k_tile < K; k_tile += BK) {
        // Cooperative load of A tile to shared memory
        for (int i = thread_idx; i < BM * BK; i += blockDim.x * blockDim.y) {
            int row = i / BK;
            int col = i % BK;
            int global_row = block_row + row;
            int global_col = k_tile + col;

            if (global_row < M && global_col < K) {
                As[row * BK + col] = A[global_row * K + global_col];
            } else {
                As[row * BK + col] = __float2half(0.0f);
            }
        }

        // Cooperative load of B tile to shared memory
        for (int i = thread_idx; i < BK * BN; i += blockDim.x * blockDim.y) {
            int row = i / BN;
            int col = i % BN;
            int global_row = k_tile + row;
            int global_col = block_col + col;

            if (global_row < K && global_col < N) {
                Bs[row * BN + col] = B[global_row * N + global_col];
            } else {
                Bs[row * BN + col] = __float2half(0.0f);
            }
        }

        __syncthreads();

        // Accumulate over shared memory tiles
        for (int k = 0; k < BK; k += WMMA_K) {
            // Load fragments from shared memory
            wmma::load_matrix_sync(a_frag, &As[warp_row * BK + k], BK);
            wmma::load_matrix_sync(b_frag, &Bs[k * BN + warp_col], BN);

            // Tensor core multiply-accumulate
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }

        __syncthreads();
    }

    // Compute global output coordinates
    const int out_row = block_row + warp_row;
    const int out_col = block_col + warp_col;

    // Scale and add beta * C
    if (out_row < M && out_col < N) {
        if (beta != 0.0f) {
            wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_old;
            wmma::load_matrix_sync(c_old, C + out_row * N + out_col, N, wmma::mem_row_major);

            for (int i = 0; i < c_frag.num_elements; i++) {
                c_frag.x[i] = alpha * c_frag.x[i] + beta * c_old.x[i];
            }
        } else {
            for (int i = 0; i < c_frag.num_elements; i++) {
                c_frag.x[i] = alpha * c_frag.x[i];
            }
        }

        // Store result
        wmma::store_matrix_sync(C + out_row * N + out_col, c_frag, N, wmma::mem_row_major);
    }
}

/**
 * Tensor Core GEMM with bias and GELU fusion
 *
 * C = GELU(alpha * A @ B + bias)
 */
__device__ float gelu_device(float x) {
    const float sqrt_2_over_pi = 0.7978845608f;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

__global__ void tensor_core_gemm_bias_gelu_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const float alpha
) {
    const int warp_row = (blockIdx.y * blockDim.y + threadIdx.y);
    const int warp_col = (blockIdx.x * blockDim.x + threadIdx.x);

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

    wmma::fill_fragment(c_frag, 0.0f);

    const int tile_row = warp_row * WMMA_M;
    const int tile_col = warp_col * WMMA_N;

    if (tile_row >= M || tile_col >= N) return;

    // Accumulate
    for (int k_tile = 0; k_tile < K; k_tile += WMMA_K) {
        if (k_tile + WMMA_K <= K) {
            wmma::load_matrix_sync(a_frag, A + tile_row * K + k_tile, K);
            wmma::load_matrix_sync(b_frag, B + k_tile * N + tile_col, N);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
    }

    // Apply: alpha * result + bias, then GELU
    for (int i = 0; i < c_frag.num_elements; i++) {
        int elem_row = i / WMMA_N;
        int elem_col = i % WMMA_N;
        int global_col = tile_col + elem_col;

        float val = alpha * c_frag.x[i];
        if (bias && global_col < N) {
            val += bias[global_col];
        }
        c_frag.x[i] = gelu_device(val);
    }

    wmma::store_matrix_sync(C + tile_row * N + tile_col, c_frag, N, wmma::mem_row_major);
}

// External C interface
extern "C" {

void tensor_core_gemm_fp16(
    const void* A,
    const void* B,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    float beta,
    bool use_tiled,
    cudaStream_t stream
) {
    // Grid: each block handles multiple WMMA tiles
    dim3 block(16, 8);  // 128 threads = 4 warps

    if (use_tiled) {
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        tensor_core_gemm_fp16_tiled_kernel<<<grid, block, 0, stream>>>(
            (const half*)A, (const half*)B, C, M, N, K, alpha, beta
        );
    } else {
        dim3 grid((N + WMMA_N - 1) / WMMA_N, (M + WMMA_M - 1) / WMMA_M);
        tensor_core_gemm_fp16_kernel<<<grid, block, 0, stream>>>(
            (const half*)A, (const half*)B, C, M, N, K, alpha, beta
        );
    }
}

void tensor_core_gemm_bias_gelu(
    const void* A,
    const void* B,
    const float* bias,
    float* C,
    int M,
    int N,
    int K,
    float alpha,
    cudaStream_t stream
) {
    dim3 block(16, 8);
    dim3 grid((N + WMMA_N - 1) / WMMA_N, (M + WMMA_M - 1) / WMMA_M);

    tensor_core_gemm_bias_gelu_kernel<<<grid, block, 0, stream>>>(
        (const half*)A, (const half*)B, bias, C, M, N, K, alpha
    );
}

/**
 * Check if device supports Tensor Cores
 * Returns compute capability * 10 (e.g., 70 for SM_70)
 */
int check_tensor_core_support() {
    int device;
    cudaGetDevice(&device);

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);

    int compute_capability = prop.major * 10 + prop.minor;

    // Tensor cores available on SM_70+ (Volta and later)
    return compute_capability >= 70 ? compute_capability : 0;
}

} // extern "C"
