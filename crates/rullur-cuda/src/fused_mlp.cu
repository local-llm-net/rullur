/**
 * Fused MLP Gate+Up Projection CUDA Kernels (#18 follow-on, Tier 2).
 *
 * Mirrors `fused_qkv.cu` but for the LLaMA SwiGLU MLP. The on-disk `gate_proj`
 * and `up_proj` weights (`[intermediate, hidden]`, `[out, in]` convention, sharing
 * the `hidden` in-dim) are row-stacked into one fused `gate_up_weight`
 * `[2*intermediate, hidden]` at load time (pure byte concatenation). A single
 * fused GEMM (trans_b, handled by the existing `Gemm` dispatch) then yields
 * `gate_up [m, 2*intermediate]`, and this kernel splits it column-wise back into
 * `gate [m, intermediate]` and `up [m, intermediate]`, feeding the unchanged
 * `Swiglu` + `down_proj`.
 *
 * Memory layout (row-major throughout):
 * - gate_up: [M, 2*intermediate]  (M = batch * seq)
 * - gate:    [M, intermediate]    (cols 0..intermediate)
 * - up:      [M, intermediate]    (cols intermediate..2*intermediate)
 *
 * Split math (one thread per (row, col) over M*intermediate):
 *   gate[row*intermediate + col] = fused[row*2*intermediate + col]
 *   up  [row*intermediate + col] = fused[row*2*intermediate + intermediate + col]
 */

#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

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
 * Split fused gate_up output into separate gate, up tensors (FP32).
 *
 * Input: gate_up [M, 2*intermediate]
 * Output: gate [M, intermediate], up [M, intermediate]
 */
__global__ void split_gate_up_kernel_fp32(
    const float* __restrict__ gate_up,
    float* __restrict__ gate,
    float* __restrict__ up,
    const int M,
    const int intermediate
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int fused_dim = 2 * intermediate;

    const float* fused_row = gate_up + row * fused_dim;
    float* gate_row = gate + row * intermediate;
    float* up_row = up + row * intermediate;

    // Copy gate (first half) and up (second half) in one stride loop — they are
    // equal-sized halves, so a single `intermediate`-length loop covers both.
    for (int i = tid; i < intermediate; i += blockDim.x) {
        gate_row[i] = fused_row[i];
        up_row[i] = fused_row[intermediate + i];
    }
}

/**
 * Split fused gate_up output into separate gate, up tensors (FP16).
 */
__global__ void split_gate_up_kernel_fp16(
    const __half* __restrict__ gate_up,
    __half* __restrict__ gate,
    __half* __restrict__ up,
    const int M,
    const int intermediate
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int fused_dim = 2 * intermediate;

    const __half* fused_row = gate_up + row * fused_dim;
    __half* gate_row = gate + row * intermediate;
    __half* up_row = up + row * intermediate;

    for (int i = tid; i < intermediate; i += blockDim.x) {
        gate_row[i] = fused_row[i];
        up_row[i] = fused_row[intermediate + i];
    }
}

// ============================================================================
// C API for Rust FFI
// ============================================================================

extern "C" {

/**
 * Split fused gate_up into separate gate, up tensors (FP32).
 *
 * @param gate_up     Input concatenated gate+up [M, 2*intermediate]
 * @param gate        Output gate tensor [M, intermediate]
 * @param up          Output up tensor [M, intermediate]
 * @param M           Batch * sequence length
 * @param intermediate Intermediate (per-projection) dimension
 * @param stream      CUDA stream
 */
void launch_split_gate_up_fp32(
    const float* gate_up,
    float* gate,
    float* up,
    int M,
    int intermediate,
    cudaStream_t stream
) {
    const int fused_dim = 2 * intermediate;
    dim3 grid(M);
    dim3 block(min(fused_dim, BLOCK_SIZE));

    split_gate_up_kernel_fp32<<<grid, block, 0, stream>>>(
        gate_up, gate, up, M, intermediate
    );
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Split fused gate_up into separate gate, up tensors (FP16).
 */
void launch_split_gate_up_fp16(
    const void* gate_up,
    void* gate,
    void* up,
    int M,
    int intermediate,
    cudaStream_t stream
) {
    const int fused_dim = 2 * intermediate;
    dim3 grid(M);
    dim3 block(min(fused_dim, BLOCK_SIZE));

    split_gate_up_kernel_fp16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(gate_up),
        reinterpret_cast<__half*>(gate),
        reinterpret_cast<__half*>(up),
        M, intermediate
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"