/**
 * Mamba State-Space Model Kernels
 *
 * Implements selective scan and discrete parameter conversion for
 * Mamba / State-Space Models (SSMs).
 *
 * Based on: https://arxiv.org/abs/2312.00752 (Mamba)
 *
 * Key operations:
 * - selective_scan: The core recurrent kernel
 * - discretize_delta: Convert continuous parameters to discrete
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

/**
 * Selective Scan Forward Kernel (FP32)
 *
 * Implements the recurrence:
 *   h_t = exp(delta_t * A) * h_{t-1} + B_t * x_t
 *   y_t = C_t * h_t
 *
 * @param x: Input [batch, seq_len, dim]
 * @param delta: Time step [batch, seq_len, dim]
 * @param A: SSM parameter [dim, state_dim]
 * @param B: SSM input [batch, seq_len, state_dim]
 * @param C: SSM output [batch, seq_len, state_dim]
 * @param D: Skip connection weight [dim]
 * @param y: Output [batch, seq_len, dim]
 * @param batch_size
 * @param seq_len
 * @param dim
 * @param state_dim
 */
__global__ void selective_scan_fp32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ C,
    const float* __restrict__ D,
    float* __restrict__ y,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim
) {
    int b = blockIdx.y; // batch index
    int d = blockIdx.x * blockDim.x + threadIdx.x; // dim index

    if (b >= batch_size || d >= dim) return;

    int bd_offset = (b * dim + d) * seq_len;
    int d_offset = d * state_dim;

    // Thread-local state [state_dim]
    // Use shared memory for small state_dim, registers for very small
    #define MAX_LOCAL_STATE 64
    float h[MAX_LOCAL_STATE];
    for (int n = 0; n < state_dim; n++) {
        h[n] = 0.0f;
    }

    for (int l = 0; l < seq_len; l++) {
        float x_val = x[bd_offset + l];
        float delta_val = delta[bd_offset + l];

        // Update state for each state dimension
        float sum = 0.0f;
        for (int n = 0; n < state_dim; n++) {
            float A_val = A[d_offset + n];
            float B_val = B[(b * seq_len + l) * state_dim + n];
            float C_val = C[(b * seq_len + l) * state_dim + n];

            float A_bar = expf(delta_val * A_val);
            h[n] = A_bar * h[n] + B_val * x_val;
            sum += C_val * h[n];
        }

        // Skip connection
        if (D != nullptr) {
            sum += D[d] * x_val;
        }

        y[bd_offset + l] = sum;
    }
}

/**
 * Selective Scan Forward Kernel (FP16 accumulation in FP32)
 *
 * Same algorithm but with FP16 inputs/outputs for memory efficiency.
 */
__global__ void selective_scan_fp16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ delta,
    const half* __restrict__ A,
    const half* __restrict__ B,
    const half* __restrict__ C,
    const half* __restrict__ D,
    half* __restrict__ y,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim
) {
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch_size || d >= dim) return;

    int bd_offset = (b * dim + d) * seq_len;
    int d_offset = d * state_dim;

    float h[64];
    for (int n = 0; n < state_dim; n++) {
        h[n] = 0.0f;
    }

    for (int l = 0; l < seq_len; l++) {
        float x_val = __half2float(x[bd_offset + l]);
        float delta_val = __half2float(delta[bd_offset + l]);

        float sum = 0.0f;
        for (int n = 0; n < state_dim; n++) {
            float A_val = __half2float(A[d_offset + n]);
            float B_val = __half2float(B[(b * seq_len + l) * state_dim + n]);
            float C_val = __half2float(C[(b * seq_len + l) * state_dim + n]);

            float A_bar = expf(delta_val * A_val);
            h[n] = A_bar * h[n] + B_val * x_val;
            sum += C_val * h[n];
        }

        if (D != nullptr) {
            sum += __half2float(D[d]) * x_val;
        }

        y[bd_offset + l] = __float2half(sum);
    }
}

/**
 * Discretize continuous SSM parameters
 *
 * Converts continuous parameters (A, B) to discrete (A_bar, B_bar)
 * using zero-order hold: A_bar = exp(delta * A), B_bar = delta * B
 *
 * @param A: Continuous A [dim, state_dim]
 * @param B: Continuous B [batch, seq_len, state_dim]
 * @param delta: Time step [batch, seq_len, dim]
 * @param A_bar: Output discrete A [batch, seq_len, dim, state_dim]
 * @param B_bar: Output discrete B [batch, seq_len, dim, state_dim]
 */
__global__ void discretize_delta_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ delta,
    float* __restrict__ A_bar,
    float* __restrict__ B_bar,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim
) {
    int b = blockIdx.z;
    int l = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch_size || l >= seq_len || d >= dim) return;

    float delta_val = delta[(b * dim + d) * seq_len + l];
    int d_offset = d * state_dim;

    for (int n = 0; n < state_dim; n++) {
        float A_val = A[d_offset + n];
        float B_val = B[(b * seq_len + l) * state_dim + n];

        int out_idx = ((b * seq_len + l) * dim + d) * state_dim + n;
        A_bar[out_idx] = expf(delta_val * A_val);
        B_bar[out_idx] = delta_val * B_val;
    }
}

// External C interface
extern "C" {

void launch_selective_scan_fp32(
    const float* x,
    const float* delta,
    const float* A,
    const float* B,
    const float* C,
    const float* D,
    float* y,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((dim + 255) / 256, batch_size);
    selective_scan_fp32_kernel<<<grid, block, 0, stream>>>(
        x, delta, A, B, C, D, y,
        batch_size, seq_len, dim, state_dim
    );
}

void launch_selective_scan_fp16(
    const void* x,
    const void* delta,
    const void* A,
    const void* B,
    const void* C,
    const void* D,
    void* y,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((dim + 255) / 256, batch_size);
    selective_scan_fp16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const half*>(x),
        reinterpret_cast<const half*>(delta),
        reinterpret_cast<const half*>(A),
        reinterpret_cast<const half*>(B),
        reinterpret_cast<const half*>(C),
        reinterpret_cast<const half*>(D),
        reinterpret_cast<half*>(y),
        batch_size, seq_len, dim, state_dim
    );
}

void launch_discretize_delta(
    const float* A,
    const float* B,
    const float* delta,
    float* A_bar,
    float* B_bar,
    int batch_size,
    int seq_len,
    int dim,
    int state_dim,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((dim + 255) / 256, seq_len, batch_size);
    discretize_delta_kernel<<<grid, block, 0, stream>>>(
        A, B, delta, A_bar, B_bar,
        batch_size, seq_len, dim, state_dim
    );
}

} // extern "C"
