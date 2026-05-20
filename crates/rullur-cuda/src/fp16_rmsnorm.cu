/**
 * FP16 RMSNorm Kernel
 *
 * Vectorized loads/stores with __half2 for 2x memory throughput.
 * Target: Turing+ (SM75+); optimal on Ampere+ (SM80+).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

__global__ void fp16_rmsnorm_kernel(
    const __half* __restrict__ input,
    const __half* __restrict__ weight,
    __half* __restrict__ output,
    const int batch_size,
    const int seq_len,
    const int hidden_size,
    const float eps
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_rows = batch_size * seq_len;
    const int row = tid;

    if (row >= total_rows) return;

    const int offset = row * hidden_size;

    // Compute RMS: sqrt(sum(x^2) / hidden_size + eps)
    float sum_sq = 0.0f;

    // Vectorized accumulation with __half2
    const int vec_len = hidden_size / 2;
    const int vec_tid = threadIdx.x;

    if (vec_tid < vec_len) {
        const __half2* in_vec = reinterpret_cast<const __half2*>(input + offset);
        for (int i = vec_tid; i < vec_len; i += blockDim.x) {
            __half2 val = in_vec[i];
            float2 f2 = __half22float2(val);
            sum_sq += f2.x * f2.x + f2.y * f2.y;
        }
    }

    // Simple path for odd hidden_size or fallback
    if (hidden_size % 2 != 0 && vec_tid == 0) {
        int last = hidden_size - 1;
        float val = __half2float(input[offset + last]);
        sum_sq += val * val;
    }

    // Warp reduction for sum_sq
    for (int offset_warp = warpSize / 2; offset_warp > 0; offset_warp /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset_warp);
    }

    __shared__ float row_rms;
    if (threadIdx.x % warpSize == 0) {
        atomicAdd(&row_rms, sum_sq);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        row_rms = rsqrtf(row_rms / hidden_size + eps);
    }
    __syncthreads();

    const float rms = row_rms;

    // Vectorized write-back
    if (vec_tid < vec_len) {
        const __half2* w_vec = reinterpret_cast<const __half2*>(weight);
        const __half2* in_vec = reinterpret_cast<const __half2*>(input + offset);
        __half2* out_vec = reinterpret_cast<__half2*>(output + offset);

        for (int i = vec_tid; i < vec_len; i += blockDim.x) {
            __half2 x = in_vec[i];
            __half2 w = w_vec[i];
            float2 fx = __half22float2(x);
            float2 fw = __half22float2(w);
            fx.x = fx.x * rms * fw.x;
            fx.y = fx.y * rms * fw.y;
            out_vec[i] = __float22half2_rn(fx);
        }
    }

    if (hidden_size % 2 != 0 && vec_tid == 0) {
        int last = hidden_size - 1;
        float x = __half2float(input[offset + last]);
        float w = __half2float(weight[last]);
        output[offset + last] = __float2half_rn(x * rms * w);
    }
}

extern "C" {

void launch_fp16_rmsnorm(
    const void* input,
    const void* weight,
    void* output,
    int batch_size,
    int seq_len,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    const int total_rows = batch_size * seq_len;
    const int threads = 256;
    const int blocks = (total_rows + threads - 1) / threads;

    fp16_rmsnorm_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(input),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<__half*>(output),
        batch_size, seq_len, hidden_size, eps
    );
}

} // extern "C"
