/**
 * FP8 Conversion Kernels
 *
 * On-device quantization/dequantization between FP32 and FP8 (E4M3 / E5M2).
 * Used for weight/activation conversion before FP8 GEMM and FlashAttention.
 */

#include <cuda_runtime.h>
#include <cuda_fp8.h>

// CUDA 12.x's cuda_fp8.h does not ship `__nv_fp8_e{4m3,5m2}_to_float`
// symbols — FP8→float is a two-step cast (FP8 → __half via explicit
// constructor → float via __half2float). Provide __device__ inline
// helpers with the names the kernels already use so we don't rewrite
// call sites. fp8_flash_attention.cu has the same shim for e4m3 in
// its own TU.
__device__ __forceinline__ float __nv_fp8_e4m3_to_float(__nv_fp8_e4m3 v) {
    return __half2float(__half(v));
}
__device__ __forceinline__ float __nv_fp8_e5m2_to_float(__nv_fp8_e5m2 v) {
    return __half2float(__half(v));
}

__global__ void fp8_quantize_e4m3_kernel(
    const float* __restrict__ input,
    __nv_fp8_e4m3* __restrict__ output,
    float scale,
    int n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        float scaled = input[i] * scale;
        output[i] = __nv_fp8_e4m3(scaled);
    }
}

__global__ void fp8_quantize_e5m2_kernel(
    const float* __restrict__ input,
    __nv_fp8_e5m2* __restrict__ output,
    float scale,
    int n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        float scaled = input[i] * scale;
        output[i] = __nv_fp8_e5m2(scaled);
    }
}

__global__ void fp8_dequantize_e4m3_kernel(
    const __nv_fp8_e4m3* __restrict__ input,
    float* __restrict__ output,
    float scale,
    int n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        output[i] = __nv_fp8_e4m3_to_float(input[i]) * scale;
    }
}

__global__ void fp8_dequantize_e5m2_kernel(
    const __nv_fp8_e5m2* __restrict__ input,
    float* __restrict__ output,
    float scale,
    int n
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n; i += blockDim.x * gridDim.x) {
        output[i] = __nv_fp8_e5m2_to_float(input[i]) * scale;
    }
}

extern "C" {

void launch_fp8_quantize_e4m3(
    const float* input,
    unsigned char* output,
    float scale,
    int n,
    cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    fp8_quantize_e4m3_kernel<<<blocks, threads, 0, stream>>>(
        input, reinterpret_cast<__nv_fp8_e4m3*>(output), scale, n
    );
}

void launch_fp8_quantize_e5m2(
    const float* input,
    unsigned char* output,
    float scale,
    int n,
    cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    fp8_quantize_e5m2_kernel<<<blocks, threads, 0, stream>>>(
        input, reinterpret_cast<__nv_fp8_e5m2*>(output), scale, n
    );
}

void launch_fp8_dequantize_e4m3(
    const unsigned char* input,
    float* output,
    float scale,
    int n,
    cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    fp8_dequantize_e4m3_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(input), output, scale, n
    );
}

void launch_fp8_dequantize_e5m2(
    const unsigned char* input,
    float* output,
    float scale,
    int n,
    cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    fp8_dequantize_e5m2_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e5m2*>(input), output, scale, n
    );
}

} // extern "C"
