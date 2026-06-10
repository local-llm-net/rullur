//! GPTQ Dequantization CUDA Kernels
//!
//! Fast dequantization of GPTQ-quantized weights (INT4/INT8).

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

/// GPTQ INT4 Dequantization Kernel
///
/// Dequantizes INT4 weights with group-wise scales and zeros.
///
/// # Arguments
///
/// * `output` - Output FP32 tensor [out_features, in_features]
/// * `qweight` - Quantized weights (INT4 packed in uint8) [out_features, in_features / 2]
/// * `scales` - Scales [out_features, num_groups]
/// * `zeros` - Zero points [out_features, num_groups] (can be nullptr for symmetric)
/// * `out_features` - Number of output features
/// * `in_features` - Number of input features
/// * `group_size` - Group size for quantization
/// * `symmetric` - Whether quantization is symmetric (zeros = 0)
__global__ void gptq_dequantize_int4_kernel(
    float* __restrict__ output,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const int out_features,
    const int in_features,
    const int group_size,
    const bool symmetric
) {
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int in_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (out_idx >= out_features || in_idx >= in_features) return;

    const int num_groups = (in_features + group_size - 1) / group_size;
    const int group_idx = in_idx / group_size;

    // Get scale and zero for this group
    const float scale = scales[out_idx * num_groups + group_idx];
    const float zero = symmetric ? 0.0f : zeros[out_idx * num_groups + group_idx];

    // Unpack INT4 value
    // Two INT4 values are packed into one uint8
    const int flat_idx = out_idx * in_features + in_idx;
    const int byte_idx = flat_idx / 2;
    const int shift = (flat_idx % 2) * 4;

    const uint8_t packed = qweight[byte_idx];
    const uint8_t qval_u8 = (packed >> shift) & 0xF;

    // Convert to signed if symmetric
    float qval;
    if (symmetric) {
        // Symmetric: treat as signed [-7, 7]
        qval = (qval_u8 > 7) ? (float)(qval_u8 - 16) : (float)qval_u8;
    } else {
        // Asymmetric: [0, 15]
        qval = (float)qval_u8;
    }

    // Dequantize: output = (qval - zero) * scale
    output[out_idx * in_features + in_idx] = (qval - zero) * scale;
}

/// GPTQ INT8 Dequantization Kernel
///
/// Dequantizes INT8 weights with group-wise scales and zeros.
__global__ void gptq_dequantize_int8_kernel(
    float* __restrict__ output,
    const int8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const int out_features,
    const int in_features,
    const int group_size,
    const bool symmetric
) {
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int in_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (out_idx >= out_features || in_idx >= in_features) return;

    const int num_groups = (in_features + group_size - 1) / group_size;
    const int group_idx = in_idx / group_size;

    // Get scale and zero for this group
    const float scale = scales[out_idx * num_groups + group_idx];
    const float zero = symmetric ? 0.0f : zeros[out_idx * num_groups + group_idx];

    // Get quantized value
    const int flat_idx = out_idx * in_features + in_idx;
    const float qval = (float)qweight[flat_idx];

    // Dequantize
    output[out_idx * in_features + in_idx] = (qval - zero) * scale;
}

/// GPTQ INT4 Fused Dequantize + GEMM Kernel
///
/// Fuses dequantization with matrix multiplication for better performance.
/// Computes: output = input @ dequantize(qweight)^T
///
/// This is optimized for the common case where we want to dequantize and
/// immediately multiply, avoiding the intermediate FP32 weight storage.
__global__ void gptq_gemm_int4_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const int batch_size,
    const int in_features,
    const int out_features,
    const int group_size,
    const bool symmetric
) {
    const int batch_idx = blockIdx.y;
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || out_idx >= out_features) return;

    const int num_groups = (in_features + group_size - 1) / group_size;

    float sum = 0.0f;

    // Compute dot product for this output element
    for (int in_idx = 0; in_idx < in_features; ++in_idx) {
        const int group_idx = in_idx / group_size;

        // Get scale and zero for this group
        const float scale = scales[out_idx * num_groups + group_idx];
        const float zero = symmetric ? 0.0f : zeros[out_idx * num_groups + group_idx];

        // Unpack INT4 weight
        const int flat_idx = out_idx * in_features + in_idx;
        const int byte_idx = flat_idx / 2;
        const int shift = (flat_idx % 2) * 4;

        const uint8_t packed = qweight[byte_idx];
        const uint8_t qval_u8 = (packed >> shift) & 0xF;

        float qval;
        if (symmetric) {
            qval = (qval_u8 > 7) ? (float)(qval_u8 - 16) : (float)qval_u8;
        } else {
            qval = (float)qval_u8;
        }

        // Dequantize weight
        const float weight = (qval - zero) * scale;

        // Multiply with input
        const float input_val = input[batch_idx * in_features + in_idx];
        sum += input_val * weight;
    }

    // Write output
    output[batch_idx * out_features + out_idx] = sum;
}

// C interface for Rust FFI
extern "C" {

void launch_gptq_dequantize_int4(
    float* output,
    const uint8_t* qweight,
    const float* scales,
    const float* zeros,
    int out_features,
    int in_features,
    int group_size,
    bool symmetric,
    cudaStream_t stream
) {
    // Use 2D grid to handle large matrices
    dim3 block(16, 16);
    dim3 grid(
        (out_features + block.x - 1) / block.x,
        (in_features + block.y - 1) / block.y
    );

    gptq_dequantize_int4_kernel<<<grid, block, 0, stream>>>(
        output,
        qweight,
        scales,
        zeros,
        out_features,
        in_features,
        group_size,
        symmetric
    );
}

void launch_gptq_dequantize_int8(
    float* output,
    const int8_t* qweight,
    const float* scales,
    const float* zeros,
    int out_features,
    int in_features,
    int group_size,
    bool symmetric,
    cudaStream_t stream
) {
    dim3 block(16, 16);
    dim3 grid(
        (out_features + block.x - 1) / block.x,
        (in_features + block.y - 1) / block.y
    );

    gptq_dequantize_int8_kernel<<<grid, block, 0, stream>>>(
        output,
        qweight,
        scales,
        zeros,
        out_features,
        in_features,
        group_size,
        symmetric
    );
}

void launch_gptq_gemm_int4(
    float* output,
    const float* input,
    const uint8_t* qweight,
    const float* scales,
    const float* zeros,
    int batch_size,
    int in_features,
    int out_features,
    int group_size,
    bool symmetric,
    cudaStream_t stream
) {
    dim3 block(256);
    dim3 grid((out_features + block.x - 1) / block.x, batch_size);

    gptq_gemm_int4_kernel<<<grid, block, 0, stream>>>(
        output,
        input,
        qweight,
        scales,
        zeros,
        batch_size,
        in_features,
        out_features,
        group_size,
        symmetric
    );
}

} // extern "C"
