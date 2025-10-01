/**
 * New Micro-Ops HIP Kernels for ROCm
 *
 * Includes AWQ, Vision, Audio, and Perceiver kernels.
 * HIP is AMD's CUDA-like programming model for ROCm.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#define WARP_SIZE 64  // AMD GCN/CDNA warp size
#define M_PI 3.14159265358979323846f

// ==========================================
// AWQ KERNELS
// ==========================================

__global__ void awq_dequantize_int4_kernel(
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ weight,
    const int out_features,
    const int in_features,
    const int group_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = out_features * in_features;

    if (idx >= total_elements) return;

    const int i = idx / in_features;
    const int j = idx % in_features;
    const int num_groups = (in_features + group_size - 1) / group_size;
    const int g = j / group_size;

    const float scale = scales[i * num_groups + g];
    const float zero = zeros ? zeros[i * num_groups + g] : 0.0f;

    const int byte_idx = idx / 2;
    const int shift = (idx % 2) * 4;
    const uint8_t qval = (qweight[byte_idx] >> shift) & 0xF;

    weight[idx] = (static_cast<float>(qval) - zero) * scale;
}

__global__ void awq_gemm_int4_kernel(
    const float* __restrict__ input,
    const uint8_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    float* __restrict__ output,
    const int M,
    const int N,
    const int K,
    const int group_size
) {
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    const int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) return;

    float sum = 0.0f;
    const int num_groups = (K + group_size - 1) / group_size;

    for (int k = 0; k < K; k++) {
        const int g = k / group_size;
        const float scale = scales[n * num_groups + g];
        const float zero = zeros ? zeros[n * num_groups + g] : 0.0f;

        const int w_idx = n * K + k;
        const int byte_idx = w_idx / 2;
        const int shift = (w_idx % 2) * 4;
        const uint8_t qval = (qweight[byte_idx] >> shift) & 0xF;

        const float w = (static_cast<float>(qval) - zero) * scale;
        sum += input[m * K + k] * w;
    }

    output[m * N + n] = sum;
}

// ==========================================
// VISION KERNELS
// ==========================================

__global__ void patch_embed_kernel(
    const float* __restrict__ image,
    const float* __restrict__ projection,
    float* __restrict__ output,
    const int batch,
    const int channels,
    const int height,
    const int width,
    const int patch_size,
    const int hidden_dim
) {
    const int b = blockIdx.z;
    const int patch_idx = blockIdx.y * gridDim.x + blockIdx.x;
    const int d = threadIdx.x;

    const int num_patches_h = height / patch_size;
    const int num_patches_w = width / patch_size;
    const int num_patches = num_patches_h * num_patches_w;

    if (b >= batch || patch_idx >= num_patches || d >= hidden_dim) return;

    const int ph = patch_idx / num_patches_w;
    const int pw = patch_idx % num_patches_w;
    const int h_start = ph * patch_size;
    const int w_start = pw * patch_size;
    const int patch_dim = channels * patch_size * patch_size;

    float sum = 0.0f;

    for (int c = 0; c < channels; c++) {
        for (int h = 0; h < patch_size; h++) {
            for (int w = 0; w < patch_size; w++) {
                const int img_h = h_start + h;
                const int img_w = w_start + w;
                const int img_idx = ((b * channels + c) * height + img_h) * width + img_w;
                const float pixel = image[img_idx];

                const int patch_pos = (c * patch_size + h) * patch_size + w;
                const int proj_idx = patch_pos * hidden_dim + d;
                const float weight = projection[proj_idx];

                sum += pixel * weight;
            }
        }
    }

    const int out_idx = (b * num_patches + patch_idx) * hidden_dim + d;
    output[out_idx] = sum;
}

__global__ void conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const int batch,
    const int in_channels,
    const int out_channels,
    const int h_in,
    const int w_in,
    const int h_out,
    const int w_out,
    const int kernel_h,
    const int kernel_w,
    const int stride,
    const int padding
) {
    const int b = blockIdx.z;
    const int oc = blockIdx.y;
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || oc >= out_channels || out_idx >= h_out * w_out) return;

    const int oh = out_idx / w_out;
    const int ow = out_idx % w_out;
    float sum = 0.0f;

    for (int ic = 0; ic < in_channels; ic++) {
        for (int kh = 0; kh < kernel_h; kh++) {
            for (int kw = 0; kw < kernel_w; kw++) {
                const int h_idx = oh * stride + kh - padding;
                const int w_idx = ow * stride + kw - padding;

                if (h_idx >= 0 && h_idx < h_in && w_idx >= 0 && w_idx < w_in) {
                    const int in_idx = ((b * in_channels + ic) * h_in + h_idx) * w_in + w_idx;
                    const int w_idx_weight = ((oc * in_channels + ic) * kernel_h + kh) * kernel_w + kw;
                    sum += input[in_idx] * weight[w_idx_weight];
                }
            }
        }
    }

    if (bias) sum += bias[oc];
    const int out_idx_full = ((b * out_channels + oc) * h_out + oh) * w_out + ow;
    output[out_idx_full] = sum;
}

// ==========================================
// AUDIO KERNELS
// ==========================================

__global__ void conv1d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const int batch,
    const int in_channels,
    const int out_channels,
    const int length_in,
    const int length_out,
    const int kernel_size,
    const int stride,
    const int padding
) {
    const int b = blockIdx.z;
    const int oc = blockIdx.y;
    const int ol = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || oc >= out_channels || ol >= length_out) return;

    float sum = 0.0f;

    for (int ic = 0; ic < in_channels; ic++) {
        for (int k = 0; k < kernel_size; k++) {
            const int l_idx = ol * stride + k - padding;

            if (l_idx >= 0 && l_idx < length_in) {
                const int in_idx = (b * in_channels + ic) * length_in + l_idx;
                const int w_idx = (oc * in_channels + ic) * kernel_size + k;
                sum += input[in_idx] * weight[w_idx];
            }
        }
    }

    if (bias) sum += bias[oc];
    const int out_idx = (b * out_channels + oc) * length_out + ol;
    output[out_idx] = sum;
}

__global__ void mel_filterbank_kernel(
    const float* __restrict__ magnitude,
    const float* __restrict__ mel_filters,
    float* __restrict__ mel_spec,
    const int n_frames,
    const int n_mels,
    const int n_freqs
) {
    const int frame_idx = blockIdx.y;
    const int mel_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (frame_idx >= n_frames || mel_idx >= n_mels) return;

    float energy = 0.0f;
    for (int k = 0; k < n_freqs; k++) {
        energy += magnitude[frame_idx * n_freqs + k] * mel_filters[mel_idx * n_freqs + k];
    }

    mel_spec[frame_idx * n_mels + mel_idx] = logf(energy + 1e-10f);
}

// ==========================================
// PERCEIVER KERNELS
// ==========================================

__global__ void perceiver_cross_attention_kernel(
    const float* __restrict__ queries,
    const float* __restrict__ keys,
    const float* __restrict__ values,
    float* __restrict__ output,
    const int batch,
    const int num_queries,
    const int num_context,
    const int dim,
    const int num_heads,
    const int head_dim
) {
    const int b = blockIdx.z;
    const int q_idx = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= batch || q_idx >= num_queries || d >= dim) return;

    const int h = d / head_dim;
    const int d_h = d % head_dim;

    __shared__ float s_scores[256];  // Shared memory for scores
    float max_score = -1e9f;

    // Compute attention scores
    for (int c_idx = 0; c_idx < num_context; c_idx++) {
        float score = 0.0f;
        for (int i = 0; i < head_dim; i++) {
            const int q_pos = (b * num_queries + q_idx) * dim + h * head_dim + i;
            const int k_pos = (b * num_context + c_idx) * dim + h * head_dim + i;
            score += queries[q_pos] * keys[k_pos];
        }
        score *= rsqrtf(static_cast<float>(head_dim));
        if (c_idx < 256) s_scores[c_idx] = score;
        max_score = fmaxf(max_score, score);
    }

    __syncthreads();

    // Softmax
    float sum_exp = 0.0f;
    for (int c_idx = 0; c_idx < min(num_context, 256); c_idx++) {
        s_scores[c_idx] = expf(s_scores[c_idx] - max_score);
        sum_exp += s_scores[c_idx];
    }

    __syncthreads();

    // Apply attention
    if (d_h < head_dim) {
        float result = 0.0f;
        for (int c_idx = 0; c_idx < min(num_context, 256); c_idx++) {
            const float attn_weight = s_scores[c_idx] / sum_exp;
            const int v_pos = (b * num_context + c_idx) * dim + h * head_dim + d_h;
            result += attn_weight * values[v_pos];
        }
        const int out_pos = (b * num_queries + q_idx) * dim + h * head_dim + d_h;
        output[out_pos] = result;
    }
}

__global__ void gelu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float x = input[idx];
    const float sqrt_2_over_pi = sqrtf(2.0f / M_PI);
    const float gelu = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
    output[idx] = gelu;
}

// External C interface
extern "C" {

// AWQ
void awq_dequantize_int4_hip(const uint8_t* qweight, const float* scales, const float* zeros,
    float* weight, int out_features, int in_features, int group_size, hipStream_t stream) {
    const int total = out_features * in_features;
    hipLaunchKernelGGL(awq_dequantize_int4_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
        qweight, scales, zeros, weight, out_features, in_features, group_size);
}

void awq_gemm_int4_hip(const float* input, const uint8_t* qweight, const float* scales, const float* zeros,
    float* output, int M, int N, int K, int group_size, hipStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    hipLaunchKernelGGL(awq_gemm_int4_kernel, grid, block, 0, stream,
        input, qweight, scales, zeros, output, M, N, K, group_size);
}

// Vision
void patch_embed_hip(const float* image, const float* projection, float* output,
    int batch, int channels, int height, int width, int patch_size, int hidden_dim, hipStream_t stream) {
    const int num_patches_h = height / patch_size;
    const int num_patches_w = width / patch_size;
    dim3 grid(num_patches_w, num_patches_h, batch);
    hipLaunchKernelGGL(patch_embed_kernel, grid, dim3(hidden_dim), 0, stream,
        image, projection, output, batch, channels, height, width, patch_size, hidden_dim);
}

void conv2d_hip(const float* input, const float* weight, const float* bias, float* output,
    int batch, int in_channels, int out_channels, int h_in, int w_in, int h_out, int w_out,
    int kernel_h, int kernel_w, int stride, int padding, hipStream_t stream) {
    const int out_spatial = h_out * w_out;
    dim3 grid((out_spatial + 255) / 256, out_channels, batch);
    hipLaunchKernelGGL(conv2d_kernel, grid, dim3(256), 0, stream,
        input, weight, bias, output, batch, in_channels, out_channels,
        h_in, w_in, h_out, w_out, kernel_h, kernel_w, stride, padding);
}

// Audio
void conv1d_hip(const float* input, const float* weight, const float* bias, float* output,
    int batch, int in_channels, int out_channels, int length_in, int length_out,
    int kernel_size, int stride, int padding, hipStream_t stream) {
    dim3 grid((length_out + 255) / 256, out_channels, batch);
    hipLaunchKernelGGL(conv1d_kernel, grid, dim3(256), 0, stream,
        input, weight, bias, output, batch, in_channels, out_channels,
        length_in, length_out, kernel_size, stride, padding);
}

// Perceiver
void perceiver_cross_attention_hip(const float* queries, const float* keys, const float* values,
    float* output, int batch, int num_queries, int num_context, int dim, int num_heads, hipStream_t stream) {
    const int head_dim = dim / num_heads;
    dim3 grid((dim + 127) / 128, num_queries, batch);
    hipLaunchKernelGGL(perceiver_cross_attention_kernel, grid, dim3(128), 0, stream,
        queries, keys, values, output, batch, num_queries, num_context, dim, num_heads, head_dim);
}

void gelu_hip(const float* input, float* output, int size, hipStream_t stream) {
    hipLaunchKernelGGL(gelu_kernel, dim3((size + 255) / 256), dim3(256), 0, stream,
        input, output, size);
}

} // extern "C"
