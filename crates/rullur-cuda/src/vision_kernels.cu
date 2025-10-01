/**
 * Vision Encoder CUDA Kernels
 *
 * Implements patch embedding and 2D convolution for vision transformers.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>

/**
 * Patch Embedding Kernel
 *
 * Divides image into non-overlapping patches and projects each to hidden_dim.
 *
 * @param image: Input image [batch, channels, height, width]
 * @param projection: Projection weight [patch_dim, hidden_dim] where patch_dim = C*P*P
 * @param output: Patch embeddings [batch, num_patches, hidden_dim]
 * @param batch: Batch size
 * @param channels: Number of input channels (e.g., 3 for RGB)
 * @param height: Image height
 * @param width: Image width
 * @param patch_size: Patch size (e.g., 16)
 * @param hidden_dim: Output embedding dimension
 */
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

    // Compute projection: output = flattened_patch @ projection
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

/**
 * 2D Convolution Kernel
 *
 * @param input: Input tensor [batch, in_channels, height, width]
 * @param weight: Conv weights [out_channels, in_channels, kernel_h, kernel_w]
 * @param bias: Bias [out_channels] (optional)
 * @param output: Output tensor [batch, out_channels, out_height, out_width]
 */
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

    // Convolve over input channels and kernel
    for (int ic = 0; ic < in_channels; ic++) {
        for (int kh = 0; kh < kernel_h; kh++) {
            for (int kw = 0; kw < kernel_w; kw++) {
                const int h_idx = oh * stride + kh - padding;
                const int w_idx = ow * stride + kw - padding;

                // Check bounds (with padding)
                if (h_idx >= 0 && h_idx < h_in && w_idx >= 0 && w_idx < w_in) {
                    const int in_idx = ((b * in_channels + ic) * h_in + h_idx) * w_in + w_idx;
                    const int w_idx_weight = ((oc * in_channels + ic) * kernel_h + kh) * kernel_w + kw;

                    sum += input[in_idx] * weight[w_idx_weight];
                }
            }
        }
    }

    // Add bias if present
    if (bias) {
        sum += bias[oc];
    }

    const int out_idx_full = ((b * out_channels + oc) * h_out + oh) * w_out + ow;
    output[out_idx_full] = sum;
}

/**
 * Optimized Conv2D using shared memory (for small kernels)
 */
#define CONV_TILE_SIZE 16

__global__ void conv2d_tiled_kernel(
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
    __shared__ float s_input[CONV_TILE_SIZE + 8][CONV_TILE_SIZE + 8]; // Extra for halo

    const int b = blockIdx.z;
    const int oc = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int oh = blockIdx.x * CONV_TILE_SIZE + ty;
    const int ow = (blockIdx.x / gridDim.x) * CONV_TILE_SIZE + tx;

    if (b >= batch || oc >= out_channels) return;

    float sum = 0.0f;

    // Process each input channel
    for (int ic = 0; ic < in_channels; ic++) {
        // Load input tile to shared memory (with halo for kernel)
        const int h_idx = oh * stride + ty - padding;
        const int w_idx = ow * stride + tx - padding;

        if (h_idx >= 0 && h_idx < h_in && w_idx >= 0 && w_idx < w_in) {
            const int in_idx = ((b * in_channels + ic) * h_in + h_idx) * w_in + w_idx;
            s_input[ty][tx] = input[in_idx];
        } else {
            s_input[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Convolve with kernel
        if (oh < h_out && ow < w_out) {
            for (int kh = 0; kh < kernel_h; kh++) {
                for (int kw = 0; kw < kernel_w; kw++) {
                    const int w_idx_weight = ((oc * in_channels + ic) * kernel_h + kh) * kernel_w + kw;
                    sum += s_input[ty + kh][tx + kw] * weight[w_idx_weight];
                }
            }
        }

        __syncthreads();
    }

    // Write output
    if (oh < h_out && ow < w_out) {
        if (bias) {
            sum += bias[oc];
        }

        const int out_idx = ((b * out_channels + oc) * h_out + oh) * w_out + ow;
        output[out_idx] = sum;
    }
}

// External C interface
extern "C" {

void patch_embed_cuda(
    const float* image,
    const float* projection,
    float* output,
    int batch,
    int channels,
    int height,
    int width,
    int patch_size,
    int hidden_dim,
    cudaStream_t stream
) {
    const int num_patches_h = height / patch_size;
    const int num_patches_w = width / patch_size;

    dim3 block_size(hidden_dim);
    dim3 grid_size(num_patches_w, num_patches_h, batch);

    patch_embed_kernel<<<grid_size, block_size, 0, stream>>>(
        image, projection, output, batch, channels, height, width, patch_size, hidden_dim
    );
}

void conv2d_cuda(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch,
    int in_channels,
    int out_channels,
    int h_in,
    int w_in,
    int h_out,
    int w_out,
    int kernel_h,
    int kernel_w,
    int stride,
    int padding,
    bool use_tiled,
    cudaStream_t stream
) {
    if (use_tiled && kernel_h <= 8 && kernel_w <= 8) {
        // Use tiled version for small kernels
        dim3 block_size(CONV_TILE_SIZE, CONV_TILE_SIZE);
        dim3 grid_size(
            (h_out + CONV_TILE_SIZE - 1) / CONV_TILE_SIZE,
            out_channels,
            batch
        );

        conv2d_tiled_kernel<<<grid_size, block_size, 0, stream>>>(
            input, weight, bias, output, batch, in_channels, out_channels,
            h_in, w_in, h_out, w_out, kernel_h, kernel_w, stride, padding
        );
    } else {
        // Use standard version
        const int out_spatial = h_out * w_out;
        const int block_size = 256;
        dim3 grid_size(
            (out_spatial + block_size - 1) / block_size,
            out_channels,
            batch
        );

        conv2d_kernel<<<grid_size, block_size, 0, stream>>>(
            input, weight, bias, output, batch, in_channels, out_channels,
            h_in, w_in, h_out, w_out, kernel_h, kernel_w, stride, padding
        );
    }
}

} // extern "C"
