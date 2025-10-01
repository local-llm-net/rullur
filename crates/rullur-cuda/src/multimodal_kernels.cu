/**
 * Multi-Modal CUDA Kernels
 *
 * Implements audio processing and perceiver resampler kernels for multi-modal models.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cufft.h>

#define M_PI 3.14159265358979323846f

/**
 * Mel-Spectrogram: Hann Window Kernel
 *
 * Applies Hann window to audio frames before FFT.
 */
__global__ void hann_window_kernel(
    const float* __restrict__ audio,
    float* __restrict__ windowed,
    const int n_fft,
    const int n_frames,
    const int hop_length
) {
    const int frame_idx = blockIdx.x;
    const int i = threadIdx.x;

    if (frame_idx >= n_frames || i >= n_fft) return;

    const int start = frame_idx * hop_length;
    const float window = 0.5f * (1.0f - cosf(2.0f * M_PI * i / (n_fft - 1)));

    windowed[frame_idx * n_fft + i] = audio[start + i] * window;
}

/**
 * Apply Mel Filterbank
 *
 * Converts magnitude spectrum to mel-scale.
 *
 * @param magnitude: Magnitude spectrum [n_frames, n_fft/2+1]
 * @param mel_filters: Mel filterbank [n_mels, n_fft/2+1]
 * @param mel_spec: Output mel-spectrogram [n_frames, n_mels]
 */
__global__ void apply_mel_filterbank_kernel(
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

    // Apply mel filter
    for (int k = 0; k < n_freqs; k++) {
        energy += magnitude[frame_idx * n_freqs + k] * mel_filters[mel_idx * n_freqs + k];
    }

    // Convert to log scale
    mel_spec[frame_idx * n_mels + mel_idx] = logf(energy + 1e-10f);
}

/**
 * 1D Convolution Kernel
 *
 * @param input: Input tensor [batch, in_channels, length]
 * @param weight: Conv weights [out_channels, in_channels, kernel_size]
 * @param bias: Bias [out_channels] (optional)
 * @param output: Output tensor [batch, out_channels, out_length]
 */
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

    // Convolve over input channels and kernel
    for (int ic = 0; ic < in_channels; ic++) {
        for (int k = 0; k < kernel_size; k++) {
            const int l_idx = ol * stride + k - padding;

            // Check bounds
            if (l_idx >= 0 && l_idx < length_in) {
                const int in_idx = (b * in_channels + ic) * length_in + l_idx;
                const int w_idx = (oc * in_channels + ic) * kernel_size + k;

                sum += input[in_idx] * weight[w_idx];
            }
        }
    }

    // Add bias if present
    if (bias) {
        sum += bias[oc];
    }

    const int out_idx = (b * out_channels + oc) * length_out + ol;
    output[out_idx] = sum;
}

/**
 * Perceiver Cross-Attention: Query-Key-Value Computation
 *
 * Computes attention scores and applies to values.
 *
 * @param queries: Query tensor [batch, num_queries, dim]
 * @param keys: Key tensor [batch, num_context, dim]
 * @param values: Value tensor [batch, num_context, dim]
 * @param output: Output tensor [batch, num_queries, dim]
 * @param head_dim: Dimension per attention head
 */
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

    const int h = d / head_dim;  // Head index
    const int d_h = d % head_dim;  // Dimension within head

    // Compute attention scores for this query
    float max_score = -1e9f;
    extern __shared__ float s_scores[];  // Shared memory for scores

    // Compute Q @ K^T for this head
    for (int c_idx = threadIdx.y; c_idx < num_context; c_idx += blockDim.y) {
        float score = 0.0f;

        // Dot product over head dimension
        for (int i = 0; i < head_dim; i++) {
            const int q_pos = (b * num_queries + q_idx) * dim + h * head_dim + i;
            const int k_pos = (b * num_context + c_idx) * dim + h * head_dim + i;
            score += queries[q_pos] * keys[k_pos];
        }

        // Scale
        score *= rsqrtf(static_cast<float>(head_dim));

        s_scores[c_idx] = score;
        max_score = fmaxf(max_score, score);
    }

    __syncthreads();

    // Softmax
    float sum_exp = 0.0f;
    for (int c_idx = 0; c_idx < num_context; c_idx++) {
        s_scores[c_idx] = expf(s_scores[c_idx] - max_score);
        sum_exp += s_scores[c_idx];
    }

    __syncthreads();

    // Apply attention to values
    if (d_h < head_dim) {
        float result = 0.0f;

        for (int c_idx = 0; c_idx < num_context; c_idx++) {
            const float attn_weight = s_scores[c_idx] / sum_exp;
            const int v_pos = (b * num_context + c_idx) * dim + h * head_dim + d_h;
            result += attn_weight * values[v_pos];
        }

        const int out_pos = (b * num_queries + q_idx) * dim + h * head_dim + d_h;
        output[out_pos] = result;
    }
}

/**
 * GELU Activation (used in perceiver FFN)
 */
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

void mel_spectrogram_cuda(
    const float* audio,
    const float* mel_filters,
    float* mel_spec,
    float* temp_windowed,  // Temporary buffer
    float* temp_magnitude, // Temporary buffer
    int batch,
    int n_samples,
    int n_fft,
    int hop_length,
    int n_mels,
    cudaStream_t stream
) {
    const int n_frames = (n_samples - n_fft) / hop_length + 1;
    const int n_freqs = n_fft / 2 + 1;

    // 1. Apply Hann window
    dim3 block_size(n_fft);
    dim3 grid_size(n_frames);

    hann_window_kernel<<<grid_size, block_size, 0, stream>>>(
        audio, temp_windowed, n_fft, n_frames, hop_length
    );

    // 2. FFT (using cuFFT library - would need to be called from Rust side)
    // Note: cuFFT setup omitted for brevity - this would compute temp_magnitude

    // 3. Apply mel filterbank
    dim3 mel_block_size(32);
    dim3 mel_grid_size((n_mels + 31) / 32, n_frames);

    apply_mel_filterbank_kernel<<<mel_grid_size, mel_block_size, 0, stream>>>(
        temp_magnitude, mel_filters, mel_spec, n_frames, n_mels, n_freqs
    );
}

void conv1d_cuda(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch,
    int in_channels,
    int out_channels,
    int length_in,
    int length_out,
    int kernel_size,
    int stride,
    int padding,
    cudaStream_t stream
) {
    const int block_size = 256;
    dim3 grid_size(
        (length_out + block_size - 1) / block_size,
        out_channels,
        batch
    );

    conv1d_kernel<<<grid_size, block_size, 0, stream>>>(
        input, weight, bias, output, batch, in_channels, out_channels,
        length_in, length_out, kernel_size, stride, padding
    );
}

void perceiver_cross_attention_cuda(
    const float* queries,
    const float* keys,
    const float* values,
    float* output,
    int batch,
    int num_queries,
    int num_context,
    int dim,
    int num_heads,
    cudaStream_t stream
) {
    const int head_dim = dim / num_heads;
    const int block_size_x = 128;
    const int block_size_y = 4;

    dim3 block_size(block_size_x, block_size_y);
    dim3 grid_size(
        (dim + block_size_x - 1) / block_size_x,
        num_queries,
        batch
    );

    const int shared_mem_size = num_context * sizeof(float);

    perceiver_cross_attention_kernel<<<grid_size, block_size, shared_mem_size, stream>>>(
        queries, keys, values, output, batch, num_queries, num_context, dim, num_heads, head_dim
    );
}

void gelu_cuda(
    const float* input,
    float* output,
    int size,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int grid_size = (size + block_size - 1) / block_size;

    gelu_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, size
    );
}

} // extern "C"
