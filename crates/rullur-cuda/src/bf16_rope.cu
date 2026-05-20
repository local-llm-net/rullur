/**
 * BF16 RoPE (Rotary Position Embedding) Kernel
 *
 * Vectorized sine/cosine computation with __nv_bfloat162.
 * Target: Ampere+ (SM80+).
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

__global__ void bf16_rope_kernel(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* __restrict__ cos_cache,
    const __nv_bfloat16* __restrict__ sin_cache,
    const int batch_size,
    const int seq_len,
    const int num_heads,
    const int head_dim,
    const int rotary_dim
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * num_heads * (head_dim / 2);

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int dim2 = idx % (head_dim / 2);
        const int head = (idx / (head_dim / 2)) % num_heads;
        const int seq = (idx / (num_heads * (head_dim / 2))) % seq_len;
        const int batch = idx / (seq_len * num_heads * (head_dim / 2));

        const int base = ((batch * seq_len + seq) * num_heads + head) * head_dim;
        const int pair_idx = base + dim2 * 2;

        float x0 = __bfloat162float(input[pair_idx]);
        float x1 = __bfloat162float(input[pair_idx + 1]);

        // Only rotate the first rotary_dim dimensions; pass through the rest
        if (dim2 >= rotary_dim / 2) {
            output[pair_idx] = __float2bfloat16(x0);
            output[pair_idx + 1] = __float2bfloat16(x1);
            continue;
        }

        const int cache_idx = seq * (rotary_dim / 2) + dim2;
        float cos_val = __bfloat162float(cos_cache[cache_idx]);
        float sin_val = __bfloat162float(sin_cache[cache_idx]);

        float y0 = x0 * cos_val - x1 * sin_val;
        float y1 = x0 * sin_val + x1 * cos_val;

        output[pair_idx] = __float2bfloat16(y0);
        output[pair_idx + 1] = __float2bfloat16(y1);
    }
}

extern "C" {

void launch_bf16_rope(
    const void* input,
    void* output,
    const void* cos_cache,
    const void* sin_cache,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    cudaStream_t stream
) {
    const int total = batch_size * seq_len * num_heads * (head_dim / 2);
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;

    bf16_rope_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const __nv_bfloat16*>(cos_cache),
        reinterpret_cast<const __nv_bfloat16*>(sin_cache),
        batch_size, seq_len, num_heads, head_dim, rotary_dim
    );
}

} // extern "C"
