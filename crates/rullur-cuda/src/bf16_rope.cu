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

        // HF rotate_half (Qwen2/LLaMA): pair (j, j+half), not (2j, 2j+1). The
        // old interleaved pairing produced numerically-wrong logits for HF
        // checkpoints (DECISIONS D034 / QWEN_FORWARD_NUMERICS.md). `dim2` only
        // ranges over [0, head_dim/2), and full RoPE has rotary_dim==head_dim,
        // so the rotary-pass-through branch is dead here; kept defensive.
        const int half = rotary_dim / 2;
        const int base = ((batch * seq_len + seq) * num_heads + head) * head_dim;
        const int idx0 = base + dim2;
        const int idx1 = base + dim2 + half;

        if (dim2 >= half) {
            output[idx0] = input[idx0];
            continue;
        }

        float x0 = __bfloat162float(input[idx0]);
        float x1 = __bfloat162float(input[idx1]);

        const int cache_idx = seq * half + dim2;
        float cos_val = __bfloat162float(cos_cache[cache_idx]);
        float sin_val = __bfloat162float(sin_cache[cache_idx]);

        // rotate_half: y0 = x0*cos - x1*sin ; y1 = x1*cos + x0*sin
        float y0 = x0 * cos_val - x1 * sin_val;
        float y1 = x1 * cos_val + x0 * sin_val;

        output[idx0] = __float2bfloat16(y0);
        output[idx1] = __float2bfloat16(y1);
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
