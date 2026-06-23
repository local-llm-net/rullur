/**
 * Attention helper kernels — extracted from flash_attention.cu
 *
 * These are the production-reachable kernels that were collateral damage
 * when flash_attention.cu (v1) was removed from the build because of the
 * broken 256 KB-shared-memory `flash_attention_forward_fp{32,16}` kernels.
 * The three exposed extern-C launchers below are referenced by
 *   crates/rullur-cuda/src/lib.rs
 * via `ffi::launch_kv_cache_append_fp32`,
 *     `ffi::launch_flattened_attention_gqa_fp32`,
 *     `ffi::launch_flattened_attention_decode_gqa_fp32`.
 *
 * All three kernels use only standard CUDA primitives (no oversized
 * shared memory), so they build cleanly on every sm_75+ target.
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ============================================================================
// Flattened GQA attention (FP32) — prefill path
// ============================================================================

__global__ void flattened_attention_gqa_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int batch_size,
    const int q_seq_len,
    const int kv_seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool causal
) {
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    const int batch_idx = blockIdx.z;

    if (threadIdx.x != 0 || q_pos >= q_seq_len || q_head >= num_q_heads || batch_idx >= batch_size) {
        return;
    }

    const int heads_per_kv = num_q_heads / num_kv_heads;
    const int kv_head = q_head / heads_per_kv;
    const int q_hidden = num_q_heads * head_dim;
    const int kv_hidden = num_kv_heads * head_dim;
    const int q_row = batch_idx * q_seq_len + q_pos;
    const int q_base = q_row * q_hidden + q_head * head_dim;
    const int output_base = q_base;
    const float scale = rsqrtf((float)head_dim);
    const int causal_limit = causal ? (kv_seq_len - q_seq_len + q_pos) : (kv_seq_len - 1);

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    if (!isfinite(max_score)) {
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] = 0.0f;
        }
        return;
    }

    float denom = 0.0f;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_row = batch_idx * kv_seq_len + kv_pos;
        const int kv_base = kv_row * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K[kv_base + d];
        }
        score *= scale;

        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] += weight * V[kv_base + d];
        }
    }
}

// ============================================================================
// KV cache append (FP32)
// ============================================================================

/**
 * Append new K/V rows to the KV cache.
 * Q layout (source K/V): [batch, seq_len, num_kv_heads * head_dim]
 * Cache layout:           [batch, max_seq_len, num_kv_heads * head_dim]
 */
__global__ void kv_cache_append_fp32(
    const float* __restrict__ new_k,
    const float* __restrict__ new_v,
    float* __restrict__ key_cache,
    float* __restrict__ value_cache,
    const int batch_size,
    const int seq_len,
    const int cache_seq_len,
    const int kv_hidden,
    const int max_seq_len
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * kv_hidden;

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int d = idx % kv_hidden;
        const int s = (idx / kv_hidden) % seq_len;
        const int b = idx / (seq_len * kv_hidden);

        const int cache_pos = cache_seq_len + s;
        if (cache_pos >= max_seq_len) return;

        const int src_offset = b * seq_len * kv_hidden + s * kv_hidden + d;
        const int dst_offset = b * max_seq_len * kv_hidden + cache_pos * kv_hidden + d;

        key_cache[dst_offset] = new_k[src_offset];
        value_cache[dst_offset] = new_v[src_offset];
    }
}

// ============================================================================
// Paged KV cache scatter (F32)
//
// Scatters transient K/V for this step into the 4D paged KV cache via
// block_tables. This is the paged analog of kv_cache_append_fp32: instead of
// writing into a contiguous [batch, max_seq_len, kv_hidden] slot, it writes
// into the 4D [num_layers, num_blocks, block_size, kv_hidden] cache at the
// physical block selected by block_tables[b][logical_block_idx].
//
// seq_lens semantics (vLLM-style): seq_lens[b] is the POST-step total
// (includes the tokens being written this step). The scatter writes the last
// `seq_len` tokens at [seq_lens[b]-seq_len, seq_lens[b]).
//   prefill: seq_lens[b] = prompt_len -> scatter at [0, prompt_len)
//   decode:  seq_lens[b] = total       -> scatter at [total-1, total)
// ============================================================================

__global__ void paged_kv_cache_scatter_fp32(
    const float* __restrict__ new_k,
    const float* __restrict__ new_v,
    float* __restrict__ key_cache,
    float* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int batch_size,
    const int seq_len,
    const int layer_idx,
    const int kv_hidden,
    const int block_size,
    const int num_blocks,
    const int max_num_blocks_per_seq
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * kv_hidden;

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int d = idx % kv_hidden;
        const int t = (idx / kv_hidden) % seq_len;
        const int b = idx / (seq_len * kv_hidden);

        // POST-step total -> the last `seq_len` tokens land here.
        const int cache_start = seq_lens[b] - seq_len;
        const int token_pos = cache_start + t;

        // Defensive guard: a malformed (short) block table or an over-long
        // token_pos would read an invalid block id and write OOB. Skip rather
        // than corrupt the cache. (For the batch=1 slice the caller-populated
        // table + correct seq_lens make this a no-op.)
        if (token_pos < 0) continue;
        const int block_idx = token_pos / block_size;
        if (block_idx >= max_num_blocks_per_seq) continue;
        const int block_offset = token_pos % block_size;
        const int physical_block = block_tables[b * max_num_blocks_per_seq + block_idx];
        if (physical_block < 0 || physical_block >= num_blocks) continue;

        const int layer_base = layer_idx * num_blocks * block_size * kv_hidden;
        const int dst = layer_base
            + physical_block * block_size * kv_hidden
            + block_offset * kv_hidden
            + d;
        const int src = b * seq_len * kv_hidden + t * kv_hidden + d;

        key_cache[dst] = new_k[src];
        value_cache[dst] = new_v[src];
    }
}

// ============================================================================
// KV cache append (BF16)
//
// Same indexing as the fp32 sibling above; the bf16 source comes from the
// attention-side projection (after a fp32->bf16 cast that the lib.rs dispatch
// inserts) and the cache is allocated as __nv_bfloat16 by the new
// `CudaKVCache::new` BF16 path.
// ============================================================================

__global__ void kv_cache_append_bf16(
    const __nv_bfloat16* __restrict__ new_k,
    const __nv_bfloat16* __restrict__ new_v,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int batch_size,
    const int seq_len,
    const int cache_seq_len,
    const int kv_hidden,
    const int max_seq_len
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * kv_hidden;

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int d = idx % kv_hidden;
        const int s = (idx / kv_hidden) % seq_len;
        const int b = idx / (seq_len * kv_hidden);

        const int cache_pos = cache_seq_len + s;
        if (cache_pos >= max_seq_len) return;

        const int src_offset = b * seq_len * kv_hidden + s * kv_hidden + d;
        const int dst_offset = b * max_seq_len * kv_hidden + cache_pos * kv_hidden + d;

        key_cache[dst_offset] = new_k[src_offset];
        value_cache[dst_offset] = new_v[src_offset];
    }
}

// ============================================================================
// Append F32 K/V into a BF16 cache (downcast on write).
//
// The model graph still produces K and V in F32 from the upstream
// projection GEMMs. When the KV cache is allocated as __nv_bfloat16
// (Phase 2 BF16-cache path), we downcast at the write boundary so the
// rest of the F32 graph does not need scratch buffers. The bandwidth
// win comes during decode reads, where this cache is consumed by
// `flattened_attention_decode_gqa_bf16_cache` below.
// ============================================================================

__global__ void kv_cache_append_f32_to_bf16(
    const float* __restrict__ new_k,
    const float* __restrict__ new_v,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int batch_size,
    const int seq_len,
    const int cache_seq_len,
    const int kv_hidden,
    const int max_seq_len
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * seq_len * kv_hidden;

    for (int idx = tid; idx < total; idx += blockDim.x * gridDim.x) {
        const int d = idx % kv_hidden;
        const int s = (idx / kv_hidden) % seq_len;
        const int b = idx / (seq_len * kv_hidden);

        const int cache_pos = cache_seq_len + s;
        if (cache_pos >= max_seq_len) return;

        const int src_offset = b * seq_len * kv_hidden + s * kv_hidden + d;
        const int dst_offset = b * max_seq_len * kv_hidden + cache_pos * kv_hidden + d;

        key_cache[dst_offset] = __float2bfloat16(new_k[src_offset]);
        value_cache[dst_offset] = __float2bfloat16(new_v[src_offset]);
    }
}

// ============================================================================
// Flattened GQA attention with KV cache (FP32) — decode path
// ============================================================================

__global__ void flattened_attention_decode_gqa_fp32(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ O,
    const int batch_size,
    const int q_seq_len,
    const int kv_seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool causal,
    const int max_seq_len
) {
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    const int batch_idx = blockIdx.z;

    if (threadIdx.x != 0 || q_pos >= q_seq_len || q_head >= num_q_heads || batch_idx >= batch_size) {
        return;
    }

    const int heads_per_kv = num_q_heads / num_kv_heads;
    const int kv_head = q_head / heads_per_kv;
    const int q_hidden = num_q_heads * head_dim;
    const int kv_hidden = num_kv_heads * head_dim;
    const int q_row = batch_idx * q_seq_len + q_pos;
    const int q_base = q_row * q_hidden + q_head * head_dim;
    const int output_base = q_base;
    const float scale = rsqrtf((float)head_dim);
    const int causal_limit = causal ? (kv_seq_len - q_seq_len + q_pos) : (kv_seq_len - 1);

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    if (!isfinite(max_score)) {
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] = 0.0f;
        }
        return;
    }

    float denom = 0.0f;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * K_cache[kv_base + d];
        }
        score *= scale;

        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] += weight * V_cache[kv_base + d];
        }
    }
}

// ============================================================================
// Flattened GQA attention with BF16 KV cache — decode path
// (F32 Q in, BF16 cache reads, F32 O out)
//
// Same indexing math as the FP32 decode kernel. Cache reads are 2 bytes
// per element instead of 4, which is the win this kernel exists for:
// decode is bandwidth-bound on the KV cache walk.
// ============================================================================

__global__ void flattened_attention_decode_gqa_bf16_cache(
    const float* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    float* __restrict__ O,
    const int batch_size,
    const int q_seq_len,
    const int kv_seq_len,
    const int num_q_heads,
    const int num_kv_heads,
    const int head_dim,
    const bool causal,
    const int max_seq_len
) {
    const int q_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    const int batch_idx = blockIdx.z;

    if (threadIdx.x != 0 || q_pos >= q_seq_len || q_head >= num_q_heads || batch_idx >= batch_size) {
        return;
    }

    const int heads_per_kv = num_q_heads / num_kv_heads;
    const int kv_head = q_head / heads_per_kv;
    const int q_hidden = num_q_heads * head_dim;
    const int kv_hidden = num_kv_heads * head_dim;
    const int q_row = batch_idx * q_seq_len + q_pos;
    const int q_base = q_row * q_hidden + q_head * head_dim;
    const int output_base = q_base;
    const float scale = rsqrtf((float)head_dim);
    const int causal_limit = causal ? (kv_seq_len - q_seq_len + q_pos) : (kv_seq_len - 1);

    float max_score = -INFINITY;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * __bfloat162float(K_cache[kv_base + d]);
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    if (!isfinite(max_score)) {
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] = 0.0f;
        }
        return;
    }

    float denom = 0.0f;
    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * __bfloat162float(K_cache[kv_base + d]);
        }
        score *= scale;
        denom += expf(score - max_score);
    }

    for (int d = 0; d < head_dim; d++) {
        O[output_base + d] = 0.0f;
    }

    for (int kv_pos = 0; kv_pos < kv_seq_len; kv_pos++) {
        if (causal && kv_pos > causal_limit) continue;

        const int kv_base = batch_idx * max_seq_len * kv_hidden + kv_pos * kv_hidden + kv_head * head_dim;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[q_base + d] * __bfloat162float(K_cache[kv_base + d]);
        }
        score *= scale;

        const float weight = expf(score - max_score) / denom;
        for (int d = 0; d < head_dim; d++) {
            O[output_base + d] += weight * __bfloat162float(V_cache[kv_base + d]);
        }
    }
}

// ============================================================================
// C launchers (consumed by rullur-cuda/src/ffi.rs)
// ============================================================================

extern "C" {

void launch_flattened_attention_gqa_fp32(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int q_seq_len,
    int kv_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    dim3 grid(q_seq_len, num_q_heads, batch_size);
    dim3 block(1);
    flattened_attention_gqa_fp32<<<grid, block, 0, stream>>>(
        Q, K, V, O,
        batch_size, q_seq_len, kv_seq_len,
        num_q_heads, num_kv_heads, head_dim, causal
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_kv_cache_append_fp32(
    const float* new_k,
    const float* new_v,
    float* key_cache,
    float* value_cache,
    int batch_size,
    int seq_len,
    int cache_seq_len,
    int kv_hidden,
    int max_seq_len,
    cudaStream_t stream
) {
    const int total = batch_size * seq_len * kv_hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    kv_cache_append_fp32<<<blocks, threads, 0, stream>>>(
        new_k, new_v, key_cache, value_cache,
        batch_size, seq_len, cache_seq_len, kv_hidden, max_seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_paged_kv_cache_scatter_fp32(
    const float* new_k,
    const float* new_v,
    float* key_cache,
    float* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int seq_len,
    int layer_idx,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int num_blocks,
    int max_num_blocks_per_seq,
    cudaStream_t stream
) {
    const int kv_hidden = num_kv_heads * head_dim;
    const int total = batch_size * seq_len * kv_hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    paged_kv_cache_scatter_fp32<<<blocks, threads, 0, stream>>>(
        new_k, new_v, key_cache, value_cache,
        block_tables, seq_lens,
        batch_size, seq_len, layer_idx, kv_hidden, block_size,
        num_blocks, max_num_blocks_per_seq
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_kv_cache_append_bf16(
    const __nv_bfloat16* new_k,
    const __nv_bfloat16* new_v,
    __nv_bfloat16* key_cache,
    __nv_bfloat16* value_cache,
    int batch_size,
    int seq_len,
    int cache_seq_len,
    int kv_hidden,
    int max_seq_len,
    cudaStream_t stream
) {
    const int total = batch_size * seq_len * kv_hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    kv_cache_append_bf16<<<blocks, threads, 0, stream>>>(
        new_k, new_v, key_cache, value_cache,
        batch_size, seq_len, cache_seq_len, kv_hidden, max_seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_flattened_attention_decode_gqa_fp32(
    const float* Q,
    const float* K_cache,
    const float* V_cache,
    float* O,
    int batch_size,
    int q_seq_len,
    int kv_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    int max_seq_len,
    cudaStream_t stream
) {
    dim3 grid(q_seq_len, num_q_heads, batch_size);
    dim3 block(1);
    flattened_attention_decode_gqa_fp32<<<grid, block, 0, stream>>>(
        Q, K_cache, V_cache, O,
        batch_size, q_seq_len, kv_seq_len,
        num_q_heads, num_kv_heads, head_dim,
        causal, max_seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_kv_cache_append_f32_to_bf16(
    const float* new_k,
    const float* new_v,
    __nv_bfloat16* key_cache,
    __nv_bfloat16* value_cache,
    int batch_size,
    int seq_len,
    int cache_seq_len,
    int kv_hidden,
    int max_seq_len,
    cudaStream_t stream
) {
    const int total = batch_size * seq_len * kv_hidden;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    kv_cache_append_f32_to_bf16<<<blocks, threads, 0, stream>>>(
        new_k, new_v, key_cache, value_cache,
        batch_size, seq_len, cache_seq_len, kv_hidden, max_seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

void launch_flattened_attention_decode_gqa_bf16_cache(
    const float* Q,
    const __nv_bfloat16* K_cache,
    const __nv_bfloat16* V_cache,
    float* O,
    int batch_size,
    int q_seq_len,
    int kv_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    bool causal,
    int max_seq_len,
    cudaStream_t stream
) {
    dim3 grid(q_seq_len, num_q_heads, batch_size);
    dim3 block(1);
    flattened_attention_decode_gqa_bf16_cache<<<grid, block, 0, stream>>>(
        Q, K_cache, V_cache, O,
        batch_size, q_seq_len, kv_seq_len,
        num_q_heads, num_kv_heads, head_dim,
        causal, max_seq_len
    );
    CUDA_CHECK(cudaGetLastError());
}

} // extern "C"
