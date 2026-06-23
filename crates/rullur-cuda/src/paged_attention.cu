//! PagedAttention CUDA Kernels
//!
//! Implements memory-efficient attention with block-based KV cache.
//! Based on vLLM: https://arxiv.org/abs/2309.06180

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <algorithm>

// Block size in tokens (must match Rust config)
#define BLOCK_SIZE 16

// Warp size
#define WARP_SIZE 32

// Thread block dimensions for attention
#define BLOCK_THREADS 256
#define NUM_WARPS (BLOCK_THREADS / WARP_SIZE)

// ============================================================================
// V1 Kernels (naive, kept for compatibility)
// ============================================================================

/// Paged Attention Kernel (FP32)
__global__ void paged_attention_fp32_kernel(
    float* __restrict__ output,
    const float* __restrict__ query,
    const float* __restrict__ key_cache,
    const float* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int layer_idx,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const int num_blocks,
    const int max_num_blocks_per_seq,
    const float scale
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int seq_len = seq_lens[batch_idx];

    if (seq_len == 0) return;

    // GQA: each query head group shares one KV head. Integer-exact because
    // num_heads is a multiple of num_kv_heads (enforced on the Rust side).
    const int kv_head_idx = head_idx * num_kv_heads / num_heads;

    // Shared memory for reduction
    __shared__ float qk_max[NUM_WARPS];
    __shared__ float exp_sum[NUM_WARPS];
    __shared__ float out_shared[BLOCK_THREADS];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Load query for this head
    const int query_offset = (batch_idx * num_heads + head_idx) * head_dim;
    const float* q_ptr = query + query_offset;

    // Key/Value cache layout — K/V are stored at num_kv_heads stride (not
    // num_heads); the per-head offset selects the shared KV head.
    const int layer_offset = layer_idx * num_blocks * BLOCK_SIZE * num_kv_heads * head_dim;

    // Phase 1: Find max score for numerical stability
    float thread_max = -INFINITY;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
            + block_offset * num_kv_heads * head_dim
            + kv_head_idx * head_dim;

        const float* k_ptr = key_cache + key_offset;

        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += q_ptr[d] * k_ptr[d];
        }
        qk *= scale;

        thread_max = fmaxf(thread_max, qk);
    }

    // Warp-level reduction for max
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_max = fmaxf(thread_max, __shfl_down_sync(0xffffffff, thread_max, offset));
    }

    if (lane_id == 0) {
        qk_max[warp_id] = thread_max;
    }
    __syncthreads();

    // Final reduction across warps
    if (threadIdx.x < NUM_WARPS) {
        thread_max = qk_max[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_max = thread_max;
        for (int i = 1; i < NUM_WARPS; ++i) {
            global_max = fmaxf(global_max, qk_max[i]);
        }
        qk_max[0] = global_max;
    }
    __syncthreads();

    const float qk_max_val = qk_max[0];

    // Phase 2: Compute exp(qk - max) and sum
    float thread_sum = 0.0f;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
            + block_offset * num_kv_heads * head_dim
            + kv_head_idx * head_dim;

        const float* k_ptr = key_cache + key_offset;

        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += q_ptr[d] * k_ptr[d];
        }
        qk *= scale;

        const float exp_qk = expf(qk - qk_max_val);
        thread_sum += exp_qk;

        out_shared[threadIdx.x] = exp_qk;
    }

    // Warp-level reduction for sum
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
    }

    if (lane_id == 0) {
        exp_sum[warp_id] = thread_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_sum = 0.0f;
        for (int i = 0; i < NUM_WARPS; ++i) {
            global_sum += exp_sum[i];
        }
        exp_sum[0] = global_sum;
    }
    __syncthreads();

    const float exp_sum_val = exp_sum[0];

    // Phase 3: Compute attention output (softmax @ V)
    for (int d = 0; d < head_dim; ++d) {
        float thread_out = 0.0f;

        for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
            const int block_idx = token_idx / BLOCK_SIZE;
            const int block_offset = token_idx % BLOCK_SIZE;
            const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

            const float attn_weight = out_shared[threadIdx.x] / exp_sum_val;

            const int value_offset = layer_offset
                + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
                + block_offset * num_kv_heads * head_dim
                + kv_head_idx * head_dim;

            const float* v_ptr = value_cache + value_offset;

            thread_out += attn_weight * v_ptr[d];
        }

        // Warp-level reduction
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            thread_out += __shfl_down_sync(0xffffffff, thread_out, offset);
        }

        if (threadIdx.x == 0) {
            const int out_offset = (batch_idx * num_heads + head_idx) * head_dim + d;
            output[out_offset] = thread_out;
        }
    }
}

/// Paged Attention Kernel (FP16) - FP32 accumulation for numerical stability
__global__ void paged_attention_fp16_kernel(
    half* __restrict__ output,
    const half* __restrict__ query,
    const half* __restrict__ key_cache,
    const half* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int layer_idx,
    const int num_heads,
    const int num_kv_heads,
    const int head_dim,
    const int num_blocks,
    const int max_num_blocks_per_seq,
    const float scale
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int seq_len = seq_lens[batch_idx];

    if (seq_len == 0) return;

    // GQA: each query head group shares one KV head (see fp32 sibling).
    const int kv_head_idx = head_idx * num_kv_heads / num_heads;

    __shared__ float qk_max[NUM_WARPS];
    __shared__ float exp_sum[NUM_WARPS];
    __shared__ float out_shared[BLOCK_THREADS];

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    const int query_offset = (batch_idx * num_heads + head_idx) * head_dim;

    const int layer_offset = layer_idx * num_blocks * BLOCK_SIZE * num_kv_heads * head_dim;

    float thread_max = -INFINITY;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
            + block_offset * num_kv_heads * head_dim
            + kv_head_idx * head_dim;

        const half* k_ptr = key_cache + key_offset;

        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += __half2float(query[query_offset + d]) * __half2float(k_ptr[d]);
        }
        qk *= scale;

        thread_max = fmaxf(thread_max, qk);
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_max = fmaxf(thread_max, __shfl_down_sync(0xffffffff, thread_max, offset));
    }

    if (lane_id == 0) {
        qk_max[warp_id] = thread_max;
    }
    __syncthreads();

    if (threadIdx.x < NUM_WARPS) {
        thread_max = qk_max[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_max = thread_max;
        for (int i = 1; i < NUM_WARPS; ++i) {
            global_max = fmaxf(global_max, qk_max[i]);
        }
        qk_max[0] = global_max;
    }
    __syncthreads();

    const float qk_max_val = qk_max[0];

    float thread_sum = 0.0f;

    for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
        const int block_idx = token_idx / BLOCK_SIZE;
        const int block_offset = token_idx % BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
            + block_offset * num_kv_heads * head_dim
            + kv_head_idx * head_dim;

        const half* k_ptr = key_cache + key_offset;

        float qk = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            qk += __half2float(query[query_offset + d]) * __half2float(k_ptr[d]);
        }
        qk *= scale;

        const float exp_qk = expf(qk - qk_max_val);
        thread_sum += exp_qk;

        out_shared[threadIdx.x] = exp_qk;
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, offset);
    }

    if (lane_id == 0) {
        exp_sum[warp_id] = thread_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float global_sum = 0.0f;
        for (int i = 0; i < NUM_WARPS; ++i) {
            global_sum += exp_sum[i];
        }
        exp_sum[0] = global_sum;
    }
    __syncthreads();

    const float exp_sum_val = exp_sum[0];

    for (int d = 0; d < head_dim; ++d) {
        float thread_out = 0.0f;

        for (int token_idx = threadIdx.x; token_idx < seq_len; token_idx += BLOCK_THREADS) {
            const int block_idx = token_idx / BLOCK_SIZE;
            const int block_offset = token_idx % BLOCK_SIZE;
            const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

            const float attn_weight = out_shared[threadIdx.x] / exp_sum_val;

            const int value_offset = layer_offset
                + physical_block * BLOCK_SIZE * num_kv_heads * head_dim
                + block_offset * num_kv_heads * head_dim
                + kv_head_idx * head_dim;

            const half* v_ptr = value_cache + value_offset;

            thread_out += attn_weight * __half2float(v_ptr[d]);
        }

        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            thread_out += __shfl_down_sync(0xffffffff, thread_out, offset);
        }

        if (threadIdx.x == 0) {
            const int out_offset = (batch_idx * num_heads + head_idx) * head_dim + d;
            output[out_offset] = __float2half(thread_out);
        }
    }
}

// ============================================================================
// V2 Kernels (high-performance)
// ============================================================================

namespace {

// Type conversion helpers
template<typename T>
struct VecType {
    static __device__ inline float to_float(T x) { return x; }
    static __device__ inline T from_float(float x) { return x; }
};

template<>
struct VecType<half> {
    static __device__ inline float to_float(half x) { return __half2float(x); }
    static __device__ inline half from_float(float x) { return __float2half(x); }
};

template<>
struct VecType<__nv_bfloat16> {
    static __device__ inline float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
    static __device__ inline __nv_bfloat16 from_float(float x) { return __float2bfloat16(x); }
};

} // anonymous namespace

/// PagedAttention V2 kernel
///
/// Features:
/// - Q loaded once into shared memory per block
/// - KV sequence split across warps
/// - Warp-level online softmax with cross-warp reduction
/// - Compile-time HEAD_DIM and KV_BLOCK_SIZE for loop unrolling
template<typename T, int HEAD_DIM, int KV_BLOCK_SIZE, int NUM_WARPS_V2>
__global__ void paged_attention_v2_kernel(
    T* __restrict__ output,
    const T* __restrict__ query,
    const T* __restrict__ key_cache,
    const T* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int seq_len = seq_lens[batch_idx];
    if (seq_len == 0) return;

    // GQA: each query head group shares one KV head (integer-exact; the
    // Rust side enforces num_heads % num_kv_heads == 0).
    const int kv_head_idx = head_idx * num_kv_heads / num_heads;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Load Q into shared memory
    __shared__ T q_shared[HEAD_DIM];
    const int q_offset = (batch_idx * num_heads + head_idx) * HEAD_DIM;
    const T* q_ptr = query + q_offset;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        q_shared[d] = q_ptr[d];
    }
    __syncthreads();

    const int layer_offset = layer_idx * num_blocks * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM;

    // Split KV tokens across warps
    const int tokens_per_warp = (seq_len + NUM_WARPS_V2 - 1) / NUM_WARPS_V2;
    const int start_token = warp_id * tokens_per_warp;
    const int end_token = min(start_token + tokens_per_warp, seq_len);

    // Phase 1: compute local max per warp
    float local_max = -INFINITY;
    for (int token_idx = start_token + lane_id; token_idx < end_token; token_idx += WARP_SIZE) {
        const int block_idx = token_idx / KV_BLOCK_SIZE;
        const int block_offset = token_idx % KV_BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* k_ptr = key_cache + key_offset;
        float qk = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            qk += VecType<T>::to_float(q_shared[d]) * VecType<T>::to_float(k_ptr[d]);
        }
        qk *= scale;
        local_max = fmaxf(local_max, qk);
    }

    // Warp reduce max
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    // Broadcast the warp max back to ALL lanes. __shfl_down_sync leaves only
    // lane 0 holding the true full-warp max; lanes 1..31 hold partial maxes
    // (lane k = max of lanes [k, 31]). Phase 2 below computes
    // `expf(qk - local_max)` on EVERY lane, so without this broadcast the
    // non-lane-0 lanes use a too-small max → exp_qk is too large → local_sum
    // and local_out are corrupted. The cross-warp correction at the end only
    // normalizes ACROSS warps (it assumes each warp's sum/out was computed with
    // the warp's true max) — it cannot fix an intra-warp corruption. This was
    // the root cause of the paged-KV degenerate-output bug (run
    // 20260623-2144-tl-pagedkv-ab): context <= NUM_WARPS_V2 (=8) had
    // tokens_per_warp=1 (only lane 0 active) so the kernel was accidentally
    // correct; once context crossed ~8 tokens the non-lane-0 lanes over-counted
    // and the decode output degenerated ("IN IN IN..."). Found by gpuemu-style
    // differential fuzz (gpuemu/diff_fuzz_paged.py) of a faithful numpy port of
    // this kernel vs an fp64 reference. The V1 kernel does not have this bug
    // (it broadcasts the global max via __shared__ qk_max[] + __syncthreads).
    local_max = __shfl_sync(0xffffffff, local_max, 0);

    // Phase 2: local sum and weighted V accumulation
    float local_sum = 0.0f;
    float local_out[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        local_out[d] = 0.0f;
    }

    for (int token_idx = start_token + lane_id; token_idx < end_token; token_idx += WARP_SIZE) {
        const int block_idx = token_idx / KV_BLOCK_SIZE;
        const int block_offset = token_idx % KV_BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* k_ptr = key_cache + key_offset;
        float qk = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            qk += VecType<T>::to_float(q_shared[d]) * VecType<T>::to_float(k_ptr[d]);
        }
        qk *= scale;
        float exp_qk = expf(qk - local_max);
        local_sum += exp_qk;

        const int value_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* v_ptr = value_cache + value_offset;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_out[d] += exp_qk * VecType<T>::to_float(v_ptr[d]);
        }
    }

    // Warp reduce sum and out
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_out[d] += __shfl_down_sync(0xffffffff, local_out[d], offset);
        }
    }

    // Write warp-local results to shared memory for cross-warp reduction
    __shared__ float warp_max_shared[NUM_WARPS_V2];
    __shared__ float warp_sum_shared[NUM_WARPS_V2];
    __shared__ float warp_out_shared[NUM_WARPS_V2 * HEAD_DIM];

    if (lane_id == 0) {
        warp_max_shared[warp_id] = local_max;
        warp_sum_shared[warp_id] = local_sum;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            warp_out_shared[warp_id * HEAD_DIM + d] = local_out[d];
        }
    }
    __syncthreads();

    // Thread 0 computes final softmax and writes output
    if (threadIdx.x == 0) {
        float global_max = warp_max_shared[0];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS_V2; ++w) {
            global_max = fmaxf(global_max, warp_max_shared[w]);
        }

        float global_sum = 0.0f;
        float global_out[HEAD_DIM];
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            global_out[d] = 0.0f;
        }

        #pragma unroll
        for (int w = 0; w < NUM_WARPS_V2; ++w) {
            float warp_max = warp_max_shared[w];
            float warp_sum = warp_sum_shared[w];
            float correction = expf(warp_max - global_max);
            global_sum += warp_sum * correction;
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; ++d) {
                global_out[d] += warp_out_shared[w * HEAD_DIM + d] * correction;
            }
        }

        const int out_offset = (batch_idx * num_heads + head_idx) * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            output[out_offset + d] = VecType<T>::from_float(global_out[d] / global_sum);
        }
    }
}

/// PagedAttention V2 Split-KV kernel (two-phase)
///
/// Each block handles one (batch, head, split). Writes partial max/sum/out
/// to global memory, which are then reduced by a separate reduce kernel.
template<typename T, int HEAD_DIM, int KV_BLOCK_SIZE, int NUM_WARPS_V2>
__global__ void paged_attention_v2_split_kv_kernel(
    const T* __restrict__ query,
    const T* __restrict__ key_cache,
    const T* __restrict__ value_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int num_splits,
    float* __restrict__ partial_max,
    float* __restrict__ partial_sum,
    float* __restrict__ partial_out
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int seq_len = seq_lens[batch_idx];
    if (seq_len == 0) return;

    // GQA: each query head group shares one KV head (see v2 sibling).
    const int kv_head_idx = head_idx * num_kv_heads / num_heads;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Load Q into shared memory
    __shared__ T q_shared[HEAD_DIM];
    const int q_offset = (batch_idx * num_heads + head_idx) * HEAD_DIM;
    const T* q_ptr = query + q_offset;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        q_shared[d] = q_ptr[d];
    }
    __syncthreads();

    const int layer_offset = layer_idx * num_blocks * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM;

    const int split_size = (seq_len + num_splits - 1) / num_splits;
    const int start_token = split_idx * split_size;
    const int end_token = min(start_token + split_size, seq_len);

    // Phase 1: local max
    float local_max = -INFINITY;
    for (int token_idx = start_token + lane_id; token_idx < end_token; token_idx += WARP_SIZE) {
        const int block_idx = token_idx / KV_BLOCK_SIZE;
        const int block_offset = token_idx % KV_BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* k_ptr = key_cache + key_offset;
        float qk = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            qk += VecType<T>::to_float(q_shared[d]) * VecType<T>::to_float(k_ptr[d]);
        }
        qk *= scale;
        local_max = fmaxf(local_max, qk);
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, offset));
    }
    // Broadcast the warp max back to all lanes (same fix as the v2 sibling
    // kernel above): __shfl_down_sync leaves only lane 0 with the true warp
    // max, but Phase 2 uses `local_max` on every lane for `expf(qk - local_max)`
    // — without the broadcast, non-lane-0 lanes over-count exp_qk and corrupt
    // local_sum/local_out. See the v2 kernel for the full bug writeup.
    local_max = __shfl_sync(0xffffffff, local_max, 0);

    // Phase 2: local sum and weighted V
    float local_sum = 0.0f;
    float local_out[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) local_out[d] = 0.0f;

    for (int token_idx = start_token + lane_id; token_idx < end_token; token_idx += WARP_SIZE) {
        const int block_idx = token_idx / KV_BLOCK_SIZE;
        const int block_offset = token_idx % KV_BLOCK_SIZE;
        const int physical_block = block_tables[batch_idx * max_num_blocks_per_seq + block_idx];

        const int key_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* k_ptr = key_cache + key_offset;
        float qk = 0.0f;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            qk += VecType<T>::to_float(q_shared[d]) * VecType<T>::to_float(k_ptr[d]);
        }
        qk *= scale;
        float exp_qk = expf(qk - local_max);
        local_sum += exp_qk;

        const int value_offset = layer_offset
            + physical_block * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
            + block_offset * num_kv_heads * HEAD_DIM
            + kv_head_idx * HEAD_DIM;

        const T* v_ptr = value_cache + value_offset;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_out[d] += exp_qk * VecType<T>::to_float(v_ptr[d]);
        }
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_out[d] += __shfl_down_sync(0xffffffff, local_out[d], offset);
        }
    }

    __shared__ float warp_max_shared[NUM_WARPS_V2];
    __shared__ float warp_sum_shared[NUM_WARPS_V2];
    __shared__ float warp_out_shared[NUM_WARPS_V2 * HEAD_DIM];

    if (lane_id == 0) {
        warp_max_shared[warp_id] = local_max;
        warp_sum_shared[warp_id] = local_sum;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            warp_out_shared[warp_id * HEAD_DIM + d] = local_out[d];
        }
    }
    __syncthreads();

    // One thread computes block-level partial
    if (threadIdx.x == 0) {
        float block_max = warp_max_shared[0];
        #pragma unroll
        for (int w = 1; w < NUM_WARPS_V2; ++w) {
            block_max = fmaxf(block_max, warp_max_shared[w]);
        }

        float block_sum = 0.0f;
        float block_out[HEAD_DIM];
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) block_out[d] = 0.0f;

        #pragma unroll
        for (int w = 0; w < NUM_WARPS_V2; ++w) {
            float w_max = warp_max_shared[w];
            float w_sum = warp_sum_shared[w];
            float corr = expf(w_max - block_max);
            block_sum += w_sum * corr;
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; ++d) {
                block_out[d] += warp_out_shared[w * HEAD_DIM + d] * corr;
            }
        }

        const int partial_idx = ((batch_idx * num_heads + head_idx) * num_splits + split_idx);
        partial_max[partial_idx] = block_max;
        partial_sum[partial_idx] = block_sum;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            partial_out[partial_idx * HEAD_DIM + d] = block_out[d];
        }
    }
}

/// Reduction kernel for Split-KV variant
template<typename T, int HEAD_DIM>
__global__ void paged_attention_v2_split_kv_reduce_kernel(
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_sum,
    const float* __restrict__ partial_out,
    T* __restrict__ output,
    int num_splits
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int d = threadIdx.x;

    if (d >= HEAD_DIM) return;

    // num_heads is not passed in; it equals gridDim.y because the launcher
    // does `dim3 reduce_grid(batch_size, num_heads)`. Use that directly so
    // the index math matches the writer-side kernel that DID receive num_heads.
    const int num_heads_grid = gridDim.y;

    float global_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const int idx = ((batch_idx * num_heads_grid + head_idx) * num_splits + s);
        global_max = fmaxf(global_max, partial_max[idx]);
    }

    float global_sum = 0.0f;
    float global_out = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const int idx = ((batch_idx * num_heads_grid + head_idx) * num_splits + s);
        float corr = expf(partial_max[idx] - global_max);
        global_sum += partial_sum[idx] * corr;
        global_out += partial_out[idx * HEAD_DIM + d] * corr;
    }

    const int out_offset = (batch_idx * num_heads_grid + head_idx) * HEAD_DIM + d;
    output[out_offset] = VecType<T>::from_float(global_out / global_sum);
}

// ============================================================================
// Host dispatch helpers
// ============================================================================

namespace {

constexpr int V2_NUM_WARPS = 8;
constexpr int V2_BLOCK_THREADS = V2_NUM_WARPS * WARP_SIZE;

template<typename T, int HEAD_DIM, int KV_BLOCK_SIZE>
void dispatch_paged_attention_v2(
    T* output,
    const T* query,
    const T* key_cache,
    const T* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    cudaStream_t stream
) {
    dim3 grid(batch_size, num_heads);
    dim3 block(V2_BLOCK_THREADS);
    paged_attention_v2_kernel<T, HEAD_DIM, KV_BLOCK_SIZE, V2_NUM_WARPS>
        <<<grid, block, 0, stream>>>(
            output, query, key_cache, value_cache,
            block_tables, seq_lens,
            layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq, scale
        );
}

template<typename T, int HEAD_DIM, int KV_BLOCK_SIZE>
void dispatch_paged_attention_v2_split_kv(
    T* output,
    const T* query,
    const T* key_cache,
    const T* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int num_splits,
    cudaStream_t stream
) {
    size_t partial_elems = batch_size * num_heads * num_splits;
    size_t partial_max_size = partial_elems * sizeof(float);
    size_t partial_sum_size = partial_elems * sizeof(float);
    size_t partial_out_size = partial_elems * HEAD_DIM * sizeof(float);

    float* partial_max = nullptr;
    float* partial_sum = nullptr;
    float* partial_out = nullptr;
    cudaMalloc(&partial_max, partial_max_size);
    cudaMalloc(&partial_sum, partial_sum_size);
    cudaMalloc(&partial_out, partial_out_size);

    dim3 grid(batch_size, num_heads, num_splits);
    dim3 block(V2_BLOCK_THREADS);
    paged_attention_v2_split_kv_kernel<T, HEAD_DIM, KV_BLOCK_SIZE, V2_NUM_WARPS>
        <<<grid, block, 0, stream>>>(
            query, key_cache, value_cache, block_tables, seq_lens,
            layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits,
            partial_max, partial_sum, partial_out
        );

    dim3 reduce_grid(batch_size, num_heads);
    dim3 reduce_block(HEAD_DIM);
    paged_attention_v2_split_kv_reduce_kernel<T, HEAD_DIM>
        <<<reduce_grid, reduce_block, 0, stream>>>(
            partial_max, partial_sum, partial_out, output, num_splits
        );

    cudaFree(partial_max);
    cudaFree(partial_sum);
    cudaFree(partial_out);
}

} // anonymous namespace

// ============================================================================
// C interface for Rust FFI
// ============================================================================

extern "C" {

void launch_paged_attention_fp32(
    float* output,
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    cudaStream_t stream
) {
    dim3 grid(batch_size, num_heads);
    dim3 block(BLOCK_THREADS);
    paged_attention_fp32_kernel<<<grid, block, 0, stream>>>(
        output, query, key_cache, value_cache,
        block_tables, seq_lens,
        layer_idx, num_heads, num_kv_heads, head_dim, num_blocks, max_num_blocks_per_seq, scale
    );
}

void launch_paged_attention_v2_fp32(
    float* output,
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2<float, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2<float, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2<float, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2<float, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else {
        // Fallback to v1 for unsupported configs
        launch_paged_attention_fp32(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, head_dim, num_blocks,
            max_num_blocks_per_seq, scale, stream
        );
    }
}

void launch_paged_attention_v2_fp16(
    half* output,
    const half* query,
    const half* key_cache,
    const half* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2<half, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2<half, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2<half, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2<half, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else {
        // No v1 FP16 fallback fully implemented; caller should avoid this path
    }
}

void launch_paged_attention_v2_bf16(
    __nv_bfloat16* output,
    const __nv_bfloat16* query,
    const __nv_bfloat16* key_cache,
    const __nv_bfloat16* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2<__nv_bfloat16, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2<__nv_bfloat16, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2<__nv_bfloat16, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2<__nv_bfloat16, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, stream
        );
    } else {
        // No v1 BF16 fallback
    }
}

void launch_paged_attention_v2_split_kv_fp32(
    float* output,
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    int num_splits,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<float, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<float, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<float, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<float, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else {
        // Fallback to v1
        launch_paged_attention_fp32(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, head_dim, num_blocks,
            max_num_blocks_per_seq, scale, stream
        );
    }
}

void launch_paged_attention_v2_split_kv_fp16(
    half* output,
    const half* query,
    const half* key_cache,
    const half* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    int num_splits,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<half, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<half, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<half, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<half, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    }
}

void launch_paged_attention_v2_split_kv_bf16(
    __nv_bfloat16* output,
    const __nv_bfloat16* query,
    const __nv_bfloat16* key_cache,
    const __nv_bfloat16* value_cache,
    const int* block_tables,
    const int* seq_lens,
    int batch_size,
    int layer_idx,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int num_blocks,
    int max_num_blocks_per_seq,
    float scale,
    int block_size,
    int num_splits,
    cudaStream_t stream
) {
    if (head_dim == 64 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<__nv_bfloat16, 64, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 64 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<__nv_bfloat16, 64, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 16) {
        dispatch_paged_attention_v2_split_kv<__nv_bfloat16, 128, 16>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    } else if (head_dim == 128 && block_size == 32) {
        dispatch_paged_attention_v2_split_kv<__nv_bfloat16, 128, 32>(
            output, query, key_cache, value_cache, block_tables, seq_lens,
            batch_size, layer_idx, num_heads, num_kv_heads, num_blocks, max_num_blocks_per_seq,
            scale, num_splits, stream
        );
    }
}

} // extern "C"
