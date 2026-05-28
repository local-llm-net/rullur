//
// Rullur Metal Compute Kernels
//
// Apple Silicon GPU kernels written in Metal Shading Language (MSL).
//

#include <metal_stdlib>
using namespace metal;

// ==========================================
// GEMM (General Matrix Multiply)
// ==========================================

kernel void gemm_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& alpha [[buffer(6)]],
    constant float& beta [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (uint k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = alpha * sum + beta * C[row * N + col];
}

// Optimized GEMM using threadgroup memory (similar to CUDA shared memory)
kernel void gemm_fp32_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& alpha [[buffer(6)]],
    constant float& beta [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    constexpr uint TILE_SIZE = 16;

    // Threadgroup (shared) memory
    threadgroup float As[TILE_SIZE][TILE_SIZE];
    threadgroup float Bs[TILE_SIZE][TILE_SIZE];

    uint row = bid.y * TILE_SIZE + tid.y;
    uint col = bid.x * TILE_SIZE + tid.x;

    float sum = 0.0f;

    // Tile over K dimension
    for (uint t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; t++) {
        // Load A tile
        uint a_row = row;
        uint a_col = t * TILE_SIZE + tid.x;
        if (a_row < M && a_col < K) {
            As[tid.y][tid.x] = A[a_row * K + a_col];
        } else {
            As[tid.y][tid.x] = 0.0f;
        }

        // Load B tile
        uint b_row = t * TILE_SIZE + tid.y;
        uint b_col = col;
        if (b_row < K && b_col < N) {
            Bs[tid.y][tid.x] = B[b_row * N + b_col];
        } else {
            Bs[tid.y][tid.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute partial sum
        for (uint k = 0; k < TILE_SIZE; k++) {
            sum += As[tid.y][k] * Bs[k][tid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = alpha * sum + beta * C[row * N + col];
    }
}

// GEMM with FP16 (half precision)
kernel void gemm_fp16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device half* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& alpha [[buffer(6)]],
    constant float& beta [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    float sum = 0.0f;  // Accumulate in FP32 for precision
    for (uint k = 0; k < K; k++) {
        sum += float(A[row * K + k]) * float(B[k * N + col]);
    }

    C[row * N + col] = half(alpha * sum + beta * float(C[row * N + col]));
}

// ==========================================
// RMSNorm
// ==========================================

kernel void rmsnorm_fp32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& hidden_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    // Each thread processes one row
    device const float* x = input + gid * hidden_dim;
    device float* y = output + gid * hidden_dim;

    // Compute RMS
    float sum_sq = 0.0f;
    for (uint i = 0; i < hidden_dim; i++) {
        sum_sq += x[i] * x[i];
    }

    float rms = sqrt(sum_sq / float(hidden_dim) + eps);

    // Normalize and scale
    for (uint i = 0; i < hidden_dim; i++) {
        y[i] = (x[i] / rms) * weight[i];
    }
}

// ==========================================
// Flash Attention
// ==========================================

kernel void flash_attention_forward(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    constant bool& causal [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint q_idx = gid.x;  // Query index
    uint d_idx = gid.y;  // Dimension index

    if (q_idx >= seq_len || d_idx >= head_dim) return;

    // Compute attention scores for this query
    float max_score = -INFINITY;
    float scores[256];  // Max sequence length for simple version

    for (uint k_idx = 0; k_idx < seq_len; k_idx++) {
        // Causal mask
        if (causal && k_idx > q_idx) {
            scores[k_idx] = -INFINITY;
            continue;
        }

        // Compute Q @ K^T
        float score = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            score += Q[q_idx * head_dim + d] * K[k_idx * head_dim + d];
        }

        score *= scale;
        scores[k_idx] = score;
        max_score = max(max_score, score);
    }

    // Softmax
    float sum_exp = 0.0f;
    for (uint k_idx = 0; k_idx < seq_len; k_idx++) {
        scores[k_idx] = exp(scores[k_idx] - max_score);
        sum_exp += scores[k_idx];
    }

    // Compute output: attention @ V
    float output = 0.0f;
    for (uint k_idx = 0; k_idx < seq_len; k_idx++) {
        float attn_weight = scores[k_idx] / sum_exp;
        output += attn_weight * V[k_idx * head_dim + d_idx];
    }

    O[q_idx * head_dim + d_idx] = output;
}

// ==========================================
// AWQ Quantization
// ==========================================

kernel void awq_dequantize_int4(
    device const uchar* qweight [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const float* zeros [[buffer(2)]],
    device float* weight [[buffer(3)]],
    constant uint& out_features [[buffer(4)]],
    constant uint& in_features [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid;
    uint total = out_features * in_features;

    if (idx >= total) return;

    uint i = idx / in_features;
    uint j = idx % in_features;
    uint num_groups = (in_features + group_size - 1) / group_size;
    uint g = j / group_size;

    float scale = scales[i * num_groups + g];
    float zero = zeros ? zeros[i * num_groups + g] : 0.0f;

    // Extract 4-bit value
    uint byte_idx = idx / 2;
    uint shift = (idx % 2) * 4;
    uchar qval = (qweight[byte_idx] >> shift) & 0xF;

    weight[idx] = (float(qval) - zero) * scale;
}

// Fused AWQ GEMM: C = A @ W^T, where W is INT4-packed AWQ-quantized.
// A: [M, K] FP32 (input activations)
// qweight: [N, K] packed INT4 (two values per uchar, low nibble first)
// scales: [N, num_groups] FP32, num_groups = ceil(K / group_size)
// zeros:  [N, num_groups] FP32 (asymmetric) — pass null when absent
// C: [M, N] FP32 (output)
//
// One thread per output element. K is small relative to M*N in serving so
// this is bandwidth-bound and correctness-first; a tiled variant can be
// added once correctness is established on hardware.
kernel void awq_gemm_int4(
    device const float* A [[buffer(0)]],
    device const uchar* qweight [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    device float* C [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_zeros [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;
    if (row >= M || col >= N) return;

    uint num_groups = (K + group_size - 1) / group_size;
    float sum = 0.0f;

    for (uint k = 0; k < K; k++) {
        uint g = k / group_size;
        float scale = scales[col * num_groups + g];
        float zero = (has_zeros != 0) ? zeros[col * num_groups + g] : 0.0f;

        uint idx = col * K + k;
        uint byte_idx = idx / 2;
        uint shift = (idx % 2) * 4;
        uchar nibble = (qweight[byte_idx] >> shift) & 0xF;
        float w = (float(nibble) - zero) * scale;

        sum += A[row * K + k] * w;
    }

    C[row * N + col] = sum;
}

// ==========================================
// Vision Operations
// ==========================================

kernel void patch_embed(
    device const float* image [[buffer(0)]],
    device const float* projection [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& patch_size [[buffer(6)]],
    constant uint& hidden_dim [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint patch_idx = gid.x;
    uint d = gid.y;

    uint num_patches_w = width / patch_size;
    uint num_patches_h = height / patch_size;

    if (patch_idx >= num_patches_h * num_patches_w || d >= hidden_dim) return;

    uint ph = patch_idx / num_patches_w;
    uint pw = patch_idx % num_patches_w;

    uint h_start = ph * patch_size;
    uint w_start = pw * patch_size;

    float sum = 0.0f;

    for (uint c = 0; c < channels; c++) {
        for (uint h = 0; h < patch_size; h++) {
            for (uint w = 0; w < patch_size; w++) {
                uint img_idx = (c * height + h_start + h) * width + w_start + w;
                float pixel = image[img_idx];

                uint patch_pos = (c * patch_size + h) * patch_size + w;
                uint proj_idx = patch_pos * hidden_dim + d;
                float weight = projection[proj_idx];

                sum += pixel * weight;
            }
        }
    }

    output[patch_idx * hidden_dim + d] = sum;
}

// ==========================================
// GELU Activation
// ==========================================

kernel void gelu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= size) return;

    float x = input[gid];
    constexpr float sqrt_2_over_pi = 0.7978845608f;
    float gelu_val = 0.5f * x * (1.0f + tanh(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));

    output[gid] = gelu_val;
}

// ==========================================
// Fused Kernels
// ==========================================

kernel void gemm_bias_gelu(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant float& alpha [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    uint col = gid.x;

    if (row >= M || col >= N) return;

    // GEMM
    float sum = 0.0f;
    for (uint k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }

    sum = alpha * sum + bias[col];

    // GELU
    constexpr float sqrt_2_over_pi = 0.7978845608f;
    sum = 0.5f * sum * (1.0f + tanh(sqrt_2_over_pi * (sum + 0.044715f * sum * sum * sum)));

    C[row * N + col] = sum;
}
