#!/usr/bin/env python3
"""Shared fp64 reference implementations for the gpuemu paged-KV kernels.

These are the INDEPENDENT CORRECT math (no .cu bugs). Used by:
  gpuemu/scripts/ref_paged_kv_cache_scatter.py
  gpuemu/scripts/ref_paged_attention_v2.py
and importable by diff_fuzz_paged.py for cross-checking.

Layouts (match the .cu / dispatch in crates/rullur-cuda/src/lib.rs:2241-2520):
  k_cache / v_cache: [num_layers, num_blocks, block_size, kv_hidden]
                      kv_hidden = num_kv_heads * head_dim
  block_tables:      [batch, max_num_blocks_per_seq]  (int32 physical block ids)
  seq_lens:          [batch]  (int32, POST-step totals; vLLM-style)
  scatter new_k/new_v: [batch, seq_len, kv_hidden]
  decode query:       [batch, num_heads, head_dim]
                       (flat [batch, num_heads*head_dim] read as [batch, num_heads, head_dim])
  attention output:   [batch, num_heads, head_dim]
"""
import numpy as np


def ref_scatter_fp64(new_k, new_v, k_cache, v_cache, block_tables, seq_lens,
                     layer_idx, num_kv_heads, head_dim, block_size, num_blocks,
                     max_num_blocks_per_seq):
    """Correct paged KV cache scatter. Returns (k_cache_out, v_cache_out) fp64.

    Per element:
      cache_start = seq_lens[b] - seq_len
      token_pos   = cache_start + t
      block_idx   = token_pos // block_size
      block_off   = token_pos % block_size
      phys        = block_tables[b, block_idx]
      dst = layer_idx*num_blocks*block_size*kv_hidden
           + phys*block_size*kv_hidden + block_off*kv_hidden + d
      src = b*seq_len*kv_hidden + t*kv_hidden + d
    """
    batch_size, seq_len, kv_hidden = new_k.shape
    k_out = k_cache.astype(np.float64).copy()
    v_out = v_cache.astype(np.float64).copy()
    k_flat = k_out.reshape(-1)
    v_flat = v_out.reshape(-1)
    nk = new_k.astype(np.float64).reshape(-1)
    nv = new_v.astype(np.float64).reshape(-1)
    for b in range(batch_size):
        cache_start = int(seq_lens[b]) - seq_len
        for t in range(seq_len):
            token_pos = cache_start + t
            block_idx = token_pos // block_size
            block_offset = token_pos % block_size
            phys = int(block_tables[b, block_idx])
            for d in range(kv_hidden):
                dst = (layer_idx * num_blocks * block_size * kv_hidden
                       + phys * block_size * kv_hidden
                       + block_offset * kv_hidden + d)
                src = b * seq_len * kv_hidden + t * kv_hidden + d
                k_flat[dst] = nk[src]
                v_flat[dst] = nv[src]
    return k_out, v_out


def ref_paged_attention_fp64(query, k_cache, v_cache, block_tables, seq_lens,
                             layer_idx, num_heads, num_kv_heads, head_dim,
                             block_size, num_blocks, max_num_blocks_per_seq):
    """Correct GQA paged decode attention. fp64. Numerically stable softmax.

    For each (b, h):
      q = query[b, h, :]
      kv_head_idx = h * num_kv_heads // num_heads
      for token_pos in [0, seq_lens[b]):
        block_idx = token_pos // block_size
        block_off = token_pos % block_size
        phys = block_tables[b, block_idx]
        k = k_cache[layer_idx, phys, block_off,
                    kv_head_idx*head_dim : (kv_head_idx+1)*head_dim]
        v likewise
        scores[token_pos] = dot(q, k) * scale
      out[b, h, :] = softmax(scores) @ V
    """
    batch_size = query.shape[0]
    out = np.zeros((batch_size, num_heads, head_dim), dtype=np.float64)
    scale = 1.0 / np.sqrt(np.float64(head_dim))
    kv_hidden = num_kv_heads * head_dim
    layer_offset = layer_idx * num_blocks * block_size * kv_hidden
    k_flat = k_cache.astype(np.float64).reshape(-1)
    v_flat = v_cache.astype(np.float64).reshape(-1)
    q64 = query.astype(np.float64)
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens[batch_idx])
        if seq_len == 0:
            continue
        for head_idx in range(num_heads):
            kv_head_idx = head_idx * num_kv_heads // num_heads
            q = q64[batch_idx, head_idx, :]
            scores = np.empty(seq_len, dtype=np.float64)
            for tok in range(seq_len):
                block_idx = tok // block_size
                block_offset = tok % block_size
                phys = int(block_tables[batch_idx, block_idx])
                off = (layer_offset + phys * block_size * kv_hidden
                       + block_offset * kv_hidden + kv_head_idx * head_dim)
                k = k_flat[off:off + head_dim]
                scores[tok] = np.dot(q, k) * scale
            m = np.max(scores)
            if not np.isfinite(m):
                out[batch_idx, head_idx, :] = 0.0
                continue
            exp_s = np.exp(scores - m)
            denom = np.sum(exp_s)
            acc = np.zeros(head_dim, dtype=np.float64)
            for tok in range(seq_len):
                block_idx = tok // block_size
                block_offset = tok % block_size
                phys = int(block_tables[batch_idx, block_idx])
                off = (layer_offset + phys * block_size * kv_hidden
                       + block_offset * kv_hidden + kv_head_idx * head_dim)
                v = v_flat[off:off + head_dim]
                acc += exp_s[tok] * v
            out[batch_idx, head_idx, :] = acc / denom
    return out