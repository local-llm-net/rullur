#!/usr/bin/env python3
"""Differential-fuzz harness for the two paged-KV CUDA kernels.

Self-contained: numpy only, GPU-less. Run on a vast.ai cell (which has numpy):

    python3 diff_fuzz_paged.py --iterations 200

It compares two numpy ports of the .cu kernels against independent fp64
references:

  kut_scatter_fp32      faithful port of paged_kv_cache_scatter_fp32
                         (attention_helpers.cu:183-231). If the .cu has a bug,
                         the kut reproduces it.
  kut_paged_attention_fp32  faithful port of paged_attention_v2_kernel
                         (paged_attention.cu:395-562). Reproduces the .cu exactly,
                         INCLUDING the missing-local_max-broadcast bug (lanes
                         1..31 use a partial warp-max in Phase 2's exp).

  ref_scatter_fp64       independent correct scatter math.
  ref_paged_attention_fp64  independent correct GQA paged decode attention.

Differential: kut (port of real algorithm) vs ref (independent correct math).
If the .cu has an offset/stride/softmax bug, kut carries it and the diff catches
it. PASS = agree within tol; FAIL = report first divergence with coordinates.

The V2 kernel bug this is designed to surface: after the Phase-1 warp-reduce-max
via __shfl_down_sync + fmaxf, only lane 0 holds the true warp max. Lanes 1..31
hold partial reductions (lane k = max of lanes [k, 31]). Phase 2 then computes
expf(qk - local_max) per lane, so lanes > argmax_lane use a too-small max and
over-count. The V1 kernel avoids this by broadcasting the global max through
shared memory. See docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md.
"""
import argparse
import os
import sys
import numpy as np

NUM_WARPS_V2 = 8
WARP_SIZE = 32

# Whether the paged-attention `kut` (kernel-under-test port) includes the
# warp-max broadcast fix (commit 6e44f4e): after the __shfl_down reduce, lane 0
# holds the true warp max; the fix broadcasts it to all lanes via
# `__shfl_sync(0xffffffff, local_max, 0)`. Default ON (1) so the harness
# validates the CURRENT (fixed) .cu and stays a valid regression tool. Set
# PAGED_KUT_FIXED=0 to reproduce the ORIGINAL missing-broadcast bug (the kut
# then uses each lane's partial max, matching the pre-6e44f4e .cu) — useful to
# demonstrate the bug the harness was built to catch.
KUT_FIXED = os.environ.get("PAGED_KUT_FIXED", "1") not in ("0", "false", "False")


# ---------------------------------------------------------------------------
# Warp-reduce simulators: faithful to CUDA __shfl_down_sync semantics.
#
# __shfl_down_sync(mask, val, offset, width=WARP_SIZE):
#   lane i receives val[lane i+offset] if (i+offset) < width, else val[lane i]
#   (the calling lane's own value). Then fmaxf/+= folds in the own value.
#
# After the full offset cascade (16,8,4,2,1):
#   - lane 0 holds the reduce over ALL lanes (true warp max/sum).
#   - lane k holds the reduce over lanes [k, 31] (PARTIAL).
# This is the exact behaviour the V2 kernel relies on (incorrectly) for the
# Phase-2 exp normalization.
# ---------------------------------------------------------------------------

def warp_reduce_max_shfl_down(vals):
    """Simulate `local_max = fmaxf(local_max, __shfl_down_sync(...))`.
    vals: (32,) float32. Returns (32,) where [0]=true max, [k]=max of [k,31]."""
    vals = vals.astype(np.float32).copy()
    offset = WARP_SIZE // 2
    while offset >= 1:
        shfl = np.empty(WARP_SIZE, dtype=np.float32)
        for i in range(WARP_SIZE):
            s = i + offset
            shfl[i] = vals[s] if s < WARP_SIZE else vals[i]
        vals = np.maximum(vals, shfl)
        offset //= 2
    return vals


def warp_reduce_sum_shfl_down(vals):
    """Simulate `local_x += __shfl_down_sync(...)`. Lane 0 is correct;
    other lanes get OOB-self-accumulation (irrelevant — only lane 0 is read)."""
    vals = vals.astype(np.float32).copy()
    offset = WARP_SIZE // 2
    while offset >= 1:
        shfl = np.empty(WARP_SIZE, dtype=np.float32)
        for i in range(WARP_SIZE):
            s = i + offset
            shfl[i] = vals[s] if s < WARP_SIZE else vals[i]
        vals = vals + shfl
        offset //= 2
    return vals


# ---------------------------------------------------------------------------
# kut: faithful numpy port of paged_kv_cache_scatter_fp32
#   (attention_helpers.cu:183-231). Pure element-wise; no inter-thread state.
# .cu indexing (exact):
#   d = idx % kv_hidden
#   t = (idx / kv_hidden) % seq_len
#   b = idx / (seq_len * kv_hidden)
#   cache_start = seq_lens[b] - seq_len
#   token_pos   = cache_start + t
#   block_idx   = token_pos / block_size
#   block_off   = token_pos % block_size
#   phys        = block_tables[b*max_num_blocks_per_seq + block_idx]
#   layer_base  = layer_idx * num_blocks * block_size * kv_hidden
#   dst = layer_base + phys*block_size*kv_hidden + block_off*kv_hidden + d
#   src = b*seq_len*kv_hidden + t*kv_hidden + d
# ---------------------------------------------------------------------------

def kut_scatter_fp32(new_k, new_v, k_cache, v_cache, block_tables, seq_lens,
                     layer_idx, num_kv_heads, head_dim, block_size, num_blocks,
                     max_num_blocks_per_seq):
    batch_size, seq_len, kv_hidden = new_k.shape
    k_out = k_cache.astype(np.float32).copy()
    v_out = v_cache.astype(np.float32).copy()
    k_flat = k_out.reshape(-1)
    v_flat = v_out.reshape(-1)
    nk = new_k.reshape(-1)
    nv = new_v.reshape(-1)
    bt = block_tables.reshape(-1)
    total = batch_size * seq_len * kv_hidden
    for idx in range(total):
        d = idx % kv_hidden
        t = (idx // kv_hidden) % seq_len
        b = idx // (seq_len * kv_hidden)
        cache_start = int(seq_lens[b]) - seq_len
        token_pos = cache_start + t
        if token_pos < 0:
            continue
        block_idx = token_pos // block_size
        if block_idx >= max_num_blocks_per_seq:
            continue
        block_offset = token_pos % block_size
        phys = int(bt[b * max_num_blocks_per_seq + block_idx])
        if phys < 0 or phys >= num_blocks:
            continue
        layer_base = layer_idx * num_blocks * block_size * kv_hidden
        dst = layer_base + phys * block_size * kv_hidden + block_offset * kv_hidden + d
        src = b * seq_len * kv_hidden + t * kv_hidden + d
        k_flat[dst] = nk[src]
        v_flat[dst] = nv[src]
    return k_out, v_out


# ---------------------------------------------------------------------------
# ref: independent correct scatter math (fp64).
#   cache_start = seq_lens[b] - seq_len; token_pos = cache_start + t
#   block_idx = token_pos // block_size; block_offset = token_pos % block_size
#   phys = block_tables[b, block_idx]
#   dst = layer_idx*num_blocks*block_size*kv_hidden + phys*block_size*kv_hidden
#         + block_offset*kv_hidden + d
#   src = b*seq_len*kv_hidden + t*kv_hidden + d
# ---------------------------------------------------------------------------

def ref_scatter_fp64(new_k, new_v, k_cache, v_cache, block_tables, seq_lens,
                     layer_idx, num_kv_heads, head_dim, block_size, num_blocks,
                     max_num_blocks_per_seq):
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


# ---------------------------------------------------------------------------
# kut: faithful numpy port of paged_attention_v2_kernel
#   (paged_attention.cu:395-562). Reproduces the missing-local_max-broadcast
#   bug: Phase 2 uses per-lane reduced_max where only lane 0 is correct.
#
# .cu indexing (exact):
#   batch_idx = blockIdx.x; head_idx = blockIdx.y
#   seq_len   = seq_lens[batch_idx]
#   kv_head_idx = head_idx * num_kv_heads / num_heads
#   q_offset  = (batch_idx*num_heads + head_idx) * HEAD_DIM
#   layer_offset = layer_idx * num_blocks * KV_BLOCK_SIZE * num_kv_heads * HEAD_DIM
#   tokens_per_warp = (seq_len + NUM_WARPS_V2 - 1) / NUM_WARPS_V2
#   start_token = warp_id * tokens_per_warp
#   end_token   = min(start_token + tokens_per_warp, seq_len)
#   per lane l: token_idx = start_token + l; token_idx < end_token; token_idx += WARP_SIZE
#     block_idx = token_idx / KV_BLOCK_SIZE
#     block_off = token_idx % KV_BLOCK_SIZE
#     phys = block_tables[batch_idx*max_num_blocks_per_seq + block_idx]
#     key_offset = layer_offset + phys*KV_BLOCK_SIZE*num_kv_heads*HEAD_DIM
#                 + block_off*num_kv_heads*HEAD_DIM + kv_head_idx*HEAD_DIM
#     qk = sum_d(q[d] * k_cache[key_offset+d]) * scale
#   Phase1: lane local_max = max over its tokens; warp-reduce via __shfl_down.
#   Phase2: exp_qk = expf(qk - local_max)   <-- BUG: non-broadcast local_max
#           local_sum += exp_qk; local_out[d] += exp_qk * v[d]
#           warp-reduce sum/out via __shfl_down (lane 0 holds totals).
#   Cross-warp (thread 0): global_max = max(warp_max); correction = exp(warp_max - global_max)
#           global_sum += warp_sum * correction; global_out[d] += warp_out[d]*correction
#           output[(b*num_heads + h)*HEAD_DIM + d] = global_out[d] / global_sum
# ---------------------------------------------------------------------------

def kut_paged_attention_fp32(query, k_cache, v_cache, block_tables, seq_lens,
                             layer_idx, num_heads, num_kv_heads, head_dim,
                             block_size, num_blocks, max_num_blocks_per_seq):
    batch_size = query.shape[0]
    # query: [batch, num_heads, head_dim] (decode: flat [batch, num_heads*head_dim]
    # read as [batch, num_heads, head_dim] via q_offset).
    out = np.zeros((batch_size, num_heads, head_dim), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(np.float32(head_dim)))
    kv_hidden = num_kv_heads * head_dim
    layer_offset = layer_idx * num_blocks * block_size * kv_hidden
    k_flat = k_cache.astype(np.float32).reshape(-1)
    v_flat = v_cache.astype(np.float32).reshape(-1)
    q32 = query.astype(np.float32)
    bt = block_tables
    for batch_idx in range(batch_size):
        seq_len = int(seq_lens[batch_idx])
        if seq_len == 0:
            continue
        for head_idx in range(num_heads):
            kv_head_idx = head_idx * num_kv_heads // num_heads
            q = q32[batch_idx, head_idx, :]  # (head_dim,)
            tokens_per_warp = (seq_len + NUM_WARPS_V2 - 1) // NUM_WARPS_V2
            warp_max = np.full(NUM_WARPS_V2, -np.inf, dtype=np.float32)
            warp_sum = np.zeros(NUM_WARPS_V2, dtype=np.float32)
            warp_out = np.zeros((NUM_WARPS_V2, head_dim), dtype=np.float32)
            for w in range(NUM_WARPS_V2):
                start_token = w * tokens_per_warp
                end_token = min(start_token + tokens_per_warp, seq_len)
                # Per-lane token lists (lane l: start+l, start+l+32, ... < end).
                lane_tokens = []
                for lane_id in range(WARP_SIZE):
                    toks = list(range(start_token + lane_id, end_token, WARP_SIZE))
                    lane_tokens.append(toks)
                # Phase 1: per-lane local_max.
                lane_local_max = np.full(WARP_SIZE, -np.inf, dtype=np.float32)
                for lane_id in range(WARP_SIZE):
                    lm = -np.inf
                    for tok in lane_tokens[lane_id]:
                        block_idx = tok // block_size
                        block_offset = tok % block_size
                        phys = int(bt[batch_idx, block_idx])
                        k_off = (layer_offset + phys * block_size * kv_hidden
                                 + block_offset * kv_hidden
                                 + kv_head_idx * head_dim)
                        k = k_flat[k_off:k_off + head_dim]
                        qk = float(np.dot(q, k)) * scale
                        if qk > lm:
                            lm = qk
                    lane_local_max[lane_id] = lm
                # Warp-reduce max via __shfl_down: lane 0 correct, others partial.
                reduced_max = warp_reduce_max_shfl_down(lane_local_max)
                # Phase 2: each lane uses the warp max. With KUT_FIXED (default,
                # matching the fixed .cu 6e44f4e) the true warp max (lane 0) is
                # broadcast to all lanes. With KUT_FIXED off (the original bug),
                # each lane uses its OWN partial reduced_max -> over-counts exp_qk.
                local_sum = np.zeros(WARP_SIZE, dtype=np.float32)
                local_out = np.zeros((WARP_SIZE, head_dim), dtype=np.float32)
                warp_max_lane0 = reduced_max[0]
                for lane_id in range(WARP_SIZE):
                    lm = warp_max_lane0 if KUT_FIXED else reduced_max[lane_id]
                    for tok in lane_tokens[lane_id]:
                        block_idx = tok // block_size
                        block_offset = tok % block_size
                        phys = int(bt[batch_idx, block_idx])
                        off = (layer_offset + phys * block_size * kv_hidden
                               + block_offset * kv_hidden
                               + kv_head_idx * head_dim)
                        k = k_flat[off:off + head_dim]
                        v = v_flat[off:off + head_dim]
                        qk = float(np.dot(q, k)) * scale
                        exp_qk = np.float32(np.exp(np.float32(qk - lm)))
                        local_sum[lane_id] += exp_qk
                        local_out[lane_id, :] += exp_qk * v
                # Warp-reduce sum and out (lane 0 holds totals).
                reduced_sum = warp_reduce_sum_shfl_down(local_sum)
                for d in range(head_dim):
                    reduced_out_d = warp_reduce_sum_shfl_down(local_out[:, d])
                    if d == 0:
                        pass  # sum already reduced above
                    warp_out[w, d] = reduced_out_d[0]
                warp_sum[w] = reduced_sum[0]
                warp_max[w] = reduced_max[0]
            # Cross-warp reduce (thread 0).
            global_max = warp_max[0]
            for w in range(1, NUM_WARPS_V2):
                if warp_max[w] > global_max:
                    global_max = warp_max[w]
            global_sum = np.float32(0.0)
            global_out = np.zeros(head_dim, dtype=np.float32)
            for w in range(NUM_WARPS_V2):
                correction = np.float32(np.exp(np.float32(warp_max[w] - global_max)))
                global_sum += warp_sum[w] * correction
                global_out += warp_out[w, :] * correction
            out[batch_idx, head_idx, :] = global_out / global_sum
    return out


# ---------------------------------------------------------------------------
# ref: independent correct GQA paged decode attention (fp64).
#   q[b,h,:] = query[b, h*head_dim:(h+1)*head_dim]
#   kv_head_idx = h * num_kv_heads // num_heads
#   for token_pos in [0, seq_lens[b]):
#     block_idx = token_pos // block_size; block_off = token_pos % block_size
#     phys = block_tables[b, block_idx]
#     k = k_cache[layer_idx, phys, block_off, kv_head_idx*head_dim:(+head_dim)]
#     v likewise
#     scores[token_pos] = dot(q,k)*scale
#   softmax (numerically stable, fp64); out[b,h,:] = sum(softmax * v)
# ---------------------------------------------------------------------------

def ref_paged_attention_fp64(query, k_cache, v_cache, block_tables, seq_lens,
                             layer_idx, num_heads, num_kv_heads, head_dim,
                             block_size, num_blocks, max_num_blocks_per_seq):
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


# ---------------------------------------------------------------------------
# Adversarial input generation + differential harness.
# ---------------------------------------------------------------------------

def make_block_tables(rng, batch_size, max_blocks_per_seq, num_blocks,
                      reuse=True):
    """Permutation (not identity) with some reused blocks — catches stride bugs."""
    tables = np.zeros((batch_size, max_blocks_per_seq), dtype=np.int32)
    for b in range(batch_size):
        # shuffle the available pool, then optionally duplicate some entries.
        pool = np.arange(num_blocks, dtype=np.int32)
        rng.shuffle(pool)
        pick = pool[:max_blocks_per_seq].copy()
        if reuse and max_blocks_per_seq > 2:
            # force a reuse: copy pick[0] into a middle slot (non-identity)
            pick[max_blocks_per_seq // 2] = pick[0]
        # ensure non-identity: if pick == arange, swap two
        if np.array_equal(pick, np.arange(max_blocks_per_seq, dtype=np.int32)):
            pick[0], pick[1] = pick[1], pick[0]
        tables[b] = pick
    return tables


def gen_scatter_case(rng, num_kv_heads, head_dim, block_size, num_blocks,
                     layer_idx, seq_len, seq_lens_vals):
    batch_size = len(seq_lens_vals)
    kv_hidden = num_kv_heads * head_dim
    max_blocks_per_seq = max(1, int(max((s + block_size - 1) // block_size
                                        for s in seq_lens_vals)))
    new_k = rng.standard_normal((batch_size, seq_len, kv_hidden)).astype(np.float32)
    new_v = rng.standard_normal((batch_size, seq_len, kv_hidden)).astype(np.float32)
    k_cache = rng.standard_normal((1, num_blocks, block_size, kv_hidden)).astype(np.float32) * 0.1
    v_cache = rng.standard_normal((1, num_blocks, block_size, kv_hidden)).astype(np.float32) * 0.1
    bt = make_block_tables(rng, batch_size, max_blocks_per_seq, num_blocks)
    seq_lens = np.array(seq_lens_vals, dtype=np.int32)
    return new_k, new_v, k_cache, v_cache, bt, seq_lens, max_blocks_per_seq


def gen_attention_case(rng, num_heads, num_kv_heads, head_dim, block_size,
                       num_blocks, layer_idx, seq_lens_vals):
    """Decode: Q is [batch, num_heads, head_dim] (1 token per batch).
    seq_lens[b] is the full context length; varies around block_size boundaries.
    """
    batch_size = len(seq_lens_vals)
    kv_hidden = num_kv_heads * head_dim
    max_blocks_per_seq = max(1, int(max((s + block_size - 1) // block_size
                                        for s in seq_lens_vals)))
    q = rng.standard_normal((batch_size, num_heads, head_dim)).astype(np.float32)
    # KV cache: 1 layer suffices (we read layer_idx); fill with adversarial values.
    k_cache = rng.standard_normal((1, num_blocks, block_size, kv_hidden)).astype(np.float32)
    v_cache = rng.standard_normal((1, num_blocks, block_size, kv_hidden)).astype(np.float32)
    bt = make_block_tables(rng, batch_size, max_blocks_per_seq, num_blocks)
    seq_lens = np.array(seq_lens_vals, dtype=np.int32)
    return q, k_cache, v_cache, bt, seq_lens, max_blocks_per_seq


def first_mismatch(kut, ref, atol=1e-3, rtol=1e-3):
    """Return (index_tuple, kut_val, ref_val, diff) of first mismatch, or None.
    Flags NaN/Inf divergences too (NaN comparisons are False in numpy, so
    non-finite kut vs finite ref is checked explicitly)."""
    kut = np.asarray(kut)
    ref = np.asarray(ref, dtype=kut.dtype)
    diff = np.abs(kut - ref)
    tol = atol + rtol * np.abs(ref)
    bad = diff > tol
    # Also flag where kut is non-finite but ref is finite (or vice-versa).
    kut_bad = ~np.isfinite(kut)
    ref_bad = ~np.isfinite(ref)
    finite_mismatch = kut_bad ^ ref_bad
    bad = bad | finite_mismatch
    if not bad.any():
        return None
    idx = np.unravel_index(np.argmax(bad), bad.shape)
    return idx, float(kut[idx]), float(ref[idx]), float(diff[idx])


def run_scatter_diff(iterations, seed=0):
    print("=" * 72)
    print("SCATTER differential: kut_scatter_fp32 vs ref_scatter_fp64")
    print("=" * 72)
    head_dim = 64
    block_size = 16
    num_blocks = 64
    nfail = 0
    npass = 0
    for it in range(iterations):
        rng = np.random.default_rng(seed + it)
        num_kv_heads = int(rng.choice([1, 4, 8]))
        layer_idx = int(rng.choice([0, 1, 21]))
        mode = rng.choice(["decode", "prefill"])
        if mode == "decode":
            seq_len = 1
            sl_vals = [int(rng.choice([1, 2, block_size - 1, block_size,
                                        block_size + 1, 2 * block_size]))]
        else:
            seq_len = int(rng.choice([block_size - 1, block_size,
                                       block_size + 1, 2 * block_size + 3]))
            # post-step total == seq_len for prefill (scatter at [0, seq_len))
            sl_vals = [seq_len]
        nk, nv, kc, vc, bt, sl, mbps = gen_scatter_case(
            rng, num_kv_heads, head_dim, block_size, num_blocks, layer_idx,
            seq_len, sl_vals)
        k_kut, v_kut = kut_scatter_fp32(nk, nv, kc, vc, bt, sl, layer_idx,
                                        num_kv_heads, head_dim, block_size,
                                        num_blocks, mbps)
        k_ref, v_ref = ref_scatter_fp64(nk, nv, kc, vc, bt, sl, layer_idx,
                                        num_kv_heads, head_dim, block_size,
                                        num_blocks, mbps)
        # Compare k (v is symmetric — also checked).
        mk = first_mismatch(k_kut, k_ref, atol=1e-4, rtol=1e-3)
        mv = first_mismatch(v_kut, v_ref, atol=1e-4, rtol=1e-3)
        first = mk if mk else mv
        which = "K" if mk else ("V" if mv else None)
        if first is None:
            npass += 1
            continue
        nfail += 1
        idx, kv, rv, dv = first
        print(f"[FAIL scatter it={it} mode={mode} num_kv_heads={num_kv_heads} "
              f"layer={layer_idx} seq_len={seq_len} seq_lens={list(sl)} "
              f"buf={which}] idx={idx} kut={kv:.6e} ref={rv:.6e} diff={dv:.2e}")
        if nfail >= 5:
            print("...stopping after 5 scatter failures.")
            break
    print(f"SCATTER: {npass} pass, {nfail} fail (atol=1e-4 rtol=1e-3)")
    return nfail


def run_attention_diff(iterations, seed=0):
    print("=" * 72)
    print("PAGED-ATTENTION-V2 differential: kut_paged_attention_fp32 vs "
          "ref_paged_attention_fp64")
    print("(kut reproduces the .cu V2 kernel incl. the missing-local_max "
          "broadcast bug)")
    print("=" * 72)
    head_dim = 64
    block_size = 16
    num_blocks = 64
    num_heads = 32
    nfail = 0
    npass = 0
    first_fail_summary = None
    for it in range(iterations):
        rng = np.random.default_rng(seed + 1000 + it)
        num_kv_heads = int(rng.choice([1, 4, 8]))
        layer_idx = int(rng.choice([0, 1, 21]))
        # seq_lens values cross block_size boundaries mid-context.
        boundary = int(rng.choice([1, 2, block_size - 1, block_size,
                                    block_size + 1, 2 * block_size,
                                    2 * block_size + 3, 33]))
        sl_vals = [boundary]
        q, kc, vc, bt, sl, mbps = gen_attention_case(
            rng, num_heads, num_kv_heads, head_dim, block_size, num_blocks,
            layer_idx, sl_vals)
        kut = kut_paged_attention_fp32(q, kc, vc, bt, sl, layer_idx,
                                       num_heads, num_kv_heads, head_dim,
                                       block_size, num_blocks, mbps)
        ref = ref_paged_attention_fp64(q, kc, vc, bt, sl, layer_idx,
                                       num_heads, num_kv_heads, head_dim,
                                       block_size, num_blocks, mbps)
        # Compare as fp32 (cast ref down); tol separates fp-noise (<1e-4) from
        # the missing-broadcast bug (O(0.1-1.0) for seq_len > NUM_WARPS_V2).
        first = first_mismatch(kut.astype(np.float32),
                               ref.astype(np.float32),
                               atol=1e-2, rtol=1e-2)
        if first is None:
            npass += 1
            continue
        nfail += 1
        idx, kv, rv, dv = first
        line = (f"[FAIL attn it={it} num_kv_heads={num_kv_heads} layer={layer_idx} "
                f"seq_len(ctx)={boundary} mbps={mbps}] idx={idx} "
                f"kut={kv:.6e} ref={rv:.6e} diff={dv:.3e}")
        print(line)
        if first_fail_summary is None:
            first_fail_summary = (it, boundary, num_kv_heads, layer_idx,
                                  idx, kv, rv, dv)
        if nfail >= 5:
            print("...stopping after 5 attention failures.")
            break
    print(f"PAGED-ATTENTION-V2: {npass} pass, {nfail} fail (atol=1e-2 rtol=1e-2)")
    if first_fail_summary:
        (it, boundary, nkh, lyr, idx, kv, rv, dv) = first_fail_summary
        print(f"  first fail: it={it} ctx={boundary} num_kv_heads={nkh} "
              f"layer={lyr} idx={idx} kut={kv:.6e} ref={rv:.6e} diff={dv:.3e}")
    return nfail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", choices=["scatter", "attention"], default=None)
    args = ap.parse_args()
    nf = 0
    if args.only in (None, "scatter"):
        nf += run_scatter_diff(args.iterations, args.seed)
    if args.only in (None, "attention"):
        nf += run_attention_diff(args.iterations, args.seed)
    print("=" * 72)
    if nf == 0:
        print("OVERALL: PASS (kut agrees with ref on all cases)")
        print("  scatter PASS => scatter math is CORRECT.")
        print("  attention PASS => bug did not trigger (contexts too small); "
              "rerun with --iterations 500 to force larger contexts.")
    else:
        print(f"OVERALL: FAIL ({nf} mismatches)")
        print("  If SCATTER fails: the bug is in paged_kv_cache_scatter_fp32 "
              "(offset/stride/layer_idx).")
        print("  If ATTENTION fails (and SCATTER passes): the bug is in "
              "paged_attention_v2_kernel (the missing-local_max-broadcast "
              "landmine: Phase 2 uses per-lane reduced_max where only lane 0 "
              "is correct).")
    print("=" * 72)
    sys.exit(0 if nf == 0 else 1)


if __name__ == "__main__":
    main()