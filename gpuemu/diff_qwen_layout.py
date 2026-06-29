#!/usr/bin/env python3
"""Layout-faithful Qwen2.5 forward — tests D035's layout-bug hypothesis.

D034 proved rotate_half RoPE => " Paris" in a numpy oracle that reshapes Q to
[seq, n_heads, head_dim]. D035 showed the live CUDA kernel (rotate_half, proven
index-identical) still produces garbage. The hypothesis: the live forward applies
RoPE to a tensor LAYOUT the numpy oracle doesn't capture (numpy reshapes, so it's
blind to a layout bug).

This oracle runs the forward THREE ways, all using the kernel's EXACT flat-index
RoPE formula (base_idx = ((b*seq+s)*num_heads + head)*head_dim), WITHOUT reshaping
to [seq, heads, head_dim]:

  1. kernel_layout_halves   — RoPE via flat index math, rotate_half convention
  2. kernel_layout_interleaved — RoPE via flat index math, adjacent-pair convention
  3. reshape_halves (control) — the D034 oracle (reshape to [seq,heads,head_dim])

If #1 and #3 both give "Paris" but the live binary is garbage, layout is NOT the
bug → the 3rd bug is in an op the numpy model doesn't replicate (GQA flash kernel,
BiasAdd CUDA arm, decode path, etc.). If #1 diverges from #3, the flat layout
itself is the issue.

Run: uv run python diff_qwen_layout.py --model ../models/qwen2.5-0.5b
"""
import argparse
import json
import struct
import sys

import numpy as np


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32)


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype = meta["dtype"]
        beg, end = meta["data_offsets"]
        raw = data[beg:end]
        shape = meta["shape"]
        if dtype == "BF16":
            arr = _bf16_to_f32(raw).reshape(shape)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        else:
            raise ValueError(f"unhandled dtype {dtype} for {name}")
        out[name] = arr
    return out


class Cfg:
    hidden = 896
    n_layers = 24
    n_heads = 14
    n_kv_heads = 2
    head_dim = 64
    intermediate = 4864
    vocab = 151936
    rope_theta = 1_000_000.0
    rms_eps = 1e-6


def rmsnorm(x, w, eps=Cfg.rms_eps):
    var = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)).astype(x.dtype) * w


def rope_cache_halves(seq_len, head_dim, theta):
    """rotate_half cache: cos/sin [seq, head_dim] (duplicated form)."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2) / head_dim))
    t = np.arange(seq_len)
    freqs = np.outer(t, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb), np.sin(emb)


def rope_cache_pairs(seq_len, head_dim, theta):
    """interleaved cache: cos/sin [seq, head_dim/2] (one per pair)."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2) / head_dim))
    t = np.arange(seq_len)
    freqs = np.outer(t, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope_flat_halves(x_flat, cos, sin, seq, n_heads, head_dim):
    """Kernel-exact rotate_half on flat [seq, n_heads*head_dim] buffer.
    base_idx = (s*n_heads + head)*head_dim; idx0 = base+j; idx1 = base+j+half.
    cos/sin are [seq, head_dim] (duplicated). Cache index = s*half + j (half=head_dim/2).
    BUT the kernel reads cos_cache[seq_idx*half + j] — that's the [seq, head_dim/2] form,
    NOT the duplicated [seq, head_dim] form. So we use the pair cache here."""
    # Actually the kernel uses cache_idx = seq_idx * half + j, where half = rotary_dim/2.
    # cos_cache is [max_seq, rotary_dim/2]. So cos/sin are [seq, head_dim/2].
    # The kernel does rotate_half MATH but indexes cache as pairs.
    # Let's match the kernel exactly: cos_val = cos_cache[s*half + j], j in 0..half-1.
    half = head_dim // 2
    out = x_flat.copy().astype(np.float64)
    x64 = x_flat.astype(np.float64)
    for s in range(seq):
        for head in range(n_heads):
            base = (s * n_heads + head) * head_dim
            for j in range(half):
                idx0 = base + j
                idx1 = base + j + half
                c = cos[s * half + j]
                sn = sin[s * half + j]
                x0 = x64[idx0]
                x1 = x64[idx1]
                out[idx0] = x0 * c - x1 * sn
                out[idx1] = x1 * c + x0 * sn
    return out


def apply_rope_flat_interleaved(x_flat, cos_h, sin_h, seq, n_heads, head_dim):
    """Kernel-exact interleaved on flat buffer: pairs (2j, 2j+1)."""
    half = head_dim // 2
    out = x_flat.copy().astype(np.float64)
    x64 = x_flat.astype(np.float64)
    for s in range(seq):
        for head in range(n_heads):
            base = (s * n_heads + head) * head_dim
            for j in range(half):
                idx0 = base + 2 * j
                idx1 = base + 2 * j + 1
                c = cos_h[s * half + j]
                sn = sin_h[s * half + j]
                x0 = x64[idx0]
                x1 = x64[idx1]
                out[idx0] = x0 * c - x1 * sn
                out[idx1] = x0 * sn + x1 * c
    return out


def apply_rope_reshape_halves(x_flat, cos, sin, seq, n_heads, head_dim):
    """D034 oracle: reshape to [seq, heads, head_dim], rotate_half, flatten back."""
    x = x_flat.reshape(seq, n_heads, head_dim).astype(np.float64)
    d = head_dim
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2:]
    rot = np.concatenate([-x2, x1], axis=-1)
    cos_b = cos[:, None, :]
    sin_b = sin[:, None, :]
    out = x * cos_b + rot * sin_b
    return out.reshape(-1)


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def gqa_attention_flat(q_flat, k_flat, v_flat, seq, n_heads, n_kv_heads, head_dim):
    """GQA attention on flat [seq, n_heads*head_dim] buffers."""
    q = q_flat.reshape(seq, n_heads, head_dim).astype(np.float64)
    k = k_flat.reshape(seq, n_kv_heads, head_dim).astype(np.float64)
    v = v_flat.reshape(seq, n_kv_heads, head_dim).astype(np.float64)
    rep = n_heads // n_kv_heads
    out = np.zeros((seq, n_heads * head_dim), dtype=np.float64)
    scale = 1.0 / np.sqrt(head_dim)
    causal = np.triu(np.full((seq, seq), -1e30), k=1)
    for h in range(n_heads):
        kvh = h // rep
        qh = q[:, h, :]
        kh = k[:, kvh, :]
        vh = v[:, kvh, :]
        scores = (qh @ kh.T) * scale + causal
        attn = softmax(scores) @ vh
        out[:, h * head_dim:(h + 1) * head_dim] = attn
    return out


def forward(weights, tokens, cfg, *, rope_mode):
    """Qwen2 forward, flat-buffer RoPE (kernel-exact index math)."""
    g = lambda n: weights[n]
    emb = g("model.embed_tokens.weight")
    x = emb[tokens].astype(np.float64)
    seq = x.shape[0]
    hidden = cfg.hidden
    n_heads = cfg.n_heads
    n_kv = cfg.n_kv_heads
    hd = cfg.head_dim

    cos_h, sin_h = rope_cache_pairs(seq, hd, cfg.rope_theta)  # [seq, hd/2]
    cos_dup, sin_dup = rope_cache_halves(seq, hd, cfg.rope_theta)  # [seq, hd]

    if rope_mode == "flat_halves":
        rope = lambda qf, kf, nq, nk: (apply_rope_flat_halves(qf, cos_h.reshape(-1), sin_h.reshape(-1), seq, nq, hd),
                                        apply_rope_flat_halves(kf, cos_h.reshape(-1), sin_h.reshape(-1), seq, nk, hd))
    elif rope_mode == "flat_interleaved":
        rope = lambda qf, kf, nq, nk: (apply_rope_flat_interleaved(qf, cos_h.reshape(-1), sin_h.reshape(-1), seq, nq, hd),
                                        apply_rope_flat_interleaved(kf, cos_h.reshape(-1), sin_h.reshape(-1), seq, nk, hd))
    elif rope_mode == "reshape_halves":
        rope = lambda qf, kf, nq, nk: (apply_rope_reshape_halves(qf, cos_dup, sin_dup, seq, nq, hd),
                                        apply_rope_reshape_halves(kf, cos_dup, sin_dup, seq, nk, hd))
    else:
        raise ValueError(rope_mode)

    for L in range(cfg.n_layers):
        p = f"model.layers.{L}."
        h = rmsnorm(x, g(p + "input_layernorm.weight").astype(np.float64))
        q = (h @ g(p + "self_attn.q_proj.weight").astype(np.float64).T +
             g(p + "self_attn.q_proj.bias").astype(np.float64)).reshape(-1)
        k = (h @ g(p + "self_attn.k_proj.weight").astype(np.float64).T +
             g(p + "self_attn.k_proj.bias").astype(np.float64)).reshape(-1)
        v = (h @ g(p + "self_attn.v_proj.weight").astype(np.float64).T +
             g(p + "self_attn.v_proj.bias").astype(np.float64)).reshape(-1)
        q, k = rope(q, k, n_heads, n_kv)
        attn = gqa_attention_flat(q, k, v, seq, n_heads, n_kv, hd)
        attn = attn @ g(p + "self_attn.o_proj.weight").astype(np.float64).T
        x = x + attn.reshape(seq, hidden)
        h2 = rmsnorm(x, g(p + "post_attention_layernorm.weight").astype(np.float64))
        gate = h2 @ g(p + "mlp.gate_proj.weight").astype(np.float64).T
        up = h2 @ g(p + "mlp.up_proj.weight").astype(np.float64).T
        silu = gate / (1.0 + np.exp(-gate))
        mlp = (silu * up) @ g(p + "mlp.down_proj.weight").astype(np.float64).T
        x = x + mlp

    x = rmsnorm(x, g("model.norm.weight").astype(np.float64))
    logits = x @ emb.astype(np.float64).T
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    cfg = Cfg()
    weights = load_safetensors(f"{args.model}/model.safetensors")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")
        tokens = tok.encode(args.prompt).ids
    except Exception as e:
        print(f"tokenizer error: {e}", file=sys.stderr)
        return 2

    print(f"prompt={args.prompt!r}  tokens={tokens}  seq={len(tokens)}")
    print(f"cfg: heads={cfg.n_heads} kv={cfg.n_kv_heads} hd={cfg.head_dim} hidden={cfg.hidden}")
    print("=" * 72)

    for mode, desc in [("reshape_halves", "D034 oracle (reshape, rotate_half) — CONTROL"),
                       ("flat_halves", "kernel-exact flat index, rotate_half"),
                       ("flat_interleaved", "kernel-exact flat index, interleaved")]:
        seq = list(tokens)
        out_ids = []
        for _ in range(args.steps):
            logits = forward(weights, np.array(seq), cfg, rope_mode=mode)
            nxt = int(np.argmax(logits[-1]))
            out_ids.append(nxt)
            seq.append(nxt)
        dec = tok.decode(out_ids)
        print(f"\n[{mode}] {desc}")
        print(f"  greedy ids: {out_ids}")
        print(f"  decoded: {dec!r}")

    print("\n" + "=" * 72)
    print("INTERPRETATION:")
    print("  If flat_halves == reshape_halves (both 'Paris') => layout is NOT the")
    print("    3rd bug. The bug is in an op the numpy model doesn't replicate")
    print("    (FlashAttention GQA kernel, BiasAdd CUDA arm, decode path, etc).")
    print("  If flat_halves != reshape_halves => the flat layout IS the bug.")
    return 0


if __name__ == "__main__":
    sys.exit(main())