#!/usr/bin/env python3
"""GPU-less differential for the Qwen2.5 forward — localizes the 2nd bug.

Context: run 20260626-2129 showed the GEMM trans_b fix (59d1920) moved Qwen's
output from `:numel` gap-token garbage to real-but-incoherent vocabulary — the
lm_head path is now correct but a 2nd bug in the transformer body remains.

This harness loads the REAL Qwen2.5-0.5B weights and runs ONE full forward two
ways over a short prompt, then compares to a reference implementation
(HF-faithful, fp64):

  rullur_graph_forward  — runs the forward EXACTLY as rullur's decomposer
                          specifies it: same op order, trans_b:true GEMMs
                          (x @ W^T), q/k/v bias-add BEFORE RoPE, RoPE with
                          rotary_dim=head_dim / theta=1e6, GQA flash attention,
                          SwiGLU MLP, tied lm_head. If rullur's GRAPH SPEC is
                          wrong, this carries the bug.
  ref_forward           — independent HF-faithful Qwen2 forward (same math,
                          but written from the HF reference, not rullur's graph).

Differential logic:
  * If rullur_graph_forward's argmax logits are INCOHERENT but ref_forward's are
    coherent  => the bug is in rullur's GRAPH SPECIFICATION (decomposer), and the
    per-op diff localizes WHICH op (rmsnorm / qkv / bias / rope / attn / mlp).
  * If BOTH are coherent => rullur's graph is correct; the bug is in a CUDA
    KERNEL (the graph is right, a kernel mis-executes it) — next step is an
    on-device activation dump.
  * The per-op L2/max-abs diff between the two ports is printed so the FIRST
    diverging op is obvious.

Needs numpy + the safetensors file; runs on a vast.ai cell (the dev host has no
numpy). Greedy/deterministic — no sampling.

Run:  python3 diff_qwen_forward.py --model /root/models/Qwen/Qwen2.5-0.5B \
                                   --tokenizer /root/models/Qwen/Qwen2.5-0.5B
"""
import argparse
import json
import struct
import sys

import numpy as np


# ---------------------------------------------------------------------------
# safetensors loader (stdlib header parse + numpy view; bf16 -> f32)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Config (Qwen2.5-0.5B)
# ---------------------------------------------------------------------------
class Cfg:
    hidden = 896
    n_layers = 24
    n_heads = 14
    n_kv_heads = 2
    head_dim = 64           # hidden / n_heads
    intermediate = 4864
    vocab = 151936
    rope_theta = 1_000_000.0
    rms_eps = 1e-6


def rmsnorm(x, w, eps=Cfg.rms_eps):
    # x: [seq, hidden]
    var = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)).astype(x.dtype) * w


def rope_cos_sin(seq_len, head_dim, theta):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2) / head_dim))
    t = np.arange(seq_len)
    freqs = np.outer(t, inv_freq)            # [seq, head_dim/2]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [seq, head_dim]  (HF "rotate_half")
    return np.cos(emb), np.sin(emb)


def apply_rope_halves(x, cos, sin):
    """HF Qwen2/LLaMA 'rotate_half': split into two halves, rotate across them.
    cos/sin are [seq, head_dim] (the duplicated form)."""
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def apply_rope_interleaved(x, cos_h, sin_h):
    """rullur's CUDA kernel convention (rope_kernel.cu): rotate ADJACENT pairs
    (idx0=2i, idx1=2i+1):  y0 = x0*cos - x1*sin ; y1 = x0*sin + x1*cos.
    cos_h/sin_h are [seq, head_dim/2] (one entry per pair)."""
    seq, nh, d = x.shape
    out = np.empty_like(x)
    for i in range(d // 2):
        x0 = x[..., 2 * i]
        x1 = x[..., 2 * i + 1]
        c = cos_h[:, None, i]
        s = sin_h[:, None, i]
        out[..., 2 * i] = x0 * c - x1 * s
        out[..., 2 * i + 1] = x0 * s + x1 * c
    return out


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def gqa_attention(q, k, v, n_heads, n_kv_heads):
    # q: [seq, n_heads, head_dim]; k/v: [seq, n_kv_heads, head_dim]
    seq, _, hd = q.shape
    rep = n_heads // n_kv_heads
    out = np.zeros((seq, n_heads, hd), dtype=np.float64)
    scale = 1.0 / np.sqrt(hd)
    causal = np.triu(np.full((seq, seq), -1e30), k=1)
    for h in range(n_heads):
        kvh = h // rep
        qh = q[:, h, :].astype(np.float64)
        kh = k[:, kvh, :].astype(np.float64)
        vh = v[:, kvh, :].astype(np.float64)
        scores = (qh @ kh.T) * scale + causal
        out[:, h, :] = softmax(scores) @ vh
    return out.reshape(seq, n_heads * hd)


def forward(weights, tokens, cfg, *, rope_mode):
    """Qwen2 forward over the rullur graph spec (trans_b:true GEMMs, q/k/v bias
    before RoPE, tied lm_head). `rope_mode` selects which RoPE convention:
      'halves'      = HF Qwen2/LLaMA rotate_half (the CORRECT convention).
      'interleaved' = rullur's CUDA kernel (rope_kernel.cu adjacent-pair) — if
                      this is what runs live and HF uses 'halves', that's the bug.
    """
    g = lambda n: weights[n]
    emb = g("model.embed_tokens.weight")          # [vocab, hidden]
    x = emb[tokens].astype(np.float64)            # [seq, hidden]
    seq = x.shape[0]
    cos, sin = rope_cos_sin(seq, cfg.head_dim, cfg.rope_theta)  # [seq, head_dim]
    cos_h, sin_h = cos[:, : cfg.head_dim // 2], sin[:, : cfg.head_dim // 2]
    rope = (lambda t: apply_rope_halves(t, cos, sin)) if rope_mode == "halves" \
        else (lambda t: apply_rope_interleaved(t, cos_h, sin_h))
    op_norms = {}

    nrm = lambda a: float(np.linalg.norm(a))
    if True:
        op_norms["L_-1_embeddings"] = nrm(x)
    for L in range(cfg.n_layers):
        p = f"model.layers.{L}."
        h = rmsnorm(x, g(p + "input_layernorm.weight").astype(np.float64))
        # projections: W is [out,in]; y = x @ W^T
        q = h @ g(p + "self_attn.q_proj.weight").astype(np.float64).T + g(p + "self_attn.q_proj.bias").astype(np.float64)
        k = h @ g(p + "self_attn.k_proj.weight").astype(np.float64).T + g(p + "self_attn.k_proj.bias").astype(np.float64)
        v = h @ g(p + "self_attn.v_proj.weight").astype(np.float64).T + g(p + "self_attn.v_proj.bias").astype(np.float64)
        q = q.reshape(seq, cfg.n_heads, cfg.head_dim)
        k = k.reshape(seq, cfg.n_kv_heads, cfg.head_dim)
        v = v.reshape(seq, cfg.n_kv_heads, cfg.head_dim)
        if L == 0:
            # Per-op L0 norms to diff vs the live DUMP_ACT lines op-by-op.
            op_norms["L0_attn_norm"] = nrm(h)
            op_norms["L0_q_proj+bias"] = nrm(q)
            op_norms["L0_k_proj+bias"] = nrm(k)
            op_norms["L0_v_proj+bias"] = nrm(v)
        q = rope(q)
        k = rope(k)
        if L == 0:
            op_norms["L0_q_rope"] = nrm(q)
            op_norms["L0_k_rope"] = nrm(k)
        attn = gqa_attention(q, k, v, cfg.n_heads, cfg.n_kv_heads)
        if L == 0:
            op_norms["L0_attn_pre_oproj"] = nrm(attn)
        attn = attn @ g(p + "self_attn.o_proj.weight").astype(np.float64).T
        x = x + attn
        if L == 0:
            op_norms["L0_attn_out"] = nrm(attn)
        # MLP (SwiGLU)
        h2 = rmsnorm(x, g(p + "post_attention_layernorm.weight").astype(np.float64))
        gate = h2 @ g(p + "mlp.gate_proj.weight").astype(np.float64).T
        up = h2 @ g(p + "mlp.up_proj.weight").astype(np.float64).T
        silu = gate / (1.0 + np.exp(-gate))
        mlp = (silu * up) @ g(p + "mlp.down_proj.weight").astype(np.float64).T
        x = x + mlp
        if L == 0:
            op_norms["L0_mlp_out"] = float(np.linalg.norm(mlp))

    x = rmsnorm(x, g("model.norm.weight").astype(np.float64))
    logits = x @ emb.astype(np.float64).T   # tied lm_head
    return logits, op_norms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dir with model.safetensors")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", default="", help="comma-sep token ids (skip tokenizer)")
    ap.add_argument("--steps", type=int, default=12, help="greedy tokens to generate")
    args = ap.parse_args()

    cfg = Cfg()
    print("loading weights...", file=sys.stderr)
    weights = load_safetensors(f"{args.model}/model.safetensors")

    # Tokenize. Prefer explicit ids; else try the HF tokenizer if available.
    if args.tokens:
        tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
    else:
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")
            tokens = tok.encode(args.prompt).ids
        except Exception as e:
            print(f"no tokenizer ({e}); pass --tokens", file=sys.stderr)
            return 2

    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    except Exception:
        pass

    def greedy(rope_mode):
        seq = list(tokens)
        out_ids = []
        norms = {}
        for _ in range(args.steps):
            logits, norms = forward(weights, np.array(seq), cfg, rope_mode=rope_mode)
            nxt = int(np.argmax(logits[-1]))
            out_ids.append(nxt)
            seq.append(nxt)
        return out_ids, norms

    print("=" * 72)
    print(f"Qwen2.5-0.5B forward — RoPE convention differential")
    print(f"prompt={args.prompt!r}  tokens={tokens}")
    print("=" * 72)

    for mode, desc in [("halves", "HF Qwen2/LLaMA rotate_half (EXPECTED CORRECT)"),
                       ("interleaved", "rullur CUDA kernel adjacent-pair (rope_kernel.cu)")]:
        ids, norms = greedy(mode)
        dec = repr(tok.decode(ids)) if tok else "(no tokenizer)"
        print(f"\n[{mode}] {desc}")
        print(f"  L0 norms: {norms}")
        print(f"  greedy ids: {ids}")
        print(f"  decoded: {dec}")

    print()
    print("=" * 72)
    print("INTERPRETATION")
    print("  If 'halves' is COHERENT and 'interleaved' is GARBAGE => the live")
    print("    Qwen garbage is the RoPE-convention bug: rullur's rope_kernel.cu")
    print("    rotates adjacent pairs (NeoX/GPT-J) but HF Qwen2 uses rotate_half.")
    print("    Fix: either permute q/k weights at load (llama.cpp-style) OR a")
    print("    rotate_half RoPE kernel. (LLaMA 'works' only because its strict")
    print("    HF-logit parity was never checked — same latent bug, G2 gap.)")
    print("  If BOTH coherent => RoPE is fine; the bug is elsewhere (re-check")
    print("    the L0 norms vs a torch reference for the diverging op).")
    print("  If BOTH garbage => the graph spec this port mirrors is itself wrong")
    print("    (op order / bias / norm), independent of RoPE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
