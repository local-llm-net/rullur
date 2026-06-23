#!/usr/bin/env python3
"""Launch the paged-KV A/B token-identity probe (Task #24) on a vast.ai 4090.

One instance, same model weights + GPU. The onstart starts the rullur server
with RULLUR_PAGED_KV=1 (4D `PagedAttentionV2` + block tables + scatter kernel),
probes fixed greedy prompts (full text captured); restarts it with the flag
unset (the verified `FlashAttention` over the flat `CudaKVCache` path); probes
again; diffs per-prompt.

Expected divergence profile:
- PREFILL is byte-identical — both paths run the SAME causal flash kernel
  (`launch_flattened_attention_gqa_fp32`) over the transient post-RoPE K /
  post-proj V. The paged path's scatter into the 4D cache is a side effect the
  flash read does not touch, so prefill logits are bit-for-bit the same.
- DECODE may show FP-noise — the paged path's decode runs a DIFFERENT kernel
  (`paged_attention_v2_kernel`, warp-split online softmax over the 4D cache)
  vs the control's `launch_flattened_attention_decode_gqa_fp32` over the flat
  cache. The math is identical (same K/V data, same Q, same scale), but the FP
  accumulation order differs, so a near-tie argmax can flip on some decode
  steps — the same "correct but not byte-identical" class as the QKV/MLP fuses.

Verdict gate (same 3-way logic as the fuse A/Bs):
- PASS                  — all prompts byte-identical (decode kernels happened to
                          accumulate identically on these prompts).
- AMBIG_fpnoise_shared_  — some prompts diverge, but every divergence shares a
  prefix                  non-empty common prefix with the control (decode
                          near-tie flip after matching prefix tokens). Acceptable
                          for an env-gated experiment.
- FAIL_wiring_suspected — any diverge-from-char-0. The first generated token
                          differing means the prefill logits diverged → a real
                          wiring bug (block-table mapping / GQA stride /
                          layer_idx / scatter offset), since prefill reuses the
                          same flash kernel and must be byte-identical.

This is a thin wrapper over `run_fused_qkv_ab.py` — that driver + onstart are
already `FUSE_FLAG`/`FUSE_TAG` parameterized (the MLP gate_up fuse reused the
same path with `--fuse-flag RULLUR_FUSED_MLP --tag fusedmlp-ab`). The probe
(`verify_fused_qkv_ab.py`) is generic (greedy prompts → captured text); it is
reused unchanged. The only paged-specific knob is the flag name.

Env (source /home/dipankar/.vast_env.sh first): B2_APPLICATION_KEY_ID,
B2_APPLICATION_KEY, B2_BUCKET (rullur-bench), VAST_AI_API_KEY.

Example:
  python3 scripts/run_paged_kv_ab.py --run-id 20260623-0430-tl-pagedkv-ab
"""
from __future__ import annotations
import os, runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Inject the paged-KV defaults before delegating to the generalized fused A/B
# driver. An operator can still override any of these on the command line.
sys.argv = [sys.argv[0]] + [
    "--fuse-flag", "RULLUR_PAGED_KV",
    "--tag", "pagedkv-ab",
] + sys.argv[1:]

# Delegate to the fused driver's main() — it owns the vast.ai offer-search +
# create + poll + destroy lifecycle and pulls the same parameterized onstart.
runpy.run_path(str(HERE / "run_fused_qkv_ab.py"), run_name="__main__")