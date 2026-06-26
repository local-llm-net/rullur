---
run_id: 20260626-2129-qwen25-transb-verify
date: 2026-06-26
engine: rullur
model: Qwen/Qwen2.5-0.5B
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: vast-qwen25-transb
commands:
  - "scripts/build_snapshot.py --phases patch --models 'Qwen/Qwen2.5-0.5B microsoft/Phi-3-mini-4k-instruct' --engines rullur"
  - "scripts/run_cell.py --cell-id vast-qwen25-transb --hf-name Qwen/Qwen2.5-0.5B --tier 4090 --engines rullur"
status: partial
cost_usd: 0.043
commits: [59d1920]
finding_refs: [QWEN_FORWARD_NUMERICS.md]
tags: [qwen, correctness, trans_b, gemm-convention, raw-greedy-probe, second-bug]
---

# 20260626-2129-qwen25-transb-verify

## What was run

Verify of the GEMM `trans_b` convention fix (`59d1920`: Qwen + Phi weights
declared `[out,in]` + `trans_b:true`, matching HF + the verified LLaMA path).
Snapshot `59d1920`, then a Qwen verify cell with the raw-greedy `/v1/completions`
probe (no chat template). The Phi-3 cell was deliberately NOT launched after this
result (see Outcome).

## Results

**The `trans_b` fix took effect and PARTIALLY improved the output — but a SECOND,
independent bug remains.** The raw greedy output changed character:

| | before fix (run `20260626-1350`) | after `trans_b` fix |
|---|---|---|
| "The capital of France is" | `:numel.onResume far:numel…` | `".\n\n\n\n \';\n\n);}\n\n//}…` |
| "1, 2, 3, 4, 5," | `:numel:numelankstones…` | `++){\n\n++){\n\n++){…` |
| "2 + 2 =" | `avel:numel:numel;};…` | ` consulate consulate consulate});…` |

eval still 0/8; serves fine (synthetic 5/5, sharegpt 6/6, 0 errors).

**Interpretation — this is real, diagnostic progress:**
- The output moved from **`:numel`/gap-token garbage** (impossible high-id
  tokens 32015+ in the *padding gap*, argmax landing in unused vocab) to
  **real-but-incoherent vocabulary** (`);}`, `++){`, `consulate`). That shift
  means the **lm_head + embedding path is now numerically correct** — the
  `trans_b` fix worked where it applies. (Gap-token output was the lm_head
  reading transposed weights; it's gone.)
- But the text is still globally incoherent → a **second bug in the transformer
  body** corrupts the hidden state before the (now-correct) lm_head. The
  `trans_b` fix was necessary but not sufficient.

## Outcome / decision

- **The `trans_b` fix is confirmed correct and is a real improvement** (verified:
  the declared weight shapes now exactly match the HF safetensors header for
  every Qwen weight; the gap-token signature is gone). Keep it.
- **A second, independent forward-numerics bug remains.** Local code-reading
  this cycle ruled out the obvious structural candidates: weight layout (now
  matches HF exactly), bias tensor shapes (`[896]`/`[128]` match HF), RoPE +
  FlashAttention args (byte-identical to the verified LLaMA decomposer), and
  bias-add order (bias before RoPE for q/k; v biased before attention). The bug
  is subtler.
- **Phi-3 cell NOT launched** — it would only confirm Phi is still broken by the
  same second bug (Phi shares the body structure), wasting the 6 GB model pull.
  Hold Phi verification until the second bug is fixed.
- **Prime remaining suspects** (Qwen-specific vs the verified LLaMA path): the
  q/k/v **bias-add** (added `428ac99`, never independently GPU-verified — the
  BiasAdd CUDA arm had no prior serving exercise), or a bf16→f32 weight-
  conversion interaction. The efficient next step is the **gpuemu** GPU-less
  oracle: run one Qwen layer op-by-op vs an HF reference and bisect which op
  (q_proj → bias → RoPE → attention → o_proj → MLP → lm_head) first diverges —
  no GPU spend.
- Cost: $0.006 (snapshot) + $0.036 (Qwen cell) = **$0.043**. 0 orphans.

## Next

gpuemu single-layer bisection of the second bug (decision pending with the
user — see DECISIONS D033). Do NOT spend more GPU until the bisection localizes
the op. Qwen + Phi both gated on it.
