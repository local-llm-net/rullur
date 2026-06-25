---
run_id: 20260625-1558-qwen25-serve-verify
date: 2026-06-25
engine: rullur
model: Qwen/Qwen2.5-0.5B
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: vast-qwen25-verify
commands:
  - "scripts/build_snapshot.py --phases patch --models 'Qwen/Qwen2.5-0.5B' --engines rullur"
  - "scripts/run_cell.py --cell-id vast-qwen25-verify --hf-name Qwen/Qwen2.5-0.5B --tier 4090 --engines rullur"
status: partial
cost_usd: 0.054
commits: [428ac99, b849e26]
finding_refs: [QWEN_SERVING_BLOCKERS.md]
tags: [qwen, parity, serving, bias, tied-lm-head, chat-template, correctness]
---

# 20260625-1558-qwen25-serve-verify

## What was run

First GPU verify of the Qwen2.5-0.5B serving fix (`428ac99` — 3 load/serve
blockers: q/k/v bias loading via checkpoint probe, `BiasAdd` emission in the
decomposer, tied `lm_head`). Snapshot build of `428ac99` (multi-arch CUDA
fatbin) on an RTX 3060, then a verify cell on an RTX 4090: `rullur serve` +
synthetic + sharegpt bench + the correctness eval (humaneval/gsm8k/mmlu).
Qwen2.5-0.5B model uploaded to B2 directly from the local fixture (not in B2
before). First snapshot host had bad B2 egress (destroyed, relaunched with
`--skip-offers`).

## Results

**Load + serve: PASS.**

| Signal | Result |
|---|---|
| Weight load | **290/290 tensors loaded** ("Successfully loaded all 290 weights") — tied lm_head + bias count match works |
| Graph | 411 ops, 726 tensors (the 72 `BiasAdd` ops present) |
| vocab_size | graph 151936 vs tokenizer 151665 → uses graph value (Phi-3-style gap, handled) |
| Inferred config | 24 layers, 14 heads, 2 kv_heads, head_dim=64, hidden=896 ✓ |
| synthetic | **5/5 ok, 0 errors**, TTFT p50 75.5 ms, TPOT p50 12.6 ms, 63.9 tok/s |
| sharegpt | **6/6 ok, 0 errors**, TTFT p50 63.5 ms, TPOT p50 10.3 ms |
| out-of-slots / reshape / RequestId-not-found | **0 / 0 / 0** |

**Correctness: FAIL (garbage output).** The correctness eval scored **0/8**
(humaneval 0/2, gsm8k 0/3, mmlu 0/3). HumanEval output echoed the prompt then
degenerated into `numel LTR numel LTR ...` repetition; gsm8k/mmlu returned
`null` answers.

**Root cause (found post-cell, NOT a forward bug yet proven):** the server log
shows `WARN ... Could not auto-detect chat template, using LLaMA-2 format as
fallback` on every request. The chat-template detector
(`chat_template.rs:from_model_name`) had **no `qwen` arm** → returned `None` →
the caller wrapped every `/v1/chat/completions` request in LLaMA-2
`[INST]...[/INST]` framing. Qwen2/2.5/3 are **ChatML** (`<|im_start|>...`)
models, so LLaMA-2 framing is out-of-distribution → degenerate output. The
correctness eval (`eval_runner.py`) hits `/v1/chat/completions`, so it was
fully subject to this; the synthetic/sharegpt bench only checks
liveness/throughput (not text quality), so it passed regardless.

## Outcome / decision

- **The 3 load/serve blockers (`428ac99`) are GPU-CONFIRMED FIXED** — Qwen2.5
  loads all 290 weights (bias + tied lm_head), builds the bias-add graph, and
  serves every request with 0 errors. This is the structural milestone: Qwen is
  no longer "blocked at the loader."
- **A 4th, distinct blocker surfaced: the chat template.** Fixed by `b849e26`
  (`qwen` → ChatML in `from_model_name` + test).
- **Correctness is NOT yet verified.** The chat-template fix is the leading
  hypothesis for the garbage, but a chat-template mismatch producing output
  *that* degenerate is not certain — a forward-numerics bug (BiasAdd / RoPE /
  decode) cannot be ruled out from this cell, because **every quality signal we
  have used `/v1/chat/completions`** (chat-template-formatted). To disambiguate
  decisively, `b849e26` also adds `scripts/probe_raw_greedy.py` (wired into
  `vast_test_payload.sh`): a raw greedy probe against `/v1/completions` (no
  chat template, `engine.generate()` direct). Coherent raw output ⇒ forward is
  correct, garbage was the template; degenerate raw output ⇒ deeper numerics
  bug.
- Cost: $0.012 (snapshot, 3060) + $0.042 (verify cell, 4090) = **$0.054**.
  Both instances self-destroyed; 0 orphans.

## Next

Re-verify cell on a snapshot of `b849e26` (chat-template fix + raw probe). Gate:
(a) raw-greedy probe output coherent (forward correct), (b) correctness eval
> 0/8 (chat path fixed). If raw is coherent but the eval is still weak, that's
a chat-template/eval-harness gap, not a model bug. If raw is *also* garbage,
open a Qwen forward-numerics finding and bisect BiasAdd/RoPE/decode. Only after
a clean re-verify does `QWEN_SERVING_BLOCKERS.md` fully close and Qwen become
the 3rd verified family.
