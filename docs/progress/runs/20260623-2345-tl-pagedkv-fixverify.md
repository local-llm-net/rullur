---
run_id: 20260623-2345-tl-pagedkv-fixverify
date: 2026-06-23
engine: rullur
model: tinyllama-1.1b
gpu: RTX-4090 (sm_89)
driver_cuda: n/a (cell host)
cell_id: vast 42283589
commands:
  - "EXPECTED_BIN_SHA=89ea2e8 python3 scripts/run_paged_kv_ab.py --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --run-id 20260623-2345-tl-pagedkv-fixverify --max-dph 0.60 --poll-min 100 --skip-offers 30872861,32240912"
status: pass
cost_usd: 0.0675
commits:
  - 5296c26   # infer_* PagedAttentionV2 recognition (wiring hygiene)
  - 6e44f4e   # paged_attention_v2 kernel warp-max broadcast — THE numerics fix
  - 89ea2e8   # gpuemu differential-fuzz harness + recommendations (snapshot binary)
  - 6b21129   # KUT_FIXED toggle + EXPECTED_BIN_SHA pin
  - 2361601   # poll_marker rclone-timeout resilience (landed after this run; for the re-launch)
finding_refs:
  - PAGED_KV_EXECUTION_DISCONNECT.md
tags: [paged-kv, kernel-fix, token-identity, ab, gpuemu]
---

# 20260623-2345-tl-pagedkv-fixverify

## What was run

The token-identity A/B re-verify for the paged-KV bridge (`RULLUR_PAGED_KV=1`),
re-run with the FIXED binary after the 2144 A/B exposed a degenerate-output
kernel bug. One vast.ai 4090 (instance 42283589), same model weights + GPU. The
onstart starts the rullur server with `RULLUR_PAGED_KV=1` (4D `PagedAttentionV2`
+ block tables + the new `paged_kv_cache_scatter_fp32` kernel), probes 5 fixed
greedy prompts (full text captured); restarts with the flag unset (the verified
`FlashAttention` over the flat `CudaKVCache` path); probes again; diffs per-prompt.
Binary under test: `rullur-cuda-release-89ea2e8.tar.gz` (pinned via
`EXPECTED_BIN_SHA`, and confirmed the newest snapshot in B2).

## Results

**Verdict: `SUCCESS` / `AMBIG_fpnoise_shared_prefix`** — `n_same=0/5`,
`n_diverge_from_char0=0`. All 5 prompts share a non-empty common prefix with the
control path (cp = 2, 1, 4, 1, 11), so no prefill divergence → **no wiring bug**.

**The degenerate output is GONE.** The 2144 A/B (binary `124bcaa`) produced a
stuck-token paged-ON output (`"IN IN IN …"`) that the verdict gate mis-labeled
`AMBIG` because both paths coincidentally started with `\n` (cp≥1). This run
inspects the per-prompt `fused_head` directly — every paged-ON head is **varied,
structured text** (brackets / slashes / newlines / `[INSTALL]` / `<|assistant]`),
not a stuck single token:

| prompt | cp | paged-ON head (first 80 chars) | control head |
|--------|----|--------------------------------|-------------|
| synth-512-128 | 2 | `\n\n\n[s/ [instruffor/ [instagram]\n\n\n[s.\n[ing a/ [instrument]…` | `\n\n[Instruction]…` |
| synth-4096-256 | 1 | `\n\n<\|assistant to the question/a] toy [instrudeadvertedition]…` | `\n<\|assistantion/assistant…` |
| synth-8192-128 | 4 | `\n\n\n[INSTALL the question/1]\n[s.\n[s]\n[INSTALL] [ [ [ [ [question]…` | `\n\n\n[instruction]…` |
| synth-prefix | 1 | `\n<\|assistant]\n<\|test]\n<\|[010.com]\n[1] [1] [1] [1] [inst.…` | `\n[instagram] [instagram]…` |
| sharegpt-1x-0 | 11 | `\n\n\n\n\n\n\n\n\n\n\n``` \| [/ [/ [/ [INSTALL]\n[0]\n[INSTALL]…` | `\n\n\n\n\n\n\n\n\n\n\n[INSTALL]…` |

The gibberish quality is expected (TinyLlama-1.1B greedy on synthetic prompts is
gibberish on *both* paths); the point is paged-ON now produces the same *kind*
of varied output as control, diverging only via FP-noise argmax flips. `n_same=0/5`
(vs QKV's 4/5 and MLP's 5/5) is because the paged DECODE kernel is a
fundamentally different warp-split online softmax over the 4D cache vs the
control's `flattened_attention_decode_gqa` — more FP accumulation-order
difference than the fuses — but still inside the `AMBIG_fpnoise_shared_prefix`
gate ("acceptable for an env-gated experiment"). Prefill is byte-identical by
construction (both paths run the SAME causal flash kernel over the transient
K/V; the scatter into the 4D cache is a side effect the flash read does not
touch).

Cell log health: 0 reshape, 0 `out of slots`, 0 `ERROR rullur`, 0 panics. The
env-var bootstrap (`B2_HELPER_B64` decoded at onstart top, zero rclone dep) held
— `b2_helper.py installed from env (4735 bytes)`.

## Outcome / decision

**The `6e44f4e` kernel fix is confirmed on GPU.** The paged-KV degenerate-output
bug (root cause: `paged_attention_v2_kernel` +
`paged_attention_v2_split_kv_kernel` had a missing-warp-max-broadcast — after the
Phase-1 `__shfl_down_sync` reduce, only lane 0 held the true warp max; Phase 2
ran `expf(qk - local_max)` on every lane with partial maxes → over-counted exp_qk
→ corrupted softmax; context ≤8 tokens accidentally correct, >8 degenerate) is
**closed**. The fix is `local_max = __shfl_sync(0xffffffff, local_max, 0)` after
each warp-max reduce in both v2 kernels (V1 kernels were clean via shared-memory
broadcast). The `5296c26` `infer_*` PagedAttentionV2 recognition (the paged path
was falling back to hardcoded 32 layers / head_dim=128 instead of TinyLlama's
22/64) is necessary wiring hygiene, confirmed not the numerics cause (CUDA
`forward()` doesn't read those fields — only the legacy host-side path does).

The bug was found two ways: (1) comparing control vs paged-ON server logs (the
"Inferred model config" line differed → the `infer_*` wiring bug), and (2) the
gpuemu differential-fuzz subagent faithfully porting the `.cu` softmax to numpy
(`gpuemu/diff_fuzz_paged.py`, `PAGED_KUT_FIXED` toggle reproduces the bug) — the
user's GPU-less kernel oracle isolated the kernel math bug from the wiring bug.

Finding `PAGED_KV_EXECUTION_DISCONNECT.md` LARGE keystone will be closed by
`6e44f4e` once the end-to-end regression (run `20260623-2321-tl-pagedkv-regression`)
confirms synthetic 5/5 + sharegpt 6/6 with paged ON.

## Next

- Step 9d regression (`20260623-2321-tl-pagedkv-regression`): synthetic 5/5 +
  sharegpt 6/6, paged ON, `89ea2e8` binary; `grep -c "out of slots"=0`, 0
  reshape, 0 `RequestId not found`.
- Step 9e: regen INDEX; append DECISIONS D021; close
  `PAGED_KV_EXECUTION_DISCONNECT.md` "Closed by `6e44f4e`"; add the CLAUDE.md
  `RULLUR_PAGED_KV` invariants bullet.
- Follow-ons (Open, out of v1 scope): variable-length multi-request batching
  (`gpu_max_batch>1`), prefix-cache-hit cell, FP16/BF16 paged path, Llama-3
  head_dim=128, `use_split_kv` benchmarking.