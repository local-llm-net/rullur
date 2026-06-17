---
run_id: 20260613-sm86-decode-flake
date: 2026-06-13
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-3060 (sm_86)
cell_id: 3 smoke runs (see body)
status: partial
cost_usd: 0.013
commits: []
finding_refs: [SM86_FIRST_DECODE_FLAKY.md]
tags: [sm86, cuda-graph, flake]
---

# sm_86 intermittent first-decode cudaMemcpy flood

## What was run

Three smoke runs on vast.ai RTX 3060 (sm_86) hosts with the patched `d17e613`
binary + `RULLUR_DISABLE_CUDA_GRAPH=1`. Same binary/script/model/config. (Exact
run timestamps were not recorded in the source finding; grouped here as one
entry dated to the 2026-06-13 sprint.)

## Results

| Run | vast offer | instance   | result                              | cost   |
|-----|-----------|------------|-------------------------------------|--------|
| 1   | 23137177  | 40586361   | OK -- 19 tokens generated           | $0.004 |
| 2   | 23137177  | 40587165   | first decode -> cudaMemcpy flood    | $0.006 |
| 3   | 37884244  | 40589350   | first decode -> cudaMemcpy flood    | $0.003 |

## Outcome / decision

Open (`SM86_FIRST_DECODE_FLAKY.md`). The disable-capture fix removed the
per-request crash, but an intermittent first-decode
`CUDA stream synchronization failed` remains before `set_input_ids` is reached.
Suspects: Ada-only `mma.m16n8k16.f8` variant, an sm_89 cubin JIT'd on sm_86,
cooperative-group barriers. Does not block sm_89+.

## Next

Schedule the sm_86 kernel investigation or explicitly desupport sm_86 in the
grid.