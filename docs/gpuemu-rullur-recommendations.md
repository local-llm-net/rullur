# gpuemu → rullur integration: recommendations

Context: rullur is debugging a **silently-wrong CUDA kernel** in its paged-KV
path (`RULLUR_PAGED_KV=1`, env-gated). The paged decode produces degenerate output
(token stuck on `"IN"`) while the flash-attention control path is correct; the
server log shows **zero errors** — shapes validate, but the numerics are wrong.
This is exactly the silently-wrong-kernel class `gpuemu` is built to catch, and
the integration exposed concrete gaps. This file lists recommended gpuemu
updates that would make it a first-class part of rullur's dev loop, ordered by
value for *our* bug class (LLM inference kernels with paged KV caches).

The recommendations are grounded in the actual failure we hit on run
`20260623-2144-tl-pagedkv-ab` (TinyLlama 4090, binary `124bcaa`), not
hypothetical. Each names the rullur code site that motivated it.

## What already works well (keep as-is)

- `cargo install gpuemu` is clean and the `gpuemu init --with-examples`
  scaffolding is a faithful template (`gpuemu.toml` + `scripts/ref_*.py` with
  the JSON+base64 stdin→stdout protocol). The `[[kernels]]` / `[[ops]]` config +
  `execution_mode = "script_based"` model maps cleanly onto rullur's
  `.cu`-kernel + Rust-FFI-launcher structure.
- Calibrated per-op/dtype tolerances + reproducible xorshift128+ seeds + the
  `reproduce`/`minimize`/`failures` flow are exactly right for a kernel team.

## Recommended updates (ordered by value to rullur)

### R1 — Stateful / multi-call fuzzing (highest value for paged KV)

**The paged bug is almost certainly a cross-step state bug, not a single-call
bug.** rullur's paged path is `scatter` (prefill, writes K/V into a 4D cache)
then `paged_attention` (decode, reads that 4D cache) across two `run()`
invocations sharing one persistent 4D buffer
(`crates/rullur-api/src/engine/session_model.rs` forward(), prefill branch
`launch_paged_kv_cache_scatter_fp32` + `launch_flattened_attention_gqa_fp32`,
decode branch `launch_paged_kv_cache_scatter_fp32` +
`launch_paged_attention_v2_fp32`; the 4D cache is allocated once by
`executor.allocate_buffers` and persists across steps). gpuemu today fuzzes a
single op call with fresh inputs — it would **not** catch "scatter in step N
writes the wrong block → decode in step N+1 reads garbage," because each call
is validated in isolation against a reference that assumes a correctly-filled
cache.

**Recommendation:** add a `stateful_op` / multi-call fuzzing mode where a
*sequence* of calls shares mutable state (the 4D KV buffer). The reference and
the kernel-under-test both receive the same sequence (prefill-seq_len=L,
decode, decode, ...) and the validator checks the final output AND the final
cache state. This is the vLLM/SGlang execution model — it is the natural unit
of validation for paged attention, not the single kernel call.

### R2 — Structured / sparse input generators with invariant constraints

Paged attention has **structured inputs with strong invariants** that a generic
tensor fuzzer violates, producing false-positive "crashes" that aren't bugs:

- `block_tables [batch, max_blocks_per_seq]` — physical block ids must be in
  `[0, num_blocks)`, must be distinct per sequence (or refcounted-shared), and
  the first `ceil(seq_lens[b]/block_size)` entries must be valid.
- `seq_lens [batch]` — post-step totals, `> 0`, `<= max_blocks_per_seq*block_size`.
- GQA divisibility: `num_heads % num_kv_heads == 0` (rullur guards this at
  `lib.rs:2262`; a fuzzer that ignores it generates OOB reads).

A naive RNG would emit `block_tables[b,t] = num_blocks` (OOB) and report a
"bug" that is really an invalid input. The adversarial value distributions
gpuemu already has (P3) should be **extended with op-schema invariant
predicates** so paged-attention fuzzing emits *valid* adversarial inputs
(permutations of block ids, block-boundary-crossing seq_lens, GQA edge
ratios), not OOB noise. Without this, paged-attention fuzz results are
dominated by input-validation noise.

### R3 — First-class `paged_attention` + `kv_cache_scatter` op schemas in the corpus

gpuemu's 26-op corpus (per the papers) has `flash_attention` but, based on the
0.1.0 `gpuemu init` examples, not `paged_attention` (4D block-table layout) or
`kv_cache_scatter` (paged append). These are now the *standard* LLM-serving
attention kernels (vLLM, SGLang, TRT-LLM all ship them). Shipping first-class
schemas — with the R1+R2 generators — would make gpuemu immediately useful to
every OSS inference maintainer listed in its target users, not just rullur.

### R4 — Native / C-ABI execution mode (drop the Python wrapper for the hot path)

rullur's kernels are CUDA C++ launched via Rust FFI
(`crates/rullur-cuda/src/ffi.rs` `launch_paged_attention_v2_*`,
`launch_paged_kv_cache_scatter_fp32`). The current `script_based` mode routes
through a Python `op_script` (JSON+base64 stdin/stdout). For a Rust+CUDA engine
this means writing+maintaining a Python harness + a ctypes/nvcc glue script per
kernel just to feed gpuemu. A `native` execution mode where `[[kernels]]`
declares a `.so`/`.cu` + a C-ABI entry symbol (matching rullur's existing
`launch_*` FFI signatures) would let the daemon load and call the kernel
directly — no Python in the hot path, and the same `.so` rullur ships is the
one gpuemu validates. This also removes the dev-host-has-no-pip friction
(rullur's dev host has cargo but no pip/numpy/torch; the Python client can't
run there at all).

### R5 — seq_len-parametric tolerance for attention-class ops

Attention FP drift scales with `seq_len` (longer context → more FP accumulation
order differences between the kernel's tiled reduction and the reference's
naive loop). A fixed per-op tolerance either false-positives on long context or
false-negatives on short. gpuemu's per-op calibrated tolerance (P2) should be
**parametric in seq_len** for attention-class ops (`tolerance(seq_len) =
base * f(seq_len)`, fit during calibration). rullur's prefill goes to 8192
tokens — a fixed 1e-5 won't hold against a fp64 reference at that length for
every kernel tile, and we'd waste cells chasing FP noise.

### R6 — `gpuemu ci --runner vast` (rented-GPU execution)

rullur's CI is GPU-less (vast.ai 4090 cells, ~$0.30/cell, 2-concurrent cap).
gpuemu could emit a "borrow a vast.ai 4090, run this fuzz suite, upload result,
destroy" step so the fuzz suite runs on-rent automatically — mirroring rullur's
`scripts/run_cell.py` + the `B2_HELPER_B64` env-var bootstrap
(`scripts/fused_qkv_ab_onstart.sh` lines 21-30). Lower priority than R1-R4 but
it would close the loop: a kernel PR would auto-fuzz on a rented 4090 and block
merge on a divergence, with no human cell-driving.

## Lower-priority / nice-to-have

- **Block-table-aware `lint` policy** (R4-static side): flag a paged kernel
  whose PTX has no bound-check on `physical_block` before the cache load (the
  exact class of bug we suspect). This is a paged-specific static rule on top
  of the existing register/spill lint.
- **Coverage over the prefill/decode branch pair**: gpuemu's `coverage` should
  count *both* branches of a hybrid kernel (rullur's paged op branches on
  `seq_len` internally, `lib.rs:2457`) as separate coverage units, so "decode
  validated but prefill never fuzzed" is visible.
- **Multi-dtype in one run**: rullur's paged path is F32-only today (the op
  rejects F16/BF16, `lib.rs:2294-2304`); a follow-on adds F16/BF16. A single
  `gpuemu fuzz` invocation that iterates dtypes with per-dtype calibrated
  tolerance (already partially there) saves cell time vs. N runs.

## Summary for the gpuemu team

The single highest-leverage update for LLM-inference kernel teams is **R1
(stateful multi-call fuzzing)**: the dominant bug class in serving kernels is
cross-step state corruption in persistent KV caches, and single-call fuzzing
structurally cannot see it. R2 (invariant-constrained structured generators) +
R3 (paged schemas in the corpus) make paged attention fuzzable at all without
input-validation noise. R4 (native C-ABI mode) removes the Python-wrapper
friction for Rust+CUDA engines like rullur. Together R1-R4 would make gpuemu
the standard correctness gate for the vLLM/SGLang/rullur kernel layer.