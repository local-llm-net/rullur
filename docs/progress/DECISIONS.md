# Decisions Log

> **Append-only.** One block per decision. Never edit a prior block — if a
> decision is superseded, add a new block that references it (e.g. "supersedes
> D003"). This is the cross-cutting companion to `runs/*.md` (per-run records)
> and `docs/findings/*.md` (issue notes). See `CLAUDE.md` (repo root) for the
> full convention and concurrency rules.
>
> Blocks are keyed `D###` in the order added. The date is when the decision was
> made. Cross-reference run files (`runs/<id>.md`) and findings
> (`docs/findings/<slug>.md`) where relevant. Multiple subagents may append
> concurrently — each appends only its own new block at the end; never rewrite a
> prior block.

---

## D001 — 2026-06-17 — Remove dead `load_weights_into_session`

**Decision:** Delete the Llama-only `load_weights_into_session` method from
`crates/rullur-api/src/model_loader.rs` (~68 lines, never called, hardcoded a
"only LLaMA architecture is supported" rejection). The live per-architecture
weight-load dispatch is `load_weights_for_metadata` (Step 6), which dispatches
llama / phi / mistral / … the same way `build_graph_for_metadata` does.

**Why:** The dead method misled the findings log — `PHI3_WEIGHT_COUNT_MISMATCH.md`
and `docs/guides/MODEL_LOADING_COMPLETE.md` both referenced it as if it were the
live path. Removing it and re-pointing the docs closes that drift vector
permanently (CLAUDE.md invariant: findings/docs must reflect HEAD).

**Verification:** `cargo check -p rullur-api` clean; `rg load_weights_into_session`
returns only the test-side namesake (`crates/rullur-api/tests/integration_test.rs:55`,
freestanding — not a call on `Self`) plus historical records that explicitly note
removal. LLaMA / Phi loads still route through `load_weights_for_metadata`.

**Refs:** `docs/findings/PHI3_WEIGHT_COUNT_MISMATCH.md` (Closed), `CLAUDE.md`.

---

## D002 — 2026-06-17 — Close PHI3 weight-count mismatch (fused-projection split)

**Decision:** Mark `docs/findings/PHI3_WEIGHT_COUNT_MISMATCH.md` Closed by
`947eab1`. `load_phi_weights` (dispatched from `load_weights_for_metadata`)
chunk-splits the fused `qkv_proj` / `gate_up_proj` safetensors tensors into the
graph's separate q/k/v and gate/up tensor IDs at load time, closing the
graph(291) vs weights(195) gap. Keep the `ELEM_BYTES = 4` assumption in
`load_phi_weights` for now — it is safe only while weights are forced to F32 and
is a landmine for bf16 weight loading (tracked in the backlog).

**Why:** The mismatch was the last blocker for phi-3 at the loader. Closing it
with the graph-faithful split (resolution #1) keeps the safetensors file layout
untouched.

**Verification:** Build clean. End-to-end phi-3 load still pending a verify cell
(see D004 + the pending D006-class phi-3 load cell).

**Refs:** `docs/findings/PHI3_WEIGHT_COUNT_MISMATCH.md`, `RULLUR_LLAMA_ONLY.md`,
run `runs/20260613-1847-phi3-wl-v2.md` (the original failing cell).

---

## D003 — 2026-06-17 — Sharded-safetensors loader dispatch (unblock phi-3 TOML path)

**Decision:** In `load_weights` (`crates/rullur-api/src/model_loader.rs`), the
`"safetensors"` match arm now detects a `model.safetensors.index.json` next to
`path` (whether `path` is a shard file or a directory holding the shards) and
dispatches to `ModelWeights::from_safetensors_dir(dir, …)` (which follows the
index across all shards). Single-file models (no index, e.g. TinyLlama) keep the
single-file `from_safetensors(path)` path unchanged.

**Why:** `from_safetensors(path)` reads only one shard; phi-3 ships 2 shards +
an index, so the TOML config path could only ever load half the weights. This
minimal fix unblocks phi-3 via the standard config path without altering
single-file behavior. (Previously only `from_hf_directory` used the dir loader.)

**Verification:** `cargo check -p rullur-api` clean. Real sharded load pending the
phi-3 verify cell.

**Refs:** `models/phi3-mini/rullur_config.toml`,
`crates/rullur-model-loader/src/weight_loader.rs` (`from_safetensors_dir`).

---

## D004 — 2026-06-17 — Ship `models/phi3-mini/rullur_config.toml`

**Decision:** Add a phi3-mini config mirroring `models/tinyllama/rullur_config.toml`,
params from `models/phi3-mini/config.json` (32 layers, 3072 hidden, 8192
intermediate, 32/32 heads, vocab 32064, max_seq_len 4096, rope_theta 10000,
rms_norm_eps 1e-5, tie_word_embeddings=false, eos 32000). `[weights] path`
points at the first shard (the loader follows the index per D003). Backend is
**cpu** for local load testing; the grid generates its own on-instance config
with `--backend cuda`.

**Why:** `models/phi3-mini/` had no config, so the grid cell and any local smoke
test had nothing to point at. Note: `config.json` declares `sliding_window: 2047`
— phi-3 uses sliding-window attention; whether the phi module honors it is an
attention-correctness concern for E4, **not** a load blocker, so it does not gate
the load-verify cell.

**Verification:** Params verified against `config.json` field-by-field; build clean.

**Refs:** `models/phi3-mini/rullur_config.toml`, `docs/findings/RULLUR_LLAMA_ONLY.md`.

---

## D005 — 2026-06-17 — Retire stale status docs; de-stale MODEL_LOADING guide

**Decision:** Delete `docs/CURRENT_STATUS.md` (Jan 2025, "Production Ready" —
false; nothing links to it after `docs/README.md` and `docs/roadmap/ROADMAP.md`
were repointed to `PRODUCTION_STATUS.md`). In
`docs/guides/MODEL_LOADING_COMPLETE.md`, replace the "Weight loading into
session — Currently placeholder" block (which showed the deleted method as
live) with an accurate per-architecture dispatch note pointing to
`load_weights_for_metadata`, and move weight-name mapping off the TODO list.

**Why:** Both contradicted HEAD and were exactly the kind of drift the
findings-must-reflect-HEAD invariant exists to prevent.

**Verification:** `rg CURRENT_STATUS` returns only the `CLAUDE.md` record note;
`rg load_weights_into_session` returns only the test namesake + records that
explicitly note removal; `docs/README.md` still resolves.

**Refs:** `CLAUDE.md`, `docs/README.md`, `docs/roadmap/ROADMAP.md`,
`docs/guides/MODEL_LOADING_COMPLETE.md`.

---

## D006 — 2026-06-17 — CUDA-graph capture on sm_89 still broken; ship OFF by default

**Decision:** The `63768cc` graph-cache-invalidation fix did NOT close the sm_89
CUDA-graph capture break. Run `20260617-2313-tl-graphverify` (4090, sm_89,
`RULLUR_FORCE_CUDA_GRAPH=1`, snapshot `331529e`) reproduced the exact failure on
the first request: `Host copy size mismatch for BufferId(506): 44 != 4` +
`CUDA error at src/fused_kernels.cu:1369: operation failed due to a previous
error during capture`; synthetic 0/5, sharegpt 0/6; server died on the first
decode. The root cause is not a stale cache entry — the captured graph bakes a
static 1-token `input_ids` buffer and cannot handle variable-length prefill.

Revert the bare-default auto-on gate in
`crates/rullur-api/src/engine/construction.rs`: `auto_on = sm_version() >= 89`
→ `>= 999` sentinel, so a bare `rullur serve` never auto-enables capture.
`run_cell.py` already sets `RULLUR_DISABLE_CUDA_GRAPH=1` by default, so grid
cells are unaffected; the sentinel protects the bare default (end-users /
non-cell drivers). `KV_CACHE_AND_GRAPH_CAPTURE.md` stays **Open** — capture
ships off across the board until a static-shape (re-capture-per-prefill-length)
fix lands (out of v1 scope). Operators can still force it on with
`RULLUR_FORCE_CUDA_GRAPH=1` for experiments.

**Why:** The original plan assumed `63768cc` fixed sm_89 and the `>= 89` gate
could stay. The cell disproves that. Shipping auto-on by default on the most
common GPU (4090, sm_89) would crash every bare `rullur serve` on the first
request — an unacceptable default. The sentinel makes the default safe.

**Verification:** Run `20260617-2313-tl-graphverify` (fail, $0.061) reproduces
the break against `63768cc`; see `runs/20260617-2313-tl-graphverify.md`. The
gate-revert edit is a numeric-literal + comment change inside the
`#[cfg(feature = "cuda")]` block; compiled correctness will be exercised by the
next GPU snapshot build (the builder runs `cargo build --features cuda`). Not
separately grid-verified — the revert only makes the bare default match what
every working cell already uses via `RULLUR_DISABLE_CUDA_GRAPH=1`.

**Refs:** `docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md` (Open),
`crates/rullur-api/src/engine/construction.rs`, run
`runs/20260617-2313-tl-graphverify.md`, snapshot `331529e`.

---

## D007 — 2026-06-18 — Phi-3 load verification: PASS at load, FAIL at inference

**Decision:** Run `20260618-1009-phi3-loadverify` (4090, sm_89, capture OFF,
snapshot `331529e`) confirms D003 (sharded-loader dispatch), D004 (phi3 config),
and D002 (`947eab1` fused-QKV/gate_up split) all work end-to-end at the loader:
195 on-disk weights → 291 graph tensors, 451-op graph, BF16 KV cache, Cuda
backend, startup `fallback_count=0`, load in 17 s. **The Phi-3 load blocker is
CLOSED.** But the same cell shows Phi-3 **inference is broken** — every bench
request dies at `set input_ids` (`Host copy size mismatch for BufferId(127):
N != 4`, the input_ids device buffer is statically 1-token/4-bytes and not
resized for prefill) before any GPU compute, and head_dim-96 flash-attention
silently no-ops (466,080 FlashAttention fallbacks). GPU stayed idle (0%, 12 MB)
for the whole bench. Opened `docs/findings/PHI3_INFERENCE_BROKEN.md` for both
bugs; updated `RULLUR_LLAMA_ONLY.md` (Phi-3 loads but does not serve →
LLaMA-family remains the only end-to-end slice).

**Why:** The load-verify cell's purpose was to confirm the load fixes; it did
that (load PASS) and incidentally exposed that the phi inference path has two
unrelated bugs. Recording both in the same change keeps findings synced to
HEAD (the invariant) — Phi-3 must not be advertised as a second verified
family.

**Verification:** Run `20260618-1009-phi3-loadverify` (partial, ~$0.34) — see
`runs/20260618-1009-phi3-loadverify.md`. Marker landed `SUCCESS rc=0` but that
is the non-fatal-payload gotcha; interpreted from B2 artifacts (results JSON +
ready probes + server log + gpu_timeline). No code changed in this decision;
the two bugs are filed for a follow-up code-dive + fix cell.

**Refs:** `docs/findings/PHI3_INFERENCE_BROKEN.md` (Open),
`docs/findings/RULLUR_LLAMA_ONLY.md`, `docs/findings/PHI3_WEIGHT_COUNT_MISMATCH.md`
(Closed), run `runs/20260618-1009-phi3-loadverify.md`, snapshot `331529e`.

---

## D008 — 2026-06-18 — Relocate stale root configs to examples/configs/; delete RULLUR_SCOPE.txt

**Decision:** Move `model_config.toml` and `test_model_config.toml` from the
repo root to `examples/configs/` (both were example configs nothing compiled
read; `scripts/generate_model_config.py` writes `/tmp/`, not these). Delete
`RULLUR_SCOPE.txt` (zero code/script refs; CLAUDE.md listed it as "Legacy /
overstated — do NOT trust") and drop it from CLAUDE.md's legacy list. Update the
one runtime ref — `scripts/download_test_model.sh` `CONFIG_FILE` (it writes
`test_model_config.toml` CWD-relative) — to the new path, plus the
`--config` example paths in `docs/guides/*`,
`docs/performance/MEMORY_ALLOCATORS.md`,
`documentation/docs/user-guide/{cli,serving-models}.md`, and the
`validate-weight-loading` bin doc/println.

**Why:** Stale example configs at the repo root obscured the root and implied
they were live runtime artifacts. Scoped by an Explore subagent which confirmed
no compiled code reads them and enumerated every referrer (distinguishing
read-vs-write: `download_test_model.sh` *writes* `test_model_config.toml`;
`generate_model_config.py` does not touch the root file at all).

**Verification:** `cargo check -p rullur-api` clean (the bin edits are
doc/println text). `download_test_model.sh` path updated so re-runs land at the
new location. **Refs:** CLAUDE.md, `scripts/download_test_model.sh`,
`examples/configs/`.

---

## D009 — 2026-06-18 — Consolidate rullur-distributed dead_code silence to one crate-level allow

**Decision:** Add `#![allow(dead_code)]` with a "scaffolded for E7 multi-node —
dead code expected; remove once E7 lands" note at the top of
`crates/rullur-distributed/src/lib.rs`, and remove the 12 scattered inner
`#[allow(dead_code)]` attributes it subsumes (nng_backend ×3, attention ×1,
pipeline_parallel ×3, tensor_parallel ×5). Leave the one
`#[allow(unused_imports)]` (different lint).

**Why:** The plan assumed a crate-level allow already existed; it didn't — only
12 scattered inner allows did, each silently asserting "intentionally unused."
Consolidating to one visible, E7-annotated allow is legible and matches the
plan's intent. The crate is partially live (rullur-api uses NCCL types via
`engine/distributed.rs`), so this is not a blanket "everything is scaffolded"
claim — only the dead store-and-not-read state is silenced.

**Verification:** `cargo check -p rullur-distributed` clean (crate-level allow
subsumes the removed inners; no new warnings). **Refs:**
`crates/rullur-distributed/src/lib.rs`, plan §4 P2 backlog.

---

## D010 — 2026-06-18 — Remove dead CUDA source (flash_attention.cu v1, paged_attention_v2.cu)

**Decision:** Delete `crates/rullur-cuda/src/flash_attention.cu` (v1, excluded
from the nvcc build at build.rs ~144-149; its live helper kernels were moved to
`attention_helpers.cu`, and its FA1 launchers have no live FFI declaration) and
`crates/rullur-cuda/src/paged_attention_v2.cu` (excluded at build.rs ~162-164;
its symbols are defined verbatim in the compiled `paged_attention.cu`, so
compiling both would clash). Drop the now-vestigial
`cargo:rerun-if-changed=src/flash_attention.cu` line from build.rs. Leave
`src/flash_attention.rs` (a dead Rust module, not declared in lib.rs) for a
separate pass — flagged as context-only by the investigation, not an edit
target here.

**Why:** Two dead-on-disk `.cu` files cluttered the tree and their build.rs
comments had to explain why they're excluded. Removing them (and the stale
rerun-if-changed watcher) is pure cleanup — they were never compiled.

**Verification:** `cargo check -p rullur-cuda` (no `--features cuda`) exits 0;
build.rs still compiles after dropping the rerun-if-changed line. The deleted
files were excluded from the nvcc source list, so a cuda build is unaffected
(no symbol/linkage change); will be implicitly confirmed by the next snapshot
build. Scoped by an Explore subagent which verified each file's symbols are
provided elsewhere and unreferenced. **Refs:** `crates/rullur-cuda/build.rs`,
plan §4 P2 backlog.

---

## D011 — 2026-06-18 — Perf roadmap: paged-KV bridge is the keystone; decode-batching is the first increment

**Decision (cross-cutting, from parallel perf investigations):** The biggest
throughput and TTFT levers share one root. The paged-KV *infrastructure*
(`RadixCache`, `BlockAllocator`, `PagedKVCache`, `ContinuousBatcher`,
`ChunkedPrefillScheduler`, and the `PagedAttentionV2` CUDA kernel) is built
and mostly wired live, but the production CUDA model backend
(`SessionBackedModel::forward`) ignores `PagedKVCache`/`block_tables` and
drives a separate contiguous `CudaKVCache` keyed by a single global
`current_request_id`. Consequences: continuous batching is gated to batch=1
(with a latent decode-corruption landmine if >1 is scheduled — see the
finding), prefix caching is inert on CUDA (and wrong-output on the
non-default `step_continuous` path), and the paged-attention kernel is built
but unreachable (no graph builder emits `PagedAttentionV2`). Filed as
`docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` (Open).

**Sequenced attack** (each tracked as its own task, verified through the
progress log; CUDA kernel work batched into snapshot builds — no local nvcc):

1. **input_ids buffer-resize (2-for-1)** — unblocks Phi-3 inference AND CUDA
   graph capture (same static-1-token `input_ids` root). Highest-priority
   single fix; investigation in flight. [task #13]
2. **Decode-only static batching, batch=2..8** on the existing contiguous
   `CudaKVCache` (~1-2 weeks, no paged attention): resize KV to N, per-request
   slot reset + remove the single global `current_request_id`, per-batch
   `seq_lens` in the append/decode kernels. Captures most of the 85→203 t/s
   gap on decode-heavy workloads (today the GPU idles 1ms between single
   decodes). Keep the batcher gated to 1 until the kernel step lands. [task #16]
3. **Paged-KV bridge (keystone, LARGE)** — emit `PagedAttentionV2` in the
   graph, consume `block_tables` in `forward()`, back `PagedKVCache` with GPU
   memory. The kernel already exists. Unlocks variable-length batching (no
   padding) + zero-copy prefix caching + closes the latent landmine. [task #17]
4. **Prefix-cache SMALL** — wire `step_chunked` to honor `prefix_len` for
   metadata + gate the buggy hit path behind a backend-capability flag
   (~1 day; correctness — stops the dormant wrong-output path). Can land
   alongside #2. [task #15]

Deferred / parallel: fused-projection CUDA dispatch (`FusedQKVProj`,
re-investigating), bf16 prefill, head_dim-96 flash support (`PHI3_INFERENCE_BROKEN.md`
secondary), arch coverage (Phi-3 first via #1, then Gemma/Qwen).

**Why this ordering:** #1 is 2-for-1 and unblocks a Phi-3 verify cell + a
capture-on A/B cell immediately (parity + TTFT). #2 is the highest-ROI
throughput increment that does NOT require the large paged rewrite. #3 is the
structural fix that matches vLLM's advantage and makes prefix caching real.
**#2 and #3 are the same direction** (CUDA backend must accept a block-table /
multi-slot view instead of one flat slot) — #2 is the pragmatic stepping stone
on the contiguous cache; #3 graduates to paged.

**Verification:** each increment → snapshot build → cell on the LLaMA slice
(throughput: concurrent decode for #2; shared-prefix TTFT for #3) → run file +
finding update. No code changed in this decision; it records the plan and the
keystone insight so the next sprint can't lose it.

**Refs:** `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` (Open),
`docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md` (capture, same variable-prefill
class), `docs/findings/PHI3_INFERENCE_BROKEN.md` (input_ids, the 2-for-1),
`docs/roadmap/swimlanes/SWIMLANE_CUDA_RUNTIME.md:65`.

---

## Pending (append after the relevant cell returns)

_(none currently — D006 graph-cell and D007 phi3-cell both resolved 2026-06-17/18.)_