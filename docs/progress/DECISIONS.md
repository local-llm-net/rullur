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

## Pending (append after the relevant cell returns)

- **D006 — CUDA-graph capture on sm_89** (pending the Task 5 verification cell).
  The outcome of the `babysit-vast` 4090 cell (`scripts/run_cell.py
  --enable-cuda-graph`, `RULLUR_FORCE_CUDA_GRAPH=1`, tinyllama-1.1b) decides
  whether `construction.rs:250` `auto_on = sm_version() >= 89` stays (pass →
  mark `KV_CACHE_AND_GRAPH_CAPTURE.md` Closed by `63768cc`, keep the gate) or
  reverts to a `>= 999` sentinel (fail → capture ships off, finding stays open).
  Append the block here with pass/fail, cost, and commit once the cell returns;
  also write `runs/<id>.md` and regenerate `INDEX.md`.

- **D007 — Phi-3 load verification** (pending the Task 6 cell, blocked by
  D003/D004). Confirm phi-3 loads end-to-end with CUDA op fallback count = 0 on
  the 4090. Append the block with the result + a `runs/<id>.md` entry.