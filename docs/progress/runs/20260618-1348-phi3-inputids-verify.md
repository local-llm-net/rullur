---
run_id: 20260618-1348-phi3-inputids-verify
date: 2026-06-18
engine: rullur
model: microsoft/Phi-3-mini-4k-instruct
gpu: RTX-4090 (sm_89)
driver_cuda: "570.133.07 / 12.4"
cell_id: phi-3-mini:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id phi-3-mini:rullur:4090 --hf-name microsoft/Phi-3-mini-4k-instruct --tier 4090 --engines rullur --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260618-1348-phi3-inputids-verify"
status: fail
cost_usd: 0.141
commits: [d09e520]
finding_refs: [PHI3_INFERENCE_BROKEN.md, RULLUR_LLAMA_ONLY.md]
tags: [input_ids, phi3, parity, verify, hang, observability]
---

# 20260618-1348-phi3-inputids-verify

## What was run

Phi-3-mini capture-off verify cell on the **d09e520** snapshot (the input_ids
prefill-ordering fix) to test whether input_ids alone unblocks Phi-3 serving
end-to-end — the prediction from the 2026-06-18 code-dive (the live
`FlashAttention` path routes to a runtime-head_dim flattened-GQA kernel, so
head_dim-96 was reclassified as "not a live blocker"). 4090, sm_89, capture OFF.
Instance 41486087.

## Results

**Cell TIMED OUT — no marker, empty results bucket, server log lost.**

- `run_cell.py` polled for the marker for the full 25-min window and never
  received one (`poll_timeout {'minutes': 25}`); instance destroyed; billed
  $0.141.
- `b2:rullur-bench/results/20260618-1348-phi3-inputids-verify/` is **empty**
  — no bench JSON uploaded.
- `onstart.log` (the cell orchestration log, streamed every 30s) reached
  `Wrote config to /tmp/rullur_microsoft--Phi-3-mini-4k-instruct.toml` (the
  `generate_model_config.py` step) and then showed ONLY the LOG_SYNC heartbeat
  (`sleep 30` + upload) for the remaining ~24 min. It never reached the
  `vast_test_payload.sh` cleanup / `Capturing software versions` / marker phase.
- **No rullur server output is in `onstart.log`** — the rullur server writes to
  a separate per-engine file `${LOG_DIR}/${safe_model}_rullur.log`
  (`vast_test_payload.sh:338`), uploaded only at cleanup, which never ran. So
  the actual load/serve failure is **destroyed with the instance**.

Contrast: the TinyLlama cell on the same snapshot (`20260618-1318-tl-inputids-verify`)
completed in ~5 min with synthetic 5/5 — so the onstart flow works; Phi-3
specifically hangs after writing the config.

## Outcome / decision

**The input_ids fix alone does NOT unblock Phi-3.** With `d09e520`, Phi-3 gets
past the prefill copy (the old `Host copy size mismatch` is gone) but then
**hangs** somewhere in load/serve — `vast_test_payload.sh` never returns. So a
**phi-specific serving blocker remains**, and the 2026-06-18 code-dive
conclusion ("head_dim-96 is not a live blocker, input_ids is the only blocker")
was **overclaimed**: the code-dive proved the live dispatch *routes* to a
runtime-head_dim flattened-GQA kernel (no 64/128 gate), NOT that the kernel is
*correct* for head_dim=96. A hang or wrong-output in that path (head_dim=96 +
BF16 decode cache, or the phi graph, or sliding-window attention) is still live
and now the leading suspect. `PHI3_INFERENCE_BROKEN.md` is corrected to
"unverified, needs the server log" rather than "not a blocker."

**Root cause of the lost diagnosis (observability gap, FIXED in `a2541b0`):**
`wait_for_server` (`vast_test_payload.sh:197-198`) polled
`curl -s http://localhost:8000/health` with **no `--max-time`** — a server that
binds the port but hangs mid-load blocks curl forever, the poll loop never
advances, `vast_test_payload.sh` never returns, no marker is written, and the
per-engine server log (uploaded only at cleanup) is lost. Fixed: (1)
`curl --max-time 3` bounds the poll so a hung server still produces a FAIL
marker; (2) `tail -f --pid=$rullur_pid` mirrors the per-engine log into
`/var/log/rullur_cell.log` (streamed to B2 every 30s) so a hang/crash is
diagnosable within 30s instead of lost.

## Next

- **Re-run Phi-3 on `d09e520` with the `a2541b0` payload** (build a new src
  tarball so the cell pulls the fixed `vast_test_payload.sh`) to capture the
  actual load/serve error from `onstart.log`. This pins the phi-specific
  blocker (head_dim-96 kernel? phi graph? BF16 decode?) for a targeted fix.
- The decode-batching regression cell on `681a95d` (`20260618-<HHMM>-tl-decodebatch-regress`)
  runs independently to confirm the D011 step 1+2 merge doesn't regress
  batch=1 LLaMA serving.