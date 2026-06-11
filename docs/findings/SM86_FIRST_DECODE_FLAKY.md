# Finding: intermittent first-decode `cudaMemcpy failed` on sm_86 hosts (3060/3070/3080/3090)

## Status

Open. The CUDA graph capture mis-gate that previously blocked sm_86
entirely has been fixed (see commits `22102d2` + `6081d25`). A
narrower bug remains and is reported here. It does *not* block sm_89+
hardware.

## Observed behaviour

On vast.ai RTX 3060 hosts (sm_86) with the patched `d17e613` binary
and `RULLUR_DISABLE_CUDA_GRAPH=1` set:

* Server starts cleanly; model loads (`Loaded 201 weight tensors`);
  health endpoint goes green within ~10 s.
* The first `POST /v1/completions` (`prompt="Hello"`, `max_tokens=8`)
  either succeeds (19 tokens generated, `text: ", and the world.\n\n\n"`)
  or dies on the very first decode step with:

  ```
  ERROR rullur_api::engine::step_loop:
    Step error: Backend error: Decode run failed:
      CUDA error: CUDA stream synchronization failed
  ERROR rullur_api::engine::step_loop:
    Step error: Backend error: Failed to set input_ids:
      CUDA error: CUDA runtime error: cudaMemcpy failed
  ... (thousands of identical lines until SIGTERM)
  ```

* The first `Decode run failed` message is the actual root cause; every
  subsequent `cudaMemcpy failed` is the poisoned CUDA context refusing
  any further work.

## Reproduction

| Run | vast offer | instance | result | cost  |
|-----|-----------|----------|--------|-------|
| 1   | 23137177  | 40586361 | OK – 19 tokens generated | $0.004 |
| 2   | 23137177  | 40587165 | first decode → cudaMemcpy flood | $0.006 |
| 3   | 37884244  | 40589350 | first decode → cudaMemcpy flood | $0.003 |

All three runs used **the same binary, same script, same model, same
config TOML**. The two failures hit two different physical machines.
The success and failure 2 are different rentals on the same `offer_id`
(i.e. same host) so the variance is not strictly per-host.

Driver state is the most likely differentiator (warm vs. cold CUDA
runtime, leftover allocations from the previous renter, thermal
state). We did not measure the difference.

## What the disable-capture fix did vs. did not fix

* **Fixed:** the buffer-resize mismatch that previously crashed
  *every* request on sm_86, originating from a captured decode graph
  whose `input_ids` buffer was sized for a 1-token decode step but
  asked to absorb an N-token prefill.

* **Did not fix:** an intermittent first-decode failure in
  `Decode run` itself, well *before* `set_input_ids` is reached on the
  failing path. The kernel that emits "CUDA stream synchronization
  failed" must be the prefill decode entry point. This looks like a
  kernel-launch-vs-stream-state race or an instruction that compiled
  fine for sm_89 but is illegal on sm_86 only when launched into a
  particular stream state.

## Likely place to look

`crates/rullur-cuda` decode entry point — first kernel launch after
`Engine::run_step` invokes `Backend::decode`. The error is "stream
synchronization failed" rather than "invalid launch configuration",
which suggests the *kernel already ran* and produced a sync-time
error, not a launch-time error. Candidate kernels (in launch order):

1. `flash_attention_v2_*` prefill kernels (`fused_kernels.cu`).
2. The fused RMSNorm + QKV projection that precedes attention.
3. The token-embedding gather (small but runs first).

Sub-suspicions in priority order:

* Tensor-core MMA shape that lives on sm_89 but not sm_86. Check that
  the FA2 kernel doesn't unconditionally pick an Ada-only `mma.m16n8k16.f8`
  variant when `sm_version >= 80` but the build target was sm_89.
* The build target. `rullur-cuda` ships PTX or cubin? If it's a single
  cubin compiled for sm_89, sm_86 will JIT it — and the JIT can produce
  the synchronization error we're seeing if any embedded instruction
  is sm_89-only.
* Cooperative-group barriers used in the FA2 kernel that require sm_80+
  but break under particular block sizes only on sm_86.

## Out-of-band hint

The successful run's "first request" went out at *217 ms* after server
start (i.e. before the smoke driver's `for` loop had even completed
its first sleep — the very first health probe came back green). The
failing runs' first request went out at the same ~600–850 ms mark.
This is not enough data to pin "timing" as the cause, but it's worth
recording: maybe the *first* decode after a *cold* CUDA context is
more fragile than a *warm* one.

## Workarounds the runner can apply today

* **Warmup loop in `smoke_rullur.sh`**: send N short throwaway requests
  and accept the test as green if any of them succeeds. Cheap but
  papers over the bug.
* **`max_seq_len=512` instead of 2048**: not yet tested, but may
  change the FA2 kernel selection path.
* **Pre-load with a single forward in the loader**: would give us a
  consistent warm-state signature without paying for a second renter.

## Reproduction recipe

```bash
export VAST_AI_API_KEY=… B2_APPLICATION_KEY_ID=… B2_APPLICATION_KEY=… B2_BUCKET=rullur-bench
python3 scripts/run_smoke.py \
  --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --tier 3060 --max-dph 0.20 --hard-cap-usd 1.0 \
  --wallclock-min 30 --poll-min 45
```

Expected log line that demonstrates this finding (when it occurs):

```
INFO  rullur_api::engine::construction:
  CUDA graph capture disabled (sm_version=89, disabled=true, auto_on=true, forced=false)
INFO  rullur_api::server: Rullur API server starting on 0.0.0.0:8000
…
ERROR rullur_api::engine::step_loop:
  Step error: Backend error: Decode run failed: CUDA error: CUDA stream synchronization failed
ERROR rullur_api::engine::step_loop:
  Step error: Backend error: Failed to set input_ids: …  (× thousands)
```

## Cost so far

Three smoke runs against this finding: **$0.013 total**. The patched
binary `d17e613` is already in B2 (`snapshots/rullur-cuda-release-d17e613.tar.gz`),
so the next attempt does not require a rebuild.
