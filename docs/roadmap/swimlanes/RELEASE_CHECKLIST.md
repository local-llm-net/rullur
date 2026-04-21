# Release Checklist: Single-Node CUDA Slice

**Version:** v1.0.0-rc.1
**Date:** 2026-04-20

This checklist must be fully satisfied before tagging a release candidate for the single-node CUDA production slice.

## Gate Criteria

### G1: CUDA is the Actual Serving Backend

- [ ] Server starts and selects CUDA backend (not CPU) when CUDA hardware is present
- [ ] No CPU fallback on the LLaMA hot path (verify fallback counts are zero)
- [ ] Backend detection correctly identifies GPU capability

**Validation:** Start server, send request, check logs for backend=CUDA and fallback_count=0

### G2: One LLaMA-Family Model Serves Correctly Over HTTP

- [ ] TinyLlama-1.1B-Chat loads and serves on CUDA
- [ ] Llama-3.1-8B-Instruct loads and serves on CUDA
- [ ] Generated output is coherent (manual spot check)
- [ ] Tokenization matches HuggingFace reference output

**Validation:** `curl` against both models, verify output quality

### G3: No Placeholder Behavior on Production Endpoints

- [ ] `/v1/completions` returns real generated text (no stub responses)
- [ ] `/v1/chat/completions` returns real generated text
- [ ] `/v1/completions/stream` streams real tokens
- [ ] `/v1/chat/completions/stream` streams real tokens
- [ ] `--allow-placeholder` is not set during validation

**Validation:** Run all compat smoke tests without `--allow-placeholder`

### G4: Compat Smoke Suite is Green

- [ ] All tests in `compat_live_test.rs` pass on CUDA server
- [ ] Error responses follow consistent JSON schema
- [ ] Streaming SSE format matches OpenAI specification
- [ ] Stop sequences work correctly

**Validation:** `cargo test -p rullur-api --test compat_live_test` with `RULLUR_BASE_URL` pointing to CUDA server

### G5: Benchmark Outputs are Real and Stored for Both Hardware Lanes

- [ ] A100/H100 lane: benchmark results stored as JSON
- [ ] 4090/L40S lane: benchmark results stored as JSON
- [ ] Results use `ServingBenchmarkOutput` schema
- [ ] No synthetic sleep-based measurements in output
- [ ] All required metrics present: TTFT, TPOT, throughput, error rate, GPU memory

**Validation:** Run benchmark on both lanes, verify JSON output files exist and are valid

### G6: One Structured-Output Subset is Real and Tested

- [ ] Regex constraint works through serving path
- [ ] JSON constraint works through serving path
- [ ] Structured output respects `regex` and `json_schema` request fields
- [ ] At least one conformance test passes

**Validation:** Send request with `regex` or `json_schema` field, verify constrained output

### G7: CI and Release Gates are Operational

- [ ] PR lane runs on every push (cargo check, test, clippy, fmt)
- [ ] Nightly lane runs on both GPU hardware lanes
- [ ] Benchmark regression detection works (>5% triggers failure)
- [ ] Release binaries can be built and packaged

**Validation:** Merge a PR, verify CI runs; check nightly results from both lanes

## Sign-Off

| Criterion | Signer | Date |
|-----------|--------|------|
| G1: CUDA Backend | | |
| G2: Model Serving | | |
| G3: No Placeholders | | |
| G4: Compat Suite | | |
| G5: Benchmarks | | |
| G6: Structured Output | | |
| G7: CI Gates | | |

All criteria must be signed off before release candidate tag.