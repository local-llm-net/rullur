# Swimlane: API Compat

**Owner:** Agent B
**Last Updated:** 2026-04-20
**Status:** Yellow

## Objective

Establish a black-box compatibility harness for the supported production slice, using vLLM/OpenAI behavior as the primary contract and selected SGLang cases where they strengthen serving behavior coverage.

## In Scope

- `/v1/models`
- `/v1/completions`
- `/v1/chat/completions`
- SSE streaming behavior
- Request validation and error schema
- Stop sequence and sampling parameter behavior for the supported slice

## Out of Scope

- Internal engine or scheduler parity
- Broad endpoint parity beyond the v1 production slice
- Exact textual output matching beyond behaviorally meaningful checks

## Completed This Period

- Created the swimlane and defined the supported compatibility target.
- Added `crates/rullur-api/tests/compat_live_test.rs` as the first live-server black-box harness.
- Added shared live-server test helpers in `crates/rullur-api/tests/support/live_api.rs`.
- Covered `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, one validation error path, and `/v1/completions/stream`.
- Added `SseEvent` struct and `parse_sse_events()` helper for structured stream validation.
- Added chat streaming test with full SSE event parsing (`live_chat_completion_stream_returns_valid_sse_chunks`).
- Added completion streaming test with structured event parsing (`live_completion_stream_events_have_valid_shape`).
- Added stop sequence tests for both completions and chat completions endpoints.
- Added request validation tests: empty messages, missing model, negative temperature, invalid top_p, excessive max_tokens.
- Added sampling behavior tests: temperature=0 determinism, max_tokens output length limiting.
- Added error schema consistency test across multiple validation paths.

## In Progress

- Freezing the initial compat smoke suite for PR and nightly lanes.

## Next 3 Tasks

- Freeze the initial compat smoke suite for PR and nightly lanes
- Add streaming stop-sequence verification (confirm [DONE] arrives after stop in SSE)
- Add multi-stop-sequence test (verify first matching stop wins)

## Blocked On

- A stable live CUDA serving path for the supported slice

## Evidence

- The compat suite now has 17 test cases covering health, models, completions, chat completions, streaming, validation, stop sequences, sampling behavior, and error consistency.
- SSE parser handles standard event format with `event:` and `data:` lines, blank-line event separators, and `[DONE]` markers.
- All tests compile via `cargo test -p rullur-api --test compat_live_test --no-run`.

## Risks

- Over-mirroring upstream tests that depend on implementation details rather than external behavior
- Locking to behavior that is outside the narrow supported v1 slice

## Decisions

- Prefer black-box HTTP tests over internal conformance tests.