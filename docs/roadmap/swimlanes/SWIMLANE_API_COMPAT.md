# Swimlane: API Compat

**Owner:** Agent B
**Last Updated:** 2026-04-19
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

## In Progress

- Selecting exact upstream black-box cases to mirror.

## Next 3 Tasks

- Identify the minimal upstream vLLM and SGLang cases to mirror for core HTTP endpoints
- Add mirrored chat-streaming, stop-sequence, and request-validation cases
- Freeze the initial compat smoke suite for PR and nightly lanes

## Blocked On

- A stable live CUDA serving path for the supported slice

## Evidence

- The API server already exposes OpenAI- and vLLM-shaped routes, which provides the initial HTTP contract surface.
- The initial harness compiles and runs via `cargo test -p rullur-api --test compat_live_test`.
- To run against a live server, set `RULLUR_BASE_URL=http://127.0.0.1:8000` and optionally `RULLUR_EXPECT_MODEL_LOADED=true|false`.
- Placeholder mode is now explicit opt-in; if running without a model for dev-only compatibility checks, start the server with `--allow-placeholder`.

## Risks

- Over-mirroring upstream tests that depend on implementation details rather than external behavior
- Locking to behavior that is outside the narrow supported v1 slice

## Decisions

- Prefer black-box HTTP tests over internal conformance tests.
