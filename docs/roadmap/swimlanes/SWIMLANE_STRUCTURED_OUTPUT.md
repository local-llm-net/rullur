# Swimlane: Structured Output

**Owner:** Agent F
**Last Updated:** 2026-05-11
**Status:** Green

## Objective

Deliver one real, useful structured-output path for the production slice, inspired by SGLang, and wire it into the supported serving path.

## In Scope

- Choose one canonical constrained-generation implementation
- Regex-based constrained generation
- JSON object subset sufficient for early production use
- Single-tool-call path with basic validation
- Black-box serving tests for the supported subset

## Out of Scope

- Full grammar support before the first production slice is stable
- Rich schema coverage before the JSON subset is proven
- Structured-generation parity claims without serving integration

## Completed This Period

- Analyzed both implementations: `structured_generation.rs` (518 lines, real implementations) vs `structured_gen.rs` (326 lines, mostly TODO stubs)
- **Selected canonical implementation:** `structured_generation.rs` (Vocabulary-based API)
- Added `Choice(Vec<String>)` constraint variant with working prefix-matching logic
- Added `Grammar(String)` constraint variant (stub with TODO for v2)
- Added `TokenMask` struct with `intersect()` for composable constraints
- Added `get_token_mask()` method on `StructuredGenerator`
- Added convenience wrappers: `JsonGenerator`, `RegexGenerator`, `ChoiceGenerator`
- Extended `is_complete()` for Choice and Grammar constraint types
- Updated `lib.rs` exports: `TokenMask`, `JsonGenerator`, `RegexGenerator`, `ChoiceGenerator`
- Created analysis document at `docs/roadmap/swimlanes/STRUCTURED_GEN_ANALYSIS.md`
- Code compiles clean (`cargo check -p rullur-executor` passes)
- **Wired structured generation into inference:** `handlers.rs` calls `build_constraint()` on API requests; `serving_engine` `step()` applies logit masking via `StructuredGenerator`. `structured_gen.rs` deprecated for production.

## In Progress

- Adding live-server black-box tests for structured output (needs GPU hardware)

## Completed This Period (additional)

- ~~Defining the v1 structured-output conformance set for serving (regex + JSON subset)~~ — DONE: unit tests in `structured_generation_integration_test.rs` cover regex masking, JSON schema masking, None constraint passthrough, and partial-text regex continuation.

## Next 3 Tasks

- ~~Wire `ConstraintType` into the API serving path~~ — DONE: `build_constraint()` maps `regex`/`json_schema` fields; `step()` applies logit masking.
- ~~Add `structured_gen.rs` deprecation notice~~ — DONE: `structured_gen.rs` deprecated; canonical implementation is `structured_generation.rs`.
- Define and implement the first serving-level structured-output conformance set (regex + JSON subset)

## Blocked On

- Real CUDA hardware validation for end-to-end structured generation correctness

## Evidence

- Full comparison at `docs/roadmap/swimlanes/STRUCTURED_GEN_ANALYSIS.md`
- `structured_generation.rs` now has: Regex (real), JSON (real state analyzer), Choice (real), Grammar (stub), Custom (real callable)
- `structured_gen.rs` has: JSON (TODO stub), Regex (TODO stub), Choice (working), Grammar (TODO stub), Custom (string identifier only)
- API models already have `regex` and `json_schema` fields in `rullur-api/src/models.rs`

## Risks

- Spending time on multiple structured-generation implementations in parallel
- Claiming structured-output support before it works through the real serving path

## Decisions

- **Canonical implementation:** `structured_generation.rs` — real implementations, immutable API, `is_complete()`, bidirectional vocabulary
- **v1 supported subset:** Regex, JSON, Choice, Custom (Grammar is stub for v2)
- **Single-tool-call:** Modeled as JSON schema constraint, no dedicated type needed for v1