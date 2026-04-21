# Structured Generation Analysis & Consolidation Plan

**Date:** 2026-04-20
**Status:** Recommendation finalized

## Executive Summary

**Canonical implementation: `structured_generation.rs`** (Vocabulary-based API)

The other file (`structured_gen.rs`) should be deprecated for production use. Its constraint implementations are mostly TODO stubs that allow all tokens.

## Comparison

| Aspect | `structured_generation.rs` | `structured_gen.rs` |
|--------|---------------------------|---------------------|
| **Lines** | 518 (now ~600 with additions) | 326 |
| **Regex** | Real `regex` crate, prefix heuristic | Stored as bare `String`, never compiled |
| **JSON** | Working state analyzer (depth, strings, keys) | TODO stub — allows all tokens |
| **Choice** | Now ported from `structured_gen.rs` | Working logic |
| **Grammar** | Stub with TODO marker | TODO stub — allows all tokens |
| **Custom** | Callable `Arc<dyn Fn>` | Just a `String` identifier |
| **API** | Immutable at construction, `Arc`-wrapped | Mutable `set_constraint()` (concurrency hazard) |
| **Completion** | `is_complete()` method | No `is_complete()` method |
| **Vocabulary** | Bidirectional (`id_to_str` + `str_to_id`) | No vocabulary struct |
| **TokenMask** | Now added with `intersect()` | Existed but only in the stub file |
| **Convenience** | `JsonGenerator`, `RegexGenerator`, `ChoiceGenerator` | `JsonGenerator` (stub) |

## What Was Added to `structured_generation.rs`

1. **`Choice(Vec<String>)`** variant in `ConstraintType` — ported working logic from `structured_gen.rs`
2. **`Grammar(String)`** variant in `ConstraintType` — stub with TODO for v2
3. **`TokenMask`** struct with `intersect()` — ported from `structured_gen.rs`
4. **`get_token_mask()`** method on `StructuredGenerator`
5. **`get_choice_valid_tokens()`** — working choice constraint
6. **`get_grammar_valid_tokens()`** — stub for v2
7. **`JsonGenerator`** convenience wrapper — real JSON validation
8. **`RegexGenerator`** convenience wrapper — real regex matching
9. **`ChoiceGenerator`** convenience wrapper — working choice constraint
10. **`is_complete()`** extended for Choice and Grammar

## v1 Structured Output Subset

For the production slice, the supported subset is:

| Constraint | Status | Notes |
|------------|--------|-------|
| **Regex** | Supported | Uses `regex` crate with prefix heuristic |
| **JSON** | Supported | State-analyzer approach, schema-aware v2 |
| **Choice** | Supported | Prefix-matching on fixed list |
| **Grammar** | Stub | Allows all tokens; v2 target |
| **Custom** | Supported | Callable `Arc<dyn Fn>` |

## Deprecation Plan for `structured_gen.rs`

1. **Phase 1 (now):** Mark `structured_gen.rs` with deprecation notice in module doc comment
2. **Phase 2:** Migrate `feature_parity_integration_test.rs` to use `structured_generation` API
3. **Phase 3:** Remove `structured_gen.rs` entirely once no consumers remain

## Single-Tool-Call Path (v1)

For v1 structured output, a tool-call response can be modeled as:
```rust
let tool_call_constraint = ConstraintType::JsonSchema(serde_json::json!({
    "type": "object",
    "properties": {
        "name": { "type": "string" },
        "arguments": { "type": "object" }
    },
    "required": ["name", "arguments"]
}));
```
This provides a useful subset without requiring a dedicated tool-call constraint type.