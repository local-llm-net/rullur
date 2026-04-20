# Swimlane: Model Path

**Owner:** Agent E
**Last Updated:** 2026-04-19
**Status:** Yellow

## Objective

Harden one truthful LLaMA-family production slice end to end, including model loading, tokenizer assumptions, graph construction, execution, and serving correctness.

## In Scope

- LLaMA-family first
- PR smoke model selection
- Nightly stronger model selection
- Tokenizer, weight mapping, and graph-build correctness for the supported slice
- Correctness checks for generation and serving

## Out of Scope

- Broad architecture expansion before the first slice is stable
- Multimodal or embedding model production work
- Marketing claims about broad architecture support

## Completed This Period

- Locked the v1 production slice to LLaMA-family first.

## In Progress

- Defining the supported model matrix and correctness expectations.

## Initial Model Candidates

- PR smoke lane: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Nightly lane: `meta-llama/Llama-3.1-8B-Instruct`

These remain provisional until verified against tokenizer compatibility, licensing constraints, and actual loader behavior.

## Current Code-Level Constraints

- `crates/rullur-api/src/model_loader.rs:648-652` only supports graph building for `Llama`, `Llama3`, `CodeLlama`, and `Yi` in the current path.
- `crates/rullur-api/src/model_loader.rs:665-677` only implements weight-name mapping for the same LLaMA-family set.
- Any model-path expansion beyond this set should be treated as future work until the first LLaMA-family slice is green.

## Next 3 Tasks

- Choose the PR smoke model and nightly model for the supported slice
- Define correctness checks for tokenization, generation, and stop behavior
- Enumerate loader, weight-mapping, and graph-build gaps that block the first slice

## Blocked On

- A truthful CUDA serving path for end-to-end execution validation

## Evidence

- The current codebase contains real model-loading and graph-building paths, but the production slice must be narrowed and hardened before claiming support.
- The current graph-building and weight-mapping path already narrows the supported production slice to a LLaMA-family subset, which matches the chosen v1 focus.

## Risks

- Trying to support too many architectures at once
- Relying on narrow unit tests instead of end-to-end correctness evidence

## Decisions

- LLaMA-family is the only production model family until the first slice is release-ready.
