# Swimlane: Structured Output

**Owner:** Agent F
**Last Updated:** 2026-04-19
**Status:** Yellow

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

- Created the swimlane and narrowed the first structured-output milestone to a useful subset.

## In Progress

- Identifying the canonical structured-generation path and its API integration points.

## Next 3 Tasks

- Choose the canonical implementation and deprecate the duplicate path for production work
- Define the minimum JSON subset and regex coverage for v1
- Define the first serving-level structured-output conformance set

## Blocked On

- Stable CUDA serving path and the supported model slice

## Evidence

- Structured-generation implementations exist in the codebase, but the production path must choose one and wire it into serving.

## Risks

- Spending time on multiple structured-generation implementations in parallel
- Claiming structured-output support before it works through the real serving path

## Decisions

- Deliver a useful subset first, not broad structured-generation parity.
