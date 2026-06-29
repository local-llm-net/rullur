# HF-PUBLISH — HuggingFace publishing opportunity

Flagged by ds-hf (2026-06-27). This repo has work publishable to HuggingFace.

- **Artifact type:** post
- **Target HF namespace:** skelfresearch
- **Suggested HF repo id:** skelfresearch/rullur
- **Maturity:** runnable
- **Why it fits (thesis tie-in):** A modular Rust LLM inference engine decomposing models into inspectable micro-ops across 32 architectures and 5 backends (CPU/CUDA/ROCm/Metal/Vulkan) — a centerpiece inference/performance + local-LLM artifact.
- **What to do to ship it:** 1) Write a post on the micro-op/pluggable-backend design and how to add an architecture in hours. 2) It already pulls models from HF (SmolLM2) — show an end-to-end local-inference demo. 3) Publish backend coverage + benchmark tables. 4) Optionally a Space running a small model via rullur.
- **Breadth/Collection tag:** inference-economics

See ../ds-hf/workspace/sarkardipankar/ for strategy.
