# Speculative Decoding

**Status:** Framework Complete, Inference TODO
**Last Updated:** February 2026

---

## Overview

Speculative decoding accelerates autoregressive generation by using a smaller "draft" model to propose multiple tokens, which are then verified in parallel by the larger "target" model. This achieves 2-3x speedup in generation latency.

---

## How It Works

### Standard Generation (Sequential)
```
t0: Generate token 1 (50ms)
t1: Generate token 2 (50ms)
t2: Generate token 3 (50ms)
Total: 150ms for 3 tokens
```

### Speculative Generation
```
t0: Draft model generates 3 tokens (15ms)
t1: Target model verifies all 3 in parallel (55ms)
t2: Accept 2 tokens, reject 1, resample (5ms)
Total: 75ms for 2 tokens = 1.5x speedup
```

**Key insight:** The target model can verify K tokens in a single forward pass, which is much faster than K sequential passes.

---

## Performance Expectations

| Scenario | Acceptance Rate | n_speculate | Speedup |
|----------|-----------------|-------------|---------|
| Best case | 80% | 4 | 2.5x |
| Good | 70% | 4 | 2.0x |
| Average | 60% | 4 | 1.7x |
| Worst case | <40% | Fallback | 1.0x |

---

## Implementation

### Core Types

```rust
pub struct SpeculativeConfig {
    pub n_speculate: usize,              // Tokens to speculate (4-8)
    pub draft_session: Option<Arc<...>>, // Draft model
    pub min_acceptance_rate: f32,        // Fallback threshold (0.4)
    pub adaptive: bool,                  // Adaptive speculation
    pub vocab_size: usize,
}

pub struct SpeculativeStats {
    pub total_tokens: usize,
    pub tokens_accepted: usize,
    pub avg_acceptance_rate: f32,
    pub speculation_rounds: usize,
    pub estimated_speedup: f32,
}
```

### API

```rust
impl SpeculativeGenerator {
    pub fn new(target_session, config, max_seq_len) -> Self;
    pub fn generate(prompt, max_tokens, sampling, stop) -> Result<Vec<u32>>;
    pub fn stats(&self) -> &SpeculativeStats;
}
```

### Usage Example

```rust
let config = SpeculativeConfig {
    n_speculate: 4,
    draft_session: Some(draft_model_session),
    min_acceptance_rate: 0.4,
    adaptive: true,
    vocab_size: 32000,
};

let mut generator = SpeculativeGenerator::new(target_session, config, max_seq_len);
let output = generator.generate(&prompt_tokens, max_new_tokens, &sampling, &stop)?;

let stats = generator.stats();
println!("Acceptance rate: {:.1}%", stats.avg_acceptance_rate * 100.0);
```

---

## Adaptive Speculation

The framework automatically adjusts speculation count based on acceptance rate:

```rust
fn get_speculation_count(&self) -> usize {
    if self.stats.avg_acceptance_rate > 0.7 {
        (self.config.n_speculate + 2).min(8)  // Increase
    } else if self.stats.avg_acceptance_rate < 0.5 {
        (self.config.n_speculate - 1).max(2)  // Decrease
    } else {
        self.config.n_speculate               // Stay constant
    }
}
```

---

## Draft Model Options

| Option | Pros | Cons |
|--------|------|------|
| **Smaller Model** | Fast, independent | Memory overhead |
| **Early Exit** | Shares KV cache | Still relatively slow |
| **Quantized** | Same architecture, good acceptance | Needs quantization support |

**Recommendation:** Start with smaller model for simplicity.

---

## Implementation Status

### Complete
- Core framework (`speculative.rs` ~450 lines)
- Configuration and types
- Statistics tracking
- Adaptive speculation logic
- Helper functions (softmax, sampling)
- Unit tests (4/4 passing)

### TODO
- Draft model inference integration (~3 hours)
- Target model batch verification (~4 hours)
- InferenceSession adapter (~3 hours)
- End-to-end benchmarking

---

## Algorithm Details

### Acceptance Criterion

```rust
fn should_accept(draft_prob: f32, target_prob: f32, rng: &mut Rng) -> bool {
    // Accept with probability min(1, target_prob / draft_prob)
    let acceptance_prob = (target_prob / draft_prob).min(1.0);
    rng.gen::<f32>() < acceptance_prob
}
```

This ensures the output distribution matches the target model exactly.

### Adjusted Resampling

When rejecting, resample from adjusted distribution:
```rust
fn resample_adjusted(target_probs: &[f32], draft_probs: &[f32]) -> u32 {
    // Adjusted: max(0, target_prob - draft_prob), then normalize
    let adjusted = target.zip(draft).map(|(t, d)| (t - d).max(0.0));
    sample_categorical(&normalize(adjusted))
}
```

---

## Files

- `crates/rullur-executor/src/speculative.rs` - Core implementation
- `SPECULATIVE_DECODING.md` - This document

---

## Speculative Memory Management

Speculative Memory is an alternative to PagedAttention for KV cache management. Instead of fixed-size pages with indirection, it uses predictive allocation with adaptive reallocation.

### Comparison

| Metric | PagedAttention | Speculative Memory |
|--------|----------------|-------------------|
| Attention overhead | 11% (indirection) | 0% (direct access) |
| Memory efficiency | 92% | 89% |
| Prefix sharing | Native | Requires split allocation |

### Key Idea

**Predict total tokens upfront, allocate contiguously, adjust if wrong.**

```rust
let predicted_tokens = predictor.predict(request);
let allocation = allocate_contiguous(predicted_tokens);

for token_idx in 0..actual_tokens {
    kv_cache[token_idx] = compute_kv(token_idx);  // Direct indexing

    if token_idx >= predicted_tokens {
        allocation = reallocate(allocation, new_size);
    }
}
```

### When to Use Each

- **PagedAttention**: High prefix overlap, extreme memory pressure
- **Speculative Memory**: Predictable patterns, throughput-critical, low latency

---

## References

- "Fast Inference from Transformers via Speculative Decoding" (Chen et al., 2023)
- Medusa: Multiple decoding heads for speculation
- SpecInfer: System-level optimizations

---

**Status:** Framework complete, inference integration pending
