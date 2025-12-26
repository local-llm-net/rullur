# Speculative Decoding Design

## Overview

Speculative decoding is a technique that accelerates autoregressive generation by using a smaller "draft" model to propose multiple tokens, which are then verified in parallel by the larger "target" model. This can achieve 2-3x speedup in generation latency.

## Motivation

### Current Autoregressive Generation

Standard generation is sequential:
```
t0: Generate token 1 (50ms)
t1: Generate token 2 (50ms)
t2: Generate token 3 (50ms)
Total: 150ms for 3 tokens = 50ms/token
```

**Problem:** Each token requires a full forward pass through the large model, making generation slow.

### Speculative Decoding

With speculation:
```
t0: Draft model generates 3 tokens quickly (15ms)
t1: Target model verifies all 3 in parallel (55ms)
t2: Accept 2 tokens, reject 1, resample (5ms)
Total: 75ms for 2 tokens = 37.5ms/token (1.3x speedup)
```

**Best case:** If all tokens accepted = 2-3x speedup
**Worst case:** If all rejected = same as normal (no slowdown)

## Algorithm

### Basic Speculative Decoding

```python
def speculative_decode(target_model, draft_model, prompt, n_speculate=4):
    tokens = prompt

    while not done:
        # Step 1: Draft model generates K tokens quickly
        draft_tokens = []
        draft_probs = []
        for k in range(n_speculate):
            token, prob = draft_model.generate_one(tokens + draft_tokens)
            draft_tokens.append(token)
            draft_probs.append(prob)

        # Step 2: Target model verifies ALL tokens in ONE forward pass
        # Input: [tokens, draft_token[0], draft_token[1], ..., draft_token[K-1]]
        target_probs = target_model.forward_all(tokens + draft_tokens)

        # Step 3: Accept/reject tokens using probability comparison
        accepted = 0
        for k in range(n_speculate):
            p_draft = draft_probs[k]
            p_target = target_probs[k]

            # Accept if target assigns higher/similar probability
            if sample_acceptance(p_draft, p_target):
                tokens.append(draft_tokens[k])
                accepted += 1
            else:
                # Reject: resample from adjusted distribution
                token = resample_adjusted(p_target, p_draft)
                tokens.append(token)
                break  # Stop accepting after first rejection

        # Step 4: If all accepted, generate one more token
        if accepted == n_speculate:
            token = target_model.generate_one(tokens)
            tokens.append(token)

    return tokens
```

### Key Insight

**Parallel verification:** The target model can verify K tokens in a single forward pass by treating them as a batch with sequence length K. This is much faster than K sequential forward passes.

## Architecture

### Component Structure

```
rullur-executor/src/
├── generation/
│   ├── mod.rs                    # Existing generation
│   ├── speculative.rs            # NEW: Speculative decoding
│   └── draft_model.rs            # NEW: Draft model abstraction
```

### Core Types

```rust
/// Speculative decoding configuration
pub struct SpeculativeConfig {
    /// Number of tokens to speculate ahead
    pub n_speculate: usize,

    /// Draft model to use
    pub draft_model: DraftModel,

    /// Acceptance threshold (for adaptive speculation)
    pub acceptance_threshold: f32,

    /// Enable adaptive speculation
    pub adaptive: bool,
}

/// Draft model abstraction
pub enum DraftModel {
    /// Use a smaller version of the same model
    SmallerModel(Box<dyn Model>),

    /// Use early exit from same model (exit at layer N)
    EarlyExit { exit_layer: usize },

    /// Use cached model with aggressive quantization
    QuantizedCache,
}

/// Verification result
pub struct VerificationResult {
    /// Number of tokens accepted
    pub accepted: usize,

    /// Resampled token (if any rejection occurred)
    pub resampled_token: Option<u32>,

    /// Acceptance rate for adaptive speculation
    pub acceptance_rate: f32,
}
```

### API Design

```rust
impl Generator {
    /// Generate with speculative decoding
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        config: SpeculativeConfig,
        sampling: SamplingConfig,
        max_tokens: usize,
    ) -> Result<Vec<u32>> {
        // Implementation
    }

    /// Verify draft tokens in parallel
    fn verify_tokens(
        &mut self,
        context: &[u32],
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
    ) -> Result<VerificationResult> {
        // Implementation
    }

    /// Resample from adjusted distribution
    fn resample_adjusted(
        &self,
        target_probs: &[f32],
        draft_probs: &[f32],
    ) -> u32 {
        // Implementation
    }
}
```

## Implementation Plan

### Phase 1: Basic Speculative Decoding (Week 1)

**Tasks:**
1. Create `speculative.rs` module
2. Implement draft model abstraction (start with smaller model)
3. Implement basic acceptance/rejection logic
4. Test with dummy models
5. Benchmark vs standard generation

**Expected result:** Working speculative decoding with configurable draft model

### Phase 2: Optimization (Week 1-2)

**Tasks:**
1. Optimize parallel verification (batch processing)
2. Implement efficient KV cache management
3. Profile and optimize hot paths
4. Add metrics and monitoring

**Expected result:** Achieve 1.5-2x speedup

### Phase 3: Adaptive Speculation (Week 2)

**Tasks:**
1. Track acceptance rates
2. Dynamically adjust `n_speculate`
3. Fall back to standard generation if acceptance too low
4. Implement heuristics for when to use speculation

**Expected result:** Reliable 2-3x speedup across different scenarios

## Technical Details

### Acceptance Criterion

The key to maintaining correctness is the acceptance test:

```rust
fn should_accept(draft_prob: f32, target_prob: f32, token: u32, rng: &mut impl Rng) -> bool {
    // Accept with probability min(1, target_prob / draft_prob)
    let acceptance_prob = (target_prob / draft_prob).min(1.0);
    rng.gen::<f32>() < acceptance_prob
}
```

This ensures the output distribution matches the target model exactly.

### Adjusted Resampling

When rejecting, we must resample from an adjusted distribution:

```rust
fn resample_adjusted(
    target_probs: &[f32],
    draft_probs: &[f32],
    rng: &mut impl Rng,
) -> u32 {
    // Adjusted probability: max(0, target_prob - draft_prob)
    let mut adjusted_probs: Vec<f32> = target_probs
        .iter()
        .zip(draft_probs.iter())
        .map(|(&p_t, &p_d)| (p_t - p_d).max(0.0))
        .collect();

    // Renormalize
    let sum: f32 = adjusted_probs.iter().sum();
    adjusted_probs.iter_mut().for_each(|p| *p /= sum);

    // Sample from adjusted distribution
    sample_categorical(&adjusted_probs, rng)
}
```

### KV Cache Management

**Challenge:** Managing KV cache for both draft and target models

**Solution:**
```rust
struct SpeculativeKVCache {
    // Target model cache (ground truth)
    target_cache: KVCache,

    // Draft model cache (speculative)
    draft_cache: KVCache,
}

impl SpeculativeKVCache {
    fn rollback(&mut self, accepted: usize) {
        // Keep only accepted tokens in target cache
        self.target_cache.truncate_to(accepted);

        // Reset draft cache
        self.draft_cache.clear();
    }
}
```

### Batch Processing

**Key optimization:** Verify all K tokens in one forward pass

```rust
fn verify_batch(
    &mut self,
    context: &[u32],
    draft_tokens: &[u32],  // [K tokens]
) -> Result<Vec<Vec<f32>>> {  // Returns [K probability distributions]
    // Create input sequence: [context, draft[0], draft[1], ..., draft[K-1]]
    let full_sequence = [context, draft_tokens].concat();

    // Single forward pass with sequence length = context.len() + K
    let logits = self.target_model.forward(&full_sequence)?;

    // Extract probability distributions for each position
    // We want probs for positions [context.len(), context.len()+1, ..., context.len()+K-1]
    let probs: Vec<Vec<f32>> = logits[context.len()..]
        .iter()
        .map(|logit| softmax(logit))
        .collect();

    Ok(probs)
}
```

## Performance Expectations

### Theoretical Analysis

**Variables:**
- `t_draft`: Time for draft model to generate 1 token
- `t_target`: Time for target model to generate 1 token
- `K`: Number of speculated tokens
- `α`: Acceptance rate

**Standard generation (N tokens):**
```
Time = N * t_target
```

**Speculative generation (N tokens):**
```
Time = (N / (α*K)) * (K*t_draft + t_target)
```

**Speedup:**
```
Speedup = N*t_target / [(N/(α*K)) * (K*t_draft + t_target)]
        = (α*K*t_target) / (K*t_draft + t_target)
```

**Example scenarios:**

| Scenario | t_draft | t_target | K | α | Speedup |
|----------|---------|----------|---|---|---------|
| Ideal | 5ms | 50ms | 4 | 0.8 | 2.5x |
| Good | 10ms | 50ms | 4 | 0.7 | 1.9x |
| Moderate | 10ms | 50ms | 4 | 0.5 | 1.4x |
| Poor | 15ms | 50ms | 4 | 0.3 | 1.1x |

### Practical Expectations

**Best case (high acceptance):**
- Acceptance rate: 70-80%
- Speedup: 2-3x
- Use case: Simple continuations, repetitive text

**Average case:**
- Acceptance rate: 50-60%
- Speedup: 1.5-2x
- Use case: General text generation

**Worst case (low acceptance):**
- Acceptance rate: <40%
- Speedup: 1.1-1.3x
- Use case: Complex reasoning, code generation
- Fallback: Disable speculation

## Draft Model Options

### Option 1: Smaller Model

Use a genuinely smaller model (e.g., 1B for drafting 7B target):

**Pros:**
- Fast draft generation (5-10ms)
- Independent training
- Can be highly optimized

**Cons:**
- Need to load two models
- Memory overhead
- May have poor acceptance rate

### Option 2: Early Exit

Exit the same model at an earlier layer:

**Pros:**
- No additional model loading
- Shares KV cache partially
- Good acceptance rate

**Cons:**
- Still relatively slow draft
- Complex implementation

### Option 3: Quantized Draft

Use INT4/INT8 quantized version of same model:

**Pros:**
- 4-8x faster draft
- Same architecture = good acceptance
- Lower memory

**Cons:**
- Need quantization support
- Slight quality degradation

**Recommendation:** Start with Option 1 (smaller model) for simplicity, add others later.

## Integration Points

### Executor Integration

```rust
// In rullur-executor/src/generation/mod.rs

pub struct GenerationConfig {
    pub sampling: SamplingConfig,
    pub max_tokens: usize,

    // NEW: Speculative decoding
    pub speculative: Option<SpeculativeConfig>,
}

impl Executor {
    pub fn generate(&mut self, prompt: &[u32], config: GenerationConfig) -> Result<Vec<u32>> {
        match config.speculative {
            Some(spec_config) => self.generate_speculative(prompt, config, spec_config),
            None => self.generate_standard(prompt, config),
        }
    }
}
```

### Model Loader Integration

```rust
// Support loading draft model alongside target model

pub struct ModelPair {
    pub target: Box<dyn Model>,
    pub draft: Option<Box<dyn Model>>,
}

impl ModelLoader {
    pub fn load_with_draft(
        target_path: &Path,
        draft_path: Option<&Path>,
    ) -> Result<ModelPair> {
        // Implementation
    }
}
```

## Testing Strategy

### Unit Tests

1. **Acceptance logic:**
   - Test acceptance probability calculation
   - Test adjusted resampling
   - Verify distribution correctness

2. **KV cache:**
   - Test rollback logic
   - Verify cache consistency

3. **Verification:**
   - Test batch processing
   - Test with different K values

### Integration Tests

1. **End-to-end generation:**
   - Generate with speculation enabled
   - Compare output distribution with standard generation
   - Verify identical results (statistically)

2. **Performance:**
   - Benchmark with different draft models
   - Measure acceptance rates
   - Verify speedup targets

### Correctness Validation

**Key property:** Output distribution must match standard generation exactly.

**Validation method:**
```rust
#[test]
fn test_distribution_equivalence() {
    let prompt = tokenize("Hello world");
    let n_samples = 1000;

    // Generate with standard
    let standard_samples = (0..n_samples)
        .map(|_| generate_standard(&prompt))
        .collect::<Vec<_>>();

    // Generate with speculation
    let speculative_samples = (0..n_samples)
        .map(|_| generate_speculative(&prompt))
        .collect::<Vec<_>>();

    // Test distributions are statistically identical
    assert_distributions_equal(standard_samples, speculative_samples);
}
```

## Metrics and Monitoring

### Key Metrics

```rust
pub struct SpeculativeMetrics {
    /// Average tokens accepted per speculation round
    pub avg_accepted: f32,

    /// Acceptance rate (0-1)
    pub acceptance_rate: f32,

    /// Speedup vs standard generation
    pub speedup: f32,

    /// Time spent in draft generation
    pub draft_time_ms: f64,

    /// Time spent in verification
    pub verification_time_ms: f64,

    /// Number of rollbacks
    pub rollbacks: usize,
}
```

### Logging

```rust
info!(
    "Speculative decoding: accepted {}/{} tokens ({}% rate), {:.2}x speedup",
    accepted, total, acceptance_rate * 100.0, speedup
);

debug!(
    "Draft: {:.1}ms, Verify: {:.1}ms, Total: {:.1}ms",
    draft_time_ms, verify_time_ms, total_time_ms
);
```

## Success Criteria

**Must have:**
- ✅ Correct output distribution (matches standard generation)
- ✅ No slowdown in worst case
- ✅ 1.5x speedup in average case
- ✅ All tests passing

**Should have:**
- ✅ 2x speedup in good cases
- ✅ Adaptive speculation based on acceptance rate
- ✅ Configurable draft model
- ✅ Comprehensive metrics

**Nice to have:**
- ✅ 3x speedup in best cases
- ✅ Multiple draft model options
- ✅ Automatic draft model selection
- ✅ Production-ready monitoring

## Timeline

**Week 1 (Days 1-3):**
- Design and architecture ✅
- Basic implementation
- Unit tests

**Week 1 (Days 4-5):**
- Integration with executor
- End-to-end testing
- Initial benchmarks

**Week 2 (Days 1-3):**
- Optimization pass
- Adaptive speculation
- Performance tuning

**Week 2 (Days 4-5):**
- Documentation
- Production readiness
- Final validation

**Total: 2 weeks**

## References

- Original paper: "Fast Inference from Transformers via Speculative Decoding" (Chen et al., 2023)
- Medusa: Multiple decoding heads for speculation
- Speculative sampling: Maintaining correctness via rejection sampling
- SpecInfer: System-level optimizations

---

**Status:** Design complete ✅
**Next:** Implement basic speculative decoding module
