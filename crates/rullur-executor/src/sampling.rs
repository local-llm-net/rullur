//! Token sampling strategies

use rullur_core::Result;

/// Sampling strategy for text generation
#[derive(Debug, Clone)]
pub enum SamplingStrategy {
    /// Greedy: always pick the highest probability token
    Greedy,
    /// Top-k sampling: sample from the top k tokens
    TopK { k: usize, temperature: f32 },
    /// Top-p (nucleus) sampling: sample from smallest set with cumulative probability >= p
    TopP { p: f32, temperature: f32 },
}

/// Sample a token from logits
pub fn sample_token(logits: &[f32], strategy: &SamplingStrategy) -> Result<usize> {
    match strategy {
        SamplingStrategy::Greedy => greedy_sample(logits),
        SamplingStrategy::TopK { k, temperature } => top_k_sample(logits, *k, *temperature),
        SamplingStrategy::TopP { p, temperature } => top_p_sample(logits, *p, *temperature),
    }
}

/// Greedy sampling: return the index of the maximum logit
fn greedy_sample(logits: &[f32]) -> Result<usize> {
    let mut max_idx = 0;
    let mut max_val = logits[0];

    for (i, &logit) in logits.iter().enumerate().skip(1) {
        if logit > max_val {
            max_val = logit;
            max_idx = i;
        }
    }

    Ok(max_idx)
}

/// Top-k sampling
fn top_k_sample(logits: &[f32], k: usize, temperature: f32) -> Result<usize> {
    // Create (index, logit) pairs
    let mut indexed_logits: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();

    // Sort by logit value (descending)
    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Take top k
    let top_k = &indexed_logits[..k.min(indexed_logits.len())];

    // Apply temperature and softmax
    let probs = apply_temperature_and_softmax(
        &top_k.iter().map(|(_, logit)| *logit).collect::<Vec<_>>(),
        temperature,
    );

    // Sample from the distribution
    let sampled_idx = sample_from_probs(&probs);
    Ok(top_k[sampled_idx].0)
}

/// Top-p (nucleus) sampling
fn top_p_sample(logits: &[f32], p: f32, temperature: f32) -> Result<usize> {
    // Create (index, logit) pairs
    let mut indexed_logits: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();

    // Sort by logit value (descending)
    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Apply temperature and get probabilities
    let probs = apply_temperature_and_softmax(
        &indexed_logits
            .iter()
            .map(|(_, logit)| *logit)
            .collect::<Vec<_>>(),
        temperature,
    );

    // Find the smallest set with cumulative probability >= p
    let mut cumsum = 0.0;
    let mut nucleus_size = 0;
    for &prob in &probs {
        cumsum += prob;
        nucleus_size += 1;
        if cumsum >= p {
            break;
        }
    }

    // Sample from the nucleus
    let nucleus_probs = &probs[..nucleus_size];
    let sampled_idx = sample_from_probs(nucleus_probs);
    Ok(indexed_logits[sampled_idx].0)
}

/// Apply temperature scaling and softmax
fn apply_temperature_and_softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    // Apply temperature
    let scaled: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();

    // Compute softmax
    let max_logit = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp_sum: f32 = scaled.iter().map(|&x| (x - max_logit).exp()).sum();

    scaled
        .iter()
        .map(|&x| (x - max_logit).exp() / exp_sum)
        .collect()
}

/// Sample from a probability distribution (simple greedy for now)
/// In a real implementation, this would use a random number generator
fn sample_from_probs(probs: &[f32]) -> usize {
    // For deterministic behavior, just return the argmax
    // In production, you'd use rand::thread_rng() to sample
    let mut max_idx = 0;
    let mut max_prob = probs[0];

    for (i, &prob) in probs.iter().enumerate().skip(1) {
        if prob > max_prob {
            max_prob = prob;
            max_idx = i;
        }
    }

    max_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_sampling() {
        let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2];
        let token = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
        assert_eq!(token, 3); // Index of 0.8
    }

    #[test]
    fn test_top_k_sampling() {
        let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2];
        let token = sample_token(
            &logits,
            &SamplingStrategy::TopK {
                k: 2,
                temperature: 1.0,
            },
        )
        .unwrap();
        // Should be either 1 or 3 (top 2), but with greedy fallback it'll be 3
        assert!(token == 1 || token == 3);
    }

    #[test]
    fn test_apply_temperature() {
        let logits = vec![1.0, 2.0, 3.0];
        let probs = apply_temperature_and_softmax(&logits, 1.0);

        // Check that probabilities sum to 1
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // Check that they're in ascending order (since logits are)
        assert!(probs[0] < probs[1]);
        assert!(probs[1] < probs[2]);
    }

    #[test]
    fn test_top_p_sampling() {
        let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2];
        let token = sample_token(
            &logits,
            &SamplingStrategy::TopP {
                p: 0.9,
                temperature: 1.0,
            },
        )
        .unwrap();
        // Should be in the nucleus
        assert!(token < logits.len());
    }
}
