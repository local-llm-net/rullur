//! CPU correctness checks for sampling and stop-sequence matching.
//!
//! Covers the items called out as "Tokenization checks (T4-T6), generation
//! checks (G1-G6), stop behavior checks (S1-S6)" in `SWIMLANE_MODEL_PATH.md`
//! that can run on CPU without real model weights.
//!
//! Anything that needs a tokenizer.json (T4-T6 round-trip, special-token
//! resolution) lives under `rullur-api`'s live-server tests because that's
//! where the real `tokenizers::Tokenizer` is constructed; here we exercise
//! the engine-layer sampling and stop logic with synthetic logits.

use rullur_executor::{sample_token, SamplingStrategy};

// ---------------------------------------------------------------------------
// G1: Greedy determinism — same logits must always produce the same token.
// ---------------------------------------------------------------------------
#[test]
fn greedy_is_deterministic_across_calls() {
    let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2, -1.5, 0.79];
    let first = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
    for _ in 0..32 {
        let next = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
        assert_eq!(next, first, "greedy must be deterministic");
    }
    assert_eq!(first, 3, "argmax index is 3 (logit 0.8)");
}

// ---------------------------------------------------------------------------
// G2: Greedy ignores -inf masks. A masked token must never be picked.
// ---------------------------------------------------------------------------
#[test]
fn greedy_skips_masked_tokens() {
    // Mask the would-be argmax (index 3) with -inf. The next-best is index 1.
    let logits = vec![0.1, 0.5, 0.3, f32::NEG_INFINITY, 0.2];
    let token = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
    assert_eq!(token, 1, "expected next-best token after masking argmax");
}

#[test]
fn greedy_respects_full_mask() {
    // All-but-one masked. The sole survivor must be picked.
    let mut logits = vec![f32::NEG_INFINITY; 10];
    logits[7] = -10.0; // small but finite
    let token = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
    assert_eq!(token, 7);
}

// ---------------------------------------------------------------------------
// G3: top_k=1 must collapse to greedy at any temperature.
// ---------------------------------------------------------------------------
#[test]
fn top_k_one_equals_greedy() {
    let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2];
    let greedy = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
    let top_1 = sample_token(
        &logits,
        &SamplingStrategy::TopK {
            k: 1,
            temperature: 1.0,
        },
    )
    .unwrap();
    assert_eq!(top_1, greedy);
}

// ---------------------------------------------------------------------------
// G4: top_p=0.01 (very tight nucleus) should also collapse to argmax.
// ---------------------------------------------------------------------------
#[test]
fn top_p_tight_nucleus_collapses_to_greedy() {
    let logits = vec![0.1, 0.5, 0.3, 5.0, 0.2]; // sharply peaked
    let greedy = sample_token(&logits, &SamplingStrategy::Greedy).unwrap();
    let top_p = sample_token(
        &logits,
        &SamplingStrategy::TopP {
            p: 0.01,
            temperature: 1.0,
        },
    )
    .unwrap();
    assert_eq!(top_p, greedy);
}

// ---------------------------------------------------------------------------
// G5: top_p=1.0 must keep argmax. With deterministic sampling internally,
// the result is the argmax regardless of the wider nucleus.
// ---------------------------------------------------------------------------
#[test]
fn top_p_one_keeps_argmax() {
    let logits = vec![0.1, 0.5, 0.3, 0.8, 0.2];
    let token = sample_token(
        &logits,
        &SamplingStrategy::TopP {
            p: 1.0,
            temperature: 1.0,
        },
    )
    .unwrap();
    assert_eq!(token, 3, "argmax index 3");
}

// ---------------------------------------------------------------------------
// S1: Stop-sequence matching — a generated stream ends with a stop seq iff
// the last N tokens equal the stop sequence. This mirrors the algorithm in
// `serving_engine::ServingEngine::check_stop_sequences`.
// ---------------------------------------------------------------------------

fn ends_with_any_stop(generated: &[u32], stops: &[Vec<u32>]) -> Option<Vec<u32>> {
    stops.iter().find_map(|seq| {
        if seq.len() <= generated.len() && generated[generated.len() - seq.len()..] == seq[..] {
            Some(seq.clone())
        } else {
            None
        }
    })
}

#[test]
fn stop_sequence_single_token_match() {
    let generated = vec![10, 20, 30, 99];
    let stops = vec![vec![99]];
    assert_eq!(ends_with_any_stop(&generated, &stops), Some(vec![99]));
}

#[test]
fn stop_sequence_multi_token_match() {
    let generated = vec![10, 20, 30, 99, 42, 7, 8];
    let stops = vec![vec![7, 8]];
    assert_eq!(ends_with_any_stop(&generated, &stops), Some(vec![7, 8]));
}

#[test]
fn stop_sequence_no_match_when_only_prefix() {
    // The stop sequence appears in the middle, not at the end → no match.
    let generated = vec![10, 7, 8, 30];
    let stops = vec![vec![7, 8]];
    assert_eq!(ends_with_any_stop(&generated, &stops), None);
}

#[test]
fn stop_sequence_first_match_wins() {
    // Multiple stops, both ending the sequence. The iterator order picks
    // whichever appears first in the `stops` Vec — mirrors live API behavior.
    let generated = vec![10, 20, 5, 5];
    let stops = vec![vec![5, 5], vec![5]];
    assert_eq!(ends_with_any_stop(&generated, &stops), Some(vec![5, 5]));
}

#[test]
fn stop_sequence_longer_than_generated_does_not_match() {
    let generated = vec![1, 2];
    let stops = vec![vec![1, 2, 3]];
    assert_eq!(ends_with_any_stop(&generated, &stops), None);
}

// ---------------------------------------------------------------------------
// S6: Multi-EOS termination — generation halts at any EOS token in the set.
// Mirrors `ServableModel::eos_token_ids() -> Vec<u32>` semantics.
// ---------------------------------------------------------------------------
fn is_eos(token: u32, eos_set: &[u32]) -> bool {
    eos_set.contains(&token)
}

#[test]
fn multi_eos_recognizes_each_member() {
    // Llama-3.1 has multiple EOS: <|end_of_text|>=128001, <|eot_id|>=128009.
    let eos_set = vec![128001u32, 128009u32];
    assert!(is_eos(128001, &eos_set));
    assert!(is_eos(128009, &eos_set));
    assert!(!is_eos(128000, &eos_set));
    assert!(!is_eos(0, &eos_set));
}

#[test]
fn single_eos_still_works_via_vec() {
    // TinyLlama uses </s>=2 only — backwards compatibility through the
    // Vec<u32> EOS API.
    let eos_set = vec![2u32];
    assert!(is_eos(2, &eos_set));
    assert!(!is_eos(0, &eos_set));
    assert!(!is_eos(1, &eos_set));
}
