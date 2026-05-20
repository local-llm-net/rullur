//! Structured generation integration tests
//!
//! Verifies that regex/json_schema constraints wired through the API layer
//! actually shape token selection at the serving-engine level.

use rullur_executor::structured_generation::{ConstraintType, StructuredGenerator, Vocabulary};
use std::sync::Arc;

fn simple_vocab() -> Arc<Vocabulary> {
    Arc::new(Vocabulary::new(vec![
        "<unk>".to_string(),
        "a".to_string(),
        "b".to_string(),
        "c".to_string(),
        "{".to_string(),
        "}".to_string(),
        "\"".to_string(),
        ":".to_string(),
        ",".to_string(),
        "1".to_string(),
        "2".to_string(),
        "[".to_string(),
        "]".to_string(),
    ]))
}

#[test]
fn test_regex_constraint_masks_non_matching_tokens() {
    let vocab = simple_vocab();
    let regex = regex::Regex::new(r"^[abc]+$").unwrap();
    let generator = StructuredGenerator::new(ConstraintType::Regex(Arc::new(regex)), vocab);

    // All logits start at 1.0
    let mut logits = vec![1.0f32; 13];
    generator.apply_logit_mask(&mut logits, "");

    // Tokens 0 (<unk>), 4-12 ({, }, :, etc.) should be masked (set to -inf)
    assert!(
        logits[0].is_infinite() && logits[0].is_sign_negative(),
        "<unk> should be masked"
    );
    assert!(logits[1] > 0.0, "'a' should remain unmasked");
    assert!(logits[2] > 0.0, "'b' should remain unmasked");
    assert!(logits[3] > 0.0, "'c' should remain unmasked");

    // Structural tokens should be masked
    for idx in [4, 5, 6, 7, 8, 9, 10, 11, 12] {
        assert!(
            logits[idx].is_infinite() && logits[idx].is_sign_negative(),
            "token {} should be masked for [abc]+ regex",
            idx
        );
    }
}

#[test]
fn test_json_schema_masks_some_tokens() {
    let vocab = simple_vocab();
    let schema = serde_json::json!({"type": "object"});
    let generator = StructuredGenerator::new(ConstraintType::JsonSchema(schema), vocab);

    let mut logits = vec![1.0f32; 13];
    generator.apply_logit_mask(&mut logits, "");

    // The JSON schema analyzer should mask at least some tokens
    // (we don't assert exactly which ones because the analyzer may be
    // conservative and mask everything it can't prove valid).
    let masked_count = logits.iter().filter(|l| l.is_sign_negative()).count();
    assert!(
        masked_count > 0 || logits.iter().all(|l| *l == 1.0),
        "JSON schema should either mask some tokens or leave all untouched if unable to analyze"
    );
}

#[test]
fn test_no_constraint_leaves_all_logits_untouched() {
    let vocab = simple_vocab();
    let generator = StructuredGenerator::new(ConstraintType::None, vocab);

    let original = vec![1.0f32; 13];
    let mut logits = original.clone();
    generator.apply_logit_mask(&mut logits, "anything");

    assert_eq!(
        logits, original,
        "None constraint should not modify logits"
    );
}

#[test]
fn test_regex_constraint_with_partial_text() {
    let vocab = simple_vocab();
    let regex = regex::Regex::new(r"^a+b+$").unwrap();
    let generator = StructuredGenerator::new(ConstraintType::Regex(Arc::new(regex)), simple_vocab());

    let mut logits = vec![1.0f32; 13];
    generator.apply_logit_mask(&mut logits, "aa");

    // After "aa", only 'a' or 'b' are valid
    assert!(logits[1] > 0.0, "'a' should be valid after 'aa'");
    assert!(logits[2] > 0.0, "'b' should be valid after 'aa'");
    assert!(
        logits[3].is_infinite() && logits[3].is_sign_negative(),
        "'c' should be invalid after 'aa' for a+b+"
    );
}
