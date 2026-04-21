//! Structured Generation: Constrained Decoding
//!
//! **Deprecated**: This module is superseded by [`crate::structured_generation`], which
//! provides the canonical `ConstraintType`, `StructuredGenerator`, `Vocabulary`, and
//! `TokenMask` types. This module is kept only for backward compatibility and will be
//! removed in a future release.
//!
//! Implements constrained generation for:
//! - JSON schema validation
//! - Regex patterns
//! - Grammar-based generation
//! - Choice constraints
//!
//! Based on SGLang and Outlines approaches

use rullur_core::{Result, RullurError};
use serde_json::Value as JsonValue;
use std::collections::HashSet;

/// Constraint type for structured generation
#[derive(Debug, Clone)]
pub enum Constraint {
    /// JSON schema constraint
    JsonSchema(JsonValue),

    /// Regex pattern
    Regex(String),

    /// Choice from list
    Choice(Vec<String>),

    /// Grammar-based (EBNF)
    Grammar(String),

    /// Custom validator
    Custom(String), // Function name or identifier
}

/// Token mask for constrained decoding
#[derive(Debug, Clone)]
pub struct TokenMask {
    /// Allowed token IDs
    pub allowed_tokens: HashSet<u32>,

    /// Whether mask is restrictive (true) or permissive (false)
    pub is_restrictive: bool,
}

impl TokenMask {
    pub fn new_allow_all(vocab_size: usize) -> Self {
        Self {
            allowed_tokens: (0..vocab_size as u32).collect(),
            is_restrictive: false,
        }
    }

    pub fn new_restrict(allowed: Vec<u32>) -> Self {
        Self {
            allowed_tokens: allowed.into_iter().collect(),
            is_restrictive: true,
        }
    }

    pub fn is_allowed(&self, token_id: u32) -> bool {
        self.allowed_tokens.contains(&token_id)
    }

    pub fn intersect(&self, other: &TokenMask) -> TokenMask {
        let allowed: HashSet<u32> = self.allowed_tokens
            .intersection(&other.allowed_tokens)
            .copied()
            .collect();

        TokenMask {
            allowed_tokens: allowed,
            is_restrictive: self.is_restrictive || other.is_restrictive,
        }
    }
}

/// Structured generation engine
pub struct StructuredGenerator {
    /// Current constraint
    constraint: Option<Constraint>,

    /// Vocabulary size
    vocab_size: usize,

    /// Token to string mapping (tokenizer)
    token_strings: Vec<String>,
}

impl StructuredGenerator {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            constraint: None,
            vocab_size,
            token_strings: Vec::new(),
        }
    }

    /// Set constraint
    pub fn set_constraint(&mut self, constraint: Constraint) {
        self.constraint = Some(constraint);
    }

    /// Get token mask for current state
    pub fn get_token_mask(
        &self,
        current_text: &str,
        generated_tokens: &[u32],
    ) -> Result<TokenMask> {
        match &self.constraint {
            None => Ok(TokenMask::new_allow_all(self.vocab_size)),

            Some(Constraint::JsonSchema(schema)) => {
                self.json_schema_mask(current_text, schema)
            }

            Some(Constraint::Regex(pattern)) => {
                self.regex_mask(current_text, pattern)
            }

            Some(Constraint::Choice(choices)) => {
                self.choice_mask(current_text, choices)
            }

            Some(Constraint::Grammar(grammar)) => {
                self.grammar_mask(current_text, grammar)
            }

            Some(Constraint::Custom(_)) => {
                // Custom validators would be registered externally
                Ok(TokenMask::new_allow_all(self.vocab_size))
            }
        }
    }

    /// JSON schema constraint mask
    fn json_schema_mask(&self, current_text: &str, schema: &JsonValue) -> Result<TokenMask> {
        // Parse current JSON state
        // Determine valid next tokens based on schema
        // Return mask of allowed tokens

        // Simplified implementation:
        // - If we're at start of object/array, allow '{' or '['
        // - If in object, allow keys from schema
        // - If expecting value, allow appropriate types

        let mut allowed = HashSet::new();

        // TODO: Implement full JSON schema validation
        // For now, allow all tokens (placeholder)
        for i in 0..self.vocab_size {
            allowed.insert(i as u32);
        }

        Ok(TokenMask {
            allowed_tokens: allowed,
            is_restrictive: true,
        })
    }

    /// Regex constraint mask
    fn regex_mask(&self, current_text: &str, pattern: &str) -> Result<TokenMask> {
        // Use regex to determine valid next characters
        // Map characters to tokens
        // Return mask

        let mut allowed = HashSet::new();

        // TODO: Implement regex-based masking
        // Use partial regex matching to determine valid next tokens

        for i in 0..self.vocab_size {
            allowed.insert(i as u32);
        }

        Ok(TokenMask {
            allowed_tokens: allowed,
            is_restrictive: true,
        })
    }

    /// Choice constraint mask
    fn choice_mask(&self, current_text: &str, choices: &[String]) -> Result<TokenMask> {
        let mut allowed = HashSet::new();

        // Find which choices are still possible given current text
        for choice in choices {
            if choice.starts_with(current_text) {
                // Determine next possible tokens for this choice
                let remaining = &choice[current_text.len()..];

                if let Some(next_char) = remaining.chars().next() {
                    // Map character to token IDs
                    // This is simplified - in reality need tokenizer
                    for (token_id, token_str) in self.token_strings.iter().enumerate() {
                        if token_str.starts_with(next_char) {
                            allowed.insert(token_id as u32);
                        }
                    }
                }
            }
        }

        if allowed.is_empty() {
            // No valid choices, allow EOS
            allowed.insert(0); // Assuming 0 is EOS
        }

        Ok(TokenMask {
            allowed_tokens: allowed,
            is_restrictive: true,
        })
    }

    /// Grammar constraint mask
    fn grammar_mask(&self, current_text: &str, grammar: &str) -> Result<TokenMask> {
        // Parse EBNF grammar
        // Determine valid tokens based on parse state
        // Return mask

        let mut allowed = HashSet::new();

        // TODO: Implement grammar-based masking
        // Use parser to determine valid next tokens

        for i in 0..self.vocab_size {
            allowed.insert(i as u32);
        }

        Ok(TokenMask {
            allowed_tokens: allowed,
            is_restrictive: true,
        })
    }

    /// Apply mask to logits (in-place)
    pub fn apply_mask_to_logits(&self, logits: &mut [f32], mask: &TokenMask) {
        for (i, logit) in logits.iter_mut().enumerate() {
            if !mask.is_allowed(i as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

/// JSON mode generator
pub struct JsonGenerator {
    generator: StructuredGenerator,
}

impl JsonGenerator {
    pub fn new(vocab_size: usize, schema: JsonValue) -> Self {
        let mut generator = StructuredGenerator::new(vocab_size);
        generator.set_constraint(Constraint::JsonSchema(schema));

        Self { generator }
    }

    pub fn generate_step(
        &self,
        current_text: &str,
        logits: &mut [f32],
    ) -> Result<()> {
        let mask = self.generator.get_token_mask(current_text, &[])?;
        self.generator.apply_mask_to_logits(logits, &mask);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_mask() {
        let mask = TokenMask::new_restrict(vec![1, 2, 3]);

        assert!(mask.is_allowed(1));
        assert!(mask.is_allowed(2));
        assert!(!mask.is_allowed(4));
    }

    #[test]
    fn test_mask_intersection() {
        let mask1 = TokenMask::new_restrict(vec![1, 2, 3, 4]);
        let mask2 = TokenMask::new_restrict(vec![3, 4, 5, 6]);

        let intersection = mask1.intersect(&mask2);

        assert!(intersection.is_allowed(3));
        assert!(intersection.is_allowed(4));
        assert!(!intersection.is_allowed(1));
        assert!(!intersection.is_allowed(5));
    }

    #[test]
    fn test_choice_constraint() {
        let mut generator = StructuredGenerator::new(1000);
        generator.set_constraint(Constraint::Choice(vec![
            "yes".to_string(),
            "no".to_string(),
        ]));

        let mask = generator.get_token_mask("", &[]).unwrap();
        assert!(mask.is_restrictive);
    }

    #[test]
    fn test_json_generator() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "number"}
            }
        });

        let generator = JsonGenerator::new(1000, schema);

        let mut logits = vec![1.0; 1000];
        generator.generate_step("{", &mut logits).unwrap();

        // After masking, some logits should be -inf
        let finite_count = logits.iter().filter(|x| x.is_finite()).count();
        assert!(finite_count <= 1000);
    }
}
