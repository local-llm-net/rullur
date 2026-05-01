//! Grammar-based fast token masking engine for structured generation
//!
//! Precomputes token validity for grammar constraints by caching valid tokens
//! per parser state, replacing the O(vocab_size) per-step brute-force scan.
//!
//! The grammar engine treats each unique parser state (identified by the
//! already-matched text) as a state in an implicit finite-state machine.
//! Valid tokens for each state are computed lazily and cached.

use crate::grammar::{Grammar, GrammarParser};
use crate::structured_generation::Vocabulary;
use std::collections::HashMap;
use std::sync::Arc;

/// Fast-path engine for grammar-constrained generation.
///
/// Lazily caches token masks per parser state, indexed by the matched text.
/// On each generation step, the state key is the current partial output;
/// the engine looks up (or computes) the valid token IDs for that state.
pub struct GrammarEngine {
    /// The parsed grammar
    grammar: Grammar,
    /// Token ID to string mapping
    token_strings: Vec<String>,
    /// Vocabulary size
    vocab_size: usize,
    /// Lazy cache: matched text -> sorted valid token IDs
    state_cache: parking_lot::Mutex<HashMap<String, Vec<u32>>>,
}

impl GrammarEngine {
    /// Create a new grammar engine from an EBNF string and vocabulary.
    pub fn new(ebnf: &str, vocab: &Vocabulary) -> Result<Self, String> {
        let grammar = Grammar::parse(ebnf)?;
        let token_strings = vocab.id_to_token.clone();
        let vocab_size = vocab.size();

        Ok(Self {
            grammar,
            token_strings,
            vocab_size,
            state_cache: parking_lot::Mutex::new(HashMap::new()),
        })
    }

    /// Compute valid token IDs for a given parser state (lazy, on-demand).
    ///
    /// The `matched_text` is the key that identifies the parser state.
    pub fn compute_valid_tokens(&self, matched_text: &str) -> Vec<u32> {
        let mut parser = match GrammarParser::new(self.grammar.clone()) {
            Ok(p) => p,
            Err(_) => return (0..self.vocab_size as u32).collect(),
        };

        // Advance parser to current partial state
        if !matched_text.is_empty() {
            if !parser.consume(matched_text) {
                // Dead state: only allow EOS
                return vec![0];
            }
        }

        let valid_prefixes = parser.valid_prefixes();
        if valid_prefixes.is_empty() {
            return vec![0];
        }

        let mut allowed = Vec::new();
        for token_id in 0..self.vocab_size as u32 {
            let token_str = &self.token_strings[token_id as usize];
            if token_str.is_empty() {
                continue;
            }
            if let Some(first_ch) = token_str.chars().next() {
                if valid_prefixes.contains(&first_ch) {
                    let mut test = parser.clone();
                    if test.consume(token_str) {
                        allowed.push(token_id);
                    }
                }
            }
        }

        if allowed.is_empty() {
            allowed.push(0); // EOS
        }

        allowed.sort_unstable();
        allowed.dedup();
        allowed
    }

    /// Get valid token IDs for the current matched text (cached).
    pub fn get_valid_tokens(&self, matched_text: &str) -> Vec<u32> {
        let mut cache = self.state_cache.lock();
        cache
            .entry(matched_text.to_string())
            .or_insert_with(|| self.compute_valid_tokens(matched_text))
            .clone()
    }

    /// Check if the matched text represents a complete (accepting) state.
    pub fn is_complete(&self, matched_text: &str) -> bool {
        let mut parser = match GrammarParser::new(self.grammar.clone()) {
            Ok(p) => p,
            Err(_) => return false,
        };

        if !matched_text.is_empty() {
            if !parser.consume(matched_text) {
                return false;
            }
        }

        parser.is_complete()
    }

    /// Apply a logit mask for the current matched text.
    pub fn apply_logit_mask(&self, logits: &mut [f32], matched_text: &str) {
        let valid = self.get_valid_tokens(matched_text);
        let valid_set: std::collections::HashSet<u32> = valid.into_iter().collect();

        for (token_id, logit) in logits.iter_mut().enumerate() {
            if !valid_set.contains(&(token_id as u32)) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Get vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// Cache of compiled grammar engines keyed by EBNF string.
pub struct GrammarCache {
    cache: parking_lot::Mutex<HashMap<String, Arc<GrammarEngine>>>,
}

impl GrammarCache {
    /// Create a new empty cache.
    pub fn new() -> Self {
        Self {
            cache: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    /// Get or compile a grammar engine for the given EBNF string.
    pub fn get_or_compile(
        &self,
        ebnf: &str,
        vocab: &Vocabulary,
    ) -> Result<Arc<GrammarEngine>, String> {
        {
            let cache = self.cache.lock();
            if let Some(engine) = cache.get(ebnf) {
                return Ok(Arc::clone(engine));
            }
        }

        let engine = Arc::new(GrammarEngine::new(ebnf, vocab)?);
        let mut cache = self.cache.lock();
        cache.insert(ebnf.to_string(), Arc::clone(&engine));
        Ok(engine)
    }
}

impl Default for GrammarCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_vocab() -> Vocabulary {
        let tokens = vec![
            "hello".to_string(),
            "world".to_string(),
            "123".to_string(),
            "456".to_string(),
            "abc".to_string(),
            "def".to_string(),
            "".to_string(),
        ];
        Vocabulary::new(tokens)
    }

    #[test]
    fn test_grammar_engine_creation() {
        let vocab = create_test_vocab();
        let engine = GrammarEngine::new(r#"start ::= "hello""#, &vocab);
        assert!(engine.is_ok());
    }

    #[test]
    fn test_grammar_engine_valid_tokens() {
        let vocab = create_test_vocab();
        let engine = GrammarEngine::new(r#"start ::= "hello""#, &vocab).unwrap();

        let valid = engine.get_valid_tokens("");
        // Only "hello" should be valid
        assert!(valid.contains(&0));
        assert!(!valid.contains(&1));
    }

    #[test]
    fn test_grammar_engine_complete() {
        let vocab = create_test_vocab();
        let engine = GrammarEngine::new(r#"start ::= "hello""#, &vocab).unwrap();

        assert!(!engine.is_complete(""));
        assert!(engine.is_complete("hello"));
        assert!(!engine.is_complete("hell"));
    }

    #[test]
    fn test_grammar_engine_caching() {
        let vocab = create_test_vocab();
        let engine = GrammarEngine::new(r#"start ::= "hello" | "world""#, &vocab).unwrap();

        let valid1 = engine.get_valid_tokens("");
        let valid2 = engine.get_valid_tokens("");

        assert_eq!(valid1, valid2);
    }

    #[test]
    fn test_grammar_cache() {
        let vocab = create_test_vocab();
        let cache = GrammarCache::new();

        let engine1 = cache.get_or_compile(r#"start ::= "123""#, &vocab);
        assert!(engine1.is_ok());

        let engine2 = cache.get_or_compile(r#"start ::= "123""#, &vocab);
        assert!(engine2.is_ok());

        assert!(Arc::ptr_eq(&engine1.unwrap(), &engine2.unwrap()));
    }

    #[test]
    fn test_grammar_engine_logit_mask() {
        let vocab = create_test_vocab();
        let engine = GrammarEngine::new(r#"start ::= "hello""#, &vocab).unwrap();

        let mut logits = vec![1.0f32; vocab.size()];
        engine.apply_logit_mask(&mut logits, "");

        // Non-valid tokens should be masked
        assert_eq!(logits[1], f32::NEG_INFINITY); // "world"
        assert_eq!(logits[2], f32::NEG_INFINITY); // "123"

        // Valid token should not be masked
        assert!(logits[0] != f32::NEG_INFINITY); // "hello"
    }
}
