//! DFA-based token mask engine for structured generation
//!
//! Compiles regex constraints into a deterministic finite automaton (DFA)
//! and lazily caches per-state token validity masks. This replaces the
//! O(vocab_size) per-step token filtering with O(1) DFA state lookups,
//! dramatically improving structured generation throughput.
//!
//! Inspired by XGrammar's FSM-based constrained decoding.

use regex_automata::dfa::dense::DFA;
use regex_automata::dfa::Automaton;
use regex_automata::util::primitives::StateID;
use std::collections::HashMap;
use std::sync::Arc;

/// Compiled DFA engine for fast token masking.
///
/// Lazily caches token masks per DFA state encountered during generation.
/// During generation, token masking is a single cache lookup per step.
pub struct DfaEngine {
    /// The compiled DFA
    dfa: DFA<Vec<u32>>,
    /// Token ID to bytes mapping
    token_bytes: Vec<Vec<u8>>,
    /// Vocabulary size
    vocab_size: usize,
}

impl DfaEngine {
    /// Create a new DFA engine from a regex pattern and vocabulary.
    ///
    /// # Arguments
    /// * `pattern` - Regex pattern string
    /// * `token_bytes` - Byte representation of each vocabulary token (indexed by token ID)
    ///
    /// Returns `Ok(DfaEngine)` on success, or an error if the pattern is invalid.
    pub fn from_regex(pattern: &str, token_bytes: Vec<Vec<u8>>) -> Result<Self, String> {
        let dfa = DFA::new(pattern)
            .map_err(|e| format!("Failed to compile DFA for pattern '{}': {}", pattern, e))?;

        let vocab_size = token_bytes.len();

        Ok(Self {
            dfa,
            token_bytes,
            vocab_size,
        })
    }

    /// Get the DFA start state.
    pub fn start_state(&self) -> Option<StateID> {
        // Use empty input to get the start state
        let input = regex_automata::Input::new(b"");
        self.dfa.start_state_forward(&input).ok()
    }

    /// Compute valid token IDs for a given DFA state (lazy, on-demand).
    pub fn compute_valid_tokens(&self, state: StateID) -> Vec<u32> {
        let mut valid = Vec::new();

        for (token_id, bytes) in self.token_bytes.iter().enumerate() {
            let token_id = token_id as u32;

            if bytes.is_empty() {
                valid.push(token_id);
                continue;
            }

            let mut current = state;
            let mut is_alive = true;

            for &byte in bytes {
                current = self.dfa.next_state(current, byte);
                if self.dfa.is_dead_state(current) {
                    is_alive = false;
                    break;
                }
            }

            if is_alive {
                valid.push(token_id);
            }
        }

        valid.sort_unstable();
        valid.dedup();
        valid
    }

    /// Compute the next DFA state after processing a token.
    ///
    /// Returns `None` if the transition leads to a dead state.
    pub fn next_state(&self, state: StateID, token_id: u32) -> Option<StateID> {
        let bytes = self.token_bytes.get(token_id as usize)?;
        if bytes.is_empty() {
            return Some(state);
        }

        let mut current = state;
        for &byte in bytes {
            current = self.dfa.next_state(current, byte);
            if self.dfa.is_dead_state(current) {
                return None;
            }
        }

        Some(current)
    }

    /// Check if a DFA state is an accept (match) state.
    pub fn is_match_state(&self, state: StateID) -> bool {
        self.dfa.is_match_state(state)
    }

    /// Check if a DFA state is a dead (reject) state.
    pub fn is_dead_state(&self, state: StateID) -> bool {
        self.dfa.is_dead_state(state)
    }

    /// Run bytes through the DFA from the start state and return the final state.
    ///
    /// Returns `None` if the text leads to a dead state.
    pub fn run_to_state(&self, bytes: &[u8]) -> Option<StateID> {
        let start = self.start_state()?;
        let mut current = start;
        for &byte in bytes {
            current = self.dfa.next_state(current, byte);
            if self.dfa.is_dead_state(current) {
                return None;
            }
        }
        Some(current)
    }

    /// Get vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// DFA-based structured generator with lazy state-mask caching.
///
/// Wraps a `DfaEngine` and tracks the current DFA state across tokens,
/// providing fast token masking via an on-demand computed state cache.
pub struct DfaGenerator {
    engine: Arc<DfaEngine>,
    current_state: parking_lot::Mutex<StateID>,
    /// Lazy cache: DFA state -> sorted valid token IDs
    state_cache: parking_lot::Mutex<HashMap<StateID, Vec<u32>>>,
}

impl DfaGenerator {
    /// Create a new DFA generator from an engine.
    pub fn new(engine: Arc<DfaEngine>) -> Option<Self> {
        let start = engine.start_state()?;
        Some(Self {
            engine,
            current_state: parking_lot::Mutex::new(start),
            state_cache: parking_lot::Mutex::new(HashMap::new()),
        })
    }

    /// Get valid next token IDs for the current DFA state (cached).
    pub fn get_valid_tokens(&self) -> Vec<u32> {
        let state = *self.current_state.lock();
        let mut cache = self.state_cache.lock();
        cache
            .entry(state)
            .or_insert_with(|| self.engine.compute_valid_tokens(state))
            .clone()
    }

    /// Apply a logit mask for the current state.
    pub fn apply_logit_mask(&self, logits: &mut [f32]) {
        let valid = self.get_valid_tokens();
        let valid_set: std::collections::HashSet<u32> = valid.into_iter().collect();
        for (token_id, logit) in logits.iter_mut().enumerate() {
            if !valid_set.contains(&(token_id as u32)) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Advance the DFA state by consuming a token.
    ///
    /// Returns `true` if the token was valid (state advanced), `false` otherwise.
    pub fn advance(&self, token_id: u32) -> bool {
        let state = *self.current_state.lock();
        if let Some(next) = self.engine.next_state(state, token_id) {
            *self.current_state.lock() = next;
            true
        } else {
            false
        }
    }

    /// Check if the current state is a match (complete).
    pub fn is_complete(&self) -> bool {
        let state = *self.current_state.lock();
        self.engine.is_match_state(state)
    }

    /// Reset to start state.
    pub fn reset(&self) {
        if let Some(start) = self.engine.start_state() {
            *self.current_state.lock() = start;
        }
    }

    /// Get the current DFA state.
    pub fn current_state(&self) -> StateID {
        *self.current_state.lock()
    }
}

/// Cache of compiled DFA engines keyed by regex pattern.
pub struct DfaCache {
    cache: parking_lot::Mutex<HashMap<String, Arc<DfaEngine>>>,
}

impl DfaCache {
    /// Create a new empty cache.
    pub fn new() -> Self {
        Self {
            cache: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    /// Get or compile a DFA engine for the given pattern.
    pub fn get_or_compile(
        &self,
        pattern: &str,
        token_bytes: Vec<Vec<u8>>,
    ) -> Result<Arc<DfaEngine>, String> {
        {
            let cache = self.cache.lock();
            if let Some(engine) = cache.get(pattern) {
                return Ok(Arc::clone(engine));
            }
        }

        let engine = Arc::new(DfaEngine::from_regex(pattern, token_bytes)?);
        let mut cache = self.cache.lock();
        cache.insert(pattern.to_string(), Arc::clone(&engine));
        Ok(engine)
    }
}

impl Default for DfaCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_tokens() -> Vec<Vec<u8>> {
        vec![
            b"hello".to_vec(),    // 0
            b"world".to_vec(),    // 1
            b"123".to_vec(),      // 2
            b"456".to_vec(),      // 3
            b"hello123".to_vec(), // 4
        ]
    }

    #[test]
    fn test_dfa_engine_creation() {
        let tokens = create_test_tokens();
        let engine = DfaEngine::from_regex(r"^\d+$", tokens);
        assert!(engine.is_ok());
    }

    #[test]
    fn test_dfa_valid_tokens_digits() {
        let tokens = create_test_tokens();
        let engine = DfaEngine::from_regex(r"^\d+$", tokens).unwrap();

        let start = engine.start_state().unwrap();
        let valid = engine.compute_valid_tokens(start);

        // "123" and "456" should be valid starts for ^\d+$
        assert!(valid.contains(&2)); // "123"
        assert!(valid.contains(&3)); // "456"

        // "hello" and "world" should not be valid
        assert!(!valid.contains(&0)); // "hello"
        assert!(!valid.contains(&1)); // "world"
    }

    #[test]
    fn test_dfa_generator_advance() {
        let tokens = create_test_tokens();
        let engine = Arc::new(DfaEngine::from_regex(r"^\d+$", tokens).unwrap());
        let gen = DfaGenerator::new(engine).unwrap();

        // From start, "123" should be valid
        let valid = gen.get_valid_tokens();
        assert!(valid.contains(&2));

        // Advance with "123"
        assert!(gen.advance(2));
    }

    #[test]
    fn test_dfa_generator_logit_mask() {
        let tokens = create_test_tokens();
        let engine = Arc::new(DfaEngine::from_regex(r"^\d+$", tokens).unwrap());
        let gen = DfaGenerator::new(engine).unwrap();

        let mut logits = vec![1.0; 5];
        gen.apply_logit_mask(&mut logits);

        // Non-digit tokens should be masked
        assert_eq!(logits[0], f32::NEG_INFINITY); // "hello"
        assert_eq!(logits[1], f32::NEG_INFINITY); // "world"

        // Digit tokens should not be masked
        assert!(logits[2] != f32::NEG_INFINITY); // "123"
        assert!(logits[3] != f32::NEG_INFINITY); // "456"
    }

    #[test]
    fn test_dfa_cache() {
        let tokens = create_test_tokens();
        let cache = DfaCache::new();

        let engine1 = cache.get_or_compile(r"^\d+$", tokens.clone());
        assert!(engine1.is_ok());

        let engine2 = cache.get_or_compile(r"^\d+$", tokens);
        assert!(engine2.is_ok());

        // Should return the same cached engine
        assert!(Arc::ptr_eq(&engine1.unwrap(), &engine2.unwrap()));
    }
}
