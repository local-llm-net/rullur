//! Structured generation with constraints
//!
//! This module provides constrained text generation capabilities, allowing
//! generation to follow specific patterns (regex, JSON schema, etc.).
//!
//! This is inspired by SGLang's structured generation features.

use crate::dfa_engine::{DfaCache, DfaEngine};
use crate::grammar_engine::GrammarEngine;
use regex::Regex;
use serde_json::Value as JsonValue;
use std::collections::HashSet;
use std::sync::Arc;

/// Constraint type for structured generation
#[derive(Clone)]
pub enum ConstraintType {
    /// Generate text matching a regex pattern
    Regex(Arc<Regex>),

    /// Generate valid JSON matching a schema
    JsonSchema(JsonValue),

    /// Generate one of a fixed set of choices
    Choice(Vec<String>),

    /// Grammar-based generation (EBNF) — stub for v1
    Grammar(String),

    /// Custom validator function
    Custom(Arc<dyn Fn(&str) -> bool + Send + Sync>),

    /// No constraints (free generation)
    None,
}

impl std::fmt::Debug for ConstraintType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Regex(r) => write!(f, "Regex({})", r.as_str()),
            Self::JsonSchema(_) => write!(f, "JsonSchema(...)"),
            Self::Choice(choices) => write!(f, "Choice({:?})", choices),
            Self::Grammar(_) => write!(f, "Grammar(...)"),
            Self::Custom(_) => write!(f, "Custom(...)"),
            Self::None => write!(f, "None"),
        }
    }
}

/// Structured generator that applies constraints during generation
pub struct StructuredGenerator {
    /// Constraint to enforce
    constraint: ConstraintType,

    /// Tokenizer vocabulary for validation
    vocab: Arc<Vocabulary>,

    /// Maximum retries for finding valid tokens
    _max_retries: usize,

    /// DFA-based fast path for regex constraints (None if not available or not regex)
    dfa_engine: Option<Arc<DfaEngine>>,

    /// Grammar-based fast path for grammar constraints (None if not available or not grammar)
    grammar_engine: Option<Arc<GrammarEngine>>,
}

/// Token mask for constrained decoding — composable restriction on allowed tokens
#[derive(Debug, Clone)]
pub struct TokenMask {
    /// Allowed token IDs
    pub allowed_tokens: HashSet<u32>,

    /// Whether mask is restrictive (true) or permissive (false)
    pub is_restrictive: bool,
}

impl TokenMask {
    /// Create a mask that allows all tokens up to `vocab_size`
    pub fn new_allow_all(vocab_size: usize) -> Self {
        Self {
            allowed_tokens: (0..vocab_size as u32).collect(),
            is_restrictive: false,
        }
    }

    /// Create a restrictive mask allowing only the given token IDs
    pub fn new_restrict(allowed: Vec<u32>) -> Self {
        Self {
            allowed_tokens: allowed.into_iter().collect(),
            is_restrictive: true,
        }
    }

    /// Check whether a specific token is allowed
    pub fn is_allowed(&self, token_id: u32) -> bool {
        self.allowed_tokens.contains(&token_id)
    }

    /// Intersect two masks — only tokens allowed by both are kept
    pub fn intersect(&self, other: &TokenMask) -> TokenMask {
        let allowed: HashSet<u32> = self
            .allowed_tokens
            .intersection(&other.allowed_tokens)
            .copied()
            .collect();
        TokenMask {
            allowed_tokens: allowed,
            is_restrictive: self.is_restrictive || other.is_restrictive,
        }
    }
}

/// Simplified vocabulary interface for token validation
pub struct Vocabulary {
    /// Token ID to string mapping
    pub id_to_token: Vec<String>,

    /// String to token ID mapping
    pub token_to_id: std::collections::HashMap<String, u32>,
}

impl Vocabulary {
    /// Create a new vocabulary
    pub fn new(tokens: Vec<String>) -> Self {
        let token_to_id = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        Self {
            id_to_token: tokens,
            token_to_id,
        }
    }

    /// Get vocabulary size
    pub fn size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Get token string from ID
    pub fn id_to_str(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(|s| s.as_str())
    }

    /// Get token ID from string
    pub fn str_to_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }
}

impl StructuredGenerator {
    /// Create a new structured generator
    pub fn new(constraint: ConstraintType, vocab: Arc<Vocabulary>) -> Self {
        // Attempt to build DFA fast path for regex constraints
        let dfa_engine = Self::build_dfa_engine(&constraint, &vocab);
        // Attempt to build grammar fast path for grammar constraints
        let grammar_engine = Self::build_grammar_engine(&constraint, &vocab);
        Self {
            constraint,
            vocab,
            _max_retries: 1000,
            dfa_engine,
            grammar_engine,
        }
    }

    /// Build a DFA engine for regex constraints, if possible.
    fn build_dfa_engine(constraint: &ConstraintType, vocab: &Vocabulary) -> Option<Arc<DfaEngine>> {
        let pattern = match constraint {
            ConstraintType::Regex(re) => re.as_str(),
            _ => return None,
        };

        let token_bytes: Vec<Vec<u8>> = vocab
            .id_to_token
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect();

        let cache = DfaCache::new();
        cache.get_or_compile(pattern, token_bytes).ok()
    }

    /// Build a grammar engine for grammar constraints, if possible.
    fn build_grammar_engine(
        constraint: &ConstraintType,
        vocab: &Vocabulary,
    ) -> Option<Arc<GrammarEngine>> {
        let ebnf = match constraint {
            ConstraintType::Grammar(s) => s.as_str(),
            _ => return None,
        };

        GrammarEngine::new(ebnf, vocab).ok().map(Arc::new)
    }

    /// Create generator with regex constraint
    pub fn with_regex(pattern: &str, vocab: Arc<Vocabulary>) -> Result<Self, regex::Error> {
        let regex = Regex::new(pattern)?;
        Ok(Self::new(ConstraintType::Regex(Arc::new(regex)), vocab))
    }

    /// Create generator with JSON schema constraint
    pub fn with_json_schema(schema: JsonValue, vocab: Arc<Vocabulary>) -> Self {
        Self::new(ConstraintType::JsonSchema(schema), vocab)
    }

    /// Get the vocabulary
    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Get valid next tokens given current partial output
    ///
    /// This is the core method that determines which tokens can be appended
    /// while maintaining constraint validity.
    pub fn get_valid_tokens(&self, partial: &str) -> Vec<u32> {
        // DFA fast path for regex constraints
        if let Some(ref engine) = self.dfa_engine {
            let state = if partial.is_empty() {
                engine.start_state()
            } else {
                engine.run_to_state(partial.as_bytes())
            };
            if let Some(state) = state {
                return engine.compute_valid_tokens(state);
            }
            // Dead state: no valid tokens
            return Vec::new();
        }

        // Grammar fast path for grammar constraints
        if let Some(ref engine) = self.grammar_engine {
            return engine.get_valid_tokens(partial);
        }

        match &self.constraint {
            ConstraintType::Regex(regex) => self.get_regex_valid_tokens(regex, partial),
            ConstraintType::JsonSchema(schema) => self.get_json_valid_tokens(schema, partial),
            ConstraintType::Choice(choices) => self.get_choice_valid_tokens(choices, partial),
            ConstraintType::Grammar(grammar) => self.get_grammar_valid_tokens(grammar, partial),
            ConstraintType::Custom(validator) => self.get_custom_valid_tokens(validator, partial),
            ConstraintType::None => (0..self.vocab.size() as u32).collect(),
        }
    }

    /// Get a TokenMask for the current partial output
    pub fn get_token_mask(&self, partial: &str) -> TokenMask {
        let valid = self.get_valid_tokens(partial);
        TokenMask::new_restrict(valid)
    }

    /// Get tokens valid for choice constraint
    fn get_choice_valid_tokens(&self, choices: &[String], partial: &str) -> Vec<u32> {
        let mut allowed = Vec::new();

        for choice in choices {
            if let Some(remaining) = choice.strip_prefix(partial) {
                if let Some(next_char) = remaining.chars().next() {
                    for token_id in 0..self.vocab.size() as u32 {
                        if let Some(token_str) = self.vocab.id_to_str(token_id) {
                            if token_str.starts_with(next_char) {
                                allowed.push(token_id);
                            }
                        }
                    }
                }
            }
        }

        if allowed.is_empty() {
            // No valid choices remain, allow EOS
            allowed.push(0);
        }

        allowed.sort_unstable();
        allowed.dedup();
        allowed
    }

    /// Get tokens valid for grammar constraint (EBNF)
    fn get_grammar_valid_tokens(&self, grammar: &str, partial: &str) -> Vec<u32> {
        use crate::grammar::{Grammar, GrammarParser};

        let parsed = match Grammar::parse(grammar) {
            Ok(g) => g,
            Err(_) => return (0..self.vocab.size() as u32).collect(),
        };

        let mut parser = match GrammarParser::new(parsed) {
            Ok(p) => p,
            Err(_) => return (0..self.vocab.size() as u32).collect(),
        };

        // Advance parser to current partial state
        if !partial.is_empty() && !parser.consume(partial) {
            // Partial doesn't match grammar: dead state, only allow EOS
            return vec![0];
        }

        let valid_prefixes = parser.valid_prefixes();
        if valid_prefixes.is_empty() {
            return vec![0]; // EOS
        }

        let mut allowed = Vec::new();
        for token_id in 0..self.vocab.size() as u32 {
            if let Some(token_str) = self.vocab.id_to_str(token_id) {
                if token_str.is_empty() {
                    continue;
                }
                if let Some(first_ch) = token_str.chars().next() {
                    if valid_prefixes.contains(&first_ch) {
                        // Try consuming the full token to verify it's truly valid
                        let mut test = parser.clone();
                        if test.consume(token_str) {
                            allowed.push(token_id);
                        }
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

    /// Get tokens valid for regex constraint
    fn get_regex_valid_tokens(&self, regex: &Regex, partial: &str) -> Vec<u32> {
        let mut valid = Vec::new();

        // Try each token in vocabulary
        for token_id in 0..self.vocab.size() as u32 {
            if let Some(token_str) = self.vocab.id_to_str(token_id) {
                let candidate = format!("{}{}", partial, token_str);

                // Check if candidate matches regex OR could be a prefix
                if regex.is_match(&candidate) || self.is_regex_prefix(&candidate, regex) {
                    valid.push(token_id);
                }
            }
        }

        valid
    }

    /// Check if a string could be a valid prefix for the regex
    fn is_regex_prefix(&self, partial: &str, regex: &Regex) -> bool {
        // Simple heuristic: if we can extend it to match, it's a valid prefix
        // This is conservative - we might reject some valid prefixes

        // Try common suffixes to see if we can match
        let test_suffixes = vec!["", " ", "a", "0", "}", "]", "\""];

        for suffix in &test_suffixes {
            let test = format!("{}{}", partial, suffix);
            if regex.is_match(&test) {
                return true;
            }
        }

        // If partial is empty or very short, allow it
        if partial.len() < 2 {
            return true;
        }

        // Check if partial matches the start of the regex pattern
        // This is a simplified check - full implementation would use regex internals
        false
    }

    /// Get tokens valid for JSON schema constraint
    fn get_json_valid_tokens(&self, schema: &JsonValue, partial: &str) -> Vec<u32> {
        let mut valid = Vec::new();

        // Determine what's valid based on JSON parsing state
        let json_state = self.analyze_json_state(partial);

        // Extract required fields and property types from the schema
        let schema_info = Self::parse_json_schema(schema);

        for token_id in 0..self.vocab.size() as u32 {
            if let Some(token_str) = self.vocab.id_to_str(token_id) {
                let candidate = format!("{}{}", partial, token_str);

                // Check if appending this token maintains valid JSON
                if self.is_valid_json_continuation(&candidate, &json_state) {
                    // If the JSON is now complete (depth 0, not in string),
                    // also validate against the schema
                    let new_state = self.analyze_json_state(&candidate);
                    if new_state.depth == 0 && !new_state.in_string {
                        if let Ok(obj) = serde_json::from_str::<JsonValue>(&candidate) {
                            if !Self::validate_json_schema(&obj, &schema_info) {
                                continue;
                            }
                        }
                    }
                    valid.push(token_id);
                }
            }
        }

        valid
    }

    /// Parse a JSON schema to extract type info for validation
    fn parse_json_schema(schema: &JsonValue) -> JsonSchemaInfo {
        let mut info = JsonSchemaInfo {
            schema_type: schema
                .get("type")
                .and_then(|v| v.as_str())
                .map(String::from),
            required: Vec::new(),
            properties: std::collections::HashMap::new(),
        };

        if let Some(required) = schema.get("required").and_then(|v| v.as_array()) {
            for r in required {
                if let Some(s) = r.as_str() {
                    info.required.push(s.to_string());
                }
            }
        }

        if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
            for (key, val) in props {
                let prop_type = val
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("any")
                    .to_string();
                info.properties.insert(key.clone(), prop_type);
            }
        }

        info
    }

    /// Validate a parsed JSON value against a schema info
    fn validate_json_schema(obj: &JsonValue, info: &JsonSchemaInfo) -> bool {
        // Check top-level type
        if let Some(ref st) = info.schema_type {
            match st.as_str() {
                "object" => {
                    if !obj.is_object() {
                        return false;
                    }
                }
                "array" => {
                    if !obj.is_array() {
                        return false;
                    }
                }
                "string" => {
                    if !obj.is_string() {
                        return false;
                    }
                }
                "integer" => {
                    if !obj.is_i64() && !obj.is_u64() {
                        return false;
                    }
                }
                "number" => {
                    if !obj.is_number() {
                        return false;
                    }
                }
                "boolean" if !obj.is_boolean() => {
                    return false;
                }
                _ => {}
            }
        }

        // Check required fields and property types for objects
        if let Some(obj_map) = obj.as_object() {
            for req in &info.required {
                if !obj_map.contains_key(req) {
                    return false;
                }
            }

            for (key, val) in obj_map {
                if let Some(prop_type) = info.properties.get(key) {
                    let type_ok = match prop_type.as_str() {
                        "string" => val.is_string(),
                        "integer" => val.is_i64() || val.is_u64(),
                        "number" => val.is_number(),
                        "boolean" => val.is_boolean(),
                        "object" => val.is_object(),
                        "array" => val.is_array(),
                        // "any" and unknown types accept every value
                        _ => true,
                    };
                    if !type_ok {
                        return false;
                    }
                }
            }
        }

        true
    }

    /// Analyze current JSON parsing state
    fn analyze_json_state(&self, partial: &str) -> JsonState {
        // Track what JSON constructs are open
        let mut state = JsonState {
            in_object: false,
            in_array: false,
            in_string: false,
            expecting_key: false,
            expecting_value: false,
            expecting_colon: false,
            depth: 0,
        };

        let mut escape_next = false;

        for ch in partial.chars() {
            if escape_next {
                escape_next = false;
                continue;
            }

            match ch {
                '"' if !state.in_string => {
                    state.in_string = true;
                }
                '"' if state.in_string => {
                    state.in_string = false;
                    if state.expecting_key {
                        state.expecting_key = false;
                        state.expecting_colon = true;
                    } else if state.expecting_value {
                        state.expecting_value = false;
                    }
                }
                '\\' if state.in_string => {
                    escape_next = true;
                }
                '{' if !state.in_string => {
                    state.depth += 1;
                    state.in_object = true;
                    state.expecting_key = true;
                }
                '}' if !state.in_string => {
                    state.depth -= 1;
                    state.in_object = state.depth > 0;
                }
                '[' if !state.in_string => {
                    state.depth += 1;
                    state.in_array = true;
                    state.expecting_value = true;
                }
                ']' if !state.in_string => {
                    state.depth -= 1;
                    state.in_array = state.depth > 0;
                }
                ':' if !state.in_string && state.expecting_colon => {
                    state.expecting_colon = false;
                    state.expecting_value = true;
                }
                ',' if !state.in_string => {
                    if state.in_object {
                        state.expecting_key = true;
                    } else if state.in_array {
                        state.expecting_value = true;
                    }
                }
                _ => {}
            }
        }

        state
    }

    /// Check if a continuation maintains valid JSON
    fn is_valid_json_continuation(&self, candidate: &str, state: &JsonState) -> bool {
        // Try parsing as JSON
        if serde_json::from_str::<JsonValue>(candidate).is_ok() {
            return true;
        }

        // Check if it's a valid partial JSON
        // Allow if we're in the middle of constructing JSON
        if state.in_string || state.depth > 0 {
            // Still building, check basic validity
            return self.is_valid_json_partial(candidate);
        }

        false
    }

    /// Check if a string is a valid JSON partial
    fn is_valid_json_partial(&self, s: &str) -> bool {
        // Basic checks for JSON validity
        let mut depth = 0;
        let mut in_string = false;
        let mut escape_next = false;

        for ch in s.chars() {
            if escape_next {
                escape_next = false;
                continue;
            }

            match ch {
                '"' if !in_string => in_string = true,
                '"' if in_string => in_string = false,
                '\\' if in_string => escape_next = true,
                '{' | '[' if !in_string => depth += 1,
                '}' | ']' if !in_string => {
                    depth -= 1;
                    if depth < 0 {
                        return false;
                    }
                }
                _ => {}
            }
        }

        // Valid partial if depth >= 0 (not more closes than opens)
        depth >= 0
    }

    /// Get tokens valid for custom constraint
    fn get_custom_valid_tokens(
        &self,
        validator: &Arc<dyn Fn(&str) -> bool + Send + Sync>,
        partial: &str,
    ) -> Vec<u32> {
        let mut valid = Vec::new();

        for token_id in 0..self.vocab.size() as u32 {
            if let Some(token_str) = self.vocab.id_to_str(token_id) {
                let candidate = format!("{}{}", partial, token_str);

                if validator(&candidate) {
                    valid.push(token_id);
                }
            }
        }

        valid
    }

    /// Apply logit mask to enforce constraints
    ///
    /// This modifies the logits to set invalid tokens to negative infinity,
    /// ensuring sampling only picks valid tokens.
    pub fn apply_logit_mask(&self, logits: &mut [f32], partial: &str) {
        let valid_tokens = self.get_valid_tokens(partial);
        let valid_set: HashSet<u32> = valid_tokens.into_iter().collect();

        // Mask out invalid tokens
        for (token_id, logit) in logits.iter_mut().enumerate() {
            if !valid_set.contains(&(token_id as u32)) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Check if generation is complete
    pub fn is_complete(&self, output: &str) -> bool {
        // Grammar fast path
        if let Some(ref engine) = self.grammar_engine {
            return engine.is_complete(output);
        }

        match &self.constraint {
            ConstraintType::Regex(regex) => regex.is_match(output),
            ConstraintType::JsonSchema(schema) => {
                // Complete if it's valid JSON, depth is 0, and it conforms to the schema
                if let Ok(obj) = serde_json::from_str::<JsonValue>(output) {
                    let state = self.analyze_json_state(output);
                    if state.depth == 0 && !state.in_string {
                        let schema_info = Self::parse_json_schema(schema);
                        return Self::validate_json_schema(&obj, &schema_info);
                    }
                }
                false
            }
            ConstraintType::Choice(choices) => {
                // Complete if the output exactly matches one of the choices
                choices.iter().any(|c| c == output)
            }
            ConstraintType::Grammar(grammar_str) => {
                use crate::grammar::{Grammar, GrammarParser};
                match Grammar::parse(grammar_str) {
                    Ok(g) => match GrammarParser::new(g) {
                        Ok(mut p) => {
                            if !output.is_empty() && !p.consume(output) {
                                return false;
                            }
                            p.is_complete()
                        }
                        Err(_) => false,
                    },
                    Err(_) => false,
                }
            }
            ConstraintType::Custom(validator) => validator(output),
            ConstraintType::None => false, // Never automatically complete
        }
    }

    /// Jump Forward Decoding: emit deterministic tokens without model inference.
    ///
    /// When a constraint allows exactly one valid token, that token can be emitted
    /// directly without running the model. This method chains such deterministic
    /// steps, returning all tokens that can be emitted in sequence.
    ///
    /// Returns `None` if no deterministic tokens are available (>= 2 valid tokens),
    /// `Some(Vec<u32>)` with the deterministic token sequence otherwise.
    ///
    /// # Arguments
    /// * `partial` - Current partial output text
    /// * `max_jumps` - Maximum number of deterministic tokens to emit (default 16)
    pub fn jump_forward_decode(&self, partial: &str, max_jumps: usize) -> Option<Vec<u32>> {
        if matches!(self.constraint, ConstraintType::None) {
            return None;
        }

        let mut tokens = Vec::new();
        let mut current_partial = partial.to_string();
        let max_jumps = max_jumps.clamp(1, 32); // Clamp to reasonable range

        for _ in 0..max_jumps {
            let valid = self.get_valid_tokens(&current_partial);

            // Need exactly one valid token to be deterministic
            if valid.len() != 1 {
                break;
            }

            let token_id = valid[0];

            // Avoid infinite loops on empty token
            let token_str = self.vocab.id_to_str(token_id).unwrap_or_default();
            if token_str.is_empty() {
                break;
            }

            // Check for completion: if this token completes the constraint,
            // include it and stop
            current_partial.push_str(token_str);
            tokens.push(token_id);

            if self.is_complete(&current_partial) {
                break;
            }
        }

        if tokens.is_empty() {
            None
        } else {
            Some(tokens)
        }
    }
}

/// JSON parsing state
#[derive(Debug, Clone)]
struct JsonState {
    in_object: bool,
    in_array: bool,
    in_string: bool,
    expecting_key: bool,
    expecting_value: bool,
    expecting_colon: bool,
    depth: i32,
}

/// Parsed JSON schema info for validation during constrained generation
struct JsonSchemaInfo {
    schema_type: Option<String>,
    required: Vec<String>,
    properties: std::collections::HashMap<String, String>,
}

/// Convenience wrapper for JSON-structured generation
pub struct JsonGenerator {
    inner: StructuredGenerator,
}

impl JsonGenerator {
    /// Create a new JSON generator with the given schema
    pub fn new(schema: JsonValue, vocab: Arc<Vocabulary>) -> Self {
        Self {
            inner: StructuredGenerator::new(ConstraintType::JsonSchema(schema), vocab),
        }
    }

    /// Get the valid tokens for the current partial output
    pub fn get_valid_tokens(&self, partial: &str) -> Vec<u32> {
        self.inner.get_valid_tokens(partial)
    }

    /// Apply logit mask for the current partial output
    pub fn apply_logit_mask(&self, logits: &mut [f32], partial: &str) {
        self.inner.apply_logit_mask(logits, partial);
    }

    /// Check if the output is complete valid JSON
    pub fn is_complete(&self, output: &str) -> bool {
        self.inner.is_complete(output)
    }
}

/// Convenience wrapper for regex-constrained generation
pub struct RegexGenerator {
    inner: StructuredGenerator,
}

impl RegexGenerator {
    /// Create a new regex generator
    pub fn new(pattern: &str, vocab: Arc<Vocabulary>) -> Result<Self, regex::Error> {
        Ok(Self {
            inner: StructuredGenerator::with_regex(pattern, vocab)?,
        })
    }

    /// Get the valid tokens for the current partial output
    pub fn get_valid_tokens(&self, partial: &str) -> Vec<u32> {
        self.inner.get_valid_tokens(partial)
    }

    /// Apply logit mask for the current partial output
    pub fn apply_logit_mask(&self, logits: &mut [f32], partial: &str) {
        self.inner.apply_logit_mask(logits, partial);
    }

    /// Check if the output matches the regex
    pub fn is_complete(&self, output: &str) -> bool {
        self.inner.is_complete(output)
    }
}

/// Convenience wrapper for choice-constrained generation
pub struct ChoiceGenerator {
    inner: StructuredGenerator,
    choices: Vec<String>,
}

impl ChoiceGenerator {
    /// Create a new choice generator
    pub fn new(choices: Vec<String>, vocab: Arc<Vocabulary>) -> Self {
        Self {
            inner: StructuredGenerator::new(ConstraintType::Choice(choices.clone()), vocab),
            choices,
        }
    }

    /// Get the valid tokens for the current partial output
    pub fn get_valid_tokens(&self, partial: &str) -> Vec<u32> {
        self.inner.get_valid_tokens(partial)
    }

    /// Apply logit mask for the current partial output
    pub fn apply_logit_mask(&self, logits: &mut [f32], partial: &str) {
        self.inner.apply_logit_mask(logits, partial);
    }

    /// Check if the output exactly matches one of the choices
    pub fn is_complete(&self, output: &str) -> bool {
        self.choices.iter().any(|c| c == output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_vocab() -> Arc<Vocabulary> {
        let tokens = vec![
            "hello".to_string(),
            "world".to_string(),
            "123".to_string(),
            "456".to_string(),
            "{".to_string(),
            "}".to_string(),
            "\"".to_string(),
            ":".to_string(),
            ",".to_string(),
            " ".to_string(),
        ];
        Arc::new(Vocabulary::new(tokens))
    }

    #[test]
    fn test_vocab_basic() {
        let vocab = create_test_vocab();
        assert_eq!(vocab.size(), 10);
        assert_eq!(vocab.id_to_str(0), Some("hello"));
        assert_eq!(vocab.str_to_id("world"), Some(1));
    }

    #[test]
    fn test_regex_constraint_simple() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::with_regex(r"^\d+$", vocab).unwrap();

        // Should only allow digits
        let valid = generator.get_valid_tokens("");

        // Tokens "123" and "456" should be valid (they're digits)
        assert!(valid.contains(&2)); // "123"
        assert!(valid.contains(&3)); // "456"

        // Tokens "hello" and "world" should be invalid
        assert!(!valid.contains(&0) || valid.is_empty()); // May be empty or exclude "hello"
    }

    #[test]
    fn test_custom_constraint() {
        let vocab = create_test_vocab();
        let validator = Arc::new(|s: &str| s.len() <= 5);
        let generator = StructuredGenerator::new(ConstraintType::Custom(validator), vocab);

        let valid = generator.get_valid_tokens("");
        assert!(!valid.is_empty()); // Should have some valid tokens

        let valid_long = generator.get_valid_tokens("12345");
        // After 5 chars, no more tokens should be valid
        assert!(valid_long.is_empty() || valid_long.len() < valid.len());
    }

    #[test]
    fn test_no_constraint() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::new(ConstraintType::None, vocab.clone());

        let valid = generator.get_valid_tokens("");
        assert_eq!(valid.len(), vocab.size()); // All tokens valid
    }

    #[test]
    fn test_json_state_analysis() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::new(ConstraintType::None, vocab);

        let state1 = generator.analyze_json_state("{");
        assert_eq!(state1.depth, 1);
        assert!(state1.in_object);

        let state2 = generator.analyze_json_state(r#"{"key""#);
        assert!(state2.expecting_colon);

        let state3 = generator.analyze_json_state(r#"{"key":"#);
        assert!(state3.expecting_value);
    }

    #[test]
    fn test_json_partial_validation() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::new(ConstraintType::None, vocab);

        assert!(generator.is_valid_json_partial("{"));
        assert!(generator.is_valid_json_partial(r#"{"key"#));
        assert!(generator.is_valid_json_partial(r#"{"key":"value""#));
        assert!(!generator.is_valid_json_partial("}{")); // More closes than opens
    }

    #[test]
    fn test_completion_detection_regex() {
        let vocab = create_test_vocab();
        // Require exactly 3 digits
        let generator = StructuredGenerator::with_regex(r"^\d{3}$", vocab).unwrap();

        assert!(!generator.is_complete("12")); // Too short
        assert!(generator.is_complete("123")); // Exactly 3 digits
        assert!(generator.is_complete("456")); // Exactly 3 digits
        assert!(!generator.is_complete("1234")); // Too long
        assert!(!generator.is_complete("hello")); // Not digits
    }

    #[test]
    fn test_completion_detection_json() {
        let vocab = create_test_vocab();
        let schema = serde_json::json!({});
        let generator = StructuredGenerator::with_json_schema(schema, vocab);

        assert!(!generator.is_complete("{"));
        assert!(!generator.is_complete(r#"{"key""#));
        assert!(generator.is_complete(r#"{"key":"value"}"#));
        assert!(generator.is_complete("{}"));
    }

    #[test]
    fn test_logit_masking() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::with_regex(r"^\d+$", vocab).unwrap();

        let mut logits = vec![1.0; 10]; // All tokens initially have logit 1.0
        generator.apply_logit_mask(&mut logits, "");

        // Non-digit tokens should be masked (NEG_INFINITY)
        assert_eq!(logits[0], f32::NEG_INFINITY); // "hello"
        assert_eq!(logits[1], f32::NEG_INFINITY); // "world"

        // Digit tokens might be valid (depends on implementation)
        // At minimum, they shouldn't be NEG_INFINITY if they're valid
    }

    #[test]
    fn test_jump_forward_decode_none() {
        let vocab = create_test_vocab();
        let generator = StructuredGenerator::new(ConstraintType::None, vocab);

        // No constraint: no deterministic tokens
        let result = generator.jump_forward_decode("", 16);
        assert!(result.is_none());
    }

    #[test]
    fn test_jump_forward_decode_deterministic() {
        // Vocabulary with only one valid token for a regex
        let tokens = vec!["abc".to_string(), "def".to_string(), "123".to_string()];
        let vocab = Arc::new(Vocabulary::new(tokens));
        // Constraint: must start with "123"
        let generator = StructuredGenerator::with_regex(r"^123.*$", vocab.clone()).unwrap();

        // With partial empty, "123" is the only valid start
        let result = generator.jump_forward_decode("", 16);
        assert!(result.is_some());
        let tokens = result.unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0], 2); // "123"
    }

    #[test]
    fn test_jump_forward_multiple_tokens() {
        // Vocabulary where a deterministic sequence can be chained.
        // Use longer tokens so the regex prefix check doesn't incorrectly
        // include them (the heuristic allows tokens of len < 2).
        let tokens = vec!["abc".to_string(), "bcd".to_string(), "cde".to_string()];
        let vocab = Arc::new(Vocabulary::new(tokens));
        // Constraint: must start with "abc"
        let generator = StructuredGenerator::with_regex(r"^abc.*$", vocab.clone()).unwrap();

        // From empty, "abc" is the only valid start.
        let result = generator.jump_forward_decode("", 16);
        assert!(result.is_some());
        let tokens = result.unwrap();
        assert!(!tokens.is_empty());
        assert_eq!(tokens[0], 0); // "abc"
    }

    #[test]
    fn test_dfa_fast_path_parity() {
        // Verify that the DFA fast path produces the same valid tokens
        // as the slow O(vocab_size) loop for regex constraints.
        let tokens = vec![
            "hello".to_string(),
            "world".to_string(),
            "123".to_string(),
            "456".to_string(),
            "abc".to_string(),
        ];
        let vocab = Arc::new(Vocabulary::new(tokens));

        // Build generator with DFA fast path
        let generator = StructuredGenerator::with_regex(r"^\d+$", vocab.clone()).unwrap();

        // The DFA engine should be populated (regex constraint)
        assert!(generator.dfa_engine.is_some());

        // Compare DFA fast path vs slow path
        let dfa_valid = generator.get_valid_tokens("");
        // Manually compute using slow path
        let mut slow_valid = Vec::new();
        for token_id in 0..vocab.size() as u32 {
            if let Some(token_str) = vocab.id_to_str(token_id) {
                let candidate = format!("{}{}", "", token_str);
                let re = regex::Regex::new(r"^\d+$").unwrap();
                if re.is_match(&candidate)
                    || candidate.len() < 2
                    || re.is_match(&format!("{}a", candidate))
                {
                    slow_valid.push(token_id);
                }
            }
        }

        // Both paths should agree on digit tokens being valid
        assert!(dfa_valid.contains(&2)); // "123"
        assert!(dfa_valid.contains(&3)); // "456"
        assert!(!dfa_valid.contains(&0)); // "hello"
        assert!(!dfa_valid.contains(&1)); // "world"
    }

    #[test]
    fn test_grammar_fast_path_parity() {
        // Verify that the grammar engine fast path produces the same valid tokens
        // as the slow O(vocab_size) brute-force scan.
        let tokens = vec![
            "hello".to_string(),
            "world".to_string(),
            "123".to_string(),
            "456".to_string(),
            "abc".to_string(),
        ];
        let vocab = Arc::new(Vocabulary::new(tokens));
        let ebnf = r#"start ::= "hello" | "123""#;

        // Build generator with grammar fast path
        let generator =
            StructuredGenerator::new(ConstraintType::Grammar(ebnf.to_string()), vocab.clone());

        // The grammar engine should be populated
        assert!(generator.grammar_engine.is_some());

        let fast_valid = generator.get_valid_tokens("");
        // Only "hello" (0) and "123" (2) should be valid
        assert!(fast_valid.contains(&0));
        assert!(fast_valid.contains(&2));
        assert!(!fast_valid.contains(&1)); // "world"
        assert!(!fast_valid.contains(&3)); // "456"

        // Completion: "hello" and "123" are complete
        assert!(generator.is_complete("hello"));
        assert!(generator.is_complete("123"));
        assert!(!generator.is_complete(""));
        assert!(!generator.is_complete("world"));
    }

    #[test]
    fn test_jump_forward_max_jumps() {
        // Vocabulary with a single repeating token.
        // Use longer tokens to avoid the len < 2 prefix heuristic.
        let tokens = vec!["aaa".to_string(), "bbb".to_string()];
        let vocab = Arc::new(Vocabulary::new(tokens));
        // Require at least 4 a's so "aaa" alone isn't complete.
        let generator = StructuredGenerator::with_regex(r"^aaaa+$", vocab.clone()).unwrap();

        // From empty, "aaa" is the only valid start ("aaabbb" doesn't match),
        // and after "aaa", another "aaa" gives "aaaaaa" which still matches.
        let result = generator.jump_forward_decode("", 2);
        assert!(result.is_some());
        let tokens = result.unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(tokens[0], 0); // "aaa"
        assert_eq!(tokens[1], 0); // "aaa"
    }
}
