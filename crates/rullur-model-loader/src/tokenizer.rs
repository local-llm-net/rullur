//! Tokenizer wrapper for Llama models

use rullur_core::Result;
use std::path::Path;

/// Simple tokenizer wrapper
pub struct LlamaTokenizer {
    /// Special token IDs
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl LlamaTokenizer {
    /// Create a new tokenizer
    /// For now, this is a stub that uses simple token IDs
    /// In production, you'd load from tokenizer.json
    pub fn from_pretrained<P: AsRef<Path>>(_path: P) -> Result<Self> {
        // Llama-2 special tokens
        Ok(Self {
            bos_token_id: 1,  // <s>
            eos_token_id: 2,  // </s>
            pad_token_id: 0,  // <unk>
        })
    }

    /// Create a dummy tokenizer for testing
    pub fn dummy() -> Self {
        Self {
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
        }
    }

    /// Encode text to token IDs
    /// This is a stub - in production, use HuggingFace tokenizers crate
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        // For demo purposes, create dummy tokens
        // In production, this would use the actual tokenizer
        let mut tokens = Vec::new();

        if add_special_tokens {
            tokens.push(self.bos_token_id);
        }

        // Simple word-based tokenization for demo
        // Real tokenizer would use BPE/SentencePiece
        let words: Vec<&str> = text.split_whitespace().collect();
        for (i, _word) in words.iter().enumerate() {
            // Map to arbitrary token IDs (just for demo)
            tokens.push(100 + (i as u32 % 1000));
        }

        if add_special_tokens {
            tokens.push(self.eos_token_id);
        }

        Ok(tokens)
    }

    /// Decode token IDs to text
    /// This is a stub - in production, use HuggingFace tokenizers crate
    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut text = String::new();

        for &token_id in token_ids {
            // Skip special tokens if requested
            if skip_special_tokens {
                if token_id == self.bos_token_id
                    || token_id == self.eos_token_id
                    || token_id == self.pad_token_id
                {
                    continue;
                }
            }

            // For demo, just show token IDs
            // Real tokenizer would map back to subwords/words
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&format!("tok_{}", token_id));
        }

        Ok(text)
    }

    /// Get vocab size
    pub fn vocab_size(&self) -> usize {
        32000 // Llama-2 default
    }
}

/// Production tokenizer using HuggingFace tokenizers
/// Uncomment when tokenizers crate is available
/*
use tokenizers::Tokenizer as HfTokenizer;

pub struct LlamaTokenizer {
    tokenizer: HfTokenizer,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
}

impl LlamaTokenizer {
    pub fn from_pretrained<P: AsRef<Path>>(path: P) -> Result<Self> {
        let tokenizer_path = path.as_ref().join("tokenizer.json");
        let tokenizer = HfTokenizer::from_file(tokenizer_path)
            .map_err(|e| RullurError::ModelLoadError(format!("Failed to load tokenizer: {}", e)))?;

        Ok(Self {
            tokenizer,
            bos_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
        })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self.tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| RullurError::ModelLoadError(format!("Encoding failed: {}", e)))?;

        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(|e| RullurError::ModelLoadError(format!("Decoding failed: {}", e)))
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}
*/

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dummy_tokenizer() {
        let tokenizer = LlamaTokenizer::dummy();

        assert_eq!(tokenizer.bos_token_id, 1);
        assert_eq!(tokenizer.eos_token_id, 2);
        assert_eq!(tokenizer.vocab_size(), 32000);
    }

    #[test]
    fn test_encode_decode() {
        let tokenizer = LlamaTokenizer::dummy();

        let text = "Hello world";
        let tokens = tokenizer.encode(text, true).unwrap();

        // Should have BOS + words + EOS
        assert!(tokens.len() >= 4); // At least BOS + 2 words + EOS
        assert_eq!(tokens[0], 1); // BOS
        assert_eq!(tokens[tokens.len() - 1], 2); // EOS

        // Decode
        let decoded = tokenizer.decode(&tokens, false).unwrap();
        assert!(!decoded.is_empty());
    }

    #[test]
    fn test_skip_special_tokens() {
        let tokenizer = LlamaTokenizer::dummy();

        let tokens = vec![1, 100, 200, 2]; // BOS, tok1, tok2, EOS

        let with_special = tokenizer.decode(&tokens, false).unwrap();
        let without_special = tokenizer.decode(&tokens, true).unwrap();

        // Without special tokens should be shorter
        assert!(without_special.len() < with_special.len());
    }
}
