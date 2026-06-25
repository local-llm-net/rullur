//! GTE-Qwen weight loading utilities
//!
//! GTE-Qwen uses Qwen backbone with MeanPooling for embeddings.
//! Weight patterns are identical to Qwen.

pub use crate::qwen_loader::{QwenLayerWeightNames, QwenWeightNames};

/// Weight names for GTE-Qwen model (same as Qwen)
pub type GteQwenWeightNames = QwenWeightNames;
/// Layer weight names for GTE-Qwen (same as Qwen)
pub type GteQwenLayerWeightNames = QwenLayerWeightNames;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gte_qwen_weight_names() {
        let names = GteQwenWeightNames::new(32, true, false);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.layers.len(), 32);
    }
}
