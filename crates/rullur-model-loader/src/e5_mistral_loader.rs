//! E5-Mistral weight loading utilities
//!
//! E5-Mistral uses Mistral backbone with LastTokenPooling for embeddings.
//! Weight patterns are identical to Mistral.

pub use crate::mistral_loader::{MistralLayerWeightNames, MistralWeightNames};

/// Weight names for E5-Mistral model (same as Mistral)
pub type E5MistralWeightNames = MistralWeightNames;
/// Layer weight names for E5-Mistral (same as Mistral)
pub type E5MistralLayerWeightNames = MistralLayerWeightNames;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e5_mistral_weight_names() {
        let names = E5MistralWeightNames::new(32);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.layers.len(), 32);
    }
}
