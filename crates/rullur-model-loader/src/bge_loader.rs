//! BGE weight loading utilities
//!
//! BGE uses BERT-style encoder with CLS pooling for embeddings.

/// Weight names for BGE model
pub struct BgeWeightNames {
    /// Word embeddings
    pub word_embeddings: String,
    /// Position embeddings
    pub position_embeddings: String,
    /// Token type embeddings
    pub token_type_embeddings: String,
    /// Embedding LayerNorm weight
    pub embedding_norm_weight: String,
    /// Embedding LayerNorm bias
    pub embedding_norm_bias: String,
    /// Encoder layers
    pub layers: Vec<BgeLayerWeightNames>,
    /// Pooler dense weight
    pub pooler_dense_weight: String,
    /// Pooler dense bias
    pub pooler_dense_bias: String,
}

/// Weight names for a single BGE encoder layer
#[derive(Clone)]
pub struct BgeLayerWeightNames {
    /// Query projection weight
    pub query_weight: String,
    /// Query projection bias
    pub query_bias: String,
    /// Key projection weight
    pub key_weight: String,
    /// Key projection bias
    pub key_bias: String,
    /// Value projection weight
    pub value_weight: String,
    /// Value projection bias
    pub value_bias: String,
    /// Attention output dense weight
    pub attn_output_weight: String,
    /// Attention output dense bias
    pub attn_output_bias: String,
    /// Attention output LayerNorm weight
    pub attn_norm_weight: String,
    /// Attention output LayerNorm bias
    pub attn_norm_bias: String,
    /// Intermediate dense weight
    pub intermediate_weight: String,
    /// Intermediate dense bias
    pub intermediate_bias: String,
    /// Output dense weight
    pub output_weight: String,
    /// Output dense bias
    pub output_bias: String,
    /// Output LayerNorm weight
    pub output_norm_weight: String,
    /// Output LayerNorm bias
    pub output_norm_bias: String,
}

impl BgeWeightNames {
    /// Create weight names for BGE model
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| BgeLayerWeightNames::new(i))
            .collect();

        Self {
            word_embeddings: "embeddings.word_embeddings.weight".to_string(),
            position_embeddings: "embeddings.position_embeddings.weight".to_string(),
            token_type_embeddings: "embeddings.token_type_embeddings.weight".to_string(),
            embedding_norm_weight: "embeddings.LayerNorm.weight".to_string(),
            embedding_norm_bias: "embeddings.LayerNorm.bias".to_string(),
            layers,
            pooler_dense_weight: "pooler.dense.weight".to_string(),
            pooler_dense_bias: "pooler.dense.bias".to_string(),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.word_embeddings.as_str(),
            self.position_embeddings.as_str(),
            self.token_type_embeddings.as_str(),
            self.embedding_norm_weight.as_str(),
            self.embedding_norm_bias.as_str(),
        ];

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.pooler_dense_weight.as_str());
        names.push(self.pooler_dense_bias.as_str());
        names
    }
}

impl BgeLayerWeightNames {
    /// Create weight names for a BGE layer
    pub fn new(layer_idx: usize) -> Self {
        let prefix = format!("encoder.layer.{}", layer_idx);

        Self {
            query_weight: format!("{}.attention.self.query.weight", prefix),
            query_bias: format!("{}.attention.self.query.bias", prefix),
            key_weight: format!("{}.attention.self.key.weight", prefix),
            key_bias: format!("{}.attention.self.key.bias", prefix),
            value_weight: format!("{}.attention.self.value.weight", prefix),
            value_bias: format!("{}.attention.self.value.bias", prefix),
            attn_output_weight: format!("{}.attention.output.dense.weight", prefix),
            attn_output_bias: format!("{}.attention.output.dense.bias", prefix),
            attn_norm_weight: format!("{}.attention.output.LayerNorm.weight", prefix),
            attn_norm_bias: format!("{}.attention.output.LayerNorm.bias", prefix),
            intermediate_weight: format!("{}.intermediate.dense.weight", prefix),
            intermediate_bias: format!("{}.intermediate.dense.bias", prefix),
            output_weight: format!("{}.output.dense.weight", prefix),
            output_bias: format!("{}.output.dense.bias", prefix),
            output_norm_weight: format!("{}.output.LayerNorm.weight", prefix),
            output_norm_bias: format!("{}.output.LayerNorm.bias", prefix),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.query_weight.as_str(),
            self.query_bias.as_str(),
            self.key_weight.as_str(),
            self.key_bias.as_str(),
            self.value_weight.as_str(),
            self.value_bias.as_str(),
            self.attn_output_weight.as_str(),
            self.attn_output_bias.as_str(),
            self.attn_norm_weight.as_str(),
            self.attn_norm_bias.as_str(),
            self.intermediate_weight.as_str(),
            self.intermediate_bias.as_str(),
            self.output_weight.as_str(),
            self.output_bias.as_str(),
            self.output_norm_weight.as_str(),
            self.output_norm_bias.as_str(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bge_weight_names() {
        let names = BgeWeightNames::new(12);

        assert_eq!(names.word_embeddings, "embeddings.word_embeddings.weight");
        assert_eq!(
            names.position_embeddings,
            "embeddings.position_embeddings.weight"
        );
        assert_eq!(names.pooler_dense_weight, "pooler.dense.weight");
        assert_eq!(names.layers.len(), 12);
    }

    #[test]
    fn test_bge_layer_weight_names() {
        let layer = BgeLayerWeightNames::new(0);

        assert_eq!(
            layer.query_weight,
            "encoder.layer.0.attention.self.query.weight"
        );
        assert_eq!(
            layer.key_weight,
            "encoder.layer.0.attention.self.key.weight"
        );
        assert_eq!(
            layer.intermediate_weight,
            "encoder.layer.0.intermediate.dense.weight"
        );
    }

    #[test]
    fn test_bge_all_names_count() {
        let names = BgeWeightNames::new(12);
        let all_names = names.all_names();

        // embeddings (5) + (16 per layer * 12) + pooler (2)
        // = 5 + 192 + 2 = 199
        assert_eq!(all_names.len(), 199);
    }
}
