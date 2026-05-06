//! LLaMA model implementation for inference
//!
//! Implements the full LLaMA/LLaMA2/SmolLM architecture:
//! - RMSNorm normalization
//! - Rotary Position Embeddings (RoPE)
//! - Grouped Query Attention (GQA)
//! - SwiGLU MLP

use anyhow::{Context, Result};
use rullur_model_loader::SafeTensorsLoader;

/// LLaMA model configuration
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
}

impl LlamaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.head_dim() * self.num_kv_heads
    }
}

/// LLaMA model weights
pub struct LlamaWeights {
    // Embeddings
    pub embed_tokens: Vec<f32>, // [vocab_size, hidden_size]

    // Per-layer weights
    pub layers: Vec<LayerWeights>,

    // Final norm
    pub norm_weight: Vec<f32>, // [hidden_size]

    // LM head (may be tied to embed_tokens)
    pub lm_head: Vec<f32>, // [vocab_size, hidden_size]
}

/// Weights for a single transformer layer
pub struct LayerWeights {
    // Attention
    pub input_layernorm: Vec<f32>, // [hidden_size]
    pub q_proj: Vec<f32>,          // [num_heads * head_dim, hidden_size]
    pub k_proj: Vec<f32>,          // [num_kv_heads * head_dim, hidden_size]
    pub v_proj: Vec<f32>,          // [num_kv_heads * head_dim, hidden_size]
    pub o_proj: Vec<f32>,          // [hidden_size, num_heads * head_dim]

    // MLP
    pub post_attention_layernorm: Vec<f32>, // [hidden_size]
    pub gate_proj: Vec<f32>,                // [intermediate_size, hidden_size]
    pub up_proj: Vec<f32>,                  // [intermediate_size, hidden_size]
    pub down_proj: Vec<f32>,                // [hidden_size, intermediate_size]
}

/// KV cache for efficient autoregressive generation
pub struct KVCache {
    /// Key cache per layer: [num_layers][num_kv_heads][seq_len][head_dim]
    pub k_cache: Vec<Vec<Vec<f32>>>,
    /// Value cache per layer: [num_layers][num_kv_heads][seq_len][head_dim]
    pub v_cache: Vec<Vec<Vec<f32>>>,
    /// Current sequence length
    pub seq_len: usize,
}

impl KVCache {
    pub fn new(num_layers: usize, num_kv_heads: usize) -> Self {
        Self {
            k_cache: (0..num_layers)
                .map(|_| (0..num_kv_heads).map(|_| Vec::new()).collect())
                .collect(),
            v_cache: (0..num_layers)
                .map(|_| (0..num_kv_heads).map(|_| Vec::new()).collect())
                .collect(),
            seq_len: 0,
        }
    }

    pub fn append(&mut self, layer: usize, k: &[Vec<f32>], v: &[Vec<f32>]) {
        for (head, (k_head, v_head)) in k.iter().zip(v.iter()).enumerate() {
            self.k_cache[layer][head].extend_from_slice(k_head);
            self.v_cache[layer][head].extend_from_slice(v_head);
        }
        if layer == 0 {
            self.seq_len += k[0].len() / (self.k_cache[0][0].len() / self.seq_len.max(1));
        }
    }
}

/// LLaMA model for inference
pub struct LlamaModel {
    pub config: LlamaConfig,
    pub weights: LlamaWeights,
    /// Precomputed RoPE frequencies
    rope_freqs: Vec<f32>,
}

impl LlamaModel {
    /// Load model from SafeTensors file
    pub fn from_safetensors(loader: &SafeTensorsLoader, config: LlamaConfig) -> Result<Self> {
        // Load embeddings
        let embed_tokens = loader
            .tensor_f32("model.embed_tokens.weight")
            .context("Failed to load embed_tokens")?;

        // Load final norm
        let norm_weight = loader
            .tensor_f32("model.norm.weight")
            .context("Failed to load final norm")?;

        // Load layers
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{}", i);
            let layer = LayerWeights {
                input_layernorm: loader
                    .tensor_f32(&format!("{}.input_layernorm.weight", prefix))?,
                q_proj: loader.tensor_f32(&format!("{}.self_attn.q_proj.weight", prefix))?,
                k_proj: loader.tensor_f32(&format!("{}.self_attn.k_proj.weight", prefix))?,
                v_proj: loader.tensor_f32(&format!("{}.self_attn.v_proj.weight", prefix))?,
                o_proj: loader.tensor_f32(&format!("{}.self_attn.o_proj.weight", prefix))?,
                post_attention_layernorm: loader
                    .tensor_f32(&format!("{}.post_attention_layernorm.weight", prefix))?,
                gate_proj: loader.tensor_f32(&format!("{}.mlp.gate_proj.weight", prefix))?,
                up_proj: loader.tensor_f32(&format!("{}.mlp.up_proj.weight", prefix))?,
                down_proj: loader.tensor_f32(&format!("{}.mlp.down_proj.weight", prefix))?,
            };
            layers.push(layer);
        }

        // LM head (tied to embeddings if tie_word_embeddings is true)
        let lm_head = if config.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            loader
                .tensor_f32("lm_head.weight")
                .unwrap_or_else(|_| embed_tokens.clone())
        };

        // Precompute RoPE frequencies
        let rope_freqs = Self::compute_rope_freqs(&config);

        Ok(Self {
            config,
            weights: LlamaWeights {
                embed_tokens,
                layers,
                norm_weight,
                lm_head,
            },
            rope_freqs,
        })
    }

    /// Compute RoPE frequency table
    fn compute_rope_freqs(config: &LlamaConfig) -> Vec<f32> {
        let head_dim = config.head_dim();
        let mut freqs = Vec::with_capacity(config.max_position_embeddings * head_dim);

        for pos in 0..config.max_position_embeddings {
            for i in 0..(head_dim / 2) {
                let freq = 1.0 / config.rope_theta.powf(2.0 * i as f32 / head_dim as f32);
                let angle = pos as f32 * freq;
                freqs.push(angle.cos());
                freqs.push(angle.sin());
            }
        }

        freqs
    }

    /// Apply RoPE to query/key vectors
    fn apply_rope(&self, x: &mut [f32], pos: usize, head_dim: usize) {
        let base_idx = pos * head_dim;
        for i in 0..(head_dim / 2) {
            let cos = self.rope_freqs[base_idx + i * 2];
            let sin = self.rope_freqs[base_idx + i * 2 + 1];

            let x0 = x[i * 2];
            let x1 = x[i * 2 + 1];

            x[i * 2] = x0 * cos - x1 * sin;
            x[i * 2 + 1] = x0 * sin + x1 * cos;
        }
    }

    /// RMSNorm: x * weight / sqrt(mean(x^2) + eps)
    fn rms_norm(&self, x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let rms = (sum_sq / n as f32 + eps).sqrt();
        let scale = 1.0 / rms;

        x.iter()
            .zip(weight.iter())
            .map(|(&xi, &wi)| xi * scale * wi)
            .collect()
    }

    /// SiLU activation: x * sigmoid(x)
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Matrix-vector multiplication: W @ x
    /// W is [out_dim, in_dim], x is [in_dim]
    fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let mut result = vec![0.0; out_dim];
        for i in 0..out_dim {
            let mut sum = 0.0f32;
            let row_start = i * in_dim;
            for j in 0..in_dim {
                sum += w[row_start + j] * x[j];
            }
            result[i] = sum;
        }
        result
    }

    /// Forward pass through attention layer
    fn attention(
        &self,
        hidden: &[f32],
        layer: &LayerWeights,
        layer_idx: usize,
        pos: usize,
        kv_cache: &mut KVCache,
    ) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        let num_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.head_dim();
        let kv_dim = self.config.kv_dim();

        // Q, K, V projections
        let mut q = Self::matvec(&layer.q_proj, hidden, hidden_size, hidden_size);
        let mut k = Self::matvec(&layer.k_proj, hidden, kv_dim, hidden_size);
        let mut v = Self::matvec(&layer.v_proj, hidden, kv_dim, hidden_size);

        // Apply RoPE to Q and K
        for h in 0..num_heads {
            self.apply_rope(&mut q[h * head_dim..(h + 1) * head_dim], pos, head_dim);
        }
        for h in 0..num_kv_heads {
            self.apply_rope(&mut k[h * head_dim..(h + 1) * head_dim], pos, head_dim);
        }

        // Update KV cache
        // Store k and v in cache format: per kv_head, we have head_dim values
        let k_heads: Vec<Vec<f32>> = (0..num_kv_heads)
            .map(|h| k[h * head_dim..(h + 1) * head_dim].to_vec())
            .collect();
        let v_heads: Vec<Vec<f32>> = (0..num_kv_heads)
            .map(|h| v[h * head_dim..(h + 1) * head_dim].to_vec())
            .collect();

        // Append to cache
        for h in 0..num_kv_heads {
            kv_cache.k_cache[layer_idx][h].extend_from_slice(&k_heads[h]);
            kv_cache.v_cache[layer_idx][h].extend_from_slice(&v_heads[h]);
        }

        let seq_len = kv_cache.k_cache[layer_idx][0].len() / head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Grouped Query Attention: each Q head attends to its corresponding KV head
        let heads_per_kv = num_heads / num_kv_heads;
        let mut attn_out = vec![0.0f32; hidden_size];

        for h in 0..num_heads {
            let kv_head = h / heads_per_kv;
            let q_head = &q[h * head_dim..(h + 1) * head_dim];

            // Compute attention scores
            let mut scores = Vec::with_capacity(seq_len);
            for s in 0..seq_len {
                let k_vec = &kv_cache.k_cache[layer_idx][kv_head][s * head_dim..(s + 1) * head_dim];
                let score: f32 = q_head.iter().zip(k_vec.iter()).map(|(q, k)| q * k).sum();
                scores.push(score * scale);
            }

            // Softmax
            let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_scores: Vec<f32> = scores.iter().map(|s| (s - max_score).exp()).collect();
            let sum_exp: f32 = exp_scores.iter().sum();
            let probs: Vec<f32> = exp_scores.iter().map(|e| e / sum_exp).collect();

            // Weighted sum of values
            for s in 0..seq_len {
                let v_vec = &kv_cache.v_cache[layer_idx][kv_head][s * head_dim..(s + 1) * head_dim];
                let prob = probs[s];
                for d in 0..head_dim {
                    attn_out[h * head_dim + d] += prob * v_vec[d];
                }
            }
        }

        // Output projection
        Self::matvec(&layer.o_proj, &attn_out, hidden_size, hidden_size)
    }

    /// Forward pass through MLP layer (SwiGLU)
    fn mlp(&self, hidden: &[f32], layer: &LayerWeights) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;
        let intermediate_size = self.config.intermediate_size;

        // gate = silu(gate_proj @ x)
        let gate = Self::matvec(&layer.gate_proj, hidden, intermediate_size, hidden_size);
        let gate: Vec<f32> = gate.iter().map(|&x| Self::silu(x)).collect();

        // up = up_proj @ x
        let up = Self::matvec(&layer.up_proj, hidden, intermediate_size, hidden_size);

        // hidden = gate * up
        let hidden_intermediate: Vec<f32> =
            gate.iter().zip(up.iter()).map(|(g, u)| g * u).collect();

        // down_proj @ hidden
        Self::matvec(
            &layer.down_proj,
            &hidden_intermediate,
            hidden_size,
            intermediate_size,
        )
    }

    /// Forward pass for a single token
    pub fn forward(&self, token_id: u32, pos: usize, kv_cache: &mut KVCache) -> Vec<f32> {
        let hidden_size = self.config.hidden_size;

        // Get token embedding
        let token_idx = token_id as usize;
        let mut hidden: Vec<f32> = self.weights.embed_tokens
            [token_idx * hidden_size..(token_idx + 1) * hidden_size]
            .to_vec();

        // Process through layers
        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            // Input LayerNorm
            let normed = self.rms_norm(&hidden, &layer.input_layernorm, self.config.rms_norm_eps);

            // Self-attention with residual
            let attn_out = self.attention(&normed, layer, layer_idx, pos, kv_cache);
            for i in 0..hidden_size {
                hidden[i] += attn_out[i];
            }

            // Post-attention LayerNorm
            let normed = self.rms_norm(
                &hidden,
                &layer.post_attention_layernorm,
                self.config.rms_norm_eps,
            );

            // MLP with residual
            let mlp_out = self.mlp(&normed, layer);
            for i in 0..hidden_size {
                hidden[i] += mlp_out[i];
            }
        }

        // Final LayerNorm
        let hidden = self.rms_norm(&hidden, &self.weights.norm_weight, self.config.rms_norm_eps);

        // LM head: compute logits
        let vocab_size = self.config.vocab_size;
        Self::matvec(&self.weights.lm_head, &hidden, vocab_size, hidden_size)
    }

    /// Generate tokens autoregressively
    #[allow(dead_code)]
    pub fn generate(
        &self,
        input_ids: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        eos_token_id: u32,
    ) -> Vec<u32> {
        let mut kv_cache = KVCache::new(self.config.num_hidden_layers, self.config.num_kv_heads);
        let mut generated = Vec::new();

        // Process prompt tokens
        let mut last_logits = vec![0.0f32; self.config.vocab_size];
        for (pos, &token_id) in input_ids.iter().enumerate() {
            last_logits = self.forward(token_id, pos, &mut kv_cache);
        }

        // Generate new tokens
        let mut pos = input_ids.len();
        for _ in 0..max_new_tokens {
            // Sample next token
            let next_token = self.sample(&last_logits, temperature, top_p);

            // Check for EOS
            if next_token == eos_token_id {
                break;
            }

            generated.push(next_token);

            // Forward pass for next token
            last_logits = self.forward(next_token, pos, &mut kv_cache);
            pos += 1;
        }

        generated
    }

    /// Sample from logits using temperature and top-p
    fn sample(&self, logits: &[f32], temperature: f32, top_p: f32) -> u32 {
        if temperature <= 0.0 {
            // Greedy: return argmax
            return logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
        }

        // Apply temperature
        let scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();

        // Softmax
        let max_logit = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_logits: Vec<f32> = scaled.iter().map(|&l| (l - max_logit).exp()).collect();
        let sum_exp: f32 = exp_logits.iter().sum();
        let probs: Vec<f32> = exp_logits.iter().map(|&e| e / sum_exp).collect();

        // Top-p (nucleus) sampling
        let mut indexed: Vec<(usize, f32)> = probs.iter().cloned().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        let mut cumsum = 0.0;
        let mut cutoff_idx = indexed.len();
        for (i, (_, p)) in indexed.iter().enumerate() {
            cumsum += p;
            if cumsum > top_p {
                cutoff_idx = i + 1;
                break;
            }
        }

        // Renormalize
        let candidates = &indexed[..cutoff_idx];
        let total: f32 = candidates.iter().map(|(_, p)| p).sum();
        let normalized: Vec<(usize, f32)> = candidates
            .iter()
            .map(|(idx, p)| (*idx, p / total))
            .collect();

        // Sample
        let r: f32 = rand::random();
        let mut cumsum = 0.0;
        for &(idx, p) in &normalized {
            cumsum += p;
            if r < cumsum {
                return idx as u32;
            }
        }

        // Fallback
        normalized.last().map(|(idx, _)| *idx as u32).unwrap_or(0)
    }
}
