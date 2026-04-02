//! Inference engine
//!
//! Manages model loading and inference execution.

use crate::errors::{ApiError, ApiResult};
use crate::models::{SamplingParams, GenerateOutput};
use parking_lot::{RwLock, Mutex};
use rullur_core::Backend;
use rullur_cpu::CpuBackend;
use rullur_executor::{
    GenerationConfig, InferenceSession, SamplingStrategy, StreamingGenerator, TextGenerator,
    StreamConfig,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

/// Backend selection for inference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendSelection {
    /// CPU backend (always available)
    Cpu,
    /// CUDA backend (requires CUDA support)
    #[cfg(feature = "cuda")]
    Cuda,
    /// ROCm backend (requires ROCm support)
    #[cfg(feature = "rocm")]
    Rocm,
    /// Metal backend (requires Metal support)
    #[cfg(feature = "metal")]
    Metal,
    /// Auto-detect best available backend
    Auto,
}

/// Inference engine
pub struct InferenceEngine {
    model_name: String,
    tokenizer: Arc<Tokenizer>,
    backend: Arc<dyn Backend>,
    backend_type: BackendSelection,
    // Wrapped in Mutex to allow async operations to take ownership
    text_generator: Option<Arc<Mutex<TextGenerator>>>,
    session: Option<Arc<InferenceSession>>,
    stats: Arc<RwLock<EngineStats>>,
    vocab_size: usize,
}

#[derive(Debug, Default)]
pub struct EngineStats {
    pub requests_completed: u64,
    pub requests_failed: u64,
    pub total_generation_time: f64,
    pub total_tokens_generated: u64,
    pub num_running: usize,
    pub num_waiting: usize,
}

impl InferenceEngine {
    /// Create new inference engine with specified backend
    pub fn new(
        model_name: String,
        tokenizer_path: &str,
        backend_type: BackendSelection,
    ) -> ApiResult<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        // Initialize backend
        let backend = Self::create_backend(backend_type)?;

        // Get vocab size from tokenizer
        let vocab_size = tokenizer.get_vocab_size(true);

        Ok(Self {
            model_name,
            tokenizer: Arc::new(tokenizer),
            backend,
            backend_type,
            text_generator: None,
            session: None,
            stats: Arc::new(RwLock::new(EngineStats::default())),
            vocab_size,
        })
    }

    /// Create new inference engine with model graph and session
    ///
    /// This is the full initialization path that should be used when you have
    /// a loaded model and compute graph.
    pub fn with_session(
        model_name: String,
        tokenizer_path: &str,
        session: Arc<InferenceSession>,
        max_seq_len: usize,
    ) -> ApiResult<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        let vocab_size = tokenizer.get_vocab_size(true);

        // Create generation config
        let gen_config = GenerationConfig {
            max_new_tokens: 512,
            max_seq_len,
            sampling_strategy: SamplingStrategy::Greedy,
            stop_token_ids: vec![2], // EOS token
            use_kv_cache: true,
        };

        // Create text generator
        let text_gen = TextGenerator::new(session.clone(), gen_config);

        // Create CPU backend (could be extracted from session in full implementation)
        let backend = Arc::new(CpuBackend::new()) as Arc<dyn Backend>;

        Ok(Self {
            model_name,
            tokenizer: Arc::new(tokenizer),
            backend,
            backend_type: BackendSelection::Cpu,
            text_generator: Some(Arc::new(Mutex::new(text_gen))),
            session: Some(session),
            stats: Arc::new(RwLock::new(EngineStats::default())),
            vocab_size,
        })
    }

    /// Create backend based on selection
    fn create_backend(backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
        match backend_type {
            BackendSelection::Cpu => {
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[cfg(feature = "cuda")]
            BackendSelection::Cuda => {
                use rullur_cuda::CudaBackend;
                Ok(Arc::new(CudaBackend::new()
                    .map_err(|e| ApiError::Internal(format!("Failed to create CUDA backend: {}", e)))?) as Arc<dyn Backend>)
            }
            #[cfg(feature = "metal")]
            BackendSelection::Metal => {
                // Metal backend is only available on macOS
                // For now, fall back to CPU since MetalBackend doesn't impl Backend trait yet
                tracing::info!("Metal backend selected, using CPU backend (Metal integration pending)");
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            BackendSelection::Auto => {
                // Try CUDA first, then Metal, fall back to CPU
                #[cfg(feature = "cuda")]
                {
                    use rullur_cuda::CudaBackend;
                    if let Ok(cuda_backend) = CudaBackend::new() {
                        return Ok(Arc::new(cuda_backend) as Arc<dyn Backend>);
                    }
                }
                // Fallback to CPU
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[allow(unreachable_patterns)]
            _ => Err(ApiError::Internal(format!(
                "Backend {:?} not supported in this build",
                backend_type
            ))),
        }
    }

    /// Get model name
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Generate text from prompt
    pub async fn generate(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<(Vec<GenerateOutput>, usize, f64)> {
        let start = Instant::now();

        // Increment running count
        {
            let mut stats = self.stats.write();
            stats.num_running += 1;
        }

        // Tokenize prompt
        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let input_token_ids: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_tokens = input_token_ids.len();

        // Generate based on whether we have a real generator or not
        let (generated_text, generated_tokens, finish_reason) = if let Some(ref text_gen) = self.text_generator {
            // Use real TextGenerator
            let mut generator = text_gen.lock();

            // Note: The current generator uses its own sampling config
            // In a full implementation, you'd want to create a new generator
            // with the desired sampling params or make the config mutable
            let result_tokens = tokio::task::block_in_place(|| {
                generator.generate(&input_token_ids)
                    .map_err(|e| ApiError::InferenceError(e.to_string()))
            })?;

            // Decode generated tokens
            let decoded = self.tokenizer
                .decode(&result_tokens[prompt_tokens..], false)
                .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

            let finish = if result_tokens.len() >= params.max_tokens {
                "length"
            } else {
                "stop"
            };

            (decoded, result_tokens[prompt_tokens..].to_vec(), finish.to_string())
        } else {
            // Fallback to placeholder generation
            // This happens when the engine is created without a session
            let generated_text = format!("Generated response for: {} (placeholder mode - load a model to enable real inference)", prompt);
            let generated_encoding = self
                .tokenizer
                .encode(generated_text.clone(), false)
                .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

            (generated_text, generated_encoding.get_ids().to_vec(), "length".to_string())
        };

        let output = GenerateOutput {
            text: generated_text,
            tokens: generated_tokens.clone(),
            finish_reason: Some(finish_reason),
            logprobs: None,
        };

        let generation_time = start.elapsed().as_secs_f64();

        // Update stats
        {
            let mut stats = self.stats.write();
            stats.num_running -= 1;
            stats.requests_completed += 1;
            stats.total_generation_time += generation_time;
            stats.total_tokens_generated += generated_tokens.len() as u64;
        }

        Ok((vec![output], prompt_tokens, generation_time))
    }

    /// Convert API sampling params to executor SamplingStrategy
    fn convert_sampling_params(params: &SamplingParams) -> SamplingStrategy {
        if params.temperature <= 0.0 {
            SamplingStrategy::Greedy
        } else if let Some(top_k) = params.top_k {
            SamplingStrategy::TopK {
                k: top_k,
                temperature: params.temperature,
            }
        } else {
            // Use top_p sampling (nucleus sampling)
            SamplingStrategy::TopP {
                p: params.top_p,
                temperature: params.temperature,
            }
        }
    }

    /// Convert stop strings to stop token IDs
    fn convert_stop_strings(&self, stop_strings: Option<Vec<String>>) -> Vec<u32> {
        if let Some(stops) = stop_strings {
            stops.iter()
                .filter_map(|s| {
                    // Try to encode each stop string and get the first token
                    self.tokenizer.encode(s.as_str(), false).ok()
                        .and_then(|enc| enc.get_ids().first().copied())
                })
                .collect()
        } else {
            vec![2] // Default EOS token
        }
    }

    /// Generate chat completion
    pub async fn chat_completion(
        &self,
        messages: Vec<crate::models::ChatMessage>,
        params: SamplingParams,
    ) -> ApiResult<(String, usize, usize)> {
        // Auto-detect chat template from model name
        let template = crate::chat_template::ChatTemplate::from_model(&self.model_name)
            .unwrap_or_else(|_| {
                // Fallback to LLaMA-2 if detection fails
                tracing::warn!("Could not auto-detect chat template, using LLaMA-2 format as fallback");
                crate::chat_template::ChatTemplate::llama2()
            });

        // Apply template to format messages
        let prompt = template.apply(&messages)?;

        // Generate
        let (outputs, prompt_tokens, _) = self.generate(prompt, params).await?;

        let completion_text = outputs
            .first()
            .map(|o| o.text.clone())
            .unwrap_or_default();
        let completion_tokens = outputs
            .first()
            .map(|o| o.tokens.len())
            .unwrap_or(0);

        Ok((completion_text, prompt_tokens, completion_tokens))
    }

    /// Generate streaming tokens
    ///
    /// Returns a channel receiver that will yield tokens as they're generated
    pub async fn generate_stream(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<mpsc::Receiver<StreamToken>> {
        // Tokenize prompt
        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let input_token_ids: Vec<u32> = encoding.get_ids().to_vec();

        if let Some(ref session) = self.session {
            // Convert stop strings to stop token IDs
            let stop_token_ids = self.convert_stop_strings(params.stop.clone());

            // Use real StreamingGenerator
            let stream_config = StreamConfig {
                max_tokens: params.max_tokens,
                stop_tokens: stop_token_ids,
                sampling_strategy: Self::convert_sampling_params(&params),
                include_logprobs: false,
                include_stats: true,
                channel_buffer_size: 10,
            };

            let mut streaming_gen = StreamingGenerator::new(session.clone(), stream_config);

            let rx = streaming_gen.generate_stream(input_token_ids).await
                .map_err(|e| ApiError::InferenceError(e.to_string()))?;

            Ok(rx)
        } else {
            // Fallback: Create a simple stream that sends placeholder tokens
            let (tx, rx) = mpsc::channel(10);
            let tokenizer = self.tokenizer.clone();

            tokio::spawn(async move {
                // Send a few placeholder tokens
                let placeholder_text = format!("Streaming response for: {}", prompt);
                if let Ok(encoding) = tokenizer.encode(placeholder_text, false) {
                    let tokens = encoding.get_ids();
                    for (i, &token_id) in tokens.iter().enumerate() {
                        let stream_token = rullur_executor::StreamToken {
                            token_id,
                            text: None,
                            position: i,
                            logprob: None,
                            is_final: i == tokens.len() - 1,
                            stats: None,
                        };
                        if tx.send(stream_token).await.is_err() {
                            break;
                        }
                        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
                    }
                }
            });

            Ok(rx)
        }
    }

    /// Get current statistics
    pub fn get_stats(&self) -> EngineStats {
        self.stats.read().clone()
    }

    /// Get backend type
    pub fn backend_type(&self) -> BackendSelection {
        self.backend_type
    }

    /// Check if engine has a loaded model
    pub fn has_model(&self) -> bool {
        self.text_generator.is_some() && self.session.is_some()
    }

    /// Get vocab size
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Tokenize text
    pub fn tokenize(&self, text: &str) -> ApiResult<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        Ok(encoding.get_ids().to_vec())
    }

    /// Detokenize tokens
    pub fn detokenize(&self, tokens: &[u32]) -> ApiResult<String> {
        self.tokenizer
            .decode(tokens, false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))
    }
}

// Re-export StreamToken from executor for use in handlers
pub use rullur_executor::StreamToken;

impl Clone for EngineStats {
    fn clone(&self) -> Self {
        Self {
            requests_completed: self.requests_completed,
            requests_failed: self.requests_failed,
            total_generation_time: self.total_generation_time,
            total_tokens_generated: self.total_tokens_generated,
            num_running: self.num_running,
            num_waiting: self.num_waiting,
        }
    }
}
