//! Inference engine sub-module — split out of the original `engine.rs`.
//!
//! Each sub-file adds an `impl InferenceEngine` block. Private helpers are
//! `pub(super)` so siblings and `mod.rs` can call them.

#![allow(unused_imports)]

use crate::errors::{ApiError, ApiResult};
use crate::models::{GenerateOutput, SamplingParams};
use ndarray::Array2;
use rullur_core::{Backend, BackendType, DataType};
use rullur_cpu::CpuBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclId;
use rullur_distributed::{DistributedBackend, HybridParallelManager, ParallelConfig, ProcessGroup};
use rullur_executor::serving_engine::StopReason as ServingStopReason;
use rullur_executor::{
    EngineStats as ServingEngineStats, GenerationOutput, GenerationParams, InferenceSession,
    LoRAAdapter, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator, StreamToken, Vocabulary,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{
    map_backend_selection, BackendSelection, DistributedInitResult, EngineStats,
    ExecutorStreamEvent, GenerationRequest, GenerationResult, InferenceEngine, LayerBoundary,
    PendingRequest, SessionBackedModel,
};

impl InferenceEngine {
    /// Create a new inference engine without a loaded model
    pub fn new(
        model_name: String,
        tokenizer_path: &str,
        backend_type: BackendSelection,
        allow_placeholder: bool,
        dtype: DataType,
    ) -> ApiResult<Self> {
        let tokenizer_raw = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        let backend = Self::create_backend(backend_type)?;
        let vocab_size = tokenizer_raw.get_vocab_size(true);

        // Read EOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let eos_token_id = tokenizer_raw
            .token_to_id("<|end_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("</s>"))
            .unwrap_or(2);

        // Additional EOS tokens for multi-EOS models (e.g., Llama-3.1 has <|eot_id|>)
        let additional_eos_token_ids: Vec<u32> = [tokenizer_raw.token_to_id("<|eot_id|>")]
            .into_iter()
            .flatten()
            .collect();

        // Read BOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let bos_token_id = tokenizer_raw
            .token_to_id("<|begin_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("<s>"));

        if !additional_eos_token_ids.is_empty() {
            tracing::info!(
                "EOS token ID: {}, additional EOS tokens: {:?}, BOS token ID: {:?}",
                eos_token_id,
                additional_eos_token_ids,
                bos_token_id
            );
        }

        let tokenizer = Arc::new(tokenizer_raw);

        let (distributed_backend, hybrid_manager, parallel_config, tp_rank, pp_rank) =
            Self::try_init_distributed();

        Ok(Self {
            model_name,
            tokenizer,
            backend,
            backend_type,
            allow_placeholder,
            stats: parking_lot::RwLock::new(EngineStats::default()),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id,
            serving_engine: None,
            request_tx: None,
            step_loop_handle: None,
            shutdown_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            session: None,
            draft_session: None,
            speculative: None,
            parallel_config,
            tp_rank,
            pp_rank,
            distributed_backend,
            hybrid_manager,
            dtype,
        })
    }

    /// Create engine with a pre-loaded inference session
    #[allow(clippy::too_many_arguments)]
    pub fn with_session(
        model_name: String,
        tokenizer_path: &str,
        session: Arc<InferenceSession>,
        max_seq_len: usize,
        max_batch_size: usize,
        gpu_max_batch: usize,
        eos_token_id_override: Option<u32>,
        dtype: DataType,
    ) -> ApiResult<Self> {
        Self::with_draft_session(
            model_name,
            tokenizer_path,
            session,
            None,
            max_seq_len,
            max_batch_size,
            gpu_max_batch,
            eos_token_id_override,
            dtype,
        )
    }

    /// Create engine with target and optional draft inference session
    #[allow(clippy::too_many_arguments)]
    pub fn with_draft_session(
        model_name: String,
        tokenizer_path: &str,
        session: Arc<InferenceSession>,
        draft_session: Option<Arc<InferenceSession>>,
        max_seq_len: usize,
        max_batch_size: usize,
        gpu_max_batch: usize,
        eos_token_id_override: Option<u32>,
        dtype: DataType,
    ) -> ApiResult<Self> {
        let tokenizer_raw = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        let tokenizer_vocab = tokenizer_raw.get_vocab_size(true);
        // Source the reshape/sampling vocab from the *graph* (the lm_head output
        // dim), not the tokenizer — models like Phi-3 pad the lm_head above the
        // tokenizer's reported vocab, and the decode reshape must match the
        // graph's actual output column count. See `infer_vocab_size` + the
        // PHI3_INFERENCE_BROKEN finding. Fall back to the tokenizer size only if
        // the graph exposes no output shape.
        let vocab_size = Self::infer_vocab_size(&session).unwrap_or(tokenizer_vocab);
        if vocab_size != tokenizer_vocab {
            tracing::info!(
                "Using graph vocab_size={} (tokenizer reports {}); reshape/sampling use the graph value",
                vocab_size,
                tokenizer_vocab
            );
        }

        // Read EOS token: use override if provided, otherwise try Llama-3/3.1 tokens, then legacy
        let eos_token_id = eos_token_id_override
            .or_else(|| tokenizer_raw.token_to_id("<|end_of_text|>"))
            .or_else(|| tokenizer_raw.token_to_id("</s>"))
            .unwrap_or(2);

        // Additional EOS tokens for multi-EOS models (e.g., Llama-3.1 has <|eot_id|>)
        let additional_eos_token_ids: Vec<u32> = [tokenizer_raw.token_to_id("<|eot_id|>")]
            .into_iter()
            .flatten()
            .collect();

        // Read BOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let bos_token_id = tokenizer_raw
            .token_to_id("<|begin_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("<s>"));

        tracing::info!(
            "Token config: EOS={}, additional EOS={:?}, BOS={:?}",
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id
        );

        let backend = session.backend();
        let backend_type = map_backend_selection(session.backend_type());

        let (distributed_backend, hybrid_manager, parallel_config, tp_rank, pp_rank) =
            Self::try_init_distributed();
        let tp_group = hybrid_manager
            .as_ref()
            .and_then(|m| m.groups().tp_group_for_rank(m.rank()).copied());

        // Derive model config from the compute graph
        let num_layers = Self::infer_num_layers(&session);
        let num_heads = Self::infer_num_heads(&session);
        let num_kv_heads = Self::infer_num_kv_heads(&session);
        let head_dim = Self::infer_head_dim(&session);

        // Analyze graph for layer boundaries (KV cache interception points)
        let layer_boundaries = SessionBackedModel::analyze_graph(&session);
        let hidden_size = num_heads * head_dim;

        tracing::info!(
            "Inferred model config: {} layers, {} heads, {} kv_heads, head_dim={}, hidden={}, vocab={}, {} layer boundaries found",
            num_layers, num_heads, num_kv_heads, head_dim, hidden_size, vocab_size, layer_boundaries.len()
        );

        // Initialize GPU-resident KV cache for autoregressive generation.
        // This eliminates host↔device copies on every attention layer.
        //
        // Use max_batch_size from the runtime config rather than a hardcoded
        // 32. v1 GPU KV cache supports batch=1 only; for larger configurations
        // the model_loader caps to `gpu_max_batch` (default 1, identical to
        // HEAD) with a warning. Hardcoding 32 here meant we allocated 32x the
        // KV cache the runtime would ever use, which OOMed on a 4090 for any
        // model with 32 KV heads (SmolLM2: 24 layers x 32 heads x 64 hd x 2
        // (k+v) x 4 bytes x 2048 seq x 32 batch = 24 GB, exceeds 4090 VRAM).
        // The model_loader's pre-call had already sized the cache correctly;
        // this second call was silently overwriting it with the oversized one.
        let gpu_max_batch_eff = gpu_max_batch.max(1);
        let kv_batch = max_batch_size.max(1).min(gpu_max_batch_eff);
        // KV cache dtype defaults to BF16 on Ada+ (sm_80+) so we halve the
        // memory bandwidth on decode and route through the existing bf16
        // FlashAttention v2 kernel; F32 elsewhere because lower compute caps
        // don't ship the bf16 attention path. Override with
        // `RULLUR_KV_CACHE_DTYPE=f32` to force the legacy path for A/B.
        let kv_dtype = choose_kv_cache_dtype(backend.as_ref());
        backend
            .init_kv_cache(
                num_layers,
                kv_batch,
                max_seq_len,
                num_kv_heads,
                head_dim,
                kv_dtype,
            )
            .map_err(|e| ApiError::Internal(format!("Failed to initialize KV cache: {}", e)))?;
        tracing::info!(
            "GPU-resident KV cache initialized: {} layers, batch={}, seq_len={}, dtype={:?}",
            num_layers,
            kv_batch,
            max_seq_len,
            kv_dtype,
        );

        // CUDA graph capture is BROKEN on every arch we have (sm_86 and sm_89
        // alike): the captured decode graph bakes a 1-token input_ids buffer,
        // so the first prefill of >1 token hits a host/device size mismatch and
        // poisons the capture ("operation failed due to a previous error during
        // capture"). `63768cc` (graph-cache invalidation on buffer resize) did
        // NOT fix it — reproduced on a 4090 (sm_89) by run
        // 20260617-2313-tl-graphverify (RULLUR_FORCE_CUDA_GRAPH=1): first
        // request → "Host copy size mismatch for BufferId(506): 44 != 4" +
        // "CUDA error at src/fused_kernels.cu:1369: operation failed due to a
        // previous error during capture", synthetic 0/5, sharegpt 0/6. See
        // docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md (Open).
        //
        // Ship capture OFF by default. `auto_on` is gated behind an
        // unreachable sentinel (sm >= 999) so the BARE `rullur serve` default
        // never turns capture on; operators can still force it on with
        // RULLUR_FORCE_CUDA_GRAPH=1 for experiments. The real fix is a
        // static-shape capture (re-capture per prefill length) — tracked in the
        // finding, out of v1 scope.
        // Env overrides:
        //   RULLUR_DISABLE_CUDA_GRAPH=1 → force off (the cell default)
        //   RULLUR_FORCE_CUDA_GRAPH=1   → force on (operator experiment)
        #[cfg(feature = "cuda")]
        {
            if let Some(cuda_backend) = backend.as_any().downcast_ref::<rullur_cuda::CudaBackend>()
            {
                let disabled = std::env::var("RULLUR_DISABLE_CUDA_GRAPH")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let forced = std::env::var("RULLUR_FORCE_CUDA_GRAPH")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);

                // Sentinel gate: never auto-enable until the variable-input
                // capture bug is fixed. sm_version() is at most ~100 today.
                let auto_on =
                    cuda_backend.backend_type().is_cuda() && cuda_backend.sm_version() >= 999;

                if !disabled && (forced || auto_on) {
                    cuda_backend.set_graph_capture_enabled(true);
                    tracing::info!(
                        "CUDA graph capture enabled (sm_version={}, forced={}, auto_on={})",
                        cuda_backend.sm_version(),
                        forced,
                        auto_on
                    );
                } else {
                    tracing::info!(
                        "CUDA graph capture disabled (sm_version={}, disabled={}, auto_on={}, forced={})",
                        cuda_backend.sm_version(),
                        disabled,
                        auto_on,
                        forced
                    );
                }
            }
        }

        let serving_config = ServingConfig {
            // Gate the continuous batcher to the GPU KV cache slot budget
            // (`gpu_max_batch`, default 1). With the default this is identical
            // to HEAD's single-active-request behavior, and it kills the latent
            // decode-corruption landmine where `ServingEngine` previously got
            // the UNCLAMPED `max_batch_size` (e.g. 8) and could schedule >1
            // decode requests into one `step()` while the KV cache had 1 slot
            // (forward() reset only `request_ids.first()`'s slot and the others
            // reused slot 0 via the single global `current_request_id`).
            // Step 3 of D011 raises this default once the per-batch decode
            // kernels ship.
            max_batch_size: max_batch_size.max(1).min(gpu_max_batch_eff),
            max_tokens_per_batch: 4096,
            block_size: 16,
            // BlockAllocator free-pool size. On the paged-KV path
            // (`RULLUR_PAGED_KV=1`) the scatter/paged kernels index the 4D
            // GPU cache `[num_layers, num_blocks, block_size, kv_hidden]` by the
            // block ids this allocator hands out, so an id >= the 4D pool size
            // is an out-of-bounds 4D write. The decomposer sizes that pool
            // `max_batch * ceil(max_seq_len / block_size)` with `max_batch =
            // gpu_max_batch` (model_loader threads the same value), so match it
            // exactly here — the allocator can then only hand out ids
            // 0..pool-1. At batch=1 the allocator deque never advances past
            // `ceil(max_seq_len / 16)` anyway (one request), which is why the
            // Task #24 batch=1 verify didn't surface this; the overflow is
            // batch>1-specific (the deque cycles past the pool). The flat
            // `CudaKVCache` path (paged off, default) doesn't index GPU memory
            // by block id, so it keeps the unchanged `1024` bookkeeping cap and
            // the default-OFF runtime stays byte-identical to HEAD.
            max_blocks: if super::session_model::paged_kv_enabled() {
                gpu_max_batch_eff * max_seq_len.div_ceil(16)
            } else {
                1024
            },
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            offload_config: Some(rullur_executor::OffloadConfig::default()),
            max_seq_len,
            request_timeout_secs: 600,
            bos_token_id,
            prepend_bos: bos_token_id.is_some(),
            turboquant_config: None,
            chunk_size: 512,
            dtype,
            draft_model_path: None,
            use_cuda_graphs: {
                #[cfg(feature = "cuda")]
                {
                    backend.backend_type().is_cuda()
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            },
            multi_step_size: 3,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
        };

        let model = SessionBackedModel {
            session: session.clone(),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids: additional_eos_token_ids.clone(),
            layer_boundaries,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            distributed_backend: distributed_backend.clone(),
            tp_group,
            lora_manager: std::sync::Mutex::new(None),
            current_adapter: std::sync::Mutex::new(None),
            paged_kv: super::session_model::paged_kv_enabled(),
        };

        // Wrap draft session as a ServableModel if available
        let draft_model: Option<Arc<dyn ServableModel>> = draft_session.as_ref().map(|draft| {
            let draft_layer_boundaries = SessionBackedModel::analyze_graph(draft);
            let draft_num_layers = Self::infer_num_layers(draft);
            let draft_num_heads = Self::infer_num_heads(draft);
            let draft_num_kv_heads = Self::infer_num_kv_heads(draft);
            let draft_head_dim = Self::infer_head_dim(draft);
            let draft_hidden_size = draft_num_heads * draft_head_dim;

            Arc::new(SessionBackedModel {
                session: draft.clone(),
                vocab_size,
                eos_token_id,
                additional_eos_token_ids: additional_eos_token_ids.clone(),
                layer_boundaries: draft_layer_boundaries,
                num_layers: draft_num_layers,
                num_heads: draft_num_heads,
                num_kv_heads: draft_num_kv_heads,
                head_dim: draft_head_dim,
                hidden_size: draft_hidden_size,
                distributed_backend: distributed_backend.clone(),
                tp_group,
                lora_manager: std::sync::Mutex::new(None),
                current_adapter: std::sync::Mutex::new(None),
                paged_kv: super::session_model::paged_kv_enabled(),
            }) as Arc<dyn ServableModel>
        });

        let tokenizer = Arc::new(tokenizer_raw);
        let serving_engine = Arc::new(
            ServingEngine::new(model, tokenizer.clone(), serving_config, draft_model).map_err(
                |e| ApiError::Internal(format!("Failed to create serving engine: {}", e)),
            )?,
        );

        let (request_tx, request_rx) = mpsc::unbounded_channel::<GenerationRequest>();
        let shutdown_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shutdown_flag_clone = shutdown_flag.clone();

        // Start the background step loop on a dedicated OS thread
        // to avoid Tokio scheduler interference and enable true CPU-GPU overlap.
        let engine_clone = serving_engine.clone();
        let backend_clone = backend.clone();
        let step_handle = tokio::task::spawn_blocking(move || {
            Self::run_step_loop_blocking(
                engine_clone,
                backend_clone,
                request_rx,
                shutdown_flag_clone,
            );
        });

        // Initialize speculative generator if draft model is available
        let speculative = draft_session.as_ref().map(|draft| {
            let spec_config = SpeculativeConfig {
                n_speculate: 4,
                draft_session: Some(draft.clone()),
                min_acceptance_rate: 0.4,
                adaptive: true,
                vocab_size,
                ngram_cache: None,
            };
            parking_lot::Mutex::new(SpeculativeGenerator::new(
                session.clone(),
                spec_config,
                max_seq_len,
            ))
        });

        Ok(Self {
            model_name,
            tokenizer,
            backend,
            backend_type,
            allow_placeholder: false,
            stats: parking_lot::RwLock::new(EngineStats::default()),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id,
            serving_engine: Some(serving_engine),
            request_tx: Some(request_tx),
            step_loop_handle: Some(step_handle),
            shutdown_flag,
            session: Some(session),
            draft_session,
            speculative,
            parallel_config,
            tp_rank,
            pp_rank,
            distributed_backend,
            hybrid_manager,
            dtype,
        })
    }

    /// Infer number of layers from the session graph
    pub(super) fn infer_num_layers(session: &InferenceSession) -> usize {
        let graph = session.graph();
        // Count attention ops. The paged-KV path (`RULLUR_PAGED_KV=1`) emits
        // `PagedAttentionV2` instead of `FlashAttention`, so it MUST be
        // recognized here — otherwise `num_layers` falls back to the hardcoded
        // 32 (wrong for any non-32-layer model; e.g. TinyLlama=22), which then
        // mis-sizes the flat `CudaKVCache` and the `SessionBackedModel` fields.
        // (Verified broken: run 20260623-2144-tl-pagedkv-ab inferred
        // "32 layers, head_dim=128" for a 22-layer/head_dim=64 model.)
        let attn_count = graph
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op.op_type,
                    rullur_micro_ops::MicroOpType::FlashAttention { .. }
                        | rullur_micro_ops::MicroOpType::Attention { .. }
                        | rullur_micro_ops::MicroOpType::PagedAttentionV2 { .. }
                        | rullur_micro_ops::MicroOpType::FusedRopeFlashAttention { .. }
                )
            })
            .count();

        if attn_count > 0 {
            attn_count
        } else {
            32
        }
    }

    /// Infer number of attention heads from the session graph
    pub(super) fn infer_num_heads(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention { num_heads, .. } = op.op_type {
                return num_heads;
            }
            // Paged-KV path emits PagedAttentionV2 (not FlashAttention); recognize
            // it so num_heads is inferred correctly (see infer_num_layers).
            if let rullur_micro_ops::MicroOpType::PagedAttentionV2 { num_heads, .. } = op.op_type {
                return num_heads;
            }
            // Fused attention path emits FusedRopeFlashAttention; recognize it
            // so num_heads is inferred correctly (see infer_num_layers).
            if let rullur_micro_ops::MicroOpType::FusedRopeFlashAttention { num_q_heads, .. } =
                op.op_type
            {
                return num_q_heads;
            }
        }
        32
    }

    /// Infer number of KV heads from the session graph
    pub(super) fn infer_num_kv_heads(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention {
                num_heads,
                num_kv_heads,
                ..
            } = op.op_type
            {
                return num_kv_heads.unwrap_or(num_heads);
            }
            // Paged-KV path emits PagedAttentionV2 (not FlashAttention); recognize
            // it so num_kv_heads is inferred correctly (see infer_num_layers).
            if let rullur_micro_ops::MicroOpType::PagedAttentionV2 { num_kv_heads, .. } = op.op_type
            {
                return num_kv_heads;
            }
            // Fused attention path emits FusedRopeFlashAttention; recognize it.
            if let rullur_micro_ops::MicroOpType::FusedRopeFlashAttention { num_kv_heads, .. } =
                op.op_type
            {
                return num_kv_heads;
            }
        }
        // Fallback: try RoPE ops
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::RoPE { num_kv_heads, .. } = op.op_type {
                return num_kv_heads;
            }
        }
        32
    }

    /// Infer head dimension from the session graph
    pub(super) fn infer_head_dim(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention { head_dim, .. } = op.op_type {
                return head_dim;
            }
            // Paged-KV path emits PagedAttentionV2 (not FlashAttention); recognize
            // it so head_dim is inferred correctly. Without this the fallback is
            // 128 (wrong for TinyLlama=64) — see infer_num_layers.
            if let rullur_micro_ops::MicroOpType::PagedAttentionV2 { head_dim, .. } = op.op_type {
                return head_dim;
            }
            // Fused attention path emits FusedRopeFlashAttention; recognize it.
            if let rullur_micro_ops::MicroOpType::FusedRopeFlashAttention { head_dim, .. } =
                op.op_type
            {
                return head_dim;
            }
        }
        128
    }

    /// Infer the model's output vocab (logits dimension) from the session graph.
    ///
    /// The graph's output tensor is the lm_head logits `[batch, seq, vocab]`,
    /// so its trailing dimension is the model's *true* output vocab — and that
    /// is exactly what `SessionBackedModel::forward` reshapes the output against
    /// (`ndarray::Array2::from_shape_vec((1, vocab_size), …)`). This MUST be
    /// sourced from the graph, NOT the tokenizer: some models pad the
    /// embedding/lm_head matrix to a size larger than the tokenizer reports.
    /// Phi-3 is the case in point — `config.json` declares `vocab_size = 32064`
    /// (and the lm_head is `[3072, 32064]`), but the tokenizer only defines ids
    /// up to ~32014 because the trailing ~50 ids are reserved/unused. Using the
    /// tokenizer size there makes every decode reshape fail with
    /// `incompatible shapes` (`output_f32.len() = 32064 != vocab_size = 32014`).
    /// LLaMA-family happens to work only because its tokenizer size equals its
    /// config size (no padding gap). See `docs/findings/PHI3_INFERENCE_BROKEN.md`.
    ///
    /// Returns `None` if the graph has no outputs / no resolvable output shape,
    /// in which case the caller falls back to the tokenizer-derived size.
    pub(super) fn infer_vocab_size(session: &InferenceSession) -> Option<usize> {
        let graph = session.graph();
        let out_id = session.output_ids().first()?;
        let shape = graph.tensor_shapes.get(out_id)?;
        shape.dims.last().copied()
    }

    pub(super) fn create_backend(backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
        match backend_type {
            BackendSelection::Cpu => Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>),
            #[cfg(feature = "cuda")]
            BackendSelection::Cuda => {
                use rullur_cuda::CudaBackend;
                CudaBackend::new(0)
                    .map(|b| Arc::new(b) as Arc<dyn Backend>)
                    .map_err(|e| {
                        ApiError::Internal(format!("Failed to create CUDA backend: {}", e))
                    })
            }
            #[cfg(feature = "metal")]
            BackendSelection::Metal => {
                tracing::info!(
                    "Metal backend selected, using CPU backend (Metal integration pending)"
                );
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            BackendSelection::Auto => {
                #[cfg(feature = "cuda")]
                {
                    use rullur_cuda::CudaBackend;
                    if let Ok(cuda_backend) = CudaBackend::new(0) {
                        tracing::info!("Using CUDA backend with temporary CPU execution bridge");
                        return Ok(Arc::new(cuda_backend) as Arc<dyn Backend>);
                    }
                }
                tracing::info!("Using CPU backend");
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[allow(unreachable_patterns)]
            _ => Err(ApiError::Internal(format!(
                "Backend {:?} not supported in this build",
                backend_type
            ))),
        }
    }
}

/// Decide the KV-cache element dtype.
///
/// The eventual goal is BF16 on Ada+ (sm_80+) so the cache reads route
/// through the existing bf16 FlashAttention v2 kernel and halve decode
/// memory bandwidth. The plumbing — trait sig, `CudaKVCache` enum
/// Pick a KV cache dtype for the active backend.
///
/// Decode is bandwidth-bound on the KV cache walk, and bf16 halves that
/// bandwidth versus f32. The Phase-2 dispatch wires bf16 append and
/// decode kernels on the CUDA path
/// (`kv_cache_append_f32_to_bf16`, `flattened_attention_decode_gqa_bf16_cache`),
/// so any sm_80+ CUDA backend (Ampere/Ada/Hopper/Blackwell) defaults to
/// BF16. Everything else stays on F32.
///
/// `RULLUR_KV_CACHE_DTYPE=f32` forces the legacy path for A/B comparison
/// or when triaging an accuracy regression; `RULLUR_KV_CACHE_DTYPE=bf16`
/// forces the new path even on backends where it isn't the default.
pub(crate) fn choose_kv_cache_dtype(backend: &dyn Backend) -> DataType {
    if let Ok(override_value) = std::env::var("RULLUR_KV_CACHE_DTYPE") {
        match override_value.to_lowercase().as_str() {
            "f32" | "fp32" | "float32" => return DataType::F32,
            "bf16" | "bfloat16" => return DataType::BF16,
            other => tracing::warn!(
                requested = %other,
                "RULLUR_KV_CACHE_DTYPE unrecognised; falling back to backend default"
            ),
        }
    }

    let bt = backend.backend_type();
    if matches!(
        bt,
        BackendType::CudaAmpere
            | BackendType::CudaAda
            | BackendType::CudaHopper
            | BackendType::CudaBlackwell
    ) {
        DataType::BF16
    } else {
        DataType::F32
    }
}
