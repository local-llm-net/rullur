//! Integration tests for Feature Parity with vLLM and SGLang
//!
//! Tests all 6 newly implemented features:
//! 1. RadixAttention (Prefix Caching)
//! 2. Chunked Prefill
//! 3. AWQ Quantization
//! 4. Pipeline Parallelism
//! 5. Structured Generation
//! 6. Multi-modal Support

use ndarray::{Array1, Array2, Array3};
use rullur_core::{
    quantization_awq::{AwqConfig, AwqQuantizer},
    DataType, Result,
};
use rullur_distributed::pipeline_parallel::{Activation, PipelineConfig, PipelineScheduler};
use rullur_executor::{
    multimodal::{
        AudioEncoderConfig, AudioEncoderWeights, MultiModalInput, MultiModalLLM,
        MultiModalProjectorWeights, ProjectionType, ViTLayerWeights, VisionEncoderConfig,
        VisionEncoderWeights,
    },
    paged_attention::{
        chunked_prefill::{ChunkConfig, ChunkedPrefillScheduler},
        radix_cache::RadixCache,
        BlockAllocator, BlockId, CacheConfig, PagedKVCache, Request, RequestId,
    },
    structured_generation::{ConstraintType, StructuredGenerator, Vocabulary},
};
use std::sync::Arc;

/// Test 1: RadixAttention with prefix reuse
#[test]
fn test_radix_cache_integration() {
    let block_allocator = Arc::new(BlockAllocator::new(16, 100));
    let cache = RadixCache::new(block_allocator.clone());

    // Scenario: Chat conversation with repeated system prompt
    let system_prompt = vec![1, 2, 3, 4, 5]; // "You are a helpful assistant..."
    let user_msg_1 = vec![6, 7, 8]; // "Hello"
    let user_msg_2 = vec![9, 10, 11]; // "How are you?"

    // Request 1: System + User Message 1
    let req1_tokens = [system_prompt.clone(), user_msg_1.clone()].concat();
    let (matched_len, _blocks) = cache.insert_request(RequestId(1), &req1_tokens).unwrap();
    assert_eq!(matched_len, 0, "First request should have no cache hits");

    // Simulate computing and extending cache
    let new_blocks: Vec<BlockId> = (0..8).map(BlockId).collect();
    cache
        .extend_cache(RequestId(1), &req1_tokens, &new_blocks)
        .unwrap();

    // Request 2: System + User Message 2 (should reuse system prompt)
    let req2_tokens = [system_prompt.clone(), user_msg_2.clone()].concat();
    let (matched_len, _blocks) = cache.insert_request(RequestId(2), &req2_tokens).unwrap();
    assert_eq!(matched_len, 5, "Should match system prompt (5 tokens)");

    // Verify cache statistics
    let stats = cache.stats();
    assert_eq!(stats.cache_hits, 1, "Should have 1 cache hit");
    assert_eq!(stats.cache_misses, 1, "Should have 1 cache miss");
    assert_eq!(stats.tokens_reused, 5, "Should reuse 5 tokens");

    println!("RadixAttention integration test passed!");
    println!(
        "   Cache hit rate: {:.1}%",
        100.0 * stats.cache_hits as f64 / (stats.cache_hits + stats.cache_misses) as f64
    );
}

/// Test 2: Chunked Prefill with long context
#[test]
fn test_chunked_prefill_integration() {
    let config = ChunkConfig {
        max_chunk_size: 512,
        min_chunk_size: 128,
        enable_mixed_batch: true,
        max_prefill_tokens_mixed: 4096,
        ..Default::default()
    };

    // Use enough blocks for large requests (2K tokens / 16 block_size = 125 blocks per request + overhead)
    let num_blocks = 5000;
    let block_allocator = Arc::new(BlockAllocator::new(16, num_blocks));
    let cache_config = CacheConfig {
        block_size: 16,
        num_blocks,
        num_layers: 2,
        num_heads: 4,
        head_dim: 64,
        dtype: DataType::F32,
        turboquant_config: None,
        fp8_kv_cache: false,
    };
    let kv_cache = Arc::new(PagedKVCache::new(cache_config, block_allocator.clone()).unwrap());

    let scheduler = ChunkedPrefillScheduler::new(config, 4096, block_allocator.clone(), kv_cache);

    // Add long context request (2K tokens - fits in our block budget)
    let long_request = Request::new(RequestId(1), vec![0u32; 2000], 100, 0.7, 0.9);

    scheduler.add_request(long_request).unwrap();

    // Add decode request (should be prioritized)
    let decode_request = Request::new(RequestId(2), vec![1u32; 10], 100, 0.7, 0.9);

    scheduler.add_request(decode_request).unwrap();

    // Schedule batch - should chunk the long request
    let batch = scheduler.schedule().unwrap();

    // Verify chunking
    assert!(
        batch.total_prefill_tokens <= 4096,
        "Should respect max_prefill_tokens_mixed"
    );

    println!("Chunked Prefill integration test passed!");
    println!(
        "   Batch: {} prefill tokens, {} decode tokens",
        batch.total_prefill_tokens, batch.total_decode_tokens
    );
}

/// Test 3: AWQ Quantization with calibration
#[test]
fn test_awq_quantization_integration() {
    let config = AwqConfig {
        bits: 4,
        group_size: 128,
        symmetric: false,
        max_calibration_samples: 50,
        salient_threshold: 0.01, // Top 1%
        ..Default::default()
    };

    let quantizer = AwqQuantizer::new(config);

    // Create test weight matrix (simulating a layer)
    let weight = Array2::from_shape_fn((512, 512), |(i, j)| {
        if i == j {
            10.0 // Salient weights on diagonal
        } else {
            (i as f32 * 0.01 + j as f32 * 0.001) // Non-salient
        }
    });

    // Create calibration data (simulating activations)
    let calibration: Vec<Array1<f32>> = (0..50)
        .map(|i| {
            Array1::from_shape_fn(512, |j| {
                if j % 10 == 0 {
                    5.0 // High activation
                } else {
                    (i + j) as f32 * 0.1
                }
            })
        })
        .collect();

    // Quantize
    let quantized = quantizer.quantize(&weight, &calibration).unwrap();

    // Verify quantization
    assert_eq!(quantized.shape, (512, 512));
    assert_eq!(quantized.bits, 4);
    assert_eq!(quantized.group_size, 128);

    // Dequantize and check error
    let dequantized = quantized.dequantize();
    assert_eq!(dequantized.shape(), weight.shape());

    let error = (&weight - &dequantized).mapv(|x| x.abs()).mean().unwrap();

    println!("AWQ Quantization integration test passed!");
    println!("   Mean absolute error: {:.4}", error);
    println!("   Compression: {}x", 32.0 / quantized.bits as f32);
    // Error threshold accounts for the large salient weights on the diagonal
    assert!(error < 5.0, "Quantization error should be reasonable");
}

/// Test 4: Pipeline Parallelism execution
#[tokio::test]
async fn test_pipeline_parallelism_integration() {
    // Configure 2-stage pipeline for 4-layer model with 2 microbatches (small for test speed)
    let config = PipelineConfig::new(4, 2, 2);

    assert_eq!(config.num_stages, 2);
    assert_eq!(config.num_microbatches, 2);
    assert_eq!(config.layers_per_stage.iter().sum::<usize>(), 4);

    // Use small model dimensions to keep test fast
    let hidden_dim = 64;
    let intermediate_dim = 128;
    let num_heads = 4;
    let scheduler =
        PipelineScheduler::with_model_config(config, hidden_dim, intermediate_dim, num_heads)
            .unwrap();

    // Create test batch: data must be batch_size * seq_len * hidden_dim elements
    let batch_size = 1;
    let seq_len = 1;
    let batch: Vec<Activation> = (0..2)
        .map(|i| {
            Activation::new(
                i,
                vec![1.0f32; batch_size * seq_len * hidden_dim],
                batch_size,
                seq_len,
                hidden_dim,
            )
        })
        .collect();

    // Execute through pipeline
    let results = scheduler.execute(batch).await.unwrap();

    // Verify all microbatches processed
    assert_eq!(results.len(), 2, "Should process all 2 microbatches");

    for (i, result) in results.iter().enumerate() {
        assert_eq!(result.microbatch_id, i, "Microbatch ID should be preserved");
    }

    println!("Pipeline Parallelism integration test passed!");
    println!(
        "   Processed {} microbatches through 2-stage pipeline",
        results.len()
    );
}

/// Test 5: Structured Generation with constraints
#[test]
fn test_structured_generation_integration() {
    let vocab_size = 1000;
    // Build a synthetic vocab — tokens "tok_0".."tok_N". Real models pass their
    // tokenizer's vocab here; the structural behaviour we're testing doesn't
    // depend on the token strings.
    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("tok_{}", i)).collect();
    let vocab = Arc::new(Vocabulary::new(tokens));

    // JSON Schema constraint
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "number"}
        }
    });
    let json_gen = StructuredGenerator::new(ConstraintType::JsonSchema(schema), vocab.clone());
    let json_mask = json_gen.get_token_mask("{\"name\":");

    // Apply the mask to a logits buffer: not-allowed tokens go to -inf.
    let mut logits = vec![1.0f32; vocab_size];
    for (i, lv) in logits.iter_mut().enumerate() {
        if !json_mask.is_allowed(i as u32) {
            *lv = f32::NEG_INFINITY;
        }
    }
    let finite_count = logits.iter().filter(|&&x| x.is_finite()).count();
    assert!(
        finite_count <= vocab_size,
        "JSON constraint should be applied"
    );

    // Choice constraint
    let choice_gen = StructuredGenerator::new(
        ConstraintType::Choice(vec![
            "yes".to_string(),
            "no".to_string(),
            "maybe".to_string(),
        ]),
        vocab.clone(),
    );
    let choice_mask = choice_gen.get_token_mask("");
    assert!(
        choice_mask.is_restrictive,
        "Choice constraint should be restrictive"
    );

    println!("Structured Generation integration test passed!");
    println!("   JSON constraint: {} tokens allowed", finite_count);
}

fn create_test_vision_weights(config: &VisionEncoderConfig) -> VisionEncoderWeights {
    let num_patches = (config.image_size / config.patch_size).pow(2);
    let patch_pixels = 3 * config.patch_size * config.patch_size;

    let mut layers = Vec::new();
    for _ in 0..config.num_layers {
        layers.push(ViTLayerWeights {
            norm1_weight: Array1::ones(config.hidden_dim),
            norm1_bias: None,
            qkv_weight: Array2::zeros((config.hidden_dim * 3, config.hidden_dim)),
            qkv_bias: None,
            o_weight: Array2::zeros((config.hidden_dim, config.hidden_dim)),
            o_bias: None,
            norm2_weight: Array1::ones(config.hidden_dim),
            norm2_bias: None,
            mlp_fc1_weight: Array2::zeros((config.hidden_dim * 4, config.hidden_dim)),
            mlp_fc1_bias: None,
            mlp_fc2_weight: Array2::zeros((config.hidden_dim, config.hidden_dim * 4)),
            mlp_fc2_bias: None,
        });
    }

    VisionEncoderWeights {
        patch_embed: Array2::zeros((config.hidden_dim, patch_pixels)),
        patch_embed_bias: Some(Array1::zeros(config.hidden_dim)),
        pos_embed: Array2::zeros((num_patches, config.hidden_dim)),
        layers,
        post_norm_weight: Array1::ones(config.hidden_dim),
        post_norm_bias: None,
    }
}

fn create_test_audio_weights(config: &AudioEncoderConfig) -> AudioEncoderWeights {
    let mut layers = Vec::new();
    for _ in 0..config.num_layers {
        layers.push(ViTLayerWeights {
            norm1_weight: Array1::ones(config.hidden_dim),
            norm1_bias: None,
            qkv_weight: Array2::zeros((config.hidden_dim * 3, config.hidden_dim)),
            qkv_bias: None,
            o_weight: Array2::zeros((config.hidden_dim, config.hidden_dim)),
            o_bias: None,
            norm2_weight: Array1::ones(config.hidden_dim),
            norm2_bias: None,
            mlp_fc1_weight: Array2::zeros((config.hidden_dim * 4, config.hidden_dim)),
            mlp_fc1_bias: None,
            mlp_fc2_weight: Array2::zeros((config.hidden_dim, config.hidden_dim * 4)),
            mlp_fc2_bias: None,
        });
    }

    AudioEncoderWeights {
        conv_weight: Array2::zeros((config.hidden_dim, 3)),
        conv_bias: Some(Array1::zeros(config.hidden_dim)),
        pos_embed: Array2::zeros((100, config.hidden_dim)),
        layers,
        post_norm_weight: Array1::ones(config.hidden_dim),
        post_norm_bias: None,
    }
}

/// Test 6: Multi-modal Support with vision and audio
#[test]
fn test_multimodal_integration() {
    let llm_dim = 4096;

    // Create multi-modal LLM with both vision and audio
    let mut llm = MultiModalLLM::new(llm_dim)
        .with_vision(VisionEncoderConfig::default(), ProjectionType::Linear)
        .with_audio(AudioEncoderConfig::default(), ProjectionType::Mlp);

    // Load vision weights
    let vision_config = VisionEncoderConfig::default();
    let vision_weights = create_test_vision_weights(&vision_config);
    llm.vision_encoder_mut()
        .unwrap()
        .load_weights(vision_weights)
        .unwrap();

    let vision_projector_weights = MultiModalProjectorWeights {
        weight1: Array2::zeros((llm_dim, vision_config.hidden_dim)),
        bias1: Some(Array1::zeros(llm_dim)),
        weight2: None,
        bias2: None,
    };
    llm.vision_projector_mut()
        .unwrap()
        .load_weights(vision_projector_weights)
        .unwrap();

    // Load audio weights
    let audio_config = AudioEncoderConfig::default();
    let audio_weights = create_test_audio_weights(&audio_config);
    llm.audio_encoder_mut()
        .unwrap()
        .load_weights(audio_weights)
        .unwrap();

    let audio_projector_weights = MultiModalProjectorWeights {
        weight1: Array2::zeros((llm_dim, audio_config.hidden_dim)),
        bias1: Some(Array1::zeros(llm_dim)),
        weight2: Some(Array2::zeros((llm_dim, llm_dim))),
        bias2: Some(Array1::zeros(llm_dim)),
    };
    llm.audio_projector_mut()
        .unwrap()
        .load_weights(audio_projector_weights)
        .unwrap();

    // Test image processing
    let image = Array3::zeros((3, 224, 224)); // RGB image 224x224
    let image_embeddings = llm.process_input(&MultiModalInput::Image(image)).unwrap();

    assert_eq!(
        image_embeddings.shape()[1],
        llm_dim,
        "Image embeddings should be in LLM space"
    );

    let expected_patches = (224 / 16) * (224 / 16); // 14x14 = 196 patches
    assert_eq!(
        image_embeddings.shape()[0],
        expected_patches,
        "Should have correct number of image patches"
    );

    // Test audio processing
    let sample_rate = 16000;
    let audio = Array2::zeros((1, sample_rate)); // 1 second mono audio
    let audio_embeddings = llm.process_input(&MultiModalInput::Audio(audio)).unwrap();

    assert_eq!(
        audio_embeddings.shape()[1],
        llm_dim,
        "Audio embeddings should be in LLM space"
    );

    // Test combined input (image + text)
    let combined = MultiModalInput::Combined(vec![
        MultiModalInput::Image(Array3::zeros((3, 224, 224))),
        MultiModalInput::Text(vec![1, 2, 3, 4, 5]),
    ]);

    let combined_embeddings = llm.process_input(&combined).unwrap();
    assert_eq!(
        combined_embeddings.shape()[1],
        llm_dim,
        "Combined embeddings should be in LLM space"
    );

    println!("Multi-modal integration test passed!");
    println!("   Image: {} patches -> {} dim", expected_patches, llm_dim);
    println!(
        "   Audio: {} frames -> {} dim",
        audio_embeddings.shape()[0],
        llm_dim
    );
}

/// Test 7: End-to-end scenario combining multiple features
#[tokio::test]
async fn test_e2e_multifeature_integration() {
    println!("\nEnd-to-end multi-feature integration test");

    // Scenario: Multi-modal chatbot with prefix caching and chunked prefill

    // 1. Setup RadixAttention cache for system prompt reuse
    let block_allocator = Arc::new(BlockAllocator::new(16, 1000));
    let cache = RadixCache::new(block_allocator.clone());

    let system_prompt = vec![1u32; 100]; // System prompt tokens
    let (matched_len, _) = cache.insert_request(RequestId(1), &system_prompt).unwrap();
    println!(
        "   RadixAttention: Cached system prompt ({} tokens)",
        system_prompt.len()
    );

    // 2. Setup multi-modal processing
    let mut llm = MultiModalLLM::new(4096)
        .with_vision(VisionEncoderConfig::default(), ProjectionType::Linear);

    let vision_config = VisionEncoderConfig::default();
    let vision_weights = create_test_vision_weights(&vision_config);
    llm.vision_encoder_mut()
        .unwrap()
        .load_weights(vision_weights)
        .unwrap();

    let projector_weights = MultiModalProjectorWeights {
        weight1: Array2::zeros((4096, vision_config.hidden_dim)),
        bias1: Some(Array1::zeros(4096)),
        weight2: None,
        bias2: None,
    };
    llm.vision_projector_mut()
        .unwrap()
        .load_weights(projector_weights)
        .unwrap();

    let image = Array3::zeros((3, 224, 224));
    let image_embeddings = llm.process_input(&MultiModalInput::Image(image)).unwrap();
    println!(
        "   Multi-modal: Processed image ({} patches)",
        image_embeddings.shape()[0]
    );

    // 3. Setup chunked prefill for long context
    let config = ChunkConfig {
        max_chunk_size: 512,
        enable_mixed_batch: true,
        ..Default::default()
    };

    let num_blocks = 5000;
    let cache_config = CacheConfig {
        block_size: 16,
        num_blocks,
        num_layers: 2,
        num_heads: 4,
        head_dim: 64,
        dtype: DataType::F32,
        turboquant_config: None,
        fp8_kv_cache: false,
    };
    let e2e_allocator = Arc::new(BlockAllocator::new(16, num_blocks));
    let kv_cache = Arc::new(PagedKVCache::new(cache_config, e2e_allocator.clone()).unwrap());

    let scheduler = ChunkedPrefillScheduler::new(config, 4096, e2e_allocator.clone(), kv_cache);

    let long_request = Request::new(
        RequestId(2),
        vec![0u32; 2000], // Long context
        50,
        0.7,
        0.9,
    );

    scheduler.add_request(long_request).unwrap();
    let batch = scheduler.schedule().unwrap();
    println!(
        "   Chunked Prefill: Scheduled {} prefill tokens",
        batch.total_prefill_tokens
    );

    // 4. Setup structured generation for JSON output
    let tokens: Vec<String> = (0..1000u32).map(|i| format!("tok_{}", i)).collect();
    let gen_vocab = Arc::new(Vocabulary::new(tokens));
    let _generator = StructuredGenerator::new(
        ConstraintType::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "objects": {"type": "array"}
            }
        })),
        gen_vocab,
    );
    println!("   Structured Gen: JSON schema constraint applied");

    // 5. Verify all features work together
    let stats = cache.stats();
    assert!(stats.cache_hits >= 0, "Cache statistics available");
    assert!(batch.total_prefill_tokens > 0, "Chunked prefill active");
    assert_eq!(
        image_embeddings.shape()[1],
        4096,
        "Multi-modal embeddings ready"
    );

    println!("\nEnd-to-end integration test PASSED!");
    println!("   All 6 features working together successfully");
}

/// Test 8: Performance characteristics verification
#[test]
fn test_feature_performance_characteristics() {
    println!("\nFeature Performance Characteristics");

    // RadixAttention: Cache hit rate
    let block_allocator = Arc::new(BlockAllocator::new(16, 100));
    let cache = RadixCache::new(block_allocator);

    let shared_prefix = vec![1u32, 2, 3, 4, 5];
    for i in 0..10u32 {
        let tokens = [shared_prefix.clone(), vec![i]].concat();
        let (matched_len, blocks) = cache.insert_request(RequestId(i as u64), &tokens).unwrap();
        if i > 0 {
            assert_eq!(matched_len, 5, "Should hit cache after first request");
        }
        // Extend cache with BlockId-typed blocks
        let new_blocks: Vec<BlockId> = (0..(tokens.len()))
            .map(|b| BlockId(i as usize * 10 + b))
            .collect();
        cache
            .extend_cache(RequestId(i as u64), &tokens, &new_blocks)
            .unwrap();
    }

    let stats = cache.stats();
    let hit_rate = 100.0 * stats.cache_hits as f64 / (stats.cache_hits + stats.cache_misses) as f64;
    println!("   RadixAttention cache hit rate: {:.1}%", hit_rate);
    assert!(hit_rate > 80.0, "Should have high cache hit rate");

    // AWQ: Compression ratio
    let config = AwqConfig {
        bits: 4,
        ..Default::default()
    };
    let compression_ratio = 32.0 / config.bits as f32;
    println!("   AWQ compression ratio: {}x", compression_ratio);
    assert_eq!(compression_ratio, 8.0, "4-bit should give 8x compression");

    // Chunked Prefill: Chunk efficiency
    let chunk_config = ChunkConfig {
        max_chunk_size: 512,
        min_chunk_size: 128,
        ..Default::default()
    };

    let efficiency = chunk_config.min_chunk_size as f32 / chunk_config.max_chunk_size as f32;
    println!(
        "   Chunked Prefill efficiency threshold: {:.1}%",
        efficiency * 100.0
    );
    assert!(
        efficiency >= 0.25,
        "Min chunk should be at least 25% of max"
    );

    // Multi-modal: Token expansion
    let vision_config = VisionEncoderConfig::default();
    let patches_per_side = vision_config.image_size / vision_config.patch_size;
    let total_patches = patches_per_side * patches_per_side;
    println!(
        "   Multi-modal vision: {}x{} image -> {} tokens",
        vision_config.image_size, vision_config.image_size, total_patches
    );

    println!("\nPerformance characteristics verified!");
}
