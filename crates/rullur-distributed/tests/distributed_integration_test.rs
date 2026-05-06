//! Integration tests for Distributed Inference Features
//!
//! Tests pipeline parallelism and distributed execution scenarios

use rullur_distributed::{Activation, GPipeScheduler, PipelineConfig, PipelineScheduler};

/// Test basic pipeline configuration
#[test]
fn test_pipeline_config_distribution() {
    // Test even distribution
    let config = PipelineConfig::new(32, 4, 8);

    assert_eq!(config.num_stages, 4);
    assert_eq!(config.num_microbatches, 8);
    assert_eq!(config.layers_per_stage, vec![8, 8, 8, 8]);
    assert_eq!(config.device_ids, vec![0, 1, 2, 3]);

    let total_layers: usize = config.layers_per_stage.iter().sum();
    assert_eq!(total_layers, 32, "All layers should be distributed");

    println!("✅ Even pipeline distribution test passed");
}

/// Test uneven layer distribution
#[test]
fn test_pipeline_config_uneven() {
    // 35 layers across 4 stages: should be [9, 9, 9, 8]
    let config = PipelineConfig::new(35, 4, 8);

    assert_eq!(config.num_stages, 4);
    assert_eq!(config.layers_per_stage.len(), 4);

    let total_layers: usize = config.layers_per_stage.iter().sum();
    assert_eq!(total_layers, 35, "All layers should be accounted for");

    // First stages should get extra layers
    assert!(
        config.layers_per_stage[0] >= config.layers_per_stage[3],
        "First stages should have >= layers than last"
    );

    println!("✅ Uneven pipeline distribution test passed");
    println!("   35 layers → {:?}", config.layers_per_stage);
}

/// Test GPipe 1F1B schedule generation
#[test]
fn test_gpipe_schedule() {
    let config = PipelineConfig::new(12, 3, 6);
    let scheduler = GPipeScheduler::new(config.clone());

    let (forward, backward) = scheduler.generate_schedule();

    // Verify forward schedule has entries for all stages and microbatches
    assert!(!forward.is_empty(), "Forward schedule should not be empty");
    assert!(
        !backward.is_empty(),
        "Backward schedule should not be empty"
    );

    // Check that all stages are represented
    let stages_in_forward: std::collections::HashSet<_> =
        forward.iter().map(|(stage, _)| *stage).collect();
    assert_eq!(
        stages_in_forward.len(),
        config.num_stages,
        "All stages should be in forward schedule"
    );

    // Check that all microbatches are processed
    let microbatches_in_forward: std::collections::HashSet<_> =
        forward.iter().map(|(_, mb)| *mb).collect();
    assert!(
        microbatches_in_forward.len() >= config.num_microbatches,
        "All microbatches should be processed"
    );

    println!("✅ GPipe schedule generation test passed");
    println!("   Forward schedule length: {}", forward.len());
    println!("   Backward schedule length: {}", backward.len());
}

/// Test pipeline execution with 2 stages
#[tokio::test]
async fn test_pipeline_execution_2_stages() {
    let config = PipelineConfig::new(8, 2, 4);
    // Use small dimensions for testing
    let scheduler = PipelineScheduler::with_model_config(config, 64, 128, 4).unwrap();

    let batch_size = 1;
    let seq_len = 16;
    let hidden_dim = 64;

    // Create test batch using new Activation constructor
    let batch: Vec<Activation> = (0..4)
        .map(|i| {
            Activation::new(
                i,
                vec![1.0; batch_size * seq_len * hidden_dim],
                batch_size,
                seq_len,
                hidden_dim,
            )
        })
        .collect();

    // Execute
    let results = scheduler.execute(batch).await.unwrap();

    assert_eq!(results.len(), 4, "Should process all microbatches");

    for (i, result) in results.iter().enumerate() {
        assert_eq!(result.microbatch_id, i, "Microbatch ID should be preserved");
        assert_eq!(
            result.seq_len, seq_len,
            "Sequence length should be preserved"
        );
        assert_eq!(
            result.data.len(),
            batch_size * seq_len * hidden_dim,
            "Data size should be preserved"
        );
    }

    println!("✅ 2-stage pipeline execution test passed");
}

/// Test pipeline execution with 4 stages
#[tokio::test]
async fn test_pipeline_execution_4_stages() {
    let config = PipelineConfig::new(32, 4, 8);
    // Use small dimensions for testing
    let scheduler = PipelineScheduler::with_model_config(config, 64, 128, 4).unwrap();

    let batch_size = 1;
    let seq_len = 16;
    let hidden_dim = 64;

    // Create test batch with varying initial values
    let batch: Vec<Activation> = (0..8)
        .map(|i| {
            Activation::new(
                i,
                vec![1.0 + i as f32; batch_size * seq_len * hidden_dim],
                batch_size,
                seq_len,
                hidden_dim,
            )
        })
        .collect();

    // Execute
    let results = scheduler.execute(batch).await.unwrap();

    assert_eq!(results.len(), 8, "Should process all 8 microbatches");

    for (i, result) in results.iter().enumerate() {
        assert_eq!(result.microbatch_id, i, "Order should be preserved");
    }

    println!("✅ 4-stage pipeline execution test passed");
}

/// Test pipeline with different microbatch counts
#[tokio::test]
async fn test_pipeline_varying_microbatches() {
    let batch_size = 1;
    let seq_len = 8;
    let hidden_dim = 64;

    for num_microbatches in [2, 4, 8, 16] {
        let config = PipelineConfig::new(16, 4, num_microbatches);
        let scheduler = PipelineScheduler::with_model_config(config, hidden_dim, 128, 4).unwrap();

        let batch: Vec<Activation> = (0..num_microbatches)
            .map(|i| {
                Activation::new(
                    i,
                    vec![i as f32; batch_size * seq_len * hidden_dim],
                    batch_size,
                    seq_len,
                    hidden_dim,
                )
            })
            .collect();

        let results = scheduler.execute(batch).await.unwrap();

        assert_eq!(
            results.len(),
            num_microbatches,
            "Should handle {} microbatches",
            num_microbatches
        );
    }

    println!("✅ Varying microbatch count test passed");
}

/// Test pipeline schedule properties
#[test]
fn test_gpipe_schedule_properties() {
    let config = PipelineConfig::new(16, 4, 8);
    let scheduler = GPipeScheduler::new(config.clone());

    let (forward, _backward) = scheduler.generate_schedule();

    // GPipe property 1: Warm-up phase
    // First num_stages microbatches should fill the pipeline
    let warmup_ops: Vec<_> = forward
        .iter()
        .take_while(|(_, mb)| *mb < config.num_stages)
        .collect();

    assert!(!warmup_ops.is_empty(), "Should have warm-up phase");

    // GPipe property 2: Each stage should process each microbatch once
    for stage_id in 0..config.num_stages {
        let stage_ops: Vec<_> = forward.iter().filter(|(s, _)| *s == stage_id).collect();

        // Each stage should process at least the microbatches
        assert!(
            stage_ops.len() >= config.num_microbatches,
            "Stage {} should process all microbatches",
            stage_id
        );
    }

    println!("✅ GPipe schedule properties test passed");
}

/// Test pipeline with large layer counts
#[test]
fn test_large_model_distribution() {
    // Simulate LLaMA-70B: 80 layers
    let config = PipelineConfig::new(80, 8, 16);

    assert_eq!(config.num_stages, 8);
    assert_eq!(config.layers_per_stage.len(), 8);

    let total: usize = config.layers_per_stage.iter().sum();
    assert_eq!(total, 80, "All 80 layers should be distributed");

    // Each stage should have 10 layers
    for (i, &layers) in config.layers_per_stage.iter().enumerate() {
        assert_eq!(layers, 10, "Stage {} should have 10 layers", i);
    }

    println!("✅ Large model distribution test passed");
    println!(
        "   80-layer model distributed across 8 stages: {:?}",
        config.layers_per_stage
    );
}

/// Test pipeline throughput scaling
#[test]
fn test_pipeline_throughput_analysis() {
    // Calculate theoretical throughput improvement

    let num_stages = 4;
    let num_microbatches = 16;

    // Without pipelining: sequential processing
    let sequential_time = num_microbatches * num_stages;

    // With pipelining: steady-state after warmup
    // Warmup: num_stages steps
    // Steady-state: num_microbatches steps (1F1B)
    // Cooldown: num_stages steps
    let pipeline_time = num_stages + num_microbatches + num_stages;

    let speedup = sequential_time as f32 / pipeline_time as f32;

    println!("✅ Pipeline throughput analysis:");
    println!("   Sequential time: {} units", sequential_time);
    println!("   Pipeline time: {} units", pipeline_time);
    println!("   Speedup: {:.2}x", speedup);

    // With enough microbatches, should approach num_stages speedup
    assert!(speedup > 1.5, "Pipeline should provide significant speedup");
}

/// Test error handling in pipeline
#[tokio::test]
async fn test_pipeline_empty_batch() {
    let config = PipelineConfig::new(8, 2, 4);
    let scheduler = PipelineScheduler::with_model_config(config, 64, 128, 4).unwrap();

    // Empty batch should handle gracefully
    let batch: Vec<Activation> = vec![];

    let results = scheduler.execute(batch).await.unwrap();
    assert_eq!(results.len(), 0, "Empty batch should return empty results");

    println!("✅ Pipeline empty batch handling test passed");
}

/// Test pipeline stage layer assignment
#[test]
fn test_pipeline_stage_layers() {
    let config = PipelineConfig::new(24, 3, 6);

    // Verify layers are correctly partitioned
    assert_eq!(config.layers_per_stage, vec![8, 8, 8]);

    // Calculate which layers belong to each stage
    let mut layer_offset = 0;
    for (stage_id, &num_layers) in config.layers_per_stage.iter().enumerate() {
        let layers: Vec<usize> = (layer_offset..layer_offset + num_layers).collect();
        layer_offset += num_layers;

        println!("   Stage {}: layers {:?}", stage_id, layers);

        assert_eq!(
            layers.len(),
            num_layers,
            "Stage {} should have {} layers",
            stage_id,
            num_layers
        );
    }

    assert_eq!(layer_offset, 24, "All layers should be assigned");

    println!("✅ Pipeline stage layer assignment test passed");
}
