//! Pipeline Parallelism: Split Model Across Pipeline Stages
//!
//! Implements Megatron-LM/GPipe style pipeline parallelism where model layers
//! are distributed across multiple GPUs in a pipeline fashion.
//!
//! Paper: GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism
//! https://arxiv.org/abs/1811.06965

use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

/// Pipeline stage configuration
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Number of pipeline stages
    pub num_stages: usize,

    /// Number of microbatches
    pub num_microbatches: usize,

    /// Layers per stage
    pub layers_per_stage: Vec<usize>,

    /// Device ID for each stage
    pub device_ids: Vec<usize>,
}

impl PipelineConfig {
    pub fn new(total_layers: usize, num_stages: usize, num_microbatches: usize) -> Self {
        // Evenly distribute layers across stages
        let layers_per_stage_base = total_layers / num_stages;
        let remainder = total_layers % num_stages;

        let mut layers_per_stage = vec![layers_per_stage_base; num_stages];
        for i in 0..remainder {
            layers_per_stage[i] += 1;
        }

        let device_ids = (0..num_stages).collect();

        Self {
            num_stages,
            num_microbatches,
            layers_per_stage,
            device_ids,
        }
    }
}

/// Activation tensor passed between stages
#[derive(Debug, Clone)]
pub struct Activation {
    /// Microbatch ID
    pub microbatch_id: usize,

    /// Data (in practice, would be actual tensor)
    pub data: Vec<f32>,

    /// Sequence length
    pub seq_len: usize,
}

/// Pipeline stage
pub struct PipelineStage {
    /// Stage ID (0 = first, num_stages-1 = last)
    pub stage_id: usize,

    /// Device ID for this stage
    pub device_id: usize,

    /// Layers in this stage
    pub layers: Vec<usize>,

    /// Input channel (from previous stage)
    input_rx: Option<mpsc::UnboundedReceiver<Activation>>,

    /// Output channel (to next stage)
    output_tx: Option<mpsc::UnboundedSender<Activation>>,

    /// Result channel (for final stage)
    result_tx: Option<mpsc::UnboundedSender<Activation>>,
}

impl PipelineStage {
    pub fn new(
        stage_id: usize,
        device_id: usize,
        layers: Vec<usize>,
    ) -> Self {
        Self {
            stage_id,
            device_id,
            layers,
            input_rx: None,
            output_tx: None,
            result_tx: None,
        }
    }

    /// Process one activation through this stage
    pub async fn process(&self, activation: Activation) -> Result<Activation> {
        // TODO: Actual forward pass through layers
        // For now, simulate computation

        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // In real implementation:
        // - Load weights for this stage's layers
        // - Run forward pass: activation -> layer1 -> layer2 -> ... -> output
        // - Return output activation

        Ok(Activation {
            microbatch_id: activation.microbatch_id,
            data: activation.data, // Pass through for now
            seq_len: activation.seq_len,
        })
    }

    /// Run the pipeline stage
    pub async fn run(mut self) -> Result<()> {
        let mut input_rx = self.input_rx.take()
            .ok_or_else(|| RullurError::Backend("No input channel".to_string()))?;

        while let Some(activation) = input_rx.recv().await {
            // Process activation
            let output = self.process(activation).await?;

            // Send to next stage or return result
            if let Some(tx) = &self.output_tx {
                tx.send(output)
                    .map_err(|_| RullurError::Backend("Failed to send to next stage".to_string()))?;
            } else if let Some(tx) = &self.result_tx {
                tx.send(output)
                    .map_err(|_| RullurError::Backend("Failed to send result".to_string()))?;
            }
        }

        Ok(())
    }
}

/// Pipeline scheduler
pub struct PipelineScheduler {
    config: PipelineConfig,
    stages: Vec<Arc<Mutex<PipelineStage>>>,
}

impl PipelineScheduler {
    pub fn new(config: PipelineConfig) -> Result<Self> {
        let mut stages = Vec::new();

        // Create stages
        let mut layer_offset = 0;
        for stage_id in 0..config.num_stages {
            let num_layers = config.layers_per_stage[stage_id];
            let layers: Vec<usize> = (layer_offset..layer_offset + num_layers).collect();
            layer_offset += num_layers;

            let device_id = config.device_ids[stage_id];

            let stage = PipelineStage::new(stage_id, device_id, layers);
            stages.push(Arc::new(Mutex::new(stage)));
        }

        Ok(Self { config, stages })
    }

    /// Execute pipeline on a batch
    pub async fn execute(&self, batch: Vec<Activation>) -> Result<Vec<Activation>> {
        // Create channels between stages
        let mut channels = Vec::new();
        for i in 0..self.config.num_stages - 1 {
            let (tx, rx) = mpsc::unbounded_channel();
            channels.push((tx, rx));
        }

        // Result channel
        let (result_tx, mut result_rx) = mpsc::unbounded_channel();

        // Connect stages
        for (i, stage) in self.stages.iter().enumerate() {
            let mut stage_mut = stage.lock();

            if i > 0 {
                stage_mut.input_rx = Some(channels[i - 1].1.clone());
            }

            if i < self.config.num_stages - 1 {
                stage_mut.output_tx = Some(channels[i].0.clone());
            } else {
                // Last stage sends to result channel
                stage_mut.result_tx = Some(result_tx.clone());
            }
        }

        // Launch stage tasks
        let mut handles = Vec::new();
        for stage_arc in &self.stages {
            let stage = {
                let mut locked = stage_arc.lock();
                // Take ownership by replacing with placeholder
                std::mem::replace(&mut *locked, PipelineStage::new(0, 0, vec![]))
            };

            let handle = tokio::spawn(async move {
                stage.run().await
            });

            handles.push(handle);
        }

        // Feed inputs to first stage
        if let Some((first_tx, _)) = channels.first() {
            for activation in batch {
                first_tx.send(activation)
                    .map_err(|_| RullurError::Backend("Failed to send to first stage".to_string()))?;
            }
        }

        // Collect results
        let mut results = Vec::new();
        while let Some(result) = result_rx.recv().await {
            results.push(result);
            if results.len() >= self.config.num_microbatches {
                break;
            }
        }

        // Wait for stages to complete
        for handle in handles {
            handle.await
                .map_err(|_| RullurError::Backend("Stage task failed".to_string()))??;
        }

        Ok(results)
    }
}

/// GPipe-style 1F1B schedule
pub struct GPipeScheduler {
    config: PipelineConfig,
}

impl GPipeScheduler {
    pub fn new(config: PipelineConfig) -> Self {
        Self { config }
    }

    /// Generate 1F1B schedule (1 Forward, 1 Backward interleaved)
    ///
    /// Returns: (forward_schedule, backward_schedule)
    /// Each element is (stage_id, microbatch_id)
    pub fn generate_schedule(&self) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let num_stages = self.config.num_stages;
        let num_microbatches = self.config.num_microbatches;

        let mut forward_schedule = Vec::new();
        let mut backward_schedule = Vec::new();

        // Warm-up phase: fill pipeline
        for mb in 0..num_stages {
            for stage in 0..num_stages {
                if mb >= stage {
                    forward_schedule.push((stage, mb - stage));
                }
            }
        }

        // Steady state: 1F1B
        for mb in num_stages..num_microbatches {
            for stage in 0..num_stages {
                forward_schedule.push((stage, mb - stage));
                backward_schedule.push((num_stages - 1 - stage, mb - num_stages));
            }
        }

        // Cool-down phase: drain pipeline
        for mb in 0..num_stages {
            for stage in 0..num_stages {
                backward_schedule.push((num_stages - 1 - stage, num_microbatches - num_stages + mb));
            }
        }

        (forward_schedule, backward_schedule)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_config() {
        let config = PipelineConfig::new(32, 4, 8);

        assert_eq!(config.num_stages, 4);
        assert_eq!(config.num_microbatches, 8);
        assert_eq!(config.layers_per_stage, vec![8, 8, 8, 8]);
    }

    #[test]
    fn test_uneven_layers() {
        let config = PipelineConfig::new(10, 3, 4);

        // Should distribute as 4, 3, 3
        assert_eq!(config.layers_per_stage[0], 4);
        assert_eq!(config.layers_per_stage[1], 3);
        assert_eq!(config.layers_per_stage[2], 3);
    }

    #[test]
    fn test_gpipe_schedule() {
        let config = PipelineConfig::new(12, 3, 6);
        let scheduler = GPipeScheduler::new(config);

        let (forward, backward) = scheduler.generate_schedule();

        // Should have schedules for all microbatches
        assert!(!forward.is_empty());
        assert!(!backward.is_empty());

        // Forward schedule should process all microbatches
        println!("Forward: {:?}", forward);
        println!("Backward: {:?}", backward);
    }

    #[tokio::test]
    async fn test_pipeline_execution() {
        let config = PipelineConfig::new(8, 2, 4);
        let scheduler = PipelineScheduler::new(config).unwrap();

        // Create test batch
        let batch: Vec<Activation> = (0..4)
            .map(|i| Activation {
                microbatch_id: i,
                data: vec![1.0; 128],
                seq_len: 128,
            })
            .collect();

        // Execute
        let results = scheduler.execute(batch).await.unwrap();

        assert_eq!(results.len(), 4);
    }
}
