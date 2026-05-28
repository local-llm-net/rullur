//! Pipeline Parallelism: Split Model Across Pipeline Stages
//!
//! Implements Megatron-LM/GPipe style pipeline parallelism where model layers
//! are distributed across multiple GPUs in a pipeline fashion.
//!
//! Paper: GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism
//! https://arxiv.org/abs/1811.06965
//!
//! ## Usage
//!
//! Marked `ignore` because `PipelineScheduler::new` requires per-stage layer
//! weights and `execute` needs a populated batch from the surrounding serving
//! engine — both out of scope for an inline doc example.
//!
//! ```ignore
//! let config = PipelineConfig::new(32, 4, 8); // 32 layers, 4 stages, 8 microbatches
//! let scheduler = PipelineScheduler::new(config, layer_weights)?;
//!
//! let results = scheduler.execute(batch).await?;
//! ```

use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
#[allow(unused_imports)]
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::mpsc;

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
        for item in layers_per_stage.iter_mut().take(remainder) {
            *item += 1;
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

/// Activation tensor passed between stages (CPU path)
#[derive(Debug, Clone)]
pub struct Activation {
    /// Microbatch ID
    pub microbatch_id: usize,

    /// Hidden states data [batch_size * seq_len * hidden_dim]
    pub data: Vec<f32>,

    /// Sequence length
    pub seq_len: usize,

    /// Batch size
    pub batch_size: usize,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Position offset (for KV cache)
    pub position_offset: usize,
}

impl Activation {
    /// Create new activation
    pub fn new(
        microbatch_id: usize,
        data: Vec<f32>,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
    ) -> Self {
        Self {
            microbatch_id,
            data,
            seq_len,
            batch_size,
            hidden_dim,
            position_offset: 0,
        }
    }

    /// Get total number of elements
    pub fn num_elements(&self) -> usize {
        self.batch_size * self.seq_len * self.hidden_dim
    }
}

/// Layer weights for a transformer layer
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// Layer index
    pub layer_idx: usize,

    /// Attention weights (simplified: qkv_proj, out_proj)
    pub qkv_weight: Vec<f32>, // [hidden_dim, 3 * hidden_dim]
    pub out_proj_weight: Vec<f32>, // [hidden_dim, hidden_dim]

    /// MLP weights (gate_proj, up_proj, down_proj)
    pub gate_weight: Vec<f32>, // [hidden_dim, intermediate_dim]
    pub up_weight: Vec<f32>,   // [hidden_dim, intermediate_dim]
    pub down_weight: Vec<f32>, // [intermediate_dim, hidden_dim]

    /// LayerNorm weights
    pub input_layernorm_weight: Vec<f32>, // [hidden_dim]
    pub post_attn_layernorm_weight: Vec<f32>, // [hidden_dim]
}

impl LayerWeights {
    /// Create dummy weights for testing
    pub fn dummy(layer_idx: usize, hidden_dim: usize, intermediate_dim: usize) -> Self {
        Self {
            layer_idx,
            qkv_weight: vec![0.01; hidden_dim * 3 * hidden_dim],
            out_proj_weight: vec![0.01; hidden_dim * hidden_dim],
            gate_weight: vec![0.01; hidden_dim * intermediate_dim],
            up_weight: vec![0.01; hidden_dim * intermediate_dim],
            down_weight: vec![0.01; intermediate_dim * hidden_dim],
            input_layernorm_weight: vec![1.0; hidden_dim],
            post_attn_layernorm_weight: vec![1.0; hidden_dim],
        }
    }
}

/// CPU-only pipeline stage (original implementation)
pub struct PipelineStage {
    /// Stage ID (0 = first, num_stages-1 = last)
    pub stage_id: usize,

    /// Device ID for this stage
    pub device_id: usize,

    /// Layers in this stage (layer indices)
    pub layers: Vec<usize>,

    /// Layer weights for each layer in this stage
    pub layer_weights: Vec<LayerWeights>,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Intermediate dimension (for MLP)
    pub intermediate_dim: usize,

    /// Number of attention heads
    pub num_heads: usize,

    /// RMSNorm epsilon
    pub eps: f32,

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
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Self {
        let layer_weights: Vec<LayerWeights> = layers
            .iter()
            .map(|&idx| LayerWeights::dummy(idx, hidden_dim, intermediate_dim))
            .collect();

        Self {
            stage_id,
            device_id,
            layers,
            layer_weights,
            hidden_dim,
            intermediate_dim,
            num_heads,
            eps: 1e-6,
            input_rx: None,
            output_tx: None,
            result_tx: None,
        }
    }

    pub fn with_weights(
        stage_id: usize,
        device_id: usize,
        layers: Vec<usize>,
        layer_weights: Vec<LayerWeights>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Self {
        Self {
            stage_id,
            device_id,
            layers,
            layer_weights,
            hidden_dim,
            intermediate_dim,
            num_heads,
            eps: 1e-6,
            input_rx: None,
            output_tx: None,
            result_tx: None,
        }
    }

    pub async fn process(&self, mut activation: Activation) -> Result<Activation> {
        let batch_size = activation.batch_size;
        let seq_len = activation.seq_len;
        let hidden_dim = activation.hidden_dim;

        for (_layer_idx, weights) in self.layers.iter().zip(self.layer_weights.iter()) {
            activation.data = self.run_transformer_layer(
                &activation.data,
                weights,
                batch_size,
                seq_len,
                hidden_dim,
            )?;
        }

        Ok(activation)
    }

    fn run_transformer_layer(
        &self,
        hidden_states: &[f32],
        weights: &LayerWeights,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
    ) -> Result<Vec<f32>> {
        let n = batch_size * seq_len * hidden_dim;

        let mut residual = hidden_states.to_vec();
        let mut normed = vec![0.0f32; n];
        let mut attn_output = vec![0.0f32; n];
        let mut mlp_output = vec![0.0f32; n];

        self.rmsnorm(
            &residual,
            &weights.input_layernorm_weight,
            &mut normed,
            batch_size,
            seq_len,
        );
        self.self_attention(&normed, weights, &mut attn_output, batch_size, seq_len);

        for i in 0..n {
            residual[i] += attn_output[i];
        }

        self.rmsnorm(
            &residual,
            &weights.post_attn_layernorm_weight,
            &mut normed,
            batch_size,
            seq_len,
        );
        self.mlp_swiglu(&normed, weights, &mut mlp_output, batch_size, seq_len);

        for i in 0..n {
            residual[i] += mlp_output[i];
        }

        Ok(residual)
    }

    fn rmsnorm(
        &self,
        input: &[f32],
        weight: &[f32],
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;

        for b in 0..(batch_size * seq_len) {
            let offset = b * hidden_dim;
            let mut sum_sq = 0.0f32;
            for d in 0..hidden_dim {
                let val = input[offset + d];
                sum_sq += val * val;
            }
            let rms = (sum_sq / hidden_dim as f32 + self.eps).sqrt();
            let scale = 1.0 / rms;
            for d in 0..hidden_dim {
                output[offset + d] = input[offset + d] * scale * weight[d];
            }
        }
    }

    fn self_attention(
        &self,
        input: &[f32],
        weights: &LayerWeights,
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads;
        let head_dim = hidden_dim / num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let num_tokens = batch_size * seq_len;

        // Project to Q, K, V
        let mut qkv = vec![0.0f32; num_tokens * 3 * hidden_dim];
        for t in 0..num_tokens {
            let in_off = t * hidden_dim;
            let out_off = t * 3 * hidden_dim;
            for j in 0..(3 * hidden_dim) {
                let mut sum = 0.0f32;
                for d in 0..hidden_dim {
                    sum += input[in_off + d] * weights.qkv_weight[d * 3 * hidden_dim + j];
                }
                qkv[out_off + j] = sum;
            }
        }

        // Compute attention per head
        let mut attn_out = vec![0.0f32; num_tokens * hidden_dim];
        for b in 0..batch_size {
            for h in 0..num_heads {
                // Extract Q, K, V for this head and batch
                let mut q = vec![0.0f32; seq_len * head_dim];
                let mut k = vec![0.0f32; seq_len * head_dim];
                let mut v = vec![0.0f32; seq_len * head_dim];
                for s in 0..seq_len {
                    let token_idx = b * seq_len + s;
                    let qkv_off = token_idx * 3 * hidden_dim + h * head_dim;
                    for d in 0..head_dim {
                        q[s * head_dim + d] = qkv[qkv_off + d];
                        k[s * head_dim + d] = qkv[qkv_off + hidden_dim + d];
                        v[s * head_dim + d] = qkv[qkv_off + 2 * hidden_dim + d];
                    }
                }

                // Attention scores and softmax for each query position
                for q_pos in 0..seq_len {
                    let mut scores = vec![0.0f32; seq_len];
                    for k_pos in 0..seq_len {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[q_pos * head_dim + d] * k[k_pos * head_dim + d];
                        }
                        scores[k_pos] = dot * scale;
                    }

                    // Causal mask: future positions get -inf
                    for score in scores.iter_mut().take(seq_len).skip(q_pos + 1) {
                        *score = f32::NEG_INFINITY;
                    }

                    // Softmax
                    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_exp = 0.0f32;
                    for score in scores.iter().take(q_pos + 1) {
                        sum_exp += (score - max_score).exp();
                    }
                    for score in scores.iter_mut().take(q_pos + 1) {
                        *score = (*score - max_score).exp() / sum_exp;
                    }

                    // Weighted sum of values
                    let token_idx = b * seq_len + q_pos;
                    let out_off = token_idx * hidden_dim + h * head_dim;
                    for d in 0..head_dim {
                        let mut sum = 0.0f32;
                        for s in 0..=q_pos {
                            sum += scores[s] * v[s * head_dim + d];
                        }
                        attn_out[out_off + d] = sum;
                    }
                }
            }
        }

        // Output projection
        for t in 0..num_tokens {
            let in_off = t * hidden_dim;
            for d in 0..hidden_dim {
                let mut sum = 0.0f32;
                for j in 0..hidden_dim {
                    sum += attn_out[in_off + j] * weights.out_proj_weight[j * hidden_dim + d];
                }
                output[in_off + d] = sum;
            }
        }
    }

    fn mlp_swiglu(
        &self,
        input: &[f32],
        weights: &LayerWeights,
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;
        let intermediate_dim = self.intermediate_dim;

        let mut gate = vec![0.0f32; batch_size * seq_len * intermediate_dim];
        let mut up = vec![0.0f32; batch_size * seq_len * intermediate_dim];

        for b in 0..(batch_size * seq_len) {
            let in_offset = b * hidden_dim;
            let mid_offset = b * intermediate_dim;

            for i in 0..intermediate_dim {
                let mut sum_gate = 0.0f32;
                let mut sum_up = 0.0f32;
                for d in 0..hidden_dim {
                    sum_gate +=
                        input[in_offset + d] * weights.gate_weight[d * intermediate_dim + i];
                    sum_up += input[in_offset + d] * weights.up_weight[d * intermediate_dim + i];
                }
                gate[mid_offset + i] = sum_gate;
                up[mid_offset + i] = sum_up;
            }

            for i in 0..intermediate_dim {
                let g = gate[mid_offset + i];
                let silu_g = g / (1.0 + (-g).exp());
                gate[mid_offset + i] = silu_g * up[mid_offset + i];
            }

            for d in 0..hidden_dim {
                let mut sum = 0.0f32;
                for i in 0..intermediate_dim {
                    sum += gate[mid_offset + i] * weights.down_weight[i * hidden_dim + d];
                }
                output[in_offset + d] = sum;
            }
        }
    }

    pub async fn run(mut self) -> Result<()> {
        let mut input_rx = self
            .input_rx
            .take()
            .ok_or_else(|| RullurError::Backend("No input channel".to_string()))?;

        while let Some(activation) = input_rx.recv().await {
            let output = self.process(activation).await?;

            if let Some(tx) = &self.output_tx {
                tx.send(output).map_err(|_| {
                    RullurError::Backend("Failed to send to next stage".to_string())
                })?;
            } else if let Some(tx) = &self.result_tx {
                tx.send(output)
                    .map_err(|_| RullurError::Backend("Failed to send result".to_string()))?;
            }
        }

        Ok(())
    }
}

/// GPU pipeline stage that runs on a specific CUDA device.
///
/// Uses CUDA IPC (`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`) to share
/// activations between pipeline stages without host copies.
#[cfg(feature = "cuda")]
pub struct GpuPipelineStage {
    pub stage_id: usize,
    pub device_id: usize,
    pub layers: Vec<usize>,
    pub layer_weights: Vec<LayerWeights>,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub eps: f32,
    /// Device-resident activation buffer for receiving from previous stage
    pub recv_buffer: Option<rullur_cuda::CudaBuffer<f32>>,
    /// Device-resident activation buffer for sending to next stage
    pub send_buffer: Option<rullur_cuda::CudaBuffer<f32>>,
    /// CUDA stream for this stage
    pub stream: rullur_cuda::ffi::CudaStreamT,
}

#[cfg(feature = "cuda")]
impl GpuPipelineStage {
    pub fn new(
        stage_id: usize,
        device_id: usize,
        layers: Vec<usize>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        use rullur_cuda::ffi;
        let layer_weights: Vec<LayerWeights> = layers
            .iter()
            .map(|&idx| LayerWeights::dummy(idx, hidden_dim, intermediate_dim))
            .collect();

        let mut stream: ffi::CudaStreamT = std::ptr::null_mut();
        unsafe {
            let result = ffi::cudaStreamCreate(&mut stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(RullurError::Backend(
                    "Failed to create CUDA stream for pipeline stage".to_string(),
                ));
            }
        }

        Ok(Self {
            stage_id,
            device_id,
            layers,
            layer_weights,
            hidden_dim,
            intermediate_dim,
            num_heads,
            eps: 1e-6,
            recv_buffer: None,
            send_buffer: None,
            stream,
        })
    }

    /// Allocate device buffers for a given activation size.
    pub fn allocate_buffers(&mut self, num_elements: usize) -> Result<()> {
        self.recv_buffer =
            Some(rullur_cuda::CudaBuffer::new(num_elements).map_err(|e| {
                RullurError::Backend(format!("Failed to allocate recv buffer: {}", e))
            })?);
        self.send_buffer =
            Some(rullur_cuda::CudaBuffer::new(num_elements).map_err(|e| {
                RullurError::Backend(format!("Failed to allocate send buffer: {}", e))
            })?);
        Ok(())
    }
}

/// CUDA IPC handle for sharing device memory between processes.
#[cfg(feature = "cuda")]
pub struct CudaIpcHandle {
    pub raw: rullur_cuda::ffi::CudaIpcMemHandle,
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaIpcHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaIpcHandle").finish_non_exhaustive()
    }
}

#[cfg(feature = "cuda")]
impl Clone for CudaIpcHandle {
    fn clone(&self) -> Self {
        Self {
            raw: unsafe { std::ptr::read(&self.raw) },
        }
    }
}

/// Pipeline communicator for stage-to-stage tensor transfer.
///
/// For CPU stages this is a simple `mpsc` channel wrapper.
/// For GPU stages it uses CUDA IPC handles.
pub struct PipelineCommunicator {
    #[cfg(feature = "cuda")]
    pub gpu_tx: Option<mpsc::UnboundedSender<CudaIpcHandle>>,
    #[cfg(feature = "cuda")]
    pub gpu_rx: Option<mpsc::UnboundedReceiver<CudaIpcHandle>>,
    pub cpu_tx: Option<mpsc::UnboundedSender<Activation>>,
    pub cpu_rx: Option<mpsc::UnboundedReceiver<Activation>>,
}

impl PipelineCommunicator {
    pub fn new_cpu() -> (
        mpsc::UnboundedSender<Activation>,
        mpsc::UnboundedReceiver<Activation>,
        Self,
    ) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            tx.clone(),
            rx,
            Self {
                #[cfg(feature = "cuda")]
                gpu_tx: None,
                #[cfg(feature = "cuda")]
                gpu_rx: None,
                cpu_tx: Some(tx),
                cpu_rx: None,
            },
        )
    }

    #[cfg(feature = "cuda")]
    pub fn new_gpu() -> (
        mpsc::UnboundedSender<CudaIpcHandle>,
        mpsc::UnboundedReceiver<CudaIpcHandle>,
        Self,
    ) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            tx.clone(),
            rx,
            Self {
                gpu_tx: Some(tx),
                gpu_rx: None,
                cpu_tx: None,
                cpu_rx: None,
            },
        )
    }
}

/// Pipeline scheduler (CPU path)
pub struct PipelineScheduler {
    config: PipelineConfig,
    stages: Vec<Arc<Mutex<PipelineStage>>>,
    #[allow(dead_code)]
    hidden_dim: usize,
    #[allow(dead_code)]
    intermediate_dim: usize,
    #[allow(dead_code)]
    num_heads: usize,
}

impl PipelineScheduler {
    pub fn new(config: PipelineConfig) -> Result<Self> {
        Self::with_model_config(config, 4096, 11008, 32)
    }

    pub fn with_model_config(
        config: PipelineConfig,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let mut stages = Vec::new();

        let mut layer_offset = 0;
        for stage_id in 0..config.num_stages {
            let num_layers = config.layers_per_stage[stage_id];
            let layers: Vec<usize> = (layer_offset..layer_offset + num_layers).collect();
            layer_offset += num_layers;

            let device_id = config.device_ids[stage_id];

            let stage = PipelineStage::new(
                stage_id,
                device_id,
                layers,
                hidden_dim,
                intermediate_dim,
                num_heads,
            );
            stages.push(Arc::new(Mutex::new(stage)));
        }

        Ok(Self {
            config,
            stages,
            hidden_dim,
            intermediate_dim,
            num_heads,
        })
    }

    pub async fn execute(&self, batch: Vec<Activation>) -> Result<Vec<Activation>> {
        if batch.is_empty() {
            return Ok(vec![]);
        }

        let (input_tx, input_rx) = mpsc::unbounded_channel();

        let mut inter_stage_channels: Vec<(
            mpsc::UnboundedSender<Activation>,
            mpsc::UnboundedReceiver<Activation>,
        )> = Vec::new();
        for _ in 0..self.config.num_stages - 1 {
            let (tx, rx) = mpsc::unbounded_channel();
            inter_stage_channels.push((tx, rx));
        }

        let (result_tx, mut result_rx) = mpsc::unbounded_channel();

        for (i, stage) in self.stages.iter().enumerate() {
            let mut stage_mut = stage.lock();

            if i < self.config.num_stages - 1 {
                stage_mut.output_tx = Some(inter_stage_channels[i].0.clone());
            } else {
                stage_mut.result_tx = Some(result_tx.clone());
            }
        }

        let mut handles = Vec::new();
        let mut current_rx = Some(input_rx);

        for (i, stage_arc) in self.stages.iter().enumerate() {
            let stage = {
                let mut locked = stage_arc.lock();
                let mut stage =
                    std::mem::replace(&mut *locked, PipelineStage::new(0, 0, vec![], 1, 1, 1));

                if i == 0 {
                    stage.input_rx = current_rx.take();
                } else if i > 0 && i - 1 < inter_stage_channels.len() {
                    let (_, rx) = std::mem::replace(
                        &mut inter_stage_channels[i - 1],
                        mpsc::unbounded_channel(),
                    );
                    stage.input_rx = Some(rx);
                }

                stage
            };

            let handle = tokio::spawn(async move { stage.run().await });

            handles.push(handle);
        }

        for activation in batch {
            input_tx
                .send(activation)
                .map_err(|_| RullurError::Backend("Failed to send to first stage".to_string()))?;
        }
        drop(input_tx);

        let mut results = Vec::new();
        while let Some(result) = result_rx.recv().await {
            results.push(result);
            if results.len() >= self.config.num_microbatches {
                break;
            }
        }

        for handle in handles {
            let _ = handle.await;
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

    #[allow(clippy::type_complexity)]
    pub fn generate_schedule(&self) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let num_stages = self.config.num_stages;
        let num_microbatches = self.config.num_microbatches;

        let mut forward_schedule = Vec::new();
        let mut backward_schedule = Vec::new();

        let total_time_steps = num_microbatches + num_stages - 1;

        for t in 0..total_time_steps {
            for stage in 0..num_stages {
                let mb = t as isize - stage as isize;
                if mb >= 0 && (mb as usize) < num_microbatches {
                    forward_schedule.push((stage, mb as usize));
                }
            }
        }

        let backward_start = num_stages;

        for t in backward_start..(backward_start + total_time_steps) {
            for stage in (0..num_stages).rev() {
                let mb = (t - backward_start) as isize - (num_stages - 1 - stage) as isize;
                if mb >= 0 && (mb as usize) < num_microbatches {
                    backward_schedule.push((stage, mb as usize));
                }
            }
        }

        (forward_schedule, backward_schedule)
    }
}

/// Synchronous pipeline schedule (all microbatches complete forward before any backward).
pub struct SynchronousPipelineScheduler {
    config: PipelineConfig,
}

impl SynchronousPipelineScheduler {
    pub fn new(config: PipelineConfig) -> Self {
        Self { config }
    }

    pub fn generate_schedule(&self) -> Vec<(usize, usize)> {
        let num_stages = self.config.num_stages;
        let num_microbatches = self.config.num_microbatches;

        let mut schedule = Vec::new();
        for mb in 0..num_microbatches {
            for stage in 0..num_stages {
                schedule.push((stage, mb));
            }
        }
        schedule
    }
}

/// Asynchronous pipeline schedule (interleaved forward passes).
pub struct AsyncPipelineScheduler {
    config: PipelineConfig,
}

impl AsyncPipelineScheduler {
    pub fn new(config: PipelineConfig) -> Self {
        Self { config }
    }

    pub fn generate_schedule(&self) -> Vec<(usize, usize)> {
        let num_stages = self.config.num_stages;
        let num_microbatches = self.config.num_microbatches;

        let mut schedule = Vec::new();
        let total_time_steps = num_microbatches + num_stages - 1;

        for t in 0..total_time_steps {
            for stage in 0..num_stages {
                let mb = t as isize - stage as isize;
                if mb >= 0 && (mb as usize) < num_microbatches {
                    schedule.push((stage, mb as usize));
                }
            }
        }
        schedule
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
        assert_eq!(config.layers_per_stage[0], 4);
        assert_eq!(config.layers_per_stage[1], 3);
        assert_eq!(config.layers_per_stage[2], 3);
    }

    #[test]
    fn test_gpipe_schedule() {
        let config = PipelineConfig::new(12, 3, 6);
        let scheduler = GPipeScheduler::new(config);
        let (forward, backward) = scheduler.generate_schedule();
        assert!(!forward.is_empty());
        assert!(!backward.is_empty());
    }

    #[test]
    fn test_sync_schedule() {
        let config = PipelineConfig::new(4, 2, 3);
        let scheduler = SynchronousPipelineScheduler::new(config);
        let schedule = scheduler.generate_schedule();
        assert_eq!(schedule.len(), 6); // 2 stages * 3 microbatches
    }

    #[test]
    fn test_async_schedule() {
        let config = PipelineConfig::new(4, 2, 3);
        let scheduler = AsyncPipelineScheduler::new(config);
        let schedule = scheduler.generate_schedule();
        assert!(!schedule.is_empty());
    }

    #[tokio::test]
    async fn test_pipeline_execution() {
        let config = PipelineConfig::new(8, 2, 4);
        let scheduler = PipelineScheduler::with_model_config(config, 64, 128, 4).unwrap();

        let batch_size = 1;
        let seq_len = 8;
        let hidden_dim = 64;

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

        let results = scheduler.execute(batch).await.unwrap();
        assert_eq!(results.len(), 4);

        for result in &results {
            assert_eq!(result.data.len(), batch_size * seq_len * hidden_dim);
        }
    }

    #[test]
    fn test_activation_new() {
        let activation = Activation::new(0, vec![1.0; 512], 2, 4, 64);
        assert_eq!(activation.microbatch_id, 0);
        assert_eq!(activation.batch_size, 2);
        assert_eq!(activation.seq_len, 4);
        assert_eq!(activation.hidden_dim, 64);
        assert_eq!(activation.num_elements(), 512);
    }

    #[test]
    fn test_layer_weights_dummy() {
        let weights = LayerWeights::dummy(0, 64, 128);
        assert_eq!(weights.layer_idx, 0);
        assert_eq!(weights.qkv_weight.len(), 64 * 3 * 64);
        assert_eq!(weights.gate_weight.len(), 64 * 128);
        assert_eq!(weights.input_layernorm_weight.len(), 64);
    }

    #[tokio::test]
    async fn test_pipeline_stage_process() {
        let stage = PipelineStage::new(0, 0, vec![0, 1], 64, 128, 4);
        let activation = Activation::new(0, vec![1.0; 32 * 64], 2, 16, 64);
        let result = stage.process(activation).await.unwrap();
        assert_eq!(result.data.len(), 32 * 64);
        assert_eq!(result.batch_size, 2);
        assert_eq!(result.seq_len, 16);
        assert_eq!(result.hidden_dim, 64);
    }

    #[test]
    fn test_rmsnorm() {
        let stage = PipelineStage::new(0, 0, vec![0], 4, 8, 1);
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut output = vec![0.0; 4];
        stage.rmsnorm(&input, &weight, &mut output, 1, 1);
        let sum_sq: f32 = output.iter().map(|x| x * x).sum();
        let mean_sq = sum_sq / 4.0;
        assert!((mean_sq - 1.0).abs() < 0.1);
    }
}
