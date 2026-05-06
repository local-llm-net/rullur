//! Batching utilities for efficient multi-sequence inference

use rullur_core::{Result, RullurError};
use std::collections::HashMap;

/// Batch of input sequences with padding
#[derive(Debug, Clone)]
pub struct Batch {
    /// Token IDs for all sequences [batch_size, max_seq_len]
    pub token_ids: Vec<Vec<u32>>,

    /// Attention mask [batch_size, max_seq_len]
    /// 1 = attend, 0 = ignore (padding)
    pub attention_mask: Vec<Vec<bool>>,

    /// Position IDs for each token [batch_size, max_seq_len]
    pub position_ids: Vec<Vec<u32>>,

    /// Actual sequence lengths (before padding)
    pub sequence_lengths: Vec<usize>,

    /// Batch size
    pub batch_size: usize,

    /// Maximum sequence length in this batch
    pub max_seq_len: usize,
}

impl Batch {
    /// Create a new batch from individual sequences
    pub fn from_sequences(sequences: Vec<Vec<u32>>, pad_token_id: u32) -> Result<Self> {
        if sequences.is_empty() {
            return Err(RullurError::Backend(
                "Cannot create empty batch".to_string(),
            ));
        }

        let batch_size = sequences.len();
        let max_seq_len = sequences.iter().map(|s| s.len()).max().unwrap();
        let sequence_lengths: Vec<usize> = sequences.iter().map(|s| s.len()).collect();

        // Pad sequences to max_seq_len
        let mut token_ids = Vec::with_capacity(batch_size);
        let mut attention_mask = Vec::with_capacity(batch_size);
        let mut position_ids = Vec::with_capacity(batch_size);

        for seq in sequences {
            let seq_len = seq.len();
            let padding_len = max_seq_len - seq_len;

            // Pad tokens
            let mut padded_tokens = seq.clone();
            padded_tokens.extend(vec![pad_token_id; padding_len]);
            token_ids.push(padded_tokens);

            // Create attention mask (1 for real tokens, 0 for padding)
            let mut mask = vec![true; seq_len];
            mask.extend(vec![false; padding_len]);
            attention_mask.push(mask);

            // Create position IDs
            let mut positions: Vec<u32> = (0..seq_len).map(|i| i as u32).collect();
            positions.extend(vec![0; padding_len]); // Padding positions = 0
            position_ids.push(positions);
        }

        Ok(Self {
            token_ids,
            attention_mask,
            position_ids,
            sequence_lengths,
            batch_size,
            max_seq_len,
        })
    }

    /// Get the token IDs for a specific sequence
    pub fn get_sequence(&self, index: usize) -> Result<&[u32]> {
        if index >= self.batch_size {
            return Err(RullurError::Backend(format!(
                "Sequence index {} out of bounds (batch size: {})",
                index, self.batch_size
            )));
        }
        Ok(&self.token_ids[index])
    }

    /// Get the actual tokens (without padding) for a specific sequence
    pub fn get_unpadded_sequence(&self, index: usize) -> Result<&[u32]> {
        if index >= self.batch_size {
            return Err(RullurError::Backend(format!(
                "Sequence index {} out of bounds",
                index
            )));
        }
        let seq_len = self.sequence_lengths[index];
        Ok(&self.token_ids[index][..seq_len])
    }

    /// Flatten to 1D array for inference [batch_size * max_seq_len]
    pub fn flatten_token_ids(&self) -> Vec<u32> {
        self.token_ids.iter().flatten().copied().collect()
    }

    /// Flatten attention mask to 1D
    pub fn flatten_attention_mask(&self) -> Vec<u8> {
        self.attention_mask
            .iter()
            .flatten()
            .map(|&b| if b { 1 } else { 0 })
            .collect()
    }

    /// Get total number of tokens (including padding)
    pub fn total_tokens(&self) -> usize {
        self.batch_size * self.max_seq_len
    }

    /// Get total number of actual tokens (excluding padding)
    pub fn actual_tokens(&self) -> usize {
        self.sequence_lengths.iter().sum()
    }

    /// Get padding ratio
    pub fn padding_ratio(&self) -> f32 {
        let total = self.total_tokens() as f32;
        let actual = self.actual_tokens() as f32;
        (total - actual) / total
    }
}

/// Dynamic batching scheduler
/// Groups sequences of similar lengths to minimize padding
#[derive(Debug)]
pub struct DynamicBatcher {
    /// Maximum batch size
    pub max_batch_size: usize,

    /// Maximum sequence length
    pub max_seq_len: usize,

    /// Tolerance for length matching (group sequences within this range)
    pub length_tolerance: usize,

    /// Pending sequences waiting to be batched
    pending_sequences: HashMap<usize, Vec<PendingSequence>>,
}

#[derive(Debug, Clone)]
struct PendingSequence {
    tokens: Vec<u32>,
    request_id: usize,
}

impl DynamicBatcher {
    /// Create a new dynamic batcher
    pub fn new(max_batch_size: usize, max_seq_len: usize) -> Self {
        Self {
            max_batch_size,
            max_seq_len,
            length_tolerance: 32, // Group sequences within 32 tokens
            pending_sequences: HashMap::new(),
        }
    }

    /// Add a sequence to the batcher
    pub fn add_sequence(&mut self, tokens: Vec<u32>, request_id: usize) -> Result<()> {
        if tokens.len() > self.max_seq_len {
            return Err(RullurError::Backend(format!(
                "Sequence length {} exceeds maximum {}",
                tokens.len(),
                self.max_seq_len
            )));
        }

        // Bucket by length
        let bucket = self.get_length_bucket(tokens.len());
        let sequences = self
            .pending_sequences
            .entry(bucket)
            .or_insert_with(Vec::new);
        sequences.push(PendingSequence { tokens, request_id });

        Ok(())
    }

    /// Try to create a batch from pending sequences
    pub fn try_get_batch(&mut self, pad_token_id: u32) -> Option<(Batch, Vec<usize>)> {
        // Find the bucket with the most sequences
        let best_bucket = self
            .pending_sequences
            .iter()
            .max_by_key(|(_, seqs)| seqs.len())
            .map(|(bucket, _)| *bucket)?;

        let sequences = self.pending_sequences.get_mut(&best_bucket)?;

        // Take up to max_batch_size sequences
        let batch_size = sequences.len().min(self.max_batch_size);
        if batch_size == 0 {
            return None;
        }

        let batch_sequences: Vec<_> = sequences.drain(..batch_size).collect();
        let request_ids: Vec<_> = batch_sequences.iter().map(|s| s.request_id).collect();
        let tokens: Vec<_> = batch_sequences.into_iter().map(|s| s.tokens).collect();

        // Clean up empty buckets
        if sequences.is_empty() {
            self.pending_sequences.remove(&best_bucket);
        }

        Batch::from_sequences(tokens, pad_token_id)
            .ok()
            .map(|batch| (batch, request_ids))
    }

    /// Get the length bucket for a sequence
    fn get_length_bucket(&self, length: usize) -> usize {
        // Round up to nearest tolerance
        ((length + self.length_tolerance - 1) / self.length_tolerance) * self.length_tolerance
    }

    /// Get number of pending sequences
    pub fn num_pending(&self) -> usize {
        self.pending_sequences.values().map(|v| v.len()).sum()
    }
}

/// Continuous batching for serving
/// Allows adding/removing sequences from batch during generation
pub struct ContinuousBatcher {
    /// Active sequences currently being processed
    active_sequences: Vec<ActiveSequence>,

    /// Maximum batch size
    max_batch_size: usize,

    /// Next sequence ID
    next_seq_id: usize,
}

#[derive(Debug, Clone)]
struct ActiveSequence {
    seq_id: usize,
    tokens: Vec<u32>,
    is_finished: bool,
}

impl ContinuousBatcher {
    /// Create a new continuous batcher
    pub fn new(max_batch_size: usize) -> Self {
        Self {
            active_sequences: Vec::new(),
            max_batch_size,
            next_seq_id: 0,
        }
    }

    /// Add a new sequence to the batch
    pub fn add_sequence(&mut self, tokens: Vec<u32>) -> Result<usize> {
        if self.active_sequences.len() >= self.max_batch_size {
            return Err(RullurError::Backend(
                "Batch is full, cannot add more sequences".to_string(),
            ));
        }

        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;

        self.active_sequences.push(ActiveSequence {
            seq_id,
            tokens,
            is_finished: false,
        });

        Ok(seq_id)
    }

    /// Mark a sequence as finished
    pub fn finish_sequence(&mut self, seq_id: usize) {
        if let Some(seq) = self
            .active_sequences
            .iter_mut()
            .find(|s| s.seq_id == seq_id)
        {
            seq.is_finished = true;
        }
    }

    /// Remove finished sequences and compact the batch
    pub fn compact(&mut self) -> Vec<usize> {
        let finished_ids: Vec<_> = self
            .active_sequences
            .iter()
            .filter(|s| s.is_finished)
            .map(|s| s.seq_id)
            .collect();

        self.active_sequences.retain(|s| !s.is_finished);

        finished_ids
    }

    /// Get current batch
    pub fn get_batch(&self, pad_token_id: u32) -> Result<Batch> {
        let sequences: Vec<_> = self
            .active_sequences
            .iter()
            .map(|s| s.tokens.clone())
            .collect();

        Batch::from_sequences(sequences, pad_token_id)
    }

    /// Append new tokens to each sequence
    pub fn append_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        if tokens.len() != self.active_sequences.len() {
            return Err(RullurError::Backend(format!(
                "Token count {} doesn't match batch size {}",
                tokens.len(),
                self.active_sequences.len()
            )));
        }

        for (seq, &token) in self.active_sequences.iter_mut().zip(tokens.iter()) {
            seq.tokens.push(token);
        }

        Ok(())
    }

    /// Get number of active sequences
    pub fn num_active(&self) -> usize {
        self.active_sequences
            .iter()
            .filter(|s| !s.is_finished)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_creation() {
        let sequences = vec![vec![1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]];

        let batch = Batch::from_sequences(sequences, 0).unwrap();

        assert_eq!(batch.batch_size, 3);
        assert_eq!(batch.max_seq_len, 4);
        assert_eq!(batch.sequence_lengths, vec![3, 4, 2]);
        assert_eq!(batch.padding_ratio(), 0.25); // 3 padding tokens out of 12 total
    }

    #[test]
    fn test_attention_mask() {
        let sequences = vec![vec![1, 2, 3], vec![4, 5]];

        let batch = Batch::from_sequences(sequences, 0).unwrap();

        assert_eq!(batch.attention_mask[0], vec![true, true, true]);
        assert_eq!(batch.attention_mask[1], vec![true, true, false]);
    }

    #[test]
    fn test_dynamic_batcher() {
        let mut batcher = DynamicBatcher::new(4, 512);

        batcher.add_sequence(vec![1, 2, 3], 0).unwrap();
        batcher.add_sequence(vec![4, 5, 6, 7], 1).unwrap();
        batcher.add_sequence(vec![8, 9, 10], 2).unwrap();

        assert_eq!(batcher.num_pending(), 3);

        let (batch, request_ids) = batcher.try_get_batch(0).unwrap();
        assert_eq!(batch.batch_size, 3);
        assert_eq!(request_ids.len(), 3);
    }

    #[test]
    fn test_continuous_batcher() {
        let mut batcher = ContinuousBatcher::new(4);

        let id1 = batcher.add_sequence(vec![1, 2, 3]).unwrap();
        let id2 = batcher.add_sequence(vec![4, 5]).unwrap();

        assert_eq!(batcher.num_active(), 2);

        batcher.finish_sequence(id1);
        let finished = batcher.compact();

        assert_eq!(finished, vec![id1]);
        assert_eq!(batcher.num_active(), 1);
    }

    #[test]
    fn test_append_tokens() {
        let mut batcher = ContinuousBatcher::new(4);

        batcher.add_sequence(vec![1, 2]).unwrap();
        batcher.add_sequence(vec![3, 4]).unwrap();

        batcher.append_tokens(&[5, 6]).unwrap();

        let batch = batcher.get_batch(0).unwrap();
        assert_eq!(batch.token_ids[0], vec![1, 2, 5]);
        assert_eq!(batch.token_ids[1], vec![3, 4, 6]);
    }
}
