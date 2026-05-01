//! Minimal KV cache CPU offloading stub
//!
//! Copies KV cache blocks to host memory when they are not in active use.
//! Full layer-wise weight streaming is a future project.

use ndarray::{Array3, ArrayView3, ArrayViewMut3};
use std::collections::HashMap;

/// CPU-side buffer for a single offloaded block.
pub struct CpuKVBlock {
    pub key: Array3<f32>,
    pub value: Array3<f32>,
}

/// Minimal KV cache offloader.
///
/// Maintains a CPU-side buffer for blocks that have been evicted from GPU.
/// When a block is needed again it is copied back on demand.
pub struct KVCacheOffloader {
    /// Offloaded blocks keyed by (layer, block_id).
    cpu_blocks: HashMap<(usize, usize), CpuKVBlock>,
    /// Whether offloading is enabled.
    enabled: bool,
}

impl KVCacheOffloader {
    /// Create a new offloader. If `enabled` is false, all operations are no-ops.
    pub fn new(enabled: bool) -> Self {
        Self {
            cpu_blocks: HashMap::new(),
            enabled,
        }
    }

    /// Offload a single block from GPU cache to CPU.
    pub fn offload_block(
        &mut self,
        layer: usize,
        block_id: usize,
        key: ArrayView3<f32>,
        value: ArrayView3<f32>,
    ) {
        if !self.enabled {
            return;
        }
        self.cpu_blocks.insert(
            (layer, block_id),
            CpuKVBlock {
                key: key.to_owned(),
                value: value.to_owned(),
            },
        );
    }

    /// Copy a block back from CPU to GPU cache, if it was offloaded.
    ///
    /// Returns `true` if the block was restored.
    pub fn restore_block(
        &mut self,
        layer: usize,
        block_id: usize,
        mut key: ArrayViewMut3<f32>,
        mut value: ArrayViewMut3<f32>,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(block) = self.cpu_blocks.remove(&(layer, block_id)) {
            key.assign(&block.key);
            value.assign(&block.value);
            true
        } else {
            false
        }
    }

    /// Drop an offloaded block without restoring it.
    pub fn free_block(&mut self, layer: usize, block_id: usize) {
        self.cpu_blocks.remove(&(layer, block_id));
    }

    /// Number of blocks currently stored on CPU.
    pub fn num_offloaded_blocks(&self) -> usize {
        self.cpu_blocks.len()
    }

    /// Whether offloading is enabled.
    pub fn enabled(&self) -> bool {
        self.enabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn test_offload_and_restore() {
        let mut offloader = KVCacheOffloader::new(true);

        let key = Array3::from_elem((1, 2, 3), 1.0f32);
        let value = Array3::from_elem((1, 2, 3), 2.0f32);

        offloader.offload_block(0, 5, key.view(), value.view());
        assert_eq!(offloader.num_offloaded_blocks(), 1);

        let mut key_out = Array3::zeros((1, 2, 3));
        let mut value_out = Array3::zeros((1, 2, 3));
        let restored = offloader.restore_block(0, 5, key_out.view_mut(), value_out.view_mut());
        assert!(restored);
        assert_eq!(offloader.num_offloaded_blocks(), 0);
        assert_eq!(key_out, key);
        assert_eq!(value_out, value);
    }

    #[test]
    fn test_disabled_is_noop() {
        let mut offloader = KVCacheOffloader::new(false);
        let key = Array3::from_elem((1, 2, 3), 1.0f32);
        let value = Array3::from_elem((1, 2, 3), 2.0f32);

        offloader.offload_block(0, 5, key.view(), value.view());
        assert_eq!(offloader.num_offloaded_blocks(), 0);

        let mut key_out = Array3::zeros((1, 2, 3));
        let mut value_out = Array3::zeros((1, 2, 3));
        let restored = offloader.restore_block(0, 5, key_out.view_mut(), value_out.view_mut());
        assert!(!restored);
    }
}
