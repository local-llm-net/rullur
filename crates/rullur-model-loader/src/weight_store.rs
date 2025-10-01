//! Weight storage and management

use rullur_core::{BackendType, TensorStorage};
use std::collections::HashMap;

/// Weight store for model parameters
pub struct WeightStore {
    /// Map from weight name to tensor storage
    pub tensors: HashMap<String, TensorStorage>,

    /// Whether using memory-mapped files
    pub mmap_mode: bool,
}

impl WeightStore {
    /// Create a new empty weight store
    pub fn new() -> Self {
        Self {
            tensors: HashMap::new(),
            mmap_mode: false,
        }
    }

    /// Get a weight by name
    pub fn get_weight(&self, name: &str) -> Option<&TensorStorage> {
        self.tensors.get(name)
    }

    /// Insert a weight
    pub fn insert_weight(&mut self, name: String, storage: TensorStorage) {
        self.tensors.insert(name, storage);
    }

    /// Get number of weights
    pub fn num_weights(&self) -> usize {
        self.tensors.len()
    }

    /// Optimize weight layout for backend
    pub fn optimize_for_backend(&mut self, _backend: BackendType) {
        // TODO: Implement layout optimization in Phase 1 Week 6
        // For now, this is a placeholder
    }

    /// Get total size in bytes
    pub fn total_size_bytes(&self) -> usize {
        self.tensors
            .values()
            .map(|t| t.shape.size_bytes())
            .sum()
    }
}

impl Default for WeightStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{BufferId, DataType, TensorShape};

    #[test]
    fn test_weight_store() {
        let mut store = WeightStore::new();

        let shape = TensorShape::new(vec![4096, 4096], DataType::F16);
        let storage = TensorStorage {
            buffer_id: BufferId(0),
            shape: shape.clone(),
            offset: 0,
            strides: vec![4096, 1],
        };

        store.insert_weight("test_weight".to_string(), storage);

        assert_eq!(store.num_weights(), 1);
        assert!(store.get_weight("test_weight").is_some());
        assert!(store.get_weight("nonexistent").is_none());
    }

    #[test]
    fn test_total_size() {
        let mut store = WeightStore::new();

        // Add two F16 weights: 4096x4096 each
        for i in 0..2 {
            let shape = TensorShape::new(vec![4096, 4096], DataType::F16);
            let storage = TensorStorage {
                buffer_id: BufferId(i),
                shape,
                offset: 0,
                strides: vec![4096, 1],
            };
            store.insert_weight(format!("weight_{}", i), storage);
        }

        // Each weight: 4096 * 4096 * 2 bytes = 33,554,432 bytes
        // Total: 67,108,864 bytes
        assert_eq!(store.total_size_bytes(), 67_108_864);
    }
}
