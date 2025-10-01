//! Common type definitions

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::tensor::TensorId;

/// Unique identifier for micro-operations
pub type MicroOpId = u64;

/// Buffer ID for actual memory allocations
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferId(pub u64);

/// Map from tensor IDs to actual buffers
pub type BufferMap = HashMap<TensorId, BufferId>;
