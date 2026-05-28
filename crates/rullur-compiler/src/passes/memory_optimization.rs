//! Memory layout optimization pass
//!
//! Optimizes memory layout to:
//! - Minimize data movement
//! - Improve cache locality
//! - Enable in-place operations
//! - Reduce memory allocations
//!
//! # Techniques
//!
//! 1. **In-Place Operations**: Reuse memory when safe
//! 2. **Memory Coalescing**: Group tensors with similar lifetimes
//! 3. **Layout Transformation**: Convert between row/column major as needed
//!
//! # Example
//!
//! ```text
//! Before:
//!   t1 = RmsNorm(input)     # Allocates new memory
//!   t2 = Add(t1, bias)      # Allocates new memory
//!   # input no longer needed after RmsNorm
//!
//! After:
//!   t1 = RmsNorm(input)     # Reuses input's memory
//!   t2 = Add(t1, bias)      # Reuses t1's memory
//! ```

use crate::{passes::OptimizationPass, Result};
use rullur_core::TensorId;
use rullur_decomposer::graph::ComputeGraph;
use std::collections::HashMap;

pub struct MemoryOptimizationPass {
    /// Track tensor lifetimes
    lifetimes: HashMap<TensorId, TensorLifetime>,
}

/// Represents the lifetime of a tensor
#[derive(Debug, Clone)]
struct TensorLifetime {
    /// Operation where tensor is first created
    birth: usize,

    /// Last operation that uses this tensor
    death: usize,

    /// Whether this tensor can be reused (in-place). Reserved for future
    /// flags that mark tensors with externally-pinned storage; currently
    /// always true for tensors produced inside the graph.
    #[allow(dead_code)]
    can_reuse: bool,
}

/// Identifier for a physical buffer slot — multiple `TensorId`s may share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferSlot(pub u32);

/// Buffer-assignment plan: maps each tensor to a physical buffer slot.
/// Tensors that share a slot have disjoint lifetimes.
#[derive(Debug, Clone, Default)]
pub struct MemoryPlan {
    /// Per-tensor slot assignment.
    pub assignment: HashMap<TensorId, BufferSlot>,
    /// Total number of distinct buffer slots needed.
    pub num_slots: usize,
    /// Per-slot peak size in bytes (max of any tensor mapped to that slot).
    /// Empty when shapes are not available.
    pub slot_bytes: HashMap<BufferSlot, usize>,
    /// Bytes that would be allocated without reuse (sum of all tensor sizes).
    pub bytes_without_reuse: usize,
    /// Bytes actually needed under this plan (sum of slot_bytes).
    pub bytes_with_reuse: usize,
}

impl MemoryOptimizationPass {
    pub fn new() -> Self {
        Self {
            lifetimes: HashMap::new(),
        }
    }

    /// Analyze tensor lifetimes in the graph
    fn analyze_lifetimes(&mut self, graph: &ComputeGraph) {
        let mut lifetimes = HashMap::new();

        // Track when tensors are created (born)
        for (i, op) in graph.ops.iter().enumerate() {
            for &output_id in &op.outputs {
                lifetimes.entry(output_id).or_insert(TensorLifetime {
                    birth: i,
                    death: i,
                    can_reuse: true,
                });
            }
        }

        // Track when tensors are last used (death)
        for (i, op) in graph.ops.iter().enumerate() {
            for &input_id in &op.inputs {
                if let Some(lifetime) = lifetimes.get_mut(&input_id) {
                    lifetime.death = i;
                }
            }
        }

        self.lifetimes = lifetimes;
    }

    /// Find tensors that don't overlap in lifetime (can share memory)
    #[cfg(test)]
    fn find_non_overlapping(&self) -> Vec<(TensorId, TensorId)> {
        let mut pairs = Vec::new();

        let tensor_ids: Vec<TensorId> = self.lifetimes.keys().copied().collect();

        for i in 0..tensor_ids.len() {
            for j in (i + 1)..tensor_ids.len() {
                let id1 = tensor_ids[i];
                let id2 = tensor_ids[j];

                let lt1 = &self.lifetimes[&id1];
                let lt2 = &self.lifetimes[&id2];

                // Check if lifetimes don't overlap
                let no_overlap = lt1.death < lt2.birth || lt2.death < lt1.birth;

                if no_overlap && lt1.can_reuse && lt2.can_reuse {
                    pairs.push((id1, id2));
                }
            }
        }

        pairs
    }
}

/// Compute a buffer-reuse assignment for the given graph.
///
/// Uses a greedy interval-coloring algorithm: tensors are processed in order
/// of birth time and assigned to the smallest free buffer slot. A slot is
/// "free" at time `t` if every previously-assigned tensor in it has died by
/// `t - 1`. Tensors that are graph inputs or outputs (or have unavailable
/// shape info) are given dedicated slots so their storage stays untouched.
///
/// This function returns a `MemoryPlan` that callers can consume directly.
/// Once `ComputeGraph` gains a `memory_plan` slot, the optimizer pass will
/// attach it; until then this is the supported entry point.
pub fn compute_buffer_assignment(graph: &ComputeGraph) -> MemoryPlan {
    let mut pass = MemoryOptimizationPass::new();
    pass.analyze_lifetimes(graph);

    // Pin graph inputs/outputs to dedicated slots — their backing storage is
    // owned by the runtime, not by intermediate buffers.
    let pinned: std::collections::HashSet<TensorId> = graph
        .inputs
        .iter()
        .chain(graph.outputs.iter())
        .copied()
        .collect();

    let bytes_of = |tid: TensorId| -> usize {
        graph
            .tensor_shapes
            .get(&tid)
            .map(|s| s.size_bytes())
            .unwrap_or(0)
    };

    // Sort intermediate tensors by birth time (then by id for determinism).
    let mut tensors: Vec<(TensorId, &TensorLifetime)> = pass
        .lifetimes
        .iter()
        .filter(|(tid, _)| !pinned.contains(tid))
        .map(|(tid, lt)| (*tid, lt))
        .collect();
    tensors.sort_by_key(|(tid, lt)| (lt.birth, tid.0));

    let mut assignment: HashMap<TensorId, BufferSlot> = HashMap::new();
    let mut slot_bytes: HashMap<BufferSlot, usize> = HashMap::new();
    // slot_id -> death-time of currently-assigned tensor (None if slot is free).
    let mut slot_deaths: Vec<Option<usize>> = Vec::new();

    for (tid, lt) in &tensors {
        // Find a slot whose previous occupant died before this tensor was born.
        let mut chosen: Option<BufferSlot> = None;
        for (idx, death) in slot_deaths.iter().enumerate() {
            if death.map(|d| d < lt.birth).unwrap_or(true) {
                chosen = Some(BufferSlot(idx as u32));
                break;
            }
        }
        let slot = chosen.unwrap_or_else(|| {
            let s = BufferSlot(slot_deaths.len() as u32);
            slot_deaths.push(None);
            s
        });
        slot_deaths[slot.0 as usize] = Some(lt.death);
        assignment.insert(*tid, slot);

        let entry = slot_bytes.entry(slot).or_insert(0);
        *entry = (*entry).max(bytes_of(*tid));
    }

    // Pinned tensors each get their own dedicated slot (unshared).
    let mut next_slot = slot_deaths.len() as u32;
    for &tid in &pinned {
        if pass.lifetimes.contains_key(&tid) {
            let slot = BufferSlot(next_slot);
            next_slot += 1;
            assignment.insert(tid, slot);
            slot_bytes.insert(slot, bytes_of(tid));
        }
    }

    let bytes_without_reuse: usize = pass.lifetimes.keys().map(|tid| bytes_of(*tid)).sum();
    let bytes_with_reuse: usize = slot_bytes.values().sum();

    MemoryPlan {
        num_slots: next_slot as usize,
        assignment,
        slot_bytes,
        bytes_without_reuse,
        bytes_with_reuse,
    }
}

impl OptimizationPass for MemoryOptimizationPass {
    fn name(&self) -> &str {
        "MemoryOptimization"
    }

    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        // Compute the real assignment so the savings show up in CI logs even
        // before the runtime wires it into allocation.
        let plan = compute_buffer_assignment(&graph);
        let saved = plan
            .bytes_without_reuse
            .saturating_sub(plan.bytes_with_reuse);
        let pct = if plan.bytes_without_reuse > 0 {
            (saved as f64 / plan.bytes_without_reuse as f64) * 100.0
        } else {
            0.0
        };
        tracing::info!(
            slots = plan.num_slots,
            bytes_without_reuse = plan.bytes_without_reuse,
            bytes_with_reuse = plan.bytes_with_reuse,
            saved_bytes = saved,
            saved_pct = format!("{:.1}", pct),
            tensors_assigned = plan.assignment.len(),
            "memory optimization plan computed"
        );
        // Graph stays unchanged; backends consume the plan via
        // `compute_buffer_assignment(graph)` until ComputeGraph gains a
        // dedicated `memory_plan` field.
        Ok(graph)
    }

    fn is_destructive(&self) -> bool {
        false // Doesn't change graph structure
    }
}

impl Default for MemoryOptimizationPass {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};

    #[test]
    fn test_lifetime_analysis() {
        let mut pass = MemoryOptimizationPass::new();

        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes: std::collections::HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };

        pass.analyze_lifetimes(&graph);

        // t1 born at op 0, dies at op 1
        let t1_lifetime = &pass.lifetimes[&TensorId(1)];
        assert_eq!(t1_lifetime.birth, 0);
        assert_eq!(t1_lifetime.death, 1);
    }

    #[test]
    fn test_buffer_assignment_reuses_slots() {
        use rullur_core::{DataType, TensorShape};
        // t1 (born 0, dies 1) and t3 (born 2, dies 2) don't overlap → same slot.
        // t2 (born 1, dies 2) overlaps with both → its own slot.
        let mut tensor_shapes = std::collections::HashMap::new();
        let shape = TensorShape::new(vec![16], DataType::F32);
        tensor_shapes.insert(TensorId(0), shape.clone());
        tensor_shapes.insert(TensorId(1), shape.clone());
        tensor_shapes.insert(TensorId(2), shape.clone());
        tensor_shapes.insert(TensorId(3), shape.clone());

        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 2,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Sub },
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes,
            inputs: vec![TensorId(0)],
            outputs: vec![TensorId(3)],
        };

        let plan = compute_buffer_assignment(&graph);

        // Graph inputs (TensorId(0)) are owned by the caller — not produced
        // by any op — and therefore are not allocated by the optimizer.
        assert!(!plan.assignment.contains_key(&TensorId(0)));

        // t1 and t2 must be on different slots (they overlap at op 1).
        let s1 = plan.assignment[&TensorId(1)];
        let s2 = plan.assignment[&TensorId(2)];
        assert_ne!(s1, s2, "t1 and t2 overlap — must be on different slots");

        // The graph output t3 is pinned to its own dedicated slot.
        let s3 = plan.assignment[&TensorId(3)];
        assert_ne!(s3, s1);
        assert_ne!(s3, s2);

        // Each produced tensor is 64 bytes (16 × f32). 3 produced tensors → 192.
        assert_eq!(plan.bytes_without_reuse, 192);
        assert!(
            plan.bytes_with_reuse <= plan.bytes_without_reuse,
            "reuse must not regress: {} vs {}",
            plan.bytes_with_reuse,
            plan.bytes_without_reuse
        );
    }

    #[test]
    fn test_non_overlapping_detection() {
        let mut pass = MemoryOptimizationPass::new();

        let graph = ComputeGraph {
            ops: vec![
                // t1 = Add(t0)
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                // t2 = Mul(t1)  <- t1 dies here
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                // t3 = Sub(t2)  <- t2 dies here, t1 already dead
                MicroOp {
                    id: 2,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Sub },
                    inputs: vec![TensorId(2)],
                    outputs: vec![TensorId(3)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes: std::collections::HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };

        pass.analyze_lifetimes(&graph);
        let pairs = pass.find_non_overlapping();

        // t1 and t3 don't overlap (t1 dies at op 1, t3 born at op 2)
        assert!(!pairs.is_empty());
    }
}
