//! Rullur Micro-Operations Library
//!
//! This crate provides the micro-operation abstraction layer, including:
//! - Micro-op type definitions
//! - Micro-op library and registry
//! - Dispatch mechanism
//! - Operator fusion

pub mod micro_op;
pub mod library;
pub mod signature;
pub mod attributes;

pub use micro_op::{BinaryOp, HardwareHint, MicroOp, MicroOpType, ReductionOp};
pub use library::{MicroOpLibrary, MicroOpImplementation, KernelExecutor};
pub use signature::MicroOpSignature;
pub use attributes::{MicroOpAttributes, AttributeValue};
