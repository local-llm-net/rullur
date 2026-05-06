//! Rullur Micro-Operations Library
//!
//! This crate provides the micro-operation abstraction layer, including:
//! - Micro-op type definitions
//! - Micro-op library and registry
//! - Dispatch mechanism
//! - Operator fusion

pub mod attributes;
pub mod library;
pub mod micro_op;
pub mod signature;

pub use attributes::{AttributeValue, MicroOpAttributes};
pub use library::{KernelExecutor, MicroOpImplementation, MicroOpLibrary};
pub use micro_op::{BinaryOp, HardwareHint, MicroOp, MicroOpType, ReductionOp};
pub use signature::MicroOpSignature;
