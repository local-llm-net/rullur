//! Micro-operation attributes

use rullur_core::TensorId;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Attributes for micro-operations
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MicroOpAttributes {
    /// Attribute map
    pub attrs: HashMap<String, AttributeValue>,
}

impl MicroOpAttributes {
    /// Create new empty attributes
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert an attribute
    pub fn insert(&mut self, key: String, value: AttributeValue) {
        self.attrs.insert(key, value);
    }

    /// Get an attribute
    pub fn get(&self, key: &str) -> Option<&AttributeValue> {
        self.attrs.get(key)
    }

    /// Get a tensor attribute
    pub fn get_tensor(&self, key: &str) -> Option<TensorId> {
        match self.get(key)? {
            AttributeValue::Tensor(tid) => Some(*tid),
            _ => None,
        }
    }

    /// Get an integer attribute
    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            AttributeValue::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// Get a float attribute
    pub fn get_float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            AttributeValue::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// Get a string attribute
    pub fn get_string(&self, key: &str) -> Option<&str> {
        match self.get(key)? {
            AttributeValue::String(s) => Some(s),
            _ => None,
        }
    }
}

/// Attribute value types
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AttributeValue {
    /// Integer value
    Int(i64),
    /// Float value
    Float(f64),
    /// String value
    String(String),
    /// Tensor reference
    Tensor(TensorId),
    /// Integer array
    IntArray(Vec<i64>),
    /// Float array
    FloatArray(Vec<f64>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_attributes() {
        let mut attrs = MicroOpAttributes::new();
        attrs.insert("test_int".to_string(), AttributeValue::Int(42));
        attrs.insert("test_float".to_string(), AttributeValue::Float(3.14));

        assert_eq!(attrs.get_int("test_int"), Some(42));
        assert_eq!(attrs.get_float("test_float"), Some(3.14));
        assert_eq!(attrs.get_int("nonexistent"), None);
    }

    #[test]
    fn test_tensor_attribute() {
        let mut attrs = MicroOpAttributes::new();
        let tid = TensorId::new(123);
        attrs.insert("weight".to_string(), AttributeValue::Tensor(tid));

        assert_eq!(attrs.get_tensor("weight"), Some(tid));
    }
}
