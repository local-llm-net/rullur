//! OpenAI-compatible function calling
//!
//! This module provides function calling support compatible with OpenAI's API.
//! It allows models to call external functions/tools in a structured way.

use crate::errors::{ApiError, ApiResult};
use crate::models::{ChatMessage, FunctionCall};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

/// Function definition for function calling
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionDefinition {
    /// Name of the function
    pub name: String,

    /// Description of what the function does
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// JSON schema for the function parameters
    pub parameters: JsonValue,
}

/// Function call mode
#[derive(Debug, Clone, PartialEq)]
pub enum FunctionCallMode {
    /// Automatically decide whether to call a function
    Auto,

    /// Don't call any functions
    None,

    /// Force a specific function call
    Specific { name: String },
}

impl Default for FunctionCallMode {
    fn default() -> Self {
        FunctionCallMode::Auto
    }
}

impl Serialize for FunctionCallMode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            FunctionCallMode::Auto => serializer.serialize_str("auto"),
            FunctionCallMode::None => serializer.serialize_str("none"),
            FunctionCallMode::Specific { name } => {
                use serde::ser::SerializeMap;
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("name", name)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for FunctionCallMode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error;
        let value = JsonValue::deserialize(deserializer)?;
        match value {
            JsonValue::String(s) => match s.as_str() {
                "auto" => Ok(FunctionCallMode::Auto),
                "none" => Ok(FunctionCallMode::None),
                _ => Err(D::Error::custom(format!(
                    "invalid function_call mode: {}",
                    s
                ))),
            },
            JsonValue::Object(mut map) => {
                if let Some(name) = map.remove("name") {
                    if let Some(name) = name.as_str() {
                        Ok(FunctionCallMode::Specific {
                            name: name.to_string(),
                        })
                    } else {
                        Err(D::Error::custom("name must be a string"))
                    }
                } else {
                    Err(D::Error::custom("expected name field"))
                }
            }
            _ => Err(D::Error::custom("invalid function_call mode")),
        }
    }
}

/// Builder for function calling prompts
pub struct FunctionPromptBuilder {
    functions: Vec<FunctionDefinition>,
    function_call_mode: FunctionCallMode,
}

impl FunctionPromptBuilder {
    /// Create a new builder
    pub fn new(functions: Vec<FunctionDefinition>) -> Self {
        Self {
            functions,
            function_call_mode: FunctionCallMode::Auto,
        }
    }

    /// Set function call mode
    pub fn with_mode(mut self, mode: FunctionCallMode) -> Self {
        self.function_call_mode = mode;
        self
    }

    /// Build the prompt with function definitions
    pub fn build_prompt(&self, messages: &[ChatMessage]) -> String {
        let mut prompt = String::new();

        // Add function definitions
        if !self.functions.is_empty() {
            prompt.push_str("# Available Functions\n\n");
            prompt.push_str("You have access to the following functions. ");
            prompt.push_str("Use them when appropriate by responding with a JSON object ");
            prompt
                .push_str("in the format: {\"name\": \"function_name\", \"arguments\": {...}}\n\n");

            for func in &self.functions {
                prompt.push_str(&format!("## Function: {}\n", func.name));

                if let Some(desc) = &func.description {
                    prompt.push_str(&format!("Description: {}\n", desc));
                }

                prompt.push_str(&format!("Parameters: {}\n\n", func.parameters));
            }

            prompt.push_str("---\n\n");
        }

        // Add conversation messages
        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    prompt.push_str(&format!("System: {}\n\n", msg.content));
                }
                "user" => {
                    prompt.push_str(&format!("User: {}\n\n", msg.content));
                }
                "assistant" => {
                    if let Some(ref func_call) = msg.function_call {
                        prompt.push_str(&format!(
                            "Assistant called function: {} with arguments: {}\n\n",
                            func_call.name, func_call.arguments
                        ));
                    } else {
                        prompt.push_str(&format!("Assistant: {}\n\n", msg.content));
                    }
                }
                "function" => {
                    // Function result
                    if let Some(name) = &msg.name {
                        prompt
                            .push_str(&format!("Function {} returned: {}\n\n", name, msg.content));
                    }
                }
                _ => {}
            }
        }

        // Add instruction for response
        match &self.function_call_mode {
            FunctionCallMode::Auto => {
                prompt.push_str("Assistant: ");
                prompt.push_str(
                    "(Respond normally, or call a function if appropriate by outputting JSON)\n",
                );
            }
            FunctionCallMode::None => {
                prompt.push_str("Assistant: ");
            }
            FunctionCallMode::Specific { name } => {
                prompt.push_str(&format!(
                    "Assistant: (Call the '{}' function by outputting JSON)\n",
                    name
                ));
            }
        }

        prompt
    }

    /// Build JSON schema for function call output
    pub fn build_function_call_schema(&self) -> JsonValue {
        // Build a schema that matches the function call format
        serde_json::json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": self.functions.iter().map(|f| &f.name).collect::<Vec<_>>()
                },
                "arguments": {
                    "type": "object"
                }
            },
            "required": ["name", "arguments"]
        })
    }

    /// Parse function call from model output
    pub fn parse_function_call(&self, output: &str) -> ApiResult<Option<FunctionCall>> {
        // Try to extract JSON from the output
        let trimmed = output.trim();

        // Look for JSON object
        if let Some(start) = trimmed.find('{') {
            if let Some(end) = trimmed.rfind('}') {
                let json_str = &trimmed[start..=end];

                // Try to parse as function call
                match serde_json::from_str::<JsonValue>(json_str) {
                    Ok(json) => {
                        if let Some(name) = json.get("name").and_then(|v| v.as_str()) {
                            let empty_obj = serde_json::json!({});
                            let arguments = json.get("arguments").unwrap_or(&empty_obj);

                            return Ok(Some(FunctionCall {
                                name: name.to_string(),
                                arguments: arguments.to_string(),
                            }));
                        }
                    }
                    Err(_) => {
                        // Not valid JSON, might be a regular response
                    }
                }
            }
        }

        // No function call found
        Ok(None)
    }

    /// Validate function call against definitions
    pub fn validate_function_call(&self, func_call: &FunctionCall) -> ApiResult<()> {
        // Check if function exists
        let _func_def = self
            .functions
            .iter()
            .find(|f| f.name == func_call.name)
            .ok_or_else(|| {
                ApiError::InvalidRequest(format!("Function '{}' not found", func_call.name))
            })?;

        // Parse arguments
        let args: JsonValue = serde_json::from_str(&func_call.arguments)
            .map_err(|e| ApiError::InvalidRequest(format!("Invalid function arguments: {}", e)))?;

        // Basic validation: check if it's an object
        if !args.is_object() {
            return Err(ApiError::InvalidRequest(
                "Function arguments must be a JSON object".to_string(),
            ));
        }

        // TODO: Validate against JSON schema in _func_def.parameters
        // For now, just check that required fields exist

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_function() -> FunctionDefinition {
        FunctionDefinition {
            name: "get_weather".to_string(),
            description: Some("Get the current weather in a location".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"]
                    }
                },
                "required": ["location"]
            }),
        }
    }

    #[test]
    fn test_function_definition() {
        let func = create_test_function();
        assert_eq!(func.name, "get_weather");
        assert!(func.description.is_some());
    }

    #[test]
    fn test_build_prompt() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "What's the weather in Boston?".to_string(),
            name: None,
            function_call: None,
        }];

        let prompt = builder.build_prompt(&messages);

        assert!(prompt.contains("get_weather"));
        assert!(prompt.contains("Available Functions"));
        assert!(prompt.contains("What's the weather in Boston?"));
    }

    #[test]
    fn test_build_schema() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);
        let schema = builder.build_function_call_schema();

        assert!(schema.is_object());
        assert_eq!(
            schema
                .get("properties")
                .unwrap()
                .get("name")
                .unwrap()
                .get("enum")
                .unwrap()[0],
            "get_weather"
        );
    }

    #[test]
    fn test_parse_function_call_valid() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let output = r#"{"name": "get_weather", "arguments": {"location": "Boston, MA", "unit": "celsius"}}"#;
        let result = builder.parse_function_call(output).unwrap();

        assert!(result.is_some());
        let func_call = result.unwrap();
        assert_eq!(func_call.name, "get_weather");
        assert!(func_call.arguments.contains("Boston"));
    }

    #[test]
    fn test_parse_function_call_with_text() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let output = r#"Let me check the weather for you. {"name": "get_weather", "arguments": {"location": "Boston, MA"}}"#;
        let result = builder.parse_function_call(output).unwrap();

        assert!(result.is_some());
    }

    #[test]
    fn test_parse_function_call_no_json() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let output = "The weather is sunny today.";
        let result = builder.parse_function_call(output).unwrap();

        assert!(result.is_none());
    }

    #[test]
    fn test_validate_function_call_valid() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let func_call = FunctionCall {
            name: "get_weather".to_string(),
            arguments: r#"{"location": "Boston, MA"}"#.to_string(),
        };

        assert!(builder.validate_function_call(&func_call).is_ok());
    }

    #[test]
    fn test_validate_function_call_unknown() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let func_call = FunctionCall {
            name: "unknown_function".to_string(),
            arguments: r#"{}"#.to_string(),
        };

        assert!(builder.validate_function_call(&func_call).is_err());
    }

    #[test]
    fn test_validate_function_call_invalid_args() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);

        let func_call = FunctionCall {
            name: "get_weather".to_string(),
            arguments: "not json".to_string(),
        };

        assert!(builder.validate_function_call(&func_call).is_err());
    }

    #[test]
    fn test_function_call_mode_default() {
        let mode = FunctionCallMode::default();
        assert_eq!(mode, FunctionCallMode::Auto);
    }
}
