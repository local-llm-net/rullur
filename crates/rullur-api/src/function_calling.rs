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
#[derive(Debug, Clone, PartialEq, Default)]
pub enum FunctionCallMode {
    /// Automatically decide whether to call a function
    #[default]
    Auto,

    /// Don't call any functions
    None,

    /// Force a specific function call
    Specific { name: String },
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
        let func_def = self
            .functions
            .iter()
            .find(|f| f.name == func_call.name)
            .ok_or_else(|| {
                ApiError::InvalidRequest(format!("Function '{}' not found", func_call.name))
            })?;

        let args: JsonValue = serde_json::from_str(&func_call.arguments)
            .map_err(|e| ApiError::InvalidRequest(format!("Invalid function arguments: {}", e)))?;

        if !args.is_object() {
            return Err(ApiError::InvalidRequest(
                "Function arguments must be a JSON object".to_string(),
            ));
        }

        validate_against_schema(&args, &func_def.parameters, &func_def.name)
    }
}

/// Validate a JSON value against the OpenAI function-calling subset of JSON Schema.
///
/// Supported keywords: `type` (object/string/number/integer/boolean/array/null),
/// `properties`, `required`, `enum`, `items`. Unknown keywords are ignored so
/// schema authors can use descriptions and other metadata freely.
fn validate_against_schema(value: &JsonValue, schema: &JsonValue, path: &str) -> ApiResult<()> {
    // `type` keyword
    if let Some(expected_ty) = schema.get("type").and_then(|t| t.as_str()) {
        let ok = match expected_ty {
            "object" => value.is_object(),
            "string" => value.is_string(),
            "number" => value.is_number(),
            "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
            "boolean" => value.is_boolean(),
            "array" => value.is_array(),
            "null" => value.is_null(),
            // Unknown type strings are not enforced; OpenAI schemas in the wild
            // are loose, and rejecting here would block valid callers.
            _ => true,
        };
        if !ok {
            return Err(ApiError::InvalidRequest(format!(
                "Function '{}': field has wrong type (expected {})",
                path, expected_ty
            )));
        }
    }

    // `enum` keyword — value must match one of the listed values.
    if let Some(allowed) = schema.get("enum").and_then(|e| e.as_array()) {
        if !allowed.iter().any(|allowed_v| allowed_v == value) {
            return Err(ApiError::InvalidRequest(format!(
                "Function '{}': value {} is not in allowed enum",
                path, value
            )));
        }
    }

    // Recurse into object properties.
    if let Some(obj) = value.as_object() {
        if let Some(required) = schema.get("required").and_then(|r| r.as_array()) {
            for req in required {
                if let Some(name) = req.as_str() {
                    if !obj.contains_key(name) {
                        return Err(ApiError::InvalidRequest(format!(
                            "Function '{}': missing required field '{}'",
                            path, name
                        )));
                    }
                }
            }
        }
        if let Some(props) = schema.get("properties").and_then(|p| p.as_object()) {
            for (key, sub_value) in obj {
                if let Some(sub_schema) = props.get(key) {
                    let sub_path = format!("{}.{}", path, key);
                    validate_against_schema(sub_value, sub_schema, &sub_path)?;
                }
                // Unknown properties pass — OpenAI tool calls often include
                // extra fields, and additionalProperties=false isn't enforced
                // by most clients.
            }
        }
    }

    // Recurse into array items.
    if let (Some(arr), Some(item_schema)) = (value.as_array(), schema.get("items")) {
        for (i, item) in arr.iter().enumerate() {
            let sub_path = format!("{}[{}]", path, i);
            validate_against_schema(item, item_schema, &sub_path)?;
        }
    }

    Ok(())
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

    #[test]
    fn test_validate_function_call_missing_required_field() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);
        let func_call = FunctionCall {
            name: "get_weather".to_string(),
            // `location` is required by the schema
            arguments: r#"{"unit": "celsius"}"#.to_string(),
        };
        let err = builder.validate_function_call(&func_call).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("missing required field 'location'"),
            "unexpected error: {}",
            msg
        );
    }

    #[test]
    fn test_validate_function_call_wrong_type() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);
        let func_call = FunctionCall {
            name: "get_weather".to_string(),
            // `location` should be string, not number
            arguments: r#"{"location": 42}"#.to_string(),
        };
        let err = builder.validate_function_call(&func_call).unwrap_err();
        let msg = format!("{}", err);
        assert!(msg.contains("wrong type"), "unexpected error: {}", msg);
    }

    #[test]
    fn test_validate_function_call_enum_violation() {
        let builder = FunctionPromptBuilder::new(vec![create_test_function()]);
        let func_call = FunctionCall {
            name: "get_weather".to_string(),
            // `unit` enum allows only "celsius" or "fahrenheit"
            arguments: r#"{"location": "Boston", "unit": "kelvin"}"#.to_string(),
        };
        let err = builder.validate_function_call(&func_call).unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("not in allowed enum"),
            "unexpected error: {}",
            msg
        );
    }

    #[test]
    fn test_validate_function_call_array_items() {
        let func = FunctionDefinition {
            name: "set_tags".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "tags": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["tags"]
            }),
        };
        let builder = FunctionPromptBuilder::new(vec![func]);

        let good = FunctionCall {
            name: "set_tags".to_string(),
            arguments: r#"{"tags": ["red", "blue"]}"#.to_string(),
        };
        assert!(builder.validate_function_call(&good).is_ok());

        let bad = FunctionCall {
            name: "set_tags".to_string(),
            // tags[1] should be a string, not a number
            arguments: r#"{"tags": ["red", 7]}"#.to_string(),
        };
        let err = builder.validate_function_call(&bad).unwrap_err();
        let msg = format!("{}", err);
        assert!(msg.contains("wrong type"), "unexpected error: {}", msg);
    }
}
