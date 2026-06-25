//! Chat template system for formatting conversations
//!
//! Different models use different chat formats. This module provides
//! a unified interface for applying model-specific chat templates.
//!
//! Supported templates:
//! - LLaMA-2: `<s>[INST] <<SYS>>...`
//! - Mistral: `<s>[INST] ... [/INST]`
//! - Vicuna: `USER: ... ASSISTANT:`
//! - Alpaca: `### Instruction:... ### Response:`
//! - ChatML (GPT-4): `<|im_start|>system...`

use crate::errors::{ApiError, ApiResult};
use crate::models::ChatMessage;

/// Chat template type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateType {
    /// LLaMA-2 chat format
    Llama2,
    /// LLaMA-3/3.1 chat format
    Llama3,
    /// Mistral Instruct format
    Mistral,
    /// Vicuna format
    Vicuna,
    /// Alpaca format
    Alpaca,
    /// ChatML format (GPT-4)
    ChatML,
    /// Phi format
    Phi,
    /// Gemma format
    Gemma,
}

impl ChatTemplateType {
    /// Auto-detect template from model name
    pub fn from_model_name(name: &str) -> Option<Self> {
        let name_lower = name.to_lowercase();

        if name_lower.contains("llama-3")
            || name_lower.contains("llama3")
            || name_lower.contains("llama-3.1")
        {
            Some(Self::Llama3)
        } else if name_lower.contains("llama-2") || name_lower.contains("llama2") {
            Some(Self::Llama2)
        } else if name_lower.contains("mistral") {
            Some(Self::Mistral)
        } else if name_lower.contains("vicuna") {
            Some(Self::Vicuna)
        } else if name_lower.contains("alpaca") {
            Some(Self::Alpaca)
        } else if name_lower.contains("gpt-4") || name_lower.contains("chatml") {
            Some(Self::ChatML)
        } else if name_lower.contains("phi") {
            Some(Self::Phi)
        } else if name_lower.contains("gemma") {
            Some(Self::Gemma)
        } else if name_lower.contains("smollm") || name_lower.contains("huggingfacetb") {
            Some(Self::ChatML)
        } else if name_lower.contains("qwen") {
            // Qwen2 / Qwen2.5 / Qwen3 are ChatML models
            // (<|im_start|>...<|im_end|>). Without this arm the detector
            // returned None → the caller fell back to LLaMA-2 format
            // ([INST]...[/INST]), which is out-of-distribution for Qwen →
            // degenerate output on chat-formatted requests. See
            // docs/findings/QWEN_SERVING_BLOCKERS.md (#4).
            Some(Self::ChatML)
        } else {
            None
        }
    }
}

/// Chat template for formatting conversations
pub struct ChatTemplate {
    /// Template type
    template_type: ChatTemplateType,

    /// Beginning of sequence token
    bos_token: String,

    /// End of sequence token
    eos_token: String,

    /// Custom system prompt (optional)
    custom_system: Option<String>,
}

impl ChatTemplate {
    /// Create a new chat template
    pub fn new(template_type: ChatTemplateType) -> Self {
        let (bos_token, eos_token) = match template_type {
            ChatTemplateType::Llama2 => ("<s>".to_string(), "</s>".to_string()),
            ChatTemplateType::Llama3 => ("<|begin_of_text|>".to_string(), "<|eot_id|>".to_string()),
            ChatTemplateType::Mistral => ("<s>".to_string(), "</s>".to_string()),
            ChatTemplateType::Vicuna => ("".to_string(), "</s>".to_string()),
            ChatTemplateType::Alpaca => ("".to_string(), "".to_string()),
            ChatTemplateType::ChatML => ("".to_string(), "".to_string()),
            ChatTemplateType::Phi => ("<s>".to_string(), "</s>".to_string()),
            ChatTemplateType::Gemma => ("<bos>".to_string(), "<eos>".to_string()),
        };

        Self {
            template_type,
            bos_token,
            eos_token,
            custom_system: None,
        }
    }

    /// Create LLaMA-2 chat template
    pub fn llama2() -> Self {
        Self::new(ChatTemplateType::Llama2)
    }

    /// Create LLaMA-3/3.1 chat template
    pub fn llama3() -> Self {
        Self::new(ChatTemplateType::Llama3)
    }

    /// Create Mistral chat template
    pub fn mistral() -> Self {
        Self::new(ChatTemplateType::Mistral)
    }

    /// Create Vicuna chat template
    pub fn vicuna() -> Self {
        Self::new(ChatTemplateType::Vicuna)
    }

    /// Create Alpaca chat template
    pub fn alpaca() -> Self {
        Self::new(ChatTemplateType::Alpaca)
    }

    /// Create ChatML template (GPT-4 style)
    pub fn chatml() -> Self {
        Self::new(ChatTemplateType::ChatML)
    }

    /// Create Phi template
    pub fn phi() -> Self {
        Self::new(ChatTemplateType::Phi)
    }

    /// Create Gemma template
    pub fn gemma() -> Self {
        Self::new(ChatTemplateType::Gemma)
    }

    /// Set custom system prompt
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.custom_system = Some(system.into());
        self
    }

    /// Auto-detect template from model name
    pub fn from_model(name: &str) -> ApiResult<Self> {
        ChatTemplateType::from_model_name(name)
            .map(Self::new)
            .ok_or_else(|| ApiError::InvalidModel(format!(
                "Could not auto-detect chat template for model: {}. Please specify template explicitly.",
                name
            )))
    }

    /// Apply template to messages
    pub fn apply(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        if messages.is_empty() {
            return Err(ApiError::InvalidRequest(
                "Messages cannot be empty".to_string(),
            ));
        }

        match self.template_type {
            ChatTemplateType::Llama2 => self.apply_llama2(messages),
            ChatTemplateType::Llama3 => self.apply_llama3(messages),
            ChatTemplateType::Mistral => self.apply_mistral(messages),
            ChatTemplateType::Vicuna => self.apply_vicuna(messages),
            ChatTemplateType::Alpaca => self.apply_alpaca(messages),
            ChatTemplateType::ChatML => self.apply_chatml(messages),
            ChatTemplateType::Phi => self.apply_phi(messages),
            ChatTemplateType::Gemma => self.apply_gemma(messages),
        }
    }

    /// LLaMA-2 template: <s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST] {assistant}</s>
    fn apply_llama2(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        // Check for system message
        let (system_msg, chat_messages) = if !messages.is_empty() && messages[0].role == "system" {
            (Some(&messages[0]), &messages[1..])
        } else {
            (None, messages)
        };

        let system_content = system_msg
            .map(|m| m.content.as_str())
            .or(self.custom_system.as_deref());

        // Process conversation turns
        let mut first_turn = true;
        for i in (0..chat_messages.len()).step_by(2) {
            // User message
            if i >= chat_messages.len() {
                break;
            }

            if chat_messages[i].role != "user" {
                return Err(ApiError::InvalidRequest(format!(
                    "Expected 'user' role at index {}, got '{}'",
                    i, chat_messages[i].role
                )));
            }

            prompt.push_str(&self.bos_token);
            prompt.push_str("[INST] ");

            // Add system message on first turn
            if first_turn {
                if let Some(sys) = system_content {
                    prompt.push_str("<<SYS>>\n");
                    prompt.push_str(sys);
                    prompt.push_str("\n<</SYS>>\n\n");
                }
                first_turn = false;
            }

            prompt.push_str(&chat_messages[i].content);
            prompt.push_str(" [/INST]");

            // Assistant message (if present)
            if i + 1 < chat_messages.len() {
                if chat_messages[i + 1].role != "assistant" {
                    return Err(ApiError::InvalidRequest(format!(
                        "Expected 'assistant' role at index {}, got '{}'",
                        i + 1,
                        chat_messages[i + 1].role
                    )));
                }

                prompt.push(' ');
                prompt.push_str(&chat_messages[i + 1].content);
                prompt.push_str(&self.eos_token);
            }
        }

        Ok(prompt)
    }

    /// LLaMA-3/3.1 template: <|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
    fn apply_llama3(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();
        prompt.push_str("<|begin_of_text|>");

        for msg in messages {
            prompt.push_str("<|start_header_id|>");
            prompt.push_str(&msg.role);
            prompt.push_str("<|end_header_id|>\n\n");
            prompt.push_str(&msg.content);
            prompt.push_str("<|eot_id|>");
        }

        // If last message is from user, add assistant header
        if !messages.is_empty() && messages.last().unwrap().role != "assistant" {
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }

        Ok(prompt)
    }

    /// Mistral template: <s>[INST] {user} [/INST] {assistant}</s>
    fn apply_mistral(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        // Skip system message if present (Mistral doesn't have explicit system format)
        let chat_messages = if !messages.is_empty() && messages[0].role == "system" {
            &messages[1..]
        } else {
            messages
        };

        // Process conversation turns
        for i in (0..chat_messages.len()).step_by(2) {
            if i >= chat_messages.len() {
                break;
            }

            if chat_messages[i].role != "user" {
                return Err(ApiError::InvalidRequest(format!(
                    "Expected 'user' role at index {}, got '{}'",
                    i, chat_messages[i].role
                )));
            }

            prompt.push_str(&self.bos_token);
            prompt.push_str("[INST] ");
            prompt.push_str(&chat_messages[i].content);
            prompt.push_str(" [/INST]");

            // Assistant message (if present)
            if i + 1 < chat_messages.len() {
                if chat_messages[i + 1].role != "assistant" {
                    return Err(ApiError::InvalidRequest(format!(
                        "Expected 'assistant' role at index {}, got '{}'",
                        i + 1,
                        chat_messages[i + 1].role
                    )));
                }

                prompt.push(' ');
                prompt.push_str(&chat_messages[i + 1].content);
                prompt.push_str(&self.eos_token);
            }
        }

        Ok(prompt)
    }

    /// Vicuna template: USER: {user}\nASSISTANT: {assistant}</s>
    fn apply_vicuna(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        // Add system message if present
        if !messages.is_empty() && messages[0].role == "system" {
            prompt.push_str(&messages[0].content);
            prompt.push_str("\n\n");
        }

        let chat_messages = if !messages.is_empty() && messages[0].role == "system" {
            &messages[1..]
        } else {
            messages
        };

        // Process conversation
        for msg in chat_messages {
            match msg.role.as_str() {
                "user" => {
                    prompt.push_str("USER: ");
                    prompt.push_str(&msg.content);
                    prompt.push('\n');
                }
                "assistant" => {
                    prompt.push_str("ASSISTANT: ");
                    prompt.push_str(&msg.content);
                    prompt.push_str(&self.eos_token);
                    prompt.push('\n');
                }
                _ => {
                    return Err(ApiError::InvalidRequest(format!(
                        "Invalid role for Vicuna: {}",
                        msg.role
                    )));
                }
            }
        }

        // If last message is from user, add "ASSISTANT: " prompt
        if !chat_messages.is_empty() && chat_messages.last().unwrap().role == "user" {
            prompt.push_str("ASSISTANT:");
        }

        Ok(prompt)
    }

    /// Alpaca template: ### Instruction:\n{user}\n\n### Response:\n{assistant}
    fn apply_alpaca(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        // Add system message if present
        if !messages.is_empty() && messages[0].role == "system" {
            prompt.push_str(&messages[0].content);
            prompt.push_str("\n\n");
        }

        let chat_messages = if !messages.is_empty() && messages[0].role == "system" {
            &messages[1..]
        } else {
            messages
        };

        // Process conversation turns
        for i in (0..chat_messages.len()).step_by(2) {
            if i >= chat_messages.len() {
                break;
            }

            if chat_messages[i].role != "user" {
                return Err(ApiError::InvalidRequest(format!(
                    "Expected 'user' role at index {}, got '{}'",
                    i, chat_messages[i].role
                )));
            }

            prompt.push_str("### Instruction:\n");
            prompt.push_str(&chat_messages[i].content);
            prompt.push_str("\n\n### Response:\n");

            // Assistant message (if present)
            if i + 1 < chat_messages.len() {
                if chat_messages[i + 1].role != "assistant" {
                    return Err(ApiError::InvalidRequest(format!(
                        "Expected 'assistant' role at index {}, got '{}'",
                        i + 1,
                        chat_messages[i + 1].role
                    )));
                }

                prompt.push_str(&chat_messages[i + 1].content);
                prompt.push_str("\n\n");
            }
        }

        Ok(prompt)
    }

    /// ChatML template: <|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>
    fn apply_chatml(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        for msg in messages {
            prompt.push_str("<|im_start|>");
            prompt.push_str(&msg.role);
            prompt.push('\n');
            prompt.push_str(&msg.content);
            prompt.push_str("<|im_end|>\n");
        }

        // If last message is not from assistant, add assistant start
        if !messages.is_empty() && messages.last().unwrap().role != "assistant" {
            prompt.push_str("<|im_start|>assistant\n");
        }

        Ok(prompt)
    }

    /// Phi template (similar to ChatML)
    fn apply_phi(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        self.apply_chatml(messages)
    }

    /// Gemma template
    fn apply_gemma(&self, messages: &[ChatMessage]) -> ApiResult<String> {
        let mut prompt = String::new();

        for msg in messages {
            prompt.push_str(&self.bos_token);
            match msg.role.as_str() {
                "user" => prompt.push_str("<start_of_turn>user\n"),
                "assistant" => prompt.push_str("<start_of_turn>model\n"),
                "system" => prompt.push_str("<start_of_turn>system\n"),
                _ => {
                    return Err(ApiError::InvalidRequest(format!(
                        "Invalid role: {}",
                        msg.role
                    )))
                }
            }
            prompt.push_str(&msg.content);
            prompt.push_str("<end_of_turn>\n");
        }

        // If last message is from user, add model turn
        if !messages.is_empty() && messages.last().unwrap().role == "user" {
            prompt.push_str(&self.bos_token);
            prompt.push_str("<start_of_turn>model\n");
        }

        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama2_simple() {
        let template = ChatTemplate::llama2();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
            name: None,
            function_call: None,
        }];

        let result = template.apply(&messages).unwrap();
        assert_eq!(result, "<s>[INST] Hello! [/INST]");
    }

    #[test]
    fn test_llama2_with_response() {
        let template = ChatTemplate::llama2();
        let messages = vec![
            ChatMessage {
                role: "user".to_string(),
                content: "Hello!".to_string(),
                name: None,
                function_call: None,
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: "Hi there!".to_string(),
                name: None,
                function_call: None,
            },
        ];

        let result = template.apply(&messages).unwrap();
        assert_eq!(result, "<s>[INST] Hello! [/INST] Hi there!</s>");
    }

    #[test]
    fn test_llama2_with_system() {
        let template = ChatTemplate::llama2();
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are a helpful assistant.".to_string(),
                name: None,
                function_call: None,
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hello!".to_string(),
                name: None,
                function_call: None,
            },
        ];

        let result = template.apply(&messages).unwrap();
        assert_eq!(
            result,
            "<s>[INST] <<SYS>>\nYou are a helpful assistant.\n<</SYS>>\n\nHello! [/INST]"
        );
    }

    #[test]
    fn test_mistral_simple() {
        let template = ChatTemplate::mistral();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "What is AI?".to_string(),
            name: None,
            function_call: None,
        }];

        let result = template.apply(&messages).unwrap();
        assert_eq!(result, "<s>[INST] What is AI? [/INST]");
    }

    #[test]
    fn test_vicuna_simple() {
        let template = ChatTemplate::vicuna();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
            name: None,
            function_call: None,
        }];

        let result = template.apply(&messages).unwrap();
        assert_eq!(result, "USER: Hello!\nASSISTANT:");
    }

    #[test]
    fn test_chatml_simple() {
        let template = ChatTemplate::chatml();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello!".to_string(),
            name: None,
            function_call: None,
        }];

        let result = template.apply(&messages).unwrap();
        assert_eq!(
            result,
            "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn test_auto_detect_llama2() {
        let template = ChatTemplate::from_model("llama-2-7b-chat").unwrap();
        assert_eq!(template.template_type, ChatTemplateType::Llama2);
    }

    #[test]
    fn test_auto_detect_mistral() {
        let template = ChatTemplate::from_model("mistral-7b-instruct").unwrap();
        assert_eq!(template.template_type, ChatTemplateType::Mistral);
    }

    #[test]
    fn test_auto_detect_qwen_is_chatml() {
        // Qwen2/2.5/3 are ChatML models. Before the `qwen` arm, from_model
        // returned None for these names → the caller fell back to LLaMA-2
        // format → degenerate chat output. See QWEN_SERVING_BLOCKERS.md #4.
        for name in ["Qwen2.5-0.5B", "Qwen/Qwen2.5-7B-Instruct", "qwen3-4b"] {
            let template = ChatTemplate::from_model(name).unwrap();
            assert_eq!(
                template.template_type,
                ChatTemplateType::ChatML,
                "expected ChatML for {name}"
            );
        }
    }
}
