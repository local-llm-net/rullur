use reqwest::Url;
use std::time::Duration;

pub struct LiveApiConfig {
    pub base_url: Url,
    pub expect_model_loaded: Option<bool>,
}

impl LiveApiConfig {
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("RULLUR_BASE_URL").ok()?;
        let base_url = Url::parse(&raw).ok()?;
        let expect_model_loaded =
            std::env::var("RULLUR_EXPECT_MODEL_LOADED")
                .ok()
                .and_then(|value| match value.to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" => Some(true),
                    "0" | "false" | "no" => Some(false),
                    _ => None,
                });

        Some(Self {
            base_url,
            expect_model_loaded,
        })
    }

    pub fn endpoint(&self, path: &str) -> Url {
        self.base_url.join(path).expect("valid endpoint path")
    }
}

pub fn maybe_live_api_config() -> Option<LiveApiConfig> {
    let config = LiveApiConfig::from_env();
    if config.is_none() {
        eprintln!("Skipping live API compat test because RULLUR_BASE_URL is not set");
    }
    config
}

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("build reqwest client")
}

/// A parsed Server-Sent Event.
#[derive(Debug, Clone)]
pub struct SseEvent {
    /// The event type (from the `event:` field), if present.
    pub event: Option<String>,
    /// The concatenated data payload (from one or more `data:` lines).
    pub data: String,
}

/// Parse raw SSE text into a list of [`SseEvent`] values.
///
/// Handles the standard SSE wire format: each event ends at a blank line,
/// `data:` lines are concatenated with newlines, and `event:` lines set the
/// event type. Lines that are not `data:`, `event:`, or blank are ignored
/// (e.g. `id:`, `retry:`, comments).
pub fn parse_sse_events(raw: &str) -> Vec<SseEvent> {
    let mut events = Vec::new();
    let mut current_data_lines: Vec<String> = Vec::new();
    let mut current_event_type: Option<String> = None;

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("event:") {
            current_event_type = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            current_data_lines.push(rest.trim().to_string());
        } else if line.is_empty() {
            if !current_data_lines.is_empty() {
                events.push(SseEvent {
                    event: current_event_type.take(),
                    data: current_data_lines.join("\n"),
                });
                current_data_lines.clear();
            }
        }
    }

    if !current_data_lines.is_empty() {
        events.push(SseEvent {
            event: current_event_type,
            data: current_data_lines.join("\n"),
        });
    }

    events
}
