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
        let expect_model_loaded = std::env::var("RULLUR_EXPECT_MODEL_LOADED")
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
        eprintln!(
            "Skipping live API compat test because RULLUR_BASE_URL is not set"
        );
    }
    config
}

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("build reqwest client")
}
