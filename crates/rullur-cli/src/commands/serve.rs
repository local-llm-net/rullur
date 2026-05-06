//! Serve command - Start the HTTP API server
//!
//! Reuses the rullur-api crate to provide an OpenAI/vLLM compatible HTTP API.

use rullur_api::{
    server::{ApiServerConfig, SecurityConfig},
    ApiServer, BackendSelection, ModelConfig, ModelLoader,
};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

/// Run the serve command
#[allow(clippy::too_many_arguments)]
pub fn run(
    host: String,
    port: u16,
    backend: String,
    config: Option<String>,
    log_level: String,
    model: String,
    no_cors: bool,
    allow_placeholder: bool,
) -> anyhow::Result<()> {
    // Build a tokio runtime for the server
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        run_server(
            host,
            port,
            backend,
            config,
            log_level,
            model,
            no_cors,
            allow_placeholder,
        )
        .await
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_server(
    host: String,
    port: u16,
    backend: String,
    config: Option<String>,
    log_level: String,
    model: String,
    no_cors: bool,
    allow_placeholder: bool,
) -> anyhow::Result<()> {
    // Initialize tracing
    let log_level_filter = log_level.parse().unwrap_or(tracing::Level::INFO);
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                format!("rullur_api={},tower_http=debug", log_level_filter).into()
            }),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    // Check if config file is provided
    if let Some(config_path) = config {
        // Load model from configuration file
        tracing::info!("Loading model from config: {}", config_path);

        let model_config = ModelConfig::from_file(&config_path)
            .map_err(|e| anyhow::anyhow!("Failed to load config: {}", e))?;

        // Create model loader
        let loader = ModelLoader::new(model_config.clone());

        // Load the model
        let engine = loader
            .load()
            .await
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;

        // Build server config from model config
        let server_config = ApiServerConfig {
            host: model_config.server.host.clone(),
            port: model_config.server.port,
            model_name: model_config.model.name.clone(),
            tokenizer_path: model_config.tokenizer.path.clone(),
            enable_cors: model_config.server.enable_cors,
            backend: model_config.parse_backend(),
            allow_placeholder: false,
            security: SecurityConfig::new(),
        };

        // Create server with loaded engine
        let server = ApiServer::with_engine(server_config, engine);
        server
            .run()
            .await
            .map_err(|e| anyhow::anyhow!("Server error: {}", e))?;
    } else {
        if !allow_placeholder {
            return Err(anyhow::anyhow!(
                "No model config provided. Use --config to load a model or pass --allow-placeholder for explicit dev mode."
            ));
        }

        tracing::warn!("Running in explicit placeholder mode (no model loaded)");
        tracing::warn!("This mode is for development only and should not be used for production benchmarking or correctness validation");

        // Parse backend selection
        let backend_selection = match backend.to_lowercase().as_str() {
            "cpu" => BackendSelection::Cpu,
            #[cfg(feature = "cuda")]
            "cuda" => BackendSelection::Cuda,
            #[cfg(feature = "metal")]
            "metal" => BackendSelection::Metal,
            "auto" => BackendSelection::Auto,
            _ => {
                tracing::warn!("Unknown backend '{}', using auto", backend);
                BackendSelection::Auto
            }
        };

        // Build configuration
        let server_config = ApiServerConfig {
            host,
            port,
            model_name: model,
            tokenizer_path: "tokenizer.json".to_string(),
            enable_cors: !no_cors,
            backend: backend_selection,
            allow_placeholder: true,
            security: SecurityConfig::new(),
        };

        // Create and run server in placeholder mode
        let server = ApiServer::new(server_config)
            .map_err(|e| anyhow::anyhow!("Failed to create server: {}", e))?;
        server
            .run()
            .await
            .map_err(|e| anyhow::anyhow!("Server error: {}", e))?;
    }

    Ok(())
}
