//! Rullur API Server
//!
//! Standalone HTTP API server compatible with vLLM and SGLang.

// Global allocator configuration
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: jemallocator::Jemalloc = jemallocator::Jemalloc;

use clap::Parser;
use rullur_api::{
    server::{ApiServerConfig, SecurityConfig},
    ApiServer, BackendSelection, ModelConfig, ModelLoader,
};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Host to bind to
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Port to bind to
    #[arg(long, default_value_t = 8000)]
    port: u16,

    /// Model name
    #[arg(long, default_value = "rullur")]
    model: String,

    /// Path to tokenizer file
    #[arg(long, default_value = "tokenizer.json")]
    tokenizer: String,

    /// Disable CORS
    #[arg(long)]
    no_cors: bool,

    /// Log level (trace, debug, info, warn, error)
    #[arg(long, default_value = "info")]
    log_level: String,

    /// Backend to use (cpu, cuda, auto)
    #[arg(long, default_value = "auto")]
    backend: String,

    /// Path to model configuration file
    /// If provided, loads the model according to the config
    /// Otherwise, requires --allow-placeholder to run without a model
    #[arg(long, short = 'c')]
    config: Option<String>,

    /// Explicitly allow placeholder responses when no model config is provided
    #[arg(long)]
    allow_placeholder: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // Initialize tracing.
    //
    // Format toggle: set `RULLUR_LOG_FORMAT=json` to emit one JSON object per
    // line on stderr. This is the format the vast.ai bench runner ingests —
    // structured request events (`target=request`) are post-run-parseable
    // without regex hacks. Default stays pretty-print for local development.
    let log_level = args.log_level.parse().unwrap_or(tracing::Level::INFO);
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| format!("rullur_api={},tower_http=debug", log_level).into());
    let json_format = std::env::var("RULLUR_LOG_FORMAT")
        .map(|v| v.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if json_format {
        tracing_subscriber::registry()
            .with(env_filter)
            .with(
                tracing_subscriber::fmt::layer()
                    .json()
                    .with_current_span(true)
                    .with_span_list(false),
            )
            .init();
    } else {
        tracing_subscriber::registry()
            .with(env_filter)
            .with(tracing_subscriber::fmt::layer())
            .init();
    }

    // Log allocator info
    #[cfg(feature = "mimalloc")]
    tracing::info!("🚀 Using mimalloc allocator for improved performance");
    #[cfg(feature = "jemalloc")]
    tracing::info!("🚀 Using jemalloc allocator for improved performance");
    #[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
    tracing::debug!("Using system default allocator");

    // Check if config file is provided
    if let Some(config_path) = args.config {
        // Load model from configuration file
        tracing::info!("Loading model from config: {}", config_path);

        let model_config = ModelConfig::from_file(&config_path)?;

        // Create model loader
        let loader = ModelLoader::new(model_config.clone());

        // Load the model (this creates the engine with real inference)
        let engine = loader.load().await?;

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
        server.run().await?;
    } else {
        if !args.allow_placeholder {
            return Err("No model config provided. Use --config to load a model or pass --allow-placeholder for explicit dev mode.".into());
        }

        tracing::warn!("Running in explicit placeholder mode (no model loaded)");
        tracing::warn!("This mode is for development only and should not be used for production benchmarking or correctness validation");

        // Parse backend selection
        let backend = match args.backend.to_lowercase().as_str() {
            "cpu" => BackendSelection::Cpu,
            #[cfg(feature = "cuda")]
            "cuda" => BackendSelection::Cuda,
            #[cfg(feature = "metal")]
            "metal" => BackendSelection::Metal,
            "auto" => BackendSelection::Auto,
            _ => {
                eprintln!("Unknown backend '{}', using auto", args.backend);
                BackendSelection::Auto
            }
        };

        // Build configuration
        let config = ApiServerConfig {
            host: args.host,
            port: args.port,
            model_name: args.model,
            tokenizer_path: args.tokenizer,
            enable_cors: !args.no_cors,
            backend,
            allow_placeholder: true,
            security: SecurityConfig::new(),
        };

        // Create and run server in placeholder mode
        let server = ApiServer::new(config)?;
        server.run().await?;
    }

    Ok(())
}
