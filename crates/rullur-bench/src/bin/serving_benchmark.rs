//! rullur-bench CLI — serving benchmark runner.
//!
//! Usage:
//!   cargo run -p rullur-bench --features serving -- serving-benchmark \
//!       --base-url http://localhost:8000 --model rullur --output results.json
//!
//! Sends real HTTP streaming requests to a live rullur server, measures
//! TTFT/TPOT/throughput, and writes a JSON results file.

use std::path::PathBuf;

#[derive(Debug)]
struct CliArgs {
    base_url: String,
    model: String,
    output: Option<PathBuf>,
    prompts: usize,
    max_tokens: usize,
    warmup: usize,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || !args[1].starts_with("serving") {
        return Err(format!(
            "usage: {} serving-benchmark [--base-url URL] [--model NAME] [--output FILE] [--prompts N] [--max-tokens N] [--warmup N]",
            args.first().map(|s| s.as_str()).unwrap_or("rullur-bench")
        ));
    }

    let mut base_url = "http://localhost:8000".to_string();
    let mut model = "rullur".to_string();
    let mut output = None;
    let mut prompts = 10;
    let mut max_tokens = 128;
    let mut warmup = 2;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--base-url" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    base_url = v.clone();
                }
            }
            "--model" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    model = v.clone();
                }
            }
            "--output" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    output = Some(PathBuf::from(v));
                }
            }
            "--prompts" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse().ok()) {
                    prompts = n;
                }
            }
            "--max-tokens" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_tokens = n;
                }
            }
            "--warmup" => {
                i += 1;
                if let Some(n) = args.get(i).and_then(|s| s.parse().ok()) {
                    warmup = n;
                }
            }
            _ => {}
        }
        i += 1;
    }

    Ok(CliArgs {
        base_url,
        model,
        output,
        prompts,
        max_tokens,
        warmup,
    })
}

#[cfg(feature = "serving")]
fn run_serving_benchmark(args: &CliArgs) -> Result<(), Box<dyn std::error::Error>> {
    use rullur_bench::output_schema::{
        BenchmarkMetadata, HardwareLane, ScenarioConfig, ServingBenchmarkOutput,
        ServingBenchmarkRunner,
    };

    println!("rullur-bench: serving benchmark");
    println!("  base-url:     {}", args.base_url);
    println!("  model:        {}", args.model);
    println!("  prompts:      {}", args.prompts);
    println!("  max-tokens:   {}", args.max_tokens);
    println!("  warmup:       {}", args.warmup);
    if let Some(ref out) = args.output {
        println!("  output:       {}", out.display());
    }

    let runner = ServingBenchmarkRunner::new(args.base_url.clone())
        .with_warmup(args.warmup)
        .with_measured_requests(args.prompts);

    let rt = tokio::runtime::Runtime::new()?;

    // Check health
    let healthy = rt.block_on(async { runner.check_health().await })?;
    if !healthy {
        return Err("server is not healthy".into());
    }
    println!("server is healthy");

    let mut output = ServingBenchmarkOutput::new(BenchmarkMetadata {
        timestamp: chrono::Utc::now().to_rfc3339(),
        git_hash: std::env::var("GIT_SHA").unwrap_or_else(|_| "unknown".to_string()),
        git_branch: std::env::var("GIT_BRANCH").unwrap_or_else(|_| "unknown".to_string()),
        hardware_lane: HardwareLane::Custom("unknown".to_string()),
        gpu_device: std::env::var("GPU_DEVICE").unwrap_or_else(|_| "unknown".to_string()),
        cuda_driver_version: std::env::var("CUDA_DRIVER").unwrap_or_else(|_| "unknown".to_string()),
        model_name: args.model.clone(),
        rullur_version: env!("CARGO_PKG_VERSION").to_string(),
    });

    let start = std::time::Instant::now();

    for i in 0..args.prompts {
        let prompt = format!("Write a short story about topic number {}.", i + 1);
        let config = ScenarioConfig {
            scenario_name: format!("prompt_{}_{}out", i + 1, args.max_tokens),
            input_tokens: 0,
            output_tokens: args.max_tokens,
            concurrent_requests: 1,
            model: args.model.clone(),
            prompt: Some(prompt),
        };

        print!("  [{}/{}] prompting... ", i + 1, args.prompts);
        let result = rt.block_on(async { runner.run_scenario(&config).await });
        match result {
            Ok(scenario_result) => {
                println!(
                    "ttft_p50={:.1}ms tpot_p50={:.1}ms",
                    scenario_result.ttft.p50_ms, scenario_result.tpot.p50_ms
                );
                output.add_scenario(scenario_result);
            }
            Err(e) => {
                println!("ERROR: {}", e);
            }
        }
    }

    let elapsed = start.elapsed();

    println!("\n=== Summary ===");
    println!("  total time:  {:.2}s", elapsed.as_secs_f64());
    println!("  scenarios:   {}", output.scenarios.len());

    if let Some(ref out_path) = args.output {
        let json = output.to_json()?;
        std::fs::write(out_path, json)?;
        println!("  results written to: {}", out_path.display());
    }

    Ok(())
}

#[cfg(not(feature = "serving"))]
fn run_serving_benchmark(_args: &CliArgs) -> Result<(), Box<dyn std::error::Error>> {
    Err("serving benchmark requires the 'serving' feature. Build with: --features serving".into())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    };

    if let Err(e) = run_serving_benchmark(&args) {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
