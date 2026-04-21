# Metrics Requirements

**Date:** 2026-04-20
**Scope:** Single-node CUDA production slice

## Required Server Metrics

These metrics must be exposed by the serving infrastructure for production monitoring.

### Request Latency Metrics

| Metric | Unit | Percentiles | Description |
|--------|------|-------------|-------------|
| `ttft` | ms | p50, p95, p99 | Time to first token (prefill latency) |
| `tpot` | ms | p50, p95, p99 | Time per output token (decode latency) |
| `e2e_latency` | ms | p50, p95, p99 | End-to-end request latency |

### Throughput Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| `requests_per_second` | req/s | Completed requests per second |
| `input_tokens_per_second` | tok/s | Input tokens processed per second |
| `output_tokens_per_second` | tok/s | Output tokens generated per second |

### Resource Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| `gpu_memory_used_mb` | MB | GPU memory currently allocated |
| `gpu_memory_total_mb` | MB | Total GPU memory available |
| `gpu_utilization_pct` | % | GPU compute utilization |
| `cpu_memory_used_mb` | MB | CPU memory used by server process |

### Error Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| `error_rate` | 0.0-1.0 | Fraction of failed requests |
| `request_timeout_count` | count | Requests that timed out |
| `internal_error_count` | count | Internal server errors |

### Cache Metrics

| Metric | Unit | Description |
|--------|------|-------------|
| `prefix_cache_hit_ratio` | 0.0-1.0 | KV cache prefix hit ratio |
| `kv_cache_blocks_used` | count | KV cache blocks in use |
| `kv_cache_blocks_total` | count | Total KV cache blocks allocated |

## Health and Readiness Probes

### Liveness Probe: `/health`

Returns 200 if the server process is running.

```json
{"status": "ok", "version": "0.1.0", "model_loaded": true}
```

### Readiness Probe: `/health/ready`

Returns 200 only if the server can serve requests (model loaded, CUDA available, no critical errors).

```json
{"ready": true, "backend": "cuda", "model": "TinyLlama-1.1B-Chat-v1.0", "gpu_memory_available_mb": 65536}
```

## Benchmark Output Requirements

Every benchmark run must produce a JSON file conforming to the `ServingBenchmarkOutput` schema (defined in `rullur-bench/src/output_schema.rs`) with:

- All required metadata fields (timestamp, git hash, hardware lane, GPU device, model name)
- Per-scenario results with all required metrics
- Both hardware lanes must have stored baselines

## Prometheus Integration

Metrics should be exportable in Prometheus text format via a `/metrics` endpoint.

**Recommended labels:**
- `model` — model name
- `hardware_lane` — datacenter or prosumer
- `backend` — cuda, cpu, etc.

**Example:**
```
rullur_ttft_ms{model="TinyLlama-1.1B-Chat",quantile="0.5"} 50.0
rullur_ttft_ms{model="TinyLlama-1.1B-Chat",quantile="0.99"} 100.0
rullur_output_tokens_per_second{model="TinyLlama-1.1B-Chat"} 57.6
rullur_gpu_memory_used_mb{model="TinyLlama-1.1B-Chat"} 2048.0
rullur_error_rate{model="TinyLlama-1.1B-Chat"} 0.0
```

## Observability Integration Points

1. **Structured logging** — JSON log lines with request_id, model, backend, latency
2. **Request tracing** — Unique request_id propagated through the serving path
3. **Fallback counting** — CUDA backend logs fallback counts per micro-op type
4. **Memory tracking** — Periodic memory usage snapshots for leak detection