# Monitoring

Set up health checks, metrics, and observability for Rullur deployments.

## Health Checks

### /health Endpoint

Basic health check endpoint:

```bash
curl http://localhost:8000/health
```

Response:
```json
{"status": "ok"}
```

### Health Check Configuration

**Docker:**

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD curl -f http://localhost:8000/health || exit 1
```

**Docker Compose:**

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 60s
```

**Kubernetes:**

```yaml
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 120
  periodSeconds: 30

readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 60
  periodSeconds: 10
```

---

## Metrics

### /metrics Endpoint

```bash
curl http://localhost:8000/metrics
```

Response:
```json
{
  "num_requests_running": 2,
  "num_requests_waiting": 5,
  "num_requests_completed": 1234,
  "num_requests_failed": 12,
  "avg_generation_time": 0.543,
  "avg_tokens_per_second": 45.2,
  "gpu_cache_usage": 0.75
}
```

### Key Metrics

| Metric | Description | Good Range |
|--------|-------------|------------|
| `num_requests_running` | Active requests | < max_batch_size |
| `num_requests_waiting` | Queued requests | < 100 |
| `num_requests_completed` | Total completed | Increasing |
| `num_requests_failed` | Total failed | < 1% of total |
| `avg_generation_time` | Avg latency (s) | < 5s |
| `avg_tokens_per_second` | Throughput | > 30 tok/s |
| `gpu_cache_usage` | KV cache usage | < 0.9 |

---

## Prometheus Integration

### prometheus.yml

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'rullur'
    static_configs:
      - targets: ['rullur:8000']
    metrics_path: '/metrics'
    scrape_interval: 10s
```

### Kubernetes ServiceMonitor

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: rullur
  labels:
    app: rullur
spec:
  selector:
    matchLabels:
      app: rullur
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
```

---

## Grafana Dashboards

### Sample Dashboard JSON

```json
{
  "title": "Rullur Inference",
  "panels": [
    {
      "title": "Requests per Second",
      "type": "graph",
      "targets": [
        {
          "expr": "rate(rullur_requests_total[1m])"
        }
      ]
    },
    {
      "title": "Average Latency",
      "type": "gauge",
      "targets": [
        {
          "expr": "rullur_avg_generation_time"
        }
      ]
    },
    {
      "title": "Tokens per Second",
      "type": "graph",
      "targets": [
        {
          "expr": "rullur_tokens_per_second"
        }
      ]
    },
    {
      "title": "GPU Cache Usage",
      "type": "gauge",
      "targets": [
        {
          "expr": "rullur_gpu_cache_usage"
        }
      ]
    },
    {
      "title": "Queue Length",
      "type": "graph",
      "targets": [
        {
          "expr": "rullur_requests_waiting"
        }
      ]
    }
  ]
}
```

### Key Panels

1. **Request Rate** - Requests per second over time
2. **Latency Distribution** - P50, P95, P99 latencies
3. **Throughput** - Tokens generated per second
4. **Error Rate** - Failed requests percentage
5. **GPU Utilization** - GPU memory and compute usage
6. **Queue Depth** - Waiting requests count

---

## Alerting

### Alert Rules (Prometheus)

```yaml
groups:
  - name: rullur
    rules:
      - alert: RullurHighLatency
        expr: rullur_avg_generation_time > 5
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High inference latency"
          description: "Average generation time is {{ $value }}s"

      - alert: RullurHighErrorRate
        expr: rate(rullur_requests_failed[5m]) / rate(rullur_requests_total[5m]) > 0.05
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "High error rate"
          description: "Error rate is {{ $value | humanizePercentage }}"

      - alert: RullurHighQueueDepth
        expr: rullur_requests_waiting > 100
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High queue depth"
          description: "{{ $value }} requests waiting"

      - alert: RullurGPUCacheNearFull
        expr: rullur_gpu_cache_usage > 0.9
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "GPU cache nearly full"
          description: "Cache usage is {{ $value | humanizePercentage }}"

      - alert: RullurDown
        expr: up{job="rullur"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Rullur instance down"
          description: "Rullur instance {{ $labels.instance }} is down"
```

### PagerDuty/Slack Integration

```yaml
alertmanager:
  config:
    route:
      receiver: 'slack-notifications'
      group_by: ['alertname']
      group_wait: 30s
      group_interval: 5m
      repeat_interval: 4h
    receivers:
      - name: 'slack-notifications'
        slack_configs:
          - api_url: 'https://hooks.slack.com/services/...'
            channel: '#alerts'
            title: '{{ .GroupLabels.alertname }}'
            text: '{{ .Annotations.description }}'
```

---

## Logging

### Log Levels

```toml
[server]
log_level = "info"  # error, warn, info, debug, trace
```

| Level | Use Case |
|-------|----------|
| `error` | Production (minimal) |
| `warn` | Production (standard) |
| `info` | Production (verbose) |
| `debug` | Development/troubleshooting |
| `trace` | Deep debugging |

### Structured Logging

Log format:
```
2024-01-15T10:30:00.123Z INFO  rullur_api::server: Request completed request_id="abc123" latency_ms=245 tokens=50
```

### Log Aggregation

**Fluentd (Kubernetes):**

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: fluentd-config
data:
  fluent.conf: |
    <source>
      @type tail
      path /var/log/containers/rullur*.log
      pos_file /var/log/fluentd-containers.log.pos
      tag rullur.*
      <parse>
        @type json
      </parse>
    </source>

    <match rullur.**>
      @type elasticsearch
      host elasticsearch
      port 9200
      index_name rullur
    </match>
```

**Docker Logging Driver:**

```yaml
services:
  rullur:
    logging:
      driver: json-file
      options:
        max-size: "100m"
        max-file: "5"
```

---

## GPU Monitoring

### NVIDIA GPU Metrics

```bash
# Check GPU status
nvidia-smi

# Continuous monitoring
nvidia-smi -l 1
```

### DCGM Exporter (Kubernetes)

```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: dcgm-exporter
spec:
  selector:
    matchLabels:
      app: dcgm-exporter
  template:
    spec:
      containers:
        - name: dcgm-exporter
          image: nvidia/dcgm-exporter:latest
          ports:
            - containerPort: 9400
```

### GPU Metrics

| Metric | Description |
|--------|-------------|
| `DCGM_FI_DEV_GPU_UTIL` | GPU utilization % |
| `DCGM_FI_DEV_MEM_COPY_UTIL` | Memory bandwidth % |
| `DCGM_FI_DEV_FB_USED` | Frame buffer used |
| `DCGM_FI_DEV_FB_FREE` | Frame buffer free |
| `DCGM_FI_DEV_GPU_TEMP` | GPU temperature |

---

## Distributed Tracing

### OpenTelemetry Setup

```yaml
# otel-collector-config.yaml
receivers:
  otlp:
    protocols:
      grpc:
      http:

exporters:
  jaeger:
    endpoint: jaeger:14250
    tls:
      insecure: true

service:
  pipelines:
    traces:
      receivers: [otlp]
      exporters: [jaeger]
```

### Trace Visualization

Use Jaeger, Zipkin, or similar:

```bash
# Start Jaeger
docker run -d --name jaeger \
  -p 16686:16686 \
  -p 14250:14250 \
  jaegertracing/all-in-one:latest
```

Access UI at `http://localhost:16686`

---

## Uptime Monitoring

### External Health Checks

**Using curl:**

```bash
#!/bin/bash
# health_check.sh
response=$(curl -s -o /dev/null -w "%{http_code}" http://rullur:8000/health)
if [ "$response" != "200" ]; then
  echo "Health check failed: $response"
  exit 1
fi
```

**Using Uptime Robot, Pingdom, etc.:**

- URL: `https://your-domain.com/health`
- Check interval: 1 minute
- Alert on: HTTP status != 200

### Synthetic Tests

```python
# synthetic_test.py
import requests
import time

def test_completion():
    start = time.time()
    response = requests.post(
        "http://rullur:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": "Hello",
            "max_tokens": 10
        },
        timeout=30
    )
    latency = time.time() - start

    assert response.status_code == 200
    assert latency < 5.0
    print(f"Test passed: {latency:.2f}s")

if __name__ == "__main__":
    test_completion()
```

---

## Dashboard Examples

### Operational Dashboard

Key metrics at a glance:

1. **Service Health** - Up/Down status
2. **Request Rate** - Requests per minute
3. **Error Rate** - Percentage of failures
4. **Latency** - P50, P95, P99
5. **Throughput** - Tokens per second
6. **Resource Usage** - CPU, Memory, GPU

### Capacity Planning Dashboard

1. **Queue Depth Trend** - Growing queue indicates capacity issues
2. **GPU Memory Trend** - Memory pressure over time
3. **Batch Size Distribution** - Actual vs configured
4. **Request Duration Distribution** - Identify outliers

---

## Best Practices

### 1. Set Appropriate Scrape Intervals

```yaml
# Too frequent = overhead
scrape_interval: 1s  # Bad

# Too infrequent = miss issues
scrape_interval: 5m  # Bad

# Balanced
scrape_interval: 15s  # Good
```

### 2. Alert on Symptoms, Not Causes

```yaml
# Bad: Alert on CPU usage
- alert: HighCPU
  expr: cpu_usage > 90%

# Good: Alert on user-facing impact
- alert: HighLatency
  expr: avg_latency > 5s
```

### 3. Create Runbooks

Document response procedures for each alert:

```markdown
## Alert: RullurHighLatency

**Symptoms:** Generation time > 5s

**Possible Causes:**
1. High load
2. GPU memory pressure
3. Resource contention

**Response:**
1. Check queue depth
2. Check GPU utilization
3. Scale up if needed
4. Check for long-running requests
```

---

## Next Steps

- [Production](production.md) - Best practices
- [Performance Tuning](../performance/tuning.md) - Optimization
- [Troubleshooting](../troubleshooting.md) - Debug issues
