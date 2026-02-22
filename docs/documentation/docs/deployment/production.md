# Production Best Practices

Guidelines for deploying Rullur in production environments.

## Security

### Network Security

**1. Use TLS/HTTPS**

```nginx
# nginx.conf
server {
    listen 443 ssl;
    ssl_certificate /etc/nginx/certs/cert.pem;
    ssl_certificate_key /etc/nginx/certs/key.pem;

    location / {
        proxy_pass http://rullur:8000;
    }
}
```

**2. Restrict Network Access**

```yaml
# Kubernetes NetworkPolicy
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: rullur-network-policy
spec:
  podSelector:
    matchLabels:
      app: rullur
  policyTypes:
    - Ingress
  ingress:
    - from:
        - podSelector:
            matchLabels:
              app: api-gateway
      ports:
        - port: 8000
```

**3. API Gateway/Rate Limiting**

```nginx
# Rate limiting in nginx
limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;

server {
    location /v1/ {
        limit_req zone=api burst=20 nodelay;
        proxy_pass http://rullur:8000;
    }
}
```

### Authentication

Rullur doesn't implement authentication directly. Use a reverse proxy or API gateway:

**1. API Key Authentication (nginx)**

```nginx
map $http_authorization $api_key_valid {
    default 0;
    "Bearer sk-your-api-key" 1;
}

server {
    location /v1/ {
        if ($api_key_valid = 0) {
            return 401;
        }
        proxy_pass http://rullur:8000;
    }
}
```

**2. OAuth/JWT (Kong Gateway)**

```yaml
# Kong plugin configuration
plugins:
  - name: jwt
    config:
      claims_to_verify:
        - exp
```

### Container Security

```yaml
# Kubernetes security context
spec:
  containers:
    - name: rullur
      securityContext:
        runAsNonRoot: true
        runAsUser: 1000
        readOnlyRootFilesystem: true
        allowPrivilegeEscalation: false
        capabilities:
          drop:
            - ALL
```

---

## Reliability

### Health Checks

**Liveness Probe:**
Restarts container if unresponsive

```yaml
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 120
  periodSeconds: 30
  timeoutSeconds: 10
  failureThreshold: 3
```

**Readiness Probe:**
Routes traffic only when ready

```yaml
readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 60
  periodSeconds: 10
  timeoutSeconds: 5
  failureThreshold: 3
```

### Graceful Shutdown

```yaml
spec:
  containers:
    - name: rullur
      lifecycle:
        preStop:
          exec:
            command: ["/bin/sh", "-c", "sleep 10"]
  terminationGracePeriodSeconds: 60
```

### Restart Policies

```yaml
# Docker
docker run --restart unless-stopped ...

# Kubernetes
spec:
  restartPolicy: Always
```

### High Availability

**1. Multiple Replicas**

```yaml
spec:
  replicas: 3
```

**2. Pod Anti-Affinity**

```yaml
spec:
  affinity:
    podAntiAffinity:
      preferredDuringSchedulingIgnoredDuringExecution:
        - weight: 100
          podAffinityTerm:
            labelSelector:
              matchLabels:
                app: rullur
            topologyKey: kubernetes.io/hostname
```

**3. Pod Disruption Budget**

```yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: rullur-pdb
spec:
  minAvailable: 1
  selector:
    matchLabels:
      app: rullur
```

---

## Performance

### Resource Allocation

**CPU-Bound (CPU backend):**

```yaml
resources:
  limits:
    cpu: "8"
    memory: "32Gi"
  requests:
    cpu: "4"
    memory: "16Gi"
```

**GPU-Bound (CUDA backend):**

```yaml
resources:
  limits:
    nvidia.com/gpu: "1"
    memory: "32Gi"
  requests:
    memory: "16Gi"
```

### Batch Size Tuning

| Scenario | Batch Size | Throughput | Latency |
|----------|------------|------------|---------|
| Low latency | 1-4 | Lower | Lower |
| High throughput | 16-32 | Higher | Higher |
| Balanced | 8 | Medium | Medium |

```toml
[runtime]
max_batch_size = 8  # Adjust based on use case
```

### Connection Pooling

For high-traffic scenarios, use connection pooling:

```nginx
upstream rullur {
    keepalive 32;
    server rullur-1:8000;
    server rullur-2:8000;
}

server {
    location / {
        proxy_pass http://rullur;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
    }
}
```

---

## Scalability

### Horizontal Scaling

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rullur-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rullur
  minReplicas: 2
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
```

### Load Balancing Strategies

| Strategy | Best For |
|----------|----------|
| Round Robin | Even distribution |
| Least Connections | Variable request times |
| IP Hash | Session stickiness |

```nginx
upstream rullur {
    least_conn;  # Recommended for LLM inference
    server rullur-1:8000;
    server rullur-2:8000;
}
```

---

## Observability

### Structured Logging

```toml
[server]
log_level = "info"  # Use "debug" only for troubleshooting
```

**Log Format:**
```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "level": "info",
  "message": "Request completed",
  "request_id": "abc123",
  "latency_ms": 245,
  "tokens": 50
}
```

### Metrics Collection

Essential metrics to monitor:

| Metric | Description | Alert Threshold |
|--------|-------------|-----------------|
| `requests_total` | Total requests | - |
| `request_latency_seconds` | Request latency | P99 > 5s |
| `tokens_per_second` | Generation speed | < 20 tok/s |
| `gpu_memory_used` | GPU memory | > 90% |
| `queue_length` | Pending requests | > 100 |

### Distributed Tracing

```yaml
# OpenTelemetry sidecar
- name: otel-collector
  image: otel/opentelemetry-collector:latest
  args:
    - "--config=/etc/otel/config.yaml"
```

---

## Configuration Management

### Environment-Specific Configs

```
configs/
├── base.toml
├── production.toml
└── staging.toml
```

### Secrets Management

**Kubernetes Secrets:**

```yaml
apiVersion: v1
kind: Secret
metadata:
  name: rullur-secrets
type: Opaque
data:
  api-key: <base64-encoded-key>
```

**External Secrets (Vault, AWS SM):**

```yaml
apiVersion: external-secrets.io/v1beta1
kind: ExternalSecret
metadata:
  name: rullur-secrets
spec:
  secretStoreRef:
    name: vault-backend
  target:
    name: rullur-secrets
  data:
    - secretKey: api-key
      remoteRef:
        key: rullur/api-key
```

---

## Disaster Recovery

### Backup Strategy

**Model Weights:**
- Store in object storage (S3, GCS)
- Version model files
- Maintain checksums

```bash
# Backup models
aws s3 sync ./models s3://rullur-models/v1.0/

# Verify checksum
sha256sum models/llama-2-7b/*.safetensors > checksums.txt
```

### Recovery Plan

1. **RTO (Recovery Time Objective):** < 30 minutes
2. **RPO (Recovery Point Objective):** 0 (stateless service)

**Recovery Steps:**

1. Deploy new infrastructure
2. Pull model weights from backup
3. Apply configuration
4. Verify health
5. Update DNS/load balancer

---

## Deployment Checklist

### Pre-Deployment

- [ ] Model weights verified and checksummed
- [ ] Configuration reviewed
- [ ] Resource limits set appropriately
- [ ] Health checks configured
- [ ] TLS certificates valid
- [ ] Secrets rotated

### Deployment

- [ ] Rolling update strategy configured
- [ ] Canary deployment (if applicable)
- [ ] Monitoring dashboards ready
- [ ] Alerting configured
- [ ] Runbook documented

### Post-Deployment

- [ ] Health checks passing
- [ ] Metrics flowing
- [ ] Log aggregation working
- [ ] Performance baseline established
- [ ] Rollback tested

---

## Common Pitfalls

| Pitfall | Impact | Prevention |
|---------|--------|------------|
| No rate limiting | DoS vulnerability | Implement rate limits |
| Insufficient memory | OOM crashes | Set proper limits |
| No health checks | Silent failures | Configure probes |
| Hardcoded secrets | Security breach | Use secrets management |
| No backups | Data loss | Backup model weights |
| Single replica | No HA | Use multiple replicas |

---

## Next Steps

- [Monitoring](monitoring.md) - Set up observability
- [Performance Tuning](../performance/tuning.md) - Optimize performance
- [Troubleshooting](../troubleshooting.md) - Debug issues
