# Deployment

This section covers deploying Rullur in production environments.

## Overview

Rullur can be deployed in various configurations:

- **Standalone** - Single server deployment
- **Docker** - Containerized deployment
- **Docker Compose** - Multi-service setup
- **Kubernetes** - Orchestrated deployment

## Guides

| Guide | Description |
|-------|-------------|
| [Docker](docker.md) | Containerize Rullur |
| [Docker Compose](docker-compose.md) | Multi-container setup |
| [Kubernetes](kubernetes.md) | K8s deployment |
| [Production](production.md) | Best practices |
| [Monitoring](monitoring.md) | Health checks & metrics |

## Quick Start

### Docker

```bash
# Build image
docker build -t rullur:latest .

# Run container
docker run -p 8000:8000 \
  -v ./models:/models \
  -v ./config.toml:/config.toml \
  rullur:latest
```

### Docker Compose

```bash
# Start services
docker compose up -d

# Check status
docker compose ps

# View logs
docker compose logs -f
```

### Kubernetes

```bash
# Apply manifests
kubectl apply -f k8s/

# Check deployment
kubectl get pods -l app=rullur

# Port forward for testing
kubectl port-forward svc/rullur 8000:8000
```

## Deployment Checklist

### Pre-Deployment

- [ ] Model weights downloaded and verified
- [ ] Tokenizer available
- [ ] Configuration file created
- [ ] Resource requirements calculated
- [ ] GPU drivers installed (if using GPU)

### Infrastructure

- [ ] Storage for models provisioned
- [ ] Network configured
- [ ] Load balancer set up (if needed)
- [ ] SSL/TLS certificates (for HTTPS)

### Monitoring

- [ ] Health check endpoint accessible
- [ ] Metrics endpoint enabled
- [ ] Logging configured
- [ ] Alerting set up

## Resource Requirements

### CPU Deployment

| Model | Memory | CPU Cores | Storage |
|-------|--------|-----------|---------|
| 7B | 16 GB | 4+ | 20 GB |
| 13B | 32 GB | 8+ | 40 GB |
| 70B | 160 GB | 16+ | 200 GB |

### GPU Deployment

| Model | GPU VRAM | System RAM | GPU |
|-------|----------|------------|-----|
| 7B FP16 | 16 GB | 16 GB | A100-40G, A10 |
| 7B INT4 | 6 GB | 8 GB | RTX 4090, A10 |
| 13B FP16 | 32 GB | 32 GB | A100-80G |
| 13B INT4 | 10 GB | 16 GB | A100-40G |
| 70B INT4 | 40 GB | 64 GB | A100-80G |

## Deployment Options

### Single Instance

Simple deployment for low traffic:

```
┌─────────────┐     ┌─────────────┐
│   Client    │────▶│   Rullur    │
└─────────────┘     └─────────────┘
```

### Load Balanced

Multiple instances for high availability:

```
                    ┌─────────────┐
              ┌────▶│  Rullur 1   │
┌─────────┐   │     └─────────────┘
│  Load   │───┤
│Balancer │   │     ┌─────────────┐
└─────────┘   └────▶│  Rullur 2   │
                    └─────────────┘
```

### With Caching

Add Redis for caching frequent requests:

```
┌─────────┐     ┌─────────┐     ┌─────────────┐
│ Client  │────▶│  Redis  │────▶│   Rullur    │
└─────────┘     └─────────┘     └─────────────┘
```

## Next Steps

- [Docker](docker.md) - Container basics
- [Kubernetes](kubernetes.md) - Orchestration
- [Production](production.md) - Best practices
