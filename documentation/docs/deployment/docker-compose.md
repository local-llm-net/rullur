# Docker Compose

Deploy Rullur with Docker Compose for multi-service setups.

## Basic Setup

### docker-compose.yml

```yaml
version: '3.8'

services:
  rullur:
    image: rullur:latest
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    environment:
      - RULLUR_LOG_LEVEL=info
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
    restart: unless-stopped
```

### Start Services

```bash
# Start in background
docker compose up -d

# View logs
docker compose logs -f

# Stop services
docker compose down
```

---

## GPU Configuration

### NVIDIA GPU

```yaml
version: '3.8'

services:
  rullur:
    image: rullur:cuda
    build:
      context: .
      dockerfile: Dockerfile.cuda
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
```

### Multiple GPUs

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all  # or specific number
          capabilities: [gpu]
```

---

## Load Balanced Setup

### Multiple Instances with Nginx

```yaml
version: '3.8'

services:
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    depends_on:
      - rullur-1
      - rullur-2
    restart: unless-stopped

  rullur-1:
    image: rullur:latest
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    environment:
      - RULLUR_LOG_LEVEL=info
    restart: unless-stopped

  rullur-2:
    image: rullur:latest
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    environment:
      - RULLUR_LOG_LEVEL=info
    restart: unless-stopped
```

### nginx.conf

```nginx
events {
    worker_connections 1024;
}

http {
    upstream rullur {
        least_conn;
        server rullur-1:8000;
        server rullur-2:8000;
    }

    server {
        listen 80;

        location / {
            proxy_pass http://rullur;
            proxy_http_version 1.1;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

            # SSE support
            proxy_set_header Connection '';
            proxy_buffering off;
            proxy_cache off;
        }

        location /health {
            proxy_pass http://rullur;
            proxy_connect_timeout 5s;
            proxy_read_timeout 5s;
        }
    }
}
```

---

## With Redis Cache

```yaml
version: '3.8'

services:
  rullur:
    image: rullur:latest
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    environment:
      - REDIS_URL=redis://redis:6379
    depends_on:
      - redis
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    volumes:
      - redis-data:/data
    command: redis-server --appendonly yes
    restart: unless-stopped

volumes:
  redis-data:
```

---

## With Prometheus Monitoring

```yaml
version: '3.8'

services:
  rullur:
    image: rullur:latest
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:v2.45.0
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
    restart: unless-stopped

  grafana:
    image: grafana/grafana:10.0.0
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    depends_on:
      - prometheus
    restart: unless-stopped

volumes:
  prometheus-data:
  grafana-data:
```

### prometheus.yml

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'rullur'
    static_configs:
      - targets: ['rullur:8000']
    metrics_path: '/metrics'
```

---

## Production Configuration

### Full Production Setup

```yaml
version: '3.8'

services:
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./certs:/etc/nginx/certs:ro
    depends_on:
      - rullur
    restart: unless-stopped
    deploy:
      resources:
        limits:
          cpus: '1'
          memory: 256M

  rullur:
    image: rullur:cuda
    deploy:
      replicas: 2
      resources:
        limits:
          memory: 32G
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    volumes:
      - ./models:/models:ro
      - ./config.toml:/config/config.toml:ro
    environment:
      - RULLUR_LOG_LEVEL=info
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 120s
    restart: unless-stopped
    logging:
      driver: json-file
      options:
        max-size: "100m"
        max-file: "5"

  prometheus:
    image: prom/prometheus:v2.45.0
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    restart: unless-stopped
    deploy:
      resources:
        limits:
          cpus: '0.5'
          memory: 512M

volumes:
  prometheus-data:

networks:
  default:
    driver: bridge
```

---

## Environment Files

### .env

```bash
# .env file
RULLUR_LOG_LEVEL=info
RULLUR_PORT=8000
MODEL_PATH=/models/llama-2-7b
```

### Using .env

```yaml
services:
  rullur:
    image: rullur:latest
    env_file:
      - .env
    ports:
      - "${RULLUR_PORT}:8000"
```

---

## Commands Reference

### Basic Commands

```bash
# Start services
docker compose up -d

# Stop services
docker compose down

# Restart specific service
docker compose restart rullur

# View logs
docker compose logs -f rullur

# Scale services
docker compose up -d --scale rullur=3
```

### Maintenance

```bash
# Update images
docker compose pull
docker compose up -d

# Remove volumes (caution!)
docker compose down -v

# Rebuild images
docker compose build --no-cache
docker compose up -d
```

### Debugging

```bash
# Execute command in container
docker compose exec rullur /bin/bash

# View resource usage
docker compose stats

# Inspect network
docker compose exec rullur curl http://nginx/health
```

---

## Health Checks

### Custom Health Check Script

```yaml
services:
  rullur:
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:8000/health | grep -q 'ok' || exit 1"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 120s
```

### Depends On with Health

```yaml
services:
  nginx:
    depends_on:
      rullur:
        condition: service_healthy
```

---

## Troubleshooting

### Services Won't Start

```bash
# Check service status
docker compose ps

# View detailed logs
docker compose logs --tail 100 rullur

# Check configuration
docker compose config
```

### GPU Not Working

```bash
# Verify GPU access
docker compose exec rullur nvidia-smi

# Check Docker GPU support
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi
```

### Network Issues

```bash
# List networks
docker network ls

# Inspect network
docker network inspect $(docker compose ps -q | head -1 | xargs docker inspect -f '{{range .NetworkSettings.Networks}}{{.NetworkID}}{{end}}')
```

---

## Next Steps

- [Kubernetes](kubernetes.md) - Container orchestration
- [Production](production.md) - Best practices
- [Monitoring](monitoring.md) - Observability
