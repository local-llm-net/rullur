# Rullur Security Guide

This document describes Rullur's security features, configuration best practices, and deployment recommendations.

## Security Features

### Authentication

Rullur supports API key authentication using Bearer tokens.

**Configuration:**

```toml
[server.security]
enable_auth = true
api_key_env_var = "RULLUR_API_KEY"
```

**Environment Variable:**
```bash
export RULLUR_API_KEY="your-api-key-here"
# Multiple keys can be comma-separated
export RULLUR_API_KEY="key1,key2,key3"
```

**Usage:**
```bash
curl -H "Authorization: Bearer your-api-key-here" \
     http://localhost:8000/v1/completions
```

When authentication is enabled, all requests without a valid Bearer token receive a 401 Unauthorized response.

### Rate Limiting

Built-in rate limiting protects against DoS attacks and resource exhaustion.

**Configuration:**
```toml
[server.security.rate_limit]
enabled = true
requests_per_second = 10
burst_size = 20
```

- `requests_per_second`: Sustained request rate
- `burst_size`: Maximum burst capacity

When the limit is exceeded, requests receive a 429 Too Many Requests response.

### CORS (Cross-Origin Resource Sharing)

CORS is configurable to restrict which origins can access the API.

**Default (Secure):**
```toml
[server.security.cors]
allowed_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]
allowed_methods = ["GET", "POST", "OPTIONS"]
allowed_headers = ["Content-Type", "Authorization", "Accept"]
max_age_secs = 3600
```

**Permissive (Development Only):**
```toml
[server.security.cors]
allowed_origins = ["*"]
allowed_methods = ["*"]
allowed_headers = ["*"]
```

**Warning:** Never use permissive CORS in production.

### Security Headers

The following security headers are added to all responses:

| Header | Value | Purpose |
|--------|-------|---------|
| X-Content-Type-Options | nosniff | Prevent MIME sniffing |
| X-Frame-Options | DENY | Prevent clickjacking |
| Content-Security-Policy | default-src 'none' | Restrict resource loading |
| X-XSS-Protection | 1; mode=block | XSS protection (legacy browsers) |
| Referrer-Policy | strict-origin-when-cross-origin | Control referrer information |
| Cache-Control | no-store, no-cache | Prevent caching of responses |

### Request Limits

Input validation protects against malformed or malicious requests:

| Parameter | Limit | Description |
|-----------|-------|-------------|
| Request body | 10 MB | Maximum request size |
| Prompt length | 128,000 chars | Maximum prompt/message length |
| max_tokens | 16,384 | Maximum tokens to generate |
| n (completions) | 10 | Maximum completions per request |
| messages | 100 | Maximum messages in chat request |
| stop sequences | 10 | Maximum stop sequences |

### Network Binding

**Default:** `127.0.0.1:8000` (localhost only)

The server binds to localhost by default to prevent unintended network exposure.

**To expose externally:**
```toml
[server]
host = "0.0.0.0"
port = 8000
```

Or via CLI:
```bash
rullur-server --host 0.0.0.0 --port 8000
```

**Warning:** When binding to 0.0.0.0, ensure you have authentication enabled and are behind a firewall or reverse proxy.

## Deployment Best Practices

### Production Checklist

- [ ] Enable authentication (`enable_auth = true`)
- [ ] Set strong API keys via environment variable
- [ ] Configure restrictive CORS (specific origins only)
- [ ] Use a reverse proxy (nginx, Caddy, etc.) with TLS
- [ ] Enable rate limiting
- [ ] Run behind a firewall
- [ ] Monitor logs for suspicious activity
- [ ] Keep dependencies updated (`cargo audit`)

### Reverse Proxy Configuration

**Nginx Example:**
```nginx
server {
    listen 443 ssl http2;
    server_name api.example.com;

    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;

    # Security headers (Rullur adds its own, but these are additional)
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Request size limit
        client_max_body_size 10M;
    }
}
```

### Docker Deployment

```dockerfile
FROM rust:1.75-slim AS builder
WORKDIR /app
COPY . .
RUN cargo build --release --bin rullur-server

FROM debian:bookworm-slim
COPY --from=builder /app/target/release/rullur-server /usr/local/bin/
COPY config.toml /etc/rullur/config.toml

# Run as non-root user
RUN useradd -r -s /bin/false rullur
USER rullur

EXPOSE 8000
CMD ["rullur-server", "--config", "/etc/rullur/config.toml"]
```

**Docker Compose:**
```yaml
services:
  rullur:
    image: rullur:latest
    ports:
      - "127.0.0.1:8000:8000"  # Only expose on localhost
    environment:
      - RULLUR_API_KEY=${RULLUR_API_KEY}
    volumes:
      - ./models:/models:ro
      - ./config.toml:/etc/rullur/config.toml:ro
    read_only: true
    security_opt:
      - no-new-privileges:true
```

## Vulnerability Reporting

If you discover a security vulnerability, please report it responsibly:

1. **Do not** open a public GitHub issue
2. Email security concerns to: [security contact]
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Any suggested fixes

We will acknowledge receipt within 48 hours and provide a timeline for resolution.

## Security Audit History

| Date | Scope | Findings | Status |
|------|-------|----------|--------|
| 2024-XX | Initial Assessment | See below | Addressed |

### Initial Assessment Findings (Addressed)

1. **No Authentication** - Added Bearer token authentication
2. **Permissive CORS** - Changed default to localhost only
3. **No Rate Limiting** - Added configurable rate limiting
4. **Server Binds 0.0.0.0** - Changed default to 127.0.0.1
5. **No Input Validation** - Added comprehensive request validation
6. **Missing Security Headers** - Added standard security headers
7. **Panic Points** - Replaced `unwrap()` with proper error handling
8. **Path Traversal Risk** - Added path validation

## Dependencies

Run `cargo audit` regularly to check for known vulnerabilities in dependencies.

```bash
cargo install cargo-audit
cargo audit
```

## Configuration Reference

```toml
[server]
host = "127.0.0.1"     # Bind address (use 0.0.0.0 for external access)
port = 8000            # Port number
enable_cors = true     # Enable CORS handling
log_level = "info"     # Log level

[server.security]
enable_auth = true                    # Enable authentication
api_key_env_var = "RULLUR_API_KEY"   # Environment variable for API keys
enable_security_headers = true        # Add security headers
max_body_size = 10485760             # Max request body (10MB)

[server.security.rate_limit]
enabled = true
requests_per_second = 10
burst_size = 20

[server.security.cors]
allowed_origins = ["http://localhost:3000"]
allowed_methods = ["GET", "POST", "OPTIONS"]
allowed_headers = ["Content-Type", "Authorization", "Accept"]
max_age_secs = 3600
```
