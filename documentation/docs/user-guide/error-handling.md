# Error Handling

Learn how to handle errors from the Rullur API.

## Error Response Format

All errors follow this format:

```json
{
  "error": {
    "message": "Detailed error description",
    "type": "error_type",
    "code": null
  }
}
```

| Field | Description |
|-------|-------------|
| `message` | Human-readable error description |
| `type` | Error category for programmatic handling |
| `code` | Optional error code (usually null) |

---

## Error Types

### invalid_request_error (400)

Malformed or invalid request.

**Causes:**
- Invalid JSON syntax
- Missing required fields
- Invalid parameter values
- Unsupported parameter combinations

**Example:**
```json
{
  "error": {
    "message": "Invalid JSON: expected ',' or '}' at line 3",
    "type": "invalid_request_error",
    "code": null
  }
}
```

**Solution:**
- Validate JSON syntax
- Check all required fields are present
- Verify parameter types and ranges

### model_not_found (404)

Requested model doesn't exist.

**Example:**
```json
{
  "error": {
    "message": "Model 'gpt-5' not found",
    "type": "model_not_found",
    "code": null
  }
}
```

**Solution:**
```bash
# Check available models
curl http://localhost:8000/v1/models
```

### inference_error (500)

Generation failed during inference.

**Causes:**
- Out of memory
- Invalid input tokens
- Model execution failure

**Example:**
```json
{
  "error": {
    "message": "Generation failed: out of memory",
    "type": "inference_error",
    "code": null
  }
}
```

**Solutions:**
- Reduce `max_tokens`
- Reduce `max_batch_size` in config
- Use quantized model
- Use smaller model

### internal_error (500)

Unexpected server error.

**Example:**
```json
{
  "error": {
    "message": "Internal server error",
    "type": "internal_error",
    "code": null
  }
}
```

**Solution:**
- Check server logs
- Retry the request
- Report issue if persistent

### service_unavailable (503)

Server is overloaded or temporarily unavailable.

**Example:**
```json
{
  "error": {
    "message": "Server is at capacity, please retry",
    "type": "service_unavailable",
    "code": null
  }
}
```

**Solution:**
- Wait and retry with exponential backoff
- Reduce request rate

### rate_limit_exceeded (429)

Too many requests.

**Example:**
```json
{
  "error": {
    "message": "Rate limit exceeded, retry after 60 seconds",
    "type": "rate_limit_exceeded",
    "code": null
  }
}
```

**Solution:**
- Wait before retrying
- Implement rate limiting on client side

---

## HTTP Status Codes

| Status | Meaning | Action |
|--------|---------|--------|
| 200 | Success | Process response |
| 400 | Bad Request | Fix request |
| 404 | Not Found | Check model name |
| 429 | Rate Limited | Wait and retry |
| 500 | Server Error | Retry or report |
| 503 | Unavailable | Wait and retry |

---

## Client-Side Error Handling

### Python

```python
import requests
from requests.exceptions import RequestException

def generate_completion(prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.post(
                "http://localhost:8000/v1/completions",
                json={
                    "model": "llama-2-7b",
                    "prompt": prompt,
                    "max_tokens": 50
                },
                timeout=30
            )

            # Check HTTP status
            if response.status_code == 200:
                return response.json()["choices"][0]["text"]

            # Handle errors
            error_data = response.json()
            error_type = error_data.get("error", {}).get("type")
            error_message = error_data.get("error", {}).get("message")

            if response.status_code == 400:
                raise ValueError(f"Invalid request: {error_message}")

            if response.status_code == 404:
                raise ValueError(f"Model not found: {error_message}")

            if response.status_code == 429:
                wait_time = 2 ** attempt
                print(f"Rate limited, waiting {wait_time}s...")
                time.sleep(wait_time)
                continue

            if response.status_code >= 500:
                wait_time = 2 ** attempt
                print(f"Server error, retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue

        except requests.exceptions.Timeout:
            print(f"Request timeout, retrying...")
            continue

        except requests.exceptions.ConnectionError:
            print(f"Connection error, retrying...")
            time.sleep(2 ** attempt)
            continue

    raise Exception("Max retries exceeded")
```

### Python with OpenAI SDK

```python
import openai
from openai.error import (
    InvalidRequestError,
    RateLimitError,
    ServiceUnavailableError,
    APIError
)

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

def safe_completion(prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = openai.Completion.create(
                model="llama-2-7b",
                prompt=prompt,
                max_tokens=50
            )
            return response.choices[0].text

        except InvalidRequestError as e:
            # Don't retry invalid requests
            raise ValueError(f"Invalid request: {e}")

        except RateLimitError:
            wait_time = 2 ** attempt
            print(f"Rate limited, waiting {wait_time}s...")
            time.sleep(wait_time)

        except ServiceUnavailableError:
            wait_time = 2 ** attempt
            print(f"Service unavailable, waiting {wait_time}s...")
            time.sleep(wait_time)

        except APIError as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"API error: {e}, retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise

    raise Exception("Max retries exceeded")
```

### JavaScript

```javascript
async function generateWithRetry(prompt, maxRetries = 3) {
  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const response = await fetch('http://localhost:8000/v1/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'llama-2-7b',
          prompt: prompt,
          max_tokens: 50
        })
      });

      if (response.ok) {
        const data = await response.json();
        return data.choices[0].text;
      }

      const errorData = await response.json();
      const errorType = errorData.error?.type;
      const errorMessage = errorData.error?.message;

      // Don't retry client errors
      if (response.status === 400 || response.status === 404) {
        throw new Error(`${errorType}: ${errorMessage}`);
      }

      // Retry server errors and rate limits
      if (response.status >= 500 || response.status === 429) {
        const waitTime = Math.pow(2, attempt) * 1000;
        console.log(`Error ${response.status}, retrying in ${waitTime}ms...`);
        await new Promise(resolve => setTimeout(resolve, waitTime));
        continue;
      }

    } catch (error) {
      if (error.name === 'TypeError') {
        // Network error
        const waitTime = Math.pow(2, attempt) * 1000;
        console.log(`Network error, retrying in ${waitTime}ms...`);
        await new Promise(resolve => setTimeout(resolve, waitTime));
        continue;
      }
      throw error;
    }
  }

  throw new Error('Max retries exceeded');
}
```

---

## Streaming Error Handling

Errors during streaming are sent as SSE events:

```
data: {"error":{"message":"Out of memory","type":"inference_error"}}

data: [DONE]
```

### Python Streaming

```python
import json
import requests

def stream_with_error_handling(prompt):
    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": prompt,
            "max_tokens": 100,
            "stream": True
        },
        stream=True
    )

    for line in response.iter_lines():
        if not line:
            continue

        line = line.decode('utf-8')
        if not line.startswith('data: '):
            continue

        data = line[6:]
        if data == '[DONE]':
            break

        try:
            chunk = json.loads(data)

            # Check for error in chunk
            if 'error' in chunk:
                error_type = chunk['error'].get('type', 'unknown')
                error_message = chunk['error'].get('message', 'Unknown error')
                raise Exception(f"{error_type}: {error_message}")

            # Process content
            content = chunk['choices'][0]['delta'].get('content', '')
            print(content, end='', flush=True)

        except json.JSONDecodeError:
            print(f"Invalid JSON: {data}")
            continue

    print()
```

---

## Common Error Scenarios

### Connection Refused

```
ConnectionError: Connection refused
```

**Cause:** Server not running

**Solution:**
```bash
# Start the server
cargo run --release --bin rullur-server -- --config config.toml
```

### Timeout

```
Timeout: Request timed out after 30s
```

**Cause:** Server taking too long to respond

**Solutions:**
- Increase client timeout
- Reduce `max_tokens`
- Use streaming for long outputs

### Out of Memory

```json
{
  "error": {
    "message": "CUDA out of memory",
    "type": "inference_error"
  }
}
```

**Solutions:**
1. Reduce batch size:
   ```toml
   [runtime]
   max_batch_size = 4
   ```

2. Reduce sequence length:
   ```toml
   [runtime]
   max_seq_len = 1024
   ```

3. Use quantized model
4. Use smaller model

### Invalid Model Name

```json
{
  "error": {
    "message": "Model 'invalid-model' not found",
    "type": "model_not_found"
  }
}
```

**Solution:**
```bash
# Check available models
curl http://localhost:8000/v1/models

# Use correct model name in request
```

---

## Best Practices

### 1. Always Handle Errors

```python
try:
    response = generate_completion(prompt)
except ValueError as e:
    # Client error - don't retry
    log_error(e)
    return fallback_response()
except Exception as e:
    # Server error - may retry
    log_error(e)
    return retry_or_fail()
```

### 2. Use Exponential Backoff

```python
import time

def retry_with_backoff(func, max_retries=5, base_delay=1):
    for attempt in range(max_retries):
        try:
            return func()
        except RetryableError:
            delay = base_delay * (2 ** attempt)
            time.sleep(delay)
    raise Exception("Max retries exceeded")
```

### 3. Set Appropriate Timeouts

```python
response = requests.post(
    url,
    json=data,
    timeout=(5, 60)  # (connect timeout, read timeout)
)
```

### 4. Log Errors for Debugging

```python
import logging

logger = logging.getLogger(__name__)

try:
    response = generate_completion(prompt)
except Exception as e:
    logger.error(
        "Generation failed",
        extra={
            "prompt": prompt[:100],
            "error_type": type(e).__name__,
            "error_message": str(e)
        }
    )
    raise
```

---

## Next Steps

- [API Reference](api-reference.md) - Full endpoint documentation
- [Troubleshooting](../troubleshooting.md) - Common issues
- [FAQ](../faq.md) - Frequently asked questions
