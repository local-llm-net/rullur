# First Request

Learn how to make your first API request to Rullur.

## Prerequisites

Ensure the server is running:

```bash
cargo run --release --bin rullur-server -- --config config.toml
```

---

## Text Completion

The simplest request is a text completion:

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "prompt": "Once upon a time",
        "max_tokens": 50
      }'
    ```

=== "Python requests"

    ```python
    import requests

    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": "Once upon a time",
            "max_tokens": 50
        }
    )
    print(response.json()["choices"][0]["text"])
    ```

=== "Python OpenAI SDK"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"  # Required but not validated

    response = openai.Completion.create(
        model="llama-2-7b",
        prompt="Once upon a time",
        max_tokens=50
    )
    print(response.choices[0].text)
    ```

---

## Chat Completion

For conversational interactions:

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "messages": [
          {"role": "system", "content": "You are a helpful assistant."},
          {"role": "user", "content": "What is the capital of France?"}
        ],
        "max_tokens": 100
      }'
    ```

=== "Python"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"

    response = openai.ChatCompletion.create(
        model="llama-2-7b",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"}
        ],
        max_tokens=100
    )
    print(response.choices[0].message.content)
    ```

---

## Streaming Response

For real-time token streaming:

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "prompt": "Write a haiku about coding",
        "max_tokens": 50,
        "stream": true
      }' --no-buffer
    ```

=== "Python"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"

    for chunk in openai.Completion.create(
        model="llama-2-7b",
        prompt="Write a haiku about coding",
        max_tokens=50,
        stream=True
    ):
        print(chunk.choices[0].text, end="", flush=True)
    ```

---

## Health Check

Verify the server is running:

```bash
curl http://localhost:8000/health
```

Response:

```json
{"status": "ok"}
```

---

## List Models

Get available models:

```bash
curl http://localhost:8000/v1/models
```

Response:

```json
{
  "data": [
    {
      "id": "llama-2-7b",
      "object": "model",
      "owned_by": "rullur"
    }
  ]
}
```

---

## Request Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | string | required | Model name |
| `prompt` | string | required | Input text |
| `max_tokens` | int | 16 | Maximum tokens to generate |
| `temperature` | float | 1.0 | Sampling temperature (0-2) |
| `top_p` | float | 1.0 | Nucleus sampling (0-1) |
| `top_k` | int | 0 | Top-k sampling (0=disabled) |
| `stream` | bool | false | Enable streaming |
| `stop` | array | [] | Stop sequences |

---

## Common Errors

| Error | Cause | Solution |
|-------|-------|----------|
| `Connection refused` | Server not running | Start the server |
| `Model not found` | Invalid model name | Check model name in config |
| `Invalid request` | Malformed JSON | Verify request format |

---

## Next Steps

- [API Reference](../user-guide/api-reference.md) - Full endpoint documentation
- [Streaming](../user-guide/streaming.md) - Learn about streaming responses
- [Client Examples](../user-guide/client-examples.md) - More code examples
