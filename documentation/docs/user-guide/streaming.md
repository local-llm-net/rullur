# Streaming Responses

Learn how to use real-time token streaming for responsive applications.

## Overview

Streaming allows tokens to be sent as they're generated, providing:

- **Better UX** - Users see output immediately
- **Lower perceived latency** - First token appears quickly
- **Cancellable** - Users can stop generation mid-stream
- **Observable** - Real-time progress monitoring

### Without Streaming

```
User sends prompt → [Wait 5 seconds] → Receive complete response
```

### With Streaming

```
User sends prompt → Token 1 (100ms) → Token 2 (100ms) → ... → Done
                     ↓ Display       ↓ Display
```

---

## Enabling Streaming

Set `"stream": true` in your request:

```json
{
  "model": "llama-2-7b",
  "prompt": "Write a story",
  "max_tokens": 100,
  "stream": true
}
```

---

## SSE Response Format

Streaming uses Server-Sent Events (SSE):

```
data: {"choices":[{"delta":{"content":"Once"},"index":0}]}

data: {"choices":[{"delta":{"content":" upon"},"index":0}]}

data: {"choices":[{"delta":{"content":" a"},"index":0}]}

data: {"choices":[{"delta":{"content":" time"},"index":0}]}

data: [DONE]
```

Each line:
- Starts with `data: `
- Contains a JSON object with the token delta
- Ends with an empty line
- Final event is `data: [DONE]`

---

## Client Examples

### cURL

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

The `--no-buffer` flag ensures tokens are displayed as they arrive.

### Python (requests)

```python
import requests
import json

response = requests.post(
    "http://localhost:8000/v1/completions",
    json={
        "model": "llama-2-7b",
        "prompt": "Write a story",
        "max_tokens": 100,
        "stream": True
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        line = line.decode('utf-8')
        if line.startswith('data: '):
            data = line[6:]  # Remove 'data: ' prefix
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            content = chunk['choices'][0]['delta'].get('content', '')
            print(content, end='', flush=True)

print()  # Final newline
```

### Python (OpenAI SDK)

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

# Text completion streaming
for chunk in openai.Completion.create(
    model="llama-2-7b",
    prompt="Write a story about a robot",
    max_tokens=100,
    stream=True
):
    content = chunk.choices[0].text
    print(content, end="", flush=True)

print()
```

### Python (Chat completion streaming)

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

for chunk in openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[
        {"role": "user", "content": "Tell me a joke"}
    ],
    max_tokens=100,
    stream=True
):
    delta = chunk.choices[0].delta
    if hasattr(delta, 'content'):
        print(delta.content, end="", flush=True)

print()
```

### JavaScript (Node.js)

```javascript
const response = await fetch('http://localhost:8000/v1/completions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    model: 'llama-2-7b',
    prompt: 'Write a poem',
    max_tokens: 100,
    stream: true
  })
});

const reader = response.body.getReader();
const decoder = new TextDecoder();

while (true) {
  const { done, value } = await reader.read();
  if (done) break;

  const chunk = decoder.decode(value);
  const lines = chunk.split('\n');

  for (const line of lines) {
    if (line.startsWith('data: ')) {
      const data = line.slice(6);
      if (data === '[DONE]') break;

      const parsed = JSON.parse(data);
      const content = parsed.choices[0].delta.content || '';
      process.stdout.write(content);
    }
  }
}

console.log();
```

### JavaScript (Browser)

```javascript
async function streamCompletion(prompt) {
  const response = await fetch('http://localhost:8000/v1/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'llama-2-7b',
      prompt: prompt,
      max_tokens: 100,
      stream: true
    })
  });

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let result = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    const chunk = decoder.decode(value);
    const lines = chunk.split('\n');

    for (const line of lines) {
      if (line.startsWith('data: ')) {
        const data = line.slice(6);
        if (data === '[DONE]') return result;

        const parsed = JSON.parse(data);
        const content = parsed.choices[0].delta.content || '';
        result += content;

        // Update UI
        document.getElementById('output').textContent = result;
      }
    }
  }

  return result;
}
```

---

## Chat Streaming Response Format

For `/v1/chat/completions` with streaming:

```
data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":"The"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":" capital"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":" of"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":" France"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":" is"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":" Paris"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Note the first chunk includes `"role": "assistant"`, then subsequent chunks have `"content"`.

---

## Handling Cancellation

### Client-Side Cancellation

```python
import requests
from threading import Event

cancel_event = Event()

def stream_with_cancel(prompt):
    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": prompt,
            "max_tokens": 500,
            "stream": True
        },
        stream=True
    )

    for line in response.iter_lines():
        if cancel_event.is_set():
            response.close()
            print("\nCancelled!")
            break

        if line:
            # Process line...
            pass

# To cancel from another thread:
# cancel_event.set()
```

### JavaScript Cancellation

```javascript
const controller = new AbortController();

const response = await fetch('http://localhost:8000/v1/completions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    model: 'llama-2-7b',
    prompt: 'Write a long story',
    max_tokens: 1000,
    stream: true
  }),
  signal: controller.signal
});

// To cancel:
// controller.abort();
```

---

## Error Handling

Errors during streaming are sent as SSE events:

```
data: {"error":{"message":"Generation failed","type":"inference_error"}}

data: [DONE]
```

### Python Error Handling

```python
for line in response.iter_lines():
    if line:
        line = line.decode('utf-8')
        if line.startswith('data: '):
            data = line[6:]
            if data == '[DONE]':
                break

            chunk = json.loads(data)

            # Check for error
            if 'error' in chunk:
                print(f"Error: {chunk['error']['message']}")
                break

            # Process content
            content = chunk['choices'][0]['delta'].get('content', '')
            print(content, end='', flush=True)
```

---

## Performance Metrics

Streaming provides metrics per token:

| Metric | Description |
|--------|-------------|
| Time to First Token (TTFT) | ~100ms (single token latency) |
| Inter-token Latency | ~50-100ms depending on model |
| Perceived Latency | Much lower than non-streaming |
| Throughput | Same as non-streaming |

### Memory Overhead

```
Per-stream overhead: ~2 KB
1000 concurrent streams: ~2 MB
```

---

## Best Practices

### 1. Use Streaming for Long Outputs

Enable streaming when generating more than ~50 tokens.

### 2. Buffer for Display

Buffer a few tokens before displaying to avoid flickering:

```python
buffer = ""
for chunk in stream:
    buffer += chunk.choices[0].delta.get('content', '')
    if len(buffer) > 10:
        print(buffer, end='', flush=True)
        buffer = ""
print(buffer)  # Print remaining
```

### 3. Show Typing Indicator

Show a typing indicator before first token arrives:

```javascript
showTypingIndicator();

const reader = response.body.getReader();
let firstToken = true;

while (true) {
  const { done, value } = await reader.read();
  if (done) break;

  if (firstToken) {
    hideTypingIndicator();
    firstToken = false;
  }

  // Process tokens...
}
```

### 4. Handle Connection Drops

```python
import requests
from requests.exceptions import ChunkedEncodingError

try:
    for line in response.iter_lines():
        # Process...
except ChunkedEncodingError:
    print("Connection lost, retrying...")
    # Implement retry logic
```

---

## Next Steps

- [Client Examples](client-examples.md) - More code examples
- [API Reference](api-reference.md) - Full API documentation
- [Error Handling](error-handling.md) - Handle errors properly
