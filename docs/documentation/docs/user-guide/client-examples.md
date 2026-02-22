# Client Examples

Code examples for various languages and use cases.

## Python

### Using requests

```python
import requests

# Text completion
response = requests.post(
    "http://localhost:8000/v1/completions",
    json={
        "model": "llama-2-7b",
        "prompt": "The meaning of life is",
        "max_tokens": 50,
        "temperature": 0.7
    }
)

result = response.json()
print(result["choices"][0]["text"])
```

### Using OpenAI SDK

```python
import openai

# Configure client
openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"  # Required but not validated

# Text completion
response = openai.Completion.create(
    model="llama-2-7b",
    prompt="Write a poem about the ocean",
    max_tokens=100,
    temperature=0.8
)
print(response.choices[0].text)

# Chat completion
response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is Python?"}
    ],
    max_tokens=150
)
print(response.choices[0].message.content)
```

### Streaming with OpenAI SDK

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

# Streaming text completion
print("Story: ", end="")
for chunk in openai.Completion.create(
    model="llama-2-7b",
    prompt="Once upon a time",
    max_tokens=200,
    stream=True
):
    print(chunk.choices[0].text, end="", flush=True)
print()

# Streaming chat completion
print("Assistant: ", end="")
for chunk in openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[{"role": "user", "content": "Tell me a joke"}],
    max_tokens=100,
    stream=True
):
    if hasattr(chunk.choices[0].delta, 'content'):
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

### Async Python

```python
import asyncio
import aiohttp

async def generate_completion(prompt: str) -> str:
    async with aiohttp.ClientSession() as session:
        async with session.post(
            "http://localhost:8000/v1/completions",
            json={
                "model": "llama-2-7b",
                "prompt": prompt,
                "max_tokens": 50
            }
        ) as response:
            result = await response.json()
            return result["choices"][0]["text"]

async def main():
    # Generate multiple completions concurrently
    prompts = [
        "The capital of France is",
        "Python is a programming language that",
        "Machine learning can be used to"
    ]

    tasks = [generate_completion(p) for p in prompts]
    results = await asyncio.gather(*tasks)

    for prompt, result in zip(prompts, results):
        print(f"{prompt}{result}\n")

asyncio.run(main())
```

---

## cURL

### Text Completion

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Hello, how are you?",
    "max_tokens": 50
  }'
```

### Chat Completion

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is the weather like?"}
    ],
    "max_tokens": 100
  }'
```

### Streaming

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Write a story",
    "max_tokens": 200,
    "stream": true
  }' --no-buffer
```

### With Sampling Parameters

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Creative writing prompt:",
    "max_tokens": 100,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 50
  }'
```

### vLLM Generate Endpoint

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is AI?",
    "sampling_params": {
      "max_tokens": 100,
      "temperature": 0.7
    }
  }'
```

### Health Check

```bash
curl http://localhost:8000/health
```

### List Models

```bash
curl http://localhost:8000/v1/models
```

### Metrics

```bash
curl http://localhost:8000/metrics
```

---

## JavaScript / TypeScript

### Node.js with fetch

```javascript
async function generateCompletion(prompt) {
  const response = await fetch('http://localhost:8000/v1/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'llama-2-7b',
      prompt: prompt,
      max_tokens: 50
    })
  });

  const data = await response.json();
  return data.choices[0].text;
}

// Usage
const result = await generateCompletion('The meaning of life is');
console.log(result);
```

### Node.js with axios

```javascript
const axios = require('axios');

async function chatCompletion(message) {
  const response = await axios.post('http://localhost:8000/v1/chat/completions', {
    model: 'llama-2-7b',
    messages: [
      { role: 'user', content: message }
    ],
    max_tokens: 100
  });

  return response.data.choices[0].message.content;
}

// Usage
const reply = await chatCompletion('Hello, who are you?');
console.log(reply);
```

### Streaming in Node.js

```javascript
async function streamCompletion(prompt) {
  const response = await fetch('http://localhost:8000/v1/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: 'llama-2-7b',
      prompt: prompt,
      max_tokens: 200,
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
        if (data === '[DONE]') return;

        const parsed = JSON.parse(data);
        const content = parsed.choices[0].delta.content || '';
        process.stdout.write(content);
      }
    }
  }
}

await streamCompletion('Write a poem');
```

### Browser Example

```html
<!DOCTYPE html>
<html>
<head>
  <title>Rullur Chat</title>
</head>
<body>
  <input type="text" id="prompt" placeholder="Enter prompt...">
  <button onclick="generate()">Generate</button>
  <pre id="output"></pre>

  <script>
    async function generate() {
      const prompt = document.getElementById('prompt').value;
      const output = document.getElementById('output');
      output.textContent = '';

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

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.slice(6);
            if (data === '[DONE]') return;

            const parsed = JSON.parse(data);
            const content = parsed.choices[0].delta.content || '';
            output.textContent += content;
          }
        }
      }
    }
  </script>
</body>
</html>
```

---

## Go

```go
package main

import (
    "bytes"
    "encoding/json"
    "fmt"
    "io"
    "net/http"
)

type CompletionRequest struct {
    Model     string `json:"model"`
    Prompt    string `json:"prompt"`
    MaxTokens int    `json:"max_tokens"`
}

type CompletionResponse struct {
    Choices []struct {
        Text string `json:"text"`
    } `json:"choices"`
}

func main() {
    req := CompletionRequest{
        Model:     "llama-2-7b",
        Prompt:    "Hello, how are you?",
        MaxTokens: 50,
    }

    body, _ := json.Marshal(req)
    resp, err := http.Post(
        "http://localhost:8000/v1/completions",
        "application/json",
        bytes.NewBuffer(body),
    )
    if err != nil {
        panic(err)
    }
    defer resp.Body.Close()

    data, _ := io.ReadAll(resp.Body)
    var result CompletionResponse
    json.Unmarshal(data, &result)

    fmt.Println(result.Choices[0].Text)
}
```

---

## Rust

```rust
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Serialize)]
struct CompletionRequest {
    model: String,
    prompt: String,
    max_tokens: u32,
}

#[derive(Deserialize)]
struct CompletionResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = Client::new();

    let request = CompletionRequest {
        model: "llama-2-7b".to_string(),
        prompt: "The capital of France is".to_string(),
        max_tokens: 20,
    };

    let response: CompletionResponse = client
        .post("http://localhost:8000/v1/completions")
        .json(&request)
        .send()
        .await?
        .json()
        .await?;

    println!("{}", response.choices[0].text);

    Ok(())
}
```

---

## Ruby

```ruby
require 'net/http'
require 'json'
require 'uri'

uri = URI('http://localhost:8000/v1/completions')

request = Net::HTTP::Post.new(uri)
request['Content-Type'] = 'application/json'
request.body = {
  model: 'llama-2-7b',
  prompt: 'Hello, world!',
  max_tokens: 50
}.to_json

response = Net::HTTP.start(uri.hostname, uri.port) do |http|
  http.request(request)
end

result = JSON.parse(response.body)
puts result['choices'][0]['text']
```

---

## PHP

```php
<?php

$url = 'http://localhost:8000/v1/completions';
$data = [
    'model' => 'llama-2-7b',
    'prompt' => 'The meaning of life is',
    'max_tokens' => 50
];

$options = [
    'http' => [
        'method' => 'POST',
        'header' => 'Content-Type: application/json',
        'content' => json_encode($data)
    ]
];

$context = stream_context_create($options);
$response = file_get_contents($url, false, $context);
$result = json_decode($response, true);

echo $result['choices'][0]['text'];
```

---

## Common Use Cases

### Chatbot

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

messages = [
    {"role": "system", "content": "You are a helpful assistant."}
]

while True:
    user_input = input("You: ")
    if user_input.lower() == 'quit':
        break

    messages.append({"role": "user", "content": user_input})

    response = openai.ChatCompletion.create(
        model="llama-2-7b",
        messages=messages,
        max_tokens=200
    )

    assistant_message = response.choices[0].message.content
    print(f"Assistant: {assistant_message}")

    messages.append({"role": "assistant", "content": assistant_message})
```

### Batch Processing

```python
import asyncio
import aiohttp

async def process_batch(prompts):
    async with aiohttp.ClientSession() as session:
        tasks = []
        for prompt in prompts:
            task = session.post(
                "http://localhost:8000/v1/completions",
                json={
                    "model": "llama-2-7b",
                    "prompt": prompt,
                    "max_tokens": 50
                }
            )
            tasks.append(task)

        responses = await asyncio.gather(*tasks)
        results = []
        for response in responses:
            data = await response.json()
            results.append(data["choices"][0]["text"])

        return results

# Usage
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
results = asyncio.run(process_batch(prompts))
```

---

## Next Steps

- [API Reference](api-reference.md) - Full endpoint documentation
- [Streaming](streaming.md) - Real-time responses
- [Error Handling](error-handling.md) - Handle errors properly
