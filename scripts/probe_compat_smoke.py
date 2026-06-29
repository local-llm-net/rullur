#!/usr/bin/env python3
"""probe_compat_smoke.py — API compatibility smoke suite (G4 gate).

Runs the key compat tests from crates/rullur-api/tests/compat_live_test.rs
as Python against the live CUDA server. Covers: /health, /v1/models,
/v1/completions, /v1/chat/completions, /v1/completions/stream (SSE),
/v1/chat/completions/stream (SSE), validation (400 on bad request).

Gate: all probes PASS = the API surface is OpenAI-compatible on CUDA.

Stdlib-only (runs in the bare container without the bench venv).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def http_get(base_url: str, path: str) -> tuple[int, dict | str]:
    req = urllib.request.Request(f"{base_url.rstrip('/')}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def http_post(base_url: str, path: str, body: dict) -> tuple[int, dict | str]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            text = resp.read().decode()
            try:
                return resp.status, json.loads(text)
            except json.JSONDecodeError:
                return resp.status, text
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:500]
    except Exception as e:
        return 0, f"{type(e).__name__}: {e}"


def http_post_stream(base_url: str, path: str, body: dict) -> tuple[bool, str]:
    """SSE stream — returns (has_data_events, first_data_snippet)."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data_chunks = []
            for line in resp:
                text = line.decode(errors="replace").strip()
                if text.startswith("data:"):
                    payload = text[5:].strip()
                    if payload == "[DONE]":
                        break
                    data_chunks.append(payload)
                    if len(data_chunks) >= 3:
                        break
            return len(data_chunks) > 0, data_chunks[0] if data_chunks else ""
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="rullur")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    results = []

    def check(name: str, ok: bool, detail: str = ""):
        flag = "PASS" if ok else "FAIL"
        print(f"[{flag}] {name}: {detail}", file=sys.stderr)
        results.append({"id": name, "ok": ok, "detail": detail})

    # 1. /health
    code, body = http_get(args.base_url, "/health")
    ok = code == 200 and isinstance(body, dict) and body.get("status") == "ok"
    check("health", ok, f"status={code}, body={str(body)[:100]}")
    time.sleep(0.1)

    # 2. /health/ready
    code, body = http_get(args.base_url, "/health/ready")
    ok = code == 200
    check("health_ready", ok, f"status={code}, body={str(body)[:100]}")
    time.sleep(0.1)

    # 3. /v1/models
    code, body = http_get(args.base_url, "/v1/models")
    ok = code == 200 and isinstance(body, dict) and "data" in body and len(body["data"]) > 0
    model_id = body["data"][0]["id"] if ok else "?"
    check("v1_models", ok, f"status={code}, model_id={model_id}")
    time.sleep(0.1)

    # 4. /v1/completions
    code, body = http_post(args.base_url, "/v1/completions", {
        "model": args.model,
        "prompt": "Hello, my name is",
        "max_tokens": 10,
        "temperature": 0.0,
    })
    ok = code == 200 and isinstance(body, dict) and "choices" in body and len(body["choices"]) > 0
    text = body["choices"][0].get("text", "") if ok else str(body)[:100]
    check("v1_completions", ok, f"status={code}, text={text!r}")
    time.sleep(0.2)

    # 5. /v1/chat/completions
    code, body = http_post(args.base_url, "/v1/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "max_tokens": 10,
        "temperature": 0.0,
    })
    ok = code == 200 and isinstance(body, dict) and "choices" in body and len(body["choices"]) > 0
    msg = body["choices"][0].get("message", {}).get("content", "") if ok else str(body)[:100]
    check("v1_chat_completions", ok, f"status={code}, content={msg!r}")
    time.sleep(0.2)

    # 6. /v1/completions/stream (SSE)
    has_data, first = http_post_stream(args.base_url, "/v1/completions/stream", {
        "model": args.model,
        "prompt": "Count: 1, 2, 3,",
        "max_tokens": 10,
        "temperature": 0.0,
        "stream": True,
    })
    check("v1_completions_stream", has_data, f"has_data={has_data}, first={first[:80]}")
    time.sleep(0.2)

    # 7. /v1/chat/completions/stream (SSE)
    has_data, first = http_post_stream(args.base_url, "/v1/chat/completions/stream", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Say hi"}],
        "max_tokens": 10,
        "temperature": 0.0,
        "stream": True,
    })
    check("v1_chat_stream", has_data, f"has_data={has_data}, first={first[:80]}")
    time.sleep(0.2)

    # 8. Validation — bad request should return 4xx
    code, body = http_post(args.base_url, "/v1/completions", {
        "model": args.model,
        # Missing "prompt" field
        "max_tokens": 10,
    })
    ok = 400 <= code < 500
    check("validation_bad_request", ok, f"status={code} (expected 4xx)")

    out = {
        "engine": "rullur",
        "model": args.model,
        "results": results,
        "pass_count": sum(1 for r in results if r["ok"]),
        "total": len(results),
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    passed = out["pass_count"]
    total = out["total"]
    print(f"Wrote compat smoke results to {args.output} ({passed}/{total} passed)", file=sys.stderr)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())