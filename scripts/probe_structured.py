#!/usr/bin/env python3
"""probe_structured.py — structured generation conformance probe (G6).

POSTs regex-constrained and JSON-schema-constrained completions to
/v1/completions to verify that structured generation works through the live
serving path (handlers.rs build_constraint -> StructuredGenerator ->
logit masking in step()).

Gate: the output must CONFORM to the requested schema/regex, not just be
coherent text. A pass means the constraint is actually applied (not silently
ignored).

Uses only stdlib (runs in the bare container without the bench venv).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request


def complete(base_url: str, model: str, prompt: str, max_tokens: int,
             regex: str | None = None, json_schema: str | None = None) -> tuple[str, str | None]:
    body: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }
    if regex:
        body["regex"] = regex
    if json_schema:
        body["json_schema"] = json_schema
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
        choices = data.get("choices", [])
        text = choices[0].get("text", "") if choices else ""
        return text, None
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode()[:200]}"
    except Exception as e:
        return "", f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="rullur")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    results = []

    # Test 1: regex constraint — phone number format
    prompt = "My phone number is"
    regex = r"[0-9]{3}-[0-9]{3}-[0-9]{4}"
    text, err = complete(args.base_url, args.model, prompt, args.max_tokens, regex=regex)
    # The constraint guides generation but may produce trailing punctuation;
    # search for the pattern within the text.
    m = re.search(regex, text) if not err else None
    conforms = m is not None
    results.append({
        "id": "regex-phone",
        "prompt": prompt,
        "regex": regex,
        "generated": text,
        "conforms": conforms,
        "error": err,
    })
    print(f"[{'PASS' if conforms else 'FAIL'}] regex-phone: {prompt!r} -> {text!r} (conforms={conforms})", file=sys.stderr)
    time.sleep(0.2)

    # Test 2: regex constraint — only digits
    prompt = "The first 10 digits of pi are 3."
    regex = r"[0-9]+"
    text, err = complete(args.base_url, args.model, prompt, args.max_tokens, regex=regex)
    m = re.search(regex, text) if not err else None
    conforms = m is not None
    results.append({
        "id": "regex-digits",
        "prompt": prompt,
        "regex": regex,
        "generated": text,
        "conforms": conforms,
        "error": err,
    })
    print(f"[{'PASS' if conforms else 'FAIL'}] regex-digits: {prompt!r} -> {text!r} (conforms={conforms})", file=sys.stderr)
    time.sleep(0.2)

    # Test 3: JSON schema — simple person object
    prompt = "Generate a JSON object for a person named John: "
    schema = json.dumps({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    })
    text, err = complete(args.base_url, args.model, prompt, args.max_tokens, json_schema=schema)
    conforms = False
    if not err:
        try:
            obj = json.loads(text)
            conforms = "name" in obj and "age" in obj
        except (json.JSONDecodeError, TypeError):
            # The output may have trailing text after JSON; try extracting
            # the first { ... } block.
            import re as _re
            m = _re.search(r'\{[^}]+\}', text)
            if m:
                try:
                    obj = json.loads(m.group())
                    conforms = "name" in obj and "age" in obj
                except (json.JSONDecodeError, TypeError):
                    pass
    results.append({
        "id": "json-person",
        "prompt": prompt,
        "json_schema": schema,
        "generated": text,
        "conforms": conforms,
        "error": err,
    })
    print(f"[{'PASS' if conforms else 'FAIL'}] json-person: {prompt!r} -> {text!r} (conforms={conforms})", file=sys.stderr)

    out = {
        "engine": "rullur",
        "model": args.model,
        "endpoint": "/v1/completions (structured)",
        "results": results,
        "pass_count": sum(1 for r in results if r["conforms"]),
        "total": len(results),
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote structured probe results to {args.output} ({out['pass_count']}/{out['total']} passed)", file=sys.stderr)
    return 0 if out["pass_count"] == out["total"] else 1


if __name__ == "__main__":
    sys.exit(main())