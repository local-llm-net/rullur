# Streaming dispatch on /v1/chat/completions: rullur TTFT drops 19–28×

## Status

Closed by commit `af473c2` + snapshot `rullur-cuda-release-af473c2.tar.gz`.
Verified by cell `20260613-100100-tl-stream` on RTX 4090 / TinyLlama-1.1B.

## The original gap

The first cross-engine bench (docs/findings/FIRST_CROSS_ENGINE_NUMBERS.md)
showed rullur with ~1 s TTFT vs vllm's 12 ms — an 85× gap that
looked alarming as a "rullur is slow on first token" signal. It
wasn't: rullur's `/v1/chat/completions` was returning a single
JSON body even when the request set `stream=true`, so the bench's
SSE-line loop never saw per-token chunks. The non-SSE fallback in
`bench_runner.py` (commit `6f9c5f9`) computed TTFT as the *total*
request wall-time, not the first-token-time.

So the headline number was real (it's the wall-time the user
actually pays for) but the *interpretation* "rullur is doing
83× more work to emit the first token" was wrong.

## The fix

`crates/rullur-api/src/handlers.rs`:

* New `create_chat_completion_dispatch` (and a parallel
  `create_completion_dispatch`) returns `axum::response::Response`
  and branches on `request.stream`:
  * `true` → delegate to `create_chat_completion_stream` (existing
    SSE handler at line 642)
  * `false` → delegate to `create_chat_completion` (existing JSON
    handler at line 337)

`crates/rullur-api/src/server.rs`:

* `/v1/chat/completions` and `/v1/completions` now route to the
  dispatchers. The explicit `/v1/chat/completions/stream` and
  `/v1/completions/stream` paths are preserved for clients that
  want to bypass the dispatch.

No changes to either underlying handler. Just routing.

## Numbers (RTX 4090, TinyLlama-1.1B, `--engines rullur,vllm`)

| Suite     | Engine | TTFT p50 | Output tok | Throughput p50 |
|-----------|--------|---------:|-----------:|---------------:|
| synthetic | rullur (pre)  | 1036 ms |  608 | 123 t/s |
| synthetic | rullur (post) |   55 ms |  600 | 124 t/s |
| synthetic | vllm          |   12 ms |  364 | 275 t/s |
| sharegpt  | rullur (pre)  | 1034 ms |  256 | 123 t/s |
| sharegpt  | rullur (post) |   36 ms |  252 | 124 t/s |
| sharegpt  | vllm          |   14 ms |  768 | 279 t/s |

* TTFT: synth 1036 → 55 ms (**19×**), sharegpt 1034 → 36 ms (**28×**).
* Throughput unchanged — this was always pure compute and never
  routing-affected.
* The 85× rullur-vs-vllm TTFT gap collapses to ~5× (55 vs 12 ms,
  36 vs 14 ms). That residual is real compute time and is the right
  thing to optimize next.

## What this validates

Bench numbers post `af473c2` are an honest comparison: both engines
go through SSE, both have per-token timing measured the same way,
both share the same Content-Type. The non-SSE fallback in
`bench_runner.py` is still in the path but is now unreachable for
chat-completions — useful insurance for any future engine that
ignores the stream flag.

## What's still slow on rullur

* **Throughput ~2.2× lower than vllm** (123 vs 275 t/s) — real
  compute gap, likely a mix of:
  - No cuda-graph capture (we ship with `RULLUR_DISABLE_CUDA_GRAPH=1`
    because of the variable-prefill-len bug — see
    `docs/findings/SM86_FIRST_DECODE_FLAKY.md`)
  - No prefix caching
  - max_batch_size=1 in the smoke/cell config
* **ShareGPT 2/6 vs 6/6** — rullur's `max_seq_len=2048` truncates
  4 of 6 sharegpt prompts. Bump the config to 4096 to compare like
  for like.

Both are out of scope here. The streaming fix is shipped.

## Cost

Snapshot rebuild + verification cell: $0.18 total
($0.02 builder + $0.16 cell).
