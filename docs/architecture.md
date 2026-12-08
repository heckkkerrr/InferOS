# Serving architecture and API

A single event loop owns the live state. The synchronous portion of submit assigns an ID, records arrival, checks capacity and dispatches available slots. Each dispatch runs one cancellable inference task. Its completion callback releases the active slot, records the outcome and dispatches the next waiter. Scheduling decisions and state transitions contain no await points. Use one Uvicorn worker. Multiple processes would have independent queues and counters.

| From | Allowed next states |
|---|---|
| CREATED | QUEUED, REJECTED |
| QUEUED | RUNNING, CANCELLED |
| RUNNING | COMPLETED, FAILED, CANCELLED |

Overload is checked before starting a backend task. At saturation, a caller receives HTTP 429 with a request ID and Retry-After. The default allows one running request and 32 waiting. Runtime policy changes affect future dispatches including existing waiters. A backend timeout starts when a slot is granted. Pending jobs can be cancelled independently. Shutdown closes admission, cancels queued and running jobs, awaits active tasks and closes the shared backend client.

Streaming and blocking generation share the same adapter and state machine. Each active handler has a bounded response buffer (262,144 characters or 16,384 nonempty chunks). Network consumers replay pieces by index. Cancellation closes the upstream HTTP stream, including during a read. A native server can take additional time to notice a closed connection. The terminal history holds 2,048 metadata-only records. Decision history holds 64 entries and the GPU sampler retains 300 readings. Configure transport-level concurrency separately if exposing many local HTTP clients.

### API reference

| Operation | Success and failure behavior |
|---|---|
| GET /health | 200 if configured model is available, 503 otherwise |
| GET /models | Loaded selectable model IDs and backend kind |
| POST /generate | 200 with text and request record. Unknown model or invalid inputs yield 422, overload 429, execution failure 502, timeout 504, cancellation 409 |
| POST /generate/stream | SSE with accepted ID, text deltas and a terminal record. Errors after response headers appear as terminal states |
| GET /requests/{id} | Active, queued or retained terminal metadata. Missing or expired IDs yield 404 |
| POST /requests/{id}/cancel | 202 when cancellation is requested, 409 for finished work, 404 for unknown IDs |
| GET /metrics | Process counters, rolling latency distributions, token coverage, sampled device history |
| GET /scheduler/status | Queue depth, limits, current policy and recent dispatch choices |
| POST /scheduler/config | Apply fifo, sejf, aging or adaptive, a positive aging_rate and positive alpha. Invalid fields yield 422 |
| GET /experiment/environment | Backend identity, build, context, slots and quantization when reported |
| GET /benchmarks/results | Latest 100 complete on-disk summaries, newest first |

A generation body accepts prompt, optional model, max_tokens (1–1,024), temperature (0–2), top_p (greater than zero up to one), and seed. The app rejects blank prompts and inputs over 16,384 characters. The backend enforces its tokenizer-specific context budget. Each record includes prompt character length and backend-reported prompt token count when available. All process clock stamps have an arbitrary monotonic origin. Compute elapsed times within the same process.

### Local access

Bind all three servers to loopback. InferOS validates Host and rejects cross-origin browser mutations. Any trusted local process can still change policy, cancel a request or submit work. The direct llama-server endpoint has its own security configuration and may enable CORS. Avoid port forwarding. Logs and request lookup omit prompts and generated text. Benchmarks store parameters, lengths, IDs and measurements. Stream consumers and the playground receive the requested text.
