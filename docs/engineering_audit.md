# Engineering audit · 9 December 2026

The audit preserved the existing backend adapters, single-event-loop admission manager, FastAPI endpoints, simulator and dashboard. Baseline tests passed 34 cases with three optional suites skipped. Existing queue bounds, stable state transitions and slot cleanup on ordinary completion were verified by tests and code inspection.

## Findings and fixes

| Priority | Finding and impact | Implemented correction |
|---|---|---|
| P0 | SSE cleanup lived inside the body generator. A failed header send could abandon a queued or running job before entering that generator. | ManagedStream cancels unfinished admission in the response call's finally block. A failing ASGI send regression verifies slot release. |
| P0 | Repeated cancel calls could interrupt an adapter's asynchronous finally block, including during shutdown. | Active cancellation is idempotent while the first cancellation is pending. A slow-cleanup adapter regression proves cleanup completes. |
| P1 | Backend usage accepted negative, string and nonfinite measurements, allowing invalid metrics to propagate. | Chunk validates text, nonnegative integer counts and finite nonnegative decode rates. Malformed upstream data follows the sanitized backend-failure path. |
| P1 | A failed benchmark worker could leave sibling requests running while configuration was restored. | TaskGroup cancels and awaits siblings before unwinding. An injected-worker-failure test verifies cleanup. |
| P1 | Rejections lost their request records and were combined with all failures. Client-worker delay was only present in raw offsets. GPU polling could include samples after the trial. | Preserve rejection records, count rejection separately, report send delay and scheduled latency, and clip GPU samples to the trial end. |
| P1 | Token aggregates and counters used different windows without explicit machine-readable scope. | Metrics now label process-lifetime counts and the retained successful-record window. Existing fields retain their meaning. |
| P1 | Windows timers could wake before a planned arrival deadline. | Recheck the monotonic deadline after sleep. A fake early-wakeup test verifies that requests are held until due. |

## Adaptive scheduling

The score is estimated_work / (1 + alpha × wait_seconds). Estimated work is max_tokens + prompt_chars / 16, a service-demand proxy with no trained coefficients. Alpha defaults to 1 per second and must be finite and positive. Request stamps use perf_counter. Stable sequence resolves ties. Selection scans the bounded pending queue in O(q). Configuration, status, simulator CLI, live benchmark CLI and dashboard expose the additional policy.

Tests cover short and long jobs, equal ranks, increasing wait, sustained short-job arrivals, invalid costs and alpha, cancellation and switching the policy of queued work. Bounded positive costs and continued progress eventually let an old job outrank fresh arrivals. Finite experiments establish observed waits, while a general deadline would require additional service assumptions.

## Experiments and interpretation

Five 200-job simulator traces use seed 42, the shared workload generator and service demand equal to estimated work / 160 multiplied by seeded uniform noise from 0.65 to 1.35. Every policy receives the identical trace for each category. The pending queue is infinite in these modeled runs. Rejected count and error rate are zero by construction.

The short-heavy simulator trace produced FIFO P50/P95 of 10.12/12.11 seconds and adaptive P50/P95 of 0.74/13.92 seconds. The mixed trace produced 52.05/97.66 seconds under FIFO and 25.18/103.05 under adaptive. These examples show median improvements accompanied by worse tails. Throughput was equal across policies within each trace under the modeled single-slot assumptions.

Fairness uses Jain's index over execution time divided by application end-to-end time. The formula is (sum x)^2 / (n × sum x^2). Equal service fractions score one even when all waits are large. Read it together with longest wait, latency percentiles and rejection counts.

[Simulator comparison data](measurements/audit-simulation.csv)

## Reliability boundaries

Final verification passed **62 tests in 7.51 seconds**, with INFEROS_TEST_REAL and INFEROS_TEST_DASHBOARD enabled. The 25 added cases cover the verified defects and adaptive behavior. Existing socket disconnect, timeout, overload, shutdown, API, simulator and dashboard tests also ran. Source compilation, dependency integrity and Git whitespace checks passed.

The representative GPU runs measured 640 attempts, with 542 completions, 98 capacity rejections and zero other failures. For mixed traffic, adaptive reduced median trial P50 from 1.381 to 1.191 seconds, while P95 rose from 2.842 to 3.469 seconds. On bursty traffic, P50 fell from 2.125 to 0.695 seconds while P95 rose from 3.291 to 4.238 seconds. These are matched policy comparisons in this audit, rather than claims of speedup over the previous software version.

The queue bounds accepted work, while connections and HTTP body ingestion have separate limits. Queue wait has no independent deadline. Backend cancellation depends on the adapter yielding and completing cleanup. A backend that ignores cancellation can delay shutdown. The service continues to assume one process and trusted local clients.

The workload driver caps client concurrency, which can delay planned arrivals under saturation. New send-delay and scheduled-latency metrics expose that effect. Local experiment locking covers clients sharing the same reports directory. Other applications can still interfere with GPU state or admission. Prefix caches persist across trials. Two live repeats cover only two policy-order rotations, so throughput differences require cautious interpretation.

Original contributions in this update are adaptive admission, response-lifetime cleanup, benchmark ownership and measurement corrections, and deterministic comparative traces. llama.cpp continues to provide transformer evaluation, tokenization, KV allocation and internal batching.

## Measured GPU comparisons

Qwen3-4B-Instruct-2507 Q4_K_M, build b1-59b716523, context 4096, one native and application slot, queue capacity 32, RTX 4060 Laptop GPU. Each policy had two trials and one warm-up per trial. Mixed and bursty used 16 requests with eight client workers. Overload used 48 requests at 100 planned arrivals/s and 64 client workers. All used seed 42, temperature zero, top_p one and maximum output cap 48. The table reports median trial statistics and summed outcome counts.

| Workload | Policy | P50 s | P95 s | P99 s | RPS | Max wait s | Jain | Completed | Rejected |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed | fifo | 1.381 | 2.842 | 3.127 | 3.701 | 2.581 | 0.559 | 32 | 0 |
| mixed | sejf | 0.792 | 3.660 | 3.978 | 3.807 | 3.381 | 0.580 | 32 | 0 |
| mixed | aging | 1.047 | 3.465 | 3.927 | 3.807 | 3.368 | 0.568 | 32 | 0 |
| mixed | adaptive | 1.191 | 3.469 | 3.864 | 3.773 | 3.282 | 0.578 | 32 | 0 |
| bursty | fifo | 2.125 | 3.291 | 3.449 | 2.973 | 3.086 | 0.469 | 32 | 0 |
| bursty | sejf | 0.685 | 4.426 | 5.070 | 3.052 | 4.494 | 0.721 | 32 | 0 |
| bursty | aging | 0.664 | 4.243 | 4.508 | 2.998 | 3.880 | 0.715 | 32 | 0 |
| bursty | adaptive | 0.695 | 4.238 | 4.494 | 2.994 | 3.873 | 0.716 | 32 | 0 |
| sustained-overload | fifo | 6.475 | 12.402 | 12.542 | 2.712 | 12.442 | 0.296 | 70 | 26 |
| sustained-overload | sejf | 2.173 | 12.275 | 13.176 | 2.636 | 12.627 | 0.416 | 72 | 24 |
| sustained-overload | aging | 1.993 | 11.708 | 12.608 | 2.750 | 12.126 | 0.426 | 72 | 24 |
| sustained-overload | adaptive | 2.029 | 12.165 | 13.062 | 2.656 | 12.616 | 0.438 | 72 | 24 |

[Raw trial summaries](measurements/audit-gpu-trials.csv) · [Mixed plots](measurements/audit-mixed.png) · [Bursty plots](measurements/audit-bursty.png) · [Overload plots](measurements/audit-sustained-overload.png)

Full per-request records and GPU samples remain in the three local reports directories identified in the CSV. Summary JSON files beside the CSV retain hardware, backend configuration and workload fingerprints. Latency and Jain statistics describe successful requests. Rejection changes the served population under overload.

The measured runs exposed occasional early timer wakeups in planned arrivals. The final runner rechecks its monotonic deadline after sleep, covered by a deterministic regression. These recorded runs retain their actual send offsets and precede that final timer correction.
