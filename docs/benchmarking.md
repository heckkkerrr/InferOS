# Measuring scheduling under load

### Protocol

The current runner compares FIFO, SEJF, aging and adaptive. It records rejected attempts and their request metadata separately from other failures. It reports P95 client send delay and scheduled-to-completion latency to expose time spent waiting for a client worker. GPU samples are restricted to the measured trial window. Worker exceptions cancel and await sibling workers before restoring scheduler configuration.

Additional workloads include short-heavy (80% short caps), long-heavy (20% short caps), bursty (eight arrivals every 1/rate seconds), and sustained-overload (fixed interarrival interval 1/rate). Overload requires selecting a rate above observed capacity and enough client workers. The simulator uses an infinite pending queue, so its rejected count is zero by construction.

Run `python -m scripts.audit_experiments` for five deterministic simulator comparisons, or add `--live --url http://127.0.0.1:8003` for mixed, bursty and sustained-overload GPU comparisons on a dedicated API. Each simulator trace has 200 jobs, seed 42 and independent service noise. Raw trace and outcome files are saved under reports/audit.

Use an idle, dedicated API and one benchmark driver at a time. Record the server build, context, native slots, model alias and quantization from the environment endpoint. The summary also contains CPU count, RAM, OS, Python, GPU identity, the API limits and all CLI settings. The validation record gives the exact GGUF digest and GPU layer setting for the reference run.

One seeded generator chooses prompts, generation caps and arrival offsets. The same ordered specs and offsets are reused across policies and trials. Every spec carries temperature 0, top_p 1 and the configured seed. Use a JSON array of strings with `--dataset` to bring your own corpus. Preserve that corpus when publishing a run. A SHA-256 fingerprint covers every scheduled offset and full generation spec. Raw output files omit prompt and response bodies.

Each trial applies its policy, performs serial warm-ups, then starts the measurement clock. Policy order rotates each repeat. Four repeats put each of the four policies first once. Cache state persists across trials. A fixed number of workers issues requests against the streaming endpoint. Scheduled arrival is a lower bound on send time because each worker must finish its previous request. Raw rows record planned and actual send offsets. This is a concurrency-capped client and can understate latency during severe overload. Supply more workers than application slots plus pending capacity to measure rejection.

| Study | CLI arguments after python -m benchmarks.runner |
|---|---|
| Low concurrency baseline | --concurrency 1 --count 24 |
| Moderate sharing | --concurrency 6 --count 24 |
| High contention | --concurrency 48 --count 96 |
| Short or long inputs | --workload short-prompts or --workload long-prompts |
| Short or long outputs | --workload short-generations or --workload long-generations --max-tokens 128 |
| Regular or stochastic arrivals | --arrival fixed --rate 4 or --arrival poisson --rate 4 |
| Mixed lengths with an initial burst | --workload mixed --arrival burst --seed 42 |

Short generations cap output at eight tokens. Long generations use the supplied maximum. The long-prompt workload prepends a fixed repeated passage. A natural EOS can end generation before its cap. Mixed workloads vary input and output length independently. Client load levels and output caps are independent of native parallelism.

### Reading the results

Runners sharing the reports directory acquire an OS file lock for the API port. The runner restores the original policy on normal completion and exceptions. After abrupt process termination the OS releases the lock, and the operator can reset the last active policy through the Scheduler page. External clients can still submit work, so use a dedicated service during measurement.

| Field | Clock, population and interpretation |
|---|---|
| queue_s | Application dispatch minus entry into the pending queue. Available for dispatched requests. |
| ttft_s | Application first nonempty text delta minus arrival. Includes queue wait, prefill and upstream transport. |
| client_ttft_s | Client start to reception of the first nonempty text delta. Includes client transport and SSE parsing. |
| latency_s | Application terminal transition minus arrival. |
| client_latency_s | Client send attempt to end of stream or error. Trial latency percentiles use successful requests. |
| output_tokens | Backend usage count. The mock reports its own deterministic fixture tokens. Missing counts remain null. |
| backend_decode_tps | Native predicted_per_second if supplied. This measures native generation, excluding application queue and prompt evaluation. |
| output_tps_wall | Sum of successful reported tokens divided by full trial wall time. Includes queueing, prompt processing and client overhead. Null if any successful request lacks a count. |
| rps | Successful requests divided by measured wall time, including any scheduled idle gaps. The Overview page instead uses process lifetime. |
| jain_service_fraction | For each measured success, x = application execution time / application end-to-end time. Score = (sum x)² / (n × sum x²). One means equal fractions. Pair with max wait and percentiles because equal delays can also score highly. |
| error_rate | Fraction of measured attempts with HTTP errors, client exceptions, incomplete streams or unsuccessful terminal states. |
| gpu | Sampled device-wide activity, memory, temperature and power where supported. Other desktop processes can contribute. Empty trial windows have no samples. |

The API computes rolling P50/P95/P99 by linear interpolation across retained successful records. Counters are process-lifetime totals. The report uses empirical CDFs for client latency and queue wait, per-trial dots for throughput, fairness and errors, and time-aligned VRAM samples. Inspect individual raw records by request index to identify short-job gains and long-job penalties. Median-of-trial P95 and a pooled P95 answer different questions.

### Simulator

Run `python -m scheduler_sim.engine --count 200 --seed 42 --rate 6 --slots 1`. Add `--raw` for individual jobs and the queue-depth trace. Arrivals are exponential and size is drawn from four classes. Realized service is estimated cost divided by 160, multiplied by seeded uniform noise from 0.65 to 1.35. The five-second threshold counts long waits in this finite experiment. A finite wait above threshold is evidence of delay, while starvation concerns indefinite postponement under continued arrivals.

The simulator assumes fixed independent service demands. It omits cache reuse, batch interaction, rejection, client backpressure and GPU contention. At a single work-conserving saturated slot, changing order can change tail latency without changing total work or makespan. Real inference includes scheduling, transfers and variable generation length.
