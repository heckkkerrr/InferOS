# InferOS interview guide


### Request ownership

1. **Where does InferOS make its scheduling decision?** When an application slot opens, the manager ranks pending requests and dispatches one upstream stream. llama.cpp subsequently decides how to execute tokens and form batches.
2. **Why use an adapter?** The queue needs a stream of text and optional usage data regardless of backend protocol. Both generation endpoints go through that interface, so the mock exercises the same lifecycle as real inference.
3. **Why use a state machine?** A terminal request must have exactly one outcome. Explicit allowed transitions catch mistakes such as completing queued work that never acquired a slot.
4. **How can a request be cancelled before its coroutine starts?** The manager registers a completion callback immediately after creating the task. Even if cancellation prevents the coroutine body from running, the callback releases the slot.
5. **What keeps queue mutations consistent?** All manager mutations take place on one event loop and the dispatch path contains no suspension point. A second process or an external thread would need a different ownership mechanism.
6. **What happens if two calls observe the last free slot?** Submission and dispatch run synchronously within each turn of the loop. The first submitter registers the active task before the second handler can submit.
7. **Why bound pending and running counts separately?** The running limit protects backend resources. The waiting limit bounds accepted backlog and determines when clients receive overload responses.
8. **What is the cost of finding the next job?** A scan costs O(q) for q waiting requests. It handles policy changes and changing ranks simply. A larger queue might justify indexed heaps and explicit update or deletion logic.
9. **What releases resources after an inference error?** The adapter exits its HTTP stream context. The manager callback records failure, removes the task and dispatches another job.
10. **Why use a process-local monotonic performance counter?** Wall time can jump. High-resolution elapsed timestamps also distinguish short mock jobs on Windows. Only differences from the same clock have meaning.
11. **Can cancellation instantly preempt GPU kernels?** The manager closes its stream and releases application ownership when its task exits. Native kernel completion and server-side disconnect detection follow the backend's behavior.
12. **How does shutdown treat queued requests?** It blocks further dispatch, marks waiters cancelled, cancels active tasks, awaits them and closes the backend HTTP client. History persists only until the process exits.

### Scheduling and fairness

13. **When would you choose FIFO?** Arrival order is simple to explain and prevents newer jobs overtaking older queued work. A burst containing a long first request can make many short followers wait.
14. **What information can SEJF legitimately use?** Prompt length and the requested output budget are known at submission. Completion time and realized token count only become available after execution.
15. **Why discount prompt characters?** Prefill and decode have different cost structures. The coefficient is an explicit hypothesis to test against observed durations and will depend on model, language and hardware.
16. **Why can SEJF make P95 worse while improving P50?** Many short jobs can finish earlier while a small group of long jobs waits much longer. Those long waits can dominate the upper tail.
17. **Does aging reorder two existing waiters as time passes?** Both scores decrease at the same rate, so their difference is constant. Aging changes their scores relative to later arrivals.
18. **Does aging ensure a latency deadline?** Bounded costs and continued service eventually prevent new arrivals from overtaking an old waiter. Backlog, service duration and failure can still make actual delay large.
19. **Can policy changes preempt a running job?** They apply at the next dispatch. Preemption would need upstream support for preserving or reconstructing partial inference state.
20. **How does the fairness score work?** Compute execution time divided by total application time for each success, then apply Jain's index. A low value indicates unequal fractions. Equal fractions alone say little about absolute waiting time.
21. **Why include a maximum wait metric alongside Jain's index?** An aggregate can hide one badly delayed request. Max wait exposes that case, although it is sensitive to workload size and outliers.
22. **What does the simulator isolate?** It makes service demand, arrivals and slot count controlled inputs and reuses the live rank function. It can replay counterfactual ordering without changes in GPU state.
23. **How are simultaneous simulated events handled?** Release every slot that completes at the event time, add all arrivals at that time, then dispatch until capacity is full. Stable sequence IDs resolve rank ties.
24. **Why might simulated throughput be identical under all policies?** With fixed service demand, a work-conserving single slot can perform the same total work over the same busy interval. Order still changes individual waits.

### Inference internals

25. **What is prefill?** The backend evaluates the prompt and builds attention state before generating an answer. Longer uncached inputs generally require more initial processing.
26. **Why does decode often respond differently to batching?** Each sequence contributes its next token step by step. Multiple active sequences can share a batch and amortize some weight access, with latency and memory tradeoffs.
27. **What does the KV cache store?** Prior attention keys and values for each layer and sequence. It reduces recomputation and consumes memory influenced by context, architecture, cache type and slot allocation.
28. **What does Q4_K_M imply?** The GGUF contains a mix of quantized tensor encodings appropriate to that preset. File size and runtime memory also include metadata, unquantized tensors, caches and buffers.
29. **Who applies the chat template?** The adapter sends structured chat messages. llama-server uses its configured template and tokenizer to produce model input.
30. **Why can prompt character count disagree with token count?** Tokenization depends on text, language, vocabulary and template tokens. Character length is available for admission, while actual prompt usage comes from the backend.
31. **Why is one SSE delta an unreliable token counter?** A chunk is a transport unit and can hold multiple tokens, partial rendered text or metadata. InferOS uses explicit usage fields.
32. **How would you investigate insufficient VRAM?** Inspect available memory and backend startup diagnostics. Lower context size, hold native slots at one, then test fewer GPU layers and record any CPU offload.

### Measurement and experiments

33. **What does application TTFT include?** It spans arrival to the first nonempty upstream text delta, covering queueing and upstream latency. A model emitting no visible text has no measured TTFT.
34. **How is client TTFT different?** Its clock begins at the client send attempt and ends when the client parses the first text event. Transport and server emission can widen the gap.
35. **Why distinguish decode tokens/s from whole-trial tokens/s?** Native decode measures generation work. Trial wall time includes prompt evaluation, queueing, idle arrivals and client overhead.
36. **Why rotate policy order?** Thermal state, prefix cache and background workload can drift over a run. Rotation reduces a fixed order advantage, though repeated trials can remain correlated.
37. **What is reproducible about a live benchmark?** Given the same dataset and seed, the driver recreates the same prompts, budgets and planned arrivals. Actual send times can differ with worker availability and OS timing.
38. **How can coordinated omission enter these results?** A client at its concurrency limit delays later sends while the system is overloaded. Raw planned and actual offsets expose the delay, and higher worker limits support a different load regime.
39. **How do you interpret a P99 from 18 requests?** It lies close to that trial's maximum and has high sampling uncertainty. Inspect raw values and increase the sample size before using it as a service objective.
40. **How are failures represented in throughput and latency plots?** Failed attempts contribute to the error rate and wall time. Latency distributions display successful requests, so always read both together.
41. **What does missing GPU telemetry mean?** The device query, individual counter or sample window may be unavailable. The monitor preserves missing values. Device-wide readings also include other applications.
42. **How did you verify the real adapter?** Probe the actual build and device, verify the model digest, require its alias in the model list, send a real generation request and assert nonempty streamed text and reported usage.
43. **How is client disconnect tested?** A test starts an ephemeral Uvicorn server on TCP, opens streams and closes the active client early. It polls for CANCELLED and verifies that active and pending counts reach zero.
44. **Could you scale this design to multiple API workers?** Each worker currently owns separate state. Global scheduling would require a shared admission owner, coherent cancellation routing and a scheme for recovering ownership after failure.
45. **What would you improve first with more data?** Fit an interpretable prefill/decode cost model to observed request durations, validate it on held-out traces, and evaluate worst-case waits as well as latency and throughput.

46. **How does adaptive admission differ from linear aging?** It divides estimated work by one plus alpha times wait. Long jobs gain priority as they wait, with a size-dependent relative improvement. It uses the existing cap and prompt-length estimate and no future outcome.
47. **Does adaptive guarantee better latency?** A policy can lower median wait while increasing upper-tail latency. Matched deterministic traces and live trials measure this tradeoff. Alpha is a workload-sensitive parameter.
48. **Can adaptive starve jobs?** Under finite positive bounded costs and continuing service, an old request eventually outranks fresh arrivals. That condition alone supplies no deadline because existing waiters also gain priority and service can stall.
49. **What did the audit find about disconnects?** An error while sending response headers can occur before the generator's cleanup starts. Response-level cleanup now cancels the admitted job on every ASGI exit.
