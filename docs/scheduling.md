# Admission policy design

The kernel of each policy is a stable rank function in `app/core/scheduler.py`. When a slot opens, the manager scans pending requests and minimizes (rank, insertion sequence). A scan costs O(q) time and O(1) additional space for queue length q. A small configured bound makes rescoring and live policy changes straightforward.

| Policy | Rank | Consequence |
|---|---|---|
| FIFO | Arrival time | Predictable admission order. A long generation at the head delays short followers. |
| SEJF | max_tokens + prompt_chars / 16 | Short requested generations usually move forward. Early stopping, tokenization and prompt cache hits introduce estimation error. |
| Aging | estimated work − aging_rate × seconds waiting | A waiting request gains priority relative to fresh arrivals. The default subtracts 16 units per second. |
| Adaptive | estimated work / (1 + alpha × seconds waiting) | Multiplicative aging balances size and accumulated wait. Alpha defaults to 1 per second. |

Adaptive uses the same positive work estimate as SEJF as a proxy for service time. It is uncalibrated in seconds. Multiplying every estimate by one common conversion factor leaves admission order unchanged. Alpha must be finite, greater than zero and at most 10,000. Wait uses the process monotonic clock and is clamped at zero. Stable insertion sequence resolves equal scores. Ranking and selection remain O(q).

For a fixed old cost C and minimum new cost c, the old score falls below fresh arrivals after waiting more than (C/c − 1)/alpha seconds. This is an overtaking threshold under bounded positive costs, finite arrivals in finite time and continuing service. Backlogged jobs also age, so it does not specify a completion deadline. Adaptive applies at dispatch, including to queued requests after policy changes. Native token scheduling remains within llama.cpp.

The coefficient assigns lighter weight to prompt processing. It is a heuristic in abstract work units, with no claim of representing token count. The live scheduler sees neither actual output length nor future service time. Two existing waiters age at the same rate, so their relative order stays fixed until dispatch or reconfiguration. At rate 16, a 96-unit head start in estimated cost disappears after a six-second arrival advantage. With finite cost bounds, a positive rate and continuing service, sufficiently late arrivals cease overtaking an older waiter. Throughput collapse or upstream stalls can still cause long waits.

The simulator passes identical rank inputs to the policy code. Its heap holds slot completion times. At each event it frees completed slots, batches simultaneous arrivals, then dispatches until all slots are busy or no work remains. Stable input order breaks exact ties. The seeded service duration is invisible to ranking. Queue growth is the depth after each event's dispatch. Infinite simulated waiting capacity allows overload to be studied independently of rejection.

A long job already running keeps its slot until completion, cancellation or failure. llama.cpp owns continuous batching and KV allocation. Raising application slots above native slots can move waiting into the backend, where InferOS records it as execution time.
