# Admission policy design

The kernel of each policy is a stable rank function in `app/core/scheduler.py`. When a slot opens, the manager scans pending requests and minimizes (rank, insertion sequence). A scan costs O(q) time and O(1) additional space for queue length q. A small configured bound makes rescoring and live policy changes straightforward.

| Policy | Rank | Consequence |
|---|---|---|
| FIFO | Arrival time | Predictable admission order. A long generation at the head delays short followers. |
| SEJF | max_tokens + prompt_chars / 16 | Short requested generations usually move forward. Early stopping, tokenization and prompt cache hits introduce estimation error. |
| Aging | estimated work − aging_rate × seconds waiting | A waiting request gains priority relative to fresh arrivals. The default subtracts 16 units per second. |

The coefficient assigns lighter weight to prompt processing. It is a heuristic in abstract work units, with no claim of representing token count. The live scheduler sees neither actual output length nor future service time. Two existing waiters age at the same rate, so their relative order stays fixed until dispatch or reconfiguration. At rate 16, a 96-unit head start in estimated cost disappears after a six-second arrival advantage. With finite cost bounds, a positive rate and continuing service, sufficiently late arrivals cease overtaking an older waiter. Throughput collapse or upstream stalls can still cause long waits.

The simulator passes identical rank inputs to the policy code. Its heap holds slot completion times. At each event it frees completed slots, batches simultaneous arrivals, then dispatches until all slots are busy or no work remains. Stable input order breaks exact ties. The seeded service duration is invisible to ranking. Queue growth is the depth after each event's dispatch. Infinite simulated waiting capacity allows overload to be studied independently of rejection.

A long job already running keeps its slot until completion, cancellation or failure. llama.cpp owns continuous batching and KV allocation. Raising application slots above native slots can move waiting into the backend, where InferOS records it as execution time.
