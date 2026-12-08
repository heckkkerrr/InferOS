# Reference run · 8 December 2026

### Machine and installation

Windows 11 25H2, build 26200, AMD Ryzen 7 7840HS, 15.29 GiB usable RAM, RTX 4060 Laptop GPU with 8,188 MiB VRAM, NVIDIA driver 621.47, and Git 2.51.0.windows.2. NVIDIA-SMI reported CUDA driver support 13.5. The existing Ollama distribution provided llama-server 1.1.0-dev, build b1-59b716523 and its CUDA 12 runtime DLLs. The executable initially listed no devices. Loading its bundled cuda_v12/ggml-cuda.dll via GGML_BACKEND_PATH and adding the DLL directory to the child process PATH exposed CUDA0.

The system Python launcher selected 3.13.7. An existing conda-forge Python 3.11.14 interpreter created the project-local .venv. Package installation, imports and pip check succeeded. Exact dependency versions are in requirements-lock.txt. The workspace began empty, with roughly 62 GB free on its volume before installation.

The pinned Qwen3-4B-Instruct-2507 Q4_K_M GGUF was downloaded, read and verified. Size was 2,497,281,120 bytes. SHA-256 was `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`. The model endpoint reported 4,022,468,096 parameters, Q4_K - Medium, 4,096 context tokens and one native slot. The launcher requested 99 GPU layers. The direct backend and the InferOS API both answered “Four” to the arithmetic smoke test. The API returned 19 prompt tokens, two completion tokens and a COMPLETED record. The second listed model was intentionally left undownloaded.

### Real GPU measurements

A startup-only trace on the same model and configuration confirmed **37/37 layers offloaded to CUDA0**. llama.cpp reported a 2,375.91 MiB CUDA model buffer, a 576.00 MiB KV buffer and an 81.01 MiB compute buffer. The regular quiet launcher was restored after capturing these figures.

The 18-request mixed trace used six client workers, one application slot, queue capacity 32, one warm-up per trial, seed 42, greedy sampling, top_p 1 and output caps up to 48. Each of three policies ran three times in rotating order. All 162 measured requests completed. They generated 2,736 backend-reported tokens, excluding warm-ups. The table gives medians of the three trial statistics. P95 is computed within each trial first.

| Policy | Client P50 s | Client P95 s | Queue P95 s | Requests/s | Wall output tokens/s | Jain service fraction |
|---|---:|---:|---:|---:|---:|---:|
| FIFO | 1.470 | 2.718 | 2.541 | 3.572 | 60.335 | 0.575 |
| Shortest estimated job first | 0.826 | 4.107 | 3.774 | 3.756 | 63.428 | 0.665 |
| Aging | 0.835 | 3.959 | 3.698 | 3.718 | 62.799 | 0.652 |

In this trace, prioritizing estimated size lowered the median and increased upper-tail delay. Aging recovered some of the tail relative to SEJF. Throughput varied across repeats. The experiment used one machine, one model, a reused prompt corpus and 18 requests per trial, so the observed differences do not establish a general policy ranking. The 78 valid device samples ranged from 4,925 to 5,109 MiB used and 41–97% utilization. These are whole-device readings.

![Measured client latency, queue waiting time, throughput, GPU memory, fairness and errors](measurements/qwen3-comparison.png)

[Per-trial measurements for both backends](measurements/reference-trials.csv)

### Mock measurements

The live mock API ran the identical workload fingerprint, `80a9f918daf5ad290b8c91af2c99b35030bb408a980e65d721dda5aef98b515a`. All 162 measured attempts succeeded. Median trial request rates were 128.91 FIFO, 86.37 SEJF and 115.85 aging. Mock delays depend on OS timer behavior. The output tokens are synthetic fixture units.

Full local results are in `reports/20261208T145125Z-6261029a/` for GPU inference and `reports/20261208T145116Z-a3295e00/` for the mock. The CSV and figure above are the portable evidence included in Git.

### Discrete-event experiment

Seed 42, 200 jobs, exponential arrivals at 6/s, one slot. FIFO, SEJF and aging all produced 4.013 modeled completions/s. Mean waits were 5.360, 2.135 and 2.538 seconds respectively. Their P95 latencies were 12.918, 13.505 and 13.307 seconds. The number waiting more than five seconds was 72, 32 and 36. Simulated service times are independent of dispatch order.

### Verification record

The final integrated run passed **37 tests in 5.70 seconds**, with the real-backend and live-dashboard suites enabled.

| Milestone | Executed check |
|---|---|
| Backend interface and API | Generated mock text, validated invalid payloads and exercised blocking and streaming endpoints |
| Real inference and lifecycle | Verified model digest and build, native and adapted generation, token usage, valid and invalid transitions |
| Queueing and cancellation | Tested active and pending limits, rejection, queued and running cancellation, disconnect, timeout, backend errors and shutdown |
| Metrics and GPU monitoring | Verified percentile interpolation, high-resolution durations, missing-usage handling and live device samples |
| Simulator | Replayed the same seed and checked aging against a sustained short-job stream |
| Benchmarking | Replayed matched mock and real traces, exported raw trials and rendered a six-panel comparison |
| Dashboard | Exercised all five views in Streamlit's harness, generated streaming output, executed a benchmark and verified the export control. Verified live Streamlit health |
| Final validation | Full suite with real and dashboard checks enabled passed. Dependency integrity and source compilation checks passed. Git exclusions checked for model, venv, logs, environment files and reports |

Two validation failures led to changes. Short mock operations exposed a zero-duration fairness denominator on the original Windows clock. The serving code now uses perf_counter and the report records the number of usable fairness samples. An isolated dashboard launch exposed an import collision between a script called app.py and the API package. The Streamlit entry point is dashboard/console.py.

### Re-run the full suite

The standard suite starts its own temporary mock server for socket-level tests. To include both optional suites, start llama-server, then start a dedicated mock API in another terminal from the repository root.

```powershell
$env:INFEROS_BACKEND='mock'
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --no-access-log
```

In a separate test terminal run the following. The dashboard benchmark test writes a small real fixture report.

```powershell
$env:INFEROS_TEST_REAL='1'
$env:INFEROS_TEST_DASHBOARD='1'
$env:INFEROS_API='http://127.0.0.1:8002'
.\.venv\Scripts\python -m pytest -q
```

On this host the sandbox blocked the Windows asyncio loopback socket pair. Tests and local server validation used approved loopback access. Ordinary desktop PowerShell sessions can use the commands directly.
