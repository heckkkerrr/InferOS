# InferOS

The engineering audit adds adaptive admission, stronger disconnect cleanup, validated backend measurements, and four-policy comparisons across five workload categories. See [the audit report](docs/engineering_audit.md) for verified changes, measured results and remaining limits.

InferOS is a local LLM serving lab for measuring how admission order affects the people sharing one GPU. A short request can spend most of its lifetime waiting behind a long generation. This project makes that wait visible and replays the same workload under FIFO, shortest estimated job first, aging-based priority and adaptive admission.

```mermaid
flowchart LR
    Browser[Streamlit dashboard] --> API[FastAPI on loopback]
    Runner[Seeded HTTP benchmark] --> API
    API --> Manager[Lifecycle and bounded queue]
    Manager --> Policy[Admission policy]
    Manager --> Adapter[Async backend adapter]
    Adapter --> Llama[llama-server and local GGUF]
    Adapter --> Mock[Deterministic mock]
    Manager --> Metrics[Application measurements]
    GPU[nvidia-smi] --> Metrics
    Runner --> Reports[Raw trials and six comparison plots]
    Sim[Discrete-event simulator] --> Policy
```

### Run on Windows

Run commands from the repository root. The verified installation already has the virtual environment and primary model. For a fresh checkout with Python 3.11 installed, use PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-lock.txt
.\.venv\Scripts\python -m pip install --no-deps -e .
.\.venv\Scripts\python -m scripts.setup_check
.\.venv\Scripts\python -m scripts.fetch_model
```

The fetcher checks disk space, the GGUF header, byte count and SHA-256. The 2.50 GB primary file is pinned to a publisher revision. Supply a CUDA-enabled Windows llama-server binary via `--exe`, put it on PATH, or use the detected Ollama distribution. For the official binary, extract the Windows x64 CUDA build and its matching runtime DLLs into the same local directory. The launcher checks the available flags and CUDA device before starting. [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) · [Primary quantization](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)

Run each command in its own PowerShell terminal. The defaults select the real model, one backend slot and a 4,096-token context.

```powershell
.\.venv\Scripts\python -m scripts.launch_backend
```

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
.\.venv\Scripts\python -m streamlit run dashboard/console.py
```

Open the [dashboard](http://127.0.0.1:8501) or the [interactive API reference](http://127.0.0.1:8000/docs). Ctrl+C stops a foreground process. To work without a GPU, set `$env:INFEROS_BACKEND='mock'` in the API terminal before launch. The dashboard identifies the fixture and its synthetic outputs. Configuration uses process environment variables. See [.env.example](.env.example) for names and defaults.

**Secondary model.** To switch manually, download `qwen2.5-3b-instruct-q4_k_m.gguf` into `models/`, stop the primary server and relaunch with `--model models/qwen2.5-3b-instruct-q4_k_m.gguf --alias Qwen2.5-3B-Instruct`. Set `$env:INFEROS_MODEL='Qwen2.5-3B-Instruct'` before restarting the API. Only the primary model was downloaded for validation. [Qwen's secondary GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/main)

### Try the API

```powershell
$api = 'http://127.0.0.1:8000'
Invoke-RestMethod "$api/health"
$body = @{prompt='Explain queue wait in two sentences.'; max_tokens=48} | ConvertTo-Json
$result = Invoke-RestMethod "$api/generate" -Method Post -ContentType application/json -Body $body
$result.text
Invoke-RestMethod "$api/requests/$($result.request.id)"
Invoke-RestMethod "$api/scheduler/config" -Method Post -ContentType application/json -Body '{"policy":"aging","aging_rate":16}'
```

### Reproduce the experiments

```powershell
.\.venv\Scripts\python -m pytest -q
$env:INFEROS_TEST_REAL='1'
.\.venv\Scripts\python -m pytest -q tests/test_transport.py
.\.venv\Scripts\python -m scheduler_sim.engine --count 200 --seed 42
.\.venv\Scripts\python -m benchmarks.runner --count 18 --concurrency 6 --trials 3 --seed 42
```

Each live run saves a summary, per-request measurements, GPU samples and a comparison figure in `reports/<experiment-id>/`. The Benchmarks page can run a comparison and export its files. [Recorded results](docs/validation.md) · [Experiment design and metric definitions](docs/benchmarking.md)

### Engineering scope

InferOS implements request state transitions, overload rejection, cancellation, admission ranking, timing, the event simulator, workload replay and experiment analysis. FastAPI and Uvicorn serve the API, HTTPX transports streamed events, Pydantic validates input, and Streamlit presents the measurements. llama.cpp tokenizes text, runs the transformer, allocates the KV cache, schedules internal batches and samples tokens. NVIDIA supplies device telemetry.

The service targets a single trusted user and one API process. Its bounded in-memory history resets on restart. Next experiments could calibrate job estimates with observed prefill and decode rates, sweep context sizes and compare multiple backend slots. [Architecture and API](docs/architecture.md) · [Scheduling](docs/scheduling.md) · [Technical explanations](docs/technical_explanations.md) · [Interview guide](docs/interview_questions.md) · [Limitations](docs/limitations.md)

The MIT license covers the InferOS source. Model files and external binaries retain their respective licenses.
