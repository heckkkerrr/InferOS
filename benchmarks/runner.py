"""Run from the repository root against an idle, local InferOS instance."""
import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4
from urllib.parse import urlsplit

import httpx
import psutil

from app.config import Settings
from app.metrics.statistics import quantile
from app.schemas import Generate
from benchmarks.workload import Experiment, fingerprint, make_trace

POLICIES = ("fifo", "sejf", "aging", "adaptive")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


async def measured_request(client: httpx.AsyncClient, spec: Generate) -> dict:
    start = perf_counter()
    first = None
    rec = {}
    status = 0
    error = None
    try:
        async with client.stream("POST", "/generate/stream", json=spec.model_dump()) as response:
            status = response.status_code
            if status != 200:
                error = f"HTTP {status}"
                await response.aread()
                detail = response.json().get("detail")
                if isinstance(detail, dict):
                    rec = detail
            else:
                event = None
                async for line in response.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        if event == "delta" and first is None:
                            first = perf_counter() - start
                        elif event == "terminal":
                            rec = json.loads(line[6:])
                if rec.get("state") != "COMPLETED":
                    error = rec.get("error") or rec.get("state") or "Incomplete SSE"
    except (httpx.HTTPError, ValueError) as exc:
        error = type(exc).__name__
    return {"client_latency_s": perf_counter() - start, "client_ttft_s": first,
            "http_status": status, "error": error, "record": rec}


async def trial(client, items, concurrency):
    clock = perf_counter()
    iterator = iter(enumerate(items))
    results = []

    async def worker():
        for index, (planned, spec) in iterator:
            deadline = clock + planned
            while (remaining := deadline - perf_counter()) > 0:
                await asyncio.sleep(remaining)
            sent = perf_counter() - clock
            row = await measured_request(client, spec)
            results.append(dict(row, index=index, scheduled_s=planned, sent_s=sent,
                                max_tokens=spec.max_tokens, prompt_chars=len(spec.prompt)))
    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, len(items))):
            group.create_task(worker())
    return sorted(results, key=lambda r: r["index"]), perf_counter() - clock


def summarize(rows, duration):
    good = [r for r in rows if not r["error"]]
    waits = [r["record"]["queue_s"] for r in good]
    times = [r["client_latency_s"] for r in good]
    fractions = [(r["record"]["ended"] - r["record"]["started"]) / r["record"]["latency_s"]
                 for r in good if r["record"]["latency_s"] > 0]
    counts = [r["record"]["output_tokens"] for r in good]
    return {"completed": len(good), "count": len(rows), "window_s": duration, "rps": len(good) / duration,
            "rejected": sum(r.get("http_status") == 429 for r in rows),
            "failed": sum(bool(r["error"]) and r.get("http_status") != 429 for r in rows),
            "send_delay_p95_s": quantile([r["sent_s"] - r["scheduled_s"] for r in rows if "sent_s" in r], .95),
            "scheduled_latency_p95_s": quantile([r["client_latency_s"] + r["sent_s"] - r["scheduled_s"]
                                                for r in good if "sent_s" in r], .95),
            "output_tps_wall": sum(counts) / duration if counts and None not in counts else None,
            "client_p50_s": quantile(times, .5), "client_p95_s": quantile(times, .95),
            "client_p99_s": quantile(times, .99), "queue_p95_s": quantile(waits, .95),
            "max_wait_s": max(waits, default=None), "error_rate": 1 - len(good) / len(rows),
            "fairness_samples": len(fractions),
            "jain_service_fraction": sum(fractions)**2 / (len(fractions) * sum(x*x for x in fractions))
            if any(fractions) else None}


@contextmanager
def exclusive_run(root: Path, port: int):
    """The OS releases the file lock even if a benchmark process crashes."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".port-{port}.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another experiment owns this local API") from exc
        yield


async def run(config: Experiment, url="http://127.0.0.1:8000", root=Path("reports")) -> Path:
    Settings(llama_url=url)
    with exclusive_run(root, urlsplit(url).port or 80):
        return await compare(config, url, root)


async def compare(config: Experiment, url: str, root: Path) -> Path:
    items = make_trace(config)
    exp_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    out = root / exp_id
    async with httpx.AsyncClient(base_url=url, timeout=960, trust_env=False) as client:
        health = await client.get("/health")
        health.raise_for_status()
        info = health.json()
        original = (await client.get("/scheduler/status")).raise_for_status().json()
        if original["active"] or original["pending"]:
            raise RuntimeError("Run benchmarks against an idle dedicated service")
        metadata = (await client.get("/experiment/environment")).raise_for_status().json()
        metrics = (await client.get("/metrics")).raise_for_status().json()
        start_gpu = metrics["gpu"]
        out.mkdir(parents=True)
        summary = {"id": exp_id, "kind": info["backend"], "model": info["model"],
                   "config": config.model_dump(mode="json"), "trace_sha256": fingerprint(items),
                   "environment": metadata, "initial_gpu": start_gpu,
                   "sampling": {"temperature": items[0][1].temperature, "top_p": items[0][1].top_p,
                                "seed": config.seed}, "gpu_interval_s": metrics["gpu_interval"],
                   "system": {"os": platform.platform(), "python": platform.python_version(),
                              "logical_cpus": os.cpu_count(), "ram_bytes": psutil.virtual_memory().total},
                   "scheduler": {k: original[k] for k in ("slots", "capacity")}, "trials": []}
        summary["config"]["dataset"] = config.dataset.name
        try:
            for repeat in range(config.trials):
                rotation = repeat % len(POLICIES)
                for policy in POLICIES[rotation:] + POLICIES[:rotation]:
                    change = {"policy": policy, "aging_rate": config.aging_rate, "alpha": config.alpha}
                    (await client.post("/scheduler/config", json=change)).raise_for_status()
                    for i in range(config.warmup):
                        warm = await measured_request(client, items[i % len(items)][1])
                        if warm["error"]:
                            raise RuntimeError("Warm-up failed: " + warm["error"])
                    started = datetime.now(timezone.utc).isoformat()
                    # Periodically collect the bounded API history during longer trials.
                    samples = {}
                    stop = asyncio.Event()

                    async def collect():
                        while True:
                            snap = (await client.get("/metrics")).raise_for_status().json()
                            for sample in snap["gpu_history"]:
                                if sample["utc"] >= started:
                                    samples[sample["utc"]] = sample
                            if stop.is_set():
                                return
                            try:
                                await asyncio.wait_for(stop.wait(), max(.2, snap["gpu_interval"]))
                            except TimeoutError:
                                pass
                    collector = asyncio.create_task(collect())
                    try:
                        rows, duration = await trial(client, items, config.concurrency)
                    finally:
                        ended = datetime.now(timezone.utc).isoformat()
                        stop.set()
                        await collector
                    samples = {key: sample for key, sample in samples.items() if key <= ended}
                    if any(r["record"].get("policy", policy) != policy for r in rows):
                        raise RuntimeError("Admission policy changed during the measured trial")
                    result = dict(policy=policy, trial=repeat + 1, **summarize(rows, duration))
                    summary["trials"].append(result)
                    write_json(out / f"{policy}-{repeat + 1}.json", {"rows": rows, "gpu": list(samples.values()),
                                                                     "started_utc": started, "result": result})
        finally:
            (await client.post("/scheduler/config", json={k: original[k] for k in ("policy", "aging_rate", "alpha") if k in original})).raise_for_status()
    from benchmarks.plots import plot
    plot(out, summary)
    write_json(out / "summary.json", summary)
    return out


def main():
    parser = argparse.ArgumentParser()
    defaults = Experiment()
    for name in ("count", "concurrency", "trials", "warmup", "seed", "max_tokens"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("rate", "aging_rate", "alpha"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--arrival", choices=["burst", "fixed", "poisson"], default="burst")
    parser.add_argument("--workload", default=defaults.workload)
    parser.add_argument("--dataset", type=Path, default=defaults.dataset)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = vars(parser.parse_args())
    url = args.pop("url")
    print(asyncio.run(run(Experiment(**args), url)))


if __name__ == "__main__":
    main()
