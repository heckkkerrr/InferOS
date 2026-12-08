"""Matched deterministic simulator traces and representative live GPU trials."""
import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path
import random

from app.core.scheduler import estimate
from app.schemas import Schedule
from benchmarks.runner import POLICIES, run, write_json
from benchmarks.workload import Experiment, fingerprint, make_trace
from scheduler_sim.engine import Arrival, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    out = Path("reports/audit")
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for workload in ("short-heavy", "long-heavy", "mixed", "bursty", "sustained-overload"):
        config = Experiment(count=200, workload=workload, arrival="poisson",
                            rate=40 if workload == "sustained-overload" else 6, max_tokens=128)
        items = make_trace(config)
        rng = random.Random(config.seed)
        jobs = [Arrival(at, estimate(len(spec.prompt), spec.max_tokens),
                        estimate(len(spec.prompt), spec.max_tokens) / 160 * rng.uniform(.65, 1.35))
                for at, spec in items]
        write_json(out / f"{workload}-trace.json", {"seed": config.seed, "jobs": [asdict(j) for j in jobs]})
        for policy in POLICIES:
            result = simulate(jobs, Schedule(policy=policy))
            result.update(workload=workload, seed=config.seed, trace_sha256=fingerprint(items))
            write_json(out / f"{workload}-{policy}.json", result)
            summaries.append({k: v for k, v in result.items() if k not in {"rows", "queue_trace"}})
    write_json(out / "simulation-comparison.json", summaries)
    if args.live:
        for workload in ("mixed", "bursty", "sustained-overload"):
            config = Experiment(count=48 if workload == "sustained-overload" else 16,
                                concurrency=64 if workload == "sustained-overload" else 8,
                                trials=2, warmup=1, workload=workload, max_tokens=48,
                                rate=100 if workload == "sustained-overload" else 5)
            print(workload, asyncio.run(run(config, args.url)), flush=True)


if __name__ == "__main__":
    main()
