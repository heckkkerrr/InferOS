"""Events at the same time are grouped before admission. Time units are seconds."""
import argparse
from dataclasses import asdict, dataclass
import heapq
import json
import math
import random
from statistics import mean

from app.core.scheduler import rank
from app.metrics.statistics import quantile
from app.schemas import Schedule


@dataclass(frozen=True)
class Arrival:
    at: float
    cost: float
    service: float


def trace(count: int, seed: int, rate: float = 6) -> list[Arrival]:
    if count < 1 or rate <= 0:
        raise ValueError("Positive count and arrival rate required")
    rng = random.Random(seed)
    now = 0.
    jobs = []
    for _ in range(count):
        now += rng.expovariate(rate)
        cost = rng.choice([8, 16, 32, 128])
        jobs.append(Arrival(now, cost, cost / 160 * rng.uniform(.65, 1.35)))
    return jobs


def simulate(jobs: list[Arrival], schedule: Schedule, slots: int = 1, starvation_s: float = 5) -> dict:
    if not jobs or slots < 1 or starvation_s < 0:
        raise ValueError("Expected a trace, positive slots and a nonnegative wait threshold")
    if any(not all(math.isfinite(x) for x in (j.at, j.cost, j.service)) or
           j.at < 0 or j.service <= 0 or j.cost <= 0 for j in jobs):
        raise ValueError("Invalid trace")
    arrivals = sorted(enumerate(jobs), key=lambda item: item[1].at)
    pending = {}
    busy = []
    rows = []
    depth = []
    cursor = 0
    while cursor < len(arrivals) or pending or busy:
        at = min(arrivals[cursor][1].at if cursor < len(arrivals) else math.inf,
                 busy[0] if busy else math.inf)
        while busy and busy[0] <= at:
            heapq.heappop(busy)
        while cursor < len(arrivals) and arrivals[cursor][1].at == at:
            index, job = arrivals[cursor]
            pending[index] = job
            cursor += 1
        while pending and len(busy) < slots:
            index = min(pending, key=lambda i: rank(schedule.policy, pending[i].cost,
                        pending[i].at, i, at, schedule.aging_rate, schedule.alpha))
            job = pending.pop(index)
            end = at + job.service
            heapq.heappush(busy, end)
            rows.append({"index": index, **asdict(job), "start": at, "end": end,
                         "wait": at - job.at, "latency": end - job.at})
        depth.append((at, len(pending)))
    waits = [r["wait"] for r in rows]
    efficiencies = [r["service"] / r["latency"] for r in rows]
    span = max(r["end"] for r in rows) - arrivals[0][1].at
    return {"kind": "simulation", "policy": schedule.policy, "mean_wait_s": mean(waits),
            "p50_latency_s": quantile([r["latency"] for r in rows], .5),
            "p99_latency_s": quantile([r["latency"] for r in rows], .99),
            "queue_p95_s": quantile(waits, .95), "completed": len(rows),
            "rejected": 0, "error_rate": 0,
            "p95_latency_s": quantile([r["latency"] for r in rows], .95), "max_wait_s": max(waits),
            "starvation_threshold_s": starvation_s, "above_threshold": sum(w > starvation_s for w in waits),
            "jain_service_fraction": sum(efficiencies)**2 / (len(rows) * sum(x*x for x in efficiencies)),
            "peak_pending": max(n for _, n in depth), "rps": len(rows) / span,
            "rows": rows, "queue_trace": depth}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--rate", type=float, default=6)
    parser.add_argument("--aging-rate", type=float, default=16)
    parser.add_argument("--alpha", type=float, default=1)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    jobs = trace(args.count, args.seed, args.rate)
    for policy in ("fifo", "sejf", "aging", "adaptive"):
        result = simulate(jobs, Schedule(policy=policy, aging_rate=args.aging_rate, alpha=args.alpha), args.slots)
        if not args.raw:
            del result["rows"], result["queue_trace"]
        print(json.dumps(result))


if __name__ == "__main__":
    main()
