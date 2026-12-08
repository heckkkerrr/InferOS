import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder: Path, summary: dict) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    latency, queue, speed, memory, fairness, errors = axes.flat
    for policy, color in zip(("fifo", "sejf", "aging", "adaptive"), ("#2166ac", "#b35806", "#17845d", "#8054ad")):
        times, waits = [], []
        group = [r for r in summary["trials"] if r["policy"] == policy]
        for trial in group:
            raw = json.loads((folder / f"{policy}-{trial['trial']}.json").read_text(encoding="utf8"))
            good = [r for r in raw["rows"] if not r["error"]]
            times.extend(r["client_latency_s"] for r in good)
            waits.extend(r["record"]["queue_s"] for r in good)
            samples = [s for s in raw["gpu"] if s.get("used_mib") is not None]
            if samples:
                from datetime import datetime
                origin = datetime.fromisoformat(raw["started_utc"])
                seconds = [(datetime.fromisoformat(s["utc"]) - origin).total_seconds() for s in samples]
                memory.plot(seconds, [s["used_mib"] for s in samples], ".-", color=color, alpha=.65)
        for ax, values in ((latency, times), (queue, waits)):
            if values:
                ax.step(sorted(values), [(i+1)/len(values) for i in range(len(values))],
                        where="post", color=color, label=policy)
        for ax, key in ((speed, "rps"), (fairness, "jain_service_fraction"), (errors, "error_rate")):
            for r in group:
                if r[key] is not None:
                    ax.scatter(policy, r[key], color=color, alpha=.7)
    if latency.lines:
        latency.legend()
    if not memory.lines:
        memory.text(.5, .5, "No VRAM samples in trial windows", ha="center", transform=memory.transAxes)
    for ax, title, x, y in [
        (latency, "Client latency", "Seconds", "Cumulative fraction"),
        (queue, "Application queue wait", "Seconds", "Cumulative fraction"),
        (speed, "Completed throughput", "Admission policy", "Requests / second"),
        (memory, "Device memory", "Seconds since trial start", "MiB used"),
        (fairness, "Jain fairness", "Admission policy", "Service fraction index"),
        (errors, "Errors and rejections", "Admission policy", "Fraction of attempts")]:
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.grid(alpha=.16)
    figure.suptitle(f"InferOS  |  {summary['kind']}  |  {summary['model']}")
    figure.savefig(folder / "comparison.png", dpi=140)
    plt.close(figure)
