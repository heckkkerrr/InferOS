import hashlib
import json
from pathlib import Path
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas import Generate


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    count: int = Field(12, ge=1, le=10000)
    concurrency: int = Field(4, ge=1, le=128)
    trials: int = Field(2, ge=1, le=20)
    warmup: int = Field(1, ge=0, le=50)
    seed: int = Field(42, ge=0, le=2147483647)
    arrival: Literal["burst", "fixed", "poisson"] = "burst"
    rate: float = Field(5, gt=0, le=10000)
    workload: Literal["short-prompts", "long-prompts", "short-generations", "long-generations", "mixed"] = "mixed"
    max_tokens: int = Field(48, ge=1, le=1024)
    aging_rate: float = Field(16, gt=0, le=10000)
    dataset: Path = Path(__file__).parent / "datasets/default.json"


def make_trace(config: Experiment) -> list[tuple[float, Generate]]:
    prompts = json.loads(config.dataset.read_text(encoding="utf8"))
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise ValueError("Dataset must contain a JSON array of nonblank strings")
    rng = random.Random(config.seed)
    items = []
    at = 0.
    for index in range(config.count):
        if index and config.arrival != "burst":
            at += 1 / config.rate if config.arrival == "fixed" else rng.expovariate(config.rate)
        prompt = rng.choice(prompts)
        long_prompt = config.workload == "long-prompts" or (config.workload == "mixed" and rng.random() < .3)
        if long_prompt:
            prompt = ("A local server admits requests while clients share its finite compute capacity. " * 24
                      + "\n" + prompt)
        short = config.workload == "short-generations" or (config.workload == "mixed" and rng.random() < .55)
        cap = min(config.max_tokens, 8) if short else config.max_tokens
        items.append((at, Generate(prompt=prompt, max_tokens=cap, seed=config.seed)))
    return items


def fingerprint(items: list[tuple[float, Generate]]) -> str:
    data = json.dumps([(at, item.model_dump()) for at, item in items], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()
