from math import isfinite

from app.schemas import Policy


def estimate(prompt_chars: int, max_tokens: int) -> float:
    """Work units. Prefill receives a smaller weight than sequential decode."""
    return max_tokens + prompt_chars / 16


def rank(policy: Policy, cost: float, arrival: float, sequence: int,
         now: float, aging_rate: float, alpha: float = 1) -> tuple[float, int]:
    if not all(isfinite(x) for x in (cost, arrival, now, aging_rate, alpha)) or cost <= 0 or alpha <= 0:
        raise ValueError("Ranking requires finite inputs, positive cost and alpha")
    wait = max(0, now - arrival)
    if policy == "fifo":
        return arrival, sequence
    if policy == "aging":
        cost -= aging_rate * wait
    elif policy == "adaptive":
        cost /= 1 + alpha * wait
    elif policy != "sejf":
        raise ValueError("Unknown scheduling policy")
    return cost, sequence
