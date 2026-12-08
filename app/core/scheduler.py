from app.schemas import Policy


def estimate(prompt_chars: int, max_tokens: int) -> float:
    """Work units. Prefill receives a smaller weight than sequential decode."""
    return max_tokens + prompt_chars / 16


def rank(policy: Policy, cost: float, arrival: float, sequence: int,
         now: float, aging_rate: float) -> tuple[float, int]:
    if policy == "fifo":
        return arrival, sequence
    if policy == "aging":
        cost -= aging_rate * (now - arrival)
    return cost, sequence
