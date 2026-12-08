from collections.abc import Sequence
from math import floor


def quantile(values: Sequence[float], probability: float) -> float | None:
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between zero and one")
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    low = floor(index)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (index - low)
