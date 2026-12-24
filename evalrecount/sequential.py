"""Anytime-valid test of a finite population's mean, sampling without replacement.

Two betting processes run against the same boundary. Under its null each one is a
non-negative supermartingale, so by Ville's inequality it crosses 1/alpha with
probability at most alpha, whenever sampling stops (Waudby-Smith & Ramdas, arXiv 2010.09686).
"""
from __future__ import annotations

from enum import Enum
from typing import Sequence

import numpy as np

BETS = np.linspace(0.05, 0.95, 10)
EPS = 1e-9


class Side(str, Enum):
    ABOVE = "above"
    BELOW = "below"
    OPEN = "open"


def mean_side(values: Sequence[float], population: int, boundary: float, alpha: float = 0.05) -> tuple[Side, int]:
    """Decide on which side of `boundary` the population mean lies. `values` are in [0, 1], in audit order."""
    if not 0 < boundary < 1:
        raise ValueError(f"boundary must be inside (0, 1), got {boundary}")
    higher, lower, total = np.ones(len(BETS)), np.ones(len(BETS)), 0.0
    for used, value in enumerate(values):
        rest = (population * boundary - total) / (population - used)
        if rest < -EPS:
            return Side.ABOVE, used
        if rest > 1 + EPS:
            return Side.BELOW, used
        rest = min(max(rest, EPS), 1 - EPS)
        higher *= 1 + BETS / rest * (value - rest)
        lower *= 1 - BETS / (1 - rest) * (value - rest)
        total += value
        if higher.mean() >= 1 / alpha:
            return Side.ABOVE, used + 1
        if lower.mean() >= 1 / alpha:
            return Side.BELOW, used + 1
    if len(values) == population:
        return (Side.ABOVE if total / population > boundary + EPS else Side.BELOW), population
    return Side.OPEN, len(values)
