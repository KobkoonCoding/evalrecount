"""Two receipts for one log: how far apart are the two models or files, question by question?"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from .record import RecordError

Z95 = 1.96


@dataclass(frozen=True)
class Comparison:
    first: int
    second: int
    items: int
    changed: int
    difference: float
    low: float
    high: float


def compare(first: dict, second: dict) -> Comparison:
    """The interval is for the paired difference, as if the questions were a sample from many like them."""
    if first["record"]["log_sha256"] != second["record"]["log_sha256"]:
        raise RecordError("the receipts are for different logs")
    a, b = ({item["key"]: bool(item["passed"]) for item in receipt["items"]} for receipt in (first, second))
    if set(a) != set(b):
        raise RecordError("the receipts do not cover the same questions; run both audits with --full")
    size = len(a)
    gained, lost = sum(b[k] and not a[k] for k in a), sum(a[k] and not b[k] for k in a)
    difference = (gained - lost) / size
    spread = Z95 * sqrt((gained + lost) / size - difference**2) / sqrt(size)
    return Comparison(sum(a.values()), sum(b.values()), size, gained + lost, difference, difference - spread, difference + spread)
