"""Audit order that neither the author of a log nor its checker can choose.

The seed mixes the log's hash with a drand beacon value. The author cannot place fake items
at the end, because the beacon value did not exist when the log was published. The checker
cannot pick a lucky order either: the beacon is the first one after the next midnight UTC,
counted from the commit that last changed the log, so every checker of a log gets one order.
"""
from __future__ import annotations

import hashlib
import json
import random
import secrets
import urllib.request
from dataclasses import dataclass

DRAND = "https://api.drand.sh"
GENESIS, PERIOD = 1595431050, 30
DAY = 86400


@dataclass(frozen=True)
class Beacon:
    source: str
    round: int | None
    value: str

    @property
    def unix_time(self) -> int | None:
        return None if self.round is None else GENESIS + (self.round - 1) * PERIOD


def round_for(log_published: int) -> int:
    """The first drand round at or after the midnight UTC that follows the log."""
    midnight = (log_published // DAY + 1) * DAY
    return -((GENESIS - midnight) // PERIOD) + 1


def drand(round_number: int) -> Beacon:
    with urllib.request.urlopen(f"{DRAND}/public/{round_number}", timeout=20) as reply:
        body = json.load(reply)
    return Beacon("drand", body["round"], body["randomness"])


def local_nonce() -> Beacon:
    return Beacon("chosen-by-checker", None, secrets.token_hex(32))


def audit_order(log_sha256: str, beacon: Beacon, size: int) -> list[int]:
    seed = hashlib.sha256(f"{log_sha256}:{beacon.value}".encode()).hexdigest()
    order = list(range(size))
    random.Random(seed).shuffle(order)
    return order
