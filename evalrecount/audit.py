"""Run an audit and write a receipt that anyone can re-derive without running the model."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Callable, Iterable, Iterator

from . import __version__, verdicts
from .record import Outcome, Record, RecordError
from .seeds import Beacon, audit_order, round_for

ALPHA = 0.05
SCHEMA = 1
Runner = Callable[[Iterable[str]], Iterator[Outcome]]


def judge(record: Record, items: list[dict], order: list[int], margin: float) -> dict:
    size, log = len(record.items), [record.items[i].passed for i in order[: len(items)]]
    score, score_items = verdicts.score(log, [item["passed"] for item in items], size, margin)
    result = {"score": score.value, "score_items": score_items}
    if items and "distance" in items[0]:
        model, model_items = verdicts.model([item["distance"] for item in items], size)
        result |= {"model": model.value, "model_items": model_items}
    return result


def _outcomes_sha256(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _settled(result: dict) -> bool:
    return all(value != "CANNOT TELL" for name, value in result.items() if not name.endswith("_items"))


def _require_the_one_order(beacon: Beacon, record: Record) -> None:
    if beacon.round is not None and beacon.round != round_for(record.published):
        raise RecordError(f"the order must come from drand round {round_for(record.published)}, the first after the midnight UTC that follows this log")


def run(record: Record, runner: Runner, beacon: Beacon, stack: dict, *, margin: float = verdicts.MARGIN, max_items: int | None = None, full: bool = False,
        progress: Callable[[int, dict], None] = lambda used, result: None, keep: Callable[[str, Outcome], None] = lambda key, outcome: None) -> dict:
    record.require_consistent_claim()
    _require_the_one_order(beacon, record)
    order = audit_order(record.log_sha256, beacon, len(record.items))
    keys = [record.items[i].key for i in order[:max_items]]
    items, result = [], {"score": "CANNOT TELL"}
    with closing(runner(keys)) as outcomes:
        for key, outcome in zip(keys, outcomes):
            keep(key, outcome)
            item = {"key": key, "passed": outcome.passed, "response_sha256": hashlib.sha256(outcome.text.encode()).hexdigest()}
            if outcome.distance is not None:
                item["distance"] = round(outcome.distance, 4)
            items.append(item)
            result = judge(record, items, order, margin)
            progress(len(items), result)
            if _settled(result) and not full:
                break
    return {
        "receipt_schema": SCHEMA,
        "evalrecount": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "record": record.summary(),
        "not_stated_in_record": record.missing(),
        "scorer_revision": record.recipe.get("scorer_revision") if record.kind == "generation" else None,
        "seed": asdict(beacon),
        "settings": {"margin": margin, "alpha": ALPHA},
        "stack": stack,
        "verdict": result,
        "outcomes": {"run": len(items), "passed": sum(item["passed"] for item in items), "sha256": _outcomes_sha256(items)},
        "items": items,
    }


def verify(receipt: dict, record: Record) -> None:
    """Raise unless the receipt follows from the record, its beacon value and its own item outcomes.

    This cannot show that the model was really run. Only a second person running the audit can.
    """
    record.require_consistent_claim()
    record.require_no_repeats()
    if receipt["record"] != record.summary():
        raise RecordError("receipt was made for a different log or a different announced score")
    settings = {name: receipt["settings"].get(name) for name in ("margin", "alpha")}
    if settings != {"margin": verdicts.MARGIN, "alpha": ALPHA}:
        raise RecordError(f"receipt does not use the standard margin and error limit: {settings}")
    listed = receipt["items"]
    if receipt["outcomes"] != {"run": len(listed), "passed": sum(item["passed"] for item in listed), "sha256": _outcomes_sha256(listed)}:
        raise RecordError("the outcomes do not match the list of items")
    beacon = Beacon(**receipt["seed"])
    _require_the_one_order(beacon, record)
    order = audit_order(record.log_sha256, beacon, len(record.items))
    expected = [record.items[i].key for i in order[: len(receipt["items"])]]
    if expected != [item["key"] for item in receipt["items"]]:
        raise RecordError("items are not in the order the seed gives")
    if judge(record, receipt["items"], order, receipt["settings"]["margin"]) != receipt["verdict"]:
        raise RecordError("verdict does not follow from the listed outcomes")
