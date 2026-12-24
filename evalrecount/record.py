"""A published score: the claim, its per-item log, and the recipe needed to run it again."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Collection, Mapping

ROUNDING = 0.0005

COMMON = {"model": "model name", "revision": "model revision", "precision": "numeric precision", "scorer_revision": "scorer version", "weights_sha256": "hash of the weights"}
REQUIRED = {
    "generation": COMMON | {
        "template_sha256": "prompt template",
        "input_sha256": "benchmark input file",
        "max_new_tokens": "maximum output length",
        "greedy": "sampling settings",
    },
    "likelihood": COMMON | {"input_tokens": "exact input tokens", "answer_key": "answer key"},
}


class RecordError(ValueError):
    pass


@dataclass(frozen=True)
class Item:
    key: str
    passed: bool
    response_sha256: str | None = None


@dataclass(frozen=True)
class Outcome:
    """One re-run item. `distance` compares log-probabilities with the log, where the log has them."""

    passed: bool
    text: str
    distance: float | None = None


@dataclass(frozen=True)
class Record:
    name: str
    source: str
    source_commit: str
    metric: str
    claimed: float
    items: tuple[Item, ...]
    log_sha256: str
    published: int
    recipe: Mapping[str, object] = field(default_factory=dict)
    kind: str = "generation"

    @property
    def log_mean(self) -> float:
        return sum(item.passed for item in self.items) / len(self.items)

    def missing(self) -> list[str]:
        return [label for name, label in REQUIRED[self.kind].items() if self.recipe.get(name) in (None, "")]

    def summary(self) -> dict:
        return {"name": self.name, "source": self.source, "source_commit": self.source_commit, "metric": self.metric, "claimed": self.claimed, "items": len(self.items), "log_sha256": self.log_sha256}

    def require_no_repeats(self) -> None:
        if len({item.key for item in self.items}) != len(self.items):
            raise RecordError("the log lists some items more than once")

    def require_whole_benchmark(self, benchmark_keys: Collection[str]) -> None:
        """A log that repeats easy items or leaves out hard ones has an honest mean and a false score."""
        self.require_no_repeats()
        keys = [item.key for item in self.items]
        if set(keys) != set(benchmark_keys):
            raise RecordError(f"the log covers {len(keys)} items that are not exactly the {len(benchmark_keys)} of the benchmark")

    def require_consistent_claim(self) -> None:
        if abs(self.log_mean - self.claimed) > ROUNDING:
            raise RecordError(
                f"announced score {self.claimed:.4f} does not match the log, whose mean is {self.log_mean:.4f}"
            )
