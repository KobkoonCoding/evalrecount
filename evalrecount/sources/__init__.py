"""Places that publish per-item logs. Each source yields a Record and can run its items on a local model."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, Protocol

from ..files import HUB, fetch, fetch_json
from ..record import Outcome, Record, RecordError

Runner = Callable[[Iterable[str]], Iterator[Outcome]]


@dataclass(frozen=True)
class Machine:
    """How to run the local model. `server` is a llama-server program, or None for the built-in bindings."""

    model: Path
    slots: int
    gpu_layers: int
    server: Path | None = None


class Source(Protocol):
    record: Record

    def runner(self, machine: Machine) -> Runner: ...


@dataclass(frozen=True)
class Dataset:
    """A dataset on the Hub at one commit, so that a later reader can fetch exactly the same log."""

    name: str
    commit: str
    files: frozenset[str]
    folder: Path

    @classmethod
    def open(cls, name: str, data: Path, commit: str | None = None) -> "Dataset":
        """The newest commit, or the one a receipt names. Its owner may have edited the dataset since."""
        folder = data / "records" / name.replace("/", "__")
        info = fetch_json(f"{HUB}/api/datasets/{name}/revision/{commit or 'main'}")
        return cls(name, info["sha"], frozenset(s["rfilename"] for s in info["siblings"]), folder / info["sha"])

    def published(self, path: str) -> int:
        """When the file last changed. Later edits to other files, such as the readme, do not count."""
        found, = fetch_json(f"{HUB}/api/datasets/{self.name}/paths-info/{self.commit}", {"paths": [path], "expand": True})
        return int(datetime.fromisoformat(found["lastCommit"]["date"].replace("Z", "+00:00")).timestamp())

    def file(self, path: str, local: str | None = None) -> Path:
        return fetch(f"{HUB}/datasets/{self.name}/resolve/{self.commit}/{path}", self.folder / (local or path))


def open_source(name: str, data: Path, commit: str | None = None) -> Source:
    """`name` is a dataset on the Hub, with `:run` after it when one dataset holds several runs."""
    from .itemlog import ItemLog
    from .leaderboard import OldLeaderboardArc

    name, _, run = name.partition(":")
    dataset = Dataset.open(name, data, commit)
    try:
        if name.startswith("open-llm-leaderboard-old/details_"):
            return OldLeaderboardArc(dataset, data)
        return ItemLog(dataset, data, run or None)
    except KeyError as missing:
        raise RecordError(f"the record has no field {missing}, so this tool cannot read it") from missing
