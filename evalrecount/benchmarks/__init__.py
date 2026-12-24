"""Benchmarks this tool can score. Each one uses its authors' own scorer, unmodified, at a fixed revision.

Examples are keyed by the SHA-256 of their prompt, because that is what published logs agree on.
"""
from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Iterable

import langdetect
import nltk

from ..record import RecordError

NAMES = ("ifeval", "ifbench")


@dataclass(frozen=True)
class Example:
    prompt: str
    scoring: object


def prompt_id(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def by_prompt(examples: Iterable[Example]) -> dict[str, Example]:
    return {prompt_id(example.prompt): example for example in examples}


def require_file(path: Path, expected_sha256: str) -> None:
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != expected_sha256:
        raise RecordError(f"benchmark input differs from the record: {found[:12]} is not {expected_sha256[:12]}")


def load(name: str, data: Path) -> ModuleType:
    """Both scorers read NLTK tables and both use a language detector that is random until seeded."""
    name = name.lower()
    if name not in NAMES:
        raise RecordError(f"this tool cannot score {name}; it can score {' and '.join(NAMES)}")
    langdetect.DetectorFactory.seed = 0
    tables = data / "nltk"
    tables.mkdir(parents=True, exist_ok=True)
    if str(tables) not in nltk.data.path:
        nltk.data.path.insert(0, str(tables))
    return importlib.import_module(f".{name}", __package__)
