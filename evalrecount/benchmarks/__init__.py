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

TABLES = {
    "ifeval": ("tokenizers/punkt_tab",),
    "ifbench": ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords", "taggers/averaged_perceptron_tagger_eng"),
}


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


def _fetch_tables(names: Iterable[str], folder: Path) -> None:
    """NLTK neither fills nor reads a folder that a group can write to, and on Ubuntu a new folder is one."""
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o755)
    if str(folder) not in nltk.data.path:
        nltk.data.path.insert(0, str(folder))
    for name in names:
        try:
            nltk.data.find(name)
        except LookupError:
            if not nltk.download(name.rpartition("/")[2], download_dir=str(folder), quiet=True):
                raise RuntimeError(f"could not download the NLTK table {name}, which the scorer needs") from None


def load(name: str, data: Path) -> ModuleType:
    """Both scorers read NLTK tables and both use a language detector that is random until seeded."""
    name = name.lower()
    if name not in TABLES:
        raise RecordError(f"this tool cannot score {name}; it can score {' and '.join(TABLES)}")
    langdetect.DetectorFactory.seed = 0
    _fetch_tables(TABLES[name], data / "nltk")
    module = importlib.import_module(f".{name}", __package__)
    # The IFBench scorer adds an empty folder of its own, and NLTK warns about it on systems where new folders are group-writable.
    nltk.data.path[:] = [folder for folder in nltk.data.path if Path(folder).name != ".nltk_data"]
    return module
