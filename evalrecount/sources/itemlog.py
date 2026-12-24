"""Datasets with an items.jsonl that lists every prompt by hash with its verdict, as AlElG publishes them."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .. import benchmarks
from ..files import HUB, fetch, read_json, sha256
from ..record import Item, Outcome, Record, RecordError
from . import Dataset, Machine, Runner


@dataclass(frozen=True)
class Method:
    """What the publisher says about one run, whichever file it was written in."""

    benchmark: str
    model: str
    revision: str
    announced: Mapping[str, float]
    settings: Mapping[str, object]
    input_sha256: str
    scorer_revision: str
    files: Mapping[str, str] = field(default_factory=dict)
    run: str | None = None


def _from_methods(dataset: Dataset, run: str | None) -> Method:
    (benchmark, method), = read_json(dataset.file("methods.json")).items()
    with open(dataset.file("scores.csv"), encoding="utf-8", newline="") as handle:
        announced = {row["metric"]: float(row["score_0_to_1"]) for row in csv.DictReader(handle)}
    return Method(benchmark, method["repo"], method["revision"], announced, method.get("parameters", method) | {"template_date": method.get("template_date"), "dtype": method.get("dtype")},
                  method["input_sha256"], method["scorer_revision"], method.get("model_files") or method["files_sha256"])


def _from_manifest(dataset: Dataset, run: str | None) -> Method:
    made, summary = read_json(dataset.file("generation-manifest.json")), read_json(dataset.file("summary.json"))
    announced = {name: metric["passed"] / metric["total"] for name, metric in summary["metrics"].items()}
    return Method("ifbench" if summary["dataset"] == "allenai/IFBench_test" else summary["dataset"], made["model"], made["revision"], announced, made,
                  made["input_sha256"], summary["scorer_rev"], made["files_sha256"])


def _from_runs(dataset: Dataset, run: str | None) -> Method:
    scores = read_json(dataset.file("scores.json"))
    run = run or next(iter(scores["runs"]))
    if run not in scores["runs"]:
        raise RecordError(f"this record has the runs {', '.join(scores['runs'])}, not {run}")
    announced = {name: metric["passed"] / metric["total"] for name, metric in scores["runs"][run]["metrics"].items()}
    settings = scores["common_settings"]
    return Method(scores["benchmark"], scores["model"], scores["revision"], announced,
                  settings | {"do_sample": settings["decoding"] != "greedy", "template_date": settings.get("date")},
                  settings["input_sha256"], scores["scorer_revision"], run=run)


LAYOUTS = {"methods.json": _from_methods, "generation-manifest.json": _from_manifest, "scores.json": _from_runs}


def _verdict(row: dict, field_name: str) -> bool:
    found = row[field_name]
    return bool(found["prompt_pass"]) if isinstance(found, dict) else all(found)


class ItemLog:
    def __init__(self, dataset: Dataset, data: Path, run: str | None):
        reader = next((read for name, read in LAYOUTS.items() if name in dataset.files), None)
        if reader is None or "items.jsonl" not in dataset.files:
            raise RecordError(f"{dataset.name} is not laid out in a way this tool can read")
        self.data, self.dataset, self.method = data, dataset, reader(dataset, run)
        self.benchmark = benchmarks.load(self.method.benchmark, data)
        log = dataset.file("items.jsonl")
        rows = [json.loads(line) for line in log.read_text("utf-8").splitlines() if line.strip()]
        rows = [row for row in rows if row.get("thinking") in (None, self.method.run)]
        method, settings = self.method, self.method.settings
        self.record = Record(
            name=f"{method.model} on {self.benchmark.__name__.rpartition('.')[2]}" + (f", {method.run}" if method.run else ""),
            source=dataset.name,
            source_commit=dataset.commit,
            claimed=method.announced[self.benchmark.METRIC],
            metric=self.benchmark.METRIC,
            items=tuple(Item(row["prompt_sha256"], _verdict(row, self.benchmark.VERDICTS)) for row in rows),
            log_sha256=sha256(log),
            published=dataset.published("items.jsonl"),
            recipe={
                "model": method.model, "revision": method.revision, "precision": settings.get("dtype"),
                "scorer_revision": method.scorer_revision, "template_sha256": method.files.get("chat_template.jinja"),
                "weights_sha256": method.files.get("model.safetensors"), "input_sha256": method.input_sha256,
                "max_new_tokens": settings["max_new_tokens"], "greedy": not settings["do_sample"],
            },
        )

    def template_values(self) -> dict:
        values = {"current_date": self.method.settings["template_date"]} if self.method.settings.get("template_date") else {}
        return values | ({"enable_thinking": self.method.run == "on"} if self.method.run in ("on", "off") else {})

    def runner(self, machine: Machine) -> Runner:
        recipe = self.record.recipe
        template = fetch(f"{HUB}/{recipe['model']}/resolve/{recipe['revision']}/chat_template.jinja", self.dataset.folder / "template.jinja")
        if recipe["template_sha256"] not in (None, sha256(template)):
            raise RecordError("the prompt template is not the one in the record")
        if not recipe["greedy"]:
            raise RecordError("the record used random sampling; this tool only repeats greedy runs")
        if recipe["scorer_revision"] != self.benchmark.REVISION:
            raise RecordError("the record names a scorer version this tool does not carry")
        inputs = self.benchmark.load_inputs(self.data, recipe["input_sha256"])
        self.record.require_whole_benchmark(inputs)
        options = dict(template=template.read_text("utf-8"), template_values=self.template_values(), slots=machine.slots, gpu_layers=machine.gpu_layers, max_new_tokens=recipe["max_new_tokens"])

        def run(keys: Iterable[str]):
            """The engine starts with the first question, so an audit that never starts leaves nothing running."""
            engine = _engine(machine, options)
            keys = list(keys)
            try:
                for example in inputs.values():
                    engine.prompt_tokens(example.prompt)
                for key, done in zip(keys, engine.generate(inputs[key].prompt for key in keys)):
                    yield Outcome(self.benchmark.passed(inputs[key], done.text), done.text)
            finally:
                engine.close()

        return run


def _engine(machine: Machine, options: dict):
    if machine.server:
        from ..server import ServerEngine
        return ServerEngine(machine.server, machine.model, **options)
    from ..engine import Engine
    return Engine(machine.model, **options)
