"""Public logs of the first Open LLM Leaderboard, 2023 to 2024."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

from ..files import HUB, fetch, read_json, sha256
from ..record import Item, Outcome, Record, RecordError
from . import Dataset, Machine, Runner


def _numbers(row: dict) -> dict:
    """Some logs hold every column as text, and to Python the text "0.0" is true."""
    return {name: json.loads(value) if isinstance(value, str) and name != "example" else value for name, value in row.items()}


class OldLeaderboardArc:
    """ARC-Challenge, 25 examples, from the public logs of the first Open LLM Leaderboard."""

    ANSWERS = f"{HUB}/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet"

    def __init__(self, dataset: Dataset, data: Path):
        import pyarrow.parquet as pq

        logs = sorted(f for f in dataset.files if "arc:challenge|25_" in f and f.endswith(".parquet"))
        if not logs:
            raise RecordError(f"{dataset.name} has no ARC-Challenge log")
        log = logs[-1]
        result = read_json(dataset.file(f"results_{log.split('/')[0]}.json", "results.json"))
        local = dataset.file(urllib.parse.quote(log), "arc.parquet")
        nested = "metrics" in pq.read_schema(local).names
        rows = pq.read_table(local, columns=["example", "input_tokens", "cont_tokens", "padded", "predictions", "metrics" if nested else "acc_norm"]).to_pylist()
        answers = pq.read_table(fetch(self.ANSWERS, data / "arc_answers.parquet")).to_pylist()
        self.answers = {f"Question: {a['question'].strip()}\nAnswer:": a for a in answers}
        self.rows = {str(i): _numbers(row) for i, row in enumerate(rows)}
        config = result["config_general"]
        self.record = Record(
            name=f"{config['model_name']} on ARC-Challenge",
            source=dataset.name,
            source_commit=dataset.commit,
            metric="acc_norm",
            claimed=result["results"]["harness|arc:challenge|25"]["acc_norm"],
            items=tuple(Item(key, bool(row["metrics"]["acc_norm"] if nested else row["acc_norm"])) for key, row in self.rows.items()),
            log_sha256=sha256(local),
            published=dataset.published(log),
            recipe={
                "model": config["model_name"], "revision": config.get("model_sha"), "precision": config.get("model_dtype"),
                "scorer_revision": config.get("lighteval_sha"), "input_tokens": "in the log", "answer_key": None,
            },
            kind="likelihood",
        )
        if sorted(row["example"].strip() for row in rows) != sorted(f"Question: {a['question'].strip()}\nAnswer:" for a in answers):
            raise RecordError("the log does not cover ARC-Challenge exactly once per question")

    def runner(self, machine: Machine) -> Runner:
        if machine.server:
            raise RecordError("this record needs log-probabilities of given answers, which only the built-in bindings provide")
        from ..engine import Engine

        def run(keys):
            engine = Engine(machine.model, slots=8, gpu_layers=machine.gpu_layers, max_new_tokens=512)
            try:
                for key in keys:
                    row = self.rows[key]
                    answer = self.answers[row["example"].strip()]
                    options = [(fed[: len(fed) - pad], tail) for fed, pad, tail in zip(row["input_tokens"], row["padded"], row["cont_tokens"])]
                    totals = engine.option_scores(options)
                    distance = sum(abs(new - old) for new, old in zip(totals, row["predictions"])) / len(totals)
                    scores = [total / len(text) for total, text in zip(totals, answer["choices"]["text"])]
                    chosen = answer["choices"]["label"][max(range(len(scores)), key=scores.__getitem__)]
                    yield Outcome(chosen == answer["answerKey"], chosen, distance)
            finally:
                engine.close()

        return run
