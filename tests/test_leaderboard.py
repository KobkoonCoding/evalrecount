"""Logs of the first Open LLM Leaderboard come in two forms: numbers, or every column as text."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evalrecount.sources import Dataset, leaderboard

QUESTIONS = ["Which is a gas?", "Which is a metal?", "Which is a star?"]
RIGHT = [1.0, 0.0, 1.0]


@pytest.mark.parametrize("as_text", [False, True])
def test_both_forms_give_the_same_record(tmp_path, monkeypatch, as_text):
    write = (lambda value: json.dumps(value)) if as_text else (lambda value: value)
    rows = [{"example": f"Question: {q}\nAnswer:", "input_tokens": write([[1, 2, 0], [1, 3, 0]]), "cont_tokens": write([[2], [3]]), "padded": write([1, 1]),
             "predictions": write([-1.5, -2.5]), "acc_norm": write(right)} for q, right in zip(QUESTIONS, RIGHT)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "arc.parquet")
    pq.write_table(pa.Table.from_pylist([{"question": q, "answerKey": "A", "choices": {"text": ["x"], "label": ["A"]}} for q in QUESTIONS]), tmp_path / "arc_answers.parquet")
    (tmp_path / "results.json").write_text(json.dumps({"config_general": {"model_name": "a/b"}, "results": {"harness|arc:challenge|25": {"acc_norm": 2 / 3}}}), "utf-8")
    monkeypatch.setattr(Dataset, "published", lambda self, path: 1_700_000_000)
    log = "2023-09-11T17-22-32/details_harness|arc:challenge|25_2023-09-11.parquet"
    source = leaderboard.OldLeaderboardArc(Dataset("open-llm-leaderboard-old/details_a__b", "c" * 40, frozenset({log}), tmp_path), tmp_path)
    assert [item.passed for item in source.record.items] == [True, False, True]
    source.record.require_consistent_claim()
    assert source.rows["0"]["input_tokens"] == [[1, 2, 0], [1, 3, 0]] and source.rows["0"]["predictions"] == [-1.5, -2.5]
