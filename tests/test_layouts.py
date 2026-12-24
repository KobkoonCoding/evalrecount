"""The three ways published item logs are laid out give the same kind of record."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from evalrecount import benchmarks
from evalrecount.record import RecordError
from evalrecount.sources import Dataset, itemlog

PROMPTS = [hashlib.sha256(f"prompt {i}".encode()).hexdigest() for i in range(4)]
HASHES = {"chat_template.jinja": "a" * 64, "model.safetensors": "b" * 64}
SCORER = SimpleNamespace(__name__="evalrecount.benchmarks.ifbench", METRIC="prompt_level_loose", VERDICTS="loose", REVISION="r1")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(benchmarks, "load", lambda name, data: SCORER)
    monkeypatch.setattr(Dataset, "published", lambda self, path: 1_766_000_000)


def dataset(folder, files):
    for name, body in files.items():
        (folder / name).write_text(body if isinstance(body, str) else json.dumps(body), "utf-8")
    return Dataset("someone/log", "c" * 40, frozenset(files), folder)


def lines(rows):
    """Every row holds a character that is a line end to Python and not to JSON."""
    return "".join(json.dumps(row | {"note": "one\u2028two"}, ensure_ascii=False) + "\n" for row in rows)


def methods_layout():
    method = {"repo": "a/b", "revision": "v", "parameters": {"max_new_tokens": 2048, "do_sample": False}, "input_sha256": "i", "scorer_revision": "r1", "model_files": HASHES}
    return {"items.jsonl": lines({"prompt_sha256": p, "loose": [i < 3]} for i, p in enumerate(PROMPTS)), "methods.json": {"ifbench": method},
            "scores.csv": "metric,score_0_to_1\nprompt_level_loose,0.75\n"}


def manifest_layout():
    made = {"model": "a/b", "revision": "v", "max_new_tokens": 2048, "do_sample": False, "dtype": "bfloat16", "input_sha256": "i", "files_sha256": HASHES, "template_date": "2026-12-08"}
    summary = {"dataset": "allenai/IFBench_test", "scorer_rev": "r1", "metrics": {"prompt_level_loose": {"passed": 3, "total": 4}}}
    return {"items.jsonl": lines({"prompt_sha256": p, "loose": {"prompt_pass": i < 3}} for i, p in enumerate(PROMPTS)), "generation-manifest.json": made, "summary.json": summary}


def runs_layout():
    runs = {name: {"metrics": {"prompt_level_loose": {"passed": passed, "total": 4}}} for name, passed in (("off", 3), ("on", 4))}
    rows = [{"prompt_sha256": p, "thinking": mode, "loose": [mode == "on" or i < 3]} for mode in runs for i, p in enumerate(PROMPTS)]
    settings = {"max_new_tokens": 2048, "decoding": "greedy", "dtype": "bf16", "input_sha256": "i", "date": "2026-12-18"}
    return {"items.jsonl": lines(rows), "scores.json": {"model": "a/b", "revision": "v", "benchmark": "IFBench", "scorer_revision": "r1", "runs": runs, "common_settings": settings}}


@pytest.mark.parametrize("layout, run, pinned", [(methods_layout, None, True), (manifest_layout, None, True), (runs_layout, "off", False)])
def test_each_layout_gives_the_announced_score_and_the_recipe(tmp_path, layout, run, pinned):
    record = itemlog.ItemLog(dataset(tmp_path, layout()), tmp_path, run).record
    assert (record.claimed, record.log_mean, len(record.items)) == (0.75, 0.75, 4)
    assert record.recipe["greedy"] and record.recipe["max_new_tokens"] == 2048
    assert (record.recipe["weights_sha256"] is not None) is pinned
    assert ("prompt template" in record.missing()) is not pinned
    record.require_whole_benchmark(PROMPTS)


def test_one_dataset_can_hold_two_runs(tmp_path):
    source = dataset(tmp_path, runs_layout())
    thinking = itemlog.ItemLog(source, tmp_path, "on")
    assert thinking.record.claimed == 1.0 and thinking.template_values() == {"current_date": "2026-12-18", "enable_thinking": True}
    with pytest.raises(RecordError, match="not maybe"):
        itemlog.ItemLog(source, tmp_path, "maybe")


def test_dataset_without_an_item_log_is_refused(tmp_path):
    with pytest.raises(RecordError, match="can read"):
        itemlog.ItemLog(dataset(tmp_path, {"README.md": "scores only"}), tmp_path, None)
