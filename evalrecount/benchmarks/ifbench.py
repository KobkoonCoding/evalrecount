"""IFBench, scored with Ai2's evaluator."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from ..files import fetch
from . import Example, by_prompt, require_file

REVISION = "36e538d6c7fd293a810c662db36f2e359f87855d"
METRIC = "prompt_level_loose"
VERDICTS = "loose"
DATA_REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
INPUT_URL = f"https://huggingface.co/datasets/allenai/IFBench_test/resolve/{DATA_REVISION}/data/train-00000-of-00001.parquet"

_FOLDER = Path(__file__).parents[1] / "_vendor" / "ifbench_eval"


def _evaluator():
    """Ai2's evaluator is a loose file named like Google's, so it gets a name of its own here."""
    sys.path.insert(0, str(_FOLDER))
    spec = importlib.util.spec_from_file_location("ifbench_evaluation_lib", _FOLDER / "evaluation_lib.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluator = _evaluator()


def load_inputs(data: Path, expected_sha256: str) -> dict[str, Example]:
    """Published records hash the inputs as JSON lines with sorted keys, not as the parquet file on the Hub."""
    import pyarrow.parquet as pq

    lines = data / "inputs" / "ifbench.jsonl"
    if not lines.exists():
        rows = pq.read_table(fetch(INPUT_URL, data / "inputs" / "ifbench.parquet")).to_pylist()
        partial = lines.with_suffix(".part")
        partial.write_bytes("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode())
        partial.replace(lines)
    require_file(lines, expected_sha256)
    return by_prompt(_example(json.loads(line)) for line in lines.read_text("utf-8").splitlines())


def _example(row: dict) -> Example:
    kwargs = [{name: value for name, value in (given or {}).items() if value is not None} for given in row["kwargs"]]
    return Example(row["prompt"], evaluator.InputExample(row["key"], row["instruction_id_list"], row["prompt"], kwargs))


def passed(example: Example, response: str) -> bool:
    return bool(evaluator.test_instruction_following_loose(example.scoring, {example.prompt: response}).follow_all_instructions)
