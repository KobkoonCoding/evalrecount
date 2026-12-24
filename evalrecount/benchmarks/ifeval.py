"""IFEval, scored with Google's evaluator."""
from __future__ import annotations

import sys
from pathlib import Path

import nltk

from ..files import fetch
from . import Example, by_prompt, require_file

sys.path.insert(0, str(Path(__file__).parents[1] / "_vendor"))
from instruction_following_eval import evaluation_lib, instructions_util  # noqa: E402

REVISION = "cd1487a47bbe6d08ab025cd7a522ca3da0c79a58"
METRIC = "prompt_level_strict"
VERDICTS = "strict"
INPUT_URL = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval/data/input_data.jsonl"


def _sentence_model():
    """The evaluator asks NLTK for a pickled sentence model. The same model ships as plain tables, which NLTK now requires."""
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    return nltk.tokenize.PunktTokenizer("english")


def load_inputs(data: Path, expected_sha256: str) -> dict[str, Example]:
    sentences = _sentence_model()
    instructions_util._get_sentence_tokenizer = lambda: sentences
    path = fetch(INPUT_URL, data / "inputs" / "ifeval.jsonl")
    require_file(path, expected_sha256)
    return by_prompt(Example(e.prompt, e) for e in evaluation_lib.read_prompt_list(str(path)))


def passed(example: Example, response: str) -> bool:
    return bool(evaluation_lib.test_instruction_following_strict(example.scoring, {example.prompt: response}).follow_all_instructions)
