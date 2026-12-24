"""Both vendored scorers load and score on this system. The word tables they need come from the network."""
import os

import nltk
import pytest

from evalrecount import benchmarks
from evalrecount.benchmarks import Example


@pytest.fixture
def folders_open_to_the_group():
    """The default of an ordinary Ubuntu account. NLTK refuses such folders."""
    before = os.umask(0o002)
    yield
    os.umask(before)


@pytest.mark.parametrize("name, module", [("ifeval", "evaluation_lib"), ("ifbench", "evaluator")])
def test_scorer_tells_a_good_answer_from_a_bad_one(tmp_path, folders_open_to_the_group, name, module):
    benchmark = benchmarks.load(name, tmp_path / "data")
    for table in benchmarks.TABLES[name]:
        nltk.data.find(table)
    question = getattr(benchmark, module).InputExample(1, ["punctuation:no_comma"], "Say hello without a comma.", [{}])
    example = Example(question.prompt, question)
    assert benchmark.passed(example, "Hello there")
    assert not benchmark.passed(example, "Hello, there")


def test_a_table_that_cannot_be_fetched_is_named(tmp_path, monkeypatch):
    def nowhere(name):
        raise LookupError(name)

    monkeypatch.setattr(nltk.data, "find", nowhere)
    monkeypatch.setattr(nltk, "download", lambda *args, **options: False)
    with pytest.raises(RuntimeError, match="tokenizers/punkt_tab"):
        benchmarks.load("ifeval", tmp_path)


def test_only_folders_that_hold_tables_are_searched(tmp_path):
    benchmarks.load("ifbench", tmp_path)
    assert not [folder for folder in nltk.data.path if folder.endswith(".nltk_data")]
