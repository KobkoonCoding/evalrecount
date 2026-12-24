"""The receipts in examples/ were made on Windows. Every system must read them the same way, without the network."""
import json
from pathlib import Path

import pytest

from evalrecount import audit, verdicts
from evalrecount.seeds import Beacon, audit_order

RECEIPTS = sorted((Path(__file__).parents[1] / "examples").glob("*.json"))


def test_there_are_examples():
    assert len(RECEIPTS) == 7


@pytest.mark.parametrize("path", RECEIPTS, ids=lambda path: path.stem)
def test_outcomes_match_the_list_of_items(path):
    receipt = json.loads(path.read_text("utf-8"))
    items = receipt["items"]
    assert receipt["outcomes"] == {"run": len(items), "passed": sum(item["passed"] for item in items), "sha256": audit._outcomes_sha256(items)}


def test_a_seed_gives_the_same_order_on_every_system():
    """The keys of this receipt are row numbers, so its order can be derived without the log."""
    receipt = json.loads(next(path for path in RECEIPTS if "ARC" in path.name).read_text("utf-8"))
    order = audit_order(receipt["record"]["log_sha256"], Beacon(**receipt["seed"]), receipt["record"]["items"])
    assert [item["key"] for item in receipt["items"]] == [str(i) for i in order[: len(receipt["items"])]]


def test_two_runs_of_the_4_bit_file_fall_on_either_side_of_the_limit():
    """Same file, same questions, same machine. Only the number of questions answered at the same time differs."""
    runs = {path.stem.rpartition(".Q4_0")[2]: json.loads(path.read_text("utf-8")) for path in RECEIPTS if ".Q4_0" in path.name}
    assert {(run["stack"]["slots"], run["outcomes"]["passed"], run["verdict"]["score"]) for run in runs.values()} == {
        (16, 111, "NOT REPRODUCED ON THIS STACK"), (8, 112, "HOLDS")}
    assert [verdicts.answers_from_the_other_verdict(120, passed, 300) for passed in (110, 111, 112, 125)] == [2, 1, 1, 14]
