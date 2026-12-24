"""reproduce.py repeats the audit in a faster form, so the two must agree, and its files must hold what the readme says."""
import importlib.util
from pathlib import Path

import numpy as np

from evalrecount.seeds import Beacon, audit_order
from evalrecount.sequential import Side, mean_side

SPEC = importlib.util.spec_from_file_location("reproduce", Path(__file__).parents[1] / "reproduce.py")
reproduce = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce)


def test_the_fast_simulation_decides_like_the_tool():
    rng = np.random.default_rng(5)
    for drop in (0.0, 0.03, 0.08):
        values = (reproduce.differences_at_the_limit(0.1, drop) + 1) / 2
        orders = np.array([rng.permutation(values) for _ in range(20)])
        assert reproduce.sides(orders, 0.485).tolist() == [mean_side(order, 1000, 0.485)[0] is Side.ABOVE for order in orders]


def test_the_stored_coverage_is_what_the_readme_says(capsys):
    reproduce.print_coverage()
    assert "7,055 sets, 200 drawn at random, 180 can be read, 180 of those match" in capsys.readouterr().out


def test_every_example_is_printed_with_its_file(capsys):
    found = reproduce.receipts()
    reproduce.print_receipts(found)
    printed = capsys.readouterr().out
    assert all(f"[examples/{name}.json]" in printed for name in found)


def test_the_runs_on_two_machines_differ_as_the_readme_says(capsys):
    reproduce.print_two_machines(reproduce.receipts(), reproduce.receipts("results/linux"))
    printed = capsys.readouterr().out
    assert "first 300 questions: laptop 125 right, Linux 125 right, 0 with another result" in printed
    assert "first 117 questions: laptop 31 right, Linux 29 right, 2 with another result" in printed


def test_the_random_draw_has_six_receipts_in_the_drand_order():
    drawn = reproduce.receipts("results/random")
    assert len(drawn) == 6
    for receipt in drawn.values():
        order = audit_order(receipt["record"]["log_sha256"], Beacon(**receipt["seed"]), receipt["record"]["items"])
        assert [item["key"] for item in receipt["items"]] == [str(i) for i in order[: len(receipt["items"])]]
