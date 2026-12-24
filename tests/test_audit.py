import dataclasses
import random

import numpy as np
import pytest

from evalrecount import audit, verdicts
from evalrecount.record import Item, Outcome, Record, RecordError
from evalrecount.sequential import Side, mean_side
from evalrecount.seeds import Beacon, audit_order, round_for

PUBLISHED = 1_700_000_000
AFTER = Beacon("drand", round_for(PUBLISHED), "ab" * 32)


def record(passed, claimed=None, sha="0" * 64):
    items = tuple(Item(str(i), bool(p)) for i, p in enumerate(passed))
    return Record("toy", "someone/toy", "c" * 40, "accuracy", claimed if claimed is not None else sum(passed) / len(passed), items, sha, PUBLISHED)


def runner_from(outcomes, distance=None):
    return lambda keys: (Outcome(bool(outcomes[int(key)]), key, distance) for key in keys)


def test_false_certification_stays_under_five_percent_at_the_boundary():
    d = np.zeros(1000)
    d[:35], d[35:100] = 1, -1
    rng = np.random.default_rng(1)
    wrong = sum(mean_side((rng.permutation(d) + 1) / 2, 1000, 0.485)[0] is Side.ABOVE for _ in range(600))
    assert wrong / 600 <= 0.054


def test_last_items_that_fit_the_null_are_not_taken_as_evidence():
    values = [0.5] * 9 + [0.0]
    assert mean_side(values, 10, 0.45)[0] is Side.BELOW


def test_full_count_is_decided_exactly():
    assert mean_side([1, 0, 1, 1], 4, 0.7)[0] is Side.ABOVE
    assert mean_side([1, 0, 1, 1], 4, 0.8)[0] is Side.BELOW


def test_wrong_headline_stops_before_the_model_runs():
    def must_not_run(keys):
        raise AssertionError("model was called")

    with pytest.raises(RecordError, match="does not match the log"):
        audit.run(record([1, 0] * 50, claimed=0.6), must_not_run, AFTER, {})


def test_only_the_beacon_after_the_log_is_accepted():
    for other in (AFTER.round - 1, AFTER.round + 1, AFTER.round + 2880):
        with pytest.raises(RecordError, match="must come from drand round"):
            audit.run(record([1, 0] * 50), runner_from([1, 0] * 50), dataclasses.replace(AFTER, round=other), {})


def test_changing_one_logged_item_changes_the_order():
    assert audit_order("a" * 64, AFTER, 500) != audit_order("b" * 64, AFTER, 500)
    assert audit_order("a" * 64, AFTER, 500) == audit_order("a" * 64, AFTER, 500)


def test_receipt_can_be_rederived_and_tampering_is_caught():
    draw = random.Random(0)
    log = [draw.random() < 0.6 for _ in range(800)]
    rec = record(log)
    receipt = audit.run(rec, runner_from(log, distance=0.1), AFTER, {})
    assert receipt["verdict"]["score"] == "HOLDS" and receipt["verdict"]["model"] == "SAME MODEL"
    audit.verify(receipt, rec)
    receipt["items"][0]["passed"] = not receipt["items"][0]["passed"]
    receipt["verdict"]["score_items"] += 1
    with pytest.raises(RecordError):
        audit.verify(receipt, rec)
    with pytest.raises(RecordError, match="different log"):
        audit.verify(receipt, dataclasses.replace(rec, log_sha256="f" * 64))


def test_other_model_with_the_same_outcomes_is_caught_by_its_log_probabilities():
    log = [1, 0] * 400
    receipt = audit.run(record(log), runner_from(log, distance=3.0), AFTER, {})
    assert receipt["verdict"]["score"] == "HOLDS"
    assert receipt["verdict"]["model"] == "DIFFERENT MODEL"


def test_records_without_log_probabilities_get_no_verdict_on_the_model():
    log = [1, 0] * 400
    assert "model" not in audit.run(record(log), runner_from(log), AFTER, {})["verdict"]


def test_log_that_repeats_easy_items_is_refused():
    items = tuple(Item(str(i % 5), True) for i in range(100))
    rec = Record("toy", "someone/toy", "c" * 40, "accuracy", 1.0, items, "0" * 64, PUBLISHED)
    with pytest.raises(RecordError, match="more than once"):
        rec.require_whole_benchmark([str(i) for i in range(100)])


def test_log_that_leaves_out_items_is_refused():
    with pytest.raises(RecordError, match="not exactly"):
        record([1] * 90).require_whole_benchmark([str(i) for i in range(100)])


def test_log_probabilities_that_are_not_numbers_never_count_as_the_same_model():
    assert verdicts.model([float("nan")] * 50, 1000)[0] is verdicts.Model.DIFFERENT


@pytest.mark.parametrize("change", [
    lambda r: r["settings"].update(margin=0.2),
    lambda r: r["record"].update(claimed=0.99),
    lambda r: r["seed"].update(round=1),
])
def test_edited_receipts_are_refused(change):
    log = [1, 0] * 400
    receipt = audit.run(record(log), runner_from(log), AFTER, {})
    audit.verify(receipt, record(log))
    change(receipt)
    with pytest.raises(RecordError):
        audit.verify(receipt, record(log))


def test_the_beacon_is_the_first_after_the_next_midnight():
    midnight = (PUBLISHED // 86_400 + 1) * 86_400
    assert 0 <= AFTER.unix_time - midnight < 30
    assert round_for(midnight - 1) == AFTER.round and round_for(midnight) == AFTER.round + 2880
