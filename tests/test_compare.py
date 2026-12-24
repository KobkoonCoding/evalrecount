import pytest

from evalrecount.compare import compare
from evalrecount.record import RecordError


def receipt(passed, log="a" * 64):
    return {"record": {"log_sha256": log}, "items": [{"key": str(i), "passed": p} for i, p in enumerate(passed)]}


def test_paired_difference_and_interval():
    full = [True] * 125 + [False] * 175
    small = [True] * 97 + [False] * 28 + [True] * 14 + [False] * 161
    found = compare(receipt(full), receipt(small))
    assert (found.first, found.second, found.changed) == (125, 111, 42)
    assert round(100 * found.difference, 2) == -4.67
    assert (round(100 * found.low, 1), round(100 * found.high, 1)) == (-8.9, -0.5)


def test_receipts_must_be_about_the_same_questions():
    with pytest.raises(RecordError, match="--full"):
        compare(receipt([True] * 10), receipt([True] * 9))
    with pytest.raises(RecordError, match="different logs"):
        compare(receipt([True]), receipt([True], "b" * 64))
