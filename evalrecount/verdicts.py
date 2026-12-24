"""What an audit can say, and nothing more."""
from __future__ import annotations

from enum import Enum
from math import floor
from typing import Sequence

from .sequential import Side, mean_side

MARGIN = 0.03
SAME_MODEL_DISTANCE = 1.044


class Score(str, Enum):
    HOLDS = "HOLDS"
    NOT_REPRODUCED = "NOT REPRODUCED ON THIS STACK"
    CANNOT_TELL = "CANNOT TELL"


class Model(str, Enum):
    SAME = "SAME MODEL"
    DIFFERENT = "DIFFERENT MODEL"
    CANNOT_TELL = "CANNOT TELL"


def score(log: Sequence[bool], rerun: Sequence[bool], population: int, margin: float = MARGIN, alpha: float = 0.05) -> tuple[Score, int]:
    """Would a full re-run on this stack score more than claim - margin?"""
    side, used = mean_side([(int(new) - int(old) + 1) / 2 for old, new in zip(log, rerun)], population, (1 - margin) / 2, alpha)
    return {Side.ABOVE: Score.HOLDS, Side.BELOW: Score.NOT_REPRODUCED, Side.OPEN: Score.CANNOT_TELL}[side], used


def answers_from_the_other_verdict(log_passed: int, passed: int, items: int, margin: float = MARGIN) -> int:
    """After a full run: how many answers would have to change for the other verdict. Batch size alone can change one."""
    most_that_fails = floor(log_passed - margin * items + 1e-9)
    return passed - most_that_fails if passed > most_that_fails else most_that_fails + 1 - passed


def model(distances: Sequence[float], population: int, limit: float = SAME_MODEL_DISTANCE, alpha: float = 0.05) -> tuple[Model, int]:
    """Are most items within `limit` of the log-probabilities in the log? A value that is not a number counts as far away.

    The limit was fixed on 77 repeated runs and 100 pairs of different models with equal ARC scores,
    then tested on other models: 3 of 82 repeats and 4 of 102 pairs were called wrongly.
    Merges and fine-tunes of one base model can pass as each other.
    """
    side, used = mean_side([float(not d <= limit) for d in distances], population, 0.5, alpha)
    return {Side.BELOW: Model.SAME, Side.ABOVE: Model.DIFFERENT, Side.OPEN: Model.CANNOT_TELL}[side], used
