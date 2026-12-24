"""Print the numbers this project reports, and the file or the calculation behind each one.

Runs without a network and without a model: python reproduce.py
To repeat a re-run itself, use the audit command in the readme.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evalrecount import verdicts
from evalrecount.compare import compare
from evalrecount.sequential import BETS, EPS, Side, mean_side

HERE = Path(__file__).parent
ALPHA, QUESTIONS, AUDITS, BATCH = 0.05, 1000, 10_000, 1000


def receipts(folder: str = "examples") -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text("utf-8")) for path in sorted((HERE / folder).glob("*.json"))}


def print_receipts(found: dict[str, dict], folder: str = "examples") -> None:
    for name, receipt in found.items():
        record, done, verdict = receipt["record"], receipt["outcomes"], receipt["verdict"]
        rerun = f"{done['passed']} of {done['run']} = {done['passed'] / done['run']:.2%}" if done["run"] == record["items"] else f"stopped after {done['run']} of {record['items']}"
        model = f", {verdict['model']}" if "model" in verdict else ""
        print(f"   {record['name']}: announced {record['claimed']:.2%}, re-run {rerun}, {verdict['score']} after {verdict['score_items']}{model}   [{folder}/{name}.json]")


def print_two_machines(laptop: dict[str, dict], server: dict[str, dict]) -> None:
    for name, receipt in server.items():
        pairs = [(first["passed"], second["passed"]) for first, second in zip(laptop[name]["items"], receipt["items"])]
        changed = sum(first != second for first, second in pairs)
        print(f"   {receipt['record']['name']}, first {len(pairs)} questions: laptop {sum(first for first, _ in pairs)} right, Linux {sum(second for _, second in pairs)} right, {changed} with another result   [results/linux/{name}.json]")


def print_smaller_files(found: dict[str, dict]) -> None:
    print("\n2. Smaller files of one model against its full file, IFBench")
    for other in ("Q8_0", "Q4_0", "Q4_0-8-at-a-time"):
        gap = compare(found["LFM2.5-230M-IFBench.F16"], found[f"LFM2.5-230M-IFBench.{other}"])
        print(f"   {other}: {100 * gap.difference:+.1f} points, 95% interval {100 * gap.low:+.1f} to {100 * gap.high:+.1f}   [examples/LFM2.5-230M-IFBench.{other}.json]")


def print_coverage() -> None:
    coverage = json.loads((HERE / "results" / "coverage.json").read_text("utf-8"))
    read = [entry for entry in coverage["sets"] if entry["ok"]]
    same = sum(abs(entry["claimed"] - entry["mean"]) < 1e-6 for entry in read)
    print("\n3. Public logs of the first Open LLM Leaderboard")
    print(f"   {coverage['population']:,} sets, {len(coverage['sets'])} drawn at random, {len(read)} can be read, {same} of those match their announced score   [results/coverage.json]")


def differences_at_the_limit(share_changed: float, margin: float) -> np.ndarray:
    """Re-run minus log per question, with a true drop of exactly `margin`, the largest one that must not pass."""
    changed, net = round(share_changed * QUESTIONS), -round(margin * QUESTIONS)
    gained = (changed + net) // 2
    lost = gained - net
    return np.repeat([1.0, -1.0, 0.0], [gained, lost, QUESTIONS - gained - lost])


def sides(values: np.ndarray, boundary: float) -> np.ndarray:
    """What `mean_side` decides, for many audits at once. True where the audit says HOLDS."""
    audits = len(values)
    higher, lower, total = np.ones((audits, len(BETS))), np.ones((audits, len(BETS))), np.zeros(audits)
    open_, holds = np.ones(audits, bool), np.zeros(audits, bool)
    for used in range(QUESTIONS):
        rest = (QUESTIONS * boundary - total) / (QUESTIONS - used)
        holds |= open_ & (rest < -EPS)
        open_ &= (rest >= -EPS) & (rest <= 1 + EPS)
        rest = np.clip(rest, EPS, 1 - EPS)[:, None]
        step = values[:, used][:, None] - rest
        higher *= 1 + BETS / rest * step
        lower *= 1 - BETS / (1 - rest) * step
        total += values[:, used]
        up = higher.mean(1) >= 1 / ALPHA
        holds |= open_ & up
        open_ &= ~up & (lower.mean(1) < 1 / ALPHA)
        if not open_.any():
            break
    return holds


def print_error_limit() -> None:
    print(f"\n4. Simulated audits of a score that sits exactly on the {100 * verdicts.MARGIN:.0f}-point limit, {QUESTIONS:,} questions each")
    boundary = (1 - verdicts.MARGIN) / 2
    for case, share in enumerate((0.05, 0.1, 0.2)):
        values = (differences_at_the_limit(share, verdicts.MARGIN) + 1) / 2
        passed = 0
        for batch in range(AUDITS // BATCH):
            rng = np.random.default_rng(1000 * case + batch)
            orders = np.array([rng.permutation(values) for _ in range(BATCH)])
            holds = sides(orders, boundary)
            passed += int(holds.sum())
            if batch == 0 and [mean_side(order, QUESTIONS, boundary, ALPHA)[0] is Side.ABOVE for order in orders[:100]] != holds[:100].tolist():
                raise SystemExit("the fast simulation and the tool's own test disagree")
        print(f"   {share:.0%} of answers changed: {passed:,} of {AUDITS:,} = {passed / AUDITS:.1%} pass, and the promise is at most {ALPHA:.0%}")


if __name__ == "__main__":
    found = receipts()
    print("\n1. Re-runs of scores that other people published")
    print_receipts(found)
    print("\n   The same on a Linux server")
    print_two_machines(found, receipts("results/linux"))
    print("\n   Old scores drawn at random")
    print_receipts(receipts("results/random"), "results/random")
    print_smaller_files(found)
    print_coverage()
    print_error_limit()
