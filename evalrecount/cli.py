"""Command line: check a record, audit it, verify a receipt."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from itertools import chain, count
from pathlib import Path

from . import audit, verdicts, weights
from .compare import compare
from .files import HUB, fetch, sha256
from .record import Outcome, Record, RecordError
from .seeds import Beacon, drand, local_nonce, round_for
from .sources import Machine, open_source


CLOSE_CALL = 0.01


def print_record(record: Record) -> None:
    print(f"{record.name}: announced {record.claimed:.2%}, log mean {record.log_mean:.2%}, {len(record.items)} items")
    missing = record.missing()
    print("not stated in the record: " + (", ".join(missing) if missing else "nothing"))


def command_check(args) -> int:
    record = open_source(args.record, args.data).record
    print_record(record)
    record.require_consistent_claim()
    return 0


def _local_model(name: str, data: Path) -> Path:
    if Path(name).exists():
        return Path(name)
    repo, _, file = name.rpartition("/")
    return fetch(f"{HUB}/{repo}/resolve/main/{file}", data / "models" / repo / file)


class WrongModel(ValueError):
    pass


def _checked_copy(record: Record, model: Path, model_sha256: str, data: Path) -> dict | None:
    """Refuse a file that is another model. A record that does not pin its weights cannot be checked this way."""
    copy = weights.check(record.recipe, model, model_sha256, data / "weights")
    if copy is None:
        print("model file: not checked, because the record gives no hash of the weights")
        return None
    print(f"model file: {copy['verdict']} (largest difference {copy['worst_error']:.4f} over {copy['tensors']} tensors, {copy['unmatched']} without a partner)")
    if copy["verdict"] == weights.Copy.OTHER:
        raise WrongModel("the local file does not hold the model named in the record, so nothing was run")
    return copy


def _public_beacon(record: Record) -> Beacon:
    number = round_for(record.published)
    if Beacon("drand", number, "").unix_time > time.time():
        raise RecordError("this log was published today; its order is known only after the next midnight UTC")
    return drand(number)


def _program(name: str) -> Path:
    """`name` stays text until here, because Path drops the "./" that tells a file in this folder from a program on the PATH."""
    found = shutil.which(name) or shutil.which(f"{name}.exe")  # before Python 3.12, Windows needs the ending
    if found is None:
        raise argparse.ArgumentTypeError(f"no program at {name}")
    return Path(found).absolute()


def _new_receipt() -> Path:
    """An audit can take an hour, so a second one never replaces the receipt of the first."""
    names = chain(["receipt.json"], (f"receipt-{n}.json" for n in count(2)))
    return next(path for path in map(Path, names) if not path.exists())


def _engine_name(server: Path | None) -> str:
    if server is None:
        try:
            import llama_cpp  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "llama_cpp":  # it is installed, but this Python lacks something it needs
                raise RuntimeError(f"llama-cpp-python is installed but does not load: {error}") from error
            raise RuntimeError("llama-cpp-python is not installed; the readme has the install line, or use --llama-server") from None
        return f"llama-cpp-python {version('llama-cpp-python')}"
    said = subprocess.run([str(server), "--version"], capture_output=True, text=True, timeout=60)
    return "llama-server " + next((line for line in (said.stdout + said.stderr).splitlines() if "version" in line), "version unknown")


def command_audit(args) -> int:
    source = open_source(args.record, args.data)
    record = source.record
    print_record(record)
    record.require_consistent_claim()
    beacon = local_nonce() if args.offline else _public_beacon(record)
    engine = _engine_name(args.llama_server)
    model = _local_model(args.model, args.data)
    model_sha256 = sha256(model)
    copy = _checked_copy(record, model, model_sha256, args.data)
    print(f"engine: {engine}, GPU layers: {args.gpu_layers}")
    start = time.time()

    def progress(used, result):
        if used % 25 == 0:
            print(f"{used} of {len(record.items)} items, {time.time() - start:.0f} s, so far {result['score']}", flush=True)

    def keep(key: str, outcome: Outcome) -> None:
        if args.answers:
            with open(args.answers, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"key": key, "passed": outcome.passed, "text": outcome.text}) + "\n")

    stack = {"engine": engine, "platform": platform.platform(), "auditor": args.auditor, "model_file": model.name, "model_sha256": model_sha256, "weights": copy, "gpu_layers": args.gpu_layers, "slots": 1 if record.kind == "likelihood" else args.slots}
    runner = source.runner(Machine(model, args.slots, args.gpu_layers, args.llama_server))
    receipt = audit.run(record, runner, beacon, stack, max_items=args.max_items, full=args.full, progress=progress, keep=keep)
    out = args.out or _new_receipt()
    out.write_text(json.dumps(receipt, indent=1), "utf-8")
    done, verdict = receipt["outcomes"], receipt["verdict"]
    print(f"re-run: {done['passed']} of {done['run']} items passed, {time.time() - start:.0f} s")
    if "model" in verdict:
        print(f"log-probabilities against the log: {verdict['model']}")
    print(f"VERDICT {verdict['score']} after {verdict['score_items']} of {len(record.items)} items -> {out}")
    if done["run"] == len(record.items):
        away = verdicts.answers_from_the_limit(sum(item.passed for item in record.items), done["passed"], len(record.items))
        if away <= CLOSE_CALL * len(record.items):
            print(f"close call: {away} other answer{'s' if away > 1 else ''} would have put the full count across the limit, and a different --slots can change that many")
    return 0


def command_verify(args) -> int:
    receipt = json.loads(args.receipt.read_text("utf-8"))
    record = open_source(args.record, args.data, receipt["record"]["source_commit"]).record
    audit.verify(receipt, record)
    seed = receipt["seed"]
    if seed["round"] is None and not args.accept_offline:
        raise RecordError("the checker chose the seed; use --accept-offline if you trust them")
    if seed["round"] is None:
        print("receipt is consistent with itself, but the checker chose the seed")
    elif drand(seed["round"]) != Beacon(**seed):
        raise RecordError("the beacon value is not the one drand published")
    else:
        print(f"receipt is consistent with itself; order comes from drand round {seed['round']}. This does not prove the model was run.")
    return 0


def command_compare(args) -> int:
    first, second = (json.loads(path.read_text("utf-8")) for path in (args.first, args.second))
    found = compare(first, second)
    print(f"{first['record']['name']}: announced {first['record']['claimed']:.2%}")
    for receipt, passed in ((first, found.first), (second, found.second)):
        print(f"{receipt['stack'].get('model_file')}: {passed} of {found.items} = {passed / found.items:.2%}, {receipt['verdict']['score']}")
    print(f"second minus first: {100 * found.difference:+.1f} points, 95% interval {100 * found.low:+.1f} to {100 * found.high:+.1f}, {found.changed} questions changed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalrecount", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("evalrecount-data"), help="folder for everything this tool downloads")
    commands = parser.add_subparsers(required=True)
    check = commands.add_parser("check", help="read a record, no model needed")
    check.set_defaults(run=command_check)
    run = commands.add_parser("audit", help="re-run a random sample and give a verdict")
    run.add_argument("--model", required=True, help="a GGUF file on this machine, or owner/repo/file on Hugging Face")
    run.add_argument("--llama-server", type=_program, help="use this llama-server program instead of the Python bindings")
    run.add_argument("--slots", type=int, default=16, help="prompts answered at the same time")
    run.add_argument("--gpu-layers", type=int, default=99, help="layers of the model to put on the GPU; 0 leaves the GPU out")
    run.add_argument("--max-items", type=int, help="stop after this many items, for a quick look; the verdict is then often CANNOT TELL")
    run.add_argument("--full", action="store_true", help="run every item even after the verdict is clear")
    run.add_argument("--offline", action="store_true", help="use a local random seed; the receipt says so")
    run.add_argument("--auditor", help="name to put in the receipt")
    run.add_argument("--answers", type=Path, help="also save every answer to this file")
    run.add_argument("--out", type=Path, help="where to write the receipt; without it, receipt.json or the next free name")
    run.set_defaults(run=command_audit)
    verify = commands.add_parser("verify", help="re-derive a receipt without running the model")
    verify.add_argument("receipt", type=Path)
    verify.add_argument("--accept-offline", action="store_true", help="accept a receipt whose order the checker chose")
    verify.set_defaults(run=command_verify)
    both = commands.add_parser("compare", help="two full receipts for one record, for example a full and a 4-bit file")
    both.add_argument("first", type=Path)
    both.add_argument("second", type=Path)
    both.set_defaults(run=command_compare)
    for command in (check, run, verify):
        command.add_argument("record", help="dataset on Hugging Face, for example AlElG/LFM2.5-230M-IFBench")
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except RecordError as error:
        print(f"{'RECEIPT REFUSED' if args.run in (command_verify, command_compare) else 'CANNOT RE-RUN'}: {error}", file=sys.stderr)
        return 3
    except (ValueError, OSError, RuntimeError) as error:
        print(f"evalrecount: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
