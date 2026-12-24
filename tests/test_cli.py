import argparse
import sys
from types import SimpleNamespace

import pytest

from evalrecount import cli, files
from evalrecount.record import Item, Outcome, Record


@pytest.fixture
def program(tmp_path, monkeypatch):
    found = tmp_path / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    found.write_bytes(b"")
    found.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    return found


def test_a_server_in_this_folder_is_found(program):
    found = cli._program("./llama-server")
    assert found.is_absolute() and found.samefile(program)


def test_a_missing_server_is_named(tmp_path):
    with pytest.raises(argparse.ArgumentTypeError, match="no program at"):
        cli._program(str(tmp_path / "llama-server"))


def test_missing_bindings_are_reported_before_the_model_is_downloaded(monkeypatch, capsys):
    record = Record("toy", "someone/toy", "c" * 40, "accuracy", 1.0, (Item("0", True),), "0" * 64, 1_700_000_000)
    monkeypatch.setattr(cli, "open_source", lambda name, data: SimpleNamespace(record=record))
    monkeypatch.setattr(cli, "_local_model", lambda name, data: pytest.fail("the model was downloaded"))
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    assert cli.main(["audit", "someone/toy", "--model", "a/b/c.gguf", "--offline"]) == 2
    assert "llama-cpp-python is not installed" in capsys.readouterr().err


def test_bindings_that_do_not_load_are_not_called_missing(tmp_path, monkeypatch):
    """Some server builds of Python have no _ctypes, which the bindings need."""
    (tmp_path / "llama_cpp.py").write_text("import a_module_this_python_lacks", "utf-8")
    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(RuntimeError, match="installed but does not load: No module named 'a_module_this_python_lacks'"):
        cli._engine_name(None)


@pytest.mark.parametrize("right, says", [(47, "close call: 1 other answer would"), (48, "close call: 1 other answer would"), (60, None)])
def test_a_full_count_next_to_the_limit_says_so(tmp_path, monkeypatch, capsys, right, says):
    monkeypatch.chdir(tmp_path)
    record = Record("toy", "someone/toy", "c" * 40, "accuracy", 0.5, tuple(Item(str(i), i < 50) for i in range(100)), "0" * 64, 1_700_000_000)
    source = SimpleNamespace(record=record, runner=lambda machine: lambda keys: (Outcome(int(key) < right, key) for key in keys))
    model = tmp_path / "toy.gguf"
    model.write_bytes(b"")
    monkeypatch.setattr(cli, "open_source", lambda name, data: source)
    monkeypatch.setattr(cli, "_engine_name", lambda server: "toy")
    assert cli.main(["audit", "someone/toy", "--model", str(model), "--offline", "--full"]) == 0
    printed = capsys.readouterr().out
    assert says in printed if says else "close call" not in printed


def test_a_second_receipt_does_not_replace_the_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("receipt.json", "receipt-2.json", "receipt-3.json"):
        assert cli._new_receipt().name == name
        (tmp_path / name).write_text("{}", "utf-8")


def test_only_a_newline_ends_a_json_line(tmp_path):
    log = tmp_path / "items.jsonl"
    log.write_bytes('{"text": "one\u2028two\u0085three"}\r\n\n{"text": "four"}\n'.encode())
    assert [row["text"] for row in files.read_json_lines(log)] == ["one\u2028two\u0085three", "four"]
