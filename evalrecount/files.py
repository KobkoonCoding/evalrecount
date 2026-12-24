from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
WORTH_A_LINE = 20_000_000


def open_url(url: str, body: bytes | None = None, *, timeout: int = 120):
    """The Hub answers 401 for a name that does not exist, which reads like a login problem and is mostly a typing mistake."""
    try:
        return urllib.request.urlopen(urllib.request.Request(url, body, {"User-Agent": "evalrecount", "Content-Type": "application/json"}), timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            raise OSError(f"nothing public at {url} (answer {error.code}); check the spelling") from None
        raise


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        with open_url(url) as reply, open(partial, "wb") as out:
            expected, written = reply.headers.get("Content-Length"), 0
            if int(expected or 0) > WORTH_A_LINE:
                print(f"downloading {path.name}, {int(expected) / 1e6:.0f} MB", file=sys.stderr, flush=True)
            while block := reply.read(1 << 22):
                written += out.write(block)
        if expected is not None and written != int(expected):
            partial.unlink()
            raise OSError(f"{url} was cut off after {written} of {expected} bytes; try again")
        partial.replace(path)
    return path


def fetch_json(url: str, body: dict | None = None):
    with open_url(url, None if body is None else json.dumps(body).encode(), timeout=60) as reply:
        return json.load(reply)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def read_json_lines(path: Path) -> list[dict]:
    """Text may hold characters that str.splitlines() takes for a line end, so only a newline counts."""
    return [json.loads(line) for line in path.read_text("utf-8").split("\n") if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()
