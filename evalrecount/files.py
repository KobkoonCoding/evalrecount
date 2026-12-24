from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "evalrecount"})
        with urllib.request.urlopen(request, timeout=120) as reply, open(partial, "wb") as out:
            expected, written = reply.headers.get("Content-Length"), 0
            while block := reply.read(1 << 22):
                written += out.write(block)
        if expected is not None and written != int(expected):
            partial.unlink()
            raise OSError(f"{url} was cut off after {written} of {expected} bytes; try again")
        partial.replace(path)
    return path


def fetch_json(url: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"User-Agent": "evalrecount", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()
