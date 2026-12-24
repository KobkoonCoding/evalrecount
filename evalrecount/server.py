"""Greedy generation through a llama-server program, for models newer than the Python bindings."""
from __future__ import annotations

import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from .prompting import PROMPT_ROOM, Completion, render_template

START_LIMIT = 300
ANSWER_LIMIT = 3600
GREEDY = {"temperature": 0, "samplers": ["temperature"], "repeat_penalty": 1.0, "presence_penalty": 0, "frequency_penalty": 0, "dry_multiplier": 0}
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ServerEngine:
    """Starts the program on this machine only, and stops it on close."""

    def __init__(self, program: Path, model: Path, *, template: str, template_values: Mapping[str, object] | None = None, slots: int = 8, gpu_layers: int = 99, max_new_tokens: int = 2048):
        self._url = f"http://127.0.0.1:{_free_port()}"
        self.slots, self.limit = slots, max_new_tokens
        command = [str(program), "-m", str(model), "-ngl", str(gpu_layers), "-np", str(slots), "-c", str(slots * (max_new_tokens + PROMPT_ROOM)),
                   "--host", "127.0.0.1", "--port", self._url.rpartition(":")[2]]
        self._log = tempfile.NamedTemporaryFile(prefix="evalrecount-server-", suffix=".log", delete=False)
        self._process = subprocess.Popen(command, stdout=self._log, stderr=subprocess.STDOUT)
        try:
            self._wait()
            self._bos = self._call("/props").get("bos_token") or ""
        except BaseException:
            self.close()
            raise
        self._template, self._values = render_template(template), dict(template_values or {})

    def _wait(self) -> None:
        deadline = time.time() + START_LIMIT
        while time.time() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {self._process.returncode} before it was ready; see {self._log.name}")
            try:
                if self._call("/health").get("status") == "ok":
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        raise RuntimeError(f"llama-server was not ready in time; see {self._log.name}")

    def _call(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self._url + path, data, {"Content-Type": "application/json"})
        with LOCAL.open(request, timeout=ANSWER_LIMIT) as reply:
            return json.load(reply)

    def prompt_tokens(self, prompt: str) -> list[int]:
        text = self._template.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True, bos_token=self._bos, **self._values)
        tokens = self._call("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
        if not 0 < len(tokens) <= PROMPT_ROOM:
            raise RuntimeError(f"prompt has {len(tokens)} tokens; the limit is {PROMPT_ROOM}")
        return tokens

    def _answer(self, prompt: str) -> Completion:
        body = {"prompt": self.prompt_tokens(prompt), "n_predict": self.limit, "cache_prompt": False} | GREEDY
        try:
            reply = self._call("/completion", body)
        except (OSError, HTTPException):
            if self._process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {self._process.returncode}; see {self._log.name}") from None
            reply = self._call("/completion", body)
        return Completion(reply["content"], reply["tokens_predicted"], reply.get("stop_type") == "eos")

    def generate(self, prompts: Iterable[str]) -> Iterator[Completion]:
        pool = ThreadPoolExecutor(self.slots)
        try:
            yield from pool.map(self._answer, prompts)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def close(self) -> None:
        self._process.terminate()
        try:
            self._process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._log.close()
