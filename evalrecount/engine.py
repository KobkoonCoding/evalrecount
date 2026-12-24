"""Greedy generation with llama.cpp, several prompts at a time, results returned in input order."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import Iterable, Iterator, Mapping

import llama_cpp as lc
import numpy as np

from .prompting import PROMPT_ROOM, Completion, render_template

@dataclass
class _Slot:
    index: int
    next_token: int
    position: int
    output: list[int]
    limit: int


class Engine:
    def __init__(self, model: Path, *, template: str | None = None, template_values: Mapping[str, object] | None = None, slots: int = 8, gpu_layers: int = 99, threads: int = 6, max_new_tokens: int = 2048):
        self._quiet = lc.llama_log_callback(lambda *_: None)
        lc.llama_log_set(self._quiet, ctypes.c_void_p(0))
        lc.llama_backend_init()
        params = lc.llama_model_default_params()
        params.n_gpu_layers = gpu_layers
        self._model = lc.llama_model_load_from_file(str(model).encode(), params)
        if not self._model:
            raise RuntimeError(f"llama.cpp could not load {model}")
        self._vocab = lc.llama_model_get_vocab(self._model)
        self._size = lc.llama_vocab_n_tokens(self._vocab)
        self.slots, self.limit = slots, max_new_tokens
        context = lc.llama_context_default_params()
        context.n_seq_max = slots
        context.n_ctx = slots * (max_new_tokens + PROMPT_ROOM)
        context.n_batch = slots * PROMPT_ROOM
        context.n_threads = context.n_threads_batch = threads
        self._context = lc.llama_init_from_model(self._model, context)
        if not self._context:
            raise RuntimeError("llama.cpp could not create a context; try fewer slots")
        self._memory = lc.llama_get_memory(self._context)
        self._batch = lc.llama_batch_init(slots * PROMPT_ROOM, 0, 1)
        self._template = render_template(template) if template else None
        self._template_values = dict(template_values or {})
        self._bos = lc.llama_vocab_get_text(self._vocab, lc.llama_vocab_bos(self._vocab)).decode()

    def close(self) -> None:
        """llama.cpp logs while it shuts down, so its log callback must outlive the context. After that it gets its own back."""
        lc.llama_batch_free(self._batch)
        lc.llama_free(self._context)
        lc.llama_model_free(self._model)
        lc.llama_log_set(lc.llama_log_callback(), ctypes.c_void_p(0))

    def prompt_tokens(self, prompt: str) -> list[int]:
        text = self._template.render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True, bos_token=self._bos, **self._template_values).encode()
        room = len(text) + 8
        buffer = (lc.llama_token * room)()
        count = lc.llama_tokenize(self._vocab, text, len(text), buffer, room, False, True)
        if not 0 < count <= PROMPT_ROOM:
            raise RuntimeError(f"prompt has {count} tokens; the limit is {PROMPT_ROOM}")
        return list(buffer[:count])

    def _text(self, tokens: list[int]) -> str:
        if not tokens:
            return ""
        room = 64 * len(tokens) + 64
        buffer = ctypes.create_string_buffer(room)
        array = (lc.llama_token * len(tokens))(*tokens)
        count = lc.llama_detokenize(self._vocab, array, len(tokens), buffer, room, True, False)
        return buffer.raw[:max(count, 0)].decode("utf-8", "replace")

    def _add(self, token: int, position: int, slot: int, wants_logits: bool) -> int:
        row = self._batch.n_tokens
        self._batch.token[row], self._batch.pos[row] = token, position
        self._batch.n_seq_id[row], self._batch.seq_id[row][0] = 1, slot
        self._batch.logits[row] = wants_logits
        self._batch.n_tokens = row + 1
        return row

    def generate(self, prompts: Iterable[str], limits: Iterable[int] | None = None) -> Iterator[Completion]:
        """`limits` caps the tokens of each answer, for callers that only need answers up to a known length."""
        limits = iter(limits) if limits is not None else repeat(self.limit)
        waiting, active, ready, turn = enumerate(prompts), {}, {}, 0
        exhausted = False
        lc.llama_memory_clear(self._memory, True)
        while True:
            self._batch.n_tokens, rows = 0, {}
            for slot, state in active.items():
                rows[slot] = self._add(state.next_token, state.position, slot, True)
                state.position += 1
            for slot in range(self.slots):
                if slot in active or exhausted:
                    continue
                item = next(waiting, None)
                if item is None:
                    exhausted = True
                    break
                index, prompt = item
                tokens = self.prompt_tokens(prompt)
                for position, token in enumerate(tokens):
                    rows[slot] = self._add(token, position, slot, position == len(tokens) - 1)
                active[slot] = _Slot(index, -1, len(tokens), [], next(limits))
            if not active:
                return
            self._decode()
            for slot, row in rows.items():
                state = active[slot]
                logits = np.ctypeslib.as_array(lc.llama_get_logits_ith(self._context, row), shape=(self._size,))
                state.next_token = int(logits.argmax())
                ended = lc.llama_vocab_is_eog(self._vocab, state.next_token)
                if not ended:
                    state.output.append(state.next_token)
                if ended or len(state.output) >= state.limit:
                    ready[state.index] = Completion(self._text(state.output), len(state.output), bool(ended))
                    lc.llama_memory_seq_rm(self._memory, slot, -1, -1)
                    del active[slot]
            while turn in ready:
                yield ready.pop(turn)
                turn += 1

    def option_scores(self, options: list[tuple[list[int], list[int]]]) -> list[float]:
        """Sum of log-probabilities of each continuation. Options are (tokens fed to the model, continuation tokens)."""
        fed = [tokens for tokens, _ in options]
        shared_limit = min(len(tokens) - len(tail) for tokens, tail in options)
        shared = 0
        while shared < shared_limit and len({tokens[shared] for tokens in fed}) == 1:
            shared += 1
        lc.llama_memory_clear(self._memory, True)
        if shared:
            self._batch.n_tokens = 0
            for position in range(shared):
                self._add(fed[0][position], position, 0, False)
            self._decode()
            for slot in range(1, len(options)):
                lc.llama_memory_seq_cp(self._memory, 0, slot, -1, -1)
        self._batch.n_tokens, rows = 0, []
        for slot, (tokens, tail) in enumerate(options):
            first = len(tokens) - len(tail)
            rows.append([self._add(tokens[p], p, slot, p >= first) for p in range(shared, len(tokens))][-len(tail):])
        self._decode()
        return [sum(self._log_probability(row, token) for row, token in zip(group, tail)) for group, (_, tail) in zip(rows, options)]

    def _decode(self) -> None:
        if lc.llama_decode(self._context, self._batch):
            raise RuntimeError("llama.cpp decode failed")

    def _log_probability(self, row: int, token: int) -> float:
        logits = np.ctypeslib.as_array(lc.llama_get_logits_ith(self._context, row), shape=(self._size,)).astype(np.float64)
        top = logits.max()
        return float(logits[token] - top - np.log(np.exp(logits - top).sum()))
