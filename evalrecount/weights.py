"""Is the local GGUF a copy of the checkpoint named in the record?

The checkpoint is streamed from its pinned revision, hashed against the record, and compared
with the GGUF one tensor at a time, so it never has to fit on disk.
"""
from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO, Callable, Mapping

import numpy as np

from .files import HUB
from .record import RecordError

METHOD = 2  # raise this when the comparison changes, so that saved reports are made again
FAITHFUL = 2**-8  # one step of a 16-bit brain float, the coarsest rounding between two unquantised copies
RELATED = 0.35
SUFFIXES = (".weight", ".bias")


class Copy(str, Enum):
    FAITHFUL = "FAITHFUL COPY"
    RELATED = "COMPRESSED OR CLOSELY RELATED"
    OTHER = "NOT THE RECORDED MODEL"
    UNKNOWN = "COULD NOT COMPARE"


@dataclass(frozen=True)
class WeightReport:
    verdict: Copy
    tensors: int
    unmatched: int
    worst_error: float


def relative_error(original: np.ndarray, local: np.ndarray) -> float:
    scale = float(np.linalg.norm(original))
    return float(np.linalg.norm(original - local)) / scale if scale else float(np.abs(local).max(initial=0))


def judge(errors: list[float], unmatched: int, unnamed: int = 0) -> WeightReport:
    worst = float(np.max(errors)) if errors else float("inf")
    if (errors and not worst <= RELATED) or (unmatched and not unnamed):
        verdict = Copy.OTHER
    elif unnamed or not errors:
        verdict = Copy.UNKNOWN
    else:
        verdict = Copy.FAITHFUL if worst <= FAITHFUL else Copy.RELATED
    return WeightReport(verdict, len(errors) + unmatched + unnamed, unmatched, worst)


def _decode(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    kinds = {"F16": np.float16, "F32": np.float32}
    if dtype not in kinds:
        raise RecordError(f"cannot compare weights stored as {dtype}")
    return np.frombuffer(raw, kinds[dtype]).astype(np.float32)


def _gguf_names(reader) -> Callable[[str], set[str]]:
    """GGUF renames tensors. For an architecture the library does not list yet, offer every name any architecture gives."""
    import gguf

    arch = reader.fields["general.architecture"].contents()
    blocks = reader.fields[f"{arch}.block_count"].contents()
    listed = {name: key for key, name in gguf.MODEL_ARCH_NAMES.items()}
    if arch in listed:
        table = gguf.get_tensor_name_map(listed[arch], blocks)

        def lookup(stem: str) -> set[str]:
            name = table.get_name(stem)
            return {name} if name else set()

        return lookup
    names = defaultdict(set)
    for tensor, aliases in gguf.TensorNameMap.mappings_cfg.items():
        for alias in aliases:
            names[alias].add(gguf.TENSOR_NAMES[tensor])
    for tensor, aliases in gguf.TensorNameMap.block_mappings_cfg.items():
        for alias in aliases:
            for block in range(blocks):
                names[alias.format(bid=block, xid="{xid}")].add(gguf.TENSOR_NAMES[tensor].format(bid=block, xid="{xid}"))
    return lambda stem: names.get(stem, set())


def compare(checkpoint: BinaryIO, expected_sha256: str, gguf_file: Path) -> WeightReport:
    """Each checkpoint tensor is held against the one GGUF tensor that bears its name, and none may be left over."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    reader = GGUFReader(str(gguf_file))
    names, unused = _gguf_names(reader), {tensor.name: tensor for tensor in reader.tensors}
    digest, errors, unmatched, unnamed = hashlib.sha256(), [], 0, 0

    def take(count: int) -> bytes:
        parts, left = [], count
        while left:
            block = checkpoint.read(min(left, 1 << 22))
            if not block:
                raise RecordError("the checkpoint download ended early")
            digest.update(block)
            parts.append(block)
            left -= len(block)
        return b"".join(parts)

    header = json.loads(take(struct.unpack("<Q", take(8))[0]))
    header.pop("__metadata__", None)
    position = 0
    for name, entry in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        start, end = entry["data_offsets"]
        take(start - position)
        original = _decode(take(end - start), entry["dtype"])
        position = end
        suffix = next((s for s in SUFFIXES if name.endswith(s)), "")
        possible = {stem + suffix for stem in names(name.removesuffix(suffix))}
        if not possible:
            unnamed += 1
            continue
        partners = [unused[n] for n in possible if n in unused and int(unused[n].n_elements) == len(original)]
        if len(partners) != 1:
            unmatched += 1
            continue
        partner = unused.pop(partners[0].name)
        errors.append(relative_error(original, np.asarray(dequantize(partner.data, partner.tensor_type), np.float32).reshape(-1)))
    while tail := checkpoint.read(1 << 20):
        digest.update(tail)
    if digest.hexdigest() != expected_sha256:
        raise RecordError("the checkpoint at this revision is not the file named in the record")
    return judge(errors, unmatched + len(unused), unnamed)


def check(recipe: Mapping[str, object], gguf_file: Path, gguf_sha256: str, cache: Path) -> dict | None:
    """The report for a receipt, or None when the record does not pin its weights. The download runs once per pair of files."""
    model, revision, expected = recipe.get("model"), recipe.get("revision"), recipe.get("weights_sha256")
    if not (model and revision and expected):
        return None
    pair = hashlib.sha256(f"{METHOD}:{expected}:{gguf_sha256}".encode()).hexdigest()
    saved = cache / f"{pair}.json"
    if not saved.exists():
        request = urllib.request.Request(f"{HUB}/{model}/resolve/{revision}/model.safetensors", headers={"User-Agent": "evalrecount"})
        with urllib.request.urlopen(request, timeout=300) as reply:
            report = compare(reply, str(expected), gguf_file)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(asdict(report) | {"checkpoint_sha256": expected}), "utf-8")
    return json.loads(saved.read_text("utf-8"))
