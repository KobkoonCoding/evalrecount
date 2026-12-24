import hashlib
import io
import json
import struct

import gguf
import numpy as np
import pytest

from evalrecount import weights
from evalrecount.record import RecordError

F16, Q4 = gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.Q4_0
GGUF_NAMES = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.layers.0.self_attn.k_proj.weight": "blk.0.attn_k.weight",
    "model.layers.1.self_attn.k_proj.weight": "blk.1.attn_k.weight",
    "model.norm.weight": "output_norm.weight",
}
FIRST, SECOND = "model.layers.0.self_attn.k_proj.weight", "model.layers.1.self_attn.k_proj.weight"


def tensors(seed):
    rng = np.random.default_rng(seed)
    shapes = {"model.embed_tokens.weight": (64, 32), FIRST: (32, 32), SECOND: (32, 32), "model.norm.weight": (32,)}
    return {name: rng.normal(size=shape).astype(np.float32) for name, shape in shapes.items()}


def checkpoint(values):
    """A safetensors file holding `values` as 16-bit brain floats."""
    header, body = {}, b""
    for name, value in values.items():
        raw = (value.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(value.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    head = json.dumps(header).encode()
    return struct.pack("<Q", len(head)) + head + body


def verdict(folder, values, kind=F16, arch="qwen3", extra=None, recorded=None):
    writer = gguf.GGUFWriter(folder / "local.gguf", arch)
    writer.add_block_count(2)
    for name, value in ({GGUF_NAMES.get(n, n): v for n, v in values.items()} | (extra or {})).items():
        packed = gguf.quants.quantize(value, kind) if value.ndim == 2 else value
        writer.add_tensor(name, packed, raw_dtype=kind if value.ndim == 2 else None)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    original = checkpoint(recorded or tensors(1))
    return weights.compare(io.BytesIO(original), hashlib.sha256(original).hexdigest(), folder / "local.gguf").verdict


@pytest.mark.parametrize("arch", ["qwen3", "an-architecture-newer-than-the-library"])
def test_copies_and_compressed_copies_are_told_from_other_models(tmp_path, arch):
    assert verdict(tmp_path, tensors(1), arch=arch) is weights.Copy.FAITHFUL
    assert verdict(tmp_path, tensors(1), Q4, arch=arch) is weights.Copy.RELATED
    assert verdict(tmp_path, tensors(2), arch=arch) is weights.Copy.OTHER


def test_every_kind_of_altered_file_is_rejected(tmp_path):
    good = tensors(1)
    broken = good[FIRST].copy()
    broken[0, 0] = np.nan
    altered = {
        "one tensor from another model": good | {SECOND: tensors(2)[SECOND]},
        "two layers swapped": good | {FIRST: good[SECOND], SECOND: good[FIRST]},
        "values shuffled inside a tensor": good | {FIRST: np.random.default_rng(3).permutation(good[FIRST].reshape(-1)).reshape(32, 32)},
        "a value that is not a number": good | {FIRST: broken},
        "a missing tensor": {name: value for name, value in good.items() if name != SECOND},
    }
    for reason, values in altered.items():
        assert verdict(tmp_path, values) is weights.Copy.OTHER, reason
    assert verdict(tmp_path, good, extra={"output.weight": tensors(2)["model.embed_tokens.weight"]}) is weights.Copy.OTHER


def test_names_the_library_does_not_know_are_reported_not_judged(tmp_path):
    recorded = tensors(1) | {"model.layers.0.brand_new_part.weight": tensors(1)[FIRST]}
    assert verdict(tmp_path, tensors(1), recorded=recorded) is weights.Copy.UNKNOWN


def test_checkpoint_that_changed_since_the_record_is_refused(tmp_path):
    verdict(tmp_path, tensors(1))
    with pytest.raises(RecordError, match="not the file named"):
        weights.compare(io.BytesIO(checkpoint(tensors(1))), "0" * 64, tmp_path / "local.gguf")


def test_record_without_a_weight_hash_is_reported_as_unchecked(tmp_path):
    assert weights.check({"model": "a/b", "revision": "c"}, tmp_path / "x", "0" * 64, tmp_path) is None
