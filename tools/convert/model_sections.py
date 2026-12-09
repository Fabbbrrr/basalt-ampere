"""Sections of a .basalt file built from the source weights, for tools/convert/convert.py.

  dense / dense.index       float tensors in the form the engine reads, and the table of every non-expert tensor
  experts / experts.layout  per layer, n_expert blobs of [gate | up | down] rows, and where each layer starts
  mtp/dense, mtp/dense.index, mtp/experts  the draft layer from the BF16 `mtp.*` tensors (tools/convert/mtp_fetch.py)

Sections are produced as byte-chunk iterators for ModelWriter.add_chunks. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import struct
import sys
from collections import deque
from uuid import uuid4

import numpy as np
import os

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import ggufq  # noqa: E402
from arch import for_architecture  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelWriter  # noqa: E402


class ConvertError(Exception):
    """An input that cannot be converted; the message says why."""


def stage_pack(out: pathlib.Path) -> tuple[pathlib.Path, ModelWriter]:
    """Give each converter its own staging file on the output filesystem."""
    partial = out.with_name(f".{out.name}.{uuid4().hex}.partial")
    try:
        return partial, ModelWriter(str(partial), exclusive=True)
    except FileExistsError:
        raise                                  # this file belongs to someone else
    except OSError:
        partial.unlink(missing_ok=True)
        raise


def publish_pack(partial: pathlib.Path, out: pathlib.Path, force: bool) -> None:
    """Publish a complete pack atomically and respect --force even when another writer finished first."""
    try:
        if force:
            os.replace(partial, out)
        elif os.name == "nt":
            os.rename(partial, out)             # Windows refuses to replace an existing destination
        else:
            os.link(partial, out)               # create the destination name only if it is still absent
    except FileExistsError:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)") from None
    finally:
        partial.unlink(missing_ok=True)


FLOAT = {"BF16", "F32", "F16"}
ROLES = ("gate", "up", "down")
ALIGN = 64                      # between the tensors of `dense`
EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.(weight|scale|input_scale)$")
EXPERT_ANY_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.")
STANDARD_META_PREFIXES = frozenset({"general", "tokenizer", "split", "quantize", "imatrix"})
KIND = {"BF16": "4", "F16": "5", "F32": "2"}
QWEN = for_architecture("qwen4exp")


def form_of(name: str, arch=QWEN):
    return arch.form_of(name)


# ------------------------------------------------------------------ the source model
def expand_shards(first: pathlib.Path) -> list[pathlib.Path]:
    """`<name>-00001-of-0000N.gguf` -> all N shards (a missing one is an error); any other name -> itself."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    total = int(m.group(2))
    paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total)) for i in range(1, total + 1)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise ConvertError("missing model shards: " + ", ".join(missing))
    return paths


def check_split(files) -> None:
    """The split keys as the engine checks them: shard 1 carries the metadata and every shard declares split.count / split.no consistently."""
    n = len(files)
    meta0 = files[0].metadata
    if n == 1:
        if int(meta0.get("split.count", 1)) > 1:
            raise ConvertError(f"{files[0].path.name} is shard 1 of {meta0['split.count']}, but its name has no "
                               "-00001-of-0000N.gguf to find the others by")
        return
    if "general.architecture" not in meta0:
        raise ConvertError(f"{files[0].path.name} has no general.architecture; the first shard of a split model "
                           "carries the metadata")
    total = meta0.get("split.tensors.count")
    for i, g in enumerate(files):
        md = g.metadata
        if md.get("split.count") != n or md.get("split.no") != i or \
                (total is not None and md.get("split.tensors.count") != total):
            raise ConvertError(f"{g.path.name} does not declare itself shard {i + 1} of {n} of this model "
                               "(split.count / split.no / split.tensors.count)")
    if total is not None and sum(len(g.tensors) for g in files) != total:
        raise ConvertError(f"the {n} shards hold {sum(len(g.tensors) for g in files)} tensors, but "
                           f"split.tensors.count is {total}")


class SourceModel:
    """All shards of one model: name -> (GGUFFile, TensorInfo, shard path), in file order."""

    def __init__(self, paths, described=frozenset(), size_of=None):
        """`described`: tensors whose shard may stop after its header; their names land in `short`.
            `size_of(name, tensor)`: the bytes the tensor occupies (default: the GGUF block geometry), which for an
            Engram table of type 43 (264 bytes a 256-value row) is not what the geometry says."""
        self.paths = [pathlib.Path(p) for p in paths]
        self.files = [GGUFFile(p) for p in self.paths]
        self.sizes = [p.stat().st_size for p in self.paths]
        check_split(self.files)
        arch_name = self.files[0].metadata.get("general.architecture")
        resolved_arch = for_architecture(arch_name).name
        allowed_prefixes = STANDARD_META_PREFIXES | {resolved_arch} | ({arch_name} if isinstance(arch_name, str) and arch_name else set())
        for p, g in zip(self.paths, self.files):
            unknown_keys = sorted(k for k in g.metadata if k.split(".", 1)[0] not in allowed_prefixes)
            if unknown_keys:
                shown = ", ".join(unknown_keys[:4]) + (f", and {len(unknown_keys) - 4} more" if len(unknown_keys) > 4 else "")
                raise ConvertError(f"{p.name}: unsupported GGUF metadata ({shown})")
        self.size_of = size_of or (lambda name, t: t.expected_bytes())
        self._maps: dict[pathlib.Path, np.ndarray] = {}
        self.where: dict[str, tuple] = {}
        self.short: set[str] = set()
        for p, g, size in zip(self.paths, self.files, self.sizes):
            for t in g.tensors:
                if EXPERT_ANY_RE.match(t.name) and not EXPERT_RE.match(t.name):
                    raise ConvertError(f"{p.name}: unsupported expert tensor {t.name}")
                n = self.size_of(t.name, t)
                if n is not None and g.data_start + t.offset + n > size and t.name in described:
                    self.short.add(t.name)
                elif n is None or g.data_start + t.offset + n > size:
                    raise ConvertError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    raise ConvertError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, p)

    def bytes(self, name: str) -> np.ndarray:
        return self.bytes_len(name, self.size_of(name, self.where[name][1]))

    def bytes_len(self, name: str, n: int) -> np.ndarray:
        """The tensor's raw bytes, the first `n` of them (a row type larger than the GGUF's block geometry)."""
        g, t, p = self.where[name]
        if p not in self._maps:
            self._maps[p] = np.memmap(p, dtype=np.uint8, mode="r")
        a = g.data_start + t.offset
        return self._maps[p][a:a + n]

    def abs_range(self, name: str):
        """(shard path, absolute offset, size) of a tensor's bytes."""
        g, t, p = self.where[name]
        return p, g.data_start + t.offset, self.size_of(name, t)


def is_expert(name: str) -> bool:
    return bool(EXPERT_RE.match(name))


# ------------------------------------------------------------------ dense
def _dequantize(raw: np.ndarray, type_name: str) -> np.ndarray:
    """The tensor's values as float32 (floats exactly, quantized types through tools/ggufq.py)."""
    if type_name == "F32":
        return raw.view(np.float32)
    if type_name == "F16":
        return raw.view(np.float16).astype(np.float32)
    if type_name == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name]).astype(np.float32).reshape(-1)


def bf16_bytes(raw: np.ndarray, type_name: str) -> bytes:
    """Round-to-nearest-even BF16 of the tensor's values (ggml's conversion, halfway cases included)."""
    values = ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name])
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    return ggufq.quantize(values, ggufq.GGMLQuantizationType.BF16).tobytes()


def f16_values(values: np.ndarray, name: str) -> np.ndarray:
    """values -> F16, nearest-even; refuses a value that is not finite or overflows F16."""
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: cannot convert non-finite weights to F16")
    with np.errstate(over="ignore"):
        h = values.astype(np.float16)
    if not np.isfinite(h).all():
        raise ValueError(f"{name}: a value is beyond F16's range, which the engine reads it as")
    return h


def convert_tensor(name: str, type_name: str, raw: np.ndarray, compat_bf16: bool, arch=QWEN):
    """The dense form of one tensor: (index kind, stored bytes, destination bytes, record or None), or an error string.
        `record` describes a conversion for meta.conversions."""
    form = arch.form_of(name)
    if form is None or form == type_name:
        return KIND[type_name], raw.tobytes(), raw.nbytes, None
    values = _dequantize(raw, type_name)
    rec = {"src_type": type_name, "dst_type": form}
    if form == "BF16":
        u = values.view(np.uint32) if type_name == "F32" else None
        if u is not None and not np.count_nonzero(u & 0xFFFF):
            if not np.isfinite(values).all():
                return f"{name} is F32 with non-finite values; refused rather than converted"
            data = (u >> 16).astype("<u2").tobytes()       # exact BF16 values
            rec.update(method="f32->bf16: the values are BF16's (low 16 bits zero)", exact=True, max_abs_err=0.0)
            return "4", data, len(data), rec
        if not compat_bf16:
            what = "F32 with values that are not BF16" if type_name == "F32" else type_name
            return f"{name} is {what}, but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)"
        data = bf16_bytes(raw, type_name)
        got = (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        rec.update(method="dequantize->bf16 round-to-nearest-even (--compat-bf16)" if type_name not in FLOAT else
                   "%s->bf16 round-to-nearest-even (--compat-bf16)" % type_name.lower())
        rec.update(exact=bool(np.array_equal(got, values)),
                   max_abs_err=float(np.max(np.abs(got.astype(np.float64) - values))) if values.size else 0.0)
        return "4", data, len(data), rec
    if form == "F16":
        if type_name not in ("F32", "BF16") and not compat_bf16:
            return f"{name} is {type_name}, but the engine reads F16; use --compat-bf16 (rounds to nearest-even)"
        h = f16_values(values, name)
        err = float(np.max(np.abs(h.astype(np.float64) - values))) if values.size else 0.0
        rec.update(exact=bool(np.array_equal(h.astype(np.float32), values)), max_abs_err=err)
        if type_name == "BF16" and not compat_bf16 and not rec["exact"]:
            return f"{name} is BF16 with values F16 cannot hold exactly; use --compat-bf16 (rounds to nearest-even)"
        if type_name == "F32":
            # stored as F32 (index kind 3); the loader narrows to F16
            rec.update(method="f32->f16 by the loader (index kind 3, round-to-nearest-even)")
            return "3", raw.tobytes(), raw.nbytes // 2, rec
        rec.update(method=("%s->f16, every value exact (a BF16 conv weight)" if rec["exact"] and not compat_bf16
                           else "%s->f16 round-to-nearest-even (--compat-bf16)") % type_name.lower())
        data = h.astype("<f2").tobytes()
        return "5", data, len(data), rec
    # form == "F32"
    if type_name not in ("F16", "BF16") and not compat_bf16:
        return f"{name} is {type_name}, but the engine reads F32; use --compat-bf16"
    data = values.astype("<f4").tobytes()
    rec.update(method="%s->f32 widening" % type_name.lower(), exact=True, max_abs_err=0.0)
    return "2", data, len(data), rec


def _sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    chunk = 64 << 20
    for i in range(0, arr.size, chunk):
        h.update(arr[i:i + chunk])
    return h.hexdigest()


class Dense:
    """The `dense` section: `plan` validates every tensor first, `chunks` streams the pool and fills `rows` and `records`,
        `index_text` is the `dense.index`."""

    def __init__(self, model: SourceModel, compat_bf16: bool = False, arch=QWEN, only=None):
        """`only`: a predicate on tensor names; the tensors it rejects are not in this pool."""
        self.model = model
        self.arch = arch
        self.compat_bf16 = compat_bf16
        self.todo = []
        self.rows: list[list[str]] = []
        self.records: list[dict] = []
        self.pool_bytes = 0
        problems = []
        for name, (g, t, p) in model.where.items():
            if is_expert(name) or name in arch.not_in_dense or (only is not None and not only(name)):
                continue
            form = arch.form_of(name)
            # quantized tensors are served from the source unless the pool needs them dequantized (--compat-bf16)
            native = t.type_name not in FLOAT and arch.native(name, t.type_name)
            # a row gives the first dimension and the rest flattened; meta.tensors has a served tensor's own shape
            if t.type_name not in FLOAT and not native and not compat_bf16:
                problems.append(f"{name} is {t.type_name}, but the engine requires {form}; use --compat-bf16")
            self.todo.append((name, t, p, native))
        if problems:
            more = f"\n... and {len(problems) - 8} more" if len(problems) > 8 else ""
            raise ConvertError("\n".join(problems[:8]) + more)

    def chunks(self):
        at = 0
        for name, t, p, native in self.todo:
            ne0 = int(t.shape[0])
            ne1 = math.prod(int(d) for d in t.shape[1:]) if len(t.shape) > 1 else 0
            if native:
                self.rows.append([name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
                continue
            raw = self.model.bytes(name)
            try:
                got = convert_tensor(name, t.type_name, raw, self.compat_bf16, self.arch)
            except ValueError as e:
                got = str(e)
            if isinstance(got, str):
                raise ConvertError(got)
            kind, data, dst_bytes, rec = got
            if rec is not None:
                self.records.append({"name": name, "shard": p.name, **rec,
                                     "source_sha256": _sha256_array(raw)})
            self.rows.append([name, "0", kind, str(at), str(len(data)), "0", str(dst_bytes), str(ne0), str(ne1),
                              "0", "0", "1"] + ["0"] * 7)
            yield data
            pad = (-len(data)) % ALIGN
            if pad:
                yield b"\0" * pad
            at += len(data) + pad

    def index_text(self) -> bytes:
        at = 0
        for r in self.rows:
            r[5] = str(at)
            at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
        self.pool_bytes = at
        out = ["# dense index v3\n", "# align %d pool %d tensors %d\n" % (ALIGN, at, len(self.rows))]
        out += [" ".join(r) + "\n" for r in self.rows]
        return "".join(out).encode("utf-8")


# ------------------------------------------------------------------ experts
class Experts:
    """The `experts` section and its `experts.layout`; each role is resolved by name in the shard that holds it."""

    def __init__(self, model: SourceModel, layers=None):
        """`layers`: the layer ids that hold routed experts (default 0 .. the last layer with expert tensors); the
            layout lists exactly these, by layer id."""
        T = {n: w[1] for n, w in model.where.items()}
        exps = [n for n in T if n.startswith("blk.") and n.endswith("_exps.weight")]
        if not exps:
            raise ConvertError("the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)")
        self.model = model
        self.layers = list(layers) if layers is not None else list(range(1 + max(int(n.split(".")[1]) for n in exps)))
        if not self.layers:
            raise ConvertError("no layer holds routed experts")
        self.n_layers = len(self.layers)
        # router rows = experts kept (a pruned model has fewer)
        self.n_expert = int(T["blk.%d.ffn_gate_inp.weight" % self.layers[0]].shape[1])
        if any(int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) != self.n_expert for l in self.layers):
            raise ConvertError("the routers disagree on the expert count; a per-layer pruned model cannot be converted")
        self.layout = []
        offset = 0
        for l in self.layers:
            names = ["blk.%d.ffn_%s_exps.weight" % (l, r) for r in ROLES]
            if any(n not in T for n in names):
                raise ConvertError("layer %d: missing %s" % (l, ", ".join(n for n in names if n not in T)))
            ts = [T[n] for n in names]
            if any(t.expected_bytes() is None or len(t.shape) != 3 or int(t.shape[2]) != self.n_expert for t in ts):
                raise ConvertError("layer %d: an expert tensor is not [*, *, %d] of whole blocks" % (l, self.n_expert))
            per = [t.expected_bytes() // self.n_expert for t in ts]
            blob = sum(per)
            self.layout.append((l, ts[0].type_id, ts[2].type_id, offset, blob, names, ts[1].type_id))
            offset += blob * self.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        """v5; v7 (a sixth column, the up rows' type) only when a layer's gate and up differ in type, so every other
            model stays readable by engines from before v7."""
        mixed = any(gt != ut for _, gt, _, _, _, _, ut in self.layout)
        if not mixed:
            head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d)\n"
                    % (self.n_expert, self.total))
            return (head + "".join("%d %d %d %d %d\n" % (l, gt, dt, off, blob)
                                   for l, gt, dt, off, blob, _, _ in self.layout)).encode("utf-8")
        head = ("# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert %d, total %d)\n"
                % (self.n_expert, self.total))
        return (head + "".join("%d %d %d %d %d %d\n" % (l, gt, dt, off, blob, ut)
                               for l, gt, dt, off, blob, _, ut in self.layout)).encode("utf-8")

    def chunks(self, group: int = 32):
        """The blobs layer by layer, `group` experts at a time: each expert is [gate | up | down] of its slices."""
        for l, gt, dt, off, blob, names, _ in self.layout:
            arrays = [self.model.bytes(n).reshape(self.n_expert, -1) for n in names]
            for s in range(0, self.n_expert, group):
                yield np.concatenate([a[s:s + group] for a in arrays], axis=1).tobytes()


NVFP4 = 40
NVFP4_TAIL = 16          # per expert, after down: FP32 {s_gate, s_up, s_down, 0}


def nvfp4_row_bytes(n: int) -> int:
    """Bytes of one NVFP4 row of n values (blocks of 64 in 36 bytes)."""
    if n % 64:
        raise ConvertError(f"an NVFP4 row of {n} values is not whole blocks")
    return n // 64 * 36


def nvfp4_layout_text(n_expert: int, total: int, layout) -> bytes:
    """The v6 `experts.layout`: one `layer gu_type d_type offset blob_bytes` line per layer."""
    head = ("# experts v6: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); "
            "an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n" % (n_expert, total))
    return (head + "".join("%d %d %d %d %d\n" % x for x in layout)).encode("utf-8")


# ------------------------------------------------------------------ the drafter
MTP_H, MTP_FF, MTP_NE = 2560, 640, 512
MTP_EXPERTS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
MTP_Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
          "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
          "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
          "mlp.shared_expert.down_proj.weight"}


_Q2_0_FACTORS = np.linspace(0.5, 1.0, 17, dtype=np.float32)


def q2_0(x: np.ndarray) -> np.ndarray:
    """Float32 values in blocks of 64 -> Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, four per byte).
        The block scale minimizes squared error over {-1, 0, 1, 2} x d (the ggml reference uses d = max|w| and never the +2 level)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 64)
    nb = x.shape[0]
    if nb == 0:
        return np.empty(0, dtype=np.uint8)
    out = np.empty((nb, 18), dtype=np.uint8)
    step = min(nb, 2048)
    buf = np.empty((step, 64), dtype=np.float32)
    d_buf = np.empty((step, 1), dtype=np.float32)
    err_buf = np.empty((step, 1), dtype=np.float32)
    zero, one, lo, hi = np.float32(0.0), np.float32(1.0), np.float32(-1.0), np.float32(2.0)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        xc, bc, dc, ec = x[i:j], buf[:n], d_buf[:n], err_buf[:n]
        np.abs(xc, out=bc)
        amax = bc.max(axis=1, keepdims=True)
        best_err = np.full((n, 1), np.inf, dtype=np.float32)
        best_d = np.zeros_like(amax)
        for f in _Q2_0_FACTORS:                                  # scale search range: amax/2 .. amax
            np.multiply(amax, f, out=dc)
            inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
            np.multiply(xc, inv, out=bc)
            np.rint(bc, out=bc)
            np.clip(bc, lo, hi, out=bc)
            np.multiply(bc, dc, out=bc)
            np.subtract(bc, xc, out=bc)
            np.square(bc, out=bc)
            bc.sum(axis=1, keepdims=True, out=ec)
            better = ec < best_err
            np.copyto(best_err, ec, where=better)
            np.copyto(best_d, dc, where=better)
        d16 = best_d.astype(np.float16)
        dc[:] = d16.astype(np.float32)                           # quantize against the stored (fp16) scale
        inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
        np.multiply(xc, inv, out=bc)
        np.rint(bc, out=bc)
        np.clip(bc, lo, hi, out=bc)
        np.add(bc, one, out=bc)
        c = bc.astype(np.uint8).reshape(n, 16, 4)
        out[i:j, :2] = d16.view(np.uint8).reshape(n, 2)
        out[i:j, 2:] = c[:, :, 0] | (c[:, :, 1] << np.uint8(2)) | (c[:, :, 2] << np.uint8(4)) | (c[:, :, 3] << np.uint8(6))
    return out.reshape(-1)


def q8_0(x: np.ndarray) -> bytes:
    """ggml's reference rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 127."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 34), dtype=np.uint8)
    step = min(nb, 4096)
    v = np.empty((step, 32), dtype=np.float32)
    a = np.empty((step, 32), dtype=np.float32)
    zero, one, half, c127 = np.float32(0.0), np.float32(1.0), np.float32(0.5), np.float32(127.0)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        bc, vc, ac = b[i:j], v[:n], a[:n]
        np.abs(bc, out=vc)
        d = vc.max(axis=1) / c127
        inv = np.where(d > zero, one / np.where(d > zero, d, one), zero).astype(np.float32)
        np.multiply(bc, inv[:, None], out=vc)
        np.abs(vc, out=ac)
        np.add(ac, half, out=ac)
        np.floor(ac, out=ac)
        np.sign(vc, out=vc)
        np.multiply(vc, ac, out=vc)
        out[i:j, :2] = d.astype(np.float16).view(np.uint8).reshape(n, 2)
        out[i:j, 2:] = vc.astype(np.int8).view(np.uint8)
    return out.tobytes()


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def mtp_blob(gu: np.ndarray, dn: np.ndarray) -> bytes:
    """One expert in the engine's blob layout: gu is its (2*ff, h/64, 18) Q2_0 rows (gate 0..ff-1, up ff..2*ff-1),
        dn its (h, ff/64, 18). Gate/up rows interleave (2r = gate r, 2r+1 = up r), then the down rows; codes of all
        rows in one plane, fp16 scales in another."""
    ff, h = gu.shape[0] // 2, dn.shape[0]
    inter = np.empty_like(gu)
    inter[0::2] = gu[:ff]
    inter[1::2] = gu[ff:]
    out = b"".join([inter[:, :, 2:].tobytes(), dn[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(),
                    dn[:, :, :2].tobytes()])
    assert len(out) == 3 * (h * ff * 18 // 64), len(out)
    return out


def _mtp_expert_job(args):
    gu_path, dn_path, h, ff, e = args
    gu_elems = 2 * ff * h
    dn_elems = h * ff
    g_u16 = np.fromfile(gu_path, dtype="<u2", count=gu_elems, offset=e * gu_elems * 2)
    d_u16 = np.fromfile(dn_path, dtype="<u2", count=dn_elems, offset=e * dn_elems * 2)
    g = q2_0(_bf16_to_f32(g_u16)).reshape(2 * ff, h // 64, 18)
    d = q2_0(_bf16_to_f32(d_u16)).reshape(h, ff // 64, 18)
    return mtp_blob(g, d)


class Mtp:
    """The draft layer's sections, from a directory written by `mtp_fetch.py fetch`."""

    def __init__(self, src, tuned_dense=None):
        self.src = pathlib.Path(src)
        self.tuned = pathlib.Path(tuned_dense) if tuned_dense else None
        self.tuned_sha256 = None
        if self.tuned is not None:
            if not self.tuned.is_file():
                raise ConvertError(f"missing input: {self.tuned}")
            h = hashlib.sha256()
            with open(self.tuned, "rb") as f:
                for b in iter(lambda: f.read(1 << 24), b""):
                    h.update(b)
            self.tuned_sha256 = h.hexdigest()
        mf = self.src / "mtp-manifest.json"
        if not mf.is_file():
            raise ConvertError(f"{mf} not found (run tools/convert/mtp_fetch.py fetch --out {self.src})")
        self.manifest = {t["name"]: t for t in json.loads(mf.read_text())}
        for n in MTP_EXPERTS:
            if n not in self.manifest:
                raise ConvertError(f"{mf}: tensor {n} is missing")
        # the drafter's widths come from its own tensors (gate_up_proj [ne, 2*ff, h], down [ne, h, ff]): a pruned target
        # keeps the canonical drafter, and a model of other widths brings its own
        gu, dn = (self.manifest[n]["shape"] for n in MTP_EXPERTS)
        if len(gu) != 3 or len(dn) != 3 or int(dn[1]) != int(gu[2]) or int(dn[2]) * 2 != int(gu[1]):
            raise ConvertError(f"{mf}: unexpected drafter expert shapes {gu} {dn}")
        self.ne, self.ff, self.h = int(gu[0]), int(gu[1]) // 2, int(gu[2])
        self.dense_lines: list[str] = []
        self.dense_bytes = 0

    def source_sha256(self) -> str:
        return hashlib.sha256(json.dumps({n: t["sha256"] for n, t in self.manifest.items()},
                                         sort_keys=True).encode()).hexdigest()

    def dense_chunks(self):
        """The dense section: the tuned file when given (its size must match the source layout), else the source."""
        if self.tuned is None:
            yield from self._source_dense_chunks()
            return
        for _ in self._source_dense_chunks():     # fills the index and the expected size
            pass
        size = self.tuned.stat().st_size
        if size != self.dense_bytes:
            raise ConvertError(f"{self.tuned}: {size} bytes, the source layout is {self.dense_bytes}")
        with open(self.tuned, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                yield b

    def _source_dense_chunks(self):
        """Every tensor but the experts, by name, each starting at a multiple of 256; fills `dense_lines`."""
        off = 0
        for name in sorted(self.manifest):
            if name in MTP_EXPERTS:
                continue
            t = self.manifest[name]
            shape = t["shape"]
            short = name[len("mtp."):] if name.startswith("mtp.") else name
            short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            raw16 = np.fromfile(self.src / t["file"], dtype="<u2")
            if raw16.size != int(np.prod(shape)):
                raise ConvertError(f"{t['file']}: {raw16.size} values, expected shape {shape}")
            if len(shape) == 1:      # norm weights: apply the Gemma RMSNorm "+1"
                arr = _bf16_to_f32(raw16) + 1.0
                raw, kind, rows, cols = arr.astype(np.float32).tobytes(), "f32", 1, arr.size
            else:
                u16 = raw16.reshape(shape[0], -1)
                rows, cols = u16.shape
                if short in MTP_Q8:
                    raw, kind = q8_0(_bf16_to_f32(u16)), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            if pad:
                yield b"\0" * pad
                off += pad
            yield raw
            self.dense_lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
        self.dense_bytes = off

    def dense_index(self) -> bytes:
        return ("\n".join(self.dense_lines) + "\n").encode("utf-8")

    @property
    def expert_bytes(self) -> int:
        return self.ne * 3 * (self.h * self.ff * 18 // 64)

    def expert_chunks(self, pool=None, depth: int = 16):
        """512 blobs, one per expert; each expert is quantized to Q2_0 on its own, so the memory stays small."""
        gu_t, dn_t = (self.manifest[n] for n in MTP_EXPERTS)
        if gu_t["shape"] != [self.ne, 2 * self.ff, self.h] or dn_t["shape"] != [self.ne, self.h, self.ff]:
            raise ConvertError(f"unexpected drafter expert shapes {gu_t['shape']} {dn_t['shape']}")
        gu_path, dn_path = str(self.src / gu_t["file"]), str(self.src / dn_t["file"])
        jobs = ((gu_path, dn_path, self.h, self.ff, e) for e in range(self.ne))
        if pool is not None:
            yield from bounded_imap(pool, _mtp_expert_job, jobs, depth)
            return
        for j in jobs:
            yield _mtp_expert_job(j)


def _mtp_gguf_expert_job(args):
    """One expert of a llama.cpp-style drafter GGUF: gate and up are the same [h, ff, ne] tensor's blocks, each expert's
        ff*h values contiguous; down is [ff, h, ne].  Q2_0 into the engine's blob layout (gate/up interleaved)."""
    path, base, gate_off, up_off, dn_off, h, ff, e = args
    n = ff * h
    with open(path, "rb") as f:
        f.seek(base + gate_off + e * n * 2)
        gate = np.fromfile(f, dtype="<u2", count=n)
        f.seek(base + up_off + e * n * 2)
        up = np.fromfile(f, dtype="<u2", count=n)
        f.seek(base + dn_off + e * n * 2)
        dn = np.fromfile(f, dtype="<u2", count=n)
    gu = q2_0(_bf16_to_f32(np.concatenate([gate, up]))).reshape(2 * ff, h // 64, 18)
    d = q2_0(_bf16_to_f32(dn)).reshape(h, ff // 64, 18)
    return mtp_blob(gu, d)


class MtpGguf:
    """The draft layer's sections from a llama.cpp-style GGUF that carries the model's next-n layer as its last blocks
    (Unsloth's and bartowski's Qwen4 MTP GGUFs: block_count 41, the drafter's tensors under blk.<block_count-1>.*).
    Its widths come from the GGUF: H = embedding_length, FF = expert_shared_feed_forward_length, NE = expert_count,
    the hyper-connection's count and low_rank.  The next-n projections are `nextn.eh_proj` [2H, H] over the
    concatenated [enorm(embed), hnorm(R)]; its two H-wide input halves become `fc_embedding` (the embedding side) and
    `fc_hidden` (the residual side, applied per stream), which the engine's Flash-Next drafter already runs.  The
    routed experts are split gate/up/down tensors, not the fused gate_up_proj the checkpoint drafter has."""

    tuned = None
    tuned_sha256 = None

    def __init__(self, src):
        from gguf_reader import GGUFFile
        self.src = pathlib.Path(src)
        g = GGUFFile(self.src)
        md = g.metadata
        arch = md.get("general.architecture")
        if arch != "qwen4exp":
            raise ConvertError(f"{self.src}: architecture {arch!r}, not qwen4exp")
        n, k = int(md.get("qwen4exp.block_count") or 0), int(md.get("qwen4exp.nextn_predict_layers") or 0)
        if k != 1 or n < 2:
            raise ConvertError(f"{self.src}: needs exactly one next-n layer (block_count {n}, "
                               f"nextn_predict_layers {k})")
        self.layer = n - k
        self.H = int(md["qwen4exp.embedding_length"])
        self.FF = int(md["qwen4exp.expert_shared_feed_forward_length"])
        self.NE = int(md["qwen4exp.expert_count"])
        self.ne = self.NE
        self.LR = int(md["qwen4exp.hyper_connection.low_rank"])
        self.HC = int(md["qwen4exp.hyper_connection.count"])
        if min(self.H, self.FF, self.NE, self.LR, self.HC) <= 0:
            raise ConvertError(f"{self.src}: a drafter width is zero (embedding {self.H}, ff {self.FF}, "
                               f"experts {self.NE}, hc {self.HC}, low_rank {self.LR})")
        self.dim = self.HC * self.H
        self.path = g.path
        self.data = g.data_start
        pref = f"blk.{self.layer}."
        self.t = {t.name[len(pref):]: t for t in g.tensors if t.name.startswith(pref)}
        self._validate()
        self.dense_lines: list[str] = []
        self.dense_bytes = 0

    def _shape(self, short):
        t = self.t.get(short)
        if t is None:
            raise ConvertError(f"{self.src}: missing drafter tensor blk.{self.layer}.{short}")
        return [int(x) for x in t.shape]

    def _validate(self):
        H, FF, NE, LR, HC, dim = self.H, self.FF, self.NE, self.LR, self.HC, self.dim
        need = {
            "nextn.eh_proj.weight": [2 * H, H],
            "nextn.enorm.weight": [H], "nextn.hnorm.weight": [dim],
            "nextn.hc_head_norm.weight": [dim], "nextn.hc_head_down.weight": [dim, LR],
            "nextn.hc_head_up.weight": [LR, dim],
            "hc_attn_norm.weight": [dim], "hc_attn_up.weight": [LR, dim],
            "hc_attn_down_inject.weight": [dim, LR + HC],
            "hc_ffn_norm.weight": [dim], "hc_ffn_up.weight": [LR, dim],
            "hc_ffn_down_inject.weight": [dim, LR + HC],
            "ffn_gate_inp.weight": [H, NE], "ffn_gate_inp_shexp.weight": [H, 1],
            "ffn_gate_shexp.weight": [H, FF], "ffn_up_shexp.weight": [H, FF], "ffn_down_shexp.weight": [FF, H],
            "ffn_gate_exps.weight": [H, FF, NE], "ffn_up_exps.weight": [H, FF, NE],
            "ffn_down_exps.weight": [FF, H, NE],
        }
        for short, shape in need.items():
            got = self._shape(short)
            if got != shape:
                raise ConvertError(f"{self.src}: blk.{self.layer}.{short} is {got}, expected {shape}")
        for short in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
            if self._shape(short)[0] != H:
                raise ConvertError(f"{self.src}: blk.{self.layer}.{short} does not take {H} values")
        for short in ("attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"):
            self._shape(short)

    def _u16(self, short):
        """A tensor's values as BF16 bits (uint16).  An F32 tensor (the routers are F32 in these GGUFs) is rounded to
        nearest even, the form the engine reads the routers in; the BF16 experts and projections stay exact."""
        t = self.t[short]
        n = int(np.prod(t.shape))
        with open(self.path, "rb") as f:
            f.seek(self.data + t.offset)
            if t.type_name == "BF16":
                return np.fromfile(f, dtype="<u2", count=n)
            if t.type_name == "F32":
                u = np.fromfile(f, dtype="<f4", count=n).view(np.uint32)
                return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >>
                        np.uint32(16)).astype("<u2")
        raise ConvertError(f"{self.src}: blk.{self.layer}.{short} is {t.type_name}; this path reads BF16 or F32")

    def _f32(self, short):
        t = self.t[short]
        n = int(np.prod(t.shape))
        with open(self.path, "rb") as f:
            f.seek(self.data + t.offset)
            if t.type_name == "F32":
                return np.fromfile(f, dtype="<f4", count=n)
            if t.type_name == "BF16":
                return _bf16_to_f32(np.fromfile(f, dtype="<u2", count=n))
        raise ConvertError(f"{self.src}: blk.{self.layer}.{short} is {t.type_name}; a norm is F32 or BF16")

    def _q8(self, short):
        """(rows, cols, Q8_0 bytes) of a [in, out] GGUF projection, read as out rows of in values."""
        t = self.t[short]
        if t.type_name != "BF16":
            raise ConvertError(f"{self.src}: blk.{self.layer}.{short} is {t.type_name}; this path reads BF16")
        rows, cols = int(t.shape[1]), int(t.shape[0])
        return rows, cols, q8_0(_bf16_to_f32(self._u16(short)).reshape(rows, cols))

    def _dense_items(self):
        H, FF, NE, LR, HC, dim = self.H, self.FF, self.NE, self.LR, self.HC, self.dim
        items = []
        # the next-n projections: eh_proj's two H-wide input halves become fc_embedding (embedding side) and fc_hidden
        eh = _bf16_to_f32(self._u16("nextn.eh_proj.weight")).reshape(H, 2 * H)
        items.append(("fc_embedding.weight", "q8_0", H, H, q8_0(np.ascontiguousarray(eh[:, :H]))))
        items.append(("fc_hidden.weight", "q8_0", H, H, q8_0(np.ascontiguousarray(eh[:, H:]))))
        for name, short in (("pre_fc_norm_embedding.weight", "nextn.enorm.weight"),
                            ("pre_fc_norm_hidden.weight", "nextn.hnorm.weight")):
            v = self._f32(short).astype(np.float32)
            items.append((name, "f32", 1, int(v.size), v.tobytes()))
        # the next-n block's attention: projections Q8_0, norms F32
        for name, short in (("self_attn.q_proj.weight", "attn_q.weight"),
                            ("self_attn.k_proj.weight", "attn_k.weight"),
                            ("self_attn.v_proj.weight", "attn_v.weight"),
                            ("self_attn.o_proj.weight", "attn_output.weight")):
            rows, cols, raw = self._q8(short)
            items.append((name, "q8_0", rows, cols, raw))
        for name, short in (("self_attn.q_norm.weight", "attn_q_norm.weight"),
                            ("self_attn.k_norm.weight", "attn_k_norm.weight")):
            v = self._f32(short).astype(np.float32)
            items.append((name, "f32", 1, int(v.size), v.tobytes()))
        # the hyper-connections: norm F32, up BF16, down and block_inject split from one [dim, lr+count] tensor
        for p, short in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn"),
                         ("hyper_connection_mixer", None)):
            if short is None:      # the final mixer's tensors are nextn.hc_head_*
                nrm, up, dn = "nextn.hc_head_norm.weight", "nextn.hc_head_up.weight", "nextn.hc_head_down.weight"
                di = None
            else:
                nrm, up, dn = f"{short}_norm.weight", f"{short}_up.weight", f"{short}_down_inject.weight"
                di = dn
            v = self._f32(nrm).astype(np.float32)
            items.append((f"{p}.hc_norm.weight", "f32", 1, int(v.size), v.tobytes()))
            items.append((f"{p}.input_mix_weight_up.weight", "bf16", dim, LR, self._u16(up).tobytes()))
            down = self._u16(dn)
            items.append((f"{p}.input_mix_weight_down.weight", "bf16", LR, dim, down[:LR * dim].tobytes()))
            if di is not None:
                items.append((f"{p}.block_inject_weight.weight", "bf16", HC, dim, down[LR * dim:].tobytes()))
        # MoE: router, shared expert projections, shared-expert gate
        rows, cols, raw = self._q8("ffn_gate_shexp.weight")
        items.append(("mlp.shared_expert.gate_proj.weight", "q8_0", rows, cols, raw))
        rows, cols, raw = self._q8("ffn_up_shexp.weight")
        items.append(("mlp.shared_expert.up_proj.weight", "q8_0", rows, cols, raw))
        rows, cols, raw = self._q8("ffn_down_shexp.weight")
        items.append(("mlp.shared_expert.down_proj.weight", "q8_0", rows, cols, raw))
        items.append(("mlp.gate.weight", "bf16", NE, H, self._u16("ffn_gate_inp.weight").tobytes()))
        items.append(("mlp.shared_expert_gate.weight", "bf16", 1, H,
                      self._u16("ffn_gate_inp_shexp.weight").tobytes()))
        return items

    def dense_chunks(self):
        off = 0
        for name, kind, rows, cols, raw in self._dense_items():
            pad = (-off) % 256
            if pad:
                yield b"\0" * pad
                off += pad
            yield raw
            self.dense_lines.append(f"{name} {kind} {int(rows)} {int(cols)} {off} {len(raw)}")
            off += len(raw)
        self.dense_bytes = off

    def dense_index(self) -> bytes:
        return ("\n".join(self.dense_lines) + "\n").encode("utf-8")

    @property
    def expert_bytes(self) -> int:
        return self.NE * 3 * (self.H * self.FF * 18 // 64)

    def expert_chunks(self, pool=None, depth: int = 16):
        """One Q2_0 blob per expert, each quantized on its own."""
        base = self.data
        gate_off = self.t["ffn_gate_exps.weight"].offset
        up_off = self.t["ffn_up_exps.weight"].offset
        dn_off = self.t["ffn_down_exps.weight"].offset
        jobs = ((str(self.path), base, gate_off, up_off, dn_off, self.H, self.FF, e) for e in range(self.NE))
        if pool is not None:
            yield from bounded_imap(pool, _mtp_gguf_expert_job, jobs, depth)
            return
        for j in jobs:
            yield _mtp_gguf_expert_job(j)

    def source_sha256(self) -> str:
        h = hashlib.sha256()
        with open(self.src, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest()


def open_mtp(src, tuned_dense=None):
    """The drafter's sections from a fetched directory (mtp_fetch.py, Flash-Next's schema) or a llama.cpp-style GGUF
    carrying the next-n layer as its last block (Unsloth's Qwen4 MTP files)."""
    p = pathlib.Path(src)
    return MtpGguf(p) if p.is_file() else Mtp(p, tuned_dense)


def draft_vocab_bytes(path, n_vocab: int | None = None) -> bytes:
    """A draft vocabulary file: int32 token ids, none outside the vocabulary."""
    data = pathlib.Path(path).read_bytes()
    if len(data) % 4:
        raise ConvertError(f"{path}: not a list of int32 ids ({len(data)} bytes)")
    ids = np.frombuffer(data, dtype="<i4")
    if ids.size == 0 or (ids < 0).any() or (n_vocab is not None and (ids >= n_vocab).any()):
        raise ConvertError(f"{path}: an id lies outside the vocabulary" if ids.size else f"{path}: empty")
    return data


# ------------------------------------------------------------------ the n-gram table from a per-tensor FP8 checkpoint
PLE_DIM = 160


def _build_fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    b = np.arange(256)
    sign = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (sign * v).astype(np.float32)


_FP8_E4M3_TABLE = _build_fp8_e4m3_table()


def fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    return _FP8_E4M3_TABLE.copy()


# The IQ4_NL codebook: ggml's 16 fp4 values, one signed fp16 scale per 32 values (see iq4_nl).
IQ4_NL_TABLE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
_IQ4_NL_MID = (IQ4_NL_TABLE[:-1] + IQ4_NL_TABLE[1:]) * np.float32(0.5)
# the inverse-scale lanes iq4_nl tries: lane 0 maps the block's largest-magnitude value to +127 (clipped to +113 when
# it is positive), lanes 1..15 map it to -134..-120, past and onto the -127 end of the codebook
_IQ4_NL_LANES = np.concatenate([[127.0], np.arange(-134, -119)]).astype(np.float32)
PLE_ROW_BLOCK_BYTES = {"iq4_nl": 18, "q8_0": 34}    # a row of `dim` values is dim / 32 of these (90 and 170 at 160)
PLE_TYPES = {"iq4_nl": ("IQ4_NL", 20), "q8_0": ("Q8_0", 8)}
# how each PLE row format is reached from a checkpoint's FP8 codes, as the pack's conversion record states it
PLE_FP8_METHOD = {"q8_0": "blocks of 32 (ggml reference rounding)",
                  "iq4_nl": "blocks of 32 (signed scale, best of 16 by weighted least squares, ggml quantize_iq4_nl)"}


def iq4_nl(x: np.ndarray, chunk: int = 4096) -> bytes:
    """float32 values (a multiple of 32) -> IQ4_NL blocks of 18 bytes (ggml block_iq4_nl: fp16 d, then 16 bytes of
    nibbles low-first). Per block of 32: each of 16 inverse scales (_IQ4_NL_LANES over the signed largest-magnitude
    value) picks the nearest codebook entries, a least-squares fit weighted by x^2 gives each its scale, the lane of
    least weighted error wins, and the codes are picked again against its scale. The scale is signed, so the -127 end
    of the codebook serves a block whose largest value is positive. Adapted from ggml's quantize_iq4_nl without
    importance weights (quantize_row_iq4_nl_impl, ntry 7; ggml-quants.c, MIT, Copyright (c) 2023-2026 The ggml
    authors). Bounded to `chunk` blocks at a time: the lanes make 16 x 32 values per block."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    out = np.empty((b.shape[0], 18), np.uint8)
    rows = np.arange(min(chunk, b.shape[0]))
    for i in range(0, b.shape[0], chunk):
        blk = b[i:i + chunk]
        n = blk.shape[0]
        mx = blk[rows[:n], np.abs(blk).argmax(axis=1)]                     # the first value of the largest magnitude
        live = np.abs(mx) >= np.float32(1e-15)
        safe = np.where(live, mx, np.float32(1))
        idt = np.empty((n, 16), np.float32)
        idt[:, 0] = np.float32(1) / (-safe / IQ4_NL_TABLE[0])
        idt[:, 1:] = _IQ4_NL_LANES[None, 1:] / safe[:, None]
        q = IQ4_NL_TABLE[np.searchsorted(_IQ4_NL_MID, idt[:, :, None] * blk[:, None, :], side="right")]
        wq = (blk * blk)[:, None, :] * q
        # summed in order over the 32 values, as ggml does, so the lane comparisons round the same way
        sqx = np.cumsum(wq * blk[:, None, :], axis=2)[:, :, -1]
        sq2 = np.cumsum(wq * q, axis=2)[:, :, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(sq2[:, 0] > 0, sqx[:, 0] / sq2[:, 0], np.float32(0)).astype(np.float32)
            best = d * sqx[:, 0]
            for t in range(1, 16):
                take = (sq2[:, t] > 0) & (sqx[:, t] * sqx[:, t] > best * sq2[:, t])
                dt = np.where(take, sqx[:, t] / sq2[:, t], d).astype(np.float32)
                best = np.where(take, dt * sqx[:, t], best).astype(np.float32)
                d = dt
            d = np.where(live, d, np.float32(0)).astype(np.float32)
            inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
        codes = np.searchsorted(_IQ4_NL_MID, inv[:, None] * blk, side="right").astype(np.uint8)
        out[i:i + n, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
        out[i:i + n, 2:] = codes[:, :16] | (codes[:, 16:] << 4)
    return out.tobytes()


def fp8_rows_to_iq4_nl(raw: np.ndarray, scale: float) -> bytes:
    """Rows of PLE_DIM FP8 codes times the tensor's scale -> IQ4_NL rows (5 blocks of 18 bytes each)."""
    x = fp8_e4m3_table()[raw.reshape(-1)] * np.float32(scale)
    if not np.isfinite(x).all():
        raise ConvertError("the FP8 table holds a non-finite value")
    return iq4_nl(x)


def fp8_rows_to_q8_0(raw: np.ndarray, scale: float) -> bytes:
    """Rows of PLE_DIM FP8 codes times the tensor's scale -> Q8_0 rows (5 blocks of 34 bytes each)."""
    with np.errstate(invalid="ignore", over="ignore"):
        lut = _FP8_E4M3_TABLE * np.float32(scale)
    flat = raw.reshape(-1)
    if (~np.isfinite(lut))[flat].any():
        raise ConvertError("the FP8 table holds a non-finite value")
    return q8_0(lut[flat])


def _ple_job(args):
    path, off, rows, scale, quant, dim = args
    raw = np.fromfile(path, dtype=np.uint8, count=rows * dim, offset=off)
    return fp8_rows_to_iq4_nl(raw, scale) if quant == "iq4_nl" else fp8_rows_to_q8_0(raw, scale)


def read_safetensors_header(path):
    """(header, offset of the data) of a safetensors file; refuses a file shorter than its header says."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ConvertError(f"{path}: too short for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        if 8 + n > size:
            raise ConvertError(f"{path}: truncated, the header alone ({n} bytes) is past the end of the file")
        head = json.loads(f.read(n))
    end = 0
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        if not 0 <= a <= b:
            raise ConvertError(f"{path}: {k} has bad data offsets {a}..{b}")
        end = max(end, b)
    if 8 + n + end > size:
        raise ConvertError(f"{path}: truncated, its header covers {8 + n + end} bytes but the file has {size}")
    return head, 8 + n


def bounded_imap(pool, fn, jobs, depth: int):
    """pool.imap with at most `depth` results waiting, so a slow writer never piles them up in memory."""
    q = deque()
    for j in jobs:
        q.append(pool.apply_async(fn, (j,)))
        if len(q) >= depth:
            yield q.popleft().get()
    while q:
        yield q.popleft().get()


class PleFp8:
    """The PLE n-gram table of a checkpoint that stores it as FP8 shards (`...ngram_embedding.shard_K.weight`) with one
    BF16 or F32 `...ngram_embedding.weight_scale`, as rows of `quant` (Q8_0 by default, IQ4_NL as the engine's own PLE rows
    are): values are code x scale, re-blocked per 32 values.  A release that consolidates its weight files spreads the
    shards over several of them; they are gathered by their index."""

    def __init__(self, paths, chunk_rows: int = 65536, quant: str = "q8_0", dim: int = PLE_DIM):
        if quant not in PLE_ROW_BLOCK_BYTES:
            raise ConvertError(f"{quant}: the PLE is iq4_nl or q8_0")
        if dim % 32:
            raise ConvertError(f"PLE rows of {dim} values are not whole blocks of 32")
        self.dim = dim
        if isinstance(paths, (str, pathlib.Path)):
            paths = [paths]
        self.paths, self.chunk_rows, self.quant = [pathlib.Path(p) for p in paths], chunk_rows, quant
        stem, scale, scale_dtype, found = None, None, None, {}
        for path in self.paths:
            head, base = read_safetensors_header(path)
            scales = [k for k in head if k.endswith("ngram_embedding.weight_scale")]
            for k in scales:
                if scale is not None:
                    raise ConvertError(f"{path}: a second ngram_embedding.weight_scale")
                sc = head[k]
                if sc["dtype"] not in ("BF16", "F32") or sc["shape"] not in ([1], []):   # [] is a 0-d scalar
                    raise ConvertError(f"{path}: the PLE scale is not one BF16 or F32 value")
                scale_dtype = sc["dtype"]
                with open(path, "rb") as f:
                    f.seek(base + sc["data_offsets"][0])
                    if sc["dtype"] == "F32":   # Model Optimizer's exports
                        scale = float(np.frombuffer(f.read(4), dtype="<f4")[0])
                    else:
                        u = np.frombuffer(f.read(2), dtype="<u2").astype(np.uint32) << 16
                        scale = float(u.view(np.float32)[0])
                stem = k[:-len("weight_scale")]
            if stem is None:      # a file with shards but the scale in another file: its own prefix
                heads = [k for k in head if "ngram_embedding.shard_" in k]
                stem = heads[0][:heads[0].index("shard_")] if heads else None
            for k, t in head.items():
                if stem is None or not k.startswith(stem + "shard_") or not k.endswith(".weight"):
                    continue
                i = int(k[len(stem) + len("shard_"):-len(".weight")])
                if i in found:
                    raise ConvertError(f"{path}: PLE shard {i} is in two files")
                if t["dtype"] != "F8_E4M3" or len(t["shape"]) != 2 or t["shape"][1] != dim:
                    raise ConvertError(f"{path}: shard {i} is not FP8 rows of {dim}")
                found[i] = (path, base + t["data_offsets"][0], t["shape"][0])
        if scale is None:
            raise ConvertError("no ngram_embedding.weight_scale in " + ", ".join(str(p) for p in self.paths))
        if not found:
            raise ConvertError("no PLE shards in " + ", ".join(str(p) for p in self.paths))
        missing = sorted(set(range(max(found) + 1)) - set(found))
        if missing:
            raise ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.scale = scale
        self.scale_dtype = scale_dtype
        self.shards = [found[i] for i in range(max(found) + 1)]
        self.rows = sum(r for _, _, r in self.shards)
        self.row_bytes = dim // 32 * PLE_ROW_BLOCK_BYTES[quant]
        self.type_name, self.type_id = PLE_TYPES[quant]
        self.nbytes = self.rows * self.row_bytes
        self.conversion = {"src_type": "F8_E4M3", "dst_type": self.type_name, "scale_dtype": self.scale_dtype,
                           "method": f"fp8 code x per-tensor {self.scale_dtype} scale, {self.type_name} "
                                     f"{PLE_FP8_METHOD[quant]}",
                           "scale": self.scale}

    def jobs(self):
        for path, off, rows in self.shards:
            for r in range(0, rows, self.chunk_rows):
                n = min(self.chunk_rows, rows - r)
                yield (str(path), off + r * self.dim, n, self.scale, self.quant, self.dim)

    def chunks(self, pool, depth: int = 16):
        """The rows in order, made on `pool` with at most `depth` chunks in flight."""
        yield from bounded_imap(pool, _ple_job, self.jobs(), depth)


# ------------------------------------------------------------------ Q6_K requantization of the dense projections
Q6K_BLOCK, Q6K_BYTES = 256, 210


def q6_k(x: np.ndarray) -> bytes:
    """Q6_K blocks of 256 over a float32 array (length a multiple of 256): per 16-value group the least-squares
    scale from the signed-max starting grid, 8-bit group scales against one fp16 super-scale, values re-rounded
    against the scales as stored. The layout is ggml block_q6_K.

    Every per-group term is built by 16 explicit elementwise steps instead of a reduction over the last axis: a bulk
    reduction can return wrong sums for these shapes, which shows up as whole 16-value groups turning to zero. The
    elementwise form is exact and costs nothing at this width."""
    nb = x.size // Q6K_BLOCK
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore"):
        # the signed value of the largest magnitude in each group (the first of equals, as argmax takes)
        mx = x[:, :, 0].copy()
        for k in range(1, 16):
            v = x[:, :, k]
            mx = np.where(np.abs(v) > np.abs(mx), v, mx)
        start = np.where(mx != 0, -32.0 / np.where(mx == 0, 1, mx), 0.0)
        l = np.clip(np.rint(x * start[..., None]), -32, 31)
        x64 = x.astype(np.float64)
        l64 = l.astype(np.float64)
        den = np.zeros((nb, 16))
        num = np.zeros((nb, 16))
        for k in range(16):
            c, v = l64[:, :, k], x64[:, :, k]
            den += c * c
            num += v * c
        scale = np.where(den > 0, num / np.where(den == 0, 1, den), 0.0)
        smax = scale[:, 0].copy()
        for g in range(1, 16):
            smax = np.where(np.abs(scale[:, g]) > np.abs(smax), scale[:, g], smax)
        d = smax / 127.0
        d16 = d.astype(np.float16)
        sc = np.clip(np.rint(scale / np.where(d == 0, 1, d)[..., None]), -128, 127)
        eff = d16.astype(np.float32)[..., None] * sc
        q = np.where(eff[..., None] != 0, np.rint(x / np.where(eff == 0, 1, eff)[..., None]), 0)
    q = np.clip(q, -32, 31).astype(np.int32) + 32
    q = q.reshape(nb, 2, 4, 32)
    ql = np.empty((nb, 2, 64), np.uint8)
    ql[..., :32] = (q[:, :, 0] & 15) | ((q[:, :, 2] & 15) << 4)
    ql[..., 32:] = (q[:, :, 1] & 15) | ((q[:, :, 3] & 15) << 4)
    qh = (q[:, :, 0] >> 4) | ((q[:, :, 1] >> 4) << 2) | ((q[:, :, 2] >> 4) << 4) | ((q[:, :, 3] >> 4) << 6)
    out = np.empty((nb, Q6K_BYTES), np.uint8)
    out[:, 0:128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.astype(np.uint8).reshape(nb, 64)
    out[:, 192:208] = sc.astype(np.int8).view(np.uint8).reshape(nb, 16)
    out[:, 208:210] = d16.view(np.uint8).reshape(nb, 2)
    return out.tobytes()


# Q8_0 dense tensors of a pack that move to Q6_K: GGUF name pattern -> checkpoint name under `layers.N.`.
Q6K_TARGETS = [
    (re.compile(r"blk\.(\d+)\.attn_qkv\.weight"), "linear_attn.in_proj_qkv"),
    (re.compile(r"blk\.(\d+)\.attn_gate\.weight"), "linear_attn.in_proj_z"),
    (re.compile(r"blk\.(\d+)\.ssm_out\.weight"), "linear_attn.out_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_gate_shexp\.weight"), "mlp.shared_expert.gate_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_up_shexp\.weight"), "mlp.shared_expert.up_proj"),
    (re.compile(r"blk\.(\d+)\.ffn_down_shexp\.weight"), "mlp.shared_expert.down_proj"),
    (re.compile(r"blk\.(\d+)\.attn_q\.weight"), "self_attn.q_proj"),
    (re.compile(r"blk\.(\d+)\.attn_k\.weight"), "self_attn.k_proj"),
    (re.compile(r"blk\.(\d+)\.attn_v\.weight"), "self_attn.v_proj"),
    (re.compile(r"blk\.(\d+)\.attn_output\.weight"), "self_attn.o_proj"),
]
Q6K_VALUES_PER_JOB = 1 << 22
# The GGUF lists the 48 value heads (128 wide) as (ratio r, key head k) = r * 16 + k, the checkpoint as k * 3 + r.
# The GGUF's GDN qkv rows after the q and k parts (4096), its z rows and its out-projection columns follow that order.
GDN_HEAD, GDN_V_HEADS, GDN_K_HEADS = 128, 48, 16
GDN_QK_ROWS = 4096
Q6K_LAYOUT = {"attn_qkv": "rows", "attn_gate": "rows", "ssm_out": "cols"}


def gdn_block_source(v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS) -> np.ndarray:
    j = np.arange(v_heads)
    return (j % k_heads) * (v_heads // k_heads) + j // k_heads


def gdn_index(n: int, first: int, v_heads: int = GDN_V_HEADS, k_heads: int = GDN_K_HEADS, head: int = GDN_HEAD) -> np.ndarray:
    """Checkpoint index of each of the GGUF's n positions: identity below `first`, head-block reordered above."""
    idx = np.arange(n)
    blocks = (n - first) // head
    idx[first:] = first + (gdn_block_source(v_heads, k_heads)[:blocks, None] * head + np.arange(head)).reshape(-1)
    return idx


def q6k_target(name: str, info: dict):
    """The checkpoint tensor name for a Q8_0 dense tensor that can move to Q6_K, else None (rows must be whole blocks)."""
    if info["type"] != "Q8_0" or info["shape"][0] % Q6K_BLOCK:
        return None
    for rx, hf in Q6K_TARGETS:
        m = rx.fullmatch(name)
        if m:
            return f"model.language_model.layers.{m.group(1)}.{hf}.weight"
    return None


def q8_0_values(raw: np.ndarray) -> np.ndarray:
    b = raw.reshape(-1, 34)
    return b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].view(np.int8).astype(np.float32)


def _q6k_job(args):
    """One row range: its Q6_K bytes, and the largest distance between the Q8_0 values and the BF16 source in Q8_0 steps."""
    pack, off, ne0, row0, rows, st_path, st_off, layout = args
    raw = np.fromfile(pack, dtype=np.uint8, count=rows * ne0 // 32 * 34, offset=off + row0 * ne0 // 32 * 34)
    q8 = q8_0_values(raw).reshape(rows, ne0)
    if not np.isfinite(q8).all():
        raise ConvertError("a non-finite value in pack Q8_0 tensor")
    if st_path is None:
        return q6_k(q8), 0.0
    if layout is None:
        u = np.fromfile(st_path, dtype="<u2", count=rows * ne0, offset=st_off + 2 * row0 * ne0)
    else:
        kind, ne1 = layout
        mm = np.memmap(st_path, dtype="<u2", mode="r", offset=st_off, shape=(ne1, ne0))
        if kind == "rows":
            u = mm[gdn_index(ne1, GDN_QK_ROWS if ne1 > GDN_V_HEADS * GDN_HEAD else 0)[row0:row0 + rows]]
        else:
            u = mm[row0:row0 + rows][:, gdn_index(ne0, 0)]
    src = _bf16_to_f32(np.ascontiguousarray(u)).reshape(rows, ne0)
    if not np.isfinite(src).all():
        raise ConvertError("a non-finite value in BF16 source")
    step = np.abs(src).reshape(-1, 32).max(axis=1) / 127.0
    err = np.abs(q8 - src).reshape(-1, 32).max(axis=1)
    worst = float((err / np.maximum(step, 2e-5)).max())
    if not math.isfinite(worst):
        raise ConvertError("a non-finite distance from pack Q8_0")
    return q6_k(src), worst


class DenseQ6K:
    """Q6_K stand-ins for the Q8_0 dense projections of a pack, quantized from the checkpoint's BF16 tensors when
    `checkpoint` (a directory of safetensors shards) is given, else from the pack's own Q8_0 values. Each BF16
    tensor is checked against the pack's Q8_0 copy: a name or layout mismatch shows as a distance above one step."""

    def __init__(self, tensors: dict, checkpoint=None):
        hf = {}
        if checkpoint:
            for p in sorted(pathlib.Path(checkpoint).glob("model-0*.safetensors")):
                head, base = read_safetensors_header(p)
                for k, t in head.items():
                    if k != "__metadata__":
                        hf[k] = (str(p), base + t["data_offsets"][0], t["dtype"], t["shape"])
        self.plan, self.layout = {}, {}
        for n, info in tensors.items():
            want = q6k_target(n, info)
            if want is None:
                continue
            src = hf.get(want)
            if checkpoint and (src is None or src[2] != "BF16" or list(reversed(info["shape"])) != src[3]):
                raise ConvertError(f"{n}: no matching BF16 tensor {want} in {checkpoint}")
            self.plan[n] = src
            kind = Q6K_LAYOUT.get(n.split(".", 2)[2].rsplit(".weight", 1)[0])
            if kind:
                self.layout[n] = (kind, info["shape"][1])
        self.worst = 0.0

    @staticmethod
    def nbytes(info: dict) -> int:
        return info["shape"][0] // Q6K_BLOCK * Q6K_BYTES * info["shape"][1]

    def jobs(self, name, info, pack, gguf_off):
        ne0, ne1 = info["shape"]
        step = max(1, Q6K_VALUES_PER_JOB // ne0)
        src = self.plan[name]
        for r in range(0, ne1, step):
            yield (pack, gguf_off + info["offset"], ne0, r, min(step, ne1 - r),
                   src[0] if src else None, src[1] if src else 0, self.layout.get(name))

    def chunks(self, name, info, pack, gguf_off, pool):
        for blob, worst in pool.imap(_q6k_job, self.jobs(name, info, pack, gguf_off), chunksize=1):
            if not (worst <= 1.05):
                raise ConvertError(f"{name}: the BF16 source is {worst:.2f} Q8_0 steps from the pack's copy")
            self.worst = max(self.worst, worst)
            yield blob
