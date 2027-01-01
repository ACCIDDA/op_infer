"""Allowlisted, bounded native-state representation for #8 and #140.

This codec contains no sampler update. Callers verify the exact native runtime
before using it and publish its numeric payload with an independently bound
envelope. JSON stores only tree/layout metadata; numeric values remain in NPZ.
"""

from __future__ import annotations

import importlib
import io
import math
import stat
import zipfile
from collections import OrderedDict
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
from pydantic import Field

from op_infer.adapters.posterior_store import _Record

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

# Exact native states and recursively validated metadata have heterogeneous types.
# ruff: noqa: ANN401, SLF001

_HMC_FIELDS = (
    "i",
    "z",
    "z_grad",
    "potential_energy",
    "energy",
    "r",
    "trajectory_length",
    "num_steps",
    "accept_prob",
    "mean_accept_prob",
    "diverging",
    "adapt_state",
    "rng_key",
)
_ADAPT_FIELDS = (
    "step_size",
    "inverse_mass_matrix",
    "mass_matrix_sqrt",
    "mass_matrix_sqrt_inv",
    "ss_state",
    "mm_state",
    "window_idx",
    "rng_key",
)
_DTYPES = frozenset(("|b1", "<i4", "<i8", "<u4", "<u8", "<f4", "<f8"))
_KEYS = {"threefry2x32": (2,), "rbg": (4,), "unsafe_rbg": (4,)}

type _Bound = Annotated[int, Field(gt=0, le=2**31 - 1)]


class _Limits(_Record):
    """Independent preallocation bounds, fixed in the caller's store plan."""

    compressed_bytes: _Bound = 1024 * 1024
    numeric_bytes: _Bound = 8 * 1024 * 1024
    metadata_bytes: _Bound = 256 * 1024
    leaves: _Bound = 4096
    nodes: _Bound = 16384
    depth: _Bound = 32
    rank: _Bound = 8
    dimension: _Bound = 1024 * 1024
    npy_header_bytes: _Bound = 4096


def _classes() -> tuple[Any, Any]:
    hmc = importlib.import_module("numpyro.infer.hmc").HMCState
    adapt = importlib.import_module("numpyro.infer.hmc_util").HMCAdaptState
    if hmc._fields != _HMC_FIELDS or adapt._fields != _ADAPT_FIELDS:
        msg = "Native state field order differs from the qualified codec"
        raise ValueError(msg)
    return hmc, adapt


def _key(value: object) -> dict[str, Any]:
    if type(value) is str:
        return {"kind": "str", "value": value}
    if type(value) is tuple and all(type(part) is str for part in value):
        return {"kind": "tuple", "value": list(value)}
    msg = "Native state dictionary keys must be strings or tuples of strings"
    raise TypeError(msg)


def _decode_key(value: Any) -> str | tuple[str, ...]:
    if type(value) is dict and set(value) == {"kind", "value"}:
        if value["kind"] == "str" and type(value["value"]) is str:
            return value["value"]
        if (
            value["kind"] == "tuple"
            and type(value["value"]) is list
            and all(type(part) is str for part in value["value"])
        ):
            return tuple(value["value"])
    msg = "Invalid native dictionary-key metadata"
    raise ValueError(msg)


def _shape(value: object, limits: _Limits) -> tuple[int, ...]:
    if (
        type(value) is not list
        or len(value) > limits.rank
        or any(
            type(dim) is not int or dim < 0 or dim > limits.dimension for dim in value
        )
    ):
        msg = "Native state shape exceeds its independent bound"
        raise ValueError(msg)
    return tuple(value)


def _encode(
    state: Any, limits: _Limits
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Copy one synchronized native state, preserving exact classes and weakness."""
    jax = importlib.import_module("jax")
    hmc, adapt = _classes()
    arrays: dict[str, NDArray[Any]] = {}
    active: set[int] = set()
    nodes, numeric_bytes = 0, 0

    def walk(value: Any, depth: int, recur: Any) -> dict[str, Any]:
        nonlocal nodes, numeric_bytes
        nodes += 1
        if nodes > limits.nodes or depth > limits.depth or id(value) in active:
            msg = "Native state tree exceeds bounds or contains a cycle"
            raise ValueError(msg)
        if value is None:
            return {"kind": "none"}
        kind = (
            "hmc"
            if type(value) is hmc
            else "adapt"
            if type(value) is adapt
            else "dict"
            if type(value) is dict
            else "ordered_dict"
            if type(value) is OrderedDict
            else "tuple"
            if type(value) is tuple
            else None
        )
        if kind is not None:
            active.add(id(value))
            try:
                if kind in {"dict", "ordered_dict"}:
                    return {
                        "kind": kind,
                        "items": [
                            [_key(key), recur(item, depth + 1, recur)]
                            for key, item in value.items()
                        ],
                    }
                return {
                    "kind": kind,
                    "items": [recur(item, depth + 1, recur) for item in value],
                }
            finally:
                active.remove(id(value))
        if not isinstance(value, jax.Array) or any(
            d.platform != "cpu" for d in value.devices()
        ):
            msg = "Native state leaves must be explicit CPU JAX arrays"
            raise TypeError(msg)
        rng = jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key)
        implementation = str(jax.random.key_impl(value)) if rng else None
        numeric = jax.random.key_data(value) if rng else value
        logical_shape = _shape(list(value.shape), limits)
        physical_shape = _shape(list(numeric.shape), limits)
        dtype = np.dtype(numeric.dtype)
        if (
            len(arrays) >= limits.leaves
            or dtype.str not in _DTYPES
            or (
                rng
                and (
                    implementation not in _KEYS
                    or physical_shape != logical_shape + _KEYS[implementation]
                )
            )
        ):
            msg = "Unsupported native leaf dtype, PRNG implementation or leaf count"
            raise ValueError(msg)
        numeric_bytes += math.prod(physical_shape) * dtype.itemsize
        if numeric_bytes > limits.numeric_bytes:
            msg = "Native state exceeds the uncompressed numeric budget"
            raise ValueError(msg)
        value.block_until_ready()
        host = np.array(numeric, order="C", copy=True)
        if host.shape != physical_shape or host.dtype != dtype:
            msg = "Native host copy changed its preflighted dtype or shape"
            raise ValueError(msg)
        name = f"leaf{len(arrays):05d}"
        arrays[name] = host
        return {
            "kind": "leaf",
            "name": name,
            "dtype": host.dtype.str,
            "shape": list(logical_shape),
            "physical_shape": list(physical_shape),
            "weak_type": False if rng else bool(value.weak_type),
            "rng": implementation,
        }

    # Pass recursion explicitly: a self-capturing local function would retain
    # host arrays in a cycle until cyclic GC, across subsequent retained chunks.
    tree = walk(state, 0, walk)
    _leaves(tree, limits)
    return tree, arrays


def _leaves(tree: object, limits: _Limits) -> dict[str, dict[str, Any]]:  # noqa: C901, PLR0915 -- bounded recursive schema validation
    """Validate metadata completely before allocating or reconstructing arrays."""
    leaves: dict[str, dict[str, Any]] = {}
    nodes, numeric_bytes = 0, 0

    def walk(value: Any, depth: int, recur: Any) -> None:  # noqa: C901, PLR0912 -- explicit allowlisted node types
        nonlocal nodes, numeric_bytes
        nodes += 1
        if nodes > limits.nodes or depth > limits.depth or type(value) is not dict:
            msg = "Invalid or over-budget native tree metadata"
            raise ValueError(msg)
        kind = value.get("kind")
        if kind == "none" and set(value) == {"kind"}:
            return
        if kind in {"tuple", "hmc", "adapt", "dict", "ordered_dict"}:
            if set(value) != {"kind", "items"} or type(value["items"]) is not list:
                msg = "Invalid native tree node"
                raise ValueError(msg)
            items = value["items"]
            if kind in {"dict", "ordered_dict"}:
                keys = []
                for pair in items:
                    if type(pair) is not list or len(pair) != 2:
                        msg = "Invalid native dictionary entry"
                        raise ValueError(msg)
                    keys.append(_decode_key(pair[0]))
                    recur(pair[1], depth + 1, recur)
                if len(set(keys)) != len(keys):
                    msg = "Duplicate native dictionary keys"
                    raise ValueError(msg)
            else:
                if (kind == "hmc" and len(items) != len(_HMC_FIELDS)) or (
                    kind == "adapt" and len(items) != len(_ADAPT_FIELDS)
                ):
                    msg = "Native state field count differs"
                    raise ValueError(msg)
                for item in items:
                    recur(item, depth + 1, recur)
            return
        if kind != "leaf" or set(value) != {
            "kind",
            "name",
            "dtype",
            "shape",
            "physical_shape",
            "weak_type",
            "rng",
        }:
            msg = "Unknown native leaf metadata"
            raise ValueError(msg)
        name = value["name"]
        if name != f"leaf{len(leaves):05d}" or len(leaves) >= limits.leaves:
            msg = "Native leaf names must be unique, ordered and bounded"
            raise ValueError(msg)
        dtype = value["dtype"]
        shape, physical = (
            _shape(value["shape"], limits),
            _shape(value["physical_shape"], limits),
        )
        rng = value["rng"]
        if (
            type(dtype) is not str
            or dtype not in _DTYPES
            or type(value["weak_type"]) is not bool
            or (
                rng is not None
                and (
                    type(rng) is not str
                    or rng not in _KEYS
                    or dtype != "<u4"
                    or value["weak_type"]
                )
            )
            or physical != shape + (() if rng is None else _KEYS[rng])
        ):
            msg = "Native dtype, weakness, shape or key implementation differs"
            raise ValueError(msg)
        numeric_bytes += math.prod(physical) * np.dtype(dtype).itemsize
        if numeric_bytes > limits.numeric_bytes:
            msg = "Native state exceeds the uncompressed numeric budget"
            raise ValueError(msg)
        leaves[name] = value

    walk(tree, 0, walk)
    if type(tree) is not dict or tree.get("kind") != "hmc":
        msg = "Checkpoint root must be the exact native HMCState"
        raise ValueError(msg)
    return leaves


def _load_arrays(path: Path, tree: object, limits: _Limits) -> dict[str, NDArray[Any]]:
    """Preflight ZIP/NPY headers and sizes before numeric decompression."""
    leaves = _leaves(tree, limits)
    if path.stat().st_size > limits.compressed_bytes:
        msg = "Compressed native checkpoint exceeds its budget"
        raise ValueError(msg)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != len(leaves) or {m.filename for m in members} != {
            f"{name}.npy" for name in leaves
        }:
            msg = "Native checkpoint has duplicate, missing or extra members"
            raise ValueError(msg)
        for member in members:
            metadata = leaves[member.filename.removesuffix(".npy")]
            numeric = (
                math.prod(metadata["physical_shape"])
                * np.dtype(metadata["dtype"]).itemsize
            )
            if (
                member.flag_bits & 1
                or member.compress_type != zipfile.ZIP_DEFLATED
                or stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG)
                or member.file_size > numeric + limits.npy_header_bytes + 12
            ):
                msg = "Unsafe or over-budget native NPZ member"
                raise ValueError(msg)
            with archive.open(member) as stream:
                read_magic: Any = np.lib.format.read_magic
                version = read_magic(stream)
                if version != (1, 0):
                    msg = "Native checkpoint requires bounded NPY version1 headers"
                    raise ValueError(msg)
                length_bytes = stream.read(2)
                length = int.from_bytes(length_bytes, "little")
                if (
                    len(length_bytes) != 2
                    or length > limits.npy_header_bytes
                    or 10 + length + numeric != member.file_size
                ):
                    msg = "Native NPY header length exceeds its pre-read budget"
                    raise ValueError(msg)
                header = stream.read(length)
                if len(header) != length:
                    msg = "Native NPY header is truncated"
                    raise ValueError(msg)
                read_header: Any = np.lib.format.read_array_header_1_0
                shape, fortran, dtype = read_header(
                    io.BytesIO(length_bytes + header),
                    max_header_size=limits.npy_header_bytes,
                )
                if (
                    tuple(metadata["physical_shape"]) != shape
                    or fortran
                    or dtype.str != metadata["dtype"]
                    or dtype.hasobject
                    or stream.tell() + numeric != member.file_size
                ):
                    msg = "Native NPY header differs from its expected leaf"
                    raise ValueError(msg)
    with np.load(path, allow_pickle=False) as payload:
        return {name: np.array(payload[name], order="C", copy=True) for name in leaves}


def _restore(tree: object, arrays: dict[str, NDArray[Any]], limits: _Limits) -> Any:
    """Reconstruct only allowlisted classes, preserving each leaf's exact bits."""
    leaves = _leaves(tree, limits)
    if set(arrays) != set(leaves):
        msg = "Numeric checkpoint members differ from validated metadata"
        raise ValueError(msg)
    jax = importlib.import_module("jax")
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        msg = "Native checkpoint reconstruction requires CPU float64 enabled"
        raise ValueError(msg)
    convert = importlib.import_module("jax._src.lax.lax")._convert_element_type
    xp = importlib.import_module("jax.numpy")
    hmc, adapt = _classes()

    def walk(value: Any, recur: Any) -> Any:
        kind = value["kind"]
        if kind == "none":
            return None
        if kind in {"dict", "ordered_dict"}:
            pairs = [
                (_decode_key(key), recur(item, recur)) for key, item in value["items"]
            ]
            return dict(pairs) if kind == "dict" else OrderedDict(pairs)
        if kind in {"tuple", "hmc", "adapt"}:
            items = tuple(recur(item, recur) for item in value["items"])
            return (
                hmc(*items)
                if kind == "hmc"
                else adapt(*items)
                if kind == "adapt"
                else items
            )
        array = arrays[value["name"]]
        if (
            type(array) is not np.ndarray
            or array.dtype.str != value["dtype"]
            or list(array.shape) != value["physical_shape"]
        ):
            msg = "Decoded numeric leaf differs from expected dtype or shape"
            raise ValueError(msg)
        # device_put(may_alias=False) and array(copy=True) can still retain the
        # input ndarray on this CPU runtime. Copy the converted device value.
        device = xp.asarray(array).copy()
        device.block_until_ready()
        restored = (
            jax.random.wrap_key_data(device, impl=value["rng"])
            if value["rng"] is not None
            else convert(device, array.dtype, weak_type=value["weak_type"])
        )
        restored.block_until_ready()
        numeric = np.asarray(
            jax.random.key_data(restored) if value["rng"] is not None else restored
        )
        if (
            any(d.platform != "cpu" for d in restored.devices())
            or list(restored.shape) != value["shape"]
            or (False if value["rng"] is not None else bool(restored.weak_type))
            != value["weak_type"]
            or numeric.dtype != array.dtype
            or numeric.shape != array.shape
            or numeric.tobytes() != array.tobytes()
        ):
            msg = "Native state reconstruction changed dtype, shape, weakness or bytes"
            raise ValueError(msg)
        return restored

    return walk(tree, walk)
