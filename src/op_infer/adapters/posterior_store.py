"""Verified, incrementally read posterior shards for active consumers #8/#140.

This optional local-filesystem boundary reuses the existing posterior/netCDF
format. It does not sample, concatenate draws, authenticate self-recorded hashes
or provide durable sampler restart. The initial qualified filesystem is Linux
ext4 with cooperative exclusive owners, hard links, flock and directory fsync.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import os
import stat
import sys
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from op_infer.adapters.arviz import _Header, load_netcdf, write_netcdf
from op_infer.posterior import ArtifactReference, Coordinate, Posterior, Provenance

if TYPE_CHECKING:
    from collections.abc import Generator
    from types import TracebackType

    from numpy.typing import NDArray

__all__ = [
    "CollectionPolicy",
    "DrawRange",
    "LocalArtifact",
    "PosteriorStore",
    "PosteriorStorePlan",
    "StoreReference",
    "VariableLayout",
    "iter_posterior_shards",
    "resolve_artifact",
]

type _Nonnegative = Annotated[int, Field(ge=0, le=2**63 - 1)]
type _Positive = Annotated[int, Field(gt=0, le=2**63 - 1)]
type _Group = Literal["posterior", "sample_stats", "log_likelihood"]
_MAX_RECORD_BYTES = 1024 * 1024


class _Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", revalidate_instances="always"
    )

    @field_validator("schema_version", mode="before", check_fields=False)
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            msg = "Schema version must be an integer"
            raise ValueError(msg)
        return value


class DrawRange(_Record):
    """Half-open draw/transition coordinates without a whole-run label tuple.

    Attributes:
        start: Inclusive nonnegative coordinate.
        stop: Exclusive greater coordinate.
        stride: Positive integer increment; stores initially require one.
    """

    start: _Nonnegative
    stop: _Positive
    stride: _Positive = 1

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.stop <= self.start:
            msg = "A draw range must be nonempty and increasing"
            raise ValueError(msg)
        return self

    @property
    def count(self) -> int:
        """Return the number of labels, per chain/member."""
        return len(range(self.start, self.stop, self.stride))


class LocalArtifact(_Record):
    """An explicitly required local payload; descriptive provenance is separate.

    Attributes:
        reference: Independently expected artifact kind and exact byte digest.
        relative_path: Unambiguous relative path below the caller's root.
        bytes: Exact byte length, checked before hashing or loading.
    """

    reference: ArtifactReference
    relative_path: str
    bytes: _Nonnegative

    @field_validator("relative_path")
    @classmethod
    def _relative(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            not value
            or path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != value
            or value == "."
            or "\\" in value
        ):
            msg = "Artifact paths must be unambiguous relative POSIX paths"
            raise ValueError(msg)
        return value


class VariableLayout(_Record):
    """Independently expected group/name/event dimensions and exact storage dtype.

    Attributes:
        group: Posterior, sampled statistic or unit log-likelihood group.
        name: Portable variable identity within the group.
        dims: Ordered event dimension names, excluding member/draw axes.
        dtype: Exact NumPy portable dtype string, without silent promotion.
    """

    group: _Group
    name: str
    dims: tuple[str, ...] = ()
    dtype: str

    @model_validator(mode="after")
    def _portable(self) -> Self:
        for name in (self.name, *self.dims):
            if not name.isascii() or not name.isidentifier():
                msg = "Layout names must be portable ASCII identifiers"
                raise ValueError(msg)
        dtype = np.dtype(self.dtype)
        if dtype.str != self.dtype or not (
            (dtype.kind in "biu" and dtype.itemsize <= 8)
            or (dtype.kind == "f" and dtype.itemsize in {4, 8})
        ):
            msg = "Use the exact portable snapshot dtype string"
            raise ValueError(msg)
        if len(set(self.dims)) != len(self.dims):
            msg = "Event dimension names must be unique"
            raise ValueError(msg)
        return self


class CollectionPolicy(_Record):
    """Versioned bounded collection identity, separate from ordinary fit settings.

    Attributes:
        schema_version: Required policy schema; unknown versions are refused.
        chunk_size: Maximum retained draws per member in one shard.
        implementation: Exact collector/mode/version identity.
        final_partial_chunk: Retain the last incomplete chunk without padding.
        diagnostics: No automatic adequacy assessment is performed.
        max_shard_bytes: Independent file-size budget before candidate loading.
    """

    schema_version: Literal[1] = 1
    chunk_size: _Positive
    implementation: ArtifactReference
    final_partial_chunk: Literal["retain"] = "retain"
    diagnostics: Literal["not_assessed"] = "not_assessed"
    max_shard_bytes: _Positive = 64 * 1024 * 1024


class PosteriorStorePlan(_Record):
    """Immutable caller-expected identity, layout and planned coverage for #8/#140.

    ``required_artifacts`` is the explicit availability closure. Other references
    in provenance remain descriptive unless separately included here. All shards
    contain every member and exactly one consecutive draw range. Initial storage
    supports unit stride; durable native continuation is a separate capability.

    Attributes:
        schema_version: Required immutable-plan schema.
        fit_id: Explicit logical fit identity, unchanged across process attempts.
        provenance: Independently expected complete statistical/runtime identity.
        model_arguments: Fixed argument content/shape/dtype definition reference.
        sample_axis: Original chain or training-seed meaning.
        members: Exact ordered member labels and scalar types.
        events: Exact ordered non-sample coordinates.
        variables: Exact ordered groups, names, event dimensions and dtypes.
        draws: Independently planned half-open retained range, per member.
        collection: Separate versioned collection/retention/resource policy.
        required_artifacts: Explicit required local availability closure.
        filesystem: Initially qualified Linux ext4 publication semantics.
        thinning: Initially one transition per retained draw.
    """

    schema_version: Literal[1] = 1
    fit_id: Annotated[str, Field(min_length=1, pattern=r"\S")]
    provenance: Provenance
    model_arguments: ArtifactReference
    sample_axis: Literal["chain", "seed"] = "chain"
    members: Coordinate
    events: tuple[Coordinate, ...] = ()
    variables: tuple[VariableLayout, ...]
    draws: DrawRange
    collection: CollectionPolicy
    required_artifacts: tuple[LocalArtifact, ...] = ()
    filesystem: Literal["linux-ext4-v1"] = "linux-ext4-v1"
    thinning: Literal[1] = 1

    @model_validator(mode="after")
    def _layout(self) -> Self:
        names = tuple(c.name for c in (self.members, *self.events))
        keys = tuple((v.group, v.name) for v in self.variables)
        groups = tuple(v.group for v in self.variables)
        order = {"posterior": 0, "sample_stats": 1, "log_likelihood": 2}
        used = {dim for v in self.variables for dim in v.dims}
        if (
            self.members.name != self.sample_axis
            or "draw" in names
            or len(set(names)) != len(names)
            or not self.variables
            or "posterior" not in groups
            or len(set(keys)) != len(keys)
            or tuple(sorted(groups, key=order.__getitem__)) != groups
            or used != {c.name for c in self.events}
            or any(v.name in {*names, "draw"} for v in self.variables)
            or self.draws.stride != 1
            or type(self.thinning) is not int
        ):
            msg = (
                "Plan needs exact ordered groups, members/events and unit-stride draws"
            )
            raise ValueError(msg)
        paths = tuple(a.relative_path for a in self.required_artifacts)
        references = tuple(a.reference for a in self.required_artifacts)
        if len(set(paths)) != len(paths) or len(set(references)) != len(references):
            msg = "Required availability paths/references must be unambiguous"
            raise ValueError(msg)
        for variable in self.variables:
            if variable.group == "log_likelihood" and (
                variable.dims != ("unit",) or np.dtype(variable.dtype).kind != "f"
            ):
                msg = "Log likelihoods need a floating unit event dimension"
                raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Identify this entire plan, including collection policy and coverage."""
        return _reference(self, "op-infer-posterior-store-plan-v1")

    @property
    def generations(self) -> int:
        """Return the independently planned number of numeric shards."""
        return (
            self.draws.count + self.collection.chunk_size - 1
        ) // self.collection.chunk_size


class StoreReference(_Record):
    """Externally retained plan and final completion identities, without a URL.

    Attributes:
        plan: Complete independently expected store-plan byte identity.
        completion: Immutable final completion byte identity retained by the caller.
    """

    plan: ArtifactReference
    completion: ArtifactReference


class _Commit(_Record):
    schema_version: Literal[1] = 1
    plan: ArtifactReference
    generation: _Positive
    predecessor: ArtifactReference | None
    draws: DrawRange
    payload: LocalArtifact
    attempt: LocalArtifact


class _AttemptOpened(_Record):
    schema_version: Literal[1] = 1
    attempt: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    plan: ArtifactReference
    event: Literal["opened"] = "opened"


class _Head(_Record):
    schema_version: Literal[1] = 1
    generation: _Positive
    stop: _Positive
    commit: ArtifactReference


class _Completion(_Record):
    schema_version: Literal[1] = 1
    plan: ArtifactReference
    generations: _Positive
    terminal: ArtifactReference
    draws: DrawRange


def _bytes(record: BaseModel) -> bytes:
    return (
        json.dumps(
            record.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def _reference(record: BaseModel, kind: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(_bytes(record), kind=kind)


def _digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return f"sha256:{result.hexdigest()}"


def _safe(path: Path, *, directory: bool = False, publication: bool = False) -> Path:
    if ".." in path.parts:
        msg = "Store roots and paths must be unambiguous"
        raise ValueError(msg)
    for component in (path, *path.parents):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode):
            msg = "Store paths must not contain symbolic links"
            raise ValueError(msg)
    info = path.stat()
    if not (
        stat.S_ISDIR(info.st_mode)
        if directory
        else stat.S_ISREG(info.st_mode)
        and (info.st_nlink == 1 or (publication and _pending_link_pair(path)))
    ):
        msg = "Expected a directory or an unlinked regular payload file"
        raise ValueError(msg)
    return path


def _pending_link_pair(path: Path) -> bool:
    info = path.stat()
    if info.st_nlink != 2:
        return False
    matches = 0
    with os.scandir(path.parent) as entries:
        for entry in entries:
            suffix = entry.name.removeprefix(".pending-")
            if (
                entry.name.startswith(".pending-")
                and len(suffix) == 32
                and all(c in "0123456789abcdef" for c in suffix)
            ):
                other = entry.stat(follow_symlinks=False)
                matches += int(
                    (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino)
                )
    return matches == 1


def resolve_artifact(
    artifact: LocalArtifact, *, expected: ArtifactReference, root: str | Path
) -> Path:
    """Verify one explicitly expected kind/digest/length within a supplied root.

    Active consumer: #8's required availability closure. This checks integrity
    against the independent reference; it does not authenticate the caller.

    Returns:
        A verified local regular file, with no network access or link resolution.

    Raises:
        ValueError: References, size, hash or containment differ, or links occur.
        OSError: The required file is unavailable.
    """
    artifact = LocalArtifact.model_validate(artifact)
    if artifact.reference != expected:
        msg = "Artifact differs from independently expected kind/content"
        raise ValueError(msg)
    base = _safe(Path(root).absolute(), directory=True)
    path = _safe(base / artifact.relative_path)
    if path.stat().st_size != artifact.bytes or _digest(path) != expected.digest:
        msg = "Required artifact byte length/content differs"
        raise ValueError(msg)
    return path


def _filesystem(root: Path) -> None:
    if sys.platform != "linux":
        msg = "Posterior stores initially require qualified Linux ext4"
        raise ValueError(msg)
    match = ""
    filesystem = ""
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        mount = fields[4].replace("\\040", " ").replace("\\134", "\\")
        if root.is_relative_to(mount) and len(mount) >= len(match):
            match, filesystem = mount, fields[fields.index("-") + 1]
    if filesystem != "ext4":
        msg = "Unqualified filesystem: posterior stores initially require Linux ext4"
        raise ValueError(msg)


def _flush(directory: Path) -> None:
    handle = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _publish(path: Path, payload: bytes, *, replace: bool = False) -> None:
    if len(payload) > _MAX_RECORD_BYTES:
        msg = "Store metadata exceeds the fixed one-MiB record budget"
        raise ValueError(msg)
    temporary = path.parent / f".pending-{uuid.uuid4().hex}"
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        if path.exists() or path.is_symlink():
            _safe(path, publication=True)
        temporary.replace(path)
    else:
        os.link(temporary, path)
        temporary.unlink()
    _flush(path.parent)


def _read[RecordT: BaseModel](path: Path, cls: type[RecordT]) -> RecordT:
    path = _safe(path, publication=True)
    _filesystem(path)
    if path.stat().st_size > _MAX_RECORD_BYTES:
        msg = "Store metadata exceeds the fixed one-MiB record budget"
        raise ValueError(msg)
    payload = path.read_bytes()
    result = cls.model_validate_json(payload)
    if payload != _bytes(result):
        msg = "Store records require exact canonical bytes"
        raise ValueError(msg)
    return result


def _range(plan: PosteriorStorePlan, generation: int) -> DrawRange:
    start = plan.draws.start + (generation - 1) * plan.collection.chunk_size
    return DrawRange(
        start=start, stop=min(start + plan.collection.chunk_size, plan.draws.stop)
    )


def _check_posterior[ArrayT](
    posterior: Posterior[ArrayT], plan: PosteriorStorePlan, draws: DrawRange
) -> None:
    posterior.validate()
    posterior.provenance.require_match(plan.provenance)
    if posterior.selection is not None or posterior.sample_axis != plan.sample_axis:
        msg = (
            "Committed shards must be complete snapshots with the expected sample axis"
        )
        raise ValueError(msg)
    expected_coordinates = (
        plan.members,
        Coordinate(name="draw", labels=tuple(range(draws.start, draws.stop))),
        *plan.events,
    )
    variables = tuple(
        VariableLayout(
            group=cast("_Group", group),
            name=v.name,
            dims=v.dims,
            dtype=np.dtype(getattr(v.values, "dtype", None)).str,
        )
        for group, values in zip(
            ("posterior", "sample_stats", "log_likelihood"),
            (posterior.draws, posterior.sample_stats, posterior.log_likelihood),
            strict=True,
        )
        for v in values
    )
    if (
        tuple(c.model_dump_json() for c in posterior.coordinates)
        != tuple(c.model_dump_json() for c in expected_coordinates)
        or variables != plan.variables
    ):
        msg = "Shard coordinate identity/order, groups/sites/events or dtype differs"
        raise ValueError(msg)


def _commit_path(root: Path, generation: int) -> Path:
    return root / "commits" / f"{generation:020d}.json"


def _verify_commit(
    root: Path,
    plan: PosteriorStorePlan,
    generation: int,
    predecessor: ArtifactReference | None,
) -> tuple[_Commit, ArtifactReference, Posterior[NDArray[np.generic]]]:
    commit, reference = _commit_metadata(root, plan, generation, predecessor)
    path = resolve_artifact(
        commit.payload, expected=commit.payload.reference, root=root
    )
    _preflight_snapshot(path, plan, commit.draws)
    posterior = load_netcdf(path, expected=plan.provenance)
    _check_posterior(posterior, plan, commit.draws)
    return commit, reference, posterior


def _commit_metadata(
    root: Path,
    plan: PosteriorStorePlan,
    generation: int,
    predecessor: ArtifactReference | None,
) -> tuple[_Commit, ArtifactReference]:
    commit = _read(_commit_path(root, generation), _Commit)
    if (
        commit.plan != plan.reference
        or commit.generation != generation
        or commit.predecessor != predecessor
        or commit.draws != _range(plan, generation)
        or commit.payload.reference.kind != "op-infer-posterior-netcdf-v1"
        or not commit.payload.relative_path.startswith("payloads/")
        or commit.attempt.reference.kind != "op-infer-posterior-store-attempt-v1"
        or not commit.attempt.relative_path.startswith("attempts/")
        or commit.attempt.bytes > _MAX_RECORD_BYTES
        or commit.payload.bytes > plan.collection.max_shard_bytes
    ):
        msg = "Commit has conflicting identity, predecessor or draw coverage"
        raise ValueError(msg)
    attempt = resolve_artifact(
        commit.attempt, expected=commit.attempt.reference, root=root
    )
    _filesystem(attempt)
    event = _read(attempt, _AttemptOpened)
    if event.plan != plan.reference:
        msg = "Committed attempt identity does not belong to this plan"
        raise ValueError(msg)
    return commit, _reference(commit, "op-infer-posterior-store-commit-v1")


def _check_commit_names(root: Path, plan: PosteriorStorePlan, *, prefix: int) -> None:
    # Stream directory entries, retaining no manifest proportional to shard count.
    with os.scandir(_safe(root / "commits", directory=True)) as entries:
        for entry in entries:
            if entry.name.startswith(".pending-"):
                continue  # Retained interrupted publication evidence, never progress.
            stem, extension = Path(entry.name).stem, Path(entry.name).suffix
            if (
                not stem.isdecimal()
                or extension != ".json"
                or entry.name != f"{int(stem):020d}.json"
                or not 1 <= int(stem) <= plan.generations
                or int(stem) > prefix
            ):
                msg = "Conflicting generation or stranded later commit beyond a gap"
                raise ValueError(msg)
            _safe(Path(entry.path), publication=True)


def _storage_dtype_matches(
    actual: np.dtype[np.generic], expected: np.dtype[np.generic]
) -> bool:
    kinds = {"b", "i"} if expected.kind == "b" else {expected.kind}
    return actual.itemsize == expected.itemsize and actual.kind in kinds


def _physical_chunks(value: object) -> None:
    variable = cast("Any", value)  # Optional netCDF4's untyped metadata boundary.
    chunks = variable.chunking()
    if chunks == "contiguous":
        return
    shape = variable.shape
    if (
        not isinstance(chunks, (list, tuple))
        or len(chunks) != len(shape)
        or any(
            type(n) is not int or not 0 < n <= size
            for n, size in zip(chunks, shape, strict=True)
        )
    ):
        msg = "Snapshot physical chunks exceed the independently bounded shape"
        raise ValueError(msg)


def _physical_group(value: object, used: set[str], names: set[str]) -> None:
    node = cast("Any", value)
    if (
        node.groups
        or set(node.dimensions) != used
        or set(node.variables) != used | names
    ):
        msg = "Snapshot physical groups/dimensions/variables differ from layout"
        raise ValueError(msg)
    if any(d.isunlimited() for d in node.dimensions.values()):
        msg = "Snapshot stores require fixed physical dimensions"
        raise ValueError(msg)


def _physical_coordinates(
    value: object, coordinates: tuple[Coordinate, ...], used: set[str]
) -> None:
    node = cast("Any", value)
    for coordinate in coordinates:
        if coordinate.name not in used:
            continue
        variable = node.variables[coordinate.name]
        if {
            "scale_factor",
            "add_offset",
            "_Unsigned",
            "_Encoding",
            "dtype",
        }.intersection(variable.ncattrs()):
            msg = "Snapshot coordinate encoding differs before numeric loading"
            raise ValueError(msg)
        if variable.shape != (len(coordinate.labels),) or variable.dimensions != (
            coordinate.name,
        ):
            msg = "Snapshot coordinate dimensions differ from independent layout"
            raise ValueError(msg)
        scalar = type(coordinate.labels[0])
        dtype = np.dtype(variable.dtype)
        allowed = (
            variable.dtype is str
            if scalar is str
            else dtype.kind == ("i" if scalar is int else "f") and dtype.itemsize == 8
        )
        if not allowed:
            msg = "Snapshot coordinate dtype differs from independent scalar type"
            raise ValueError(msg)
        _physical_chunks(variable)
        variable.set_auto_maskandscale(False)
        variable.set_auto_chartostring(False)
        labels = tuple(np.asarray(variable[:]).tolist())
        if labels != coordinate.labels or tuple(type(v) for v in labels) != tuple(
            type(v) for v in coordinate.labels
        ):
            msg = "Snapshot coordinate values differ before numeric loading"
            raise ValueError(msg)


def _expected_header(
    payload: object, plan: PosteriorStorePlan, coordinates: tuple[Coordinate, ...]
) -> _Header:
    if not isinstance(payload, str) or len(payload.encode()) > _MAX_RECORD_BYTES:
        msg = "Snapshot metadata exceeds the fixed one-MiB record budget"
        raise ValueError(msg)
    header = _Header.model_validate_json(payload)
    header.provenance.require_match(plan.provenance)
    layouts = tuple(
        VariableLayout(group=g.name, name=v.name, dims=v.dims, dtype=v.dtype)
        for g in header.groups
        for v in g.variables
    )
    if (
        header.sample_axis != plan.sample_axis
        or tuple(c.model_dump_json() for c in header.coordinates)
        != tuple(c.model_dump_json() for c in coordinates)
        or layouts != plan.variables
    ):
        msg = "Snapshot metadata differs from independent layout before numeric loading"
        raise ValueError(msg)
    return header


def _preflight_snapshot(path: Path, plan: PosteriorStorePlan, draws: DrawRange) -> None:
    # netCDF metadata is inspected before xarray can construct coordinate indexes
    # or eagerly copy any numeric samples. Reuse this package's snapshot schema.
    _filesystem(path)
    netcdf = importlib.import_module("netCDF4")
    coordinates = (
        plan.members,
        Coordinate(name="draw", labels=tuple(range(draws.start, draws.stop))),
        *plan.events,
    )
    lengths = {c.name: len(c.labels) for c in coordinates}
    with netcdf.Dataset(path, mode="r") as dataset:
        header = _expected_header(
            dataset.getncattr("op_infer_posterior"), plan, coordinates
        )
        if (
            set(dataset.groups) != {g.name for g in header.groups}
            or dataset.variables
            or dataset.dimensions
        ):
            msg = "Snapshot physical groups differ from the independent layout"
            raise ValueError(msg)
        for group in header.groups:
            node = dataset.groups[group.name]
            used = {
                plan.sample_axis,
                "draw",
                *(d for v in group.variables for d in v.dims),
            }
            _physical_group(node, used, {v.name for v in group.variables})
            _physical_coordinates(node, coordinates, used)
            for variable in group.variables:
                dims = (plan.sample_axis, "draw", *variable.dims)
                shape = tuple(lengths[d] for d in dims)
                physical = node.variables[variable.name]
                _physical_chunks(physical)
                actual_dtype = np.dtype(physical.dtype)
                expected_dtype = np.dtype(variable.dtype)
                if not _storage_dtype_matches(actual_dtype, expected_dtype):
                    msg = "Snapshot physical dtype differs before numeric loading"
                    raise ValueError(msg)
                if (
                    variable.shape != shape
                    or physical.shape != shape
                    or physical.dimensions != dims
                ):
                    msg = "Snapshot numeric shape exceeds the independent layout"
                    raise ValueError(msg)


class PosteriorStore:
    """Exclusive local owner of a verified incremental posterior store (#8/#140).

    Use as a context manager. Reopening verifies and recovers published commits;
    it grants no permission to restart a native sampler. Orphan/pending payloads
    and failed attempt events are preserved, never adopted without a commit.
    """

    def __init__(self, root: str | Path, plan: PosteriorStorePlan) -> None:
        """Record independently supplied expectations without opening a writer."""
        self._root = Path(root).absolute()
        self._plan = PosteriorStorePlan.model_validate(plan)
        self._handle: int | None = None
        self._generation = 0
        self._terminal: ArtifactReference | None = None
        self._attempt: LocalArtifact | None = None
        self._failed = False

    @property
    def root(self) -> Path:
        """Return the fixed explicit local store root."""
        return self._root

    @property
    def plan(self) -> PosteriorStorePlan:
        """Return the independently expected immutable plan."""
        return self._plan

    @property
    def generation(self) -> int:
        """Return verified committed shard count, never orphan file count."""
        return self._generation

    @property
    def committed_draws(self) -> int:
        """Return verified retained draws per member."""
        return min(
            self._generation * self.plan.collection.chunk_size, self.plan.draws.count
        )

    def __enter__(self) -> Self:
        """Lock, validate the plan/closure and recover the contiguous valid prefix.

        Returns:
            This exclusive owner, with no whole-run numeric arrays retained.

        Raises:
            OSError: The filesystem, required payload or owner lock is unavailable.
            ValueError: Any existing identity, layout, coverage or link is invalid.
        """
        if self._handle is not None:
            msg = "Store owner is already open"
            raise ValueError(msg)
        _safe(self.root.parent, directory=True)
        _filesystem(self.root.parent)
        self.root.mkdir(mode=0o700, exist_ok=True)
        _safe(self.root, directory=True)
        _filesystem(self.root)
        _flush(self.root.parent)
        handle = os.open(
            self.root / "OWNER.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            _safe(self.root / "OWNER.lock")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._handle = handle
            self._failed = False
            for name in ("commits", "payloads", "attempts"):
                directory = self.root / name
                directory.mkdir(mode=0o700, exist_ok=True)
                _safe(directory, directory=True)
                _filesystem(directory)
            self._open_plan()
            for artifact in self.plan.required_artifacts:
                resolve_artifact(artifact, expected=artifact.reference, root=self.root)
            self._recover()
            attempt = _AttemptOpened(attempt=uuid.uuid4().hex, plan=self.plan.reference)
            payload = _bytes(attempt)
            self._attempt = LocalArtifact(
                reference=ArtifactReference.from_bytes(
                    payload, kind="op-infer-posterior-store-attempt-v1"
                ),
                relative_path=f"attempts/{attempt.attempt}-opened.json",
                bytes=len(payload),
            )
            _publish(self.root / self._attempt.relative_path, payload)
        except BaseException:
            self._handle = None
            os.close(handle)
            raise
        return self

    def _open_plan(self) -> None:
        plan_path = self.root / "plan.json"
        if plan_path.exists() or plan_path.is_symlink():
            if _read(plan_path, PosteriorStorePlan).reference != self.plan.reference:
                msg = "Existing plan differs from independent expectations"
                raise ValueError(msg)
        else:
            _publish(plan_path, _bytes(self.plan))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Retain any failed attempt identity/reason, then release the owner lock."""
        try:
            if exc is not None and self._attempt is not None and not self._failed:
                self._fail(exc)
        finally:
            if self._handle is not None:
                os.close(self._handle)
                self._handle = None

    def _require_owner(self) -> None:
        if self._handle is None:
            msg = "Open the posterior store as an exclusive context manager"
            raise ValueError(msg)
        if self._failed:
            msg = "This attempt failed; close and verify recovery before further writes"
            raise ValueError(msg)

    def _active_attempt(self) -> LocalArtifact:
        self._require_owner()
        if self._attempt is None:
            msg = "No opened attempt identity is available"
            raise ValueError(msg)
        return self._attempt

    def _fail(self, error: BaseException) -> None:
        self._failed = True
        if self._attempt is not None:
            event = {
                "schema_version": 1,
                "attempt": self._attempt.model_dump(mode="json"),
                "event": "failed",
                "error_type": type(error).__name__,
                "reason": str(error),
            }
            try:
                _publish(
                    self.root / "attempts" / f"{uuid.uuid4().hex}-failed.json",
                    (json.dumps(event, sort_keys=True) + "\n").encode(),
                )
            except BaseException as publication_error:
                error.add_note(
                    f"Failure-event publication also failed: {publication_error}"
                )
                raise error from publication_error

    def _head(self) -> _Head | None:
        path = self.root / "head.json"
        return _read(path, _Head) if path.exists() or path.is_symlink() else None

    def _recover(self) -> None:
        self._generation, self._terminal = 0, None
        head = self._head()
        if head is not None and head.generation > self.plan.generations:
            msg = "Head is ahead of planned coverage"
            raise ValueError(msg)
        for generation in range(1, self.plan.generations + 1):
            path = _commit_path(self.root, generation)
            if not path.exists() and not path.is_symlink():
                break
            commit, reference, posterior = _verify_commit(
                self.root, self.plan, generation, self._terminal
            )
            del posterior
            if (
                head is not None
                and head.generation == generation
                and head
                != _Head(
                    generation=generation, stop=commit.draws.stop, commit=reference
                )
            ):
                msg = "Head conflicts with authoritative commit"
                raise ValueError(msg)
            self._generation, self._terminal = generation, reference
        _check_commit_names(self.root, self.plan, prefix=self._generation)
        if head is not None and head.generation > self._generation:
            msg = "Head is ahead of missing/corrupt commits"
            raise ValueError(msg)
        if self._terminal is not None:
            current = _Head(
                generation=self._generation,
                stop=_range(self.plan, self._generation).stop,
                commit=self._terminal,
            )
            if head != current:
                _publish(self.root / "head.json", _bytes(current), replace=True)
        completion = self.root / "completion.json"
        if completion.exists() or completion.is_symlink():
            self._check_completion(_read(completion, _Completion))

    def _check_completion(self, completion: _Completion) -> None:
        if (
            self._terminal is None
            or completion
            != _Completion(
                plan=self.plan.reference,
                generations=self.plan.generations,
                terminal=self._terminal,
                draws=self.plan.draws,
            )
            or self._generation != self.plan.generations
        ):
            msg = "Completion does not prove independently planned exact coverage"
            raise ValueError(msg)

    def append[ArrayT](self, posterior: Posterior[ArrayT]) -> None:
        """Verify and commit one complete expected chunk; failures stop the call.

        Host conversion must be explicit before calling this method. Numeric
        payloads and adverse orphan evidence are never stored as JSON.

        Raises:
            ValueError: The owner, identity, layout or next exact range is invalid.
            OSError: Publication or flushing fails; recovery checks committed state.
        """
        self._require_owner()
        try:
            self._append(posterior)
        except BaseException as error:
            self._fail(error)
            raise

    def _append[ArrayT](self, posterior: Posterior[ArrayT]) -> None:
        if self._generation >= self.plan.generations:
            msg = "Planned coverage is already committed"
            raise ValueError(msg)
        generation = self._generation + 1
        draws = _range(self.plan, generation)
        _check_posterior(posterior, self.plan, draws)
        path = self.root / "payloads" / f"{uuid.uuid4().hex}.nc"
        write_netcdf(posterior, path)
        _flush(path.parent)  # Store guarantees are stricter than generic snapshots.
        payload = LocalArtifact(
            reference=ArtifactReference(
                kind="op-infer-posterior-netcdf-v1", digest=_digest(path)
            ),
            relative_path=str(path.relative_to(self.root)),
            bytes=path.stat().st_size,
        )
        if payload.bytes > self.plan.collection.max_shard_bytes:
            msg = "Published shard exceeds independently planned file-size budget"
            raise ValueError(msg)
        _preflight_snapshot(path, self.plan, draws)
        verified = load_netcdf(
            resolve_artifact(payload, expected=payload.reference, root=self.root),
            expected=self.plan.provenance,
        )
        _check_posterior(verified, self.plan, draws)
        del verified
        commit = _Commit(
            plan=self.plan.reference,
            generation=generation,
            predecessor=self._terminal,
            draws=draws,
            payload=payload,
            attempt=self._active_attempt(),
        )
        _publish(_commit_path(self.root, generation), _bytes(commit))
        # Publication is authoritative; a failed head write is recovered on reopen.
        self._generation = generation
        self._terminal = _reference(commit, "op-infer-posterior-store-commit-v1")
        _publish(
            self.root / "head.json",
            _bytes(
                _Head(generation=generation, stop=draws.stop, commit=self._terminal)
            ),
            replace=True,
        )

    def complete(self) -> StoreReference:
        """Verify full planned coverage and publish an immutable terminal reference.

        Returns:
            The plan/completion reference to retain independently outside the store.

        Raises:
            ValueError: Coverage is incomplete or any commit/payload is invalid.
            OSError: Verification, publication or flushing fails.
        """
        self._require_owner()
        self._recover()
        if self._generation != self.plan.generations or self._terminal is None:
            msg = "Cannot complete missing planned coverage"
            raise ValueError(msg)
        completion = _Completion(
            plan=self.plan.reference,
            generations=self.plan.generations,
            terminal=self._terminal,
            draws=self.plan.draws,
        )
        path = self.root / "completion.json"
        if not path.exists():
            _publish(path, _bytes(completion))
        else:
            self._check_completion(_read(path, _Completion))
        return StoreReference(
            plan=self.plan.reference,
            completion=_reference(completion, "op-infer-posterior-store-completion-v1"),
        )


def _qualified_directories(root: Path) -> None:
    for name in ("commits", "payloads", "attempts"):
        _filesystem(_safe(root / name, directory=True))


def iter_posterior_shards(
    reference: StoreReference, *, expected: PosteriorStorePlan, root: str | Path
) -> Generator[Posterior[NDArray[np.generic]], None, None]:
    """Read verified complete shards incrementally under a shared owner lock.

    Active consumers: #8's guarded reading and #140's bounded projections.
    Only exhausting this iterator verifies every payload. An early stop is partial
    inspection, not certification of the complete store. Callers own any arrays
    they retain; this iterator never concatenates or keeps historical shards.

    Args:
        reference: Plan/completion identity retained independently by the caller.
        expected: Independently expected provenance, layout, policy and denominator.
        root: Explicit local root; no arbitrary URL or reference fetching.

    Yields:
        One detached complete host snapshot with its original member/event labels.

    Raises:
        ValueError: Any expected identity, link, layout or coverage differs.
        OSError: An owner conflicts, or required metadata/payload is unavailable.
    """
    expected = PosteriorStorePlan.model_validate(expected)
    reference = StoreReference.model_validate(reference)
    base = _safe(Path(root).absolute(), directory=True)
    _filesystem(base)
    if (
        reference.plan != expected.reference
        or _read(base / "plan.json", PosteriorStorePlan).reference != expected.reference
    ):
        msg = "Store plan differs from independent expectations"
        raise ValueError(msg)
    lock = _safe(base / "OWNER.lock")
    handle = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        _qualified_directories(base)
        completion = _read(base / "completion.json", _Completion)
        if (
            _reference(completion, "op-infer-posterior-store-completion-v1")
            != reference.completion
            or completion.plan != reference.plan
            or completion.generations != expected.generations
            or completion.draws != expected.draws
        ):
            msg = "Completion differs from independent reference/coverage"
            raise ValueError(msg)
        for artifact in expected.required_artifacts:
            resolve_artifact(artifact, expected=artifact.reference, root=base)
        _check_commit_names(base, expected, prefix=expected.generations)
        head_path = base / "head.json"
        head = (
            _read(head_path, _Head)
            if head_path.exists() or head_path.is_symlink()
            else None
        )
        if head is not None and head.generation > expected.generations:
            msg = "Head is ahead of authoritative planned coverage"
            raise ValueError(msg)
        # Anchor the metadata chain before yielding the first numeric shard.
        predecessor = None
        for generation in range(1, expected.generations + 1):
            commit, current = _commit_metadata(base, expected, generation, predecessor)
            if (
                head is not None
                and head.generation == generation
                and head
                != _Head(generation=generation, stop=commit.draws.stop, commit=current)
            ):
                msg = "Head conflicts with authoritative commit"
                raise ValueError(msg)
            predecessor = current
        if predecessor != completion.terminal:
            msg = "Terminal commit differs from independently anchored completion"
            raise ValueError(msg)
        predecessor = None
        for generation in range(1, expected.generations + 1):
            commit, current, posterior = _verify_commit(
                base, expected, generation, predecessor
            )
            if generation == expected.generations and current != completion.terminal:
                msg = "Terminal commit differs from independently anchored completion"
                raise ValueError(msg)
            predecessor = current
            yield posterior
            del posterior
    finally:
        os.close(handle)
