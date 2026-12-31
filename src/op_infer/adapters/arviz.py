"""Optional ArviZ snapshots and named MCMC diagnostics, using shared provenance.

No consumer model/data or inference library is imported here.
Only op_infer-authored snapshots are accepted; arbitrary sampler trees need an
explicit adapter with independently supplied provenance. Full authenticated
artifact authentication remains separate. Guarded incremental local publication
and shard reading live in ``op_infer.adapters.posterior_store``.
"""

from __future__ import annotations

import errno
import importlib
import importlib.metadata
import math
import os
import platform
import stat
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    Posterior,
    Provenance,
    SampledVariable,
    SnapshotSelection,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray
    from xarray import Dataset, DataTree

__all__ = [
    "DiagnosticComponent",
    "DiagnosticQuantity",
    "DiagnosticValue",
    "MCMCDiagnostics",
    "diagnose_mcmc",
    "from_arviz",
    "importance_pareto_k",
    "load_netcdf",
    "to_arviz",
    "write_netcdf",
]

_HEADER = "op_infer_posterior"
_GROUPS = ("posterior", "sample_stats", "log_likelihood")


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class _Variable(_Record):
    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    content: ArtifactReference


class _Group(_Record):
    name: Literal["posterior", "sample_stats", "log_likelihood"]
    variables: tuple[_Variable, ...]


class _Header(_Record):
    schema_version: Literal[1]
    provenance: Provenance
    sample_axis: Literal["chain", "seed"]
    coordinates: tuple[Coordinate, ...]
    groups: tuple[_Group, ...]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _strict_version(cls, value: object) -> object:
        if type(value) is not int:
            msg = "Snapshot schema version must be an integer"
            raise ValueError(msg)
        return value


def _host(values: object) -> NDArray[np.generic]:
    """Require an explicit portable NumPy snapshot boundary.

    Returns:
        Original host array; the caller copies it when taking the snapshot.

    Raises:
        TypeError: Native graphs/devices, masks or unsupported storage dtypes need
            explicit caller-side conversion rather than silent transfer/promotion.
    """
    if not isinstance(values, np.ndarray) or isinstance(values, np.ma.MaskedArray):
        msg = "Explicitly transfer/detach to unmasked NumPy before ArviZ snapshotting"
        raise TypeError(msg)
    if not (
        (values.dtype.kind in "biu" and values.dtype.itemsize <= 8)
        or (values.dtype.kind == "f" and values.dtype.itemsize in {4, 8})
    ):
        msg = "Snapshots support bool, 8-64 bit integers, and float32/float64"
        raise TypeError(msg)
    return values


def _content(values: NDArray[np.generic]) -> ArtifactReference:
    """Hash canonical little-endian C-order numeric bytes for snapshot integrity.

    Returns:
        Existing content-reference type; this is not authentication of its header.
    """
    canonical = values.astype(values.dtype.newbyteorder("<"), copy=False)
    return ArtifactReference.from_bytes(
        canonical.tobytes(order="C"), kind="numpy-c-little-endian-v1"
    )


def to_arviz[ArrayT](posterior: Posterior[ArrayT]) -> DataTree:
    """Take an independent host snapshot using ArviZ 1.x's DataTree conventions.

    Args:
        posterior: Valid native container whose values were explicitly transferred
            to NumPy. Live arrays are copied; later mutations do not change the tree.

    Returns:
        An xarray DataTree with versioned layout/shared provenance and array digests.
        Use :func:`write_netcdf` for compressed, atomically published files, or
        its standard ``to_netcdf(path, engine="netcdf4")`` for uncompressed output.

    Raises:
        ImportError: Install ``op_infer[arviz]`` to use this optional integration.
        TypeError: Values have not crossed the explicit host/storage boundary.
        ValueError: The current posterior layout is invalid, or it was restored from
            part of a snapshot (``posterior.selection`` is set).
    """
    posterior.validate()
    if posterior.selection is not None:
        msg = (
            "A partially loaded posterior is not a complete snapshot; load the "
            "whole snapshot to write or convert it"
        )
        raise ValueError(msg)
    for group in (posterior.draws, posterior.sample_stats, posterior.log_likelihood):
        for variable in group:
            _host(variable.values)

    import arviz_base as az  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    datasets: dict[str, xr.Dataset] = {}
    descriptors: list[_Group] = []
    variables = (posterior.draws, posterior.sample_stats, posterior.log_likelihood)
    for name, group in zip(_GROUPS, variables, strict=True):
        if not group:
            continue
        arrays = {
            variable.name: np.array(_host(variable.values), copy=True)
            for variable in group
        }
        records = tuple(
            _Variable(
                name=variable.name,
                dims=variable.dims,
                shape=arrays[variable.name].shape,
                dtype=arrays[variable.name].dtype.str,
                content=_content(arrays[variable.name]),
            )
            for variable in group
        )
        descriptors.append(
            _Group(
                name=cast(
                    "Literal['posterior', 'sample_stats', 'log_likelihood']", name
                ),
                variables=records,
            )
        )
        dimensions = {
            posterior.sample_axis,
            "draw",
            *(dim for variable in group for dim in variable.dims),
        }
        converted = az.from_dict(
            {name: arrays},
            sample_dims=[posterior.sample_axis, "draw"],
            coords={
                coordinate.name: list(coordinate.labels)
                for coordinate in posterior.coordinates
                if coordinate.name in dimensions
            },
            dims={variable.name: list(variable.dims) for variable in group},
        )
        dataset = converted[name].to_dataset()
        # ArviZ 1.0 does not automatically retain this attribute. Record the
        # explicit contract on every version rather than relying on rcParams.
        dataset.attrs["sample_dims"] = [posterior.sample_axis, "draw"]
        for stored in dataset.variables.values():
            stored.encoding["_FillValue"] = None
        datasets[name] = dataset
    header = _Header(
        schema_version=1,
        provenance=posterior.provenance,
        sample_axis=posterior.sample_axis,
        coordinates=posterior.coordinates,
        groups=tuple(descriptors),
    )
    datasets["/"] = xr.Dataset(attrs={_HEADER: header.model_dump_json()})
    return xr.DataTree.from_dict(datasets)


def _restore_group(
    tree: DataTree,
    descriptor: _Group,
    header: _Header,
    selected: frozenset[str] | None = None,
) -> tuple[SampledVariable[NDArray[np.generic]], ...]:
    """Restore one exact declared group, refusing alignment/casting/data corruption.

    Every declared variable's dimensions, shape and dtype are checked from
    metadata. Only ``selected`` variables (all when ``None``) are read and
    digest-checked.

    Returns:
        Detached host variables in the original order.

    Raises:
        ValueError: The tree disagrees with declared dimensions, coordinates or bytes.
    """
    node = tree[descriptor.name].to_dataset()
    names = tuple(variable.name for variable in descriptor.variables)
    if not names or len(set(names)) != len(names) or set(node.data_vars) != set(names):
        msg = "Snapshot variables differ from the declared group"
        raise ValueError(msg)
    _check_coordinates(node, descriptor, header)
    restored: list[SampledVariable[NDArray[np.generic]]] = []
    for variable in descriptor.variables:
        data = node[variable.name]
        dtype = np.dtype(variable.dtype)
        if (
            data.dims != (header.sample_axis, "draw", *variable.dims)
            or data.shape != variable.shape
            or (data.dtype.kind, data.dtype.itemsize) != (dtype.kind, dtype.itemsize)
        ):
            msg = "Snapshot dimension order, shape or dtype changed"
            raise ValueError(msg)
        if selected is not None and variable.name not in selected:
            continue
        copied = np.array(_host(np.asarray(data.values)), dtype=dtype, copy=True)
        if _content(copied) != variable.content:
            msg = "Snapshot array content does not match its recorded digest"
            raise ValueError(msg)
        restored.append(SampledVariable(variable.name, copied, variable.dims))
    return tuple(restored)


def _check_coordinates(node: Dataset, descriptor: _Group, header: _Header) -> None:
    """Require the group's recorded sample meaning and exact coordinate labels.

    Raises:
        ValueError: Sample-axis meaning, coordinate identity, order or types changed.
    """
    if tuple(node.attrs.get("sample_dims", ())) != (header.sample_axis, "draw"):
        msg = "Snapshot sample-axis meaning changed"
        raise ValueError(msg)
    dimensions = {
        header.sample_axis,
        "draw",
        *(dim for variable in descriptor.variables for dim in variable.dims),
    }
    coords = {
        coordinate.name: coordinate.labels
        for coordinate in header.coordinates
        if coordinate.name in dimensions
    }
    if set(node.coords) != dimensions:
        msg = "Snapshot coordinates differ from declared dimensions"
        raise ValueError(msg)
    for name, labels in coords.items():
        if node[name].dims != (name,) or tuple(node[name].values.tolist()) != labels:
            msg = "Snapshot coordinate identity/order changed"
            raise ValueError(msg)
        if any(
            type(actual) is not type(expected)
            for actual, expected in zip(node[name].values.tolist(), labels, strict=True)
        ):
            msg = "Snapshot coordinate scalar types changed"
            raise ValueError(msg)


def _selection(
    header: _Header,
    variables: Sequence[str] | None,
    groups: Sequence[str] | None,
) -> tuple[frozenset[str] | None, frozenset[str]]:
    """Resolve a requested posterior-variable and group subset against the header.

    Raises:
        TypeError: A selection is a bare string rather than a sequence of names.
        ValueError: Names are empty, repeated or not declared by the snapshot.
    """
    declared_groups = [group.name for group in header.groups]
    if isinstance(variables, str) or isinstance(groups, str):
        msg = "Select variables and groups with sequences of names, not a string"
        raise TypeError(msg)
    loaded = frozenset(declared_groups if groups is None else groups)
    if groups is not None and (
        len(loaded) != len(groups)
        or "posterior" not in loaded
        or not loaded <= set(declared_groups)
    ):
        msg = "Selected groups must be unique declared groups including 'posterior'"
        raise ValueError(msg)
    if variables is None:
        return None, loaded
    posterior = next(group for group in header.groups if group.name == "posterior")
    names = {variable.name for variable in posterior.variables}
    selected = frozenset(variables)
    if not selected or len(selected) != len(variables) or not selected <= names:
        msg = "Selected variables must be unique declared posterior variables"
        raise ValueError(msg)
    return selected, loaded


def from_arviz(
    tree: DataTree, *, expected: Provenance
) -> Posterior[NDArray[np.generic]]:
    """Restore an op_infer-authored snapshot, checking expected provenance first.

    Args:
        tree: DataTree produced by :func:`to_arviz`, possibly read from netCDF.
        expected: Independently supplied complete provenance required for reuse.

    Returns:
        Detached NumPy samples, with all original unit entries and seed/chain meaning.

    Raises:
        ValueError: Missing/unknown schema, provenance mismatch, undeclared data or
            inconsistent layout/content. Self-recorded digests detect corruption;
            they do not authenticate a header or verify referenced scientific claims.
    """
    return _restore(tree, expected, None, None)


def _restore(
    tree: DataTree,
    expected: Provenance,
    variables: Sequence[str] | None,
    groups: Sequence[str] | None,
) -> Posterior[NDArray[np.generic]]:
    """Check the header and layout, then restore the selected groups and variables.

    Returns:
        Detached NumPy container restricted to the selection and its coordinates.

    Raises:
        TypeError: The header is not JSON text.
        ValueError: The guarded snapshot contract is violated.
    """
    payload = tree.attrs.get(_HEADER)
    if payload is None:
        msg = "Missing op_infer snapshot header; legacy trees need an adapter"
        raise ValueError(msg)
    if not isinstance(payload, str):
        msg = "Snapshot header must be JSON text"
        raise TypeError(msg)
    header = _Header.model_validate_json(payload)
    header.provenance.require_match(expected)
    names = tuple(group.name for group in header.groups)
    if (
        "posterior" not in names
        or len(set(names)) != len(names)
        or set(tree.groups) != {"/", *(f"/{name}" for name in names)}
        or tree.data_vars
        or tree.coords
    ):
        msg = "Snapshot contains missing, duplicate or undeclared groups/root data"
        raise ValueError(msg)
    selected, loaded = _selection(header, variables, groups)
    restored = {
        group.name: _restore_group(
            tree, group, header, selected if group.name == "posterior" else None
        )
        for group in header.groups
        if group.name in loaded
    }
    used = {
        header.sample_axis,
        "draw",
        *(dim for group in restored.values() for item in group for dim in item.dims),
    }
    verified = tuple(
        (group.name, tuple(item.name for item in restored[group.name]))
        for group in header.groups
        if group.name in restored
    )
    read = {(group, name) for group, names in verified for name in names}
    left = (
        (
            group.name,
            tuple(v.name for v in group.variables if (group.name, v.name) not in read),
        )
        for group in header.groups
    )
    unread = tuple((group, names) for group, names in left if names)
    selection = SnapshotSelection(verified=verified, unread=unread) if unread else None
    return Posterior(
        draws=restored["posterior"],
        coordinates=tuple(item for item in header.coordinates if item.name in used),
        provenance=header.provenance,
        sample_axis=header.sample_axis,
        sample_stats=restored.get("sample_stats", ()),
        log_likelihood=restored.get("log_likelihood", ()),
        selection=selection,
    )


def load_netcdf(
    path: str | Path,
    *,
    expected: Provenance,
    variables: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
) -> Posterior[NDArray[np.generic]]:
    """Guard a netCDF snapshot before eagerly copying its sample arrays.

    By default every group and variable is read and digest-checked. A selection
    reads and checks only part of the file. The header, provenance and group
    membership of the whole file are always checked. For each loaded group, the
    coordinates and every declared variable's dimensions, shape and dtype are
    checked from metadata, but only loaded variables are read and compared with
    their recorded digests. Variables and groups left out are not read, so their
    corruption is not detected by this call. ``variables`` selects only within
    the posterior group; ``sample_stats`` and ``log_likelihood`` are read whole
    when loaded, so leave them out of ``groups`` to avoid reading them.

    Args:
        path: Local file written by :func:`write_netcdf`, or from :func:`to_arviz`
            using netCDF4.
        expected: Independently supplied complete provenance required for reuse.
        variables: Posterior-group variables to load, returned in their recorded
            order; ``None`` loads all of them.
        groups: Groups to load, which must include ``"posterior"``; ``None``
            loads every recorded group.

    Returns:
        Detached NumPy container; no lazy arrays or open file handles escape.
        Coordinates not used by the loaded variables are omitted. The provenance
        is that of the whole snapshot even when only part of it was verified, so
        a partial container records its scope in ``selection`` (``None`` only
        when every variable was read and verified), and :func:`to_arviz` and
        :func:`write_netcdf` refuse it.

    Raises:
        ImportError: The optional ``arviz`` extra is unavailable.
        OSError: The file cannot be read.
        TypeError: A selection is a bare string rather than a sequence of names.
        ValueError: The guarded snapshot contract is violated, or a selection is
            empty, repeated or names undeclared variables or groups.
    """
    import xarray as xr  # noqa: PLC0415

    with xr.open_datatree(
        path, engine="netcdf4", mask_and_scale=False, decode_times=False
    ) as tree:
        return _restore(tree, expected, variables, groups)


def write_netcdf[ArrayT](
    posterior: Posterior[ArrayT],
    path: str | Path,
    *,
    complevel: int = 4,
    shuffle: bool = True,
    overwrite: bool = False,
) -> Path:
    """Write a losslessly compressed snapshot atomically for :func:`load_netcdf`.

    The snapshot is exactly :func:`to_arviz`; only the netCDF4 storage encoding
    changes. Every sampled array is written with HDF5 zlib deflate and, by default,
    the byte-shuffle filter. Values, dtypes, coordinates, the versioned header and
    its content digests are unchanged, so :func:`load_netcdf` verifies the restored
    values exactly. Nothing is downcast; choose float32 explicitly before
    snapshotting when the scientific precision allows it.

    The file is written beside ``path`` under a short temporary name and flushed
    to disk, then published and the directory entry flushed, so an interrupted
    write never leaves a partial snapshot at ``path``. Without ``overwrite`` the
    file is published with an exclusive hard link, so a file that appears at
    ``path`` during the write is never replaced. Filesystems without hard links
    fall back to a check followed by a rename, which cannot exclude a concurrent
    writer. With ``overwrite`` an existing regular file keeps its permission
    bits. A symbolic link or other non-regular file at ``path`` is replaced by a
    regular file with default permissions; a link's target is left unchanged.
    An ``OSError`` after publication can only come from flushing the directory
    entry, in which case the snapshot is already in place.

    Args:
        posterior: Valid container whose values were explicitly transferred to NumPy.
        path: Destination netCDF file; its directory must already exist.
        complevel: Deflate level from 0 (uncompressed storage) to 9.
        shuffle: Apply the HDF5 byte-shuffle filter before compression.
        overwrite: Replace an existing file at ``path``; refused by default.

    Returns:
        The destination path.

    Raises:
        ImportError: Install ``op_infer[arviz]`` to use this optional integration.
        TypeError: Values have not crossed the explicit host/storage boundary, or
            ``complevel``/``shuffle`` have the wrong type.
        ValueError: The posterior layout is invalid, it was restored from part of a
            snapshot, or ``complevel`` is outside 0-9.
        FileExistsError: ``path`` exists and ``overwrite`` is false.
        FileNotFoundError: The destination directory does not exist.
        OSError: The file cannot be written.
    """
    if isinstance(complevel, bool) or not isinstance(complevel, int):
        msg = "complevel must be an integer from 0 to 9"
        raise TypeError(msg)
    if not 0 <= complevel <= 9:
        msg = "complevel must be an integer from 0 to 9"
        raise ValueError(msg)
    if not isinstance(shuffle, bool) or not isinstance(overwrite, bool):
        msg = "shuffle and overwrite must be booleans"
        raise TypeError(msg)
    destination = Path(path)
    if not destination.parent.is_dir():
        msg = f"Snapshot directory does not exist: {destination.parent}"
        raise FileNotFoundError(msg)
    if (destination.exists() or destination.is_symlink()) and not overwrite:
        msg = f"Refusing to replace existing snapshot {destination}"
        raise FileExistsError(msg)
    tree = to_arviz(posterior)
    compressed = complevel > 0
    encoding = {
        node.path: {
            name: {
                "_FillValue": None,
                "zlib": compressed,
                "complevel": complevel,
                "shuffle": shuffle and compressed,
            }
            for name in node.dataset.data_vars
        }
        for node in tree.subtree
        if node.dataset.data_vars
    }
    # A short name fits wherever the destination name fits.
    temporary = destination.parent / f".op_infer-{uuid.uuid4().hex[:16]}.nc.tmp"
    try:
        tree.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        with temporary.open("rb") as written:
            os.fsync(written.fileno())
        _publish(temporary, destination, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_directory(destination.parent)
    return destination


_NO_HARD_LINKS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})
_NO_DIRECTORY_FSYNC = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP})


def _publish(temporary: Path, destination: Path, *, overwrite: bool) -> None:
    """Move a flushed temporary snapshot to its destination name.

    Raises:
        FileExistsError: ``destination`` exists and ``overwrite`` is false.
    """
    if overwrite:
        try:
            existing = destination.lstat()
        except FileNotFoundError:
            existing = None
        if existing is not None and stat.S_ISREG(existing.st_mode):
            temporary.chmod(stat.S_IMODE(existing.st_mode))
        temporary.replace(destination)
        return
    try:
        os.link(temporary, destination)
    except FileExistsError:
        msg = f"Refusing to replace existing snapshot {destination}"
        raise FileExistsError(msg) from None
    except OSError as exc:
        if exc.errno not in _NO_HARD_LINKS:
            raise
        if destination.exists() or destination.is_symlink():
            msg = f"Refusing to replace existing snapshot {destination}"
            raise FileExistsError(msg) from None
        temporary.replace(destination)


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry so a published rename survives a crash.

    The snapshot is already atomically in place when this runs, so filesystems
    that cannot flush a directory (some network and FUSE mounts) are not
    reported as a failed write.
    """
    handle = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(handle)
    except OSError as exc:
        if exc.errno not in _NO_DIRECTORY_FSYNC:
            raise
    finally:
        os.close(handle)


class DiagnosticValue(_Record):
    """A named ArviZ method result or an explicit unavailable/undefined outcome.

    Available values are finite and positive; ESS is absolute and can exceed the
    number of draws for antithetic samples. No adequacy threshold is applied.

    Examples:
        >>> result = DiagnosticValue(
        ...     method="rank",
        ...     value=None,
        ...     status="unavailable",
        ...     reason="single_original_chain",
        ... )
        >>> result.status, result.value
        ('unavailable', None)
    """

    method: Literal["rank", "bulk", "tail"]
    value: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None
    status: Literal["available", "unavailable", "undefined"]
    reason: Annotated[str, Field(min_length=1, pattern=r"\S")] | None = None

    @model_validator(mode="after")
    def _outcome(self) -> Self:
        if (self.status == "available") != (self.value is not None) or (
            (self.reason is None) != (self.status == "available")
        ):
            msg = "Available diagnostics need a value; other outcomes need a reason"
            raise ValueError(msg)
        return self


class DiagnosticComponent(_Record):
    """One event element, indexed in its original named event dimensions."""

    index: tuple[int, ...]
    nonfinite_values: Annotated[int, Field(ge=0)] | None
    rank_rhat: DiagnosticValue
    bulk_ess: DiagnosticValue
    tail_ess: DiagnosticValue


class DiagnosticQuantity(_Record):
    """A selected variable with every event element retained, including failures.

    ``content`` hashes the copied host input in its original host dtype before
    float64 diagnostic calculation. It is unavailable if host conversion failed.
    The caller's definition reference identifies reported/aligned transformations.
    """

    name: str
    dims: tuple[str, ...]
    source_dtype: str
    host_dtype: str | None
    content: ArtifactReference | None
    components: tuple[DiagnosticComponent, ...]


class MCMCDiagnostics(_Record):
    """Versioned named diagnostic values, with original axes and provenance.

    Rank R-hat is ArviZ's maximum of rank-normalized split and folded R-hat.
    Tail ESS uses quantiles 0.05 and 0.95. Values do not imply sampler adequacy;
    thresholds, divergences and combined-gate qualification remain separate.
    """

    schema_version: Literal[1] = 1
    provenance: Provenance
    definition: ArtifactReference
    implementation_reference: ArtifactReference
    coordinates: tuple[Coordinate, ...]
    sample_axis: Literal["chain", "seed"]
    backend_versions: tuple[BackendVersion, ...]
    quantities: tuple[DiagnosticQuantity, ...]
    implementation: Literal["arviz_stats.base.array_stats"] = (
        "arviz_stats.base.array_stats"
    )
    diagnostic_dtype: Literal["float64"] = "float64"
    tail_probabilities: tuple[float, float] = (0.05, 0.95)
    relative_ess: Literal[False] = False

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: object) -> object:
        if type(value) is not int:
            msg = "Diagnostic schema version must be an integer"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _layout(self) -> Self:
        if self.tail_probabilities != (0.05, 0.95):
            msg = "Tail ESS is defined at quantiles 0.05 and 0.95"
            raise ValueError(msg)
        coords = {c.name: c.labels for c in self.coordinates}
        names = tuple(q.name for q in self.quantities)
        if (
            not names
            or len(set(names)) != len(names)
            or len(coords) != len(self.coordinates)
            or not {self.sample_axis, "draw"} <= coords.keys()
        ):
            msg = "Diagnostics need distinct quantities and sample coordinates"
            raise ValueError(msg)
        for quantity in self.quantities:
            if (
                len(set(quantity.dims)) != len(quantity.dims)
                or not set(quantity.dims) <= coords.keys()
                or {self.sample_axis, "draw"}.intersection(quantity.dims)
            ):
                msg = "Diagnostic dimensions need their original coordinates"
                raise ValueError(msg)
            expected = tuple(np.ndindex(*(len(coords[d]) for d in quantity.dims)))
            if tuple(c.index for c in quantity.components) != expected:
                msg = "Every event component must remain in original coordinate order"
                raise ValueError(msg)
            for component in quantity.components:
                if (
                    component.rank_rhat.method,
                    component.bulk_ess.method,
                    component.tail_ess.method,
                ) != ("rank", "bulk", "tail"):
                    msg = "Diagnostic method names do not match their fields"
                    raise ValueError(msg)
                available = any(
                    value.status == "available"
                    for value in (
                        component.rank_rhat,
                        component.bulk_ess,
                        component.tail_ess,
                    )
                )
                if available and (
                    self.sample_axis != "chain"
                    or len(coords["draw"]) < 4
                    or component.nonfinite_values != 0
                    or quantity.host_dtype is None
                    or quantity.content is None
                ):
                    msg = "Available diagnostics require finite original MCMC inputs"
                    raise ValueError(msg)
                if (
                    component.rank_rhat.status == "available"
                    and len(coords[self.sample_axis]) < 2
                ):
                    msg = "Rank R-hat requires two original chains"
                    raise ValueError(msg)
        return self

    @property
    def n_components(self) -> int:
        """Return the complete selected scalar-quantity denominator."""
        return sum(len(q.components) for q in self.quantities)

    @property
    def n_incomplete(self) -> int:
        """Count elements with any unavailable or undefined required diagnostic."""
        return sum(
            any(v.status != "available" for v in (c.rank_rhat, c.bulk_ess, c.tail_ess))
            for q in self.quantities
            for c in q.components
        )

    @property
    def adequacy_status(self) -> Literal["not_assessed"]:
        """Keep raw diagnostics distinct from a prespecified adequacy decision."""
        return "not_assessed"

    @classmethod
    def load_json(
        cls, payload: str, *, expected: Provenance, definition: ArtifactReference
    ) -> Self:
        """Load a report only with independently supplied context and definition.

        Returns:
            The validated immutable report; self-recorded hashes are not authentication.

        Raises:
            ValueError: Schema, layout, provenance or quantity definition differs.
        """
        result = cls.model_validate_json(payload)
        result.provenance.require_match(expected)
        if result.definition != definition:
            msg = "Reported-quantity definition differs"
            raise ValueError(msg)
        return result


def _unavailable_component(
    index: tuple[int, ...],
    reason: str,
    *,
    nonfinite: int | None = None,
    status: Literal["unavailable", "undefined"] = "unavailable",
) -> DiagnosticComponent:
    values = [
        DiagnosticValue(method=m, value=None, status=status, reason=reason)
        for m in ("rank", "bulk", "tail")
    ]
    return DiagnosticComponent(
        index=index,
        nonfinite_values=nonfinite,
        rank_rhat=values[0],
        bulk_ess=values[1],
        tail_ess=values[2],
    )


def _metric(
    method: Literal["rank", "bulk", "tail"], calculate: Callable[[], object]
) -> DiagnosticValue:
    try:
        value = float(np.asarray(calculate()).item())
    except Exception as error:  # noqa: BLE001 - retain a failed diagnostic in its denominator
        return DiagnosticValue(
            method=method,
            value=None,
            status="undefined",
            reason=f"reference_error:{type(error).__name__}:{error}",
        )
    if not math.isfinite(value) or value <= 0:
        return DiagnosticValue(
            method=method,
            value=None,
            status="undefined",
            reason="reference_returned_nonfinite_or_nonpositive",
        )
    return DiagnosticValue(method=method, value=value, status="available")


class _ArrayDiagnostics(Protocol):
    def rhat(self, data: NDArray[np.float64], **kwargs: object) -> object:
        """Call the documented array R-hat interface."""
        ...

    def ess(self, data: NDArray[np.float64], **kwargs: object) -> object:
        """Call the documented array ESS interface."""
        ...


def _diagnose_component(
    values: NDArray[np.generic], index: tuple[int, ...], stats: object
) -> DiagnosticComponent:
    numeric = cast("NDArray[np.number[Any]]", values)
    nonfinite = int(np.count_nonzero(~np.isfinite(numeric)))
    if nonfinite:
        return _unavailable_component(index, "nonfinite_input", nonfinite=nonfinite)
    if values.shape[1] < 4:
        return _unavailable_component(index, "fewer_than_four_draws", nonfinite=0)
    if values.dtype.kind in "iu" and (
        int(values.min()) < -(2**53) or int(values.max()) > 2**53
    ):
        return _unavailable_component(
            index, "integer_not_exact_in_float64", nonfinite=0
        )
    if np.all(values == values.flat[0]):
        return _unavailable_component(
            index, "constant_quantity", nonfinite=0, status="undefined"
        )
    if np.all(values == values[:, :1]):
        return _unavailable_component(
            index, "constant_within_each_chain", nonfinite=0, status="undefined"
        )
    data = values.astype(np.float64, copy=False)
    # Pin the documented NumPy implementation independently of global rcParams.
    reference = cast("_ArrayDiagnostics", stats)
    rhat = reference.rhat
    ess = reference.ess
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rank = (
            _metric(
                "rank",
                lambda: rhat(data, chain_axis=0, draw_axis=1, method="rank"),
            )
            if data.shape[0] >= 2
            else DiagnosticValue(
                method="rank",
                value=None,
                status="unavailable",
                reason="single_original_chain",
            )
        )
        bulk = _metric(
            "bulk",
            lambda: ess(data, chain_axis=0, draw_axis=1, method="bulk", relative=False),
        )
        tail = _metric(
            "tail",
            lambda: ess(
                data,
                chain_axis=0,
                draw_axis=1,
                method="tail",
                relative=False,
                prob=(0.05, 0.95),
            ),
        )
    return DiagnosticComponent(
        index=index, nonfinite_values=0, rank_rhat=rank, bulk_ess=bulk, tail_ess=tail
    )


def _diagnostic_host(values: object, shape: tuple[int, ...]) -> NDArray[np.generic]:
    host = np.array(_host(values), copy=True, order="C")
    if host.shape != shape:
        msg = "Host transfer must preserve original shape and axis order"
        raise ValueError(msg)
    return host


def diagnose_mcmc[ArrayT](
    posterior: Posterior[ArrayT],
    *,
    quantities: Sequence[str],
    definition: ArtifactReference,
    to_numpy: Callable[[ArrayT], NDArray[np.generic]] | None = None,
) -> MCMCDiagnostics:
    """Calculate named rank R-hat and absolute bulk/tail ESS using ArviZ Stats.

    Active consumer: Sheep_Immune's named reported/aligned quantity diagnostics.
    No estimator is reimplemented. Every selected scalar/event element remains
    present, including constants, nonfinite data and unsupported inputs.

    Args:
        posterior: Original post-warmup chain/draw container. Seed members are
            retained with unavailable MCMC diagnostics, never relabeled as chains.
        quantities: Explicit nonempty variable names in ``posterior.draws``, in
            reporting order. Derived/aligned quantities must be supplied there
            with their original sample axes and declared event coordinates.
        definition: Content reference to the reporting/transformation definition,
            including data-dependent alignment and sample selection when used.
        to_numpy: Explicit host-transfer/detachment callback for native arrays.
            Without it only unmasked supported NumPy arrays are read. Conversion
            must preserve shape/order; it does not authorize a new transformation.

    Returns:
        Immutable values/reasons, complete event denominator, dependency versions,
        original coordinates, host input digests and shared provenance. Calculation
        uses float64; source/host dtypes are recorded. No thresholds or pass label.

    Raises:
        ImportError: Install the diagnostics extra for ArviZ Stats.
        ValueError: Selection is empty, duplicated, unknown, or layout is invalid,
            or the draws carry importance weights, which these statistics ignore.
        TypeError: The original layout/backend is invalid or selection is a string.
    """
    posterior.validate()
    if posterior.log_weights is not None:
        msg = "R-hat and ESS assume equally weighted draws; these have log weights"
        raise ValueError(msg)
    if isinstance(quantities, str):
        msg = "Select distinct nonempty names as a sequence, not one string"
        raise TypeError(msg)
    names = tuple(quantities)
    variables = {variable.name: variable for variable in posterior.draws}
    if not names or len(set(names)) != len(names) or not set(names) <= variables.keys():
        msg = "Select distinct nonempty names from posterior.draws"
        raise ValueError(msg)
    try:
        stats = importlib.import_module("arviz_stats.base").array_stats
    except ImportError as error:
        msg = "Install op_infer[diagnostics] for named MCMC diagnostics"
        raise ImportError(msg) from error
    results = []
    coords = {
        coordinate.name: coordinate.labels for coordinate in posterior.coordinates
    }
    # Avoid contextual tuple inference through NumPy 2.0's indexing overloads.
    sample_slices = (slice(None), slice(None))
    for name in names:
        variable = variables[name]
        shape = tuple(
            len(coords[d]) for d in (posterior.sample_axis, "draw", *variable.dims)
        )
        indices = tuple(np.ndindex(*shape[2:]))
        host = None
        reason = None
        if posterior.sample_axis != "chain":
            reason = "seed_axis_is_not_mcmc_chains"
        else:
            try:
                supplied = (
                    variable.values if to_numpy is None else to_numpy(variable.values)
                )
                host = _diagnostic_host(supplied, shape)
            except Exception as error:  # noqa: BLE001 - retain unsupported selected quantities
                reason = f"unsupported_input:{type(error).__name__}:{error}"
                host = None
        components = tuple(
            _unavailable_component(index, reason or "unavailable_input")
            if host is None
            else _diagnose_component(host[sample_slices + index], index, stats)
            for index in indices
        )
        results.append(
            DiagnosticQuantity(
                name=name,
                dims=variable.dims,
                source_dtype=str(getattr(variable.values, "dtype", None)),
                host_dtype=None if host is None else host.dtype.str,
                content=None if host is None else _content(host),
                components=components,
            )
        )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("op_infer", "arviz-stats", "numpy", "scipy")
    }
    versions["python"] = platform.python_version()
    return MCMCDiagnostics(
        provenance=posterior.provenance,
        definition=definition,
        implementation_reference=ArtifactReference.from_bytes(
            Path(__file__).read_bytes(), kind="op-infer-arviz-adapter-source-v1"
        ),
        coordinates=posterior.coordinates,
        sample_axis=posterior.sample_axis,
        quantities=tuple(results),
        backend_versions=tuple(
            BackendVersion(name=name, version=value)
            for name, value in sorted(versions.items())
        ),
    )


def importance_pareto_k(
    log_weights: NDArray[np.float64], *, relative_efficiency: float = 1.0
) -> float:
    """Diagnose the upper importance-weight tail with native arviz-stats 1.x.

    This host boundary accepts at least 25 real floating log weights, including
    negative infinity for zero weights. It never filters samples or smooths the
    estimate. The native 1.x psislw kernel negates its input (a log-likelihood
    convention), so pass negative log weights to inspect the intended tail.
    The returned k may be nonfinite; the caller must retain an undefined outcome,
    not treat it as adequate. No threshold or automatic recovery is applied.

    Raises:
        ValueError: Weights, work count or efficiency controls are invalid.
        TypeError: Input does not have real floating dtype.
        ImportError: The diagnostics extra is unavailable.
    """
    values = np.asarray(log_weights)
    if values.dtype.kind != "f":
        msg = "Importance log weights must have real floating dtype"
        raise TypeError(msg)
    if (
        values.ndim != 1
        or values.size < 25
        or not np.all(np.isfinite(values) | np.isneginf(values))
        or not np.any(np.isfinite(values))
        or not np.isfinite(relative_efficiency)
        or relative_efficiency <= 0
    ):
        msg = "Provide at least 25 valid log weights and positive relative efficiency"
        raise ValueError(msg)
    stats = importlib.import_module("arviz_stats.base").array_stats
    _, k = stats.psislw(-values.astype(np.float64), r_eff=relative_efficiency, axis=-1)
    return float(k)
