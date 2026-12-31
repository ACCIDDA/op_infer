"""Align several observation channels to the units they were measured on.

A unit, such as a host, can contribute different channels at different times.
This module turns one table per channel into padded arrays with masks, which
``StatisticalModel.log_prob``, a NumPyro model and masked-cohort NPE all accept.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Self

import numpy as np
from array_api_compat import array_namespace, is_torch_array
from pydantic import Field, StringConstraints, model_validator

from op_infer.posterior import ArtifactReference
from op_infer.priors import _Record

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

__all__ = ["ChannelLayout", "ChannelRecords", "CohortLayout", "UnitCohort", "UnitTimes"]

type _Name = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]


def _frozen(values: ArrayLike) -> NDArray[Any]:
    array = np.array(values)
    if array.dtype.kind in "iuf" and not _same_numbers(values, array):
        msg = "Numeric array construction must preserve values exactly"
        raise ValueError(msg)
    array.setflags(write=False)
    return array


def _same_numbers(values: ArrayLike, converted: NDArray[Any]) -> bool:
    # Object comparisons use Python's exact integer/float comparison, avoiding
    # NumPy's promotion of large integers to an already rounded float64 value.
    original = np.asarray(values, dtype=object)
    same = original == converted.astype(object)
    if converted.dtype.kind == "f":
        same |= np.not_equal(original, original) & np.isnan(converted)
    return bool(np.all(same))


def _float64_exact(values: ArrayLike) -> NDArray[np.float64]:
    source = np.asarray(values)
    if source.dtype.kind not in "iuf":
        msg = "Columns must contain numeric values"
        raise ValueError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(values, dtype=np.float64)
    if not _same_numbers(values, converted):
        msg = "Numeric values must be exactly representable as float64"
        raise ValueError(msg)
    return converted


@dataclass(frozen=True, slots=True, init=False)
class ChannelRecords:
    """One channel's measurements as aligned columns, one row per measurement.

    Rows can be in any order, and a unit can have several rows at one time. Leave
    out missing measurements instead of recording NaN. ``cell_data`` holds the
    extra columns a law scores with, such as ``status`` and ``lower_limit`` for
    ``CensoredNormalObservation``. Times convert to float64 without rounding;
    numeric input columns must retain their values when NumPy constructs them.

    Examples:
        >>> records = ChannelRecords(
        ...     units=("b", "a"), times=[1.0, 0.5], values=[2.0, 3.0]
        ... )
        >>> records.values.tolist()
        [2.0, 3.0]
    """

    units: tuple[str, ...]
    times: NDArray[np.float64]
    values: NDArray[Any]
    cell_data: Mapping[str, NDArray[Any]]

    def __init__(
        self,
        units: Sequence[str],
        times: ArrayLike,
        values: ArrayLike,
        cell_data: Mapping[str, ArrayLike] | None = None,
    ) -> None:
        """Copy the columns and refuse unequal lengths or missing values."""
        units = tuple(units)
        if any(not isinstance(unit, str) or not unit.strip() for unit in units):
            msg = "Measurement units must be nonempty strings"
            raise ValueError(msg)
        columns = {
            "times": _frozen(_float64_exact(times)),
            "values": _frozen(values),
        }
        extra = {name: _frozen(column) for name, column in (cell_data or {}).items()}
        if any(not isinstance(name, str) or not name.strip() for name in extra):
            msg = "Cell-data column names must be nonempty strings"
            raise ValueError(msg)
        for name, column in (*columns.items(), *extra.items()):
            if column.shape != (len(units),) or column.dtype.kind not in "iuf":
                msg = f"Column {name!r} needs one number for each of the units' rows"
                raise ValueError(msg)
        if not np.isfinite(columns["times"]).all():
            msg = "Measurement times must be finite"
            raise ValueError(msg)
        if not extra and not np.isfinite(columns["values"]).all():
            msg = "Leave missing measurements out instead of recording NaN"
            raise ValueError(msg)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "times", columns["times"])
        object.__setattr__(self, "values", columns["values"])
        object.__setattr__(self, "cell_data", MappingProxyType(extra))


class ChannelLayout(_Record):
    """Name one channel and the most measurements any unit has on it."""

    name: _Name
    size: Annotated[int, Field(ge=1)]


class CohortLayout(_Record):
    """Fix the units, channels and padded sizes before looking at the data.

    The order of ``units`` is the first axis of every array. A unit with no
    measurements stays in the cohort with an empty mask.

    Examples:
        >>> layout = CohortLayout(
        ...     units=("a", "b"),
        ...     channels=(
        ...         ChannelLayout(name="load", size=2),
        ...         ChannelLayout(name="titre", size=1),
        ...     ),
        ... )
        >>> cohort = layout.align(
        ...     {
        ...         "load": ChannelRecords(
        ...             units=("a", "a", "b"),
        ...             times=[0.0, 2.0, 1.0],
        ...             values=[3.0, 1.0, 2.0],
        ...         ),
        ...         "titre": ChannelRecords(
        ...             units=("b",), times=[4.0], values=[0.5]
        ...         ),
        ...     }
        ... )
        >>> cohort.masks["load"].tolist()
        [[True, True], [True, False]]
        >>> cohort.time_grid().times.tolist()
        [[0.0, 2.0, 2.0], [1.0, 4.0, 4.0]]
    """

    units: Annotated[tuple[_Name, ...], Field(min_length=1)]
    channels: Annotated[tuple[ChannelLayout, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        names = [channel.name for channel in self.channels]
        if len(set(names)) != len(names) or len(set(self.units)) != len(self.units):
            msg = "Cohort units and channels need distinct names"
            raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Identify units, channels and padded sizes, not the measurements."""
        return ArtifactReference.from_bytes(
            self.model_dump_json().encode(), kind="cohort-layout-v1"
        )

    def align(self, records: Mapping[str, ChannelRecords]) -> UnitCohort:
        """Sort each channel by unit and time, and pad it to its declared size.

        Padded times repeat the unit's last measurement time on any channel, so
        solvers always receive finite, nondecreasing times. Units with no
        measurements get time zero. Padded values are NaN.

        Raises:
            ValueError: Channels, units or measurement counts do not fit, or
                measurement values would round when converted to float64.
        """
        names = [channel.name for channel in self.channels]
        if set(records) != set(names):
            msg = f"Records must cover exactly the channels {names}"
            raise ValueError(msg)
        position = {unit: index for index, unit in enumerate(self.units)}
        unknown = sorted(
            {
                str(unit)
                for table in records.values()
                for unit in table.units
                if unit not in position
            }
        )
        if unknown:
            msg = f"Records name units outside the cohort: {unknown}"
            raise ValueError(msg)
        last = np.full(len(self.units), -np.inf)
        for table in records.values():
            rows = np.asarray([position[unit] for unit in table.units], dtype=np.intp)
            np.maximum.at(last, rows, np.asarray(table.times))
        last = np.where(np.isfinite(last), last, 0.0)
        times, values, masks, cell_data = {}, {}, {}, {}
        for channel in self.channels:
            table = records[channel.name]
            rows = np.asarray([position[unit] for unit in table.units], dtype=np.intp)
            counts = np.bincount(rows, minlength=len(self.units))
            if counts.max() > channel.size:
                crowded = self.units[int(counts.argmax())]
                msg = (
                    f"Unit {crowded!r} has {counts.max()} measurements on channel "
                    f"{channel.name!r}, more than its declared size {channel.size}"
                )
                raise ValueError(msg)
            order = np.lexsort((np.asarray(table.times), rows))
            rows = rows[order]
            starts = np.cumsum(counts) - counts
            cells = (rows, np.arange(len(rows)) - starts[rows])
            shape = (len(self.units), channel.size)
            times[channel.name] = np.broadcast_to(last[:, None], shape).copy()
            times[channel.name][cells] = np.asarray(table.times)[order]
            masks[channel.name] = np.zeros(shape, dtype=np.bool_)
            masks[channel.name][cells] = True

            def pad(
                column: ArrayLike,
                *,
                floating: bool = False,
                order: NDArray[Any] = order,
                cells: tuple[NDArray[Any], ...] = cells,
                shape: tuple[int, int] = shape,
            ) -> NDArray[Any]:
                source = _float64_exact(column) if floating else np.asarray(column)
                if floating or source.dtype.kind == "f":
                    padded = np.full(
                        shape, np.nan, dtype=np.float64 if floating else source.dtype
                    )
                else:
                    padded = np.zeros(shape, dtype=source.dtype)
                padded[cells] = source[order]
                return padded

            values[channel.name] = pad(table.values, floating=True)
            cell_data[channel.name] = {
                name: pad(column) for name, column in table.cell_data.items()
            }
        return UnitCohort(self, times, values, masks, cell_data)


@dataclass(frozen=True, slots=True)
class UnitTimes:
    """One sorted time grid per unit that covers every channel.

    ``times`` has shape ``(units, sum of channel sizes)``. Solve each unit once on
    its row, for example with ``DynamicFixedForwardSettings``, then use ``select``
    to read a channel's values. Repeated times are normal: they come from padding
    and from channels measured together.
    """

    times: NDArray[np.float64]
    positions: Mapping[str, NDArray[np.intp]]

    def __post_init__(self) -> None:
        """Copy the grid and reject invalid channel indices."""
        times = _frozen(self.times)
        if (
            times.ndim != 2
            or min(times.shape) < 1
            or times.dtype.kind not in "iuf"
            or not np.isfinite(times).all()
            or np.any(times[:, 1:] < times[:, :-1])
        ):
            msg = "Unit times must be a finite, nondecreasing two-dimensional grid"
            raise ValueError(msg)
        positions = {name: _frozen(index) for name, index in self.positions.items()}
        for index in positions.values():
            if (
                index.ndim != 2
                or index.shape[0] != times.shape[0]
                or index.dtype.kind not in "iu"
                or np.any(index < 0)
                or np.any(index >= times.shape[1])
            ):
                msg = (
                    "Channel positions must be integer indices within each unit's grid"
                )
                raise ValueError(msg)
        object.__setattr__(self, "times", _frozen(_float64_exact(times)))
        object.__setattr__(self, "positions", MappingProxyType(positions))

    def select(self, channel: str, solution: Any) -> Any:  # noqa: ANN401
        """Take a channel's cells from a ``(..., units, times)`` array.

        Returns:
            Native array with shape ``(..., units, channel size)``.

        Raises:
            ValueError: The solution does not end with this grid's shape.
        """
        xp = array_namespace(solution)
        if tuple(solution.shape[-2:]) != self.times.shape:
            msg = f"Solution must end with the grid shape {self.times.shape}"
            raise ValueError(msg)
        # Flat positions work in every namespace, including batched solutions.
        units, width = self.times.shape
        flat = (np.arange(units)[:, None] * width + self.positions[channel]).reshape(-1)
        batch = tuple(solution.shape[:-2])
        options = {"device": solution.device} if is_torch_array(solution) else {}
        taken = xp.take(
            xp.reshape(solution, (*batch, units * width)),
            xp.asarray(flat, **options),
            axis=-1,
        )
        return xp.reshape(taken, (*batch, *self.positions[channel].shape))


@dataclass(frozen=True, slots=True)
class UnitCohort:
    """Hold one aligned cohort as read-only NumPy arrays.

    Every array has shape ``(units, channel size)``. ``True`` in a mask means
    observed. Build cohorts with ``CohortLayout.align``.
    """

    layout: CohortLayout
    times: Mapping[str, NDArray[np.float64]]
    values: Mapping[str, NDArray[np.float64]]
    masks: Mapping[str, NDArray[np.bool_]]
    cell_data: Mapping[str, Mapping[str, NDArray[Any]]]

    def __post_init__(self) -> None:
        """Copy arrays and check them against the layout."""
        for name in ("times", "values", "masks"):
            arrays = {key: _frozen(array) for key, array in getattr(self, name).items()}
            self._check(arrays)
            object.__setattr__(self, name, MappingProxyType(arrays))
        extra = {
            channel: MappingProxyType(
                {name: _frozen(array) for name, array in columns.items()}
            )
            for channel, columns in self.cell_data.items()
        }
        self._check(extra)
        if any(mask.dtype != np.bool_ for mask in self.masks.values()):
            msg = "Cohort masks must be boolean"
            raise ValueError(msg)
        for times in self.times.values():
            if (
                times.dtype.kind not in "iuf"
                or not np.isfinite(times).all()
                or np.any(times[:, 1:] < times[:, :-1])
            ):
                msg = "Cohort times must be finite and nondecreasing"
                raise ValueError(msg)
        if any(
            array.dtype.kind not in "iuf"
            for array in (
                *self.values.values(),
                *(column for columns in extra.values() for column in columns.values()),
            )
        ):
            msg = "Cohort values and cell data must be numeric"
            raise ValueError(msg)
        for name in ("times", "values"):
            object.__setattr__(
                self,
                name,
                MappingProxyType(
                    {
                        key: _frozen(_float64_exact(array))
                        for key, array in getattr(self, name).items()
                    }
                ),
            )
        object.__setattr__(self, "cell_data", MappingProxyType(extra))

    def _check(self, arrays: Mapping[str, Any]) -> None:
        shapes = {
            channel.name: (len(self.layout.units), channel.size)
            for channel in self.layout.channels
        }
        fits = set(arrays) == set(shapes) and all(
            column.shape == shapes[name]
            for name, item in arrays.items()
            for column in (item.values() if isinstance(item, Mapping) else (item,))
        )
        if not fits:
            msg = f"Cohort arrays must have the layout's channels and shapes {shapes}"
            raise ValueError(msg)

    @property
    def reference(self) -> ArtifactReference:
        """Identify the layout and every observed or padded cell."""
        digest = hashlib.sha256(self.layout.reference.digest.encode())
        for channel in self.layout.channels:
            columns = {
                "times": self.times[channel.name],
                "values": self.values[channel.name],
                "mask": self.masks[channel.name],
                **{
                    f"cell_data/{name}": column
                    for name, column in sorted(self.cell_data[channel.name].items())
                },
            }
            for name, column in columns.items():
                portable = column.astype(column.dtype.newbyteorder("<"))
                header = json.dumps([channel.name, name, portable.dtype.str])
                digest.update(header.encode() + portable.tobytes())
        return ArtifactReference.from_bytes(digest.digest(), kind="unit-cohort-v1")

    def records(self) -> dict[str, ChannelRecords]:
        """Return the observed cells as tables, sorted by unit and then time."""
        tables = {}
        for channel in self.layout.channels:
            mask = self.masks[channel.name]
            tables[channel.name] = ChannelRecords(
                units=tuple(self.layout.units[row] for row in np.nonzero(mask)[0]),
                times=self.times[channel.name][mask],
                values=self.values[channel.name][mask],
                cell_data={
                    name: column[mask]
                    for name, column in self.cell_data[channel.name].items()
                },
            )
        return tables

    def scoring_arguments(self, xp: Any = np) -> dict[str, Any]:  # noqa: ANN401
        """Return ``observed``, ``masks`` and ``cell_data`` for a scoring call.

        Pass them on as ``model.log_prob(..., **cohort.scoring_arguments(jnp))``.

        Args:
            xp: Namespace for the arrays, such as ``jax.numpy`` or ``torch``.
        """
        return {
            "observed": {n: xp.asarray(np.array(v)) for n, v in self.values.items()},
            "masks": {n: xp.asarray(np.array(v)) for n, v in self.masks.items()},
            "cell_data": {
                channel: {n: xp.asarray(np.array(v)) for n, v in columns.items()}
                for channel, columns in self.cell_data.items()
                if columns
            },
        }

    def time_grid(self) -> UnitTimes:
        """Merge every channel's times into one sorted grid per unit."""
        names = [channel.name for channel in self.layout.channels]
        merged = np.concatenate([self.times[name] for name in names], axis=1)
        order = np.argsort(merged, axis=1, kind="stable")
        inverse = np.argsort(order, axis=1, kind="stable")
        edges = np.cumsum([channel.size for channel in self.layout.channels])[:-1]
        return UnitTimes(
            _frozen(np.take_along_axis(merged, order, axis=1)),
            {
                name: _frozen(part)
                for name, part in zip(
                    names, np.split(inverse, edges, axis=1), strict=True
                )
            },
        )

    def features(
        self,
        values: Mapping[str, ArrayLike] | None = None,
        *,
        cell_data: Mapping[str, Mapping[str, ArrayLike]] | None = None,
        columns: Mapping[str, Sequence[str]] | None = None,
    ) -> NDArray[np.float64]:
        """Encode each unit as one row for ``fit_npe`` and its masked embedding.

        Every cell becomes a presence flag, its time, its value and the channel's
        ``cell_data`` columns in name order. Unobserved cells are all zeros, so the
        flag is what separates a missing cell from a measured zero. A unit with no
        measurements is a NaN row, which is how the adapter recognizes an absent
        unit.

        Args:
            values: Simulated values with any leading batch axes, sharing this
                cohort's times and masks. Defaults to the cohort's own values.
            cell_data: Columns belonging to ``values``. Required for channels that
                have cell data when ``values`` is given, because a simulated value
                has its own censoring status.
            columns: The cell-data columns to encode for each named channel, in
                order. Other channels encode all of theirs. Use this to leave out
                an unused infinite limit.

        Returns:
            Array with shape ``(..., units, features)``. Values are not rescaled.

        Raises:
            ValueError: Channels, shapes or columns differ, or an observed cell is
                not finite or cannot be represented exactly as float64.
        """
        if values is None:
            if cell_data is not None:
                msg = "Cell data for features needs the values it belongs to"
                raise ValueError(msg)
            values, cell_data = self.values, self.cell_data
        cell_data = {} if cell_data is None else cell_data
        columns = {} if columns is None else columns
        if not set(columns) <= set(self.values):
            msg = "Feature columns name channels outside the layout"
            raise ValueError(msg)
        rows = []
        for channel in self.layout.channels:
            name = channel.name
            chosen = tuple(columns.get(name, sorted(self.cell_data[name])))
            supplied = cell_data.get(name, {})
            if (
                name not in values
                or not set(chosen) <= set(self.cell_data[name])
                or not set(chosen) <= set(supplied)
            ):
                msg = f"Channel {name!r} needs values and cell data {list(chosen)}"
                raise ValueError(msg)
            mask = self.masks[name]
            fields = [
                _frozen(column)
                for column in (values[name], *(supplied[key] for key in chosen))
            ]
            if any(column.shape[-2:] != mask.shape for column in fields):
                msg = f"Channel {name!r} arrays must end with shape {mask.shape}"
                raise ValueError(msg)
            fields = [_float64_exact(np.where(mask, column, 0)) for column in fields]
            if any(not np.isfinite(column[..., mask]).all() for column in fields):
                msg = (
                    f"Channel {name!r} has a nonfinite observed cell. Record a limit "
                    "in place of a censored value, and use columns to leave out an "
                    "infinite limit"
                )
                raise ValueError(msg)
            fields = [np.ones(mask.shape), self.times[name], *fields]
            cells = np.stack(np.broadcast_arrays(*fields), axis=-1)
            cells = np.where(mask[..., None], cells, 0.0)
            rows.append(cells.reshape(*cells.shape[:-2], -1))
        if set(values) != {channel.name for channel in self.layout.channels}:
            msg = "Feature values must cover exactly the layout's channels"
            raise ValueError(msg)
        batch = np.broadcast_shapes(*(row.shape[:-2] for row in rows))
        encoded = np.concatenate(
            [np.broadcast_to(row, (*batch, *row.shape[-2:])) for row in rows], axis=-1
        )
        present = np.any(
            np.concatenate([self.masks[c.name] for c in self.layout.channels], axis=1),
            axis=1,
        )
        return np.where(present[:, None], encoded, np.nan)
