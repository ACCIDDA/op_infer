"""Alignment, masks, scoring and encoding of several channels per unit."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy.stats import norm

from op_infer.cohort import (
    ChannelLayout,
    ChannelRecords,
    CohortLayout,
    UnitCohort,
    UnitTimes,
)
from op_infer.observe import CensoredNormalObservation, IIDObservation

if TYPE_CHECKING:
    from numpy.typing import NDArray

LAYOUT = CohortLayout(
    units=("c", "a", "b", "d"),
    channels=(ChannelLayout(name="load", size=3), ChannelLayout(name="count", size=2)),
)


def _records() -> dict[str, ChannelRecords]:
    """Declare ragged rows in no particular order; unit ``d`` has none."""
    return {
        "load": ChannelRecords(
            units=("a", "b", "a", "c", "a"),
            times=[2.0, 1.0, 0.5, 4.0, 2.0],
            values=[20.0, 10.0, 5.0, 40.0, 21.0],
            cell_data={
                "status": [0, -1, 0, 0, 0],
                "lower_limit": [1.0, 11.0, 1.0, 1.0, 1.0],
                "upper_limit": [np.inf] * 5,
            },
        ),
        "count": ChannelRecords(units=("a", "c"), times=[3.0, 0.25], values=[7, 0]),
    }


@pytest.fixture
def cohort() -> UnitCohort:
    """Return the aligned ragged cohort."""
    return LAYOUT.align(_records())


def test_alignment_sorts_pads_and_masks(cohort: UnitCohort) -> None:
    """Cells follow unit order and time, with finite sorted padding times."""
    nan = np.nan
    np.testing.assert_array_equal(
        cohort.values["load"],
        np.asarray(
            [[40, nan, nan], [5, 20, 21], [10, nan, nan], [nan, nan, nan]], dtype=float
        ),
    )
    np.testing.assert_array_equal(
        cohort.times["load"],
        np.asarray([[4, 4, 4], [0.5, 2, 2], [1, 1, 1], [0, 0, 0]], dtype=float),
    )
    # Unit a's count is padded with its last time on any channel.
    np.testing.assert_array_equal(
        cohort.times["count"],
        np.asarray([[0.25, 4], [3, 3], [1, 1], [0, 0]], dtype=float),
    )
    np.testing.assert_array_equal(
        cohort.masks["count"], [[1, 0], [1, 0], [0, 0], [0, 0]]
    )
    np.testing.assert_array_equal(cohort.values["count"][0], [0, nan])
    status = cohort.cell_data["load"]["status"]
    assert status.dtype.kind == "i"
    np.testing.assert_array_equal(status[:, 0], [0, 0, -1, 0])
    with pytest.raises(ValueError, match="read-only"):
        cohort.values["load"][0, 0] = 1.0


def test_round_trip_returns_the_same_measurements(cohort: UnitCohort) -> None:
    """Tables come back sorted, and aligning them again changes nothing."""
    tables = cohort.records()
    for name, original in _records().items():
        rank = {unit: index for index, unit in enumerate(LAYOUT.units)}
        order = np.lexsort(
            (
                original.times,
                np.asarray([rank[unit] for unit in original.units], dtype=np.intp),
            )
        )
        table = tables[name]
        assert table.units == tuple(original.units[row] for row in order)
        np.testing.assert_array_equal(table.times, np.asarray(original.times)[order])
        np.testing.assert_array_equal(table.values, np.asarray(original.values)[order])
        assert set(table.cell_data) == set(original.cell_data)
        for key, column in original.cell_data.items():
            np.testing.assert_array_equal(
                table.cell_data[key], np.asarray(column)[order]
            )
    assert LAYOUT.align(tables).reference == cohort.reference


def test_records_cohorts_and_grids_own_their_arrays(cohort: UnitCohort) -> None:
    """Caller mutations cannot replace or alter the retained aligned data."""
    source = np.array([1.0])
    records = ChannelRecords(("a",), source, source, {"limit": source})
    source[0] = 9.0
    assert records.times[0] == records.values[0] == records.cell_data["limit"][0] == 1.0
    with pytest.raises(TypeError):
        records.cell_data["limit"] = source  # type: ignore[index]
    with pytest.raises(TypeError):
        cohort.values["load"] = source  # type: ignore[index]
    with pytest.raises(TypeError):
        cohort.cell_data["load"]["status"] = source  # type: ignore[index]
    grid = cohort.time_grid()
    with pytest.raises(TypeError):
        grid.positions["load"] = source  # type: ignore[index]
    with pytest.raises(ValueError, match="read-only"):
        grid.times[0, 0] = 100.0


def test_random_ragged_cohorts_round_trip() -> None:
    """Random counts, orders and repeated times survive alignment."""
    generator = np.random.default_rng(145)
    for _ in range(50):
        rows = int(generator.integers(0, 12))
        units = generator.choice(["a", "b", "c", "d"], size=rows)
        times = generator.integers(0, 4, size=rows).astype(float)
        values = generator.normal(size=rows)
        layout = CohortLayout(
            units=("a", "b", "c", "d"), channels=(ChannelLayout(name="x", size=12),)
        )
        cohort = layout.align({"x": ChannelRecords(tuple(units), times, values)})
        table = cohort.records()["x"]
        assert sorted(zip(units, times, values, strict=True)) == sorted(
            zip(table.units, table.times, table.values, strict=True)
        )
        assert (np.diff(cohort.times["x"], axis=1) >= 0).all()
        grid = cohort.time_grid()
        assert (np.diff(grid.times, axis=1) >= 0).all()


def test_cell_data_round_trip_preserves_integer_range() -> None:
    """Unsigned cell metadata is not narrowed to signed integers during padding."""
    layout = CohortLayout(units=("a",), channels=(ChannelLayout(name="x", size=2),))
    identifiers = np.array([2**63 + 1], dtype=np.uint64)
    records = ChannelRecords(("a",), [0.0], [1.0], {"identifier": identifiers})
    aligned = layout.align({"x": records})
    assert aligned.cell_data["x"]["identifier"].dtype == np.uint64
    np.testing.assert_array_equal(
        aligned.records()["x"].cell_data["identifier"], identifiers
    )


@pytest.mark.parametrize(
    "times",
    [np.array([[2, 1]], dtype=np.uint64), np.array([[2**63 - 1, -(2**63)]])],
)
def test_integer_time_order_does_not_use_overflowing_subtraction(
    times: NDArray[Any],
) -> None:
    """Both public constructors refuse descending signed/unsigned grids."""
    with pytest.raises(ValueError, match="nondecreasing"):
        UnitTimes(times, {})
    layout = CohortLayout(units=("a",), channels=(ChannelLayout(name="x", size=2),))
    with pytest.raises(ValueError, match="nondecreasing"):
        UnitCohort(
            layout,
            {"x": times},
            {"x": np.ones((1, 2))},
            {"x": np.ones((1, 2), dtype=bool)},
            {"x": {}},
        )


@pytest.mark.parametrize("value", [2**53 + 1, 2**64 - 1])
def test_float64_boundaries_refuse_rounded_integers(value: int) -> None:
    """Times, measurements and selected features cannot lose integer identity."""
    layout = CohortLayout(units=("a",), channels=(ChannelLayout(name="x", size=1),))
    integers = np.array([value], dtype=np.uint64)
    # Deliberately invalid constructor inputs exercise runtime validation.
    integer_grid: Any = integers[None, :]
    with pytest.raises(ValueError, match="exactly representable"):
        ChannelRecords(("a",), integers, [0.0])
    with pytest.raises(ValueError, match="exactly representable"):
        UnitTimes(integer_grid, {})
    records = ChannelRecords(("a",), [0.0], integers)
    assert int(records.values[0]) == value
    with pytest.raises(ValueError, match="exactly representable"):
        layout.align({"x": records})
    masks = {"x": np.ones((1, 1), dtype=bool)}
    with pytest.raises(ValueError, match="exactly representable"):
        UnitCohort(
            layout, {"x": np.zeros((1, 1))}, {"x": integer_grid}, masks, {"x": {}}
        )
    with pytest.raises(ValueError, match="exactly representable"):
        UnitCohort(
            layout, {"x": integer_grid}, {"x": np.zeros((1, 1))}, masks, {"x": {}}
        )
    aligned = layout.align(
        {"x": ChannelRecords(("a",), [0.0], [1.0], {"id": integers})}
    )
    assert int(aligned.records()["x"].cell_data["id"][0]) == value
    with pytest.raises(ValueError, match="exactly representable"):
        aligned.features()
    assert np.isfinite(aligned.features(columns={"x": ()})).all()
    with pytest.raises(ValueError, match="exactly representable"):
        aligned.features({"x": integers[None, None, :]}, columns={"x": ()})


def test_float64_boundaries_retain_exact_large_integers() -> None:
    """Large representable values round-trip and remain distinct identities."""
    layout = CohortLayout(units=("a",), channels=(ChannelLayout(name="x", size=1),))
    references = set()
    for value in [2**53, 2**53 + 2, 2**63]:
        source = np.array([value], dtype=np.uint64)
        cohort = layout.align(
            {"x": ChannelRecords(("a",), source, source, {"id": source})}
        )
        table = cohort.records()["x"]
        assert int(table.times[0]) == value
        assert int(table.values[0]) == value
        features = cohort.features()
        assert (
            int(features[0, 1]) == int(features[0, 2]) == int(features[0, 3]) == value
        )
        references.add(cohort.reference.digest)
    assert len(references) == 3


def test_mixed_numeric_inputs_cannot_round_before_validation() -> None:
    """Python integer/float columns are checked before NumPy promotes them."""
    for name in ("times", "values", "metadata"):
        kwargs: dict[str, Any] = {
            "units": ("a", "a"),
            "times": [0.0, 1.0],
            "values": [1.0, 2.0],
        }
        mixed = [2**53 + 1, 0.5]
        if name == "metadata":
            kwargs["cell_data"] = {"id": mixed}
        else:
            kwargs[name] = mixed
        with pytest.raises(
            ValueError, match=r"preserve values exactly|exactly representable"
        ):
            ChannelRecords(**kwargs)


def test_extended_precision_requires_lossless_float64_admission() -> None:
    """Wider floats are refused if an extra significand bit would be lost."""
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        return
    value = np.array([np.longdouble(1) + np.finfo(np.longdouble).eps])
    with pytest.raises(ValueError, match="exactly representable"):
        ChannelRecords(("a",), value, [1.0])
    layout = CohortLayout(units=("a",), channels=(ChannelLayout(name="x", size=1),))
    with pytest.raises(ValueError, match="exactly representable"):
        layout.align({"x": ChannelRecords(("a",), [0.0], value)})
    cohort = layout.align({"x": ChannelRecords(("a",), [0.0], [1.0], {"id": value})})
    with pytest.raises(ValueError, match="exactly representable"):
        cohort.features()


@pytest.mark.parametrize("backend", ["numpy", "jax.numpy", "torch"])
def test_time_grid_selects_each_channel(cohort: UnitCohort, backend: str) -> None:
    """A solve on merged times gives each channel its own cells, with batches."""
    xp: Any = pytest.importorskip(backend)
    grid = cohort.time_grid()
    assert grid.times.shape == (4, 5)
    solution = xp.asarray(np.array(grid.times) + 100.0 * np.arange(4)[:, None])
    for name in ("load", "count"):
        expected = cohort.times[name] + 100.0 * np.arange(4)[:, None]
        np.testing.assert_allclose(np.asarray(grid.select(name, solution)), expected)
        batched = grid.select(name, xp.stack([solution, 2 * solution]))
        np.testing.assert_allclose(np.asarray(batched[1]), 2 * expected)
    with pytest.raises(ValueError, match="grid shape"):
        grid.select("load", solution[:, :-1])


@pytest.mark.parametrize("backend", ["numpy", "jax.numpy", "torch"])
def test_scoring_matches_a_loop_over_the_original_rows(
    cohort: UnitCohort, backend: str
) -> None:
    """Channels of different families sum to the row-by-row log likelihood."""
    xp: Any = pytest.importorskip(backend)
    arguments = cohort.scoring_arguments(xp)
    assert set(arguments["cell_data"]) == {"load"}
    grid = cohort.time_grid()
    curve = xp.asarray(np.array(grid.times) * 9.0 + 1.0)
    load = CensoredNormalObservation(scale=3.0).log_prob(
        grid.select("load", curve),
        arguments["observed"]["load"],
        mask=arguments["masks"]["load"],
        **arguments["cell_data"]["load"],
    )
    count = IIDObservation(family="poisson").log_prob(
        grid.select("count", curve),
        arguments["observed"]["count"],
        mask=arguments["masks"]["count"],
    )
    records = _records()
    expected = 0.0
    table = records["load"]
    for time, value, status in zip(
        table.times, table.values, table.cell_data["status"], strict=True
    ):
        mean = 9.0 * time + 1.0
        expected += (
            norm.logpdf(value, mean, 3.0) if status == 0 else norm.logcdf(11, mean, 3)
        )
    for time, value in zip(
        records["count"].times, records["count"].values, strict=True
    ):
        mean = 9.0 * time + 1.0
        expected += value * np.log(mean) - mean - np.log(5040.0 if value == 7 else 1.0)
    total = float(load.sum()) + float(count.sum())
    assert total == pytest.approx(expected, rel=1e-5)
    assert np.all(np.asarray(load)[~cohort.masks["load"]] == 0.0)


def test_features_separate_missing_cells_from_zeros(cohort: UnitCohort) -> None:
    """Flags, times, values and chosen columns are encoded; empty units are NaN."""
    features = cohort.features(columns={"load": ("status",)})
    assert features.shape == (4, 3 * 4 + 2 * 3)
    np.testing.assert_array_equal(
        features[0], [1, 4, 40, 0, *[0] * 8, 1, 0.25, 0, 0, 0, 0]
    )
    np.testing.assert_array_equal(features[2, :4], [1, 1, 10, -1])
    assert np.isnan(features[3]).all()
    assert np.isfinite(features[:3]).all()
    with pytest.raises(ValueError, match="infinite limit"):
        cohort.features()
    with pytest.raises(ValueError, match="outside the layout"):
        cohort.features(columns={"other": ()})


def test_features_of_simulated_batches_need_their_own_cell_data(
    cohort: UnitCohort,
) -> None:
    """Simulated values share masks, but never the data's censoring status."""
    columns = {"load": ("status",)}
    values = {
        name: np.stack([np.nan_to_num(array), np.nan_to_num(array) + 1.0])
        for name, array in cohort.values.items()
    }
    with pytest.raises(ValueError, match="needs values and cell data"):
        cohort.features(values, columns=columns)
    status = np.ones((2, 4, 3), dtype=np.int64)
    batch = cohort.features(
        values, cell_data={"load": {"status": status}}, columns=columns
    )
    assert batch.shape == (2, 4, 18)
    np.testing.assert_array_equal(batch[1, 1, :4], [1, 0.5, 6, 1])
    assert np.isnan(batch[:, 3]).all()
    dropped = cohort.features(values, columns={"load": ()})
    np.testing.assert_array_equal(dropped[0, 0, :3], [1, 4, 40])
    with pytest.raises(ValueError, match="exactly the layout"):
        cohort.features({**values, "extra": values["load"]}, columns={"load": ()})
    with pytest.raises(ValueError, match="belongs to"):
        cohort.features(cell_data={})


def test_references_cover_layout_and_cells(cohort: UnitCohort) -> None:
    """A changed value, time, mask or limit changes the cohort identity."""
    seen = {cohort.reference.digest}
    for change in ("values", "times", "status"):
        records = _records()
        table = records["load"]
        columns: dict[str, Any] = {
            "times": np.array(table.times),
            "values": np.array(table.values),
            "status": np.array(table.cell_data["status"]),
        }
        columns[change][3] += 1
        records["load"] = ChannelRecords(
            table.units,
            columns["times"],
            columns["values"],
            {**table.cell_data, "status": columns["status"]},
        )
        seen.add(LAYOUT.align(records).reference.digest)
    assert len(seen) == 4
    wider = CohortLayout(
        units=LAYOUT.units,
        channels=(ChannelLayout(name="load", size=4), LAYOUT.channels[1]),
    )
    assert wider.reference != LAYOUT.reference


def test_invalid_declarations_and_records_are_refused(cohort: UnitCohort) -> None:
    """Mistakes in names, sizes and missing values have specific messages."""
    channel = ChannelLayout(name="x", size=1)
    with pytest.raises(ValueError, match="distinct"):
        CohortLayout(units=("a", "a"), channels=(channel,))
    with pytest.raises(ValueError, match="distinct"):
        CohortLayout(units=("a",), channels=(channel, channel))
    layout = CohortLayout(units=("a", "b"), channels=(channel,))
    with pytest.raises(ValueError, match="exactly the channels"):
        layout.align({})
    with pytest.raises(ValueError, match=r"outside the cohort: \['z'\]"):
        layout.align({"x": ChannelRecords(("z",), [0.0], [1.0])})
    with pytest.raises(ValueError, match="'b' has 2 measurements"):
        layout.align({"x": ChannelRecords(("b", "b"), [0.0, 1.0], [1.0, 2.0])})
    with pytest.raises(ValueError, match="instead of recording NaN"):
        ChannelRecords(("a",), [0.0], [np.nan])
    with pytest.raises(ValueError, match="times must be finite"):
        ChannelRecords(("a",), [np.inf], [1.0])
    with pytest.raises(ValueError, match="one number"):
        ChannelRecords(("a",), [0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="layout's channels and shapes"):
        UnitCohort(LAYOUT, {}, cohort.values, cohort.masks, cohort.cell_data)


def test_invalid_columns_and_time_grids_are_refused(cohort: UnitCohort) -> None:
    """Column aliases cannot hide bad shapes, and grid indices stay in bounds."""
    with pytest.raises(ValueError, match="one number"):
        ChannelRecords(("a",), [0.0, 1.0], [1.0], {"times": [0.0]})
    with pytest.raises(ValueError, match="nonempty strings"):
        ChannelRecords((" ",), [0.0], [1.0])
    with pytest.raises(ValueError, match="nonempty strings"):
        ChannelRecords(("a",), [0.0], [1.0], {"": [2.0]})
    with pytest.raises(ValueError, match="nondecreasing"):
        UnitTimes(np.array([[1.0, 0.0]]), {})
    with pytest.raises(ValueError, match="integer indices"):
        UnitTimes(np.array([[0.0]]), {"x": np.array([[1]])})
    times = {**cohort.times, "load": -cohort.times["load"]}
    with pytest.raises(ValueError, match="nondecreasing"):
        UnitCohort(LAYOUT, times, cohort.values, cohort.masks, cohort.cell_data)


def _example() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "examples/unit_channels.py"
    return runpy.run_path(str(path))


def _agrees(
    module: dict[str, Any], fitted: dict[str, tuple[float, float]], tolerance: float
) -> None:
    for name, (mean, spread) in module["grid_posterior"]().items():
        assert abs(fitted[name][0] - mean) < tolerance * spread
        assert fitted[name][1] == pytest.approx(spread, rel=tolerance)


def test_example_grid_moments_are_stable_under_refinement() -> None:
    """An independent row likelihood gives stable posterior moments."""
    module = _example()
    fine = module["grid_posterior"](401)
    for name, moments in module["grid_posterior"]().items():
        np.testing.assert_allclose(moments, fine[name], rtol=1e-5, atol=1e-6)


def test_nuts_fits_the_declared_cohort() -> None:
    """NUTS on both channels reproduces the grid posterior."""
    pytest.importorskip("numpyro")
    module = _example()
    _agrees(module, module["fit_with_nuts"](), 0.15)


def test_masked_npe_accepts_the_same_declaration() -> None:
    """NPE trained on encoded cohorts lands near the same grid posterior."""
    pytest.importorskip("sbi")
    module = _example()
    _agrees(module, module["fit_with_npe"](4000, 40), 0.4)
