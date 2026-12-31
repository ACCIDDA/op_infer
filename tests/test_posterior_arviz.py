"""Optional real DataTree/netCDF round trips and refused snapshot reuse."""

from __future__ import annotations

import errno
import json
import os
import stat
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pytest
from pydantic import ValidationError

from op_infer.adapters.arviz import from_arviz, load_netcdf, to_arviz, write_netcdf
from op_infer.posterior import Coordinate, SampledVariable, SnapshotSelection
from tests.test_posterior import posterior
from tests.test_provenance import reference

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

    from op_infer.posterior import Posterior

xr = pytest.importorskip("xarray")
pytest.importorskip("arviz_base")
pytest.importorskip("netCDF4")


@pytest.mark.parametrize("axis", ["chain", "seed"])
@pytest.mark.parametrize("likelihood_dtype", ["float32", "float64"])
def test_round_trip_preserves_all_groups_and_unit_failures(
    tmp_path: Path, axis: Literal["chain", "seed"], likelihood_dtype: str
) -> None:
    """Distinct values/coordinates and mixed dtypes survive memory and disk exactly."""
    original = posterior(sample_axis=axis)
    original = replace(
        original,
        log_likelihood=(
            SampledVariable(
                "outcome",
                original.log_likelihood[0].values.astype(likelihood_dtype),
                ("unit",),
            ),
        ),
    )
    tree = to_arviz(original)
    assert tree["posterior"]["theta"].dims == (axis, "draw", "component")
    assert tree["log_likelihood"]["outcome"].shape == (2, 3, 3)
    file = tmp_path / "posterior.nc"
    tree.to_netcdf(file, engine="netcdf4")
    for restored in (
        from_arviz(tree, expected=original.provenance),
        load_netcdf(file, expected=original.provenance),
    ):
        assert restored.provenance == original.provenance
        assert restored.sample_axis == axis
        assert restored.coordinates == original.coordinates
        for old, new in zip(
            (*original.draws, *original.sample_stats, *original.log_likelihood),
            (*restored.draws, *restored.sample_stats, *restored.log_likelihood),
            strict=True,
        ):
            assert old.name == new.name
            assert old.dims == new.dims
            assert old.values.dtype == new.values.dtype
            np.testing.assert_array_equal(old.values, new.values)
            assert not np.shares_memory(old.values, new.values)
        scores = cast("NDArray[np.float64]", restored.log_likelihood[0].values)
        assert np.count_nonzero(~np.isfinite(scores)) == 3
    file.unlink()  # Restoration must not retain a lazy file reference.


def test_snapshot_is_detached_from_later_mutations() -> None:
    """Changing a live array cannot change a previously recorded snapshot."""
    original = posterior()
    tree = to_arviz(original)
    original.draws[0].values[:] = 1000
    restored = from_arviz(tree, expected=original.provenance)
    np.testing.assert_array_equal(
        restored.draws[0].values, np.arange(12).reshape(2, 3, 2)
    )


def test_masked_units_cannot_be_silently_omitted() -> None:
    """A reporting mask cannot erase failed units or alter the fixed denominator."""
    original = posterior()
    # This public factory has no annotations in NumPy 2.0.
    factory = cast("Callable[..., NDArray[np.generic]]", np.ma.array)
    masked = factory(original.log_likelihood[0].values, mask=True)
    source = replace(
        original, log_likelihood=(SampledVariable("outcome", masked, ("unit",)),)
    )
    with pytest.raises(TypeError, match="unmasked NumPy"):
        to_arviz(source)


def test_provenance_is_checked_before_loading_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incompatible artifact fails on identity, before any sample access."""
    original = posterior()
    tree = to_arviz(original)
    expected = original.provenance.model_copy(
        update={"design": reference("different design")}
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail(f"Payload was read before provenance was checked: {args}, {kwargs}")

    monkeypatch.setattr(xr.DataTree, "__getitem__", forbidden)
    with pytest.raises(ValueError, match="Provenance mismatch"):
        from_arviz(tree, expected=expected)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("data", "content"),
        ("coordinate", "identity/order"),
        ("coordinate_type", "scalar types"),
        ("sample_meaning", "sample-axis"),
        ("extra_variable", "variables"),
        ("extra_group", "groups"),
        ("missing_group", "groups"),
        ("dtype", "dtype"),
        ("dimensions", "dimension order"),
    ],
)
def test_changed_tree_is_refused(case: str, message: str) -> None:
    """Reordering, corruption and undeclared data cannot disappear."""
    original = posterior()
    tree = to_arviz(original)
    if case == "data":
        tree["posterior"].to_dataset()["theta"].values[0, 0, 0] += 1
    elif case == "coordinate":
        dataset = (
            tree["log_likelihood"].to_dataset().assign_coords(unit=["u1", "u3", "u2"])
        )
        tree["log_likelihood"] = dataset
    elif case == "coordinate_type":
        tree["posterior"] = (
            tree["posterior"].to_dataset().assign_coords(draw=[10.0, 20.0, 30.0])
        )
    elif case == "sample_meaning":
        tree["posterior"].attrs["sample_dims"] = ["seed", "draw"]
    elif case == "extra_variable":
        tree["posterior"]["extra"] = xr.DataArray(
            np.ones((2, 3)), dims=("chain", "draw")
        )
    elif case == "extra_group":
        tree["predictions"] = xr.Dataset()
    elif case == "missing_group":
        del tree["sample_stats"]
    elif case == "dtype":
        tree["posterior"]["theta"] = tree["posterior"]["theta"].astype(np.float32)
    elif case == "dimensions":
        tree["posterior"]["theta"] = tree["posterior"]["theta"].transpose(
            "draw", "chain", "component"
        )
    with pytest.raises(ValueError, match=message):
        from_arviz(tree, expected=original.provenance)


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"schema_version": 1.0},
        {"unexpected": 1},
    ],
)
def test_unknown_or_ambiguous_schema_is_refused(change: dict[str, object]) -> None:
    """Layout schema is strict and cannot masquerade as another version."""
    original = posterior()
    tree = to_arviz(original)
    header = json.loads(tree.attrs["op_infer_posterior"])
    header.update(change)
    tree.attrs["op_infer_posterior"] = json.dumps(header)
    with pytest.raises(ValidationError):
        from_arviz(tree, expected=original.provenance)


def test_unlabeled_arviz_tree_requires_an_adapter() -> None:
    """Sampler outputs cannot acquire invented provenance during import."""
    with pytest.raises(ValueError, match="Missing"):
        from_arviz(xr.DataTree(), expected=posterior().provenance)


@pytest.mark.parametrize("dtype", ["float16", "longdouble"])
def test_storage_cannot_silently_promote_or_truncate(dtype: str) -> None:
    """Unsupported storage types require caller-side conversion."""
    original = posterior()
    source = replace(
        original,
        draws=(
            SampledVariable(
                "theta", original.draws[0].values.astype(dtype), ("component",)
            ),
        ),
    )
    with pytest.raises(TypeError, match="Snapshots support"):
        to_arviz(source)


def test_same_variable_name_can_have_group_specific_dimensions() -> None:
    """ArviZ's global dims mapping cannot accidentally conflate groups."""
    original = posterior()
    source = replace(
        original,
        sample_stats=(
            *original.sample_stats,
            SampledVariable("theta", np.ones((2, 3))),
        ),
    )
    restored = from_arviz(to_arviz(source), expected=source.provenance)
    assert restored.draws[0].dims == ("component",)
    assert restored.sample_stats[-1].dims == ()


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8", "<i8", ">i8", "<u8"])
def test_noncontiguous_big_endian_and_float_coordinates(
    tmp_path: Path, dtype: str
) -> None:
    """Physical coordinate order and array storage interpretation remain explicit."""
    original = posterior()
    values = np.arange(24, dtype=dtype).reshape(2, 3, 4)[..., ::2]
    coordinates = tuple(
        Coordinate(name="draw", labels=(0.1, 0.4, 0.9))
        if coord.name == "draw"
        else coord
        for coord in original.coordinates
    )
    source = replace(
        original,
        draws=(SampledVariable("theta", values, ("component",)),),
        coordinates=coordinates,
    )
    file = tmp_path / "noncontiguous.nc"
    to_arviz(source).to_netcdf(file, engine="netcdf4")
    restored = load_netcdf(file, expected=source.provenance)
    assert restored.draws[0].values.dtype == values.dtype
    assert restored.coordinates == coordinates
    np.testing.assert_array_equal(restored.draws[0].values, values)


def _assert_same(
    restored: Posterior[NDArray[np.generic]], original: Posterior[NDArray[np.generic]]
) -> None:
    assert restored.provenance == original.provenance
    assert restored.coordinates == original.coordinates
    assert restored.sample_axis == original.sample_axis
    for old, new in zip(
        (*original.draws, *original.sample_stats, *original.log_likelihood),
        (*restored.draws, *restored.sample_stats, *restored.log_likelihood),
        strict=True,
    ):
        assert (new.name, new.dims) == (old.name, old.dims)
        assert new.values.dtype == np.asarray(old.values).dtype
        np.testing.assert_array_equal(new.values, old.values)


def _compressible(rows: int = 4000) -> Posterior[NDArray[np.generic]]:
    """Float64 draws of integer-valued counts, as in projected trajectories."""
    original = posterior()
    grid = np.linspace(0.0, 1.0, rows)
    values = np.stack(
        [
            np.stack([np.round(1000.0 * np.sin(grid * (c + d + 1))) for d in range(3)])
            for c in range(2)
        ]
    )
    coordinates = tuple(
        Coordinate(name="component", labels=tuple(range(rows)))
        if coord.name == "component"
        else coord
        for coord in original.coordinates
    )
    return replace(
        original,
        draws=(SampledVariable("theta", values, ("component",)),),
        coordinates=coordinates,
    )


@pytest.mark.parametrize("complevel", [0, 1, 4, 9])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("axis", ["chain", "seed"])
def test_compressed_snapshot_round_trips_exactly(
    tmp_path: Path,
    complevel: int,
    shuffle: bool,  # noqa: FBT001 - parametrized flag
    axis: Literal["chain", "seed"],
) -> None:
    """Every group, dtype and non-finite value survives compressed storage."""
    netcdf4 = pytest.importorskip("netCDF4")
    original = posterior(sample_axis=axis)
    file = write_netcdf(
        original, tmp_path / "posterior.nc", complevel=complevel, shuffle=shuffle
    )
    assert file == tmp_path / "posterior.nc"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]
    _assert_same(load_netcdf(file, expected=original.provenance), original)
    with netcdf4.Dataset(file) as handle:
        for group in handle.groups.values():
            for variable in group.variables.values():
                if variable.name in group.dimensions:
                    continue
                filters = variable.filters()
                assert bool(filters["zlib"]) is (complevel > 0)
                assert bool(filters["shuffle"]) is (shuffle and complevel > 0)
                if complevel:
                    assert filters["complevel"] == complevel


def test_compression_reduces_size_of_redundant_draws(tmp_path: Path) -> None:
    """Lossless compression is a real storage saving, not only a flag."""
    original = _compressible()
    plain = write_netcdf(original, tmp_path / "plain.nc", complevel=0)
    packed = write_netcdf(original, tmp_path / "packed.nc")
    assert packed.stat().st_size < 0.8 * plain.stat().st_size
    for file in (plain, packed):
        _assert_same(load_netcdf(file, expected=original.provenance), original)


def test_existing_snapshot_is_replaced_only_on_request(tmp_path: Path) -> None:
    """A finished snapshot is never silently overwritten."""
    first = posterior()
    second = _compressible()
    file = write_netcdf(first, tmp_path / "posterior.nc")
    before = file.read_bytes()
    with pytest.raises(FileExistsError):
        write_netcdf(second, file)
    assert file.read_bytes() == before
    write_netcdf(second, file, overwrite=True)
    _assert_same(load_netcdf(file, expected=second.provenance), second)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


def test_dangling_symlink_is_an_existing_destination(tmp_path: Path) -> None:
    """A dangling symlink cannot bypass the no-overwrite rule."""
    destination = tmp_path / "posterior.nc"
    destination.symlink_to(tmp_path / "missing.nc")
    with pytest.raises(FileExistsError):
        write_netcdf(posterior(), destination)
    assert destination.is_symlink()
    assert not (tmp_path / "missing.nc").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"complevel": -1}, ValueError),
        ({"complevel": 10}, ValueError),
        ({"complevel": 4.0}, TypeError),
        ({"complevel": True}, TypeError),
        ({"shuffle": 1}, TypeError),
        ({"overwrite": "yes"}, TypeError),
    ],
)
def test_invalid_storage_options_are_refused(
    tmp_path: Path, kwargs: dict[str, object], error: type[Exception]
) -> None:
    """Bad options fail before anything is written."""
    with pytest.raises(error):
        write_netcdf(posterior(), tmp_path / "posterior.nc", **kwargs)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_failed_write_leaves_no_partial_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted write removes its temporary file and leaves no destination."""
    original = xr.DataTree.to_netcdf

    def interrupted(self: object, filepath: Path, **kwargs: object) -> None:
        original(self, filepath, **kwargs)
        msg = "simulated interruption"
        raise OSError(msg)

    monkeypatch.setattr(xr.DataTree, "to_netcdf", interrupted)
    with pytest.raises(OSError, match="simulated interruption"):
        write_netcdf(posterior(), tmp_path / "posterior.nc")
    assert list(tmp_path.iterdir()) == []


def test_unconverted_values_are_refused_before_writing(tmp_path: Path) -> None:
    """The explicit host boundary of to_arviz also guards file writing."""
    # NumPy 2.0 does not annotate this public factory; match the existing test.
    factory = cast("Callable[..., NDArray[np.generic]]", np.ma.array)
    masked = factory(np.zeros((2, 3, 2)), mask=False)
    source = replace(
        posterior(), draws=(SampledVariable("theta", masked, ("component",)),)
    )
    with pytest.raises(TypeError):
        write_netcdf(source, tmp_path / "posterior.nc")
    assert list(tmp_path.iterdir()) == []


def test_file_created_at_publication_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A competitor appearing after every check, at publication, still wins."""
    target = tmp_path / "posterior.nc"
    real_link = os.link

    def racing(source: Path, destination: Path) -> None:
        target.write_bytes(b"competitor")
        real_link(source, destination)

    monkeypatch.setattr(os, "link", racing)
    with pytest.raises(FileExistsError):
        write_netcdf(posterior(), target)
    assert target.read_bytes() == b"competitor"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.ENOSYS])
def test_fallback_without_hard_links_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Filesystems without hard links publish the same snapshot by rename."""

    def unsupported(*_args: object, **_kwargs: object) -> None:
        raise OSError(code, "hard links unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    original = posterior()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    _assert_same(load_netcdf(file, expected=original.provenance), original)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


def test_fallback_final_check_refuses_a_late_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without hard links, a file appearing before the rename is not replaced."""
    target = tmp_path / "posterior.nc"

    def unsupported(*_args: object, **_kwargs: object) -> None:
        target.write_bytes(b"competitor")
        raise OSError(errno.EPERM, "hard links unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    with pytest.raises(FileExistsError):
        write_netcdf(posterior(), target)
    assert target.read_bytes() == b"competitor"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


def test_other_link_errors_publish_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected link failures propagate and leave no snapshot or temporary."""

    def denied(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "link", denied)
    with pytest.raises(PermissionError):
        write_netcdf(posterior(), tmp_path / "posterior.nc")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOTSUP])
def test_unsupported_directory_flush_is_not_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """A filesystem that cannot flush directories still reports success."""
    original = os.fsync

    def no_directory_flush(handle: int) -> None:
        if stat.S_ISDIR(os.fstat(handle).st_mode):
            raise OSError(code, "directory fsync unsupported")
        original(handle)

    monkeypatch.setattr(os, "fsync", no_directory_flush)
    source = posterior()
    file = write_netcdf(source, tmp_path / "posterior.nc")
    _assert_same(load_netcdf(file, expected=source.provenance), source)


def test_real_directory_flush_errors_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the documented unsupported-operation codes are tolerated."""
    original = os.fsync

    def failing_directory_flush(handle: int) -> None:
        if stat.S_ISDIR(os.fstat(handle).st_mode):
            raise OSError(errno.EIO, "I/O error")
        original(handle)

    monkeypatch.setattr(os, "fsync", failing_directory_flush)
    with pytest.raises(OSError, match="I/O error"):
        write_netcdf(posterior(), tmp_path / "posterior.nc")


def test_failed_overwrite_keeps_the_previous_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replacement that fails leaves the earlier finished snapshot intact."""
    first = posterior()
    file = write_netcdf(first, tmp_path / "posterior.nc")
    before = file.read_bytes()

    def failing(*_args: object, **_kwargs: object) -> None:
        msg = "simulated flush failure"
        raise OSError(msg)

    monkeypatch.setattr(os, "fsync", failing)
    with pytest.raises(OSError, match="simulated flush failure"):
        write_netcdf(_compressible(), file, overwrite=True)
    assert file.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["posterior.nc"]


def test_overwrite_keeps_permissions_of_the_replaced_file(tmp_path: Path) -> None:
    """A snapshot restricted by its owner stays restricted after replacement."""
    file = write_netcdf(posterior(), tmp_path / "posterior.nc")
    file.chmod(0o604)  # not produced by any common umask
    write_netcdf(_compressible(), file, overwrite=True)
    assert stat.S_IMODE(file.stat().st_mode) == 0o604


def test_published_file_and_directory_are_flushed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both the file contents and the directory entry reach stable storage."""
    flushed: list[bool] = []
    original = os.fsync

    def recording(handle: int) -> None:
        flushed.append(stat.S_ISDIR(os.fstat(handle).st_mode))
        original(handle)

    monkeypatch.setattr(os, "fsync", recording)
    write_netcdf(posterior(), tmp_path / "posterior.nc")
    assert flushed == [False, True]


def test_missing_directory_is_reported_before_writing(tmp_path: Path) -> None:
    """The destination directory, not a temporary name, appears in the error."""
    missing = tmp_path / "absent"
    with pytest.raises(FileNotFoundError, match="absent"):
        write_netcdf(posterior(), missing / "posterior.nc")
    assert list(tmp_path.iterdir()) == []


def test_relative_and_long_destination_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any name the filesystem accepts works, including relative paths."""
    monkeypatch.chdir(tmp_path)
    original = posterior()
    long_name = "p" * 252 + ".nc"
    for name in ("posterior.nc", long_name):
        file = write_netcdf(original, name)
        _assert_same(
            load_netcdf(tmp_path / file, expected=original.provenance), original
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["posterior.nc", long_name]
    )


@pytest.mark.parametrize("dtype", [">f8", ">f4", "<f4", ">i8", "u1", ">u2", "i1"])
def test_compressed_storage_preserves_byte_order_and_layout(
    tmp_path: Path, dtype: str
) -> None:
    """Non-native and noncontiguous inputs restore with their original dtype."""
    original = posterior()
    values = np.arange(24, dtype=dtype).reshape(2, 3, 4)[..., ::2]
    source = replace(
        original, draws=(SampledVariable("theta", values, ("component",)),)
    )
    file = write_netcdf(source, tmp_path / "posterior.nc", complevel=9)
    restored = load_netcdf(file, expected=source.provenance)
    assert restored.draws[0].values.dtype == values.dtype
    np.testing.assert_array_equal(restored.draws[0].values, values)


def _two_variables() -> Posterior[NDArray[np.generic]]:
    original = posterior()
    scale = np.linspace(0.5, 1.0, 6).reshape(2, 3)
    return replace(original, draws=(*original.draws, SampledVariable("scale", scale)))


def test_selected_variables_and_groups_are_loaded_and_verified(
    tmp_path: Path,
) -> None:
    """A subset carries only its own coordinates and exactly recorded values."""
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    scale = load_netcdf(
        file, expected=original.provenance, variables=("scale",), groups=("posterior",)
    )
    assert [item.name for item in scale.draws] == ["scale"]
    assert (scale.sample_stats, scale.log_likelihood) == ((), ())
    assert [item.name for item in scale.coordinates] == ["chain", "draw"]
    assert scale.provenance == original.provenance
    np.testing.assert_array_equal(scale.draws[0].values, original.draws[1].values)
    theta = load_netcdf(file, expected=original.provenance, variables=["theta"])
    assert [item.name for item in theta.draws] == ["theta"]
    assert theta.coordinates == original.coordinates
    assert [item.name for item in theta.sample_stats] == ["diverging", "steps"]
    np.testing.assert_array_equal(theta.draws[0].values, original.draws[0].values)
    _assert_same(load_netcdf(file, expected=original.provenance), original)


def test_tampered_loaded_variable_is_refused_and_unloaded_ones_are_unverified(
    tmp_path: Path,
) -> None:
    """Only loaded variables are digest-checked; the others are recorded unread."""
    netcdf4 = pytest.importorskip("netCDF4")
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    with netcdf4.Dataset(file, "r+") as handle:
        handle["posterior"]["theta"][0, 0, 0] = 99.0
        handle["sample_stats"]["steps"][0, 0] = 99
    with pytest.raises(ValueError, match="content"):
        load_netcdf(file, expected=original.provenance, variables=("theta",))
    with pytest.raises(ValueError, match="content"):
        load_netcdf(file, expected=original.provenance, variables=("scale",))
    restored = load_netcdf(
        file, expected=original.provenance, variables=("scale",), groups=("posterior",)
    )
    np.testing.assert_array_equal(restored.draws[0].values, original.draws[1].values)
    assert restored.selection is not None
    assert ("posterior", ("theta",)) in restored.selection.unread
    with pytest.raises(ValueError, match="content"):
        load_netcdf(file, expected=original.provenance)


@pytest.mark.parametrize(
    ("selection", "error"),
    [
        ({"variables": ()}, ValueError),
        ({"variables": ("missing",)}, ValueError),
        ({"variables": ("theta", "theta")}, ValueError),
        ({"variables": ("diverging",)}, ValueError),
        ({"variables": "theta"}, TypeError),
        ({"groups": ()}, ValueError),
        ({"groups": ("sample_stats",)}, ValueError),
        ({"groups": ("posterior", "posterior")}, ValueError),
        ({"groups": ("posterior", "predictions")}, ValueError),
        ({"groups": "posterior"}, TypeError),
    ],
)
def test_invalid_selections_are_refused(
    tmp_path: Path, selection: dict[str, object], error: type[Exception]
) -> None:
    """Unknown, repeated or empty selections never load a silently changed subset."""
    original = posterior()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    with pytest.raises(error, match=r"declared|sequences"):
        load_netcdf(file, expected=original.provenance, **selection)  # type: ignore[arg-type]


def test_selection_still_checks_unread_variable_layouts(tmp_path: Path) -> None:
    """Dimension, shape and dtype metadata are checked for every declared variable."""
    original = _two_variables()
    tree = to_arviz(original)
    tree["posterior"]["theta"] = tree["posterior"]["theta"].astype(np.float32)
    file = tmp_path / "changed.nc"
    tree.to_netcdf(file, engine="netcdf4")
    with pytest.raises(ValueError, match="dtype"):
        load_netcdf(file, expected=original.provenance, variables=("scale",))


def test_partial_load_records_exactly_what_was_verified(tmp_path: Path) -> None:
    """Unread variables are listed as unread; only complete loads have no scope."""
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    scale = load_netcdf(
        file, expected=original.provenance, variables=("scale",), groups=("posterior",)
    )
    assert scale.selection == SnapshotSelection(
        verified=(("posterior", ("scale",)),),
        unread=(
            ("posterior", ("theta",)),
            ("sample_stats", ("diverging", "steps")),
            ("log_likelihood", ("outcome",)),
        ),
    )
    theta = load_netcdf(file, expected=original.provenance, variables=("theta",))
    assert theta.selection == SnapshotSelection(
        verified=(
            ("posterior", ("theta",)),
            ("sample_stats", ("diverging", "steps")),
            ("log_likelihood", ("outcome",)),
        ),
        unread=(("posterior", ("scale",)),),
    )
    for complete in (
        load_netcdf(file, expected=original.provenance),
        load_netcdf(file, expected=original.provenance, variables=("scale", "theta")),
        from_arviz(to_arviz(original), expected=original.provenance),
    ):
        assert complete.selection is None


def test_partial_container_cannot_become_a_snapshot(tmp_path: Path) -> None:
    """A part verified against whole-snapshot provenance is never republished."""
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    part = load_netcdf(
        file, expected=original.provenance, variables=("scale",), groups=("posterior",)
    )
    copied = replace(part, coordinates=part.coordinates)
    for container in (part, copied):
        with pytest.raises(ValueError, match="partially loaded"):
            to_arviz(container)
        with pytest.raises(ValueError, match="partially loaded"):
            write_netcdf(container, tmp_path / "part.nc")
    assert sorted(item.name for item in tmp_path.iterdir()) == ["posterior.nc"]
    with pytest.raises(ValueError, match="exactly those held"):
        replace(part, draws=(SampledVariable("other", part.draws[0].values),))


def test_groups_only_partial_load_is_scoped_and_not_republished(
    tmp_path: Path,
) -> None:
    """Leaving groups out, without naming variables, is still a partial load."""
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    part = load_netcdf(file, expected=original.provenance, groups=("posterior",))
    assert part.selection == SnapshotSelection(
        verified=(("posterior", ("theta", "scale")),),
        unread=(
            ("sample_stats", ("diverging", "steps")),
            ("log_likelihood", ("outcome",)),
        ),
    )
    with pytest.raises(ValueError, match="partially loaded"):
        to_arviz(part)
    with pytest.raises(ValueError, match="partially loaded"):
        write_netcdf(part, tmp_path / "part.nc")
    assert not (tmp_path / "part.nc").exists()


@pytest.mark.parametrize(
    "scope",
    [
        {"verified": (("posterior", ("theta",)),), "unread": ()},
        {
            "verified": (("sample_stats", ("steps",)),),
            "unread": (("posterior", ("x",)),),
        },
        {
            "verified": (("posterior", ("theta",)),),
            "unread": (("posterior", ("theta",)),),
        },
        {"verified": (("posterior", ()),), "unread": (("posterior", ("x",)),)},
    ],
)
def test_selection_scope_cannot_claim_unread_variables(
    scope: dict[str, object],
) -> None:
    """A scope must leave something unread and never list a variable twice."""
    with pytest.raises(ValidationError):
        SnapshotSelection.model_validate(scope)


def test_unselected_variables_are_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading an unselected variable fails here, so a partial load must skip it."""
    netcdf4_backend = pytest.importorskip("xarray.backends.netCDF4_")
    original = _two_variables()
    file = write_netcdf(original, tmp_path / "posterior.nc")
    wrapper = netcdf4_backend.NetCDF4ArrayWrapper
    read = wrapper.__getitem__

    refused = {"scale"}

    def refuse_unselected(self: object, key: object) -> object:
        if getattr(self, "variable_name", None) in refused:
            msg = "unselected variable was read"
            raise OSError(msg)
        return read(self, key)

    monkeypatch.setattr(wrapper, "__getitem__", refuse_unselected)
    restored = load_netcdf(file, expected=original.provenance, variables=("theta",))
    np.testing.assert_array_equal(restored.draws[0].values, original.draws[0].values)
    with pytest.raises(OSError, match="unselected variable was read"):
        load_netcdf(file, expected=original.provenance)
    refused = {"diverging", "steps", "outcome"}
    restored = load_netcdf(file, expected=original.provenance, groups=("posterior",))
    assert [item.name for item in restored.draws] == ["theta", "scale"]
    with pytest.raises(OSError, match="unselected variable was read"):
        load_netcdf(file, expected=original.provenance, variables=("theta",))


def test_log_weights_survive_storage_and_cannot_be_overlooked(tmp_path: Path) -> None:
    """A partial load that leaves the weights unread does not look unweighted."""
    base = _two_variables()
    values = np.array([[0.5, -np.inf, 3.0], [np.nan, -700.0, 1.0]])
    weighted = replace(
        base,
        sample_stats=(*base.sample_stats, SampledVariable("log_weight", values)),
    )
    file = write_netcdf(weighted, tmp_path / "weighted.nc")
    whole = load_netcdf(file, expected=base.provenance).log_weights
    assert whole is not None
    np.testing.assert_array_equal(whole, values)
    draws_only = load_netcdf(file, expected=base.provenance, groups=("posterior",))
    with pytest.raises(ValueError, match="load the 'sample_stats' group"):
        _ = draws_only.log_weights
    one = load_netcdf(file, expected=base.provenance, variables=("scale",)).log_weights
    assert one is not None
    np.testing.assert_array_equal(one, values)
    plain = write_netcdf(base, tmp_path / "plain.nc")
    unweighted = load_netcdf(plain, expected=base.provenance, groups=("posterior",))
    assert unweighted.log_weights is None
