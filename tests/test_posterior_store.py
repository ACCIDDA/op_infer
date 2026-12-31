"""Independent coverage, publication and availability controls for #8/#140."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError

from op_infer.adapters import posterior_store as storage
from op_infer.adapters.arviz import load_netcdf
from op_infer.adapters.posterior_store import (
    CollectionPolicy,
    DrawRange,
    LocalArtifact,
    PosteriorStore,
    PosteriorStorePlan,
    VariableLayout,
    iter_posterior_shards,
    resolve_artifact,
)
from op_infer.posterior import Coordinate, Posterior, SampledVariable
from tests.test_provenance import provenance, reference

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from op_infer.adapters.posterior_store import StoreReference
    from op_infer.posterior import Provenance

pytest.importorskip("arviz_base")
pytest.importorskip("xarray")
netcdf = pytest.importorskip("netCDF4")


def store_plan() -> PosteriorStorePlan:
    """Declare an independent five-draw/two-chain denominator and exact layouts."""
    return PosteriorStorePlan(
        fit_id="manufactured-store-qualification",
        provenance=provenance(),
        model_arguments=reference("fixed-empty-arguments"),
        members=Coordinate(name="chain", labels=(17, 29)),
        events=(
            Coordinate(name="component", labels=("left", "right")),
            Coordinate(name="unit", labels=("u3", "u1", "u2")),
        ),
        variables=(
            VariableLayout(
                group="posterior", name="theta", dims=("component",), dtype="<f8"
            ),
            VariableLayout(group="sample_stats", name="diverging", dtype="|b1"),
            VariableLayout(
                group="log_likelihood", name="outcome", dims=("unit",), dtype="<f8"
            ),
        ),
        draws=DrawRange(start=0, stop=5),
        collection=CollectionPolicy(
            chunk_size=2, implementation=reference("snapshot-fixture-only-v1")
        ),
    )


def chunk(start: int, stop: int) -> Posterior[NDArray[np.generic]]:
    """Create identifiable draws and preserve explicit nonfinite/adverse values."""
    draws = np.arange(start, stop, dtype=np.float64)[None, :]
    values = np.stack(
        (draws + np.array([[0.0], [100.0]]), draws + np.array([[10.0], [110.0]])),
        axis=2,
    )
    likelihood = np.broadcast_to(-values[:, :, :1], (2, stop - start, 3)).copy()
    if start == 0:
        likelihood[0, 0] = (-np.inf, np.nan, np.inf)
    return Posterior(
        draws=(SampledVariable("theta", values, ("component",)),),
        coordinates=(
            store_plan().members,
            Coordinate(name="draw", labels=tuple(range(start, stop))),
            *store_plan().events,
        ),
        provenance=provenance(),
        sample_stats=(
            SampledVariable(
                "diverging",
                np.broadcast_to(
                    np.arange(start, stop) % 2 == 1, (2, stop - start)
                ).copy(),
            ),
        ),
        log_likelihood=(SampledVariable("outcome", likelihood, ("unit",)),),
    )


def completed(root: Path) -> tuple[PosteriorStorePlan, StoreReference]:
    """Publish three chunks without any sampler or inference adequacy claim."""
    plan = store_plan()
    with PosteriorStore(root, plan) as owner:
        for start, stop in ((0, 2), (2, 4), (4, 5)):
            owner.append(chunk(start, stop))
        result = owner.complete()
    return plan, result


def rewrite(path: Path, **changes: object) -> None:
    """Inject canonical conflicting scalar metadata, independent of private records."""
    value = json.loads(path.read_text())
    value.update(changes)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def test_exact_streamed_readback_and_failed_values(tmp_path: Path) -> None:
    """Every group, dtype and original coordinate survives, including NaN/Inf."""
    plan, result = completed(tmp_path / "store")
    generator = iter_posterior_shards(result, expected=plan, root=tmp_path / "store")
    for start, stop in ((0, 2), (2, 4), (4, 5)):
        restored = next(generator)
        original = chunk(start, stop)
        assert restored.coordinates == original.coordinates
        for old, new in zip(
            (*original.draws, *original.sample_stats, *original.log_likelihood),
            (*restored.draws, *restored.sample_stats, *restored.log_likelihood),
            strict=True,
        ):
            assert old.values.dtype == new.values.dtype
            np.testing.assert_array_equal(old.values, new.values)
    with pytest.raises(StopIteration):
        next(generator)
    with PosteriorStore(tmp_path / "store", plan) as owner:
        assert owner.generation == 3
        assert owner.committed_draws == 5
        assert owner.complete() == result


def test_complete_public_storage_example(tmp_path: Path) -> None:
    """The standalone workflow retains independent expectations and exact counts."""
    from pathlib import Path  # noqa: PLC0415

    source = Path(__file__).resolve().parents[1] / "examples/posterior_shards.py"
    namespace = runpy.run_path(str(source))
    result = namespace["run_example"](tmp_path / "example")
    assert result == {"members": 2, "draws_per_member": 5, "shards": 3}
    assert (tmp_path / "example/expected-plan.json").is_file()
    assert (tmp_path / "example/store-reference.json").is_file()


def test_large_plan_metadata_has_no_per_draw_coordinates() -> None:
    """A trillion planned draws still needs a fixed-size range descriptor."""
    plan = store_plan().model_copy(update={"draws": DrawRange(start=0, stop=10**12)})
    assert plan.draws.count == 10**12
    assert len(plan.model_dump_json()) < 10000


@pytest.mark.parametrize(
    "case",
    [
        "chains",
        "coordinate_type",
        "draws",
        "dtype",
        "group",
        "provenance",
        "events",
        "partial",
    ],
)
def test_wrong_shard_contract_is_refused(tmp_path: Path, case: str) -> None:
    """No mixed target/source, wrong denominator, omitted group or partial load."""
    source = chunk(0, 2)
    if case == "chains":
        source = replace(
            source,
            coordinates=(
                Coordinate(name="chain", labels=(29, 17)),
                *source.coordinates[1:],
            ),
        )
    elif case == "coordinate_type":
        source = replace(
            source,
            coordinates=(
                Coordinate(name="chain", labels=(17.0, 29.0)),
                *source.coordinates[1:],
            ),
        )
    elif case == "draws":
        source = chunk(2, 4)
    elif case == "dtype":
        source = replace(
            source,
            draws=(
                replace(
                    source.draws[0], values=source.draws[0].values.astype(np.float32)
                ),
            ),
        )
    elif case == "group":
        source = replace(source, sample_stats=())
    elif case == "provenance":
        source = replace(
            source,
            provenance=source.provenance.model_copy(
                update={"commit": reference("different-source")}
            ),
        )
    elif case == "events":
        source = replace(
            source,
            coordinates=(
                *source.coordinates[:2],
                Coordinate(name="component", labels=("right", "left")),
                source.coordinates[3],
            ),
        )
    else:
        from op_infer.posterior import SnapshotSelection  # noqa: PLC0415

        source = replace(
            source,
            selection=SnapshotSelection(
                verified=(
                    ("posterior", ("theta",)),
                    ("sample_stats", ("diverging",)),
                    ("log_likelihood", ("outcome",)),
                ),
                unread=(("posterior", ("omitted",)),),
            ),
        )
    with PosteriorStore(tmp_path / "store", store_plan()) as owner:
        with pytest.raises(ValueError, match=r"Shard|shards|Provenance"):
            owner.append(source)
        assert owner.committed_draws == 0
        with pytest.raises(ValueError, match="attempt failed"):
            owner.append(chunk(0, 2))
    assert list((tmp_path / "store/attempts").glob("*-failed.json"))


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"schema_version": 1.0},
        {"draws": DrawRange(start=0, stop=6)},
        {
            "collection": CollectionPolicy(
                chunk_size=3, implementation=reference("other-policy")
            )
        },
    ],
)
def test_changed_plan_refuses_reuse(tmp_path: Path, change: dict[str, object]) -> None:
    """Unknown schemas, denominator and collection policy cannot adopt old draws."""
    plan, _ = completed(tmp_path / "store")
    with (
        pytest.raises(
            ValueError, match=r"Existing plan|Schema version|validation error"
        ),
        PosteriorStore(tmp_path / "store", plan.model_copy(update=change)),
    ):
        pass


@pytest.mark.parametrize("mode", ["missing", "stale"])
def test_commit_before_head_is_verified_and_repaired(tmp_path: Path, mode: str) -> None:
    """An authoritative published commit survives a lost/stale head pointer."""
    root = tmp_path / "store"
    plan = store_plan()
    with PosteriorStore(root, plan) as owner:
        owner.append(chunk(0, 2))
        old = (root / "head.json").read_bytes()
        owner.append(chunk(2, 4))
    if mode == "missing":
        (root / "head.json").unlink()
    else:
        (root / "head.json").write_bytes(old)
    with PosteriorStore(root, plan) as owner:
        assert owner.generation == 2
        assert owner.committed_draws == 4
        assert json.loads((root / "head.json").read_text())["generation"] == 2
        owner.append(chunk(4, 5))
        owner.complete()


@pytest.mark.parametrize(
    "case",
    [
        "gap",
        "overlap",
        "duplicate",
        "predecessor",
        "head_ahead",
        "head_conflict",
        "missing_payload",
        "payload_hash",
        "attempt",
        "schema",
        "noncanonical",
    ],
)
def test_corrupt_or_conflicting_store_is_refused(tmp_path: Path, case: str) -> None:  # noqa: C901 -- independent adverse cases share one fixed fixture
    """Recovery never infers coverage from files that happen to survive."""
    root = tmp_path / "store"
    plan, result = completed(root)
    first = root / "commits/00000000000000000001.json"
    second = root / "commits/00000000000000000002.json"
    payload = root / json.loads(first.read_text())["payload"]["relative_path"]
    if case == "gap":
        second.unlink()
        (root / "head.json").unlink()
    elif case == "overlap":
        rewrite(second, draws={"start": 1, "stop": 3, "stride": 1})
    elif case == "duplicate":
        (root / "commits/duplicate.json").write_bytes(first.read_bytes())
    elif case == "predecessor":
        rewrite(
            second, predecessor=reference("wrong-predecessor").model_dump(mode="json")
        )
    elif case == "head_ahead":
        (root / "commits/00000000000000000003.json").unlink()
    elif case == "head_conflict":
        rewrite(
            root / "head.json", commit=reference("wrong-head").model_dump(mode="json")
        )
    elif case == "missing_payload":
        payload.unlink()
    elif case == "payload_hash":
        payload.write_bytes(payload.read_bytes() + b"corruption")
    elif case == "attempt":
        (root / json.loads(first.read_text())["attempt"]["relative_path"]).unlink()
    elif case == "schema":
        rewrite(first, schema_version=99)
    else:
        first.write_bytes(first.read_bytes() + b" ")
    with pytest.raises((ValueError, OSError)), PosteriorStore(root, plan):
        pass
    with pytest.raises((ValueError, OSError)):
        list(iter_posterior_shards(result, expected=plan, root=root))


def test_terminal_anchor_is_checked_before_any_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A metadata chain unanchored to the retained reference yields no samples."""
    root = tmp_path / "store"
    plan, result = completed(root)
    rewrite(
        root / "completion.json",
        terminal=reference("not-the-terminal").model_dump(mode="json"),
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail(f"Unanchored numeric payload access: {args}, {kwargs}")

    monkeypatch.setattr(storage, "load_netcdf", forbidden)
    with pytest.raises(ValueError, match="Completion"):
        next(iter_posterior_shards(result, expected=plan, root=root))


def test_writer_and_reader_exclusion(tmp_path: Path) -> None:
    """Distinct owners cannot split a lock or write while a reader yields."""
    root = tmp_path / "store"
    plan = store_plan()
    with (
        PosteriorStore(root, plan),
        pytest.raises(BlockingIOError),
        PosteriorStore(root, plan),
    ):
        pass
    plan, result = completed(root)
    reader = iter_posterior_shards(result, expected=plan, root=root)
    next(reader)
    with pytest.raises(BlockingIOError), PosteriorStore(root, plan):
        pass
    reader.close()
    with PosteriorStore(root, plan):
        pass


@pytest.mark.parametrize("boundary", ["commit", "head"])
def test_failed_publication_retains_payload_and_recovers_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """A failed commit never advances; a commit-before-head is adopted once."""
    root = tmp_path / "store"
    plan = store_plan()
    original = storage._publish  # noqa: SLF001 -- deliberate publication injection

    def injected(path: Path, payload: bytes, *, replace: bool = False) -> None:
        if (boundary == "commit" and path.parent.name == "commits") or (
            boundary == "head" and path.name == "head.json"
        ):
            msg = "injected publication failure"
            raise OSError(msg)
        original(path, payload, replace=replace)

    with pytest.raises(OSError, match="injected"), PosteriorStore(root, plan) as owner:  # noqa: PT012 -- include owner failure recording
        monkeypatch.setattr(storage, "_publish", injected)
        owner.append(chunk(0, 2))
    monkeypatch.setattr(storage, "_publish", original)
    assert len(list((root / "payloads").glob("*.nc"))) == 1
    assert list((root / "attempts").glob("*-failed.json"))
    with PosteriorStore(root, plan) as owner:
        expected = 0 if boundary == "commit" else 2
        assert owner.committed_draws == expected
        owner.append(chunk(expected, expected + 2))
        assert owner.committed_draws == expected + 2


def test_incomplete_coverage_and_early_reader_are_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completing a prefix fails; early iteration reads only one payload."""
    root = tmp_path / "store"
    with PosteriorStore(root, store_plan()) as owner:
        owner.append(chunk(0, 2))
        with pytest.raises(ValueError, match="missing planned"):
            owner.complete()
    assert not (root / "completion.json").exists()
    with PosteriorStore(root, store_plan()) as owner:
        owner.append(chunk(2, 4))
        owner.append(chunk(4, 5))
        result = owner.complete()
    calls = []

    def counted(
        path: str | Path, *, expected: Provenance
    ) -> Posterior[NDArray[np.generic]]:
        calls.append(1)
        return load_netcdf(path, expected=expected)

    monkeypatch.setattr(storage, "load_netcdf", counted)
    reader = iter_posterior_shards(result, expected=store_plan(), root=root)
    next(reader)
    assert len(calls) == 1
    reader.close()


@pytest.mark.parametrize(
    "path", ["../outside", "/outside", "a/../../outside", "a//b", "./x", "a\\b"]
)
def test_unsafe_artifact_paths_are_refused(path: str) -> None:
    """No normalization, root escape or ambiguous path spelling is accepted."""
    with pytest.raises(ValidationError):
        LocalArtifact(reference=reference("bytes"), relative_path=path, bytes=5)


@pytest.mark.parametrize(
    "case", ["missing", "bytes", "digest", "kind", "symlink", "hardlink", "ancestor"]
)
def test_independently_required_availability(tmp_path: Path, case: str) -> None:
    """Integrity, explicit kinds and local availability are separate from provenance."""
    payload = b"required fixed model arguments"
    artifact = LocalArtifact(
        reference=reference(payload.decode(), kind="model-arguments-v1"),
        relative_path="input.bin",
        bytes=len(payload),
    )
    path = tmp_path / "input.bin"
    path.write_bytes(payload)
    expected = artifact.reference
    assert resolve_artifact(artifact, expected=expected, root=tmp_path) == path
    if case == "missing":
        path.unlink()
    elif case == "bytes":
        path.write_bytes(payload + b"x")
    elif case == "digest":
        path.write_bytes(b"x" * len(payload))
    elif case == "kind":
        expected = reference(payload.decode(), kind="another-kind")
    elif case == "symlink":
        path.rename(tmp_path / "target.bin")
        path.symlink_to(tmp_path / "target.bin")
    elif case == "hardlink":
        os.link(path, tmp_path / "second.bin")
    else:
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        artifact = artifact.model_copy(update={"relative_path": "link/input.bin"})
    with pytest.raises((ValueError, OSError)):
        resolve_artifact(artifact, expected=expected, root=tmp_path)


def test_required_closure_and_descriptive_references_differ(tmp_path: Path) -> None:
    """Only the caller-declared closure requires local payloads, checked on reuse."""
    root = tmp_path / "store"
    root.mkdir()
    payload = b"arguments"
    (root / "input.bin").write_bytes(payload)
    artifact = LocalArtifact(
        reference=reference("arguments"), relative_path="input.bin", bytes=9
    )
    plan = store_plan().model_copy(update={"required_artifacts": (artifact,)})
    with PosteriorStore(root, plan):
        pass
    assert hashlib.sha256(payload).hexdigest() in artifact.reference.digest
    (root / "input.bin").unlink()
    with pytest.raises(FileNotFoundError), PosteriorStore(root, plan):
        pass


@pytest.mark.parametrize("boundary", ["plan", "commit", "completion"])
def test_interrupted_link_unlink_pair_is_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """A retained pending hardlink is publication evidence, never a second shard."""
    from pathlib import Path  # noqa: PLC0415 -- patch the concrete boundary

    root = tmp_path / "store"
    original = Path.unlink

    def interrupted(path: Path, missing_ok: bool = False) -> None:  # noqa: FBT001, FBT002 -- match Path.unlink
        if path.name.startswith(".pending-") and (
            (boundary == "commit" and path.parent == root / "commits")
            or (
                boundary == "plan"
                and (root / "plan.json").exists()
                and not (root / "head.json").exists()
                and path.parent == root
            )
            or (
                boundary == "completion"
                and (root / "completion.json").exists()
                and path.parent == root
            )
        ):
            msg = "injected after link before unlink"
            raise OSError(msg)
        original(path, missing_ok=missing_ok)

    if boundary == "plan":
        monkeypatch.setattr(Path, "unlink", interrupted)
        with (
            pytest.raises(OSError, match="after link"),
            PosteriorStore(root, store_plan()),
        ):
            pass
    else:
        with (  # noqa: PT012 -- qualify the complete interrupted transaction
            pytest.raises(OSError, match="after link"),
            PosteriorStore(root, store_plan()) as owner,
        ):
            if boundary == "completion":
                for start, stop in ((0, 2), (2, 4), (4, 5)):
                    owner.append(chunk(start, stop))
            monkeypatch.setattr(Path, "unlink", interrupted)
            if boundary == "commit":
                owner.append(chunk(0, 2))
            else:
                owner.complete()
    monkeypatch.setattr(Path, "unlink", original)
    with PosteriorStore(root, store_plan()) as owner:
        assert owner.generation == {"plan": 0, "commit": 1, "completion": 3}[boundary]
        if boundary == "completion":
            owner.complete()


@pytest.mark.parametrize("boundary", ["file_fsync", "directory_fsync", "link"])
def test_commit_publication_system_call_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Actual system-call boundaries distinguish orphan files from valid commits."""
    from pathlib import Path  # noqa: PLC0415

    root = tmp_path / "store"
    original_fsync, original_link = os.fsync, os.link

    def injected_fsync(descriptor: int) -> None:
        path = Path(f"/proc/self/fd/{descriptor}").readlink()
        if (boundary == "file_fsync" and path.parent == root / "commits") or (
            boundary == "directory_fsync" and path == root / "commits"
        ):
            msg = "injected fsync boundary"
            raise OSError(msg)
        original_fsync(descriptor)

    def injected_link(source: str | Path, destination: str | Path) -> None:
        if boundary == "link" and Path(destination).parent == root / "commits":
            msg = "injected link boundary"
            raise OSError(msg)
        original_link(source, destination)

    with (  # noqa: PT012 -- include setup and exclusive owner failure recording
        pytest.raises(OSError, match="injected"),
        PosteriorStore(root, store_plan()) as owner,
    ):
        monkeypatch.setattr(os, "fsync", injected_fsync)
        monkeypatch.setattr(os, "link", injected_link)
        owner.append(chunk(0, 2))
    monkeypatch.setattr(os, "fsync", original_fsync)
    monkeypatch.setattr(os, "link", original_link)
    assert len(list((root / "attempts").glob("*-failed.json"))) == 1
    with PosteriorStore(root, store_plan()) as owner:
        assert owner.generation == int(boundary == "directory_fsync")


def test_independent_snapshot_layout_checked_before_numeric_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a self-consistent snapshot cannot allocate an undeclared sample array."""
    from op_infer.adapters.arviz import write_netcdf  # noqa: PLC0415

    root = tmp_path / "store"
    with PosteriorStore(root, store_plan()) as owner:
        owner.append(chunk(0, 2))
    first = root / "commits/00000000000000000001.json"
    commit = json.loads(first.read_text())
    payload = root / commit["payload"]["relative_path"]
    changed = chunk(0, 3)
    write_netcdf(changed, payload, overwrite=True)
    commit["payload"]["bytes"] = payload.stat().st_size
    commit["payload"]["reference"]["digest"] = (
        "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest()
    )
    rewrite(first, payload=commit["payload"])
    (root / "head.json").unlink()

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail(
            f"Numerical payload loaded before independent shape check: {args}, {kwargs}"
        )

    monkeypatch.setattr(storage, "load_netcdf", forbidden)
    with (
        pytest.raises(ValueError, match="before numeric loading"),
        PosteriorStore(root, store_plan()),
    ):
        pass


def test_candidate_metadata_size_is_bounded_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized candidate records are refused before read_bytes or JSON parsing."""
    from pathlib import Path  # noqa: PLC0415

    root = tmp_path / "store"
    with PosteriorStore(root, store_plan()):
        pass
    target = root / "plan.json"
    with target.open("wb") as stream:
        stream.truncate(2 * 1024 * 1024)
    original = Path.read_bytes

    def forbidden(path: Path) -> bytes:
        if path == target:
            pytest.fail("Oversized metadata was read")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    with pytest.raises(ValueError, match="one-MiB"), PosteriorStore(root, store_plan()):
        pass


@pytest.mark.parametrize("mount", ["root", "payloads"])
def test_actual_store_mount_is_qualified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mount: str
) -> None:
    """Qualifying a parent cannot qualify a different root or nested filesystem."""
    root = tmp_path / "store"
    root.mkdir()
    original = storage._filesystem  # noqa: SLF001 -- simulate an unsupported mount
    calls = []

    def check(path: Path) -> None:
        calls.append(path)
        if path == (root if mount == "root" else root / "payloads"):
            msg = "Unqualified filesystem"
            raise ValueError(msg)
        original(path)

    monkeypatch.setattr(storage, "_filesystem", check)
    with (
        pytest.raises(ValueError, match="Unqualified filesystem"),
        PosteriorStore(root, store_plan()),
    ):
        pass
    assert root in calls


@pytest.mark.parametrize(
    "case",
    [
        "nested_group",
        "root_dimension",
        "group_dimension",
        "coordinate_value",
        "coordinate_encoding",
    ],
)
def test_physical_snapshot_corruption_precedes_xarray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Unknown physical metadata cannot trigger eager xarray index construction."""
    root = tmp_path / "store"
    with PosteriorStore(root, store_plan()) as owner:
        owner.append(chunk(0, 2))
    first = root / "commits/00000000000000000001.json"
    commit = json.loads(first.read_text())
    payload = root / commit["payload"]["relative_path"]
    with netcdf.Dataset(payload, mode="a") as data:
        node = data.groups["posterior"]
        if case == "nested_group":
            node.createGroup("unexpected").createDimension("undeclared", 100000000)
        elif case == "root_dimension":
            data.createDimension("unexpected", 100000000)
        elif case == "group_dimension":
            node.createDimension("unexpected", 100000000)
        elif case == "coordinate_value":
            node.variables["chain"][0] = 18
        else:
            node.variables["chain"].setncattr("scale_factor", 2.0)
    commit["payload"]["bytes"] = payload.stat().st_size
    commit["payload"]["reference"]["digest"] = (
        "sha256:" + hashlib.sha256(payload.read_bytes()).hexdigest()
    )
    rewrite(first, payload=commit["payload"])
    (root / "head.json").unlink()

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail(
            f"Malformed candidate reached eager xarray loading: {args}, {kwargs}"
        )

    monkeypatch.setattr(storage, "load_netcdf", forbidden)
    with (
        pytest.raises(ValueError, match=r"physical|coordinate"),
        PosteriorStore(root, store_plan()),
    ):
        pass


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 99},
        {"schema_version": None},
        {"attempt": "invalid"},
        {"unexpected": "field"},
    ],
)
def test_attempt_event_schema_is_not_inferred(
    tmp_path: Path, change: dict[str, object]
) -> None:
    """Rehashing an unknown/missing version or malformed attempt cannot bless it."""
    root = tmp_path / "store"
    with PosteriorStore(root, store_plan()) as owner:
        owner.append(chunk(0, 2))
    first = root / "commits/00000000000000000001.json"
    commit = json.loads(first.read_text())
    event_path = root / commit["attempt"]["relative_path"]
    if change.get("schema_version", 1) is None:
        event = json.loads(event_path.read_text())
        del event["schema_version"]
        event_path.write_text(
            json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
        )
    else:
        rewrite(event_path, **change)
    commit["attempt"]["bytes"] = event_path.stat().st_size
    commit["attempt"]["reference"]["digest"] = (
        "sha256:" + hashlib.sha256(event_path.read_bytes()).hexdigest()
    )
    rewrite(first, attempt=commit["attempt"])
    (root / "head.json").unlink()
    with (
        pytest.raises(ValueError, match=r"validation error|canonical"),
        PosteriorStore(root, store_plan()),
    ):
        pass


def test_physical_chunk_budget_refuses_hidden_large_allocations() -> None:
    """An expected small logical shape does not permit a giant physical chunk."""
    from types import SimpleNamespace  # noqa: PLC0415

    candidate = SimpleNamespace(shape=(2, 2, 2), chunking=lambda: [2, 10000000, 2])
    with pytest.raises(ValueError, match="physical chunks"):
        storage._physical_chunks(candidate)  # noqa: SLF001 -- metadata-only negative control


@pytest.mark.parametrize("case", ["dtype", "dimensions", "unlimited"])
def test_physical_coordinate_contract_before_reading(case: str) -> None:
    """Fixed coordinate scalar storage/dimensions are checked without any read."""
    from types import SimpleNamespace  # noqa: PLC0415

    if case == "unlimited":
        node = SimpleNamespace(
            groups={},
            dimensions={"chain": SimpleNamespace(isunlimited=lambda: True)},
            variables={"chain": object(), "theta": object()},
        )
        with pytest.raises(ValueError, match="fixed physical"):
            storage._physical_group(node, {"chain"}, {"theta"})  # noqa: SLF001 -- metadata-only negative control
    else:
        variable = SimpleNamespace(
            shape=(2,),
            dimensions=("draw" if case == "dimensions" else "chain",),
            dtype=np.dtype("float32" if case == "dtype" else "int64"),
            ncattrs=list,
        )
        node = SimpleNamespace(variables={"chain": variable})
        with pytest.raises(ValueError, match=r"coordinate (dimensions|dtype)"):
            storage._physical_coordinates(node, (store_plan().members,), {"chain"})  # noqa: SLF001 -- no numeric getter exists on the malformed candidate


def test_independent_shard_file_budget(tmp_path: Path) -> None:
    """The file-size ceiling belongs to the independent collection policy."""
    policy = store_plan().collection.model_copy(update={"max_shard_bytes": 1})
    plan = store_plan().model_copy(update={"collection": policy})
    root = tmp_path / "store"
    with PosteriorStore(root, plan) as owner:
        with pytest.raises(ValueError, match="file-size budget"):
            owner.append(chunk(0, 2))
        assert owner.generation == 0
    assert len(list((root / "payloads").glob("*.nc"))) == 1
