"""Bound parent cohort retention without changing fixed-bank outcomes (#38)."""

from __future__ import annotations

import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from tests.test_design_study import _study

if TYPE_CHECKING:
    from pathlib import Path

    from op_infer.design import _DesignWorld
    from op_infer.rng import RandomKey

trade_study = pytest.importorskip("trade_study")


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_design_batches_replay_shared_successes_failures_and_partial_resume(
    tmp_path: Path, n_jobs: int
) -> None:
    """Batch size changes neither bytes nor failures; partial resume keeps old rows."""
    study = _study()
    calls = []

    def generate(model: str, parameters: RandomKey, simulation: RandomKey) -> object:
        calls.append((model, parameters, simulation))
        if model == "negative" and simulation.index == 1:
            msg = "prespecified synthetic generation failure"
            raise ValueError(msg)
        return study.generate(model, parameters, simulation)

    shared = replace(study, generate=generate)
    ids = [7, 1, 2]
    baseline = tmp_path / "whole"
    shared.run(baseline, replicate_ids=ids, seed=10, cohort_batch_size=6)
    expected = {p.name: p.read_bytes() for p in baseline.glob("*.json")}
    expected_manifest = (baseline / "design-manifest.meta").read_bytes()
    expected_calls = calls.copy()
    assert len(expected_calls) == 6
    for size in (1, 3, 6, 10**100):
        calls.clear()
        directory = tmp_path / f"batch-{size}"
        shared.run(
            directory, replicate_ids=ids, seed=10, n_jobs=n_jobs, cohort_batch_size=size
        )
        assert {p.name: p.read_bytes() for p in directory.glob("*.json")} == expected
        assert (directory / "design-manifest.meta").read_bytes() == expected_manifest
        assert calls == expected_calls
        # Complete successes AND failures are resumed without generating a cohort.
        calls.clear()
        shared.run(
            directory, replicate_ids=ids, seed=10, n_jobs=n_jobs, cohort_batch_size=2
        )
        assert calls == []
        assert {p.name: p.read_bytes() for p in directory.glob("*.json")} == expected
        # Generic cohorts are not serialized: an incomplete cohort regenerates,
        # while its existing failed design row remains authoritative and unchanged.
        missing = directory / "design_small_negative_00000000000000000001.json"
        missing.unlink()
        calls.clear()
        shared.run(
            directory, replicate_ids=ids, seed=10, n_jobs=n_jobs, cohort_batch_size=size
        )
        assert calls == [
            entry
            for entry in expected_calls
            if entry[0] == "negative" and entry[2].index == 1
        ]
        assert {p.name: p.read_bytes() for p in directory.glob("*.json")} == expected
        summary = shared.summarize(directory, replicate_ids=[*ids, 99], seed=10)
        assert all(
            row["planned"] == 4 and row["missing"] == 1 for row in summary.metadata
        )
        assert all(
            row["failed"] == (2 if config["generator"] == "negative" else 1)
            for row, config in zip(summary.metadata, summary.configs, strict=True)
        )


class _Payload:
    """A weak-referenceable cohort payload, without synthetic bulk allocation."""


@pytest.mark.parametrize(
    "size", [None, 1, 2, 3, pytest.param(10**100, id="larger-than-sys-maxsize")]
)
def test_parent_banks_release_before_next_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int | None
) -> None:
    """Retaining scheduler worlds cannot retain earlier batch payloads."""
    study = _study()
    bound = min(8, 1 if size is None else size)
    references: list[weakref.ReferenceType[_Payload]] = []
    worlds, observed = [], []

    def generate(_model: str, _parameters: RandomKey, _simulation: RandomKey) -> object:
        assert sum(reference() is not None for reference in references) < bound
        payload = _Payload()
        references.append(weakref.ref(payload))
        return payload

    def execute(
        world: _DesignWorld,
        _scorer: object,
        configs: list[dict[str, Any]],
        *_args: object,
        **_kwargs: object,
    ) -> None:
        addresses = tuple(world.banks)
        assert 0 < len(addresses) <= bound
        assert len(configs) == len(study.designs) * len(addresses)
        observed.append(len(addresses))
        worlds.append(world)

    monkeypatch.setattr(trade_study, "run_grid", execute)
    kwargs = {} if size is None else {"cohort_batch_size": size}
    replace(study, generate=generate).run(
        tmp_path, replicate_ids=[0, 1, 2, 3], seed=8, **kwargs
    )
    assert observed == [bound] * (8 // bound) + ([8 % bound] if 8 % bound else [])
    assert len(references) == 8
    assert all(reference() is None for reference in references)
    assert all(not world.banks for world in worlds)


def test_parent_banks_release_on_executor_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retained world/exception cannot keep bank arrays or start another batch."""
    study = _study()
    references, worlds = [], []

    def generate(_model: str, _parameters: RandomKey, _simulation: RandomKey) -> object:
        payload = _Payload()
        references.append(weakref.ref(payload))
        return payload

    def broken(world: _DesignWorld, *_args: object, **_kwargs: object) -> None:
        worlds.append(world)
        msg = "prespecified executor failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(trade_study, "run_grid", broken)
    with pytest.raises(RuntimeError, match="executor failure") as captured:
        replace(study, generate=generate).run(
            tmp_path, replicate_ids=[0, 1, 2], seed=8, cohort_batch_size=2
        )
    assert captured.value.__traceback__ is not None
    assert len(worlds) == 1
    assert len(references) == 2
    assert not worlds[0].banks
    assert all(reference() is None for reference in references)


@pytest.mark.parametrize("size", [0, -1, True, 1.0, None])
def test_invalid_batch_size_refuses_before_files_or_generation(
    tmp_path: Path, size: object
) -> None:
    """Execution controls reject bool/coercion and cannot publish a partial manifest."""
    study = _study()

    def forbidden(*_args: object) -> object:
        pytest.fail("Invalid batch controls generated a cohort")

    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="positive integer"):
        replace(study, generate=forbidden).run(
            output,
            replicate_ids=[0],
            seed=8,
            cohort_batch_size=size,  # type: ignore[arg-type]
        )
    assert not output.exists()
