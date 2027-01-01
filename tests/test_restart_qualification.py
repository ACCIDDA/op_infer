"""Finite crash-registry/instrumentation controls with manufactured sampler data."""

from __future__ import annotations

import gc
import importlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.test_numpyro_restart import (
    _FakeRestart,
    _resume_plan,
    qualified_restart,
)
from tests.test_numpyro_store import _settings

if TYPE_CHECKING:
    from pathlib import Path

# The fake native boundary deliberately exposes exact private publication phases.
# ruff: noqa: ANN401, SLF001

__all__ = ["qualified_restart"]
qualifier = importlib.import_module("examples.qualify_numpyro_restart")


class _BarrierReached(BaseException):
    """Stop a manufactured barrier without signals or a native transition."""


class _FakeKernel:
    def __init__(self, model: Any, **_options: Any) -> None:
        self.model = model

    def init(self, *_values: Any, **_options: Any) -> Any:
        return self.model()


class _ObservableFake(_FakeRestart):
    initialized = False

    def __init__(self, kernel: Any, **options: Any) -> None:
        super().__init__(kernel, **options)
        # The shared fake's debug registry must not own the completed sampler.
        self.instances.remove(self)

    def _initialize(self) -> None:
        if not self.initialized:
            self.sampler.init()
            self.initialized = True

    def warmup(self, key: object, *values: object, **options: object) -> None:
        self._initialize()
        super().warmup(key, *values, **options)

    @property
    def post_warmup_state(self) -> Any:
        return self._warmup_state

    @post_warmup_state.setter
    def post_warmup_state(self, value: Any) -> None:
        self._warmup_state = value

    def run(self, key: object, *values: object, **options: object) -> None:
        self._initialize()
        if self._warmup_state is None:
            _FakeRestart.warmup(self, key)
            self._states_flat = self._states_grouped = None
            key = self.post_warmup_state.rng_key
        super().run(key, *values, **options)

    def _values(self, *, group_by_chain: bool) -> dict[str, Any]:
        if self.num_chains == 1 and group_by_chain:
            assert self._states_flat is not None
            values: dict[str, Any] = importlib.import_module("jax").tree_util.tree_map(
                lambda value: np.expand_dims(value, 0), self._states_flat
            )
            return values
        return super()._values(group_by_chain=group_by_chain)


def _manufacture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESTART_SOURCE_ARCHIVE_SHA256", "0" * 64)
    monkeypatch.setenv("RESTART_WORKER_IDENTITY_SHA256", "1" * 64)
    monkeypatch.setattr(
        importlib.import_module("numpyro.infer"), "MCMC", _ObservableFake
    )
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "NUTS", _FakeKernel)
    monkeypatch.setattr(qualifier.controls, "_model", lambda: None)
    monkeypatch.setattr(qualifier, "_resources", lambda: {"manufactured": True})

    def case(row: dict[str, Any]) -> tuple[Any, ...]:
        settings = _settings(row["chains"])
        plan = _resume_plan(row["chains"])
        plan = plan.model_copy(
            update={
                "posterior": plan.posterior.model_copy(
                    update={"fit_id": row["store_id"] or row["id"]}
                )
            }
        )
        return settings, (), {}, plan.posterior.provenance, plan

    monkeypatch.setattr(qualifier, "_case", case)


def test_registry_denominators_and_unique_predecessors() -> None:
    """All36 rows have explicit controls and independent kill/resume pairs."""
    rows = qualifier.PLAN["rows"]
    by_id = {row["id"]: row for row in rows}
    assert len(rows) == len(by_id) == 36
    assert sum(r["chains"] * r["maximum_warmup_per_chain"] for r in rows) == 1056
    assert sum(r["chains"] * r["maximum_retained_per_chain"] for r in rows) == 414
    for row in rows:
        assert isinstance(row["synthetic_head_fault"], bool)
        if row["role"] == "resume":
            predecessor = by_id[row["depends_on"]]
            assert predecessor["role"] == "kill"
            assert predecessor["store_id"] == row["store_id"]
            assert (
                row["expected_committed_start"] == predecessor["barrier_committed_stop"]
            )
        assert qualifier._row(row["id"]) is row


def test_existing_output_is_preserved(tmp_path: Path) -> None:
    """Refused reuse cannot add a failed record or change prior evidence."""
    output = tmp_path / "existing"
    output.mkdir()
    (output / "original").write_bytes(b"retained previous evidence")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(FileExistsError):
        qualifier.run("S-U", output, tmp_path / "store")
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before


@pytest.mark.parametrize("name", ["kernel_initializations", "python_model_calls"])
def test_setup_trace_success_and_failure_records(tmp_path: Path, name: str) -> None:
    """No native execution is needed to check durable init/tracing timing records."""
    context = {"native_call": 0, "phase": "warmup"}
    assert qualifier._setup_call(tmp_path, "S-U", name, 1, context, lambda: 19) == 19

    def fail() -> None:
        msg = "manufactured setup error"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="manufactured setup error"):
        qualifier._setup_call(tmp_path, "S-U", name, 2, context, fail)
    for index, state in ((1, "completed"), (2, "failed")):
        event = json.loads(
            (tmp_path / f"setup-{name}-{index:03d}-{state}.json").read_text()
        )
        assert event["context"] == context
        assert event["observed_call_seconds"] >= 0
        if state == "failed":
            assert "manufactured setup error" in event["traceback"]


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("target", ["S", "D"])
def test_uninterrupted_path_instrumentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Real store publication passes observed U head writes and exact call budgets."""
    _manufacture(monkeypatch)
    store = tmp_path / "store"
    result = qualifier.run(f"{target}-U", tmp_path / "uninterrupted", store)
    assert result["charged_maximum_transitions"] == {
        "warmup_per_chain": 32,
        "retained_per_chain": 13,
    }
    assert len(result["native_calls"]) == 4


@pytest.mark.usefixtures("qualified_restart")
def test_ordinary_observation_and_budget_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary implicit warmup is charged; exhausted retained budget stops early."""
    _manufacture(monkeypatch)
    ordinary = qualifier.run("S-O", tmp_path / "ordinary", tmp_path / "unused")
    assert ordinary["charged_maximum_transitions"] == {
        "warmup_per_chain": 32,
        "retained_per_chain": 13,
    }
    assert ordinary["native_lifecycle"]["mcmc_constructions"] == 1
    assert ordinary["native_lifecycle"]["kernel_constructions"] == 1
    row = dict(qualifier._row("S-U"), maximum_retained_per_chain=0)
    monkeypatch.setattr(qualifier, "_row", lambda _identity: row)
    with pytest.raises(RuntimeError, match="fixed row budget"):
        qualifier.run("S-U", tmp_path / "refused", tmp_path / "store")
    assert not list((tmp_path / "refused").glob("native-*-started.json"))


@pytest.mark.usefixtures("qualified_restart")
def test_failed_model_wrapper_preserves_both_setup_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual observed model/init wrappers retain their original fake failure."""
    _manufacture(monkeypatch)

    def fail() -> None:
        msg = "manufactured Python model trace failed"
        raise ValueError(msg)

    monkeypatch.setattr(qualifier.controls, "_model", fail)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="manufactured Python model trace failed"):
        qualifier.run("S-U", output, tmp_path / "store")
    for name in ("kernel_initializations", "python_model_calls"):
        event = json.loads((output / f"setup-{name}-001-failed.json").read_text())
        assert event["error"] == "ValueError"
        assert event["observed_call_seconds"] >= 0
        assert "manufactured Python model trace failed" in event["traceback"]


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("target", ["S", "D"])
@pytest.mark.parametrize("boundary", range(1, 9))
def test_all_barriers_and_explicit_fake_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, boundary: int
) -> None:
    """Every barrier writes exact acknowledged prefix; resume obeys its fixed cap."""
    _manufacture(monkeypatch)

    def stop(_seconds: float) -> None:
        raise _BarrierReached

    monkeypatch.setattr(qualifier.time, "sleep", stop)
    killed = tmp_path / "kill"
    store = tmp_path / "store"
    with pytest.raises(_BarrierReached):
        qualifier.run(f"{target}-K{boundary}", killed, store)
    ack = json.loads((killed / "barrier-ready.json").read_text())
    row = qualifier._row(f"{target}-K{boundary}")
    assert ack["generation"] == row["barrier_committed_generation"]
    assert ack["committed_draws"] == row["barrier_committed_stop"]
    assert ack["synthetic_stale_head"] is (boundary == 6)
    resumed = qualifier.run(f"{target}-R{boundary}", tmp_path / "resume", store)
    assert resumed["resumed_from_draw"] == row["barrier_committed_stop"]
    expected = qualifier._row(f"{target}-R{boundary}")
    assert resumed["charged_maximum_transitions"] == {
        "warmup_per_chain": expected["maximum_warmup_per_chain"],
        "retained_per_chain": expected["maximum_retained_per_chain"],
    }
    if boundary >= 7:
        assert resumed["native_calls"] == []
        assert all(value == 0 for value in resumed["native_lifecycle"].values())


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("target", ["S", "D"])
def test_cached_ordinary_owner_has_distinct_finite_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A manufactured global callable retains native self, as pinned NumPyro does."""
    _manufacture(monkeypatch)
    cached = []

    class Cached(_ObservableFake):
        def __init__(self, *values: Any, **options: Any) -> None:
            super().__init__(*values, **options)
            cached.append(lambda: self.last_state)

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", Cached)
    enabled = gc.isenabled()
    gc.disable()
    try:
        output = tmp_path / "ordinary"
        qualifier.run(f"{target}-O", output, tmp_path / "unused")
        records = [
            json.loads(path.read_text())
            for path in sorted(output.glob("release-*.json"))
        ]
        assert records[-1]["final"] is True
        assert records[-1]["native_required"] is False
        assert records[-1]["native_live"] > 0
        assert not any(records[-1]["host_live"].values())
        # The very same globally cached owner is valid for bounded U only if
        # production releases its sample fields after each committed batch.
        output = tmp_path / "uninterrupted"
        qualifier.run(f"{target}-U", output, tmp_path / "store")
        records = [
            json.loads(path.read_text())
            for path in sorted(output.glob("release-*.json"))
        ]
        assert all(record["native_required"] for record in records)
        assert all(record["native_live"] == 0 for record in records)
        original_release = qualifier.bounded._release
        releases = 0

        def leak_after_warmup(native: Any) -> None:
            nonlocal releases
            releases += 1
            if releases == 1:
                original_release(native)

        monkeypatch.setattr(qualifier.bounded, "_release", leak_after_warmup)
        output = tmp_path / "leaking"
        with pytest.raises(RuntimeError, match="survived publication"):
            qualifier.run(f"{target}-U", output, tmp_path / "leaking-store")
        records = [
            json.loads(path.read_text())
            for path in sorted(output.glob("release-*.json"))
        ]
        assert records[-1]["native_required"] is True
        assert records[-1]["native_live"] > 0
    finally:
        cached.clear()
        if enabled:
            gc.enable()
