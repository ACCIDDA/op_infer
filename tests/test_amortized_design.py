"""Exact conditioning reuse, held-out isolation and design-specific gate refusals."""

from __future__ import annotations

import json
import runpy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_infer.design import DesignDefinition, DesignObservation
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from op_infer.design import DesignFit, DesignStudy

pytest.importorskip("trade_study")


def _example() -> dict[str, Any]:
    return runpy.run_path(
        str(Path(__file__).parents[1] / "examples/amortized_design.py")
    )


def test_exact_map_and_training_only_inputs(tmp_path: Path) -> None:
    """Closed-form reuse matches an analytic posterior and ignores held-out values."""
    study: DesignStudy
    namespace = _example()
    study, costs = namespace["build_study"](tmp_path / "prepare")
    training = np.tile([1.0, 2.0, 3.0, 4.0], (8, 1))
    key = RandomKey(seed=7, stream="test")
    fitted = study.fit("positive", "four", training, key)
    np.testing.assert_allclose(
        np.asarray(fitted.posterior, dtype=float),
        np.tile([310.0 / 104.0, 1.0 / 104.0], (8, 1)),
    )
    first = study.designs["four"].observe(np.c_[training, np.zeros(8)])
    changed = study.designs["four"].observe(np.c_[training, np.full(8, 1e6)])
    assert study.fit("positive", "four", first.training, key) == study.fit(
        "positive", "four", changed.training, key
    )
    assert study.designs["four"].cost == 32.0
    assert set(costs) == {"negative", "positive"}
    assert all(c["training_seconds"] == 0.0 for c in costs.values())
    for path in (tmp_path / "prepare").glob("control-*.json"):
        control = json.loads(path.read_text())
        assert control["maximum_error"] < 1e-12
        assert control["bank_key"]["seed"] == 2026
        assert control["bank_key"]["stream"].startswith("training_bank.")
    result = namespace["run_example"](tmp_path / "run")
    assert result == {"planned": 3, "failed": 0}


def test_wrong_cohort_size_is_counted_as_failure(tmp_path: Path) -> None:
    """A map at one size cannot silently condition on another size."""
    study: DesignStudy
    study, _ = _example()["build_study"](tmp_path / "prepare")

    def wrong_size(data: object) -> DesignObservation:
        observed = study.designs["four"].observe(data)
        return replace(observed, training=np.asarray(observed.training)[:, :3])

    changed = replace(study, designs={"four": DesignDefinition(wrong_size, 32.0)})
    changed.run(tmp_path / "evaluation", replicate_ids=[0], seed=2027)
    summary = changed.summarize(tmp_path / "evaluation", replicate_ids=[0], seed=2027)
    assert all(row["failed"] == row["planned"] == 1 for row in summary.metadata)
    records = [
        json.loads(p.read_text()) for p in (tmp_path / "evaluation").glob("*.json")
    ]
    assert all("four training observations" in record["reason"] for record in records)


def test_changed_weights_require_new_gate_and_resume_evidence(tmp_path: Path) -> None:
    """A different trained estimator is refused even if its scores would be finite."""
    study: DesignStudy
    study, _ = _example()["build_study"](tmp_path / "prepare")
    replacement = ArtifactReference.from_bytes(b"changed weights", kind="toy-weights")

    def changed_fit(model: str, design: str, data: object, key: RandomKey) -> DesignFit:
        return replace(study.fit(model, design, data, key), estimator=replacement)

    changed = replace(study, fit=changed_fit)
    changed.run(tmp_path / "evaluation", replicate_ids=[0], seed=2027)
    summary = changed.summarize(tmp_path / "evaluation", replicate_ids=[0], seed=2027)
    assert all(row["failed"] == 1 for row in summary.metadata)
    study.run(tmp_path / "original", replicate_ids=[0], seed=2027)
    gates = {
        key: replace(gate, estimator=replacement) for key, gate in study.gates.items()
    }
    with pytest.raises(ValueError, match="mismatch"):
        replace(study, gates=gates).run(
            tmp_path / "original", replicate_ids=[0], seed=2027
        )


def test_existing_preparation_is_never_rewritten(tmp_path: Path) -> None:
    """Resume refusal leaves referenced bank/control bytes intact."""
    namespace = _example()
    namespace["run_example"](tmp_path / "run")
    before = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    with pytest.raises(FileExistsError):
        namespace["run_example"](tmp_path / "run")
    with pytest.raises(FileExistsError):
        namespace["build_study"](tmp_path / "run/preparation")
    after = {
        p.relative_to(tmp_path): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    assert before == after


@pytest.mark.parametrize("error", [float("nan"), 0.1])
def test_failed_analytic_control_is_retained_before_refusal(
    tmp_path: Path, error: float
) -> None:
    """Neither nonfinite nor inaccurate controls can create a passing gate."""
    namespace = _example()
    build = namespace["build_study"]
    build.__globals__["_control_error"] = lambda *_args: error
    with pytest.raises(RuntimeError, match="control failed"):
        build(tmp_path / "preparation")
    paths = list((tmp_path / "preparation").glob("control-*.json"))
    assert len(paths) == 1
    record = json.loads(paths[0].read_text())
    assert record["passed"] is False
    assert record["maximum_error"] == (error if np.isfinite(error) else None)
    assert len(list((tmp_path / "preparation").glob("bank-*.npz"))) == 1
