"""Analytic complement fits and retained failures for unit-level prediction."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.stats import norm

from op_infer.loo import (
    LOOFailureError,
    LOOFit,
    LOOUnit,
    paired_refit_summary,
    run_unit_refits,
)
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from pathlib import Path


def ref(text: str) -> ArtifactReference:
    """Identify the exact synthetic fixture inputs/settings."""
    return ArtifactReference.from_bytes(text.encode(), kind="loo-test-v1")


def units() -> tuple[LOOUnit, ...]:
    """Return a small complete independent-unit bank."""
    return tuple(
        LOOUnit(str(i), x, ref(repr(x)))
        for i, x in enumerate((-0.3, 0.1, 0.4, -0.2, 0.0))
    )


def fit(training: tuple[LOOUnit, ...], key: RandomKey) -> LOOFit:
    """Use exact Normal-Normal conditioning, not a sampler implementation."""
    del key
    values = np.array(
        [float(cast("float", u.data)) for u in training], dtype=np.float64
    )
    variance = 1 / (1 + len(values))
    mean = float(values.sum() * variance)
    return LOOFit((mean, variance), adequate=True, artifact=ref(repr((mean, variance))))


def score(fitted: LOOFit, held_out: LOOUnit, key: RandomKey) -> float:
    """Delegate predictive ensemble CRPS to trade-study/scoringrules."""
    from trade_study import score as native_score  # noqa: PLC0415 -- optional

    mean, variance = cast("tuple[float, float]", fitted.posterior)
    predictions = key.numpy_generator().normal(mean, np.sqrt(1 + variance), 20_000)
    return float(
        -native_score(
            "crps", predictions[None, :], np.array([held_out.data], dtype=float)
        )
    )


def test_complement_refits_and_independent_predictive_score(tmp_path: Path) -> None:
    """No held-out unit enters its fit; scores match analytic Gaussian CRPS."""
    pytest.importorskip("trade_study")
    pytest.importorskip("scoringrules")
    bank = units()
    records = run_unit_refits(
        bank,
        model=ref("normal"),
        target=ref("negative-crps"),
        execution=ref("normal-conjugate-20000"),
        key=RandomKey(seed=29, stream="loo"),
        fit=fit,
        score=score,
        directory=tmp_path,
    )
    for row, held in zip(records, bank, strict=True):
        assert held.unit_id not in row.training_ids
        assert set(row.training_ids) == {u.unit_id for u in bank} - {held.unit_id}
        training = [float(u.data) for u in bank if u.unit_id != held.unit_id]  # type: ignore[arg-type]
        variance = 1 / (len(training) + 1)
        mean = sum(training) * variance
        sd = np.sqrt(1 + variance)
        z = (float(held.data) - mean) / sd  # type: ignore[arg-type]
        exact = -sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        assert row.score == pytest.approx(exact, abs=0.025)

    def forbidden(_training: tuple[LOOUnit, ...], _key: RandomKey) -> LOOFit:
        msg = "Resume must reuse retained results"
        raise AssertionError(msg)

    resumed = run_unit_refits(
        bank,
        model=ref("normal"),
        target=ref("negative-crps"),
        execution=ref("normal-conjugate-20000"),
        key=RandomKey(seed=29, stream="loo"),
        fit=forbidden,
        score=score,
        directory=tmp_path,
    )
    assert records == resumed
    with pytest.raises(ValueError, match="provenance/settings"):
        run_unit_refits(
            bank,
            model=ref("normal"),
            target=ref("negative-crps"),
            execution=ref("changed-settings"),
            key=RandomKey(seed=29, stream="loo"),
            fit=fit,
            score=score,
            directory=tmp_path,
        )


def test_failures_and_conditional_paired_denominator(tmp_path: Path) -> None:
    """Count each side's failed/inadequate/nonfinite units before resampling."""
    pytest.importorskip("trade_study")

    def failing(training: tuple[LOOUnit, ...], key: RandomKey) -> LOOFit:
        if key.index == 0:
            msg = "declared expected fit failure"
            raise LOOFailureError(msg)
        fitted = fit(training, key)
        return replace(fitted, adequate=False) if key.index == 1 else fitted

    def sometimes_nonfinite(_fit: LOOFit, _unit: LOOUnit, key: RandomKey) -> float:
        return np.nan if key.index == 2 else -1.0

    left = run_unit_refits(
        units(),
        model=ref("a"),
        target=ref("score"),
        execution=ref("settings"),
        key=RandomKey(seed=2, stream="loo", index=7),
        fit=failing,
        score=sometimes_nonfinite,
        directory=tmp_path,
    )
    assert [r.status for r in left] == [
        "failed",
        "inadequate",
        "nonfinite",
        "scored",
        "scored",
    ]
    right = tuple(
        replace(r, model=ref("b"), score=r.score - 0.5 if r.score is not None else None)
        for r in left
    )
    result = paired_refit_summary(
        left, right, key=RandomKey(seed=3, stream="paired"), minimum_difference=0.1
    )
    assert result["paired_units"] == 2
    assert result["planned_units"] == 5
    assert result["paired_unit_ids"] == ("3", "4")
    assert result["left_status_counts"] == {
        "failed": 1,
        "inadequate": 1,
        "nonfinite": 1,
        "scored": 2,
    }
    assert result["contrast"]["mean"] == 0.5
    assert result["reading"] == "left"
    assert (
        paired_refit_summary(
            left,
            tuple(replace(r, status="inadequate", score=None) for r in right),
            key=RandomKey(seed=3, stream="paired"),
            minimum_difference=0.1,
        )["reading"]
        == "not_assessable"
    )


def test_unexpected_fault_plan_and_cached_identity_refusal(tmp_path: Path) -> None:
    """Retain a plan before a programming fault and reject corrupted identities."""

    def broken(_training: tuple[LOOUnit, ...], _key: RandomKey) -> LOOFit:
        msg = "programming fault"
        raise TypeError(msg)

    kwargs = {
        "model": ref("m"),
        "target": ref("t"),
        "execution": ref("e"),
        "key": RandomKey(seed=2, stream="loo"),
        "score": lambda _fit, _unit, _key: 1.0,
        "directory": tmp_path,
    }
    with pytest.raises(TypeError, match="programming"):
        run_unit_refits(units(), fit=broken, **kwargs)  # type: ignore[arg-type]
    assert (tmp_path / "unit-00000000.plan.json").exists()
    assert not (tmp_path / "unit-00000000.json").exists()
    run_unit_refits(units(), fit=fit, **kwargs)  # type: ignore[arg-type]
    path = tmp_path / "unit-00000000.json"
    payload = json.loads(path.read_text())
    payload["record"]["unit_id"] = "wrong"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="identities"):
        run_unit_refits(units(), fit=fit, **kwargs)  # type: ignore[arg-type]


def test_manifest_root_address_and_inputs(tmp_path: Path) -> None:
    """Retain full root addresses and refuse changed declared datasets/settings."""
    root = RandomKey(seed=1, stream="loo", index=4)
    records = run_unit_refits(
        units(),
        model=ref("m"),
        target=ref("t"),
        execution=ref("e"),
        key=root,
        fit=fit,
        score=lambda _fit, _unit, _key: 1.0,
        directory=tmp_path,
    )
    assert (tmp_path / "manifest.json").is_file()
    assert records[0].key.stream == "loo/4/refit"
    changed = (replace(units()[0], identity=ref("changed data")), *units()[1:])
    with pytest.raises(ValueError, match="provenance/settings"):
        run_unit_refits(
            changed,
            model=ref("m"),
            target=ref("t"),
            execution=ref("e"),
            key=root,
            fit=fit,
            score=lambda _fit, _unit, _key: 1.0,
            directory=tmp_path,
        )
    with pytest.raises(ValueError, match="distinct"):
        run_unit_refits(
            (units()[0], units()[0]),
            model=ref("m"),
            target=ref("t"),
            execution=ref("e"),
            key=root,
            fit=fit,
            score=lambda _fit, _unit, _key: 1.0,
            directory=tmp_path / "invalid",
        )
    with pytest.raises(ValueError, match="usable score"):
        replace(records[0], status="failed")


def test_pairing_refuses_same_names_different_data(tmp_path: Path) -> None:
    """Matching unit names cannot substitute for matching complete datasets."""
    pytest.importorskip("trade_study")
    root = RandomKey(seed=1, stream="loo")
    left = run_unit_refits(
        units(),
        model=ref("m"),
        target=ref("t"),
        execution=ref("e"),
        key=root,
        fit=fit,
        score=lambda _fit, _unit, _key: 1.0,
        directory=tmp_path / "left",
    )
    changed = (replace(units()[0], data=10.0, identity=ref("10.0")), *units()[1:])
    right = run_unit_refits(
        changed,
        model=ref("m2"),
        target=ref("t"),
        execution=ref("e"),
        key=root,
        fit=fit,
        score=lambda _fit, _unit, _key: 1.0,
        directory=tmp_path / "right",
    )
    with pytest.raises(ValueError, match="same complete dataset"):
        paired_refit_summary(left, right, key=root, minimum_difference=0)
    assert left[0].score_key.stream.endswith("/score")
    assert left[0].score_key != left[0].key
    with pytest.raises(ValueError, match="shared predictive target"):
        paired_refit_summary(
            left,
            tuple(replace(r, target=ref("other")) for r in left),
            key=root,
            minimum_difference=0,
        )
