"""Actual checked-forward density/effect boundaries without fitting or adaptation."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
pytest.importorskip("op_system")
pytest.importorskip("op_engine.stage_diagnostics")


@pytest.fixture
def smoke(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the optional composition without changing library import paths."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("synthetic_ode_smoke")


def test_both_drain_failures_are_retained(
    smoke: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed leaf wait must not hide a separate asynchronous callback failure."""
    calls = []

    def leaf(_value: object) -> None:
        calls.append("leaf")
        msg = "original leaf failure"
        raise RuntimeError(msg)

    def effects() -> None:
        calls.append("effect")
        msg = "secondary effect failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(
        smoke,
        "_effect_api",
        SimpleNamespace(block_until_ready=leaf, effects_barrier=effects),
    )
    with pytest.raises(ExceptionGroup) as caught:
        smoke.synchronize(None)
    assert calls == ["leaf", "effect"]
    assert [str(error) for error in caught.value.exceptions] == [
        "original leaf failure",
        "secondary effect failure",
    ]


def test_actual_valid_guard_preserves_density_and_all_gradients(
    smoke: ModuleType, tmp_path: Path
) -> None:
    """Ordered metadata effects change no valid seven-coordinate native gradient."""
    composition = importlib.import_module("synthetic_ode")
    jnp = importlib.import_module("jax.numpy")
    cohort = composition.manufactured_cohort(0.75)
    with composition.x64_context():
        problem = composition.make_problem(cohort, kappa=0.75)
        point = jnp.asarray(composition.PLAN["points"][0])
        guard = smoke.ProposalGuard(tmp_path)
        pure = jax.value_and_grad(
            lambda theta: smoke.checked_likelihood(problem, theta, None)
        )
        guarded = jax.value_and_grad(
            lambda theta: smoke.checked_likelihood(problem, theta, guard)
        )
        expected = pure(point)
        for evaluate, reference_evaluate in (
            (guarded, pure),
            (jax.jit(guarded), jax.jit(pure)),
        ):
            actual = evaluate(point)
            reference_values = reference_evaluate(point)
            smoke.synchronize((actual, reference_values))
            for value, reference in zip(actual, reference_values, strict=True):
                np.testing.assert_array_equal(np.asarray(value), np.asarray(reference))
        original = jax.value_and_grad(problem.log_likelihood)(point)
        for value, reference in zip(expected, original, strict=True):
            np.testing.assert_allclose(
                np.asarray(value), np.asarray(reference), atol=2e-12, rtol=2e-12
            )
        assert not (tmp_path / "numerical-failure.json").exists()
