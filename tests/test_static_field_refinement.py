"""Independent physical-field, score and immutable refinement controls."""

from __future__ import annotations

import importlib
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from op_infer.posterior import Provenance

pytest.importorskip("jax")
pytest.importorskip("op_system")
pytest.importorskip("op_engine")


def test_static_field_prior_measure_and_observation_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Numerical meshes change while the continuous prior and design remain fixed."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    module = runpy.run_path(str(examples / "static_field_refinement.py"))
    _, coarse = module["problem"](0)
    _, fine = module["problem"](1)
    assert coarse.numerical is not None
    assert fine.numerical is not None
    assert coarse.prior == fine.prior
    assert coarse.design == fine.design
    assert coarse.target.intended == fine.target.intended
    assert coarse.numerical.field_prior == fine.numerical.field_prior
    assert coarse.numerical.geometry == fine.numerical.geometry == "frozen"
    assert coarse.structural_model != fine.structural_model
    assert coarse.numerical.spatial_mesh != fine.numerical.spatial_mesh
    assert coarse.numerical.observation != fine.numerical.observation
    assert coarse.target.evaluated != fine.target.evaluated
    kinds = {component.kind: component for component in fine.numerical.errors}
    assert kinds["space_quadrature"].status == "specified"
    assert kinds["time"].status == "specified"
    assert kinds["sampler"].status == "not_applicable"
    with pytest.raises(ValueError, match="Provenance mismatch"):
        Provenance.load_json(coarse.model_dump_json(), expected=fine)


def test_field_outputs_and_analytic_score_use_same_physical_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled observations match discrete quadrature; analytic score is manual."""
    jax = importlib.import_module("jax")
    jnp = importlib.import_module("jax.numpy")
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    module = runpy.run_path(str(examples / "static_field_refinement.py"))
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = importlib.import_module("jax.experimental").enable_x64
    with enable():
        parameters = jnp.asarray([1.2, 0.6])
        times = np.array([0.0, 0.5, 1.0])
        exact = 1.2 * np.exp(-0.6 * times)[:, None] * np.array([4 / 3, 1.0625])
        residual = (module["DATA"] - exact) / 0.2**2
        expected_score = np.array(
            [
                np.sum(residual * exact / 1.2),
                np.sum(residual * -times[:, None] * exact),
            ]
        )
        actual = jax.grad(
            lambda p: (
                module["SENSOR"]
                .log_prob(module["analytic"](p), jnp.asarray(module["DATA"]))
                .sum()
            )
        )(parameters)
        np.testing.assert_allclose(actual, expected_score, atol=1e-12)
        outputs, _ = module["evaluate"](1, parameters)
        nodes = np.array([0.0, 0.125, 0.25, 0.625, 1.0])
        integral = trapezoid(1 + nodes**2, nodes)
        expected = 1.2 * np.exp(-0.6 * times)[:, None] * np.array([integral, 1.0625])
        np.testing.assert_allclose(outputs, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_errors_cannot_pass_successive_ratio_gate(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    """Infinite comparisons never admit a nonfinite numerical qualification."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    module = runpy.run_path(str(examples / "static_field_refinement.py"))
    rows = [
        {"finite": True, "log_likelihood_error": value, "gradient_error": value}
    ] * 3
    assert not module["_refinement_passed"](rows, refused=True, limit=0.3)
    missing_rows = [
        {"finite": False, "log_likelihood_error": None, "gradient_error": None}
    ] * 3
    assert not module["_refinement_passed"](missing_rows, refused=True, limit=0.3)
