"""Independent equation/derivative and cohort-reporting controls for issue #147."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.special import expit

from op_infer.observe import CensoredNormalObservation
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
pytest.importorskip("op_system")
pytest.importorskip("op_engine.stage_diagnostics")


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the complete optional example without modifying package import paths."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("synthetic_ode")


@pytest.mark.parametrize("kappa", [0.0, 0.75])
def test_reference_equation_and_seven_site_derivatives(
    example: ModuleType, kappa: float
) -> None:
    """Scalar equations and finite differences check all root sensitivities."""
    ref = importlib.import_module("synthetic_ode_reference").evaluate_reference
    theta = np.asarray(example.PLAN["points"][0])
    times = np.asarray([[0.0, 0.5, 2.0]] * 4)
    result = ref(theta, times, kappa=kappa)
    rates = np.exp(theta[0] + np.exp(theta[1]) * theta[2:6])
    elapsed = times - (-0.4 + 0.3 * expit(theta[6]))
    np.testing.assert_allclose(
        result.log_x + kappa * result.x, kappa - rates[:, None] * elapsed, atol=2e-13
    )
    if kappa == 0:
        np.testing.assert_allclose(
            result.x, np.exp(-rates[:, None] * elapsed), atol=2e-15
        )
    for index in range(7):
        shift = np.zeros(7)
        shift[index] = 1e-5
        difference = (
            ref(theta + shift, times, kappa=kappa).x
            - ref(theta - shift, times, kappa=kappa).x
        ) / 2e-5
        np.testing.assert_allclose(
            difference, result.x_gradient[..., index], atol=2e-10
        )
        if index in range(2, 6):
            other = [unit for unit in range(4) if unit != index - 2]
            np.testing.assert_array_equal(result.x_gradient[other, :, index], 0)


@pytest.mark.parametrize("kappa", [0.0, 0.75])
def test_fixed_ragged_design_reports_and_duplicate_terms(
    example: ModuleType, kappa: float
) -> None:
    """Keep omissions masked, repeated readings distinct and censor atoms present."""
    exact = example.manufactured_cohort(kappa, censored=False)
    mixed = example.manufactured_cohort(kappa)
    assert sum(mask.sum() for mask in exact.masks.values()) == 30
    assert np.count_nonzero(exact.times["log_x"][1] == 0.5) == 2
    assert all(
        np.all(data["status"][exact.masks[name]] == 0)
        for name, data in exact.cell_data.items()
    )
    selected_status = np.concatenate(
        [data["status"][mixed.masks[name]] for name, data in mixed.cell_data.items()]
    )
    assert set(selected_status) == {-1, 0}
    for name in example.CHANNELS:
        np.testing.assert_array_equal(exact.masks[name], mixed.masks[name])
        mask = mixed.masks[name]
        limit = example.PLAN["observations"][name]["lower_limit"]
        values, status = CensoredNormalObservation.censor(
            exact.values[name][mask],
            lower_limit=np.full(mask.sum(), limit),
            upper_limit=np.full(mask.sum(), np.inf),
        )
        np.testing.assert_array_equal(values, mixed.values[name][mask])
        np.testing.assert_array_equal(status, mixed.cell_data[name]["status"][mask])


def test_censor_threshold_equality_and_explicit_atom() -> None:
    """Equal reported numbers have different density/atom semantics through status."""
    law = CensoredNormalObservation(scale=0.07)
    limit = -0.8
    reported, status = law.censor(
        np.asarray([limit - 1, limit, limit + 1]), lower_limit=np.full(3, limit)
    )
    np.testing.assert_array_equal(status, [-1, 0, 0])
    assert reported[0] == reported[1] == limit
    scored = law.log_prob(
        np.full(3, limit),
        reported,
        status=status,
        lower_limit=np.full(3, limit),
        upper_limit=np.full(3, np.inf),
    )
    assert scored[0] == pytest.approx(np.log(0.5))
    assert scored[1] == pytest.approx(-np.log(0.07 * np.sqrt(2 * np.pi)))


@pytest.mark.parametrize("kappa", [0.0, 0.75])
def test_compiled_likelihood_gradient_and_all_flags(
    example: ModuleType, kappa: float
) -> None:
    """Compare production likelihoods and gradients with independent references."""
    helper = importlib.import_module("qualify_synthetic_ode")
    theta = np.asarray(example.PLAN["points"][0])
    with example.x64_context():
        for censored in (False, True):
            cohort = example.manufactured_cohort(kappa, censored=censored)
            problem = example.make_problem(cohort, kappa=kappa)
            values, flags = jax.jit(problem.evaluate)(theta)
            value, gradient = jax.jit(jax.value_and_grad(problem.log_likelihood))(theta)
            expected, slope = helper._reference(theta, cohort, kappa)  # noqa: SLF001 -- independent example reference
            assert np.asarray(flags).all()
            assert values.dtype == gradient.dtype == np.float64
            assert float(value) == pytest.approx(expected, abs=1e-4)
            assert helper.scaled_error(np.asarray(gradient), slope) <= 2e-4
            np.testing.assert_allclose(
                np.asarray(values)[..., :2].sum(axis=-1), 1, atol=2e-12
            )


def test_named_unit_permutation_and_ignored_padding(example: ModuleType) -> None:
    """Route complete rows by unit identity and ignore padded reports."""
    with example.x64_context():
        cohort = example.manufactured_cohort(0.75)
        permuted = example.manufactured_cohort(0.75, units=("u2", "u0", "u3", "u1"))
        changed_values = {
            name: np.where(cohort.masks[name], values, 1e30)
            for name, values in cohort.values.items()
        }
        changed = replace(cohort, values=changed_values)
        theta = np.asarray(example.PLAN["points"][0])
        results = []
        for data in (cohort, permuted, changed):
            problem = example.make_problem(data, kappa=0.75)
            results.append(jax.jit(jax.value_and_grad(problem.log_likelihood))(theta))
        for value, slope in results[1:]:
            np.testing.assert_allclose(value, results[0][0], atol=1e-10)
            np.testing.assert_allclose(slope, results[0][1], atol=1e-9)


@pytest.mark.parametrize("kappa", [-1.0, float("nan"), float("inf")])
def test_invalid_domain_is_refused_before_execution(
    example: ModuleType, kappa: float
) -> None:
    """Refuse known constants outside the positive-root contract."""
    with pytest.raises(ValueError, match="kappa"):
        example.make_problem(example.manufactured_cohort(0.75), kappa=kappa)


def test_numerical_invalidity_remains_explicit_flags(example: ModuleType) -> None:
    """A deliberately huge rate fails explicit checked-forward flags."""
    with example.x64_context():
        problem = example.make_problem(example.manufactured_cohort(0.75), kappa=0.75)
        theta = np.asarray(example.PLAN["points"][0])
        theta[0] = np.log(1000.0)
        _values, flags = jax.jit(problem.evaluate)(theta)
        assert not np.asarray(flags).all()


def test_simulated_reports_have_own_statuses_and_addressed_noise(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reporting uses fresh sampled readings, with distinct unit/channel addresses."""
    addresses = []

    def sample(
        self: CensoredNormalObservation, latent: NDArray[np.float64], key: RandomKey
    ) -> NDArray[np.float64]:
        del self
        addresses.append(key)
        limit = -0.8 if ".log_x." in key.stream else 0.12
        return limit + np.where(np.arange(len(latent)) % 2 == 0, -0.01, 0.01)

    monkeypatch.setattr(CensoredNormalObservation, "sample", sample)
    with example.x64_context():
        observed = example.manufactured_cohort(0.75)
        problem = example.make_problem(observed, kappa=0.75)
        theta = np.asarray(example.PLAN["points"][0])
        key = RandomKey(seed=147, stream="simulation-only", index=11)
        generated = example.simulate_reported_cohort(problem, theta, key)
        assert len(addresses) == len(set(addresses)) == 8
        for channel in example.CHANNELS:
            for row in range(4):
                mask = generated.masks[channel][row]
                np.testing.assert_array_equal(
                    generated.cell_data[channel]["status"][row, mask],
                    np.where(np.arange(mask.sum()) % 2 == 0, -1, 0),
                )
        assert generated.reference != observed.reference


def test_nonfinite_equation_control_is_retained_and_fails(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A manufactured NaN cannot disappear through maximum accumulation."""
    helper = importlib.import_module("qualify_synthetic_ode")
    compiled = SimpleNamespace(
        bind=lambda _params: lambda _t, _state: np.full(2, np.nan),
        observables={
            name: SimpleNamespace(eval_fn=lambda _t, _state, **_params: np.nan)
            for name in example.OUTPUTS
        },
    )
    monkeypatch.setattr(helper, "compile_spec", lambda _spec: compiled)
    path = tmp_path / "failed-equations.npz"
    error = helper.equation_controls(0.75, np.asarray(example.PLAN["points"]), path)
    assert error == np.inf
    with np.load(path, allow_pickle=False) as saved:
        assert np.isnan(saved["actual"]).all()
        assert np.isfinite(saved["expected"]).all()


def test_unexpected_ladder_failure_has_traceback_and_no_success(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed command keeps its full planned denominator and refuses overwrite."""
    del example
    helper = importlib.import_module("qualify_synthetic_ode")

    def fail(_directory: Path) -> None:
        msg = "manufactured failure before the numerical ladder"
        raise RuntimeError(msg)

    monkeypatch.setattr(helper, "_run", fail)
    directory = tmp_path / "attempt"
    with pytest.raises(RuntimeError, match="manufactured failure"):
        helper.qualify(directory)
    record = json.loads((directory / "failed.json").read_text())
    assert record["status"] == "failed"
    assert record["planned_latent_cases"] == 64
    assert "RuntimeError: manufactured failure" in record["traceback"]
    assert not (directory / "result.json").exists()
    with pytest.raises(FileExistsError):
        helper.qualify(directory)
