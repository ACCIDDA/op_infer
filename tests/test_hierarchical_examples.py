"""Independent covariance references and native compiled-fit data/RNG controls."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import expit, ndtr
from scipy.stats import binom, multivariate_normal, norm

from op_infer.rng import RandomKey

pytest.importorskip("numpyro")
jax = pytest.importorskip("jax")


def example(name: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Load optional executable documentation with its sibling helpers available."""
    directory = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / name))


def test_reference_against_full_gaussian_block_conditioning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A separate full covariance inversion agrees with the scalar marginalized math."""
    module = example("hierarchical_inference.py", monkeypatch)
    data = np.asarray(
        [[-0.5, 0.1], [0.7, 1.0], [-0.2, 0.6], [1.1, 1.3], [-1.0, -0.7], [0.4, 0.5]]
    )
    result = module["reference_moments"](data, 1e-11)["quantities"]
    means = data.mean(axis=1)
    grid = np.linspace(-4, 2, 1601)
    log_weight, first, second = [], [], []
    for log_scale in grid:
        variance = np.exp(2 * log_scale)
        covariance = (variance + 0.5**2 / 2) * np.eye(6) + np.ones((6, 6))
        cross = np.ones((2, 6))
        cross[1, 0] += variance
        conditional_mean = cross @ np.linalg.solve(covariance, means)
        conditional_covariance = np.asarray(
            [[1.0, 1.0], [1.0, 1.0 + variance]]
        ) - cross @ np.linalg.solve(covariance, cross.T)
        log_weight.append(
            norm.logpdf(log_scale, loc=-0.7, scale=0.25)
            + multivariate_normal.logpdf(means, cov=covariance)
        )
        first.append([conditional_mean[0], log_scale, conditional_mean[1]])
        second.append(
            [
                conditional_covariance[0, 0] + conditional_mean[0] ** 2,
                log_scale**2,
                conditional_covariance[1, 1] + conditional_mean[1] ** 2,
            ]
        )
    density = np.exp(np.asarray(log_weight) - np.max(log_weight))
    z = simpson(density, x=grid)
    actual_mean = simpson(density[:, None] * np.asarray(first), x=grid, axis=0) / z
    actual_second = simpson(density[:, None] * np.asarray(second), x=grid, axis=0) / z
    for index, name in enumerate(
        ("effect_location", "effect_log_scale", "individual_0")
    ):
        assert result[name]["mean"] == pytest.approx(actual_mean[index], abs=1e-8)
        assert result[name]["variance"] == pytest.approx(
            actual_second[index] - actual_mean[index] ** 2, abs=1e-8
        )


def test_compiled_native_fit_uses_data_and_addressed_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh compiled runs replay exactly, respond to data and preserve native fits."""
    module = example("hierarchical_inference.py", monkeypatch)
    precision = getattr(jax, "enable_x64", None)
    if precision is None:
        precision = jax.experimental.enable_x64
    with precision():
        estimator = module["Estimator"](
            tmp_path, module["reference"]("native-fit-test", "test")
        )
        key = module["jax_key"](RandomKey(seed=92, stream="native-data-control"))
        zero = np.zeros((6, 2))
        shifted = np.full((6, 2), 1.5)
        first, stats = estimator.fit(key, zero)
        replay, replay_stats = estimator.fit(key, zero)
        changed, _ = estimator.fit(key, shifted)
        other, _ = estimator.fit(
            module["jax_key"](RandomKey(seed=92, stream="other")), zero
        )
        for name in first:
            np.testing.assert_array_equal(first[name], replay[name])
        for name in stats:
            np.testing.assert_array_equal(stats[name], replay_stats[name])
        assert not np.array_equal(first["effect_location"], other["effect_location"])
        assert (
            np.asarray(changed["effect_location"]).mean()
            - np.asarray(first["effect_location"]).mean()
            > 1
        )
        # A separately executed native, unwrapped run retains the same target.
        native, _ = estimator.native_fit(key, shifted)
        reference = module["reference_moments"](shifted, 1e-11)["quantities"][
            "effect_location"
        ]
        assert np.asarray(native["effect_location"]).mean() == pytest.approx(
            reference["mean"], abs=0.1
        )
        assert np.asarray(changed["effect_location"]).mean() == pytest.approx(
            reference["mean"], abs=0.1
        )


def test_survey_native_joint_density_matches_independent_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native binomial population likelihood scores a separate analytic CDF."""
    module = example("survey_identification.py", monkeypatch)
    from numpyro.infer.util import log_density  # noqa: PLC0415 -- optional native boundary

    precision = getattr(jax, "enable_x64", None)
    if precision is None:
        precision = jax.experimental.enable_x64
    with precision():
        times = np.asarray([4.0, 12.0])
        sizes = np.asarray([1000, 1000])
        observed = np.asarray([550, 150])
        theta = {"attack_logit": 0.6, "waning_location": -1.2}
        actual, _ = log_density(module["model"], (times, sizes, observed), {}, theta)
        probability = expit(0.6) * ndtr((np.log(np.log(10.0) / times) + 1.2) / 0.6)
        expected = (
            norm.logpdf(0.6, scale=1.5)
            + norm.logpdf(-1.2, loc=-1.2, scale=0.8)
            + binom.logpmf(observed, sizes, probability).sum()
        )
        assert float(actual) == pytest.approx(expected, abs=1e-9)
        grid = module["grid_reference"](times, observed, 101)
        json.dumps({"ridge": grid["correlation"] >= 0.7})

        def function(value: Any) -> Any:  # noqa: ANN401 -- native AD boundary
            """Evaluate the native joint density at two parameter coordinates."""
            return log_density(
                module["model"],
                (times, sizes, observed),
                {},
                {"attack_logit": value[0], "waning_location": value[1]},
            )[0]

        gradient = np.asarray(jax.grad(function)(np.asarray([0.6, -1.2])))
        step = 1e-5
        differences = []
        for index in range(2):
            plus = np.asarray([0.6, -1.2])
            minus = plus.copy()
            plus[index] += step
            minus[index] -= step
            differences.append(
                (float(function(plus)) - float(function(minus))) / (2 * step)
            )
        np.testing.assert_allclose(gradient, differences, rtol=1e-6, atol=1e-5)


def test_correlated_example_matches_the_integrated_posterior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NUTS agrees with a grid posterior after integrating out every individual.

    Averages of the repeats are bivariate Normal given locations, scales and the
    correlation; the Normal locations also integrate analytically.
    """
    module = example("correlated_effects.py", monkeypatch)
    size, rho = 8, -0.6
    declaration = module["hierarchy"](size)
    individual = np.random.default_rng(20261231).standard_normal((size, 2))
    truth = {
        "host_growth_location": 0.4,
        "host_clearance_location": -0.8,
        "host_growth_log_scale": -0.5,
        "host_clearance_log_scale": -0.2,
        "host_partial_growth_clearance": (rho + 1) / 2,
    }
    for row in range(size):
        truth[f"host_growth_z_{row}"] = individual[row, 0]
        truth[f"host_clearance_z_{row}"] = individual[row, 1]
    values = {name: np.asarray(value) for name, value in truth.items()}
    observed = module["simulate"](declaration, values, RandomKey(seed=3, stream="data"))
    precision = getattr(jax, "enable_x64", None)
    if precision is None:
        precision = jax.experimental.enable_x64
    with precision():
        fit = module["Estimator"](declaration)(
            observed, RandomKey(seed=4, stream="fit")
        )
    assert fit.adequate, fit.diagnostics

    means = observed.mean(axis=-1)
    center = means.mean(axis=0)
    scatter = (means - center).T @ (means - center)
    noise = module["NOISE"] ** 2 / module["REPEATS"]
    scales = np.linspace(-2.0, 1.0, 71)
    correlations = np.linspace(-1.0, 1.0, 143)[1:-1]
    first, second, r = np.meshgrid(scales, scales, correlations, indexing="ij")
    a = np.exp(2 * first) + noise
    b = np.exp(2 * second) + noise
    c = r * np.exp(first + second)
    p, q, o = 1 + a / size, 1 + b / size, c / size
    logs = (
        -(size - 1) / 2 * np.log(a * b - c**2)
        - (b * scatter[0, 0] + a * scatter[1, 1] - 2 * c * scatter[0, 1])
        / (2 * (a * b - c**2))
        - np.log(p * q - o**2) / 2
        - (q * center[0] ** 2 + p * center[1] ** 2 - 2 * o * center.prod())
        / (2 * (p * q - o**2))
        - ((first + 0.5) ** 2 + (second + 0.5) ** 2) / (2 * 0.3**2)
        + np.log1p(-(r**2))
    )
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    for name, grid, mass in (
        ("growth_log_scale", scales, weights.sum(axis=(1, 2))),
        ("correlation", correlations, weights.sum(axis=(0, 1))),
    ):
        mean = grid @ mass
        sd = np.sqrt((grid - mean) ** 2 @ mass)
        draws = fit.draws[name]
        assert abs(draws.mean() - mean) < 4 * sd / np.sqrt(fit.effective_sample_size)
        assert draws.std() == pytest.approx(sd, rel=0.15)
