"""Stationary covariance, missing marginalization, native graphs and simulation."""

from __future__ import annotations

import importlib
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import stats

from op_infer.observe import AR1NormalObservation, IIDObservation
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    type Native = tuple[str, Callable[[np.ndarray[Any, Any]], Any]]


@pytest.fixture(params=["numpy", "jax", "torch"])
def native(request: pytest.FixtureRequest) -> Iterator[Native]:
    """Keep precision scoped and preserve declared input dtypes on each backend."""
    name = request.param
    with ExitStack() as stack:
        if name == "jax":
            jax = pytest.importorskip("jax")
            enable = getattr(jax, "enable_x64", None)
            if enable is None:
                enable = importlib.import_module("jax.experimental").enable_x64
            stack.enter_context(enable())
            converter = jax.numpy.asarray
        elif name == "torch":
            converter = pytest.importorskip("torch").as_tensor
        else:
            converter = np.asarray
        yield name, converter


def _host(value: Any) -> np.ndarray[Any, Any]:  # noqa: ANN401 -- explicit native host transfer
    return np.asarray(
        value.detach().cpu().numpy() if hasattr(value, "detach") else value
    )


@pytest.mark.parametrize("rho", [0.65, -0.4])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_gap_marginals_and_factors_against_gaussian_conditioning(
    native: Native,
    rho: float,
    precision: Any,  # noqa: ANN401 -- NumPy dtype parameter
) -> None:
    """Full covariance conditioning independently checks every retained factor."""
    _, array = native
    latent = np.linspace(-1, 1, 20).reshape(4, 5).astype(precision)
    observed = np.linspace(0.6, -0.5, 20).reshape(4, 5).astype(precision)
    mask = np.array(
        [[1, 1, 1, 1, 1], [1, 0, 1, 0, 1], [0, 1, 1, 0, 1], [0, 0, 0, 0, 0]], dtype=bool
    )
    observed[~mask] = np.nan
    latent[~mask] = np.nan
    sensor = AR1NormalObservation(rho=rho, scale=1.3, offset=0.4, slope=-0.7)
    actual = _host(sensor.log_prob(array(latent), array(observed), mask=array(mask)))
    means = 0.4 - 0.7 * latent.astype(np.float64)
    covariance = 1.3**2 * rho ** np.abs(np.arange(5)[:, None] - np.arange(5)[None, :])
    expected = np.zeros_like(means)
    for row in range(4):
        previous: list[int] = []
        for time in np.flatnonzero(mask[row]):
            mean, variance = means[row, time], covariance[time, time]
            if previous:
                weights = covariance[time, previous] @ np.linalg.inv(
                    covariance[np.ix_(previous, previous)]
                )
                mean += weights @ (observed[row, previous] - means[row, previous])
                variance -= weights @ covariance[previous, time]
            expected[row, time] = stats.norm.logpdf(
                observed[row, time], mean, np.sqrt(variance)
            )
            previous.append(int(time))
        if previous:
            joint = stats.multivariate_normal.logpdf(
                observed[row, previous],
                mean=means[row, previous],
                cov=covariance[np.ix_(previous, previous)],
            )
            np.testing.assert_allclose(actual[row].sum(), joint, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_zero_correlation_is_the_existing_iid_law(
    native: Native, precision: type[np.float32 | np.float64]
) -> None:
    """The zero-correlation boundary reproduces scoring and addressed sampling."""
    _, array = native
    latent = array((np.arange(8, dtype=np.float64).reshape(2, 4) / 5).astype(precision))
    observed = array(np.zeros((2, 4), dtype=precision))
    ar1 = AR1NormalObservation(rho=0.0, scale=0.8, offset=1.0, slope=-0.2)
    iid = IIDObservation(family="normal", scale=0.8, offset=1.0, slope=-0.2)
    np.testing.assert_array_equal(
        _host(ar1.log_prob(latent, observed)), _host(iid.log_prob(latent, observed))
    )
    key = RandomKey(seed=72, stream="zero-correlation")
    np.testing.assert_array_equal(
        _host(ar1.sample(latent, key, sample_shape=(3,))),
        _host(iid.sample(latent, key, sample_shape=(3,))),
    )


@pytest.mark.parametrize("rho", [0.65, -0.4])
def test_simulate_then_score_stationary_gaussian(native: Native, rho: float) -> None:
    """Sample covariance and joint-score entropy match the independent Gaussian law."""
    _, array = native
    count, width, scale = 50_000, 4, 1.3
    sensor = AR1NormalObservation(rho=rho, scale=scale, offset=0.4, slope=-0.7)
    latent = array(np.linspace(-0.5, 0.5, width))
    key = RandomKey(seed=618, stream="ar1-conformance")
    draws = sensor.sample(latent, key, sample_shape=(count,))
    values = _host(draws)
    expected_mean = 0.4 - 0.7 * np.linspace(-0.5, 0.5, width)
    covariance = scale**2 * rho ** np.abs(
        np.arange(width)[:, None] - np.arange(width)[None, :]
    )
    assert np.all(np.abs(values.mean(0) - expected_mean) < 6 * scale / np.sqrt(count))
    se = np.sqrt(
        (np.diag(covariance)[:, None] * np.diag(covariance)[None, :] + covariance**2)
        / (count - 1)
    )
    assert np.all(np.abs(np.cov(values, rowvar=False) - covariance) < 6 * se)
    scores = _host(sensor.log_prob(latent, draws)).sum(-1)
    expected_score = -0.5 * (
        width * (np.log(2 * np.pi) + 1) + np.linalg.slogdet(covariance)[1]
    )
    assert abs(scores.mean() - expected_score) < 6 * np.sqrt(width / (2 * count))
    small = sensor.sample(latent, key, sample_shape=(8,))
    np.testing.assert_array_equal(
        _host(small), _host(sensor.sample(latent, key, sample_shape=(8,)))
    )


def test_native_joint_gradient_and_curvature(native: Native) -> None:
    """Derivatives match the observed covariance precision, including missing zeros."""
    name, array = native
    sensor = AR1NormalObservation(rho=-0.4, scale=0.8, offset=0.2, slope=-0.7)
    x = np.linspace(-0.4, 0.6, 5)
    y = np.array([0.2, np.nan, 0.5, np.nan, -0.1])
    mask = np.isfinite(y)
    covariance = 0.8**2 * (-0.4) ** np.abs(
        np.arange(5)[:, None] - np.arange(5)[None, :]
    )
    precision = np.linalg.inv(covariance[np.ix_(mask, mask)])
    expected_gradient = np.zeros(5)
    expected_gradient[mask] = -0.7 * precision @ (y[mask] - (0.2 - 0.7 * x[mask]))
    expected_hessian = np.zeros((5, 5))
    expected_hessian[np.ix_(mask, mask)] = -(0.7**2) * precision
    observed, selected = array(y), array(mask)

    def score(value: Any) -> Any:  # noqa: ANN401 -- native AD boundary
        return sensor.log_prob(value, observed, mask=selected).sum()

    if name == "jax":
        jax = importlib.import_module("jax")
        gradient = jax.jit(jax.grad(score))(array(x))
        hessian = jax.jit(jax.hessian(score))(array(x))
    elif name == "torch":
        torch = importlib.import_module("torch")
        value = array(x).requires_grad_()
        gradient = torch.autograd.grad(score(value), value)[0]
        hessian = torch.autograd.functional.hessian(score, value)
    else:
        step = 1e-4
        axes = np.eye(5) * step
        gradient = np.array([(score(x + d) - score(x - d)) / (2 * step) for d in axes])
        hessian = np.array(
            [
                [
                    (
                        score(x + a + b)
                        - score(x + a - b)
                        - score(x - a + b)
                        + score(x - a - b)
                    )
                    / (4 * step**2)
                    for b in axes
                ]
                for a in axes
            ]
        )
    np.testing.assert_allclose(_host(gradient), expected_gradient, atol=1e-6)
    np.testing.assert_allclose(_host(hessian), expected_hessian, atol=1e-6)


def test_invalid_time_masks_and_declared_correlation() -> None:
    """Malformed correlation/time declarations fail without flooring or compression."""
    for rho in (-1.0, 1.0, np.nan):
        with pytest.raises(ValueError, match="rho"):
            AR1NormalObservation(rho=rho)
    sensor = AR1NormalObservation(rho=0.5)
    with pytest.raises(ValueError, match="time axis"):
        sensor.sample(np.array(0.0), RandomKey(seed=1, stream="invalid"))
    with pytest.raises(ValueError, match="expand"):
        sensor.log_prob(np.zeros(1), np.zeros(5))
    with pytest.raises(ValueError, match="mask"):
        sensor.log_prob(np.zeros(5), np.zeros(5), mask=np.ones(5))
    values = np.array([0.0, np.nan, 0.2])
    assert np.isneginf(sensor.log_prob(np.zeros(3), values).sum())
    assert np.isfinite(
        sensor.log_prob(np.zeros(3), values, mask=np.isfinite(values)).sum()
    )
