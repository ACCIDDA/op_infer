"""Correlated effects against independent densities, moments and native sites."""

from __future__ import annotations

import importlib
from contextlib import ExitStack
from typing import Any

import numpy as np
import pytest
from scipy import integrate, special, stats

from op_infer.hierarchy import CorrelatedEffect, CorrelatedNormalHierarchy
from op_infer.priors import Normal
from op_infer.rng import RandomKey


def _declaration(
    count: int = 3, *, size: int = 4, concentration: float = 1.7, last: str = "normal"
) -> CorrelatedNormalHierarchy:
    names = ("growth", "clearance", "initial", "delay")[:count]
    return CorrelatedNormalHierarchy.model_validate(
        {
            "name": "host",
            "size": size,
            "concentration": concentration,
            "effects": tuple(
                CorrelatedEffect.model_validate(
                    {
                        "name": name,
                        "location": Normal(loc=0.3 * i, scale=0.8),
                        "log_scale": Normal(loc=-0.5, scale=0.4),
                        "family": last if i == count - 1 else "normal",
                    }
                )
                for i, name in enumerate(names)
            ),
        }
    )


def _draws(
    declaration: CorrelatedNormalHierarchy, count: int, stream: str
) -> dict[str, Any]:
    key = RandomKey(seed=146, stream=stream)
    return dict(declaration.latent_prior.sample(key, sample_shape=(count,)))


def _native(stack: ExitStack, backend: str, samples: dict[str, Any]) -> dict[str, Any]:
    if backend == "jax":
        jax = pytest.importorskip("jax")
        enable = getattr(jax, "enable_x64", None)
        if enable is None:
            enable = importlib.import_module("jax.experimental").enable_x64
        stack.enter_context(enable())
        return {k: jax.numpy.asarray(v) for k, v in samples.items()}
    if backend == "torch":
        torch = pytest.importorskip("torch")
        return {k: torch.as_tensor(v, dtype=torch.float64) for k, v in samples.items()}
    return samples


def _lkj_log_density(correlation: np.ndarray[Any, Any], concentration: float) -> float:
    """Evaluate the published LKJ density over correlation matrices.

    Returns:
        Log-density with the normalizing constant of LKJ (2009), equation 16.
    """
    count = len(correlation)
    log_constant = 0.0
    for k in range(1, count):
        shape = concentration + (count - k - 1) / 2
        log_constant += (2 * concentration - 2 + count - k) * (count - k) * np.log(2.0)
        log_constant += (count - k) * special.betaln(shape, shape)
    return float((concentration - 1) * np.linalg.slogdet(correlation)[1] - log_constant)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("last", ["normal", "lognormal"])
@pytest.mark.parametrize("count", [2, 3, 4])
def test_latent_density_equals_physical_density_and_jacobian(
    backend: str, last: str, count: int
) -> None:
    """MVN effects and a published LKJ density reproduce the latent density.

    The Jacobian from latent to physical coordinates is computed numerically, so
    this does not assume the partial-correlation construction is right.
    """
    declaration = _declaration(count, last=last, size=2)
    samples = _draws(declaration, 3, "density")
    names = declaration.latent_prior.parameter_names
    pairs = np.tril_indices(count, -1)

    def physical(vector: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        coordinates = dict(zip(names, vector, strict=True))
        factor = np.asarray(declaration.correlation_cholesky(coordinates))
        effects = np.asarray(declaration.decode(coordinates))
        return np.concatenate(
            (vector[: 2 * count], (factor @ factor.T)[pairs], effects.ravel())
        )

    with ExitStack() as stack:
        native = _native(stack, backend, samples)
        actual = np.asarray(declaration.latent_prior.log_prob(native))
        decoded = np.asarray(declaration.decode(native))
        factors = np.asarray(declaration.correlation_cholesky(native))
    assert decoded.shape == (3, 2, count)
    step = 1e-6
    for draw in range(3):
        vector = np.asarray([samples[name][draw] for name in names])
        jacobian = np.stack(
            [
                (physical(vector + step * unit) - physical(vector - step * unit))
                / (2 * step)
                for unit in np.eye(len(vector))
            ],
            axis=1,
        )
        location, log_scale = vector[:count], vector[count : 2 * count]
        correlation = factors[draw] @ factors[draw].T
        np.testing.assert_allclose(np.diag(correlation), 1.0, rtol=1e-14)
        covariance = correlation * np.outer(np.exp(log_scale), np.exp(log_scale))
        effects = decoded[draw].copy()
        expected = _lkj_log_density(correlation, 1.7)
        if last == "lognormal":
            expected -= np.log(effects[:, -1]).sum()
            effects[:, -1] = np.log(effects[:, -1])
        expected += stats.multivariate_normal.logpdf(
            effects, location, covariance
        ).sum()
        expected += stats.norm.logpdf(location, 0.3 * np.arange(count), 0.8).sum()
        expected += stats.norm.logpdf(log_scale, -0.5, 0.4).sum()
        expected += np.linalg.slogdet(jacobian)[1]
        assert actual[draw] == pytest.approx(expected, abs=1e-6)


def test_reference_lkj_density_is_normalized() -> None:
    """The density used as a reference integrates to one for two effects."""
    total, _ = integrate.quad(
        lambda rho: np.exp(_lkj_log_density(np.asarray([[1.0, rho], [rho, 1.0]]), 1.7)),
        -1.0,
        1.0,
    )
    assert total == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("concentration", [0.7, 3.0])
def test_every_correlation_has_the_same_lkj_marginal(concentration: float) -> None:
    """Under LKJ, each ``(rho + 1) / 2`` is Beta with a known shape."""
    declaration = _declaration(4, size=1, concentration=concentration)
    draws = _draws(declaration, 20_000, "marginal")
    factor = np.asarray(declaration.correlation_cholesky(draws))
    correlation = factor @ np.swapaxes(factor, -1, -2)
    shape = concentration + 1.0
    for row, column in zip(*np.tril_indices(4, -1), strict=True):
        test = stats.kstest(
            (correlation[:, row, column] + 1) / 2, stats.beta(shape, shape).cdf
        )
        assert test.pvalue > 1e-4


def test_noncentred_sampling_recovers_the_conditional_covariance() -> None:
    """Individuals drawn at fixed population values have the declared moments."""
    declaration = _declaration(3, size=1)
    draws = _draws(declaration, 200_000, "covariance")
    fixed = _draws(declaration, 1, "population")
    for name in draws:
        if "_z_" not in name:
            draws[name] = np.full_like(draws[name], fixed[name][0])
    effects = np.asarray(declaration.decode(draws))[:, 0]
    factor = np.asarray(declaration.correlation_cholesky(fixed))[0]
    names = declaration.latent_prior.parameter_names
    location = np.asarray([fixed[name][0] for name in names[:3]])
    scale = np.exp([fixed[name][0] for name in names[3:6]])
    np.testing.assert_allclose(effects.mean(axis=0), location, atol=0.02)
    np.testing.assert_allclose(np.corrcoef(effects.T), factor @ factor.T, atol=0.01)
    np.testing.assert_allclose(effects.std(axis=0), scale, rtol=0.01)


def test_native_sites_and_gradients_match() -> None:
    """NumPyro scores the same density, and JAX and Torch agree on derivatives."""
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpyro")
    declaration = _declaration(last="lognormal")
    samples = {k: v[0] for k, v in _draws(declaration, 1, "gradient").items()}
    names = declaration.latent_prior.parameter_names
    with ExitStack() as stack:
        native = _native(stack, "jax", samples)
        sites = declaration.latent_prior.numpyro_sites()
        scored = sum(sites[name].log_prob(native[name]) for name in names)
        np.testing.assert_allclose(
            scored, declaration.latent_prior.log_prob(samples), rtol=1e-12
        )
        jax_gradient = jax.jit(
            jax.grad(lambda values: declaration.decode(values).sum())
        )(native)
    leaves = {
        name: torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for name, value in samples.items()
    }
    declaration.decode(leaves).sum().backward()
    for name in names:
        gradient = leaves[name].grad
        assert gradient is not None
        np.testing.assert_allclose(jax_gradient[name], gradient.numpy(), rtol=1e-10)


def test_identity_and_rejections() -> None:
    """Settings change the identity; ambiguous declarations and inputs fail."""
    declaration = _declaration()
    assert declaration.reference != _declaration(concentration=1.0).reference
    assert declaration.reference != _declaration(last="lognormal").reference
    effect = declaration.effects[0]
    for effects, message in (
        ((effect,), "at least 2"),
        ((effect, effect), "unique"),
    ):
        with pytest.raises(ValueError, match=message):
            CorrelatedNormalHierarchy(name="host", size=2, effects=effects)
    renamed = (
        effect.model_copy(update={"name": "a"}),
        effect.model_copy(update={"name": "b_c"}),
        effect.model_copy(update={"name": "a_b"}),
        effect.model_copy(update={"name": "c"}),
    )
    with pytest.raises(ValueError, match="duplicate latent sites"):
        CorrelatedNormalHierarchy(name="host", size=2, effects=renamed)
    with pytest.raises(ValueError, match="greater than 0"):
        _declaration(concentration=0.0)
    values = {k: v[0] for k, v in _draws(declaration, 1, "reject").items()}
    missing = {k: v for k, v in values.items() if k != "host_growth_z_0"}
    with pytest.raises(ValueError, match="exactly"):
        declaration.decode(missing)
    with pytest.raises(ValueError, match="batch shapes"):
        declaration.decode({**values, "host_growth_z_0": np.ones(2)})
    with pytest.raises(TypeError, match="floating"):
        declaration.decode({**values, "host_growth_z_0": np.asarray(1)})
