"""Independent density, differentiation and population-observable references."""

import importlib
from contextlib import ExitStack
from typing import Any

import numpy as np
import pytest
from scipy import stats

from op_infer.hierarchy import NormalHierarchy, population_indicator_mean
from op_infer.posterior import ArtifactReference
from op_infer.priors import Normal
from op_infer.rng import RandomKey


def _declaration(family: str = "normal") -> NormalHierarchy:
    return NormalHierarchy.model_validate(
        {
            "name": "waning",
            "size": 3,
            "location": Normal(),
            "log_scale": Normal(loc=-1.0, scale=0.5),
            "family": family,
        }
    )


@pytest.mark.parametrize("family", ["normal", "lognormal"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_noncentred_density_and_decode(family: str, backend: str) -> None:
    """Physical conditional density plus Jacobian equals latent density."""
    declaration = _declaration(family)
    samples = declaration.latent_prior.sample(
        RandomKey(seed=51, stream="hierarchy-test"), sample_shape=(4,)
    )
    with ExitStack() as stack:
        native: dict[str, Any] = samples
        if backend == "jax":
            jax = pytest.importorskip("jax")
            enable_x64 = getattr(jax, "enable_x64", None)
            if enable_x64 is None:
                enable_x64 = importlib.import_module("jax.experimental").enable_x64
            stack.enter_context(enable_x64())
            native = {k: jax.numpy.asarray(v) for k, v in samples.items()}
        elif backend == "torch":
            torch = pytest.importorskip("torch")
            native = {
                k: torch.as_tensor(v, dtype=torch.float64) for k, v in samples.items()
            }
        effects = np.asarray(declaration.decode(native))
        mu, log_scale = samples["waning_location"], samples["waning_log_scale"]
        scale = np.exp(log_scale)
        conditional = (
            stats.norm.logpdf(effects, mu[:, None], scale[:, None])
            if family == "normal"
            else stats.lognorm.logpdf(
                effects, scale[:, None], scale=np.exp(mu[:, None])
            )
        ).sum(axis=1)
        jacobian = 3 * log_scale
        if family == "lognormal":
            jacobian += np.log(effects).sum(axis=1)
        expected = conditional + jacobian + stats.norm.logpdf(mu)
        expected += stats.norm.logpdf(log_scale, loc=-1.0, scale=0.5)
        np.testing.assert_allclose(
            declaration.latent_prior.log_prob(native), expected, atol=1e-12
        )


def test_native_lowerings_and_gradients() -> None:
    """Both adapters receive one latent prior and preserve native decoding graphs."""
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    declaration = _declaration()
    values = declaration.latent_prior.sample(
        RandomKey(seed=82, stream="hierarchy-test")
    )
    expected = declaration.latent_prior.log_prob(values)
    sites = declaration.latent_prior.numpyro_sites()
    actual = sum(sites[k].log_prob(jax.numpy.asarray(v)) for k, v in values.items())
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    vector = declaration.latent_prior.torch_normal_vector(dtype=torch.float64)
    x = torch.tensor(
        np.stack(list(values.values())), dtype=torch.float64, requires_grad=True
    )
    np.testing.assert_allclose(vector.log_prob(x).detach(), expected)
    decoded = declaration.decode(
        dict(zip(declaration.latent_prior.parameter_names, x, strict=True))
    )
    decoded.sum().backward()
    log_scale_derivative = np.exp(values["waning_log_scale"]) * sum(
        values[f"waning_z_{i}"] for i in range(3)
    )
    jax_gradient = jax.jit(
        jax.grad(
            lambda v: jax.numpy.sum(
                declaration.decode(
                    dict(zip(declaration.latent_prior.parameter_names, v, strict=True))
                )
            )
        )
    )(jax.numpy.asarray(np.stack(list(values.values()))))
    expected_gradient = np.r_[
        3.0, log_scale_derivative, np.full(3, np.exp(values["waning_log_scale"]))
    ]
    np.testing.assert_allclose(jax_gradient, expected_gradient, rtol=1e-6)
    assert x.grad is not None
    np.testing.assert_allclose(x.grad.numpy(), expected_gradient, rtol=1e-12)
    assert float(x.grad[0]) == 3.0
    np.testing.assert_allclose(
        x.grad[2:].numpy(), np.full(3, np.exp(values["waning_log_scale"]))
    )


def test_population_lognormal_waning_reference() -> None:
    """Survival above a titer cutoff agrees with a log-normal waning-rate CDF."""
    rng = np.random.default_rng(926)
    rates = rng.lognormal(mean=-1.0, sigma=0.7, size=100_000)
    time, initial, cutoff = 2.0, 8.0, 2.0
    indicators = initial * np.exp(-rates * time) > cutoff
    reference = ArtifactReference.from_bytes(rates.tobytes(), kind="synthetic-rates")
    observable = ArtifactReference.from_bytes(b"8*exp(-rate*2)>2", kind="observable")
    estimate = population_indicator_mean(
        indicators, draws=reference, observable=observable
    )
    exact = stats.lognorm.cdf(
        np.log(initial / cutoff) / time, s=0.7, scale=np.exp(-1.0)
    )
    assert abs(estimate.estimate - exact) <= 4 * estimate.mcse
    assert estimate.error.kind == "monte_carlo"
    assert estimate.count == len(rates)
    assert estimate.error.evidence is not None
    for invalid in (np.array([0.0, np.nan]), np.array([0.0, 0.5]), np.zeros((2, 2))):
        with pytest.raises(ValueError, match="binary"):
            population_indicator_mean(invalid, draws=reference, observable=observable)


def test_declaration_identity_and_shape_rejection() -> None:
    """Physical transforms affect identity; ambiguous coordinate batches fail."""
    declaration = _declaration()
    assert declaration.reference != _declaration("lognormal").reference
    values = declaration.latent_prior.sample(
        RandomKey(seed=83, stream="hierarchy-test")
    )
    values["waning_z_0"] = np.ones(2)
    with pytest.raises(ValueError, match="batch shapes"):
        declaration.decode(values)
