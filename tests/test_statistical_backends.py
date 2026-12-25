"""Required optional CPU distribution conformance, JIT, gradients and RNG replay."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import integrate, stats

from op_infer.adapters.rng import jax_key
from op_infer.forward import CallableForward
from op_infer.observe import (
    BinnedNormalObservation,
    CensoredNormalObservation,
    IIDObservation,
)
from op_infer.priors import (
    Beta,
    Gamma,
    JointPrior,
    LogNormal,
    Normal,
    PriorParameter,
    Uniform,
)
from op_infer.rng import RandomKey
from op_infer.simulation import ObservationChannel, StatisticalModel
from tests.test_observe import CENSORED_GRID, censored_reference
from tests.test_simulation import make_model


@pytest.fixture(params=["jax", "torch"])
def native(request: pytest.FixtureRequest) -> Any:  # noqa: ANN401
    """Use actual dependencies; the required CI recipe imports these before pytest."""
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        pytest.importorskip("numpyro")
        enable = getattr(jax, "enable_x64", None)
        if enable is None:
            enable = jax.experimental.enable_x64
        with enable():
            yield pytest.importorskip("jax.numpy")
    else:
        yield pytest.importorskip("torch")


def host(value: Any) -> np.ndarray[Any, Any]:  # noqa: ANN401
    """Convert only at the independent test/receipt boundary."""
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "family",
    ["normal", "lognormal", "poisson", "nb2", "binomial", "beta_binomial", "bernoulli"],
)
def test_native_density_support_moments_and_replay(
    native: Any,  # noqa: ANN401
    family: str,
    dtype: str,
) -> None:
    """Both real backends agree with independently parameterized SciPy densities."""
    model = IIDObservation(family=family, scale=0.4, trials=8, concentration=3.0)  # type: ignore[arg-type]
    location = 0.3
    latent = native.asarray(location, dtype=getattr(native, dtype))
    points = native.asarray([0.0, 1.0, 2.0, -1.0, 0.5], dtype=getattr(native, dtype))
    laws = {
        "normal": stats.norm(location, 0.4),
        "lognormal": stats.lognorm(0.4, scale=np.exp(location)),
        "poisson": stats.poisson(location),
        "nb2": stats.nbinom(3, 3 / (3 + location)),
        "binomial": stats.binom(8, location),
        "beta_binomial": stats.betabinom(8, 3 * location, 3 * (1 - location)),
        "bernoulli": stats.bernoulli(location),
    }
    law = laws[family]
    expected = (
        law.logpdf(host(points))
        if family in {"normal", "lognormal"}
        else law.logpmf(host(points))
    )
    np.testing.assert_allclose(
        host(model.log_prob(latent, points)),
        expected,
        rtol=3e-5 if dtype == "float32" else 1e-12,
        atol=3e-5 if dtype == "float32" else 1e-12,
    )
    key = RandomKey(seed=73, stream="observation")
    state_before = (
        None
        if native.__name__.startswith("jax")
        else native.random.get_rng_state().clone()
    )
    draws = model.sample(latent, key, sample_shape=(12000,))
    np.testing.assert_array_equal(
        host(draws), host(model.sample(latent, key, sample_shape=(12000,)))
    )
    reference_scores = (
        law.logpdf(host(draws))
        if family in {"normal", "lognormal"}
        else law.logpmf(host(draws))
    )
    np.testing.assert_allclose(
        host(model.log_prob(latent, draws)),
        reference_scores,
        rtol=3e-5 if dtype == "float32" else 1e-12,
        atol=3e-5 if dtype == "float32" else 1e-12,
    )
    mean, variance = law.stats(moments="mv")
    assert abs(host(draws).mean() - mean) < 7 * np.sqrt(variance / 12000)
    assert abs(host(draws).var() - variance) < 0.12 * variance
    if state_before is not None:
        assert native.equal(state_before, native.random.get_rng_state())


@pytest.mark.parametrize(
    "law",
    [
        Normal(loc=0.3, scale=0.4),
        LogNormal(loc=0.3, scale=0.4),
        Uniform(low=-1.0, high=2.0),
        Gamma(concentration=2.0, rate=3.0),
        Beta(concentration1=2.0, concentration0=3.0),
    ],
)
def test_prior_native_density_shapes_and_gradients(native: Any, law: Any) -> None:  # noqa: ANN401
    """Native site event shapes and physical-coordinate gradients match references."""
    prior = JointPrior(
        parameters=(PriorParameter(name="x", distribution=law, shape=(2,)),)
    )
    points = np.array([[0.2, 0.4], [0.5, 0.7]])
    values = native.asarray(points, dtype=native.float64)
    expected = law.scipy().logpdf(points).sum(-1)
    np.testing.assert_allclose(
        host(prior.log_prob({"x": values})), expected, rtol=1e-12, atol=1e-12
    )
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        sites = prior.numpyro_sites()
        actual = jax.jit(jax.grad(lambda x: prior.log_prob({"x": x}).sum()))(values)
        assert sites["x"].event_shape == (2,)
    else:
        values.requires_grad_()
        sites = prior.torch_sites(dtype=native.float64)
        prior.log_prob({"x": values}).sum().backward()
        actual = values.grad
        assert sites["x"].event_shape == (2,)
    epsilon = 1e-5
    reference = (
        law.scipy().logpdf(points + epsilon) - law.scipy().logpdf(points - epsilon)
    ) / (2 * epsilon)
    np.testing.assert_allclose(host(actual), reference, rtol=1e-8, atol=1e-8)


def test_jax_observation_jit_vmap_and_gradient_mask() -> None:
    """Native keys permit changing noise inside a reused jitted execution graph."""
    jax = pytest.importorskip("jax")
    xp = pytest.importorskip("jax.numpy")
    pytest.importorskip("numpyro")
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = jax.experimental.enable_x64
    with enable():
        model = IIDObservation(
            family="normal", scale=0.5, lower_limit=-1.0, upper_limit=2.0
        )
        data = xp.array([0.0, xp.nan])
        mask = xp.array([True, False])
        value, gradient = jax.jit(
            jax.value_and_grad(lambda m: model.log_prob(m, data, mask=mask).sum())
        )(xp.array([0.3, 0.7]))
        np.testing.assert_allclose(value, stats.norm(0.3, 0.5).logpdf(0.0))
        np.testing.assert_allclose(gradient, [-1.2, 0.0])
        keys = jax.random.split(jax_key(RandomKey(seed=73, stream="s")), 4)
        draws = jax.jit(jax.vmap(lambda key: model.sample(xp.array(0.3), key)))(keys)
        assert len(np.unique(draws)) > 1


def test_torch_masked_gradient_and_sbi_vector_layout() -> None:
    """Missing cells have zero gradient and sbi receives a real-vector native prior."""
    torch = pytest.importorskip("torch")
    model = IIDObservation(family="normal", scale=0.5)
    latent = torch.tensor([0.3, 0.7], dtype=torch.float64, requires_grad=True)
    density = model.log_prob(
        latent, torch.tensor([0.0, float("nan")]), mask=torch.tensor([True, False])
    ).sum()
    density.backward()
    np.testing.assert_allclose(latent.grad, [-1.2, 0.0])
    prior = JointPrior(
        parameters=(
            PriorParameter(name="a", distribution=Normal(loc=2.0, scale=3.0)),
            PriorParameter(name="b", distribution=Normal(loc=-1.0, scale=0.5)),
        )
    )
    vector = prior.torch_normal_vector(dtype=torch.float64)
    assert vector.event_shape == (2,)
    values = torch.tensor([[2.0, -1.0], [3.0, 0.0]], dtype=torch.float64)
    np.testing.assert_allclose(
        vector.log_prob(values), prior.log_prob({"a": values[:, 0], "b": values[:, 1]})
    )
    with pytest.raises(ValueError, match="scalar Normal"):
        JointPrior(
            parameters=(PriorParameter(name="a", distribution=Uniform()),)
        ).torch_normal_vector()


@pytest.mark.parametrize("family", ["poisson", "nb2", "binomial", "bernoulli"])
def test_native_count_boundary_mass_is_exact(native: Any, family: str) -> None:  # noqa: ANN401
    """Impossible boundary events remain impossible despite native logit clamps."""
    model = IIDObservation(family=family, trials=4)  # type: ignore[arg-type]
    latent = native.asarray(0.0, dtype=native.float64)
    points = native.asarray([0.0, 1.0], dtype=native.float64)
    np.testing.assert_array_equal(host(model.log_prob(latent, points)), [0.0, -np.inf])


@pytest.mark.parametrize(
    "family",
    ["normal", "lognormal", "poisson", "nb2", "binomial", "beta_binomial", "bernoulli"],
)
def test_native_observation_gradient_matches_independent_density(
    native: Any,  # noqa: ANN401
    family: str,
) -> None:
    """Physical latent gradients agree with centered SciPy reference differences."""
    model = IIDObservation(family=family, scale=0.4, concentration=3.0, trials=8)  # type: ignore[arg-type]
    location = native.asarray(0.3, dtype=native.float64)
    observed = native.asarray(1.0, dtype=native.float64)
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        gradient = jax.jit(jax.grad(lambda x: model.log_prob(x, observed)))(location)
    else:
        location.requires_grad_()
        model.log_prob(location, observed).backward()
        gradient = location.grad
    epsilon = 1e-5
    reference = (
        model.log_prob(np.array(0.3 + epsilon), np.array(1.0))
        - model.log_prob(np.array(0.3 - epsilon), np.array(1.0))
    ) / (2 * epsilon)
    np.testing.assert_allclose(host(gradient), reference, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    "law",
    [
        Normal(),
        LogNormal(loc=0.3, scale=0.4),
        Uniform(),
        Gamma(concentration=2.0, rate=3.0),
        Beta(concentration1=2.0, concentration0=3.0),
    ],
)
def test_native_prior_draws_match_independent_moments(native: Any, law: Any) -> None:  # noqa: ANN401
    """Actual native sampling checks lowerings beyond their interior density values."""
    if native.__name__.startswith("jax"):
        values = law.numpyro().sample(
            jax_key(RandomKey(seed=73, stream="parameters")), sample_shape=(12000,)
        )
    else:
        with native.random.fork_rng():
            native.manual_seed(73)
            values = law.torch(dtype=native.float64).sample((12000,))
    mean, variance = law.scipy().stats(moments="mv")
    assert abs(host(values).mean() - mean) < 7 * np.sqrt(variance / 12000)
    assert abs(host(values).var() - variance) < 0.12 * variance


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_binned_normal_native_masses_sampling_and_invalid_codes(
    native: Any,  # noqa: ANN401
    dtype: str,
) -> None:
    """Both native laws score the same partition that their samplers record."""
    model = BinnedNormalObservation(cutpoints=(-1.0, 0.3, 1.2), scale=0.8, offset=0.2)
    location = native.asarray(0.3, dtype=getattr(native, dtype))
    codes = native.asarray([0, 1, 2, 3], dtype=native.int64)
    expected = np.diff(stats.norm.cdf([-np.inf, -1.0, 0.3, 1.2, np.inf], 0.5, 0.8))
    np.testing.assert_allclose(
        np.exp(host(model.log_prob(location, codes))), expected, rtol=2e-6
    )
    invalid = native.asarray([-1, 0.5, 4, np.inf, np.nan], dtype=getattr(native, dtype))
    assert np.isneginf(host(model.log_prob(location, invalid))).all()
    key = RandomKey(seed=73, stream="quantized-sensor")
    state_before = (
        None
        if native.__name__.startswith("jax")
        else native.random.get_rng_state().clone()
    )
    draws = model.sample(location, key, sample_shape=(20000,))
    np.testing.assert_array_equal(
        host(draws), host(model.sample(location, key, sample_shape=(20000,)))
    )
    assert draws.dtype == location.dtype
    continuous = IIDObservation(family="normal", scale=0.8, offset=0.2).sample(
        location, key, sample_shape=(20000,)
    )
    np.testing.assert_array_equal(
        host(draws),
        np.searchsorted(
            np.asarray(model.cutpoints, dtype=host(continuous).dtype),
            host(continuous),
            side="right",
        ),
    )
    # Exact marginal binomial bounds bound the chance of a false failure in any
    # of four bins by 4e-8, without relying on a backend-specific RNG sequence.
    lower, upper = stats.binom.interval(1 - 1e-8, len(draws), expected)
    counts = np.array([(host(draws) == i).sum() for i in range(4)])
    assert np.all((counts >= lower) & (counts <= upper))
    assert np.isfinite(host(model.log_prob(location, draws))).all()
    if state_before is not None:
        assert native.equal(state_before, native.random.get_rng_state())


@pytest.mark.parametrize(
    "cutpoints", [(-1.0, 1.0), (-41.0, -40.0), (40.0, 41.0), (12.0, 12.00001)]
)
def test_binned_normal_native_gradients_and_masked_cells(
    native: Any,  # noqa: ANN401
    cutpoints: tuple[float, ...],
) -> None:
    """Tail and interval score derivatives match independent truncated moments."""
    model = BinnedNormalObservation(cutpoints=cutpoints, scale=1.0)
    location = native.asarray([0.0, 0.0, 0.0, np.nan], dtype=native.float64)
    codes = native.asarray([0.0, 1.0, 2.0, np.nan], dtype=native.float64)
    mask = native.asarray([True, True, True, False])
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        value, gradient = jax.jit(
            jax.value_and_grad(lambda x: model.log_prob(x, codes, mask=mask).sum())
        )(location)
    else:
        location.requires_grad_()
        value = model.log_prob(location, codes, mask=mask).sum()
        value.backward()
        gradient = location.grad
    np.testing.assert_allclose(
        host(value), model.log_prob(np.zeros(3), np.arange(3)).sum(), rtol=1e-10
    )
    left, right = cutpoints
    reference_scale = stats.norm.logpdf((left + right) / 2)
    mass = integrate.quad(
        lambda z: np.exp(stats.norm.logpdf(z) - reference_scale),
        left,
        right,
        epsabs=1e-13,
    )[0]
    first_moment = integrate.quad(
        lambda z: z * np.exp(stats.norm.logpdf(z) - reference_scale),
        left,
        right,
        epsabs=1e-13,
    )[0]
    expected = [
        stats.truncnorm.mean(-np.inf, left),
        first_moment / mass,
        stats.truncnorm.mean(right, np.inf),
        0.0,
    ]
    np.testing.assert_allclose(host(gradient), expected, rtol=2e-8, atol=2e-8)


def test_binned_normal_jax_jit_vmap_sampling() -> None:
    """Dynamic keys change quantized measurements in a reused JAX graph."""
    jax = pytest.importorskip("jax")
    xp = pytest.importorskip("jax.numpy")
    pytest.importorskip("numpyro")
    model = BinnedNormalObservation(cutpoints=(-0.5, 0.5))
    keys = jax.random.split(jax_key(RandomKey(seed=73, stream="bins")), 32)
    draws = jax.jit(jax.vmap(lambda key: model.sample(xp.array(0.0), key)))(keys)
    assert len(np.unique(draws)) == 3
    assert np.isfinite(np.asarray(jax.jit(model.log_prob)(xp.array(0.0), draws))).all()


@pytest.mark.parametrize("scale", [1e-10, 1e-100, 1e-200])
@pytest.mark.parametrize("upper", [0.0, 1.0])
def test_binned_normal_negligible_tail_cannot_poison_gradient(
    native: Any,  # noqa: ANN401
    scale: float,
    upper: float,
) -> None:
    """An unrepresentable inactive tail has zero contribution to the score."""
    model = BinnedNormalObservation(cutpoints=(-1.0, upper), scale=scale)
    location = native.asarray(0.0, dtype=native.float64)
    code = native.asarray(1)
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        value, gradient = jax.jit(
            jax.value_and_grad(lambda x: model.log_prob(x, code))
        )(location)
    else:
        location.requires_grad_()
        value = model.log_prob(location, code)
        value.backward()
        gradient = location.grad
    expected_mass = -np.log(2.0) if upper == 0 else 0.0
    expected_gradient = -np.sqrt(2 / np.pi) / scale if upper == 0 else 0.0
    np.testing.assert_allclose(host(value), expected_mass, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        host(gradient), expected_gradient, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "bounds",
    [(-np.inf, -12.0), (12.0, np.inf), (-2.0, 0.3), (10.0, 10.001), (-40.0, 0.0)],
)
def test_interval_score_and_curvature_against_truncated_moments(
    native: Any,  # noqa: ANN401
    bounds: tuple[float, float],
) -> None:
    """Native AD agrees with independent truncated-Normal score and information."""
    lower, upper = bounds
    scale, offset, slope, location = 0.7, 0.2, -1.3, 0.4
    mean = offset + slope * location
    finite = tuple(mean + scale * x for x in bounds if np.isfinite(x))
    model = BinnedNormalObservation(
        cutpoints=finite, scale=scale, offset=offset, slope=slope
    )
    code = 0 if not np.isfinite(lower) else 1
    # For finite narrow intervals integrate around their midpoint, avoiding the
    # cancellation in E[Z^2]-E[Z]^2 and inverse-Mills differences.
    if np.isfinite(lower) and np.isfinite(upper):
        center = (lower + upper) / 2

        def moment(order: int) -> float:
            return float(
                integrate.quad(
                    lambda z: (
                        (z - center) ** order * np.exp(-(z * z - center * center) / 2)
                    ),
                    lower,
                    upper,
                    epsabs=1e-13,
                    epsrel=1e-11,
                )[0]
            )

        mass = moment(0)
        ez = center + moment(1) / mass
        variance = moment(2) / mass - (moment(1) / mass) ** 2
    else:
        ez, variance = stats.truncnorm.stats(lower, upper, moments="mv")
    expected_score = slope * ez / scale
    expected_curvature = slope**2 * (1 - variance) / scale**2
    x = native.asarray(location, dtype=native.float64)
    y = native.asarray(float(code), dtype=native.float64)
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        score = jax.jit(jax.grad(lambda value: model.log_prob(value, y)))(x)
        curvature = -jax.jit(jax.hessian(lambda value: model.log_prob(value, y)))(x)
    else:
        x.requires_grad_()
        score = native.autograd.grad(model.log_prob(x, y), x, create_graph=True)[0]
        curvature = -native.autograd.grad(score, x)[0]
    np.testing.assert_allclose(host(score), expected_score, rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(
        host(curvature), expected_curvature, rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize("side", ["left", "right", "exact", "masked"])
def test_clipped_normal_score_curvature_and_missing_nan(native: Any, side: str) -> None:  # noqa: ANN401
    """Clipped mass and exact readings retain distinct native Hessians."""
    model = IIDObservation(
        family="normal",
        scale=0.8,
        offset=0.2,
        slope=-1.3,
        lower_limit=-1.0,
        upper_limit=1.0,
    )
    location = 0.4
    mean = model.offset + model.slope * location
    value = {"left": -1.0, "right": 1.0, "exact": 0.3, "masked": np.nan}[side]
    if side in {"left", "right"}:
        z = (value - mean) / model.scale
        bounds = (-np.inf, z) if side == "left" else (z, np.inf)
        ez, variance = stats.truncnorm.stats(*bounds, moments="mv")
        expected = (
            model.slope * ez / model.scale,
            model.slope**2 * (1 - variance) / model.scale**2,
        )
    elif side == "exact":
        expected = (
            model.slope * (value - mean) / model.scale**2,
            model.slope**2 / model.scale**2,
        )
    else:
        expected = (0.0, 0.0)
    x = native.asarray(location, dtype=native.float64)
    y = native.asarray(value, dtype=native.float64)
    mask = native.asarray(side != "masked", dtype=native.bool)
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        score = jax.jit(jax.grad(lambda v: model.log_prob(v, y, mask=mask)))(x)
        curvature = -jax.jit(jax.hessian(lambda v: model.log_prob(v, y, mask=mask)))(x)
    else:
        x.requires_grad_()
        score = native.autograd.grad(
            model.log_prob(x, y, mask=mask), x, create_graph=True
        )[0]
        curvature = -native.autograd.grad(score, x)[0]
    np.testing.assert_allclose(host(score), expected[0], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(host(curvature), expected[1], rtol=1e-8, atol=1e-8)


def _censored_arguments(native: Any, dtype: Any) -> dict[str, Any]:  # noqa: ANN401
    """Lower the shared mixed SciPy grid to native arrays."""
    return {
        "status": native.asarray(CENSORED_GRID["status"], dtype=native.int32),
        "lower_limit": native.asarray(CENSORED_GRID["lower"], dtype=dtype),
        "upper_limit": native.asarray(CENSORED_GRID["upper"], dtype=dtype),
    }


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_censored_normal_native_values_match_scipy(native: Any, dtype: str) -> None:  # noqa: ANN401
    """Both real backends score the mixed exact/censored grid as SciPy does."""
    model = CensoredNormalObservation(scale=0.5, offset=0.2, slope=2.0)
    precision = getattr(native, dtype)
    actual = model.log_prob(
        native.asarray(CENSORED_GRID["latent"], dtype=precision),
        native.asarray(CENSORED_GRID["observed"], dtype=precision),
        **_censored_arguments(native, precision),
    )
    expected = censored_reference(
        CENSORED_GRID, 0.2 + 2.0 * CENSORED_GRID["latent"], 0.5
    )
    tolerance = 1e-10 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(host(actual), expected, rtol=tolerance, atol=tolerance)


def test_routed_censoring_matches_direct_native_scoring(native: Any) -> None:  # noqa: ANN401
    """Channel routing equals direct scoring with traced latent and scale.

    Runs the channel validation (namespace, dtype kind, exact shape) on each
    native backend, then compares values and gradients with the direct law.
    """
    base, design = make_model()
    model = CensoredNormalObservation(scale=0.5, offset=0.2, slope=2.0)
    dtype = native.float64
    profile = native.asarray(CENSORED_GRID["latent"], dtype=dtype)

    def predict(theta: Any, inputs: object, key: RandomKey) -> Any:  # noqa: ANN401
        del inputs, key
        return {"signal": theta["rate"] * profile}

    routed_model = StatisticalModel(
        CallableForward(
            predict,
            base.forward.parameter_names,
            base.forward.output_names,
            base.forward.provenance,
        ),
        base.prior,
        (ObservationChannel("assay", "signal", model),),
    )
    key = RandomKey(seed=73, stream="s")
    y = native.asarray(CENSORED_GRID["observed"], dtype=dtype)
    data = _censored_arguments(native, dtype)
    mask = native.asarray(np.arange(y.shape[0]) != 3)

    def routed(rate: Any, sigma: Any) -> Any:  # noqa: ANN401
        scale = sigma * native.ones(y.shape, dtype=dtype)
        return routed_model.log_prob(
            {"rate": rate},
            design,
            key,
            {"assay": y},
            masks={"assay": mask},
            cell_data={"assay": {**data, "scale": scale}},
        )["assay"]

    def direct(rate: Any, sigma: Any) -> Any:  # noqa: ANN401
        scale = sigma * native.ones(y.shape, dtype=dtype)
        return model.log_prob(rate * profile, y, mask=mask, **data, scale=scale)

    point = (1.0, 0.7)
    expected = censored_reference(
        CENSORED_GRID, 0.2 + 2.0 * CENSORED_GRID["latent"], 0.7
    )
    expected[3] = 0.0
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        rate, sigma = (native.asarray(v) for v in point)
        values = jax.jit(routed)(rate, sigma)
        reference = direct(rate, sigma)
        gradients = [
            jax.grad(lambda r, s, f=f: f(r, s).sum(), argnums=(0, 1))(rate, sigma)
            for f in (routed, direct)
        ]
    else:
        rate, sigma = (native.tensor(v, dtype=dtype, requires_grad=True) for v in point)
        values = routed(rate, sigma)
        reference = direct(rate, sigma)
        gradients = [
            native.autograd.grad(term.sum(), (rate, sigma))
            for term in (values, reference)
        ]
    np.testing.assert_array_equal(host(values), host(reference))
    np.testing.assert_allclose(host(values), expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        [host(g) for g in gradients[0]], [host(g) for g in gradients[1]], rtol=1e-12
    )
    assert all(np.isfinite(host(g)) and host(g) != 0 for g in gradients[0])
    refused: list[tuple[str, Any, type[Exception]]] = [
        ("status", native.asarray(CENSORED_GRID["status"], dtype=dtype), TypeError),
        ("lower_limit", CENSORED_GRID["lower"], TypeError),
        ("upper_limit", data["upper_limit"][:-1], ValueError),
        ("upper_limit", data["upper_limit"][None], ValueError),
    ]
    for name, value, error in refused:
        with pytest.raises(error, match=f"cell data '{name}'"):
            routed_model.log_prob(
                {"rate": native.asarray(1.0, dtype=dtype)},
                design,
                key,
                {"assay": y},
                cell_data={"assay": {**data, name: value}},
            )


def test_censored_normal_native_gradients_in_tails_and_masks(native: Any) -> None:  # noqa: ANN401
    """Latent and traced-scale gradients match finite differences of SciPy terms.

    Masked cells hold NaN latent values, scales, readings and limits and still
    contribute zero value and zero gradient.
    """
    model = CensoredNormalObservation(offset=0.2, slope=2.0)
    latent = CENSORED_GRID["latent"]
    scale = np.linspace(0.3, 0.9, len(latent))
    step = 1e-6
    expected_latent = (
        censored_reference(CENSORED_GRID, 0.2 + 2.0 * (latent + step), scale)
        - censored_reference(CENSORED_GRID, 0.2 + 2.0 * (latent - step), scale)
    ) / (2 * step)
    expected_scale = (
        censored_reference(CENSORED_GRID, 0.2 + 2.0 * latent, scale + step)
        - censored_reference(CENSORED_GRID, 0.2 + 2.0 * latent, scale - step)
    ) / (2 * step)
    pad = np.full(2, np.nan)
    x = native.asarray(np.concatenate([latent, pad]), dtype=native.float64)
    s = native.asarray(np.concatenate([scale, pad]), dtype=native.float64)
    y = native.asarray(
        np.concatenate([CENSORED_GRID["observed"], pad]), dtype=native.float64
    )
    arguments = {
        "status": native.asarray(
            np.concatenate([CENSORED_GRID["status"], [0, 2]]), dtype=native.int32
        ),
        "lower_limit": native.asarray(
            np.concatenate([CENSORED_GRID["lower"], pad]), dtype=native.float64
        ),
        "upper_limit": native.asarray(
            np.concatenate([CENSORED_GRID["upper"], pad]), dtype=native.float64
        ),
        "mask": native.asarray([True] * len(latent) + [False, False]),
    }
    if native.__name__.startswith("jax"):
        import jax  # noqa: PLC0415

        def total(v: Any, w: Any) -> Any:  # noqa: ANN401
            return model.log_prob(v, y, scale=w, **arguments).sum()

        value = jax.jit(total)(x, s)
        grad_x, grad_s = jax.jit(jax.grad(total, argnums=(0, 1)))(x, s)
    else:
        x.requires_grad_()
        s.requires_grad_()
        value = model.log_prob(x, y, scale=s, **arguments).sum()
        grad_x, grad_s = native.autograd.grad(value, (x, s))
    reference = censored_reference(CENSORED_GRID, 0.2 + 2.0 * latent, scale)
    np.testing.assert_allclose(host(value), reference.sum(), rtol=1e-10)
    for actual, expected in [(grad_x, expected_latent), (grad_s, expected_scale)]:
        gradient = host(actual)
        assert np.isfinite(gradient).all()
        np.testing.assert_array_equal(gradient[-2:], 0.0)
        np.testing.assert_allclose(gradient[:-2], expected, rtol=1e-5, atol=1e-5)


def test_jax_censored_normal_jit_vmap_and_numpyro_sampled_scale() -> None:
    """A sampled measurement SD is traced through a jitted NumPyro factor."""
    jax = pytest.importorskip("jax")
    xp = pytest.importorskip("jax.numpy")
    numpyro = pytest.importorskip("numpyro")
    from numpyro.infer.util import log_density  # noqa: PLC0415

    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = jax.experimental.enable_x64
    with enable():
        model = CensoredNormalObservation()
        clipped = IIDObservation(family="normal", lower_limit=-0.5)
        y = xp.asarray([0.3, -0.5, 1.2])
        status = xp.asarray([0, -1, 0], dtype=xp.int32)
        lower = xp.asarray([-1.0, -0.5, 0.0])
        upper = xp.full(3, xp.inf)

        def program() -> None:
            mu = numpyro.sample("mu", numpyro.distributions.Normal(0.0, 1.0))
            sigma = numpyro.sample("sigma", numpyro.distributions.HalfNormal(1.0))
            numpyro.factor(
                "censored",
                model.log_prob(
                    mu,
                    y,
                    status=status,
                    lower_limit=lower,
                    upper_limit=upper,
                    scale=sigma,
                ).sum(),
            )
            numpyro.factor("clipped", clipped.log_prob(mu, y, scale=sigma).sum())

        def joint(mu: Any, sigma: Any) -> Any:  # noqa: ANN401
            return log_density(program, (), {}, {"mu": mu, "sigma": sigma})[0]

        value, gradient = jax.jit(jax.value_and_grad(joint, argnums=(0, 1)))(
            xp.asarray(0.1), xp.asarray(0.7)
        )

        def expected(mu: float, sigma: float) -> float:
            return float(
                stats.norm.logpdf(mu)
                + stats.halfnorm.logpdf(sigma)
                + 2 * stats.norm.logpdf([0.3, 1.2], mu, sigma).sum()
                + 2 * stats.norm.logcdf(-0.5, mu, sigma)
            )

        step = 1e-6
        np.testing.assert_allclose(value, expected(0.1, 0.7), rtol=1e-12)
        np.testing.assert_allclose(
            np.asarray(gradient),
            [
                (expected(0.1 + step, 0.7) - expected(0.1 - step, 0.7)) / (2 * step),
                (expected(0.1, 0.7 + step) - expected(0.1, 0.7 - step)) / (2 * step),
            ],
            rtol=1e-6,
        )
        batch = jax.jit(
            jax.vmap(
                lambda m: model.log_prob(
                    m, y, status=status, lower_limit=lower, upper_limit=upper
                )
            )
        )(xp.asarray([[0.0], [1.0]]))
        np.testing.assert_allclose(
            batch[:, 1], stats.norm.logcdf(-0.5, [0.0, 1.0], 1.0), rtol=1e-12
        )


def test_censored_normal_native_sampling_frequencies(native: Any) -> None:  # noqa: ANN401
    """Native draws reported against per-cell limits match SciPy tail masses."""
    model = CensoredNormalObservation(scale=0.7, offset=0.1)
    location = np.array([0.0, 0.5, -0.4])
    lower = np.array([-0.5, 0.0, -1.0])
    upper = np.array([np.inf, 1.0, 0.0])
    draws = model.sample(
        native.asarray(location, dtype=native.float64),
        RandomKey(seed=144, stream="assay"),
        sample_shape=(40000,),
    )
    observed, status = model.censor(
        draws,
        lower_limit=native.asarray(lower, dtype=native.float64),
        upper_limit=native.asarray(upper, dtype=native.float64),
    )
    status = host(status)
    np.testing.assert_array_equal(host(observed), np.clip(host(draws), lower, upper))
    mean = 0.1 + location
    np.testing.assert_allclose(
        (status == -1).mean(0), stats.norm.cdf(lower, mean, 0.7), atol=0.01
    )
    np.testing.assert_allclose(
        (status == 1).mean(0), stats.norm.sf(upper, mean, 0.7), atol=0.01
    )
