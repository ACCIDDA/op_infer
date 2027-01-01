"""Student-t measurements with per-cell censoring, against independent references."""

from __future__ import annotations

import functools
import importlib
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from op_infer.observe import CensoredNormalObservation, CensoredStudentTObservation
from op_infer.rng import RandomKey
from op_infer.simulation import ObservationChannel
from tests.test_simulation import make_model

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray

    type Native = tuple[str, Callable[[NDArray[Any]], Any]]

STATUS = np.array([0, 0, -1, -1, 1, 1, 2, 2, 2, 0, -1, 1], dtype=np.int32)
OBSERVED = np.array(
    [0.5, -0.2, np.nan, 7.0, np.nan, 0.0, np.nan, np.nan, 3.0, 40.0, 0, 0]
)
LOWER = np.array(
    [-0.2, -0.2, -0.3, 1.0, np.nan, 9.0, -0.5, 12.0, -30.0, 2.0, -25.0, 0.0]
)
UPPER = np.array([np.nan, 1.0, np.nan, 2.0, 0.4, 9.5, 0.5, 12.5, -29.0, 3.0, 0.0, 25.0])
LATENT = np.array([0.1, 0.0, 0.2, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])


@pytest.fixture(params=["numpy", "jax", "torch"])
def native(request: pytest.FixtureRequest) -> Iterator[Native]:
    """Supply each array library with float64 enabled."""
    name = request.param
    with ExitStack() as stack:
        if name == "jax":
            jax = pytest.importorskip("jax")
            enable = getattr(jax, "enable_x64", None)
            if enable is None:
                enable = importlib.import_module("jax.experimental").enable_x64
            stack.enter_context(enable())
            convert = jax.numpy.asarray
        elif name == "torch":
            convert = pytest.importorskip("torch").as_tensor
        else:
            convert = np.asarray
        yield name, convert


def _host(value: Any) -> NDArray[Any]:  # noqa: ANN401
    return np.asarray(value.detach() if hasattr(value, "detach") else value)


def _reference(
    df: float, mean: NDArray[np.float64], scale: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    law = stats.t(df, mean, scale)
    with np.errstate(divide="ignore", invalid="ignore"):
        interval = np.where(
            mean < LOWER,
            np.log(law.sf(LOWER) - law.sf(UPPER)),
            np.log(law.cdf(UPPER) - law.cdf(LOWER)),
        )
    return np.select(
        [STATUS == 0, STATUS == -1, STATUS == 1, STATUS == 2],
        [law.logpdf(OBSERVED), law.logcdf(LOWER), law.logsf(UPPER), interval],
    )


def _gradient(
    name: str, function: Callable[[Any], Any], point: NDArray[np.float64]
) -> NDArray[np.float64]:
    if name == "jax":
        jax = importlib.import_module("jax")
        return np.asarray(jax.grad(lambda x: function(x).sum())(point))
    torch = importlib.import_module("torch")
    x = torch.tensor(point, requires_grad=True)
    return np.asarray(torch.autograd.grad(function(x).sum(), x)[0])


@pytest.mark.parametrize("df", [0.5, 2.5, 7.0, 200.0])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_all_reports_match_scipy(native: Native, df: float, dtype: str) -> None:
    """Exact, one-sided and interval reports share one cohort."""
    _name, convert = native
    model = CensoredStudentTObservation(df=df, scale=0.5, offset=0.2, slope=2.0)
    latent, observed, lower, upper = (
        convert(x.astype(dtype)) for x in (LATENT, OBSERVED, LOWER, UPPER)
    )
    actual = _host(
        model.log_prob(
            latent,
            observed,
            status=convert(STATUS),
            lower_limit=lower,
            upper_limit=upper,
        )
    )
    assert actual.dtype == dtype
    tolerance = 1e-10 if dtype == "float64" else 2e-4
    np.testing.assert_allclose(
        actual, _reference(df, 0.2 + 2 * LATENT, 0.5), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_far_tails_match_closed_forms(native: Native, dtype: str) -> None:
    """For one and two degrees of freedom the distribution is elementary."""
    _name, convert = native
    largest = 15 if dtype == "float32" else 150
    limit = np.concatenate(
        [
            -np.logspace(-6, largest, 60, dtype=dtype),
            [0.0],
            np.logspace(-6, 3, 20, dtype=dtype),
        ]
    ).astype(dtype)
    size = np.abs(limit.astype(float))
    root = np.hypot(size, np.sqrt(2.0))
    tails = {
        1.0: np.arctan2(1.0, size) / np.pi,
        2.0: 1.0 / (root * (root + size)),
    }
    for df, tail in tails.items():
        expected = np.where(limit > 0, np.log1p(-tail), np.log(tail))
        actual = CensoredStudentTObservation(df=df).log_prob(
            convert(np.zeros_like(limit)),
            convert(np.zeros_like(limit)),
            status=convert(np.full(limit.shape, -1, dtype=np.int32)),
            lower_limit=convert(limit),
            upper_limit=convert(np.full_like(limit, np.nan)),
        )
        tolerance = 1e-13 if dtype == "float64" else 1e-6
        np.testing.assert_allclose(
            _host(actual), expected, rtol=tolerance, atol=tolerance
        )


def test_probabilities_below_the_smallest_number_keep_a_finite_logarithm() -> None:
    """SciPy's own logarithm of the tail is minus infinity here."""
    df, limit = 1000.0, -1e6
    with np.errstate(divide="ignore"):
        assert np.isneginf(stats.t.logcdf(limit, df))
    actual = CensoredStudentTObservation(df=df).log_prob(
        np.zeros(1),
        np.zeros(1),
        status=np.array([-1]),
        lower_limit=np.array([limit]),
        upper_limit=np.array([np.nan]),
    )
    # The first terms of the tail series in df / limit**2.
    expected = stats.t.logpdf(limit, df) + np.log(-limit / df)
    np.testing.assert_allclose(actual, expected, rtol=1e-8)


def test_gradients_match_finite_differences_and_ignore_masked_cells(
    native: Native,
) -> None:
    """Location and traced scale have correct scores, also for masked NaN cells."""
    name, convert = native
    if name == "numpy":
        return
    model = CensoredStudentTObservation(df=3.0, offset=0.2, slope=2.0)
    pad = np.full(2, np.nan)
    data = {
        "status": convert(np.concatenate([STATUS, [0, 2]]).astype(np.int32)),
        "lower_limit": convert(np.concatenate([LOWER, pad])),
        "upper_limit": convert(np.concatenate([UPPER, pad])),
        "mask": convert(np.array([True] * 12 + [False] * 2)),
    }
    observed = convert(np.concatenate([OBSERVED, pad]))
    latent = np.concatenate([LATENT, pad])
    scale = np.concatenate([np.linspace(0.3, 0.9, 12), pad])
    step = 1e-5

    def reference(shift: float, widen: float) -> NDArray[np.float64]:
        return _reference(3.0, 0.2 + 2 * (LATENT + shift), scale[:12] + widen)

    by_latent = _gradient(
        name,
        lambda x: model.log_prob(x, observed, scale=convert(scale), **data),
        latent,
    )
    by_scale = _gradient(
        name,
        lambda s: model.log_prob(convert(latent), observed, scale=s, **data),
        scale,
    )
    for actual, expected in (
        (by_latent, reference(step, 0) - reference(-step, 0)),
        (by_scale, reference(0, step) - reference(0, -step)),
    ):
        np.testing.assert_array_equal(actual[12:], 0.0)
        np.testing.assert_allclose(
            actual[:12], expected / (2 * step), rtol=1e-4, atol=1e-5
        )


def test_gradient_of_a_tail_is_smooth_at_and_near_the_location(native: Native) -> None:
    """The score of a limit is the density divided by the probability."""
    name, convert = native
    if name == "numpy":
        return
    df = 4.0
    limits = np.array([-1e160, -1e9, -3.0, -0.02, -1e-9, 0.0, 1e-9, 0.02, 3.0])
    model = CensoredStudentTObservation(df=df)

    def score(limit: Any) -> Any:  # noqa: ANN401
        zero = convert(np.zeros(limits.shape))
        return model.log_prob(
            zero,
            zero,
            status=convert(np.full(limits.shape, -1, dtype=np.int32)),
            lower_limit=limit,
            upper_limit=zero,
        )

    expected = np.exp(stats.t.logpdf(limits, df) - stats.t.logcdf(limits, df))
    # Far out the tail is a power law, whose score is df / size.
    expected[0] = df / 1e160
    np.testing.assert_allclose(_gradient(name, score, limits), expected, rtol=1e-11)


def test_special_cells_are_those_of_the_normal_law() -> None:
    """Both laws share the rules for codes, limits, masks and invalid data."""
    nan, inf = np.nan, np.inf
    data = {
        "status": np.array([0, -1, 2, 2, 5, -1, 1, 0, 0]),
        "lower_limit": np.array([nan, nan, 1.0, nan, 0.0, inf, nan, nan, nan]),
        "upper_limit": np.array([nan, nan, 1.0, nan, 0.0, nan, -inf, nan, nan]),
        "mask": np.array([False, False] + [True] * 7),
    }
    latent = np.array([0.0] * 8 + [inf])
    observed = np.array([nan, nan, nan, nan, 0.0, nan, nan, nan, 0.0])
    student = CensoredStudentTObservation(df=3.0)
    normal = CensoredNormalObservation()
    actual = student.log_prob(latent, observed, **data)
    expected = np.array([0.0, 0.0, -inf, nan, -inf, 0.0, 0.0, nan, -inf])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, normal.log_prob(latent, observed, **data))
    np.testing.assert_array_equal(actual[5:7], 0.0)
    scales = np.array([0.0, -1.0, nan])
    assert np.isneginf(student.log_prob(np.zeros(3), np.zeros(3), scale=scales)).all()
    with pytest.raises(ValueError, match="supplied together"):
        student.log_prob(np.zeros(2), np.zeros(2), status=np.array([0, -1]))
    with pytest.raises(TypeError, match="latent"):
        student.log_prob(np.zeros(2, dtype=int), np.zeros(2))
    assert student.required_cell_data == normal.required_cell_data
    assert student.optional_cell_data == normal.optional_cell_data


def test_settings_and_reference() -> None:
    """Degrees of freedom outside the tested range are refused."""
    model = CensoredStudentTObservation(df=3.0)
    assert model.reference.kind == "censored-student-t-observation-v1"
    assert model.reference != CensoredStudentTObservation(df=4.0).reference
    again = CensoredStudentTObservation.model_validate_json(model.model_dump_json())
    assert again.reference == model.reference
    for df in (0.0, 0.09, 1.1e6, np.inf, np.nan):
        with pytest.raises(ValidationError):
            CensoredStudentTObservation(df=df)


def test_extreme_degrees_of_freedom() -> None:
    """The ends of the range agree with the Normal law and with SciPy."""
    limits = np.linspace(-6.0, 6.0, 25)
    data = {
        "status": np.full(25, -1),
        "lower_limit": limits,
        "upper_limit": limits,
    }
    zero = np.zeros(25)
    heavy = CensoredStudentTObservation(df=0.1).log_prob(zero, zero, **data)
    np.testing.assert_allclose(heavy, stats.t.logcdf(limits, 0.1), rtol=1e-10)
    light = CensoredStudentTObservation(df=1e6).log_prob(zero, zero, **data)
    normal = CensoredNormalObservation().log_prob(zero, zero, **data)
    np.testing.assert_allclose(light, normal, atol=1e-3)
    density = CensoredStudentTObservation(df=1e6).log_prob(zero, limits)
    np.testing.assert_allclose(density, stats.t.logpdf(limits, 1e6), rtol=1e-9)


def test_samples_follow_the_law_and_can_be_replayed(native: Native) -> None:
    """Draws from each library, reported with limits, match SciPy probabilities."""
    _name, convert = native
    model = CensoredStudentTObservation(df=3.0, scale=0.7, offset=0.1, slope=2.0)
    latent = np.array([0.0, 0.5])
    key = RandomKey(seed=188, stream="assay")
    draws = model.sample(convert(latent), key, sample_shape=(20000,))
    again = model.sample(convert(latent), key, sample_shape=(20000,))
    np.testing.assert_array_equal(_host(draws), _host(again))
    for column, mean in enumerate(0.1 + 2 * latent):
        law = stats.t(3.0, mean, 0.7)
        assert stats.kstest(_host(draws)[:, column], law.cdf).pvalue > 1e-3
    single = _host(model.sample(convert(np.array(0.5, dtype=np.float32)), key))
    assert single.shape == ()
    assert single.dtype == np.float32
    lower = np.array([-0.5, 0.0])
    reported, status = model.censor(draws, lower_limit=convert(lower))
    np.testing.assert_array_equal(
        _host(reported), np.maximum(_host(draws), lower[None])
    )
    np.testing.assert_allclose(
        (_host(status) == -1).mean(0),
        stats.t.cdf(lower, 3.0, 0.1 + 2 * latent, 0.7),
        atol=0.012,
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_limits_that_overflow_when_standardized(native: Native, dtype: str) -> None:
    """The largest number can stand for an absent limit at any scale."""
    name, convert = native
    largest = np.finfo(dtype).max
    lower = np.array([largest, -largest, -largest, 0.0, 0.0], dtype=dtype)
    upper = np.array([0.0, 0.0, largest, largest, 0.0], dtype=dtype)
    status = np.array([-1, 2, 2, 1, 0], dtype=np.int32)
    observed = np.array([0, 0, 0, 0, np.inf], dtype=dtype)
    zero = np.zeros(5, dtype=dtype)
    model = CensoredStudentTObservation(df=4.0)

    def score(latent: Any, scale: Any) -> Any:  # noqa: ANN401
        return model.log_prob(
            latent,
            convert(observed),
            status=convert(status),
            lower_limit=convert(lower),
            upper_limit=convert(upper),
            scale=scale,
        )

    for spread in (0.99, 1e-3, 1e-30):
        scale = convert(np.full(5, spread, dtype=dtype))
        actual = _host(score(convert(zero), scale))
        half = np.log(0.5)
        np.testing.assert_allclose(actual[:3], [0.0, half, 0.0], atol=1e-6)
        assert np.isfinite(actual[3])
        assert actual[3] < -4 * 80
        assert np.isneginf(actual[4])
        # Below this, 1 / scale**2 itself overflows in float32.
        if name != "numpy" and spread > 1e-18:
            by_latent = _gradient(name, functools.partial(score, scale=scale), zero)
            by_scale = _gradient(
                name, lambda s: score(convert(zero), s), np.full(5, spread, dtype)
            )
            assert np.isfinite(by_latent).all()
            assert np.isfinite(by_scale).all()
            assert by_latent[[0, 2, 3, 4]].tolist() == [0.0] * 4


def test_far_readings_of_both_signs(native: Native) -> None:
    """The density is symmetric, also where the square of a reading overflows."""
    _name, convert = native
    size = np.array([1e9, 1e160, 1e300])
    model = CensoredStudentTObservation(df=4.0)
    zero = convert(np.zeros(3))
    above, below = (_host(model.log_prob(zero, convert(s * size))) for s in (1, -1))
    np.testing.assert_array_equal(above, below)
    # The density is a power law here: 12 / size**5 for four degrees of freedom.
    np.testing.assert_allclose(above, np.log(12.0) - 5 * np.log(size), rtol=1e-13)


def test_second_derivatives_of_tails_match_closed_forms() -> None:
    """Newton and Laplace methods need the curvature of censored readings."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = importlib.import_module("jax.experimental").enable_x64
    model = CensoredStudentTObservation(df=2.0)

    def score(limit: Any) -> Any:  # noqa: ANN401
        zero = jnp.zeros_like(limit)
        return model.log_prob(
            zero,
            zero,
            status=jnp.full(limit.shape, -1),
            lower_limit=limit,
            upper_limit=zero,
        )

    with enable():
        z = jnp.asarray([-200.0, -5.0, -0.01, 0.0, 0.01, 2.0])
        actual = jnp.diagonal(jax.hessian(lambda x: score(x).sum())(z))
    law = stats.t(2.0)
    z = np.asarray(z)
    ratio = np.exp(law.logpdf(z) - law.logcdf(z))
    expected = ratio * (-3 * z / (2 + z**2) - ratio)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_float32_samples_keep_the_extreme_tail(native: Native) -> None:
    """The Gamma draw behind a Student-t draw underflows for few degrees of freedom."""
    _name, convert = native
    draws = _host(
        CensoredStudentTObservation(df=0.1).sample(
            convert(np.zeros(1, dtype=np.float32)),
            RandomKey(seed=188, stream="tail"),
            sample_shape=(100_000,),
        )
    )[:, 0]
    assert draws.dtype == np.float32
    for limit in (1e10, 1e19, 1e30):
        expected = 2 * stats.t.sf(limit, 0.1)
        error = 4 * np.sqrt(expected / draws.size)
        assert abs((np.abs(draws) > limit).mean() - expected) < error
    assert np.isinf(draws).mean() < 5e-4


def test_channel_scores_equal_direct_scores() -> None:
    """A statistical model passes status, limits and a scale on to the law."""
    base, design = make_model()
    law = CensoredStudentTObservation(df=3.0, offset=-1.0)
    model = replace(base, channels=(ObservationChannel("assay", "signal", law),))
    reports: dict[str, Any] = {
        "status": STATUS,
        "lower_limit": LOWER,
        "upper_limit": UPPER,
    }
    data = {name: array[:3] for name, array in reports.items()}
    data["scale"] = np.array([0.3, 0.6, 0.9])
    key = RandomKey(seed=1, stream="forward")
    arguments = ({"rate": np.array(0.2)}, design, key, {"assay": OBSERVED[:3]})
    terms = model.log_prob(*arguments, cell_data={"assay": data})
    latent = np.exp(-0.2 * np.array([0.0, 0.5, 1.0]))
    np.testing.assert_array_equal(
        _host(terms["assay"]), law.log_prob(latent, OBSERVED[:3], **data)
    )
    with pytest.raises(ValueError, match="assay"):
        model.log_prob(*arguments)
