"""Independent observation equations, censoring, masks and sampling moments."""

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import integrate, stats

from op_infer.observe import (
    BinnedNormalObservation,
    CensoredNormalObservation,
    IIDObservation,
)
from op_infer.rng import RandomKey


@pytest.mark.parametrize(
    ("model", "latent", "mean", "variance"),
    [
        (IIDObservation(family="normal", scale=0.4), 1.0, 1.0, 0.16),
        (
            IIDObservation(family="lognormal", scale=0.4),
            0.3,
            math.exp(0.38),
            math.expm1(0.16) * math.exp(0.76),
        ),
        (IIDObservation(family="poisson"), 2.0, 2.0, 2.0),
        (IIDObservation(family="nb2", concentration=3.0), 2.0, 2.0, 2 + 4 / 3),
        (IIDObservation(family="binomial", trials=10), 0.3, 3.0, 2.1),
        (
            IIDObservation(family="beta_binomial", trials=10, concentration=4.0),
            0.3,
            3.0,
            2.1 * 14 / 5,
        ),
        (
            IIDObservation(family="bernoulli", sensitivity=0.8, specificity=0.9),
            0.3,
            0.31,
            0.31 * 0.69,
        ),
    ],
)
def test_sampling_moments_and_simulate_then_score(
    model: IIDObservation, latent: float, mean: float, variance: float
) -> None:
    """Independent moments expose reversed NB probabilities and beta concentration."""
    location = np.asarray(latent)
    key = RandomKey(seed=73, stream="measurements")
    draws = model.sample(location, key, sample_shape=(30000,))
    np.testing.assert_array_equal(
        draws, model.sample(location, key, sample_shape=(30000,))
    )
    assert abs(draws.mean() - mean) < 6 * math.sqrt(variance / len(draws))
    assert abs(draws.var() - variance) < 0.08 * variance
    assert np.isfinite(model.log_prob(location, draws)).all()


def test_mask_affine_map_and_exact_normal_equation() -> None:
    """Missing NaNs contribute zero and observed zeros remain observations."""
    model = IIDObservation(family="normal", scale=0.5, offset=1.0, slope=2.0)
    latent = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, float("nan"), 3.0])
    mask = np.array([True, False, True])
    result = model.log_prob(latent, y, mask=mask)
    expected = stats.norm.logpdf(y[mask], loc=(1 + 2 * latent)[mask], scale=0.5)
    np.testing.assert_allclose(result[mask], expected)
    assert result[1] == 0
    with pytest.raises(ValueError, match="mask"):
        model.log_prob(latent, y, mask=np.array([1, 0, 1]))
    with pytest.raises(ValueError, match="mask"):
        model.log_prob(latent, y, mask=np.array([True]))


def test_censoring_scores_probability_mass_and_replays_clipping() -> None:
    """Two tails and the interior integrate to one on an independent Normal law."""
    model = IIDObservation(
        family="normal", scale=2.0, lower_limit=-1.0, upper_limit=3.0
    )
    x = np.array([0.0, 0.0, 0.0])
    y = np.array([-1.0, 0.0, 3.0])
    expected = np.array(
        [stats.norm.logcdf(-0.5), stats.norm.logpdf(0, scale=2), stats.norm.logsf(1.5)]
    )
    np.testing.assert_allclose(model.log_prob(x, y), expected)
    assert np.isneginf(model.log_prob(np.array(0.0), np.array(-2.0)))
    draws = model.sample(
        np.array(0.0), RandomKey(seed=1, stream="s"), sample_shape=(30000,)
    )
    assert draws.min() == -1
    assert draws.max() == 3
    assert abs(np.mean(draws == -1) - stats.norm.cdf(-0.5)) < 0.015
    assert abs(np.mean(draws == 3) - stats.norm.sf(1.5)) < 0.01
    with pytest.raises(ValidationError):
        IIDObservation(family="poisson", lower_limit=0.0)
    with pytest.raises(ValidationError):
        IIDObservation(family="normal", lower_limit=1.0, upper_limit=0.0)


def test_counts_reject_fractional_and_out_of_support_measurements() -> None:
    """Invalid observed values are impossible rather than generalized densities."""
    for family in ["poisson", "nb2", "binomial", "beta_binomial", "bernoulli"]:
        model = IIDObservation(family=family, trials=4)  # type: ignore[arg-type]
        assert np.isneginf(
            model.log_prob(np.array(0.5), np.array([-0.5, 0.5, -1.0]))
        ).all()
    model = IIDObservation(family="nb2")
    np.testing.assert_array_equal(
        model.log_prob(np.array(0.0), np.array([0.0, 1.0])), [0.0, -np.inf]
    )
    assert (
        IIDObservation(family="normal").reference
        != IIDObservation(family="normal", scale=2.0).reference
    )


@pytest.mark.parametrize(
    "cutpoints", [(), (1.0, 1.0), (2.0, 1.0), (np.inf,), (np.nan,)]
)
def test_binned_normal_requires_a_finite_ordered_partition(
    cutpoints: tuple[float, ...],
) -> None:
    """An immutable, nonempty partition identifies one generative measurement law."""
    with pytest.raises(ValidationError):
        BinnedNormalObservation(cutpoints=cutpoints)


def test_binned_normal_masses_shapes_masks_and_identity() -> None:
    """Irregular bins integrate to one and affine coordinates keep their meaning."""
    model = BinnedNormalObservation(
        cutpoints=(-1.0, 0.2, 3.0), scale=0.7, offset=0.3, slope=2.0
    )
    latent = np.array([[-1.0], [0.0], [1.0]])
    codes = np.arange(4)
    masses = np.exp(model.log_prob(latent, codes))
    expected = np.diff(
        stats.norm.cdf(
            [-np.inf, -1.0, 0.2, 3.0, np.inf], loc=0.3 + 2 * latent, scale=0.7
        ),
        axis=-1,
    )
    np.testing.assert_allclose(masses, expected, rtol=1e-9, atol=1e-16)
    np.testing.assert_allclose(masses.sum(-1), 1.0)
    invalid = np.array([-1.0, 0.5, 4.0, np.inf, np.nan])
    assert np.isneginf(model.log_prob(np.array(0.0), invalid)).all()
    np.testing.assert_array_equal(
        model.log_prob(np.full(5, np.nan), invalid, mask=np.zeros(5, dtype=bool)), 0.0
    )
    with pytest.raises(TypeError, match="codes"):
        model.log_prob(np.array(0.0), np.ones((), dtype=bool))
    with pytest.raises(TypeError, match="latent"):
        model.log_prob(np.array(0), codes)
    with pytest.raises(ValueError, match="mask"):
        model.log_prob(latent, codes, mask=np.array([True]))
    with pytest.raises(ValueError, match="mask"):
        model.log_prob(np.array(0.0), codes, mask=np.ones(4))
    changes: list[dict[str, object]] = [
        {"cutpoints": (-1.0, 0.2, 3.1)},
        {"scale": 0.8},
        {"offset": 0.4},
        {"slope": 3.0},
    ]
    for changed in changes:
        assert model.reference != model.model_copy(update=changed).reference
    assert (
        model.reference
        == BinnedNormalObservation.model_validate_json(
            model.model_dump_json()
        ).reference
    )


@pytest.mark.parametrize(
    "bounds", [(-41.0, -40.0), (40.0, 41.0), (12.0, 12.00001), (-0.00001, 0.00001)]
)
def test_binned_normal_extreme_and_narrow_interval_reference(
    bounds: tuple[float, float],
) -> None:
    """Scaled quadrature avoids both CDF cancellation and reference underflow."""
    left, right = bounds
    midpoint = (left + right) / 2
    reference_scale = stats.norm.logpdf(midpoint)
    integral = integrate.quad(
        lambda z: np.exp(stats.norm.logpdf(z) - reference_scale),
        left,
        right,
        epsabs=1e-13,
    )[0]
    expected = reference_scale + np.log(integral)
    model = BinnedNormalObservation(cutpoints=bounds)
    actual = model.log_prob(np.array(0.0), np.array(1))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-10)


def test_binned_normal_sampling_quantizes_same_draws_and_scores_frequencies() -> None:
    """Independent Normal draws produce the predicted frequency in every bin."""
    model = BinnedNormalObservation(cutpoints=(-0.5, 0.2, 1.0), scale=0.7)
    location = np.array([0.0, 0.5])
    key = RandomKey(seed=291, stream="quantized-sensor")
    draws = model.sample(location, key, sample_shape=(30000,))
    continuous = IIDObservation(family="normal", scale=0.7).sample(
        location, key, sample_shape=(30000,)
    )
    np.testing.assert_array_equal(
        draws, np.searchsorted(model.cutpoints, continuous, side="right")
    )
    assert draws.dtype == location.dtype
    for code in range(4):
        probability = np.exp(model.log_prob(location, np.array(code)))
        np.testing.assert_allclose((draws == code).mean(0), probability, atol=0.01)
    assert np.isfinite(model.log_prob(location, draws)).all()
    # A one-cutpoint partition is valid and has only its two open tails.
    binary = BinnedNormalObservation(cutpoints=(0.0,))
    np.testing.assert_allclose(
        np.exp(binary.log_prob(np.array(0.0), np.arange(2))), 0.5
    )
    assert binary.sample(np.array(0.0), key, sample_shape=(2, 3)).shape == (2, 3)
    with pytest.raises(ValueError, match="shape"):
        binary.sample(np.array(0.0), key, sample_shape=(-1,))
    # At this precision these nondegenerate Normal draws all round to the edge.
    at_edge = BinnedNormalObservation(cutpoints=(1.0,), scale=1e-30)
    np.testing.assert_array_equal(
        at_edge.sample(np.array(1.0), key, sample_shape=(8,)), 1.0
    )


def censored_reference(
    grid: dict[str, np.ndarray[Any, Any]],
    mean: np.ndarray[Any, Any],
    sd: float | np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Score each report with SciPy logpdf, logcdf or logsf, reflecting intervals."""
    status, y, lower, upper = (
        grid[k] for k in ("status", "observed", "lower", "upper")
    )
    law = stats.norm(mean, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        interval = np.where(
            lower > mean,
            law.logsf(lower) + np.log1p(-np.exp(law.logsf(upper) - law.logsf(lower))),
            law.logcdf(upper)
            + np.log1p(-np.exp(law.logcdf(lower) - law.logcdf(upper))),
        )
    return np.select(
        [status == 0, status == -1, status == 1, status == 2],
        [law.logpdf(y), law.logcdf(lower), law.logsf(upper), interval],
        np.nan,
    )


CENSORED_GRID = {
    "status": np.array([0, 0, -1, -1, 1, 1, 2, 2, 2, 0, -1, 1]),
    "observed": np.array(
        [0.5, -0.2, np.nan, 7.0, np.nan, 0.0, np.nan, np.nan, 3.0, 2.0, 0, 0]
    ),
    "lower": np.array(
        [-0.2, -0.2, -0.3, 1.0, np.nan, 9.0, -0.5, 12.0, -30.0, 2.0, -25.0, 0.0]
    ),
    "upper": np.array(
        [np.nan, 1.0, np.nan, 2.0, 0.4, 9.5, 0.5, 12.5, -29.0, 3.0, 0.0, 25.0]
    ),
    "latent": np.array([0.1, 0.0, 0.2, -0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
}


def test_censored_normal_matches_scipy_on_a_mixed_grid() -> None:
    """Exact values at a limit stay exact; each code uses its own per-cell limit."""
    model = CensoredNormalObservation(scale=0.5, offset=0.2, slope=2.0)
    grid = CENSORED_GRID
    actual = model.log_prob(
        grid["latent"],
        grid["observed"],
        status=grid["status"],
        lower_limit=grid["lower"],
        upper_limit=grid["upper"],
    )
    expected = censored_reference(grid, 0.2 + 2.0 * grid["latent"], 0.5)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    # A quantified value equal to its limit is a density, not tail mass.
    assert actual[1] == stats.norm.logpdf(-0.2, loc=0.2, scale=0.5)
    # Without status every cell is exact and matches the uncensored IID law.
    plain = IIDObservation(family="normal", scale=0.5, offset=0.2, slope=2.0)
    y = np.array([0.0, 1.5, -3.0])
    np.testing.assert_array_equal(
        model.log_prob(np.zeros(3), y), plain.log_prob(np.zeros(3), y)
    )


def test_censored_normal_masks_invalid_cells_and_validation() -> None:
    """Masked NaNs are zero; unknown codes, empty intervals and NaN limits are not."""
    model = CensoredNormalObservation(scale=0.5)
    nan = np.nan
    status = np.array([0, -1, 2, 2, 5, -1, 1, 0, 0])
    observed = np.array([nan, nan, nan, nan, 0.0, nan, nan, nan, 0.0])
    lower = np.array([nan, nan, 1.0, nan, 0.0, np.inf, nan, nan, nan])
    upper = np.array([nan, nan, 1.0, nan, 0.0, nan, -np.inf, nan, nan])
    mask = np.array([False, False, True, True, True, True, True, True, True])
    result = model.log_prob(
        np.zeros(9),
        observed,
        mask=mask,
        status=status,
        lower_limit=lower,
        upper_limit=upper,
    )
    np.testing.assert_array_equal(result[:2], 0.0)
    assert np.isneginf(result[2])  # empty interval
    assert np.isnan(result[3])  # missing interval limit
    assert np.isneginf(result[4])  # unknown status code
    assert result[5] == 0.0  # left-censored below +inf carries no information
    assert result[6] == 0.0  # right-censored above -inf carries no information
    assert np.isnan(result[7])  # missing exact value
    assert np.isneginf(model.log_prob(np.array([np.inf]), np.array([0.0]))).all()
    limits = {"lower_limit": np.zeros(2), "upper_limit": np.ones(2)}
    with pytest.raises(TypeError, match="status"):
        model.log_prob(np.zeros(2), np.zeros(2), status=np.zeros(2), **limits)
    with pytest.raises(TypeError, match="lower_limit"):
        model.log_prob(
            np.zeros(2),
            np.zeros(2),
            status=np.zeros(2, dtype=int),
            lower_limit=np.zeros(2, dtype=int),
            upper_limit=np.ones(2),
        )
    for partial in (
        {"status": np.array([0, -1])},
        {"status": np.array([0, -1]), "lower_limit": np.zeros(2)},
        {"status": np.array([0, 1]), "upper_limit": np.zeros(2)},
        limits,
    ):
        with pytest.raises(ValueError, match="supplied together"):
            model.log_prob(np.zeros(2), np.zeros(2), **partial)
    with pytest.raises(ValueError, match="lower_limit < upper_limit"):
        model.censor(np.zeros(2), lower_limit=np.zeros(2), upper_limit=np.zeros(2))
    with pytest.raises(TypeError, match="scale"):
        model.log_prob(np.zeros(2), np.zeros(2), scale=0.5)
    with pytest.raises(ValueError, match="mask"):
        model.log_prob(np.zeros(2), np.zeros(2), mask=np.array([True]))
    with pytest.raises(ValidationError):
        CensoredNormalObservation(scale=0.0)
    with pytest.raises(ValueError, match="Normal"):
        IIDObservation(family="poisson").log_prob(
            np.ones(2), np.ones(2), scale=np.ones(2)
        )


def test_censored_normal_reference_and_traced_scale_digests() -> None:
    """New law has its own kind; existing IID digests and values stay unchanged."""
    model = CensoredNormalObservation(scale=0.5)
    assert model.reference.kind == "censored-normal-observation-v1"
    assert model.reference != model.model_copy(update={"scale": 0.6}).reference
    assert (
        model.reference
        == CensoredNormalObservation.model_validate_json(
            model.model_dump_json()
        ).reference
    )
    clipped = IIDObservation(family="normal", scale=2.0, lower_limit=-1.0)
    y = np.array([-1.0, 0.5, 3.0])
    np.testing.assert_allclose(
        clipped.log_prob(np.zeros(3), y, scale=np.array([2.0, 1.0, 0.5])),
        [
            stats.norm.logcdf(-0.5),
            stats.norm.logpdf(0.5, scale=1.0),
            stats.norm.logpdf(3.0, scale=0.5),
        ],
    )
    np.testing.assert_array_equal(
        clipped.log_prob(np.zeros(3), y, scale=np.array(2.0)),
        clipped.log_prob(np.zeros(3), y),
    )
    assert np.isneginf(
        clipped.log_prob(np.zeros(2), np.zeros(2), scale=np.array([0.0, -1.0]))
    ).all()


def test_censor_reports_status_and_matches_sampling_frequencies() -> None:
    """Per-cell limits produce the predicted censored fractions and clipped values."""
    model = CensoredNormalObservation(scale=0.7, offset=0.1)
    latent = np.array([0.0, 0.5, -0.4])
    lower = np.array([-0.5, 0.0, -1.0])
    upper = np.array([np.inf, 1.0, 0.0])
    key = RandomKey(seed=144, stream="assay")
    draws = model.sample(latent, key, sample_shape=(40000,))
    reference = IIDObservation(family="normal", scale=0.7, offset=0.1).sample(
        latent, key, sample_shape=(40000,)
    )
    np.testing.assert_array_equal(draws, reference)
    observed, status = model.censor(draws, lower_limit=lower, upper_limit=upper)
    assert status.dtype == np.int32
    np.testing.assert_array_equal(observed[status == 0], draws[status == 0])
    np.testing.assert_array_equal(observed, np.clip(draws, lower, upper))
    mean = 0.1 + latent
    for code, probability in [
        (-1, stats.norm.cdf(lower, mean, 0.7)),
        (1, stats.norm.sf(upper, mean, 0.7)),
    ]:
        np.testing.assert_allclose((status == code).mean(0), probability, atol=0.01)
        np.testing.assert_allclose(
            np.exp(
                model.log_prob(
                    latent,
                    observed[0],
                    status=np.full(3, code),
                    lower_limit=lower,
                    upper_limit=upper,
                )
            ),
            probability,
            rtol=1e-12,
        )
    terms = model.log_prob(
        latent, observed, status=status, lower_limit=lower, upper_limit=upper
    )
    assert np.isfinite(terms).all()


def test_censored_normal_grid_posterior_is_calibrated_with_mass_at_limits() -> None:
    """Exact grid posteriors from simulated mixed reports give uniform PIT values.

    About half the reports carry point mass at a per-observation limit. Scoring
    those reports as exact readings at the limit is a sensitivity control.
    """
    model = CensoredNormalObservation(scale=0.6)
    grid = np.linspace(-6.0, 6.0, 4001)
    lower = np.array([-0.3, 0.0, 0.4, 0.2])
    rng = np.random.default_rng(144)
    pit: list[float] = []
    naive: list[float] = []
    censored = 0
    for replicate in range(400):
        theta = rng.normal()
        draws = model.sample(
            np.full(4, theta), RandomKey(seed=replicate, stream="calibration")
        )
        observed, status = model.censor(draws, lower_limit=lower)
        censored += int((status != 0).sum())
        for codes, out in [(status, pit), (np.zeros_like(status), naive)]:
            terms = model.log_prob(
                grid[:, None],
                observed,
                status=codes,
                lower_limit=lower,
                upper_limit=np.full(4, np.inf),
            ).sum(-1) + stats.norm.logpdf(grid)
            weights = np.exp(terms - terms.max())
            cdf = np.cumsum(weights) / weights.sum()
            out.append(float(np.interp(theta, grid, cdf)))
    assert 0.3 < censored / 1600 < 0.7
    assert stats.kstest(pit, "uniform").pvalue > 0.01
    assert stats.kstest(naive, "uniform").pvalue < 1e-6
