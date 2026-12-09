"""Independent analytic controls for the scoped reporting summaries."""

import itertools

import numpy as np
import pytest
from scipy.stats import norm

from op_infer.reporting import (
    DirectionalRecord,
    directional_summary,
    simultaneous_ecdf_band,
    variance_reduction,
)
from op_infer.rng import RandomKey


def test_variance_reduction_preserves_aggregation_convention() -> None:
    """Average per-replicate variance ratios before transforming, not SD ratios."""
    base = np.array([-1.0, 1.0]) / np.sqrt(2)
    values = [variance_reduction(base * sd, 1) for sd in (0.5, 1.5)]
    assert values == pytest.approx([0.75, -1.25])
    assert np.mean(values) == pytest.approx(-0.25)
    with pytest.raises(ValueError, match="at least two"):
        variance_reduction([1], 1)


def test_directional_failures_nulls_and_sign_underflow() -> None:
    """Keep failures and nulls explicit and avoid multiplying tiny signed values."""
    pytest.importorskip("trade_study")
    rows = [
        DirectionalRecord("wrong", 1e-200, -1e-200, selected=True),
        DirectionalRecord("right", 1, 2, selected=True),
        DirectionalRecord("unselected", 1, 0, selected=False),
        DirectionalRecord("failed", 1, None, None, "failed"),
        DirectionalRecord("null", 0, 2, selected=True),
        DirectionalRecord("null_failed", 0, None, None, "failed"),
    ]
    result = directional_summary(rows)
    assert result["wrong_sign_selected"] == 1
    assert result["nonnull_selected"] == 2
    assert result["type_m_given_selected"] == pytest.approx(1.5)
    assert result["selection_fraction_bounds_with_failures"] == (0.5, 0.75)
    assert result["null_planned"] == 2
    assert result["null_failed"] == 1
    empty = directional_summary([rows[3]])
    assert empty["type_s_given_selected"] is None
    assert empty["type_m_given_selected"] is None
    with pytest.raises(ValueError, match="unique"):
        directional_summary([rows[0], rows[0]])
    with pytest.raises(ValueError, match="nonzero"):
        directional_summary([DirectionalRecord("zero", 1, 0, selected=True)])


def test_directional_normal_reference() -> None:
    """Conditioned Gaussian tail integrals independently specify Type S/M."""
    pytest.importorskip("trade_study")
    mu, cutoff = 0.5, 1.96
    draws = np.random.default_rng(731).normal(mu, 1, 50_000)
    rows = [
        DirectionalRecord(str(i), mu, float(x), bool(abs(x) > cutoff))
        for i, x in enumerate(draws)
    ]
    result = directional_summary(rows)
    left = norm.cdf(-cutoff - mu)
    right = norm.sf(cutoff - mu)
    power = left + right
    sign = left / power
    magnitude = (
        mu * right + norm.pdf(cutoff - mu) - mu * left + norm.pdf(-cutoff - mu)
    ) / (power * mu)
    selected = result["nonnull_selected"]
    assert abs(selected / len(rows) - power) < 6 * np.sqrt(
        power * (1 - power) / len(rows)
    )
    assert abs(result["wrong_sign_selected"] / selected - sign) < 6 * np.sqrt(
        sign * (1 - sign) / selected
    )
    assert abs(result["type_m_given_selected"] - magnitude) < 6 * result["type_m_mcse"]


def test_discrete_band_exact_null_and_point_mass() -> None:
    """Enumerate every equally likely binary-rank bank, including point masses."""
    key = RandomKey(seed=72, stream="reporting")
    template = simultaneous_ecdf_band([0, 1, 0, 1], key=key, support_size=2)
    assert template.null_cdf == (0.5, 1)
    admitted = 0
    for bank in itertools.product((0, 1), repeat=4):
        difference = np.array([bank.count(0) / 4 - 0.5, 0])
        admitted += bool(
            np.all(difference >= template.lower)
            and np.all(difference <= template.upper)
        )
    assert admitted / 16 >= 0.95
    mass = simultaneous_ecdf_band([0] * 20, key=key, support_size=2)
    assert mass.difference[0] == 0.5
    assert mass.difference[0] > mass.upper[0]
    replay = simultaneous_ecdf_band([0, 1, 0, 1], key=key, support_size=2)
    assert replay == template


def test_continuous_band_reference() -> None:
    """Compare the envelope with an independent public ArviZ implementation."""
    reference = pytest.importorskip("arviz_stats.ecdf_utils")
    key = RandomKey(seed=991, stream="reporting-reference")
    grid = (0.1, 0.3, 0.5, 0.7, 0.9)
    values = np.linspace(0.01, 0.99, 100)
    result = simultaneous_ecdf_band(values, key=key, grid=grid, simulations=1000)
    probability = reference.simulate_confidence_bands(
        100, 1, np.array(grid), 0.95, 1000, key.numpy_generator()
    )
    lower, upper = reference.get_pointwise_confidence_band(
        probability, 100, np.array(grid)
    )
    # Reference uses linear quantiles; our higher order statistic is conservative.
    assert np.max(np.abs(np.array(result.lower) - (lower - np.array(grid)))) <= 0.02
    assert np.max(np.abs(np.array(result.upper) - (upper - np.array(grid)))) <= 0.02


def test_ecdf_refuses_invalid_support_and_work() -> None:
    """Refuse unsupported inputs before simulating the reference envelope."""
    key = RandomKey(seed=1, stream="reporting")
    with pytest.raises(ValueError, match="support"):
        simultaneous_ecdf_band([0.1, 1], key=key, support_size=2)
    with pytest.raises(ValueError, match="max_work"):
        simultaneous_ecdf_band([0, 1], key=key, max_work=1)
    with pytest.raises(ValueError, match="nondegenerate"):
        simultaneous_ecdf_band([0, 1], key=key, grid=(0, 1))


@pytest.mark.parametrize(
    ("values", "expected_mean", "expected_se"),
    [
        ((1e200, 2e200), 1.5e200, 5e199),
        ((1e308, 1e308), 1e308, 0.0),
    ],
)
def test_type_m_avoids_finite_factor_overflow(
    values: tuple[float, float], expected_mean: float, expected_se: float
) -> None:
    """Finite factor averages and standard errors must remain representable."""
    pytest.importorskip("trade_study")
    rows = [
        DirectionalRecord(str(i), 1, x, selected=True) for i, x in enumerate(values)
    ]
    with np.errstate(over="raise", invalid="raise"):
        result = directional_summary(rows)
    assert result["type_m_given_selected"] == pytest.approx(expected_mean)
    assert result["type_m_mcse"] == pytest.approx(expected_se)
