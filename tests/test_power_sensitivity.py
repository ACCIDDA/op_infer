"""Native power weights/CJS against independently integrated Gaussian posteriors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from op_infer.adapters.sensitivity import power_scaling_sensitivity
from op_infer.posterior import ArtifactReference

pytest.importorskip("arviz_stats")
DEFINITION = ArtifactReference.from_bytes(
    b"theta Lebesgue; Normal(0,1) prior; Normal(theta,.5) likelihood at y2",
    kind="power-test-v1",
)


def cjs_reference(
    mean: float,
    sd: float,
    perturbed_mean: float,
    perturbed_sd: float,
    bounds: tuple[float, float],
) -> float:
    """Integrate two analytic Gaussian CDFs, independently of empirical kernels."""
    lower, upper = bounds

    def integrand(x: float) -> float:
        p, q = (
            norm.cdf(x, loc=mean, scale=sd),
            norm.cdf(x, loc=perturbed_mean, scale=perturbed_sd),
        )
        mixture = (p + q) / 2
        return float(p * np.log2(p / mixture) + q * np.log2(q / mixture))

    numerator = quad(integrand, lower, upper, epsabs=1e-12, epsrel=1e-10)[0]
    denominator = quad(
        lambda x: (
            norm.cdf(x, loc=mean, scale=sd)
            + norm.cdf(x, loc=perturbed_mean, scale=perturbed_sd)
        ),
        lower,
        upper,
        epsabs=1e-12,
        epsrel=1e-10,
    )[0]
    return float(np.sqrt(numerator / denominator))


@pytest.mark.parametrize("component", ["prior", "likelihood"])
def test_gaussian_tilts_and_cjs_against_independent_closed_form(component: str) -> None:
    """Exact Gaussian power posteriors verify weights and CJS direction."""
    count = 100000
    draws = norm.ppf((np.arange(count) + 0.5) / count, loc=1.6, scale=np.sqrt(0.2))
    np.random.default_rng(734).shuffle(draws)
    values = draws.reshape(2, -1)
    log_factor = (
        norm.logpdf(values)
        if component == "prior"
        else norm.logpdf(2.0, loc=values, scale=0.5)
    )
    original = values.copy()
    alphas = (0.8, 1.2)
    result = power_scaling_sensitivity(
        values, log_factor, definition=DEFINITION, alphas=alphas
    )
    references = []
    for alpha, weights in zip(alphas, result[:2], strict=True):
        precision = alpha + 4 if component == "prior" else 1 + 4 * alpha
        mean = 8 / precision if component == "prior" else 8 * alpha / precision
        variance = 1 / precision
        weighted_mean = float(np.sum(weights * values))
        weighted_variance = float(np.sum(weights * (values - weighted_mean) ** 2))
        assert weighted_mean == pytest.approx(mean, abs=1e-3)
        assert weighted_variance == pytest.approx(variance, abs=1e-3)
        distance = max(
            cjs_reference(
                1.6,
                np.sqrt(0.2),
                mean,
                np.sqrt(variance),
                (float(values.min()), float(values.max())),
            ),
            cjs_reference(
                -1.6,
                np.sqrt(0.2),
                -mean,
                np.sqrt(variance),
                (-float(values.max()), -float(values.min())),
            ),
        )
        references.append(distance)
        assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)
        assert not weights.flags.writeable
    expected = (
        -references[0] / np.log2(alphas[0]) + references[1] / np.log2(alphas[1])
    ) / 2
    assert result.record.sensitivity.status == "available"
    assert result.record.sensitivity.value == pytest.approx(expected, rel=0.03)
    assert (
        result.record.lower_raw_tail.status
        == result.record.upper_raw_tail.status
        == "available"
    )
    np.testing.assert_array_equal(values, original)
    result.record.model_dump_json()


def test_exact_point_mass_and_constant_factor_do_not_fabricate_tail_fit() -> None:
    """Exact unchanged-distribution identities give zero with explicit tail limits."""
    values = np.random.default_rng(9).normal(size=(2, 1000))
    constant_factor = power_scaling_sensitivity(
        values, np.full_like(values, 12.0), definition=DEFINITION
    )
    assert constant_factor.record.sensitivity.value == 0
    assert (
        constant_factor.record.sensitivity.method == "exact-degenerate-power-identity"
    )
    assert constant_factor.record.lower_raw_tail.status == "undefined"
    assert "no tail variation" in str(constant_factor.record.lower_raw_tail.reason)
    np.testing.assert_array_equal(
        constant_factor.lower_weights, np.full_like(values, 1 / values.size)
    )
    constant_quantity = power_scaling_sensitivity(
        np.zeros_like(values), -0.5 * values**2, definition=DEFINITION
    )
    assert constant_quantity.record.sensitivity.value == 0
    assert constant_quantity.record.lower_raw_tail.status == "available"
    constant_quantity.record.model_dump_json()


def test_additive_log_density_constant_preserves_reading_and_input_identities() -> None:
    """A factor constant leaves the reading unchanged and its raw identity distinct."""
    values = np.random.default_rng(171).normal(size=(2, 2000))
    factor = -0.5 * values**2
    first = power_scaling_sensitivity(values, factor, definition=DEFINITION)
    shifted = power_scaling_sensitivity(values, factor + 2**20, definition=DEFINITION)
    np.testing.assert_allclose(
        first.lower_weights, shifted.lower_weights, rtol=1e-7, atol=1e-12
    )
    assert first.record.sensitivity.value == pytest.approx(
        shifted.record.sensitivity.value, rel=1e-7
    )
    assert first.record.log_component != shifted.record.log_component
    assert first.record.quantity == shifted.record.quantity


@pytest.mark.parametrize(
    "case", ["integer", "mask", "nonfinite", "shape", "draws", "alpha", "efficiency"]
)
def test_invalid_inputs_are_refused_without_filtering(case: str) -> None:
    """No unsupported sample or invalid perturbation is dropped to produce a number."""
    values = np.ones((2, 100))
    factor = -values
    if case == "integer":
        with pytest.raises(TypeError):
            power_scaling_sensitivity(
                values.astype(np.int64), factor, definition=DEFINITION
            )
    elif case == "mask":
        with pytest.raises(TypeError):
            power_scaling_sensitivity(
                np.ma.array(values, mask=False), factor, definition=DEFINITION
            )
    elif case == "nonfinite":
        values[0, 0] = np.nan
        with pytest.raises(ValueError, match="aligned finite arrays"):
            power_scaling_sensitivity(values, factor, definition=DEFINITION)
    elif case == "shape":
        with pytest.raises(ValueError, match="aligned finite arrays"):
            power_scaling_sensitivity(values, factor[:, :-1], definition=DEFINITION)
    elif case == "draws":
        with pytest.raises(ValueError, match="aligned finite arrays"):
            power_scaling_sensitivity(
                values[:, :5], factor[:, :5], definition=DEFINITION
            )
    elif case == "alpha":
        with pytest.raises(ValueError, match="aligned finite arrays"):
            power_scaling_sensitivity(
                values, factor, definition=DEFINITION, alphas=(1.0, 1.1)
            )
    else:
        with pytest.raises(ValueError, match="aligned finite arrays"):
            power_scaling_sensitivity(
                values, factor, definition=DEFINITION, relative_efficiency=0.0
            )
