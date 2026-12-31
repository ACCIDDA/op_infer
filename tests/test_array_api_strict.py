"""CPU standard-conformance slice with explicit statistical lowering boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from array_api_compat import array_namespace

from op_infer.identify import gaussian_mean_information
from op_infer.observe import IIDObservation
from op_infer.posterior import Coordinate, Posterior, SampledVariable
from op_infer.priors import JointPrior, Normal, PriorParameter
from tests.test_identify import _context
from tests.test_provenance import provenance

strict = pytest.importorskip("array_api_strict")


@pytest.mark.parametrize("version", ["2024.12", "2025.12"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_strict_masked_gaussian_information(version: str, dtype: str) -> None:
    """Masked NaNs and unequal noise give independently known information."""
    with strict.ArrayAPIStrictFlags(
        api_version=version,
        enabled_extensions=(),
        boolean_indexing=False,
        data_dependent_shapes=False,
    ):
        native = getattr(strict, dtype)
        values = strict.asarray(
            [[[1.0, 2.0]], [[3.0, 4.0]], [[np.nan, np.nan]]], dtype=native
        )
        sigma = strict.asarray([[2.0], [1.0], [np.nan]], dtype=native)
        mask = strict.asarray([[True], [True], [False]], dtype=strict.bool)
        result = gaussian_mean_information(values, sigma, context=_context(), mask=mask)
        assert array_namespace(result.matrix) is strict
        assert getattr(result.matrix, "dtype", None) == native
        assert getattr(result.matrix, "device", None) == values.device
        np.testing.assert_allclose(
            np.asarray(result.matrix), [[9.25, 12.5], [12.5, 17.0]], rtol=3e-6
        )
        assert bool(result.valid)
        assert int(np.asarray(result.n_observed)) == 2


@pytest.mark.parametrize("version", ["2024.12", "2025.12"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_strict_posterior_preserves_native_payloads(version: str, dtype: str) -> None:
    """Construction preserves weighted draws and does not discard nonfinite cells."""
    with strict.ArrayAPIStrictFlags(
        api_version=version,
        enabled_extensions=(),
        boolean_indexing=False,
        data_dependent_shapes=False,
    ):
        native = getattr(strict, dtype)
        values = strict.asarray([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]], dtype=native)
        weights = strict.asarray(
            [[0.0, -1.0, -2.0], [-3.0, -4.0, -np.inf]], dtype=native
        )
        result = Posterior(
            draws=(SampledVariable("rate", values),),
            sample_stats=(SampledVariable("log_weight", weights),),
            coordinates=(
                Coordinate(name="chain", labels=(0, 1)),
                Coordinate(name="draw", labels=(0, 1, 2)),
            ),
            provenance=provenance(),
        )
        result.validate()
        assert result.draws[0].values is values
        assert result.log_weights is weights
        assert weights is not None
        assert array_namespace(result.draws[0].values) is strict
        assert bool(strict.isnan(values[0, 1]))
        assert float(weights[1, 2]) == -np.inf


@pytest.mark.parametrize("version", ["2024.12", "2025.12"])
def test_strict_distribution_lowerings_are_explicitly_unqualified(version: str) -> None:
    """A generic array namespace does not imply native distributions or RNG."""
    with strict.ArrayAPIStrictFlags(
        api_version=version,
        enabled_extensions=(),
        boolean_indexing=False,
        data_dependent_shapes=False,
    ):
        value = strict.asarray([0.0, 1.0], dtype=strict.float64)
        prior = JointPrior(
            parameters=(PriorParameter(name="rate", distribution=Normal()),)
        )
        with pytest.raises(TypeError, match="Only NumPy, JAX and Torch"):
            prior.log_prob({"rate": value})
        with pytest.raises(TypeError, match="Only NumPy, JAX and Torch"):
            IIDObservation(family="normal", scale=1.0).log_prob(value, value)
