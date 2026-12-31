"""Independent root and quadrature controls for the restricted smoke reference."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.optimize import brentq

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load only the independent NumPy/SciPy example; no solver or inference backend."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return importlib.import_module("synthetic_smoke_reference")


def test_bisection_matches_independent_scalar_roots(reference: ModuleType) -> None:
    """Check the analytic limit and scalar brentq over ordinary/tail inputs."""
    products = np.asarray((0.0, 1e-12, 0.01, 0.75, 2.0, 100.0))
    np.testing.assert_array_equal(reference.log_root(products, kappa=0.0), -products)
    expected = np.asarray(
        [
            brentq(
                lambda u, value=value: u + 0.75 * np.exp(u) - 0.75 + value, -value, 0.0
            )
            if value
            else 0.0
            for value in products
        ]
    )
    np.testing.assert_allclose(reference.log_root(products), expected, atol=2e-12)


def test_grid_quadrature_recovers_independent_gaussian_moments(
    reference: ModuleType,
) -> None:
    """A separable known density verifies axes, normalization and centered moments."""
    mu = np.linspace(-8.0, 8.0, 513)
    origin = np.linspace(-10.0, 10.0, 513)
    density = -0.5 * mu[:, None] ** 2 - 0.5 * origin[None, :] ** 2 - np.log(2 * np.pi)
    result = reference.integrate_grid(mu, origin, density)
    assert abs(result["log_evidence"]) < 1e-12
    assert abs(result["mu_mean"]) < 1e-12
    assert abs(result["origin_mean"]) < 1e-12
    assert abs(result["mu_sd"] - 1) < 1e-12
    assert abs(result["origin_sd"] - 1) < 1e-12
    assert abs(result["covariance"]) < 1e-12


@pytest.mark.parametrize("product", [-1.0, np.inf, np.nan])
def test_invalid_root_domain_refused(reference: ModuleType, product: float) -> None:
    """No invalid numerical input becomes an apparently valid reference."""
    with pytest.raises(ValueError, match="finite nonnegative"):
        reference.log_root(np.asarray([product]))
