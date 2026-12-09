"""Independent analytic target checks for the native-version qualification fixture."""

import importlib
from pathlib import Path
from typing import Never

import numpy as np
import pytest


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_gaussian_reference_matches_closed_form(count: int) -> None:
    """A rank-one conjugate update independently checks precision inversion."""
    pytest.importorskip("torch")
    pytest.importorskip("sbi")
    fixture = importlib.import_module("examples.npe_gaussian_reference")
    data = np.linspace(-0.7, 1.1, count)
    mean, covariance = fixture.gaussian_posterior(data)
    a = np.array([1.0, 0.3])
    expected_covariance = np.eye(2) - count * np.outer(a, a) / (1 + 1.09 * count)
    expected_mean = a * data.sum() / (1 + 1.09 * count)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-14)
    np.testing.assert_allclose(mean, expected_mean, atol=1e-14)


def test_conditional_failures_retain_all_attempts(tmp_path: Path) -> None:
    """Expected sampler failures must not erase later qualification attempts."""
    pytest.importorskip("torch")
    pytest.importorskip("sbi")
    fixture = importlib.import_module("examples.npe_gaussian_reference")

    class FailingSampler:
        def sample(self, *_args: object, **_kwargs: object) -> Never:
            msg = "injected sampling failure"
            raise ValueError(msg)

    rows = fixture.conditional_cases(FailingSampler(), tmp_path)
    assert len(rows) == 9
    assert all(row["status"] == "failed" and not row["passed"] for row in rows)
    assert len(list(tmp_path.glob("conditional-*.input.npz"))) == 9
    assert not list(tmp_path.glob("conditional-[0-9].npz"))
