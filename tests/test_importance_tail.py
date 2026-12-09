"""Analytic Pareto-family references detect reversed importance-tail diagnostics."""

import numpy as np
import pytest

from op_infer.adapters.arviz import importance_pareto_k

pytest.importorskip("arviz_stats.base")


@pytest.mark.parametrize("shape", [0.5, -1.0])
def test_importance_tail_matches_known_generalized_pareto(shape: float) -> None:
    """Fixed quantiles have known upper-tail shape, unlike reciprocal weights."""
    probability = (np.arange(8192, dtype=np.float64) + 0.5) / 8192
    weights = (1 - probability) ** (-shape) if shape > 0 else probability
    logw = np.log(weights)
    estimate = importance_pareto_k(logw)
    assert abs(estimate - shape) < 0.15
    assert abs(importance_pareto_k(logw + 5000) - estimate) < 1e-8
    assert abs(importance_pareto_k(np.r_[logw, -np.inf]) - shape) < 0.15


def test_invalid_importance_weights_are_not_filtered() -> None:
    """Invalid and wholly zero weights fail rather than changing the sample bank."""
    for values in (np.full(25, -np.inf), np.r_[np.zeros(24), np.nan], np.ones(24)):
        with pytest.raises(ValueError, match="valid log weights"):
            importance_pareto_k(values)
