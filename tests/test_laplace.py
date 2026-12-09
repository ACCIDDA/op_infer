"""Independent Gaussian geometry and retained failure controls for mode proposals."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from op_infer.laplace import fit_laplace_proposal


def _fit(directory: Path, **kwargs: Any) -> Any:  # noqa: ANN401 -- controlled fault injection
    def objective(x: np.ndarray[Any, Any]) -> float:
        assert (directory / "plan.json").is_file()
        return float(0.5 * np.sum((x - 0.25) ** 2))

    def gradient(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return x - 0.25

    def hessian(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        return np.eye(len(x))

    options: dict[str, Any] = {
        "objective": objective,
        "gradient": gradient,
        "hessian": hessian,
        "start": (0.0,),
        "bounds": ((-2.0, 2.0),),
        "target_identity": "synthetic-gaussian",
        "coordinate_identity": "identity-R",
        "derivative_identity": "analytic-quadratic",
        "attempt_id": "attempt-1",
        "directory": directory,
    }
    options.update(kwargs)
    return fit_laplace_proposal(**options)


def test_gaussian_mode_native_density_and_untruncated_draws(tmp_path: Path) -> None:
    """Search bounds do not silently truncate the normalized proposal."""
    fitted = _fit(tmp_path, bounds=((0.0, 0.5),))
    assert fitted.record.status == "constructed"
    assert fitted.proposal is not None
    geometry = np.load(tmp_path / "geometry.npz")
    np.testing.assert_allclose(geometry["mode"], [0.25], atol=1e-12)
    points = np.array([[-1.0], [0.0], [2.0]])
    np.testing.assert_allclose(
        fitted.proposal.logpdf(points), stats.norm.logpdf(points[:, 0], 0.25, 1.0)
    )
    draws = fitted.proposal.sample(np.random.default_rng(52), 4096)
    assert draws.shape == (4096, 1)
    assert np.any(draws < 0.0)
    assert np.any(draws > 0.5)
    assert abs(float(draws.mean()) - 0.25) < 0.06
    record = json.loads((tmp_path / "result.json").read_text())
    assert record["proposal_identity"] == fitted.proposal.identity
    with pytest.raises(ValueError, match="fresh empty"):
        _fit(tmp_path)


def test_projected_boundary_convergence_is_not_a_stationary_mode(
    tmp_path: Path,
) -> None:
    """A converged bound-constrained optimizer must still pass the full gradient."""
    result = _fit(tmp_path, bounds=((-2.0, 0.0),))
    assert result.record.optimizer_success
    assert result.proposal is None
    assert "Full gradient" in result.record.reason
    assert (tmp_path / "geometry.npz").is_file()


@pytest.mark.parametrize("curvature", [-1.0, 0.0, float("nan")])
def test_bad_hessian_retains_geometry_without_repair(
    tmp_path: Path, curvature: float
) -> None:
    """Invalid curvature leaves raw evidence and never invents a proposal."""
    result = _fit(tmp_path, hessian=lambda x: np.full((len(x), len(x)), curvature))
    assert result.record.status == "failed"
    assert result.proposal is None
    assert (tmp_path / "geometry.npz").is_file()
    assert (tmp_path / "result.json").is_file()


def test_expected_failure_and_programming_fault_keep_plan(tmp_path: Path) -> None:
    """Expected refusals are recorded; unexpected faults propagate after planning."""

    def expected(_x: np.ndarray[Any, Any]) -> float:
        msg = "synthetic numerical refusal"
        raise FloatingPointError(msg)

    failed = _fit(tmp_path / "expected", objective=expected)
    assert failed.record.status == "failed"
    assert "synthetic numerical refusal" in failed.record.reason

    def unexpected(_x: np.ndarray[Any, Any]) -> float:
        msg = "programming fault"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="programming fault"):
        _fit(tmp_path / "unexpected", objective=unexpected)
    assert (tmp_path / "unexpected" / "plan.json").is_file()
    assert not (tmp_path / "unexpected" / "result.json").exists()


def test_ill_conditioned_and_asymmetric_geometry_are_not_stabilized(
    tmp_path: Path,
) -> None:
    """Conditioning and symmetry refusals retain their original matrices."""
    for label, matrix in (
        ("condition", np.diag([1.0, 1e-14])),
        ("asymmetry", np.array([[1.0, 0.1], [0.0, 1.0]])),
    ):
        result = _fit(
            tmp_path / label,
            start=(0.0, 0.0),
            bounds=((-2.0, 2.0),) * 2,
            hessian=lambda _x, matrix=matrix: matrix,
        )
        assert result.proposal is None
        assert result.record.status == "failed"


def test_correlated_gaussian_precision_is_a_normalized_native_law(
    tmp_path: Path,
) -> None:
    """A non-diagonal precision checks the full multivariate construction."""
    mean = np.array([0.4, -0.2])
    precision = np.array([[2.0, 0.3], [0.3, 1.0]])
    fitted = _fit(
        tmp_path,
        start=(0.0, 0.0),
        bounds=((-2.0, 2.0),) * 2,
        objective=lambda x: float((x - mean) @ precision @ (x - mean) / 2),
        gradient=lambda x: precision @ (x - mean),
        hessian=lambda _x: precision,
    )
    assert fitted.proposal is not None
    points = np.array([[-1.0, 0.2], [0.0, 1.0], [2.0, -1.0]])
    expected = stats.multivariate_normal.logpdf(
        points, mean=mean, cov=np.linalg.inv(precision)
    )
    np.testing.assert_allclose(fitted.proposal.logpdf(points), expected, atol=1e-5)
