"""Independent analytic geometry, normalization and retained-attempt controls."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.integrate import quad

from op_infer.laplace import fit_laplace_multistart

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Never

    from numpy.typing import NDArray


# Older NumPy stubs leave the native masked-array constructors untyped.
_masked = cast("Callable[..., NDArray[np.float64]]", np.ma.array)
_data = cast("Callable[[object], NDArray[np.generic]]", np.ma.getdata)
_mask = cast("Callable[[object], NDArray[np.bool_]]", np.ma.getmaskarray)


def test_repeated_gaussian_modes_are_excluded_not_lost(tmp_path: Path) -> None:
    """Repeated gaussian modes are excluded not lost."""
    result = fit_laplace_multistart(
        lambda x: float((x[0] - 2) ** 2 / 8),
        lambda x: np.array([(x[0] - 2) / 4]),
        lambda _x: np.array([[0.25]]),
        starts=((-3.0,), (4.0,), (2.0,)),
        bounds=((-10.0, 10.0),),
        separation=0.01,
        target_identity="known-N(2,4)",
        coordinate_identity="dx",
        derivative_identity="analytic",
        attempt_id="search",
        directory=tmp_path / "search",
    )
    assert len(result.attempts) == 3
    assert [r.status for r in result.constructions] == [
        "retained",
        "excluded",
        "excluded",
    ]
    assert len(result.elapsed_seconds) == 3
    assert all(t >= 0 for t in result.elapsed_seconds)
    law = result.components[0]
    mass, error = quad(
        lambda x: float(np.exp(law.logpdf(np.array([[x]], dtype=np.float64)))[0]),
        -np.inf,
        np.inf,
    )
    assert mass == pytest.approx(1, abs=1e-9)
    assert error < 1e-7
    # Known Gaussian variance four, evaluated independently at its mean.
    assert law.logpdf(np.array([[2.0]]))[0] == pytest.approx(-0.5 * np.log(8 * np.pi))
    assert all(
        (tmp_path / "search" / str(i) / "geometry.npz").exists() for i in range(3)
    )
    with pytest.raises(FileExistsError):
        fit_laplace_multistart(
            lambda _x: 0.0,
            lambda x: x,
            lambda _x: np.eye(1),
            starts=((0.0,),),
            bounds=((-1.0, 1.0),),
            separation=0.0,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "search",
        )


def test_saddle_refusal_and_both_well_components(tmp_path: Path) -> None:
    """Saddle refusal and both well components."""
    result = fit_laplace_multistart(
        lambda x: float((x[0] ** 2 - 1) ** 2),
        lambda x: np.array([4 * x[0] * (x[0] ** 2 - 1)]),
        lambda x: np.array([[12 * x[0] ** 2 - 4]]),
        starts=((0.0,), (-1.0,), (1.0,)),
        bounds=((-2.0, 2.0),),
        separation=0.1,
        target_identity="double-well",
        coordinate_identity="dx",
        derivative_identity="analytic",
        attempt_id="saddle",
        directory=tmp_path / "search",
    )
    assert [r.status for r in result.constructions] == [
        "failed",
        "retained",
        "retained",
    ]
    assert result.attempts[0].record.optimizer_success
    assert result.attempts[0].record.precision_min_eigenvalue == -4
    assert len(result.components) == 2


def test_programming_fault_retains_all_planned_starts(tmp_path: Path) -> None:
    """Programming fault retains all planned starts."""

    def bad(_x: NDArray[np.float64]) -> float:
        msg = "deliberate implementation fault"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="implementation fault"):
        fit_laplace_multistart(
            bad,
            lambda x: x,
            lambda _x: np.eye(1),
            starts=((0.0,), (0.5,)),
            bounds=((-1.0, 1.0),),
            separation=0.1,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "fault",
        )
    plan = json.loads((tmp_path / "fault/plan.json").read_text())
    ledger = json.loads((tmp_path / "fault/attempts.json").read_text())
    assert plan["planned_count"] == 2
    assert [r["status"] for r in ledger] == ["fault", "planned"]
    assert ledger[0]["elapsed_seconds"] >= 0


def test_invalid_later_start_refused_before_any_callback(tmp_path: Path) -> None:
    """Invalid later start refused before any callback."""
    calls: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> float:
        calls.append(x)
        return 0.0

    with pytest.raises(ValueError, match="in-box"):
        fit_laplace_multistart(
            objective,
            lambda x: x,
            lambda _x: np.eye(1),
            starts=((0.0,), (4.0,)),
            bounds=((-1.0, 1.0),),
            separation=0.1,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "bad",
        )
    assert not calls
    assert not (tmp_path / "bad").exists()


def test_postfit_fault_retains_native_result_and_unstarted_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-fit artifact faults remain faults with native result and planned IDs."""

    def bad_load(*_args: object, **_kwargs: object) -> Never:
        msg = "post-fit geometry read fault"
        raise RuntimeError(msg)

    monkeypatch.setattr("op_infer.laplace.np.load", bad_load)
    with pytest.raises(RuntimeError, match="post-fit"):
        fit_laplace_multistart(
            lambda x: float(x[0] ** 2 / 2),
            lambda x: x,
            lambda _x: np.eye(1),
            starts=((0.0,), (0.5,)),
            bounds=((-1.0, 1.0),),
            separation=0.1,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "fault",
        )
    ledger = json.loads((tmp_path / "fault/attempts.json").read_text())
    assert [row["status"] for row in ledger] == ["fault", "planned"]
    assert ledger[0]["local"]["status"] == "constructed"
    assert ledger[0]["elapsed_seconds"] >= 0
    assert (tmp_path / "fault/0/result.json").exists()


@pytest.mark.parametrize(
    ("bad_starts", "bad_bounds"),
    [
        (_masked([[0.0]], mask=False), ((-1.0, 1.0),)),
        (((0.0,),), _masked([[-1.0, 1.0]], mask=[[False, True]])),
        (np.array([[0.5 + 1j]]), ((-1.0, 1.0),)),
        (((0.0,),), np.array([[-1.0, 1.0 + 1j]])),
    ],
)
def test_nonreal_or_masked_search_inputs_refused(
    tmp_path: Path, bad_starts: object, bad_bounds: object
) -> None:
    """Never unmask search data or discard imaginary coordinates."""
    with pytest.raises(TypeError, match="unmasked real"):
        fit_laplace_multistart(
            lambda x: float(x[0] ** 2 / 2),
            lambda x: x,
            lambda _x: np.eye(1),
            starts=cast("tuple[tuple[float,...],...]", bad_starts),
            bounds=cast("tuple[tuple[float,float],...]", bad_bounds),
            separation=0.1,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "invalid",
        )
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "malformed",
    [
        np.array([[1 + 2j]]),
        _masked([[1.0]], mask=[[True]]),
    ],
)
def test_complex_or_masked_hessian_preserved_and_refused(
    tmp_path: Path, malformed: NDArray[np.float64]
) -> None:
    """Never normalize a Gaussian by silently converting malformed curvature."""
    result = fit_laplace_multistart(
        lambda x: float(x[0] ** 2 / 2),
        lambda x: x,
        lambda _x: malformed,
        starts=((0.0,), (0.5,)),
        bounds=((-1.0, 1.0),),
        separation=0.1,
        target_identity="normal-control",
        coordinate_identity="dx",
        derivative_identity="invalid-hessian",
        attempt_id="invalid",
        directory=tmp_path / "geometry",
    )
    assert not result.components
    assert [r.status for r in result.constructions] == ["failed", "failed"]
    with np.load(tmp_path / "geometry/0/geometry.npz") as raw:
        np.testing.assert_array_equal(raw["raw_hessian"], _data(malformed))
        np.testing.assert_array_equal(raw["hessian_mask"], _mask(malformed))
    assert result.total_elapsed_seconds >= sum(result.elapsed_seconds)


@pytest.mark.parametrize("value", [np.array([1 + 2j]), _masked([1.0], mask=True)])
def test_optimizer_gradient_refuses_conversion(
    tmp_path: Path, value: NDArray[np.float64]
) -> None:
    """Malformed intermediate derivatives cannot reach native optimizer casts."""
    with pytest.raises(TypeError, match="Gradient must"):
        fit_laplace_multistart(
            lambda x: float(x[0] ** 2 / 2),
            lambda _x: value,
            lambda _x: np.eye(1),
            starts=((0.5,), (0.0,)),
            bounds=((-1.0, 1.0),),
            separation=0.1,
            target_identity="t",
            coordinate_identity="x",
            derivative_identity="d",
            attempt_id="a",
            directory=tmp_path / "bad-gradient",
        )
    ledger = json.loads((tmp_path / "bad-gradient/attempts.json").read_text())
    assert [row["status"] for row in ledger] == ["fault", "planned"]
    with np.load(tmp_path / "bad-gradient/0/invalid-gradient.npz") as raw:
        np.testing.assert_array_equal(raw["gradient"], _data(value))


@pytest.mark.parametrize("distance", [1e-200, 1e200])
def test_dedup_distance_preserves_extreme_finite_coordinates(
    tmp_path: Path, distance: float
) -> None:
    """Zero separation excludes exact duplicates, including extreme coordinates."""
    result = fit_laplace_multistart(
        lambda _x: 0.0,
        np.zeros_like,
        lambda _x: np.eye(1),
        starts=((0.0,), (distance,), (distance,)),
        bounds=((-1e201, 1e201),),
        separation=0.0,
        target_identity="distance-control",
        coordinate_identity="x",
        derivative_identity="manufactured-local-geometry",
        attempt_id="a",
        directory=tmp_path / "distance",
    )
    assert [row.status for row in result.constructions] == [
        "retained",
        "retained",
        "excluded",
    ]
