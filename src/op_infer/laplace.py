"""Retained bounded mode searches for native Gaussian importance proposals.

Optimization bounds constrain search, not the target integration domain or the
normalized Gaussian proposal. A successful local construction is not evidence
that all modes or tails are covered, nor an integration adequacy decision.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

from op_infer.integration import ImportanceProposal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

__all__ = ["LaplaceModeRecord", "LaplaceProposal", "fit_laplace_proposal"]
type Points = NDArray[np.float64]


@dataclass(frozen=True)
class LaplaceModeRecord:
    """One retained search, including refusal to construct a proposal."""

    attempt_id: str
    plan_identity: str
    status: Literal["constructed", "failed"]
    reason: str
    optimizer_success: bool | None
    iterations: int | None
    evaluations: int | None
    gradient_norm: float | None
    precision_min_eigenvalue: float | None
    precision_condition: float | None
    proposal_identity: str | None


@dataclass(frozen=True)
class LaplaceProposal:
    """Attempt record plus a normalized native Gaussian, only when constructed."""

    record: LaplaceModeRecord
    proposal: ImportanceProposal | None


def fit_laplace_proposal(  # noqa: C901, PLR0911, PLR0912, PLR0913, PLR0915 -- retained search stages/refusals
    objective: Callable[[Points], float],
    gradient: Callable[[Points], Points],
    hessian: Callable[[Points], Points],
    *,
    start: tuple[float, ...],
    bounds: tuple[tuple[float, float], ...],
    target_identity: str,
    coordinate_identity: str,
    derivative_identity: str,
    attempt_id: str,
    directory: Path,
    max_iterations: int = 200,
    gradient_tolerance: float = 1e-5,
    max_condition: float = 1e12,
) -> LaplaceProposal:
    """Minimize negative log target with SciPy and retain a local Laplace proposal.

    The caller supplies a scalar negative log density and its gradient/Hessian
    in the same declared integration coordinates, including priors/Jacobians.
    A fresh directory receives the immutable plan before any callback, raw mode
    geometry before diagnostics, and a record for every completed attempt.

    L-BFGS-B search uses a finite box and fixed work limit. Construction requires
    optimizer success, a small full gradient in the infinity norm, and a
    positive-definite Hessian with bounded condition number. Roundoff-scale asymmetry is averaged and both
    raw and used matrices are retained. No jitter, eigenvalue clipping, retry or
    claim of global mode coverage is supplied. The resulting Gaussian is on all
    real coordinates; use a separately qualified defensive component and actual
    whole-mixture density with ``integrate_unit_importance``.

    Expected ValueError/FloatingPointError numerical failures produce a failed
    record. Other callback exceptions propagate with the plan retained. A new
    directory and attempt identity are required for another start or retry.

    Raises:
        ValueError: Search controls, identities or output directory are invalid.
        Exception: Unexpected callback/native faults propagate after planning.
    """
    x0 = np.asarray(start, dtype=np.float64)
    box = np.asarray(bounds, dtype=np.float64)
    if (
        x0.ndim != 1
        or not x0.size
        or box.shape != (len(x0), 2)
        or not np.all(np.isfinite(x0))
        or not np.all(np.isfinite(box))
        or np.any(box[:, 0] >= box[:, 1])
        or np.any(x0 < box[:, 0])
        or np.any(x0 > box[:, 1])
    ):
        msg = "Provide finite ordered bounds and an in-box nonempty start"
        raise ValueError(msg)
    if (
        type(max_iterations) is not int
        or max_iterations < 1
        or not np.isfinite(gradient_tolerance)
        or gradient_tolerance <= 0
        or not np.isfinite(max_condition)
        or max_condition < 1
    ):
        msg = "Search work/tolerance/condition controls are invalid"
        raise ValueError(msg)
    for identity in (
        target_identity,
        coordinate_identity,
        derivative_identity,
        attempt_id,
    ):
        if not isinstance(identity, str) or not identity.strip():
            msg = (
                "Provide nonempty target, coordinate, derivative and attempt identities"
            )
            raise ValueError(msg)
    if not all(callable(f) for f in (objective, gradient, hessian)):
        msg = "Objective, gradient and Hessian callbacks are required"
        raise TypeError(msg)
    if directory.exists() and any(directory.iterdir()):
        msg = "Use a fresh empty attempt directory; existing evidence is immutable"
        raise ValueError(msg)
    directory.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": 1,
        "target_identity": target_identity,
        "coordinate_identity": coordinate_identity,
        "derivative_identity": derivative_identity,
        "attempt_id": attempt_id,
        "start": x0.tolist(),
        "search_bounds": box.tolist(),
        "method": "L-BFGS-B",
        "max_iterations": max_iterations,
        "gradient_tolerance": gradient_tolerance,
        "ftol": 2.220446049250313e-9,
        "max_function_evaluations": 15000,
        "max_line_search_steps": 20,
        "max_condition": max_condition,
        "symmetry_rtol": 1e-8,
        "symmetry_atol": 1e-10,
        "proposal_domain": "R^dimension; search bounds do not truncate proposal",
    }
    payload = json.dumps(plan, sort_keys=True, allow_nan=False).encode()
    identity = "sha256:" + hashlib.sha256(payload).hexdigest()
    (directory / "plan.json").write_bytes(payload)
    success = None
    iterations = evaluations = None
    norm = minimum = condition = None

    def finish(
        reason: str, proposal: ImportanceProposal | None = None
    ) -> LaplaceProposal:
        record = LaplaceModeRecord(
            attempt_id,
            identity,
            "constructed" if proposal else "failed",
            reason,
            success,
            iterations,
            evaluations,
            norm,
            minimum,
            condition,
            proposal.identity if proposal else None,
        )
        (directory / "result.json").write_text(
            json.dumps(asdict(record), indent=2, allow_nan=False)
        )
        return LaplaceProposal(record, proposal)

    try:
        result = optimize.minimize(
            objective,
            x0,
            jac=gradient,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": max_iterations,
                "gtol": gradient_tolerance,
                "ftol": 2.220446049250313e-9,
                "maxfun": 15000,
                "maxls": 20,
            },
        )
        success = bool(result.success)
        iterations, evaluations = int(result.nit), int(result.nfev)
        mode = np.asarray(result.x, dtype=np.float64)
        np.savez(
            directory / "optimizer.npz", mode=mode, objective=np.asarray(result.fun)
        )
        (directory / "optimizer.json").write_text(
            json.dumps(
                {
                    "success": success,
                    "message": str(result.message),
                    "status": int(result.status),
                    "iterations": iterations,
                    "evaluations": evaluations,
                },
                indent=2,
                allow_nan=False,
            )
        )
        jacobian = np.asarray(gradient(mode), dtype=np.float64)
        raw = np.asarray(hessian(mode), dtype=np.float64)
        np.savez(
            directory / "geometry.npz",
            mode=mode,
            gradient=jacobian,
            raw_hessian=raw,
            objective=np.asarray(result.fun),
        )
        if not success:
            return finish(f"Optimizer refused convergence: {result.message}")
        if (
            mode.shape != x0.shape
            or jacobian.shape != x0.shape
            or raw.shape != (len(x0), len(x0))
            or not np.isfinite(result.fun)
            or not np.all(np.isfinite(mode))
            or not np.all(np.isfinite(jacobian))
            or not np.all(np.isfinite(raw))
        ):
            return finish("Nonfinite or malformed local geometry")
        norm = float(np.max(np.abs(jacobian)))
        if norm > gradient_tolerance:
            return finish(
                "Full gradient exceeds tolerance; projected convergence is insufficient"
            )
        if not np.allclose(raw, raw.T, rtol=1e-8, atol=1e-10):
            return finish("Hessian asymmetry exceeds declared roundoff tolerance")
        precision = raw / 2 + raw.T / 2
        np.save(directory / "precision.npy", precision)
        eigenvalues = np.linalg.eigvalsh(precision)
        np.save(directory / "eigenvalues.npy", eigenvalues)
        if not np.all(np.isfinite(eigenvalues)):
            return finish("Nonfinite Hessian spectrum")
        minimum = float(eigenvalues[0])
        if minimum <= 0:
            return finish("Hessian is not positive definite; no stabilization applied")
        value = float(eigenvalues[-1] / minimum)
        if not np.isfinite(value) or value > max_condition:
            return finish("Hessian condition exceeds declared limit")
        condition = value
        law = stats.multivariate_normal(
            mean=mode, cov=stats.Covariance.from_precision(precision)
        )
        proposal_identity = (
            "sha256:"
            + hashlib.sha256(
                payload
                + mode.astype("<f8").tobytes()
                + precision.astype("<f8").tobytes()
            ).hexdigest()
        )

        def sample(rng: np.random.Generator, count: int) -> Points:
            return np.asarray(
                law.rvs(size=count, random_state=rng), dtype=np.float64
            ).reshape(count, len(x0))

        def logpdf(points: Points) -> Points:
            return np.asarray(law.logpdf(points), dtype=np.float64).reshape(-1)

        proposal = ImportanceProposal(
            proposal_identity, sample, logpdf, mode_identity=identity
        )
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return finish(
            f"Numerical callback/native failure: {type(error).__name__}: {error}"
        )
    return finish(
        "Local Gaussian constructed; mode coverage and importance adequacy unqualified",
        proposal,
    )
