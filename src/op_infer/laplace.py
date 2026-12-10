"""Retained bounded mode searches for native Gaussian importance proposals.

Optimization bounds constrain search, not the target integration domain or the
normalized Gaussian proposal. A successful local construction is not evidence
that all modes or tails are covered, nor an integration adequacy decision.
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, stats

from op_infer.integration import ImportanceProposal
from op_infer.mixtures import ConstructionRecord

if TYPE_CHECKING:
    from collections.abc import Callable

# NumPy 2.0's masked-array helpers are native but lack callable annotations.
_masked_data = cast("Callable[[object], NDArray[np.generic]]", np.ma.getdata)
_mask_array = cast("Callable[[object], NDArray[np.bool_]]", np.ma.getmaskarray)

__all__ = [
    "LaplaceModeRecord",
    "LaplaceProposal",
    "MultistartLaplace",
    "fit_laplace_multistart",
    "fit_laplace_proposal",
]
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
    positive-definite Hessian with bounded condition number. Roundoff-scale
    asymmetry is averaged; raw and used matrices are retained.
    No jitter, eigenvalue clipping, retry or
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

    def real_objective(points: Points) -> float:
        value = objective(points)
        raw_value = np.asarray(value)
        if (
            isinstance(value, np.ma.MaskedArray)
            or raw_value.shape != ()
            or raw_value.dtype.kind not in "fiu"
        ):
            msg = "Objective must return an unmasked real scalar"
            raise TypeError(msg)
        return float(raw_value)

    def real_gradient(points: Points) -> Points:
        value = gradient(points)
        raw_value = np.asarray(_masked_data(value))
        if (
            isinstance(value, np.ma.MaskedArray)
            or raw_value.dtype.kind not in "fiu"
            or raw_value.shape != x0.shape
        ):
            np.savez(
                directory / "invalid-gradient.npz",
                points=points,
                gradient=raw_value,
                gradient_mask=_mask_array(value),
            )
            msg = "Gradient must return an unmasked real vector matching the start"
            raise TypeError(msg)
        return np.asarray(raw_value, dtype=np.float64)

    try:
        result = optimize.minimize(
            real_objective,
            x0,
            jac=real_gradient,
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
        supplied_gradient = gradient(mode)
        supplied_hessian = hessian(mode)
        raw_gradient = np.asarray(_masked_data(supplied_gradient))
        raw_hessian = np.asarray(_masked_data(supplied_hessian))
        np.savez(
            directory / "geometry.npz",
            mode=mode,
            gradient=raw_gradient,
            gradient_mask=_mask_array(supplied_gradient),
            raw_hessian=raw_hessian,
            hessian_mask=_mask_array(supplied_hessian),
            objective=np.asarray(result.fun),
        )
        if (
            isinstance(supplied_gradient, np.ma.MaskedArray)
            or isinstance(supplied_hessian, np.ma.MaskedArray)
            or raw_gradient.dtype.kind not in "fiu"
            or raw_hessian.dtype.kind not in "fiu"
        ):
            return finish("Masked or non-real local geometry; no conversion applied")
        jacobian = np.asarray(raw_gradient, dtype=np.float64)
        raw = np.asarray(raw_hessian, dtype=np.float64)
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


@dataclass(frozen=True)
class MultistartLaplace:
    """Complete bounded search history and retained normalized local components.

    ``attempts`` includes constructed candidates subsequently excluded as duplicates.
    Coordinate distances and start order are caller choices, not mode equivalence
    tests or evidence of global coverage. Costs include every completed attempt.
    """

    plan_identity: str
    attempts: tuple[LaplaceProposal, ...]
    components: tuple[ImportanceProposal, ...]
    constructions: tuple[ConstructionRecord, ...]
    elapsed_seconds: tuple[float, ...]
    total_elapsed_seconds: float


def _masked_search(value: object) -> bool:
    if isinstance(value, np.ma.MaskedArray):
        return True
    if isinstance(value, (tuple, list)):
        return any(_masked_search(item) for item in value)
    return False


def fit_laplace_multistart(  # noqa: C901, PLR0913, PLR0915 -- retained ordered search lifecycle
    objective: Callable[[Points], float],
    gradient: Callable[[Points], Points],
    hessian: Callable[[Points], Points],
    *,
    starts: tuple[tuple[float, ...], ...],
    bounds: tuple[tuple[float, float], ...],
    separation: float,
    target_identity: str,
    coordinate_identity: str,
    derivative_identity: str,
    attempt_id: str,
    directory: Path,
    max_iterations: int = 200,
    gradient_tolerance: float = 1e-5,
    max_condition: float = 1e12,
) -> MultistartLaplace:
    """Run declared local searches and greedily retain separated successful modes.

    Persist every planned start before callbacks. In declared start order, exclude
    a successful candidate when its Euclidean distance in the declared coordinates
    from any *retained* mode is at most ``separation``. This deliberately explicit
    non-transitive, order-dependent rule does not identify mathematical modes.
    Bounds constrain optimization only: every constructed Gaussian is normalized
    on full real coordinates. Supply a separately qualified defensive component
    when assembling a frozen importance mixture; an empty result is permitted.

    Existing local numerical refusals remain failed attempts. Unexpected faults
    propagate after recording completed history and the interrupted/planned IDs.
    No retry, start generation, covariance repair or coverage certificate occurs.

    Raises:
        ValueError: Controls, identities or starts are invalid.
        FileExistsError: The parent evidence directory already exists.
        Exception: Unexpected callback/storage/native faults propagate.
    """
    began_all = perf_counter()
    for values in (starts, bounds):
        if _masked_search(values) or np.asarray(values).dtype.kind not in "fiu":
            msg = "Search starts/bounds must be unmasked real numeric arrays"
            raise TypeError(msg)
    nodes = np.array(starts, dtype=np.float64, copy=True)
    box = np.asarray(bounds, dtype=np.float64)
    if (
        nodes.ndim != 2
        or not nodes.size
        or box.shape != (nodes.shape[1], 2)
        or not np.all(np.isfinite(nodes))
        or not np.all(np.isfinite(box))
        or np.any(box[:, 0] >= box[:, 1])
        or np.any(nodes < box[:, 0])
        or np.any(nodes > box[:, 1])
        or not np.isfinite(separation)
        or separation < 0
        or type(max_iterations) is not int
        or max_iterations < 1
        or not np.isfinite(gradient_tolerance)
        or gradient_tolerance <= 0
        or not np.isfinite(max_condition)
        or max_condition < 1
    ):
        msg = "Finite in-box starts and valid separation/search controls required"
        raise ValueError(msg)
    for value in (
        target_identity,
        coordinate_identity,
        derivative_identity,
        attempt_id,
    ):
        if not isinstance(value, str) or not value.strip():
            msg = "Nonempty target/coordinate/derivative/attempt identities required"
            raise ValueError(msg)
    if not all(callable(f) for f in (objective, gradient, hessian)):
        msg = "Objective, gradient and Hessian callbacks are required"
        raise TypeError(msg)
    frozen_bounds = tuple((float(a), float(b)) for a, b in box)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    plan = {
        "starts": nodes.tolist(),
        "bounds": box.tolist(),
        "separation": separation,
        "clustering": "ordered greedy distance to retained modes <= separation",
        "target_identity": target_identity,
        "coordinate_identity": coordinate_identity,
        "derivative_identity": derivative_identity,
        "attempt_id": attempt_id,
        "max_iterations": max_iterations,
        "gradient_tolerance": gradient_tolerance,
        "max_condition": max_condition,
        "planned_count": len(nodes),
    }
    payload = json.dumps(plan, sort_keys=True, allow_nan=False).encode()
    identity = "sha256:" + hashlib.sha256(payload).hexdigest()
    (directory / "plan.json").write_bytes(payload)
    attempts: list[LaplaceProposal] = []
    components: list[ImportanceProposal] = []
    records: list[ConstructionRecord] = []
    modes: list[Points] = []
    times: list[float] = []
    ledger: list[dict[str, object]] = [
        {"index": i, "status": "planned"} for i in range(len(nodes))
    ]

    def save() -> None:
        (directory / "attempts.json").write_text(
            json.dumps(ledger, indent=2, allow_nan=False)
        )

    save()
    for index, start in enumerate(nodes):
        ledger[index]["status"] = "running"
        save()
        began = perf_counter()
        try:
            attempt = fit_laplace_proposal(
                objective,
                gradient,
                hessian,
                start=tuple(float(x) for x in start),
                bounds=frozen_bounds,
                target_identity=target_identity,
                coordinate_identity=coordinate_identity,
                derivative_identity=derivative_identity,
                attempt_id=f"{attempt_id}:{index}",
                directory=directory / str(index),
                max_iterations=max_iterations,
                gradient_tolerance=gradient_tolerance,
                max_condition=max_condition,
            )
            times.append(perf_counter() - began)
            attempts.append(attempt)
            ledger[index]["local"] = asdict(attempt.record)
            proposal = attempt.proposal
            record = ConstructionRecord(
                f"{identity}:{index}", None, "failed", attempt.record.reason
            )
            duplicate: int | None = None
            if proposal is not None:
                with np.load(directory / str(index) / "geometry.npz") as raw:
                    mode = np.array(raw["mode"], dtype=np.float64, copy=True)
                duplicate = next(
                    (
                        j
                        for j, other in enumerate(modes)
                        if math.dist(mode, other) <= separation
                    ),
                    None,
                )
                if duplicate is None:
                    modes.append(mode)
                    components.append(proposal)
                    record = ConstructionRecord(
                        f"{identity}:{index}",
                        proposal.identity,
                        "retained",
                        normalization="native full-space Gaussian",
                        support=f"R^{nodes.shape[1]}",
                    )
                else:
                    record = ConstructionRecord(
                        f"{identity}:{index}",
                        proposal.identity,
                        "excluded",
                        reason=f"Within separation of retained component {duplicate}",
                    )
            records.append(record)
            ledger[index].update(
                status=record.status,
                reason=record.reason,
                proposal_identity=record.proposal_identity,
                duplicate_of=duplicate,
                local_elapsed_seconds=times[-1],
                elapsed_seconds=perf_counter() - began,
                local=asdict(attempt.record),
            )
            save()
        except Exception as error:
            ledger[index].update(
                status="fault",
                elapsed_seconds=perf_counter() - began,
                fault_type=type(error).__name__,
                reason=str(error),
            )
            # Preserve the original fault if storage also refuses its receipt.
            with suppress(OSError):
                save()
            raise
    total = perf_counter() - began_all
    (directory / "cost.json").write_text(
        json.dumps(
            {
                "local_attempt_seconds": times,
                "total_elapsed_seconds": total,
                "scope": (
                    "construction; imports and final cost-receipt write excluded"
                ),
            },
            indent=2,
            allow_nan=False,
        )
    )
    return MultistartLaplace(
        identity,
        tuple(attempts),
        tuple(components),
        tuple(records),
        tuple(times),
        total,
    )
