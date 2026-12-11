"""Development-only diagonal Gaussian geometry fitting through native SciPy.

The defensive component stays fixed. Original-bank importance ratios define
both objectives; fitting never recomputes a development sampling law from the
candidate proposal. No covariance repair, new sampler or coverage claim occurs.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

from op_infer.integration import ImportanceEvaluation, ImportanceProposal, Points
from op_infer.mixtures import (
    ConstructionRecord,
    DevelopmentBinding,
    FrozenImportanceMixture,
    _binding,
    _log_weighted_sum,
)

__all__ = ["MixtureGeometryFit", "fit_mixture_geometry"]


@dataclass(frozen=True)
class MixtureGeometryFit:
    """A retained native outcome; only successful fits supply a frozen mixture."""

    status: Literal["fitted", "unreadable", "failed"]
    mixture: FrozenImportanceMixture | None
    binding: DevelopmentBinding
    objective: str
    initial_objective: float | None
    final_objective: float | None
    log_objective_offset: float
    objective_calls: int
    native_status: int | None
    reason: str
    elapsed_seconds: float
    gradient_calls: int = 0
    derivative_method: str = "analytic"


class _WorkLimitError(Exception):
    """The prospectively fixed objective-call budget has been exhausted."""


def _gaussian(location: Points, scale: Points, identity: str) -> ImportanceProposal:
    # Native law owns copies; no closure points at an optimizer's mutable buffer.
    law = stats.norm(loc=location.copy(), scale=scale.copy())
    dimension = len(location)
    fingerprint = hashlib.sha256(
        identity.encode()
        + location.astype("<f8").tobytes()
        + scale.astype("<f8").tobytes()
    ).hexdigest()

    def sample(rng: np.random.Generator, count: int) -> Points:
        return np.asarray(
            law.rvs(size=(count, dimension), random_state=rng), dtype=np.float64
        ).reshape(count, dimension)

    def logpdf(points: Points) -> Points:
        return np.asarray(
            np.asarray(law.logpdf(points), dtype=np.float64).sum(axis=1),
            dtype=np.float64,
        )

    return ImportanceProposal(
        "sha256:" + fingerprint, sample, logpdf, mode_identity=identity
    )


def _defense_values(
    proposal: ImportanceProposal, nodes: Points, directory: Path
) -> Points:
    values = proposal.logpdf(nodes)
    raw = np.asarray(values)
    np.save(directory / "checked-defense.npy", raw)
    if isinstance(values, np.ma.MaskedArray):
        np.save(directory / "checked-defense-mask.npy", np.asarray(values.mask))
    if (
        isinstance(values, np.ma.MaskedArray)
        or raw.dtype.kind != "f"
        or raw.shape != (len(nodes),)
    ):
        msg = "Defense callback must return unmasked real floating bank densities"
        raise TypeError(msg)
    return np.asarray(raw, dtype=np.float64)


def fit_mixture_geometry(  # noqa: C901, PLR0911, PLR0912, PLR0913, PLR0915 -- retained native fit lifecycle
    initial: FrozenImportanceMixture,
    development: ImportanceEvaluation,
    *,
    locations: Points,
    scales: Points,
    location_bounds: Points,
    scale_bounds: Points,
    objective: Literal["cross_entropy", "log_second_moment"],
    development_identity: str,
    fitting_identity: str,
    receipt_identity: str,
    directory: Path,
    maxiter: int = 100,
    max_evaluations: int = 2000,
    ftol: float = 1e-9,
    derivative_method: Literal["analytic", "finite_difference"] = "analytic",
) -> MixtureGeometryFit:
    """Fit weights, locations and diagonal scales on one frozen development bank.

    All components except the last must be declared normalized diagonal Gaussians;
    the last is the fixed defensive component. Supplied initial geometry is checked
    against the original bank's component densities. This finite-bank check does
    not authenticate arbitrary callbacks away from those nodes.

    Cross entropy uses normalized original-bank ratios target/q_original.
    The alternative minimizes log(mean(target**2/(q_original*q_candidate)))
    minus a retained constant twice the maximum log target, for numerical stability.
    It is a finite-bank second-moment objective, not a tail or adequacy guarantee.
    Both include every node; invalid banks are unreadable, never filtered.

    Bounds and floors are fixed before optimization; scales are optimized in log
    coordinates. No covariance jitter/clipping or retry occurs. The explicit
    objective-call cap includes the initial objective and every native call.
    Timings cover planning through the outcome boundary, excluding imports and
    final receipt writing. All raw bank arrays and candidate calls are retained.
    Analytic gradients are the default; ``finite_difference`` retains the explicit
    SciPy derivative fallback. Unrepresentable analytic Gaussian scores cause a
    retained numerical refusal, even if the scalar objective is representable;
    no automatic fallback, clipping or unrecorded retry occurs. Gradient requests
    are counted separately from fused objective/gradient evaluations.

    Live history appends/fsyncs one JSON object per line to ``calls.jsonl``; a
    terminal outcome additionally emits the compatible ``calls.json`` snapshot.
    After abrupt termination, only newline-terminated JSONL records are complete;
    retain a partial trailing record as evidence rather than silently rewriting it.

    Raises:
        ValueError: Controls or initial bank/component binding are inconsistent.
        TypeError: Geometry is masked or not real numeric data.
        FileExistsError: Output directory already exists.
        Exception: Unexpected native, callback or persistence faults propagate.
    """
    started = perf_counter()
    binding = _binding(
        development, development_identity, fitting_identity, receipt_identity
    )
    binding = replace(
        binding,
        runtime=(
            *binding.runtime,
            (
                "geometry_module_sha256",
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
        ),
    )
    count = len(initial.components) - 1
    dimension = initial.dimension
    arrays = (locations, scales, location_bounds, scale_bounds)
    if any(
        isinstance(a, np.ma.MaskedArray) or np.asarray(a).dtype.kind not in "fiu"
        for a in arrays
    ):
        msg = "Unmasked real geometry required"
        raise TypeError(msg)
    means, widths, mean_box, scale_box = (
        np.array(a, dtype=np.float64, copy=True) for a in arrays
    )
    if (
        count < 1
        or initial.components[-1].identity != initial.defensive_component
        or initial.development is not None
        or means.shape != (count, dimension)
        or widths.shape != means.shape
        or mean_box.shape != (*means.shape, 2)
        or scale_box.shape != mean_box.shape
        or any(not np.all(np.isfinite(a)) for a in (means, widths, mean_box, scale_box))
        or np.any(scale_box <= 0)
        or np.any(mean_box[..., 0] >= mean_box[..., 1])
        or np.any(scale_box[..., 0] >= scale_box[..., 1])
        or np.any(means < mean_box[..., 0])
        or np.any(means > mean_box[..., 1])
        or np.any(widths < scale_box[..., 0])
        or np.any(widths > scale_box[..., 1])
        or objective not in {"cross_entropy", "log_second_moment"}
        or derivative_method not in {"analytic", "finite_difference"}
        or type(maxiter) is not int
        or maxiter < 1
        or type(max_evaluations) is not int
        or max_evaluations < 1
        or not np.isfinite(ftol)
        or ftol <= 0
        or development_identity == fitting_identity
    ):
        msg = (
            "Valid unfitted Gaussian geometry, fixed defense and "
            "finite work/bounds required"
        )
        raise ValueError(msg)
    summary = development.summary
    if (
        summary.proposal_identity != initial.identity
        or summary.proposal_components != tuple(p.identity for p in initial.components)
        or summary.proposal_weights != initial.weights
        or development.nodes.ndim != 2
        or development.nodes.shape[1] != dimension
    ):
        msg = "Development bank must bind the initial ordered whole mixture"
        raise ValueError(msg)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)

    def save(name: str, value: object) -> None:
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False))

    save(
        "plan.json",
        {
            "initial": initial.metadata(),
            "binding": asdict(binding),
            "objective": objective,
            "locations": means.tolist(),
            "scales": widths.tolist(),
            "location_bounds": mean_box.tolist(),
            "scale_bounds": scale_box.tolist(),
            "method": "SLSQP",
            "derivative_method": derivative_method,
            "history_format": "calls.jsonl-v1; final calls.json snapshot",
            "maxiter": maxiter,
            "max_evaluations": max_evaluations,
            "ftol": ftol,
            "geometry_source_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "sampling_law": "original retained whole-mixture q; never candidate q",
        },
    )
    np.savez(
        directory / "development.npz",
        nodes=development.nodes,
        target=(
            development.target_log_values
            if development.target_log_values is not None
            else np.empty(0)
        ),
        original_q=(
            development.mixture_log_density
            if development.mixture_log_density is not None
            else np.empty(0)
        ),
        log_weights=(
            development.log_weights
            if development.log_weights is not None
            else np.empty(0)
        ),
    )
    save(
        "development.json",
        {
            "summary": asdict(summary),
            "outcomes": development.outcomes,
            "evaluated_node_count": development.evaluated_node_count,
            "unresolved_node_count": development.unresolved_node_count,
            "available_arrays": {
                "target": development.target_log_values is not None,
                "original_q": development.mixture_log_density is not None,
                "log_weights": development.log_weights is not None,
            },
        },
    )
    for index, density in enumerate(development.component_log_densities):
        np.save(directory / f"original-component-{index}.npy", density)
    calls: list[dict[str, object]] = []
    (directory / "calls.jsonl").touch(exist_ok=False)
    gradient_calls = 0
    cached_parameters: Points | None = None
    cached_gradient: Points | None = None
    initial_value: float | None = None
    objective_offset = 0.0

    def finish(
        status: Literal["fitted", "unreadable", "failed"],
        reason: str,
        mixture: FrozenImportanceMixture | None = None,
        final: float | None = None,
        native_status: int | None = None,
    ) -> MixtureGeometryFit:
        result = MixtureGeometryFit(
            status,
            mixture,
            binding,
            objective,
            initial_value,
            final,
            objective_offset,
            len(calls),
            native_status,
            reason,
            perf_counter() - started,
            gradient_calls,
            derivative_method,
        )
        save("calls.json", calls)
        save(
            "result.json",
            {
                **{
                    key: value
                    for key, value in asdict(result).items()
                    if key != "mixture"
                },
                "mixture": mixture.metadata() if mixture else None,
            },
        )
        return result

    target, original_q, logw = (
        development.target_log_values,
        development.mixture_log_density,
        development.log_weights,
    )
    if (
        summary.status != "estimated"
        or target is None
        or original_q is None
        or logw is None
        or development.unresolved_node_count != 0
        or len(development.component_log_densities) != count + 1
        or len(development.nodes) != summary.draw_count
        or target.shape != (summary.draw_count,)
        or original_q.shape != target.shape
        or logw.shape != target.shape
        or not np.all(np.isfinite(development.nodes))
        or not np.all(np.isfinite(original_q))
        or any(
            a.shape != target.shape or np.any(np.isnan(a) | np.isposinf(a))
            for a in development.component_log_densities
        )
        or np.any(np.isnan(target) | np.isposinf(target))
        or not np.any(np.isfinite(target))
        or not np.allclose(logw, target - original_q, rtol=0, atol=1e-12)
    ):
        return finish(
            "unreadable", "Invalid or unresolved complete bank; no rows dropped"
        )
    digest = hashlib.sha256(
        f"{development.nodes.shape}:float64:little".encode()
        + development.nodes.astype("<f8").tobytes()
    ).hexdigest()
    reconstructed_q = logsumexp(
        np.log(initial.weights)[:, None]
        + np.stack(development.component_log_densities),
        axis=0,
    )
    if digest != binding.draw_digest or not np.allclose(
        original_q, reconstructed_q, rtol=0, atol=1e-12
    ):
        return finish(
            "unreadable", "Original node/density bank binding changed; no fit"
        )
    fixed_defense = development.component_log_densities[-1]
    for index in range(count):
        declared = stats.norm.logpdf(
            development.nodes, loc=means[index], scale=widths[index]
        ).sum(axis=1)
        if not np.allclose(
            declared, development.component_log_densities[index], rtol=1e-12, atol=1e-12
        ):
            return finish(
                "unreadable",
                "Declared Gaussian geometry differs from original component values",
            )
    try:
        observed_defense = _defense_values(
            initial.components[-1], development.nodes, directory
        )
        if not np.allclose(observed_defense, fixed_defense, rtol=0, atol=1e-12):
            return finish(
                "unreadable", "Defense callback differs from original retained bank"
            )
    except Exception as error:
        save(
            "fault.json",
            {
                "type": type(error).__name__,
                "reason": str(error),
                "calls": len(calls),
                "elapsed_seconds": perf_counter() - started,
            },
        )
        raise
    target_shift = float(np.max(target))
    objective_offset = 2 * target_shift if objective == "log_second_moment" else 0.0
    if not np.isfinite(objective_offset):
        return finish("unreadable", "Log objective offset is not representable")
    save(
        "objective-scale.json",
        {
            "log_objective_offset": objective_offset,
            "meaning": "add to centered log second moment; zero for CE",
        },
    )
    weights_count = count + 1
    offset = weights_count + count * dimension

    def unpack(parameters: Points) -> tuple[Points, Points, Points]:
        return (
            parameters[:weights_count],
            parameters[weights_count:offset].reshape(count, dimension),
            np.exp(parameters[offset:].reshape(count, dimension)),
        )

    def value(parameters: Points) -> float:
        nonlocal cached_parameters, cached_gradient
        if len(calls) >= max_evaluations:
            raise _WorkLimitError
        weights, locations_now, scales_now = unpack(parameters)
        densities = np.stack(
            [
                *(
                    stats.norm.logpdf(development.nodes, loc=m, scale=s).sum(axis=1)
                    for m, s in zip(locations_now, scales_now, strict=True)
                ),
                fixed_defense,
            ]
        )
        candidate_q = logsumexp(np.log(weights)[:, None] + densities, axis=0)
        result = (
            -_log_weighted_sum(logw, candidate_q)
            if objective == "cross_entropy"
            else float(
                logsumexp(2 * (target - target_shift) - original_q - candidate_q)
                - np.log(len(target))
            )
        )
        gradient_now = None
        gradient_error = None
        try:
            if derivative_method == "analytic" and np.isfinite(result):
                log_mass = (
                    logw
                    if objective == "cross_entropy"
                    else 2 * (target - target_shift) - original_q - candidate_q
                )
                # Density/mixture ratios give weight derivatives; responsibilities
                # multiply Gaussian scores for movable locations and log scales.
                ratios = np.exp(densities - candidate_q)
                responsibilities = weights[:, None] * ratios
                weight_score = np.array(
                    [-_log_weighted_sum(log_mass, row) for row in ratios]
                )
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    residual = (
                        development.nodes[None, :, :] - locations_now[:, None, :]
                    ) / scales_now[:, None, :]
                    location_score = (
                        responsibilities[:-1, :, None]
                        * residual
                        / scales_now[:, None, :]
                    )
                    scale_score = responsibilities[:-1, :, None] * (residual**2 - 1)
                    gradients = [
                        np.array(
                            [
                                [
                                    -_log_weighted_sum(log_mass, row[:, j])
                                    for j in range(dimension)
                                ]
                                for row in score
                            ]
                        ).ravel()
                        for score in (location_score, scale_score)
                    ]
                gradient_now = np.concatenate((weight_score, *gradients))
                if not np.isfinite(gradient_now).all():
                    gradient_now = None
                    gradient_error = "Nonfinite finite-bank gradient"
        except FloatingPointError as error:
            gradient_now = None
            gradient_error = str(error)
        record = {
            "parameters": parameters.tolist(),
            "objective": result if np.isfinite(result) else None,
            "gradient": gradient_now.tolist() if gradient_now is not None else None,
            "gradient_error": gradient_error,
        }
        # Persist each complete call once. A killed writer may leave a partial
        # final line; preceding newline-terminated records remain readable.
        with (directory / "calls.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        calls.append(record)
        cached_parameters = parameters.copy()
        cached_gradient = gradient_now
        if gradient_error is not None:
            raise FloatingPointError(gradient_error)
        if not np.isfinite(result):
            msg = "Nonfinite finite-bank objective"
            raise FloatingPointError(msg)
        return result

    def gradient(parameters: Points) -> Points:
        nonlocal gradient_calls
        gradient_calls += 1
        if cached_parameters is None or not np.array_equal(
            parameters, cached_parameters
        ):
            value(parameters)
        if cached_gradient is None:
            msg = "Analytic gradient unavailable"
            raise FloatingPointError(msg)
        return cached_gradient.copy()

    x0 = np.concatenate(
        (np.asarray(initial.weights), means.ravel(), np.log(widths).ravel())
    )
    bounds = [
        *((floor, 1.0) for floor in initial.floors),
        *(tuple(pair) for pair in mean_box.reshape(-1, 2)),
        *(tuple(pair) for pair in np.log(scale_box).reshape(-1, 2)),
    ]
    try:
        initial_value = value(x0)
        native = optimize.minimize(
            value,
            x0,
            method="SLSQP",
            jac=gradient if derivative_method == "analytic" else None,
            bounds=bounds,
            constraints={
                "type": "eq",
                "fun": lambda p: float(p[:weights_count].sum() - 1),
            },
            options={"maxiter": maxiter, "ftol": ftol},
        )
        np.save(directory / "native-parameters.npy", native.x)
        save(
            "native.json",
            {
                "success": bool(native.success),
                "status": int(native.status),
                "message": str(native.message),
                "nit": int(native.nit),
                "nfev": int(native.nfev),
                "gradient_calls": gradient_calls,
                "derivative_method": derivative_method,
            },
        )
        if (
            not native.success
            or not np.isfinite(native.fun)
            or not np.all(np.isfinite(native.x))
        ):
            return finish(
                "failed",
                "Native optimizer did not return finite success",
                native_status=int(native.status),
            )
        weights, fitted_means, fitted_scales = unpack(native.x)
        if (
            np.any(weights < np.asarray(initial.floors))
            or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10)
            or np.any(fitted_means < mean_box[..., 0])
            or np.any(fitted_means > mean_box[..., 1])
            or np.any(fitted_scales < scale_box[..., 0])
            or np.any(fitted_scales > scale_box[..., 1])
        ):
            return finish(
                "failed",
                "Native output violates fixed bounds/floors; no repair",
                native_status=int(native.status),
            )
        components = tuple(
            _gaussian(m, s, f"{fitting_identity}/component-{i}")
            for i, (m, s) in enumerate(zip(fitted_means, fitted_scales, strict=True))
        )
        history = tuple(
            replace(
                r, status="excluded", reason="Replaced by development-only geometry fit"
            )
            if r.status == "retained"
            and r.proposal_identity != initial.defensive_component
            else r
            for r in initial.constructions
        )
        history += tuple(
            ConstructionRecord(
                f"{fitting_identity}/component-{i}",
                p.identity,
                "retained",
                normalization="native normalized diagonal Gaussian",
                support=f"R^{dimension}",
            )
            for i, p in enumerate(components)
        )
        fitted = FrozenImportanceMixture(
            (*components, initial.components[-1]),
            tuple(weights),
            initial.floors,
            initial.defensive_component,
            dimension,
            initial.measure_identity,
            history,
            binding,
        )
    except (_WorkLimitError, FloatingPointError, np.linalg.LinAlgError) as error:
        return finish(
            "failed", f"Retained numerical/work refusal: {type(error).__name__}"
        )
    except Exception as error:
        save(
            "fault.json",
            {
                "type": type(error).__name__,
                "reason": str(error),
                "calls": len(calls),
                "elapsed_seconds": perf_counter() - started,
            },
        )
        raise
    return finish(
        "fitted",
        "Frozen development fit; unseen modes/tails unqualified",
        fitted,
        float(native.fun),
        int(native.status),
    )
