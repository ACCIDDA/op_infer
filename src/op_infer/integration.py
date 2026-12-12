"""Raw defensive-mixture importance integration with retained unit attempts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

type Points = NDArray[np.float64]
type LogTarget = Callable[[Points], Points]

__all__ = [
    "ImportanceEvaluation",
    "ImportanceProposal",
    "NumericalIntegrationError",
    "UnitIntegrationResult",
    "evaluate_importance_nodes",
    "integrate_unit_importance",
]


@dataclass(frozen=True)
class ImportanceProposal:
    """Caller-qualified normalized sampler/density pair in integration coordinates.

    Attributes:
        identity: Nonempty caller-assigned component identity, unique within a mixture.
        sample: Caller-owned sampler taking a NumPy Generator and positive count;
            returns finite floating (count, dimension) nodes in integration coordinates.
            The evaluator does not call it when nodes are supplied.
        logpdf: Caller-owned normalized component log density; accepts (count,
            dimension) nodes and returns one real floating log density per node.
            Normalization, coordinate measure and support remain caller qualifications.
        mode_identity: Optional caller-assigned local-mode identity; None declares no
            such identity and does not assert global mode coverage.
    """

    identity: str
    sample: Callable[[np.random.Generator, int], Points]
    logpdf: LogTarget
    mode_identity: str | None = None


@dataclass(frozen=True)
class UnitIntegrationResult:
    """One planned attempt; an estimate and raw ESS never establish adequacy.

    Attributes:
        status: Estimated, unreadable or failed. Estimated means raw arithmetic yielded
            a usable log estimate, not adequate integration or finite variance.
        unit_id: Caller identity of the integrated unit.
        parameter_id: Caller identity of the conditioning parameter point.
        attempt_id: Caller identity of this planned attempt, including unsuccessful
            attempts.
        draw_identity: Caller identity of the planned random or deterministic node bank.
        target_identity: Caller identity of the target density, coordinate measure,
            support and included factors; metadata do not authenticate the target
            callback.
        proposal_identity: Caller identity of the complete proposal construction,
            separate from component identities.
        defensive_component: Identity of the declared defensive component; its positive
            weight alone does not certify support.
        proposal_components: Ordered identities of all mixture components.
        proposal_weights: Positive normalized component probabilities in component
            order. Raw weights use the whole-mixture density.
        mode_identities: Optional mode identity for each component, in component order.
        mode_search_identity: Caller identity for a used mode search, or None when not
            used.
        mode_search_status: Not_used, succeeded or failed as declared by the caller;
            failed search yields a failed attempt without an estimate.
        draw_count: Complete planned node count; supplied-node evaluation uses the
            number of supplied nodes.
        completed_draw_count: Number of nodes successfully supplied/generated, not the
            number with valid target weights. Supplied-node evaluation retains the full
            count even if a later callback refuses.
        draw_digest: SHA256 of node shape, float64/little-endian declaration and bytes,
            or None if a complete sampled bank was not available.
        log_estimate: Log of the raw equal-weight importance mean, or None for
            unsuccessful/unreadable attempts. It is not a mean log weight or a smoothed
            evidence estimate.
        ess: Raw Kish weight ESS when available; zero for an all-zero unreadable bank
            and None for invalid/unavailable weights. It is descriptive and establishes
            no adequacy.
        finite_weight_count: Count of valid finite log weights when weight
            classification completed; zero if that stage was not reached.
        zero_weight_count: Count of valid negative-infinity log weights, representing
            exact zero weight; zero if classification was unavailable.
        invalid_weight_count: Count of invalid weights/densities when classification
            completed. Invalid rows are retained and make the estimate unreadable; no
            finite-subset estimate replaces it.
        reason: Explanation for unreadable/failed status, or None for an estimated
            result. Unexpected programming faults propagate rather than becoming this
            result.
    """

    status: Literal["estimated", "unreadable", "failed"]
    unit_id: str
    parameter_id: str
    attempt_id: str
    draw_identity: str
    target_identity: str
    proposal_identity: str
    defensive_component: str
    proposal_components: tuple[str, ...]
    proposal_weights: tuple[float, ...]
    mode_identities: tuple[str | None, ...]
    mode_search_identity: str | None
    mode_search_status: Literal["not_used", "succeeded", "failed"]
    draw_count: int
    completed_draw_count: int
    draw_digest: str | None
    log_estimate: float | None
    ess: float | None
    finite_weight_count: int
    zero_weight_count: int
    invalid_weight_count: int
    reason: str | None


def _text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        msg = f"{name} must be a nonempty identity"
        raise ValueError(msg)


def _validate_proposals(
    components: tuple[ImportanceProposal, ...],
    weights: tuple[float, ...],
    defensive_component: str,
) -> Points:
    if not components or any(not isinstance(p, ImportanceProposal) for p in components):
        msg = "At least one ImportanceProposal is required"
        raise ValueError(msg)
    ids = tuple(p.identity for p in components)
    for proposal in components:
        _text(proposal.identity, "component identity")
        if proposal.mode_identity is not None:
            _text(proposal.mode_identity, "mode identity")
        if not callable(proposal.sample) or not callable(proposal.logpdf):
            msg = "Proposal sampler and log density must be callable"
            raise TypeError(msg)
    probability = np.asarray(weights, dtype=np.float64)
    if (
        probability.shape != (len(components),)
        or not np.all(np.isfinite(probability))
        or np.any(probability <= 0)
        or not np.isclose(probability.sum(), 1.0, rtol=0, atol=1e-12)
    ):
        msg = "Mixture weights must be positive and sum to one"
        raise ValueError(msg)
    if len(set(ids)) != len(ids) or defensive_component not in ids:
        msg = "Unique component identities must include the defensive component"
        raise ValueError(msg)
    return probability


def _sample_component(
    proposal: ImportanceProposal,
    rng: np.random.Generator,
    count: int,
    dimension: int,
) -> Points:
    values = _real_values(proposal.sample(rng, count))
    if (
        values.shape != (count, dimension)
        or values.dtype.kind != "f"
        or not np.all(np.isfinite(values))
    ):
        msg = f"Invalid sampled points from component {proposal.identity}"
        raise ValueError(msg)
    return np.asarray(values, dtype=np.float64)


def _validate_metadata(
    identities: tuple[tuple[str, str], ...],
    counts: tuple[tuple[str, int], ...],
    mode_identity: str | None,
    mode_status: str,
) -> None:
    for name, value in identities:
        _text(value, name)
    for name, count in counts:
        if type(count) is not int or count < 1:
            msg = f"{name} must be a positive integer"
            raise ValueError(msg)
    if mode_status not in {"not_used", "succeeded", "failed"}:
        msg = "Invalid caller-owned mode-search status"
        raise ValueError(msg)
    if mode_identity is not None:
        _text(mode_identity, "mode-search identity")
    if (mode_status == "not_used") != (mode_identity is None):
        msg = "Used mode search requires an identity; unused search has none"
        raise ValueError(msg)


def integrate_unit_importance(  # noqa: PLR0913 - explicit target/attempt identities
    target: LogTarget,
    proposals: tuple[ImportanceProposal, ...],
    weights: tuple[float, ...],
    *,
    defensive_component: str,
    dimension: int,
    draw_count: int,
    rng: np.random.Generator,
    unit_id: str,
    parameter_id: str,
    attempt_id: str,
    draw_identity: str,
    target_identity: str,
    proposal_identity: str,
    mode_search_identity: str | None = None,
    mode_search_status: Literal["not_used", "succeeded", "failed"] = "not_used",
) -> UnitIntegrationResult:
    """Estimate an integral using the actual whole-mixture proposal density.

    Caller owns the target measure, bounds, latent prior and Jacobian inclusion,
    normalized proposal laws, tail/support qualification and RNG state. No mode
    search, Laplace construction or adequacy gate occurs here. Expected numerical
    callback failures retain a failed attempt, with no invented estimate or dropped
    weights. Unexpected exceptions propagate to the caller's attempt ledger.

    Returns:
        Attempt record including raw weight counts and Kish ESS.

    Raises:
        ValueError: Metadata, dimensions or mixture controls are invalid.
        TypeError: RNG or callbacks do not satisfy the declared interface.
    """
    names = (
        ("unit_id", unit_id),
        ("parameter_id", parameter_id),
        ("attempt_id", attempt_id),
        ("draw_identity", draw_identity),
        ("target_identity", target_identity),
        ("proposal_identity", proposal_identity),
        ("defensive_component", defensive_component),
    )
    _validate_metadata(
        names,
        (("dimension", dimension), ("draw_count", draw_count)),
        mode_search_identity,
        mode_search_status,
    )
    if not isinstance(rng, np.random.Generator) or not callable(target):
        msg = "Explicit Generator and callable log target required"
        raise TypeError(msg)
    components = tuple(proposals)
    probability = _validate_proposals(components, weights, defensive_component)
    ids = tuple(p.identity for p in components)

    def result(  # noqa: PLR0913, PLR0917 - separate measured attempt outcomes
        status: Literal["estimated", "unreadable", "failed"],
        completed: int,
        digest: str | None,
        estimate: float | None,
        ess: float | None,
        finite: int,
        zero: int,
        invalid: int,
        reason: str | None,
    ) -> UnitIntegrationResult:
        return UnitIntegrationResult(
            status,
            unit_id,
            parameter_id,
            attempt_id,
            draw_identity,
            target_identity,
            proposal_identity,
            defensive_component,
            ids,
            tuple(float(w) for w in probability),
            tuple(p.mode_identity for p in components),
            mode_search_identity,
            mode_search_status,
            draw_count,
            completed,
            digest,
            estimate,
            ess,
            finite,
            zero,
            invalid,
            reason,
        )

    if mode_search_status == "failed":
        return result(
            "failed", 0, None, None, None, 0, 0, 0, "Caller reported failed mode search"
        )
    points = np.empty((draw_count, dimension), dtype=np.float64)
    completed = 0
    digest = None
    stage = "sampling"
    try:
        labels = rng.choice(len(components), size=draw_count, p=probability)
        for index, proposal in enumerate(components):
            selected = labels == index
            count = int(selected.sum())
            if not count:
                continue
            points[selected] = _sample_component(proposal, rng, count, dimension)
            completed += count
        digest = hashlib.sha256(
            f"{points.shape}:float64:little".encode() + points.astype("<f8").tobytes()
        ).hexdigest()
        return evaluate_importance_nodes(
            target,
            components,
            weights,
            points,
            defensive_component=defensive_component,
            unit_id=unit_id,
            parameter_id=parameter_id,
            attempt_id=attempt_id,
            draw_identity=draw_identity,
            target_identity=target_identity,
            proposal_identity=proposal_identity,
            sampling_scheme="iid",
            replicate_identity=draw_identity,
            mode_search_identity=mode_search_identity,
            mode_search_status=mode_search_status,
        ).summary
    except NumericalIntegrationError as error:
        return result(
            "failed",
            completed,
            digest,
            None,
            None,
            0,
            0,
            0,
            f"{stage}: {type(error).__name__}: {error}",
        )


class NumericalIntegrationError(Exception):
    """Explicit expected numerical refusal; ordinary programming faults propagate."""


type SamplingScheme = Literal["iid", "randomized_qmc", "deterministic", "dependent"]


@dataclass(frozen=True)
class ImportanceEvaluation:
    """Raw equal-weight evaluation; declared sampling does not certify independence.

    Arrays are owned read-only copies, including partial/nonfinite outputs.
    Unavailable stages are None. No confidence interval or adequacy is inferred.

    Attributes:
        summary: Complete planned-attempt result, including unavailable estimates and
            diagnostic-only ESS.
        sampling_scheme: Caller-declared iid, randomized_qmc, deterministic or dependent
            bank construction. This declaration supplies no independence or
            confidence-interval guarantee.
        replicate_identity: Caller identity of the complete evaluation or whole
            scramble, separate from individual node addresses.
        nodes: Owned read-only float64 (count, dimension) copy in integration
            coordinates; persisted before callbacks when a fresh directory is supplied.
        target_log_values: Owned read-only float64 (count,) target log values, including
            nonfinite values, or None when unavailable.
        component_log_densities: Tuple of owned read-only float64 (count,) component
            density arrays for completed stages, in component order. It can be an empty
            or partial prefix after numerical refusal.
        mixture_log_density: Owned read-only float64 (count,) whole-mixture log density,
            or None before that stage.
        log_weights: Owned read-only float64 (count,) raw target-minus-mixture log
            weights, including nonfinite outputs, or None before that stage.
        outcomes: One label per node: finite, zero, invalid or unresolved. Numerical
            refusal before weight construction leaves all nodes unresolved.
        evaluated_node_count: Full node count if log weights were constructed, including
            invalid rows; otherwise zero. It is not a successful finite-weight count.
        unresolved_node_count: Full node count when weight construction was unavailable;
            otherwise zero. Unresolved nodes are not likelihood zeros.
    """

    summary: UnitIntegrationResult
    sampling_scheme: SamplingScheme
    replicate_identity: str
    nodes: Points
    target_log_values: Points | None
    component_log_densities: tuple[Points, ...]
    mixture_log_density: Points | None
    log_weights: Points | None
    outcomes: tuple[str, ...]
    evaluated_node_count: int
    unresolved_node_count: int


def _owned(values: Points) -> Points:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _save_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def _save_array(directory: Path | None, name: str, values: Points) -> None:
    if directory is not None:
        temporary = directory / f"{name}.tmp"
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
        temporary.replace(directory / f"{name}.npy")


def _summarize_weights(
    logw: Points, invalid: NDArray[np.bool_]
) -> tuple[
    Literal["estimated", "unreadable"],
    float | None,
    float | None,
    int,
    int,
    int,
    str | None,
]:
    finite = int((np.isfinite(logw) & ~invalid).sum())
    zero = int((np.isneginf(logw) & ~invalid).sum())
    bad = int(invalid.sum())
    if bad:
        return (
            "unreadable",
            None,
            None,
            finite,
            zero,
            bad,
            "Invalid weights; no weights were dropped",
        )
    if not finite:
        return (
            "unreadable",
            None,
            0.0,
            0,
            zero,
            0,
            "All weights zero: proposal may have missed mode or support",
        )
    shift = float(np.max(logw))
    shifted = np.exp(logw - shift)
    normalized = shifted / shifted.sum()
    return (
        "estimated",
        shift + float(np.log(shifted.sum() / len(logw))),
        float(1.0 / np.square(normalized).sum()),
        finite,
        zero,
        0,
        None,
    )


def _real_values(value: object) -> Points:
    if isinstance(value, np.ma.MaskedArray):
        msg = "Masked arrays are not an integration input"
        raise TypeError(msg)
    raw = np.asarray(value)
    if raw.dtype.kind != "f":
        msg = "Integration arrays must be real floating arrays"
        raise TypeError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        result = _owned(raw)
    if np.any(np.isfinite(raw) & ~np.isfinite(result)):
        msg = "Finite integration values must be representable as float64"
        raise ValueError(msg)
    return result


def _density_values(
    callback: LogTarget, points: Points, directory: Path | None, name: str
) -> Points:
    raw = callback(points)
    if isinstance(raw, np.ma.MaskedArray):
        _save_array(
            directory,
            f"{name}-mask",
            np.asarray(np.broadcast_to(raw.mask, raw.shape), dtype=np.float64),
        )
    _save_array(directory, name, np.asarray(raw))
    result = _real_values(raw)
    _require_count(result, len(points))
    return result


def _require_mode(status: str) -> None:
    if status == "failed":
        msg = "Caller reported failed mode search"
        raise NumericalIntegrationError(msg)


def _require_count(values: Points, count: int) -> None:
    if values.shape != (count,):
        msg = "Log target and component densities require one value per draw"
        raise ValueError(msg)


def evaluate_importance_nodes(  # noqa: C901, PLR0913, PLR0915 - ordered artifact lifecycle
    target: LogTarget,
    proposals: tuple[ImportanceProposal, ...],
    weights: tuple[float, ...],
    nodes: Points,
    *,
    defensive_component: str,
    unit_id: str,
    parameter_id: str,
    attempt_id: str,
    draw_identity: str,
    target_identity: str,
    proposal_identity: str,
    sampling_scheme: SamplingScheme,
    replicate_identity: str,
    directory: Path | None = None,
    mode_search_identity: str | None = None,
    mode_search_status: Literal["not_used", "succeeded", "failed"] = "not_used",
) -> ImportanceEvaluation:
    """Evaluate supplied nodes with the actual normalized whole-mixture density.

    The caller owns the target/base measure and construction of nodes under the
    proposal. This equal-weight mean is not general weighted quadrature. IID and
    independent-scramble uncertainty require separate caller-qualified replication.
    Positive proposal weights, including defensive mass, do not certify support.

    A fresh directory retains nodes before callbacks and every completed stage.
    Without a directory the caller owns persistence. Only NumericalIntegrationError
    becomes a failed result; programming and disk faults propagate. Array artifacts
    retain nonfinite values, while JSON summaries contain finite numbers or null.

    Returns:
        Raw stages, per-node outcomes and the complete planned-denominator summary.

    Raises:
        ValueError: Invalid declarations, nodes or callback shapes.
        TypeError: A target or proposal does not satisfy its interface.
        FileExistsError: The artifact directory already exists.
    """
    for name, value in (
        ("unit_id", unit_id),
        ("parameter_id", parameter_id),
        ("attempt_id", attempt_id),
        ("draw_identity", draw_identity),
        ("target_identity", target_identity),
        ("proposal_identity", proposal_identity),
        ("replicate_identity", replicate_identity),
    ):
        _text(value, name)
    _validate_metadata((), (), mode_search_identity, mode_search_status)
    if sampling_scheme not in {"iid", "randomized_qmc", "deterministic", "dependent"}:
        msg = "Unknown sampling scheme"
        raise ValueError(msg)
    if not callable(target):
        msg = "Callable target required"
        raise TypeError(msg)
    points = _real_values(nodes)
    if points.ndim != 2 or min(points.shape) < 1 or not np.all(np.isfinite(points)):
        msg = "Nodes must be a finite floating (count, dimension) array"
        raise ValueError(msg)
    components = tuple(proposals)
    probability = _validate_proposals(components, weights, defensive_component)
    digest = hashlib.sha256(
        f"{points.shape}:float64:little".encode() + points.astype("<f8").tobytes()
    ).hexdigest()
    count = len(points)
    plan = {
        "unit_id": unit_id,
        "parameter_id": parameter_id,
        "attempt_id": attempt_id,
        "draw_identity": draw_identity,
        "target_identity": target_identity,
        "proposal_identity": proposal_identity,
        "sampling_scheme": sampling_scheme,
        "replicate_identity": replicate_identity,
        "draw_count": count,
        "draw_digest": digest,
        "components": [p.identity for p in components],
        "weights": probability.tolist(),
        "defensive_component": defensive_component,
        "mode_search_identity": mode_search_identity,
        "mode_search_status": mode_search_status,
        "mode_identities": [p.mode_identity for p in components],
    }
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        _save_json(directory / "plan.json", plan)
        _save_json(
            directory / "source.json",
            {
                "module_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "versions": {
                    name: version(name) for name in ("op-infer", "numpy", "scipy")
                },
            },
        )
        _save_array(directory, "nodes", points)
    logp: Points | None = None
    densities: list[Points] = []
    logq: Points | None = None
    logw: Points | None = None
    outcomes = ("unresolved",) * count
    stage = "target"
    status: Literal["estimated", "unreadable", "failed"] = "failed"
    estimate = ess = None
    finite = zero = invalid_count = 0
    reason = None
    try:
        _require_mode(mode_search_status)
        logp = _density_values(target, points, directory, "target")
        for index, proposal in enumerate(components):
            stage = f"component-{index}"
            values = _density_values(proposal.logpdf, points, directory, stage)
            densities.append(values)
        stage = "weights"
        stack = np.stack(densities)
        bad_density = np.any(np.isnan(stack) | np.isposinf(stack), axis=0)
        logq = _owned(logsumexp(np.log(probability)[:, None] + stack, axis=0))
        _save_array(directory, "mixture", logq)
        with np.errstate(invalid="ignore", over="ignore"):
            logw = _owned(logp - logq)
        _save_array(directory, "log-weights", logw)
        invalid = (
            bad_density
            | np.isnan(logw)
            | np.isposinf(logw)
            | ~np.isfinite(logq)
            | (np.isfinite(logp) & np.isneginf(logw))
        )
        outcomes = tuple(
            "invalid" if bad else "zero" if np.isneginf(w) else "finite"
            for w, bad in zip(logw, invalid, strict=True)
        )
        status, estimate, ess, finite, zero, invalid_count, reason = _summarize_weights(
            logw, invalid
        )
    except NumericalIntegrationError as error:
        reason = f"{stage}: {type(error).__name__}: {error}"
    except Exception as error:
        if directory is not None:
            _save_json(
                directory / "fault.json",
                {"stage": stage, "type": type(error).__name__, "message": str(error)},
            )
        raise
    summary = UnitIntegrationResult(
        status,
        unit_id,
        parameter_id,
        attempt_id,
        draw_identity,
        target_identity,
        proposal_identity,
        defensive_component,
        tuple(p.identity for p in components),
        tuple(float(w) for w in probability),
        tuple(p.mode_identity for p in components),
        mode_search_identity,
        mode_search_status,
        count,
        count,
        digest,
        estimate,
        ess,
        finite,
        zero,
        invalid_count,
        reason,
    )
    result = ImportanceEvaluation(
        summary,
        sampling_scheme,
        replicate_identity,
        points,
        logp,
        tuple(densities),
        logq,
        logw,
        outcomes,
        count if logw is not None else 0,
        count if logw is None else 0,
    )
    if directory is not None:
        _save_json(
            directory / "result.json",
            {
                "summary": asdict(summary),
                "outcomes": outcomes,
                "evaluated_node_count": result.evaluated_node_count,
                "unresolved_node_count": result.unresolved_node_count,
            },
        )
    return result
