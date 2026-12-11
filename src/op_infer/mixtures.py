"""Frozen defensive mixtures and native development-only cross-entropy fitting."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from op_infer.integration import (
    ImportanceEvaluation,
    ImportanceProposal,
    Points,
    _save_array,
    _save_json,
    _text,
    _validate_proposals,
)

__all__ = [
    "ConstructionRecord",
    "DevelopmentBinding",
    "FrozenImportanceMixture",
    "MixtureWeightFit",
    "fit_defensive_mixture",
]


@dataclass(frozen=True)
class ConstructionRecord:
    """Caller-owned local-construction outcome, including failures and exclusions."""

    identity: str
    proposal_identity: str | None
    status: Literal["retained", "failed", "excluded"]
    reason: str | None = None
    normalization: str | None = None
    support: str | None = None

    def __post_init__(self) -> None:
        """Validate declared construction outcomes."""
        _text(self.identity, "construction identity")
        if self.status not in {"retained", "failed", "excluded"}:
            msg = "Unknown construction status"
            raise ValueError(msg)
        if self.status == "failed" and self.proposal_identity is not None:
            msg = "Failed construction cannot supply a proposal identity"
            raise ValueError(msg)
        if self.status == "excluded" and self.proposal_identity is None:
            msg = "Excluded construction requires its candidate proposal identity"
            raise ValueError(msg)
        if self.proposal_identity is not None:
            _text(self.proposal_identity, "proposal identity")
        if self.status == "retained":
            for name, value in (
                ("proposal", self.proposal_identity),
                ("normalization", self.normalization),
                ("support", self.support),
            ):
                if value is None:
                    msg = f"Retained construction requires {name} declaration"
                    raise ValueError(msg)
                _text(value, name)
        elif self.reason is None:
            msg = "Failed/excluded constructions require a reason"
            raise ValueError(msg)
        else:
            _text(self.reason, "construction reason")


@dataclass(frozen=True)
class DevelopmentBinding:
    """Bind the original bank; declarations do not prove independence."""

    identity: str
    fitting_identity: str
    receipt_identity: str
    target_identity: str
    original_proposal_identity: str
    draw_identity: str
    draw_digest: str
    sampling_scheme: str
    replicate_identity: str
    draw_count: int
    runtime: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class FrozenImportanceMixture:
    """Ordered normalized components and fixed weights in a declared base measure.

    The identity binds declarations, not callback code or closure immutability.
    Normalization and support remain caller-qualified. A boxed mode search does
    not truncate a full-space Gaussian. No evaluation-time weight fitting occurs.
    """

    components: tuple[ImportanceProposal, ...]
    weights: tuple[float, ...]
    floors: tuple[float, ...]
    defensive_component: str
    dimension: int
    measure_identity: str
    constructions: tuple[ConstructionRecord, ...]
    development: DevelopmentBinding | None = None

    def __post_init__(self) -> None:
        """Own immutable controls and validate complete construction history."""
        object.__setattr__(self, "components", tuple(self.components))
        object.__setattr__(self, "weights", tuple(float(w) for w in self.weights))
        object.__setattr__(self, "floors", tuple(float(w) for w in self.floors))
        object.__setattr__(self, "constructions", tuple(self.constructions))
        probability = _validate_proposals(
            self.components, self.weights, self.defensive_component
        )
        _text(self.measure_identity, "coordinate/base-measure identity")
        floors = np.asarray(self.floors, dtype=np.float64)
        if (
            type(self.dimension) is not int
            or self.dimension < 1
            or floors.shape != probability.shape
            or not np.all(np.isfinite(floors))
            or np.any(floors <= 0)
            or floors.sum() > 1
            or np.any(probability < floors)
        ):
            msg = (
                "Positive feasible floors, dimension and weights above floors required"
            )
            raise ValueError(msg)
        identities = [r.identity for r in self.constructions]
        retained = [
            r.proposal_identity for r in self.constructions if r.status == "retained"
        ]
        if (
            len(set(identities)) != len(identities)
            or len(retained) != len(self.components)
            or set(retained) != {p.identity for p in self.components}
        ):
            msg = (
                "Unique construction history must identify each retained component once"
            )
            raise ValueError(msg)
        excluded = {
            r.proposal_identity for r in self.constructions if r.status == "excluded"
        }
        if excluded.intersection(retained):
            msg = "Excluded candidates cannot remain active mixture components"
            raise ValueError(msg)
        if self.development is not None:
            for name, value in asdict(self.development).items():
                if name not in {"draw_count", "runtime"}:
                    _text(value, name)
            if self.development.identity == self.development.fitting_identity:
                msg = "Development and fitting operations need distinct identities"
                raise ValueError(msg)

    def metadata(self) -> dict[str, object]:
        """Return canonical declarations without serializing callback objects."""
        return {
            "components": [p.identity for p in self.components],
            "mode_identities": [p.mode_identity for p in self.components],
            "weights": self.weights,
            "floors": self.floors,
            "defensive_component": self.defensive_component,
            "dimension": self.dimension,
            "measure_identity": self.measure_identity,
            "constructions": [asdict(r) for r in self.constructions],
            "development": asdict(self.development) if self.development else None,
        }

    @property
    def identity(self) -> str:
        """Fingerprint ordered declarations without authenticating callbacks."""
        return hashlib.sha256(
            json.dumps(self.metadata(), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


@dataclass(frozen=True)
class MixtureWeightFit:
    """Native fitting outcome; unsuccessful fitting yields no replacement mixture."""

    status: Literal["fitted", "unreadable", "failed"]
    initial: FrozenImportanceMixture
    binding: DevelopmentBinding
    maxiter: int
    ftol: float
    mixture: FrozenImportanceMixture | None
    native_status: int | None
    native_message: str | None
    iterations: int | None
    evaluations: int | None
    objective: float | None
    reason: str | None
    native_weights: tuple[float, ...] | None


def _binding(
    development: ImportanceEvaluation, identity: str, fitting: str, receipt: str
) -> DevelopmentBinding:
    for name, value in (
        ("development identity", identity),
        ("fitting identity", fitting),
        ("caller-owned receipt", receipt),
    ):
        _text(value, name)
    digest = development.summary.draw_digest
    if digest is None:
        msg = "Development bank requires a node digest"
        raise ValueError(msg)
    return DevelopmentBinding(
        identity,
        fitting,
        receipt,
        development.summary.target_identity,
        development.summary.proposal_identity,
        development.summary.draw_identity,
        digest,
        development.sampling_scheme,
        development.replicate_identity,
        development.summary.draw_count,
        (
            ("module_sha256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            ("python", sys.version),
            *((name, version(name)) for name in ("op-infer", "numpy", "scipy")),
        ),
    )


def _log_weighted_sum(log_weights: Points, values: Points) -> float:
    """Reduce normalized signed contributions without exponentiating weights first.

    Finite tiny weights can multiply large values into representable terms.
    Mathematical zero weights/values remain zero; no development row is removed.
    The final scalar still has ordinary floating-point range and rounding limits.
    """
    if not np.all(np.isfinite(values)):
        msg = "Nonfinite weighted objective values"
        raise FloatingPointError(msg)
    shifted = log_weights - np.max(log_weights)
    log_alpha = shifted - logsumexp(shifted)
    # Preserve value mantissas for normal weights: logging large opposite-signed
    # values first can amplify log-roundoff catastrophically after cancellation.
    alpha = np.exp(log_alpha)
    ordinary = alpha >= np.finfo(float).tiny
    terms = np.zeros_like(values)
    terms[ordinary] = alpha[ordinary] * values[ordinary]
    recover = ~ordinary & np.isfinite(log_alpha) & (values != 0)
    with np.errstate(divide="ignore", over="raise", invalid="raise"):
        terms[recover] = np.sign(values[recover]) * np.exp(
            log_alpha[recover] + np.log(np.abs(values[recover]))
        )
    return math.fsum(float(term) for term in terms)


def fit_defensive_mixture(  # noqa: C901, PLR0912, PLR0913, PLR0915 - ordered fitting/failure stages
    initial: FrozenImportanceMixture,
    development: ImportanceEvaluation,
    *,
    development_identity: str,
    fitting_identity: str,
    receipt_identity: str,
    maxiter: int = 200,
    ftol: float = 1e-10,
    directory: Path | None = None,
) -> MixtureWeightFit:
    """Fit positive weights by native SLSQP on a frozen development bank.

    Minimize the development-importance-weighted negative log mixture density.
    This self-normalized finite-bank cross-entropy objective is not second-moment
    optimization or evidence of unseen-mode coverage. Zero-weight nodes stay in
    the bank with zero fitting contribution; invalid/failed nodes are not dropped.
    The original evaluation must use the same ordered components and initial
    mixture weights, so its raw weights bind the declared reference proposal.

    Provide a fresh directory or retain the caller-owned receipt identified by
    receipt_identity. Identities do not establish development/evaluation independence.
    Unexpected optimizer/storage faults propagate; native non-success is retained.

    Returns:
        Frozen successful mixture or a retained unsuccessful native outcome.

    Raises:
        ValueError: Controls, bank binding or directory contract is invalid.
        FileExistsError: A supplied artifact directory already exists.
    """
    binding = _binding(
        development, development_identity, fitting_identity, receipt_identity
    )
    if initial.development is not None:
        msg = "Start a new explicitly registered fit from an unfitted initial mixture"
        raise ValueError(msg)
    if (
        type(maxiter) is not int
        or maxiter < 1
        or not np.isfinite(ftol)
        or ftol <= 0
        or binding.identity == binding.fitting_identity
    ):
        msg = "Positive controls and distinct operation identities required"
        raise ValueError(msg)
    summary = development.summary
    if (
        summary.proposal_identity != initial.identity
        or summary.proposal_components != tuple(p.identity for p in initial.components)
        or summary.proposal_weights != initial.weights
        or summary.defensive_component != initial.defensive_component
        or development.nodes.shape[1] != initial.dimension
    ):
        msg = (
            "Development evaluation must bind the initial ordered mixture and dimension"
        )
        raise ValueError(msg)
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        _save_json(
            directory / "plan.json",
            {
                "initial": initial.metadata(),
                "binding": asdict(binding),
                "method": "SLSQP",
                "objective": "development-weighted negative log mixture density",
                "maxiter": maxiter,
                "ftol": ftol,
            },
        )
        _save_json(directory / "source.json", dict(binding.runtime))
        _save_array(directory, "nodes", development.nodes)
        for index, values in enumerate(development.component_log_densities):
            _save_array(directory, f"component-{index}", values)
        if development.log_weights is not None:
            _save_array(directory, "development-log-weights", development.log_weights)

    def finish(  # noqa: PLR0913, PLR0917 - explicit native outcome fields
        status: Literal["fitted", "unreadable", "failed"],
        mixture: FrozenImportanceMixture | None = None,
        native_status: int | None = None,
        message: str | None = None,
        nit: int | None = None,
        nfev: int | None = None,
        objective: float | None = None,
        reason: str | None = None,
        native_weights: tuple[float, ...] | None = None,
    ) -> MixtureWeightFit:
        result = MixtureWeightFit(
            status,
            initial,
            binding,
            maxiter,
            ftol,
            mixture,
            native_status,
            message,
            nit,
            nfev,
            objective,
            reason,
            native_weights,
        )
        if directory is not None:
            _save_json(
                directory / "result.json",
                {
                    "status": status,
                    "mixture": mixture.metadata() if mixture else None,
                    "native_status": native_status,
                    "native_message": message,
                    "iterations": nit,
                    "evaluations": nfev,
                    "objective": objective,
                    "reason": reason,
                    "native_weights": [
                        w if np.isfinite(w) else None for w in native_weights
                    ]
                    if native_weights is not None
                    else None,
                },
            )
        return result

    if summary.status != "estimated" or development.log_weights is None:
        return finish(
            "unreadable",
            reason="Invalid/all-zero development bank; no nodes dropped",
        )
    if len(development.component_log_densities) != len(initial.components):
        msg = "Complete development component densities required"
        raise ValueError(msg)
    logw = development.log_weights
    densities = np.stack(development.component_log_densities)
    if (
        logw.shape != (summary.draw_count,)
        or densities.shape != (len(initial.components), summary.draw_count)
        or np.any(np.isnan(logw) | np.isposinf(logw))
        or not np.any(np.isfinite(logw))
        or np.any(np.isnan(densities) | np.isposinf(densities))
        or not np.all(
            np.isfinite(logsumexp(np.log(initial.weights)[:, None] + densities, axis=0))
        )
    ):
        return finish(
            "unreadable", reason="Invalid development raw arrays; no nodes dropped"
        )
    scaled = np.exp(logw - np.max(logw))
    alpha = scaled / scaled.sum()
    _save_array(directory, "normalized-development-weights", alpha)

    def objective(weights: Points) -> float:
        mixture = logsumexp(np.log(weights)[:, None] + densities, axis=0)
        return -_log_weighted_sum(logw, mixture)

    try:
        native = minimize(
            objective,
            np.asarray(initial.weights),
            method="SLSQP",
            bounds=tuple((floor, 1.0) for floor in initial.floors),
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1)},
            options={"maxiter": maxiter, "ftol": ftol},
        )
    except Exception as error:
        if directory is not None:
            _save_json(
                directory / "fault.json",
                {"type": type(error).__name__, "message": str(error)},
            )
        raise
    native_weights = tuple(float(w) for w in native.x)
    _save_array(directory, "native-weights", np.asarray(native.x, dtype=np.float64))
    value = float(native.fun) if np.isfinite(native.fun) else None
    fitted = None
    reason = None
    if native.success and value is not None:
        try:
            fitted = replace(
                initial, weights=tuple(float(w) for w in native.x), development=binding
            )
        except ValueError as error:
            reason = f"Native output violates frozen mixture controls: {error}"
    else:
        reason = "Native optimization did not succeed with a finite objective"
    return finish(
        "fitted" if fitted else "failed",
        fitted,
        int(native.status) if "status" in native else None,
        str(native.message),
        int(native.nit) if "nit" in native else None,
        int(native.nfev) if "nfev" in native else None,
        value,
        reason,
        native_weights,
    )
