"""Native unit-wise PSIS with explicit failures and evidence-bound refit recovery.

Active consumer: issue #19. ArviZ Stats owns smoothing and tail fitting; this
adapter records one attempt rather than implementing a sampler or comparison.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, NamedTuple, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import logsumexp

from op_infer.adapters.sensitivity import SensitivityValue, _implementation_source
from op_infer.loo import LOORecord  # noqa: TC001 -- runtime Pydantic dataclass field
from op_infer.posterior import ArtifactReference, BackendVersion, Qualification

if TYPE_CHECKING:
    from numpy.typing import NDArray


class PSISContext(BaseModel):
    """Declare the complete unit, target, assessed full-data fit and dataset.

    The target includes the predictive scoring definition and unit likelihood
    factorization. References are caller claims, not authentication of artifacts.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    unit_id: Annotated[str, Field(min_length=1, pattern=r"\S")]
    training_ids: tuple[str, ...]
    model: ArtifactReference
    target: ArtifactReference
    data_identity: ArtifactReference
    execution: ArtifactReference
    posterior: ArtifactReference
    posterior_qualification: Qualification

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if (
            not self.training_ids
            or len(set(self.training_ids)) != len(self.training_ids)
            or self.unit_id in self.training_ids
            or any(not value.strip() for value in self.training_ids)
            or self.posterior_qualification.status != "qualified"
            or self.posterior_qualification.scope != self.posterior
        ):
            msg = (
                "Declare a complete complement and evidence bound to the full-data fit"
            )
            raise ValueError(msg)
        return self


class PSISAttempt(BaseModel):
    """One immutable attempt, keeping diagnostic numbers distinct from usable scores."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    context: PSISContext
    log_likelihood: ArtifactReference
    implementation: ArtifactReference
    controls: ArtifactReference
    backend_versions: tuple[BackendVersion, ...]
    sample_shape: tuple[int, int]
    n_nonfinite: Annotated[int, Field(ge=0)]
    status: Literal["usable", "failed", "nonfinite", "undefined"]
    reason: str | None
    max_pareto_k: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
    relative_efficiency: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    raw_log_predictive: SensitivityValue
    smoothed_log_predictive: SensitivityValue
    pareto_k: SensitivityValue
    weights: ArtifactReference | None
    usable_log_predictive: Annotated[float, Field(allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def _status(self) -> Self:
        if (self.status == "usable") != (self.usable_log_predictive is not None) or (
            self.status == "usable"
        ) != (self.reason is None):
            msg = "Only a successful native tail check can supply a usable score"
            raise ValueError(msg)
        if self.status == "usable" and (
            self.n_nonfinite != 0
            or self.weights is None
            or self.pareto_k.status != "available"
            or self.pareto_k.value is None
            or self.pareto_k.value > self.max_pareto_k
            or self.smoothed_log_predictive.value != self.usable_log_predictive
        ):
            msg = "A usable PSIS score needs finite accepted native diagnostics"
            raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Bind the complete failed or successful attempt to immutable content."""
        return ArtifactReference.from_bytes(
            self.model_dump_json().encode(), kind="unit-psis-attempt-v1"
        )


class PSISResult(NamedTuple):
    """Native normalized weights, if computed, and the complete attempt record.

    Weights from an unsuccessful attempt are diagnostic only. Save the inputs
    before calling, and retain the returned read-only weights with this record.
    """

    weights: NDArray[np.float64] | None
    record: PSISAttempt


def _value(value: float | None, method: str, reason: str) -> SensitivityValue:
    if value is not None and np.isfinite(value):
        return SensitivityValue(method=method, status="available", value=value)
    return SensitivityValue(
        method=method, status="undefined", value=None, reason=reason
    )


def _array_reference(array: NDArray[np.generic], kind: str) -> ArtifactReference:
    header = json.dumps({"shape": array.shape, "dtype": array.dtype.str}).encode()
    return ArtifactReference.from_bytes(header + array.tobytes(order="C"), kind=kind)


def psis_unit(
    log_likelihood: NDArray[np.generic],
    *,
    context: PSISContext,
    max_pareto_k: float,
    relative_efficiency: float = 1.0,
) -> PSISResult:
    """Approximate one held-out unit with the native ArviZ Stats 1.x PSIS kernel.

    Supply one complete-unit log likelihood per assessed full-posterior draw,
    with chain/draw axes. Choose the tail threshold before examining results.
    No sample filtering, retry or plain-importance recovery occurs. In native
    ArviZ Stats 1.x, psislw negates its input: passing log likelihood therefore
    smooths the intended inverse-likelihood weights. SciPy normalizes weights
    and evaluates the predictive mixture. This is a predictive-density reading,
    not a model-comparison resampling or an adequacy certificate.

    Returns:
        A retained attempt; usable_log_predictive is absent after any failed,
        undefined or nonfinite outcome. Plain-IS values remain diagnostic only.

    Raises:
        TypeError: Inputs are not unmasked floating host NumPy arrays.
        ValueError: Shapes, work counts or prespecified controls are invalid.
        ImportError: The diagnostics extra is unavailable.
    """
    if (
        not isinstance(log_likelihood, np.ndarray)
        or isinstance(log_likelihood, np.ma.MaskedArray)
        or log_likelihood.dtype.kind != "f"
    ):
        msg = "Supply unmasked floating host NumPy log likelihoods"
        raise TypeError(msg)
    if (
        log_likelihood.ndim != 2
        or log_likelihood.shape[0] < 1
        or log_likelihood.shape[1] < 4
        or log_likelihood.size < 25
        or isinstance(max_pareto_k, bool)
        or not np.isfinite(max_pareto_k)
        or not 0 < max_pareto_k < 1
        or isinstance(relative_efficiency, bool)
        or not np.isfinite(relative_efficiency)
        or relative_efficiency <= 0
    ):
        msg = (
            "Require chain/draw arrays, at least 25 draws and finite positive controls"
        )
        raise ValueError(msg)
    context = PSISContext.model_validate(context)
    original = np.array(log_likelihood, copy=True)
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.array(original, dtype=np.float64, copy=True)
    nonfinite = int(np.count_nonzero(~np.isfinite(values)))
    weights = None
    raw_value = smoothed_value = tail_value = None
    status: Literal["usable", "failed", "nonfinite", "undefined"] = "nonfinite"
    reason: str | None = (
        "Nonfinite or nonrepresentable float64 likelihoods; no draws discarded"
    )
    if not nonfinite:
        raw_value = float(np.log(values.size) - logsumexp(-values))
        stats = importlib.import_module("arviz_stats.base").array_stats
        try:
            smoothed, k = stats.psislw(values, r_eff=relative_efficiency, axis=(0, 1))
            tail_value = float(k)
            normalized = np.asarray(smoothed, dtype=np.float64) - logsumexp(smoothed)
            weights = np.array(np.exp(normalized), copy=True)
            weights.setflags(write=False)
            smoothed_value = float(logsumexp(values + normalized))
            if (
                not np.isfinite(tail_value)
                or not np.isfinite(smoothed_value)
                or not np.all(np.isfinite(weights))
                or not float(weights.sum()) > 0
            ):
                status, reason = (
                    "undefined",
                    "Native tail, weights or predictive density is nonfinite",
                )
            elif tail_value > max_pareto_k:
                status, reason = (
                    "failed",
                    "Native upper-tail shape exceeds the prespecified threshold",
                )
            else:
                status, reason = "usable", None
        except (ValueError, FloatingPointError) as error:
            status, reason = (
                "failed",
                f"Native PSIS refusal: {type(error).__name__}: {error}",
            )
    record = PSISAttempt(
        context=context,
        log_likelihood=_array_reference(original, "unit-log-likelihood-v1"),
        implementation=ArtifactReference.from_bytes(
            Path(__file__).read_bytes() + _implementation_source(),
            kind="unit-psis-native-source-v1",
        ),
        controls=ArtifactReference.from_bytes(
            json.dumps(
                {
                    "max_pareto_k": max_pareto_k,
                    "relative_efficiency": relative_efficiency,
                    "native_psislw_input": "unit log likelihood",
                    "normalization": "SciPy logsumexp; float64",
                    "failure_policy": "no filtering or fallback",
                },
                sort_keys=True,
            ).encode(),
            kind="unit-psis-controls-v1",
        ),
        backend_versions=tuple(
            BackendVersion(name=name, version=importlib.metadata.version(name))
            for name in ("arviz-stats", "numpy", "scipy")
        ),
        sample_shape=(original.shape[0], original.shape[1]),
        n_nonfinite=nonfinite,
        status=status,
        reason=reason,
        max_pareto_k=max_pareto_k,
        relative_efficiency=relative_efficiency,
        raw_log_predictive=_value(
            raw_value,
            "plain-importance-log-predictive-diagnostic",
            "Raw estimate was not finite or not evaluated",
        ),
        smoothed_log_predictive=_value(
            smoothed_value,
            "native-psis-log-predictive",
            "Native mixture was not finite or not evaluated",
        ),
        pareto_k=_value(
            tail_value,
            "native-psis-upper-tail-k",
            "Native tail was not finite or not evaluated",
        ),
        weights=None
        if weights is None
        else _array_reference(weights, "unit-psis-normalized-weights-v1"),
        usable_log_predictive=smoothed_value if status == "usable" else None,
    )
    return PSISResult(weights, record)


class PSISRefitRecovery(BaseModel):
    """Keep a failed importance attempt beside an independently qualified refit.

    The qualification scope must be the actual refit artifact. It is a caller
    evidence declaration, not verification of external files or scientific claims.
    Existing paired_refit_summary owns downstream comparison and resampling.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    original: PSISAttempt
    refit: LOORecord
    qualification: Qualification

    @model_validator(mode="after")
    def _matching_recovery(self) -> Self:
        c, r = self.original.context, self.refit
        if (
            self.original.status == "usable"
            or r.status != "scored"
            or r.fit_artifact is None
            or self.qualification.status != "qualified"
            or self.qualification.scope != r.fit_artifact
            or any(
                getattr(c, name) != getattr(r, name)
                for name in (
                    "unit_id",
                    "training_ids",
                    "model",
                    "target",
                    "data_identity",
                )
            )
        ):
            msg = "Recovery needs a matching unit refit and fit-bound qualification"
            raise ValueError(msg)
        return self
