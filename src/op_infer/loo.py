"""Caller-owned leave-one-unit-out refits with retained attempt identities.

This executor removes the complete held-out unit before invoking a native fitting
callback. It does not infer conditional-independence structure or implement PSIS.
The active consumer and qualification scope is public issue #19.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from op_infer.calibrate import _write_json_atomically
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey
from op_infer.sbc import _require_manifest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


@dataclass(frozen=True)
class LOOUnit:
    """One complete independent unit/cluster and the identity of its data."""

    unit_id: str
    data: object
    identity: ArtifactReference


@dataclass(frozen=True)
class LOOFit:
    """Caller-owned native fit, with explicit adequacy and retained provenance."""

    posterior: object
    adequate: bool
    artifact: ArtifactReference


@dataclass(frozen=True)
class LOORecord:
    """One planned held-out-unit attempt; failures never become finite scores."""

    unit_id: str
    training_ids: tuple[str, ...]
    model: ArtifactReference
    target: ArtifactReference
    data_identity: ArtifactReference
    execution: ArtifactReference
    key: RandomKey
    score_key: RandomKey
    status: Literal["scored", "inadequate", "nonfinite", "failed"]
    score: float | None
    fit_artifact: ArtifactReference | None
    reason: str | None

    def __post_init__(self) -> None:
        """Refuse invalid status/score combinations, including cached artifacts."""
        if self.status not in {"scored", "inadequate", "nonfinite", "failed"}:
            msg = "Unknown LOO record status"
            raise ValueError(msg)
        if self.status == "scored":
            if (
                self.score is None
                or not np.isfinite(self.score)
                or self.fit_artifact is None
            ):
                msg = "Scored records need finite scores and a retained fit artifact"
                raise ValueError(msg)
        elif self.score is not None:
            msg = "Unsuccessful attempts cannot supply a usable score"
            raise ValueError(msg)


class LOOFailureError(Exception):
    """A caller-classified expected fit/scoring failure, retained without a score."""


def run_unit_refits(  # noqa: PLR0913 -- explicit identities, callbacks and artifact destination
    units: Sequence[LOOUnit],
    *,
    model: ArtifactReference,
    target: ArtifactReference,
    execution: ArtifactReference,
    key: RandomKey,
    fit: Callable[[tuple[LOOUnit, ...], RandomKey], LOOFit],
    score: Callable[[LOOFit, LOOUnit, RandomKey], float],
    directory: Path,
) -> tuple[LOORecord, ...]:
    """Refit on every complement, score the held-out unit, and retain each result.

    The caller must regenerate preprocessing, latent structure and any training
    quantities using only the supplied training units. Native fit artifacts are
    caller-owned and must be saved before returning their content reference.
    Scoring delegates to the callback (e.g. trade-study scoring); no scoring rule
    or sampler is reimplemented. Higher scores must mean better predictions.
    execution identifies callback source, fitting/scoring settings and versions.
    The caller is responsible for matching those declarations to the callbacks.
    A directory is one immutable attempt bank; use a new directory/key for a retry.

    Raises:
        ValueError: Unit IDs, settings, fit metadata or existing artifacts disagree.
        LOOFailureError: Never propagated; expected failures are retained per unit.
        Exception: Unexpected callback faults propagate after saving the plan.
    """
    ids = tuple(unit.unit_id for unit in units)
    if len(ids) < 2 or len(set(ids)) != len(ids) or any(not x.strip() for x in ids):
        msg = "At least two distinct nonempty unit IDs are required"
        raise ValueError(msg)
    data_identity = ArtifactReference.from_bytes(
        json.dumps(
            [
                {"unit_id": u.unit_id, "identity": u.identity.model_dump(mode="json")}
                for u in sorted(units, key=lambda item: item.unit_id)
            ],
            sort_keys=True,
        ).encode(),
        kind="loo-complete-dataset-v1",
    )
    manifest = {
        "schema_version": 1,
        "model": model.model_dump(mode="json"),
        "target": target.model_dump(mode="json"),
        "execution": execution.model_dump(mode="json"),
        "key": key.model_dump(mode="json"),
        "units": [
            {"unit_id": u.unit_id, "identity": u.identity.model_dump(mode="json")}
            for u in units
        ],
        "method": "caller-owned-complement-refit-v1",
    }
    directory.mkdir(parents=True, exist_ok=True)
    _require_manifest(directory, manifest, filename="manifest.json")
    records = []
    for i, unit in enumerate(units):
        training = tuple(u for j, u in enumerate(units) if j != i)
        unit_key = RandomKey(
            seed=key.seed, stream=f"{key.stream}/{key.index}/refit", index=i
        )
        score_key = RandomKey(
            seed=key.seed, stream=f"{key.stream}/{key.index}/score", index=i
        )
        meta = {
            "unit_id": unit.unit_id,
            "training_ids": [u.unit_id for u in training],
            "model": model.model_dump(mode="json"),
            "target": target.model_dump(mode="json"),
            "key": unit_key.model_dump(mode="json"),
            "score_key": score_key.model_dump(mode="json"),
        }
        path = directory / f"unit-{i:08d}.json"
        _write_json_atomically(directory / f"unit-{i:08d}.plan.json", meta)
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["meta"] != meta:
                msg = "Stored LOO result does not match its declared plan"
                raise ValueError(msg)
            decoded = _decode_record(saved["record"])
            if (
                decoded.unit_id != unit.unit_id
                or decoded.training_ids != tuple(u.unit_id for u in training)
                or decoded.model != model
                or decoded.target != target
                or decoded.data_identity != data_identity
                or decoded.execution != execution
                or decoded.score_key != score_key
                or decoded.key != unit_key
            ):
                msg = "Stored LOO record identities do not match its plan"
                raise ValueError(msg)
            records.append(decoded)
            continue
        status: Literal["scored", "inadequate", "nonfinite", "failed"] = "failed"
        value, artifact, reason = None, None, None
        try:
            fitted = fit(training, unit_key)
            if type(fitted.adequate) is not bool:
                msg = "Fit adequacy must be explicitly boolean"
                raise ValueError(msg)
            artifact = fitted.artifact
            if not fitted.adequate:
                status, reason = "inadequate", "caller-declared fit inadequacy"
            else:
                raw = float(score(fitted, unit, score_key))
                if np.isfinite(raw):
                    status, value = "scored", raw
                else:
                    status, reason = "nonfinite", "nonfinite predictive score"
        except LOOFailureError as error:
            reason = str(error)
        record = LOORecord(
            unit.unit_id,
            tuple(u.unit_id for u in training),
            model,
            target,
            data_identity,
            execution,
            unit_key,
            score_key,
            status,
            value,
            artifact,
            reason,
        )
        payload = asdict(record)
        payload.update(
            model=model.model_dump(mode="json"),
            target=target.model_dump(mode="json"),
            data_identity=data_identity.model_dump(mode="json"),
            execution=execution.model_dump(mode="json"),
            score_key=score_key.model_dump(mode="json"),
            key=unit_key.model_dump(mode="json"),
            fit_artifact=None if artifact is None else artifact.model_dump(mode="json"),
        )
        _write_json_atomically(path, {"meta": meta, "record": payload})
        records.append(record)
    return tuple(records)


def _decode_record(payload: dict[str, Any]) -> LOORecord:
    """Decode a previously retained record without silently dropping failures."""
    return LOORecord(
        unit_id=payload["unit_id"],
        training_ids=tuple(payload["training_ids"]),
        model=ArtifactReference.model_validate(payload["model"]),
        target=ArtifactReference.model_validate(payload["target"]),
        data_identity=ArtifactReference.model_validate(payload["data_identity"]),
        execution=ArtifactReference.model_validate(payload["execution"]),
        key=RandomKey.model_validate(payload["key"]),
        score_key=RandomKey.model_validate(payload["score_key"]),
        status=payload["status"],
        score=payload["score"],
        fit_artifact=None
        if payload["fit_artifact"] is None
        else ArtifactReference.model_validate(payload["fit_artifact"]),
        reason=payload["reason"],
    )


def paired_refit_summary(  # noqa: C901, PLR0912, PLR0913 -- fixed reading and resampling controls
    left: Sequence[LOORecord],
    right: Sequence[LOORecord],
    *,
    key: RandomKey,
    minimum_difference: float,
    confidence: float = 0.95,
    resamples: int = 2000,
) -> dict[str, Any]:
    """Delegate paired resampling to trade-study with conditional denominators.

    Larger scores are preferred. The fixed minimum_difference is a descriptive
    practical threshold: an interval wholly above it favors left, wholly below
    its negative favors right, and otherwise is inconclusive. LOO training sets
    overlap; this unit-resampling interval is not an independent-cohort recovery
    guarantee or an exact test. Qualification requires independent datasets.

    Raises:
        ImportError: The study extra is absent.
        ValueError: Planned units/targets, record metadata or controls disagree.
    """
    from trade_study import ResultsTable, paired_difference  # noqa: PLC0415 -- optional

    if not np.isfinite(minimum_difference) or minimum_difference < 0:
        msg = "Declare a finite nonnegative minimum_difference before scoring"
        raise ValueError(msg)
    if not 0 < confidence < 1 or type(resamples) is not int or resamples < 100:
        msg = "Use confidence in (0,1) and at least 100 resamples"
        raise ValueError(msg)
    ids = tuple(r.unit_id for r in left)
    other = {r.unit_id: r for r in right}
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(other) != len(right)
        or set(ids) != set(other)
    ):
        msg = "Both sides must retain every distinct planned unit"
        raise ValueError(msg)
    for bank in (left, right):
        for row in bank:
            if row.data_identity != left[0].data_identity:
                msg = "Paired refits require the same complete dataset identity"
                raise ValueError(msg)
            if row.execution != bank[0].execution:
                msg = "A bank needs a consistent execution identity"
                raise ValueError(msg)
            if row.target != left[0].target or row.model != bank[0].model:
                msg = "A bank needs one model identity and a shared predictive target"
                raise ValueError(msg)
            if row.status not in {"scored", "inadequate", "nonfinite", "failed"}:
                msg = "Unknown LOO record status"
                raise ValueError(msg)
            if (row.status == "scored") != (
                row.score is not None and np.isfinite(row.score)
            ):
                msg = "Only finite adequately scored attempts can enter a contrast"
                raise ValueError(msg)
            if (
                set(row.training_ids) != set(ids) - {row.unit_id}
                or len(row.training_ids) != len(ids) - 1
            ):
                msg = "A refit must use exactly the complementary training units"
                raise ValueError(msg)
    valid = [
        r.unit_id
        for r in left
        if r.status == "scored" and other[r.unit_id].status == "scored"
    ]
    result: dict[str, Any] = {
        "planned_units": len(ids),
        "paired_units": len(valid),
        "paired_unit_ids": tuple(valid),
        "excluded_unit_ids": tuple(x for x in ids if x not in valid),
        "left_status_counts": {
            status: sum(r.status == status for r in left)
            for status in ("scored", "inadequate", "nonfinite", "failed")
        },
        "right_status_counts": {
            status: sum(r.status == status for r in right)
            for status in ("scored", "inadequate", "nonfinite", "failed")
        },
        "target": left[0].target.model_dump(mode="json"),
        "data_identity": left[0].data_identity.model_dump(mode="json"),
        "left_execution": left[0].execution.model_dump(mode="json"),
        "right_execution": right[0].execution.model_dump(mode="json"),
        "left_model": left[0].model.model_dump(mode="json"),
        "right_model": right[0].model.model_dump(mode="json"),
        "minimum_difference": minimum_difference,
        "confidence": confidence,
        "resamples": resamples,
        "key": key.model_dump(mode="json"),
        "reading": "not_assessable",
        "contrast": None,
        "conditioning": (
            "mean score difference among units adequately scored on both sides; "
            "failed units remain excluded and counted"
        ),
        "interval_scope": (
            "descriptive paired unit bootstrap; overlapping LOO training sets; "
            "no independent-cohort guarantee"
        ),
    }
    if len(valid) < 2:
        return result
    selected = [r for r in left if r.unit_id in valid]
    values = [float(r.score) for r in selected if r.score is not None]
    values += [
        float(row.score)
        for row in (other[r.unit_id] for r in selected)
        if row.score is not None
    ]
    table = ResultsTable(
        configs=[{"side": side} for side in ("left", "right") for _ in valid],
        scores=np.asarray(values).reshape(-1, 1),
        observable_names=["predictive_score"],
        metadata=[{"rep": i} for _side in range(2) for i in range(len(valid))],
    )
    seed = int(key.numpy_generator().integers(0, 2**32))
    contrast = paired_difference(
        table,
        {"side": "left"},
        {"side": "right"},
        "predictive_score",
        confidence=confidence,
        n_boot=resamples,
        seed=seed,
    )
    if not all(np.isfinite(x) for x in (contrast.mean, contrast.lower, contrast.upper)):
        result["arithmetic_failure"] = "nonfinite paired summary"
        return result
    result["contrast"] = asdict(contrast)
    result["reading"] = (
        "left"
        if contrast.lower > minimum_difference
        else "right"
        if contrast.upper < -minimum_difference
        else "inconclusive"
    )
    return result
