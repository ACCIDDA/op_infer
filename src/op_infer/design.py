"""Design recovery, design power and value of information.

Implemented: bounded fixed-bank held-out simulate/refit comparison.
General gate orchestration, Fisher screens and EVSI remain planned.

Scope: DesignStudy on trade_study: simulate under each generating model with the
training acceptance rule, refit with design-aware estimators, score with
op_infer.compare, report recovery with Wilson intervals, three-way outcomes and counted
failures; replicate sizing from target precision; nested designs with common random
numbers; Fisher screens (explicitly screens) feeding simulate-and-refit or EVSI.

"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from importlib import import_module
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from op_infer.calibrate import _write_json_atomically
from op_infer.compare import UnitPredictiveScores, paired_predictive_contrast
from op_infer.posterior import ArtifactReference, Provenance
from op_infer.rng import RandomKey
from op_infer.sbc import _require_manifest

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from trade_study import ProportionInterval, ResultsTable


__all__ = [
    "DesignConfusion",
    "DesignDefinition",
    "DesignFit",
    "DesignGate",
    "DesignObservation",
    "DesignReading",
    "DesignReadingContext",
    "DesignReadingPolicy",
    "DesignStudy",
]


@dataclass(frozen=True)
class DesignObservation:
    """Separated fitting/held-out data with one declared predictive target."""

    training: object
    held_out: object
    target: ArtifactReference


@dataclass(frozen=True)
class DesignDefinition:
    """Project a shared full cohort onto a design and record its cost/burden."""

    observe: Callable[[object], DesignObservation]
    cost: float


@dataclass(frozen=True)
class DesignGate:
    """Caller-supplied calibration evidence for one design/model estimator.

    This is an execution prerequisite for replicated design studies, not the general
    Gate/GateRecord
    API. Underpowered passes never count as calibrated estimators here.
    """

    design: str
    model: str
    estimator: ArtifactReference
    calibration: ArtifactReference
    label: Literal["pass", "fail", "underpowered pass"]


@dataclass(frozen=True)
class DesignFit:
    """Reporting fit, including joint latent draws, with explicit adequacy."""

    posterior: object
    estimator: ArtifactReference
    adequate: bool
    diagnostics: Mapping[str, Any]


@dataclass(frozen=True)
class DesignReadingContext:
    """Names and planned cohort address for one oriented paired reading."""

    design: str
    generator: str
    alternative: str
    replicate_id: int


@dataclass(frozen=True)
class DesignReading:
    """A declared reader's verdict and finite JSON diagnostics.

    ``failed`` includes unavailable audits and unresolved/borderline readings.
    ``indistinguishable`` is a reading under declared bounds, not equivalence.
    Native mean/SE/unit counts are supplied by the study, not replaced here.
    """

    outcome: Literal["generator", "alternative", "indistinguishable", "failed"]
    diagnostics: Mapping[str, Any]


def _finite_json(value: object) -> str:
    """Canonicalize detached primitive JSON, refusing ambiguous keys/nonfinite data.

    Returns:
        A stable finite JSON encoding.

    Raises:
        TypeError: Data contain a nonprimitive value or a nonstring object key.
        ValueError: Data are cyclic or contain nonfinite values.
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def check(item: object) -> None:
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                msg = "Reading JSON object keys must be strings"
                raise TypeError(msg)
            for child in item.values():
                check(child)
        elif isinstance(item, list):
            for child in item:
                check(child)
        elif item is not None and type(item) not in {bool, int, float, str}:
            msg = "Reading data must contain primitive JSON values"
            raise TypeError(msg)

    check(value)
    return encoded


@dataclass(frozen=True, init=False)
class DesignReadingPolicy:
    """Bind a caller-owned reading callback to an artifact and frozen JSON settings.

    The reference identifies declared callback bytes; this record does not
    authenticate a Python callable or establish its statistical adequacy.
    Settings are detached at construction and fresh copies reach each callback.
    A changed reference/settings changes the study's immutable resume contract.
    """

    reference: ArtifactReference
    read: Callable[
        [
            UnitPredictiveScores,
            UnitPredictiveScores,
            Mapping[str, Any],
            DesignReadingContext,
        ],
        DesignReading,
    ] = field(compare=False, repr=False)
    _settings_json: str = field(repr=False)

    def __init__(
        self,
        reference: ArtifactReference,
        settings: Mapping[str, Any],
        read: Callable[
            [
                UnitPredictiveScores,
                UnitPredictiveScores,
                Mapping[str, Any],
                DesignReadingContext,
            ],
            DesignReading,
        ],
    ) -> None:
        """Snapshot a declared callback contract without executing it.

        Raises:
            TypeError: Callback/settings are not valid primitive JSON contracts.
            ValueError: Settings contain nonfinite/cyclic data or an invalid reference.
        """
        if not callable(read):
            msg = "Reading policy requires a callable reader"
            raise TypeError(msg)
        object.__setattr__(
            self, "reference", ArtifactReference.model_validate(reference)
        )
        object.__setattr__(self, "_settings_json", _finite_json(dict(settings)))
        object.__setattr__(self, "read", read)

    @property
    def settings(self) -> dict[str, Any]:
        """Return a fresh detached copy of the declared settings."""
        return cast("dict[str, Any]", json.loads(self._settings_json))

    def contract(self) -> dict[str, Any]:
        """Return detached identity metadata, without serializing executable code."""
        return {
            "reference": self.reference.model_dump(mode="json"),
            "settings": self.settings,
        }


def _reading_diagnostics(reading: DesignReading, mean: float) -> dict[str, Any]:
    """Check a reader verdict and return detached finite diagnostics.

    Returns:
        The primitive diagnostic snapshot.

    Raises:
        TypeError: The reader result or diagnostic contract is malformed.
        ValueError: A winner reverses orientation or diagnostics are nonfinite.
    """
    if not isinstance(reading, DesignReading) or reading.outcome not in {
        "generator",
        "alternative",
        "indistinguishable",
        "failed",
    }:
        msg = "Reader must return a valid DesignReading"
        raise TypeError(msg)
    if (reading.outcome == "generator" and mean <= 0) or (
        reading.outcome == "alternative" and mean >= 0
    ):
        msg = "Reader winner contradicts the oriented paired score difference"
        raise ValueError(msg)
    return cast("dict[str, Any]", json.loads(_finite_json(dict(reading.diagnostics))))


def _read_contrast(
    left: UnitPredictiveScores,
    right: UnitPredictiveScores,
    policy: DesignReadingPolicy | None,
    context: DesignReadingContext,
    threshold_se: float,
) -> dict[str, Any]:
    """Apply a declared reader after the native complete-unit validation.

    Returns:
        Native score moments/counts and a failure-safe, oriented verdict.
    """
    base = paired_predictive_contrast(left, right, threshold_se=threshold_se)
    record = asdict(base)
    if policy is None:
        return record
    record["reading_policy"] = policy.contract()
    if base.outcome == "failed" or base.mean_delta is None or base.se_delta is None:
        record["outcome"] = "failed"
        record["reader_skipped"] = "invalid native paired scores"
        return record
    reading = None
    try:

        def snapshot(scores: UnitPredictiveScores) -> UnitPredictiveScores:
            positions = {unit: index for index, unit in enumerate(scores.unit_ids)}
            values = np.asarray(scores.values, dtype=float)[
                [positions[unit] for unit in left.unit_ids]
            ]
            values.flags.writeable = False
            return UnitPredictiveScores(
                values, tuple(left.unit_ids), scores.target, scores.unit_kind
            )

        reading = policy.read(snapshot(left), snapshot(right), policy.settings, context)
        record["reader_diagnostics"] = _reading_diagnostics(reading, base.mean_delta)
        record["outcome"] = reading.outcome
        if reading.outcome == "failed":
            record["reason"] = "Declared reader returned failed/unavailable"
    except Exception as error:  # noqa: BLE001 - retained planned reader failures
        record.update(
            outcome="failed",
            reason=f"Reader {type(error).__name__}: {error}",
            reader_error={"type": type(error).__name__, "message": str(error)},
            raw_reader_output=repr(reading),
        )
    return record


@dataclass(frozen=True)
class _Cohort:
    data: object
    error: str | None = None


def _record_path(directory: Path, design: str, generator: str, index: int) -> Path:
    """Return a stable portable artifact name for one independent cohort trial."""
    return directory / f"design_{design}_{generator}_{index:020d}.json"


@dataclass(frozen=True)
class DesignConfusion:
    """Counts and Wilson intervals of verdicts by generating model for one design.

    ``rows`` are the generating models and ``columns`` the verdicts: ``favor:<model>``
    for each model, then ``indistinguishable`` and ``failed``. ``counts[i][j]`` is
    the number of planned cohorts generated by ``rows[i]`` with verdict
    ``columns[j]``; missing records are counted as failed, so every row sums to
    ``planned``. ``intervals[i][j]`` is the trade-study ``ProportionInterval``
    at ``confidence``; with ``adjustment="bonferroni"`` that
    level is ``1 - (1 - family_confidence) / len(columns)``.
    """

    design: str
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]
    intervals: tuple[tuple[ProportionInterval, ...], ...]
    planned: int
    confidence: float
    family_confidence: float
    adjustment: str | None


def _read_record(path: Path, meta: dict[str, Any]) -> dict[str, Any] | None:
    """Return a stored record after provenance validation, or ``None`` if it is missing.

    Returns:
        The record, or ``None`` when no artifact exists.

    Raises:
        ValueError: The artifact schema or provenance differs from ``meta``.
    """
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("schema_version") != 1 or record.get("_meta") != meta:
        msg = "Design artifact provenance/outcome mismatch"
        raise ValueError(msg)
    return record  # type: ignore[no-any-return]


def _verdict(
    record: dict[str, Any] | None, generator: str, models: Sequence[str]
) -> str:
    """Name the verdict of one cohort record (``None`` is a missing, failed trial).

    When several alternatives beat the generator, the verdict names the one with
    the most negative standardised paired difference ``mean_delta / se_delta``
    (``-inf`` when the standard error is zero); the declared model order breaks
    ties.

    Returns:
        ``favor:<model>``, ``indistinguishable`` or ``failed``.

    Raises:
        ValueError: The outcome is unknown or an alternative verdict has no contrast.
    """
    if record is None:
        return "failed"
    outcome = record.get("outcome")
    if outcome == "failed":
        return "failed"
    if outcome == "generator":
        return f"favor:{generator}"
    if outcome == "indistinguishable":
        return "indistinguishable"
    if outcome != "alternative":
        msg = "Design artifact provenance/outcome mismatch"
        raise ValueError(msg)
    winners = [
        (model, contrast)
        for model, contrast in record.get("contrasts", {}).items()
        if contrast.get("outcome") == "alternative" and model in models
    ]
    if not winners:
        msg = "Alternative verdict without an alternative contrast"
        raise ValueError(msg)

    def key(item: tuple[str, dict[str, Any]]) -> tuple[float, int]:
        model, contrast = item
        try:
            mean, se = float(contrast["mean_delta"]), contrast.get("se_delta")
            z = mean / float(se) if se else math.copysign(math.inf, mean)
        except (KeyError, TypeError) as error:
            msg = "Design artifact provenance/outcome mismatch"
            raise ValueError(msg) from error
        return z, list(models).index(model)

    return f"favor:{min(winners, key=key)[0]}"


@dataclass
class _DesignWorld:
    study: DesignStudy
    banks: Mapping[tuple[str, int], _Cohort]
    directory: Path
    identity: str
    seed: int

    def generate(self, config: dict[str, Any]) -> tuple[float, None]:
        """Execute or resume one design/generator/cohort with counted failures.

        Returns:
            A failure indicator for trade-study's task scheduler.

        Raises:
            ValueError: An existing artifact has mismatched provenance.
            RuntimeError: Another worker owns this cohort/design record.
        """
        design, generator, index = (
            str(config["design"]),
            str(config["generator"]),
            int(config["cohort"]),
        )
        path = _record_path(self.directory, design, generator, index)
        meta = {
            "contract": self.identity,
            "design": design,
            "generator": generator,
            "cohort": index,
        }
        if path.exists():
            record = json.loads(path.read_text())
            if record.get("_meta") != meta or record.get("schema_version") != 1:
                msg = "Design artifact provenance/schema mismatch"
                raise ValueError(msg)
            return float(record["outcome"] == "failed"), None
        lock = path.with_suffix(".lock")
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            msg = "Design cohort already has an active/stale worker lock"
            raise RuntimeError(msg) from None
        os.close(descriptor)
        try:
            try:
                record = self._evaluate(design, generator, index)
                json.dumps(record, allow_nan=False)
            except Exception as error:  # noqa: BLE001 - retain failures in denominators
                record = {
                    "outcome": "failed",
                    "reason": f"{type(error).__name__}: {error}",
                }
            record.update(schema_version=1, _meta=meta)
            _write_json_atomically(path, record)
            return float(record["outcome"] == "failed"), None
        finally:
            lock.unlink()

    def _evaluate(self, design: str, generator: str, index: int) -> dict[str, Any]:
        """Refit every candidate on fitting data and score only held-out data."""
        cohort = self.banks[(generator, index)]
        if cohort.error is not None:
            return {"outcome": "failed", "reason": cohort.error}
        observed = self.study.designs[design].observe(cohort.data)
        scores, diagnostics = {}, {}
        for model in self.study.models:
            gate = self.study.gates[(design, model)]
            if gate.label != "pass":
                return {
                    "outcome": "failed",
                    "reason": f"calibration {gate.label}: {design}/{model}",
                }
            fit_key = RandomKey(
                seed=self.seed, stream=f"design.fit.{design}.{model}", index=index
            )
            fitted = self.study.fit(model, design, observed.training, fit_key)
            if fitted.estimator != gate.estimator or fitted.adequate is not True:
                return {
                    "outcome": "failed",
                    "reason": f"estimator mismatch or inadequate fit: {design}/{model}",
                }
            score_key = RandomKey(
                seed=self.seed, stream=f"design.predict.{design}.{model}", index=index
            )
            scored = self.study.score(model, fitted, observed.held_out, score_key)
            if scored.target != observed.target:
                msg = "Held-out predictive target mismatch"
                raise ValueError(msg)
            scores[model] = scored
            diagnostics[model] = dict(fitted.diagnostics)
        contrasts = {
            model: _read_contrast(
                scores[generator],
                scored,
                self.study.reading_policy,
                DesignReadingContext(design, generator, model, index),
                self.study.threshold_se,
            )
            for model, scored in scores.items()
            if model != generator
        }
        outcomes = [entry["outcome"] for entry in contrasts.values()]
        outcome = (
            "failed"
            if "failed" in outcomes
            else "generator"
            if all(o == "generator" for o in outcomes)
            else "alternative"
            if "alternative" in outcomes
            else "indistinguishable"
        )
        return {
            "outcome": outcome,
            "contrasts": contrasts,
            "fit_diagnostics": diagnostics,
            "target": observed.target.model_dump(mode="json"),
            "scores": {
                model: {
                    "unit_ids": score.unit_ids,
                    "unit_kind": score.unit_kind,
                    "values": [
                        float(v) if np.isfinite(v) else None
                        for v in np.asarray(score.values)
                    ],
                }
                for model, score in scores.items()
            },
        }


class _FailureScorer:
    @staticmethod
    def score(truth: float, observed: None, config: dict[str, Any]) -> dict[str, float]:
        """Return a stored failure flag; recovery summaries use complete records."""
        del observed, config
        return {"failed": truth}


@dataclass(frozen=True)
class DesignStudy:
    """Bounded prespecified simulate/refit/predict workflow on trade-study.

    Generators receive separate parameter/simulation keys. Each generated
    cohort is shared across designs, preserving common random numbers. Callbacks
    own model-specific inference and proper predictive scoring; every alternative
    is fitted on training data before scoring the same held-out target.
    """

    models: tuple[str, ...]
    designs: Mapping[str, DesignDefinition]
    generate: Callable[[str, RandomKey, RandomKey], object]
    fit: Callable[[str, str, object, RandomKey], DesignFit]
    score: Callable[[str, DesignFit, object, RandomKey], UnitPredictiveScores]
    gates: Mapping[tuple[str, str], DesignGate]
    provenance: Provenance
    threshold_se: float = 2.0
    reading_policy: DesignReadingPolicy | None = None

    def __post_init__(self) -> None:
        """Validate the complete model/design/gate bank before simulation.

        Raises:
            ValueError: The prespecified design contract is incomplete or invalid.
            TypeError: The optional reading policy has an invalid type.
        """
        if self.reading_policy is not None and not isinstance(
            self.reading_policy, DesignReadingPolicy
        ):
            msg = "reading_policy must be a DesignReadingPolicy or None"
            raise TypeError(msg)
        names = (*self.models, *self.designs)
        if (
            len(self.models) < 2
            or len(set(self.models)) != len(self.models)
            or not self.designs
        ):
            msg = (
                "A DesignStudy requires distinct candidate models and nonempty designs"
            )
            raise ValueError(msg)
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) for name in names):
            msg = "Model/design names must be portable identifiers"
            raise ValueError(msg)
        if (
            any(not np.isfinite(d.cost) or d.cost < 0 for d in self.designs.values())
            or not np.isfinite(self.threshold_se)
            or self.threshold_se <= 0
        ):
            msg = "Costs must be finite/non-negative and threshold_se positive"
            raise ValueError(msg)
        for design in self.designs:
            for model in self.models:
                gate = self.gates.get((design, model))
                if (
                    gate is None
                    or (gate.design, gate.model) != (design, model)
                    or gate.label not in {"pass", "fail", "underpowered pass"}
                ):
                    msg = f"Invalid calibration evidence for {design}/{model}"
                    raise ValueError(msg)
        Provenance.model_validate(self.provenance)

    def _identity(self, directory: Path, seed: int) -> str:
        """Return an immutable artifact contract independent of shard layout."""
        contract = {
            "schema_version": 1,
            "provenance": self.provenance.model_dump(mode="json"),
            "models": self.models,
            "designs": {name: d.cost for name, d in self.designs.items()},
            "seed": seed,
            "threshold_se": self.threshold_se,
            "gates": {
                f"{d}/{m}": {
                    "estimator": g.estimator.model_dump(mode="json"),
                    "calibration": g.calibration.model_dump(mode="json"),
                    "label": g.label,
                }
                for (d, m), g in self.gates.items()
            },
        }
        if self.reading_policy is not None:
            contract["reading_policy"] = self.reading_policy.contract()
        return _require_manifest(directory, contract, filename="design-manifest.meta")

    def run(
        self,
        directory: str | Path,
        *,
        replicate_ids: Sequence[int],
        seed: int,
        n_jobs: int = 1,
        cohort_batch_size: int = 1,
    ) -> None:
        """Run a prespecified bank, resuming complete successes and failures.

        Disjoint ID shards share a contract. No retry or result-dependent stop
        changes the population. Generators implement the training acceptance rule
        and likelihood support; this workflow applies no extra filter.

        ``cohort_batch_size`` bounds the number of generated (model, cohort ID)
        payloads held in the parent's active bank, independently of ``n_jobs``.
        Each batch includes every design for those cohorts. Individual payloads,
        worker copies and callback allocations are not memory bounded here.
        Execution batch size does not change keys or the scientific manifest.

        Raises:
            ImportError: The optional study extra is absent.
            ValueError: Batch size, task addresses or existing provenance are invalid.
        """
        if type(cohort_batch_size) is not int or cohort_batch_size < 1:
            msg = "cohort_batch_size must be a positive integer"
            raise ValueError(msg)
        try:
            import_module("trade_study")
        except ImportError as error:
            msg = "DesignStudy requires pip install 'op_infer[study]'"
            raise ImportError(msg) from error
        ids = tuple(replicate_ids)
        if not ids or len(set(ids)) != len(ids):
            msg = "Provide distinct nonempty independent cohort IDs"
            raise ValueError(msg)
        for index in ids:
            RandomKey(seed=seed, stream="design.validation", index=index)
        directory = Path(directory)
        identity = self._identity(directory, seed)
        addresses = ((model, index) for model in self.models for index in ids)
        width = min(cohort_batch_size, len(self.models) * len(ids))
        for batch in batched(addresses, width):
            self._run_cohort_batch(directory, batch, seed, identity, n_jobs)

    def _run_cohort_batch(
        self,
        directory: Path,
        addresses: tuple[tuple[str, int], ...],
        seed: int,
        identity: str,
        n_jobs: int,
    ) -> None:
        """Generate, dispatch and release one fixed batch of shared cohorts."""
        from trade_study import Direction, Observable, run_grid  # noqa: PLC0415

        banks = {}
        try:
            for model, index in addresses:
                if all(
                    _record_path(directory, d, model, index).exists()
                    for d in self.designs
                ):
                    continue
                parameter_key = RandomKey(
                    seed=seed, stream=f"design.parameters.{model}", index=index
                )
                simulation_key = RandomKey(
                    seed=seed, stream=f"design.simulation.{model}", index=index
                )
                try:
                    banks[(model, index)] = _Cohort(
                        self.generate(model, parameter_key, simulation_key)
                    )
                except Exception as error:  # noqa: BLE001 - retain shared generator failures
                    banks[(model, index)] = _Cohort(
                        None, f"{type(error).__name__}: {error}"
                    )
            configs = [
                {"design": design, "generator": model, "cohort": index}
                for design in self.designs
                for model, index in addresses
            ]
            # Include completed records so the native resume path still validates
            # them, even when every design for a cohort has already completed.
            run_grid(
                _DesignWorld(self, banks, directory, identity, seed),
                _FailureScorer(),
                configs,
                [Observable("failed", Direction.MINIMIZE)],
                n_reps=1,
                n_jobs=n_jobs,
            )
        finally:
            # A caller may retain an executor exception/traceback or the world.
            # Release this bank's payload references before leaving the helper.
            banks.clear()

    def confusion(
        self,
        directory: str | Path,
        *,
        replicate_ids: Sequence[int],
        seed: int,
        confidence: float = 0.95,
        adjustment: Literal["bonferroni"] | None = None,
    ) -> dict[str, DesignConfusion]:
        """Tabulate verdicts by generating model for every design over all planned IDs.

        Uses the stored records and the provenance validation of ``summarize``.
        Failed and missing trials stay in the denominator as the ``failed``
        column. Each independent generated cohort is one replicate; the intervals
        are fixed-sample Wilson intervals, marginal unless ``adjustment`` is
        ``"bonferroni"``, which holds the intervals of one row over its columns
        simultaneously at ``confidence``.

        Returns:
            One ``DesignConfusion`` per design, in declared design order.

        Raises:
            ValueError: No planned IDs exist, an adjustment is unsupported, or
                artifact provenance differs.
        """
        from trade_study import proportion_interval  # noqa: PLC0415 - optional dependency

        if adjustment not in (None, "bonferroni"):
            msg = "adjustment must be None or 'bonferroni'"
            raise ValueError(msg)
        ids = tuple(replicate_ids)
        if not ids or len(set(ids)) != len(ids):
            msg = "Summaries require distinct nonempty planned cohort IDs"
            raise ValueError(msg)
        for index in ids:
            RandomKey(seed=seed, stream="design.validation", index=index)
        directory = Path(directory)
        identity = self._identity(directory, seed)
        columns = (*(f"favor:{m}" for m in self.models), "indistinguishable", "failed")
        level = (
            1 - (1 - confidence) / len(columns)
            if adjustment == "bonferroni"
            else confidence
        )
        tables: dict[str, DesignConfusion] = {}
        for design in self.designs:
            counts = []
            for model in self.models:
                row = dict.fromkeys(columns, 0)
                for index in ids:
                    record = _read_record(
                        _record_path(directory, design, model, index),
                        {
                            "contract": identity,
                            "design": design,
                            "generator": model,
                            "cohort": index,
                        },
                    )
                    row[_verdict(record, model, self.models)] += 1
                counts.append(tuple(row[c] for c in columns))
            tables[design] = DesignConfusion(
                design=design,
                rows=tuple(self.models),
                columns=columns,
                counts=tuple(counts),
                intervals=tuple(
                    tuple(
                        proportion_interval(k, len(ids), confidence=level) for k in row
                    )
                    for row in counts
                ),
                planned=len(ids),
                confidence=float(level),
                family_confidence=float(confidence),
                adjustment=adjustment,
            )
        return tables

    def summarize(
        self,
        directory: str | Path,
        *,
        replicate_ids: Sequence[int],
        seed: int,
        confidence: float = 0.95,
    ) -> ResultsTable:
        """Report three-way pipeline outcomes plus failures over all planned IDs.

        Returns:
            A trade-study table with cost and marginal Wilson intervals. Each
            independent generated cohort is one replicate; bootstrap resamples
            are not new replicates. Failed/missing trials stay in the denominator.

        Raises:
            ValueError: No planned IDs exist or artifact provenance differs.
        """
        from trade_study import (  # noqa: PLC0415 - optional dependency
            ResultsTable,
            proportion_interval,
        )

        ids = tuple(replicate_ids)
        if not ids or len(set(ids)) != len(ids):
            msg = "Summaries require distinct nonempty planned cohort IDs"
            raise ValueError(msg)
        for index in ids:
            RandomKey(seed=seed, stream="design.validation", index=index)
        directory = Path(directory)
        identity = self._identity(directory, seed)
        configs, values, metadata = [], [], []
        for design, definition in self.designs.items():
            for model in self.models:
                counts = dict.fromkeys(
                    ("generator", "alternative", "indistinguishable", "failed"), 0
                )
                missing = 0
                for index in ids:
                    record = _read_record(
                        _record_path(directory, design, model, index),
                        {
                            "contract": identity,
                            "design": design,
                            "generator": model,
                            "cohort": index,
                        },
                    )
                    if record is None:
                        counts["failed"] += 1
                        missing += 1
                        continue
                    if record.get("outcome") not in counts:
                        msg = "Design artifact provenance/outcome mismatch"
                        raise ValueError(msg)
                    counts[record["outcome"]] += 1
                intervals = {
                    name: asdict(
                        proportion_interval(k, len(ids), confidence=confidence)
                    )
                    for name, k in counts.items()
                }
                configs.append({"design": design, "generator": model})
                values.append(
                    [*(counts[name] / len(ids) for name in counts), definition.cost]
                )
                metadata.append(
                    {
                        "planned": len(ids),
                        "failed": counts["failed"],
                        "missing": missing,
                        "replicate_unit": "independent_generated_cohort",
                        "wilson": intervals,
                        "probability_scope": "all_prespecified_pipeline_trials",
                        "multiplicity": "marginal Wilson; prespecified joint decision",
                        "gate_power_assessed": False,
                    }
                )
        return ResultsTable(
            configs,
            np.asarray(values, dtype=float),
            [
                "favor_generator",
                "favor_alternative",
                "indistinguishable",
                "failed",
                "cost",
            ],
            metadata=metadata,
        )
