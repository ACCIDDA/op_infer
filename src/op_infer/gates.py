"""Prespecified, seeded gate records with sampler adequacy and amendments.

This module records scalar criteria and their
application. Consumers supply diagnostics and qualify statistical operating
characteristics; neither a saved specification nor a pass certifies calibration.
"""

from __future__ import annotations

import math
from datetime import datetime  # noqa: TC003 - Pydantic resolves the schema at runtime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from op_infer._registration import write_immutable_json
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey  # noqa: TC001 - Pydantic resolves the schema

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = [
    "Gate",
    "GateAmendment",
    "GateOutcome",
    "GatePrecondition",
    "GateRecord",
    "GateSet",
]

_Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
_Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Record(BaseModel):
    """Keep specifications and evidence immutable through JSON round trips."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, revalidate_instances="always"
    )


class Gate(_Record):
    """One inclusive scalar criterion, with a separately named input metric.

    ``adequacy`` criteria govern whether results are readable, including sampler
    diagnostics, replicate floors and failure limits. ``decision`` criteria
    govern the substantive reading. At least one finite bound is required.
    Missing/nonfinite values are unavailable and cannot pass.

    Examples:
        >>> criterion = Gate(
        ...     name="bias",
        ...     metric="mean_pit_error",
        ...     role="decision",
        ...     lower=-0.05,
        ...     upper=0.05,
        ... )
        >>> criterion.lower, criterion.upper
        (-0.05, 0.05)
    """

    name: _Text
    metric: _Text
    role: Literal["adequacy", "decision"]
    lower: _Finite | None = None
    upper: _Finite | None = None

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        if self.lower is None and self.upper is None:
            msg = "A gate requires at least one bound"
            raise ValueError(msg)
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            msg = "Gate lower bound exceeds upper bound"
            raise ValueError(msg)
        return self


class GateAmendment(_Record):
    """Disclose a prospective revision and the evidence already seen.

    ``supersedes`` identifies the prior saved decision contract. An empty
    ``seen_before_amendment`` explicitly records that no result artifacts were
    seen. The timestamp and disclosure are supplied by the author; the package
    cannot authenticate chronology or establish independence of fresh evidence.
    """

    supersedes: ArtifactReference
    recorded_at: datetime
    reason: _Text
    seen_before_amendment: tuple[ArtifactReference, ...]

    @model_validator(mode="after")
    def _timezone(self) -> Self:
        if self.recorded_at.utcoffset() is None:
            msg = "Amendments require a timezone-aware timestamp"
            raise ValueError(msg)
        return self


class GatePrecondition(_Record):
    """A named upstream criterion and the required response to its failure.

    Attributes:
        gate_set: Content reference to the upstream saved specification.
        gate: Unique name of its criterion.
        on_fail: Block on failure, or require a recorded remedy reference.
        remedy: Author's description of the required remedy when applicable.
    """

    gate_set: ArtifactReference
    gate: _Text
    on_fail: Literal["block", "require_remedy"]
    remedy: _Text | None = None

    @model_validator(mode="after")
    def _remedy(self) -> Self:
        if (self.on_fail == "require_remedy") != (self.remedy is not None):
            msg = "A remedy description is required exactly when a remedy is required"
            raise ValueError(msg)
        return self


class GateSet(_Record):
    """Stage-specific criteria saved before invoking a seeded evaluator.

    The context reference identifies the estimator/design/prior contract;
    evidence identifies exact diagnostic inputs. The callback receives a fresh
    immutable RandomKey on each call. It owns native RNG lowering and must use
    that key for all stochastic diagnostics. Replaying external mutable state
    or ignoring the key is outside this bookkeeping contract.

    ``write`` refuses a different existing specification. ``evaluate`` reads
    and checks that saved specification before calling the evaluator. External
    version control establishes whether results were unseen at registration.

    Examples:
        >>> import tempfile
        >>> key = RandomKey(seed=7, stream="gates.validation")
        >>> context = ArtifactReference.from_bytes(b"toy", kind="design-v1")
        >>> criteria = GateSet(
        ...     name="toy",
        ...     stage="validation",
        ...     context=context,
        ...     key=key,
        ...     gates=(
        ...         Gate(
        ...             name="adequate", metric="ess", role="adequacy", lower=100.0
        ...         ),
        ...         Gate(
        ...             name="error",
        ...             metric="error",
        ...             role="decision",
        ...             lower=-0.05,
        ...             upper=0.05,
        ...         ),
        ...     ),
        ... )
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     path = Path(directory) / "criteria.json"
        ...     _ = criteria.write(path)
        ...     result = criteria.evaluate(
        ...         path,
        ...         lambda key: {"ess": 1000.0, "error": 0.01},
        ...         evidence=context,
        ...         context=context,
        ...     )
        >>> result.readable, result.passed
        (True, True)
        >>> restored = GateRecord.model_validate_json(result.model_dump_json())
        >>> restored.readable, restored.passed
        (True, True)
    """

    schema_version: Literal[1] = 1
    name: _Text
    stage: _Text
    context: ArtifactReference
    key: RandomKey
    gates: tuple[Gate, ...]
    amendment: GateAmendment | None = None
    preconditions: tuple[GatePrecondition, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            msg = "schema_version must be an integer"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _criteria(self) -> Self:
        if len({g.name for g in self.gates}) != len(self.gates):
            msg = "Gate names must be unique"
            raise ValueError(msg)
        if len({(p.gate_set, p.gate) for p in self.preconditions}) != len(
            self.preconditions
        ):
            msg = "Gate preconditions must be unique"
            raise ValueError(msg)
        if {g.role for g in self.gates} != {"adequacy", "decision"}:
            msg = "A GateSet requires adequacy and decision criteria"
            raise ValueError(msg)
        return self

    def reference(self) -> ArtifactReference:
        """Return the content identity of this complete specification."""
        return ArtifactReference.from_bytes(
            self.model_dump_json().encode(), kind="op-infer-gate-set-v1"
        )

    def write(self, path: str | Path) -> ArtifactReference:
        """Atomically save criteria, refusing to replace a different contract.

        Returns:
            The saved specification's content reference.

        Raises:
            ValueError: The destination already contains different bytes.
        """
        write_immutable_json(
            path,
            self.model_dump_json().encode(),
            conflict="Saved gate specification differs; write an amendment separately",
        )
        return self.reference()

    def amend(
        self,
        *,
        gates: tuple[Gate, ...],
        key: RandomKey,
        disclosure: GateAmendment,
    ) -> GateSet:
        """Create revised criteria with an explicit prior-artifact reference.

        Returns:
            A new specification to save separately before fresh evaluation.

        Raises:
            ValueError: The disclosure does not reference this specification.
        """
        if disclosure.supersedes != self.reference():
            msg = "Amendment must reference the specification it supersedes"
            raise ValueError(msg)
        return GateSet(
            name=self.name,
            stage=self.stage,
            context=self.context,
            key=key,
            gates=gates,
            amendment=disclosure,
            preconditions=self.preconditions,
        )

    def evaluate(  # noqa: PLR0913 - explicit evidence
        self,
        path: str | Path,
        evaluator: Callable[[RandomKey], Mapping[str, float | None]],
        *,
        evidence: ArtifactReference,
        context: ArtifactReference,
        upstream: tuple[GateRecord, ...] = (),
        remedies: tuple[ArtifactReference | None, ...] = (),
    ) -> GateRecord:
        """Check saved criteria/context, then evaluate using the declared key.

        Returns:
            A complete record with separate readable and passed decisions.
            Exceptions from the evaluator propagate; they cannot produce a pass.

        Raises:
            ValueError: Saved criteria or evidence context do not match.
            FileNotFoundError: No criteria have been saved at the supplied path.
        """
        current = GateSet.model_validate(self)
        saved = GateSet.model_validate_json(Path(path).read_bytes())
        if saved != current or context != current.context:
            msg = "Saved gate specification or evidence context differs"
            raise ValueError(msg)
        if not isinstance(upstream, tuple) or not isinstance(remedies, tuple):
            msg = "Upstream records and remedies must be immutable tuples"
            raise TypeError(msg)
        upstream = tuple(
            GateRecord.model_validate_json(record.model_dump_json())
            for record in upstream
        )
        remedies = tuple(
            None if remedy is None else ArtifactReference.model_validate(remedy)
            for remedy in remedies
        )
        _check_preconditions(current, upstream, remedies)
        evidence = ArtifactReference.model_validate(evidence)
        context = ArtifactReference.model_validate(context)
        values = evaluator(current.key)
        outcomes = []
        for gate in current.gates:
            raw = values.get(gate.metric)
            value = None if raw is None or not math.isfinite(raw) else float(raw)
            outcomes.append(GateOutcome(name=gate.name, value=value))
        return GateRecord(
            specification=current,
            evidence=evidence,
            outcomes=tuple(outcomes),
            upstream=upstream,
            remedies=remedies,
        )


class GateOutcome(_Record):
    """The scalar read for one criterion; None means unavailable."""

    name: _Text
    value: _Finite | None


class GateRecord(_Record):
    """Immutable criteria and evidence; derive readable/passed on every load.

    ``readable`` requires all adequacy criteria to pass. ``passed`` additionally
    requires all decision criteria. An unavailable or underpowered reading
    cannot pass when its requisite evidence/floor is an adequacy criterion.
    The record retains values for failed and unreadable runs.
    """

    specification: GateSet
    evidence: ArtifactReference
    outcomes: tuple[GateOutcome, ...]
    upstream: tuple[GateRecord, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    remedies: tuple[ArtifactReference | None, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def _names(self) -> Self:
        if tuple(o.name for o in self.outcomes) != tuple(
            g.name for g in self.specification.gates
        ):
            msg = "Outcomes must match every criterion in specification order"
            raise ValueError(msg)
        _check_preconditions(self.specification, self.upstream, self.remedies)
        return self

    def statuses(self) -> tuple[Literal["pass", "fail", "unavailable"], ...]:
        """Return criterion verdicts, preserving unavailable outcomes."""
        validated = GateRecord.model_validate(self)
        return _statuses_unchecked(validated)

    @property
    def readable(self) -> bool:
        """Whether all declared adequacy criteria pass."""
        validated = GateRecord.model_validate(self)
        return all(
            status == "pass"
            for gate, status in zip(
                validated.specification.gates,
                _statuses_unchecked(validated),
                strict=True,
            )
            if gate.role == "adequacy"
        )

    @property
    def passed(self) -> bool:
        """Whether a readable result passes every decision criterion."""
        validated = GateRecord.model_validate(self)
        return validated.readable and all(
            status == "pass" for status in _statuses_unchecked(validated)
        )


def _statuses_unchecked(
    record: GateRecord,
) -> tuple[Literal["pass", "fail", "unavailable"], ...]:
    """Read fields only after their containing record has been validated."""
    statuses: list[Literal["pass", "fail", "unavailable"]] = []
    for gate, outcome in zip(record.specification.gates, record.outcomes, strict=True):
        value = outcome.value
        if value is None:
            statuses.append("unavailable")
        else:
            passed = (gate.lower is None or value >= gate.lower) and (
                gate.upper is None or value <= gate.upper
            )
            statuses.append("pass" if passed else "fail")
    return tuple(statuses)


def _check_preconditions(
    specification: GateSet,
    upstream: tuple[GateRecord, ...],
    remedies: tuple[ArtifactReference | None, ...],
) -> None:
    """Validate every retained prerequisite before callbacks and on record load."""
    if len(upstream) != len(specification.preconditions) or len(remedies) != len(
        upstream
    ):
        msg = "Every precondition requires an upstream record and remedy slot"
        raise ValueError(msg)
    for condition, record, remedy in zip(
        specification.preconditions, upstream, remedies, strict=True
    ):
        if remedy is not None:
            ArtifactReference.model_validate(remedy)
        if record.specification.reference() != condition.gate_set:
            msg = "Upstream specification identity differs"
            raise ValueError(msg)
        names = tuple(g.name for g in record.specification.gates)
        if condition.gate not in names:
            msg = "Upstream criterion is absent"
            raise ValueError(msg)
        index = names.index(condition.gate)
        statuses = _statuses_unchecked(record)
        status = statuses[index]
        # Other failed adequacy criteria make this criterion unreadable.
        if any(
            gate.role == "adequacy" and i != index and state != "pass"
            for i, (gate, state) in enumerate(
                zip(record.specification.gates, statuses, strict=True)
            )
        ):
            msg = "Upstream record is unreadable"
            raise ValueError(msg)
        if status == "unavailable":
            msg = "Upstream criterion is unavailable"
            raise ValueError(msg)
        if status == "fail" and (condition.on_fail == "block" or remedy is None):
            msg = "Upstream criterion failed without a recorded remedy"
            raise ValueError(msg)
        if status == "pass" and remedy is not None:
            msg = "A passing criterion cannot have a remedy"
            raise ValueError(msg)
