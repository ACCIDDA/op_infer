"""Seeded gates, unreadable outcomes, provenance refusal and amendments."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import norm

from op_infer.calibrate import pit
from op_infer.gates import (
    Gate,
    GateAmendment,
    GateOutcome,
    GatePrecondition,
    GateRecord,
    GateSet,
)
from op_infer.rng import RandomKey
from tests.test_provenance import reference

if TYPE_CHECKING:
    from pathlib import Path

    from op_infer.posterior import ArtifactReference


def specification() -> GateSet:
    """Declare synthetic thresholds; none is a scientific calibration claim."""
    return GateSet(
        name="conjugate-fixture",
        stage="validation",
        context=reference("normal-normal toy design and estimator"),
        key=RandomKey(seed=198, stream="gates.validation"),
        gates=(
            Gate(name="adequate", metric="ess", role="adequacy", lower=100.0),
            Gate(name="powered", metric="n", role="adequacy", lower=1000.0),
            Gate(name="bias", metric="bias", role="decision", lower=-0.05, upper=0.05),
        ),
    )


def test_seeded_evaluation_replays_and_round_trips(tmp_path: Path) -> None:
    """Fresh native generators replay; the JSON record retains its criteria."""
    spec = specification()
    path = tmp_path / "validation.json"
    assert spec.write(path) == spec.write(path) == spec.reference()

    def evaluate(key: RandomKey) -> dict[str, float]:
        return {
            "ess": 1000.0,
            "n": 1000.0,
            "bias": key.numpy_generator().normal() / 1000,
        }

    first = spec.evaluate(
        path, evaluate, evidence=reference("inputs"), context=spec.context
    )
    replay = spec.evaluate(
        path, evaluate, evidence=reference("inputs"), context=spec.context
    )
    assert first == replay
    assert first.readable
    assert first.passed
    assert first.statuses() == ("pass", "pass", "pass")
    assert GateRecord.model_validate_json(first.model_dump_json()) == first


@pytest.mark.parametrize(
    ("metrics", "readable", "passed", "statuses"),
    [
        (
            {"ess": 50.0, "n": 1000.0, "bias": 0.0},
            False,
            False,
            ("fail", "pass", "pass"),
        ),
        (
            {"ess": 200.0, "n": 20.0, "bias": 0.0},
            False,
            False,
            ("pass", "fail", "pass"),
        ),
        (
            {"ess": 200.0, "n": 1000.0, "bias": 0.2},
            True,
            False,
            ("pass", "pass", "fail"),
        ),
        ({"ess": 200.0, "n": 1000.0}, True, False, ("pass", "pass", "unavailable")),
        ({"n": 1000.0, "bias": 0.0}, False, False, ("unavailable", "pass", "pass")),
        (
            {"ess": float("nan"), "n": 1000.0, "bias": 0.0},
            False,
            False,
            ("unavailable", "pass", "pass"),
        ),
    ],
)
def test_missing_inadequate_and_underpowered_results_cannot_pass(
    tmp_path: Path,
    metrics: dict[str, float],
    *,
    readable: bool,
    passed: bool,
    statuses: tuple[str, ...],
) -> None:
    """Decision failure remains distinct from unreadable/underpowered evidence."""
    spec = specification()
    path = tmp_path / "spec.json"
    spec.write(path)
    result = spec.evaluate(
        path, lambda _key: metrics, evidence=reference("inputs"), context=spec.context
    )
    assert result.readable is readable
    assert result.passed is passed
    assert result.statuses() == statuses
    loaded = GateRecord.model_validate_json(result.model_dump_json())
    assert loaded.passed is passed


def test_saved_specification_and_context_checked_before_evaluation(
    tmp_path: Path,
) -> None:
    """Mismatch, missing registration and conflicting writes cannot execute code."""
    spec = specification()
    path = tmp_path / "spec.json"

    def forbidden(_key: RandomKey) -> dict[str, float]:
        pytest.fail("Evaluator ran before contract validation")

    with pytest.raises(FileNotFoundError):
        spec.evaluate(
            path, forbidden, evidence=reference("inputs"), context=spec.context
        )
    spec.write(path)
    other = GateSet(**(spec.model_dump() | {"stage": "pilot"}))
    with pytest.raises(ValueError, match="specification differs"):
        other.write(path)
    with pytest.raises(ValueError, match="context differs"):
        spec.evaluate(
            path,
            forbidden,
            evidence=reference("inputs"),
            context=reference("other design"),
        )
    with pytest.raises(ValueError, match="specification or evidence context differs"):
        other.evaluate(
            path, forbidden, evidence=reference("inputs"), context=spec.context
        )


def test_amendment_retains_seen_evidence_and_prior_identity(tmp_path: Path) -> None:
    """A revision creates a distinct artifact and preserves the original bytes."""
    spec = specification()
    path = tmp_path / "original.json"
    spec.write(path)
    original = path.read_bytes()
    seen = reference("original calibration run")
    disclosure = GateAmendment(
        supersedes=spec.reference(),
        recorded_at=datetime(2026, 10, 19, tzinfo=UTC),
        reason="Prospective fixture revision after inspecting a pilot",
        seen_before_amendment=(seen,),
    )
    revised = spec.amend(
        gates=spec.gates,
        key=RandomKey(seed=199, stream="gates.validation"),
        disclosure=disclosure,
    )
    assert revised.reference() != spec.reference()
    revised.write(tmp_path / "revision.json")
    assert path.read_bytes() == original
    restored = GateSet.model_validate_json(revised.model_dump_json())
    assert restored.amendment is not None
    assert restored.amendment.seen_before_amendment == (seen,)
    assert restored.amendment.supersedes == spec.reference()


def test_invalid_criteria_and_tampered_records_refused() -> None:
    """No empty/reversed bounds, missing criteria, forged outcomes or mutation."""
    with pytest.raises(ValidationError, match="at least one bound"):
        Gate(name="x", metric="x", role="decision")
    with pytest.raises(ValidationError, match="exceeds"):
        Gate(name="x", metric="x", role="decision", lower=2.0, upper=1.0)
    with pytest.raises(ValidationError, match="finite"):
        Gate(name="x", metric="x", role="decision", lower=float("inf"))
    spec = specification()
    with pytest.raises(ValidationError, match="adequacy and decision"):
        GateSet(**(spec.model_dump() | {"gates": ()}))
    with pytest.raises(ValidationError, match="unique"):
        GateSet(**(spec.model_dump() | {"gates": spec.gates + spec.gates}))
    with pytest.raises(ValidationError, match="every criterion"):
        GateRecord(
            specification=spec,
            evidence=reference("inputs"),
            outcomes=(GateOutcome(name="bias", value=0.0),),
        )
    with pytest.raises(ValidationError, match="frozen"):
        spec.stage = "changed"


@pytest.mark.parametrize("atoms", [False, True])
def test_gate_on_calibrated_and_biased_posteriors(
    tmp_path: Path, *, atoms: bool
) -> None:
    """A seeded exact normal/point-mass posterior passes; biased PITs fail."""
    base = specification()
    spec = GateSet(
        name=base.name,
        stage=base.stage,
        context=base.context,
        key=base.key,
        gates=(
            *base.gates,
            Gate(
                name="coverage",
                metric="coverage90",
                role="decision",
                lower=0.87,
                upper=0.93,
            ),
        ),
    )
    path = tmp_path / "criteria.json"
    spec.write(path)

    def metrics(key: RandomKey) -> dict[str, float]:
        rng = key.numpy_generator()
        if atoms:
            ranks = np.array(
                [pit([0, 0, 0], 0, atoms=True, rng=rng) for _ in range(5000)]
            )
        else:
            theta = rng.normal(size=5000)
            observed = theta + rng.normal(size=theta.size)
            ranks = norm.cdf((theta - observed / 2) / np.sqrt(0.5))
        return {
            "bias": float(ranks.mean() - 0.5),
            "coverage90": float(np.mean((ranks >= 0.05) & (ranks <= 0.95))),
            "n": float(ranks.size),
            "ess": 1000.0,
        }

    exact = spec.evaluate(
        path, metrics, evidence=reference("exact posterior"), context=spec.context
    )
    assert exact.passed

    def biased(key: RandomKey) -> dict[str, float]:
        rng = key.numpy_generator()
        if atoms:
            ranks = np.array(
                [pit([1, 1, 1], 0, atoms=True, rng=rng) for _ in range(5000)]
            )
        else:
            theta = rng.normal(size=5000)
            observed = theta + rng.normal(size=theta.size)
            ranks = norm.cdf((theta - observed / 2 - 2) / np.sqrt(0.5))
        return {
            "bias": float(ranks.mean() - 0.5),
            "coverage90": float(np.mean((ranks >= 0.05) & (ranks <= 0.95))),
            "n": float(ranks.size),
            "ess": 1000.0,
        }

    failed = spec.evaluate(
        path, biased, evidence=reference("biased posterior"), context=spec.context
    )
    assert failed.readable
    assert not failed.passed


def test_amendment_disclosure_and_schema_validation() -> None:
    """Unknown versions, false integer versions and naive timestamps are refused."""
    spec = specification()
    for version in (True, 2):
        with pytest.raises(ValidationError, match="schema_version"):
            GateSet(**(spec.model_dump() | {"schema_version": version}))
    with pytest.raises(ValidationError, match="timezone-aware"):
        GateAmendment(
            supersedes=spec.reference(),
            recorded_at=datetime(2026, 10, 19),  # noqa: DTZ001 - invalid timestamp fixture
            reason="revision",
            seen_before_amendment=(),
        )
    wrong = GateAmendment(
        supersedes=reference("other spec"),
        recorded_at=datetime(2026, 10, 19, tzinfo=UTC),
        reason="revision",
        seen_before_amendment=(),
    )
    with pytest.raises(ValueError, match="supersedes"):
        spec.amend(gates=spec.gates, key=spec.key, disclosure=wrong)


def test_preconditions_block_before_callback_and_retain_evidence(
    tmp_path: Path,
) -> None:
    """Failed and missing prerequisites cannot execute a downstream evaluator."""
    upstream = specification()
    source_path = tmp_path / "upstream.json"
    upstream.write(source_path)
    failing = upstream.evaluate(
        source_path,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.2},
        evidence=reference("upstream diagnostics"),
        context=upstream.context,
    )
    passing = upstream.evaluate(
        source_path,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.0},
        evidence=reference("upstream diagnostics"),
        context=upstream.context,
    )
    condition = GatePrecondition(
        gate_set=upstream.reference(),
        gate="bias",
        on_fail="require_remedy",
        remedy="Refit with a revised prior",
    )
    downstream = GateSet(
        **(
            upstream.model_dump()
            | {"stage": "downstream", "preconditions": (condition,)}
        )
    )
    path = tmp_path / "downstream.json"
    downstream.write(path)
    calls: list[int] = []

    def evaluator(_key: RandomKey) -> dict[str, float]:
        calls.append(1)
        return {"ess": 500.0, "n": 1000.0, "bias": 0.0}

    def run(
        records: tuple[GateRecord, ...], remedies: tuple[ArtifactReference | None, ...]
    ) -> GateRecord:
        return downstream.evaluate(
            path,
            evaluator,
            evidence=reference("downstream diagnostics"),
            context=downstream.context,
            upstream=records,
            remedies=remedies,
        )

    with pytest.raises(ValueError, match="Every precondition"):
        run((), ())
    with pytest.raises(ValueError, match="failed"):
        run((failing,), (None,))
    assert calls == []
    remedy = reference("revised prior and refit artifact")
    result = run((failing,), (remedy,))
    assert result.passed
    assert result.upstream == (failing,)
    assert result.remedies == (remedy,)
    assert GateRecord.model_validate_json(result.model_dump_json()) == result
    tampered = result.model_copy(update={"upstream": (), "remedies": ()})
    with pytest.raises(ValueError, match="Every precondition"):
        _ = tampered.passed
    assert run((passing,), (None,)).passed
    assert len(calls) == 2
    with pytest.raises(ValueError, match="passing"):
        run((passing,), (remedy,))
    with pytest.raises(ValueError, match="Every precondition"):
        GateRecord(
            specification=downstream, evidence=reference("x"), outcomes=result.outcomes
        )
    forged = failing.model_copy(update={"outcomes": ()})
    with pytest.raises(ValueError, match="every criterion"):
        run((forged,), (remedy,))
    assert len(calls) == 2


def test_preconditions_fail_closed_and_legacy_identity(tmp_path: Path) -> None:
    """Unavailable, unrelated, unreadable, and blocked upstream records refuse."""
    base = specification()
    assert "preconditions" not in base.model_dump_json()
    path = tmp_path / "base.json"
    base.write(path)

    def source(metrics: dict[str, float | None]) -> GateRecord:
        return base.evaluate(
            path,
            lambda _key: metrics,
            evidence=reference("input"),
            context=base.context,
        )

    absent = source({"ess": 500.0, "n": 1000.0})
    failed = source({"ess": 500.0, "n": 1000.0, "bias": 0.2})
    unreadable = source({"ess": 50.0, "n": 1000.0, "bias": 0.0})
    cond = GatePrecondition(gate_set=base.reference(), gate="bias", on_fail="block")
    downstream = GateSet(
        **(base.model_dump() | {"stage": "next", "preconditions": (cond,)})
    )
    target = tmp_path / "next.json"
    downstream.write(target)

    def forbidden(_key: RandomKey) -> dict[str, float]:
        pytest.fail("callback ran despite failed prerequisite")

    for rec, message in [
        (absent, "unavailable"),
        (failed, "failed"),
        (unreadable, "unreadable"),
    ]:
        with pytest.raises(ValueError, match=message):
            downstream.evaluate(
                target,
                forbidden,
                evidence=reference("out"),
                context=downstream.context,
                upstream=(rec,),
                remedies=(None,),
            )
    other = GateRecord(
        specification=downstream,
        evidence=reference("x"),
        outcomes=failed.outcomes,
        upstream=(source({"ess": 500.0, "n": 1000.0, "bias": 0.0}),),
        remedies=(None,),
    )
    with pytest.raises(ValueError, match="identity"):
        downstream.evaluate(
            target,
            forbidden,
            evidence=reference("out"),
            context=downstream.context,
            upstream=(other,),
            remedies=(None,),
        )
    with pytest.raises(ValueError, match="remedy description"):
        GatePrecondition(
            gate_set=base.reference(), gate="bias", on_fail="require_remedy"
        )
    with pytest.raises(ValueError, match="unique"):
        GateSet(**(base.model_dump() | {"preconditions": (cond, cond)}))
    assert "upstream" not in failed.model_dump_json()
    assert "remedies" not in failed.model_dump_json()


def test_copied_invalid_or_mutable_evidence_is_revalidated_before_use(
    tmp_path: Path,
) -> None:
    """Unchecked Pydantic copies cannot bypass validation or mutate a result."""
    base = specification()
    source = tmp_path / "source.json"
    base.write(source)
    passing = base.evaluate(
        source,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.0},
        evidence=reference("input"),
        context=base.context,
    )
    failing = base.evaluate(
        source,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.2},
        evidence=reference("input"),
        context=base.context,
    )
    condition = GatePrecondition(
        gate_set=base.reference(), gate="bias", on_fail="require_remedy", remedy="Refit"
    )
    downstream = GateSet(
        **(base.model_dump() | {"stage": "next", "preconditions": (condition,)})
    )
    path = tmp_path / "next.json"
    downstream.write(path)
    calls: list[int] = []

    def evaluate(_key: RandomKey) -> dict[str, float]:
        calls.append(1)
        return {"ess": 500.0, "n": 1000.0, "bias": 0.0}

    invalid = reference("remedy").model_copy(update={"digest": "not-a-digest"})
    with pytest.raises(ValidationError):
        downstream.evaluate(
            path,
            evaluate,
            evidence=reference("output"),
            context=downstream.context,
            upstream=(failing,),
            remedies=(invalid,),
        )
    assert calls == []
    mutable = passing.model_copy(update={"outcomes": list(passing.outcomes)})
    with pytest.raises(ValidationError):
        GateRecord(
            specification=downstream,
            evidence=reference("output"),
            outcomes=passing.outcomes,
            upstream=(mutable,),
            remedies=(None,),
        )
    nonfinite = passing.outcomes[0].model_copy(update={"value": float("inf")})
    forged = passing.model_copy(update={"outcomes": (nonfinite, *passing.outcomes[1:])})
    with pytest.raises(ValidationError):
        downstream.evaluate(
            path,
            evaluate,
            evidence=reference("output"),
            context=downstream.context,
            upstream=(forged,),
            remedies=(None,),
        )
    assert calls == []
    with pytest.raises(ValidationError):
        GateRecord(
            specification=downstream,
            evidence=reference("output"),
            outcomes=passing.outcomes,
            upstream=(forged,),
            remedies=(None,),
        )

    unrelated = passing.model_copy(
        update={
            "outcomes": (
                *passing.outcomes[:-1],
                passing.outcomes[-1].model_copy(update={"value": float("inf")}),
            )
        }
    )
    adequacy = GatePrecondition(
        gate_set=base.reference(), gate="adequate", on_fail="block"
    )
    alternate = GateSet(
        **(base.model_dump() | {"stage": "alternate", "preconditions": (adequacy,)})
    )
    alternate_path = tmp_path / "alternate.json"
    alternate.write(alternate_path)
    with pytest.raises(ValidationError):
        alternate.evaluate(
            alternate_path,
            evaluate,
            evidence=reference("output"),
            context=alternate.context,
            upstream=(unrelated,),
            remedies=(None,),
        )
    assert calls == []


def test_nested_gate_records_round_trip_and_remain_readable() -> None:
    """A chain retains and revalidates all upstream criteria on replay."""
    base = specification()
    outcomes = tuple(
        GateOutcome(name=gate.name, value=value)
        for gate, value in zip(base.gates, (500.0, 1000.0, 0.0), strict=True)
    )
    result = GateRecord(
        specification=base, evidence=reference("evidence"), outcomes=outcomes
    )
    for index in range(8):
        condition = GatePrecondition(
            gate_set=result.specification.reference(), gate="bias", on_fail="block"
        )
        current = GateSet(
            **(base.model_dump() | {"stage": str(index), "preconditions": (condition,)})
        )
        result = GateRecord(
            specification=current,
            evidence=reference("evidence"),
            outcomes=outcomes,
            upstream=(result,),
            remedies=(None,),
        )
    restored = GateRecord.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.passed


def test_copied_nonfinite_verdict_and_invalid_output_evidence_refused(
    tmp_path: Path,
) -> None:
    """A malformed copied decision cannot pass or cause a callback to run."""
    base = specification()
    path = tmp_path / "base.json"
    base.write(path)
    passing = base.evaluate(
        path,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.0},
        evidence=reference("input"),
        context=base.context,
    )
    invalid_outcome = passing.outcomes[-1].model_copy(update={"value": float("-inf")})
    copied = passing.model_copy(
        update={"outcomes": (*passing.outcomes[:-1], invalid_outcome)}
    )
    with pytest.raises(ValidationError):
        _ = copied.passed
    with pytest.raises(ValidationError):
        copied.statuses()
    calls: list[int] = []

    def evaluate(_key: RandomKey) -> dict[str, float]:
        calls.append(1)
        return {"ess": 500.0, "n": 1000.0, "bias": 0.0}

    invalid_evidence = reference("output").model_copy(update={"digest": "bad"})
    with pytest.raises(ValidationError):
        base.evaluate(path, evaluate, evidence=invalid_evidence, context=base.context)
    assert calls == []


def test_copied_invalid_specification_rejected_before_callback(tmp_path: Path) -> None:
    """A type-coercion-equal copied spec cannot reach the evaluator."""
    base = specification()
    path = tmp_path / "base.json"
    base.write(path)
    copied = base.model_copy(update={"schema_version": True})
    calls: list[int] = []

    def evaluate(_key: RandomKey) -> dict[str, float]:
        calls.append(1)
        return {"ess": 500.0, "n": 1000.0, "bias": 0.0}

    with pytest.raises(ValidationError):
        copied.evaluate(
            path, evaluate, evidence=reference("output"), context=base.context
        )
    assert calls == []


def test_invalid_copied_nested_remedy_refused_before_callback(tmp_path: Path) -> None:
    """Revalidation must not normalize invalid nested artifact references."""
    base = specification()
    path = tmp_path / "base.json"
    base.write(path)
    failed = base.evaluate(
        path,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.2},
        evidence=reference("source"),
        context=base.context,
    )
    first = GatePrecondition(
        gate_set=base.reference(), gate="bias", on_fail="require_remedy", remedy="refit"
    )
    middle = GateSet(
        **(base.model_dump() | {"stage": "middle", "preconditions": (first,)})
    )
    middle_path = tmp_path / "middle.json"
    middle.write(middle_path)
    remedy = reference("remedy")
    good = middle.evaluate(
        middle_path,
        lambda _key: {"ess": 500.0, "n": 1000.0, "bias": 0.0},
        evidence=reference("middle"),
        context=middle.context,
        upstream=(failed,),
        remedies=(remedy,),
    )
    malformed = remedy.model_copy(update={"digest": remedy.digest.encode()})
    bad = good.model_copy(update={"remedies": (malformed,)})
    second = GatePrecondition(gate_set=middle.reference(), gate="bias", on_fail="block")
    final = GateSet(
        **(base.model_dump() | {"stage": "final", "preconditions": (second,)})
    )
    final_path = tmp_path / "final.json"
    final.write(final_path)
    calls: list[int] = []

    def evaluate(_key: RandomKey) -> dict[str, float]:
        calls.append(1)
        return {"ess": 500.0, "n": 1000.0, "bias": 0.0}

    with pytest.raises(ValidationError):
        final.evaluate(
            final_path,
            evaluate,
            evidence=reference("output"),
            context=final.context,
            upstream=(bad,),
            remedies=(None,),
        )
    assert calls == []
