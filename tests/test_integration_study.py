"""Independent paired references, complete costs and adverse reporting controls."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from op_infer.integration import SamplingScheme
from op_infer.integration_study import (
    CostLedger,
    IntegrationTrial,
    PairedIntegrationAssessment,
    PairingKind,
    assess_integration_pair,
)

ZERO = CostLedger(0.0, 0.0, 0.0, 0.0)


def trial(
    identity: str,
    value: float | None,
    *,
    side: str = "a",
    scheme: SamplingScheme = "iid",
) -> IntegrationTrial:
    """A whole-evaluation record with explicit planned coupling and charged cost."""
    return IntegrationTrial(
        identity,
        "estimated" if value is not None else "failed",
        value,
        scheme,
        f"frozen-{side}",
        f"development-{side}",
        f"bank-{identity}",
        f"nodes-{identity}",
        f"transform-{side}",
        CostLedger(0.0, 0.1, 0.0, 2.0 if value is not None else 3.0),
        f"receipt-{side}-{identity}",
        None if value is not None else "synthetic numerical refusal",
    )


def assess(
    a: tuple[IntegrationTrial, ...],
    b: tuple[IntegrationTrial, ...],
    *,
    scheme: SamplingScheme = "iid",
    pairing: PairingKind = "physical_nodes",
    directory: Path | None = None,
) -> PairedIntegrationAssessment:
    """Bind caller precision/cost assumptions without inventing a decision gate."""
    if scheme != "deterministic":
        pytest.importorskip("trade_study")
    return assess_integration_pair(
        tuple(r.replicate_identity for r in a),
        a,
        b,
        estimand="mean raw integral estimate difference a-b",
        value_kind="integral",
        sampling_scheme=scheme,
        pairing_kind=pairing,
        independent_replication_identity="whole independent evaluations"
        if scheme != "deterministic"
        else None,
        precision_requirement="Consumer precision reader; no automatic gate",
        cost_allocation_identity="Once per side; disjoint task-phase seconds",
        receipt_identity="caller-owned-study",
        one_time_cost_a=CostLedger(10.0, 1.0, 2.0, 0.0),
        one_time_cost_b=CostLedger(4.0, 1.0, 2.0, 0.0),
        study_wall_seconds=8.0,
        method="t",
        directory=directory,
    )


def test_exact_paired_reference_and_side_spread(tmp_path: Path) -> None:
    """Exact constant paired differences coexist with nonzero side spread."""
    a = tuple(trial(str(i), value) for i, value in enumerate([1.0, 2.0, 3.0]))
    b = tuple(trial(str(i), value, side="b") for i, value in enumerate([0.5, 1.5, 2.5]))
    report = assess(a, b, directory=tmp_path / "study")
    assert report.paired_panel.mean == pytest.approx(0.5)
    assert report.interval == pytest.approx((0.5, 0.5))
    assert report.panel_a.sample_sd == pytest.approx(1.0)
    assert report.panel_a.estimated_mcse == pytest.approx(1 / np.sqrt(3))
    assert report.paired_panel.sample_sd == 0
    assert not report.conditional_on_retained_pairs
    assert report.cost_a.complete_seconds == pytest.approx(13 + 3 * 2.1)
    assert report.cost_b.complete_seconds == pytest.approx(7 + 3 * 2.1)
    assert report.study_wall_seconds == 8
    assert (tmp_path / "study/plan.json").exists()
    assert (tmp_path / "study/source.json").exists()
    assert (tmp_path / "study/result.json").exists()
    assert not hasattr(report, "precision_passed")


def test_failures_preserve_side_sets_pairs_and_all_costs() -> None:
    """A conditional finite-pair interval never erases a failed attempt or its cost."""
    a = tuple(trial(str(i), value) for i, value in enumerate([1.0, 2.0, 3.0, None]))
    b = tuple(
        trial(str(i), value, side="b") for i, value in enumerate([0.5, 1.5, None, 4.0])
    )
    report = assess(a, b)
    assert report.planned_replicates == ("0", "1", "2", "3")
    assert report.panel_a.replicate_identities == ("0", "1", "2")
    assert report.panel_b.replicate_identities == ("0", "1", "3")
    assert report.paired_panel.replicate_identities == ("0", "1")
    assert report.interval == pytest.approx((0.5, 0.5))
    assert report.conditional_on_retained_pairs
    assert dict(report.status_counts_a)["failed"] == 1
    assert report.cost_a.complete_seconds == pytest.approx(13 + 3 * 2.1 + 3.1)
    assert report.trials_a[-1].reason == "synthetic numerical refusal"


@pytest.mark.parametrize("scheme", ["iid", "randomized_qmc", "deterministic"])
def test_separate_dependence_panels(scheme: SamplingScheme) -> None:
    """Use complete scrambles; deterministic panels have no MC interval."""
    a = tuple(trial(str(i), float(i), scheme=scheme) for i in range(3))
    b = tuple(trial(str(i), float(i) - 0.2, side="b", scheme=scheme) for i in range(3))
    report = assess(a, b, scheme=scheme)
    assert (report.interval is None) == (scheme == "deterministic")
    assert (report.panel_a.estimated_mcse is None) == (scheme == "deterministic")
    assert report.sampling_scheme == scheme
    with pytest.raises(ValueError, match="cannot be mixed"):
        assess((replace(a[0], sampling_scheme="dependent"), *a[1:]), b, scheme=scheme)


def test_unmeasured_failed_cost_is_unknown_not_zero() -> None:
    """The observed subtotal cannot be mislabeled a complete cost total."""
    a = (
        trial("0", 1.0),
        replace(trial("1", None), cost=CostLedger(None, 0.0, 0.0, 3.0)),
    )
    b = (trial("0", 0.5, side="b"), trial("1", 0.5, side="b"))
    report = assess(a, b)
    assert report.cost_a.complete_seconds is None
    assert report.cost_a.observed_seconds == pytest.approx(13 + 2.1 + 3)
    assert report.cost_a.unmeasured_phases == ("1/fitting_seconds",)
    assert report.interval is None
    assert report.panel_a.sample_sd is None


def test_finite_side_values_with_overflowed_difference_are_retained() -> None:
    """Arithmetic failure suppresses the pair panel instead of deleting a pair."""
    a = (trial("0", 1e308), trial("1", 2.0))
    b = (trial("0", -1e308, side="b"), trial("1", 1.0, side="b"))
    report = assess(a, b)
    assert report.arithmetic_failed_pairs == ("0",)
    assert report.paired_panel.replicate_identities == ("0", "1")
    assert report.interval is None
    assert report.paired_panel.mean is None
    assert len(report.trials_a) == 2


def test_coupling_and_planned_denominators_are_checked() -> None:
    """Missing/duplicate IDs and a mismatched physical bank cannot look paired."""
    a = (trial("0", 1.0), trial("1", 2.0))
    b = (trial("0", 0.5, side="b"), trial("1", 1.5, side="b"))
    with pytest.raises(ValueError, match="one row per side"):
        assess(a, b[:1])
    with pytest.raises(ValueError, match="one row per side"):
        assess(a, (b[0], b[0]))
    with pytest.raises(ValueError, match="coupling"):
        assess(a, (replace(b[0], node_digest="different"), b[1]))
    transformed = assess(a, b, pairing="base_addresses")
    assert transformed.interval is not None
    independent = assess(
        a,
        tuple(replace(r, random_identity=f"b-{r.random_identity}") for r in b),
        pairing="independent",
    )
    assert independent.interval is not None
    with pytest.raises(ValueError, match="disjoint"):
        assess(
            a,
            (
                replace(b[0], random_identity=a[1].random_identity),
                replace(b[1], random_identity=a[0].random_identity),
            ),
            pairing="independent",
        )
    with pytest.raises(ValueError, match="frozen proposal"):
        assess((replace(a[0], development_identity="other-development"), a[1]), b)


@pytest.mark.parametrize("confidence", [0.0, 1.0, float("nan")])
def test_invalid_interval_controls_are_refused(confidence: float) -> None:
    """No native resampling runs under invalid uncertainty controls."""
    a = (trial("0", 1.0), trial("1", 2.0))
    with pytest.raises(ValueError, match="interval controls"):
        assess_integration_pair(
            ("0", "1"),
            a,
            a,
            estimand="raw difference",
            value_kind="integral",
            sampling_scheme="iid",
            pairing_kind="physical_nodes",
            independent_replication_identity="independent banks",
            precision_requirement="consumer",
            cost_allocation_identity="complete",
            receipt_identity="receipt",
            one_time_cost_a=ZERO,
            one_time_cost_b=ZERO,
            confidence=confidence,
        )


def test_nonfinite_native_interval_is_unavailable_without_dropping_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native arithmetic failure cannot leave finite-looking interval endpoints."""
    native = pytest.importorskip("trade_study")

    def bad(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(n_pairs=2, mean=np.nan, lower=0.0, upper=1.0)

    monkeypatch.setattr(native, "paired_difference", bad)
    a = (trial("0", 1.0), trial("1", 2.0))
    b = (trial("0", 0.5, side="b"), trial("1", 1.5, side="b"))
    report = assess(a, b)
    assert report.interval is None
    assert "Nonrepresentable native" in (report.interval_reason or "")
    assert report.paired_panel.replicate_identities == ("0", "1")


def test_complete_planned_not_run_trial_and_cost_unknowns() -> None:
    """Not-run work keeps its place without inventing nodes or a usable value."""
    a = (
        trial("0", 1.0),
        replace(
            trial("1", None),
            status="not_run",
            random_identity=None,
            node_digest=None,
            transform_identity=None,
            cost=ZERO,
            reason="planned but not executed",
        ),
    )
    b = (trial("0", 0.5, side="b"), trial("1", 0.5, side="b"))
    report = assess(a, b)
    assert dict(report.status_counts_a)["not_run"] == 1
    assert report.paired_panel.replicate_identities == ("0",)
    assert report.interval is None
    assert report.cost_a.complete_seconds == pytest.approx(15.1)


def test_example_retains_iid_and_scramble_panels(tmp_path: Path) -> None:
    """Execute real iid and native scrambled-Sobol complete-evaluation controls."""
    pytest.importorskip("trade_study")
    subprocess.run(  # noqa: S603 - fixed repository example
        [
            sys.executable,
            "examples/integration_precision_cost.py",
            "--directory",
            str(tmp_path / "example"),
        ],
        check=True,
    )
    for scheme in ("iid", "randomized_qmc"):
        report = json.loads(
            (tmp_path / f"example/{scheme}/assessment/result.json").read_text()
        )
        assert len(report["planned_replicates"]) == 8
        assert len(report["paired_panel"]["replicate_identities"]) == 7
        assert report["conditional_on_retained_pairs"]
        assert report["cost_a"]["complete_seconds"] > 0
        assert (tmp_path / f"example/{scheme}/replicate-7-a/nodes.npy").exists()


def test_native_programming_fault_keeps_plan_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep native programming faults distinct from failed numerical trials."""
    native = pytest.importorskip("trade_study")

    def fail(*_args: object, **_kwargs: object) -> object:
        msg = "injected native programming fault"
        raise ValueError(msg)

    monkeypatch.setattr(native, "paired_difference", fail)
    a = (trial("0", 1.0), trial("1", 2.0))
    b = (trial("0", 0.5, side="b"), trial("1", 1.5, side="b"))
    with pytest.raises(ValueError, match="programming fault"):
        assess(a, b, directory=tmp_path / "study")
    assert (tmp_path / "study/plan.json").exists()
    assert (tmp_path / "study/fault.json").exists()
    assert not (tmp_path / "study/result.json").exists()


def test_native_denominator_change_is_a_retained_contract_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native helpers cannot silently change the selected finite-pair count."""
    native = pytest.importorskip("trade_study")

    def wrong(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(n_pairs=1, mean=0.5, lower=0.5, upper=0.5)

    monkeypatch.setattr(native, "paired_difference", wrong)
    a = (trial("0", 1.0), trial("1", 2.0))
    b = (trial("0", 0.5, side="b"), trial("1", 1.5, side="b"))
    with pytest.raises(RuntimeError, match="denominator"):
        assess(a, b, directory=tmp_path / "study")
    assert (tmp_path / "study/fault.json").exists()
    assert (tmp_path / "study/native-interval.npy").exists()
    assert not (tmp_path / "study/result.json").exists()
