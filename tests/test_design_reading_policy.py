"""Declared reading contracts, complete failures and actual legacy resume."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

from op_infer.compare import UnitPredictiveScores, three_valued_contrast
from op_infer.design import (
    DesignReading,
    DesignReadingContext,
    DesignReadingPolicy,
    _read_contrast,
)
from tests.test_design_study import _study
from tests.test_provenance import reference

if TYPE_CHECKING:
    from collections.abc import Mapping

pytest.importorskip("trade_study")
CONTEXT = DesignReadingContext("design", "left", "right", 0)


def _reader(
    left: UnitPredictiveScores,
    right: UnitPredictiveScores,
    settings: Mapping[str, Any],
    context: DesignReadingContext,
) -> DesignReading:
    """Use existing native bounds, keeping unavailable/borderline readings failed."""
    del context
    native = three_valued_contrast(
        left,
        right,
        floor=settings["floor"],
        z_multiplicity=settings["z_multiplicity"],
        stable=settings["stable"],
    )
    outcome: Literal["generator", "alternative", "indistinguishable", "failed"] = (
        "failed"
    )
    if not settings["require_audit"] or native.audited:
        if native.reading == "separated" and native.favours is not None:
            outcome = native.favours
        elif native.reading == "tied":
            outcome = "indistinguishable"
    return DesignReading(outcome, asdict(native))


def _policy(**changes: object) -> DesignReadingPolicy:
    settings: dict[str, Any] = {
        "floor": 0.1,
        "z_multiplicity": 3.0,
        "stable": True,
        "require_audit": True,
    }
    settings.update(changes)
    return DesignReadingPolicy(reference("native-bounds-reader-v1"), settings, _reader)


def _scores(values: list[float]) -> UnitPredictiveScores:
    return UnitPredictiveScores(
        values,
        tuple(str(i) for i in range(len(values))),
        reference("target"),
        "independent_unit",
    )


@pytest.mark.parametrize(
    ("values", "changes", "outcome", "native"),
    [
        ([10.0, 11.0, 12.0, 13.0], {}, "generator", "separated"),
        ([-10.0, -11.0, -12.0, -13.0], {}, "alternative", "separated"),
        ([0.0, 1.0, 2.0, 3.0], {}, "failed", "borderline"),
        ([0.0, 1.0, 2.0, 3.0], {"floor": 2.0}, "indistinguishable", "tied"),
        ([10.0, 11.0, 12.0, 13.0], {"stable": False}, "failed", "not_assessable"),
        ([10.0, 11.0, 12.0, 13.0], {"stable": None}, "failed", "separated"),
    ],
)
def test_native_readings_preserve_orientation_bounds_and_unavailable_audits(
    values: list[float], changes: dict[str, object], outcome: str, native: str
) -> None:
    """A missing audit or borderline reading cannot enter the tied cell."""
    row = _read_contrast(
        _scores(values), _scores([0.0] * 4), _policy(**changes), CONTEXT, 2.0
    )
    assert row["outcome"] == outcome
    assert row["reader_diagnostics"]["reading"] == native
    assert row["n_units"] == 4
    assert row["mean_delta"] == np.mean(values)
    assert row["se_delta"] == pytest.approx(np.std(values, ddof=1) / 2)
    assert row["reader_diagnostics"]["audited"] is (
        changes.get("stable", True) is not None
    )


def test_nonfinite_units_skip_reader_and_keep_complete_counts() -> None:
    """A callback cannot promote a native failed contrast."""

    def promote(*_args: object) -> DesignReading:
        pytest.fail("The invalid native contrast must not invoke a reader")

    policy = DesignReadingPolicy(reference("promote"), {}, promote)
    row = _read_contrast(
        _scores([1.0, np.nan, 3.0]), _scores([0.0] * 3), policy, CONTEXT, 2.0
    )
    assert row["outcome"] == "failed"
    assert (row["n_units"], row["nonfinite_units"]) == (3, 1)
    assert "reader_skipped" in row


@pytest.mark.parametrize("fault", ["reverse", "nonfinite", "type", "exception"])
def test_reader_faults_retain_failure_and_never_manufacture_wins(fault: str) -> None:
    """Malformed reader results and programming faults retain native score moments."""

    def invalid(*_args: object) -> DesignReading:
        if fault == "exception":
            message = "synthetic reader fault"
            raise RuntimeError(message)
        if fault == "type":
            return None  # type: ignore[return-value]  # deliberate protocol violation
        return DesignReading(
            "alternative" if fault == "reverse" else "generator",
            {"bound": np.nan if fault == "nonfinite" else 1.0},
        )

    policy = DesignReadingPolicy(reference("invalid"), {}, invalid)
    row = _read_contrast(
        _scores([10.0, 11.0, 12.0, 13.0]), _scores([0.0] * 4), policy, CONTEXT, 2.0
    )
    assert row["outcome"] == "failed"
    assert row["n_units"] == 4
    assert row["mean_delta"] == 11.5
    assert "reader_error" in row
    assert "raw_reader_output" in row
    json.dumps(row, allow_nan=False)


def test_settings_are_frozen_detached_and_have_canonical_identity() -> None:
    """Neither constructor input nor a returned copy changes the stored contract."""
    values: dict[str, Any] = {"nested": {"values": [1.0, 2.0]}, "flag": True}
    policy = DesignReadingPolicy(reference("settings"), values, _reader)
    values["nested"]["values"].append(3.0)
    copy = policy.settings
    copy["nested"]["values"][0] = 99.0
    assert policy.settings == {"nested": {"values": [1.0, 2.0]}, "flag": True}
    equal = DesignReadingPolicy(
        reference("settings"), {"flag": True, "nested": {"values": [1.0, 2.0]}}, _reader
    )
    assert policy == equal


@pytest.mark.parametrize(
    "settings", [{"x": np.nan}, {"x": np.inf}, {1: "ambiguous"}, {"x": (1, 2)}]
)
def test_settings_refuse_nonfinite_or_non_json_contracts(
    settings: dict[object, object],
) -> None:
    """Invalid settings are rejected before executing a study."""
    with pytest.raises((ValueError, TypeError)):
        DesignReadingPolicy(reference("bad-settings"), settings, _reader)  # type: ignore[arg-type]  # deliberate contract violation


def test_custom_policy_refuses_changed_resume_and_counts_missing_trials(
    tmp_path: Path,
) -> None:
    """Changed rules refuse resume; unavailable trials remain in the denominator."""
    study = replace(_study(), reading_policy=_policy(stable=False))
    study.run(tmp_path, replicate_ids=[0, 1], seed=7)
    summary = study.summarize(tmp_path, replicate_ids=[0, 1, 2], seed=7)
    assert all(row["failed"] == 3 and row["planned"] == 3 for row in summary.metadata)
    confusion = study.confusion(tmp_path, replicate_ids=[0, 1, 2], seed=7)
    assert all(row[-1] == 3 for panel in confusion.values() for row in panel.counts)
    for changed in [
        _policy(stable=True),
        DesignReadingPolicy(
            reference("changed-reader"), _policy(stable=False).settings, _reader
        ),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            replace(study, reading_policy=changed).run(
                tmp_path, replicate_ids=[0], seed=7
            )


def test_default_resumes_actual_prechange_manifest_and_records(tmp_path: Path) -> None:
    """Use a real old execution, not a manifest reconstructed by new code."""
    source = Path(__file__).parent / "data" / "design-legacy"
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    _study().run(tmp_path, replicate_ids=[0], seed=7)
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = _study().summarize(tmp_path, replicate_ids=[0], seed=7)
    np.testing.assert_array_equal(result.scores[:, :4], [[1.0, 0.0, 0.0, 0.0]] * 4)
    with pytest.raises(ValueError, match="mismatch"):
        replace(_study(), reading_policy=_policy()).run(
            tmp_path, replicate_ids=[0], seed=7
        )


def test_example_retains_native_bounds_and_complete_planned_counts(
    tmp_path: Path,
) -> None:
    """The actual trade-study execution retains failed and absent audit cases."""
    import runpy  # noqa: PLC0415 - standalone example namespace

    example = runpy.run_path(
        str(Path(__file__).parents[1] / "examples" / "design_reading_policy.py")
    )
    result = example["run_example"](tmp_path)
    assert result == {
        "planned_per_generator": 4,
        "failed_per_generator": 3,
        "missing_per_generator": 1,
    }
    rows = [json.loads(path.read_text()) for path in tmp_path.glob("design_*.json")]
    assert len(rows) == 6
    assert all(row["contrasts"] for row in rows)
    assert all(
        "reader_diagnostics" in next(iter(row["contrasts"].values())) for row in rows
    )
    assert sum(row["outcome"] == "failed" for row in rows) == 4


def test_reader_receives_owned_aligned_scores_and_detached_settings() -> None:
    """Alignment and callback mutation cannot alter caller arrays or policy identity."""
    left_values = np.asarray([4.0, 5.0, 6.0])
    right_values = np.asarray([100.0, 10.0, 1.0])
    target = reference("aligned-target")
    left = UnitPredictiveScores(
        left_values, ("a", "b", "c"), target, "independent_unit"
    )
    right = UnitPredictiveScores(
        right_values, ("c", "a", "b"), target, "independent_unit"
    )

    def reader(
        a: UnitPredictiveScores,
        b: UnitPredictiveScores,
        settings: Mapping[str, Any],
        context: DesignReadingContext,
    ) -> DesignReading:
        assert context == CONTEXT
        assert a.unit_ids == b.unit_ids == ("a", "b", "c")
        np.testing.assert_array_equal(b.values, [10.0, 1.0, 100.0])
        assert not np.asarray(a.values).flags.writeable
        assert not np.asarray(b.values).flags.writeable
        settings["nested"].append("local-only")
        return DesignReading("alternative", {"aligned": True})

    policy = DesignReadingPolicy(reference("aligned-reader"), {"nested": [1]}, reader)
    contract = policy.contract()
    first = _read_contrast(left, right, policy, CONTEXT, 2.0)
    second = _read_contrast(left, right, policy, CONTEXT, 2.0)
    assert first == second
    assert first["outcome"] == "alternative"
    assert policy.contract() == contract
    assert left_values.flags.writeable
    assert right_values.flags.writeable
    np.testing.assert_array_equal(right_values, [100.0, 10.0, 1.0])
