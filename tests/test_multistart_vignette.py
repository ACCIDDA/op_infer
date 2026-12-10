# ruff: noqa: SLF001 -- adverse fixtures directly exercise illustration validators
"""Complete-case retention and independent plotted-curve refusal controls."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from op_infer.integration import ImportanceEvaluation, NumericalIntegrationError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType
    from typing import Never

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs/assets/multistart-proposals"


def _module(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module(name)


def _instrument[**P](
    callback: Callable[P, ImportanceEvaluation],
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    programming_fault: bool,
) -> Callable[P, ImportanceEvaluation]:
    calls = 0

    def refusal(*_args: object, **_kwargs: object) -> Never:
        msg = "manufactured target refusal"
        if programming_fault:
            raise RuntimeError(msg)
        raise NumericalIntegrationError(msg)

    def wrapped(*args: P.args, **kwargs: P.kwargs) -> ImportanceEvaluation:
        nonlocal calls
        calls += 1
        if calls == 1:
            with monkeypatch.context() as context:
                context.setattr(module.norm, "logpdf", refusal)
                return callback(*args, **kwargs)
        return callback(*args, **kwargs)

    return wrapped


def test_expected_numerical_failure_completes_all_planned_banks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legitimate numerical failure does not discard 47 later evaluation attempts."""
    module = _module("multistart_proposals", monkeypatch)
    monkeypatch.setattr(
        module,
        "evaluate_importance_nodes",
        _instrument(
            module.evaluate_importance_nodes,
            module,
            monkeypatch,
            programming_fault=False,
        ),
    )
    with pytest.raises(RuntimeError, match="complete planned attempt"):
        module.run_example(tmp_path / "bank")
    root = tmp_path / "bank"
    plan = json.loads((root / "plan.json").read_text())
    result = json.loads((root / "result.json").read_text())
    ledger = json.loads((root / "attempts.json").read_text())
    assert plan["planned_evaluation_banks"] == 48
    assert result["status"] == "failed"
    assert result["estimated_banks"] == 47
    statuses = [status for row in ledger for status in row["banks"]]
    assert len(statuses) == 48
    assert statuses.count("failed") == 1
    assert statuses.count("estimated") == 47
    assert ledger[0]["summaries"][0]["log_estimate"] is None
    assert ledger[-1]["status"] == "completed"
    assert not (root / "fault.json").exists()


def test_programming_fault_preserves_remaining_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected faults propagate with 47 unstarted banks and the planned control."""
    module = _module("multistart_proposals", monkeypatch)
    monkeypatch.setattr(
        module,
        "evaluate_importance_nodes",
        _instrument(
            module.evaluate_importance_nodes,
            module,
            monkeypatch,
            programming_fault=True,
        ),
    )
    with pytest.raises(RuntimeError, match="manufactured target refusal"):
        module.run_example(tmp_path / "bank")
    root = tmp_path / "bank"
    ledger = json.loads((root / "attempts.json").read_text())
    statuses = [status for row in ledger for status in row["banks"]]
    assert statuses.count("fault") == 1
    assert statuses.count("planned") == 47
    assert ledger[-1]["status"] == "planned"
    assert (root / "fault.json").exists()
    assert (root / "separated-complete/evaluation-0/nodes.npy").exists()


@pytest.mark.parametrize("field", ["target", "proposal", "raw_proposals"])
def test_plotted_or_raw_density_corruption_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Corrupting a plotted curve or raw density fails an independent formula check."""
    module = _module("illustrate_multistart", monkeypatch)
    with np.load(ASSETS / "narrow-missed.npz") as data:
        values = {key: np.array(data[key], copy=True) for key in data.files}
    values[field] *= 1.01
    path = tmp_path / "corrupt.npz"
    # Native savez accepts named arrays; its newer allow_pickle overload is narrower.
    save_named = cast("Callable[..., None]", np.savez)
    save_named(path, **values)
    with pytest.raises(ValueError, match="reference failed"):
        module._read(path)


def test_missing_panel_and_false_gate_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep all six panels and refuse a passing label for an omitted mode."""
    module = _module("illustrate_multistart", monkeypatch)
    panels = {p.stem: module._read(p) for p in ASSETS.glob("*.npz")}
    reports = json.loads((ASSETS / "native-report.json").read_text())
    with pytest.raises(ValueError, match="Exactly six"):
        module._registry(reports[:-1], panels)
    reports[-1]["known_mode_control_passed"] = True
    with pytest.raises(ValueError, match="Panel controls"):
        module._registry(reports, panels)
