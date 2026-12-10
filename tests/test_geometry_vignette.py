# ruff: noqa: SLF001 -- test independent artifact validators with adverse fixtures
"""Complete execution accounting and tampered illustrated-bank controls."""

from __future__ import annotations

import importlib
import json
import shutil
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


def _module(name: str, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module(name)


def _instrument[**P](
    callback: Callable[P, ImportanceEvaluation],
    module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fault: bool,
    call_id: int,
) -> Callable[P, ImportanceEvaluation]:
    calls = 0

    def refuse(*_args: object, **_kwargs: object) -> Never:
        msg = "manufactured geometry target refusal"
        if fault:
            raise RuntimeError(msg)
        raise NumericalIntegrationError(msg)

    def wrapped(*args: P.args, **kwargs: P.kwargs) -> ImportanceEvaluation:
        nonlocal calls
        calls += 1
        if calls == call_id:
            with monkeypatch.context() as context:
                context.setattr(module, "target", refuse)
                return callback(*args, **kwargs)
        return callback(*args, **kwargs)

    return wrapped


def test_expected_failure_finishes_remaining_63_banks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A numerical evaluation refusal continues later work but fails qualification."""
    module = _module("development_geometry", monkeypatch)
    monkeypatch.setattr(
        module,
        "evaluate_importance_nodes",
        _instrument(
            module.evaluate_importance_nodes,
            module,
            monkeypatch,
            fault=False,
            call_id=2,
        ),
    )
    with pytest.raises(RuntimeError, match="complete planned qualification"):
        module.run_example(tmp_path / "bank")
    root = tmp_path / "bank"
    ledger = json.loads((root / "attempts.json").read_text())
    statuses = [entry["status"] for row in ledger for entry in row["evaluations"]]
    assert len(statuses) == 64
    assert statuses.count("failed") == 1
    assert statuses.count("estimated") == 63
    assert json.loads((root / "result.json").read_text())["status"] == "failed"
    assert not (root / "fault.json").exists()


@pytest.mark.parametrize("call_id", [1, 2])
def test_programming_fault_retains_development_or_evaluation_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call_id: int
) -> None:
    """Unstarted work stays explicit even when shared development fails."""
    module = _module("development_geometry", monkeypatch)
    monkeypatch.setattr(
        module,
        "evaluate_importance_nodes",
        _instrument(
            module.evaluate_importance_nodes,
            module,
            monkeypatch,
            fault=True,
            call_id=call_id,
        ),
    )
    with pytest.raises(RuntimeError, match="manufactured geometry"):
        module.run_example(tmp_path / "bank")
    ledger = json.loads((tmp_path / "bank/attempts.json").read_text())
    statuses = [entry["status"] for row in ledger for entry in row["evaluations"]]
    assert statuses.count("fault") == (0 if call_id == 1 else 1)
    assert statuses.count("planned") == (64 if call_id == 1 else 63)
    development = json.loads((tmp_path / "bank/development-attempts.json").read_text())
    assert development[0]["status"] == ("fault" if call_id == 1 else "estimated")
    assert [r["status"] for r in development[1:]] == ["planned"] * 3


def test_construction_fault_retains_partial_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted fitting has measured partial cost; unstarted work stays unknown."""
    module = _module("development_geometry", monkeypatch)

    def fault(*_args: object, **_kwargs: object) -> Never:
        msg = "manufactured construction fault"
        raise RuntimeError(msg)

    monkeypatch.setattr(module, "fit_defensive_mixture", fault)
    with pytest.raises(RuntimeError, match="construction fault"):
        module.run_example(tmp_path / "bank")
    ledger = json.loads((tmp_path / "bank/attempts.json").read_text())
    assert ledger[1]["status"] == "fault"
    assert ledger[1]["construction_seconds"] >= 0
    assert ledger[2]["construction_seconds"] is None
    assert all(row["elapsed_seconds"] is None for row in ledger[1]["evaluations"])


def test_illustration_refuses_changed_raw_density(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A picture cannot validate itself through an unchanged report alone."""
    module = _module("illustrate_geometry", monkeypatch)
    assets = tmp_path / "assets"
    shutil.copytree(ROOT / "docs/assets/development-geometry", assets)
    file = assets / "normal-fixed.npz"
    with np.load(file) as raw:
        values = {name: raw[name] for name in raw.files}
    values["q_0"][0] += 0.1
    save_named = cast("Callable[..., None]", np.savez_compressed)
    save_named(file, **values)
    with pytest.raises(AssertionError):
        module._read(assets)


def test_illustration_refuses_false_tail_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finite-bank convergence cannot erase the known infinite-variance control."""
    module = _module("illustrate_geometry", monkeypatch)
    assets = tmp_path / "assets"
    shutil.copytree(ROOT / "docs/assets/development-geometry", assets)
    path = assets / "native-report.json"
    rows = json.loads(path.read_text())
    for row in rows:
        if row["scenario"] == "heavy_tail":
            row["finite_second_moment_control_passed"] = True
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="negative-control"):
        module._read(assets)
