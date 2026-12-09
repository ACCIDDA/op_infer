"""Frozen evaluation receipts and independent marginal reference qualification."""

from __future__ import annotations

import importlib
import json
import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy.special import logsumexp

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytest.importorskip("arviz_stats.base")


def test_frozen_weights_reconstruct_estimates_and_retain_bad_one_mode_proposal(
    tmp_path: Path,
) -> None:
    """An estimated status and high raw ESS do not certify coverage of both modes."""
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/unit_integration.py")
    )
    directory = tmp_path / "bank"
    report = example["run_example"](directory, repeats=2)
    assert report["planned"] == report["recorded"] == 16
    assert report["failed_or_unreadable"] == 0
    references = json.loads((directory / "references.json").read_text())
    for ref in references:
        assert abs(ref["analytic_log_integral"] - ref["quadrature_log_integral"]) < 1e-9
    one_mode_errors = []
    defensive_errors = []
    for path in directory.glob("*.result.json"):
        row = json.loads(path.read_text())
        with np.load(
            path.with_name(path.name.replace(".result.json", ".npz")),
            allow_pickle=False,
        ) as raw:
            logw = raw["raw_log_weights"]
            assert raw["nodes"].shape == (row["draw_count"], 1)
            reconstructed = float(logsumexp(logw) - np.log(row["draw_count"]))
            assert abs(reconstructed - row["log_estimate"]) < 1e-12
        assert row["pareto_k_status"] in {"finite", "undefined"}
        if "dense-one-mode-4000" in path.name:
            assert row["ess"] > 0.8 * row["draw_count"]
            one_mode_errors.append(abs(row["log_integral_error"]))
        if "dense-defensive-4000" in path.name:
            defensive_errors.append(abs(row["log_integral_error"]))
    assert np.mean(one_mode_errors) > 0.3
    assert np.mean(defensive_errors) < np.mean(one_mode_errors)


def test_diagnostic_fault_keeps_all_core_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An optional tail diagnostic fault cannot erase valid integrals or stop a bank."""
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/unit_integration.py")
    )
    stats = importlib.import_module("arviz_stats.base").array_stats

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "injected diagnostic fault"
        raise RuntimeError(msg)

    monkeypatch.setattr(stats, "psislw", fail)
    directory = tmp_path / "diagnostic-faults"
    report = example["run_example"](directory, repeats=1)
    assert report["planned"] == report["recorded"] == report["diagnostic_failures"] == 8
    assert report["failed_or_unreadable"] == 0
    monkeypatch.setitem(
        example["main"].__globals__, "run_example", lambda _directory: report
    )
    monkeypatch.setattr(sys, "argv", ["unit_integration.py", str(tmp_path / "unused")])
    with pytest.raises(RuntimeError, match="failures retained"):
        example["main"]()
    for path in directory.glob("*.result.json"):
        row = json.loads(path.read_text())
        assert row["status"] == "estimated"
        assert row["pareto_k_status"] == "failed"
        with np.load(path.with_name(path.name.replace(".result.json", ".npz"))) as raw:
            assert "raw_log_weights" in raw


def test_unreadable_integrals_keep_nodes_without_invalid_postprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid core weights stay unreadable across every planned attempt."""
    example = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/unit_integration.py")
    )
    original = example["integrate_unit_importance"]

    def reject(target: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- injected optional numerical boundary
        def bad(points: NDArray[np.float64]) -> NDArray[np.float64]:
            target(points)
            return np.full(len(points), np.nan)

        return original(bad, *args, **kwargs)

    monkeypatch.setitem(
        example["run_example"].__globals__, "integrate_unit_importance", reject
    )
    directory = tmp_path / "unreadable"
    report = example["run_example"](directory, repeats=1)
    assert (
        report["planned"] == report["recorded"] == report["failed_or_unreadable"] == 8
    )
    assert report["diagnostic_failures"] == 0
    for path in directory.glob("*.result.json"):
        row = json.loads(path.read_text())
        assert row["status"] == "unreadable"
        assert row["log_estimate"] is None
        with np.load(path.with_name(path.name.replace(".result.json", ".npz"))) as raw:
            assert "nodes" in raw
            assert "raw_log_weights" not in raw
