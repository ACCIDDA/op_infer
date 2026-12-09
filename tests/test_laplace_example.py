"""Independent derivatives, marginal references and frozen Laplace-bank inputs."""

from __future__ import annotations

import importlib
import json
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.special import logsumexp

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

    type Points = NDArray[np.float64]
    type Case = tuple[Callable[[Points], Points], float, float, float]

pytest.importorskip("arviz_stats.base")


def test_mixture_derivatives_against_independent_finite_differences() -> None:
    """Derivative callbacks must differentiate the exact integration target."""
    example = importlib.import_module("examples.laplace_unit_integration")
    helper = importlib.import_module("examples.unit_integration")
    step = 1e-4
    for count in (1, 12):
        target, *_ = helper.case(count)
        gradient, hessian = example.derivatives(count)
        for z in (-2.3, -0.8, 0.0, 0.7, 2.3):
            x = np.array([z])
            values = -target(np.array([[z - step], [z], [z + step]]))
            first = (values[2] - values[0]) / (2 * step)
            second = (values[2] - 2 * values[1] + values[0]) / step**2
            np.testing.assert_allclose(gradient(x), [first], atol=2e-5)
            np.testing.assert_allclose(hessian(x), [[second]], atol=2e-4)


def test_laplace_bank_retains_failed_search_and_every_estimate(tmp_path: Path) -> None:
    """An unselected saddle search remains visible beside qualified local proposals."""
    example = importlib.import_module("examples.laplace_unit_integration")
    summary = example.run(tmp_path / "bank", repeats=1)
    assert summary["planned"] == summary["completed"] == 8
    assert summary["searches"] == 6
    assert summary["failed_searches"] == 1
    assert summary["failed_integrations"] == 0
    searches = json.loads((tmp_path / "bank" / "searches.json").read_text())
    assert all(r["status"] == "constructed" for r in searches if r["selected"])
    refused = [r for r in searches if r["status"] == "failed"]
    assert not refused[0]["selected"]
    assert "positive definite" in refused[0]["reason"]
    references = json.loads((tmp_path / "bank" / "references.json").read_text())
    for reference in references:
        assert (
            abs(
                reference["analytic_log_integral"]
                - reference["quadrature_log_integral"]
            )
            < 1e-9
        )
    for path in (tmp_path / "bank").glob("*.result.json"):
        result = json.loads(path.read_text())
        nodes = np.load(path.with_name(path.name.replace(".result.json", ".nodes.npy")))
        with np.load(
            path.with_name(path.name.replace(".result.json", ".weights.npz"))
        ) as weights:
            np.testing.assert_array_equal(nodes, weights["nodes"])
            reconstructed = logsumexp(weights["raw_log_weights"]) - np.log(len(nodes))
        assert abs(reconstructed - result["log_estimate"]) < 1e-12


def test_postprocessing_fault_retains_all_core_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault after core estimation cannot erase attempts or stop the fixed bank."""
    example = importlib.import_module("examples.laplace_unit_integration")
    helper = importlib.import_module("examples.unit_integration")
    original = helper.case

    def injected(count: int) -> Case:
        target, exact, mean, sd = cast("Case", original(count))
        calls = 0

        def fail_second(points: Points) -> Points:
            nonlocal calls
            if len(points) > 1:
                calls += 1
                if calls % 2 == 0:
                    msg = "injected postprocessing fault"
                    raise RuntimeError(msg)
            return target(points)

        return fail_second, exact, mean, sd

    monkeypatch.setattr(helper, "case", injected)
    report = example.run(tmp_path / "faults", repeats=1)
    assert report["completed"] == report["planned"] == 8
    assert report["failed_integrations"] == 0
    assert report["failed_diagnostics"] == 8
    for path in (tmp_path / "faults").glob("*.result.json"):
        row = json.loads(path.read_text())
        assert row["status"] == "estimated"
        assert "injected postprocessing fault" in row["diagnostic_error"]
        assert path.with_name(path.name.replace(".result.json", ".nodes.npy")).is_file()


def test_standalone_reference_disagreement_fails_with_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reference mismatch cannot become a successful standalone bank."""
    example = importlib.import_module("examples.laplace_unit_integration")
    helper = importlib.import_module("examples.unit_integration")
    original = helper.case

    def wrong(count: int) -> Case:
        target, exact, mean, sd = cast("Case", original(count))
        return target, exact + 0.1, mean, sd

    monkeypatch.setattr(helper, "case", wrong)
    with pytest.raises(RuntimeError, match="Independent reference disagreement"):
        example.run(tmp_path / "mismatch", repeats=1)
    assert (tmp_path / "mismatch" / "references.json").is_file()
    assert (tmp_path / "mismatch" / "sparse.reference.npz").is_file()
