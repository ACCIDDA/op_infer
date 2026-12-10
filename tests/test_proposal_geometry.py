"""Independent development-law, normalization and refusal controls."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import OptimizeResult
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.integration import ImportanceProposal, evaluate_importance_nodes
from op_infer.mixtures import ConstructionRecord, FrozenImportanceMixture
from op_infer.proposal_geometry import fit_mixture_geometry

if TYPE_CHECKING:
    from pathlib import Path

    from op_infer.integration import ImportanceEvaluation
    from op_infer.proposal_geometry import MixtureGeometryFit


def _bank(directory: Path) -> tuple[FrozenImportanceMixture, ImportanceEvaluation]:
    components = (
        ImportanceProposal(
            "initial",
            lambda rng, n: rng.normal(0, 2, (n, 1)),
            lambda x: norm.logpdf(x[:, 0], 0, 2),
        ),
        ImportanceProposal(
            "defense",
            lambda rng, n: rng.normal(0, 4, (n, 1)),
            lambda x: norm.logpdf(x[:, 0], 0, 4),
        ),
    )
    initial = FrozenImportanceMixture(
        components,
        (0.8, 0.2),
        (0.01, 0.05),
        "defense",
        1,
        "dx",
        tuple(
            ConstructionRecord(
                p.identity,
                p.identity,
                "retained",
                normalization="native normalized law",
                support="R",
            )
            for p in components
        ),
    )
    rng = np.random.default_rng(123)
    labels = rng.choice(2, 10000, p=initial.weights)
    nodes = np.empty((len(labels), 1))
    for index, component in enumerate(components):
        selected = labels == index
        nodes[selected] = component.sample(rng, int(selected.sum()))
    bank = evaluate_importance_nodes(
        lambda x: norm.logpdf(x[:, 0], 1.5, 0.6),
        initial.components,
        initial.weights,
        nodes,
        unit_id="unit",
        parameter_id="known",
        attempt_id="development",
        defensive_component=initial.defensive_component,
        target_identity="known-N(1.5,.36)",
        proposal_identity=initial.identity,
        draw_identity="development",
        sampling_scheme="iid",
        replicate_identity="development-0",
        directory=directory,
    )
    return initial, bank


def _fit(
    initial: FrozenImportanceMixture,
    bank: ImportanceEvaluation,
    directory: Path,
    objective: Literal["cross_entropy", "log_second_moment"] = "cross_entropy",
    max_evaluations: int = 2000,
) -> MixtureGeometryFit:
    return fit_mixture_geometry(
        initial,
        bank,
        locations=np.array([[0.0]]),
        scales=np.array([[2.0]]),
        location_bounds=np.array([[[-4.0, 4.0]]]),
        scale_bounds=np.array([[[0.2, 4.0]]]),
        objective=objective,
        development_identity="development",
        fitting_identity="fit",
        receipt_identity="receipt",
        directory=directory,
        max_evaluations=max_evaluations,
    )


@pytest.mark.parametrize("objective", ["cross_entropy", "log_second_moment"])
def test_native_fit_uses_original_sampling_density(
    tmp_path: Path, objective: Literal["cross_entropy", "log_second_moment"]
) -> None:
    """Independently recompute every candidate objective against fixed q_original."""
    initial, bank = _bank(tmp_path / "bank")
    result = _fit(initial, bank, tmp_path / "fit", objective)
    assert result.status == "fitted", result.reason
    assert result.mixture is not None
    assert result.mixture.weights[-1] >= 0.05
    assert result.binding.original_proposal_identity == initial.identity
    assert bank.target_log_values is not None
    assert bank.mixture_log_density is not None
    target, original = bank.target_log_values, bank.mixture_log_density
    scaled = np.exp(target - original - np.max(target - original))
    alpha = scaled / scaled.sum()
    calls = json.loads((tmp_path / "fit/calls.json").read_text())
    assert result.objective_calls == len(calls)
    for call in calls:
        weights = np.array(call["parameters"][:2])
        mean, scale = call["parameters"][2], np.exp(call["parameters"][3])
        q = np.logaddexp(
            np.log(weights[0]) + norm.logpdf(bank.nodes[:, 0], mean, scale),
            np.log(weights[1]) + norm.logpdf(bank.nodes[:, 0], 0, 4),
        )
        expected = (
            -float(alpha @ q)
            if objective == "cross_entropy"
            else float(
                logsumexp(2 * (target - np.max(target)) - original - q)
                - np.log(len(target))
            )
        )
        assert call["objective"] == pytest.approx(expected, abs=1e-12)
    fitted = result.mixture.components[0]
    mass, error = quad(
        lambda x: float(np.exp(fitted.logpdf(np.array([[x]])))[0]), -np.inf, np.inf
    )
    assert mass == pytest.approx(1, abs=1e-8)
    assert error < 1e-8
    samples = fitted.sample(np.random.default_rng(222), 20000)
    assert abs(float(samples.mean()) - 1.5) < 0.07
    assert abs(float(samples.std()) - 0.6) < 0.07
    assert result.final_objective is not None
    assert result.initial_objective is not None
    assert result.final_objective < result.initial_objective
    assert [row.status for row in result.mixture.constructions] == [
        "excluded",
        "retained",
        "retained",
    ]
    # Mutating caller-owned initial parameters cannot alter the returned native law.
    np.testing.assert_allclose(initial.weights, (0.8, 0.2))


def test_fixed_call_budget_retains_failed_fit(tmp_path: Path) -> None:
    """An exhausted construction budget yields no replacement mixture."""
    initial, bank = _bank(tmp_path / "bank")
    result = _fit(initial, bank, tmp_path / "fit", max_evaluations=1)
    assert result.status == "failed"
    assert result.mixture is None
    assert result.objective_calls == 1
    assert result.elapsed_seconds >= 0
    assert (tmp_path / "fit/development.npz").exists()


def test_failed_development_bank_is_not_filtered(tmp_path: Path) -> None:
    """A complete unresolved bank remains unreadable despite finite other draws."""
    initial, bank = _bank(tmp_path / "bank")
    result = _fit(initial, replace(bank, unresolved_node_count=1), tmp_path / "fit")
    assert result.status == "unreadable"
    assert result.objective_calls == 0
    with np.load(tmp_path / "fit/development.npz") as raw:
        assert len(raw["nodes"]) == 10000


def test_unexpected_native_fault_propagates_with_bank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Programming faults preserve the declared bank and do not become fit success."""
    initial, bank = _bank(tmp_path / "bank")

    def fault(*_args: object, **_kwargs: object) -> None:
        msg = "native programming fault"
        raise RuntimeError(msg)

    monkeypatch.setattr("op_infer.proposal_geometry.optimize.minimize", fault)
    with pytest.raises(RuntimeError, match="programming fault"):
        _fit(initial, bank, tmp_path / "fit")
    assert json.loads((tmp_path / "fit/fault.json").read_text())["calls"] == 1
    assert (tmp_path / "fit/plan.json").exists()


def test_changed_defense_is_unreadable(tmp_path: Path) -> None:
    """Cached defense values cannot hide a callback changed after development."""
    initial, bank = _bank(tmp_path / "bank")
    altered = replace(
        initial.components[-1], logpdf=lambda x: norm.logpdf(x[:, 0], 1, 4)
    )
    changed = replace(initial, components=(initial.components[0], altered))
    result = _fit(changed, bank, tmp_path / "fit")
    assert result.status == "unreadable"
    assert result.objective_calls == 0
    assert "Defense callback" in result.reason


@pytest.mark.parametrize("offset", [0.0, 1e16])
def test_ce_constant_target_offset_keeps_normalized_weights(
    tmp_path: Path, offset: float
) -> None:
    """A common finite log offset cannot turn N equal weights into N unit weights."""
    initial, _ = _bank(tmp_path / "original")
    nodes = np.zeros((64, 1))
    q0 = float(
        np.logaddexp(
            np.log(0.8) + norm.logpdf(0, 0, 2), np.log(0.2) + norm.logpdf(0, 0, 4)
        )
    )
    bank = evaluate_importance_nodes(
        lambda x: np.full(len(x), q0 + offset),
        initial.components,
        initial.weights,
        nodes,
        defensive_component="defense",
        unit_id="u",
        parameter_id="p",
        attempt_id="a",
        draw_identity="fixed-control",
        target_identity="constant-ratio-control",
        proposal_identity=initial.identity,
        sampling_scheme="deterministic",
        replicate_identity="r",
        directory=tmp_path / "bank",
    )
    result = _fit(initial, bank, tmp_path / "fit", max_evaluations=1)
    assert result.initial_objective == pytest.approx(-q0, abs=1e-12)
    assert result.binding.draw_count == 64
    assert any(name == "geometry_module_sha256" for name, _ in result.binding.runtime)


def test_native_success_below_floor_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-ulp floor violation is retained rather than rounded into success."""
    initial, bank = _bank(tmp_path / "bank")
    parameters = np.array([0.95, np.nextafter(0.05, 0), 1.5, np.log(0.6)])

    def native(*_args: object, **_kwargs: object) -> OptimizeResult:
        return OptimizeResult(
            x=parameters,
            fun=1.0,
            success=True,
            status=0,
            nit=1,
            nfev=1,
            message="manufactured finite success",
        )

    monkeypatch.setattr("op_infer.proposal_geometry.optimize.minimize", native)
    result = _fit(initial, bank, tmp_path / "fit")
    assert result.status == "failed"
    assert result.mixture is None
    assert "no repair" in result.reason
    np.testing.assert_array_equal(
        np.load(tmp_path / "fit/native-parameters.npy"), parameters
    )


def test_positive_ce_mass_underflow_is_retained(tmp_path: Path) -> None:
    """Even a tiny positive target contribution is never silently filtered."""
    initial, _ = _bank(tmp_path / "original")
    bank = evaluate_importance_nodes(
        lambda x: norm.logpdf(x[:, 0], 1.5, 0.6),
        initial.components,
        initial.weights,
        np.array([[0.0], [1.0], [100.0]]),
        defensive_component="defense",
        unit_id="u",
        parameter_id="p",
        attempt_id="a",
        draw_identity="extreme-control",
        target_identity="known-normal",
        proposal_identity=initial.identity,
        sampling_scheme="deterministic",
        replicate_identity="r",
        directory=tmp_path / "bank",
    )
    result = _fit(initial, bank, tmp_path / "fit")
    assert result.status == "unreadable"
    assert "underflowed" in result.reason
    assert result.objective_calls == 0
    with np.load(tmp_path / "fit/development.npz") as raw:
        assert len(raw["nodes"]) == 3
        assert np.all(np.isfinite(raw["target"]))
