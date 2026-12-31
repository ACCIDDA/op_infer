"""Independent development-law, normalization and refusal controls."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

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
    from collections.abc import Callable
    from pathlib import Path

    from op_infer.integration import ImportanceEvaluation, Points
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
        lambda x: float(np.exp(fitted.logpdf(np.array([[x]], dtype=np.float64)))[0]),
        -np.inf,
        np.inf,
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
    assert result.status == "fitted"
    assert result.objective_calls > 0
    with np.load(tmp_path / "fit/development.npz") as raw:
        assert len(raw["nodes"]) == 3
        assert np.all(np.isfinite(raw["target"]))


@pytest.mark.parametrize("objective", ["cross_entropy", "log_second_moment"])
def test_analytic_gradient_against_independent_two_dimensional_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    objective: Literal["cross_entropy", "log_second_moment"],
) -> None:
    """All weight/location/log-scale derivatives match an independent objective."""
    means = np.array([[-1.0, 0.3], [1.2, -0.5], [0.0, 0.0]])
    widths = np.array([[0.7, 1.3], [1.2, 0.6], [3.0, 3.0]])

    def component(index: int, mean: Points, scale: Points) -> ImportanceProposal:
        def sample(rng: np.random.Generator, count: int) -> Points:
            return rng.normal(mean, scale, (count, 2))

        def logpdf(points: Points) -> Points:
            return np.asarray(norm.logpdf(points, mean, scale).sum(axis=1))

        return ImportanceProposal(str(index), sample, logpdf)

    components = tuple(
        component(i, m, s) for i, (m, s) in enumerate(zip(means, widths, strict=True))
    )
    initial = FrozenImportanceMixture(
        components,
        (0.45, 0.45, 0.1),
        (0.01, 0.01, 0.1),
        "2",
        2,
        "dx",
        tuple(
            ConstructionRecord(
                p.identity,
                p.identity,
                "retained",
                normalization="normalized Normal",
                support="R2",
            )
            for p in components
        ),
    )
    points = np.array(
        [[-2.0, -1.0], [-1.0, 0.5], [0.0, 0.0], [0.5, -1.0], [2.0, 1.0], [3.0, -2.0]]
    )
    bank = evaluate_importance_nodes(
        lambda x: norm.logpdf(x, [0.4, -0.3], [0.8, 1.1]).sum(axis=1),
        components,
        initial.weights,
        points,
        defensive_component="2",
        unit_id="u",
        parameter_id="p",
        attempt_id="a",
        draw_identity="d",
        target_identity="normal",
        proposal_identity=initial.identity,
        sampling_scheme="deterministic",
        replicate_identity="r",
        directory=tmp_path / "bank",
    )
    assert bank.target_log_values is not None
    assert bank.mixture_log_density is not None
    target = bank.target_log_values
    original = bank.mixture_log_density

    def reference(parameters: Points) -> float:
        weights = parameters[:3]
        locations = parameters[3:7].reshape(2, 2)
        scales = np.exp(parameters[7:].reshape(2, 2))
        q = logsumexp(
            np.array(
                [
                    norm.logpdf(points, locations[i], scales[i]).sum(axis=1)
                    for i in range(2)
                ]
                + [norm.logpdf(points, 0.0, 3.0).sum(axis=1)]
            )
            + np.log(weights)[:, None],
            axis=0,
        )
        if objective == "cross_entropy":
            alpha = np.exp(target - original - logsumexp(target - original))
            return -float(alpha @ q)
        return float(
            logsumexp(2 * (target - target.max()) - original - q) - np.log(len(target))
        )

    def native(fun: object, x0: Points, **kwargs: object) -> OptimizeResult:
        function = cast("Callable[[Points], float]", fun)
        jac = cast("Callable[[Points], Points]", kwargs["jac"])
        x = x0.copy()
        x[:3] = [0.35, 0.5, 0.15]
        x[3:7] += [0.2, -0.1, -0.1, 0.3]
        value = function(x)
        np.testing.assert_allclose(value, reference(x), rtol=1e-12)
        expected = []
        for i in range(len(x)):
            plus, minus = x.copy(), x.copy()
            plus[i] += 1e-5
            minus[i] -= 1e-5
            expected.append((reference(plus) - reference(minus)) / 2e-5)
        np.testing.assert_allclose(jac(x), expected, rtol=2e-6, atol=2e-8)
        return OptimizeResult(
            x=x, fun=value, success=True, status=0, message="checked", nit=1, nfev=1
        )

    monkeypatch.setattr("op_infer.proposal_geometry.optimize.minimize", native)
    result = fit_mixture_geometry(
        initial,
        bank,
        locations=means[:2],
        scales=widths[:2],
        location_bounds=np.tile([-4.0, 4.0], (2, 2, 1)),
        scale_bounds=np.tile([0.2, 4.0], (2, 2, 1)),
        objective=objective,
        development_identity="d",
        fitting_identity="f",
        receipt_identity="r",
        directory=tmp_path / "fit",
    )
    assert result.status == "fitted"
    assert result.gradient_calls == 1
    assert result.objective_calls == 2  # Initial check and fused native value/gradient.
    history = [
        json.loads(line)
        for line in (tmp_path / "fit/calls.jsonl").read_text().splitlines()
    ]
    assert history == json.loads((tmp_path / "fit/calls.json").read_text())
    assert all(len(row["gradient"]) == 11 for row in history)


def test_incremental_history_survives_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Completed calls persist even if no finish-time snapshot can be emitted."""
    initial, bank = _bank(tmp_path / "bank")

    def interrupted(*_args: object, **_kwargs: object) -> OptimizeResult:
        raise KeyboardInterrupt

    monkeypatch.setattr("op_infer.proposal_geometry.optimize.minimize", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _fit(initial, bank, tmp_path / "fit")
    history = (tmp_path / "fit/calls.jsonl").read_text()
    assert history.endswith("\n")
    assert len(history.splitlines()) == 1
    assert json.loads(history)["gradient"] is not None
    assert not (tmp_path / "fit/calls.json").exists()


@pytest.mark.parametrize("method", ["analytic", "finite_difference"])
def test_target_zero_rows_and_explicit_derivative_method(
    tmp_path: Path,
    method: Literal["analytic", "finite_difference"],
) -> None:
    """Zero-target rows stay retained and both declared derivative routes work."""
    initial, original = _bank(tmp_path / "original")
    bank = evaluate_importance_nodes(
        lambda x: np.where(x[:, 0] < 0, -np.inf, norm.logpdf(x[:, 0], 1.5, 0.6)),
        initial.components,
        initial.weights,
        original.nodes,
        defensive_component="defense",
        unit_id="u",
        parameter_id="p",
        attempt_id="a",
        draw_identity="zeros",
        target_identity="restricted-normal",
        proposal_identity=initial.identity,
        sampling_scheme="deterministic",
        replicate_identity="r",
        directory=tmp_path / "bank",
    )
    result = fit_mixture_geometry(
        initial,
        bank,
        locations=np.array([[0.0]]),
        scales=np.array([[2.0]]),
        location_bounds=np.array([[[-4.0, 4.0]]]),
        scale_bounds=np.array([[[0.2, 4.0]]]),
        objective="cross_entropy",
        development_identity="d",
        fitting_identity="f",
        receipt_identity="r",
        directory=tmp_path / "fit",
        derivative_method=method,
    )
    assert result.status == "fitted"
    assert (result.gradient_calls > 0) == (method == "analytic")
    assert result.derivative_method == method
    with np.load(tmp_path / "fit/development.npz") as saved:
        assert len(saved["nodes"]) == len(original.nodes)
        assert np.isneginf(saved["target"]).any()


def test_unrepresentable_analytic_scores_are_retained_with_explicit_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finite objective alone does not guarantee binary64 analytic scores."""
    components = (
        ImportanceProposal(
            "narrow",
            lambda rng, n: rng.normal(0, 1e-200, (n, 1)),
            lambda x: norm.logpdf(x[:, 0], 0, 1e-200),
        ),
        ImportanceProposal(
            "defense",
            lambda rng, n: rng.normal(0, 1, (n, 1)),
            lambda x: norm.logpdf(x[:, 0]),
        ),
    )
    initial = FrozenImportanceMixture(
        components,
        (0.8, 0.2),
        (0.01, 0.1),
        "defense",
        1,
        "dx",
        tuple(
            ConstructionRecord(
                p.identity, p.identity, "retained", normalization="Normal", support="R"
            )
            for p in components
        ),
    )
    with np.errstate(over="ignore"):
        bank = evaluate_importance_nodes(
            lambda x: norm.logpdf(x[:, 0]),
            components,
            initial.weights,
            np.array([[1.0], [2.0]]),
            defensive_component="defense",
            unit_id="u",
            parameter_id="p",
            attempt_id="a",
            draw_identity="d",
            target_identity="normal",
            proposal_identity=initial.identity,
            sampling_scheme="deterministic",
            replicate_identity="r",
            directory=tmp_path / "bank",
        )

    def native(fun: object, x0: Points, **_kwargs: object) -> OptimizeResult:
        function = cast("Callable[[Points], float]", fun)
        return OptimizeResult(
            x=x0,
            fun=function(x0),
            success=True,
            status=0,
            message="finite objective",
            nit=1,
            nfev=1,
        )

    monkeypatch.setattr("op_infer.proposal_geometry.optimize.minimize", native)
    for method in ("analytic", "finite_difference"):
        with np.errstate(over="ignore"):
            result = fit_mixture_geometry(
                initial,
                bank,
                locations=np.array([[0.0]]),
                scales=np.array([[1e-200]]),
                location_bounds=np.array([[[-1.0, 1.0]]]),
                scale_bounds=np.array([[[1e-201, 1e-199]]]),
                objective="cross_entropy",
                development_identity="d",
                fitting_identity="f",
                receipt_identity="r",
                directory=tmp_path / method,
                derivative_method=method,
            )
        if method == "analytic":
            assert result.status == "failed"
            history = json.loads((tmp_path / method / "calls.jsonl").read_text())
            assert history["objective"] is not None
            assert history["gradient_error"] is not None
        else:
            assert result.status == "fitted"
