"""Compare development-only fitting policies on complete fresh evaluation banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from op_infer.integration import ImportanceProposal, evaluate_importance_nodes
from op_infer.mixtures import (
    ConstructionRecord,
    FrozenImportanceMixture,
    fit_defensive_mixture,
)
from op_infer.proposal_geometry import fit_mixture_geometry

if TYPE_CHECKING:
    from collections.abc import Callable

    from op_infer.integration import Points

SCENARIOS = ("normal", "unequal", "missed", "heavy_tail")
POLICIES = ("fixed", "weights", "geometry_ce", "geometry_second_moment")


@dataclass
class _EvaluationAttempt:
    replicate: int
    status: str = "planned"
    elapsed_seconds: float | None = None


@dataclass
class _PolicyAttempt:
    scenario: str
    policy: str
    evaluations: list[_EvaluationAttempt]
    status: str = "planned"
    construction_seconds: float | None = None


@dataclass
class _DevelopmentAttempt:
    scenario: str
    status: str = "planned"
    setup_seconds: float | None = None
    development_seconds: float | None = None


def _normal(mean: float, scale: float, identity: str) -> ImportanceProposal:
    law = stats.norm(mean, scale)
    return ImportanceProposal(
        identity,
        lambda rng, n: np.asarray(law.rvs(size=(n, 1), random_state=rng)),
        lambda x: np.asarray(law.logpdf(x[:, 0])),
    )


def _target_for(name: str) -> Callable[[Points], Points]:
    return lambda points: target(name, points)


def target(name: str, x: Points) -> Points:
    """Evaluate each full-space normalized manufactured target."""
    if name == "normal":
        return np.asarray(stats.norm.logpdf(x[:, 0], 1.5, 0.6))
    if name == "heavy_tail":
        return np.asarray(stats.cauchy.logpdf(x[:, 0]))
    means, widths, masses = (
        ((-3.0, 3.0), (0.5, 1.0), (0.3, 0.7))
        if name == "unequal"
        else ((-2.0, 5.0), (0.5, 0.12), (0.9, 0.1))
    )
    return np.asarray(
        logsumexp(
            [
                np.log(w) + stats.norm.logpdf(x[:, 0], m, s)
                for m, s, w in zip(means, widths, masses, strict=True)
            ],
            axis=0,
        )
    )


def initial_mixture(
    name: str,
) -> tuple[FrozenImportanceMixture, Points, Points, Points]:
    """Declare finite initial geometry, bounds, normalized defense and floors."""
    means = (
        np.asarray([[-2.0], [2.0]])
        if name == "unequal"
        else np.asarray([[-2.0 if name == "missed" else 0.0]])
    )
    widths = np.full_like(
        means, 1.2 if name == "unequal" else 0.7 if name == "missed" else 2.0
    )
    box = np.tile(np.array([[[-6.0, 6.0]]]), (len(means), 1, 1))
    if name == "missed":
        box[..., 1] = 0.0
    proposals = [
        _normal(float(mean), float(width), f"{name}-initial-{index}")
        for index, (mean, width) in enumerate(
            zip(means[:, 0], widths[:, 0], strict=True)
        )
    ]
    proposals.append(_normal(0, 4, f"{name}-defense"))
    defense = 0.015625 if name == "missed" else 0.25
    floors = (*(0.0009765625 for _ in means), 0.0078125 if name == "missed" else 0.0625)
    weights = (*(float((1 - defense) / len(means)) for _ in means), defense)
    history = tuple(
        ConstructionRecord(
            p.identity,
            p.identity,
            "retained",
            normalization="native normalized Gaussian",
            support="R",
        )
        for p in proposals
    )
    return (
        FrozenImportanceMixture(
            tuple(proposals), weights, floors, proposals[-1].identity, 1, "dx", history
        ),
        means,
        widths,
        box,
    )


def draw(
    mixture: FrozenImportanceMixture, rng: np.random.Generator, count: int
) -> Points:
    """Use native categorical and component draws in original row order."""
    labels = rng.choice(len(mixture.components), count, p=mixture.weights)
    nodes = np.empty((count, mixture.dimension))
    for index, component in enumerate(mixture.components):
        selected = labels == index
        nodes[selected] = component.sample(rng, int(selected.sum()))
    return nodes


def run_example(  # noqa: C901, PLR0912, PLR0915 -- complete retained campaign
    directory: Path,
    *,
    derivative_method: Literal["analytic", "finite_difference"] = "analytic",
) -> None:
    """Freeze all policies/banks before callbacks; retain refusals and faults.

    Raises:
        FileExistsError: Evidence directory is not fresh.
        Exception: Programming faults propagate after preserving remaining plans.
    """
    campaign_started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__)
    constructor = source.parents[1] / "src/op_infer/proposal_geometry.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    ledger = [
        _PolicyAttempt(name, policy, [_EvaluationAttempt(r) for r in range(4)])
        for name in SCENARIOS
        for policy in POLICIES
    ]
    development_ledger = [_DevelopmentAttempt(name) for name in SCENARIOS]
    plan = {
        "source_sha256": source_hash,
        "geometry_sha256": hashlib.sha256(constructor.read_bytes()).hexdigest(),
        "runtime": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "op-infer")},
        },
        "source_modules": {
            name: hashlib.sha256((constructor.parent / name).read_bytes()).hexdigest()
            for name in ("proposal_geometry.py", "mixtures.py", "integration.py")
        },
        "scenarios": SCENARIOS,
        "policies": POLICIES,
        "development_draws": 1000,
        "evaluation_draws": 2048,
        "evaluation_replicates": 4,
        "planned_evaluation_banks": 64,
        "maxiter": 100,
        "derivative_method": derivative_method,
        "max_geometry_objective_calls": 800,
        "streams": "independent scenario/development/evaluation/policy/replicate",
        "stopping": "fixed work; no empirical MCSE stopping",
        "all_integrals": 1.0,
        "comparison": (
            "equal final evaluation counts; fitting costs differ; "
            "not a matched-total-cost ranking"
        ),
    }

    def save(name: str, value: object) -> None:
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False))

    save("plan.json", plan)
    save("attempts.json", [asdict(row) for row in ledger])
    (directory / "source.py").write_bytes(source.read_bytes())
    (directory / "geometry-source.py").write_bytes(constructor.read_bytes())
    for name in ("mixtures.py", "integration.py"):
        (directory / name).write_bytes((constructor.parent / name).read_bytes())
    save("development-attempts.json", [asdict(row) for row in development_ledger])
    records: list[dict[str, object]] = []
    current: _PolicyAttempt | None = None
    current_development: _DevelopmentAttempt | None = None
    construction_started: float | None = None
    evaluation_started: float | None = None
    estimated_total = 0
    try:
        for scenario_id, name in enumerate(SCENARIOS):
            current = None
            current_development = development_ledger[scenario_id]
            current_development.status = "running"
            save(
                "development-attempts.json", [asdict(row) for row in development_ledger]
            )
            stage_start = perf_counter()
            initial, means, widths, box = initial_mixture(name)
            root = directory / name
            root.mkdir()
            rng = np.random.default_rng(
                np.random.SeedSequence([20261210, scenario_id, 0])
            )
            current_development.setup_seconds = perf_counter() - stage_start
            stage_start = perf_counter()
            development = evaluate_importance_nodes(
                _target_for(name),
                initial.components,
                initial.weights,
                draw(initial, rng, 1000),
                defensive_component=initial.defensive_component,
                unit_id=name,
                parameter_id="known",
                attempt_id="development",
                draw_identity=f"{name}-development",
                target_identity=f"analytic-{name}",
                proposal_identity=initial.identity,
                sampling_scheme="iid",
                replicate_identity=f"{name}-development",
                directory=root / "development",
            )
            current_development.development_seconds = perf_counter() - stage_start
            current_development.status = development.summary.status
            save(
                "development-attempts.json", [asdict(row) for row in development_ledger]
            )
            for policy_id, policy in enumerate(POLICIES):
                current = ledger[scenario_id * len(POLICIES) + policy_id]
                current.status = "constructing"
                save("attempts.json", [asdict(row) for row in ledger])
                construction_started = perf_counter()
                mixture: FrozenImportanceMixture | None = initial
                fit_status = "fixed"
                fit_calls = 0
                if policy == "weights":
                    fitted = fit_defensive_mixture(
                        initial,
                        development,
                        development_identity=f"{name}-development",
                        fitting_identity=f"{name}-weights",
                        receipt_identity=f"{name}-receipt",
                        directory=root / policy,
                        maxiter=100,
                    )
                    mixture, fit_status = fitted.mixture, fitted.status
                    fit_calls = fitted.evaluations or 0
                elif policy != "fixed":
                    objective: Literal["cross_entropy", "log_second_moment"] = (
                        "cross_entropy"
                        if policy == "geometry_ce"
                        else "log_second_moment"
                    )
                    geometry = fit_mixture_geometry(
                        initial,
                        development,
                        locations=means,
                        scales=widths,
                        location_bounds=box,
                        scale_bounds=np.tile(
                            np.array([[[0.15, 4.0]]]), (len(means), 1, 1)
                        ),
                        objective=objective,
                        development_identity=f"{name}-development",
                        fitting_identity=f"{name}-{policy}",
                        receipt_identity=f"{name}-receipt",
                        directory=root / policy,
                        maxiter=100,
                        max_evaluations=800,
                        derivative_method=derivative_method,
                    )
                    mixture, fit_status = geometry.mixture, geometry.status
                    fit_calls = geometry.objective_calls
                construction_seconds = perf_counter() - construction_started
                construction_started = None
                current.status = fit_status
                current.construction_seconds = construction_seconds
                estimates: list[float | None] = []
                evaluation_seconds = 0.0
                for replicate in range(4):
                    entry = current.evaluations[replicate]
                    if mixture is None:
                        entry.status = "blocked_by_failed_construction"
                        estimates.append(None)
                        save("attempts.json", [asdict(row) for row in ledger])
                        continue
                    entry.status = "running"
                    save("attempts.json", [asdict(row) for row in ledger])
                    evaluation_started = perf_counter()
                    rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [20261210, scenario_id, 1, policy_id, replicate]
                        )
                    )
                    evaluated = evaluate_importance_nodes(
                        _target_for(name),
                        mixture.components,
                        mixture.weights,
                        draw(mixture, rng, 2048),
                        defensive_component=mixture.defensive_component,
                        unit_id=name,
                        parameter_id="known",
                        attempt_id=f"{policy}-{replicate}",
                        draw_identity=f"{name}-{policy}-{replicate}",
                        target_identity=f"analytic-{name}",
                        proposal_identity=mixture.identity,
                        sampling_scheme="iid",
                        replicate_identity=f"{name}-{policy}-{replicate}",
                        directory=root / f"{policy}-evaluation-{replicate}",
                    )
                    entry.elapsed_seconds = perf_counter() - evaluation_started
                    evaluation_started = None
                    evaluation_seconds += entry.elapsed_seconds
                    entry.status = evaluated.summary.status
                    estimate = (
                        float(np.exp(evaluated.summary.log_estimate))
                        if evaluated.summary.log_estimate is not None
                        else None
                    )
                    estimates.append(estimate)
                    save("attempts.json", [asdict(row) for row in ledger])
                estimated_total += sum(v is not None for v in estimates)
                records.append(
                    {
                        "scenario": name,
                        "policy": policy,
                        "fit_status": fit_status,
                        "fit_objective_calls": fit_calls,
                        "construction_seconds": construction_seconds,
                        "evaluation_seconds": evaluation_seconds,
                        "estimates": estimates,
                        "planned_evaluations": 4,
                        "estimated_evaluations": sum(v is not None for v in estimates),
                        "known_mode_control_passed": name != "missed",
                        "finite_second_moment_control_passed": name != "heavy_tail",
                        "application_adequacy_admitted": False,
                        "frozen_mixture": mixture.metadata() if mixture else None,
                    }
                )
                save("report.json", records)
        save(
            "result.json",
            {
                "status": "completed" if estimated_total == 64 else "failed",
                "planned_policies": 16,
                "planned_evaluation_banks": 64,
                "estimated_evaluations": estimated_total,
                "campaign_seconds": perf_counter() - campaign_started,
                "cost_scope": (
                    "all setup/development/fitting/evaluation/persistence "
                    "before this receipt; imports excluded"
                ),
                "shared_development_costs": [asdict(row) for row in development_ledger],
            },
        )
    except Exception as error:
        if current is not None:
            if construction_started is not None:
                current.construction_seconds = perf_counter() - construction_started
            current.status = "fault"
            for entry in current.evaluations:
                if entry.status == "running":
                    if evaluation_started is not None:
                        entry.elapsed_seconds = perf_counter() - evaluation_started
                    entry.status = "fault"
        if current_development is not None and current_development.status == "running":
            if current_development.setup_seconds is None:
                current_development.setup_seconds = perf_counter() - stage_start
            else:
                current_development.development_seconds = perf_counter() - stage_start
            current_development.status = "fault"
        save("development-attempts.json", [asdict(row) for row in development_ledger])
        save("attempts.json", [asdict(row) for row in ledger])
        save("fault.json", {"type": type(error).__name__, "reason": str(error)})
        raise
    if estimated_total != 64:
        msg = "Failed complete planned qualification; retain every attempted bank"
        raise RuntimeError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--derivative-method",
        choices=("analytic", "finite_difference"),
        default="analytic",
    )
    args = parser.parse_args()
    run_example(args.directory, derivative_method=args.derivative_method)
