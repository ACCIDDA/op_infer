"""Retain bounded multimode construction and independent integral controls.

Run with a fresh output directory. These manufactured known-mode controls have
analytic integral one. Finding every declared mode here does not certify global
coverage for an unknown target. The missing-mode panels always remain unqualified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, t

import op_infer.laplace as laplace_module
from op_infer.integration import ImportanceProposal, evaluate_importance_nodes
from op_infer.laplace import MultistartLaplace, fit_laplace_multistart
from op_infer.mixtures import ConstructionRecord, FrozenImportanceMixture

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def geometry(
    x: NDArray[np.float64],
    means: NDArray[np.float64],
    scales: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Exact mixture score and Hessian, independent of optimizer curvature."""
    terms = np.log(weights) + norm.logpdf(x[0], means, scales)
    logp = float(logsumexp(terms))
    responsibility = np.exp(terms - logp)
    scores = -(x[0] - means) / scales**2
    score = float(responsibility @ scores)
    hessian = float(responsibility @ (1 / scales**2 - scores**2) + score**2)
    return -logp, np.array([-score]), np.array([[hessian]])


@dataclass(frozen=True)
class PanelPlan:
    """One immutable manufactured control and its complete declared starts."""

    scenario: str
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    complete: bool
    starts: tuple[tuple[float, ...], ...]

    @property
    def name(self) -> str:
        """Return a stable panel identity."""
        return self.scenario + ("-complete" if self.complete else "-missed")


@dataclass
class PanelProgress:
    """Mutable attempt state, serialized before/after each expensive boundary."""

    name: str
    status: str
    construction_status: str
    banks: list[str]
    summaries: list[dict[str, object] | None]
    reason: str | None = None


def _save_progress(directory: Path, progress: list[PanelProgress]) -> None:
    (directory / "attempts.json").write_text(
        json.dumps([asdict(row) for row in progress], indent=2, allow_nan=False)
    )


def run_example(directory: Path) -> None:
    """Freeze all starts/banks first; complete expected failures without retries."""
    directory.mkdir(parents=True, exist_ok=False)
    plans = tuple(
        PanelPlan(
            name,
            scales,
            weights,
            complete,
            ((-4.0,), (-3.9,), (1.0,), (5.0,))
            if complete
            else ((-4.0,), (-3.9,), (1.0,)),
        )
        for name, scales, weights in [
            ("separated", (0.4, 0.4, 0.4), (1 / 3, 1 / 3, 1 / 3)),
            ("unequal", (0.4, 0.4, 0.4), (0.3, 0.6, 0.1)),
            ("narrow", (0.4, 1.1, 0.15), (0.3, 0.6, 0.1)),
        ]
        for complete in [True, False]
    )
    plan = {
        "panels": [asdict(row) for row in plans],
        "means": [-4.0, 1.0, 5.0],
        "bounds": [[-8.0, 8.0]],
        "separation": 0.1,
        "evaluations_per_panel": 8,
        "draws_per_evaluation": 2048,
        "seeds": [
            [20261210, replicate, branch] for branch in [3, 7] for replicate in range(8)
        ],
        "stream_scope": (
            "independent banks within panels; CRN across scenarios; "
            "full/missed branches distinct"
        ),
        "refusal_control_starts": [[-7.0], [0.0], [-1.0], [1.0]],
        "defensive_weight": 0.001,
        "component_floor": 0.0001,
        "expected_panels": 6,
        "planned_evaluation_banks": 48,
    }
    (directory / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    progress = [
        PanelProgress(row.name, "planned", "planned", ["planned"] * 8, [None] * 8)
        for row in plans
    ]
    progress.append(PanelProgress("refusal-and-saddle", "planned", "planned", [], []))
    _save_progress(directory, progress)
    try:
        _execute(directory, plans, progress)
    except Exception as error:
        for row in progress:
            if row.status == "running":
                row.status = "fault"
                row.reason = f"{type(error).__name__}: {error}"
                row.banks = [
                    "fault" if status == "running" else status for status in row.banks
                ]
                if row.construction_status == "running":
                    row.construction_status = "fault"
        _save_progress(directory, progress)
        (directory / "fault.json").write_text(
            json.dumps({"type": type(error).__name__, "reason": str(error)}, indent=2)
        )
        raise
    complete = all(row.status == "completed" for row in progress)
    (directory / "result.json").write_text(
        json.dumps(
            {
                "status": "completed" if complete else "failed",
                "planned_evaluation_banks": 48,
                "estimated_banks": sum(
                    status == "estimated" for row in progress for status in row.banks
                ),
                "scope": "software controls; missed-mode panels unqualified",
            },
            indent=2,
        )
    )
    if not complete:
        msg = "Manufactured controls failed after complete planned attempt accounting"
        raise RuntimeError(msg)


def _execute(  # noqa: C901, PLR0915 -- complete retained case lifecycle
    directory: Path, plans: tuple[PanelPlan, ...], progress: list[PanelProgress]
) -> None:
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (directory / "source.py").write_bytes(Path(__file__).read_bytes())
    if laplace_module.__file__ is None:
        msg = "Native Laplace source is unavailable"
        raise RuntimeError(msg)
    (directory / "laplace-source.py").write_bytes(
        Path(laplace_module.__file__).read_bytes()
    )
    (directory / "source.json").write_text(
        json.dumps(
            {
                "script_sha256": source,
                "laplace_sha256": hashlib.sha256(
                    Path(laplace_module.__file__).read_bytes()
                ).hexdigest(),
                "python": sys.version,
                "versions": {
                    name: version(name) for name in ["op-infer", "numpy", "scipy"]
                },
                "scope": "manufactured controls; no application qualification",
            },
            indent=2,
        )
    )
    panels: list[dict[str, object]] = []
    for panel_index, planned in enumerate(plans):
        scenario = planned.scenario
        complete = planned.complete
        current = progress[panel_index]
        current.status = "running"
        current.construction_status = "running"
        _save_progress(directory, progress)
        means = np.array([-4.0, 1.0, 5.0])
        scales = np.array(planned.scales)
        weights = np.array(planned.weights)

        def target(
            points: NDArray[np.float64],
            means: NDArray[np.float64] = means,
            scales: NDArray[np.float64] = scales,
            weights: NDArray[np.float64] = weights,
        ) -> NDArray[np.float64]:
            return np.asarray(
                logsumexp(
                    np.log(weights)[:, None]
                    + norm.logpdf(
                        points[:, 0][None, :], means[:, None], scales[:, None]
                    ),
                    axis=0,
                )
            )

        derivative = partial(geometry, means=means, scales=scales, weights=weights)

        def objective(
            x: NDArray[np.float64],
            d: Callable[
                [NDArray[np.float64]],
                tuple[float, NDArray[np.float64], NDArray[np.float64]],
            ] = derivative,
        ) -> float:
            return d(x)[0]

        def gradient(
            x: NDArray[np.float64],
            d: Callable[
                [NDArray[np.float64]],
                tuple[float, NDArray[np.float64], NDArray[np.float64]],
            ] = derivative,
        ) -> NDArray[np.float64]:
            return d(x)[1]

        def hessian(
            x: NDArray[np.float64],
            d: Callable[
                [NDArray[np.float64]],
                tuple[float, NDArray[np.float64], NDArray[np.float64]],
            ] = derivative,
        ) -> NDArray[np.float64]:
            return d(x)[2]

        name = scenario + ("-complete" if complete else "-missed")
        root = directory / name
        root.mkdir()
        construction = fit_laplace_multistart(
            objective,
            gradient,
            hessian,
            starts=planned.starts,
            bounds=((-8.0, 8.0),),
            separation=0.1,
            target_identity="analytic-mixture:" + source + scenario,
            coordinate_identity="Lebesgue-dx",
            derivative_identity="analytic-mixture-score-hessian:" + source,
            attempt_id=name,
            directory=root / "construction",
        )
        current.construction_status = "completed"
        _save_progress(directory, progress)
        defensive = ImportanceProposal(
            "student-t3-scale3",
            lambda rng, n: np.asarray(
                t.rvs(df=3, size=n, random_state=rng) * 3
            ).reshape(n, 1),
            lambda x: np.asarray(t.logpdf(x[:, 0] / 3, df=3) - np.log(3)),
        )
        count = len(construction.components)
        if count == 0:
            current.status = "failed"
            current.reason = "No retained local component; final evaluation blocked"
            current.banks = ["blocked"] * 8
            _save_progress(directory, progress)
            panels.append(
                {"name": name, "construction_status": "failed", "estimates": [None] * 8}
            )
            (directory / "report.json").write_text(
                json.dumps(panels, indent=2, allow_nan=False)
            )
            continue
        frozen = FrozenImportanceMixture(
            (*construction.components, defensive),
            (*(float(0.999 / count) for _ in range(count)), 0.001),
            (*(0.0001 for _ in range(count)), 0.0001),
            defensive.identity,
            1,
            "Lebesgue-dx",
            (
                *construction.constructions,
                ConstructionRecord(
                    "defense",
                    defensive.identity,
                    "retained",
                    normalization="native scaled Student t, df3",
                    support="R",
                ),
            ),
        )
        (root / "frozen.json").write_text(json.dumps(frozen.metadata(), indent=2))
        estimates = []
        raw_nodes = []
        raw_targets = []
        raw_proposals = []
        for replicate in range(8):
            current.banks[replicate] = "running"
            _save_progress(directory, progress)
            rng = np.random.default_rng(
                np.random.SeedSequence([20261210, replicate, 3 if complete else 7])
            )
            nodes = _draw(frozen, rng, 2048)
            evaluation = evaluate_importance_nodes(
                target,
                frozen.components,
                frozen.weights,
                nodes,
                defensive_component=defensive.identity,
                unit_id="known-mixture",
                parameter_id="fixed",
                attempt_id=f"{name}:{replicate}",
                draw_identity=f"independent-evaluation:{complete}:{replicate}",
                target_identity="analytic-mixture:" + source + scenario,
                proposal_identity=frozen.identity,
                sampling_scheme="iid",
                replicate_identity=str(replicate),
                directory=root / f"evaluation-{replicate}",
                mode_search_identity=construction.plan_identity,
                mode_search_status="succeeded",
            )
            estimate = (
                None
                if evaluation.summary.log_estimate is None
                else float(np.exp(evaluation.summary.log_estimate))
            )
            estimates.append(estimate)
            current.banks[replicate] = evaluation.summary.status
            current.summaries[replicate] = asdict(evaluation.summary)
            _save_progress(directory, progress)
            # Retain every planned node; no finite-subset repair.
            if (
                evaluation.summary.status != "estimated"
                or evaluation.summary.draw_count != 2048
            ):
                continue
            if (
                evaluation.target_log_values is None
                or evaluation.mixture_log_density is None
            ):
                msg = "Successful evaluation is missing raw density stages"
                raise RuntimeError(msg)
            raw_nodes.append(evaluation.nodes[:, 0])
            raw_targets.append(evaluation.target_log_values)
            raw_proposals.append(evaluation.mixture_log_density)
        if any(status != "estimated" for status in current.banks):
            current.status = "failed"
            current.reason = "Expected evaluation failures retained; no nodes dropped"
            _save_progress(directory, progress)
            panels.append(
                {
                    "name": name,
                    "construction_status": "completed",
                    "estimates": estimates,
                }
            )
            (directory / "report.json").write_text(
                json.dumps(panels, indent=2, allow_nan=False)
            )
            continue
        matched = _matched_modes(root, construction, means)
        covered = sum(matched)
        current.status = "completed" if covered == (3 if complete else 2) else "failed"
        if current.status == "failed":
            current.reason = (
                "Known-component coverage control changed; no qualification"
            )
        _save_progress(directory, progress)
        grid = np.linspace(-7.0, 7.0, 1401)
        q = logsumexp(
            np.log(frozen.weights)[:, None]
            + np.stack([p.logpdf(grid[:, None]) for p in frozen.components]),
            axis=0,
        )
        local_means = []
        local_scales = []
        for index, record in enumerate(construction.constructions):
            if record.status == "retained":
                with np.load(
                    root / "construction" / str(index) / "geometry.npz"
                ) as raw:
                    local_means.append(float(raw["mode"][0]))
                    local_scales.append(float(1 / np.sqrt(raw["raw_hessian"][0, 0])))
        np.savez_compressed(
            root / "plot-inputs.npz",
            raw_nodes=np.stack(raw_nodes),
            raw_targets=np.stack(raw_targets),
            raw_proposals=np.stack(raw_proposals),
            local_means=np.array(local_means),
            local_scales=np.array(local_scales),
            proposal_weights=np.array(frozen.weights),
            grid=grid,
            target=np.exp(target(grid[:, None])),
            proposal=np.exp(q),
            estimates=np.array(estimates, dtype=float),
            means=means,
            scales=scales,
            weights=weights,
        )
        panels.append(
            {
                "name": name,
                "known_modes": 3,
                "matched_known_modes": matched,
                "matching_rule": "absolute distance < 0.2 to declared true centers",
                "retained_modes": covered,
                "planned_starts": len(construction.attempts),
                "statuses": [r.status for r in construction.constructions],
                "planned_evaluations": 8,
                "draws_per_evaluation": 2048,
                "analytic_integral": 1.0,
                "estimates": estimates,
                "known_mode_control_passed": all(matched),
                "application_adequacy_admitted": False,
                "construction_seconds": construction.total_elapsed_seconds,
                "attempts": [asdict(a.record) for a in construction.attempts],
            }
        )

        (directory / "report.json").write_text(
            json.dumps(panels, indent=2, allow_nan=False)
        )
    progress[-1].status = "running"
    progress[-1].construction_status = "running"
    _save_progress(directory, progress)
    _refusal_control(directory)
    progress[-1].status = "completed"
    progress[-1].construction_status = "completed"
    _save_progress(directory, progress)
    (directory / "report.json").write_text(
        json.dumps(panels, indent=2, allow_nan=False)
    )


def _draw(
    mixture: FrozenImportanceMixture, rng: np.random.Generator, count: int
) -> NDArray[np.float64]:
    """Sample full-space components without clipping, redrawing or dropping nodes."""
    labels = rng.choice(len(mixture.components), count, p=mixture.weights)
    nodes = np.empty((count, 1))
    for index, component in enumerate(mixture.components):
        selected = labels == index
        nodes[selected] = component.sample(rng, int(selected.sum()))
    return nodes


def _matched_modes(
    root: Path, construction: MultistartLaplace, means: NDArray[np.float64]
) -> list[bool]:
    """Compare actual retained modes with declared centers in manufactured cases."""
    retained_modes = []
    for index, record in enumerate(construction.constructions):
        if record.status == "retained":
            with np.load(root / "construction" / str(index) / "geometry.npz") as raw:
                retained_modes.append(float(raw["mode"][0]))
    return [any(abs(mode - truth) < 0.2 for mode in retained_modes) for truth in means]


def _refusal_control(directory: Path) -> None:
    """Keep an expected numerical refusal and a converged saddle in history."""

    def refused_objective(x: NDArray[np.float64]) -> float:
        if abs(x[0]) > 6:
            msg = "Manufactured numerical refusal"
            raise ValueError(msg)
        return float((x[0] ** 2 - 1) ** 2)

    refused = fit_laplace_multistart(
        refused_objective,
        lambda x: np.array([4 * x[0] * (x[0] ** 2 - 1)]),
        lambda x: np.array([[12 * x[0] ** 2 - 4]]),
        starts=((-7.0,), (0.0,), (-1.0,), (1.0,)),
        bounds=((-8.0, 8.0),),
        separation=0.1,
        target_identity="double-well-with-manufactured-refusal",
        coordinate_identity="Lebesgue-dx",
        derivative_identity="analytic-polynomial",
        attempt_id="refusal-and-saddle",
        directory=directory / "refusal-and-saddle",
    )
    if [record.status for record in refused.constructions] != [
        "failed",
        "failed",
        "retained",
        "retained",
    ]:
        msg = "Refusal/saddle controls changed; retain evidence"
        raise RuntimeError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run_example(parser.parse_args().directory)
