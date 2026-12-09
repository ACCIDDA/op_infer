"""Compare raw unit importance estimates with analytic and quadrature references.

Run with the diagnostics extra. Proposal construction uses analytic Gaussian
conditioning, never evaluation draws. A one-mode Gaussian can miss half the
integral while reporting high raw ESS; a defensive mixture has wider support.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import multivariate_normal, norm, t

from op_infer.adapters.arviz import importance_pareto_k
from op_infer.integration import ImportanceProposal, integrate_unit_importance
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    type Points = NDArray[np.float64]


def case(count: int) -> tuple[Callable[[Points], Points], float, float, float]:
    """Return the original latent target and independent Gaussian marginal/moments.

    The latent prior is 0.5*N(-2,0.5²)+0.5*N(2,0.5²), and observations are
    conditionally independent N(z,2²). The symmetric fixed dataset leaves two
    separated posterior components. Integration is over the whole real line.
    """
    observed = np.resize(np.asarray([-0.2, 0.2]), count)

    def target(points: Points) -> Points:
        z = points[:, 0]
        prior = logsumexp(
            np.stack((norm.logpdf(z, -2, 0.5), norm.logpdf(z, 2, 0.5))), axis=0
        ) - np.log(2)
        return np.asarray(
            prior + np.sum(norm.logpdf(observed[None, :], z[:, None], 2), axis=1)
        )

    covariance = 4 * np.eye(count) + 0.25 * np.ones((count, count))
    marginal = float(
        logsumexp(
            [
                multivariate_normal.logpdf(
                    observed, mean=np.full(count, -2.0), cov=covariance
                ),
                multivariate_normal.logpdf(
                    observed, mean=np.full(count, 2.0), cov=covariance
                ),
            ]
        )
        - np.log(2)
    )
    conditional_variance = 1 / (4 + count / 4)
    positive_mean = conditional_variance * (8 + observed.sum() / 4)
    return target, marginal, float(positive_mean), float(np.sqrt(conditional_variance))


def proposals(mean: float, sd: float) -> tuple[ImportanceProposal, ImportanceProposal]:
    """Construct fixed proposal laws independently of every evaluation stream."""

    def sample_normal(rng: np.random.Generator, count: int) -> Points:
        return rng.normal(mean, sd, (count, 1))

    def normal_density(points: Points) -> Points:
        return np.asarray(norm.logpdf(points[:, 0], mean, sd))

    def sample_defensive(rng: np.random.Generator, count: int) -> Points:
        return np.asarray(2.5 * rng.standard_t(4, (count, 1)))

    def defensive_density(points: Points) -> Points:
        return np.asarray(t.logpdf(points[:, 0], df=4, loc=0, scale=2.5))

    return (
        ImportanceProposal(
            f"positive-normal-{mean:.17g}-{sd:.17g}",
            sample_normal,
            normal_density,
            mode_identity="analytic-positive-component",
        ),
        ImportanceProposal(
            "global-student-t-df4-scale2.5", sample_defensive, defensive_density
        ),
    )


def run_example(  # noqa: C901, PLR0912, PLR0915 -- explicit bounded reference/attempt ledger
    directory: Path, *, repeats: int = 20
) -> dict[str, Any]:
    """Retain all attempts and raw frozen nodes; never infer adequacy from ESS."""
    if type(repeats) is not int or repeats < 1:
        msg = "repeats must be a positive integer"
        raise ValueError(msg)
    if directory.exists():
        msg = "Use a new output directory; retain previous integration evidence"
        raise ValueError(msg)
    directory.mkdir(parents=True)
    importlib.import_module("arviz_stats.base")
    source = ArtifactReference.from_bytes(
        Path(__file__).read_bytes(), kind="unit-control-source-v1"
    )
    runtime_sources = {}
    for name in ("op_infer.integration", "op_infer.rng", "op_infer.adapters.arviz"):
        location = importlib.import_module(name).__file__
        if location is None:
            msg = f"Missing runtime source for {name}"
            raise RuntimeError(msg)
        runtime_sources[name] = ArtifactReference.from_bytes(
            Path(location).read_bytes(), kind="python-source-v1"
        ).model_dump(mode="json")
    manifest = {
        "runtime_sources": runtime_sources,
        "source": source.model_dump(mode="json"),
        "repeats": repeats,
        "budgets": [200, 4000],
        "versions": {
            name: version(name)
            for name in ("op-infer", "numpy", "scipy", "arviz-stats")
        },
        "domain": "R; latent prior included exactly once; identity coordinates",
        "construction": "analytic conditioning; no evaluation draws or pilot fitting",
        "adequacy": "not assessed; raw estimates and diagnostics only",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    references = []
    for unit, count in (("sparse", 1), ("dense", 12)):
        start = time.perf_counter()
        target, exact, mean, sd = case(count)
        normal, defensive = proposals(mean, sd)
        construction_seconds = time.perf_counter() - start
        shift = float(target(np.asarray([[mean]]))[0])
        start = time.perf_counter()

        def integrand(
            z: float, target: Callable[[Points], Points] = target, shift: float = shift
        ) -> float:
            return float(np.exp(target(np.asarray([[z]]))[0] - shift))

        q1, error1 = quad(integrand, -np.inf, np.inf, epsabs=1e-10, epsrel=1e-10)
        q2, error2 = quad(integrand, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12)
        quadrature = float(np.log(q2) + shift)
        references.append(
            {
                "unit": unit,
                "analytic_log_integral": exact,
                "quadrature_log_integral": quadrature,
                "quadrature_absolute_error_estimate": error2,
                "quadrature_refinement_log_difference": abs(np.log(q2) - np.log(q1)),
                "coarse_quadrature_absolute_error_estimate": error1,
                "construction_seconds": construction_seconds,
                "reference_seconds": time.perf_counter() - start,
            }
        )
        if abs(quadrature - exact) > 1e-9:
            msg = "Independent marginal and original latent quadrature disagree"
            raise RuntimeError(msg)
        (directory / "references.json").write_text(json.dumps(references, indent=2))
        for label, components, weights in (
            ("one-mode", (normal,), (1.0,)),
            ("defensive", (normal, defensive), (0.8, 0.2)),
        ):
            for budget in (200, 4000):
                for replicate in range(repeats):
                    key = RandomKey(
                        seed=2026,
                        stream=f"integration.{unit}.{label}.{budget}",
                        index=replicate,
                    )
                    identity = f"{unit}-{label}-{budget}-{replicate}"
                    plan = {
                        "attempt": identity,
                        "key": key.model_dump(mode="json"),
                        "budget": budget,
                        "components": [p.identity for p in components],
                        "weights": weights,
                        "reference": exact,
                    }
                    (directory / f"{identity}.plan.json").write_text(
                        json.dumps(plan, indent=2)
                    )
                    nodes: list[Points] = []

                    def capture(
                        points: Points,
                        nodes: list[Points] = nodes,
                        target: Callable[[Points], Points] = target,
                    ) -> Points:
                        nodes.append(points.copy())
                        return target(points)

                    start = time.perf_counter()
                    result = integrate_unit_importance(
                        capture,
                        components,
                        weights,
                        defensive_component=components[-1].identity,
                        dimension=1,
                        draw_count=budget,
                        rng=key.numpy_generator(),
                        unit_id=unit,
                        parameter_id="fixed-synthetic-unit-model",
                        attempt_id=identity,
                        draw_identity=key.model_dump_json(),
                        target_identity=f"{source.digest}:{unit}",
                        proposal_identity=f"{source.digest}:{unit}:{label}",
                    )
                    integration_seconds = time.perf_counter() - start
                    row = {
                        **asdict(result),
                        "reference": exact,
                        "log_integral_error": None
                        if result.log_estimate is None
                        else result.log_estimate - exact,
                        "integration_seconds": integration_seconds,
                    }
                    receipt = directory / f"{identity}.result.json"
                    receipt.write_text(json.dumps(row, indent=2, allow_nan=False))
                    if nodes:
                        np.savez(directory / f"{identity}.npz", nodes=nodes[0])
                    if nodes and result.status == "estimated":
                        start = time.perf_counter()
                        try:
                            points = nodes[0]
                            logq = logsumexp(
                                np.stack(
                                    [
                                        np.log(w) + p.logpdf(points)
                                        for w, p in zip(
                                            weights, components, strict=True
                                        )
                                    ]
                                ),
                                axis=0,
                            )
                            logw = target(points) - logq
                            if not (
                                np.all(np.isfinite(logw) | np.isneginf(logw))
                                and np.any(np.isfinite(logw))
                            ):
                                msg = "Invalid diagnostic weight normalization"
                                raise ValueError(msg)  # noqa: TRY301 -- retain refusal in diagnostic record
                            shifted = np.exp(logw - np.max(logw))
                            normalized = shifted / shifted.sum()
                            np.savez(
                                directory / f"{identity}.npz",
                                nodes=points,
                                raw_log_weights=logw,
                            )
                            row["max_normalized_weight"] = float(normalized.max())
                            k = importance_pareto_k(logw)
                            row.update(
                                {
                                    "pareto_k": k if np.isfinite(k) else None,
                                    "pareto_k_status": "finite"
                                    if np.isfinite(k)
                                    else "undefined",
                                }
                            )
                        except Exception as error:  # noqa: BLE001 -- retained fault, failing CLI after complete bank
                            row.update(
                                {
                                    "pareto_k": None,
                                    "pareto_k_status": "failed",
                                    "diagnostic_error": (
                                        f"{type(error).__name__}: {error}"
                                    ),
                                }
                            )
                        row["diagnostic_seconds"] = time.perf_counter() - start
                    receipt.write_text(json.dumps(row, indent=2, allow_nan=False))
                    rows.append(row)
        print(f"Completed {unit} unit: {2 * 2 * repeats} retained attempts", flush=True)  # noqa: T201
    report = {
        "planned": 2 * 2 * 2 * repeats,
        "recorded": len(rows),
        "failed_or_unreadable": sum(r["status"] != "estimated" for r in rows),
        "diagnostic_failures": sum(r.get("pareto_k_status") == "failed" for r in rows),
        "scope": (
            "raw importance integration, not an adequacy gate "
            "or Laplace/mode-search qualification"
        ),
    }
    (directory / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    """Write the fixed synthetic qualification bank and raw diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = run_example(args.directory)
    print(json.dumps(report))  # noqa: T201
    if report["failed_or_unreadable"] or report["diagnostic_failures"]:
        msg = "Integration or diagnostic failures retained in the completed ledger"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
