"""Retain bounded Laplace searches and independent sparse/dense mixture controls."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.adapters.arviz import importance_pareto_k
from op_infer.integration import integrate_unit_importance
from op_infer.laplace import fit_laplace_proposal
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from op_infer.integration import ImportanceProposal

    type Points = NDArray[np.float64]


def derivatives(
    count: int,
) -> tuple[Callable[[Points], Points], Callable[[Points], Points]]:
    """Differentiate the declared mixture prior and N(z,2²) measurement target."""
    observed = np.resize(np.asarray([-0.2, 0.2]), count)

    def gradient(x: Points) -> Points:
        z = float(x[0])
        logp = norm.logpdf(z, [-2.0, 2.0], 0.5)
        weights = np.exp(logp - logsumexp(logp))
        scores = -(z - np.asarray([-2.0, 2.0])) / 0.25
        return np.asarray([-(weights @ scores + (observed.sum() - count * z) / 4)])

    def hessian(x: Points) -> Points:
        z = float(x[0])
        logp = norm.logpdf(z, [-2.0, 2.0], 0.5)
        weights = np.exp(logp - logsumexp(logp))
        scores = -(z - np.asarray([-2.0, 2.0])) / 0.25
        curvature = weights @ (scores**2 - 4) - (weights @ scores) ** 2 - count / 4
        return np.asarray([[-curvature]])

    return gradient, hessian


def run(directory: Path, *, repeats: int = 20) -> dict[str, Any]:  # noqa: C901, PLR0912, PLR0915 -- explicit retained bank
    """Keep every planned search, integration result, raw node and diagnostic."""
    if type(repeats) is not int or repeats < 1:
        msg = "repeats must be positive"
        raise ValueError(msg)
    if directory.exists():
        msg = "Use a new directory; retain prior evidence"
        raise ValueError(msg)
    directory.mkdir(parents=True)
    helper = importlib.import_module(
        "examples.unit_integration" if __package__ else "unit_integration"
    )
    importlib.import_module("arviz_stats.base")
    source = ArtifactReference.from_bytes(
        Path(__file__).read_bytes(), kind="laplace-control-source-v1"
    )
    sources = {}
    for name in (
        "op_infer.laplace",
        "op_infer.integration",
        "op_infer.adapters.arviz",
        "op_infer.rng",
        helper.__name__,
    ):
        location = importlib.import_module(name).__file__
        if location is None:
            msg = "Runtime source location unavailable"
            raise RuntimeError(msg)
        sources[name] = ArtifactReference.from_bytes(
            Path(location).read_bytes(), kind="python-source-v1"
        ).model_dump(mode="json")
    manifest = {
        "source": source.model_dump(mode="json"),
        "runtime_sources": sources,
        "versions": {
            name: version(name)
            for name in ("op-infer", "numpy", "scipy", "arviz-stats")
        },
        "repeats": repeats,
        "planned_integrations": 8 * repeats,
        "search_starts": [-2.0, 2.0, 0.0],
        "selected_starts": [-2.0, 2.0],
        "unselected_zero_start": "prespecified diagnostic; failure never erased",
        "bounds": [-6.0, 6.0],
        "integration_domain": "R; identity coordinates; prior included once",
        "budgets": [256, 4096],
        "construction": "fixed before evaluation nodes",
        "adequacy": "not certified; raw estimates/ESS/PSIS are diagnostic only",
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows: list[dict[str, Any]] = []
    searches: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    for unit, count in (("sparse", 1), ("dense", 12)):
        target, exact, component_mean, component_sd = helper.case(count)
        target = cast("Callable[[Points], Points]", target)
        gradient, hessian = derivatives(count)
        target_contract = json.dumps(
            {
                "source": source.model_dump(mode="json"),
                "runtime_sources": sources,
                "versions": manifest["versions"],
                "unit": unit,
                "count": count,
                "domain": "R; identity coordinates; mixture prior included once",
                "observations": np.resize(np.asarray([-0.2, 0.2]), count).tolist(),
            },
            sort_keys=True,
        ).encode()
        (directory / f"{unit}.target.json").write_bytes(target_contract)
        target_identity = ArtifactReference.from_bytes(
            target_contract, kind="unit-target-contract-v1"
        ).digest

        def objective(x: Points, target: Callable[[Points], Points] = target) -> float:
            return -float(target(x[None, :])[0])

        fitted = []
        for index, start in enumerate((-2.0, 2.0, 0.0)):
            result = fit_laplace_proposal(
                objective,
                gradient,
                hessian,
                start=(start,),
                bounds=((-6.0, 6.0),),
                target_identity=target_identity,
                coordinate_identity="z:R:identity:prior-included-once",
                derivative_identity=f"{target_identity}:analytic-gradient-hessian",
                attempt_id=f"{unit}-start-{index}",
                directory=directory / f"{unit}-search-{index}",
            )
            fitted.append(result)
            searches.append(
                {
                    "unit": unit,
                    "start": start,
                    "selected": index < 2,
                    **asdict(result.record),
                }
            )
            (directory / "searches.json").write_text(
                json.dumps(searches, indent=2, allow_nan=False)
            )
        search_identity = ArtifactReference.from_bytes(
            json.dumps(searches, sort_keys=True).encode(),
            kind="retained-search-history-v1",
        ).digest
        negative, positive = fitted[0].proposal, fitted[1].proposal
        _, defensive = helper.proposals(component_mean, component_sd)
        selected_ok = negative is not None and positive is not None
        shift = float(target(np.asarray([[component_mean]]))[0])

        def integrand(
            z: float, target: Callable[[Points], Points] = target, shift: float = shift
        ) -> float:
            return float(np.exp(target(np.asarray([[z]]))[0] - shift))

        coarse, coarse_error = quad(
            integrand, -np.inf, np.inf, epsabs=1e-10, epsrel=1e-10
        )
        refined, refined_error = quad(
            integrand, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12
        )
        np.savez(
            directory / f"{unit}.reference.npz",
            analytic=exact,
            coarse=coarse,
            refined=refined,
            shift=shift,
            coarse_error=coarse_error,
            refined_error=refined_error,
        )
        quadrature = (
            float(np.log(refined) + shift)
            if refined > 0 and np.isfinite(refined)
            else None
        )
        analytic = float(exact) if np.isfinite(exact) else None
        refinement = (
            float(np.log(refined / coarse))
            if coarse > 0
            and refined > 0
            and np.isfinite(coarse)
            and np.isfinite(refined)
            else None
        )
        references.append(
            {
                "unit": unit,
                "analytic_log_integral": analytic,
                "quadrature_log_integral": quadrature,
                "quadrature_refinement": refinement,
                "normalized_quad_error": float(refined_error)
                if np.isfinite(refined_error)
                else None,
                "coarse_error": float(coarse_error)
                if np.isfinite(coarse_error)
                else None,
            }
        )
        (directory / "references.json").write_text(
            json.dumps(references, indent=2, allow_nan=False)
        )
        if (
            analytic is None
            or quadrature is None
            or not np.isfinite(quadrature)
            or abs(analytic - quadrature) > 1e-9
        ):
            msg = "Independent reference disagreement; raw reference evidence retained"
            raise RuntimeError(msg)
        for scheme in ("one-local-defensive", "two-local-defensive"):
            components: tuple[ImportanceProposal, ...] = (defensive,)
            weights: tuple[float, ...] = (1.0,)
            if negative is not None and positive is not None:
                components = (
                    (positive, defensive)
                    if scheme == "one-local-defensive"
                    else (negative, positive, defensive)
                )
                weights = (
                    (0.9, 0.1) if scheme == "one-local-defensive" else (0.45, 0.45, 0.1)
                )
            for budget in (256, 4096):
                for repeat in range(repeats):
                    attempt = f"{unit}-{scheme}-{budget}-{repeat}"
                    key = RandomKey(
                        seed=426,
                        stream=f"laplace.{unit}.{scheme}.{budget}",
                        index=repeat,
                    )
                    (directory / f"{attempt}.plan.json").write_text(
                        json.dumps(
                            {
                                "attempt": attempt,
                                "key": key.model_dump(mode="json"),
                                "components": [p.identity for p in components],
                                "weights": weights,
                                "search_history": search_identity,
                                "budget": budget,
                            },
                            indent=2,
                        )
                    )
                    nodes_path = directory / f"{attempt}.nodes.npy"

                    def capture(
                        points: Points,
                        path: Path = nodes_path,
                        target: Callable[[Points], Points] = target,
                    ) -> Points:
                        np.save(path, points)
                        return target(points)

                    estimate = integrate_unit_importance(
                        capture,
                        components,
                        weights,
                        defensive_component=defensive.identity,
                        dimension=1,
                        draw_count=budget,
                        rng=key.numpy_generator(),
                        unit_id=unit,
                        parameter_id="fixed-synthetic-mixture-model",
                        attempt_id=attempt,
                        draw_identity=key.model_dump_json(),
                        target_identity=target_identity,
                        proposal_identity=f"{source.digest}:{unit}:{scheme}",
                        mode_search_identity=search_identity,
                        mode_search_status="succeeded" if selected_ok else "failed",
                    )
                    row: dict[str, Any] = {
                        **asdict(estimate),
                        "scheme": scheme,
                        "reference": exact,
                        "log_error": None
                        if estimate.log_estimate is None
                        else estimate.log_estimate - exact,
                        "diagnostic_status": "not_run",
                    }
                    receipt = directory / f"{attempt}.result.json"
                    receipt.write_text(json.dumps(row, indent=2, allow_nan=False))
                    if estimate.status == "estimated":
                        try:
                            points = np.load(nodes_path)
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
                            np.savez(
                                directory / f"{attempt}.weights.npz",
                                nodes=points,
                                raw_log_weights=logw,
                            )
                            k = importance_pareto_k(logw)
                            row.update(
                                diagnostic_status="finite"
                                if np.isfinite(k)
                                else "undefined",
                                pareto_k=k if np.isfinite(k) else None,
                            )
                        except Exception as error:  # noqa: BLE001 -- retain fault and fail CLI after completed bank
                            row.update(
                                diagnostic_status="failed",
                                diagnostic_error=f"{type(error).__name__}: {error}",
                            )
                        receipt.write_text(json.dumps(row, indent=2, allow_nan=False))
                    rows.append(row)
                    (directory / "attempts.json").write_text(
                        json.dumps(rows, indent=2, allow_nan=False)
                    )
    summary = {
        "planned": 8 * repeats,
        "completed": len(rows),
        "searches": len(searches),
        "failed_searches": sum(r["status"] == "failed" for r in searches),
        "failed_integrations": sum(r["status"] != "estimated" for r in rows),
        "undefined_diagnostics": sum(
            r["diagnostic_status"] == "undefined" for r in rows
        ),
        "failed_diagnostics": sum(r["diagnostic_status"] == "failed" for r in rows),
        "adequacy": "not certified",
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summary = run(parser.parse_args().directory)
    print(json.dumps(summary))  # noqa: T201
    if summary["failed_integrations"] or summary["failed_diagnostics"]:
        msg = "Qualification bank has failed stages; all completed artifacts retained"
        raise RuntimeError(msg)
