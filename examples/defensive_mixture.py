"""Compose retained native local fits, freeze weights, then evaluate a fresh bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

import op_infer.laplace as laplace_module
from op_infer.integration import (
    ImportanceEvaluation,
    ImportanceProposal,
    evaluate_importance_nodes,
)
from op_infer.laplace import fit_laplace_proposal
from op_infer.mixtures import (
    ConstructionRecord,
    FrozenImportanceMixture,
    fit_defensive_mixture,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def geometry(
    x: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Independent exact log-mixture derivatives inside the manufactured box."""
    means = np.array([-3.0, 3.0])
    variance = 0.6**2
    terms = np.log([0.35, 0.65]) + norm.logpdf(x[0], means, 0.6)
    value = float(logsumexp(terms))
    responsibilities = np.exp(terms - value)
    scores = -(x[0] - means) / variance
    score = float(responsibilities @ scores)
    curvature = float(responsibilities @ (scores**2 - 1 / variance) - score**2)
    return -value, np.array([-score]), np.array([[-curvature]])


def main(directory: Path) -> None:
    """Retain local attempts, development fitting and independent evaluation."""
    directory.mkdir(parents=True, exist_ok=False)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if laplace_module.__file__ is None:
        msg = "Native Laplace helper source file is unavailable"
        raise RuntimeError(msg)
    (directory / "source.json").write_text(
        json.dumps(
            {
                "script_sha256": source_hash,
                "laplace_module_sha256": hashlib.sha256(
                    Path(laplace_module.__file__).read_bytes()
                ).hexdigest(),
                "python": sys.version,
                "versions": {
                    name: version(name) for name in ("op-infer", "numpy", "scipy")
                },
            },
            indent=2,
        )
    )
    constructions = []
    components = []
    for index, start in enumerate((-3.0, 3.0, -3.0)):
        fitted = fit_laplace_proposal(
            lambda x: geometry(x)[0],
            lambda x: geometry(x)[1],
            (lambda _x: np.array([[-1.0]]))
            if index == 2
            else (lambda x: geometry(x)[2]),
            start=(start,),
            bounds=((-5.9, 5.9),),
            target_identity=f"boxed-bimodal-normal:{source_hash}",
            coordinate_identity="Lebesgue-x",
            derivative_identity=f"analytic-mixture-geometry:{source_hash}",
            attempt_id=f"local-{index}",
            directory=directory / f"local-{index}",
        )
        if fitted.proposal is None:
            constructions.append(
                ConstructionRecord(
                    f"local-{index}", None, "failed", reason=fitted.record.reason
                )
            )
        else:
            components.append(fitted.proposal)
            constructions.append(
                ConstructionRecord(
                    f"local-{index}",
                    fitted.proposal.identity,
                    "retained",
                    normalization="native normalized full-space Gaussian",
                    support="R",
                )
            )
    if len(components) != 2 or constructions[-1].status != "failed":
        msg = (
            "Manufactured local construction controls changed; attempts remain retained"
        )
        raise RuntimeError(msg)
    defensive = ImportanceProposal(
        "wide-normal",
        lambda rng, n: rng.normal(0, 4, (n, 1)),
        lambda x: np.asarray(norm.logpdf(x[:, 0], 0, 4)),
    )
    components.append(defensive)
    constructions.append(
        ConstructionRecord(
            "defensive",
            defensive.identity,
            "retained",
            normalization="native normalized full-space Gaussian",
            support="R",
        )
    )
    initial = FrozenImportanceMixture(
        tuple(components),
        (0.3, 0.3, 0.4),
        (0.02, 0.02, 0.1),
        defensive.identity,
        1,
        "Lebesgue-x",
        tuple(constructions),
    )

    def target(x: NDArray[np.float64]) -> NDArray[np.float64]:
        terms = np.stack(
            [
                np.log(0.35) + norm.logpdf(x[:, 0], -3, 0.6),
                np.log(0.65) + norm.logpdf(x[:, 0], 3, 0.6),
            ]
        )
        density: NDArray[np.float64] = np.where(
            abs(x[:, 0]) <= 6, logsumexp(terms, axis=0), -np.inf
        )
        return density

    def evaluate(
        mixture: FrozenImportanceMixture, seed: int, name: str
    ) -> ImportanceEvaluation:
        rng = np.random.default_rng(seed)
        labels = rng.choice(len(mixture.components), 4096, p=mixture.weights)
        nodes = np.empty((len(labels), 1))
        for index, component in enumerate(mixture.components):
            selected = labels == index
            nodes[selected] = component.sample(rng, int(selected.sum()))
        return evaluate_importance_nodes(
            target,
            mixture.components,
            mixture.weights,
            nodes,
            defensive_component=mixture.defensive_component,
            unit_id="synthetic-unit",
            parameter_id="theta",
            attempt_id=name,
            draw_identity=f"iid-seed-{seed}",
            target_identity=f"boxed-bimodal-normal:{source_hash}",
            proposal_identity=mixture.identity,
            sampling_scheme="iid",
            replicate_identity=name,
            directory=directory / name,
        )

    development = evaluate(initial, 1234, "development")
    weight_fit = fit_defensive_mixture(
        initial,
        development,
        development_identity="development-bank-1234",
        fitting_identity="native-weight-fit",
        receipt_identity="fit/result.json",
        directory=directory / "fit",
    )
    if weight_fit.mixture is None:
        msg = f"Manufactured mixture weight fit failed: {weight_fit.reason}"
        raise RuntimeError(msg)
    evaluated = evaluate(weight_fit.mixture, 5678, "evaluation")
    reference = 0.35 * (norm.cdf(6, -3, 0.6) - norm.cdf(-6, -3, 0.6)) + 0.65 * (
        norm.cdf(6, 3, 0.6) - norm.cdf(-6, 3, 0.6)
    )
    if (
        evaluated.summary.log_estimate is None
        or abs(np.exp(evaluated.summary.log_estimate) - reference) > 0.08
    ):
        msg = "Independent-bank integral control failed; raw evidence retained"
        raise RuntimeError(msg)
    # Reporting uses only finite JSON fields. No one-bank uncertainty/coverage claim.

    (directory / "report.json").write_text(
        json.dumps(
            {
                "frozen": weight_fit.mixture.metadata(),
                "evaluation": asdict(evaluated.summary),
                "analytic_integral": float(reference),
                "failed_local_attempts": 1,
                "scope": "Manufactured bank control; no mode-coverage/adequacy claim",
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
