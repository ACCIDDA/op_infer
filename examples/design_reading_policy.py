"""Run a declared reading rule on synthetic known-law predictive comparisons.

The two normal models have known means, hence point-mass parameter priors and no
unknown fitting parameters. Synthetic audit flags deliberately include a refusal
and an absent audit. They are not evidence of applied Monte Carlo stability.
"""

from __future__ import annotations

import argparse
import importlib.metadata
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.stats import norm

from op_infer.compare import UnitPredictiveScores, three_valued_contrast
from op_infer.design import (
    DesignDefinition,
    DesignFit,
    DesignGate,
    DesignObservation,
    DesignReading,
    DesignReadingContext,
    DesignReadingPolicy,
    DesignStudy,
)
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from op_infer.rng import RandomKey

_MEANS = {"left": -3.0, "right": 3.0}


def _reference(text: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        text.encode(), kind="known-law-reader-example-v1"
    )


def _context() -> Provenance:
    source = ArtifactReference.from_bytes(
        Path(__file__).read_bytes(), kind="reader-source-v1"
    )
    target = _reference("eight independent held-out y_i ~ N(mu,1); known mu=-3 or3")
    return Provenance(
        schema_version=1,
        prior=_reference("point-mass prior at each known model mean"),
        design=_reference("four fitting units, eight separate held-out units"),
        simulator=source,
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason=(
                    "Synthetic known-law illustration; "
                    "no applied consumer gate qualification"
                ),
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="known_law_example",
        estimator_settings=_reference(
            "exact known predictive distributions; no fitted parameters"
        ),
        backend_versions=tuple(
            BackendVersion(name=name, version=importlib.metadata.version(name))
            for name in sorted(("numpy", "scipy", "op-infer", "trade-study"))
        ),
        commit=source,
    )


def _generate(
    model: str, parameter_key: RandomKey, simulation_key: RandomKey
) -> object:
    del parameter_key  # Point-mass parameter prior; simulation stream stays distinct.
    return simulation_key.numpy_generator().normal(_MEANS[model], 1.0, 12)


def _observe(data: object) -> DesignObservation:
    values = np.asarray(data)
    return DesignObservation(
        values[:4].copy(), values[4:].copy(), _context().target.evaluated
    )


def _fit(model: str, design: str, data: object, key: RandomKey) -> DesignFit:
    del design, key
    if np.asarray(data).shape != (4,):
        message = "The example accepts exactly four fitting observations"
        raise ValueError(message)
    return DesignFit(
        _MEANS[model],
        _reference("exact known normal predictive law"),
        adequate=True,
        diagnostics={"fitted_parameters": 0, "training_units": 4},
    )


def _score(
    model: str, fitted: DesignFit, held_out: object, key: RandomKey
) -> UnitPredictiveScores:
    del model, key
    values = np.asarray(held_out)
    return UnitPredictiveScores(
        norm.logpdf(values, float(np.asarray(fitted.posterior)), 1.0),
        tuple(f"u{i}" for i in range(len(values))),
        _context().target.evaluated,
        "independent_unit",
    )


def _read(
    left: UnitPredictiveScores,
    right: UnitPredictiveScores,
    settings: Mapping[str, Any],
    context: DesignReadingContext,
) -> DesignReading:
    stable = {0: True, 1: False}.get(context.replicate_id)
    native = three_valued_contrast(
        left,
        right,
        floor=settings["floor"],
        z_multiplicity=settings["z_multiplicity"],
        stable=stable,
    )
    outcome: Literal["generator", "alternative", "indistinguishable", "failed"] = (
        "failed"
    )
    if native.audited or not settings["require_audit"]:
        if native.reading == "separated" and native.favours is not None:
            outcome = native.favours
        elif native.reading == "tied":
            outcome = "indistinguishable"
    return DesignReading(
        outcome,
        {
            **asdict(native),
            "audit_source": (
                "synthetic injected flags; not a measured stability assessment"
            ),
        },
    )


def run_example(directory: Path) -> dict[str, int]:
    """Retain failures and missing trials under a provenance-bound reader.

    Returns:
        Complete planned and failed counts per generating model.
    """
    context = _context()
    estimator = _reference("exact known normal predictive law")
    policy = DesignReadingPolicy(
        context.commit,
        {"floor": 0.1, "z_multiplicity": 3.0, "require_audit": True},
        _read,
    )
    study = DesignStudy(
        tuple(_MEANS),
        {"design": DesignDefinition(_observe, 1.0)},
        _generate,
        _fit,
        _score,
        {
            ("design", model): DesignGate(
                "design",
                model,
                estimator,
                _reference("synthetic known-law gate; no applied adequacy claim"),
                "pass",
            )
            for model in _MEANS
        },
        context,
        reading_policy=policy,
    )
    study.run(directory, replicate_ids=[0, 1, 2], seed=2026)
    summary = study.summarize(directory, replicate_ids=[0, 1, 2, 3], seed=2026)
    return {
        "planned_per_generator": summary.metadata[0]["planned"],
        "failed_per_generator": summary.metadata[0]["failed"],
        "missing_per_generator": summary.metadata[0]["missing"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(run_example(parser.parse_args().directory))  # noqa: T201 - example output
