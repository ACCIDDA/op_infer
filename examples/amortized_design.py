"""Reuse an exact conjugate conditioning map under a design-specific gate.

This is a closed-form stand-in for an amortized network, not neural training or
applied SBC. A synthetic bank is retained to illustrate independent provenance;
the exact map does not learn from that bank. Its analytic controls are toy-only.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from op_infer.compare import UnitPredictiveScores
from op_infer.design import (
    DesignDefinition,
    DesignFit,
    DesignGate,
    DesignObservation,
    DesignStudy,
)
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Mapping

_MEANS = {"negative": -3.0, "positive": 3.0}
_VARIANCE = 0.01
_SIZE = 4


def _reference(value: object) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True, allow_nan=False).encode(),
        kind="conjugate-amortized-example-v1",
    )


def _condition(model: str, data: object) -> tuple[float, float]:
    values = np.asarray(data, dtype=float)
    if values.shape != (_SIZE,):
        message = "Conditioning map is qualified only for four training units"
        raise ValueError(message)
    variance = 1.0 / (1.0 / _VARIANCE + _SIZE)
    return float(variance * (_MEANS[model] / _VARIANCE + values.sum())), variance


def _generate(model: str, parameter: RandomKey, simulation: RandomKey) -> object:
    theta = parameter.numpy_generator().normal(_MEANS[model], np.sqrt(_VARIANCE), 8)
    return theta[:, None] + simulation.numpy_generator().normal(size=(8, _SIZE + 1))


def _control_error(model: str, prior_mean: float, observations: object) -> float:
    covariance = np.eye(_SIZE) + _VARIANCE * np.ones((_SIZE, _SIZE))
    cross = np.full(_SIZE, _VARIANCE)
    expected_variance = _VARIANCE - cross @ np.linalg.solve(covariance, cross)
    errors = []
    for row in np.asarray(observations):
        mean, variance = _condition(model, row)
        expected = prior_mean + cross @ np.linalg.solve(covariance, row - prior_mean)
        errors.append(max(abs(mean - expected), abs(variance - expected_variance)))
    return float(max(errors))


def build_study(directory: Path) -> tuple[DesignStudy, Mapping[str, object]]:
    """Prepare maps, independent bank receipts and analytic toy gates once.

    Returns:
        The actual study and one-time preparation costs, separate from design cost.
    """
    directory.mkdir(parents=True, exist_ok=False)
    source = ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source")
    target = _reference(
        "eight independent units; one held-out observation each; noise variance one"
    )
    estimators, gates, costs = {}, {}, {}
    for model, prior_mean in _MEANS.items():
        started = time.perf_counter()
        bank_key = RandomKey(seed=2026, stream=f"training_bank.{model}")
        rng = bank_key.numpy_generator()
        theta = rng.normal(prior_mean, np.sqrt(_VARIANCE), 32)
        observations = theta[:, None] + rng.normal(size=(32, _SIZE))
        bank_path = directory / f"bank-{model}.npz"
        np.savez(bank_path, theta=theta, observations=observations)
        bank = ArtifactReference.from_bytes(bank_path.read_bytes(), kind="toy-bank")
        weights = _reference(
            {
                "algorithm": "exact normal conditioning",
                "mean": prior_mean,
                "variance": _VARIANCE,
                "size": _SIZE,
            }
        )
        estimator = _reference(
            {
                "weights": weights.model_dump(mode="json"),
                "bank": bank.model_dump(mode="json"),
                "source": source.model_dump(mode="json"),
            }
        )
        # Independent Gaussian conditioning formula checks every bank row. This
        # checks the exact map, not the quality of a learned posterior or bank.
        maximum_error = _control_error(model, prior_mean, observations)
        passed = bool(np.isfinite(maximum_error) and maximum_error <= 1e-12)
        control = {
            "estimator": estimator.model_dump(mode="json"),
            "scope": "exact map only; no neural or applied calibration claim",
            "maximum_error": maximum_error if np.isfinite(maximum_error) else None,
            "passed": passed,
            "bank_key": bank_key.model_dump(mode="json"),
        }
        control_path = directory / f"control-{model}.json"
        control_path.write_text(
            json.dumps(control, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        if not passed:
            message = "Analytic conditioning control failed; raw control retained"
            raise RuntimeError(message)
        calibration = ArtifactReference.from_bytes(
            control_path.read_bytes(), kind="analytic-control"
        )
        estimators[model] = estimator
        gates[("four", model)] = DesignGate(
            "four", model, estimator, calibration, "pass"
        )
        costs[model] = {
            "preparation_seconds": time.perf_counter() - started,
            "training_seconds": 0.0,
            "note": "exact map; no optimization; bank/control construction paid once",
        }

    def observe(data: object) -> DesignObservation:
        values = np.asarray(data)
        return DesignObservation(
            values[:, :_SIZE].copy(), values[:, _SIZE].copy(), target
        )

    def fit(model: str, design: str, training: object, key: RandomKey) -> DesignFit:
        del key
        if design != "four":
            message = "No conditioning map for this design"
            raise ValueError(message)
        values = np.asarray(training)
        if values.shape != (8, _SIZE):
            message = (
                "Map requires eight independent units with "
                "four training observations each"
            )
            raise ValueError(message)
        return DesignFit(
            tuple(_condition(model, row) for row in values),
            estimators[model],
            adequate=True,
            diagnostics={
                "independent_units": 8,
                "training_per_unit": _SIZE,
                "method": "exact conditioning",
            },
        )

    def score(
        model: str, fitted: DesignFit, held_out: object, key: RandomKey
    ) -> UnitPredictiveScores:
        del model, key
        posterior = np.asarray(fitted.posterior, dtype=float)
        mean, variance = posterior[:, 0], posterior[:, 1]
        values = np.asarray(held_out)
        return UnitPredictiveScores(
            norm.logpdf(values, mean, np.sqrt(1.0 + variance)),
            tuple(f"u{i}" for i in range(len(values))),
            target,
            "independent_unit",
        )

    provenance = Provenance(
        schema_version=1,
        prior=_reference({"means": _MEANS, "variance": _VARIANCE}),
        design=_reference(
            "eight independent latent units; four fitting and "
            "one held-out observation per unit"
        ),
        simulator=source,
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Synthetic exact-map illustration; no applied qualification",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="exact_amortized_example",
        estimator_settings=_reference(
            {m: e.model_dump(mode="json") for m, e in estimators.items()}
        ),
        backend_versions=tuple(
            BackendVersion(name=n, version=importlib.metadata.version(n))
            for n in sorted(("numpy", "scipy", "op-infer", "trade-study"))
        ),
        commit=source,
    )
    return DesignStudy(
        tuple(_MEANS),
        {"four": DesignDefinition(observe, 32.0)},
        _generate,
        fit,
        score,
        gates,
        provenance,
    ), costs


def run_example(directory: Path) -> dict[str, int]:
    """Run independent evaluation cohorts and retain preparation costs separately."""
    directory.mkdir(parents=True, exist_ok=False)
    study, costs = build_study(directory / "preparation")
    (directory / "compute-costs.json").write_text(json.dumps(costs, indent=2) + "\n")
    study.run(directory / "evaluation", replicate_ids=[0, 1, 2], seed=2027)
    summary = study.summarize(
        directory / "evaluation", replicate_ids=[0, 1, 2], seed=2027
    )
    return {
        "planned": summary.metadata[0]["planned"],
        "failed": summary.metadata[0]["failed"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(run_example(parser.parse_args().directory))  # noqa: T201
