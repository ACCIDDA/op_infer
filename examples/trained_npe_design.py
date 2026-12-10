"""Reuse a genuinely trained masked NPE map while retaining a closed design gate.

The fixed Gaussian training/reference recipe is reused without a new architecture.
Its 32 SBC replicates are underpowered; raw reuse diagnostics do not admit a
scientific design verdict. The exact-map companion remains a separate control.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.adapters.sbi import NpeEnsemble, load_npe
from op_infer.compare import UnitPredictiveScores
from op_infer.design import (
    DesignDefinition,
    DesignFit,
    DesignGate,
    DesignObservation,
    DesignStudy,
)
from op_infer.posterior import ArtifactReference, Provenance, Qualification
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from numpy.typing import NDArray

reference_recipe = importlib.import_module(
    "examples.npe_gaussian_reference" if __package__ else "npe_gaussian_reference"
)

_MEANS = {"negative": -3.0, "positive": 3.0}
_SIZES = {"one": 1, "three": 3}
_UNITS = 4


class _ConditioningError(RuntimeError):
    """A declared native NPE sampling refusal, retained as a diagnostic failure."""


def _reference(value: object) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True).encode(), kind="trained-npe-design-v1"
    )


class _DiagnosticRow(TypedDict):
    design: str
    generator: str
    replicate: int
    candidate: str
    status: str
    admitted: bool
    scores: NotRequired[list[float]]
    reason: NotRequired[str]


class _Preparation(NamedTuple):
    ensemble: NpeEnsemble
    expected: Provenance
    estimator: ArtifactReference
    source: ArtifactReference
    calibration: ArtifactReference
    target: ArtifactReference
    seconds: float


def _prepare(directory: Path) -> _Preparation:
    """Train once and bind weights, bank, source and unqualified calibration."""
    started = time.perf_counter()
    training = directory / "training"
    reference_recipe.main(training)
    training_seconds = time.perf_counter() - started
    plan = json.loads((training / "plan.json").read_text())
    expected = Provenance.model_validate_json(json.dumps(plan["provenance"]))
    ensemble = NpeEnsemble((load_npe(training / "fit.pt", expected=expected),))
    weights = ArtifactReference.from_bytes(
        (training / "fit.pt").read_bytes(), kind="trained-weights"
    )
    source = ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source")
    estimator = _reference(
        {
            "weights": weights.model_dump(mode="json"),
            "training": expected.model_dump(mode="json"),
            "source": source.model_dump(mode="json"),
            "sizes": _SIZES,
            "layout": "three whole-unit rows by one feature; missing rows all NaN",
            "translation": _MEANS,
        }
    )
    target = _reference(
        "four independent latent units; one held-out Normal observation per unit"
    )
    gate_artifact = directory / "calibration-status.json"
    gate_artifact.write_text(
        json.dumps(
            {
                "estimator": estimator.model_dump(mode="json"),
                "fixed_reference_summary": json.loads(
                    (training / "summary.json").read_text()
                ),
                "admitted": False,
                "reason": (
                    "Conditional moment controls do not replace powered SBC; "
                    "no qualified design gate supplied"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    calibration = ArtifactReference.from_bytes(
        gate_artifact.read_bytes(), kind="unqualified-calibration"
    )

    return _Preparation(
        ensemble, expected, estimator, source, calibration, target, training_seconds
    )


def _build_study(directory: Path, prepared: _Preparation) -> DesignStudy:
    """Bind the trained map without granting a calibration admission."""
    ensemble, expected, estimator, source, calibration, target, _seconds = prepared

    def generate(model: str, parameter: RandomKey, simulation: RandomKey) -> object:
        latent = parameter.numpy_generator().normal(size=(_UNITS, 2))
        mean = _MEANS[model] + latent[:, 0] + 0.3 * latent[:, 1]
        return mean[:, None] + simulation.numpy_generator().normal(size=(_UNITS, 4))

    def observe(data: object, size: int) -> DesignObservation:
        values = np.asarray(data)
        return DesignObservation(values[:, :size].copy(), values[:, 3].copy(), target)

    fits_directory = directory / "conditioning-artifacts"
    fits_directory.mkdir()

    def fit(model: str, design: str, data: object, key: RandomKey) -> DesignFit:
        values = np.asarray(data)
        if values.shape != (_UNITS, _SIZES[design]):
            msg = "Reuse requires the declared independent-unit and design-size layout"
            raise ValueError(msg)
        samples = []
        for unit, row in enumerate(values):
            condition = torch.full((3, 1), torch.nan)
            condition[: len(row), 0] = torch.as_tensor(
                row - _MEANS[model], dtype=torch.float32
            )
            prefix = fits_directory / f"{key.stream}-{key.index}-{unit}"
            np.save(str(prefix) + ".condition.npy", condition.numpy())
            try:
                posterior = ensemble.sample(
                    condition,
                    per_seed=512,
                    key=RandomKey(
                        seed=key.seed,
                        stream=f"{key.stream}.unit{unit}",
                        index=key.index,
                    ),
                )
            except ValueError as error:
                raise _ConditioningError(str(error)) from error
            theta = posterior.draws[0].values.detach().cpu().numpy().ravel()
            latent = posterior.draws[1].values.detach().cpu().numpy().ravel()
            unit_samples = _MEANS[model] + theta + 0.3 * latent
            np.save(str(prefix) + ".draws.npy", unit_samples)
            samples.append(unit_samples)
        return DesignFit(
            np.asarray(samples),
            estimator,
            adequate=False,
            diagnostics={
                "scope": (
                    "raw learned-conditioning diagnostic only; "
                    "no qualified calibration gate"
                )
            },
        )

    def score(
        model: str, fitted: DesignFit, held_out: object, key: RandomKey
    ) -> UnitPredictiveScores:
        del model, key
        samples = np.asarray(fitted.posterior)
        values = np.asarray(held_out)
        logs = norm.logpdf(values[:, None], samples, 1.0)
        return UnitPredictiveScores(
            logsumexp(logs, axis=1) - np.log(samples.shape[1]),
            tuple(f"unit{i}" for i in range(_UNITS)),
            target,
            "independent_unit",
        )

    designs = {
        name: DesignDefinition(partial(observe, size=size), float(_UNITS * (size + 1)))
        for name, size in _SIZES.items()
    }
    gates = {
        (design, model): DesignGate(design, model, estimator, calibration, "fail")
        for design in designs
        for model in _MEANS
    }
    provenance = expected.model_copy(
        update={
            "prior": _reference(
                {
                    "means": _MEANS,
                    "latent_variance": 1,
                    "observation_coefficients": [1, 0.3],
                }
            ),
            "target": expected.target.model_copy(
                update={
                    "intended": target,
                    "evaluated": target,
                    "qualification": Qualification(
                        status="unqualified",
                        scope=target,
                        reason=(
                            "Trained synthetic reuse diagnostics; "
                            "powered calibration absent"
                        ),
                        evidence=(),
                    ),
                }
            ),
            "design": _reference({"units": _UNITS, "sizes": _SIZES, "held_out": 1}),
            "simulator": source,
            "commit": source,
            "estimator_stage": "trained_npe_reuse_diagnostic",
            "estimator_settings": estimator,
        }
    )
    return DesignStudy(tuple(_MEANS), designs, generate, fit, score, gates, provenance)


def _finite_scores(scores: NDArray[np.float64]) -> bool:
    if scores.shape != (_UNITS,):
        msg = "Predictive callback returned the wrong unit layout"
        raise ValueError(msg)
    return bool(np.isfinite(scores).all())


def _evaluate(
    directory: Path,
    study: DesignStudy,
    costs: dict[str, float],
    campaign_started: float,
) -> None:
    """Retain complete gated trials and a separate raw conditioning panel."""
    designs = study.designs
    generate, fit, score = study.generate, study.fit, study.score
    evaluation = directory / "evaluation"
    ids = [0, 1]
    # These actual study trials retain all planned denominators and refuse the
    # comparison before fit callbacks because calibrated admission is absent.
    gated_started = time.perf_counter()
    study.run(evaluation, replicate_ids=ids, seed=2028)
    summary = study.summarize(evaluation, replicate_ids=ids, seed=2028)
    costs["gated_study_and_summary"] = time.perf_counter() - gated_started
    diagnostics = directory / "reuse-diagnostics"
    diagnostics.mkdir()
    ledger: list[_DiagnosticRow] = [
        {
            "design": design,
            "generator": generator,
            "replicate": index,
            "candidate": model,
            "status": "planned",
            "admitted": False,
        }
        for design in designs
        for generator in _MEANS
        for index in ids
        for model in _MEANS
    ]
    ledger_path = diagnostics / "ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    reuse_started = time.perf_counter()
    for row in ledger:
        design, generator, model, index = (
            row["design"],
            row["generator"],
            row["candidate"],
            row["replicate"],
        )
        data = generate(
            generator,
            RandomKey(
                seed=2029, stream=f"diagnostic.parameter.{generator}", index=index
            ),
            RandomKey(
                seed=2029, stream=f"diagnostic.simulation.{generator}", index=index
            ),
        )
        observed = designs[design].observe(data)
        prefix = diagnostics / f"{design}-{generator}-{index}-{model}"
        np.save(str(prefix) + ".input.npy", np.asarray(data))
        key = RandomKey(
            seed=2030,
            stream=f"diagnostic.fit.{design}.{generator}.{model}",
            index=index,
        )
        try:
            fitted = fit(model, design, observed.training, key)
            np.save(str(prefix) + ".samples.npy", np.asarray(fitted.posterior))
            scored = score(model, fitted, observed.held_out, key)
            scores = np.asarray(scored.values)
            np.save(str(prefix) + ".scores.npy", scores)
            if _finite_scores(scores):
                row["status"] = "sampled"
                row["scores"] = scores.tolist()
            else:
                row["status"] = "failed"
                row["reason"] = "Nonfinite raw predictive scores"
        except _ConditioningError as error:
            row["status"] = "failed"
            row["reason"] = str(error)
        except Exception as error:
            row["status"] = "fault"
            row["reason"] = f"{type(error).__name__}: {error}"
            ledger_path.write_text(json.dumps(ledger, indent=2, allow_nan=False) + "\n")
            raise
        ledger_path.write_text(json.dumps(ledger, indent=2, allow_nan=False) + "\n")
    costs["raw_diagnostic_reuse"] = time.perf_counter() - reuse_started
    report = {
        "compute_seconds": costs,
        "campaign_elapsed_seconds": time.perf_counter() - campaign_started,
        "compute_scope": (
            "serial campaign inside main through report construction; "
            "startup/imports and final report write excluded. "
            "Training includes conditional controls and underpowered SBC"
        ),
        "planned_study_replicates_per_generator": len(ids),
        "study_metadata": summary.metadata,
        "raw_diagnostic_attempts": len(ledger),
        "design_decisions_admitted": False,
        "experimental_cost_scope": (
            "eight or sixteen measurements per cohort, "
            "including four held-out measurements"
        ),
    }
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main(directory: Path) -> None:
    """Train once, retain independent reuse diagnostics and refuse ungated decisions."""
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        prepared = _prepare(directory)
        study = _build_study(directory, prepared)
        costs = {
            "training_and_reference": prepared.seconds,
            "loading_and_study_setup": time.perf_counter() - started - prepared.seconds,
        }
        _evaluate(directory, study, costs, started)
    except Exception as error:
        (directory / "fault.json").write_text(
            json.dumps({"type": type(error).__name__, "message": str(error)}, indent=2)
            + "\n"
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
