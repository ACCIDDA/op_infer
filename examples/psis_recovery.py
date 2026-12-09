"""Retain native Gaussian PSIS controls and a failed-attempt/exact-refit recovery."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import cast

import numpy as np
from scipy.stats import norm

from op_infer.adapters.psis import PSISContext, PSISRefitRecovery, psis_unit
from op_infer.loo import LOOFit, LOORecord, LOOUnit, run_unit_refits
from op_infer.posterior import ArtifactReference, Qualification
from op_infer.rng import RandomKey

DATA = np.array([0.2, -0.1, 0.4, 3.0])


def reference(text: str) -> ArtifactReference:
    """Identify explicit model/target declarations."""
    return ArtifactReference.from_bytes(text.encode(), kind="psis-example-v1")


def file_reference(path: Path) -> ArtifactReference:
    """Identify actual retained source, fits, data and qualification artifacts."""
    return ArtifactReference.from_bytes(path.read_bytes(), kind="psis-example-file-v1")


def _execution(plan: dict[str, object], directory: Path) -> ArtifactReference:
    """Bind actual implementation files, versions and the fixed control plan."""
    source_files = [Path(__file__)]
    for module in (
        "op_infer.adapters.psis",
        "op_infer.adapters.sensitivity",
        "op_infer.loo",
        "op_infer.rng",
    ):
        location = importlib.import_module(module).__file__
        if location is None:
            msg = f"Missing source for {module}"
            raise RuntimeError(msg)
        source_files.append(Path(location))
    payload = json.dumps(
        {
            "sources": {
                file.name: file_reference(file).digest for file in source_files
            },
            "plan": plan,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "arviz-stats", "op-infer")
            },
        },
        sort_keys=True,
    )
    (directory / "execution.json").write_text(payload)
    return reference(payload)


def _exact_refits(
    directory: Path,
    units: tuple[LOOUnit, ...],
    model: ArtifactReference,
    target: ArtifactReference,
    execution: ArtifactReference,
) -> tuple[LOORecord, ...]:
    """Save exact complement fits independently of the importance attempts."""

    def fit(training: tuple[LOOUnit, ...], key: RandomKey) -> LOOFit:
        precision = 1 + len(training)
        mean, variance = (
            sum(cast("float", unit.data) for unit in training) / precision,
            1 / precision,
        )
        path = directory / f"exact-fit-{key.index}.json"
        path.write_text(
            json.dumps(
                {
                    "training_ids": [unit.unit_id for unit in training],
                    "mean": mean,
                    "variance": variance,
                    "execution": execution.model_dump(mode="json"),
                },
                indent=2,
            )
        )
        return LOOFit(
            posterior=(mean, variance), adequate=True, artifact=file_reference(path)
        )

    def score(posterior: LOOFit, heldout: LOOUnit, key: RandomKey) -> float:
        del key
        mean, variance = cast("tuple[float, float]", posterior.posterior)
        return float(
            norm.logpdf(
                cast("float", heldout.data), loc=mean, scale=np.sqrt(1 + variance)
            )
        )

    return run_unit_refits(
        units,
        model=model,
        target=target,
        execution=execution,
        key=RandomKey(seed=19, stream="independent-exact-reference"),
        fit=fit,
        score=score,
        directory=directory / "exact-complements",
    )


def main() -> None:
    """Retain fixed Gaussian controls with explicit failures and no fallback."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=False)
    plan: dict[str, object] = {
        "data": DATA.tolist(),
        "draws": 100000,
        "shuffle_seed": 734,
        "max_pareto_k": 0.7,
        "strict_negative_control_k": 0.000001,
        "max_absolute_log_predictive_error": 0.005,
        "scope": "fixed conjugate Gaussian units; deterministic quantile integration",
    }
    (directory / "plan.json").write_text(json.dumps(plan, indent=2))
    execution = _execution(plan, directory)
    units = tuple(
        LOOUnit(f"u{i}", float(value), reference(f"unit {i}: {value!r}"))
        for i, value in enumerate(DATA)
    )
    model = reference("theta~Normal(0,1); y_i|theta~Normal(theta,1); scalar units")
    target = reference(
        "held-out unit log predictive density; physical units; Lebesgue measure"
    )

    exact = _exact_refits(directory, units, model, target, execution)
    draws = norm.ppf(
        (np.arange(100000) + 0.5) / 100000, loc=DATA.sum() / 5, scale=np.sqrt(0.2)
    )
    np.random.default_rng(734).shuffle(draws)
    values = draws.reshape(2, -1)
    np.savez(directory / "full-draws.npz", draws=values, data=DATA)
    full_fit = directory / "full-posterior.json"
    full_fit.write_text(
        json.dumps(
            {
                "mean": float(DATA.sum() / 5),
                "variance": 0.2,
                "draws": file_reference(directory / "full-draws.npz").model_dump(
                    mode="json"
                ),
                "method": "exact conjugate law; deterministic quantiles, not MCMC",
                "execution": execution.model_dump(mode="json"),
            },
            indent=2,
        )
    )
    posterior_reference = file_reference(full_fit)
    assessment = Qualification(
        status="qualified",
        scope=posterior_reference,
        reason="Exact Gaussian conditioning; bounded deterministic quadrature",
        evidence=(file_reference(directory / "full-draws.npz"), execution),
    )
    contexts, records, checks = [], [], []
    for index, unit in enumerate(units):
        likelihood = norm.logpdf(cast("float", unit.data), loc=values)
        np.savez(directory / f"unit-{index}-inputs.npz", log_likelihood=likelihood)
        context = PSISContext(
            unit_id=unit.unit_id,
            training_ids=exact[index].training_ids,
            model=model,
            target=target,
            data_identity=exact[index].data_identity,
            execution=execution,
            posterior=posterior_reference,
            posterior_qualification=assessment,
        )
        result = psis_unit(likelihood, context=context, max_pareto_k=0.7)
        (directory / f"unit-{index}-attempt.json").write_text(
            result.record.model_dump_json(indent=2)
        )
        if result.weights is not None:
            np.savez(directory / f"unit-{index}-weights.npz", weights=result.weights)
        reference_score = exact[index].score
        actual = result.record.usable_log_predictive
        error = (
            None
            if actual is None or reference_score is None
            else abs(actual - reference_score)
        )
        checks.append(
            {
                "unit_id": unit.unit_id,
                "psis_status": result.record.status,
                "reference_log_predictive": reference_score,
                "absolute_error": error,
                "passed": error is not None and error < 0.005,
            }
        )
        contexts.append(context)
        records.append(result.record)
    # A registered deliberately strict diagnostic rule fails on this same bank.
    # The independent complement fit exists as a separate retained attempt; the
    # recovery wrapper never rewrites that failed importance record.
    strict = psis_unit(
        norm.logpdf(DATA[-1], loc=values), context=contexts[-1], max_pareto_k=0.000001
    )
    (directory / "strict-failed-attempt.json").write_text(
        strict.record.model_dump_json(indent=2)
    )
    if strict.weights is not None:
        np.savez(directory / "strict-diagnostic-weights.npz", weights=strict.weights)
    last_fit = exact[-1].fit_artifact
    if last_fit is None:
        msg = "The exact complement fit did not retain its artifact"
        raise RuntimeError(msg)
    qualification = Qualification(
        status="qualified",
        scope=last_fit,
        reason="Independent Gaussian complement and predictive Normal",
        evidence=(
            execution,
            file_reference(directory / f"exact-fit-{len(units) - 1}.json"),
        ),
    )
    recovery = PSISRefitRecovery(
        original=strict.record, refit=exact[-1], qualification=qualification
    )
    (directory / "qualified-recovery.json").write_text(
        recovery.model_dump_json(indent=2)
    )
    passed = (
        all(check["passed"] for check in checks) and strict.record.status == "failed"
    )
    (directory / "report.json").write_text(
        json.dumps(
            {
                "checks": checks,
                "failed_attempt_preserved": recovery.original.status == "failed",
                "original_usable_score": recovery.original.usable_log_predictive,
                "recovered_score": recovery.refit.score,
                "passed": passed,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if not passed:
        msg = "Fixed Gaussian PSIS/recovery controls failed"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
