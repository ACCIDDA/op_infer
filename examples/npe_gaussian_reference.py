"""Fixed Gaussian conditional and underpowered SBC controls for native NPE versions."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from op_infer.adapters.sbi import (
    NpeEnsemble,
    NpeSettings,
    fit_npe,
    npe_settings_reference,
    save_npe,
)
from op_infer.posterior import ArtifactReference, Provenance
from op_infer.rng import RandomKey


def gaussian_posterior(
    observations: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Return the independent conjugate posterior for x~N(theta0+.3theta1,1)."""
    a = np.array([1.0, 0.3])
    precision = np.eye(2) + len(observations) * np.outer(a, a)
    covariance = np.linalg.inv(precision)
    return covariance @ (a * observations.sum()), covariance


def conditional_cases(ensemble: NpeEnsemble, directory: Path) -> list[dict[str, Any]]:
    """Retain every conditional attempt, including expected sampling failures."""
    cases: list[dict[str, Any]] = []
    for i, (n, y) in enumerate((n, y) for n in (1, 2, 3) for y in (-1.0, 0.0, 1.0)):
        condition = torch.full((3, 1), torch.nan)
        condition[:n] = y
        mean, covariance = gaussian_posterior(np.full(n, y))
        np.savez(
            directory / f"conditional-{i}.input.npz",
            observations=condition.numpy(),
            exact_mean=mean,
            exact_covariance=covariance,
        )
        row: dict[str, Any] = {
            "case": i,
            "n": n,
            "y": y,
            "status": "planned",
            "passed": False,
        }
        cases.append(row)
        (directory / "conditional-results.json").write_text(
            json.dumps(cases, indent=2, allow_nan=False)
        )
        try:
            posterior = ensemble.sample(
                condition,
                per_seed=4096,
                key=RandomKey(seed=991, stream="gaussian-conditional", index=i),
            )
            values = np.column_stack(
                [
                    cast("Any", v.values).detach().cpu().numpy().ravel()
                    for v in posterior.draws
                ]
            )
            np.savez(
                directory / f"conditional-{i}.npz",
                draws=values,
                exact_mean=mean,
                exact_covariance=covariance,
                observations=condition.numpy(),
            )
            standardized_error = np.abs(values.mean(0) - mean) / np.sqrt(
                np.diag(covariance)
            )
            ratios = values.var(0, ddof=1) / np.diag(covariance)
            passed = bool(
                np.all(standardized_error <= 0.35)
                and np.all((ratios >= 0.5) & (ratios <= 1.8))
            )
            if not np.all(np.isfinite(standardized_error)) or not np.all(
                np.isfinite(ratios)
            ):
                msg = "Nonfinite conditional moment diagnostics"
                raise FloatingPointError(msg)  # noqa: TRY301 -- retain expected diagnostic failure
            row.update(
                status="sampled",
                mean_error_in_exact_sd=standardized_error.tolist(),
                variance_ratios=ratios.tolist(),
                passed=passed,
            )
        except (ValueError, FloatingPointError) as error:
            row.update(status="failed", reason=str(error))
        (directory / "conditional-results.json").write_text(
            json.dumps(cases, indent=2, allow_nan=False)
        )
        print(f"Conditional case {i}: {row['passed']}", flush=True)  # noqa: T201
    return cases


def main(directory: Path) -> None:
    """Retain fixed-work fitting, conditional draws and all calibration attempts."""
    if directory.exists() and any(directory.iterdir()):
        msg = "Use a new empty directory; prior qualification evidence must be retained"
        raise ValueError(msg)
    directory.mkdir(parents=True, exist_ok=True)
    rows = 4096
    bank = directory / "training-bank"
    bank.mkdir(exist_ok=True)
    demo = importlib.import_module(
        "examples.npe_training" if __package__ else "npe_training"
    )
    demo._prepare(bank, rows, 3, 1)  # noqa: SLF001 -- shared synthetic fixture
    theta = torch.from_numpy(np.load(bank / "theta.npy", mmap_mode="c"))
    observations = torch.from_numpy(np.load(bank / "observations.npy", mmap_mode="c"))
    settings = NpeSettings(
        key=RandomKey(seed=20261209, stream="gaussian-npe-training"),
        parameter_names=("theta", "latent"),
        n_max=3,
        feature_dim=1,
        hidden_features=32,
        latent_dim=16,
        embedding_dim=16,
        num_transforms=2,
        max_epochs=120,
        stop_after_epochs=121,
        batch_size=256,
        mask_probability=0.5,
    )
    base: Provenance = demo._provenance(settings, rows)  # noqa: SLF001
    source = ArtifactReference.from_bytes(
        json.dumps(
            {
                "base_source": base.commit.digest,
                "fixture_source": ArtifactReference.from_bytes(
                    Path(__file__).read_bytes(), kind="python-source-v1"
                ).digest,
            },
            sort_keys=True,
        ).encode(),
        kind="npe-reference-source-v1",
    )
    provenance = base.model_copy(
        update={
            "design": ArtifactReference.from_bytes(
                json.dumps(
                    {
                        "base_design": base.design.digest,
                        "training_arrays": {
                            name: ArtifactReference.from_bytes(
                                (bank / name).read_bytes(), kind="numpy-file-v1"
                            ).digest
                            for name in ("theta.npy", "observations.npy")
                        },
                    },
                    sort_keys=True,
                ).encode(),
                kind="fixed-gaussian-training-bank-v1",
            ),
            "simulator": source,
            "commit": source,
            "estimator_stage": "fixed_gaussian_reference",
            "estimator_settings": npe_settings_reference(settings),
        }
    )
    (directory / "plan.json").write_text(
        json.dumps(
            {
                "settings": settings.model_dump(mode="json"),
                "provenance": provenance.model_dump(mode="json"),
                "conditional_cases": "n=1,2,3; all y=-1,0,1",
                "admission": (
                    "max absolute mean error / exact marginal SD <=0.35; "
                    "marginal variance ratios in[0.5,1.8]"
                ),
                "sbc_replicates": 32,
                "sbc_draws": 256,
                "sbc_status": "underpowered; descriptive, no calibration certificate",
            },
            indent=2,
        )
    )
    distributions = cast("Any", torch.distributions)
    prior = distributions.Independent(
        distributions.Normal(torch.zeros(2), torch.ones(2)), 1
    )
    print("Starting fixed 121-epoch native Gaussian control", flush=True)  # noqa: T201
    fitted = fit_npe(
        theta,
        observations,
        prior=prior,
        settings=settings,
        provenance=provenance,
        borrow_bank=True,
        checkpoint_path=directory / "training.pt",
        checkpoint_interval=10,
    )
    save_npe(fitted, directory / "fit.pt")
    ensemble = NpeEnsemble((fitted,))
    cases = conditional_cases(ensemble, directory)
    failures = [row["case"] for row in cases if not row["passed"]]
    rng = RandomKey(seed=517, stream="heldout-gaussian").numpy_generator()
    ledger = []
    for i in range(32):
        truth = rng.normal(size=2)
        n = i % 3 + 1
        data = np.full((3, 1), np.nan, dtype=np.float32)
        data[:n, 0] = truth[0] + 0.3 * truth[1] + rng.normal(size=n)
        row: dict[str, Any] = {"trial": i, "n": n, "status": "planned"}
        ledger.append(row)
        np.savez(directory / f"sbc-{i}.input.npz", truth=truth, observations=data)
        (directory / "sbc-ledger.json").write_text(
            json.dumps(ledger, indent=2, allow_nan=False)
        )
        try:
            posterior = ensemble.sample(
                torch.from_numpy(data),
                per_seed=256,
                key=RandomKey(seed=991, stream="heldout-npe-samples", index=i),
            )
            values = np.column_stack(
                [
                    cast("Any", v.values).detach().cpu().numpy().ravel()
                    for v in posterior.draws
                ]
            )
            np.savez(
                directory / f"sbc-{i}.npz", draws=values, truth=truth, observations=data
            )
            row.update(
                status="sampled",
                ranks=(values < truth).sum(0).tolist(),
                covered90=(
                    (np.quantile(values, 0.05, axis=0) <= truth)
                    & (truth <= np.quantile(values, 0.95, axis=0))
                ).tolist(),
            )
        except (ValueError, FloatingPointError) as error:
            row.update(status="failed", reason=str(error))
        (directory / "sbc-ledger.json").write_text(
            json.dumps(ledger, indent=2, allow_nan=False)
        )
    summary = {
        "conditional_failures": failures,
        "sbc_planned": 32,
        "sbc_failures": sum(r["status"] == "failed" for r in ledger),
        "sbc_status": "underpowered; descriptive only",
        "epochs": fitted.epochs,
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(json.dumps(summary), flush=True)  # noqa: T201
    if failures or summary["sbc_failures"]:
        msg = "Native Gaussian control failed; retained all completed artifacts"
        raise RuntimeError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
