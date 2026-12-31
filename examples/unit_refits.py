"""Synthetic exact Gaussian complement refits with native predictive CRPS scoring."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from trade_study import score as native_score

from op_infer import loo, rng
from op_infer.loo import LOOFit, LOOUnit, paired_refit_summary, run_unit_refits
from op_infer.posterior import ArtifactReference
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable


def reference(payload: bytes) -> ArtifactReference:
    """Identify exact synthetic data, model, callback source or retained fit bytes."""
    return ArtifactReference.from_bytes(payload, kind="gaussian-loo-example-v1")


def fit_factory(
    prior_mean: float, directory: Path
) -> Callable[[tuple[LOOUnit, ...], RandomKey], LOOFit]:
    """Return a closed-form Gaussian conditioning callback that saves each fit."""

    def fit(training: tuple[LOOUnit, ...], key: RandomKey) -> LOOFit:
        values = np.array(
            [float(cast("float", u.data)) for u in training], dtype=np.float64
        )
        variance = 1 / (1 + len(values))
        mean = float((prior_mean + values.sum()) * variance)
        payload = json.dumps(
            {
                "mean": mean,
                "variance": variance,
                "training_ids": [u.unit_id for u in training],
                "key": key.model_dump(mode="json"),
            },
            sort_keys=True,
        ).encode()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"fit-{key.index:08d}.json").write_bytes(payload)
        return LOOFit((mean, variance), adequate=True, artifact=reference(payload))

    return fit


def predictive_score(fitted: LOOFit, held_out: LOOUnit, key: RandomKey) -> float:
    """Delegate predictive ensemble CRPS to trade-study, with addressed MC draws."""
    mean, variance = cast("tuple[float, float]", fitted.posterior)
    predictions = key.numpy_generator().normal(mean, np.sqrt(1 + variance), 20_000)
    return float(
        -native_score(
            "crps", predictions[None, :], np.array([held_out.data], dtype=float)
        )
    )


def main(directory: Path) -> None:
    """Save both planned banks and a descriptive paired comparison."""
    data = (-0.3, 0.1, 0.4, -0.2, 0.0)
    units = tuple(
        LOOUnit(str(i), x, reference(repr(x).encode())) for i, x in enumerate(data)
    )
    execution = reference(
        json.dumps(
            {
                "source_digests": {
                    "example": reference(Path(__file__).read_bytes()).digest,
                    "loo": reference(Path(loo.__file__).read_bytes()).digest,
                    "rng": reference(Path(rng.__file__).read_bytes()).digest,
                },
                "python": sys.version,
                "versions": {
                    name: version(name)
                    for name in (
                        "numpy",
                        "scipy",
                        "trade-study",
                        "scoringrules",
                        "op-infer",
                    )
                },
            },
            sort_keys=True,
        ).encode()
    )
    target = reference(
        b"independent complete unit; larger negative predictive CRPS is better; "
        b"20000 draws"
    )
    banks = []
    for name, mean in (("centered", 0.0), ("shifted", 2.0)):
        model = reference(
            json.dumps(
                {"prior_mean": mean, "prior_variance": 1, "observation_variance": 1}
            ).encode()
        )
        banks.append(
            run_unit_refits(
                units,
                model=model,
                target=target,
                execution=execution,
                key=RandomKey(seed=20261209, stream="synthetic-loo"),
                fit=fit_factory(mean, directory / name / "fits"),
                score=predictive_score,
                directory=directory / name / "attempts",
            )
        )
    result = paired_refit_summary(
        *banks,
        key=RandomKey(seed=20261209, stream="paired-loo"),
        minimum_difference=0.01,
    )
    result["scope"] = (
        "Synthetic exact Gaussian conditioning; finite predictive ensemble; "
        "descriptive unit bootstrap with overlapping training sets. "
        "No PSIS or independent-cohort calibration claim."
    )
    (directory / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))  # noqa: T201 -- executable report
    if any(row.status != "scored" for bank in banks for row in bank):
        msg = (
            "Synthetic qualification contains unsuccessful attempts; "
            "see retained ledger"
        )
        raise RuntimeError(msg)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("unit-refits-results"))
