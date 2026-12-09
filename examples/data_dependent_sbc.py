"""Data-dependent ranks detect ignored observations and retain atom/failure rules."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm

from op_infer.calibrate import aggregate, load_replicates
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.sbc import SBCDataQuantity, SBCEstimand, SBCFit, run_sbc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

    from op_infer.rng import RandomKey


def reference(text: str) -> ArtifactReference:
    """Bind the explicit declaration to its content."""
    return ArtifactReference.from_bytes(text.encode(), kind="data-sbc-example-v1")


def provenance() -> Provenance:
    """Retain the complete source and native dependency versions."""
    source = ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source-v1")
    target = reference("theta~Normal(0,1); y|theta~Normal(theta,1)")
    return Provenance(
        schema_version=1,
        prior=target,
        design=target,
        simulator=source,
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Independent analytic control",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="exact-reference-control",
        estimator_settings=reference("1000 iid draws; seed 71"),
        backend_versions=tuple(
            BackendVersion(name=n, version=importlib.metadata.version(n))
            for n in ("numpy", "op_infer", "scipy", "trade-study")
        ),
        commit=source,
    )


def prior(key: RandomKey) -> Mapping[str, ArrayLike]:
    """Generate the standard-Normal prior with the addressed parameter stream."""
    return {"theta": key.numpy_generator().normal()}


def simulator(theta: Mapping[str, ArrayLike], key: RandomKey) -> ArrayLike:
    """Generate one Normal observation with known unit noise variance."""
    return np.asarray(
        [float(np.asarray(theta["theta"])) + key.numpy_generator().normal()]
    )


def correct(data: ArrayLike, key: RandomKey) -> SBCFit:
    """Draw independently from the conjugate Normal posterior, without fitting."""
    return SBCFit(
        {
            "theta": key.numpy_generator().normal(
                float(np.asarray(data)[0]) / 2, np.sqrt(0.5), 1000
            )
        },
        {},
    )


def ignores_data(data: ArrayLike, key: RandomKey) -> SBCFit:
    """Deliberately return the prior; parameter ranks alone cannot identify it."""
    del data
    return SBCFit(
        {"theta": key.numpy_generator().normal(size=1000)}, {"fault": "data ignored"}
    )


def quantities() -> dict[str, SBCEstimand | SBCDataQuantity]:
    """Declare parameter, data likelihood and tied data-quantity ranks separately."""
    return {
        "theta": SBCEstimand(lambda p: p["theta"], prior_sd=1.0),
        "log_likelihood": SBCDataQuantity(
            lambda p, y: norm.logpdf(np.asarray(y)[0], loc=p["theta"])
        ),
        "constant": SBCDataQuantity(
            lambda p, _y: np.zeros_like(p["theta"]), atoms=True
        ),
    }


def run(directory: Path, *, broken: bool = False, count: int = 1000) -> None:
    """Use one prespecified bank and source-matched analytic target declaration."""
    target = reference("theta~Normal(0,1); y|theta~Normal(theta,1)")
    base = provenance().model_copy(
        update={
            "prior": reference("theta~Normal(0,1)"),
            "design": reference("one scalar observation"),
            "simulator": reference("Normal(theta,1)"),
            "target": LikelihoodTargetReference(
                kind="analytic",
                intended=target,
                evaluated=target,
                qualification=Qualification(
                    status="unqualified",
                    scope=target,
                    reason="Analytic test fixture",
                    evidence=(),
                ),
            ),
            "numerical": None,
            "commit": reference("data-SBC Gaussian/constant/fault fixture-v1"),
            "estimator_settings": reference(
                "1000 iid conjugate-posterior draws; seed71; broken=" + str(broken)
            ),
            "estimator_stage": "exact-reference-control",
        }
    )
    run_sbc(
        prior,
        simulator,
        ignores_data if broken else correct,
        estimands=quantities(),
        observed=np.asarray([1000.0]),
        directory=directory,
        replicate_ids=list(range(count)),
        seed=71,
        provenance=base,
    )


def main() -> None:
    """Retain both fixed 1000-replicate controls and their complete readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for name, broken in (("correct", False), ("ignored-data", True)):
        bank = directory / name
        run(bank, broken=broken)
        pits, contraction, diagnostics = load_replicates(bank)
        summaries[name] = aggregate(pits, contraction, n_failed=diagnostics["n_failed"])
    (directory / "summary.json").write_text(json.dumps(summaries, indent=2))
    good, bad = summaries["correct"], summaries["ignored-data"]
    passed = (
        not good["underpowered"]
        and good["n_flagged"] == 0
        and not bad["estimands"]["theta"]["flagged"]
        and bad["estimands"]["log_likelihood"]["flagged"]
        and not bad["estimands"]["constant"]["flagged"]
    )
    if not passed:
        msg = "Fixed data-dependent calibration controls failed"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
