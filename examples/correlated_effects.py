"""Simulation-based calibration of correlated individual effects with NUTS.

Each individual has a growth rate and a clearance rate, correlated across the
population, and a few noisy measurements of each. Install the numpyro,
diagnostics and study extras, then run

    python examples/correlated_effects.py NEW_DIRECTORY --replicates 1100

The bank draws truths from the prior, so it checks the declared hierarchy and the
sampler together. It is a check of this small synthetic model only.
"""

from __future__ import annotations

import argparse
import importlib
import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro

from op_infer.adapters.numpyro import numpyro_backend_versions
from op_infer.adapters.rng import jax_key
from op_infer.calibrate import aggregate, gate, load_replicates
from op_infer.hierarchy import CorrelatedEffect, CorrelatedNormalHierarchy
from op_infer.posterior import (
    ArtifactReference,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.priors import Normal
from op_infer.sbc import SBCEstimand, SBCFit, run_sbc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

    from op_infer.rng import RandomKey

NOISE = 0.3
REPEATS = 3
SEED = 20261231
QUANTITIES = ("correlation", "growth_log_scale", "clearance_0")
CONTROLS = {"warmup": 500, "samples": 500, "chains": 2, "target_accept": 0.9}


def hierarchy(size: int) -> CorrelatedNormalHierarchy:
    """Declare two correlated effects for ``size`` individuals."""
    return CorrelatedNormalHierarchy(
        name="host",
        size=size,
        concentration=2.0,
        effects=tuple(
            CorrelatedEffect(
                name=name,
                location=Normal(loc=0.0, scale=1.0),
                log_scale=Normal(loc=-0.5, scale=0.3),
            )
            for name in ("growth", "clearance")
        ),
    )


def quantity(
    declaration: CorrelatedNormalHierarchy, name: str, values: Mapping[str, Any]
) -> Any:  # noqa: ANN401
    """Compute a reported quantity from latent sites, or read a stored draw."""
    if name in values:
        return values[name]
    if name == "correlation":
        return declaration.correlation_cholesky(values)[..., 1, 0]
    if name == "growth_log_scale":
        return values["host_growth_log_scale"]
    return declaration.decode(values)[..., 0, 1]


def simulate(
    declaration: CorrelatedNormalHierarchy,
    truth: Mapping[str, ArrayLike],
    key: RandomKey,
) -> np.ndarray[Any, Any]:
    """Draw measurements with shape ``(individuals, effects, repeats)``."""
    effects = np.asarray(declaration.decode(truth))[..., None]
    return key.numpy_generator().normal(effects, NOISE, (*effects.shape[:-1], REPEATS))


def model(declaration: CorrelatedNormalHierarchy, data: Any) -> None:  # noqa: ANN401
    """Sample the scalar sites, decode them and score the measurements."""
    sites = {
        name: numpyro.sample(name, law)
        for name, law in declaration.latent_prior.numpyro_sites().items()
    }
    effects = declaration.decode(sites)[..., None]
    distributions = importlib.import_module("numpyro.distributions")
    numpyro.sample("observed", distributions.Normal(effects, NOISE), obs=data)


class Estimator:
    """Run one freshly adapted NUTS fit per data set with one compiled program."""

    def __init__(self, declaration: CorrelatedNormalHierarchy) -> None:
        """Compile on first use; no adaptation is carried between fits."""
        infer = importlib.import_module("numpyro.infer")
        diagnostics = importlib.import_module("numpyro.diagnostics")
        self._rhat, self._ess = (
            diagnostics.split_gelman_rubin,
            (diagnostics.effective_sample_size),
        )

        def fit(key: Any, data: Any) -> Any:  # noqa: ANN401
            sampler = infer.MCMC(
                infer.NUTS(
                    partial(model, declaration),
                    target_accept_prob=CONTROLS["target_accept"],
                ),
                num_warmup=CONTROLS["warmup"],
                num_samples=CONTROLS["samples"],
                num_chains=CONTROLS["chains"],
                chain_method="sequential",
                progress_bar=False,
                jit_model_args=True,
            )
            sampler.run(key, data)
            draws = sampler.get_samples(group_by_chain=True)
            return (
                {name: quantity(declaration, name, draws) for name in QUANTITIES},
                sampler.get_extra_fields(group_by_chain=True)["diverging"],
            )

        self._fit = jax.jit(fit)

    def __call__(self, observed: ArrayLike, key: RandomKey) -> SBCFit:
        """Fit once; failed diagnostics are recorded as inadequate, not retried."""
        draws, diverging = self._fit(jax_key(key), jnp.asarray(observed))
        draws = {name: np.asarray(value) for name, value in draws.items()}
        rhat = max(float(self._rhat(value)) for value in draws.values())
        ess = min(float(self._ess(value)) for value in draws.values())
        divergences = int(np.asarray(diverging).sum())
        adequate = bool(divergences <= 5 and rhat <= 1.05 and ess >= 100)
        return SBCFit(
            draws={name: value.reshape(-1) for name, value in draws.items()},
            diagnostics={"divergences": divergences, "split_rhat": rhat, "ess": ess},
            kind="mcmc",
            adequate=adequate,
            effective_sample_size=ess,
        )


def provenance(declaration: CorrelatedNormalHierarchy) -> Provenance:
    """Identify the prior, data law, sampler settings and this source file."""

    def reference(value: object, kind: str) -> ArtifactReference:
        return ArtifactReference.from_bytes(
            json.dumps(value, sort_keys=True).encode(), kind=kind
        )

    law = {"law": "Normal(effect, noise)", "noise": NOISE, "repeats": REPEATS}
    target = reference(
        {"hierarchy": declaration.model_dump(mode="json"), **law},
        "correlated-effects-target-v1",
    )
    return Provenance(
        schema_version=1,
        prior=declaration.reference,
        design=reference({"size": declaration.size}, "design-v1"),
        simulator=reference(law, "simulator-v1"),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="The calibration bank is the qualification",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="correlated-effects-nuts",
        estimator_settings=reference(CONTROLS, "native-nuts-v1"),
        backend_versions=numpyro_backend_versions(),
        commit=ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source"),
    )


def main() -> None:
    """Run the planned bank and report the calibration gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replicates", type=int, default=1100)
    parser.add_argument("--size", type=int, default=8)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    args.directory.mkdir(parents=True, exist_ok=False)
    cast("Any", jax.config).update("jax_enable_x64", True)  # noqa: FBT003
    declaration = hierarchy(args.size)
    shape = declaration.concentration
    execution = run_sbc(
        declaration.latent_prior.sample,
        partial(simulate, declaration),
        Estimator(declaration),
        estimands={
            name: SBCEstimand(partial(quantity, declaration, name), prior_sd=sd)
            for name, sd in (
                ("correlation", float(1 / np.sqrt(2 * shape + 1))),
                ("growth_log_scale", 0.3),
                ("clearance_0", float(np.sqrt(1 + np.exp(-1.0 + 2 * 0.3**2)))),
            )
        },
        observed=np.zeros((args.size, 2, REPEATS)),
        directory=args.directory / "sbc",
        replicate_ids=tuple(range(args.replicates)),
        seed=SEED,
        provenance=provenance(declaration),
    )
    pits, contractions, failed = load_replicates(args.directory / "sbc")
    report = aggregate(
        pits,
        contractions,
        bins=20,
        power_floor=1000,
        alpha=0.05,
        n_failed=failed["n_failed"],
    )
    verdict = gate(report, max_flagged=0, max_failed_fraction=0.05)
    (args.directory / "report.json").write_text(
        json.dumps(
            {"execution": vars(execution), "aggregate": report, "gate": verdict},
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(verdict))  # noqa: T201
    if not verdict["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
