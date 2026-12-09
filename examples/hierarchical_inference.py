"""Fixed-work native NUTS/SBC for a two-level Normal model, with exact references.

Run with numpyro, diagnostics and study extras. Compiling the complete native MCMC call
never reuses adaptation: every addressed fit performs its complete warmup. Raw
inputs, draws and sampler statistics precede diagnostics. This is synthetic CPU
float64 qualification, not a certificate for another hierarchical model.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from scipy.integrate import quad
from scipy.stats import norm

from op_infer.adapters.arviz import diagnose_mcmc
from op_infer.adapters.numpyro import numpyro_backend_versions
from op_infer.adapters.rng import jax_key
from op_infer.calibrate import aggregate, gate, load_replicates
from op_infer.hierarchy import NormalHierarchy
from op_infer.posterior import (
    ArtifactReference,
    Coordinate,
    LikelihoodTargetReference,
    Posterior,
    Provenance,
    Qualification,
    SampledVariable,
)
from op_infer.priors import Normal
from op_infer.rng import RandomKey, SimulationStreams
from op_infer.sbc import SBCEstimand, SBCFit, run_sbc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

HIERARCHY = NormalHierarchy(
    name="effect", size=6, location=Normal(), log_scale=Normal(loc=-0.7, scale=0.25)
)
NOISE = 0.5
BLEEDS = 2
CONTROLS = {
    "warmup": 512,
    "samples": 1024,
    "chains": 2,
    "target_accept": 0.95,
    "max_tree_depth": 10,
    "dense_mass": True,
    "chain_method": "sequential",
    "jit_model_args": True,
    "complete_native_run_jitted": True,
    "init_strategy": "native init_to_uniform(radius=2.0)",
    "backend": "cpu",
    "dtype": "float64",
    "progress_bar": False,
    "thinning": 1,
    "fresh_adaptation_each_fit": True,
    "rank_rhat_max": 1.05,
    "bulk_and_tail_ess_min": 100.0,
    "divergences_max": 0,
    "reference_mean_max_mcse": 6.0,
    "reference_mcse": (
        "sqrt(reference variance / min(rank bulk ESS, tail ESS)); "
        "diagnostic approximation, not a bound"
    ),
    "sbc_power_floor": 1000,
    "sbc_bins": 20,
    "sbc_alpha": 0.05,
    "sbc_max_failed_fraction": 0.05,
    "sbc_max_flagged": 0,
}


def reference(value: object, kind: str) -> ArtifactReference:
    """Hash portable controls without inventing a second provenance schema."""
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True, allow_nan=False).encode(), kind=kind
    )


def save(path: Path, value: object) -> None:
    """Persist JSON before the next potentially failing numerical operation."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_reference() -> ArtifactReference:
    """Bind example, package and native inference implementation source files."""
    files = [Path(__file__)]
    for module in (
        "op_infer.hierarchy",
        "op_infer.priors",
        "op_infer.sbc",
        "op_infer.adapters.arviz",
        "op_infer.adapters.rng",
        "numpyro.infer.mcmc",
        "numpyro.infer.hmc",
    ):
        file = importlib.import_module(module).__file__
        if file is None:
            msg = f"Missing source for {module}"
            raise RuntimeError(msg)
        files.append(Path(file))
    return reference(
        {
            str(p): ArtifactReference.from_bytes(p.read_bytes(), kind="source").digest
            for p in files
        },
        "hierarchical-qualification-source-v1",
    )


def provenance(
    data: np.ndarray[Any, Any], key: RandomKey, source: ArtifactReference
) -> Provenance:
    """Record the analytic physical target and complete caller-owned native fit."""
    target = reference(
        {
            "hierarchy": HIERARCHY.model_dump(),
            "noise": NOISE,
            "bleeds": BLEEDS,
            "data": data.tolist(),
            "coordinates": "noncentred scalar Normal sites",
        },
        "hierarchical-normal-target-v1",
    )
    return Provenance(
        schema_version=1,
        prior=HIERARCHY.reference,
        design=reference(data.tolist(), "observations-v1"),
        simulator=reference(
            {"law": "Normal(effect_i,noise)", "noise": NOISE}, "simulator-v1"
        ),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Synthetic fixture qualification is recorded separately",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="synthetic-hierarchical-native-nuts",
        estimator_settings=reference(
            {"settings": CONTROLS, "key": key.model_dump()}, "native-nuts-v1"
        ),
        backend_versions=numpyro_backend_versions(),
        commit=source,
    )


def model(data: Any) -> None:  # noqa: ANN401 -- native JAX model boundary
    """Lower declared scalar priors, decode effects and use native Normal data law."""
    sites = {
        name: numpyro.sample(name, law)
        for name, law in HIERARCHY.latent_prior.numpyro_sites().items()
    }
    effects = HIERARCHY.decode(sites)
    distribution = importlib.import_module("numpyro.distributions")
    numpyro.sample("observed", distribution.Normal(effects[:, None], NOISE), obs=data)


def reference_moments(
    data: np.ndarray[Any, Any], tolerance: float
) -> dict[str, object]:
    """Integrate log-scale only after analytic Gaussian marginalization.

    The six individual means have covariance v I + 11' after integrating the
    Normal population mean, with v = exp(2 log_scale) + noise^2/bleeds. These
    independent one-dimensional quadratures do not use the sampled latent model.
    Native quadrature error estimates are retained, not promoted to bounds.
    """
    means = data.mean(axis=1)
    count = len(means)
    variance = NOISE**2 / BLEEDS
    center = float(means.mean())
    squared = float(np.square(means - center).sum())

    def terms(log_scale: float) -> tuple[float, float, float, float, float]:
        log_v = float(np.logaddexp(2 * log_scale, np.log(variance)))
        log_total = float(np.logaddexp(log_v, np.log(count)))
        mu_mean = float(means.sum() * np.exp(-log_total))
        mu_var = float(np.exp(log_v - log_total))
        weight = float(-np.expm1(np.log(variance) - log_v))
        effect_mean = weight * float(means[0]) + (1 - weight) * mu_mean
        effect_var = variance * weight + (1 - weight) ** 2 * mu_var
        log_density = float(norm.logpdf(log_scale, loc=-0.7, scale=0.25)) - 0.5 * (
            (count - 1) * log_v
            + log_total
            + squared * np.exp(-log_v)
            + count * center**2 * np.exp(-log_total)
        )
        return log_density, mu_mean, mu_var, effect_mean, effect_var

    shift = terms(-0.7)[0]

    def integrand(value: float, quantity: str, order: int) -> float:
        log_density, mean, variance_mu, effect_mean, variance_effect = terms(value)
        moment = 1.0
        if quantity == "effect_location":
            moment = mean if order == 1 else variance_mu + mean**2
        elif quantity == "effect_log_scale":
            moment = value**order
        elif quantity == "individual_0":
            moment = effect_mean if order == 1 else variance_effect + effect_mean**2
        return float(np.exp(log_density - shift) * moment)

    normalizer, normalizer_error = quad(
        integrand,
        -np.inf,
        np.inf,
        args=("normalizer", 0),
        epsabs=tolerance,
        epsrel=tolerance,
    )
    rows = {}
    for name in ("effect_location", "effect_log_scale", "individual_0"):
        first, error1 = quad(
            integrand,
            -np.inf,
            np.inf,
            args=(name, 1),
            epsabs=tolerance,
            epsrel=tolerance,
        )
        second, error2 = quad(
            integrand,
            -np.inf,
            np.inf,
            args=(name, 2),
            epsabs=tolerance,
            epsrel=tolerance,
        )
        mean = first / normalizer
        rows[name] = {
            "mean": mean,
            "variance": second / normalizer - mean**2,
            "raw_integrals": [first, second],
            "quad_errors": [error1, error2],
        }
    return {
        "normalizer": normalizer,
        "normalizer_error": normalizer_error,
        "log_shift": shift,
        "tolerance": tolerance,
        "quantities": rows,
    }


class Estimator:
    """Own native compilation while retaining fresh addressed fits and diagnostics."""

    def __init__(self, directory: Path, source: ArtifactReference) -> None:
        """Create the native sampler; do not warm up or transfer adaptation."""
        self.directory, self.source = directory, source

        def native_fit(key: Any, data: Any) -> Any:  # noqa: ANN401 -- native JAX boundary
            infer = importlib.import_module("numpyro.infer")
            native = infer.MCMC(
                infer.NUTS(
                    model,
                    dense_mass=True,
                    target_accept_prob=0.95,
                    max_tree_depth=10,
                    init_strategy=infer.init_to_uniform(radius=2.0),
                ),
                num_warmup=512,
                num_samples=1024,
                num_chains=2,
                chain_method="sequential",
                thinning=1,
                progress_bar=False,
                jit_model_args=True,
            )
            native.run(
                key,
                data,
                extra_fields=(
                    "diverging",
                    "accept_prob",
                    "num_steps",
                    "potential_energy",
                ),
            )
            return native.get_samples(group_by_chain=True), native.get_extra_fields(
                group_by_chain=True
            )

        self.native_fit = native_fit
        self.fit = jax.jit(native_fit)

    def __call__(  # noqa: PLR0915 -- retain raw fits before all qualification decisions
        self, observed: ArrayLike, key: RandomKey
    ) -> SBCFit:
        """Retain every raw fit before deciding adequacy; never retry a bad fit."""
        start = time.monotonic()
        data = np.asarray(observed, dtype=np.float64)
        path = self.directory / f"fit-{key.index:08d}"
        path.mkdir()
        fit_provenance = provenance(data, key, self.source)
        save(path / "plan.json", fit_provenance.model_dump(mode="json"))
        np.save(path / "observed.npy", data)
        streams = SimulationStreams(seed=key.seed, index=key.index)
        truth = prior_sampler(streams.parameters)
        save(path / "truth.json", {n: float(np.asarray(v)) for n, v in truth.items()})
        expected = simulator(truth, streams.simulation)
        if not np.array_equal(data, expected):
            msg = "SBC data do not match the declared simulation streams"
            raise ValueError(msg)

        refs = [reference_moments(data, tolerance) for tolerance in (1e-9, 1e-11)]
        save(path / "independent-references.json", refs)
        native_samples, native_stats = self.fit(jax_key(key), jnp.asarray(data))
        cast("Any", np.savez)(
            path / "samples.npz",
            **{n: np.asarray(v) for n, v in native_samples.items()},
        )
        cast("Any", np.savez)(
            path / "sampler-stats.npz",
            **{n: np.asarray(v) for n, v in native_stats.items()},
        )
        variables = dict(native_samples)
        variables["individual_0"] = HIERARCHY.decode(native_samples)[..., 0]
        posterior = Posterior(
            draws=tuple(SampledVariable(n, v) for n, v in variables.items()),
            coordinates=(
                Coordinate(name="chain", labels=(0, 1)),
                Coordinate(name="draw", labels=tuple(range(1024))),
            ),
            sample_stats=tuple(SampledVariable(n, v) for n, v in native_stats.items()),
            provenance=fit_provenance,
        )
        diagnostics = diagnose_mcmc(
            posterior,
            quantities=tuple(variables),
            definition=reference(
                "all scalar latent sites and physical individual0",
                "diagnostics-definition-v1",
            ),
            to_numpy=np.asarray,
        )
        save(path / "diagnostics.json", diagnostics.model_dump(mode="json"))
        good = not bool(np.asarray(native_stats["diverging"]).any())
        effective: list[float] = []
        named = {}
        for quantity in diagnostics.quantities:
            component = quantity.components[0]
            values = (component.rank_rhat, component.bulk_ess, component.tail_ess)
            available = all(
                item.status == "available" and item.value is not None for item in values
            )
            if not available:
                good = False
                continue
            rhat, bulk, tail = (cast("float", item.value) for item in values)
            effective.extend((bulk, tail))
            named[quantity.name] = min(bulk, tail)
            good = good and rhat <= 1.05 and min(bulk, tail) >= 100
        comparison = {}
        for name in ("effect_location", "effect_log_scale", "individual_0"):
            a = cast("dict[str, Any]", refs[0]["quantities"])[name]
            b = cast("dict[str, Any]", refs[1]["quantities"])[name]
            refined = (
                abs(a["mean"] - b["mean"]) <= 1e-7
                and abs(a["variance"] - b["variance"]) <= 1e-7
            )
            sample_values = np.asarray(variables[name])
            mean = float(sample_values.mean())
            mcse = (
                float(np.sqrt(b["variance"] / named[name])) if name in named else None
            )
            agrees = mcse is not None and abs(mean - b["mean"]) <= 6 * mcse + 1e-7
            comparison[name] = {
                "mean": mean,
                "reference": b,
                "mcse_estimate": mcse,
                "refinement_pass": refined,
                "within_6mcse": agrees,
            }
            good = good and refined and agrees
        summary = {
            "adequate": bool(good),
            "seconds": time.monotonic() - start,
            "divergences": int(np.asarray(native_stats["diverging"]).sum()),
            "independent_reference_comparison": comparison,
        }
        save(path / "summary.json", summary)
        print(  # noqa: T201 -- intermediate qualification logging
            f"fit={key.index} adequate={good} seconds={summary['seconds']:.3f}",
            file=sys.stderr,
            flush=True,
        )
        return SBCFit(
            draws={n: np.asarray(v).reshape(-1) for n, v in variables.items()},
            diagnostics=summary,
            kind="mcmc",
            adequate=bool(good),
            effective_sample_size=min(effective) if effective else 0.0,
        )


def prior_sampler(key: RandomKey) -> Mapping[str, ArrayLike]:
    """Generate exactly the declared independent latent Normal coordinates."""
    return HIERARCHY.latent_prior.sample(key)


def simulator(truth: Mapping[str, ArrayLike], key: RandomKey) -> ArrayLike:
    """Generate independent native Normal bleeds for each physical individual."""
    effects = np.asarray(HIERARCHY.decode(truth))
    return key.numpy_generator().normal(
        effects[:, None], NOISE, (HIERARCHY.size, BLEEDS)
    )


def main() -> None:
    """Run the complete planned fixed-work bank and retain failed gate outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replicates", type=int, default=1100)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")
    args.directory.mkdir(parents=True, exist_ok=False)
    cast("Any", jax.config).update("jax_enable_x64", True)  # noqa: FBT003 -- native configuration API
    source = source_reference()
    save(
        args.directory / "plan.json",
        {
            "controls": CONTROLS,
            "replicates": args.replicates,
            "source": source.model_dump(),
            "hierarchy": HIERARCHY.model_dump(),
            "seed": 20261209,
        },
    )
    initial = np.zeros((HIERARCHY.size, BLEEDS))
    base = provenance(initial, RandomKey(seed=20261209, stream="bank"), source)
    estimator = Estimator(args.directory, source)
    estimands = {
        "effect_location": SBCEstimand(lambda p: p["effect_location"], prior_sd=1.0),
        "effect_log_scale": SBCEstimand(lambda p: p["effect_log_scale"], prior_sd=0.25),
        "individual_0": SBCEstimand(
            lambda p: (
                np.asarray(HIERARCHY.decode(p))[..., 0]
                if "individual_0" not in p
                else p["individual_0"]
            ),
            prior_sd=float(np.sqrt(1 + np.exp(-1.4 + 2 * 0.25**2))),
        ),
    }
    execution = run_sbc(
        prior_sampler,
        simulator,
        estimator,
        estimands=estimands,
        observed=initial,
        directory=args.directory / "sbc",
        replicate_ids=tuple(range(args.replicates)),
        seed=20261209,
        provenance=base,
    )
    pits, contractions, failed = load_replicates(args.directory / "sbc")
    if not pits:
        save(
            args.directory / "report.json",
            {
                "execution": vars(execution),
                "failed": failed,
                "passed": False,
                "reason": "No successful fits; no calibration summary exists",
            },
        )
        raise SystemExit(1)
    report = aggregate(
        pits,
        contractions,
        bins=20,
        power_floor=1000,
        alpha=0.05,
        n_failed=failed["n_failed"],
    )
    verdict = gate(report, max_flagged=0, max_failed_fraction=0.05)
    save(
        args.directory / "report.json",
        {"execution": vars(execution), "aggregate": report, "gate": verdict},
    )
    print(json.dumps(verdict), flush=True)  # noqa: T201
    if not verdict["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
