"""One versus two independent cross-sectional surveys of log-normal waning.

Use native NUTS and independent refined two-dimensional quadrature. Survey
probabilities use the analytic population CDF, so integration noise does not
change the likelihood target. A separate fixed iid indicator bank illustrates
population integration error. This is a synthetic design example only.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from hierarchical_inference import reference, save, source_reference
from scipy.integrate import simpson
from scipy.special import expit, log_expit, log_ndtr
from scipy.stats import norm

from op_infer.adapters.arviz import diagnose_mcmc
from op_infer.adapters.numpyro import numpyro_backend_versions
from op_infer.adapters.rng import jax_key
from op_infer.hierarchy import population_indicator_mean
from op_infer.posterior import (
    ArtifactReference,
    Coordinate,
    LikelihoodTargetReference,
    Posterior,
    Provenance,
    Qualification,
    SampledVariable,
)
from op_infer.rng import RandomKey

TIMES = np.asarray([4.0, 12.0])
SIZES = np.asarray([1000, 1000], dtype=np.int64)
TRUTH = {"attack": 0.65, "waning_location": -1.2}
WANING_SD = 0.6
CONTROLS = {
    "warmup": 1024,
    "samples": 2048,
    "chains": 2,
    "target_accept": 0.95,
    "max_tree_depth": 10,
    "dense_mass": True,
    "init_uniform_radius": 2.0,
    "chain_method": "sequential",
    "thinning": 1,
    "progress_bar": False,
    "rank_rhat_max": 1.05,
    "bulk_tail_ess_min": 100,
    "divergences_max": 0,
    "grid_refinement_moment_tolerance": 1e-6,
    "grid_controls": [[801, False], [1601, False], [1601, True]],
    "reference_mean_max_estimated_mcse": 6.0,
    "one_survey_attack_waning_correlation_min": 0.7,
    "two_vs_one_variance_ratio_max_each_quantity": 0.5,
    "population_iid_draws": 100000,
    "population_max_empirical_mcse": 6.0,
    "precision": "CPU float64",
}


def model(times: Any, sizes: Any, positives: Any) -> None:  # noqa: ANN401 -- native JAX model
    """Score binomial surveys against the analytic population-marginal survival."""
    law = importlib.import_module("numpyro.distributions")
    attack_logit = numpyro.sample("attack_logit", law.Normal(0.0, 1.5))
    location = numpyro.sample("waning_location", law.Normal(-1.2, 0.8))
    log_probability = jax.nn.log_sigmoid(attack_logit) + jax.scipy.special.log_ndtr(
        (jnp.log(jnp.log(10.0) / times) - location) / WANING_SD
    )
    logits = log_probability - jnp.log(-jnp.expm1(log_probability))
    # Exact integer counts represented in the likelihood's floating dtype avoid
    # the older JAX/NumPyro integer-tangent (float0) boundary during autodiff.
    native_sizes = jnp.asarray(sizes, dtype=logits.dtype)
    native_observed = jnp.asarray(positives, dtype=logits.dtype)
    numpyro.sample(
        "observed",
        law.Binomial(total_count=native_sizes, logits=logits),
        obs=native_observed,
    )


def grid_reference(
    times: np.ndarray[Any, Any],
    positives: np.ndarray[Any, Any],
    size: int,
    *,
    extended: bool = False,
) -> dict[str, object]:
    """Independently integrate physical posterior moments on two refined domains."""
    a = np.linspace(-10 if extended else -9, 10 if extended else 9, size)
    mu = np.linspace(-7 if extended else -6, 4 if extended else 3, size)
    av, mv = np.meshgrid(a, mu, indexing="ij")
    log_density = norm.logpdf(av, loc=0, scale=1.5) + norm.logpdf(
        mv, loc=-1.2, scale=0.8
    )
    for time, count in zip(times, positives, strict=True):
        log_p = log_expit(av) + log_ndtr((np.log(np.log(10.0) / time) - mv) / WANING_SD)
        log_density += count * log_p + (1000 - count) * np.log(-np.expm1(log_p))
    shift = float(log_density.max())
    density = np.exp(log_density - shift)

    def integral(values: np.ndarray[Any, Any]) -> float:
        return float(simpson(simpson(density * values, x=mu, axis=1), x=a))

    z = integral(np.ones_like(density))
    attack = expit(av)
    mean_a, mean_mu = integral(attack) / z, integral(mv) / z
    var_a = integral(attack**2) / z - mean_a**2
    var_mu = integral(mv**2) / z - mean_mu**2
    covariance = integral(attack * mv) / z - mean_a * mean_mu
    return {
        "grid_size": size,
        "bounds": [[float(a[0]), float(a[-1])], [float(mu[0]), float(mu[-1])]],
        "normalizer": z,
        "log_shift": shift,
        "attack": {"mean": mean_a, "variance": var_a},
        "waning_location": {"mean": mean_mu, "variance": var_mu},
        "correlation": float(covariance / np.sqrt(var_a * var_mu)),
    }


def fit(
    directory: Path,
    count: int,
    positives: np.ndarray[Any, Any],
    source: ArtifactReference,
) -> dict[str, object]:
    """Retain one fixed-work native fit and independent references before gating."""
    path = directory / f"surveys-{count}"
    path.mkdir()
    times, sizes, data = TIMES[:count], SIZES[:count], positives[:count]
    key = RandomKey(seed=20261209, stream="survey.native-nuts", index=count)
    target = reference(
        {
            "times": times.tolist(),
            "sizes": sizes.tolist(),
            "data": data.tolist(),
            "prior": "attack_logit~Normal(0,1.5); waning_location~Normal(-1.2,.8)",
            "population": (
                "lognormal waning sd=.6; initial titer10; cutoff1; uninfected titer0"
            ),
        },
        "survey-target-v1",
    )
    base = Provenance(
        schema_version=1,
        prior=reference(
            "logit-normal attack and Normal log-waning-location", "prior-v1"
        ),
        design=reference(
            {"times": times.tolist(), "sizes": sizes.tolist(), "data": data.tolist()},
            "survey-design-v1",
        ),
        simulator=reference(
            {"truth": TRUTH, "law": "independent cross-sectional Binomial"},
            "survey-simulator-v1",
        ),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Synthetic fixture checks recorded separately",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="synthetic-survey-native-nuts",
        estimator_settings=reference(
            {"controls": CONTROLS, "key": key.model_dump()}, "survey-nuts-v1"
        ),
        backend_versions=numpyro_backend_versions(),
        commit=source,
    )
    save(path / "plan.json", base.model_dump(mode="json"))
    np.savez(path / "observations.npz", times=times, sizes=sizes, positives=data)
    references = [
        grid_reference(times, data, n, extended=extended)
        for n, extended in ((801, False), (1601, False), (1601, True))
    ]
    save(path / "independent-references.json", references)
    infer = importlib.import_module("numpyro.infer")
    native = infer.MCMC(
        infer.NUTS(
            model,
            dense_mass=True,
            target_accept_prob=0.95,
            max_tree_depth=10,
            init_strategy=infer.init_to_uniform(radius=2.0),
        ),
        num_warmup=1024,
        num_samples=2048,
        num_chains=2,
        chain_method="sequential",
        thinning=1,
        progress_bar=False,
    )
    native.run(
        jax_key(key),
        jnp.asarray(times),
        jnp.asarray(sizes),
        jnp.asarray(data),
        extra_fields=("diverging", "accept_prob", "potential_energy", "num_steps"),
    )
    samples = native.get_samples(group_by_chain=True)
    stats = native.get_extra_fields(group_by_chain=True)
    cast("Any", np.savez)(
        path / "samples.npz", **{n: np.asarray(v) for n, v in samples.items()}
    )
    cast("Any", np.savez)(
        path / "sampler-stats.npz", **{n: np.asarray(v) for n, v in stats.items()}
    )
    samples["attack"] = jax.nn.sigmoid(samples["attack_logit"])
    posterior = Posterior(
        draws=tuple(SampledVariable(n, v) for n, v in samples.items()),
        coordinates=(
            Coordinate(name="chain", labels=(0, 1)),
            Coordinate(name="draw", labels=tuple(range(2048))),
        ),
        sample_stats=tuple(SampledVariable(n, v) for n, v in stats.items()),
        provenance=base,
    )
    diagnostics = diagnose_mcmc(
        posterior,
        quantities=tuple(samples),
        definition=reference(
            "native latents plus physical attack probability", "survey-diagnostics-v1"
        ),
        to_numpy=np.asarray,
    )
    save(path / "diagnostics.json", diagnostics.model_dump(mode="json"))
    good = not bool(np.asarray(stats["diverging"]).any())
    ess = {}
    for quantity in diagnostics.quantities:
        component = quantity.components[0]
        items = (component.rank_rhat, component.bulk_ess, component.tail_ess)
        if not all(x.status == "available" and x.value is not None for x in items):
            good = False
            continue
        rhat, bulk, tail = (cast("float", x.value) for x in items)
        ess[quantity.name] = min(bulk, tail)
        good = good and rhat <= 1.05 and min(bulk, tail) >= 100
    rows = {}
    for name in ("attack", "waning_location"):
        refs = [cast("dict[str,float]", r[name]) for r in references]
        refined = all(
            abs(r[moment] - refs[-1][moment]) <= 1e-6
            for r in refs[:-1]
            for moment in ("mean", "variance")
        )
        values = np.asarray(samples[name]).reshape(-1)
        mean = float(values.mean())
        mcse = float(np.sqrt(refs[-1]["variance"] / ess[name])) if name in ess else None
        agrees = mcse is not None and abs(mean - refs[-1]["mean"]) <= 6 * mcse + 1e-6
        rows[name] = {
            "mean": mean,
            "variance": float(values.var()),
            "interval90": np.quantile(values, [0.05, 0.95]).tolist(),
            "reference": refs[-1],
            "estimated_mcse": mcse,
            "refinement_pass": refined,
            "mean_agrees": agrees,
        }
        good = good and refined and agrees
    correlation = float(
        np.corrcoef(
            np.asarray(samples["attack"]).reshape(-1),
            np.asarray(samples["waning_location"]).reshape(-1),
        )[0, 1]
    )
    reference_correlation = cast("float", references[-1]["correlation"])
    correlation_refined = all(
        abs(cast("float", row["correlation"]) - reference_correlation) <= 1e-6
        for row in references[:-1]
    )
    good = good and correlation_refined
    result = {
        "reference_correlation": reference_correlation,
        "correlation_refinement_pass": correlation_refined,
        "adequate": bool(good),
        "quantities": rows,
        "correlation": correlation,
        "divergences": int(np.asarray(stats["diverging"]).sum()),
    }
    save(path / "summary.json", result)
    return result


def main() -> None:
    """Generate once, compare nested survey designs, and retain all gate results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    cast("Any", jax.config).update("jax_enable_x64", True)  # noqa: FBT003 -- native config API
    source = reference(
        {
            "example": ArtifactReference.from_bytes(
                Path(__file__).read_bytes(), kind="source"
            ).digest,
            "dependencies": source_reference().digest,
        },
        "survey-source-v1",
    )
    probability = TRUTH["attack"] * norm.cdf(
        (np.log(np.log(10.0) / TIMES) - TRUTH["waning_location"]) / WANING_SD
    )
    key = RandomKey(seed=20261209, stream="survey.synthetic")
    positives = key.numpy_generator().binomial(SIZES, probability)
    save(
        args.directory / "plan.json",
        {
            "controls": CONTROLS,
            "source": source.model_dump(),
            "truth": TRUTH,
            "times": TIMES.tolist(),
            "sizes": SIZES.tolist(),
            "probability": probability.tolist(),
            "positive": positives.tolist(),
            "key": key.model_dump(),
            "missingness": "none; independent samples at each time",
        },
    )
    population_key = RandomKey(seed=20261209, stream="survey.population-integration")
    waning = population_key.numpy_generator().lognormal(
        TRUTH["waning_location"], WANING_SD, 100000
    )
    np.save(args.directory / "population-waning.npy", waning)
    population = []
    integration_good = True
    for time in TIMES:
        indicators = waning * time < np.log(10.0)
        np.save(args.directory / f"population-indicator-time-{time}.npy", indicators)
        estimate = population_indicator_mean(
            indicators,
            draws=ArtifactReference.from_bytes(
                waning.tobytes(), kind="population-draws-v1"
            ),
            observable=reference(
                {"time": float(time), "rule": "lambda*time < log(10)"},
                "population-observable-v1",
            ),
        )
        exact = float(
            norm.cdf(
                (np.log(np.log(10.0) / time) - TRUTH["waning_location"]) / WANING_SD
            )
        )
        passed = abs(estimate.estimate - exact) <= 6 * estimate.mcse
        integration_good = integration_good and passed
        population.append(
            {
                "time": float(time),
                "estimate": estimate.model_dump(mode="json"),
                "closed_form": exact,
                "within_6mcse": passed,
            }
        )
    save(args.directory / "population-integration.json", population)
    one, two = (fit(args.directory, count, positives, source) for count in (1, 2))
    a = cast("dict[str,Any]", one["quantities"])
    b = cast("dict[str,Any]", two["quantities"])
    ratios = {name: b[name]["variance"] / a[name]["variance"] for name in a}
    ridge = cast("float", one["correlation"]) >= 0.7
    learning = all(value <= 0.5 for value in ratios.values())
    reference_ratios = {
        name: b[name]["reference"]["variance"] / a[name]["reference"]["variance"]
        for name in a
    }
    reference_ridge = cast("float", one["reference_correlation"]) >= 0.7
    reference_learning = all(value <= 0.5 for value in reference_ratios.values())
    passed = bool(
        one["adequate"]
        and two["adequate"]
        and integration_good
        and ridge
        and learning
        and reference_ridge
        and reference_learning
    )
    save(
        args.directory / "report.json",
        {
            "passed": passed,
            "variance_ratios": ratios,
            "independent_reference_variance_ratios": reference_ratios,
            "independent_reference_ridge": reference_ridge,
            "independent_reference_learning": reference_learning,
            "one_survey_ridge": ridge,
            "two_survey_learning": learning,
            "population_integration_pass": integration_good,
            "scope": (
                "synthetic fixed design; posterior contraction, "
                "not a general identifiability proof"
            ),
            "mcse_scope": (
                "empirical iid SE and rank-ESS-based posterior mean scale "
                "are estimates, not error bounds"
            ),
        },
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
