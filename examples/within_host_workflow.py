"""Fit a small within-host model from compiled equations to checked posteriors.

Several hosts share one exposure time and differ in viral growth rate. Their viral
load is measured on a log scale with a limit of detection. The script compiles the
model with op_system, solves it with op_engine for batches of parameters, scores it
with an op_infer observation law, fits it with NUTS and with a masked-cohort neural
posterior estimator (NPE), and runs simulation-based calibration (SBC) on both.

Requires the op, numpyro, sbi and study extras, and JAX in float64. All data are
synthetic. Default sizes show the workflow; they do not establish calibration.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import torch
from compiled_forward import forward_provenance

from op_infer.adapters.numpyro import (
    MedianInitialization,
    NutsSettings,
    SiteLayout,
    fit_nuts,
    numpyro_backend_versions,
)
from op_infer.adapters.op import DynamicFixedForwardSettings, compiled_forward
from op_infer.adapters.sbi import (
    NpeEnsemble,
    NpeSettings,
    fit_npe,
    npe_settings_reference,
    sbi_backend_versions,
)
from op_infer.calibrate import aggregate, gate, load_replicates
from op_infer.cohort import ChannelLayout, ChannelRecords, CohortLayout, UnitCohort
from op_infer.forward import CallableForward, ForwardDesign
from op_infer.hierarchy import NormalHierarchy
from op_infer.observe import CensoredNormalObservation
from op_infer.posterior import ArtifactReference, BackendVersion
from op_infer.priors import JointPrior, Normal, PriorParameter
from op_infer.rng import RandomKey
from op_infer.sbc import SBCEstimand, SBCFit, run_sbc

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

    from op_infer.posterior import Provenance

# Target-cell-limited infection, one host at a time. ``u`` is the log fraction of
# target cells left and ``v`` the log viral load, in units where a load of one infects
# target cells at rate one per day. Log states stay finite where natural ones can
# reach zero or go negative during a fit.
MODEL: dict[str, object] = {
    "kind": "expr",
    "state": ["u", "v"],
    "equations": {"u": "-np.exp(v)", "v": "growth*np.exp(u) - clearance"},
    "observables": {"value": {"expr": "v"}},
}
CLEARANCE = 3.0  # per day, treated as known
INITIAL = (0.0, math.log(1e-6))  # all target cells, and the inoculum
EARLIEST = -2.0  # the exposure happened in the two days before day zero

# Sampling days differ between hosts; the cohort pads and masks them.
DAYS: dict[str, tuple[float, ...]] = {
    "h1": (0.5, 1.0, 2.0, 3.0, 4.0, 6.0),
    "h2": (1.0, 2.0, 3.0, 5.0, 7.0),
    "h3": (0.5, 1.5, 2.5, 4.5),
    "h4": (1.0, 2.0, 4.0, 5.0, 6.0, 8.0),
}
CHANNEL = "log10_load"
LIMIT = 3.0  # log10 copies per mL
# The readout converts log load to log10 copies per mL; one unit is 1e7 copies.
READOUT = CensoredNormalObservation(scale=0.3, slope=1 / math.log(10), offset=7.0)

GROWTH = NormalHierarchy(
    name="growth",
    size=len(DAYS),
    location=Normal(loc=math.log(8.0), scale=0.2),
    log_scale=Normal(loc=math.log(0.15), scale=0.3),
    family="lognormal",
)
PRIOR = JointPrior(
    parameters=(
        *GROWTH.latent_prior.parameters,
        PriorParameter(name="exposure", distribution=Normal()),
    )
)
# NPE learns these; the host effects are integrated out by simulating them.
POPULATION = JointPrior(
    parameters=tuple(
        parameter
        for parameter in PRIOR.parameters
        if parameter.name in {"growth_location", "growth_log_scale", "exposure"}
    )
)
ESTIMANDS = {
    parameter.name: SBCEstimand(
        itemgetter(parameter.name),
        prior_sd=cast("Normal", parameter.distribution).scale,
    )
    for parameter in POPULATION.parameters
}
SOLVE_KEY = RandomKey(seed=147, stream="within-host/solve")  # unused by an ODE


def reference(value: object, kind: str) -> ArtifactReference:
    """Identify portable settings by content."""
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True, allow_nan=False).encode(), kind=kind
    )


def empty_cohort() -> UnitCohort:
    """Lay out hosts, days and the detection limit, before any measurement."""
    days = np.concatenate([np.asarray(times) for times in DAYS.values()])
    return CohortLayout(
        units=tuple(DAYS),
        channels=(ChannelLayout(name=CHANNEL, size=max(map(len, DAYS.values()))),),
    ).align(
        {
            CHANNEL: ChannelRecords(
                units=tuple(host for host, times in DAYS.items() for _ in times),
                times=days,
                values=np.full(days.shape, LIMIT),
                cell_data={
                    "lower_limit": np.full(days.shape, LIMIT),
                    "upper_limit": np.full(days.shape, np.inf),
                    "status": np.full(days.shape, -1, dtype=np.int32),
                },
            )
        }
    )


@dataclass(frozen=True)
class WithinHost:
    """One compiled model bound to a cohort layout and a fixed step rule."""

    cohort: UnitCohort
    forward: CallableForward
    provenance: Provenance

    def log_load(self, sites: Mapping[str, Any]) -> Any:  # noqa: ANN401 -- JAX array
        """Solve every host for one set of latent sites: shape (hosts, days)."""
        growth = GROWTH.decode(
            {name: sites[name] for name in GROWTH.latent_prior.parameter_names}
        )
        exposure = EARLIEST * jax.nn.sigmoid(sites["exposure"])
        design = ForwardDesign(self.provenance.design, None)
        grid = self.cohort.time_grid()

        def host(rate: Any, times: Any) -> Any:  # noqa: ANN401 -- JAX arrays
            theta = {
                "growth": rate,
                "clearance": jnp.asarray(CLEARANCE),
                "exposure": exposure,
                "times": times,
            }
            value = cast("Any", self.forward(theta, design, SOLVE_KEY)["value"])
            return value.reshape(times.shape)

        return grid.select(CHANNEL, jax.vmap(host)(growth, jnp.asarray(grid.times)))

    def log_likelihood(self, sites: Mapping[str, Any], reports: Any) -> Any:  # noqa: ANN401 -- JAX arrays
        """Score ``reports``, the stacked values and censoring statuses."""
        cells = self.cohort.cell_data[CHANNEL]
        return jnp.sum(
            READOUT.log_prob(
                self.log_load(sites),
                reports[0],
                mask=jnp.asarray(self.cohort.masks[CHANNEL]),
                status=reports[1].astype(jnp.int32),
                lower_limit=jnp.asarray(cells["lower_limit"]),
                upper_limit=jnp.asarray(cells["upper_limit"]),
            )
        )

    def simulate(
        self, sites: Mapping[str, ArrayLike], key: RandomKey
    ) -> NDArray[np.float64]:
        """Simulate reports for a batch of parameter sets.

        Returns:
            Values and statuses, shape (sets, 2, hosts, days); NaN where no sample
            was planned.

        Raises:
            RuntimeError: A solve is not finite. Nothing is dropped or redrawn.
        """
        batch = {name: jnp.asarray(value) for name, value in sites.items()}
        latent = np.asarray(jax.jit(jax.vmap(self.log_load))(batch))
        if not np.isfinite(latent).all():
            msg = "A solve was not finite; keep the failure and do not redraw it"
            raise RuntimeError(msg)
        values, status = READOUT.censor(
            READOUT.sample(latent, key), lower_limit=np.full(latent.shape, LIMIT)
        )
        reports = np.stack([values, status], axis=1).astype(np.float64)
        return np.where(self.cohort.masks[CHANNEL], reports, np.nan)

    def features(self, reports: NDArray[np.float64]) -> NDArray[np.float32]:
        """Encode reports for the masked set embedding; one row per host."""
        return self.cohort.features(
            {CHANNEL: reports[..., 0, :, :]},
            cell_data={CHANNEL: {"status": reports[..., 1, :, :]}},
            columns={CHANNEL: ("status",)},
        ).astype(np.float32)


def build(steps: int = 32) -> WithinHost:
    """Compile the equations and bind them to the cohort's measurement times."""
    compiled = importlib.import_module("op_system").compile_spec(MODEL)
    cohort = empty_cohort()
    settings = DynamicFixedForwardSettings(
        output_count=cohort.time_grid().times.shape[1],
        steps_per_interval=steps,
        fitted_origin=True,
        fixed_loop="scan",
    )
    base = forward_provenance(compiled, settings)
    target = reference(
        {
            "model": MODEL,
            "clearance": CLEARANCE,
            "initial": INITIAL,
            "earliest": EARLIEST,
            "prior": PRIOR.reference.digest,
            "readout": READOUT.reference.digest,
            "cohort": cohort.reference.digest,
            "packages": {name: version(name) for name in ("op-engine", "op-system")},
        },
        "within-host-target-v1",
    )
    provenance = base.model_copy(
        update={
            "prior": PRIOR.reference,
            "design": cohort.reference,
            "simulator": target,
            "target": base.target.model_copy(
                update={
                    "intended": target,
                    "evaluated": reference(
                        {"target": target.digest, "steps": settings.model_dump()},
                        "within-host-discrete-target-v1",
                    ),
                }
            ),
            "commit": ArtifactReference.from_bytes(
                Path(__file__).read_bytes(), kind="within-host-source-v1"
            ),
        }
    )
    forward = compiled_forward(
        compiled,
        settings=settings,
        initial_state=lambda _theta, _design: jnp.asarray(INITIAL),
        parameter_names=("growth", "clearance", "exposure", "times"),
        output_names=("value",),
        provenance=provenance,
        output_times=lambda theta, _design: theta["times"],
        origin=lambda theta, _design: theta["exposure"],
    )
    return WithinHost(cohort, forward, provenance)


def nuts(
    problem: WithinHost, reports: ArrayLike, key: RandomKey, *, draws: int = 500
) -> SBCFit:
    """Fit every latent site with NUTS and report the population ones."""
    settings = NutsSettings(
        key=key,
        sites=tuple(SiteLayout(name=name) for name in PRIOR.parameter_names),
        num_warmup=draws,
        num_samples=draws,
        num_chains=2,
        enable_x64=True,
        initialization=MedianInitialization(),
        target_accept_prob=0.9,
    )
    versions: dict[str, BackendVersion] = {
        item.name: item
        for item in (
            *problem.provenance.backend_versions,
            *numpyro_backend_versions(),
        )
    }

    def model(data: Any) -> None:  # noqa: ANN401 -- NumPyro argument
        sites = {
            parameter.name: numpyro.sample(
                parameter.name, cast("Any", parameter.distribution).numpyro()
            )
            for parameter in PRIOR.parameters
        }
        numpyro.factor("reports", problem.log_likelihood(sites, data))

    result = fit_nuts(
        model,
        settings=settings,
        provenance=problem.provenance.model_copy(
            update={
                "estimator_stage": "within-host-nuts",
                "estimator_settings": settings.reference,
                "backend_versions": tuple(versions[name] for name in sorted(versions)),
            }
        ),
        model_args=(jnp.asarray(reports),),
    )
    kept = {
        variable.name: np.asarray(variable.values).ravel()
        for variable in result.posterior.draws
        if variable.name in ESTIMANDS
    }
    summaries = [item for item in result.diagnostics if item.name in ESTIMANDS]
    ess = min(float(item.ess) for item in summaries)
    r_hat = max(float(cast("Any", item.split_r_hat)) for item in summaries)
    divergences = sum(result.divergences_per_chain)
    adequate = (
        result.nonfinite_values == 0
        and divergences == 0
        and math.isfinite(ess)
        and ess >= 100
        and r_hat <= 1.05
    )
    return SBCFit(
        kept,
        {"ess": ess, "split_r_hat": r_hat, "divergences": divergences},
        kind="mcmc",
        # More than the draws themselves would not be independent replicates.
        effective_sample_size=min(ess, float(draws)),
        adequate=adequate,
    )


def train_npe(
    problem: WithinHost, key: RandomKey, *, simulations: int, epochs: int
) -> NpeEnsemble:
    """Train one estimator of the population parameters on prior simulations."""
    bank = key.model_copy(update={"stream": f"{key.stream}/bank"})
    sites = PRIOR.sample(bank, sample_shape=(simulations,))
    noise = key.model_copy(update={"stream": f"{key.stream}/noise"})
    features = problem.features(problem.simulate(sites, noise))
    theta = np.stack([sites[name] for name in POPULATION.parameter_names], axis=-1)
    settings = NpeSettings(
        key=key,
        parameter_names=POPULATION.parameter_names,
        n_max=len(DAYS),
        feature_dim=features.shape[-1],
        max_epochs=epochs,
    )
    laws = [cast("Normal", p.distribution) for p in POPULATION.parameters]
    distributions = importlib.import_module("torch.distributions")
    member = fit_npe(
        torch.from_numpy(theta.astype(np.float32)),
        torch.from_numpy(features),
        prior=distributions.Independent(
            distributions.Normal(
                torch.tensor([law.loc for law in laws]),
                torch.tensor([law.scale for law in laws]),
            ),
            1,
        ),
        settings=settings,
        provenance=problem.provenance.model_copy(
            update={
                "prior": POPULATION.reference,
                "estimator_stage": "within-host-npe",
                "estimator_settings": npe_settings_reference(settings),
                "backend_versions": sbi_backend_versions(),
            }
        ),
    )
    return NpeEnsemble((member,))


def npe(
    problem: WithinHost,
    ensemble: NpeEnsemble,
    reports: ArrayLike,
    key: RandomKey,
    *,
    draws: int = 1000,
) -> SBCFit:
    """Condition the trained estimator on one cohort of reports."""
    posterior = ensemble.sample(
        torch.from_numpy(problem.features(np.asarray(reports))),
        per_seed=draws,
        key=key,
    )
    return SBCFit(
        {v.name: v.values.numpy().ravel() for v in posterior.draws},
        {"epochs": ensemble.members[0].epochs},
    )


def calibrate(  # noqa: PLR0913 -- one argument per SBC input
    problem: WithinHost,
    fit: Any,  # noqa: ANN401 -- one of the two fits above
    observed: NDArray[np.float64],
    directory: Path,
    provenance: Provenance,
    *,
    replicates: int,
) -> dict[str, object]:
    """Refit data simulated from the prior and summarize the ranks."""

    def simulate(truth: Mapping[str, ArrayLike], key: RandomKey) -> ArrayLike:
        single = {name: np.asarray(value)[None] for name, value in truth.items()}
        reports: NDArray[np.float64] = problem.simulate(single, key)[0]
        return reports

    execution = run_sbc(
        PRIOR.sample,
        simulate,
        fit,
        estimands=ESTIMANDS,
        observed=observed,
        mask=np.broadcast_to(problem.cohort.masks[CHANNEL], observed.shape),
        directory=directory,
        replicate_ids=tuple(range(replicates)),
        seed=1471,
        provenance=provenance,
    )
    pits, contraction, diagnostics = load_replicates(directory)
    report = aggregate(pits, contraction, n_failed=diagnostics["n_failed"])
    return {
        "requested": execution.requested,
        "failed": execution.failed,
        "calibration": report,
        "gate": gate(report, max_flagged=0),
    }


def summary(fit: SBCFit) -> dict[str, dict[str, float]]:
    """Give the mean and standard deviation of each population parameter."""
    return {
        name: {
            "mean": float(np.mean(np.asarray(values))),
            "sd": float(np.std(np.asarray(values), ddof=1)),
        }
        for name, values in fit.draws.items()
    }


def run_example(
    directory: Path,
    *,
    simulations: int = 20_000,
    epochs: int = 200,
    npe_replicates: int = 200,
    nuts_replicates: int = 8,
) -> dict[str, Any]:
    """Simulate one cohort, fit it both ways, then calibrate both estimators."""
    if directory.exists():
        msg = "Use a new output directory; earlier results are kept"
        raise ValueError(msg)
    problem = build()
    truth = PRIOR.sample(RandomKey(seed=147, stream="within-host/truth"))
    observed = problem.simulate(
        {name: value[None] for name, value in truth.items()},
        RandomKey(seed=147, stream="within-host/observed"),
    )[0]
    ensemble = train_npe(
        problem,
        RandomKey(seed=147, stream="within-host/npe"),
        simulations=simulations,
        epochs=epochs,
    )
    nuts_fit = partial(nuts, problem)
    npe_fit = partial(npe, problem, ensemble)
    fits = {
        "nuts": nuts_fit(observed, RandomKey(seed=147, stream="within-host/nuts")),
        "npe": npe_fit(observed, RandomKey(seed=147, stream="within-host/report")),
    }
    directory.mkdir(parents=True)
    arrays: dict[str, Any] = {
        f"{method}_{name}": np.asarray(values)
        for method, fit in fits.items()
        for name, values in fit.draws.items()
    }
    np.savez_compressed(directory / "fits.npz", observed=observed, **arrays)
    result: dict[str, Any] = {
        "truth": {name: float(truth[name]) for name in ESTIMANDS},
        "posterior": {method: summary(fit) for method, fit in fits.items()},
        "nuts_diagnostics": {
            **fits["nuts"].diagnostics,
            "adequate": fits["nuts"].adequate,
        },
        "npe_sbc": calibrate(
            problem,
            npe_fit,
            observed,
            directory / "npe-sbc",
            ensemble.members[0].provenance,
            replicates=npe_replicates,
        ),
        "nuts_sbc": calibrate(
            problem,
            nuts_fit,
            observed,
            directory / "nuts-sbc",
            problem.provenance,
            replicates=nuts_replicates,
        ),
        "provenance": problem.provenance.model_dump(mode="json"),
    }
    (directory / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


def main() -> None:
    """Run the workflow in a new directory and print the two posteriors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--simulations", type=int, default=20_000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--npe-replicates", type=int, default=200)
    parser.add_argument("--nuts-replicates", type=int, default=8)
    args = parser.parse_args()
    cast("Any", jax.config).update("jax_enable_x64", True)  # noqa: FBT003 -- JAX setting
    result = run_example(
        args.directory,
        simulations=args.simulations,
        epochs=args.epochs,
        npe_replicates=args.npe_replicates,
        nuts_replicates=args.nuts_replicates,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
