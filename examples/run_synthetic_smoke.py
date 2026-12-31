"""Run one explicitly selected, evidence-retaining synthetic #147 smoke stage.

The caller owns resources and ordering. This CLI never spawns workers or retries.
The restricted slice is a conditional reference, not the full joint marginal;
finite smoke results do not establish application accuracy or calibration.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, log_ndtr
from synthetic_ode import (
    CHANNELS,
    PLAN,
    PRIOR,
    make_problem,
    manufactured_cohort,
    reference,
)
from synthetic_ode_reference import reference_log_likelihood
from synthetic_ode_smoke import (
    ProposalGuard,
    native_model,
    restricted_model,
    synchronize,
)
from synthetic_smoke_data import (
    POPULATION_NAMES,
    SMOKE_PLAN,
    SMOKE_PLAN_PATH,
    file_digest,
    generate_cohort,
    load_cohort,
    save_bank_row,
    save_cohort,
    save_numeric,
    source_reference,
    write_record,
)
from synthetic_smoke_reference import (
    FIXED_ETA,
    FIXED_LOG_SCALE,
    conditional_log_density,
    integrate_grid,
)

from op_infer.adapters.arviz import diagnose_mcmc, load_netcdf, write_netcdf
from op_infer.adapters.numpyro import (
    InitialValue,
    NutsSettings,
    SiteLayout,
    ValueInitialization,
    fit_nuts,
    numpyro_backend_versions,
)
from op_infer.posterior import Posterior, Provenance, SampledVariable
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from op_infer.cohort import UnitCohort


STAGES = ("observed-and-reference", "nuts", "npe")


def _host_posterior(
    posterior: Posterior[Any], transfer: Callable[[Any], Any]
) -> Posterior[NDArray[np.generic]]:
    def group(variables: Any) -> tuple[SampledVariable[NDArray[np.generic]], ...]:  # noqa: ANN401 -- native group boundary
        return tuple(
            SampledVariable(
                item.name, np.array(transfer(item.values), copy=True), item.dims
            )
            for item in variables
        )

    return Posterior(
        draws=group(posterior.draws),
        coordinates=posterior.coordinates,
        provenance=posterior.provenance,
        sample_axis=posterior.sample_axis,
        sample_stats=group(posterior.sample_stats),
        log_likelihood=group(posterior.log_likelihood),
    )


def _snapshot(posterior: Posterior[NDArray[np.generic]], path: Path) -> None:
    write_netcdf(posterior, path)
    restored = load_netcdf(path, expected=posterior.provenance)
    for name in ("draws", "sample_stats", "log_likelihood"):
        for actual, expected in zip(
            getattr(restored, name), getattr(posterior, name), strict=True
        ):
            left, right = np.asarray(actual.values), np.asarray(expected.values)
            if (
                actual.name != expected.name
                or left.dtype != right.dtype
                or left.shape != right.shape
                or left.tobytes() != right.tobytes()
            ):
                msg = "Snapshot changed native dtype, shape or exact numeric bytes"
                raise RuntimeError(msg)


def _restricted_native(problem: Any, directory: Path) -> list[dict[str, float]]:  # noqa: ANN401 -- compiled problem
    util = importlib.import_module("numpyro.infer.util")
    guard = ProposalGuard(directory)
    model = restricted_model(problem, guard)

    def density(point: Any) -> Any:  # noqa: ANN401 -- native two-coordinate transform
        return util.log_density(
            model, (), {}, {"rate_location": point[0], "origin_latent": point[1]}
        )[0]

    evaluate = jax.jit(jax.value_and_grad(density))
    values, gradients, roots, root_gradients, bisection_values, reports = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for index, old_point in enumerate(PLAN["points"]):
        point = np.asarray((old_point[0], old_point[-1]), dtype=np.float64)
        theta = np.concatenate((point[:1], [FIXED_LOG_SCALE], FIXED_ETA, point[1:]))
        expected_value, expected_gradient = reference_log_likelihood(
            theta,
            times=problem.cohort.times,
            observed=problem.cohort.values,
            masks=problem.cohort.masks,
            statuses={n: d["status"] for n, d in problem.cohort.cell_data.items()},
            kappa=0.75,
        )
        expected_value += (
            -0.5 * ((point[0] + 0.75) / 0.2) ** 2
            - 0.5 * point[1] ** 2
            - math.log(0.2)
            - math.log(2 * math.pi)
        )
        expected_gradient = expected_gradient[[0, 6]] - np.asarray(
            ((point[0] + 0.75) / 0.04, point[1])
        )
        bisection_value = conditional_log_density(
            np.asarray(point[0]),
            np.asarray(point[1]),
            times=problem.cohort.times,
            observed=problem.cohort.values,
            masks=problem.cohort.masks,
            statuses={n: d["status"] for n, d in problem.cohort.cell_data.items()},
        )
        actual_value, actual_gradient = evaluate(jnp.asarray(point))
        synchronize((actual_value, actual_gradient))
        actual_value, actual_gradient = (
            np.asarray(actual_value),
            np.asarray(actual_gradient),
        )
        if (
            actual_value.shape != ()
            or actual_gradient.shape != (2,)
            or not all(
                np.isfinite(array).all()
                for array in (
                    actual_value,
                    actual_gradient,
                    expected_value,
                    expected_gradient,
                    bisection_value,
                )
            )
        ):
            msg = (
                "Restricted density/reference is malformed or nonfinite "
                f"at point {index}"
            )
            raise RuntimeError(msg)
        density_error = float(abs(actual_value - expected_value))
        gradient_error = float(
            np.max(
                abs(actual_gradient - expected_gradient) / (1 + abs(expected_gradient))
            )
        )
        reports.append(
            {
                "density_absolute_error": density_error,
                "gradient_scaled_error": gradient_error,
                "bisection_brentq_absolute_error": float(
                    abs(bisection_value - expected_value)
                ),
                "native_bisection_absolute_error": float(
                    abs(actual_value - bisection_value)
                ),
            }
        )
        values.append(actual_value)
        gradients.append(actual_gradient)
        roots.append(expected_value)
        bisection_values.append(bisection_value)
        root_gradients.append(expected_gradient)
    np.savez_compressed(
        directory / "restricted-native.npz",
        values=np.asarray(values),
        gradients=np.asarray(gradients),
        independent_values=np.asarray(roots),
        independent_gradients=np.asarray(root_gradients),
        bisection_values=np.asarray(bisection_values),
    )
    write_record(directory / "restricted-native.json", reports)
    if any(
        r["density_absolute_error"] > 1e-4
        or r["gradient_scaled_error"] > 2e-4
        or not math.isfinite(r["bisection_brentq_absolute_error"])
        or r["bisection_brentq_absolute_error"] > 1e-4
        or not math.isfinite(r["native_bisection_absolute_error"])
        or r["native_bisection_absolute_error"] > 1e-4
        for r in reports
    ):
        msg = "Restricted native density/gradients failed fixed independent thresholds"
        raise RuntimeError(msg)
    return reports


def _quadrature(cohort: UnitCohort, directory: Path) -> list[dict[str, Any]]:
    inputs = {
        "times": cohort.times,
        "observed": cohort.values,
        "masks": cohort.masks,
        "statuses": {name: data["status"] for name, data in cohort.cell_data.items()},
    }
    envelope = sum(
        int(
            np.count_nonzero(
                cohort.masks[name] & (cohort.cell_data[name]["status"] == 0)
            )
        )
        * -math.log(PLAN["observations"][name]["scale"] * math.sqrt(2 * math.pi))
        for name in CHANNELS
    )
    results: list[dict[str, Any]] = []
    for domain in SMOKE_PLAN["restricted_reference"]["normal_prior_domains_sd"]:
        for points in SMOKE_PLAN["restricted_reference"]["nested_grid_points"]:
            mu = np.linspace(-0.75 - 0.2 * domain, -0.75 + 0.2 * domain, points)
            origin = np.linspace(-domain, domain, points)
            density = np.empty((points, points), dtype=np.float64)
            for start in range(0, points, 16):
                density[start : start + 16] = conditional_log_density(
                    mu[start : start + 16, None], origin[None, :], **inputs
                )
            np.savez_compressed(
                directory / f"grid-d{domain}-n{points}.npz",
                mu=mu,
                origin=origin,
                log_density=density,
            )
            moments = integrate_grid(mu, origin, density)
            log_prior_tail = math.log(4) + float(log_ndtr(-float(domain)))
            log_tail_estimate = log_prior_tail + envelope - moments["log_evidence"]
            result = {
                "domain_sd": domain,
                "points": points,
                **moments,
                "prior_tail_union_upper_bound": math.exp(log_prior_tail),
                "posterior_tail_estimate_capped_one": math.exp(
                    min(0.0, log_tail_estimate)
                ),
                "posterior_tail_log_estimate_uncapped": log_tail_estimate,
                "tail_interpretation": "uncertified quadrature-dependent estimate",
            }
            if not all(math.isfinite(v) for v in moments.values()):
                msg = "Nonfinite independent quadrature moments"
                raise RuntimeError(msg)
            write_record(directory / f"grid-d{domain}-n{points}.json", result)
            results.append(result)
    fields = ("mu_mean", "origin_mean", "mu_sd", "origin_sd")
    comparisons = []
    for domain in (8, 10):
        previous = next(
            r for r in results if r["domain_sd"] == domain and r["points"] == 257
        )
        finest = next(
            r for r in results if r["domain_sd"] == domain and r["points"] == 513
        )
        comparisons.append(
            {
                field: abs(previous[field] - finest[field])
                for field in (*fields, "log_evidence")
            }
        )
    finest_domains = [r for r in results if r["points"] == 513]
    comparisons.append(
        {
            field: abs(finest_domains[0][field] - finest_domains[1][field])
            for field in fields
        }
    )
    write_record(directory / "refinement.json", comparisons)
    if any(not math.isfinite(v) or v > 1e-4 for c in comparisons for v in c.values()):
        msg = "Independent reference failed its fixed finest/domain refinement gate"
        raise RuntimeError(msg)
    return results


def observed_and_reference(directory: Path) -> dict[str, object]:
    """Generate the single declared observed dataset and its conditional reference."""
    problem = make_problem(manufactured_cohort(0.75), kappa=0.75)
    guard_path = directory / "forward-guard"
    guard_path.mkdir()
    cohort, raw = generate_cohort(
        problem,
        jax.jit(problem.evaluate),
        np.asarray(PLAN["points"][0], dtype=np.float64),
        RandomKey(seed=867147, stream="synthetic-smoke.observed"),
        ProposalGuard(guard_path),
    )
    dataset = directory / "observed.npz"
    save_cohort(
        dataset, cohort, raw, RandomKey(seed=867147, stream="synthetic-smoke.observed")
    )
    readback = load_cohort(dataset, file_digest(dataset))
    if readback.reference != cohort.reference:
        msg = "Observed dataset readback changed its identity"
        raise RuntimeError(msg)
    reference_path = directory / "reference"
    reference_path.mkdir()
    results = _quadrature(cohort, reference_path)
    native_path = directory / "native-reference"
    native_path.mkdir()
    native = _restricted_native(make_problem(cohort, kappa=0.75), native_path)
    return {
        "observed_sha256": file_digest(dataset),
        "grid_cases": len(results),
        "native_density_points": len(native),
        "native_NUTS_fits": 0,
        "scope": (
            "fixed-sigma/fixed-eta conditional slice, not full marginal or calibration"
        ),
    }


def _provenance(problem: Any, settings: Any, versions: Any, stage: str) -> Provenance:  # noqa: ANN401 -- two native adapter settings
    base: Provenance = problem.model.forward.provenance
    return base.model_copy(
        update={
            "estimator_settings": settings,
            "backend_versions": versions,
            "estimator_stage": stage,
            "commit": source_reference(),
        }
    )


def _population_summary(
    posterior: Posterior[NDArray[np.generic]], directory: Path
) -> dict[str, Any]:
    values = {
        v.name: cast("NDArray[np.floating[Any]]", np.asarray(v.values))
        for v in posterior.draws
    }
    transformed: dict[str, NDArray[np.float64]] = {
        "sigma": np.exp(values["rate_log_scale"].astype(np.float64)),
        "tau": -0.4 + 0.3 * expit(values["origin_latent"].astype(np.float64)),
    }
    np.savez_compressed(
        directory / "population-pushforwards.npz",
        sigma=transformed["sigma"],
        tau=transformed["tau"],
    )
    return {
        name: {"mean": float(np.mean(value)), "sd": float(np.std(value, ddof=1))}
        for name, value in {
            **{name: values[name] for name in POPULATION_NAMES},
            **transformed,
        }.items()
    }


def run_nuts(cohort: UnitCohort, directory: Path) -> dict[str, object]:
    """Fit the single fixed seven-site hierarchy; retain all outcomes and draws."""
    problem = make_problem(cohort, kappa=0.75)
    settings = NutsSettings(
        key=RandomKey(seed=867148, stream="synthetic-smoke.nuts"),
        sites=tuple(SiteLayout(name=name) for name in PRIOR.parameter_names),
        num_warmup=256,
        num_samples=256,
        num_chains=2,
        target_accept_prob=0.9,
        enable_x64=True,
        max_tree_depth=6,
        dense_mass=False,
        initialization=ValueInitialization(
            values=tuple(
                InitialValue(name=name, value=float(value))
                for name, value in zip(
                    PRIOR.parameter_names, PLAN["points"][0], strict=True
                )
            )
        ),
    )
    provenance = _provenance(
        problem, settings.reference, numpyro_backend_versions(), "fitting"
    )
    write_record(directory / "provenance.json", provenance.model_dump(mode="json"))
    write_record(directory / "settings.json", json.loads(settings.manifest_json()))
    guard_path = directory / "proposal-guard"
    guard_path.mkdir()
    result = fit_nuts(
        native_model(problem, ProposalGuard(guard_path)),
        settings=settings,
        provenance=provenance,
    )
    synchronize(
        (
            tuple(
                v.values
                for v in (*result.posterior.draws, *result.posterior.sample_stats)
            ),
            result.native.last_state,
        )
    )
    native_diagnostics = {}
    for item in result.diagnostics:
        native_diagnostics[item.name + "_ess"] = item.ess
        if item.split_r_hat is not None:
            native_diagnostics[item.name + "_classic_split_rhat"] = item.split_r_hat
    save_numeric(directory / "native-diagnostics.npz", native_diagnostics)
    host = _host_posterior(result.posterior, np.asarray)
    _snapshot(host, directory / "posterior.nc")
    diagnostics = diagnose_mcmc(
        host,
        quantities=PRIOR.parameter_names,
        definition=reference(
            {"sites": PRIOR.parameter_names, "plan": SMOKE_PLAN},
            "synthetic-smoke-diagnostics-v1",
        ),
    )
    write_record(directory / "diagnostics.json", diagnostics.model_dump(mode="json"))
    selected = [q for q in diagnostics.quantities if q.name in POPULATION_NAMES]
    diagnostic_pass = len(selected) == 3 and all(
        component.nonfinite_values == 0
        and component.rank_rhat.value is not None
        and component.rank_rhat.value <= 1.05
        and component.bulk_ess.value is not None
        and component.bulk_ess.value >= 100
        and component.tail_ess.value is not None
        and component.tail_ess.value >= 100
        for quantity in selected
        for component in quantity.components
    )
    finite = all(
        np.isfinite(np.asarray(v.values)).all()
        for v in (*host.draws, *host.sample_stats)
    )
    passed = finite and not any(result.divergences_per_chain) and diagnostic_pass
    summary = _population_summary(host, directory) if finite else None
    return {
        "selected_population_gate": "passed" if passed else "failed_or_unassessed",
        "divergences_per_chain": result.divergences_per_chain,
        "native_nonfinite_values": result.nonfinite_values,
        "warmup_diagnostics": "not_collected",
        "all_retained_finite": bool(finite),
        "population_summary": summary,
        "limitation": (
            "finite synthetic wiring; identical starts weaken multimodal "
            "detection; no calibration claim"
        ),
    }


def run_npe(cohort: UnitCohort, directory: Path) -> dict[str, object]:  # noqa: PLR0915 -- single fixed bank and native fit
    """Generate512fresh prior rows once, train one native estimator and condition."""
    torch = importlib.import_module("torch")
    native = importlib.import_module("op_infer.adapters.sbi")
    if version("torch") != "2.16.0+cpu" or version("sbi") != "0.28.0":
        msg = "Synthetic NPE requires the prospectively pinned CPU runtime"
        raise RuntimeError(msg)
    # Resolve all required native imports before bank generation.
    native.sbi_backend_versions()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prototype = make_problem(manufactured_cohort(0.75), kappa=0.75)
    forward = jax.jit(prototype.evaluate)
    guard_path = directory / "bank-guard"
    guard_path.mkdir()
    guard = ProposalGuard(guard_path)
    row_path = directory / "bank-rows"
    row_path.mkdir()
    design_arrays = {
        f"{channel}_{field}": getattr(prototype.cohort, field)[channel]
        for channel in CHANNELS
        for field in ("times", "masks")
    }
    design_path = directory / "bank-design.npz"
    save_numeric(design_path, design_arrays)
    write_record(
        directory / "bank-design.json",
        {
            "layout": prototype.cohort.layout.model_dump(mode="json"),
            "npz_sha256": file_digest(design_path),
            "reporting": PLAN["observations"],
        },
    )
    parameters, bank_features = [], []
    write_record(
        directory / "bank-plan.json",
        {
            "planned_rows": 512,
            "replacement_policy": "none; first failure closes bank",
            "parameter_stream": "synthetic-smoke.bank/parameters",
            "simulation_stream": "synthetic-smoke.bank/simulation",
        },
    )
    for row in range(512):
        parameter_key = RandomKey(
            seed=867149, stream="synthetic-smoke.bank/parameters", index=row
        )
        simulation_key = RandomKey(
            seed=867149, stream="synthetic-smoke.bank/simulation", index=row
        )
        sampled = PRIOR.sample(parameter_key)
        theta = np.asarray(
            [sampled[name].item() for name in PRIOR.parameter_names], dtype=np.float64
        )
        write_record(
            row_path / f"{row:03d}-started.json",
            {
                "row": row,
                "parameter_key": parameter_key.model_dump(mode="json"),
                "simulation_key": simulation_key.model_dump(mode="json"),
            },
        )
        generated, raw = generate_cohort(
            prototype, forward, theta, simulation_key, guard
        )
        save_bank_row(
            row_path / f"{row:03d}.npz",
            generated,
            raw,
            simulation_key,
            file_digest(design_path),
        )
        parameters.append(theta[[0, 1, 6]])
        bank_features.append(
            generated.features(
                columns=dict.fromkeys(CHANNELS, ("status", "lower_limit"))
            )
        )
    theta64, features64 = np.stack(parameters), np.stack(bank_features)
    theta32, features32 = theta64.astype(np.float32), features64.astype(np.float32)
    observed64 = cohort.features(
        columns=dict.fromkeys(CHANNELS, ("status", "lower_limit"))
    )
    observed32 = observed64.astype(np.float32)
    np.savez_compressed(
        directory / "bank.npz",
        parameters_float64=theta64,
        parameters_float32=theta32,
        features_float64=features64,
        features_float32=features32,
        observed_float64=observed64,
        observed_float32=observed32,
    )
    if not all(np.isfinite(value).all() for value in (theta32, features32, observed32)):
        msg = "Explicit float32 NPE conversion produced invalid values; no fit"
        raise RuntimeError(msg)
    settings = native.NpeSettings(
        key=RandomKey(seed=867150, stream="synthetic-smoke.npe"),
        parameter_names=POPULATION_NAMES,
        n_max=4,
        feature_dim=features32.shape[-1],
        hidden_features=16,
        latent_dim=8,
        embedding_dim=8,
        num_transforms=2,
        batch_size=64,
        mask_probability=0.0,
        validation_fraction=0.1,
        stop_after_epochs=20,
        max_epochs=19,
    )
    problem = make_problem(cohort, kappa=0.75)
    provenance = _provenance(
        problem,
        native.npe_settings_reference(settings),
        native.sbi_backend_versions(),
        "training",
    )
    from op_infer.priors import JointPrior  # noqa: PLC0415 -- population marginal declaration

    population_prior = JointPrior(
        parameters=tuple(p for p in PRIOR.parameters if p.name in POPULATION_NAMES)
    )
    population_target = reference(
        {
            "joint_target": provenance.target.intended.model_dump(),
            "population_prior": population_prior.reference.model_dump(),
            "population_names": POPULATION_NAMES,
            "marginalize": "four independent Normal(0,1) individual effects",
            "observed": cohort.reference.model_dump(),
        },
        "synthetic-smoke-population-target-v1",
    )
    population_evaluated = reference(
        {
            "population_target": population_target.model_dump(),
            "joint_discrete_generator": provenance.target.evaluated.model_dump(),
            "precision": (
                "explicit float32 training and conditioning after float64 generation"
            ),
            "plan": SMOKE_PLAN,
        },
        "synthetic-smoke-npe-evaluated-target-v1",
    )
    population_qualification = provenance.target.qualification.model_copy(
        update={
            "scope": population_target,
            "reason": (
                "Finite deterministic controls do not qualify this "
                "learned marginal posterior"
            ),
        }
    )
    provenance = provenance.model_copy(
        update={
            "prior": population_prior.reference,
            "target": provenance.target.model_copy(
                update={
                    "intended": population_target,
                    "evaluated": population_evaluated,
                    "qualification": population_qualification,
                }
            ),
            "simulator": reference(
                {
                    "joint_simulator": provenance.simulator.model_dump(),
                    "full_joint_prior": PRIOR.reference.model_dump(),
                    "independent_eta_per_row": True,
                    "plan": SMOKE_PLAN,
                    "precision": (
                        "CPUfloat64 generator; explicitfloat32 "
                        "training/conditioning/native draws"
                    ),
                },
                "synthetic-smoke-population-simulator-v1",
            ),
        }
    )
    write_record(directory / "provenance.json", provenance.model_dump(mode="json"))
    write_record(directory / "settings.json", settings.model_dump(mode="json"))
    prior = torch.distributions.Independent(
        torch.distributions.Normal(
            torch.tensor([-0.75, math.log(0.15), 0.0], dtype=torch.float32),
            torch.tensor([0.2, 0.2, 1.0], dtype=torch.float32),
        ),
        1,
    )
    fit = native.fit_npe(
        torch.from_numpy(theta32),
        torch.from_numpy(features32),
        prior=prior,
        settings=settings,
        provenance=provenance,
        checkpoint_path=directory / "training.pt",
    )
    if fit.n_simulations != 512 or not 1 <= fit.epochs <= 20:
        msg = "Native NPE exceeded its fixed bank/epoch contract"
        raise RuntimeError(msg)
    checkpoint = torch.load(
        directory / "training.pt", map_location="cpu", weights_only=True
    )
    training = checkpoint["payload"]
    train_ids = training["train_indices"].cpu().numpy()
    validation_ids = training["val_indices"].cpu().numpy()
    np.savez_compressed(
        directory / "split.npz", train_ids=train_ids, validation_ids=validation_ids
    )
    if not np.array_equal(
        np.sort(np.concatenate((train_ids, validation_ids))), np.arange(512)
    ):
        msg = "Native train/validation split changed the fixed512row denominator"
        raise RuntimeError(msg)
    native.save_npe(fit, directory / "model.pt")
    restored = native.load_npe(directory / "model.pt", expected=provenance)
    posterior = native.NpeEnsemble((restored,)).sample(
        torch.from_numpy(observed32),
        per_seed=256,
        key=RandomKey(seed=867151, stream="synthetic-smoke.conditional"),
    )
    host = _host_posterior(posterior, lambda value: value.detach().cpu().numpy())
    _snapshot(host, directory / "posterior.nc")
    return {
        "bank_rows_including_validation": fit.n_simulations,
        "completed_epochs": fit.epochs,
        "conditional_draws": 256,
        "population_summary": _population_summary(host, directory),
        "precision": (
            "float64 generator and saved bank; explicitfloat32 native "
            "training/features/posterior; float64 derived summaries"
        ),
        "adequacy": "not_assessed; small bank does not establish accuracy/calibration",
    }


def _require_runtime() -> None:
    for name, expected in {
        "jax": "0.12.2",
        "jaxlib": "0.12.2",
        "numpyro": "0.23.0",
        "op-engine": "0.11.0",
        "op-system": "0.13.0",
    }.items():
        if version(name) != expected:
            msg = f"Synthetic smoke requires qualified {name}=={expected}"
            raise RuntimeError(msg)
    native_config: Any = jax.config
    if not native_config.jax_enable_x64 or jax.default_backend() != "cpu":
        msg = "Synthetic smoke requires explicitly enabled CPUfloat64"
        raise RuntimeError(msg)


def main() -> None:
    """Create a new attempt directory, bind inputs, then run exactly one stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--expected-dataset-sha256")
    args = parser.parse_args()
    if (
        args.stage == "observed-and-reference"
        and (args.dataset is not None or args.expected_dataset_sha256 is not None)
    ) or (
        args.stage != "observed-and-reference"
        and (args.dataset is None or args.expected_dataset_sha256 is None)
    ):
        parser.error(
            "Fit stages require exact dataset path and independently supplied checksum"
        )
    args.directory.mkdir(mode=0o700)
    started = time.monotonic()
    try:
        write_record(
            args.directory / "started.json",
            {
                "stage": args.stage,
                "source": source_reference().model_dump(mode="json"),
                "plan_sha256": file_digest(SMOKE_PLAN_PATH),
                "python": platform.python_version(),
                "versions": {
                    name: version(name)
                    for name in (
                        "jax",
                        "jaxlib",
                        "numpyro",
                        "numpy",
                        "scipy",
                        "op-engine",
                        "op-system",
                    )
                },
                "dataset_sha256": args.expected_dataset_sha256,
            },
        )
        _require_runtime()
        if args.stage == "observed-and-reference":
            result = observed_and_reference(args.directory)
        else:
            cohort = load_cohort(args.dataset, args.expected_dataset_sha256)
            result = (run_nuts if args.stage == "nuts" else run_npe)(
                cohort, args.directory
            )
        synchronize(None)
        write_record(
            args.directory / "result.json",
            {
                "execution": "completed",
                "wall_seconds": time.monotonic() - started,
                **result,
            },
        )
    except BaseException as error:
        original_trace = traceback.format_exc()
        secondary_record = None
        try:
            synchronize(None)
        except BaseException as secondary:  # noqa: BLE001 -- retain both failures
            secondary_record = {
                "type": type(secondary).__name__,
                "traceback": traceback.format_exc(),
            }
        write_record(
            args.directory / "failed.json",
            {
                "type": type(error).__name__,
                "traceback": original_trace,
                "wall_seconds": time.monotonic() - started,
            },
        )
        if secondary_record is not None:
            write_record(
                args.directory / "secondary-drain-error.json", secondary_record
            )
        raise


if __name__ == "__main__":
    main()
