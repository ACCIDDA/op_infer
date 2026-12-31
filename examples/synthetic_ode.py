"""Compose the existing compiler, checked ODE forward and censored cohort APIs.

Active consumer: synthetic inference example #147. This module runs no fits.
The separate reference module supplies no stage or likelihood implementation
used by this compiled discrete model. Qualification is deliberately external.
"""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from synthetic_ode_reference import evaluate_reference

from op_infer.adapters.op import (
    CheckedCompiledForward,
    DynamicFixedForwardSettings,
    compiled_forward_checked,
    compiled_observation_reference,
    fixed_forward_mesh_reference,
    fixed_forward_settings_reference,
    structural_model_reference,
)
from op_infer.cohort import ChannelLayout, ChannelRecords, CohortLayout, UnitCohort
from op_infer.forward import CallableForward, ForwardDesign
from op_infer.hierarchy import NormalHierarchy
from op_infer.observe import CensoredNormalObservation
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    DerivativeContract,
    ErrorComponent,
    LikelihoodTargetReference,
    NumericalExecution,
    Provenance,
    Qualification,
)
from op_infer.priors import JointPrior, Normal, PriorParameter
from op_infer.rng import RandomKey
from op_infer.simulation import ObservationChannel, StatisticalModel

if TYPE_CHECKING:
    from collections.abc import Mapping

compiler = importlib.import_module("op_system")
FixedStageCheckConfig = importlib.import_module(
    "op_engine.stage_diagnostics"
).FixedStageCheckConfig
x64_context: Any = getattr(jax, "enable_x64", None)
if x64_context is None:
    x64_context = importlib.import_module("jax.experimental").enable_x64

PLAN_PATH = Path(__file__).with_name("synthetic_ode_plan.json")
PLAN = json.loads(PLAN_PATH.read_text())
UNITS = ("u0", "u1", "u2", "u3")
CHANNELS = ("log_x", "z")
HIERARCHY = NormalHierarchy(
    name="rate",
    size=4,
    location=Normal(loc=-0.75, scale=0.2),
    log_scale=Normal(loc=math.log(0.15), scale=0.2),
    family="lognormal",
)
PRIOR = JointPrior(
    parameters=(
        *HIERARCHY.latent_prior.parameters,
        PriorParameter(name="origin_latent", distribution=Normal()),
    )
)
KEY = RandomKey(seed=147, stream="synthetic-ode.deterministic")
SPEC: dict[str, object] = {
    "kind": "expr",
    "state": ["x", "z"],
    "equations": {"x": "-rate*x/(1+kappa*x)", "z": "rate*x/(1+kappa*x)"},
    "observables": {"x_value": {"expr": "x"}, "z_value": {"expr": "z"}},
}
OUTPUTS = ("x_value", "z_value")
CHECKS = FixedStageCheckConfig(
    lower_bounds=((0, 0.0), (1, -2e-12)),
    rhs_strict_lower_bounds=((1, 0.0),),
)


_native_effect_api: Any = jax


def reference(value: object, kind: str) -> ArtifactReference:
    """Identify portable settings without hashing runtime callable representations."""
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True, allow_nan=False).encode(), kind=kind
    )


def _cohort_identity(cohort: UnitCohort) -> ArtifactReference:
    return cohort.reference


def manufactured_cohort(
    kappa: float,
    *,
    censored: bool = True,
    units: tuple[str, ...] = UNITS,
) -> UnitCohort:
    """Create declared continuous-root control reports, preserving original indices.

    Each kappa has its own point-zero root means. These manufactured reports
    exercise likelihoods, not the later discrete-target data-generation command.
    """
    records = {}
    truth = np.asarray(PLAN["points"][0], dtype=np.float64)
    for channel in CHANNELS:
        row_units, times, readings = [], [], []
        scale = PLAN["observations"][channel]["scale"]
        limit = PLAN["observations"][channel]["lower_limit"]
        for unit_index, unit in enumerate(UNITS):
            base = np.asarray(PLAN["base_times"][channel][unit_index])
            control = evaluate_reference(
                truth, base[None, :], kappa=kappa, unit_indices=(unit_index,)
            )
            means = control.log_x[0] if channel == "log_x" else control.z[0]
            omitted = PLAN["omitted_base_indices"][channel].get(unit, [])
            for base_index, (time, mean) in enumerate(zip(base, means, strict=True)):
                if base_index not in omitted:
                    row_units.append(unit)
                    times.append(time)
                    readings.append(
                        mean + 0.5 * scale * ((base_index + 2 * unit_index) % 3 - 1)
                    )
        values = np.asarray(readings, dtype=np.float64)
        lower, upper = np.full_like(values, limit), np.full_like(values, np.inf)
        reported, status = (
            CensoredNormalObservation.censor(
                values, lower_limit=lower, upper_limit=upper
            )
            if censored
            else (values, np.zeros(values.shape, dtype=np.int32))
        )
        records[channel] = ChannelRecords(
            units=row_units,
            times=times,
            values=reported,
            cell_data={"status": status, "lower_limit": lower, "upper_limit": upper},
        )
    return CohortLayout(
        units=units,
        channels=tuple(ChannelLayout(name=name, size=5) for name in CHANNELS),
    ).align(records)


def _provenance(
    compiled: Any,  # noqa: ANN401 -- optional compiler record
    settings: DynamicFixedForwardSettings,
    cohort: UnitCohort,
    kappa: float,
) -> Provenance:
    solver = fixed_forward_settings_reference(settings)
    scope = reference(
        {"plan": PLAN, "cohort": _cohort_identity(cohort).model_dump(), "kappa": kappa},
        "synthetic-ode-target-v1",
    )
    unqualified = Qualification(
        status="unqualified",
        scope=scope,
        reason="Deterministic qualification is an external command, not construction",
        evidence=(),
    )
    return Provenance(
        schema_version=2,
        structural_model=structural_model_reference(compiled),
        prior=PRIOR.reference,
        design=_cohort_identity(cohort),
        simulator=reference(
            {
                "hierarchy": HIERARCHY.model_dump(),
                "origin": PLAN["prior"]["origin_map"],
                "readout": "jnp.log(compiled x_value); compiled z_value",
                "kappa": kappa,
                "checks": PLAN["check_configuration"],
            },
            "synthetic-ode-composition-v1",
        ),
        target=LikelihoodTargetReference(
            kind="deterministic_approximation",
            intended=scope,
            evaluated=reference(
                {"target": scope.model_dump(), "solver": solver.model_dump()},
                "synthetic-ode-discrete-target-v1",
            ),
            qualification=unqualified,
        ),
        numerical=NumericalExecution(
            solver=solver,
            time_mesh=fixed_forward_mesh_reference(settings),
            spatial_mesh=None,
            topology=None,
            geometry="frozen",
            replay=None,
            mesh_policy=reference(
                {
                    "settings": settings.model_dump(),
                    "actual_times_and_data": cohort.reference.model_dump(),
                },
                "synthetic-ode-mesh-v1",
            ),
            observation=compiled_observation_reference(compiled, OUTPUTS),
            field_prior=HIERARCHY.reference,
            derivative=DerivativeContract(
                mode="discrete_autodiff",
                parameters=PRIOR.parameter_names,
                adaptive_path="not_applicable",
                graph_scope=reference(
                    "seven latent sites through hierarchy/origin, fixed mesh, "
                    "native log and row likelihood",
                    "synthetic-ode-graph-v1",
                ),
                qualification=unqualified,
            ),
            errors=tuple(
                ErrorComponent(
                    kind=kind,
                    status="specified" if kind == "time" else "not_applicable",
                    reason="Prospective fixed partition"
                    if kind == "time"
                    else "Not used by this deterministic command",
                    controls=solver if kind == "time" else None,
                    evidence=None,
                )
                for kind in (
                    "time",
                    "space_quadrature",
                    "nonlinear_solve",
                    "linear_solve",
                    "unit_integration",
                    "monte_carlo",
                    "sampler",
                )
            ),
            qualification=unqualified,
        ),
        estimator_stage="synthetic-ode-deterministic-controls",
        estimator_settings=reference(
            "no fitting in this command", "synthetic-ode-controls-v1"
        ),
        backend_versions=tuple(
            BackendVersion(name=name, version=version(name))
            for name in (
                "jax",
                "jaxlib",
                "numpy",
                "numpyro",
                "op-engine",
                "op-system",
                "scipy",
            )
        ),
        commit=reference(
            {
                name: ArtifactReference.from_bytes(
                    Path(__file__).with_name(name).read_bytes(), kind="source"
                ).model_dump()
                for name in (
                    "synthetic_ode.py",
                    "synthetic_ode_reference.py",
                    "synthetic_ode_plan.json",
                    "qualify_synthetic_ode.py",
                )
            },
            "synthetic-ode-source-v1",
        ),
    )


@dataclass(frozen=True)
class SyntheticProblem:
    """A deterministic, seven-site, unit-aligned composition with native flags."""

    cohort: UnitCohort
    kappa: float
    checked: CheckedCompiledForward
    model: StatisticalModel

    def evaluate(self, theta: Any) -> tuple[Any, Any]:  # noqa: ANN401 -- native JAX arrays
        """Return unit/grid/readout values and every required cumulative flag."""
        return _evaluate(self.cohort, self.kappa, self.checked, theta)

    def log_likelihood(self, theta: Any) -> Any:  # noqa: ANN401 -- native JAX arrays
        """Sum selected channel terms once; latent prior is a separate density."""
        arguments = self.cohort.scoring_arguments(jnp)
        terms = self.model.log_prob(
            dict(zip(PRIOR.parameter_names, theta, strict=True)),
            ForwardDesign(self.model.forward.provenance.design, None),
            KEY,
            **arguments,
        )
        return jnp.sum(
            jnp.stack([jnp.sum(cast("jax.Array", value)) for value in terms.values()])
        )


def _evaluate(
    cohort: UnitCohort,
    kappa: float,
    checked: CheckedCompiledForward,
    theta: Any,  # noqa: ANN401 -- native JAX array
) -> tuple[Any, Any]:
    sites = dict(zip(PRIOR.parameter_names, theta, strict=True))
    rates = HIERARCHY.decode(
        {name: sites[name] for name in HIERARCHY.latent_prior.parameter_names}
    )
    rates = rates[jnp.asarray([UNITS.index(unit) for unit in cohort.layout.units])]
    origin = -0.4 + 0.3 * jax.nn.sigmoid(sites["origin_latent"])
    design = ForwardDesign(checked.provenance.design, None)

    def unit(rate: Any, times: Any) -> tuple[Any, Any]:  # noqa: ANN401 -- native vmap boundary
        result = checked(
            {
                "rate": rate,
                "kappa": jnp.asarray(kappa),
                "origin": origin,
                "times": times,
            },
            design,
            KEY,
        )
        # One physical unit has exactly one solver member. Remove only that
        # documented singleton axis; cohort routing owns the outer unit axis.
        x = cast("jax.Array", result.outputs["x_value"]).reshape((times.shape[0],))
        z = cast("jax.Array", result.outputs["z_value"]).reshape((times.shape[0],))
        log_x = jnp.log(x)
        values = jnp.stack((x, z, log_x), axis=-1)
        flags = jnp.stack(
            (
                *(jnp.all(flag) for flag in result.diagnostics.stages),
                jnp.all(result.diagnostics.times_ordered),
                jnp.all(result.diagnostics.after_origin),
                jnp.all(x > 0),
                jnp.all(jnp.isfinite(values)),
                jnp.isfinite(rate) & (rate > 0),
            )
        )
        return values, flags

    values, flags = jax.vmap(unit)(rates, jnp.asarray(cohort.time_grid().times))
    return values, flags


def make_problem(
    cohort: UnitCohort,
    *,
    kappa: float,
    method: Literal["rk4", "dopri5"] = "dopri5",
    steps: int = 64,
) -> SyntheticProblem:
    """Bind existing numerical kernels without asserting numerical qualification."""
    if not math.isfinite(kappa) or kappa < 0 or set(cohort.layout.units) != set(UNITS):
        msg = "Require nonnegative finite kappa and four named units"
        raise ValueError(msg)
    compiled = compiler.compile_spec(SPEC)
    settings = DynamicFixedForwardSettings(
        output_count=cohort.time_grid().times.shape[1],
        steps_per_interval=steps,
        method=method,
        dtype="float64",
        fitted_origin=True,
        fixed_loop="scan",
    )
    provenance = _provenance(compiled, settings, cohort, kappa)
    checked = compiled_forward_checked(
        compiled,
        settings=settings,
        initial_state=lambda _theta, _design: jnp.asarray(
            (1.0, 0.0), dtype=jnp.float64
        ),
        parameter_names=("rate", "kappa", "origin", "times"),
        output_names=OUTPUTS,
        provenance=provenance,
        checks=CHECKS,
        output_times=lambda theta, _design: theta["times"],
        origin=lambda theta, _design: theta["origin"],
    )
    grid = cohort.time_grid()

    def forward(
        theta: Mapping[str, object], _design: object, _key: RandomKey
    ) -> Mapping[str, object]:
        values, _flags = _evaluate(
            cohort,
            kappa,
            checked,
            jnp.stack(
                [cast("jax.Array", theta[name]) for name in PRIOR.parameter_names]
            ),
        )
        return {
            "log_x": grid.select("log_x", values[..., 2]),
            "z": grid.select("z", values[..., 1]),
        }

    model = StatisticalModel(
        CallableForward(forward, PRIOR.parameter_names, CHANNELS, provenance),
        PRIOR,
        tuple(
            ObservationChannel(
                name=name,
                latent_output=name,
                model=CensoredNormalObservation(
                    scale=PLAN["observations"][name]["scale"]
                ),
            )
            for name in CHANNELS
        ),
    )
    return SyntheticProblem(cohort, kappa, checked, model)


def simulate_reported_cohort(
    problem: SyntheticProblem,
    theta: Any,  # noqa: ANN401 -- explicitly supplied native latent array
    key: RandomKey,
) -> UnitCohort:
    """Sample each unit/channel noise stream, then create its own censor statuses.

    This explicit composition is required because StatisticalModel.simulate
    refuses per-cell reporting laws. No observed report or status determines a
    simulated report. The fixed times, masks and limits remain design inputs.

    Raises:
        RuntimeError: The checked discrete forward is numerically unavailable.
    """
    values, flags = jax.device_get(problem.evaluate(theta))
    _native_effect_api.effects_barrier()
    if not np.asarray(flags).all():
        msg = "Numerical failure: retain this draw as failed; do not replace it"
        raise RuntimeError(msg)
    grid = problem.cohort.time_grid()
    records = {}
    for channel, component in (("log_x", 2), ("z", 1)):
        means = np.asarray(grid.select(channel, values[..., component]))
        units, times, reports, statuses, lowers, uppers = [], [], [], [], [], []
        law = CensoredNormalObservation(scale=PLAN["observations"][channel]["scale"])
        for row, unit in enumerate(problem.cohort.layout.units):
            mask = problem.cohort.masks[channel][row]
            count = int(mask.sum())
            lower = problem.cohort.cell_data[channel]["lower_limit"][row, mask]
            upper = problem.cohort.cell_data[channel]["upper_limit"][row, mask]
            noise_key = RandomKey(
                seed=key.seed,
                index=key.index,
                stream=f"{key.stream}.noise.{channel}.{unit}",
            )
            readings = law.sample(means[row, mask], noise_key)
            reported, status = law.censor(
                readings, lower_limit=lower, upper_limit=upper
            )
            units.extend([unit] * count)
            times.extend(problem.cohort.times[channel][row, mask])
            reports.extend(reported)
            statuses.extend(status)
            lowers.extend(lower)
            uppers.extend(upper)
        records[channel] = ChannelRecords(
            units=units,
            times=times,
            values=np.asarray(reports, dtype=np.float64),
            cell_data={
                "status": np.asarray(statuses, dtype=np.int32),
                "lower_limit": np.asarray(lowers, dtype=np.float64),
                "upper_limit": np.asarray(uppers, dtype=np.float64),
            },
        )
    return problem.cohort.layout.align(records)
