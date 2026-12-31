"""Qualify fixed physical field/observations across nonuniform spatial meshes."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from compiled_forward import forward_provenance

from op_infer.adapters.op import (
    FixedForwardSettings,
    compiled_forward,
    compiled_observation_reference,
)
from op_infer.forward import CallableForward, ForwardDesign
from op_infer.observe import IIDObservation
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    DerivativeContract,
    Provenance,
)
from op_infer.priors import JointPrior, Normal, PriorParameter
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

TIMES = (0.0, 0.5, 1.0)
SENSOR = IIDObservation(family="normal", scale=0.2)
PRIOR = JointPrior(
    parameters=(
        PriorParameter(name="amplitude", distribution=Normal(loc=1.0, scale=0.3)),
    )
)


def reference(value: object, kind: str = "static-field-v1") -> ArtifactReference:
    """Bind portable physical declarations and actual numerical controls."""
    return ArtifactReference.from_bytes(
        json.dumps(value, sort_keys=True).encode(), kind=kind
    )


def analytic(parameters: Any) -> Any:  # noqa: ANN401
    """Integrate the physical quadratic basis and sample a shared physical point."""
    amplitude, rate = parameters
    decay = amplitude * jnp.exp(-rate * jnp.asarray(TIMES))
    return decay[:, None] * jnp.asarray([4 / 3, 1 + 0.25**2])[None, :]


DATA = np.asarray([[1.34, 1.08], [0.95, 0.76], [0.66, 0.54]])


def problem(level: int) -> tuple[CallableForward, Provenance]:
    """Preserve a continuous amplitude prior while refining quadrature and time."""
    nodes = np.array([0.0, 0.25, 1.0])
    for _ in range(level):
        nodes = np.sort(np.concatenate((nodes, (nodes[:-1] + nodes[1:]) / 2)))
    weights = np.empty_like(nodes)
    weights[0], weights[-1] = (nodes[1] - nodes[0]) / 2, (nodes[-1] - nodes[-2]) / 2
    weights[1:-1] = (nodes[2:] - nodes[:-2]) / 2
    compiled = importlib.import_module("op_system").compile_spec(
        {
            "kind": "expr",
            "state": ["rho[x]"],
            "axes": [
                {
                    "name": "x",
                    "type": "continuous",
                    "coords": nodes.tolist(),
                    "measure": {
                        "kind": "quadrature",
                        "weights": weights.tolist(),
                        "units": "m",
                    },
                }
            ],
            "state_metadata": {
                "rho": {
                    "representation": "density",
                    "measure_axes": ["x"],
                    "units": "items/m",
                }
            },
            "equations": {"rho[x]": "-rate*rho[x]"},
            "observables": {
                "total": {
                    "expr": "rho[x]",
                    "reduction": {"kind": "integral", "axes": ["x"]},
                },
                "point": {"expr": "rho[0.25]"},
            },
        }
    )
    settings = FixedForwardSettings(
        times=TIMES, max_step=0.1 / 4**level, fixed_loop="scan"
    )
    base = forward_provenance(compiled, settings)
    assert base.numerical is not None  # noqa: S101 -- constructed by example
    physical = reference(
        {
            "field": "amplitude*(1+x^2)*exp(-rate*t)",
            "domain": [0, 1],
            "representation": "density",
            "measure": "Lebesgue dx",
            "amplitude_prior": PRIOR.reference.digest,
            "times": TIMES,
            "outputs": ["integral0to1", "point at x=.25"],
            "data": DATA.tolist(),
            "sensor": SENSOR.reference.digest,
        }
    )
    mesh = reference(
        {
            "nodes": nodes.tolist(),
            "weights": weights.tolist(),
            "rule": "nonuniform trapezoid",
        }
    )
    numerical = base.numerical.model_copy(
        update={
            "spatial_mesh": mesh,
            "topology": reference({"adjacent_order": list(range(len(nodes)))}),
            "observation": compiled_observation_reference(compiled, ("total", "point")),
            "field_prior": reference(
                {
                    "physical_basis": "1+x^2",
                    "amplitude_prior": PRIOR.reference.digest,
                    "coordinates": "continuous x in [0,1]; common amplitude prior",
                }
            ),
            "derivative": DerivativeContract(
                mode="discrete_autodiff",
                parameters=("amplitude", "rate"),
                adaptive_path="not_applicable",
                graph_scope=reference(
                    "JAX CPU float64; frozen mesh; first derivatives"
                ),
                qualification=base.numerical.qualification,
            ),
            "errors": tuple(
                error.model_copy(
                    update={
                        "status": "specified",
                        "controls": mesh,
                        "reason": "Quadrature controls; no error bound",
                        "evidence": None,
                    }
                )
                if error.kind == "space_quadrature"
                else error
                for error in base.numerical.errors
            ),
        }
    )
    source_files = [Path(__file__), Path(__file__).with_name("compiled_forward.py")]
    for module in (
        "op_infer.adapters.op",
        "op_infer.observe",
        "op_infer.priors",
        "op_infer.posterior",
        "op_infer.rng",
    ):
        location = importlib.import_module(module).__file__
        if location is None:
            msg = f"Missing source for {module}"
            raise RuntimeError(msg)
        source_files.append(Path(location))
    source = reference(
        {
            str(file.name): ArtifactReference.from_bytes(
                file.read_bytes(), kind="source-v1"
            ).digest
            for file in source_files
        },
        "static-field-example-source-v1",
    )
    provenance = Provenance.model_validate(
        {
            **base.model_dump(),
            "prior": PRIOR.reference,
            "design": physical,
            "simulator": source,
            "commit": source,
            "numerical": numerical,
            "target": base.target.model_copy(
                update={
                    "intended": physical,
                    "evaluated": reference(
                        {
                            "physical": physical.digest,
                            "mesh": mesh.digest,
                            "solver": numerical.solver.digest,
                            "observation": numerical.observation.digest,
                        }
                    ),
                }
            ),
            "backend_versions": tuple(
                BackendVersion(name=name, version=importlib.metadata.version(name))
                for name in sorted(
                    {v.name for v in base.backend_versions}
                    | {"jax", "jaxlib", "op-infer"}
                )
            ),
            "estimator_stage": "static-field-reference",
            "estimator_settings": reference(
                "no posterior fit; likelihood/first derivative controls"
            ),
        }
    )

    def initial(theta: Mapping[str, object], _design: object) -> object:
        return jnp.asarray(theta["amplitude"]) * (1 + jnp.asarray(nodes) ** 2)

    forward = compiled_forward(
        compiled,
        settings=settings,
        initial_state=initial,
        parameter_names=("amplitude", "rate"),
        output_names=("total", "point"),
        provenance=provenance,
    )
    return forward, provenance


def evaluate(level: int, parameters: Any) -> tuple[Any, Provenance]:  # noqa: ANN401
    """Evaluate native stored-time physical observations without noise or fitting."""
    forward, context = problem(level)
    result = forward(
        {"amplitude": parameters[0], "rate": parameters[1]},
        ForwardDesign(context.design, {}),
        RandomKey(seed=35, stream="field-reference"),
    )
    return jnp.stack(
        (cast("jax.Array", result["total"]), cast("jax.Array", result["point"])),
        axis=-1,
    ), context


def log_likelihood(
    forward: CallableForward, context: Provenance
) -> Callable[[jax.Array], jax.Array]:
    """Bind one mesh outside tracing; native parameters remain dynamic inputs."""

    def score(p: jax.Array) -> jax.Array:
        out = forward(
            {"amplitude": p[0], "rate": p[1]},
            ForwardDesign(context.design, {}),
            RandomKey(seed=35, stream="field-reference"),
        )
        values = jnp.stack(
            (cast("jax.Array", out["total"]), cast("jax.Array", out["point"])), axis=-1
        )
        return cast("jax.Array", SENSOR.log_prob(values, jnp.asarray(DATA)).sum())

    return score


def _refinement_passed(
    rows: list[dict[str, Any]], *, refused: bool, limit: float
) -> bool:
    """Require complete finite outcomes before comparing successive errors."""
    keys = ("log_likelihood_error", "gradient_error")
    return (
        refused
        and len(rows) == 3
        and all(
            row["finite"] and all(np.isfinite(row[key]) for key in keys) for row in rows
        )
        and all(
            rows[index][key] <= limit * rows[index - 1][key]
            for index in (1, 2)
            for key in keys
        )
    )


def main() -> None:
    """Retain a fixed three-level refinement and incompatible-loader refusal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    plan: dict[str, Any] = {
        "levels": [0, 1, 2],
        "parameters": [1.2, 0.6],
        "maximum_successive_error_ratio": 0.3,
        "scope": "synthetic frozen quadratic field; no PDE or learned geometry",
    }
    (directory / "plan.json").write_text(json.dumps(plan, indent=2))
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = importlib.import_module("jax.experimental").enable_x64
    with enable():
        parameters = jnp.asarray(plan["parameters"])

        def exact_loglike(p: Any) -> Any:  # noqa: ANN401
            return SENSOR.log_prob(analytic(p), jnp.asarray(DATA)).sum()

        exact_ll, exact_grad = jax.value_and_grad(exact_loglike)(parameters)
        rows, contexts = [], []
        for level in plan["levels"]:
            forward, context = problem(level)

            ll, grad = jax.jit(jax.value_and_grad(log_likelihood(forward, context)))(
                parameters
            )
            outputs, _ = evaluate(level, parameters)
            np.savez(
                directory / f"level-{level}.npz",
                observations=np.asarray(outputs),
                parameters=np.asarray(parameters),
                data=DATA,
                log_likelihood=np.asarray(ll),
                gradient=np.asarray(grad),
                analytic_observations=np.asarray(analytic(parameters)),
                analytic_log_likelihood=np.asarray(exact_ll),
                analytic_gradient=np.asarray(exact_grad),
            )
            (directory / f"level-{level}-provenance.json").write_text(
                context.model_dump_json(indent=2)
            )
            ll_error = abs(float(ll - exact_ll))
            gradient_error = float(jnp.max(jnp.abs(grad - exact_grad)))
            finite = bool(
                all(
                    np.all(np.isfinite(np.asarray(value)))
                    for value in (
                        outputs,
                        parameters,
                        DATA,
                        ll,
                        grad,
                        analytic(parameters),
                        exact_ll,
                        exact_grad,
                        ll_error,
                        gradient_error,
                    )
                )
            )
            rows.append(
                {
                    "level": level,
                    "finite": finite,
                    "log_likelihood_error": ll_error if finite else None,
                    "gradient_error": gradient_error if finite else None,
                }
            )
            contexts.append(context)
    baseline_numerical = contexts[0].numerical
    if baseline_numerical is None:
        msg = "Missing numerical context"
        raise RuntimeError(msg)
    invariant = all(
        c.prior == contexts[0].prior
        and c.design == contexts[0].design
        and c.target.intended == contexts[0].target.intended
        and c.numerical is not None
        and c.numerical.field_prior == baseline_numerical.field_prior
        for c in contexts
    )
    if not invariant:
        msg = "Physical prior, design or intended target changed during refinement"
        raise RuntimeError(msg)
    refused = False
    try:
        Provenance.load_json(contexts[0].model_dump_json(), expected=contexts[-1])
    except ValueError:
        refused = True
    passed = _refinement_passed(
        rows, refused=refused, limit=plan["maximum_successive_error_ratio"]
    )
    (directory / "report.json").write_text(
        json.dumps(
            {
                "plan": plan,
                "rows": rows,
                "incompatible_loader_refused": refused,
                "passed": passed,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if not passed:
        msg = "Static physical-field refinement control failed"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
