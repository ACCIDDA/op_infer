"""Run only the prospectively fixed deterministic ODE controls for issue #147.

Every mesh/point result is retained, including failed controls. This command
cannot fit, generate a training bank or perform calibration. Numeric results use
compressed NPZ; its small JSON receipts contain identities, metrics and verdicts.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from synthetic_ode import (
    OUTPUTS,
    PLAN,
    PLAN_PATH,
    PRIOR,
    SPEC,
    SyntheticProblem,
    make_problem,
    manufactured_cohort,
    x64_context,
)
from synthetic_ode_reference import evaluate_reference, reference_log_likelihood

if TYPE_CHECKING:
    from typing import Literal

    from numpy.typing import NDArray

    from op_infer.cohort import UnitCohort

compile_spec = importlib.import_module("op_system").compile_spec


_native_effect_api: Any = jax


def _save(path: Path, value: object) -> None:
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def _reference(
    point: NDArray[np.float64], cohort: UnitCohort, kappa: float
) -> tuple[float, NDArray[np.float64]]:
    return reference_log_likelihood(
        point,
        times=cohort.times,
        observed=cohort.values,
        masks=cohort.masks,
        statuses={name: data["status"] for name, data in cohort.cell_data.items()},
        kappa=kappa,
    )


def scaled_error(actual: Any, expected: Any) -> float:  # noqa: ANN401 -- numeric arrays
    """Apply the frozen scaled maximum norm to every supplied component."""
    return float(np.max(np.abs(actual - expected) / (1 + np.abs(expected))))


def finite_difference_controls(
    cohort: UnitCohort, kappa: float, points: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Differentiate the independent root likelihood at every declared epsilon."""
    gradients, errors = [], []
    for point in points:
        _, gradient = _reference(point, cohort, kappa)
        by_step, by_error = [], []
        for epsilon in PLAN["finite_difference_relative_steps"]:
            differences = []
            for index in range(7):
                step = epsilon * (1 + abs(point[index]))
                shift = np.zeros(7)
                shift[index] = step
                left, _ = _reference(point - shift, cohort, kappa)
                right, _ = _reference(point + shift, cohort, kappa)
                differences.append((right - left) / (2 * step))
            by_step.append(differences)
            by_error.append(scaled_error(np.asarray(differences), gradient))
        gradients.append(by_step)
        errors.append(by_error)
    return np.asarray(gradients), np.asarray(errors)


def equation_controls(kappa: float, points: NDArray[np.float64], output: Path) -> float:
    """Compare compiled RHS/x/z readouts with direct scalar equation arithmetic."""
    compiled = compile_spec(SPEC)
    errors: list[float] = []
    actual: list[float] = []
    expected_values: list[float] = []
    for point in points:
        rates = np.exp(point[0] + math.exp(point[1]) * point[2:6])
        for rate in rates:
            params = {"rate": np.asarray(rate), "kappa": np.asarray(kappa)}
            rhs = compiled.bind(params)
            for x in (1.0, 0.37, 0.03):
                state = np.asarray((x, 1 - x))
                flux = rate * x / (1 + kappa * x)
                for t in (0.0, 0.5, 2.0):
                    rhs_value = np.asarray(rhs(t, state))
                    expected_rhs = np.asarray((-flux, flux))
                    errors.append(scaled_error(rhs_value, expected_rhs))
                    actual.extend(rhs_value)
                    expected_values.extend(expected_rhs)
                    for name, expected in zip(OUTPUTS, state, strict=True):
                        value = compiled.observables[name].eval_fn(t, state, **params)
                        errors.append(scaled_error(np.asarray(value), expected))
                        actual.append(float(np.asarray(value)))
                        expected_values.append(expected)
    np.savez_compressed(
        output,
        actual=np.asarray(actual),
        expected=np.asarray(expected_values),
        scaled_errors=np.asarray(errors),
    )
    return float(np.max(errors)) if np.isfinite(errors).all() else math.inf


def _run(directory: Path) -> None:  # noqa: C901, PLR0915 -- fixed prospective ladder
    """Retain all 64 numerical cases and require the two finest levels to pass.

    Raises:
        RuntimeError: A frozen numerical control fails or execution is not float64 CPU.
    """
    if (
        not bool(_native_effect_api.config.jax_enable_x64)
        or jax.default_backend() != "cpu"
    ):
        msg = "Synthetic controls require explicitly enabled float64 CPU execution"
        raise RuntimeError(msg)
    (directory / "plan.json").write_bytes(PLAN_PATH.read_bytes())
    _save(directory / "started.json", {"status": "running", "scope": PLAN["scope"]})
    points = np.asarray(PLAN["points"], dtype=np.float64)
    thresholds = PLAN["thresholds"]
    results = []
    failures = []
    for kappa in PLAN["model"]["kappa_values"]:
        cohorts = [manufactured_cohort(kappa, censored=c) for c in (False, True)]
        equation_error = equation_controls(
            kappa, points, directory / f"kappa-{kappa}-equations.npz"
        )
        fd = [finite_difference_controls(cohort, kappa, points) for cohort in cohorts]
        controls_pass = equation_error <= thresholds[
            "rhs_observable_scaled_max"
        ] and all(
            np.all(errors[:, -2:] <= thresholds["finite_difference_scaled_absolute"])
            for _values, errors in fd
        )
        data = {}
        for index, cohort in enumerate(cohorts):
            for channel in ("log_x", "z"):
                for name, array in (
                    ("times", cohort.times[channel]),
                    ("observed", cohort.values[channel]),
                    ("mask", cohort.masks[channel]),
                    *cohort.cell_data[channel].items(),
                ):
                    data[f"fixture{index}.{channel}.{name}"] = array
            data[f"fixture{index}.finite_difference"] = fd[index][0]
            data[f"fixture{index}.finite_difference_error"] = fd[index][1]
        np.savez_compressed(
            directory / f"kappa-{kappa}-inputs.npz", allow_pickle=False, **data
        )
        _save(
            directory / f"kappa-{kappa}-controls.json",
            {
                "rhs_observable_scaled_error": equation_error
                if math.isfinite(equation_error)
                else None,
                "passed": bool(controls_pass),
                "finite_difference_errors": [errors.tolist() for _values, errors in fd],
            },
        )
        if not controls_pass:
            failures.append(f"kappa-{kappa}-independent-controls")
        grid = cohorts[0].time_grid().times
        references = [evaluate_reference(point, grid, kappa=kappa) for point in points]
        expected_values = np.asarray(
            [np.stack((r.x, r.z, r.log_x), axis=-1) for r in references]
        )
        expected = [
            [_reference(point, cohort, kappa) for point in points] for cohort in cohorts
        ]
        expected_likelihood = np.asarray(
            [[value for value, _gradient in items] for items in expected]
        ).T
        expected_gradient = np.asarray(
            [[gradient for _value, gradient in items] for items in expected]
        ).transpose(1, 0, 2)
        for method in PLAN["methods"]:
            for steps in PLAN["steps_per_interval"]:
                tag = f"kappa-{kappa}-{method}-{steps}"
                problems = [
                    make_problem(
                        cohort,
                        kappa=kappa,
                        method=cast("Literal['rk4', 'dopri5']", method),
                        steps=steps,
                    )
                    for cohort in cohorts
                ]
                start = time.monotonic()
                evaluate = jax.jit(jax.vmap(problems[0].evaluate))

                def score(
                    point: Any,  # noqa: ANN401 -- native JAX function
                    bound: tuple[SyntheticProblem, ...] = tuple(problems),
                ) -> Any:  # noqa: ANN401 -- native JAX function
                    return jnp.stack(
                        [problem.log_likelihood(point) for problem in bound]
                    )

                # Two channel-complete likelihoods; derivatives are taken in the
                # seven independent latent coordinates, with no density Jacobian.
                score_and_gradient = jax.jit(
                    jax.vmap(lambda p: (score(p), jax.jacrev(score)(p)))
                )
                values, flags = jax.device_get(evaluate(jnp.asarray(points)))
                likelihood, gradient = jax.device_get(
                    score_and_gradient(jnp.asarray(points))
                )
                _native_effect_api.effects_barrier()
                elapsed = time.monotonic() - start
                metrics = {
                    "conservation_absolute": float(
                        np.max(np.abs(values[..., 0] + values[..., 1] - 1))
                    ),
                    "state_absolute": float(
                        np.max(np.abs(values[..., :2] - expected_values[..., :2]))
                    ),
                    "log_readout_absolute": float(
                        np.max(np.abs(values[..., 2] - expected_values[..., 2]))
                    ),
                    "total_log_likelihood_absolute": float(
                        np.max(np.abs(likelihood - expected_likelihood))
                    ),
                    "latent_gradient_scaled_absolute": scaled_error(
                        gradient, expected_gradient
                    ),
                }
                flags_pass = bool(
                    np.all(flags)
                    and np.isfinite(values).all()
                    and np.isfinite(likelihood).all()
                    and np.isfinite(gradient).all()
                    and values.dtype == np.float64
                    and gradient.dtype == np.float64
                )
                finite = all(math.isfinite(value) for value in metrics.values())
                passed = (
                    flags_pass
                    and finite
                    and all(
                        value <= thresholds[name] for name, value in metrics.items()
                    )
                )
                required = steps in PLAN["steps_per_interval"][-2:]
                np.savez_compressed(
                    directory / f"{tag}.npz",
                    points=points,
                    values=values,
                    flags=flags,
                    likelihood=likelihood,
                    gradient=gradient,
                    expected_values=expected_values,
                    expected_likelihood=expected_likelihood,
                    expected_gradient=expected_gradient,
                )
                receipt = {
                    "case": tag,
                    "points": len(points),
                    "required_finest_level": required,
                    "flags_pass": flags_pass,
                    "passed_thresholds": passed,
                    "metrics": {
                        name: value if math.isfinite(value) else None
                        for name, value in metrics.items()
                    },
                    "wall_seconds_compile_and_execute": elapsed,
                    "provenance": [
                        problem.model.forward.provenance.model_dump(mode="json")
                        for problem in problems
                    ],
                }
                _save(directory / f"{tag}.json", receipt)
                results.append(receipt)
                if not flags_pass or (required and not passed):
                    failures.append(tag)
                # Compilations from previous ladder levels are rebuildable;
                # raw outputs and source/identity receipts remain retained.
                del evaluate, score_and_gradient, problems
                _native_effect_api.clear_caches()
    _save(
        directory / "result.json",
        {
            "passed": not failures,
            "failed_controls": failures,
            "case_groups": len(results),
            "latent_cases": len(results) * len(points),
            "limits": PLAN["limits"],
            "parameter_names": PRIOR.parameter_names,
        },
    )
    if failures:
        msg = f"Synthetic deterministic controls failed: {failures}"
        raise RuntimeError(msg)


def qualify(directory: Path) -> None:
    """Own a new directory and retain unexpected failures with their tracebacks."""
    directory.mkdir(mode=0o700)
    try:
        _run(directory)
    except BaseException as error:
        _save(
            directory / "failed.json",
            {
                "status": "failed",
                "exception": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
                "planned_latent_cases": 64,
                "completion": "Missing per-level receipts remain unassessed",
            },
        )
        raise


def main() -> None:
    """Run the fixed controls in an explicitly new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with x64_context():
        qualify(args.directory)


if __name__ == "__main__":
    main()
