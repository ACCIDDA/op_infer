"""Run one fixed fail-stop engineering control, without MCMC or adaptation.

The caller owns the twelve-case registry, fresh worker resources and denominator.
Each case is a separate process. An expected failed numerical evaluation is kept
as failure evidence; only the enclosing engineering control can pass.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
import traceback
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from synthetic_ode import PLAN, PRIOR, make_problem, manufactured_cohort, x64_context
from synthetic_ode_reference import reference_log_likelihood
from synthetic_ode_smoke import (
    ProposalGuard,
    checked_likelihood,
    native_model,
    synchronize,
)

from op_infer.adapters.rng import jax_key
from op_infer.rng import RandomKey

CASES = (
    "valid-and-postprocess",
    "stage-invalid",
    "nonpositive-x",
    "nonfinite-readout",
    "nonfinite-likelihood",
    "time-origin",
    "one-unit",
    "prior-overflow",
    "native-verlet",
    "retained-collection",
    "outer-vmap-refused",
    "delayed-effect",
)


def _write(path: Path, value: object) -> None:
    with path.open("x") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


class _FaultChecked:
    """Inject a declared readout fault after actual checked engine execution."""

    def __init__(self, checked: Any, case: str) -> None:  # noqa: ANN401 -- test-only engine boundary
        self.original = checked
        self.case = case
        self.provenance = checked.provenance

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- test-only engine boundary
        result = self.original(*args, **kwargs)
        outputs = dict(result.outputs)
        name = "x_value" if self.case == "nonpositive-x" else "z_value"
        value = 0.0 if self.case == "nonpositive-x" else jnp.nan
        outputs[name] = outputs[name].at[0].set(value)
        return result._replace(outputs=outputs)


def _fault_problem(problem: Any, case: str) -> Any:  # noqa: ANN401 -- test-only fault composition
    if case in {"nonpositive-x", "nonfinite-readout"}:
        return replace(problem, checked=_FaultChecked(problem.checked, case))
    cohort = problem.cohort
    grid = cohort.time_grid()

    def time_grid() -> object:
        if case == "time-origin":
            return SimpleNamespace(
                times=jnp.asarray(grid.times).at[0, 0].set(-1.0).at[0, 1].set(-1.5),
                select=grid.select,
            )
        return grid

    def scoring(namespace: Any) -> dict[str, Any]:  # noqa: ANN401 -- native namespace
        arguments: dict[str, Any] = cohort.scoring_arguments(namespace)
        if case == "nonfinite-likelihood":
            arguments["observed"]["log_x"] = (
                arguments["observed"]["log_x"].at[0, 0].set(jnp.nan)
            )
        return arguments

    proxy = SimpleNamespace(
        layout=cohort.layout, time_grid=time_grid, scoring_arguments=scoring
    )
    return replace(problem, cohort=proxy)


def _same_bits(actual: Any, expected: Any) -> None:  # noqa: ANN401 -- native comparison boundary
    left, right = np.asarray(actual), np.asarray(expected)
    if (
        not np.isfinite(left).all()
        or not np.isfinite(right).all()
        or left.dtype != right.dtype
        or left.shape != right.shape
        or left.tobytes() != right.tobytes()
    ):
        msg = "Valid native values must be finite with identical dtype/shape/raw bytes"
        raise RuntimeError(msg)


def _valid(problem: Any, point: Any, guard: ProposalGuard, output: Path) -> None:  # noqa: ANN401, PLR0915 -- fixed native control with explicit evidence gates
    util = importlib.import_module("numpyro.infer.util")
    initialization = importlib.import_module("numpyro.infer.initialization")
    parameters = dict(zip(PRIOR.parameter_names, point, strict=True))
    plain, guarded = native_model(problem, None), native_model(problem, guard)

    def density(model: object, theta: Any) -> Any:  # noqa: ANN401 -- native density transform
        return util.log_density(
            model, (), {}, dict(zip(PRIOR.parameter_names, theta, strict=True))
        )[0]

    eager_plain = jax.value_and_grad(lambda theta: density(plain, theta))
    eager_guarded = jax.value_and_grad(lambda theta: density(guarded, theta))
    modes: tuple[tuple[Any, Any], ...] = (
        (eager_plain, eager_guarded),
        (jax.jit(eager_plain), jax.jit(eager_guarded)),
    )
    actual_values, actual_gradients, root_values, root_gradients, metrics = (
        [],
        [],
        [],
        [],
        [],
    )
    cohort = problem.cohort
    centers = np.asarray((-0.75, np.log(0.15), 0.0, 0.0, 0.0, 0.0, 0.0))
    scales = np.asarray((0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0))
    for index, coordinates in enumerate(PLAN["points"]):
        host = np.asarray(coordinates, dtype=np.float64)
        value, gradient = reference_log_likelihood(
            host,
            times=cohort.times,
            observed=cohort.values,
            masks=cohort.masks,
            statuses={name: data["status"] for name, data in cohort.cell_data.items()},
            kappa=0.75,
        )
        expected_value = (
            value
            - 0.5 * np.sum(((host - centers) / scales) ** 2)
            - np.log(scales).sum()
            - 3.5 * np.log(2 * np.pi)
        )
        expected_gradient = gradient - (host - centers) / scales**2
        if not np.isfinite(expected_value) or not np.isfinite(expected_gradient).all():
            msg = f"Independent joint reference is nonfinite at point {index}"
            raise RuntimeError(msg)
        root_values.append(expected_value)
        root_gradients.append(expected_gradient)
        by_mode_values, by_mode_gradients = [], []
        for mode, (reference_evaluate, actual_evaluate) in enumerate(modes):
            native = jnp.asarray(host)
            reference, actual = reference_evaluate(native), actual_evaluate(native)
            synchronize((reference, actual))
            if np.shape(actual[0]) != () or np.shape(actual[1]) != (7,):
                msg = "Require a scalar density and all seven latent gradients"
                raise RuntimeError(msg)
            for observed, expected in zip(actual, reference, strict=True):
                _same_bits(observed, expected)
            value_error = float(np.abs(np.asarray(actual[0]) - expected_value))
            gradient_error = float(
                np.max(
                    np.abs(np.asarray(actual[1]) - expected_gradient)
                    / (1 + np.abs(expected_gradient))
                )
            )
            if (
                not np.isfinite(value_error)
                or not np.isfinite(gradient_error)
                or value_error > 1e-4
                or gradient_error > 2e-4
            ):
                msg = (
                    "Native joint density/gradient failed the frozen "
                    f"root-reference thresholds at point {index}, mode {mode}"
                )
                raise RuntimeError(msg)
            by_mode_values.append(np.asarray(actual[0]))
            by_mode_gradients.append(np.asarray(actual[1]))
            metrics.append(
                {
                    "point": index,
                    "mode": mode,
                    "density_absolute_error": value_error,
                    "gradient_scaled_error": gradient_error,
                }
            )
        actual_values.append(by_mode_values)
        actual_gradients.append(by_mode_gradients)
    initialized = util.initialize_model(
        jax_key(RandomKey(seed=867146, stream="synthetic-smoke.guard-control")),
        guarded,
        init_strategy=initialization.init_to_value(values=parameters),
    )
    synchronize(initialized.param_info)
    _write(
        output / "numerical-failure.json", {"status": "injected-postprocess-sentinel"}
    )
    batch = {
        name: jnp.stack((value, value))
        for name, value in initialized.param_info.z.items()
    }
    reported = jax.jit(jax.vmap(initialized.postprocess_fn))(batch)
    synchronize(reported)
    if set(reported) != set(PRIOR.parameter_names):
        msg = "Native postprocess must return exactly the seven original latent sites"
        raise RuntimeError(msg)
    for name, values in reported.items():
        _same_bits(values, batch[name])
    np.savez_compressed(
        output / "valid-native-density.npz",
        points=np.asarray(PLAN["points"]),
        density=np.asarray(actual_values),
        gradient=np.asarray(actual_gradients),
        independent_density=np.asarray(root_values),
        independent_gradient=np.asarray(root_gradients),
    )
    _write(output / "valid-reference-metrics.json", metrics)


def _fault_codes_match(case: str, output: Path) -> bool:  # noqa: C901, PLR0911 -- fixed case-specific flag registry
    codes = np.asarray(
        json.loads((output / "numerical-failure.json").read_text())["flags"]
    )
    if case == "delayed-effect":
        return bool(codes.shape == (1,) and codes[0] == 0)
    if codes.shape != (54,) or not np.isin(codes, (0, 1)).all():
        return False
    units, theta, global_flags = codes[:44].reshape(4, 11), codes[44:51], codes[51:]
    if not theta.all():
        return False
    if case in {"stage-invalid", "retained-collection"}:
        return bool(not units[:, :6].all())
    if case == "nonpositive-x":
        return bool(
            units[:, :6].all() and not units[:, 8].all() and not units[:, 9].all()
        )
    if case == "nonfinite-readout":
        return bool(units[:, :6].all() and units[:, 8].all() and not units[:, 9].all())
    if case == "nonfinite-likelihood":
        return bool(units.all() and tuple(global_flags) == (0, 1, 0))
    if case == "time-origin":
        return bool(units[[1, 2, 3]].all() and not units[0, 6] and not units[0, 7])
    if case == "one-unit":
        return bool(units[[0, 2, 3]].all() and not units[1].all() and not units[1, 10])
    if case == "prior-overflow":
        return bool(units.all() and tuple(global_flags) == (1, 0, 0))
    if case == "native-verlet":
        return bool(not units.all())
    return False


def _run(case: str, output: Path) -> dict[str, object]:  # noqa: C901, PLR0912, PLR0915 -- fixed finite control registry
    for name, required in (
        ("jax", "0.12.2"),
        ("jaxlib", "0.12.2"),
        ("numpyro", "0.23.0"),
    ):
        if version(name) != required:
            msg = f"This guard qualification requires {name}=={required}"
            raise RuntimeError(msg)
    if jax.default_backend() != "cpu":
        msg = "Guard qualification requires CPU"
        raise RuntimeError(msg)
    problem = make_problem(manufactured_cohort(0.75), kappa=0.75)
    point = jnp.asarray(PLAN["points"][0])
    guard = ProposalGuard(output)
    if case == "valid-and-postprocess":
        _valid(problem, point, guard, output)
        return {
            "passed": True,
            "claim": (
                "four-point finite independent joint density/gradient "
                "and pure postprocess only"
            ),
            "native_MCMC_routes": 0,
            "adaptation_transitions": 0,
        }
    if case in {
        "nonpositive-x",
        "nonfinite-readout",
        "nonfinite-likelihood",
        "time-origin",
    }:
        problem = _fault_problem(problem, case)
    invalid = point
    if case == "stage-invalid":
        invalid = point.at[0].set(20.0)
    elif case == "one-unit":
        invalid = point.at[3].set(1e6)
    elif case == "prior-overflow":
        invalid = point.at[6].set(1e200)
    update: Any = None
    state: Any = None
    if case == "native-verlet":
        native = importlib.import_module("numpyro.infer.hmc_util")

        def potential(theta: Any) -> Any:  # noqa: ANN401 -- native deterministic potential
            return -(
                checked_likelihood(problem, theta, guard)
                + PRIOR.log_prob(dict(zip(PRIOR.parameter_names, theta, strict=True)))
            )

        initialize, update = native.velocity_verlet(
            potential, native.euclidean_kinetic_energy
        )
        state = initialize(point, jnp.zeros(7).at[0].set(1e4))
        synchronize(state)
        if (output / "numerical-failure.json").exists():
            msg = "Verlet must start from a successfully synchronized valid state"
            raise RuntimeError(msg)
    if case in {"stage-invalid", "retained-collection"}:
        initial_value = checked_likelihood(problem, point, guard)
        synchronize(initial_value)
        if (
            not np.isfinite(np.asarray(initial_value))
            or (output / "numerical-failure.json").exists()
        ):
            msg = "Native collection must start from a synchronized valid evaluation"
            raise RuntimeError(msg)
    original_error = None
    original_trace = ""
    try:
        if case == "native-verlet":
            result = jax.jit(lambda current: update(1.0, jnp.ones(7), current))(state)
        elif case in {"stage-invalid", "retained-collection"}:
            native_collection = importlib.import_module("numpyro.util")
            points = jnp.stack((point, point.at[0].set(20.0), point))

            def step(current: Any) -> Any:  # noqa: ANN401 -- native collection body, not a sampler
                index, _value = current
                return index + 1, checked_likelihood(problem, points[index], guard)

            result = native_collection.fori_collect(
                2 if case == "stage-invalid" else 0,
                3,
                step,
                (jnp.asarray(0), jnp.asarray(0.0)),
                transform=lambda current: current[1],
                collection_size=1 if case == "stage-invalid" else 3,
                progbar=False,
            )
        elif case == "prior-overflow":
            native_util = importlib.import_module("numpyro.infer.util")
            strategy = importlib.import_module("numpyro.infer.initialization")
            result = native_util.initialize_model(
                jax_key(RandomKey(seed=867146, stream="synthetic-smoke.guard-control")),
                native_model(problem, guard),
                init_strategy=strategy.init_to_value(
                    values=dict(zip(PRIOR.parameter_names, invalid, strict=True))
                ),
            ).param_info
        elif case == "outer-vmap-refused":
            result = jax.jit(
                jax.vmap(lambda theta: checked_likelihood(problem, theta, guard))
            )(jnp.stack((point, point)))
        elif case == "delayed-effect":

            def delayed(valid: Any, flags: Any) -> None:  # noqa: ANN401 -- fixed host callback
                time.sleep(0.02)
                guard._host(valid, flags)  # noqa: SLF001 -- intentional failure control

            io_callback = importlib.import_module("jax.experimental").io_callback

            def ignored() -> Any:  # noqa: ANN401 -- unused-output effect control
                io_callback(
                    delayed,
                    None,
                    jnp.asarray(0, dtype=jnp.bool_),
                    jnp.asarray([0], dtype=jnp.int32),
                    ordered=True,
                )
                return jnp.asarray(1.0)

            result = jax.jit(ignored)()
        else:
            result = jax.jit(lambda theta: checked_likelihood(problem, theta, guard))(
                invalid
            )
        synchronize(result)
    except BaseException as error:  # noqa: BLE001 -- preserve expected original control failure
        original_error = error
        original_trace = traceback.format_exc()
        _write(
            output / "expected-original-error.json",
            {"type": type(error).__name__, "traceback": original_trace},
        )
    secondary = None
    try:
        synchronize(None)
    except BaseException as error:  # noqa: BLE001 -- retain secondary asynchronous errors separately
        secondary = type(error).__name__
        _write(
            output / "expected-secondary-error.json",
            {"type": secondary, "traceback": traceback.format_exc()},
        )
    event = (output / "numerical-failure.json").exists()
    vmap_refusal = (
        case == "outer-vmap-refused"
        and not event
        and original_error is not None
        and all(
            term in str(original_error).lower()
            for term in ("vmap", "ordered", "callback")
        )
    )
    identified_guard = (
        event
        and (
            "RuntimeError: Synthetic checked proposal failed; "
            "numerical-failure.json retained"
        )
        in original_trace
    )
    if identified_guard:
        identified_guard = _fault_codes_match(case, output)
    passed = original_error is not None and (identified_guard or vmap_refusal)
    if not passed:
        msg = "Numerical fault did not propagate with its original expected evidence"
        raise RuntimeError(msg)
    return {
        "passed": True,
        "expected_numerical_failure": event,
        "secondary_exception": secondary,
        "native_MCMC_routes": 0,
        "adaptation_transitions": 0,
    }


def main() -> None:
    """Create a fresh control directory and retain success or decisive failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(mode=0o700)
    _write(
        args.directory / "started.json",
        {"case": args.case, "status": "running", "native_MCMC_routes": 0},
    )
    try:
        with x64_context():
            result = _run(args.case, args.directory)
        _write(args.directory / "control-result.json", result)
    except BaseException as error:
        _write(
            args.directory / "failed.json",
            {"type": type(error).__name__, "traceback": traceback.format_exc()},
        )
        raise


if __name__ == "__main__":
    main()
