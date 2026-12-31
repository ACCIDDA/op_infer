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
    "transient-scan",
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
                times=jnp.asarray(grid.times).at[0, 0].set(-1.0), select=grid.select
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


def _valid(problem: Any, point: Any, guard: ProposalGuard, output: Path) -> None:  # noqa: ANN401 -- fixed native control
    util = importlib.import_module("numpyro.infer.util")
    initialization = importlib.import_module("numpyro.infer.initialization")
    parameters = dict(zip(PRIOR.parameter_names, point, strict=True))
    plain = native_model(problem, None)
    guarded = native_model(problem, guard)

    def density(model: object, theta: Any) -> Any:  # noqa: ANN401 -- native density transform
        return util.log_density(
            model, (), {}, dict(zip(PRIOR.parameter_names, theta, strict=True))
        )[0]

    reference = jax.jit(jax.value_and_grad(lambda theta: density(plain, theta)))(point)
    actual = jax.jit(jax.value_and_grad(lambda theta: density(guarded, theta)))(point)
    synchronize((reference, actual))
    for value, expected in zip(actual, reference, strict=True):
        np.testing.assert_array_equal(np.asarray(value), np.asarray(expected))
    initialized = util.initialize_model(
        jax_key(RandomKey(seed=867146, stream="synthetic-smoke.guard-control")),
        guarded,
        init_strategy=initialization.init_to_value(values=parameters),
    )
    synchronize(initialized.param_info)
    # Gaussian latent transforms are identity and there are no deterministic sites.
    # An existing failed guard marker detects accidental model replay during vmap.
    _write(
        output / "numerical-failure.json", {"status": "injected-postprocess-sentinel"}
    )
    batch = {
        name: jnp.stack((value, value))
        for name, value in initialized.param_info.z.items()
    }
    reported = jax.jit(jax.vmap(initialized.postprocess_fn))(batch)
    synchronize(reported)
    for name, values in reported.items():
        np.testing.assert_array_equal(np.asarray(values), np.asarray(batch[name]))
    np.savez_compressed(
        output / "valid-native-density.npz",
        density=np.asarray(actual[0]),
        gradient=np.asarray(actual[1]),
    )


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
            "claim": "valid density/gradient and pure postprocess only",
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
    original_error = None
    original_trace = ""
    try:
        if case == "native-verlet":
            native = importlib.import_module("numpyro.infer.hmc_util")

            def potential(theta: Any) -> Any:  # noqa: ANN401 -- native deterministic potential
                return -(
                    checked_likelihood(problem, theta, guard)
                    + PRIOR.log_prob(
                        dict(zip(PRIOR.parameter_names, theta, strict=True))
                    )
                )

            initialize, update = native.velocity_verlet(
                potential, native.euclidean_kinetic_energy
            )
            momentum = jnp.zeros(7).at[0].set(1e4)
            state = initialize(point, momentum)
            synchronize(state)
            result = jax.jit(lambda state: update(1.0, jnp.ones(7), state))(state)
        elif case == "transient-scan":
            points = jnp.stack((point, point.at[0].set(20.0), point))

            def step(_carry: Any, theta: Any) -> tuple[Any, Any]:  # noqa: ANN401 -- native control loop
                value = checked_likelihood(problem, theta, guard)
                return value, value

            result = jax.jit(
                lambda values: jax.lax.scan(step, jnp.asarray(0.0), values)
            )(points)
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
    if case == "one-unit" and identified_guard:
        codes = np.asarray(
            json.loads((output / "numerical-failure.json").read_text())["flags"]
        )
        unit_flags = codes[:-10].reshape(4, -1)
        identified_guard = bool(unit_flags[[0, 2, 3]].all() and not unit_flags[1].all())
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
