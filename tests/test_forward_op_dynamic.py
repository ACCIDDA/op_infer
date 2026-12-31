"""Dynamic output times with a fixed loop length against independent references."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest
from array_api_compat import array_namespace

from op_infer.adapters.op import (
    DynamicFixedForwardSettings,
    FixedForwardSettings,
    compiled_forward,
    compiled_observation_reference,
    fixed_forward_mesh_reference,
    fixed_forward_settings_reference,
    structural_model_reference,
)
from op_infer.forward import ForwardDesign
from op_infer.posterior import Provenance
from op_infer.rng import RandomKey
from tests.test_forward_op import backend, host
from tests.test_provenance import provenance

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from op_infer.forward import CallableForward

compiler = pytest.importorskip("op_system")
pytest.importorskip("op_system.identity")
pytest.importorskip("op_engine")

KEY = RandomKey(seed=1, stream="simulation")
TIMES = (0.2, 0.5, 1.3, 2.0)
SPEC = {
    "kind": "expr",
    "state": ["x"],
    "equations": {"x": "-rate*x"},
    "observables": {"value": {"expr": "scale*x"}},
}


def dynamic_fixture(  # noqa: PLR0913 - independent static execution choices
    *,
    output_count: int = len(TIMES),
    steps: int = 4,
    method: Literal["euler", "heun", "rk4", "dopri5"] = "rk4",
    loop: Literal["auto", "scan", "unroll"] = "auto",
    checkpoint: bool = False,
    dtype: Literal["float32", "float64"] = "float64",
) -> tuple[Any, DynamicFixedForwardSettings, Provenance]:
    """Bind one linear decay to a dynamic-time rule and matching provenance."""
    compiled = compiler.compile_spec(SPEC)
    settings = DynamicFixedForwardSettings(
        output_count=output_count,
        steps_per_interval=steps,
        method=method,
        fixed_loop=loop,
        checkpoint=checkpoint,
        dtype=dtype,
    )
    return compiled, settings, _bound(compiled, settings)


def _bound(
    compiled: Any,  # noqa: ANN401
    settings: FixedForwardSettings | DynamicFixedForwardSettings,
) -> Provenance:
    base = provenance().with_structural_model(structural_model_reference(compiled))
    assert base.numerical is not None
    numerical = base.numerical.model_copy(
        update={
            "solver": fixed_forward_settings_reference(settings),
            "time_mesh": fixed_forward_mesh_reference(settings),
            "observation": compiled_observation_reference(compiled, ("value",)),
        }
    )
    return Provenance.model_validate({**base.model_dump(), "numerical": numerical})


def _initial(theta: Mapping[str, object], _design: object) -> object:
    xp = array_namespace(theta["initial"])
    return xp.reshape(theta["initial"], (1,))


def _times(theta: Mapping[str, object], _design: object) -> object:
    return theta["times"]


def dynamic_adapter(
    compiled: Any,  # noqa: ANN401
    settings: DynamicFixedForwardSettings,
    expected: Provenance,
) -> CallableForward:
    """Pass the initial value and output times as traced parameters."""
    return compiled_forward(
        compiled,
        settings=settings,
        initial_state=_initial,
        parameter_names=("rate", "scale", "initial", "times"),
        output_names=("value",),
        provenance=expected,
        output_times=_times,
    )


def _closed_form(rate: float, initial: float, times: NDArray[Any]) -> NDArray[Any]:
    return np.asarray(3.0 * initial * np.exp(-rate * (times - times[0])))


def _numpy_sum(forward: CallableForward, design: ForwardDesign, args: Any) -> float:  # noqa: ANN401
    rate, initial, times = args
    theta = {
        "rate": np.asarray(rate),
        "scale": np.asarray(3.0),
        "initial": np.asarray(initial),
        "times": np.asarray(times),
    }
    return float(np.sum(host(forward(theta, design, KEY)["value"])))


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("steps", [4, 8])
def test_values_and_gradients_match_closed_forms_and_differences(
    name: str, steps: int
) -> None:
    """Parameter, initial-state and time derivatives include the moving mesh."""
    compiled, settings, expected = dynamic_fixture(steps=steps)
    design = ForwardDesign(expected.design, None)
    reference = dynamic_adapter(compiled, settings, expected)
    rate, initial, times = 0.7, 2.0, np.asarray(TIMES)
    exact = _closed_form(rate, initial, times)
    exact_rate = -np.sum((times - times[0]) * exact)
    exact_initial = np.sum(exact) / initial
    exact_times = np.concatenate(([rate * np.sum(exact[1:])], -rate * exact[1:]))
    step = 1e-6
    differences = [
        (
            _numpy_sum(reference, design, (rate + step, initial, times))
            - _numpy_sum(reference, design, (rate - step, initial, times))
        )
        / (2 * step),
        (
            _numpy_sum(reference, design, (rate, initial + step, times))
            - _numpy_sum(reference, design, (rate, initial - step, times))
        )
        / (2 * step),
        *(
            (
                _numpy_sum(reference, design, (rate, initial, times + step * unit))
                - _numpy_sum(reference, design, (rate, initial, times - step * unit))
            )
            / (2 * step)
            for unit in np.eye(len(TIMES))
        ),
    ]
    with backend(name) as (xp, jax):
        forward = dynamic_adapter(compiled, settings, expected)

        def total(r: Any, a: Any, t: Any) -> Any:  # noqa: ANN401
            values = forward(
                {
                    "rate": r,
                    "scale": xp.asarray(3.0, dtype=xp.float64),
                    "initial": a,
                    "times": t,
                },
                design,
                KEY,
            )["value"]
            return values, xp.sum(values)

        r, a, t = (
            xp.asarray(value, dtype=xp.float64) for value in (rate, initial, times)
        )
        if jax is not None:
            values = jax.jit(lambda r, a, t: total(r, a, t)[0])(r, a, t)
            grads = jax.jit(
                jax.grad(lambda r, a, t: total(r, a, t)[1], argnums=(0, 1, 2))
            )(r, a, t)
        elif name == "torch":
            for value in (r, a, t):
                value.requires_grad_()
            values, summed = total(r, a, t)
            summed.backward()
            grads = (r.grad, a.grad, t.grad)
        else:
            values = total(r, a, t)[0]
            grads = (differences[0], differences[1], np.asarray(differences[2:]))
        assert values.shape == (len(TIMES),)
        # Classical RK4 global error scales as h^4; h halves between counts.
        error_bound = {4: 1e-5, 8: 1e-6}[steps]
        np.testing.assert_allclose(host(values), exact, atol=error_bound, rtol=0)
        observed = (
            float(host(grads[0])),
            float(host(grads[1])),
            host(grads[2]),
        )
        np.testing.assert_allclose(observed[0], exact_rate, atol=10 * error_bound)
        np.testing.assert_allclose(observed[1], exact_initial, atol=10 * error_bound)
        np.testing.assert_allclose(observed[2], exact_times, atol=10 * error_bound)
        np.testing.assert_allclose(observed[0], differences[0], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(observed[1], differences[1], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(
            observed[2], np.asarray(differences[2:]), rtol=1e-6, atol=1e-8
        )


def test_step_count_controls_the_discretization_error() -> None:
    """Halving every substep reduces the RK4 error by about sixteen."""
    times = np.asarray(TIMES)
    errors = []
    for steps in (4, 8):
        compiled, settings, expected = dynamic_fixture(steps=steps)
        forward = dynamic_adapter(compiled, settings, expected)
        values = forward(
            {
                "rate": np.asarray(0.7),
                "scale": np.asarray(3.0),
                "initial": np.asarray(1.0),
                "times": times,
            },
            ForwardDesign(expected.design, None),
            KEY,
        )["value"]
        errors.append(np.max(np.abs(values - _closed_form(0.7, 1.0, times))))
    assert 14 < errors[0] / errors[1] < 18


@pytest.mark.parametrize("method", ["rk4", "dopri5"])
@pytest.mark.parametrize(
    ("loop", "checkpoint"), [("scan", True), ("scan", False), ("unroll", False)]
)
def test_vmap_over_units_equals_separate_unit_forwards(
    method: Literal["rk4", "dopri5"],
    loop: Literal["scan", "unroll"],
    *,
    checkpoint: bool,
) -> None:
    """One compiled JAX forward serves units with different times and partitions."""
    compiled, settings, expected = dynamic_fixture(
        steps=5, method=method, loop=loop, checkpoint=checkpoint
    )
    unit_times = np.asarray(
        [[0.0, 0.25, 0.5, 0.75], [0.3, 0.4, 1.9, 2.2], [-1.0, 0.0, 0.1, 3.0]]
    )
    rates = np.asarray([0.4, 0.9, 1.3])
    initials = np.asarray([1.0, 2.0, 0.5])
    design = ForwardDesign(expected.design, None)
    _, eager, eager_expected = dynamic_fixture(steps=5, method=method, loop="unroll")
    numpy_forward = dynamic_adapter(compiled, eager, eager_expected)
    separate = np.stack(
        [
            host(
                numpy_forward(
                    {
                        "rate": np.asarray(rate),
                        "scale": np.asarray(3.0),
                        "initial": np.asarray(initial),
                        "times": times,
                    },
                    ForwardDesign(eager_expected.design, None),
                    KEY,
                )["value"]
            )
            for rate, initial, times in zip(rates, initials, unit_times, strict=True)
        ]
    )
    with backend("jax") as (xp, jax):
        forward = dynamic_adapter(compiled, settings, expected)
        traces: list[None] = []

        def values(rate: Any, initial: Any, times: Any) -> Any:  # noqa: ANN401
            traces.append(None)
            return forward(
                {
                    "rate": rate,
                    "scale": xp.asarray(3.0),
                    "initial": initial,
                    "times": times,
                },
                design,
                KEY,
            )["value"]

        batched = jax.jit(jax.vmap(values))
        result = batched(
            xp.asarray(rates), xp.asarray(initials), xp.asarray(unit_times)
        )
        traced = len(traces)
        batched(xp.asarray(rates), xp.asarray(initials), xp.asarray(unit_times + 0.5))
        assert len(traces) == traced
        scans = [
            eq
            for eq in jax.make_jaxpr(values)(
                xp.asarray(0.4), xp.asarray(1.0), xp.asarray(unit_times[0])
            ).jaxpr.eqns
            if eq.primitive.name == "scan"
        ]
        assert bool(scans) == (loop == "scan")
    np.testing.assert_allclose(np.asarray(result), separate, rtol=1e-13, atol=1e-15)
    # Unit 0's uniform grid is the static planner's grid with max_step 0.05.
    static = FixedForwardSettings(
        times=tuple(unit_times[0]), max_step=0.05, method=method
    )
    static_forward = compiled_forward(
        compiled,
        settings=static,
        initial_state=_initial,
        parameter_names=("rate", "scale", "initial"),
        output_names=("value",),
        provenance=_bound(compiled, static),
    )
    np.testing.assert_allclose(
        host(
            static_forward(
                {
                    "rate": np.asarray(rates[0]),
                    "scale": np.asarray(3.0),
                    "initial": np.asarray(initials[0]),
                },
                design,
                KEY,
            )["value"]
        ),
        separate[0],
        rtol=1e-12,
    )


def test_single_and_repeated_output_times() -> None:
    """One time returns the initial observation; a repeated time pads exactly."""
    compiled, settings, expected = dynamic_fixture(output_count=1)
    design = ForwardDesign(expected.design, None)
    theta = {
        "rate": np.asarray(0.7),
        "scale": np.asarray(3.0),
        "initial": np.asarray(2.0),
    }
    single = host(
        dynamic_adapter(compiled, settings, expected)(
            {**theta, "times": np.asarray([0.4])}, design, KEY
        )["value"]
    )
    np.testing.assert_array_equal(single, [6.0])
    compiled, settings, expected = dynamic_fixture(output_count=4)
    padded = host(
        dynamic_adapter(compiled, settings, expected)(
            {**theta, "times": np.asarray([0.0, 0.5, 1.0, 1.0])},
            ForwardDesign(expected.design, None),
            KEY,
        )["value"]
    )
    assert padded[2] == padded[3]


def test_settings_and_mesh_references_record_the_rule() -> None:
    """References change with the rule, refuse a static mesh and bound work."""
    compiled, settings, expected = dynamic_fixture(steps=4)
    refined = settings.model_copy(update={"steps_per_interval": 8})
    assert fixed_forward_mesh_reference(refined) != fixed_forward_mesh_reference(
        settings
    )
    assert fixed_forward_settings_reference(refined) != (
        fixed_forward_settings_reference(settings)
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        dynamic_adapter(compiled, refined, expected)
    with pytest.raises(ValueError, match="max_internal_steps"):
        DynamicFixedForwardSettings(
            output_count=11, steps_per_interval=10, max_internal_steps=99
        )
    with pytest.raises(ValueError, match="checkpointing"):
        DynamicFixedForwardSettings(
            output_count=2, steps_per_interval=1, checkpoint=True
        )


def test_binding_and_call_refuse_inconsistent_times() -> None:
    """Dynamic settings need a time factory returning native (K,) state-dtype times."""
    compiled, settings, expected = dynamic_fixture()
    with pytest.raises(ValueError, match="output_times is required"):
        compiled_forward(
            compiled,
            settings=settings,
            initial_state=_initial,
            parameter_names=("rate", "scale", "initial"),
            output_names=("value",),
            provenance=expected,
        )
    static = FixedForwardSettings(times=TIMES)
    with pytest.raises(ValueError, match="output_times is required"):
        compiled_forward(
            compiled,
            settings=static,
            initial_state=_initial,
            parameter_names=("rate", "scale", "initial"),
            output_names=("value",),
            provenance=_bound(compiled, static),
            output_times=_times,
        )
    forward = dynamic_adapter(compiled, settings, expected)
    theta = {
        "rate": np.asarray(0.7),
        "scale": np.asarray(3.0),
        "initial": np.asarray(2.0),
    }
    design = ForwardDesign(expected.design, None)
    for times in (np.asarray(TIMES[:3]), np.asarray(TIMES, dtype=np.float32)):
        with pytest.raises(ValueError, match="output times must be"):
            forward({**theta, "times": times}, design, KEY)


@pytest.mark.parametrize("output_count", [1, 2, 3])
@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_jax_scan_short_grids_match_eager_steps(
    output_count: int, method: Literal["rk4", "dopri5"]
) -> None:
    """The scan's initial-only, bootstrap-only and grouped branches match NumPy."""
    times = np.asarray([0.1, 0.6, 0.9][:output_count])
    theta = {"rate": 0.7, "scale": 3.0, "initial": 2.0}
    _, eager, eager_expected = dynamic_fixture(
        output_count=output_count, steps=3, method=method, loop="unroll"
    )
    compiled, settings, expected = dynamic_fixture(
        output_count=output_count, steps=3, method=method, loop="scan"
    )
    reference = host(
        dynamic_adapter(compiled, eager, eager_expected)(
            {**{k: np.asarray(v) for k, v in theta.items()}, "times": times},
            ForwardDesign(eager_expected.design, None),
            KEY,
        )["value"]
    )
    with backend("jax") as (xp, jax):
        forward = dynamic_adapter(compiled, settings, expected)

        def values(t: Any) -> Any:  # noqa: ANN401
            native = {k: xp.asarray(v, dtype=xp.float64) for k, v in theta.items()}
            return forward(
                {**native, "times": t}, ForwardDesign(expected.design, None), KEY
            )["value"]

        result = host(jax.jit(values)(xp.asarray(times)))
    assert result.shape == (output_count,)
    np.testing.assert_allclose(result, reference, rtol=1e-14)


def test_dynamic_binding_refuses_noncallable_times() -> None:
    """The dynamic output-time factory must be callable."""
    compiled, settings, expected = dynamic_fixture()
    with pytest.raises(TypeError, match="output_times must be callable"):
        compiled_forward(
            compiled,
            settings=settings,
            initial_state=_initial,
            parameter_names=("rate", "scale", "initial", "times"),
            output_names=("value",),
            provenance=expected,
            output_times=cast("Any", TIMES),
        )


def test_dynamic_binding_refuses_state_maps() -> None:
    """State maps, which need op_system 0.11, are refused with dynamic times."""
    pytest.importorskip("op_system.impulses")
    _compiled, settings, _expected = dynamic_fixture()
    mapped = compiler.compile_spec(
        {
            **SPEC,
            "impulses": [
                {
                    "time": 0.5,
                    "updates": [{"target": "x", "operation": "add", "expr": "1.0"}],
                }
            ],
        }
    )
    with pytest.raises(NotImplementedError, match="does not execute state maps"):
        dynamic_adapter(mapped, settings, _bound(mapped, settings))
