"""Fitted origins for dynamic output times against independent references."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest

from op_infer.adapters.op import (
    DynamicFixedForwardSettings,
    compiled_forward,
    compiled_forward_checked,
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

compiler = pytest.importorskip("op_system")
pytest.importorskip("op_system.identity")
pytest.importorskip("op_engine")

KEY = RandomKey(seed=1, stream="simulation")
TIMES = (0.2, 0.5, 1.3, 2.0)
RATE, INITIAL = 0.7, 2.0
# Explicit time dependence detects a right-hand side or observable evaluated at the
# wrong time.
SPEC = {
    "kind": "expr",
    "state": ["x"],
    "equations": {"x": "-rate*t*x"},
    "observables": {"value": {"expr": "3.0*x*(1 + t)"}},
}


def _settings(**changes: Any) -> DynamicFixedForwardSettings:  # noqa: ANN401
    values = {"output_count": len(TIMES), "steps_per_interval": 8, **changes}
    return DynamicFixedForwardSettings(**{"fitted_origin": True, **values})


def _bind(
    settings: DynamicFixedForwardSettings,
    *,
    checks: object = None,
    spec: Mapping[str, object] = SPEC,
    **changes: Any,  # noqa: ANN401
) -> tuple[Any, ForwardDesign]:
    compiled = compiler.compile_spec(spec)
    base = provenance().with_structural_model(structural_model_reference(compiled))
    assert base.numerical is not None
    numerical = base.numerical.model_copy(
        update={
            "solver": fixed_forward_settings_reference(settings),
            "time_mesh": fixed_forward_mesh_reference(settings),
            "observation": compiled_observation_reference(compiled, ("value",)),
        }
    )
    expected = Provenance.model_validate({**base.model_dump(), "numerical": numerical})
    options: dict[str, Any] = {
        "settings": settings,
        "initial_state": lambda theta, _design: theta["initial"].reshape((1,)),
        "parameter_names": ("rate", "initial", "times", "origin"),
        "output_names": ("value",),
        "provenance": expected,
        "output_times": lambda theta, _design: theta["times"],
        "origin": lambda theta, _design: theta["origin"],
        **changes,
    }
    forward: Any = (
        compiled_forward(compiled, **options)
        if checks is None
        else compiled_forward_checked(compiled, checks=checks, **options)
    )
    return forward, ForwardDesign(expected.design, None)


def _theta(xp: Any, origin: object, times: object = TIMES) -> Mapping[str, Any]:  # noqa: ANN401
    values = {"rate": RATE, "initial": INITIAL, "times": times, "origin": origin}
    return {k: xp.asarray(v, dtype=xp.float64) for k, v in values.items()}


def _exact(origin: float) -> tuple[NDArray[Any], NDArray[Any]]:
    times = np.asarray(TIMES)
    later = times > origin
    values = 3.0 * INITIAL * np.exp(-0.5 * RATE * (times**2 - origin**2))
    values = np.where(later, values, 3.0 * INITIAL) * (1.0 + times)
    return values, np.where(later, RATE * origin * values, 0.0)


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("steps", [8, 16])
@pytest.mark.parametrize("origin", [-0.4, 0.3, 0.9, 2.5])
def test_values_and_origin_derivatives(name: str, steps: int, origin: float) -> None:
    """Origins before, between and after the outputs match exact solutions."""
    settings = _settings(steps_per_interval=steps)
    reference, design = _bind(settings)
    exact, exact_slope = _exact(origin)

    def eager(value: float) -> NDArray[Any]:
        return np.asarray(host(reference(_theta(np, value), design, KEY)["value"]))

    difference = (eager(origin + 1e-6) - eager(origin - 1e-6)) / 2e-6
    np.testing.assert_allclose(difference, exact_slope, rtol=1e-4, atol=1e-8)
    with backend(name) as (xp, jax):
        forward, design = _bind(settings)
        theta = _theta(xp, origin)

        def run(value: Any) -> Any:  # noqa: ANN401
            return forward({**theta, "origin": value}, design, KEY)["value"]

        values = host(run(theta["origin"]))
        slope = None
        if name == "jax":
            slope = np.asarray(jax.jacrev(run)(theta["origin"]))
            np.testing.assert_allclose(
                np.asarray(jax.jacfwd(run)(theta["origin"])), slope, rtol=1e-12
            )
        elif name == "torch":
            jacobian = xp.autograd.functional.jacobian(run, theta["origin"])
            slope = jacobian.detach().numpy()
    np.testing.assert_allclose(values, exact, rtol=1e-4)
    np.testing.assert_allclose(values, eager(origin), rtol=1e-13)
    if slope is not None:
        np.testing.assert_allclose(slope, difference, rtol=1e-6, atol=1e-8)
        np.testing.assert_array_equal(slope[np.asarray(TIMES) < origin], 0.0)


def test_tied_output_has_zero_origin_derivative() -> None:
    """An output exactly at the origin is the initial state, with zero slope."""
    with backend("jax") as (xp, jax):
        forward, design = _bind(_settings())
        theta = _theta(xp, TIMES[1])

        def run(value: Any) -> Any:  # noqa: ANN401
            return forward({**theta, "origin": value}, design, KEY)["value"]

        values = np.asarray(run(theta["origin"]))
        slope = np.asarray(jax.jacrev(run)(theta["origin"]))
    np.testing.assert_array_equal(
        values[:2], 3.0 * INITIAL * (1.0 + np.asarray(TIMES[:2]))
    )
    np.testing.assert_array_equal(slope[:2], 0.0)
    assert np.all(slope[2:] > 0.0)


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("method", ["rk4", "dopri5"])
@pytest.mark.parametrize("loop", ["scan", "unroll"])
def test_vmap_over_origins_equals_separate_runs(
    method: Literal["rk4", "dopri5"], loop: Literal["scan", "unroll"], *, checked: bool
) -> None:
    """One trace serves origins on either side of the outputs, with their flags."""
    checks = None
    if checked:
        diagnostics = pytest.importorskip("op_engine.stage_diagnostics")
        checks = diagnostics.FixedStageCheckConfig(lower_bounds=((0, 0.0),))
    settings = _settings(method=method, fixed_loop=loop, checkpoint=loop == "scan")
    origins = np.asarray([-0.4, 0.2, 0.9, 2.5])
    eager, eager_design = _bind(_settings(method=method, fixed_loop="unroll"))
    separate = np.stack(
        [host(eager(_theta(np, o), eager_design, KEY)["value"]) for o in origins]
    )
    with backend("jax") as (xp, jax):
        forward, design = _bind(settings, checks=checks)
        theta = _theta(xp, 0.0)
        traces: list[None] = []

        def run(value: Any) -> Any:  # noqa: ANN401
            traces.append(None)
            result = forward({**theta, "origin": value}, design, KEY)
            if not checked:
                return (result["value"],)
            flags = result.diagnostics
            return (
                result.outputs["value"],
                flags.after_origin,
                flags.valid,
                flags.times_ordered,
            )

        batched = jax.jit(jax.vmap(run))
        results = [np.asarray(item) for item in batched(xp.asarray(origins))]
        count = len(traces)
        broken = batched(xp.asarray([np.nan, np.inf, 0.0, 0.3]))
        assert len(traces) == count
    np.testing.assert_allclose(results[0], separate, rtol=1e-13)
    if checked:
        np.testing.assert_array_equal(results[1], np.asarray(TIMES) >= origins[:, None])
        assert results[2].all()
        for flag in broken[2:]:
            np.testing.assert_array_equal(np.asarray(flag)[:, 0], [0, 0, 1, 1])


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("checked", [False, True])
def test_nan_output_time_is_not_replaced_by_the_origin(
    name: str, *, checked: bool
) -> None:
    """A missing time gives a NaN output and an invalid flag, not a placeholder."""
    checks = None
    if checked:
        diagnostics = pytest.importorskip("op_engine.stage_diagnostics")
        checks = diagnostics.FixedStageCheckConfig()
    # A time-independent observable cannot turn the output into NaN by itself.
    spec = {**SPEC, "observables": {"value": {"expr": "3.0*x"}}}
    with backend(name) as (xp, _):
        forward, design = _bind(_settings(), checks=checks, spec=spec)
        result = forward(_theta(xp, 0.1, (*TIMES[:3], np.nan)), design, KEY)
        values = host((result.outputs if checked else result)["value"])
        if checked:
            assert not np.any(host(result.diagnostics.valid))
            assert not np.any(host(result.diagnostics.times_ordered))
    np.testing.assert_array_equal(np.isnan(values), [False, False, False, True])


def test_single_output_and_work_limit_count_the_origin_interval() -> None:
    """One output still has an interval to integrate, which counts as work."""
    forward, design = _bind(_settings(output_count=1))
    value = host(forward(_theta(np, 0.0, (1.0,)), design, KEY)["value"])
    np.testing.assert_allclose(value, [12.0 * np.exp(-0.35)], rtol=1e-6)
    _settings(output_count=1, steps_per_interval=5, max_internal_steps=5)
    with pytest.raises(ValueError, match="max_internal_steps"):
        _settings(output_count=1, steps_per_interval=6, max_internal_steps=5)


def test_references_change_only_when_the_option_is_on() -> None:
    """Digests recorded before the option existed stay valid."""
    plain = DynamicFixedForwardSettings(output_count=4, steps_per_interval=8)
    # Literal digests computed with the released 0.0.4 source.
    assert (
        fixed_forward_settings_reference(plain).digest
        == "sha256:d6c2daf62682da1eceb23213f1a05fd65bcdd0b04094bdc286058bbd7e222afe"
    )
    assert (
        fixed_forward_mesh_reference(plain).digest
        == "sha256:fd08390ef0de861596daaf091156b7ab22fc391f8328a6a58a8f85d3bb0e5114"
    )
    fitted = _settings()
    assert fixed_forward_settings_reference(fitted) != (
        fixed_forward_settings_reference(plain)
    )
    assert fixed_forward_mesh_reference(fitted) != fixed_forward_mesh_reference(plain)


def test_inconsistent_origins_are_refused() -> None:
    """The factory and option go together, and the origin is a native scalar."""
    message = "origin is required for, and only for"
    with pytest.raises(ValueError, match=message):
        _bind(_settings(), origin=None)
    with pytest.raises(ValueError, match=message):
        _bind(_settings(fitted_origin=False))
    with pytest.raises(TypeError, match="origin must be callable"):
        _bind(_settings(), origin=cast("Any", 0.0))
    for origin in (np.zeros(1), np.asarray(0.0, dtype=np.float32), 0.0):
        forward, design = _bind(_settings(), origin=lambda *_, o=origin: o)
        with pytest.raises((ValueError, TypeError), match=r"origin|array"):
            forward(_theta(np, 0.0), design, KEY)
