"""Manufactured checked-forward cases against independent RK4 stage arithmetic."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import Mock

import numpy as np
import pytest

from op_infer.adapters.op import (
    FixedForwardSettings,
    compiled_forward,
    compiled_forward_checked,
    fixed_forward_mesh_reference,
    fixed_forward_settings_reference,
)
from op_infer.forward import ForwardDesign
from op_infer.posterior import Provenance
from op_infer.rng import RandomKey
from tests.test_forward_op import backend, fixture, host

if TYPE_CHECKING:
    from collections.abc import Mapping

    from op_infer.adapters.op import CheckedCompiledForward

stage = pytest.importorskip("op_engine.stage_diagnostics")
FixedStageCheckConfig = stage.FixedStageCheckConfig


def _checked(
    compiled: Any,  # noqa: ANN401
    settings: Any,  # noqa: ANN401
    expected: Any,  # noqa: ANN401
    xp: Any,  # noqa: ANN401
    checks: Any,  # noqa: ANN401
) -> CheckedCompiledForward:
    """Bind a traced initial condition to the opt-in checked adapter."""

    def initial(theta: Mapping[str, object], _design: object) -> object:
        return xp.reshape(theta["initial"], (1,))

    return compiled_forward_checked(
        compiled,
        settings=settings,
        initial_state=initial,
        parameter_names=("rate", "scale", "initial"),
        output_names=("value",),
        provenance=expected,
        checks=checks,
    )


def _plain(
    compiled: Any,  # noqa: ANN401
    settings: Any,  # noqa: ANN401
    expected: Any,  # noqa: ANN401
    xp: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Bind the unchanged observation-only route for exact equality checks."""

    def initial(theta: Mapping[str, object], _design: object) -> object:
        return xp.reshape(theta["initial"], (1,))

    return compiled_forward(
        compiled,
        settings=settings,
        initial_state=initial,
        parameter_names=("rate", "scale", "initial"),
        output_names=("value",),
        provenance=expected,
    )


def _retime(
    settings: FixedForwardSettings,
    expected: Provenance,
    times: tuple[float, ...],
) -> tuple[FixedForwardSettings, Provenance]:
    """Rebind solver and mesh identity for an independently selected time grid."""
    revised = FixedForwardSettings.model_validate(
        {**settings.model_dump(mode="python"), "times": times}
    )
    assert expected.numerical is not None
    numerical = expected.numerical.model_copy(
        update={
            "solver": fixed_forward_settings_reference(revised),
            "time_mesh": fixed_forward_mesh_reference(revised),
        }
    )
    provenance = Provenance.model_validate(
        {**expected.model_dump(mode="python"), "numerical": numerical}
    )
    return revised, provenance


def test_positive_endpoint_hides_negative_rk4_stage() -> None:
    """The independent RK4 polynomial gives 1/3 then 1/9, but a stage is negative."""
    compiled, settings, expected = fixture(max_step=0.5)
    checked = _checked(
        compiled,
        settings,
        expected,
        np,
        FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    plain = _plain(compiled, settings, expected, np)
    theta = {
        "rate": np.asarray(4.0),
        "scale": np.asarray(1.0),
        "initial": np.asarray(1.0),
    }
    design = ForwardDesign(expected.design, None)
    key = RandomKey(seed=0, stream="manufactured")
    result = checked(theta, design, key)
    np.testing.assert_allclose(
        host(result.outputs["value"]), [1.0, 1 / 3, 1 / 9], rtol=1e-15
    )
    np.testing.assert_array_equal(
        host(result.outputs["value"]), host(plain(theta, design, key)["value"])
    )
    np.testing.assert_array_equal(
        host(result.diagnostics.stage_lower_bounds_met), [False]
    )
    np.testing.assert_array_equal(
        host(result.diagnostics.accepted_lower_bounds_met), [True]
    )
    np.testing.assert_array_equal(host(result.valid), [False])


@pytest.mark.parametrize(("name", "loop"), [("numpy", "unroll"), ("jax", "scan")])
def test_strict_rhs_stage_bound_is_accumulated_separately(
    name: str, loop: Literal["unroll", "scan"]
) -> None:
    """A finite internal RK4 derivative can violate the open RHS domain."""
    compiled, settings, expected = fixture(max_step=0.5, loop=loop)
    with backend(name) as (xp, _jax):
        checks = FixedStageCheckConfig(rhs_strict_lower_bounds=((0, -2.0),))
        checked = _checked(compiled, settings, expected, xp, checks)
        theta = {
            "rate": xp.asarray(4.0),
            "scale": xp.asarray(1.0),
            "initial": xp.asarray(-1.0),
        }
        result = checked(
            theta,
            ForwardDesign(expected.design, None),
            RandomKey(seed=9, stream="manufactured"),
        )
        np.testing.assert_array_equal(
            host(result.diagnostics.stage_rhs_domain_met), [False]
        )
        np.testing.assert_array_equal(host(result.diagnostics.stage_rhs_finite), [True])
        np.testing.assert_array_equal(
            host(result.diagnostics.accepted_state_finite), [True]
        )
        np.testing.assert_array_equal(host(result.valid), [False])
        assert (
            checked.check_reference
            != _checked(
                compiled,
                settings,
                expected,
                xp,
                FixedStageCheckConfig(rhs_strict_lower_bounds=((0, -5.0),)),
            ).check_reference
        )


def test_rhs_domain_index_is_validated_at_binding() -> None:
    """An out-of-range RHS component fails before the numerical call."""
    compiled, settings, expected = fixture(max_step=0.5)
    with pytest.raises(ValueError, match="RHS strict lower-bound index"):
        _checked(
            compiled,
            settings,
            expected,
            np,
            FixedStageCheckConfig(rhs_strict_lower_bounds=((1, 0.0),)),
        )


@pytest.mark.parametrize(("name", "loop"), [("numpy", "unroll"), ("jax", "scan")])
def test_cumulative_flag_retains_earlier_invalid_stage(
    name: str, loop: Literal["unroll", "scan"]
) -> None:
    """A later valid RK4 step cannot erase the first step's negative stage."""
    compiled, base_settings, base_expected = fixture(max_step=0.5, loop=loop)
    all_settings, all_expected = _retime(base_settings, base_expected, (0.0, 0.5, 0.6))
    later_settings, later_expected = _retime(base_settings, base_expected, (0.5, 0.6))
    checks = FixedStageCheckConfig(lower_bounds=((0, 0.0),))
    with backend(name) as (xp, _jax):
        all_steps = _checked(compiled, all_settings, all_expected, xp, checks)
        later_step = _checked(compiled, later_settings, later_expected, xp, checks)
        key = RandomKey(seed=5, stream="manufactured")
        common = {"rate": xp.asarray(4.0), "scale": xp.asarray(1.0)}
        full = all_steps(
            {**common, "initial": xp.asarray(1.0)},
            ForwardDesign(all_expected.design, None),
            key,
        )
        later = later_step(
            {**common, "initial": xp.asarray(1 / 3)},
            ForwardDesign(later_expected.design, None),
            key,
        )
        rk4_later_factor = 1 - 0.4 + 0.4**2 / 2 - 0.4**3 / 6 + 0.4**4 / 24
        np.testing.assert_allclose(
            host(full.outputs["value"])[-1], rk4_later_factor / 3, rtol=1e-15
        )
        np.testing.assert_array_equal(
            host(later.diagnostics.stage_lower_bounds_met), [True]
        )
        np.testing.assert_array_equal(
            host(full.diagnostics.stage_lower_bounds_met), [False]
        )
        np.testing.assert_array_equal(
            host(full.diagnostics.accepted_lower_bounds_met), [True]
        )


@pytest.mark.parametrize(("name", "loop"), [("numpy", "unroll"), ("jax", "scan")])
def test_initial_bound_fails_without_any_solver_steps(
    name: str, loop: Literal["unroll", "scan"]
) -> None:
    """The initial-state bound seeds validity even on a zero-step mesh."""
    compiled, base_settings, base_expected = fixture(max_step=0.1, loop=loop)
    settings, expected = _retime(base_settings, base_expected, (0.0,))
    with backend(name) as (xp, _jax):
        checked = _checked(
            compiled,
            settings,
            expected,
            xp,
            FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
        )
        result = checked(
            {
                "rate": xp.asarray(0.5),
                "scale": xp.asarray(1.0),
                "initial": xp.asarray(-1.0),
            },
            ForwardDesign(expected.design, None),
            RandomKey(seed=6, stream="manufactured"),
        )
        np.testing.assert_array_equal(host(result.outputs["value"]), [-1.0])
        np.testing.assert_array_equal(
            host(result.diagnostics.stage_lower_bounds_met), [False]
        )
        np.testing.assert_array_equal(
            host(result.diagnostics.accepted_lower_bounds_met), [False]
        )
        np.testing.assert_array_equal(host(result.diagnostics.stage_rhs_finite), [True])
        np.testing.assert_array_equal(host(result.valid), [False])


def test_adapter_reuses_dopri5_fsal_derivative() -> None:
    """Two fixed DOPRI5 steps make 7+6 RHS calls when the cache is carried."""
    compiled, base_settings, base_expected = fixture(
        method="dopri5", max_step=0.5, loop="unroll"
    )
    settings, expected = _retime(base_settings, base_expected, (0.0, 0.5, 1.0))
    calls = 0
    original = compiled.eval_fn

    def counted(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Count actual compiled RHS evaluations without changing results."""
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    checked = _checked(
        replace(compiled, eval_fn=counted),
        settings,
        expected,
        np,
        FixedStageCheckConfig(),
    )
    result = checked(
        {
            "rate": np.asarray(0.5),
            "scale": np.asarray(1.0),
            "initial": np.asarray(1.0),
        },
        ForwardDesign(expected.design, None),
        RandomKey(seed=8, stream="manufactured"),
    )
    assert calls == 13  # seven first-step stages plus six after FSAL reuse
    np.testing.assert_array_equal(host(result.valid), [True])


def test_reused_fsal_derivative_is_checked_in_next_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An injected invalid DOPRI5 cache is not silently recomputed or lost."""
    solver_class = importlib.import_module("op_engine.core_solver").CoreSolver

    compiled, base_settings, base_expected = fixture(
        method="dopri5", max_step=0.1, loop="unroll"
    )
    settings, expected = _retime(base_settings, base_expected, (0.0, 0.1, 0.2))
    checked = _checked(compiled, settings, expected, np, FixedStageCheckConfig())
    original = solver_class.fixed_explicit_step_checked
    incoming: list[object] = []

    def inject_cache(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Replace only the first step's returned FSAL cache."""
        incoming.append(kwargs["first_stage"])
        result = original(*args, **kwargs)
        if len(incoming) == 1:
            np.testing.assert_array_equal(host(result.diagnostics.valid), [True])
            return stage.CheckedFixedStep(
                result.state,
                np.full_like(result.state, np.nan),
                result.diagnostics,
            )
        return result

    monkeypatch.setattr(solver_class, "fixed_explicit_step_checked", inject_cache)
    result = checked(
        {
            "rate": np.asarray(0.5),
            "scale": np.asarray(1.0),
            "initial": np.asarray(1.0),
        },
        ForwardDesign(expected.design, None),
        RandomKey(seed=7, stream="manufactured"),
    )
    assert len(incoming) == 2
    assert incoming[0] is None
    assert bool(np.isnan(np.asarray(incoming[1])).all())
    np.testing.assert_array_equal(host(result.diagnostics.stage_rhs_finite), [False])
    np.testing.assert_array_equal(host(result.valid), [False])


def test_checked_callback_is_omitted_from_repr_and_equality() -> None:
    """Callback representation and identity follow the existing adapter policy."""
    compiled, settings, expected = fixture(max_step=0.5)
    bound = _checked(compiled, settings, expected, np, FixedStageCheckConfig())
    first = replace(bound, function=Mock(name="PRIVATE_CALLBACK_MARKER"))
    second = replace(bound, function=Mock(name="OTHER_CALLBACK"))
    assert "PRIVATE_CALLBACK_MARKER" not in repr(first)
    assert first == second


def test_negative_state_is_valid_without_a_declared_lower_bound() -> None:
    """A finite negative state may be a legitimate transformed coordinate."""
    compiled, settings, expected = fixture(max_step=0.5)
    checked = _checked(compiled, settings, expected, np, FixedStageCheckConfig())
    result = checked(
        {
            "rate": np.asarray(0.0),
            "scale": np.asarray(1.0),
            "initial": np.asarray(-1.0),
        },
        ForwardDesign(expected.design, None),
        RandomKey(seed=1, stream="manufactured"),
    )
    np.testing.assert_array_equal(host(result.outputs["value"]), [-1.0, -1.0, -1.0])
    np.testing.assert_array_equal(host(result.valid), [True])


def test_nonfinite_stage_is_flagged_without_rejecting_the_step() -> None:
    """Overflow remains in the numerical output and is reported separately."""
    compiled, settings, expected = fixture(max_step=0.5)
    checked = _checked(compiled, settings, expected, np, FixedStageCheckConfig())
    with np.errstate(over="ignore", invalid="ignore"):
        result = checked(
            {
                "rate": np.asarray(1e308),
                "scale": np.asarray(1.0),
                "initial": np.asarray(1.0),
            },
            ForwardDesign(expected.design, None),
            RandomKey(seed=2, stream="manufactured"),
        )
    np.testing.assert_array_equal(host(result.valid), [False])
    assert not bool(host(result.diagnostics.stage_rhs_finite)[0])


def test_binding_rejects_out_of_range_component() -> None:
    """Static bounds are checked before a model evaluation."""
    compiled, settings, expected = fixture(max_step=0.5)
    with pytest.raises(ValueError, match="index exceeds"):
        _checked(
            compiled,
            settings,
            expected,
            np,
            FixedStageCheckConfig(lower_bounds=((1, 0.0),)),
        )


@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
@pytest.mark.parametrize(("name", "loop"), [("numpy", "unroll"), ("jax", "scan")])
def test_checked_methods_preserve_forward_outputs(
    name: str,
    loop: Literal["unroll", "scan"],
    method: Literal["euler", "heun", "rk4", "dopri5"],
) -> None:
    """Each fixed method retains the existing solver output on two loop paths."""
    compiled, settings, expected = fixture(method=method, loop=loop, max_step=0.1)
    with backend(name) as (xp, _jax):
        checked = _checked(compiled, settings, expected, xp, FixedStageCheckConfig())
        plain = _plain(compiled, settings, expected, xp)
        theta = {
            "rate": xp.asarray(0.5),
            "scale": xp.asarray(2.0),
            "initial": xp.asarray(1.0),
        }
        design = ForwardDesign(expected.design, None)
        key = RandomKey(seed=4, stream="manufactured")
        result = checked(theta, design, key)
        np.testing.assert_array_equal(
            host(result.outputs["value"]), host(plain(theta, design, key)["value"])
        )
        np.testing.assert_array_equal(host(result.valid), [True])


def test_jax_scan_vmap_flags_and_state_gradients_match_plain() -> None:
    """The checked path leaves native outputs and derivatives unchanged."""
    compiled, settings, expected = fixture(max_step=0.5, loop="scan")
    with backend("jax") as (xp, jax):
        checked = _checked(
            compiled,
            settings,
            expected,
            xp,
            FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
        )
        plain = _plain(compiled, settings, expected, xp)
        design = ForwardDesign(expected.design, None)
        key = RandomKey(seed=3, stream="manufactured")

        def one(rate: Any) -> tuple[Any, Any, Any]:  # noqa: ANN401
            theta = {"rate": rate, "scale": xp.asarray(1.0), "initial": xp.asarray(1.0)}
            checked_result = checked(theta, design, key)
            plain_result = plain(theta, design, key)
            return (
                xp.asarray(checked_result.outputs["value"])[-1],
                plain_result["value"][-1],
                checked_result.valid,
            )

        rates = xp.asarray([0.2, 4.0])
        checked_values, plain_values, flags = jax.jit(jax.vmap(one))(rates)
        np.testing.assert_array_equal(host(checked_values), host(plain_values))
        np.testing.assert_array_equal(host(flags), [[True], [False]])
        checked_grad = jax.jit(jax.vmap(jax.grad(lambda rate: one(rate)[0])))(rates)
        plain_grad = jax.jit(jax.vmap(jax.grad(lambda rate: one(rate)[1])))(rates)
        np.testing.assert_array_equal(host(checked_grad), host(plain_grad))

        rhs_checked = _checked(
            compiled,
            settings,
            expected,
            xp,
            FixedStageCheckConfig(rhs_strict_lower_bounds=((0, -2.0),)),
        )

        def rhs_flag(rate: Any) -> Any:  # noqa: ANN401
            """Return the native strict RHS-domain flag for one rate."""
            theta = {"rate": rate, "scale": xp.asarray(1.0), "initial": xp.asarray(1.0)}
            return rhs_checked(theta, design, key).diagnostics.stage_rhs_domain_met

        np.testing.assert_array_equal(
            host(jax.jit(jax.vmap(rhs_flag))(rates)), [[True], [False]]
        )


@pytest.mark.parametrize(("name", "loop"), [("numpy", "unroll"), ("jax", "scan")])
def test_dynamic_times_carry_per_unit_stage_and_time_flags(
    name: str, loop: Literal["unroll", "scan"]
) -> None:
    """Each unit's own times decide its RK4 stage flags and time-domain flag."""
    from tests.test_forward_op_dynamic import (  # noqa: PLC0415
        _initial,
        _times,
        dynamic_adapter,
        dynamic_fixture,
    )

    compiled, settings, expected = dynamic_fixture(output_count=3, steps=1, loop=loop)
    unit_times = np.asarray([[0.0, 0.5, 1.0], [0.0, 0.05, 0.1], [0.0, 0.05, 0.04]])
    design = ForwardDesign(expected.design, None)
    key = RandomKey(seed=3, stream="manufactured")
    with backend(name) as (xp, jax):
        checked = compiled_forward_checked(
            compiled,
            settings=settings,
            initial_state=_initial,
            parameter_names=("rate", "scale", "initial", "times"),
            output_names=("value",),
            provenance=expected,
            checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
            output_times=_times,
        )
        plain = dynamic_adapter(compiled, settings, expected)

        def one(times: Any) -> tuple[Any, ...]:  # noqa: ANN401
            theta = {
                "rate": xp.asarray(4.0, dtype=xp.float64),
                "scale": xp.asarray(1.0, dtype=xp.float64),
                "initial": xp.asarray(1.0, dtype=xp.float64),
                "times": times,
            }
            result = checked(theta, design, key)
            return (
                result.outputs["value"],
                plain(theta, design, key)["value"],
                result.diagnostics.stages.stage_lower_bounds_met,
                result.diagnostics.times_ordered,
                result.valid,
            )

        if jax is not None:
            results = jax.jit(jax.vmap(one))(xp.asarray(unit_times))
        else:
            rows = [one(times) for times in unit_times]
            results = tuple(np.stack(column) for column in zip(*rows, strict=True))
    checked_values, plain_values, stages, ordered, valid = (
        host(value) for value in results
    )
    np.testing.assert_array_equal(checked_values, plain_values)
    np.testing.assert_allclose(checked_values[0], [1.0, 1 / 3, 1 / 9], rtol=1e-15)
    np.testing.assert_array_equal(stages, [[False], [True], [True]])
    np.testing.assert_array_equal(ordered, [[True], [True], [False]])
    np.testing.assert_array_equal(valid, [[False], [True], [False]])
