"""Independent static-map composition, endpoint and derivative controls."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np
import pytest

from op_infer.adapters.op import (
    FixedForwardSettings,
    compiled_forward,
    compiled_observation_reference,
    fixed_forward_mesh_reference,
    fixed_forward_settings_reference,
    structural_model_reference,
)
from op_infer.forward import ForwardDesign
from op_infer.posterior import ArtifactReference, Provenance
from op_infer.rng import RandomKey
from tests.test_forward_op import backend, compiler
from tests.test_provenance import provenance

pytest.importorskip("op_system.impulses")


def _fixture(
    xp: Any,  # noqa: ANN401 - optional native namespace
    method: Literal["euler", "heun", "rk4", "dopri5"] = "dopri5",
    *,
    dtype: Literal["float32", "float64"] = "float64",
    max_step: float = 0.01,
) -> tuple[Any, Any, Any, Any]:
    compiled = compiler.compile_spec(
        {
            "kind": "expr",
            "state": ["x", "z"],
            "equations": {"x": "-rate*x", "z": "0.0"},
            "observables": {"value": {"expr": "x"}, "pre": {"expr": "z"}},
            "impulses": [
                {
                    "time": 0.0,
                    "updates": [{"target": "x", "operation": "add", "expr": "dose"}],
                },
                {
                    "time": 0.25,
                    "updates": [
                        {"target": "x", "operation": "multiply", "expr": "scale"}
                    ],
                },
                {
                    "time": 0.5,
                    "updates": [
                        {"target": "x", "operation": "add", "expr": "dose"},
                        {"target": "z", "operation": "set", "expr": "x"},
                    ],
                },
                {
                    "time": 1.0,
                    "updates": [
                        {"target": "x", "operation": "multiply", "expr": "scale"}
                    ],
                },
            ],
        }
    )
    settings = FixedForwardSettings(
        times=(0.0, 0.5, 1.0),
        method=method,
        max_step=max_step,
        dtype=dtype,
        fixed_loop="unroll",
        impulse_times=(0.0, 0.25, 0.5, 1.0),
    )
    base = provenance().with_structural_model(structural_model_reference(compiled))
    assert base.numerical is not None
    numerical = base.numerical.model_copy(
        update={
            "solver": fixed_forward_settings_reference(settings),
            "time_mesh": fixed_forward_mesh_reference(settings),
            "observation": compiled_observation_reference(compiled, ("value", "pre")),
        }
    )
    expected = Provenance.model_validate({**base.model_dump(), "numerical": numerical})
    forward = compiled_forward(
        compiled,
        settings=settings,
        initial_state=lambda theta, _design: xp.stack(
            (theta["initial"], cast("Any", theta["initial"]) * 0.0)
        ),
        parameter_names=("initial", "rate", "dose", "scale"),
        output_names=("value", "pre"),
        provenance=expected,
    )
    return compiled, settings, expected, forward


def _expected(xp: Any, theta: Any) -> Any:  # noqa: ANN401 - native analytic reference
    initial, rate, dose, scale = theta
    first = initial + dose
    before = first * scale * xp.exp(-rate * 0.5)
    middle = before + dose
    return xp.stack((first, middle, middle * scale * xp.exp(-rate * 0.5)))


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
def test_static_maps_post_outputs_and_native_derivatives(name: str) -> None:
    """Start/internal/output/final maps retain analytic values and fixed-time AD."""
    with backend(name) as (xp, jax):
        _, _, expected, forward = _fixture(xp)
        theta = xp.asarray([2.0, 0.7, 3.0, 0.5], dtype=xp.float64)
        design = ForwardDesign(expected.design, None)
        key = RandomKey(seed=7, stream="simulation")

        def evaluate(values: Any) -> Any:  # noqa: ANN401 - native AD control
            params = dict(
                zip(("initial", "rate", "dose", "scale"), values, strict=True)
            )
            return forward(params, design, key)["value"]

        actual = evaluate(theta)
        reference = _expected(xp, theta)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(reference), rtol=2e-8)
        params = dict(zip(("initial", "rate", "dose", "scale"), theta, strict=True))
        result = forward(params, design, key)
        before = float((theta[0] + theta[2]) * theta[3] * xp.exp(-theta[1] * 0.5))
        np.testing.assert_allclose(
            np.asarray(result["pre"]), [0.0, before, before], rtol=2e-8
        )
        if name == "jax":
            np.testing.assert_allclose(jax.jit(evaluate)(theta), reference, rtol=2e-8)
            np.testing.assert_allclose(
                jax.jacfwd(evaluate)(theta),
                jax.jacfwd(lambda v: _expected(xp, v))(theta),
                rtol=2e-7,
                atol=1e-9,
            )
            np.testing.assert_allclose(
                jax.jacrev(evaluate)(theta),
                jax.jacrev(lambda v: _expected(xp, v))(theta),
                rtol=2e-7,
                atol=1e-9,
            )
        if name == "torch":
            theta.requires_grad_(requires_grad=True)
            got = xp.autograd.functional.jacobian(evaluate, theta)
            want = xp.autograd.functional.jacobian(lambda v: _expected(xp, v), theta)
            np.testing.assert_allclose(
                got.detach().numpy(), want.detach().numpy(), rtol=2e-7, atol=1e-9
            )


def test_legacy_settings_identity_and_explicit_event_identity() -> None:
    """No-event settings retain their original serialized identity."""
    settings = FixedForwardSettings(times=(0.0, 1.0))
    original = settings.model_dump(mode="json", exclude={"impulse_times"})
    reference = ArtifactReference.from_bytes(
        json.dumps(
            original,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode(),
        kind="op-fixed-forward-settings-v1",
    )
    assert fixed_forward_settings_reference(settings) == reference
    event = settings.model_copy(
        update={"fixed_loop": "unroll", "impulse_times": (0.5,)}
    )
    assert fixed_forward_settings_reference(event) != reference
    assert fixed_forward_mesh_reference(event) != fixed_forward_mesh_reference(settings)


@pytest.mark.parametrize(
    "times", [(0.7, 0.5), (-0.1,), (1.1,), (float("nan"),), (0.5, 0.5)]
)
def test_invalid_event_schedules_refused(times: tuple[float, ...]) -> None:
    """Static events cannot be unordered, outside range, duplicate or nonfinite."""
    with pytest.raises(ValueError, match="Impulse times"):
        FixedForwardSettings(times=(0.0, 1.0), fixed_loop="unroll", impulse_times=times)


def test_scan_events_refused() -> None:
    """The first qualified composition does not silently downgrade a scan."""
    with pytest.raises(ValueError, match="fixed_loop"):
        FixedForwardSettings(times=(0.0, 1.0), fixed_loop="scan", impulse_times=(0.5,))


def test_event_splits_respect_complete_setup_budget() -> None:
    """Each event segment consumes the same finite setup budget."""
    settings = FixedForwardSettings(
        times=(0.0, 1.0),
        max_step=1.0,
        max_internal_steps=2,
        fixed_loop="unroll",
        impulse_times=(0.2, 0.4, 0.6, 0.8),
    )
    with pytest.raises(ValueError, match="max_internal_steps"):
        fixed_forward_mesh_reference(settings)


@pytest.mark.parametrize("failure", ["schedule", "evaluators", "map_parameter"])
def test_event_binding_refusals(failure: str) -> None:
    """Event evaluators, declared times and map-only inputs cannot be omitted."""
    compiled, settings, expected, _forward = _fixture(np)
    names: tuple[str, ...] = ("initial", "rate", "dose", "scale")
    match = "Compiled impulse times/evaluators"
    if failure == "schedule":
        settings = settings.model_copy(update={"impulse_times": (0.0, 0.5, 1.0)})
    elif failure == "evaluators":
        compiled = replace(compiled, impulses=())
    else:
        names = ("initial", "rate", "scale")
        match = "parameter layout omits"
    with pytest.raises(ValueError, match=match):
        compiled_forward(
            compiled,
            settings=settings,
            initial_state=lambda _theta, _design: np.asarray([2.0, 0.0]),
            parameter_names=names,
            output_names=("value", "pre"),
            provenance=expected,
        )


@pytest.mark.parametrize("failure", ["shape", "dtype", "namespace"])
def test_event_result_contract_refused(failure: str) -> None:
    """A map result cannot silently change the native state contract."""
    compiled, settings, expected, _forward = _fixture(np)
    result: object
    error: type[Exception]
    if failure == "shape":
        result = np.zeros((2, 1), dtype=np.float64)
        error = ValueError
        match = "flat state shape"
    elif failure == "dtype":
        result = np.zeros(2, dtype=np.float32)
        error = TypeError
        match = "namespace and dtype"
    else:
        torch = pytest.importorskip("torch")
        result = torch.zeros(2, dtype=torch.float64)
        error = TypeError
        match = "namespace and dtype"
    bad = compiled.impulses[0]._replace(eval_fn=lambda *_args, **_kwargs: result)
    compiled = replace(compiled, impulses=(bad, *compiled.impulses[1:]))
    forward = compiled_forward(
        compiled,
        settings=settings,
        initial_state=lambda _theta, _design: np.asarray([2.0, 0.0]),
        parameter_names=("initial", "rate", "dose", "scale"),
        output_names=("value", "pre"),
        provenance=expected,
    )
    with pytest.raises(error, match=match):
        forward(
            {"initial": 2.0, "rate": 0.7, "dose": 3.0, "scale": 0.5},
            ForwardDesign(expected.design, None),
            RandomKey(seed=7, stream="simulation"),
        )


@pytest.mark.parametrize("name", ["numpy", "jax", "torch"])
def test_float32_static_maps(name: str) -> None:
    """A bounded RK4 map composition preserves float32 values and derivatives."""
    with backend(name) as (xp, jax):
        _, _, expected, forward = _fixture(xp, "rk4", dtype="float32", max_step=0.125)
        theta = xp.asarray([2.0, 0.7, 3.0, 0.5], dtype=xp.float32)

        def evaluate(values: Any) -> Any:  # noqa: ANN401 - native derivative boundary
            params = dict(
                zip(("initial", "rate", "dose", "scale"), values, strict=True)
            )
            return forward(
                params,
                ForwardDesign(expected.design, None),
                RandomKey(seed=7, stream="simulation"),
            )["value"]

        actual = evaluate(theta)
        assert actual.dtype == theta.dtype
        np.testing.assert_allclose(
            np.asarray(actual), np.asarray(_expected(xp, theta)), rtol=3e-6, atol=1e-6
        )
        if name == "jax":
            np.testing.assert_allclose(
                jax.jacfwd(evaluate)(theta),
                jax.jacfwd(lambda v: _expected(xp, v))(theta),
                rtol=1e-5,
                atol=1e-6,
            )
        elif name == "torch":
            got = xp.autograd.functional.jacobian(evaluate, theta)
            want = xp.autograd.functional.jacobian(lambda v: _expected(xp, v), theta)
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-5, atol=1e-6)
