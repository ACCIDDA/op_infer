"""Optional compiler/fixed-engine adapter with observation-only retention.

Numerical stages and namespace loop operations are
owned by op_engine. This adapter binds named parameters and evaluates existing
compiled latent observables; it adds neither integration methods nor noise.
"""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, Self, cast

import numpy as np
from array_api_compat import array_namespace
from pydantic import BaseModel, ConfigDict, Field, model_validator

from op_infer.forward import CallableForward, ForwardDesign
from op_infer.posterior import ArtifactReference, Provenance

if TYPE_CHECKING:
    from collections.abc import Callable

    from op_infer.rng import RandomKey

__all__ = [
    "CheckedCompiledForward",
    "CheckedForwardResult",
    "FixedForwardSettings",
    "compiled_forward",
    "compiled_forward_checked",
    "compiled_observation_reference",
    "fixed_forward_mesh_reference",
    "fixed_forward_settings_reference",
    "structural_model_reference",
]


class _StageChecks(Protocol):
    """Static portion of the optional engine's check configuration."""

    lower_bounds: tuple[tuple[int, float], ...]


class CheckedForwardResult(NamedTuple):
    """Named latent outputs and cumulative native fixed-stage diagnostics.

    Attributes:
        outputs: Named latent values at requested observation times.
        diagnostics: Backend-native fixed-stage validity diagnostics.
    """

    outputs: Mapping[str, object]
    diagnostics: Any

    @property
    def valid(self) -> Any:  # noqa: ANN401 - backend-native Boolean array
        """Return per-member conjunction without host conversion."""
        return self.diagnostics.valid


if TYPE_CHECKING:
    _PlainFunction = Callable[
        [Mapping[str, object], object, RandomKey], Mapping[str, object]
    ]
    _CheckedFunction = Callable[
        [Mapping[str, object], object, RandomKey], CheckedForwardResult
    ]


@dataclass(frozen=True, slots=True)
class CheckedCompiledForward:
    """Opt-in compiled forward with separate native stage-validity output.

    Existing ``compiled_forward`` call and return behavior stay unchanged.
    The check policy is static and identified separately from the scientific
    provenance; callers must record their full numerical qualification.

    Attributes:
        function: Bound output and diagnostics callback, excluded from repr
            and equality because it is a runtime callable.
        parameter_names: Ordered names accepted by the bound callback.
        output_names: Ordered names returned by the bound callback.
        provenance: Structural model and design identity for the forward.
        check_reference: Content reference for the fixed-stage check policy.
    """

    function: Callable[
        [Mapping[str, object], object, RandomKey], CheckedForwardResult
    ] = field(repr=False, compare=False)
    parameter_names: tuple[str, ...]
    output_names: tuple[str, ...]
    provenance: Provenance
    check_reference: ArtifactReference

    def __post_init__(self) -> None:
        """Reject incomplete identity and layouts before any numerical call."""
        Provenance.model_validate(self.provenance)
        ArtifactReference.model_validate(self.check_reference)
        if self.provenance.schema_version != 2:
            msg = "Forward adapters require schema-2 structural model provenance"
            raise ValueError(msg)
        for names in (self.parameter_names, self.output_names):
            if (
                not isinstance(names, tuple)
                or not names
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names)
            ):
                msg = "Forward parameter/output layouts must be nonempty unique tuples"
                raise ValueError(msg)
        if not callable(self.function):
            msg = "Forward function must be callable"
            raise TypeError(msg)

    def __call__(
        self, theta: Mapping[str, object], design: ForwardDesign, key: RandomKey
    ) -> CheckedForwardResult:
        """Validate static identity and retain native flags with the outputs."""
        from op_infer.rng import RandomKey as KeyModel  # noqa: PLC0415

        if design.reference != self.provenance.design:
            msg = "Forward design identity mismatch"
            raise ValueError(msg)
        if set(theta) != set(self.parameter_names):
            msg = "Forward parameter names differ from the declared binding layout"
            raise ValueError(msg)
        KeyModel.model_validate(key)
        result = self.function(theta, design.inputs, key)
        if not isinstance(result, CheckedForwardResult):
            msg = "Checked forward must return outputs and native diagnostics"
            raise TypeError(msg)
        if (
            not isinstance(result.outputs, Mapping)
            or tuple(result.outputs) != self.output_names
        ):
            msg = "Forward output names/order differ from the declared layout"
            raise ValueError(msg)
        return result


class FixedForwardSettings(BaseModel):
    """Static bounded deterministic solver and stored-observation-time choices.

    Attributes:
        times: Start time followed by requested observation times; no interpolation.
        method: Existing engine fixed explicit method.
        dtype: Declared native state precision, checked without converting arrays.
        max_step: Maximum internal step between stored observation times.
        fixed_loop: Eager stepping or namespace-native scan selection.
        checkpoint: Rematerialize a forced scan's body during reverse mode.
        max_internal_steps: Hard setup limit on the complete fixed partition.
        impulse_times: Explicit opt-in static map times; requires unrolled execution.
            Outputs at a map time are post-map. Empty retains the legacy refusal.

    Examples:
        >>> settings = FixedForwardSettings(times=(0.0, 1.0), max_step=0.1)
        >>> settings.method, settings.fixed_loop
        ('rk4', 'auto')
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    times: tuple[float, ...]
    method: Literal["euler", "heun", "rk4", "dopri5"] = "rk4"
    dtype: Literal["float32", "float64"] = "float64"
    max_step: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    fixed_loop: Literal["auto", "scan", "unroll"] = "auto"
    checkpoint: bool = False
    max_internal_steps: int = Field(default=100_000, ge=1)
    impulse_times: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _static_grid(self) -> Self:
        if (
            not self.times
            or not all(math.isfinite(t) for t in self.times)
            or any(right <= left for left, right in pairwise(self.times))
        ):
            msg = "Forward times must be finite, nonempty and strictly increasing"
            raise ValueError(msg)
        if self.checkpoint and self.fixed_loop != "scan":
            msg = "Forward checkpointing requires fixed_loop='scan'"
            raise ValueError(msg)
        if self.impulse_times and (
            self.fixed_loop != "unroll"
            or not all(math.isfinite(t) for t in self.impulse_times)
            or any(b <= a for a, b in pairwise(self.impulse_times))
            or self.impulse_times[0] < self.times[0]
            or self.impulse_times[-1] > self.times[-1]
        ):
            msg = (
                "Impulse times require ordered finite in-range times "
                "and fixed_loop='unroll'"
            )
            raise ValueError(msg)
        return self


def _reference(value: object, *, kind: str) -> ArtifactReference:
    """Reference portable adapter metadata.

    Returns:
        Canonical content reference without retaining arrays or closures.
    """
    return ArtifactReference.from_bytes(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode(),
        kind=kind,
    )


def _modules() -> tuple[Any, Any, Any, Any, Any]:
    """Import optional libraries only when their adapter is used.

    Returns:
        Compiler identity, solver, model, observation and loop modules.

    Raises:
        ImportError: The optional packages or structural identity API are missing.
    """
    try:
        return (
            importlib.import_module("op_system.identity"),
            importlib.import_module("op_engine.core_solver"),
            importlib.import_module("op_engine.model_core"),
            importlib.import_module("op_engine.observations"),
            importlib.import_module("op_engine.loop_ops"),
        )
    except ImportError as error:
        msg = (
            "Install the op extra with an op_system revision "
            "providing structural identity"
        )
        raise ImportError(msg) from error


def structural_model_reference(compiled: object) -> ArtifactReference:
    """Reuse the compiler's exact schema-1 manifest digest.

    Args:
        compiled: Unmodified compiler-produced model, without runtime bindings.

    Returns:
        Existing generic artifact reference, not a second model identity scheme.
    """
    try:
        identity = importlib.import_module("op_system.identity")
    except ImportError as error:
        msg = (
            "Install the op extra with an op_system revision "
            "providing structural identity"
        )
        raise ImportError(msg) from error
    reference = identity.StructuralModelIdentity.from_compiled(compiled)
    return ArtifactReference(
        kind=f"op-system-structural-model-v{reference.schema_version}",
        digest=reference.digest,
    )


def fixed_forward_settings_reference(
    settings: FixedForwardSettings,
) -> ArtifactReference:
    """Return the solver/settings reference required by numerical provenance."""
    values = settings.model_dump(mode="json")
    if not settings.impulse_times:
        # Preserve historical no-event identities byte for byte.
        values.pop("impulse_times")
    else:
        values["impulse_observation_phase"] = "post"
    return _reference(values, kind="op-fixed-forward-settings-v1")


def _partition(settings: FixedForwardSettings) -> tuple[tuple[float, ...], ...]:
    """Plan a static partition using the existing engine's public planner.

    Returns:
        Engine step sizes per output interval, within the declared bound.

    Raises:
        ValueError: The requested partition exceeds the explicit setup limit.
    """
    _identity, solver, *_ = _modules()
    count = 0
    partitions = []
    for left, right in pairwise(settings.times):
        # Bound setup allocation before calling the engine's tuple planner.
        if (right - left) / settings.max_step > settings.max_internal_steps - count:
            msg = "Forward partition exceeds max_internal_steps"
            raise ValueError(msg)
        boundaries = (
            left,
            *(t for t in settings.impulse_times if left < t < right),
            right,
        )
        steps: list[float] = []
        for start, end in pairwise(boundaries):
            remaining = settings.max_internal_steps - count - len(steps)
            if remaining < 1 or (end - start) / settings.max_step > remaining:
                msg = "Forward partition exceeds max_internal_steps"
                raise ValueError(msg)
            steps.extend(solver.fixed_step_sizes(start, end, settings.max_step))
        partition = tuple(steps)
        count += len(partition)
        if count > settings.max_internal_steps:
            msg = "Forward partition exceeds max_internal_steps"
            raise ValueError(msg)
        partitions.append(partition)
    return tuple(partitions)


def fixed_forward_mesh_reference(settings: FixedForwardSettings) -> ArtifactReference:
    """Reference actual engine-planned steps and requested observation times."""
    values: dict[str, object] = {"times": settings.times, "steps": _partition(settings)}
    if settings.impulse_times:
        values.update(
            impulse_times=settings.impulse_times, impulse_observation_phase="post"
        )
    return _reference(values, kind="op-fixed-forward-mesh-v1")


def compiled_observation_reference(
    compiled: object, output_names: tuple[str, ...]
) -> ArtifactReference:
    """Reference the selected ordered latent outputs on stored solver nodes."""
    return _reference(
        {
            "model": structural_model_reference(compiled).model_dump(mode="json"),
            "output_names": output_names,
            "evaluation": "stored-nodes-no-interpolation",
        },
        kind="op-compiled-latent-observation-v1",
    )


def _compiled_forward_impl(  # noqa: C901, PLR0912, PLR0913, PLR0915 - static binding
    compiled: Any,  # noqa: ANN401 - optional compiler boundary
    *,
    settings: FixedForwardSettings,
    initial_state: Callable[[Mapping[str, object], object], object],
    parameter_names: tuple[str, ...],
    output_names: tuple[str, ...],
    provenance: Provenance,
    stage_checks: _StageChecks | None = None,
) -> CallableForward | CheckedCompiledForward:
    """Bind compiled latent observables to existing functional fixed-step kernels.

    The native carry contains current state/FSAL only; scan outputs are ``None``.
    At requested times, existing engine observation adapters evaluate selected
    compiler observables. Only those latent series are stacked. Reverse-mode AD
    may retain its own residuals; checkpointing does not promise a memory bound.
    The returned callable is reused with dynamic parameters/initial states.

    Args:
        compiled: Natural-coordinate model without operators, history or tables.
            Static maps require matching settings.impulse_times and unrolled execution.
        settings: Static fixed partition, output grid and explicit work bound.
        initial_state: Native flat state factory, given parameters/design inputs.
        parameter_names: Complete binding layout, including observable/initial inputs.
        output_names: Selected compiled observable names in returned order.
        provenance: Schema-2 identity with matching model, solver, mesh and observation
            references. Source/runtime and statistical qualification remain explicit.
        stage_checks: Optional native fixed-stage policy; absent preserves
            legacy output.

    Returns:
        A callable satisfying the core forward protocol. Qualified CPU cases use
        NumPy, JAX JIT/vmap/AD and Torch AD; other devices need separate evidence.

    Raises:
        ValueError: Identity, layout, settings or declared work limits disagree.
        NotImplementedError: Operators, history, tables, maps without explicit opt-in
            or gauge-fixed execution need a separately qualified adapter.
    """
    identity, solver_module, model_module, observations, loops = _modules()
    del identity
    stage_type = None
    rhs_bounds: tuple[tuple[int, float], ...] = ()
    if stage_checks is not None:
        try:
            stage_module = importlib.import_module("op_engine.stage_diagnostics")
            stage_type = stage_module.FixedStageDiagnostics
            check_type = stage_module.FixedStageCheckConfig
        except (ImportError, AttributeError) as error:
            msg = "Checked compiled forward requires op_engine fixed-stage diagnostics"
            raise ImportError(msg) from error
        if not isinstance(stage_checks, check_type):
            msg = "checks must be a FixedStageCheckConfig"
            raise TypeError(msg)
        rhs_bounds = getattr(stage_checks, "rhs_strict_lower_bounds", ())
        if rhs_bounds and "stage_rhs_domain_met" not in stage_type._fields:
            msg = "Strict RHS bounds require op_engine RHS-stage diagnostics"
            raise ImportError(msg)
    settings = FixedForwardSettings.model_validate(settings)
    provenance = Provenance.model_validate(provenance)
    structural = structural_model_reference(compiled)
    if provenance.schema_version != 2 or provenance.structural_model != structural:
        msg = "Compiled forward structural model identity mismatch"
        raise ValueError(msg)
    impulses = tuple(getattr(compiled, "impulses", ()))
    if (
        impulses
        or getattr(compiled, "impulse_times", ())
        or compiled.meta.get("impulse_times")
        or compiled.meta.get("op_system_impulses_ir")
    ):
        if not settings.impulse_times:
            msg = (
                "Compiled forward does not execute scheduled state maps (impulses) "
                "without explicit opt-in"
            )
            raise NotImplementedError(msg)
        if tuple(event.time for event in impulses) != settings.impulse_times:
            msg = (
                "Compiled impulse times/evaluators differ from "
                "the declared fixed map schedule"
            )
            raise ValueError(msg)
    elif settings.impulse_times:
        msg = "Declared impulse times require matching compiled state-map evaluators"
        raise ValueError(msg)
    if (
        compiled.operators
        or compiled.history_requirements
        or compiled.meta.get("time_varying_params")
        or compiled.meta.get("forcing_breakpoints")
        or compiled.gauge_fix is not None
    ):
        msg = (
            "Compiled forward supports natural fixed explicit models without "
            "operators/history/tables/gauge fixing"
        )
        raise NotImplementedError(msg)
    partitions = _partition(settings)
    numerical = provenance.numerical
    if (
        numerical is None
        or numerical.solver != fixed_forward_settings_reference(settings)
        or numerical.time_mesh != fixed_forward_mesh_reference(settings)
        or numerical.observation
        != compiled_observation_reference(compiled, output_names)
    ):
        msg = "Compiled forward numerical settings/mesh/observation identity mismatch"
        raise ValueError(msg)
    if not output_names or any(
        name not in compiled.observables for name in output_names
    ):
        msg = "Compiled forward requires declared compiled latent observables"
        raise ValueError(msg)
    specs = tuple(
        observations.observation_from_compiled(compiled.observables[name])
        for name in output_names
    )
    rhs_names = tuple(
        dict.fromkeys(
            (
                *compiled.param_names,
                *(name for name, _axes in compiled.meta.get("shaped_params", ())),
            )
        )
    )
    map_names = {name for event in impulses for name, _shape in event.parameter_shapes}
    required = (
        map_names
        | set(rhs_names)
        | {name for spec in specs for name, _shape in spec.metadata.parameter_shapes}
    )
    if not required <= set(parameter_names):
        msg = "Compiled forward parameter layout omits RHS/observable/map inputs"
        raise ValueError(msg)
    size = len(compiled.state_names)
    if stage_checks is not None:
        if settings.impulse_times or impulses:
            msg = "Checked compiled forward does not yet support state maps"
            raise NotImplementedError(msg)
        if any(index >= size for index, _ in stage_checks.lower_bounds):
            msg = "Stage lower-bound index exceeds the state axis"
            raise ValueError(msg)
        if any(index >= size for index, _ in rhs_bounds):
            msg = "Stage RHS strict lower-bound index exceeds the state axis"
            raise ValueError(msg)
    core = model_module.ModelCore(
        size,
        1,
        np.asarray(settings.times),
        options=model_module.ModelCoreOptions(
            store_history=False, dtype=settings.dtype
        ),
    )
    solver = solver_module.CoreSolver(core)
    if stage_checks is not None and not callable(
        getattr(solver, "fixed_explicit_step_checked", None)
    ):
        msg = "Checked compiled forward requires op_engine checked fixed steps"
        raise ImportError(msg)

    def evaluate(  # noqa: C901, PLR0912, PLR0915 - bounded native output/event driver
        theta: Mapping[str, object], design: object, key: RandomKey
    ) -> Mapping[str, object] | CheckedForwardResult:
        del key  # Deterministic latent execution consumes no simulation randomness.
        initial = initial_state(theta, design)
        xp = array_namespace(initial)
        if getattr(initial, "shape", None) != (size,) or not xp.isdtype(
            getattr(initial, "dtype", None), "real floating"
        ):
            msg = (
                "Compiled forward initial state must be a native "
                "real floating flat state"
            )
            raise ValueError(msg)
        if getattr(initial, "dtype", None) != getattr(xp, settings.dtype):
            msg = "Compiled forward initial-state dtype differs from numerical settings"
            raise ValueError(msg)
        state = xp.reshape(initial, (size, 1))
        if stage_checks is not None:
            finite = xp.all(xp.isfinite(state), axis=0)
            bounds = xp.ones_like(finite)
            for index, bound in stage_checks.lower_bounds:
                bounds = xp.logical_and(bounds, state[index] >= bound)
            if stage_type is None:
                msg = "Checked stage diagnostics were not loaded"
                raise RuntimeError(msg)
            initial_flags: tuple[object, ...] = (
                finite,
                xp.ones_like(finite),
                bounds,
                finite,
                bounds,
            )
            if "stage_rhs_domain_met" in stage_type._fields:
                initial_flags += (xp.ones_like(finite),)
            diagnostics = stage_type(*initial_flags)
        adapter = (
            None if settings.fixed_loop == "unroll" else loops.get_loop_adapter(xp)
        )
        if settings.fixed_loop == "scan" and adapter is None:
            msg = "Compiled forward forced scan has no namespace loop adapter"
            raise ValueError(msg)
        if settings.checkpoint and (adapter is None or adapter.checkpoint is None):
            msg = "Compiled forward namespace adapter has no checkpoint operation"
            raise ValueError(msg)
        rhs_params = {name: theta[name] for name in rhs_names}

        def rhs(time: object, values: object) -> object:
            return xp.reshape(
                compiled.eval_fn(time, xp.reshape(values, (-1,)), **rhs_params),
                (size, 1),
            )

        observation_params = {name: theta[name] for name in required}

        def apply_maps(time: float, values: object) -> object:
            for event in impulses:
                if time != event.time:
                    continue
                params = {name: theta[name] for name, _shape in event.parameter_shapes}
                result = event.eval_fn(time, xp.reshape(values, (-1,)), **params)
                if (
                    array_namespace(result) is not xp
                    or getattr(result, "dtype", None) != state.dtype
                ):
                    msg = "Compiled impulse must preserve native namespace and dtype"
                    raise TypeError(msg)
                if getattr(result, "shape", None) != (size,):
                    msg = "Compiled impulse must preserve flat state shape"
                    raise ValueError(msg)
                values = xp.reshape(result, (size, 1))
            return values

        def observe(time: object, current: object) -> tuple[object, ...]:
            values = []
            for spec in specs:
                value = spec.eval_fn(time, current, **observation_params)
                if (
                    array_namespace(value) is not xp
                    or getattr(value, "dtype", None) != state.dtype
                ):
                    msg = (
                        "Compiled observations must preserve native namespace and dtype"
                    )
                    raise TypeError(msg)
                if getattr(value, "shape", None) != spec.metadata.output_shape:
                    msg = "Compiled observation shape differs from its metadata"
                    raise ValueError(msg)
                values.append(value)
            return tuple(values)

        def advance(carry: Any, step: Any) -> tuple[Any, None]:  # noqa: ANN401
            values, first_stage = carry[:2]
            time, dt = step
            if stage_checks is None:
                next_values, next_stage = solver.fixed_explicit_step(
                    rhs,
                    method=settings.method,
                    t=time,
                    dt=dt,
                    y=values,
                    first_stage=first_stage,
                )
                return (next_values, next_stage), None
            checked = solver.fixed_explicit_step_checked(
                rhs,
                method=settings.method,
                t=time,
                dt=dt,
                y=values,
                first_stage=first_stage,
                checks=stage_checks,
            )
            if stage_type is None:
                msg = "Checked stage diagnostics were not loaded"
                raise RuntimeError(msg)
            combined = stage_type(
                *(
                    xp.logical_and(previous, current)
                    for previous, current in zip(
                        carry[2], checked.diagnostics, strict=True
                    )
                )
            )
            return (checked.state, checked.first_stage, combined), None

        if adapter is not None:
            body = adapter.checkpoint(advance) if settings.checkpoint else advance
            initial_carry = (
                (state, None) if stage_checks is None else (state, None, diagnostics)
            )
            scanned = _scan_outputs(
                adapter,
                xp,
                body,
                initial_carry,
                times=settings.times,
                partitions=partitions,
                observe=observe,
                return_carry=stage_checks is not None,
            )
            if stage_checks is None:
                outputs = cast("tuple[object, ...]", scanned)
            else:
                outputs, carry = cast("tuple[tuple[object, ...], object]", scanned)
        else:
            state = apply_maps(settings.times[0], state)
            rows = [[value] for value in observe(settings.times[0], state)]
            carry = (
                (state, None) if stage_checks is None else (state, None, diagnostics)
            )
            for (start, end), steps in zip(
                pairwise(settings.times), partitions, strict=True
            ):
                if impulses:
                    boundaries = (
                        start,
                        *(t for t in settings.impulse_times if start < t < end),
                        end,
                    )
                    segments = tuple(
                        (
                            left,
                            right,
                            tuple(
                                solver_module.fixed_step_sizes(
                                    left, right, settings.max_step
                                )
                            ),
                        )
                        for left, right in pairwise(boundaries)
                    )
                else:
                    segments = ((start, end, steps),)
                for left, right, segment_steps in segments:
                    starts = tuple(accumulate(segment_steps, initial=left))[:-1]
                    for time, dt in zip(starts, segment_steps, strict=True):
                        carry, _ = advance(carry, (time, dt))
                    if right in settings.impulse_times:
                        carry = (apply_maps(right, carry[0]), None)
                for row, value in zip(rows, observe(end, carry[0]), strict=True):
                    row.append(value)
            outputs = tuple(xp.stack(row, axis=0) for row in rows)
        named = dict(zip(output_names, outputs, strict=True))
        return (
            named
            if stage_checks is None
            else CheckedForwardResult(
                named, cast("tuple[object, object, object]", carry)[2]
            )
        )

    if stage_checks is None:
        return CallableForward(
            cast("_PlainFunction", evaluate),
            parameter_names,
            output_names,
            provenance,
        )
    check_payload = {"lower_bounds": stage_checks.lower_bounds}
    check_kind = "op-fixed-stage-checks-v1"
    if rhs_bounds:
        check_payload["rhs_strict_lower_bounds"] = rhs_bounds
        check_kind = "op-fixed-stage-checks-v2"
    reference = _reference(check_payload, kind=check_kind)
    return CheckedCompiledForward(
        cast("_CheckedFunction", evaluate),
        parameter_names,
        output_names,
        provenance,
        reference,
    )


def compiled_forward(  # noqa: PLR0913 - stable public binding
    compiled: Any,  # noqa: ANN401 - optional compiler boundary
    *,
    settings: FixedForwardSettings,
    initial_state: Callable[[Mapping[str, object], object], object],
    parameter_names: tuple[str, ...],
    output_names: tuple[str, ...],
    provenance: Provenance,
) -> CallableForward:
    """Bind the existing observation-only fixed-step forward unchanged."""
    result = _compiled_forward_impl(
        compiled,
        settings=settings,
        initial_state=initial_state,
        parameter_names=parameter_names,
        output_names=output_names,
        provenance=provenance,
    )
    if not isinstance(result, CallableForward):
        msg = "Unchecked adapter unexpectedly returned a checked forward"
        raise TypeError(msg)
    return result


def compiled_forward_checked(  # noqa: PLR0913 - explicit opt-in binding
    compiled: Any,  # noqa: ANN401 - optional compiler boundary
    *,
    settings: FixedForwardSettings,
    initial_state: Callable[[Mapping[str, object], object], object],
    parameter_names: tuple[str, ...],
    output_names: tuple[str, ...],
    provenance: Provenance,
    checks: object,
) -> CheckedCompiledForward:
    """Bind native stage/accepted-state flags without changing solver values.

    Requires an engine revision with ``FixedStageCheckConfig`` and the checked
    fixed-step API. State maps are deferred. Flags report discrete numerical
    availability; they do not certify a continuous trajectory or likelihood.
    """
    if checks is None:
        msg = "checks must be a FixedStageCheckConfig"
        raise TypeError(msg)
    result = _compiled_forward_impl(
        compiled,
        settings=settings,
        initial_state=initial_state,
        parameter_names=parameter_names,
        output_names=output_names,
        provenance=provenance,
        stage_checks=cast("_StageChecks", checks),
    )
    if not isinstance(result, CheckedCompiledForward):
        msg = "Checked adapter unexpectedly returned an unchecked forward"
        raise TypeError(msg)
    return result


def _scan_outputs(  # noqa: PLR0913 -- native driver and static observation plan
    adapter: Any,  # noqa: ANN401
    xp: Any,  # noqa: ANN401
    body: Any,  # noqa: ANN401
    carry: Any,  # noqa: ANN401
    *,
    times: tuple[float, ...],
    partitions: tuple[tuple[float, ...], ...],
    observe: Callable[[object, object], tuple[object, ...]],
    return_carry: bool = False,
) -> object:
    """Scan equal-length observation intervals without stacking primal states.

    One bootstrap step establishes DOPRI5's FSAL carry type. Subsequent groups
    share an outer observation scan and inner step scan; ragged interval lengths
    start a new group. Only requested observations are scan outputs.
    """
    initial = observe(times[0], carry[0])
    chunks = [tuple(xp.expand_dims(value, axis=0) for value in initial)]
    if not partitions:
        return (chunks[0], carry) if return_carry else chunks[0]
    first = partitions[0]
    starts = tuple(accumulate(first, initial=times[0]))[:-1]
    carry, _ = body(carry, (starts[0], first[0]))
    if len(first) > 1:
        carry, _ = adapter.scan(
            body,
            carry,
            (
                xp.asarray(starts[1:], dtype=carry[0].dtype),
                xp.asarray(first[1:], dtype=carry[0].dtype),
            ),
        )
    chunks.append(
        tuple(xp.expand_dims(value, axis=0) for value in observe(times[1], carry[0]))
    )
    begin = 1
    while begin < len(partitions):
        stop = begin + 1
        count = len(partitions[begin])
        while stop < len(partitions) and len(partitions[stop]) == count:
            stop += 1
        step_starts = tuple(
            tuple(accumulate(steps, initial=times[index]))[:-1]
            for index, steps in enumerate(partitions[begin:stop], start=begin)
        )

        def interval(current: Any, inputs: Any) -> tuple[Any, tuple[object, ...]]:  # noqa: ANN401
            step_times, sizes, end = inputs
            current, _ = adapter.scan(body, current, (step_times, sizes))
            return current, observe(end, current[0])

        carry, output = adapter.scan(
            interval,
            carry,
            (
                xp.asarray(step_starts, dtype=carry[0].dtype),
                xp.asarray(partitions[begin:stop], dtype=carry[0].dtype),
                xp.asarray(times[begin + 1 : stop + 1], dtype=carry[0].dtype),
            ),
        )
        chunks.append(output)
        begin = stop
    outputs = tuple(
        xp.concat(tuple(chunk[index] for chunk in chunks), axis=0)
        for index in range(len(initial))
    )
    return (outputs, carry) if return_carry else outputs
