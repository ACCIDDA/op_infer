"""Optional host-side power-scaling diagnostics delegated to ArviZ Stats.

Active consumer: public reporting issue #57. The native ArviZ and priorsense
implementations supply the rule-of-two references; no sensitivity estimator or
importance smoother is reimplemented here. A diagnostic is not a refit or an
adequacy verdict.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import logsumexp

from op_infer.adapters.arviz import importance_pareto_k
from op_infer.posterior import ArtifactReference, BackendVersion

if TYPE_CHECKING:
    from numpy.typing import NDArray


class SensitivityValue(BaseModel):
    """A finite native value or an explicitly retained undefined result."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    method: Annotated[str, Field(min_length=1, pattern=r"\S")]
    status: Literal["available", "undefined"]
    value: Annotated[float, Field(allow_inf_nan=False)] | None
    reason: Annotated[str, Field(min_length=1, pattern=r"\S")] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.status == "available") != (self.value is not None) or (
            (self.reason is None) != (self.status == "available")
        ):
            msg = "Finite available values and undefined reasons must agree"
            raise ValueError(msg)
        return self


class PowerSensitivityRecord(BaseModel):
    """Identities, native diagnostic values and explicit perturbation controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    quantity: ArtifactReference
    log_component: ArtifactReference
    definition: ArtifactReference
    controls: ArtifactReference
    implementation: ArtifactReference
    backend_versions: tuple[BackendVersion, ...]
    sample_shape: tuple[int, int]
    quantity_dtype: str
    log_component_dtype: str
    alphas: tuple[float, float]
    relative_efficiency: float
    sensitivity: SensitivityValue
    lower_raw_tail: SensitivityValue
    upper_raw_tail: SensitivityValue
    lower_weights: ArtifactReference
    upper_weights: ArtifactReference


class PowerSensitivityResult(NamedTuple):
    """Native normalized weights and their content-bound diagnostic record.

    Arrays are owned read-only copies. The caller retains original inputs and
    these arrays with the record; this helper neither writes files nor refits.
    """

    lower_weights: NDArray[np.float64]
    upper_weights: NDArray[np.float64]
    record: PowerSensitivityRecord


def _reference(values: NDArray[np.generic], kind: str) -> ArtifactReference:
    header = json.dumps({"shape": values.shape, "dtype": values.dtype.str}).encode()
    return ArtifactReference.from_bytes(header + values.tobytes(order="C"), kind=kind)


def _outcome(value: float, method: str) -> SensitivityValue:
    if np.isfinite(value):
        return SensitivityValue(method=method, status="available", value=value)
    return SensitivityValue(
        method=method,
        status="undefined",
        value=None,
        reason=f"Native calculation returned {value!r}",
    )


def _validate_inputs(
    quantity: NDArray[np.generic],
    log_component: NDArray[np.generic],
    alphas: tuple[float, float],
    relative_efficiency: float,
) -> None:
    """Refuse invalid host arrays and controls before invoking native kernels."""
    for array in (quantity, log_component):
        if (
            not isinstance(array, np.ndarray)
            or isinstance(array, np.ma.MaskedArray)
            or array.dtype.kind != "f"
        ):
            msg = "Supply unmasked real-floating NumPy arrays at the host boundary"
            raise TypeError(msg)
    if (
        quantity.ndim != 2
        or quantity.shape != log_component.shape
        or quantity.shape[0] < 1
        or quantity.shape[1] < 4
        or quantity.size < 25
        or not np.all(np.isfinite(cast("NDArray[np.floating[Any]]", quantity)))
        or not np.all(np.isfinite(cast("NDArray[np.floating[Any]]", log_component)))
        or not isinstance(alphas, tuple)
        or len(alphas) != 2
        or not np.all(np.isfinite(alphas))
        or not 0 < alphas[0] < 1 < alphas[1]
        or isinstance(relative_efficiency, bool)
        or not np.isfinite(relative_efficiency)
        or relative_efficiency <= 0
    ):
        msg = (
            "Require aligned finite arrays, at least 25 draws and 0 < lower < 1 < upper"
        )
        raise ValueError(msg)


def _implementation_source() -> bytes:
    """Bind wrapper, raw-tail adapter and all native ArviZ Python kernels."""
    package_file = importlib.import_module("arviz_stats").__file__
    tail_file = importlib.import_module("op_infer.adapters.arviz").__file__
    if package_file is None or tail_file is None:
        msg = "Native sensitivity implementation source is unavailable"
        raise RuntimeError(msg)
    package_root = Path(package_file).parent
    source_parts = [Path(__file__).read_bytes(), Path(tail_file).read_bytes()]
    for source_file in sorted(package_root.rglob("*.py")):
        source_parts.extend(
            (
                str(source_file.relative_to(package_root)).encode(),
                source_file.read_bytes(),
            )
        )
    return b"\0".join(source_parts)


def power_scaling_sensitivity(
    quantity: NDArray[np.generic],
    log_component: NDArray[np.generic],
    *,
    definition: ArtifactReference,
    alphas: tuple[float, float] = (0.99, 1.01),
    relative_efficiency: float = 1.0,
) -> PowerSensitivityResult:
    """Read native CJS power sensitivity and raw-tail diagnostics on host arrays.

    Inputs are aligned chain-by-draw NumPy arrays from an already assessed
    posterior. The component is the complete log prior or selected log-likelihood
    factor, evaluated on those same draws. The definition identifies which
    factor, its base measure/coordinates and any transformations or masks. Power
    scaling is coordinate/factorization dependent; the helper cannot infer it.

    Both arrays are explicitly converted to float64 for host diagnostics. Native
    power_scale_lw owns smoothing, including its own relative-ESS calculation;
    the caller's relative_efficiency controls the separately returned raw upper
    tail diagnostics. Weights are normalized with native SciPy logsumexp. No
    universal tail/CJS threshold or recovery rule is applied. Constant components
    have exactly uniform weights and no tail variation; constant quantities have
    zero sensitivity by an exact distributional identity, recorded separately
    from native estimation. Nonfinite native results remain undefined; unexpected
    kernel faults propagate. Retain
    inputs before calling and preserve any earlier failed diagnostic attempts.

    Raises:
        TypeError: Inputs are not unmasked real-floating host NumPy arrays.
        ValueError: Shape, values, perturbations or efficiency are invalid.
        ImportError: Install the diagnostics extra for ArviZ Stats.
    """
    _validate_inputs(quantity, log_component, alphas, relative_efficiency)
    definition = ArtifactReference.model_validate(definition)
    original_quantity = np.array(quantity, copy=True)
    original_factor = np.array(log_component, copy=True)
    native_module = importlib.import_module("arviz_stats.base")
    stats = native_module.array_stats
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.array(original_quantity, dtype=np.float64, copy=True)
        factor = np.array(original_factor, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(factor)):
        msg = "Inputs are not representable in float64"
        raise ValueError(msg)
    with np.errstate(over="ignore", invalid="ignore"):
        centered = factor - factor.max()
    if not np.all(np.isfinite(centered)):
        msg = "Log-component range is not representable in float64"
        raise ValueError(msg)
    weights, tails = [], []
    for alpha in alphas:
        raw = (alpha - 1) * centered
        if not np.all(np.isfinite(raw)):
            msg = "Perturbed log-weight range is not representable in float64"
            raise ValueError(msg)
        if np.all(raw == raw.flat[0]):
            tails.append(
                SensitivityValue(
                    method="raw-importance-pareto-k",
                    status="undefined",
                    value=None,
                    reason="Constant raw weights have no tail variation",
                )
            )
            normalized = np.full(values.shape, 1 / values.size, dtype=np.float64)
        else:
            k = importance_pareto_k(
                raw.ravel(), relative_efficiency=relative_efficiency
            )
            tails.append(_outcome(k, "raw-importance-pareto-k"))
            smoothed = np.asarray(
                stats.power_scale_lw(centered, alpha=alpha, axis=(0, 1)),
                dtype=np.float64,
            )
            normalized = np.array(np.exp(smoothed - logsumexp(smoothed)), copy=True)
        normalized.setflags(write=False)
        weights.append(normalized)
    if np.all(values == values.flat[0]) or np.all(centered == 0):
        sensitivity = SensitivityValue(
            method="exact-degenerate-power-identity", status="available", value=0.0
        )
    elif all(np.all(np.isfinite(w)) and float(w.sum()) > 0 for w in weights):
        with np.errstate(invalid="ignore", divide="ignore"):
            value = float(
                stats.power_scale_sense(
                    values,
                    weights[0],
                    weights[1],
                    alphas[0],
                    alphas[1],
                    chain_axis=0,
                    draw_axis=1,
                )
            )
        sensitivity = _outcome(value, "native-cjs-power-sensitivity")
    else:
        sensitivity = SensitivityValue(
            method="native-cjs-power-sensitivity",
            status="undefined",
            value=None,
            reason="Native smoothed weights are nonfinite or empty",
        )
    controls = {
        "alphas": alphas,
        "relative_efficiency": relative_efficiency,
        "native_power_weight_relative_ess": (
            "native inferred; separate from raw-tail efficiency"
        ),
        "normalization": "SciPy logsumexp; float64",
        "quantity_axes": ["chain", "draw"],
        "degenerate_cases": "constant component:uniform; constant quantity:CJSzero",
    }
    return PowerSensitivityResult(
        weights[0],
        weights[1],
        PowerSensitivityRecord(
            quantity=_reference(original_quantity, "power-quantity-v1"),
            log_component=_reference(original_factor, "power-log-component-v1"),
            definition=definition,
            controls=ArtifactReference.from_bytes(
                json.dumps(controls, sort_keys=True).encode(), kind="power-controls-v1"
            ),
            implementation=ArtifactReference.from_bytes(
                _implementation_source(),
                kind="power-native-source-v1",
            ),
            backend_versions=(
                *(
                    BackendVersion(name=name, version=importlib.metadata.version(name))
                    for name in ("arviz-stats", "numpy", "scipy")
                ),
                BackendVersion(name="python", version=platform.python_version()),
            ),
            sample_shape=(quantity.shape[0], quantity.shape[1]),
            quantity_dtype=str(quantity.dtype),
            log_component_dtype=str(log_component.dtype),
            alphas=alphas,
            relative_efficiency=relative_efficiency,
            sensitivity=sensitivity,
            lower_raw_tail=tails[0],
            upper_raw_tail=tails[1],
            lower_weights=_reference(weights[0], "power-normalized-weights-v1"),
            upper_weights=_reference(weights[1], "power-normalized-weights-v1"),
        ),
    )
