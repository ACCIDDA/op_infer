"""Independent scalar-root and analytic-gradient controls for synthetic ODE #147.

This module imports no compiler, engine, JAX, inference adapter or shared forward
implementation. Its inputs are latent coordinates and actual observation times.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, log_ndtr

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


class ReferenceValues(NamedTuple):
    """Continuous states/readouts and independently chained seven-site gradients."""

    x: NDArray[np.float64]
    z: NDArray[np.float64]
    log_x: NDArray[np.float64]
    x_gradient: NDArray[np.float64]
    log_x_gradient: NDArray[np.float64]


def evaluate_reference(
    theta: NDArray[np.float64],
    times: NDArray[np.float64],
    *,
    kappa: float,
    unit_indices: tuple[int, ...] = (0, 1, 2, 3),
) -> ReferenceValues:
    """Solve in log(x) coordinates and differentiate the defining scalar equation.

    The bracket is [-r*(t-tau), 0]. Its signs and strict monotonicity follow
    directly from u+kappa*exp(u)-kappa+r*(t-tau), for kappa>=0 and t>=tau.
    This reference supplies no solver stages used by the compiled forward.

    Raises:
        ValueError: Inputs or the reference state are outside the declared domain.
    """
    if (
        theta.shape != (7,)
        or times.ndim != 2
        or times.shape[0] != len(unit_indices)
        or not np.isfinite(theta).all()
        or not np.isfinite(times).all()
        or not math.isfinite(kappa)
        or kappa < 0
        or not unit_indices
        or any(
            type(index) is not int or index not in range(4) for index in unit_indices
        )
        or len(set(unit_indices)) != len(unit_indices)
    ):
        msg = "Reference requires seven finite latent coordinates and unit/time rows"
        raise ValueError(msg)
    sigma = math.exp(theta[1])
    sigmoid = float(expit(theta[6]))
    tau = -0.4 + 0.3 * sigmoid
    rates = np.exp(theta[0] + sigma * theta[2:6])
    if not np.isfinite(rates).all() or np.any(rates <= 0) or np.any(times < tau):
        msg = "Reference requires finite positive rates and times after origin"
        raise ValueError(msg)
    values = np.empty(times.shape, dtype=np.float64)
    logs = np.empty_like(values)
    gradient = np.zeros((*times.shape, 7), dtype=np.float64)
    for row, unit in enumerate(unit_indices):
        rate = rates[unit]
        for column, time in enumerate(times[row]):
            elapsed = time - tau
            product = rate * elapsed
            if kappa == 0 or product == 0:
                log_x = -product
            else:

                def equation(u: float, product: float = product) -> float:
                    return u + kappa * math.exp(u) - kappa + product

                log_x = float(
                    brentq(
                        equation,
                        -product,
                        0.0,
                        xtol=1e-13,
                        rtol=4 * np.finfo(np.float64).eps,
                    )
                )
            x = math.exp(log_x)
            if not math.isfinite(x) or x <= 0:
                msg = "Reference x is not representable as a positive float64 value"
                raise ValueError(msg)
            values[row, column], logs[row, column] = x, log_x
            denominator = 1 + kappa * x
            rate_slope = -elapsed * rate / denominator
            gradient[row, column, 0] = rate_slope
            gradient[row, column, 1] = rate_slope * sigma * theta[unit + 2]
            gradient[row, column, unit + 2] = rate_slope * sigma
            gradient[row, column, 6] = (
                rate / denominator * 0.3 * sigmoid * (1 - sigmoid)
            )
    return ReferenceValues(
        values, 1 - values, logs, values[..., None] * gradient, gradient
    )


def reference_log_likelihood(  # noqa: PLR0913 -- independent channel arrays
    theta: NDArray[np.float64],
    *,
    times: Mapping[str, NDArray[np.float64]],
    observed: Mapping[str, NDArray[np.float64]],
    masks: Mapping[str, NDArray[np.bool_]],
    statuses: Mapping[str, NDArray[np.int32]],
    kappa: float,
    unit_indices: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[float, NDArray[np.float64]]:
    """Score selected cells directly at channel times, without shared grid routing.

    Exact reports use Normal densities. Left reports use logPhi and its analytic
    mean derivative. Masked padding never enters either likelihood or gradients.

    Returns:
        Complete selected-cell log likelihood and ordered latent gradient.

    Raises:
        ValueError: A selected status differs from the declared exact/left design.
    """
    total = 0.0
    derivative = np.zeros(7, dtype=np.float64)
    for channel, noise, limit in (("log_x", 0.07, -0.8), ("z", 0.06, 0.12)):
        ref = evaluate_reference(
            theta, times[channel], kappa=kappa, unit_indices=unit_indices
        )
        means = ref.log_x if channel == "log_x" else ref.z
        slopes = ref.log_x_gradient if channel == "log_x" else -ref.x_gradient
        for row, column in zip(*np.nonzero(masks[channel]), strict=True):
            status = statuses[channel][row, column]
            mean = means[row, column]
            if status == 0:
                residual = observed[channel][row, column] - mean
                value = (
                    -0.5 * (residual / noise) ** 2
                    - math.log(noise)
                    - 0.5 * math.log(2 * math.pi)
                )
                sensitivity = residual / noise**2
            elif status == -1:
                standardized = (limit - mean) / noise
                value = float(log_ndtr(standardized))
                log_density = -0.5 * standardized**2 - 0.5 * math.log(2 * math.pi)
                sensitivity = -math.exp(log_density - value) / noise
            else:
                msg = "Reference fixture accepts exact and left-censored reports only"
                raise ValueError(msg)
            total += value
            derivative += sensitivity * slopes[row, column]
    return float(total), derivative
