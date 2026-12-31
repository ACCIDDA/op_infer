"""Independent two-coordinate conditional density for synthetic example #147.

No compiler, engine, JAX or inference adapter is imported. This reference fixes
sigma and individual effects; it is not the full hierarchy's marginal posterior.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import simpson
from scipy.special import expit, log_ndtr

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

FIXED_ETA = np.asarray((0.2, -0.7, 0.5, 1.1), dtype=np.float64)
FIXED_LOG_SCALE = math.log(0.15)


def log_root(
    product: NDArray[np.float64], *, kappa: float = 0.75
) -> NDArray[np.float64]:
    """Bisect the monotone log-root equation on its analytically signed bracket.

    Raises:
        ValueError: A time-rate product or kappa is outside the finite domain.
    """
    if (
        not math.isfinite(kappa)
        or kappa < 0
        or not np.isfinite(product).all()
        or np.any(product < 0)
    ):
        msg = "Independent root requires finite nonnegative time-rate products"
        raise ValueError(msg)
    low = -product.copy()
    high = np.minimum(0.0, kappa - product)
    for _ in range(64):
        mid = 0.5 * low + 0.5 * high
        residual = mid + kappa * np.exp(mid) - kappa + product
        low = np.where(residual < 0, mid, low)
        high = np.where(residual >= 0, mid, high)
    return 0.5 * low + 0.5 * high


def conditional_log_density(  # noqa: PLR0913 -- independent explicit input arrays
    mu: NDArray[np.float64],
    origin_latent: NDArray[np.float64],
    *,
    times: Mapping[str, NDArray[np.float64]],
    observed: Mapping[str, NDArray[np.float64]],
    masks: Mapping[str, NDArray[np.bool_]],
    statuses: Mapping[str, NDArray[np.int32]],
) -> NDArray[np.float64]:
    """Score the fixed-effects slice using direct reporting-density arithmetic."""
    mu, origin_latent = np.broadcast_arrays(mu, origin_latent)
    tau = -0.4 + 0.3 * expit(origin_latent)
    total = (
        -0.5 * ((mu + 0.75) / 0.2) ** 2
        - math.log(0.2)
        - math.log(2 * math.pi)
        - 0.5 * origin_latent**2
    )
    for channel, noise, limit in (("log_x", 0.07, -0.8), ("z", 0.06, 0.12)):
        for row, column in zip(*np.nonzero(masks[channel]), strict=True):
            rate = np.exp(mu + math.exp(FIXED_LOG_SCALE) * FIXED_ETA[row])
            u = log_root(rate * (times[channel][row, column] - tau))
            mean = u if channel == "log_x" else 1 - np.exp(u)
            status = statuses[channel][row, column]
            if status == 0:
                residual = (observed[channel][row, column] - mean) / noise
                total = (
                    total - 0.5 * residual**2 - math.log(noise * math.sqrt(2 * math.pi))
                )
            elif status == -1:
                total = total + log_ndtr((limit - mean) / noise)
            else:
                msg = "Restricted reference supports the declared exact/left reports"
                raise ValueError(msg)
    return total


def integrate_grid(
    mu: NDArray[np.float64],
    origin: NDArray[np.float64],
    log_density: NDArray[np.float64],
) -> dict[str, float]:
    """Integrate a fixed rectangular grid and retain finite conditional moments.

    These are quadrature estimates, not rigorous error or tail certificates.

    Raises:
        ValueError: The independent grid is malformed or has invalid density.
    """
    if (
        mu.ndim != 1
        or origin.ndim != 1
        or log_density.shape != (len(mu), len(origin))
        or len(mu) < 3
        or len(origin) < 3
        or len(mu) % 2 != 1
        or len(origin) % 2 != 1
        or not np.isfinite(log_density).all()
        or not np.isfinite(mu).all()
        or not np.isfinite(origin).all()
        or not np.all(np.diff(mu) > 0)
        or not np.all(np.diff(origin) > 0)
    ):
        msg = "Use finite increasing odd Simpson grids and a finite density"
        raise ValueError(msg)
    shift = float(log_density.max())
    weights = np.exp(log_density - shift)

    def integral(value: NDArray[np.float64]) -> float:
        return float(simpson(simpson(value, x=origin, axis=1), x=mu))

    evidence = integral(weights)
    mu_mean = integral(weights * mu[:, None]) / evidence
    origin_mean = integral(weights * origin[None, :]) / evidence
    return {
        "log_evidence": math.log(evidence) + shift,
        "mu_mean": mu_mean,
        "origin_mean": origin_mean,
        "mu_sd": math.sqrt(integral(weights * (mu[:, None] - mu_mean) ** 2) / evidence),
        "origin_sd": math.sqrt(
            integral(weights * (origin[None, :] - origin_mean) ** 2) / evidence
        ),
        "covariance": integral(
            weights * (mu[:, None] - mu_mean) * (origin[None, :] - origin_mean)
        )
        / evidence,
    }
