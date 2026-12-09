"""Scoped learning, directional-error and simultaneous ECDF reporting.

ECDF calibration follows Säilynoja, Bürkner and Vehtari (2022), independently
implemented from the binomial-envelope definition and checked against ArviZ.
Public implementations: ArviZ ``ecdf_utils.simulate_confidence_bands`` and
BayesFlow ``utils.ecdf.simultaneous_ecdf_bands``. These summaries do not replace
existing BH rank tests or certify calibration. Type S/M follows Gelman and
Carlin (2014); the caller declares selection before generating the fixed bank.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from scipy.stats import binom

from op_infer.calibrate import posterior_contraction

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

    from op_infer.rng import RandomKey

__all__ = [
    "DirectionalRecord",
    "ECDFBand",
    "directional_summary",
    "simultaneous_ecdf_band",
    "variance_reduction",
]


def variance_reduction(draws: ArrayLike, prior_sd: float) -> float:
    """Return 1-Var(draws)/prior_sd², using sample variance with ddof=1.

    Negative values mean variance increased; no clipping is performed. This is
    distinct from the existing posterior-SD/prior-SD contraction convention.

    Raises:
        ValueError: Fewer than two finite draws or an invalid/nonfinite variance ratio.
    """
    values = np.asarray(draws, dtype=float).ravel()
    if values.size < 2:
        msg = "Variance reduction requires at least two draws"
        raise ValueError(msg)
    ratio = posterior_contraction(values, prior_sd)
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(1 - np.square(ratio))
    if not np.isfinite(result):
        msg = "Variance reduction is not finite at the supplied scales"
        raise ValueError(msg)
    return result


@dataclass(frozen=True)
class DirectionalRecord:
    """One planned independent replicate with known truth and a declared decision.

    Failed attempts have estimate/selected=None and remain counted. A successful
    selected estimate must assert a nonzero direction. Truth zero is retained as
    a null case, for which Type S and magnitude ratios are undefined.
    """

    trial_id: str
    truth: float
    estimate: float | None
    selected: bool | None
    status: Literal["succeeded", "failed"] = "succeeded"


def directional_summary(
    records: Sequence[DirectionalRecord], *, confidence: float = 0.95
) -> dict[str, Any]:
    """Report selection, conditional Type S and mean Type M with explicit denominators.

    Wilson intervals for binomial proportions delegate to the study extra.
    Type M is a factor, not a probability; its MC standard error uses independent
    selected replicates. Failure bounds retain unknown selection on failed fits.

    Raises:
        ImportError: The optional study dependency is unavailable.
        ValueError: IDs, finite truth/estimates, decisions or statuses are invalid.
    """
    from trade_study import proportion_interval  # noqa: PLC0415 -- optional reporting dependency

    if not records or len({r.trial_id for r in records}) != len(records):
        msg = "Provide a nonempty fixed bank with unique trial IDs"
        raise ValueError(msg)
    for row in records:
        if not row.trial_id.strip() or not np.isfinite(row.truth):
            msg = "Every planned trial needs an ID and finite known truth"
            raise ValueError(msg)
        if row.status == "failed":
            if row.estimate is not None or row.selected is not None:
                msg = "Failed trials cannot report successful estimates or decisions"
                raise ValueError(msg)
        elif row.status == "succeeded":
            if (
                row.estimate is None
                or not np.isfinite(row.estimate)
                or type(row.selected) is not bool
                or (row.selected and row.estimate == 0)
            ):
                msg = (
                    "Successful decisions require finite estimates "
                    "and a nonzero selected direction"
                )
                raise ValueError(msg)
        else:
            msg = "Unknown directional trial status"
            raise ValueError(msg)
    # Validate confidence even when no conditional rate can be evaluated.
    proportion_interval(0, 1, confidence=confidence)

    def rate(k: int, n: int) -> dict[str, Any] | None:
        return (
            None if n == 0 else asdict(proportion_interval(k, n, confidence=confidence))
        )

    nonnull = [r for r in records if r.truth != 0]
    successful = [r for r in nonnull if r.status == "succeeded"]
    selected = [r for r in successful if r.selected]
    failed = len(nonnull) - len(successful)
    wrong = sum(
        np.signbit(float(r.estimate)) != np.signbit(r.truth)
        for r in selected
        if r.estimate is not None
    )
    factors = np.asarray(
        [abs(float(r.estimate) / r.truth) for r in selected if r.estimate is not None]
    )
    if not np.all(np.isfinite(factors)):
        msg = "Magnitude ratios are not finite at the supplied scales"
        raise ValueError(msg)
    # Scale before averaging/squaring: finite factors can overflow naive mean/SD.
    scale = float(factors.max()) if factors.size else 0.0
    scaled = factors / scale if scale else factors
    magnitude = None if not factors.size else float(scaled.mean() * scale)
    mcse = (
        None
        if factors.size < 2
        else float((scaled.std(ddof=1) / np.sqrt(factors.size)) * scale)
    )
    null = [r for r in records if r.truth == 0 and r.status == "succeeded"]
    return {
        "planned": len(records),
        "failed": sum(r.status == "failed" for r in records),
        "nonnull_planned": len(nonnull),
        "nonnull_successful": len(successful),
        "nonnull_failed": failed,
        "nonnull_selected": len(selected),
        "selection_given_success": rate(len(selected), len(successful)),
        "selection_fraction_bounds_with_failures": None
        if not nonnull
        else (len(selected) / len(nonnull), (len(selected) + failed) / len(nonnull)),
        "wrong_sign_selected": wrong,
        "type_s_given_selected": rate(wrong, len(selected)),
        "type_m_given_selected": magnitude,
        "type_m_mcse": mcse,
        "null_planned": len(records) - len(nonnull),
        "null_failed": len(records) - len(nonnull) - len(null),
        "null_successful": len(null),
        "null_selection_given_success": rate(
            sum(bool(r.selected) for r in null), len(null)
        ),
        "confidence": confidence,
        "interval_method": "wilson; marginal independent-replicate proportions",
        "conditioning": (
            "Type S/M conditional on successful selected nonnull trials; "
            "failures and null truths excluded only from those denominators"
        ),
        "trial_ids": tuple(r.trial_id for r in records),
    }


class ECDFBand(NamedTuple):
    """One-estimand simulated simultaneous envelope over a declared fixed grid.

    Values are ECDF minus the declared null CDF, including discrete-uniform rank
    support when supplied. Simulation uncertainty and dependence assumptions are
    not erased by the requested confidence. Other estimands need separate testing.
    """

    n: int
    confidence: float
    support_size: int | None
    grid: tuple[float, ...]
    null_cdf: tuple[float, ...]
    difference: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    pointwise_probability: float
    simulations: int
    key_json: str
    method: str = "sailynoja-simulated-binomial-envelope-v1"


def simultaneous_ecdf_band(  # noqa: C901, PLR0913, PLR0915 -- explicit statistical/null/work controls
    values: ArrayLike,
    *,
    key: RandomKey,
    confidence: float = 0.95,
    simulations: int = 2000,
    support_size: int | None = None,
    grid: tuple[float, ...] | None = None,
    max_work: int = 10_000_000,
) -> ECDFBand:
    """Calibrate a simultaneous ECDF-difference envelope under independent ranks.

    support_size=S declares equally likely ranks on {0,...,S-1}/(S-1).
    Otherwise the null is continuous Uniform(0,1). The grid must be fixed before
    inspecting values. The default is all rank support, or i/n for continuous PIT.
    This graphical envelope never replaces the existing BH-adjusted tests.

    Raises:
        ValueError: Inputs/settings/support are invalid or exceed the work bound.
    """
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 1
        or x.size < 2
        or not np.all(np.isfinite(x))
        or np.any((x < 0) | (x > 1))
    ):
        msg = "Supply at least two finite one-dimensional ranks/PITs in [0,1]"
        raise ValueError(msg)
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        msg = "confidence must be in (0,1)"
        raise ValueError(msg)
    if (
        type(simulations) is not int
        or simulations < 100
        or type(max_work) is not int
        or max_work < 1
    ):
        msg = "Use at least 100 simulations and a positive integer work bound"
        raise ValueError(msg)
    if support_size is not None and (
        type(support_size) is not int or not 2 <= support_size <= 1_000_001
    ):
        msg = "Discrete support_size must be an integer from 2 through 1000001"
        raise ValueError(msg)
    default_size = x.size + 1 if support_size is None else support_size
    if grid is None and default_size > 4096:
        msg = "Declare a smaller fixed grid explicitly for large rank supports/banks"
        raise ValueError(msg)
    declared_support = (
        None
        if support_size is None
        else np.arange(support_size, dtype=float) / (support_size - 1)
    )
    points = (
        (
            np.linspace(0, 1, default_size)
            if declared_support is None
            else declared_support
        )
        if grid is None
        else np.asarray(grid, dtype=float)
    )
    if (
        points.ndim != 1
        or points.size < 2
        or not np.all(np.isfinite(points))
        or np.any((points < 0) | (points > 1))
        or np.any(np.diff(points) <= 0)
    ):
        msg = "Declare an increasing finite grid in [0,1]"
        raise ValueError(msg)
    if simulations * max(x.size, points.size) > max_work:
        msg = "ECDF simulation exceeds max_work"
        raise ValueError(msg)
    if support_size is None:
        null = points
    else:
        scaled = x * (support_size - 1)
        if not np.allclose(scaled, np.round(scaled), rtol=0, atol=1e-10):
            msg = "Values do not lie on the declared discrete rank support"
            raise ValueError(msg)
        assert declared_support is not None  # noqa: S101 -- constructed for the discrete branch
        x = declared_support[np.round(scaled).astype(int)]
        null = np.searchsorted(declared_support, points, side="right") / support_size
    interior = (null > 0) & (null < 1)
    if not interior.any():
        msg = "Grid needs at least one nondegenerate null probability"
        raise ValueError(msg)
    probabilities = null[interior]
    rng = key.numpy_generator()
    calibration = np.empty(simulations)
    for i in range(simulations):
        sample = np.sort(rng.uniform(size=x.size))
        counts = np.searchsorted(sample, probabilities, side="right")
        tail = min(
            float(binom.cdf(counts, x.size, probabilities).min()),
            float(binom.sf(counts - 1, x.size, probabilities).min()),
        )
        calibration[i] = 1 - 2 * tail
    marginal = float(
        np.clip(np.quantile(calibration, confidence, method="higher"), 0, 1)
    )
    lower = np.maximum(0, binom.ppf((1 - marginal) / 2, x.size, null)) / x.size
    upper = (
        np.minimum(x.size, binom.ppf(np.nextafter((1 + marginal) / 2, 1), x.size, null))
        / x.size
    )
    lower = np.where((null == 0) | (null == 1), null, lower)
    upper = np.where((null == 0) | (null == 1), null, upper)
    empirical = np.searchsorted(np.sort(x), points, side="right") / x.size
    return ECDFBand(
        x.size,
        confidence,
        support_size,
        tuple(points),
        tuple(null),
        tuple(empirical - null),
        tuple(lower - null),
        tuple(upper - null),
        marginal,
        simulations,
        key.model_dump_json(),
    )
