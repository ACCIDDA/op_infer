"""Native observation laws shared by simulation and likelihood evaluation.

Latent means/log-locations/probabilities remain separate from random measurements.
Array operations preserve NumPy, JAX or Torch execution; native distributions own
sampling and density kernels, except the Student-t density and tails.
Dependence and missingness follow each declared law.
"""

from __future__ import annotations

import functools
import importlib
import itertools
import json
import math
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, Self

from array_api_compat import array_namespace
from pydantic import Field, model_validator

from op_infer.posterior import ArtifactReference
from op_infer.priors import _backend, _Record, _validate_sample_shape
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "AR1NormalObservation",
    "BinnedNormalObservation",
    "CensoredNormalObservation",
    "CensoredStudentTObservation",
    "IIDObservation",
    "MultinomialObservation",
    "ObservationModel",
]

type _Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
type _Finite = Annotated[float, Field(allow_inf_nan=False)]
type _Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
type _Family = Literal[
    "normal", "lognormal", "poisson", "nb2", "binomial", "beta_binomial", "bernoulli"
]


def _require_native_floating(array: Any, xp: Any, name: str) -> None:  # noqa: ANN401
    if (
        not hasattr(array, "dtype")
        or array_namespace(array).__name__ != xp.__name__
        or not xp.isdtype(array.dtype, "real floating")
    ):
        msg = f"Observation {name} must be a native real floating array"
        raise TypeError(msg)


def _guard_scale(spread: Any, selected: Any, valid: Any, xp: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Mark nonpositive or nonfinite native scales invalid with a safe placeholder."""
    if isinstance(spread, float):
        return spread, valid
    positive = xp.isfinite(spread) & (spread > 0)
    return xp.where(selected & positive, spread, xp.ones_like(spread)), valid & positive


def _log_normal_interval(lower: Any, upper: Any, special: Any, xp: Any) -> Any:  # noqa: ANN401
    """Return log(Phi(upper) - Phi(lower)) for finite standardized ends.

    Shared by ``BinnedNormalObservation`` and ``CensoredNormalObservation``.
    Right-side intervals are reflected before subtraction, so CDFs rounded to
    one are never subtracted. Collapsed differences give ``-inf``. Very narrow
    intervals lose relative accuracy through cancellation.
    """
    reflected = lower > 0
    low = xp.where(reflected, -upper, lower)
    high = xp.where(reflected, -lower, upper)
    log_high = special.log_ndtr(high)
    # For intervals crossing the mean, a lower tail below -40 standard
    # deviations has less mass than float64 can represent. Do not evaluate
    # its native backward kernel: its undefined derivative can otherwise
    # contaminate an exactly saturated interval through zero times infinity.
    negligible_lower_tail = (low < -40) & (high >= 0)
    safe_low = xp.where(negligible_lower_tail, xp.zeros_like(low), low)
    difference = special.log_ndtr(safe_low) - log_high
    resolved = difference < 0
    safe_difference = xp.where(resolved, difference, -xp.ones_like(difference))
    density = xp.where(resolved, log_high + xp.log(-xp.expm1(safe_difference)), -xp.inf)
    return xp.where(negligible_lower_tail, log_high, density)


def _special(backend: str) -> Any:  # noqa: ANN401
    return importlib.import_module(
        {
            "numpy": "scipy.special",
            "jax": "jax.scipy.special",
            "torch": "torch.special",
        }[backend]
    )


def _log_normal_mass(a: Any, b: Any, center: Any, spread: Any, special: Any) -> Any:  # noqa: ANN401
    """Return log P(a < Y < b) for a Normal Y, stably and natively.

    Infinite ends select one tail; empty or NaN intervals are ``-inf``.
    """
    xp = array_namespace(center)
    finite_a, finite_b = xp.isfinite(a), xp.isfinite(b)
    za = (xp.where(finite_a, a, center) - center) / spread
    zb = (xp.where(finite_b, b, center) - center) / spread
    between = _log_normal_interval(za, zb, special, xp)
    mass = xp.where(
        finite_a,
        xp.where(finite_b, between, special.log_ndtr(-za)),
        xp.where(finite_b, special.log_ndtr(zb), xp.zeros_like(zb)),
    )
    return xp.where(a < b, mass, -xp.inf)


def _standardize(value: Any, center: Any, spread: Any, xp: Any) -> Any:  # noqa: ANN401
    """Return (value - center) / spread, bounded by the largest finite number."""
    over = ~xp.isfinite((value - center) / spread)
    largest = xp.full_like(center, xp.finfo(center.dtype).max)
    if not isinstance(spread, float):
        spread = xp.where(over, xp.ones_like(spread), spread)
    z = (xp.where(over, center, value) - center) / spread
    return xp.where(over, xp.where(value > center, largest, -largest), z)


_NODES = 48


@functools.cache
def _student_rule(df: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return Gauss-Legendre nodes on (0, 1) and weights scaled for the tail at zero.

    The scale makes ``_student_tail_sum`` equal to 1/2 at zero, which is the exact
    probability there, so no gamma function is needed.
    """
    import numpy as np  # noqa: PLC0415

    # Untyped in the type stubs of older NumPy releases.
    rule: Any = np.polynomial.legendre.leggauss
    nodes, weights = rule(_NODES)
    nodes, weights = (nodes + 1) / 2, weights / 2
    total = float(_student_tail_sum(np.zeros(()), nodes, weights, df, np))
    return tuple(nodes.tolist()), tuple((0.5 * weights / total).tolist())


def _student_tail_sum(a: Any, nodes: Any, weights: Any, df: float, xp: Any) -> Any:  # noqa: ANN401
    """Integrate exp(a**2 - v**2) 2v / sqrt(1 - exp(-2 v**2 / df)) for v > a."""
    # Beyond this length the integrand is below exp(-37) of its first value.
    length = 37.0 / (a + xp.sqrt(a * a + 37.0))
    step = length[..., None] * nodes
    v = a[..., None] + step
    decay = xp.exp(-step * (a[..., None] + v))
    values = decay * 2.0 * v / xp.sqrt(-xp.expm1(-2.0 * v * v / df))
    return length * xp.sum(values * weights, axis=-1)


def _student_root(size: Any, df: float, xp: Any) -> Any:  # noqa: ANN401
    """Return sqrt(df/2 log(1 + size**2/df)) for size >= 0, with smooth derivatives."""
    large = size > 1e8 * math.sqrt(df)
    bounded = xp.where(large, xp.ones_like(size), size)
    ratio = bounded * bounded / df
    small = ratio < 1e-4
    safe = xp.where(small, xp.ones_like(ratio), ratio)
    near = xp.where(small, ratio, xp.zeros_like(ratio))
    series = 1.0 - near * (1 / 2 - near * (1 / 3 - near / 4))
    shape = xp.where(small, series, xp.log1p(safe) / safe)
    root = bounded * xp.sqrt(shape / 2)
    # The square would overflow here, and 1 / ratio is below the precision.
    far = xp.where(large, size, xp.full_like(size, 1e8 * math.sqrt(df)))
    return xp.where(large, xp.sqrt(df * (xp.log(far) - math.log(df) / 2)), root)


def _log_student_cdf(z: Any, df: float) -> Any:  # noqa: ANN401
    """Return log P(T < z) for finite z and Student-t T, without underflow.

    With ``v = sign(z) sqrt(df/2 log(1 + z**2/df))`` the density is
    ``exp(-v**2)`` times a smooth function of ``v``. A fixed Gauss-Legendre rule
    integrates it, so the same differentiable formula serves every namespace.
    """
    xp = array_namespace(z)
    options = {"dtype": z.dtype}
    if _backend(xp) == "torch":
        options["device"] = z.device
    nodes, weights = (xp.asarray(x, **options) for x in _student_rule(df))
    above = z > 0
    root = _student_root(xp.where(above, z, -z), df, xp)
    tail = xp.log(_student_tail_sum(root, nodes, weights, df, xp)) - root * root
    safe = xp.where(above, tail, -xp.ones_like(tail))
    return xp.where(above, xp.log1p(-xp.exp(safe)), tail)


def _log_student_mass(a: Any, b: Any, center: Any, spread: Any, df: float) -> Any:  # noqa: ANN401
    """Return log P(a < Y < b), computing only two tails per cell."""
    xp = array_namespace(center)
    finite_a, finite_b = xp.isfinite(a), xp.isfinite(b)
    both, either = finite_a & finite_b, finite_a | finite_b
    za = _standardize(xp.where(finite_a, a, center), center, spread, xp)
    zb = _standardize(xp.where(finite_b, b, center), center, spread, xp)
    # Reflect right tails, and intervals on the right, to the left.
    reflected = finite_a & (~finite_b | (za > 0))
    log_high = _log_student_cdf(xp.where(reflected, -za, zb), df)
    low = xp.where(both, xp.where(reflected, -zb, za), xp.zeros_like(za))
    difference = _log_student_cdf(low, df) - log_high
    resolved = both & (difference < 0)
    safe = xp.where(resolved, difference, -xp.ones_like(difference))
    between = xp.where(resolved, log_high + xp.log(-xp.expm1(safe)), -xp.inf)
    mass = xp.where(both, between, xp.where(either, log_high, xp.zeros_like(za)))
    return xp.where(a < b, mass, -xp.inf)


def _log_student_density(value: Any, center: Any, spread: Any, df: float) -> Any:  # noqa: ANN401
    """Return the log-density with the constant and transformation of the tails."""
    xp = array_namespace(center)
    infinite = xp.isinf(value)
    z = _standardize(xp.where(infinite, center, value), center, spread, xp)
    _nodes, weights = _student_rule(df)
    # The weights sum to the density at zero divided by sqrt(df).
    constant = math.log(math.fsum(weights)) + math.log(df) / 2
    root = _student_root(xp.where(z > 0, z, -z), df, xp)
    log_spread = math.log(spread) if isinstance(spread, float) else xp.log(spread)
    density = constant - root * root * ((df + 1) / df) - log_spread
    return xp.where(infinite, -xp.inf, density)


class ObservationModel(Protocol):
    """Expose one statistical target for sampling, scoring and artifact identity.

    A law scored from per-cell data besides ``observed`` and ``mask`` may also
    expose optional (non-Protocol) ``required_cell_data`` and
    ``optional_cell_data`` attributes or properties: mappings from
    ``log_prob`` keyword names to dtype kinds (``"integral"`` or
    ``"real floating"``). ``StatisticalModel`` channels validate and route
    those arrays; laws without the declarations receive none.
    """

    @property
    def reference(self) -> ArtifactReference:
        """Identify family, parameterization, support and censoring semantics."""
        ...

    def log_prob(self, latent: Any, observed: Any, *, mask: Any = None) -> Any:  # noqa: ANN401
        """Return per-cell joint-law factors; True means observed.

        A law for vectors of dependent values, such as ``MultinomialObservation``,
        returns one factor per vector and takes a mask of the same shape.
        """
        ...

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Draw addressed native measurements without changing global RNG state."""
        ...


class BinnedNormalObservation(_Record):
    """Record a Normal measurement as an interval code on a fixed partition.

    With ``K`` finite, strictly increasing cutpoints, codes ``0, ..., K``
    denote ``(-inf, c[0])``, ``[c[0], c[1])``, ..., ``[c[K-1], inf)``.
    Cutpoints use measurement coordinates, whose Normal mean is
    ``offset + slope * latent`` and standard deviation is ``scale``.
    Codes are labels, not interval midpoints or numerical measurements.

    Sampling quantizes the existing native Normal sampler. Scoring returns
    interval probability mass, including both open tails. Invalid codes or
    nonfinite means score as impossible; masked cells contribute zero even
    when missing values are NaN. A common partition applies to every cell.
    Per-cell partitions and correlated errors are outside this law. Native
    differentiation supplies latent scores and negative Hessians with fixed
    scale, cutpoints and affine coefficients; see the curvature qualification.

    Examples:
        >>> import numpy as np
        >>> sensor = BinnedNormalObservation(cutpoints=(-1.0, 1.0))
        >>> np.exp(sensor.log_prob(np.array(0.0), np.arange(3))).round(6)
        array([0.158655, 0.682689, 0.158655])
    """

    cutpoints: Annotated[tuple[_Finite, ...], Field(min_length=1)]
    scale: _Positive = 1.0
    offset: _Finite = 0.0
    slope: _Finite = 1.0

    @model_validator(mode="after")
    def _ordered_cutpoints(self) -> Self:
        if any(a >= b for a, b in itertools.pairwise(self.cutpoints)):
            msg = "Normal bin cutpoints must be strictly increasing"
            raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Identify the partition, boundary convention, affine map and noise."""
        data = {
            "schema_version": 1,
            "family": "normal",
            "dependence": "iid",
            "mask": "true-is-observed",
            "observation": "zero-based-bin-code",
            "intervals": "left-closed-right-open-with-infinite-end-tails",
            "parameters": self.model_dump(mode="json"),
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(
            payload.encode(), kind="binned-normal-observation-v1"
        )

    def log_prob(self, latent: Any, observed: Any, *, mask: Any = None) -> Any:  # noqa: ANN401
        """Score integer-valued bin codes with native tail-stable probabilities.

        Integer and real floating code arrays are accepted; fractional,
        negative, nonfinite and out-of-range codes receive ``-inf``. Masks
        must be native boolean arrays with exactly the broadcast shape.
        Native JAX/Torch derivatives are with respect to the latent input.
        Choose precision that resolves cutpoints, standardized separation and
        log-CDF differences. Very narrow intervals can lose relative accuracy;
        differences that collapse in that precision have zero computed mass.
        """
        xp = array_namespace(latent, observed)
        backend = _backend(xp)
        if not xp.isdtype(latent.dtype, "real floating"):
            msg = "Observation latent values must have real floating dtype"
            raise TypeError(msg)
        if not xp.isdtype(observed.dtype, ("integral", "real floating")):
            msg = "Normal bin codes must have integer or real floating dtype"
            raise TypeError(msg)
        mean, code = xp.broadcast_arrays(self.offset + self.slope * latent, observed)
        selected = xp.ones_like(mean, dtype=xp.bool) if mask is None else mask
        if (
            array_namespace(selected).__name__ != xp.__name__
            or selected.dtype != xp.bool
            or tuple(selected.shape) != tuple(mean.shape)
        ):
            msg = "Observation mask must be native boolean with the broadcast shape"
            raise ValueError(msg)
        valid = xp.isfinite(mean)
        mean = xp.where(selected & valid, mean, xp.zeros_like(mean))
        code = xp.where(selected, code, xp.zeros_like(code))
        valid = (
            valid
            & xp.isfinite(code)
            & (code >= 0)
            & (code <= len(self.cutpoints))
            & (code == xp.floor(code))
        )
        interior = valid & (code > 0) & (code < len(self.cutpoints))
        lower, upper = -xp.ones_like(mean), xp.ones_like(mean)
        for index, (left, right) in enumerate(
            itertools.pairwise(self.cutpoints), start=1
        ):
            lower = xp.where(code == index, xp.full_like(mean, left), lower)
            upper = xp.where(code == index, xp.full_like(mean, right), upper)
        center = xp.where(interior, mean, xp.zeros_like(mean))
        lower = (lower - center) / self.scale
        upper = (upper - center) / self.scale
        # Inactive open tails retain finite dummy endpoints.
        special = _special(backend)
        density = _log_normal_interval(lower, upper, special, xp)
        left_mean = xp.where(code == 0, mean, xp.full_like(mean, self.cutpoints[0]))
        right_mean = xp.where(
            code == len(self.cutpoints),
            mean,
            xp.full_like(mean, self.cutpoints[-1]),
        )
        density = xp.where(
            code == 0,
            special.log_ndtr((self.cutpoints[0] - left_mean) / self.scale),
            density,
        )
        density = xp.where(
            code == len(self.cutpoints),
            special.log_ndtr((right_mean - self.cutpoints[-1]) / self.scale),
            density,
        )
        return xp.where(selected, xp.where(valid, density, -xp.inf), 0.0)

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Quantize addressed native Normal draws, returning latent float dtype.

        A draw exactly on a cutpoint enters the higher bin. Replay, leading
        sample axes and local-generator semantics are those of IIDObservation.
        Nonfinite underlying draws remain NaN, never valid-looking bin codes.
        """
        draws = IIDObservation(
            family="normal", scale=self.scale, offset=self.offset, slope=self.slope
        ).sample(latent, key, sample_shape=sample_shape)
        xp = array_namespace(draws)
        codes = xp.zeros_like(draws)
        for cutpoint in self.cutpoints:
            codes = codes + xp.astype(draws >= cutpoint, draws.dtype)
        return xp.where(xp.isfinite(draws), codes, xp.full_like(draws, xp.nan))


def _native_randomness(latent: Any, key: Any, xp: Any, backend: str) -> Any:  # noqa: ANN401
    """Lower an addressed key, or check a native key or generator, for one library."""
    if backend == "numpy":
        return RandomKey.model_validate(key).numpy_generator()
    if backend == "jax":
        from op_infer.adapters.rng import jax_key  # noqa: PLC0415

        return jax_key(key) if isinstance(key, RandomKey) else key
    from op_infer.adapters.rng import torch_generators  # noqa: PLC0415

    if latent.device.type not in {"cpu", "cuda"}:
        msg = "Observation Torch sampling is qualified only on CPU and CUDA"
        raise ValueError(msg)
    if latent.device.type == "cuda" and latent.dtype not in {xp.float32, xp.float64}:
        msg = "CUDA observation sampling requires float32 or float64"
        raise TypeError(msg)
    generator = (
        torch_generators((key,), device=latent.device)[0]
        if isinstance(key, RandomKey)
        else key
    )
    if getattr(generator, "device", None) != latent.device:
        msg = "Torch observation generator device must match the latent device"
        raise ValueError(msg)
    return generator


def _sample_native(
    law: IIDObservation,
    latent: Any,  # noqa: ANN401
    key: Any,  # noqa: ANN401
    sample_shape: tuple[int, ...],
) -> Any:  # noqa: ANN401
    """Draw from one iid law with an addressed key or a native key or generator."""
    _validate_sample_shape(sample_shape)
    xp = array_namespace(latent)
    backend = _backend(xp)
    if not xp.isdtype(latent.dtype, "real floating"):
        msg = "Observation latent values must have real floating dtype"
        raise TypeError(msg)
    native = _native_randomness(latent, key, xp, backend)
    mean = law.offset + law.slope * latent
    shape = sample_shape + tuple(mean.shape)
    if backend == "numpy":
        result = xp.asarray(
            law._native(mean, backend).rvs(size=shape, random_state=native),  # noqa: SLF001
            dtype=latent.dtype,
        )
    elif backend == "jax":
        result = (
            law._native(mean, backend)  # noqa: SLF001
            .sample(native, sample_shape=sample_shape)
            .astype(latent.dtype)
        )
    else:
        result = law._torch_sample(mean, native, shape)  # noqa: SLF001
    return result


class _Draws:
    """Elementwise draws from one native source."""

    def __init__(self, backend: str, source: Any, like: Any) -> None:  # noqa: ANN401
        self.backend, self.source, self.like = backend, source, like

    def _native_array(self, draws: Any) -> Any:  # noqa: ANN401
        # NumPy returns a Python number for a single draw.
        return array_namespace(self.like).asarray(draws, dtype=self.like.dtype)

    def _jax(self) -> tuple[Any, Any]:
        random = importlib.import_module("jax.random")
        self.source, key = random.split(self.source)
        return random, key

    def normal(self, shape: tuple[int, ...]) -> Any:  # noqa: ANN401
        if self.backend == "numpy":
            draws = self.source.standard_normal(shape)
            return self._native_array(draws)
        if self.backend == "jax":
            random, key = self._jax()
            return random.normal(key, shape, dtype=self.like.dtype)
        return importlib.import_module("torch").randn(
            shape,
            dtype=self.like.dtype,
            device=self.like.device,
            generator=self.source,
        )

    def log_gamma(self, shape: Any) -> Any:  # noqa: ANN401
        """Draw log(Gamma(shape)) where the Gamma draw itself would underflow.

        Gamma(a) is Gamma(a + 1) times a uniform number to the power 1 / a.
        """
        xp = array_namespace(shape)
        return xp.log(self.gamma(shape + 1)) - self.exponential(shape) / shape

    def gamma(self, shape: Any) -> Any:  # noqa: ANN401
        if self.backend == "numpy":
            draws = self.source.standard_gamma(shape)
            return self._native_array(draws)
        if self.backend == "jax":
            random, key = self._jax()
            return random.gamma(key, shape, dtype=self.like.dtype)
        torch = importlib.import_module("torch")
        return torch._standard_gamma(shape, generator=self.source)  # noqa: SLF001 -- native primitive takes a local generator

    def exponential(self, like: Any) -> Any:  # noqa: ANN401
        if self.backend == "numpy":
            draws = self.source.standard_exponential(like.shape)
            return self._native_array(draws)
        if self.backend == "jax":
            random, key = self._jax()
            return random.exponential(key, like.shape, dtype=like.dtype)
        torch = importlib.import_module("torch")
        return torch.empty_like(like).exponential_(generator=self.source)

    def binomial(self, total: Any, probability: Any) -> Any:  # noqa: ANN401
        if self.backend == "numpy":
            draws = self.source.binomial(total.astype("int64"), probability)
            return self._native_array(draws)
        if self.backend == "jax":
            random, key = self._jax()
            # Older JAX releases refuse float32 here when float64 is enabled.
            default = importlib.import_module("jax.dtypes").canonicalize_dtype(float)
            draws = random.binomial(
                key, total.astype(default), probability.astype(default), dtype=default
            )
            return draws.astype(self.like.dtype)
        torch = importlib.import_module("torch")
        return torch.binomial(total, probability, generator=self.source)


class IIDObservation(_Record):
    """Independent measurements on an affine map of one named latent output.

    Normal uses a physical mean and standard deviation; LogNormal uses a
    log-location and log-standard deviation. NB2 has variance mu + mu**2 / k,
    where ``concentration=k``. Beta-binomial uses probability p and concentration
    k, hence alpha=p*k and beta=(1-p)*k. Bernoulli sensitivity/specificity map a
    true probability to the probability of a positive measurement.

    Optional Normal clipping records left/right censoring as probability mass
    at the limit. Missing cells contribute zero and can contain NaNs. Values
    outside support contribute -inf. Families with other censoring or dependence
    require another explicitly qualified ObservationModel.

    Examples:
        >>> import numpy as np
        >>> model = IIDObservation(family="normal", scale=0.5)
        >>> model.log_prob(np.array([0.0]), np.array([0.0])).round(6)
        array([-0.225791])
    """

    family: _Family
    scale: _Positive = 1.0
    concentration: _Positive = 1.0
    trials: Annotated[int, Field(ge=0)] = 1
    sensitivity: _Probability = 1.0
    specificity: _Probability = 1.0
    offset: _Finite = 0.0
    slope: _Finite = 1.0
    lower_limit: _Finite | None = None
    upper_limit: _Finite | None = None

    @model_validator(mode="after")
    def _limits(self) -> Self:
        if (
            self.lower_limit is not None or self.upper_limit is not None
        ) and self.family != "normal":
            msg = "Censoring is qualified only for Normal measurements"
            raise ValueError(msg)
        if (
            self.lower_limit is not None
            and self.upper_limit is not None
            and self.lower_limit >= self.upper_limit
        ):
            msg = "Censoring limits require lower_limit < upper_limit"
            raise ValueError(msg)
        return self

    @property
    def reference(self) -> ArtifactReference:
        """Return stable versioned observation-law identity."""
        data = {
            "schema_version": 1,
            "dependence": "iid",
            "mask": "true-is-observed",
            "parameters": self.model_dump(mode="json"),
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(payload.encode(), kind="iid-observation-v1")

    def log_prob(
        self,
        latent: Any,  # noqa: ANN401
        observed: Any,  # noqa: ANN401
        *,
        mask: Any = None,  # noqa: ANN401
        scale: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Score measurements per cell, retaining graphs and leading batch axes.

        The latent input must be a native floating array. Observed arrays share
        its namespace. Masks must be boolean and match the broadcast result;
        excluded values are replaced before density evaluation, preventing
        missing NaNs from contaminating gradients.

        For Normal measurements, ``scale`` may supply a native, broadcastable
        and traceable standard deviation that overrides the static field, for
        example a sampled measurement-error SD. Selected cells with a
        nonpositive or nonfinite override score as impossible. The reference
        still records the static field; the override is a parameter value.
        """
        xp = array_namespace(latent, observed)
        backend = _backend(xp)
        if not xp.isdtype(latent.dtype, "real floating"):
            msg = "Observation latent values must have real floating dtype"
            raise TypeError(msg)
        mean, value, spread = self._scaled_inputs(latent, observed, scale, xp)
        selected = xp.ones_like(mean, dtype=xp.bool) if mask is None else mask
        if (
            array_namespace(selected).__name__ != xp.__name__
            or selected.dtype != xp.bool
            or tuple(selected.shape) != tuple(mean.shape)
        ):
            msg = "Observation mask must be native boolean with the broadcast shape"
            raise ValueError(msg)
        safe_mean, valid = self._safe_mean(mean, xp)
        spread, valid = _guard_scale(spread, selected, valid, xp)
        placeholder = 1.0 if self.family == "lognormal" else 0.0
        value = xp.where(selected, value, xp.full_like(mean, placeholder))
        law = self._native(safe_mean, backend, spread)
        if backend == "numpy":
            density = (
                law.logpmf(value)
                if self.family
                in {"poisson", "nb2", "binomial", "beta_binomial", "bernoulli"}
                else law.logpdf(value)
            )
        elif self.family == "beta_binomial":
            density = self._beta_binomial_density(safe_mean, value, xp)
        else:
            support = (
                law.support(value) if backend == "jax" else law.support.check(value)
            )
            safe_value = xp.where(support, value, xp.full_like(mean, placeholder))
            density = xp.where(support, law.log_prob(safe_value), -xp.inf)
        if self.family in {"binomial", "bernoulli"}:
            probability = (
                (1 - self.specificity)
                + (self.sensitivity + self.specificity - 1) * mean
                if self.family == "bernoulli"
                else mean
            )
            trials = 1 if self.family == "bernoulli" else self.trials
            density = xp.where(
                probability == 0, xp.where(value == 0, 0.0, -xp.inf), density
            )
            density = xp.where(
                probability == 1, xp.where(value == trials, 0.0, -xp.inf), density
            )
        if self.family in {"poisson", "nb2"}:
            density = xp.where(mean == 0, xp.where(value == 0, 0.0, -xp.inf), density)
        density = xp.where(valid, density, -xp.inf)
        if self.lower_limit is not None or self.upper_limit is not None:
            special = importlib.import_module(
                {
                    "numpy": "scipy.special",
                    "jax": "jax.scipy.special",
                    "torch": "torch.special",
                }[backend]
            )
            if self.lower_limit is not None:
                z = (self.lower_limit - safe_mean) / spread
                density = xp.where(
                    value == self.lower_limit,
                    special.log_ndtr(z),
                    xp.where(value < self.lower_limit, -xp.inf, density),
                )
            if self.upper_limit is not None:
                z = (safe_mean - self.upper_limit) / spread
                density = xp.where(
                    value == self.upper_limit,
                    special.log_ndtr(z),
                    xp.where(value > self.upper_limit, -xp.inf, density),
                )
        density = xp.where(xp.isnan(value), xp.full_like(mean, xp.nan), density)
        return xp.where(selected, density, 0.0)

    def _scaled_inputs(
        self,
        latent: Any,  # noqa: ANN401
        observed: Any,  # noqa: ANN401
        scale: Any,  # noqa: ANN401
        xp: Any,  # noqa: ANN401
    ) -> tuple[Any, Any, Any]:
        mean = self.offset + self.slope * latent
        if scale is None:
            return (*xp.broadcast_arrays(mean, observed), self.scale)
        if self.family != "normal":
            msg = "A traced scale override is qualified only for Normal measurements"
            raise ValueError(msg)
        _require_native_floating(scale, xp, "scale")
        return tuple(xp.broadcast_arrays(mean, observed, scale))

    def _safe_mean(self, mean: Any, xp: Any) -> tuple[Any, Any]:  # noqa: ANN401
        valid = xp.isfinite(mean)
        if self.family in {"poisson", "nb2"}:
            valid = valid & (mean >= 0)
        elif self.family in {"binomial", "bernoulli", "beta_binomial"}:
            valid = valid & (mean >= 0) & (mean <= 1)
            if self.family == "beta_binomial":
                valid = valid & (mean > 0) & (mean < 1)
        safe = xp.where(valid, mean, xp.full_like(mean, 0.5))
        if self.family in {"poisson", "nb2"}:
            safe = xp.where(mean == 0, xp.ones_like(mean), safe)
        return safe, valid

    def _native(self, mean: Any, backend: str, scale: Any = None) -> Any:  # noqa: ANN401, PLR0911, C901
        spread = self.scale if scale is None else scale
        if backend == "numpy":
            stats = importlib.import_module("scipy.stats")
            if self.family == "normal":
                return stats.norm(loc=mean, scale=spread)
            if self.family == "lognormal":
                return stats.lognorm(
                    s=self.scale, scale=importlib.import_module("numpy").exp(mean)
                )
            if self.family == "poisson":
                return stats.poisson(mu=mean)
            if self.family == "nb2":
                return stats.nbinom(
                    n=self.concentration,
                    p=self.concentration / (self.concentration + mean),
                )
            if self.family == "beta_binomial":
                return stats.betabinom(
                    n=self.trials,
                    a=mean * self.concentration,
                    b=(1 - mean) * self.concentration,
                )
            probability = (
                (1 - self.specificity)
                + (self.sensitivity + self.specificity - 1) * mean
                if self.family == "bernoulli"
                else mean
            )
            return stats.binom(
                n=1 if self.family == "bernoulli" else self.trials, p=probability
            )
        distributions = importlib.import_module(
            "numpyro.distributions" if backend == "jax" else "torch.distributions"
        )
        if self.family in {"normal", "lognormal"}:
            return getattr(
                distributions, "Normal" if self.family == "normal" else "LogNormal"
            )(mean, spread, validate_args=False)
        if self.family == "poisson":
            return distributions.Poisson(mean, validate_args=False)
        if self.family == "nb2":
            if backend == "jax":
                return distributions.NegativeBinomial2(
                    mean, self.concentration, validate_args=False
                )
            return distributions.NegativeBinomial(
                self.concentration,
                probs=mean / (mean + self.concentration),
                validate_args=False,
            )
        if self.family == "beta_binomial":
            return (
                distributions.BetaBinomial(
                    mean * self.concentration,
                    (1 - mean) * self.concentration,
                    total_count=self.trials,
                    validate_args=False,
                )
                if backend == "jax"
                else None
            )
        probability = (
            (1 - self.specificity) + (self.sensitivity + self.specificity - 1) * mean
            if self.family == "bernoulli"
            else mean
        )
        return distributions.Binomial(
            total_count=1 if self.family == "bernoulli" else self.trials,
            probs=probability,
            validate_args=False,
        )

    def _beta_binomial_density(self, mean: Any, value: Any, xp: Any) -> Any:  # noqa: ANN401
        backend = _backend(xp)
        special = importlib.import_module(
            "jax.scipy.special" if backend == "jax" else "torch"
        )
        a = mean * self.concentration
        b = (1 - mean) * self.concentration
        valid = (value >= 0) & (value <= self.trials) & (value == xp.floor(value))
        safe = xp.where(valid, value, xp.zeros_like(mean))
        log_gamma = special.gammaln if backend == "jax" else special.lgamma
        n = xp.full_like(mean, float(self.trials))
        density = (
            log_gamma(n + 1)
            - log_gamma(safe + 1)
            - log_gamma(n - safe + 1)
            + log_gamma(safe + a)
            + log_gamma(n - safe + b)
            - log_gamma(n + a + b)
            - log_gamma(a)
            - log_gamma(b)
            + log_gamma(a + b)
        )
        return xp.where(valid, density, -xp.inf)

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Draw native measurements; RandomKey lowering happens outside tracing.

        JAX accepts a native key for jitted/vmapped sampling. Torch accepts a
        local device-matched Generator; RandomKey creates one without seeding
        global state. Scoped Torch CUDA sampling uses float32/64. Returned counts
        use latent float dtype, matching native Torch count distributions.
        """
        result = _sample_native(self, latent, key, sample_shape)
        xp = array_namespace(latent)
        if self.lower_limit is not None:
            result = xp.maximum(result, xp.full_like(result, self.lower_limit))
        if self.upper_limit is not None:
            result = xp.minimum(result, xp.full_like(result, self.upper_limit))
        return result

    def _torch_sample(self, mean: Any, generator: Any, shape: tuple[int, ...]) -> Any:  # noqa: ANN401
        torch = importlib.import_module("torch")
        mean = mean.expand(shape)
        options = {"dtype": mean.dtype, "device": mean.device, "generator": generator}
        if self.family in {"normal", "lognormal"}:
            result = mean + self.scale * torch.randn(shape, **options)
            return torch.exp(result) if self.family == "lognormal" else result
        if self.family == "poisson":
            return torch.poisson(mean, generator=generator)
        if self.family == "nb2":
            concentration = torch.full_like(mean, self.concentration)
            rate = (
                torch._standard_gamma(concentration, generator=generator)  # noqa: SLF001
                * mean
                / self.concentration
            )
            return torch.poisson(rate, generator=generator)
        if self.family == "beta_binomial":
            a = torch._standard_gamma(  # noqa: SLF001
                mean * self.concentration, generator=generator
            )
            b = torch._standard_gamma(  # noqa: SLF001 -- native primitive takes a local generator
                (1 - mean) * self.concentration, generator=generator
            )
            probability = a / (a + b)
        else:
            probability = (
                (1 - self.specificity)
                + (self.sensitivity + self.specificity - 1) * mean
                if self.family == "bernoulli"
                else mean
            )
        return torch.binomial(
            torch.full_like(mean, 1 if self.family == "bernoulli" else self.trials),
            probability,
            generator=generator,
        )


def _check_censoring_inputs(optional: dict[str, Any], xp: Any) -> None:  # noqa: ANN401
    supplied = [
        optional[name] is not None for name in ("status", "lower_limit", "upper_limit")
    ]
    if any(supplied) and not all(supplied):
        msg = (
            "Censoring status, lower_limit and upper_limit must be supplied "
            "together; use infinite or NaN limits in cells that do not use them"
        )
        raise ValueError(msg)
    for name, array in optional.items():
        if array is None:
            continue
        if name != "status":
            _require_native_floating(array, xp, name)
        elif (
            not hasattr(array, "dtype")
            or array_namespace(array).__name__ != xp.__name__
            or not xp.isdtype(array.dtype, "integral")
        ):
            msg = "Censoring status must be a native integer array"
            raise TypeError(msg)


def _check_limit_order(lower: Any, upper: Any, xp: Any) -> None:  # noqa: ANN401
    reversed_limits = xp.any(lower >= upper)
    if _backend(xp) == "jax":
        import jax  # noqa: PLC0415

        try:
            reversed_limits = bool(reversed_limits)
        except jax.errors.ConcretizationTypeError:
            return
    if bool(reversed_limits):
        msg = "Censoring limits require lower_limit < upper_limit in every cell"
        raise ValueError(msg)


def _score_censored(  # noqa: PLR0913
    law: CensoredNormalObservation | CensoredStudentTObservation,
    latent: Any,  # noqa: ANN401
    observed: Any,  # noqa: ANN401
    mask: Any,  # noqa: ANN401
    optional: dict[str, Any],
    *,
    density: Callable[[Any, Any, Any], Any],
    log_mass: Callable[[Any, Any, Any, Any], Any],
) -> Any:  # noqa: ANN401
    """Score exact and censored cells of a symmetric location-scale law.

    ``density`` takes the mean, the value and a traced scale, or None for the static
    one. ``log_mass`` takes both ends of an interval, the mean and the scale. It is
    not evaluated without a status, because every reading is then exact.
    """
    xp = array_namespace(latent, observed)
    if not xp.isdtype(latent.dtype, "real floating"):
        msg = "Observation latent values must have real floating dtype"
        raise TypeError(msg)
    _check_censoring_inputs(optional, xp)
    if not xp.isdtype(observed.dtype, ("integral", "real floating")):
        family = "Normal" if isinstance(law, CensoredNormalObservation) else "Student-t"
        msg = f"{family} observations must have integer or real floating dtype"
        raise TypeError(msg)
    names = [name for name, array in optional.items() if array is not None]
    mean, value, *rest = xp.broadcast_arrays(
        law.offset + law.slope * latent,
        observed,
        *(optional[name] for name in names),
    )
    given = dict(zip(names, rest, strict=True))
    selected = xp.ones_like(mean, dtype=xp.bool) if mask is None else mask
    if (
        array_namespace(selected).__name__ != xp.__name__
        or selected.dtype != xp.bool
        or tuple(selected.shape) != tuple(mean.shape)
    ):
        msg = "Observation mask must be native boolean with the broadcast shape"
        raise ValueError(msg)
    code = given.get("status", xp.zeros_like(mean, dtype=xp.int32))
    lower = given.get("lower_limit", xp.zeros_like(mean))
    upper = given.get("upper_limit", xp.zeros_like(mean))
    spread, valid = _guard_scale(
        given.get("scale", law.scale), selected, xp.isfinite(mean), xp
    )
    center = xp.where(selected & valid, mean, xp.zeros_like(mean))
    exact = selected & (code == 0)
    left, right, interval = code == -1, code == 1, code == 2
    censored = selected & (left | right | interval)
    # Censoring reports the interval (a, b) holding the underlying reading.
    a = xp.where(right, upper, xp.where(interval, lower, -xp.inf))
    b = xp.where(left, lower, xp.where(interval, upper, xp.inf))
    a = xp.where(censored, a, -xp.inf)
    b = xp.where(censored, b, xp.inf)
    missing_limit = xp.isnan(a) | xp.isnan(b)
    mass = (
        log_mass(a, b, center, spread) if "status" in given else xp.zeros_like(center)
    )
    safe_value = xp.where(exact & ~xp.isnan(value), value, center)
    score = density(center, safe_value, spread if "scale" in given else None)
    score = xp.where(exact, score, xp.where(censored, mass, -xp.inf))
    score = xp.where(valid, score, -xp.inf)
    invalid_data = (exact & xp.isnan(value)) | (censored & missing_limit)
    score = xp.where(invalid_data, xp.full_like(score, xp.nan), score)
    return xp.where(selected, score, 0.0)


class CensoredNormalObservation(_Record):
    """Normal measurements with per-cell censoring status and limits.

    Each selected cell is either an exact reading or a censored report with its
    own limits, so samples below assay-, site- or batch-specific limits mix with
    quantified values in one channel. ``status`` codes are ``0`` exact (the
    density at ``observed``), ``-1`` left-censored (``Y < lower_limit``), ``1``
    right-censored (``Y > upper_limit``) and ``2`` interval-censored
    (``lower_limit < Y < upper_limit``). Censoring follows ``status`` only: a
    quantified value equal to a limit stays exact, and ``observed`` is ignored
    in censored cells. The mean is ``offset + slope * latent`` and ``scale``
    is the standard deviation.

    ``IIDObservation`` clipping is the special case of one fixed limit per
    side with censoring identified by equality; ``BinnedNormalObservation``
    scores a fixed shared partition. This law takes per-cell limits instead.

    Score it directly (for example in a NumPyro ``factor``) or through a
    ``StatisticalModel`` channel. The law declares ``required_cell_data`` and
    ``optional_cell_data``; a channel must then receive status and both limits
    for every cell, so a channel never scores censored reports as exact by
    omission.

    Examples:
        >>> import numpy as np
        >>> model = CensoredNormalObservation(scale=0.5)
        >>> model.log_prob(
        ...     np.zeros(3),
        ...     np.array([0.0, np.nan, np.nan]),
        ...     status=np.array([0, -1, 2]),
        ...     lower_limit=np.array([np.nan, 0.0, -0.5]),
        ...     upper_limit=np.array([np.nan, np.nan, 0.5]),
        ... ).round(6)
        array([-0.225791, -0.693147, -0.381715])
    """

    scale: _Positive = 1.0
    offset: _Finite = 0.0
    slope: _Finite = 1.0

    @property
    def required_cell_data(self) -> dict[str, str]:
        """Name the per-cell arrays a channel must supply, with their dtype kinds.

        Direct ``log_prob`` calls may still omit all three (all cells exact);
        ``StatisticalModel`` channels require every one of them.
        """
        return {
            "status": "integral",
            "lower_limit": "real floating",
            "upper_limit": "real floating",
        }

    @property
    def optional_cell_data(self) -> dict[str, str]:
        """Name per-cell arrays a channel may supply: a native, traceable scale."""
        return {"scale": "real floating"}

    @property
    def reference(self) -> ArtifactReference:
        """Identify status codes, per-cell limits, affine map and noise scale."""
        data = {
            "schema_version": 1,
            "family": "normal",
            "dependence": "iid",
            "mask": "true-is-observed",
            "status": {
                "-1": "left-censored-below-lower-limit",
                "0": "exact",
                "1": "right-censored-above-upper-limit",
                "2": "interval-censored-between-limits",
            },
            "limits": "per-cell-call-arrays",
            "scale": "static-unless-call-override",
            "parameters": self.model_dump(mode="json"),
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(
            payload.encode(), kind="censored-normal-observation-v1"
        )

    def log_prob(  # noqa: PLR0913
        self,
        latent: Any,  # noqa: ANN401
        observed: Any,  # noqa: ANN401
        *,
        mask: Any = None,  # noqa: ANN401
        status: Any = None,  # noqa: ANN401
        lower_limit: Any = None,  # noqa: ANN401
        upper_limit: Any = None,  # noqa: ANN401
        scale: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Score exact densities and censored log-probabilities per cell.

        All arrays share the latent namespace and broadcast together; the mask
        must be native boolean with the broadcast shape. ``status`` needs an
        integer dtype; ``status``, ``lower_limit`` and ``upper_limit`` are
        supplied together or not at all (all exact), so a censored code can
        never meet a silently absent limit. Infinite limits are allowed: a
        left-censored cell with ``lower_limit=inf`` contributes zero and one
        with ``lower_limit=-inf`` scores ``-inf``. Empty intervals and unknown codes
        score ``-inf``, as do selected cells with a nonfinite mean or, with a
        ``scale`` override, a nonpositive or nonfinite scale. NaN in an exact
        value or a used limit gives NaN. Masked cells and unused entries
        contribute zero value and zero gradient, even when NaN.

        Tails use native ``log_ndtr``; interval masses use the reflected, stable
        log-difference shared with ``BinnedNormalObservation``. Very narrow
        intervals lose relative accuracy through cancellation (about 1e-8 for a
        width of 1e-9 standard deviations in float64); collapsed ones score
        ``-inf``. ``scale`` may be a native
        traceable array overriding the static field, as for ``IIDObservation``.
        """
        special = _special(_backend(array_namespace(latent, observed)))

        def density(center: Any, value: Any, spread: Any) -> Any:  # noqa: ANN401
            return IIDObservation(family="normal", scale=self.scale).log_prob(
                center, value, scale=spread
            )

        return _score_censored(
            self,
            latent,
            observed,
            mask,
            {
                "status": status,
                "lower_limit": lower_limit,
                "upper_limit": upper_limit,
                "scale": scale,
            },
            density=density,
            log_mass=functools.partial(_log_normal_mass, special=special),
        )

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Draw uncensored native Normal readings; apply ``censor`` for reports.

        Replay, leading sample axes and local-generator semantics are those of
        ``IIDObservation``.
        """
        return IIDObservation(
            family="normal", scale=self.scale, offset=self.offset, slope=self.slope
        ).sample(latent, key, sample_shape=sample_shape)

    @staticmethod
    def censor(
        readings: Any,  # noqa: ANN401
        *,
        lower_limit: Any = None,  # noqa: ANN401
        upper_limit: Any = None,  # noqa: ANN401
    ) -> tuple[Any, Any]:
        """Report continuous readings against per-cell limits with explicit status.

        Readings below ``lower_limit`` become ``(lower_limit, -1)``, readings
        above ``upper_limit`` become ``(upper_limit, 1)`` and all others stay
        exact with status ``0``. Limits broadcast with the readings; where both
        apply, ``lower_limit < upper_limit`` is required and checked whenever
        the limits are concrete (not under a JAX trace). Status is ``int32``.
        Interval codes describe reporting rules and are supplied by the caller.
        """
        xp = array_namespace(readings)
        arrays = [array for array in (lower_limit, upper_limit) if array is not None]
        for array in arrays:
            _require_native_floating(array, xp, "limit")
        values, *_ = xp.broadcast_arrays(readings, *arrays)
        status = xp.zeros_like(values, dtype=xp.int32)
        if lower_limit is not None:
            lower = xp.broadcast_to(lower_limit, values.shape)
            below = values < lower
            values = xp.where(below, lower, values)
            status = xp.where(below, -xp.ones_like(status), status)
        if upper_limit is not None:
            upper = xp.broadcast_to(upper_limit, values.shape)
            if lower_limit is not None:
                _check_limit_order(lower, upper, xp)
            above = values > upper
            values = xp.where(above, upper, values)
            status = xp.where(above, xp.ones_like(status), status)
        return values, status


class CensoredStudentTObservation(_Record):
    """Student-t measurements with per-cell censoring status and limits.

    Use this law for continuous readings with outliers: its tails are heavier than
    those of ``CensoredNormalObservation``, which has the same status codes, limits,
    cell data and mask. The location is ``offset + slope * latent``. ``scale`` is
    not the standard deviation, which is ``scale * sqrt(df / (df - 2))`` for
    ``df > 2`` and infinite otherwise. ``df`` is fixed between 0.1 and 1e6; above
    that, use the Normal law.

    Examples:
        >>> import numpy as np
        >>> model = CensoredStudentTObservation(df=4.0, scale=0.5)
        >>> model.log_prob(
        ...     np.zeros(3),
        ...     np.array([0.0, np.nan, np.nan]),
        ...     status=np.array([0, -1, 2]),
        ...     lower_limit=np.array([np.nan, 0.0, -0.5]),
        ...     upper_limit=np.array([np.nan, np.nan, 0.5]),
        ... ).round(6)
        array([-0.287682, -0.693147, -0.468247])
    """

    df: Annotated[float, Field(ge=0.1, le=1e6, allow_inf_nan=False)]
    scale: _Positive = 1.0
    offset: _Finite = 0.0
    slope: _Finite = 1.0

    @property
    def required_cell_data(self) -> dict[str, str]:
        """Name the per-cell arrays a channel must supply, with their dtype kinds."""
        return CensoredNormalObservation().required_cell_data

    @property
    def optional_cell_data(self) -> dict[str, str]:
        """Name per-cell arrays a channel may supply: a native, traceable scale."""
        return CensoredNormalObservation().optional_cell_data

    @property
    def reference(self) -> ArtifactReference:
        """Identify status codes, per-cell limits, affine map, scale and df."""
        data = {
            "schema_version": 1,
            "family": "student-t",
            "dependence": "iid",
            "mask": "true-is-observed",
            "status": {
                "-1": "left-censored-below-lower-limit",
                "0": "exact",
                "1": "right-censored-above-upper-limit",
                "2": "interval-censored-between-limits",
            },
            "limits": "per-cell-call-arrays",
            "scale": "static-unless-call-override; not-standard-deviation",
            "parameters": self.model_dump(mode="json"),
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(
            payload.encode(), kind="censored-student-t-observation-v1"
        )

    def log_prob(  # noqa: PLR0913
        self,
        latent: Any,  # noqa: ANN401
        observed: Any,  # noqa: ANN401
        *,
        mask: Any = None,  # noqa: ANN401
        status: Any = None,  # noqa: ANN401
        lower_limit: Any = None,  # noqa: ANN401
        upper_limit: Any = None,  # noqa: ANN401
        scale: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Score exact densities and censored log-probabilities per cell.

        Inputs and special cases are those of ``CensoredNormalObservation.log_prob``.
        The density and the tails use one formula with a fixed 48-point quadrature
        for NumPy, JAX and Torch. In float64 the error of a log tail is at most
        1e-11 or a few rounding errors of its value. Log-probabilities stay finite
        where the probability itself is too small for the dtype. Very narrow
        intervals lose relative accuracy through cancellation. A finite reading or
        limit whose standardized value overflows is scored at the largest number.
        """

        def density(center: Any, value: Any, spread: Any) -> Any:  # noqa: ANN401
            spread = self.scale if spread is None else spread
            return _log_student_density(value, center, spread, self.df)

        return _score_censored(
            self,
            latent,
            observed,
            mask,
            {
                "status": status,
                "lower_limit": lower_limit,
                "upper_limit": upper_limit,
                "scale": scale,
            },
            density=density,
            log_mass=functools.partial(_log_student_mass, df=self.df),
        )

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Draw uncensored native readings; apply ``censor`` for reports.

        Replay, leading sample axes and local-generator semantics are those of
        ``IIDObservation``.
        """
        _validate_sample_shape(sample_shape)
        xp = array_namespace(latent)
        backend = _backend(xp)
        if not xp.isdtype(latent.dtype, "real floating"):
            msg = "Observation latent values must have real floating dtype"
            raise TypeError(msg)
        draw = _Draws(backend, _native_randomness(latent, key, xp, backend), latent)
        shape = (*sample_shape, *latent.shape)
        half = xp.broadcast_to(xp.full_like(latent, self.df / 2), shape)
        # The Gamma draw underflows in float32 for few degrees of freedom.
        widen = xp.exp((math.log(self.df / 2) - draw.log_gamma(half)) / 2)
        noise = self.scale * draw.normal(shape) * widen
        return self.offset + self.slope * latent + noise

    @staticmethod
    def censor(
        readings: Any,  # noqa: ANN401
        *,
        lower_limit: Any = None,  # noqa: ANN401
        upper_limit: Any = None,  # noqa: ANN401
    ) -> tuple[Any, Any]:
        """Report readings as ``CensoredNormalObservation.censor`` does."""
        return CensoredNormalObservation.censor(
            readings, lower_limit=lower_limit, upper_limit=upper_limit
        )


# Coefficients of 1/x, 1/x**3, ... in Stirling's series for log-gamma.
_STIRLING = (1 / 12, -1 / 360, 1 / 1260, -1 / 1680, 1 / 1188, -691 / 360360, 1 / 156)
_STIRLING_SHIFT = 8
# The largest range of whole numbers that float64 represents without gaps.
_LARGEST_TOTAL = 2**53


def _stirling_remainder(x: Any) -> Any:  # noqa: ANN401
    inverse = 1 / x
    total = 0.0
    for coefficient in reversed(_STIRLING):
        total = total * inverse * inverse + coefficient
    return total * inverse


def _log_overdispersion(log_a: Any, count: Any, xp: Any) -> Any:  # noqa: ANN401
    """Return the sum of log(1 + i / a) for i from 0 to count - 1.

    This is log(gamma(a + count) / gamma(a)) - count * log(a). Differences of
    log-gamma values lose all digits for large ``a``; here the terms vanish instead.
    The term i = 1 is split off to keep small ``a`` exact, and the rest uses
    Stirling's series after eight steps of the gamma recurrence.
    """
    rest = xp.where(count > 1, count - 1, xp.zeros_like(count))
    base = 1 + xp.exp(log_a)
    shifted = base + _STIRLING_SHIFT
    total = (
        rest * xp.logaddexp(xp.zeros_like(log_a), -log_a)
        + (shifted - 0.5) * xp.log1p(rest / shifted)
        - rest
        + rest * xp.log1p((_STIRLING_SHIFT + rest) / base)
        + _stirling_remainder(shifted + rest)
        - _stirling_remainder(shifted)
    )
    for step in range(_STIRLING_SHIFT):
        total = total - xp.log1p(rest / (base + step))
    return total


def _log_shares(latent: Any, xp: Any) -> tuple[Any, Any, Any]:  # noqa: ANN401
    """Normalize logits on the last axis; minus infinity is a probability of zero.

    Returns log-probabilities with a finite placeholder for zero, the positive
    categories, and the vectors that define a probability distribution.
    """
    possible = latent != -xp.inf
    finite = xp.isfinite(latent)
    valid = xp.all(finite | ~possible, axis=-1) & xp.any(possible, axis=-1)
    # Placeholders keep gradients of excluded values at exactly zero.
    positive = (possible & finite) | ~valid[..., None]
    safe = xp.where(possible & valid[..., None], latent, xp.zeros_like(latent))
    lowest = xp.full_like(latent, -xp.inf)
    largest = xp.max(xp.where(positive, safe, lowest), axis=-1, keepdims=True)
    centered = xp.where(positive, safe - largest, xp.zeros_like(latent))
    weight = xp.where(positive, xp.exp(centered), xp.zeros_like(latent))
    shares = centered - xp.log(xp.sum(weight, axis=-1, keepdims=True))
    return xp.where(positive, shares, xp.zeros_like(latent)), positive, valid


class MultinomialObservation(_Record):
    """Counts of several categories that share one total.

    The last axis of the latent value and of the counts holds the categories. The
    latent value holds log-probabilities or any logits, which are normalized over
    that axis; minus infinity is a probability of zero. ``log_prob`` returns one
    factor for each vector of counts, so its result has no category axis. A mask has
    the shape of that result and covers whole vectors.

    With ``concentration`` the law is Dirichlet-multinomial: the variance of each
    count is that of the multinomial law times ``(total + k) / (1 + k)``. With
    ``trials`` every vector must have this total. Without it, the law is conditional
    on the total of each vector, and ``sample`` needs ``totals``.

    Examples:
        >>> import numpy as np
        >>> model = MultinomialObservation(trials=4)
        >>> latent = np.log(np.array([0.5, 0.25, 0.25]))
        >>> model.log_prob(latent, np.array([2, 1, 1])).round(6)
        np.float64(-1.673976)
    """

    trials: Annotated[int, Field(ge=0, le=_LARGEST_TOTAL)] | None = None
    concentration: (
        Annotated[float, Field(ge=1e-6, le=1e12, allow_inf_nan=False)] | None
    ) = None

    @property
    def reference(self) -> ArtifactReference:
        """Identify the category axis, mask, total and overdispersion."""
        data = {
            "schema_version": 1,
            "family": "multinomial"
            if self.concentration is None
            else "dirichlet-multinomial",
            "category_axis": "last; one-factor-per-vector",
            "latent": "logits; normalized-over-category-axis",
            "mask": "true-is-observed; whole-vector",
            "total": "conditional-on-observed" if self.trials is None else "fixed",
            "parameters": self.model_dump(mode="json"),
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(
            payload.encode(), kind="multinomial-observation-v1"
        )

    @staticmethod
    def _check_latent(latent: Any, xp: Any) -> None:  # noqa: ANN401
        if not xp.isdtype(latent.dtype, "real floating"):
            msg = "Observation latent values must have real floating dtype"
            raise TypeError(msg)
        if latent.ndim < 1 or latent.shape[-1] < 2:
            msg = "Multinomial latent arrays need a last axis of two or more categories"
            raise ValueError(msg)

    def log_prob(
        self,
        latent: Any,  # noqa: ANN401
        observed: Any,  # noqa: ANN401
        *,
        mask: Any = None,  # noqa: ANN401
        concentration: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Score each vector of counts, including the multinomial coefficient.

        Leading axes broadcast; the category axes must have equal length. Negative
        or fractional counts, a total other than ``trials``, a positive count with
        probability zero, and a latent vector that contains NaN or plus infinity or
        is minus infinity everywhere score ``-inf``. A vector of zeros scores 0. NaN
        in a selected vector of counts gives NaN: a vector with some categories
        missing is not supported, and must be masked as a whole.

        ``concentration`` may supply a native, traceable array that overrides the
        static field, for example a sampled overdispersion. It broadcasts with the
        result and needs a law with a static concentration. Nonpositive or nonfinite
        values score ``-inf``.

        Large terms cancel, so the absolute error grows with the total: to about
        1e-5 times the total in float32 and 1e-14 times in float64. With a
        concentration, the error of gradients grows too, but it is much smaller. Use
        float64 for totals of more than a few thousand.
        """
        xp = array_namespace(latent, observed)
        self._check_latent(latent, xp)
        if not xp.isdtype(observed.dtype, ("integral", "real floating")):
            msg = "Multinomial counts must have integer or real floating dtype"
            raise TypeError(msg)
        if observed.ndim < 1 or observed.shape[-1] != latent.shape[-1]:
            msg = "Latent values and counts must have equally many categories"
            raise ValueError(msg)
        logits, counts = xp.broadcast_arrays(latent, observed)
        spread = self._spread(concentration, logits, xp)
        shape = tuple(logits.shape[:-1] if spread is None else spread.shape)
        logits = xp.broadcast_to(logits, (*shape, logits.shape[-1]))
        counts = xp.broadcast_to(counts, logits.shape)
        selected = xp.ones(shape, dtype=xp.bool) if mask is None else mask
        if (
            array_namespace(selected).__name__ != xp.__name__
            or selected.dtype != xp.bool
            or tuple(selected.shape) != shape
        ):
            msg = (
                "Multinomial mask must be native boolean with one value per vector "
                "of counts"
            )
            raise ValueError(msg)
        if mask is None:
            selected = xp.ones_like(logits[..., 0], dtype=xp.bool)
        cells = selected[..., None]
        counts = xp.where(cells, counts, xp.zeros_like(counts))
        logits = xp.where(cells, logits, xp.zeros_like(logits))
        missing = xp.any(xp.isnan(counts), axis=-1)
        allowed = (counts >= 0) & xp.isfinite(counts) & (counts == xp.floor(counts))
        value = xp.astype(
            xp.where(allowed, counts, xp.zeros_like(counts)), latent.dtype
        )
        shares, positive, valid = _log_shares(logits, xp)
        valid = valid & xp.all(allowed & (positive | (value == 0)), axis=-1)
        total = xp.sum(value, axis=-1)
        if self.trials is not None:
            valid = valid & (total == float(self.trials))
        gammaln = _special(_backend(xp)).gammaln
        density = gammaln(total + 1) + xp.sum(
            value * shares - gammaln(value + 1), axis=-1
        )
        if spread is not None:
            spread, valid = _guard_scale(spread, selected, valid, xp)
            log_spread = xp.log(spread)
            density = (
                density
                + xp.sum(
                    _log_overdispersion(shares + log_spread[..., None], value, xp),
                    axis=-1,
                )
                - _log_overdispersion(log_spread, total, xp)
            )
        density = xp.where(valid, density, -xp.inf)
        density = xp.where(missing, xp.full_like(density, xp.nan), density)
        return xp.where(selected, density, 0.0)

    def _spread(self, override: Any, logits: Any, xp: Any) -> Any:  # noqa: ANN401
        """Return the concentration per vector, or None for the multinomial law."""
        if self.concentration is None:
            if override is not None:
                msg = "A concentration override needs a law with a concentration"
                raise ValueError(msg)
            return None
        per_vector = logits[..., 0]
        if override is None:
            return xp.full_like(per_vector, self.concentration)
        _require_native_floating(override, xp, "concentration")
        return xp.broadcast_arrays(per_vector, override)[1]

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
        totals: Any = None,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Draw vectors of counts in the latent float dtype.

        ``totals`` is a native integer or floating array with the total of each
        vector, for a law without ``trials``. It broadcasts to the leading axes of
        the latent value. Each vector is a sequence of conditional binomial draws;
        overdispersed shares come from Gamma draws on the log scale, which do not
        underflow for a small concentration. Vectors without a valid distribution or
        with a total that is not a whole number from 0 to 2**53 are NaN. Replay, leading
        sample axes and local-generator semantics are those of ``IIDObservation``.
        """
        _validate_sample_shape(sample_shape)
        xp = array_namespace(latent)
        backend = _backend(xp)
        self._check_latent(latent, xp)
        if (self.trials is None) == (totals is None):
            msg = "Multinomial sampling needs totals or a law with trials, not both"
            raise ValueError(msg)
        randomness = _native_randomness(latent, key, xp, backend)
        shape = (*sample_shape, *latent.shape)
        shares, positive, valid = _log_shares(latent, xp)
        if totals is None:
            total = xp.full_like(shares[..., 0], float(self.trials or 0))
        else:
            if (
                not hasattr(totals, "dtype")
                or array_namespace(totals).__name__ != xp.__name__
                or not xp.isdtype(totals.dtype, ("integral", "real floating"))
            ):
                msg = "Multinomial totals must be a native integer or floating array"
                raise TypeError(msg)
            total = xp.broadcast_to(totals, latent.shape[:-1])
            total = xp.astype(total, latent.dtype)
            whole = (total >= 0) & (total <= float(_LARGEST_TOTAL))
            whole = whole & (total == xp.floor(total))
            valid = valid & whole
            total = xp.where(whole, total, xp.zeros_like(total))
        draw = _Draws(backend, randomness, latent)
        if self.concentration is not None:
            shares = xp.broadcast_to(shares, shape)
            alpha = self.concentration * xp.exp(shares)
            drawn = positive & (alpha > 0)
            noise = draw.log_gamma(xp.where(drawn, alpha, xp.ones_like(alpha)))
            shares, positive, _ = _log_shares(xp.where(drawn, noise, -xp.inf), xp)
        weight = xp.where(positive, xp.exp(shares), xp.zeros_like(shares))
        weight = xp.broadcast_to(weight, shape)
        remaining = xp.broadcast_to(total, shape[:-1])
        later = [weight[..., -1]]
        for index in range(latent.shape[-1] - 2, -1, -1):
            later.append(later[-1] + weight[..., index])
        counts = []
        for index, rest in enumerate(reversed(later[1:])):
            safe = xp.where(rest > 0, rest, xp.ones_like(rest))
            count = draw.binomial(remaining, weight[..., index] / safe)
            counts.append(count)
            remaining = remaining - count
        result = xp.stack([*counts, remaining], axis=-1)
        return xp.where(valid[..., None], result, xp.nan)


class AR1NormalObservation(_Record):
    """Stationary Normal residuals on a fixed equally spaced last-axis time grid.

    ``scale`` is marginal SD; innovation SD is scale*sqrt(1-rho²). The mean is
    offset+slope*latent. Missing cells are marginalized across their original
    index gaps, never conditioned to zero or removed from the time grid. The
    missingness process itself is not modeled. Correlation is a fixed setting.

    ``log_prob`` returns conditional factors at observed cells and zero at
    missing cells. Only their time-axis sum is the joint marginal log density;
    the factors are not independent per-time scores for unit-level LOO. Censoring
    and correlated count/log-normal laws are outside this declaration.
    """

    rho: Annotated[float, Field(gt=-1, lt=1, allow_inf_nan=False)]
    scale: _Positive = 1.0
    offset: _Finite = 0.0
    slope: _Finite = 1.0

    @property
    def reference(self) -> ArtifactReference:
        """Identify stationary covariance, fixed time grid, affine map and mask law."""
        data = {
            "schema_version": 1,
            "family": "normal",
            "dependence": "stationary-ar1",
            "scale": "marginal-standard-deviation",
            "time_axis": "last; unit-grid-step",
            "mask": "true-is-observed; marginalize-values; missingness-unmodeled",
            "parameters": self.model_dump(mode="json"),
        }
        return ArtifactReference.from_bytes(
            json.dumps(data, sort_keys=True, allow_nan=False).encode(),
            kind="ar1-normal-observation-v1",
        )

    @staticmethod
    def _namespace(latent: Any) -> Any:  # noqa: ANN401 -- native namespace boundary
        xp = array_namespace(latent)
        if latent.dtype not in (xp.float32, xp.float64):
            msg = "AR1 observations require float32 or float64 latent arrays"
            raise TypeError(msg)
        if latent.ndim < 1 or latent.shape[-1] < 1:
            msg = "AR1 latent arrays require a nonempty final time axis"
            raise ValueError(msg)
        return xp

    @staticmethod
    def _density(mean: Any, scale: Any, value: Any, backend: str) -> Any:  # noqa: ANN401 -- native kernel boundary
        if backend == "numpy":
            return importlib.import_module("scipy.stats").norm.logpdf(
                value, loc=mean, scale=scale
            )
        module = "numpyro.distributions" if backend == "jax" else "torch.distributions"
        return (
            importlib.import_module(module)
            .Normal(mean, scale, validate_args=False)
            .log_prob(value)
        )

    def log_prob(self, latent: Any, observed: Any, *, mask: Any = None) -> Any:  # noqa: ANN401
        """Score exact Gaussian marginal factors across arbitrary fixed missing gaps.

        Leading batches may broadcast, but the latent's time axis cannot expand.
        The mask must be native boolean with the full broadcast shape. Selected
        nonfinite observations/means score as impossible; masked NaNs are ignored.
        Native derivatives concern the latent mean, with rho/scale fixed. Choose
        precision that resolves the configured covariance; no flooring is applied.
        """
        self._namespace(latent)
        xp = array_namespace(latent, observed)
        backend = _backend(xp)
        if not xp.isdtype(observed.dtype, ("integral", "real floating")):
            msg = "AR1 observations must be integer or real floating arrays"
            raise TypeError(msg)
        mean, values = xp.broadcast_arrays(self.offset + self.slope * latent, observed)
        if mean.shape[-1] != latent.shape[-1]:
            msg = "Broadcasting cannot expand the declared AR1 time axis"
            raise ValueError(msg)
        selected = xp.ones_like(mean, dtype=xp.bool) if mask is None else mask
        if (
            array_namespace(selected).__name__ != xp.__name__
            or selected.dtype != xp.bool
            or tuple(selected.shape) != tuple(mean.shape)
        ):
            msg = "AR1 mask must be native boolean with the broadcast shape"
            raise ValueError(msg)
        if self.rho == 0:
            return IIDObservation(
                family="normal", scale=self.scale, offset=self.offset, slope=self.slope
            ).log_prob(latent, observed, mask=mask)
        valid = xp.isfinite(mean) & xp.isfinite(values)
        residual = xp.where(
            selected & xp.isfinite(values), values, xp.zeros_like(mean)
        ) - xp.where(selected & xp.isfinite(mean), mean, xp.zeros_like(mean))
        previous = xp.zeros_like(mean[..., 0])
        last = xp.zeros_like(previous, dtype=xp.int32)
        has_previous = xp.zeros_like(previous, dtype=xp.bool)
        terms = []
        log_abs_rho = math.log(abs(self.rho))
        for index in range(mean.shape[-1]):
            gap = xp.where(has_previous, index - last, xp.ones_like(last))
            exponent = xp.astype(gap, mean.dtype) * log_abs_rho
            decay = xp.exp(exponent)
            if self.rho < 0:
                decay = decay * xp.where(
                    gap % 2 == 0, xp.ones_like(previous), -xp.ones_like(previous)
                )
            center = xp.where(has_previous, decay * previous, xp.zeros_like(previous))
            spread = xp.where(
                has_previous,
                self.scale * xp.sqrt(-xp.expm1(2 * exponent)),
                xp.full_like(previous, self.scale),
            )
            density = self._density(center, spread, residual[..., index], backend)
            active = selected[..., index]
            terms.append(
                xp.where(
                    active,
                    xp.where(valid[..., index], density, -xp.inf),
                    xp.zeros_like(previous),
                )
            )
            previous = xp.where(active, residual[..., index], previous)
            last = xp.where(active, xp.full_like(last, index), last)
            has_previous = has_previous | active
        return xp.stack(terms, axis=-1)

    def sample(
        self,
        latent: Any,  # noqa: ANN401
        key: Any,  # noqa: ANN401
        *,
        sample_shape: tuple[int, ...] = (),
    ) -> Any:  # noqa: ANN401
        """Compose native independent Normal draws with the exact stationary AR1 map.

        This delegates random generation to the existing native Normal law and
        its addressed RNG policy. All positions are generated before missingness;
        apply a separately declared mask afterwards. No inference sampler is added.
        """
        xp = self._namespace(latent)
        if self.rho == 0:
            return IIDObservation(
                family="normal", scale=self.scale, offset=self.offset, slope=self.slope
            ).sample(latent, key, sample_shape=sample_shape)
        noise = IIDObservation(family="normal").sample(
            xp.zeros_like(latent), key, sample_shape=sample_shape
        )
        innovation = self.scale * math.sqrt(-math.expm1(2 * math.log(abs(self.rho))))
        state = self.scale * noise[..., 0]
        values = [state]
        for index in range(1, latent.shape[-1]):
            state = self.rho * state + innovation * noise[..., index]
            values.append(state)
        return self.offset + self.slope * latent + xp.stack(values, axis=-1)
