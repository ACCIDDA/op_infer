"""Thin optional NumPyro NUTS adapter for native posterior fitting.

Run native NUTS and preserve
grouped samples and per-fit diagnostics. No sampler or adequacy gate is
implemented here. SVI and predictive/report adapters remain planned.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from op_infer.adapters.rng import jax_key
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    Posterior,
    Provenance,
    SampledVariable,
)
from op_infer.rng import RandomKey  # noqa: TC001 -- Pydantic resolves the field type

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

    from jax import Array
    from numpy.typing import NDArray
    from numpyro.infer import MCMC

__all__ = [
    "InitialValue",
    "MedianInitialization",
    "NutsResult",
    "NutsSettings",
    "ParameterDiagnostics",
    "SiteLayout",
    "UniformInitialization",
    "ValueInitialization",
    "WarmupRecord",
    "fit_nuts",
    "numpyro_backend_versions",
]

type _Name = Annotated[str, StringConstraints(pattern=r"\A[A-Za-z_][A-Za-z0-9_]*\z")]

_EXTRA_FIELDS = ("accept_prob", "diverging", "num_steps", "potential_energy", "energy")

type _Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Record(BaseModel):
    """Validate immutable settings before expensive native execution."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, revalidate_instances="always"
    )


class SiteLayout(_Record):
    """Declare one complete native output layout.

    Attributes:
        name: Portable native NumPyro site name; no implicit renaming or filtering.
        dims: Event dimensions only, in native array order.
    """

    name: _Name
    dims: tuple[_Name, ...] = ()


class UniformInitialization(_Record):
    """Start each chain at an independent uniform draw in unconstrained space.

    Wraps NumPyro ``init_to_uniform``; the default reproduces the fixed policy
    recorded before initialization became selectable.

    Attributes:
        kind: Discriminator recorded in the settings payload.
        radius: Half-width of the unconstrained uniform interval around zero.
    """

    kind: Literal["uniform"] = "uniform"
    radius: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 2.0


class MedianInitialization(_Record):
    """Start each chain at the prior median estimated from prior draws.

    Wraps NumPyro ``init_to_median``; the draws use each chain's fitting key.

    Attributes:
        kind: Discriminator recorded in the settings payload.
        num_samples: Prior draws per site used for the median estimate.
    """

    kind: Literal["median"] = "median"
    num_samples: Annotated[int, Field(ge=1)] = 15


class InitialValue(_Record):
    """Declare one latent site's constrained starting value.

    Attributes:
        name: Declared native latent sample site.
        value: A scalar for a site without event dimensions; otherwise a flat
            row-major tuple whose length is the product of its coordinate sizes.
    """

    name: _Name
    value: _Finite | tuple[_Finite, ...]


class ValueInitialization(_Record):
    """Start every chain at the same declared constrained values.

    Wraps NumPyro ``init_to_value``. Values must cover every latent sample site
    exactly; no site falls back to a random strategy. Identical starts weaken
    between-chain diagnostics for multimodal targets.

    Attributes:
        kind: Discriminator recorded in the settings payload.
        values: One value per latent sample site, with unique names.
    """

    kind: Literal["value"] = "value"
    values: tuple[InitialValue, ...]

    @model_validator(mode="after")
    def _unique_sites(self) -> Self:
        names = [item.name for item in self.values]
        if not names or len(set(names)) != len(names):
            msg = "Declare nonempty unique initial value sites"
            raise ValueError(msg)
        return self


def _native_strategy(
    initialization: UniformInitialization | MedianInitialization | ValueInitialization,
) -> str:
    """Name the resolved native strategy recorded in the manifest."""
    if isinstance(initialization, UniformInitialization):
        return f"init_to_uniform(radius={initialization.radius!r})"
    if isinstance(initialization, MedianInitialization):
        return f"init_to_median(num_samples={initialization.num_samples})"
    return "init_to_value(values=settings.initialization.values)"


type _Initialization = Annotated[
    UniformInitialization | MedianInitialization | ValueInitialization,
    Field(discriminator="kind"),
]

# Optional fields are omitted from the manifest at these defaults, so settings
# digests recorded before the fields existed remain valid.
_OPTIONAL_DEFAULTS: dict[str, object] = {
    "collect_warmup": False,
    "chain_method": "sequential",
    "initialization": UniformInitialization(),
    "jit_model_args": False,
    "thinning": 1,
    "retain_sites": None,
    "batch_size": None,
}


class NutsSettings(_Record):
    """Declare a CPU run and its estimator-settings identity.

    Native defaults are tied to recorded versions. Chain execution,
    initialization and compiled model arguments are part of the identity.

    Attributes:
        schema_version: Adapter format; unknown versions are refused.
        key: Explicit fitting stream address.
        sites: Every native returned sample/deterministic site, with event dimensions.
        coordinates: Ordered event labels; chain/draw labels are generated separately.
        num_warmup: Adaptation iterations per chain, excluded from returned samples.
        num_samples: Post-warmup transitions per chain. With ``thinning`` ``k``,
            every ``k``-th transition is retained, ``num_samples // k`` draws per
            chain; ``num_samples`` must be a multiple of ``k``.
        num_chains: CPU chains; a single chain has unavailable R-hat.
        target_accept_prob: Native target acceptance probability.
        max_tree_depth: Native NUTS tree-depth limit.
        dense_mass: Native full versus diagonal mass adaptation.
        enable_x64: Required JAX precision setting, checked without changing globals.
        collect_warmup: Retain separate warmup statistics and synchronized phase times.
        chain_method: Native chain execution. ``"parallel"`` requires at least
            ``num_chains`` local devices configured by the caller before JAX starts.
        initialization: Native initialization strategy; uniform radius 2 by default.
        jit_model_args: Trace model inputs as arguments rather than constants, so
            same-shape data can reuse a compiled program. Not effective natively for
            parallel chains, so that combination is refused.
        thinning: Native NumPyro thinning; one keeps every post-warmup transition.
            Thinned-out transitions, including their divergences, are not retained.
        retain_sites: Declared sites to retain, in declaration order; ``None``
            retains every declared site. The others are removed natively from each
            collected transition, so their draws are never materialized. Every
            native site must still be declared.
        batch_size: Collect post-warmup transitions in batches of this size,
            continuing the native ``post_warmup_state``, so native collection
            buffers scale with the batch rather than ``num_samples``. A multiple
            of ``thinning``; a final shorter batch takes the remainder. ``None``
            collects all transitions in one native run.

    Examples:
        >>> config = NutsSettings(
        ...     key=RandomKey(seed=2026, stream="fit"),
        ...     sites=(SiteLayout(name="theta"),),
        ... )
        >>> config.reference.kind
        'numpyro-nuts-settings-v1'
    """

    schema_version: Literal[1] = 1
    key: RandomKey
    sites: tuple[SiteLayout, ...]
    coordinates: tuple[Coordinate, ...] = ()
    num_warmup: Annotated[int, Field(ge=1)] = 500
    num_samples: Annotated[int, Field(ge=4)] = 500
    num_chains: Annotated[int, Field(ge=1)] = 2
    target_accept_prob: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.8
    max_tree_depth: Annotated[int, Field(ge=1)] = 10
    dense_mass: bool = False
    enable_x64: bool = False
    collect_warmup: bool = False
    chain_method: Literal["sequential", "parallel", "vectorized"] = "sequential"
    initialization: _Initialization = UniformInitialization()
    jit_model_args: bool = False
    thinning: Annotated[int, Field(ge=1)] = 1
    retain_sites: tuple[_Name, ...] | None = None
    batch_size: Annotated[int, Field(ge=1)] | None = None

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_version(cls, value: object) -> object:
        if type(value) is not int:
            msg = "schema_version must be an integer"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _complete_layout(self) -> Self:
        names = [site.name for site in self.sites]
        coords = [coordinate.name for coordinate in self.coordinates]
        used = {dim for site in self.sites for dim in site.dims}
        if not names or len(set(names)) != len(names):
            msg = "Declare nonempty unique native sample sites"
            raise ValueError(msg)
        if (
            len(set(coords)) != len(coords)
            or set(coords) & {"chain", "draw", "seed", *_EXTRA_FIELDS}
            or set(names) & {*coords, "chain", "draw"}
            or used != set(coords)
            or any(len(set(site.dims)) != len(site.dims) for site in self.sites)
        ):
            msg = "Event coordinates must be unique, fully used and distinct from sites"
            raise ValueError(msg)
        if self.jit_model_args and self.chain_method == "parallel":
            msg = "NumPyro does not apply jit_model_args to parallel chains"
            raise ValueError(msg)
        if isinstance(self.initialization, ValueInitialization):
            self._check_initial_values(self.initialization)
        self._check_retention(names)
        return self

    def _check_retention(self, names: list[str]) -> None:
        if self.num_samples % self.thinning or self.num_samples // self.thinning < 4:
            msg = "num_samples must be a multiple of thinning retaining >= 4 draws"
            raise ValueError(msg)
        if self.retain_sites is not None:
            retained = set(self.retain_sites)
            if (
                not self.retain_sites
                or len(retained) != len(self.retain_sites)
                or list(self.retain_sites) != [n for n in names if n in retained]
                or len(retained) == len(names)
            ):
                msg = (
                    "Retained sites must be a nonempty proper subset of the declared "
                    "sites in their order; use None to retain every site"
                )
                raise ValueError(msg)
        if self.batch_size is not None and (
            self.batch_size % self.thinning or self.batch_size > self.num_samples
        ):
            msg = "batch_size must be a multiple of thinning and at most num_samples"
            raise ValueError(msg)

    def _check_initial_values(self, initialization: ValueInitialization) -> None:
        sizes = {item.name: len(item.labels) for item in self.coordinates}
        layouts = {site.name: site.dims for site in self.sites}
        for item in initialization.values:
            if item.name not in layouts:
                msg = f"Initial value site {item.name!r} is not a declared site"
                raise ValueError(msg)
            dims = layouts[item.name]
            size = int(np.prod([sizes[dim] for dim in dims]))
            if (not dims and isinstance(item.value, tuple)) or (
                dims and (not isinstance(item.value, tuple) or len(item.value) != size)
            ):
                msg = f"Initial value for {item.name!r} must match its declared layout"
                raise ValueError(msg)

    def manifest_json(self) -> str:
        """Serialize the exact resolved settings payload for fit artifacts.

        Returns:
            Canonical JSON containing inputs and the fixed native adapter policy.
            Store these bytes with the shared estimator-settings reference.
        """
        settings = NutsSettings.model_validate(self)
        payload = {
            "settings": settings.model_dump(
                mode="json",
                exclude={
                    name
                    for name, default in _OPTIONAL_DEFAULTS.items()
                    if getattr(settings, name) == default
                },
            ),
            "adapter": "numpyro-nuts-cpu-v1",
            "chain_method": settings.chain_method,
            "thinning": settings.thinning,
            "progress_bar": False,
            "initialization": _native_strategy(settings.initialization),
            "extra_fields": _EXTRA_FIELDS,
            "remaining_defaults": "recorded numpyro version",
        }
        if settings.jit_model_args:
            payload["jit_model_args"] = True
        if settings.retain_sites is not None:
            payload["excluded_sites"] = [
                name
                for name in (site.name for site in settings.sites)
                if name not in settings.retain_sites
            ]
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        )

    @property
    def reference(self) -> ArtifactReference:
        """Hash the exact fit manifest using the shared artifact reference.

        The reference alone does not store/authenticate payload or model identities.
        """
        return ArtifactReference.from_bytes(
            self.manifest_json().encode(), kind="numpyro-nuts-settings-v1"
        )


def numpyro_backend_versions() -> tuple[BackendVersion, ...]:
    """Collect exact fit dependencies for shared fit provenance before running.

    Returns:
        Sorted dependency/Python versions; no backend is imported by this helper.

    Raises:
        ImportError: A required optional distribution is not installed.
    """
    try:
        versions = {
            name: importlib.metadata.version(name)
            for name in (
                "array-api-compat",
                "jax",
                "jaxlib",
                "numpy",
                "numpyro",
                "op_infer",
                "pydantic",
                "scipy",
            )
        }
    except importlib.metadata.PackageNotFoundError as exc:
        msg = "Install op_infer[numpyro] to use the NumPyro NUTS adapter"
        raise ImportError(msg) from exc
    versions["python"] = platform.python_version()
    return tuple(
        BackendVersion(name=name, version=version)
        for name, version in sorted(versions.items())
    )


@dataclass(frozen=True, slots=True, eq=False)
class ParameterDiagnostics:
    """Retain NumPyro's raw host diagnostics without asserting sampler adequacy.

    Attributes:
        name: Same native site as the posterior variable.
        dims: Same ordered event dimensions, without chain/draw axes.
        ess: Native NumPyro ESS, with nonfinite entries retained (not bulk/tail ESS).
        split_r_hat: Classic NumPyro split R-hat; absent for a single original chain.
            This is not rank-normalized R-hat. Undefined values remain nonfinite.
    """

    name: str
    dims: tuple[str, ...]
    ess: NDArray[np.float64]
    split_r_hat: NDArray[np.float64] | None


@dataclass(frozen=True, slots=True, eq=False)
class WarmupRecord[ArrayT]:
    """Separate adaptation diagnostics from retained posterior transitions.

    Attributes:
        sample_stats: Native arrays with axes (chain, warmup transition).
        divergences_per_chain: Adaptation divergences; never retained divergences.
        initialization_warmup_seconds: Synchronized initialization, compilation and
            warmup wall time together; no claim to isolate compilation time.
        sampling_seconds: Synchronized sampling wall time including any compilation;
            None in the callback invoked before sampling begins.
    """

    sample_stats: tuple[SampledVariable[ArrayT], ...]
    divergences_per_chain: tuple[int, ...]
    initialization_warmup_seconds: float
    sampling_seconds: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class NutsResult:
    """Preserve the common posterior and native fit.

    Attributes:
        posterior: Native JAX samples/statistics, with complete shared provenance.
        diagnostics: Host diagnostic arrays; no nonfinite site is discarded.
        divergences_per_chain: Counts over every retained transition in each chain;
            transitions removed by thinning are not counted.
        nonfinite_values: Count of nonfinite scalar entries over all retained sites.
        native: Original MCMC instance; advanced native inspection remains available.
            With ``batch_size`` it holds only the final batch's samples.
        warmup: Optional separate adaptation statistics and phase timings.
    """

    posterior: Posterior[Array]
    diagnostics: tuple[ParameterDiagnostics, ...]
    divergences_per_chain: tuple[int, ...]
    nonfinite_values: int
    native: MCMC
    warmup: WarmupRecord[Array] | None = None

    @property
    def adequacy_status(self) -> Literal["not_assessed"]:
        """Keep raw diagnostics distinct from prespecified adequacy gates."""
        return "not_assessed"


def _summaries(posterior: Posterior[Array]) -> tuple[ParameterDiagnostics, ...]:
    """Use native diagnostics on explicit host views, retaining undefined outcomes."""
    diagnostics = importlib.import_module("numpyro.diagnostics")
    result = []
    for variable in posterior.draws:
        values = np.asarray(variable.values)
        # Constant sites legitimately yield undefined diagnostics, retained below.
        with np.errstate(divide="ignore", invalid="ignore"):
            ess = np.asarray(
                diagnostics.effective_sample_size(values), dtype=np.float64
            )
            r_hat = (
                np.asarray(diagnostics.split_gelman_rubin(values), dtype=np.float64)
                if values.shape[0] >= 2
                else None
            )
        result.append(ParameterDiagnostics(variable.name, variable.dims, ess, r_hat))
    return tuple(result)


def _check_runtime(jax: ModuleType, settings: NutsSettings) -> None:
    """Check recorded backend, precision and devices without changing globals."""
    if jax.default_backend() != "cpu":
        msg = "This NUTS adapter is qualified for the default CPU backend only"
        raise ValueError(msg)
    if bool(jax.config.jax_enable_x64) != settings.enable_x64:
        msg = "JAX precision differs from the recorded enable_x64 setting"
        raise ValueError(msg)
    if (
        settings.chain_method == "parallel"
        and jax.local_device_count() < settings.num_chains
    ):
        msg = (
            f"Parallel chains need {settings.num_chains} local devices, found "
            f"{jax.local_device_count()}; set XLA_FLAGS="
            f"--xla_force_host_platform_device_count={settings.num_chains} or call "
            f"numpyro.set_host_device_count({settings.num_chains}) before JAX "
            "initializes"
        )
        raise ValueError(msg)


def _initial_values(settings: NutsSettings) -> dict[str, NDArray[np.float64]]:
    """Arrange declared flat values in each site's native event shape."""
    initialization = settings.initialization
    if not isinstance(initialization, ValueInitialization):
        return {}
    sizes = {item.name: len(item.labels) for item in settings.coordinates}
    layouts = {site.name: site.dims for site in settings.sites}
    return {
        item.name: np.reshape(
            np.asarray(item.value, dtype=np.float64),
            tuple(sizes[dim] for dim in layouts[item.name]),
        )
        for item in initialization.values
    }


def _init_strategy(infer: ModuleType, settings: NutsSettings) -> object:
    """Build the declared native initialization strategy."""
    initialization = settings.initialization
    if isinstance(initialization, UniformInitialization):
        return infer.init_to_uniform(radius=initialization.radius)
    if isinstance(initialization, MedianInitialization):
        return infer.init_to_median(num_samples=initialization.num_samples)
    xp = importlib.import_module("jax.numpy")
    dtype = xp.float64 if settings.enable_x64 else xp.float32
    return infer.init_to_value(
        values={
            name: xp.asarray(value, dtype=dtype)
            for name, value in _initial_values(settings).items()
        }
    )


def _check_latent_values(
    model: Callable[..., object],
    settings: NutsSettings,
    model_args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> None:
    """Require declared values to cover every latent site with its native shape."""
    handlers = importlib.import_module("numpyro.handlers")
    trace = handlers.trace(handlers.seed(model, rng_seed=0)).get_trace(
        *model_args, **kwargs
    )
    latent = {
        name: np.shape(site["value"])
        for name, site in trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    }
    declared = _initial_values(settings)
    if set(declared) != set(latent) or any(
        np.shape(value) != latent[name] for name, value in declared.items()
    ):
        msg = (
            "Initial values must cover every latent sample site exactly, with "
            "native shapes"
        )
        raise ValueError(msg)


def _retained(settings: NutsSettings) -> tuple[SiteLayout, ...]:
    """Select the retained site layouts in declaration order."""
    if settings.retain_sites is None:
        return settings.sites
    return tuple(site for site in settings.sites if site.name in settings.retain_sites)


def _extra_fields(settings: NutsSettings) -> tuple[str, ...]:
    """Request native statistics and natively remove sites that are not retained."""
    kept = {site.name for site in _retained(settings)}
    return _EXTRA_FIELDS + tuple(
        f"~z.{site.name}" for site in settings.sites if site.name not in kept
    )


type _Draws = tuple[dict[str, Array], dict[str, Array]]


def _native_draws(native: MCMC) -> _Draws:
    """Read the chain-grouped samples and statistics of the latest native run."""
    return (
        cast("dict[str, Array]", native.get_samples(group_by_chain=True)),
        cast("dict[str, Array]", native.get_extra_fields(group_by_chain=True)),
    )


def _collect_batches(
    native: MCMC,
    settings: NutsSettings,
    model_args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> _Draws:
    """Continue the native post-warmup state batch by batch into retained buffers.

    Each batch starts from the previous batch's final state and RNG key, exactly as
    one native run continues its loop. Each batch is copied into preallocated
    retained buffers whose storage is donated, so the native collection and
    postprocessing scale with the batch. The native object keeps the final batch
    only; its post-warmup state is restored afterwards.
    """
    jax = importlib.import_module("jax")
    lax = importlib.import_module("jax.lax")

    def place(buffers: _Draws, batch: _Draws, offset: Array) -> _Draws:
        return cast(
            "_Draws",
            jax.tree.map(
                lambda buffer, values: lax.dynamic_update_slice_in_dim(
                    buffer, values, offset, axis=1
                ),
                buffers,
                batch,
            ),
        )

    place_donated = jax.jit(place, donate_argnums=0)
    batch_size = cast("int", settings.batch_size)
    draws = settings.num_samples // settings.thinning
    extra_fields = _extra_fields(settings)
    warmup_state = native.post_warmup_state
    buffers: _Draws | None = None
    offset = 0
    for start in range(0, settings.num_samples, batch_size):
        native.num_samples = min(batch_size, settings.num_samples - start)
        native.run(
            native.post_warmup_state.rng_key,
            *model_args,
            extra_fields=extra_fields,
            **kwargs,
        )
        native.post_warmup_state = native.last_state
        batch = _native_draws(native)
        if buffers is None:
            buffers = cast(
                "_Draws",
                jax.tree.map(
                    lambda values: jax.numpy.zeros(
                        (values.shape[0], draws, *values.shape[2:]), values.dtype
                    ),
                    batch,
                ),
            )
        buffers = place_donated(buffers, batch, jax.numpy.asarray(offset))
        offset += native.num_samples // settings.thinning
    native.post_warmup_state = warmup_state
    return cast("_Draws", buffers)


def _sample_retained(
    native: MCMC,
    settings: NutsSettings,
    model_args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> _Draws:
    """Continue the native post-warmup state in one run or in batches."""
    if settings.batch_size is not None:
        return _collect_batches(native, settings, model_args, kwargs)
    native.run(
        native.post_warmup_state.rng_key,
        *model_args,
        extra_fields=_extra_fields(settings),
        **kwargs,
    )
    return _native_draws(native)


def _sample_native(
    native: MCMC,
    settings: NutsSettings,
    model_args: tuple[object, ...],
    kwargs: Mapping[str, object],
    warmup_callback: Callable[[WarmupRecord[NDArray[np.generic]]], None] | None,
) -> tuple[WarmupRecord[Array] | None, _Draws]:
    """Optionally collect adaptation and continue its exact native RNG state."""
    if warmup_callback is not None and (
        not callable(warmup_callback) or not settings.collect_warmup
    ):
        msg = "A warmup callback must be callable and requires collect_warmup=True"
        raise ValueError(msg)
    key = jax_key(settings.key)
    extra_fields = _extra_fields(settings)
    if not settings.collect_warmup:
        if settings.batch_size is None:
            native.run(key, *model_args, extra_fields=extra_fields, **kwargs)
            return None, _native_draws(native)
        native.warmup(key, *model_args, extra_fields=extra_fields, **kwargs)
        return None, _collect_batches(native, settings, model_args, kwargs)
    jax = importlib.import_module("jax")
    started = time.perf_counter()
    native.warmup(
        key, *model_args, extra_fields=extra_fields, collect_warmup=True, **kwargs
    )
    warmup_stats = cast(
        "dict[str, Array]", native.get_extra_fields(group_by_chain=True)
    )
    jax.block_until_ready(warmup_stats)
    initialization_warmup_seconds = time.perf_counter() - started
    record = WarmupRecord(
        sample_stats=tuple(
            SampledVariable(name, warmup_stats[name]) for name in _EXTRA_FIELDS
        ),
        divergences_per_chain=tuple(
            int(np.count_nonzero(chain))
            for chain in np.asarray(warmup_stats["diverging"])
        ),
        initialization_warmup_seconds=initialization_warmup_seconds,
    )
    if warmup_callback is not None:
        host_stats = []
        for item in record.sample_stats:
            values = np.array(item.values, copy=True)
            values.setflags(write=False)
            host_stats.append(SampledVariable(item.name, values))
        warmup_callback(
            WarmupRecord(
                sample_stats=tuple(host_stats),
                divergences_per_chain=record.divergences_per_chain,
                initialization_warmup_seconds=record.initialization_warmup_seconds,
            )
        )
    # Restarting with the original fitting key would change retained transitions.
    started = time.perf_counter()
    retained = _sample_retained(native, settings, model_args, kwargs)
    jax.block_until_ready(retained)
    return replace(record, sampling_seconds=time.perf_counter() - started), retained


def _sample_declared(
    native: MCMC,
    settings: NutsSettings,
    model_args: tuple[object, ...],
    kwargs: Mapping[str, object],
    warmup_callback: Callable[[WarmupRecord[NDArray[np.generic]]], None] | None,
) -> tuple[WarmupRecord[Array] | None, _Draws]:
    """Sample, reporting an excluded site that NumPyro could not remove.

    Raises:
        ValueError: An excluded declared site is not a native site of the model.
    """
    retained = {site.name for site in _retained(settings)}
    excluded = {site.name for site in settings.sites} - retained
    try:
        return _sample_native(native, settings, model_args, kwargs, warmup_callback)
    except KeyError as exc:
        if exc.args and exc.args[0] in excluded:
            msg = f"Excluded site {exc.args[0]!r} is not a native site of the model"
            raise ValueError(msg) from exc
        raise


def fit_nuts(  # noqa: PLR0913 -- explicit model, metadata, inputs and persistence hook
    model: Callable[..., object],
    *,
    settings: NutsSettings,
    provenance: Provenance,
    model_args: tuple[object, ...] = (),
    model_kwargs: Mapping[str, object] | None = None,
    warmup_callback: Callable[[WarmupRecord[NDArray[np.generic]]], None] | None = None,
) -> NutsResult:
    """Run native NUTS and retain the fitted posterior.

    The caller supplies matching prior/model/data/target identities; their
    scientific truth is not inferred from hashes. All native returned sites
    need declared layouts. Models receive dynamic arguments without closure
    conversion. Failures propagate; no posterior or successful gate is fabricated.

    ``thinning``, ``retain_sites`` and ``batch_size`` bound retained and transient
    draw memory. Thinning and site removal are native; batches continue the native
    post-warmup state, so they visit the same transitions as one run.

    Args:
        model: Trusted native NumPyro model callable.
        settings: Immutable CPU run, RNG and complete output layout.
        provenance: Shared identity with matching settings and installed versions.
        model_args: Dynamic positional model inputs, owned by the caller.
        model_kwargs: Dynamic named inputs; native run-control names are reserved.
        warmup_callback: Optional trusted persistence hook, requiring collect_warmup.
            Receives independent read-only host copies before sampling. Callback
            exceptions propagate without starting retained sampling. A hard process
            kill cannot recover device-resident partial retained transitions.

    Returns:
        Common native posterior, raw diagnostics and original NumPyro fit.

    Raises:
        ImportError: The optional NumPyro/JAX dependencies are unavailable.
        TypeError: The model or positional input collection is invalid.
        ValueError: Settings/provenance/layout/precision/backend are incompatible,
            parallel chains exceed the configured local devices, declared initial
            values do not match the latent sites, an excluded site is not a
            native site, an augmented target is requested, or native fitting fails.
        RuntimeError: Native initialization or execution fails.
    """
    settings = NutsSettings.model_validate(settings)
    provenance = Provenance.model_validate(provenance)
    if not callable(model) or not isinstance(model_args, tuple):
        msg = "Supply a native model callable and a tuple of positional model inputs"
        raise TypeError(msg)
    kwargs = dict(model_kwargs or {})
    if set(kwargs) & {"extra_fields", "init_params", "rng_key", "collect_warmup"}:
        msg = "Model kwargs cannot override native run controls"
        raise ValueError(msg)
    if provenance.estimator_settings != settings.reference:
        msg = "Estimator settings provenance mismatch"
        raise ValueError(msg)
    if provenance.target.kind == "augmented_pseudo_marginal":
        msg = (
            "Augmented pseudo-marginal targets require the separately qualified "
            "#16 adapter"
        )
        raise ValueError(msg)
    declared = {item.name: item.version for item in provenance.backend_versions}
    if any(
        declared.get(item.name) != item.version for item in numpyro_backend_versions()
    ):
        msg = "Backend versions provenance mismatch"
        raise ValueError(msg)
    try:
        jax = importlib.import_module("jax")
        infer = importlib.import_module("numpyro.infer")
    except ImportError as exc:
        msg = "Install op_infer[numpyro] to use the NumPyro NUTS adapter"
        raise ImportError(msg) from exc
    _check_runtime(jax, settings)
    if isinstance(settings.initialization, ValueInitialization):
        _check_latent_values(model, settings, model_args, kwargs)
    kernel = infer.NUTS(
        model,
        target_accept_prob=settings.target_accept_prob,
        max_tree_depth=settings.max_tree_depth,
        dense_mass=settings.dense_mass,
        init_strategy=_init_strategy(infer, settings),
    )
    native = cast(
        "MCMC",
        infer.MCMC(
            kernel,
            num_warmup=settings.num_warmup,
            num_samples=settings.batch_size or settings.num_samples,
            num_chains=settings.num_chains,
            chain_method=settings.chain_method,
            thinning=settings.thinning,
            progress_bar=False,
            jit_model_args=settings.jit_model_args,
        ),
    )
    retained = _retained(settings)
    warmup, (samples, stats) = _sample_declared(
        native, settings, model_args, kwargs, warmup_callback
    )
    if set(samples) != {site.name for site in retained}:
        msg = "Declare every returned native site; no site is silently omitted"
        raise ValueError(msg)
    used = {dim for site in retained for dim in site.dims}
    posterior = Posterior(
        draws=tuple(
            SampledVariable(site.name, samples[site.name], site.dims)
            for site in retained
        ),
        coordinates=(
            Coordinate(name="chain", labels=tuple(range(settings.num_chains))),
            Coordinate(
                name="draw",
                labels=tuple(range(settings.num_samples // settings.thinning)),
            ),
            *(item for item in settings.coordinates if item.name in used),
        ),
        provenance=provenance,
        sample_stats=tuple(
            SampledVariable(name, stats[name]) for name in _EXTRA_FIELDS
        ),
    )
    summaries = _summaries(posterior)
    return NutsResult(
        posterior=posterior,
        diagnostics=summaries,
        divergences_per_chain=tuple(
            int(np.count_nonzero(chain)) for chain in np.asarray(stats["diverging"])
        ),
        nonfinite_values=sum(
            int(np.count_nonzero(~np.isfinite(np.asarray(variable.values))))
            for variable in posterior.draws
        ),
        native=native,
        warmup=warmup,
    )
