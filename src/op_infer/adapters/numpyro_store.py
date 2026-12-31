"""Opt-in bounded CPU NumPyro collection for active consumers #140 and #8.

Native NumPyro owns initialization, adaptation, transitions and continuation.
This adapter publishes complete chain batches through the verified local store.
It neither returns a full posterior nor qualifies durable sampler restart.
Ordinary ``numpyro.fit_nuts`` and its dependency floors remain independent.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from op_infer.adapters import numpyro as fitting
from op_infer.adapters.rng import jax_key
from op_infer.posterior import ArtifactReference, Coordinate, Posterior, SampledVariable

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from op_infer.adapters.numpyro import NutsSettings
    from op_infer.adapters.posterior_store import PosteriorStorePlan, StoreReference

_STATS = fitting._EXTRA_FIELDS  # noqa: SLF001 -- shared native statistic layout
_STAT_DTYPES = {
    "accept_prob": np.dtype("<f8"),
    "diverging": np.dtype("|b1"),
    "num_steps": np.dtype("<i8"),
    "potential_energy": np.dtype("<f8"),
    "energy": np.dtype("<f8"),
}

__all__ = [
    "StoredNutsResult",
    "fit_nuts_to_store",
    "numpyro_collection_reference",
    "numpyro_host_collection_reference",
    "numpyro_model_arguments_reference",
]

_VERSIONS = {"jax": "0.12.2", "jaxlib": "0.12.2", "numpyro": "0.23.0"}
_NATIVE_SOURCES = {
    "numpyro.infer.mcmc": (
        "7ff24ab07081c7a8d97e8469076dfcea4741e94e2ec42fed000b14e82afe06bd"
    ),
    "numpyro.infer.hmc": (
        "33a29e26c1ab646f745a3305f4b907375aa9386619924b55a9bb6aba737e9486"
    ),
    "numpyro.util": "cf471485d164cf1d95651a00592a25d72bacce0297c22cd0ddd9897a8bf43a30",
}


def _reference(value: object, kind: str) -> ArtifactReference:
    return ArtifactReference.from_bytes(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
        kind=kind,
    )


def _runtime() -> None:
    for name, expected in _VERSIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            msg = f"Install qualified {name}=={expected} for bounded collection"
            raise ImportError(msg) from error
        if actual != expected:
            msg = f"Bounded collection requires qualified {name}=={expected}"
            raise NotImplementedError(msg)
    for name, expected in _NATIVE_SOURCES.items():
        file = importlib.import_module(name).__file__
        if (
            file is None
            or hashlib.sha256(Path(file).read_bytes()).hexdigest() != expected
        ):
            msg = f"Bounded collection refuses changed qualified native source: {name}"
            raise NotImplementedError(msg)


def numpyro_collection_reference() -> ArtifactReference:
    """Identify exact compiled collection, native sources and continuation policy.

    Ordinary fit settings have their own unchanged reference. This additional
    reference belongs in ``CollectionPolicy.implementation`` before collection.
    """
    return _collection_reference("compiled")


def numpyro_host_collection_reference() -> ArtifactReference:
    """Identify opt-in native host collection without changing sampler settings.

    Use this distinct reference in ``CollectionPolicy.implementation`` with
    ``fit_nuts_to_store(dispatch="native_host")``. Native host dispatch requires
    effective ``MCMC.progress_bar=True``; environments where NumPyro disables it
    are refused before model execution. Quiet progress output is a caller choice.
    """
    return _collection_reference("native_host")


def _collection_reference(
    dispatch: Literal["compiled", "native_host"],
) -> ArtifactReference:
    _runtime()
    return _reference(
        {
            "schema_version": 1,
            "mode": (
                "numpyro-bounded-cpu-v1"
                if dispatch == "compiled"
                else "numpyro-native-host-bounded-cpu-v1"
            ),
            "versions": _VERSIONS,
            "native_sources": _NATIVE_SOURCES,
            "collector_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "ordinary_adapter_source": hashlib.sha256(
                Path(fitting.__file__).read_bytes()
            ).hexdigest(),
            "chains": "sequential",
            "precision": "float64",
            "warmup": "uncollected; release unused native sample buffers",
            "continuation": "full last_state and its RNG; no adaptation restart",
            "sample_release": (
                "after verified commit; clear only two sample backing references"
            ),
            "thinning": 1,
            "diagnostics": "not_assessed",
            "durable_native_restart": False,
        },
        (
            "numpyro-bounded-collection-v1"
            if dispatch == "compiled"
            else "numpyro-native-host-bounded-collection-v1"
        ),
    )


def _owned(value: object, active: set[int], depth: int = 0) -> tuple[object, object]:  # noqa: C901
    if depth > 32 or id(value) in active:
        msg = "Model argument containers must be acyclic and at most32levels deep"
        raise ValueError(msg)
    if value is None or type(value) in (bool, str, int, float):
        if type(value) is int and not -(2**63) <= value < 2**63:
            msg = "Integer model arguments must fit int64"
            raise ValueError(msg)
        encoded = struct.pack(">d", value).hex() if type(value) is float else value
        return value, [type(value).__name__, encoded]
    if type(value) in (tuple, list, dict):
        active.add(id(value))
        try:
            if type(value) is dict:
                mapping = cast("dict[object, object]", value)
                if any(type(key) is not str for key in mapping):
                    msg = "Model argument dictionaries require string keys"
                    raise TypeError(msg)
                entries = [
                    (key, _owned(item, active, depth + 1))
                    for key, item in mapping.items()
                ]
                return {key: item for key, (item, _meta) in entries}, [
                    "dict",
                    [[key, meta] for key, (_item, meta) in entries],
                ]
            entries_list = [
                _owned(item, active, depth + 1)
                for item in cast("tuple[object, ...] | list[object]", value)
            ]
            copied = [item for item, _meta in entries_list]
            return (tuple(copied) if type(value) is tuple else copied), [
                type(value).__name__,
                [meta for _item, meta in entries_list],
            ]
        finally:
            active.remove(id(value))
    jax = importlib.import_module("jax")
    if isinstance(value, jax.Array):
        kind = "jax.Array"
        if any(device.platform != "cpu" for device in value.devices()):
            msg = "Bounded CPU collection refuses implicit device transfers"
            raise ValueError(msg)
    elif type(value) is np.ndarray:
        kind = "numpy.ndarray"
    else:
        msg = "Use explicit CPU numeric arrays or supported containers/scalars"
        raise TypeError(msg)
    if np.dtype(value.dtype).kind not in "biuf" or np.dtype(value.dtype).itemsize > 8:
        msg = "Model argument arrays require portable bool/integer/real dtypes"
        raise TypeError(msg)
    array = np.array(value, order="C", copy=True)
    array.setflags(write=False)
    content = hashlib.sha256(memoryview(array.reshape(-1)).cast("B")).hexdigest()
    return array, [kind, array.dtype.str, array.shape, content]


def _arguments(
    args: tuple[object, ...], kwargs: Mapping[str, object] | None
) -> tuple[tuple[object, ...], dict[str, object], ArtifactReference]:
    if type(args) is not tuple:
        msg = "Positional model arguments must be a tuple"
        raise TypeError(msg)
    supplied = dict(kwargs or {})
    if set(supplied) & {"extra_fields", "init_params", "rng_key", "collect_warmup"}:
        msg = "Model kwargs cannot override native run controls"
        raise ValueError(msg)
    copied_args, arg_meta = _owned(args, set())
    copied_kwargs, kw_meta = _owned(supplied, set())
    return (
        cast("tuple[object, ...]", copied_args),
        cast("dict[str, object]", copied_kwargs),
        _reference([arg_meta, kw_meta], "numpyro-model-arguments-v1"),
    )


def numpyro_model_arguments_reference(
    model_args: tuple[object, ...] = (),
    model_kwargs: Mapping[str, object] | None = None,
) -> ArtifactReference:
    """Hash explicit input types/order, array shapes/dtypes and lossless contents.

    Numeric payloads are hashed directly, not serialized as bulk JSON. The fit
    independently copies and rechecks inputs before evaluating the model. This
    does not inspect a trusted callable's closure or certify supplied scientific
    provenance; pass fixed data explicitly and retain its original payload.
    """
    return _arguments(model_args, model_kwargs)[2]


@dataclass(frozen=True, slots=True)
class StoredNutsResult:
    """Completed store identity and bounded counters, without native sample state.

    Attributes:
        store: Independently retainable plan/completion anchor.
        shards: Verified committed shard count.
        draws_per_chain: Exact planned retained transitions per chain.
        divergences_per_chain: Retained transition counts; excludes uncollected warmup.
        nonfinite_values: Nonfinite retained site elements, preserved losslessly.
        nonfinite_statistics: Nonfinite retained sampler-statistic elements.
        initialization_warmup_seconds: Synchronized initialization/adaptation time.
        sampling_seconds: Synchronized native retained-run time.
        host_copy_seconds: Independent host-copy construction time.
        publication_seconds: Snapshot write/readback/commit and completion verification.
        diagnostics: Whole-chain ESS/R-hat and adequacy remain unassessed.
        adequacy_status: Collection completion does not establish posterior adequacy.
    """

    store: StoreReference
    shards: int
    draws_per_chain: int
    divergences_per_chain: tuple[int, ...]
    nonfinite_values: int
    nonfinite_statistics: int
    initialization_warmup_seconds: float
    sampling_seconds: float
    host_copy_seconds: float
    publication_seconds: float
    diagnostics: Literal["not_assessed"] = "not_assessed"
    adequacy_status: Literal["not_assessed"] = "not_assessed"


def _preflight(native: Any, kernel: Any) -> None:  # noqa: ANN401 -- exact native constructor boundary
    fields = native.__dict__
    if (
        any(
            name not in fields or fields[name] is not None
            for name in (
                "_states_grouped",
                "_states_flat",
                "_last_state",
                "_warmup_state",
            )
        )
        or any(
            type(fields.get(name)) is not dict or fields[name]
            for name in ("_cache", "_init_state_cache")
        )
        or fields.get("sampler") is not kernel
    ):
        msg = "Unexpected native constructor backing-field/state/cache layout"
        raise RuntimeError(msg)


def _release(native: Any) -> None:  # noqa: ANN401 -- exact-version guarded native boundary
    fields = native.__dict__
    if any(
        name not in fields
        for name in (
            "_states_grouped",
            "_states_flat",
            "_cache",
            "_init_state_cache",
            "sampler",
            "_last_state",
            "_warmup_state",
        )
    ):
        msg = "Unexpected native backing-field layout; refusing sample release"
        raise RuntimeError(msg)
    expected, absent = (
        ("_states_flat", "_states_grouped")
        if native.num_chains == 1
        else ("_states_grouped", "_states_flat")
    )
    if not isinstance(fields[expected], dict) or fields[absent] is not None:
        msg = "Unexpected native collection layout; refusing sample release"
        raise RuntimeError(msg)
    preserved = tuple(
        fields[name]
        for name in (
            "sampler",
            "_cache",
            "_init_state_cache",
            "_last_state",
            "_warmup_state",
        )
    )
    native._states_grouped = None  # noqa: SLF001 -- qualified narrow reference release
    native._states_flat = None  # noqa: SLF001 -- qualified narrow reference release
    if any(
        fields[name] is not old
        for name, old in zip(
            ("sampler", "_cache", "_init_state_cache", "_last_state", "_warmup_state"),
            preserved,
            strict=True,
        )
    ):
        msg = "Native sample release changed continuation state/caches"
        raise RuntimeError(msg)


def _binding(
    settings: NutsSettings,
    plan: PosteriorStorePlan,
    arguments: ArtifactReference,
    dispatch: Literal["compiled", "native_host"],
) -> None:
    if (
        settings.chain_method != "sequential"
        or settings.collect_warmup
        or settings.thinning != 1
        or not settings.enable_x64
    ):
        msg = "Require sequential float64, thinning1 and uncollected warmup"
        raise ValueError(msg)
    if any(
        item.group == "sample_stats"
        and np.dtype(item.dtype) != _STAT_DTYPES.get(item.name)
        for item in plan.variables
    ):
        msg = "Store statistic dtype differs from the qualified native layout"
        raise ValueError(msg)
    if settings.num_warmup + settings.num_samples > np.iinfo(np.int32).max:
        msg = "Native transition counters would exceed the qualified int32 range"
        raise ValueError(msg)
    if (
        plan.provenance.estimator_settings != settings.reference
        or plan.model_arguments != arguments
        or plan.collection.implementation != _collection_reference(dispatch)
    ):
        msg = "Store settings/argument/collection identity mismatch"
        raise ValueError(msg)
    declared = {item.name: item.version for item in plan.provenance.backend_versions}
    if any(
        declared.get(item.name) != item.version
        for item in fitting.numpyro_backend_versions()
    ):
        msg = "Backend versions provenance mismatch"
        raise ValueError(msg)
    sites = fitting._retained(settings)  # noqa: SLF001 -- shared ordinary adapter policy
    used = {dim for site in sites for dim in site.dims}
    layouts = [("posterior", site.name, site.dims) for site in sites] + [
        ("sample_stats", name, ()) for name in _STATS
    ]
    if (
        plan.sample_axis != "chain"
        or plan.members.model_dump_json()
        != Coordinate(
            name="chain", labels=tuple(range(settings.num_chains))
        ).model_dump_json()
        or plan.draws.start != 0
        or plan.draws.stop != settings.num_samples
        or plan.draws.stride != 1
        or plan.events
        != tuple(item for item in settings.coordinates if item.name in used)
        or [(item.group, item.name, item.dims) for item in plan.variables] != layouts
        or plan.collection.chunk_size > np.iinfo(np.int32).max
    ):
        msg = "Store chain/draw/site/event layout differs from planned native run"
        raise ValueError(msg)
    if plan.provenance.target.kind == "augmented_pseudo_marginal":
        msg = "Pseudo-marginal targets require their separately qualified adapter"
        raise ValueError(msg)


def _copy_batch(
    native: Any,  # noqa: ANN401 -- guarded native boundary
    settings: NutsSettings,
    plan: PosteriorStorePlan,
    start: int,
    count: int,
) -> Posterior[NDArray[np.generic]]:
    grouped = settings.num_chains > 1
    samples = native.get_samples(group_by_chain=grouped)
    stats = native.get_extra_fields(group_by_chain=grouped)
    sites = fitting._retained(settings)  # noqa: SLF001 -- same native retention policy
    if set(samples) != {site.name for site in sites} or set(stats) != set(_STATS):
        msg = "Declare every native returned site/statistic; no implicit filtering"
        raise ValueError(msg)
    groups: list[tuple[SampledVariable[NDArray[np.generic]], ...]] = []
    for name, values in (("posterior", samples), ("sample_stats", stats)):
        variables = []
        layouts = [item for item in plan.variables if item.group == name]
        for layout in layouts:
            array = values[layout.name]
            event_sizes = {item.name: len(item.labels) for item in plan.events}
            expected = (
                ((settings.num_chains,) if grouped else ())
                + (count,)
                + tuple(event_sizes[dim] for dim in layout.dims)
            )
            if tuple(array.shape) != expected or np.dtype(array.dtype) != np.dtype(
                layout.dtype
            ):
                msg = "Native site/statistic shape or dtype differs before host copy"
                raise ValueError(msg)
            host = np.array(array, copy=True)
            if not grouped:
                host = host[None, ...]
            host.setflags(write=False)
            variables.append(SampledVariable(layout.name, host, layout.dims))
        groups.append(tuple(variables))
    return Posterior(
        draws=groups[0],
        sample_stats=groups[1],
        coordinates=(
            plan.members,
            Coordinate(name="draw", labels=tuple(range(start, start + count))),
            *plan.events,
        ),
        provenance=plan.provenance,
    )


def fit_nuts_to_store(  # noqa: PLR0913, PLR0915 -- explicit bounded native lifecycle
    model: Callable[..., object],
    *,
    settings: NutsSettings,
    plan: PosteriorStorePlan,
    root: str | Path,
    model_args: tuple[object, ...] = (),
    model_kwargs: Mapping[str, object] | None = None,
    dispatch: Literal["compiled", "native_host"] = "compiled",
) -> StoredNutsResult:
    """Collect native CPU NUTS in bounded batches into an independently planned store.

    The owner/availability contract is acquired before any model evaluation.
    Recovered committed prefixes are refused: durable sampler restart requires
    the separately qualified native-state adapter. Failures propagate with the
    previous verified store prefix retained. No automatic retry or adequacy
    judgement is made, including when retained values are nonfinite.

    ``dispatch="native_host"`` uses NumPyro's own host collection branch with
    the same sequential MCMC, chain keys and states. It requires the distinct
    host collection reference and effective native progress flag before any model
    call. The default compiled mode remains separately qualified. No environment
    variables or native implementation are modified.
    """
    # Keep Unix-only storage and optional numerical imports off the ordinary
    # NumPyro adapter's import path, including on unsupported operating systems.
    from op_infer.adapters.posterior_store import (  # noqa: PLC0415
        PosteriorStore,
        PosteriorStorePlan,
    )

    if dispatch not in ("compiled", "native_host"):
        msg = "Collection dispatch must be compiled or native_host"
        raise ValueError(msg)
    settings = fitting.NutsSettings.model_validate(settings)
    plan = PosteriorStorePlan.model_validate(plan)
    if not callable(model):
        msg = "Supply a trusted native NumPyro model callable"
        raise TypeError(msg)
    _runtime()
    args, kwargs, arguments = _arguments(model_args, model_kwargs)
    _binding(settings, plan, arguments, dispatch)
    jax, infer = (
        importlib.import_module("jax"),
        importlib.import_module("numpyro.infer"),
    )
    fitting._check_runtime(jax, settings)  # noqa: SLF001 -- same runtime policy
    divergences = np.zeros(settings.num_chains, dtype=np.int64)
    nonfinite = nonfinite_stats = 0
    sampling = copying = publication = 0.0
    with PosteriorStore(root, plan) as store:
        if store.generation:
            msg = (
                "Committed prefix requires separately qualified durable native restart"
            )
            raise ValueError(msg)
        kernel = infer.NUTS(
            model,
            target_accept_prob=settings.target_accept_prob,
            max_tree_depth=settings.max_tree_depth,
            dense_mass=settings.dense_mass,
            init_strategy=fitting._init_strategy(infer, settings),  # noqa: SLF001
        )
        native = infer.MCMC(
            kernel,
            num_warmup=settings.num_warmup,
            num_samples=min(plan.collection.chunk_size, settings.num_samples),
            num_chains=settings.num_chains,
            chain_method="sequential",
            thinning=1,
            progress_bar=dispatch == "native_host",
            jit_model_args=settings.jit_model_args,
        )
        _preflight(native, kernel)
        if dispatch == "native_host" and native.progress_bar is not True:
            msg = (
                "Native host dispatch was disabled by NumPyro; "
                "check CI/PYTEST_XDIST_WORKER environment overrides"
            )
            raise RuntimeError(msg)
        if isinstance(settings.initialization, fitting.ValueInitialization):
            fitting._check_latent_values(model, settings, args, kwargs)  # noqa: SLF001
        extra = fitting._extra_fields(settings)  # noqa: SLF001 -- native exclusions
        started = time.perf_counter()
        native.warmup(
            jax_key(settings.key),
            *args,
            extra_fields=extra,
            collect_warmup=False,
            **kwargs,
        )
        jax.block_until_ready(
            (native.last_state, native._states_flat, native._states_grouped)  # noqa: SLF001
        )
        jax.effects_barrier()
        warmup = time.perf_counter() - started
        _release(native)
        start = 0
        while start < settings.num_samples:
            count = min(plan.collection.chunk_size, settings.num_samples - start)
            native.num_samples = count
            started = time.perf_counter()
            native.run(
                native.post_warmup_state.rng_key, *args, extra_fields=extra, **kwargs
            )
            jax.block_until_ready(
                (native.last_state, native._states_flat, native._states_grouped)  # noqa: SLF001
            )
            jax.effects_barrier()
            sampling += time.perf_counter() - started
            started = time.perf_counter()
            posterior = _copy_batch(native, settings, plan, start, count)
            copying += time.perf_counter() - started
            divergences += np.count_nonzero(
                next(
                    item.values
                    for item in posterior.sample_stats
                    if item.name == "diverging"
                ),
                axis=1,
            )
            nonfinite += sum(
                int(np.count_nonzero(~np.isfinite(np.asarray(item.values))))
                for item in posterior.draws
            )
            nonfinite_stats += sum(
                int(np.count_nonzero(~np.isfinite(np.asarray(item.values))))
                for item in posterior.sample_stats
            )
            started = time.perf_counter()
            store.append(posterior)
            publication += time.perf_counter() - started
            native.post_warmup_state = native.last_state
            del posterior
            _release(native)
            start += count
        # Complete re-verifies payloads; release the final native/host batch first.
        del native
        started = time.perf_counter()
        completed = store.complete()
        publication += time.perf_counter() - started
        shards = store.generation
    return StoredNutsResult(
        completed,
        shards,
        settings.num_samples,
        tuple(int(value) for value in divergences),
        nonfinite,
        nonfinite_stats,
        warmup,
        sampling,
        copying,
        publication,
    )
